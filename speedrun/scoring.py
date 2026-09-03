"""The four selection signals.

Every function here is expensive, and that expense is the point: it is the
"selection cost" that gets charged against the training time saved. Each is
wrapped by scripts/score_pool.py in `ledger.timed()`.

  edu_scores          FineWeb-Edu educational-quality classifier (0-5 regression)
  perplexity_scores   NLL under a small reference model
  minhash_duplicates  near-exact dedup over token shingles (MinHash + LSH)
  semdedup_duplicates semantic dedup: embed, cluster, drop near-identical members

Both dedup functions return a `dup_of` array: -1 for a kept document, otherwise
the id of the representative it duplicates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .pool import DocPool

MERSENNE = (1 << 61) - 1


# ---------------------------------------------------------------------------
# 1. educational-quality classifier
# ---------------------------------------------------------------------------


def edu_scores(pool: DocPool, model_name: str = "HuggingFaceFW/fineweb-edu-classifier",
               batch_size: int = 64, device: str = "auto",
               max_chars: int = 4000, tokenizer_name: str = "gpt2",
               progress_every: int = 5000) -> np.ndarray:
    """Score every pool document 0-5 for educational quality.

    This is the filter that built FineWeb-Edu, which discards 92% of FineWeb and
    still beats it on MMLU/ARC/OpenBookQA. Reproducing it locally is arm A2.

    Note the pool stores tokens, so documents are decoded back to text first.
    On a T4 expect roughly 200-600 docs/sec at max_chars=4000.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import tiktoken

    dev = _resolve(device)
    detok = tiktoken.get_encoding(tokenizer_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(dev).eval()

    out = np.zeros(pool.n_docs, dtype=np.float32)
    batch: list[str] = []
    ids: list[int] = []

    def flush():
        if not batch:
            return
        enc = tok(batch, return_tensors="pt", padding="longest",
                  truncation=True, max_length=512).to(dev)
        with torch.no_grad():
            logits = model(**enc).logits.squeeze(-1).float()
        out[ids] = logits.cpu().numpy()
        batch.clear()
        ids.clear()

    for i, toks in pool.iter_docs():
        text = detok.decode([int(t) for t in toks if int(t) < 50257])[:max_chars]
        batch.append(text)
        ids.append(i)
        if len(batch) >= batch_size:
            flush()
        if progress_every and i and i % progress_every == 0:
            print(f"  edu: {i}/{pool.n_docs}")
    flush()
    return out


# ---------------------------------------------------------------------------
# 2. reference-model perplexity
# ---------------------------------------------------------------------------


def perplexity_scores(pool: DocPool, ckpt_path: Path, device: str = "auto",
                      batch_size: int = 32, max_len: int = 512,
                      progress_every: int = 5000) -> np.ndarray:
    """Mean next-token NLL of each document under a small reference model.

    Ankner et al. (arXiv:2405.20541) prune with a 125M reference model for 1B-3B
    final models and reach baseline accuracy in 1.31-1.45x fewer steps. Which
    band wins is dataset-dependent -- high-perplexity for the Pile, medium for
    Dolma, both at 50% retention -- so arm A3 sweeps the band rather than
    assuming one.
    """
    from .model import GPT, GPTConfig

    dev = _resolve(device)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg_d = ck.get("cfg", {})
    model_cfg = GPTConfig(
        vocab_size=cfg_d.get("vocab_size", 50304),
        n_layer=cfg_d.get("n_layer", 4), n_head=cfg_d.get("n_head", 4),
        n_embd=cfg_d.get("n_embd", 256), seq_len=cfg_d.get("seq_len", 512),
    )
    model = GPT(model_cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    window = min(max_len, model_cfg.seq_len)

    out = np.zeros(pool.n_docs, dtype=np.float32)
    buf: list[np.ndarray] = []
    ids: list[int] = []

    def flush():
        if not buf:
            return
        L = max(len(b) for b in buf)
        L = max(L, 2)
        x = np.zeros((len(buf), L), dtype=np.int64)
        mask = np.zeros((len(buf), L), dtype=bool)
        for j, b in enumerate(buf):
            x[j, : len(b)] = b
            mask[j, : len(b)] = True
        xt = torch.from_numpy(x).to(dev)
        mt = torch.from_numpy(mask).to(dev)
        with torch.no_grad():
            logits, _ = model(xt[:, :-1])
            logp = torch.log_softmax(logits.float(), dim=-1)
            tgt = xt[:, 1:]
            nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            valid = mt[:, 1:]
            per_doc = (nll * valid).sum(1) / valid.sum(1).clamp(min=1)
        out[ids] = per_doc.cpu().numpy()
        buf.clear()
        ids.clear()

    for i, toks in pool.iter_docs():
        buf.append(np.asarray(toks[:window], dtype=np.int64))
        ids.append(i)
        if len(buf) >= batch_size:
            flush()
        if progress_every and i and i % progress_every == 0:
            print(f"  ppl: {i}/{pool.n_docs}")
    flush()
    return out


# ---------------------------------------------------------------------------
# 3. MinHash near-duplicate detection
# ---------------------------------------------------------------------------


def _shingle_hashes(tokens: np.ndarray, n: int = 5) -> np.ndarray:
    """Rolling hash over token n-grams. Operates on tokens, no detokenisation."""
    if len(tokens) < n:
        if len(tokens) == 0:
            return np.zeros(0, dtype=np.uint64)
        tokens = np.pad(tokens, (0, n - len(tokens)))
    t = tokens.astype(np.uint64)
    windows = np.lib.stride_tricks.sliding_window_view(t, n)
    h = np.zeros(len(windows), dtype=np.uint64)
    for k in range(n):
        h = (h * np.uint64(1000003)) ^ windows[:, k]
    return np.unique(h)


def minhash_signatures(pool: DocPool, n_perm: int = 64, shingle: int = 5,
                       seed: int = 0, progress_every: int = 20000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE, size=n_perm, dtype=np.uint64)
    b = rng.integers(0, MERSENNE, size=n_perm, dtype=np.uint64)
    sigs = np.full((pool.n_docs, n_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, toks in pool.iter_docs():
        sh = _shingle_hashes(np.asarray(toks), shingle)
        if len(sh) == 0:
            continue
        # (a*h + b) mod 2^61-1, minimum over shingles, per permutation
        vals = (np.outer(sh, a) + b) % np.uint64(MERSENNE)
        sigs[i] = vals.min(axis=0)
        if progress_every and i and i % progress_every == 0:
            print(f"  minhash: {i}/{pool.n_docs}")
    return sigs


class _UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n, dtype=np.int64)

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = int(self.p[x])
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        lo, hi = (rx, ry) if rx < ry else (ry, rx)
        self.p[hi] = lo  # lowest id becomes the representative


def minhash_duplicates(pool: DocPool, n_perm: int = 64, bands: int = 16,
                       shingle: int = 5, seed: int = 0) -> np.ndarray:
    """Return dup_of[i] = representative id, or -1 if document i is kept.

    Jaccard threshold is approximately (1/bands)^(bands/n_perm); with n_perm=64
    and bands=16 (4 rows per band) that is ~0.72.
    """
    assert n_perm % bands == 0, "n_perm must divide evenly into bands"
    sigs = minhash_signatures(pool, n_perm, shingle, seed)
    rows = n_perm // bands
    uf = _UnionFind(pool.n_docs)
    for band in range(bands):
        block = sigs[:, band * rows: (band + 1) * rows]
        keys = np.ascontiguousarray(block).view(
            np.dtype((np.void, block.dtype.itemsize * rows))
        ).ravel()
        order = np.argsort(keys, kind="stable")
        skeys = keys[order]
        starts = np.flatnonzero(np.r_[True, skeys[1:] != skeys[:-1]])
        for s, e in zip(starts, np.r_[starts[1:], len(skeys)]):
            if e - s > 1:
                group = order[s:e]
                for g in group[1:]:
                    uf.union(int(group[0]), int(g))
    roots = np.array([uf.find(i) for i in range(pool.n_docs)], dtype=np.int64)
    dup_of = np.where(roots == np.arange(pool.n_docs), -1, roots)
    return dup_of.astype(np.int64)


# ---------------------------------------------------------------------------
# 4. SemDeDup
# ---------------------------------------------------------------------------


def hashing_embeddings(pool: DocPool, dim: int = 256, seed: int = 0) -> np.ndarray:
    """Cheap deterministic embeddings: signed random projection of token counts.

    Offline fallback so the dedup path is testable without downloading an
    embedding model. Use `transformer_embeddings` for real runs.
    """
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(65536, dim)).astype(np.float32) * 2 - 1
    out = np.zeros((pool.n_docs, dim), dtype=np.float32)
    for i, toks in pool.iter_docs():
        if len(toks) == 0:
            continue
        idx = (np.asarray(toks, dtype=np.int64) * 2654435761) % 65536
        out[i] = signs[idx].sum(axis=0)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-8, None)


def transformer_embeddings(pool: DocPool, model_name: str = "BAAI/bge-small-en-v1.5",
                           batch_size: int = 64, device: str = "auto",
                           max_chars: int = 2000,
                           tokenizer_name: str = "gpt2") -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer
    import tiktoken

    dev = _resolve(device)
    detok = tiktoken.get_encoding(tokenizer_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()

    out = None
    batch, ids = [], []

    def flush():
        nonlocal out
        if not batch:
            return
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=512).to(dev)
        with torch.no_grad():
            h = model(**enc).last_hidden_state[:, 0]  # CLS
            h = torch.nn.functional.normalize(h.float(), dim=-1)
        if out is None:
            out = np.zeros((pool.n_docs, h.shape[1]), dtype=np.float32)
        out[ids] = h.cpu().numpy()
        batch.clear()
        ids.clear()

    for i, toks in pool.iter_docs():
        batch.append(detok.decode([int(t) for t in toks if int(t) < 50257])[:max_chars])
        ids.append(i)
        if len(batch) >= batch_size:
            flush()
    flush()
    return out if out is not None else np.zeros((pool.n_docs, 384), dtype=np.float32)


def _kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    centroids = x[rng.choice(len(x), size=k, replace=False)].copy()
    assign = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        sims = x @ centroids.T
        new = sims.argmax(axis=1)
        if np.array_equal(new, assign):
            break
        assign = new
        for c in range(k):
            m = assign == c
            if m.any():
                v = x[m].mean(axis=0)
                n = np.linalg.norm(v)
                if n > 1e-8:
                    centroids[c] = v / n
    return assign


def semdedup_duplicates(pool: DocPool, embeddings: np.ndarray,
                        n_clusters: int = 64, eps: float = 0.05,
                        seed: int = 0) -> np.ndarray:
    """SemDeDup: cluster embeddings, drop near-identical members within clusters.

    Within each cluster, documents are visited farthest-from-centroid first (the
    standard SemDeDup choice: keep the atypical example, drop the redundant one).
    A document is dropped if its cosine similarity to an already-kept member of
    the same cluster exceeds 1 - eps.
    """
    x = embeddings.astype(np.float32)
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    assign = _kmeans(x, n_clusters, seed=seed)
    dup_of = np.full(len(x), -1, dtype=np.int64)
    thresh = 1.0 - eps

    for c in np.unique(assign):
        idx = np.flatnonzero(assign == c)
        if len(idx) < 2:
            continue
        centroid = x[idx].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-8)
        order = idx[np.argsort(x[idx] @ centroid)]  # farthest first
        kept: list[int] = []
        for i in order:
            if kept:
                sims = x[kept] @ x[i]
                j = int(np.argmax(sims))
                if sims[j] >= thresh:
                    dup_of[i] = kept[j]
                    continue
            kept.append(int(i))
    return dup_of


# ---------------------------------------------------------------------------


def _resolve(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 5. locally-trained educational classifier  (see scripts/annotate_edu.py)
# ---------------------------------------------------------------------------


def decode_docs(pool: DocPool, tokenizer_path: str, max_chars: int = 4000,
                collapse_ws: bool = True):
    """Decode pool documents back to text for the text-based signals."""
    import re
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    for i, ids in pool.iter_docs():
        text = tok.decode([int(t) for t in ids])
        if collapse_ws:
            text = re.sub(r"\s+", " ", text).strip()
        yield i, text[:max_chars]


def edu_scores_local(pool: DocPool, clf_path: str,
                     tokenizer_path: str = "corpus/tokenizer.json",
                     max_chars: int = 420, batch: int = 2048) -> np.ndarray:
    """Apply the locally-trained educational-quality regressor to the pool.

    max_chars matches the excerpt length the annotator saw -- scoring full
    documents with a model fitted on 420-char excerpts would be off-distribution.
    """
    import joblib
    bundle = joblib.load(clf_path)
    model = bundle["model"]
    print(f"[edu] classifier trained on {bundle['n_labels']} labels, "
          f"CV Spearman {bundle['cv_spearman']:.3f}")

    out = np.zeros(pool.n_docs, dtype=np.float32)
    buf_txt: list[str] = []
    buf_id: list[int] = []
    for i, text in decode_docs(pool, tokenizer_path, max_chars):
        buf_txt.append(text)
        buf_id.append(i)
        if len(buf_txt) >= batch:
            out[buf_id] = model.predict(buf_txt)
            buf_txt, buf_id = [], []
    if buf_txt:
        out[buf_id] = model.predict(buf_txt)
    return np.clip(out, 0.0, 5.0)


def lsa_embeddings(pool: DocPool, tokenizer_path: str = "corpus/tokenizer.json",
                   dim: int = 256, max_chars: int = 3000,
                   max_features: int = 60000) -> np.ndarray:
    """TF-IDF + truncated SVD (latent semantic analysis) document embeddings.

    A classical stand-in for a neural sentence encoder. It is a genuine semantic
    embedding -- documents about the same thing land near each other -- but it is
    lexical at heart, so it will miss paraphrase that a transformer encoder would
    catch. Report SemDeDup results built on it as LSA-SemDeDup, not SemDeDup.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [t for _, t in decode_docs(pool, tokenizer_path, max_chars)]
    tfidf = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3,
                            max_features=max_features, sublinear_tf=True)
    X = tfidf.fit_transform(texts)
    dim = min(dim, X.shape[1] - 1)
    svd = TruncatedSVD(n_components=dim, random_state=0)
    emb = svd.fit_transform(X).astype(np.float32)
    print(f"[lsa] {X.shape[0]}x{X.shape[1]} tfidf -> {dim}d, "
          f"{svd.explained_variance_ratio_.sum():.1%} variance explained")
    return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
