"""Stage 1: download and tokenize ONCE, into a val split and a document pool.

    python -m scripts.build_pool --source fineweb --pool-tokens 800000000 \
                                 --val-tokens 4000000

Held-out documents are chosen by index (1 in HOLDOUT_EVERY) so the split is
contamination-proof under streaming: the val pass and the pool pass walk the
same stream and take disjoint documents. The val shards are written once, their
SHA256 pinned to configs/val_pin.txt, and hardlinked into every arm thereafter.

Pool sizing: to end up with T training tokens at retention k, you need ~T/k pool
tokens. 200M at k=0.25 -> 800M pool tokens (1.6GB as uint16).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun.data import DTYPE, val_digest, shard_paths, write_shard
from speedrun.pool import POOL_DIR, PoolWriter

VAL_DIR = Path("data/_val")
HOLDOUT_EVERY = 200  # default; override with --holdout-every


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------


def stream_fineweb(name: str = "sample-10BT"):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb", name=name, split="train",
                      streaming=True)
    for row in ds:
        yield row["text"]


def stream_jsonl(path: str, limit: int | None = None, seed: int = 0,
                 max_chars: int | None = None):
    """Stream a jsonl corpus (one {"text": ...} per line) in shuffled order.

    Shuffling matters: PyPI's index is alphabetical, so unshuffled the val
    holdout (every 200th document) would over-represent whatever prefix the
    fetch happened to cover.
    """
    import random as _r
    lines = Path(path).read_text(errors="replace").splitlines()
    _r.Random(seed).shuffle(lines)
    if limit:
        lines = lines[:limit]
    for line in lines:
        try:
            text = json.loads(line)["text"]
        except Exception:
            continue
        # A handful of auto-generated packages ship megabyte-scale descriptions;
        # uncapped, one document can be several percent of the whole pool.
        yield text[:max_chars] if max_chars else text


def stream_synthetic(seed: int = 0, n_docs: int = 200_000, vocab: int = 256,
                     n_topics: int = 8):
    """Offline stand-in with structure the selection signals can actually see.

    Documents are drawn from one of `n_topics` order-1 Markov chains of differing
    entropy, so reference-model perplexity varies meaningfully across documents.
    Roughly 4% of documents are near-duplicates of an earlier one, giving the
    dedup path something real to find.
    """
    rng = np.random.default_rng(seed)
    chains = []
    for t in range(n_topics):
        conc = 0.5 + 4.0 * (t / max(1, n_topics - 1))  # low t = high entropy
        logits = rng.normal(0, conc, size=(vocab, vocab))
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        chains.append(p.cumsum(axis=1))

    recent: list[np.ndarray] = []
    for i in range(n_docs):
        if recent and rng.random() < 0.04:
            base = recent[rng.integers(len(recent))].copy()
            n_edit = max(1, len(base) // 50)  # ~2% edits => near-duplicate
            pos = rng.integers(0, len(base), size=n_edit)
            base[pos] = rng.integers(0, vocab, size=n_edit)
            yield base
            continue
        cum = chains[int(rng.integers(n_topics))]
        length = int(rng.integers(150, 500))
        toks = np.empty(length, dtype=np.int64)
        cur = int(rng.integers(vocab))
        for j in range(length):
            toks[j] = cur
            cur = int(np.searchsorted(cum[cur], rng.random()))
        if len(recent) < 400:
            recent.append(toks)
        yield toks


# ---------------------------------------------------------------------------


def encode(doc, tokenizer, eot: int) -> np.ndarray:
    if isinstance(doc, np.ndarray):
        return np.concatenate([doc, [eot]]).astype(DTYPE)
    ids = tokenizer.encode_ordinary(doc)
    ids.append(eot)
    return np.array(ids, dtype=DTYPE)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="synthetic",
                   choices=["fineweb", "synthetic", "jsonl"])
    p.add_argument("--jsonl", default="corpus/pypi.jsonl")
    p.add_argument("--tokenizer", default="corpus/tokenizer.json",
                   help="a tokenizers-library JSON file (for --source jsonl)")
    p.add_argument("--fineweb-name", default="sample-10BT")
    p.add_argument("--synthetic-docs", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pool-tokens", type=int, default=40_000_000)
    p.add_argument("--val-tokens", type=int, default=4_000_000)
    p.add_argument("--pool-dir", default=str(POOL_DIR))
    p.add_argument("--holdout-every", type=int, default=HOLDOUT_EVERY,
                   help="1 doc in N is reserved for validation. Lower it "
                        "for small corpora: a val split built from only a "
                        "few dozen documents inherits their idiosyncrasies.")
    p.add_argument("--max-doc-chars", type=int, default=0,
                   help="truncate very long documents (0 = no cap)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    globals()["HOLDOUT_EVERY"] = args.holdout_every

    pool_dir = Path(args.pool_dir)
    if (pool_dir / "offsets.npy").exists() and not args.force:
        raise SystemExit(f"{pool_dir} already built. Pass --force to rebuild "
                         f"(this invalidates every arm derived from it).")
    if shard_paths(VAL_DIR, "val") and not args.force:
        raise SystemExit(
            f"{VAL_DIR} already has val shards. Rebuilding them invalidates "
            f"every result you have. Pass --force only if you mean it."
        )

    if args.source == "synthetic":
        tokenizer, eot = None, 255
        docs = stream_synthetic(seed=args.seed, n_docs=args.synthetic_docs)
    elif args.source == "jsonl":
        from tokenizers import Tokenizer as _Tok
        hf = _Tok.from_file(args.tokenizer)
        eot = hf.token_to_id("<|endoftext|>")
        assert eot is not None, "tokenizer needs an <|endoftext|> special token"

        class _Wrap:
            def encode_ordinary(self, text):
                return hf.encode(text).ids
        tokenizer = _Wrap()
        docs = stream_jsonl(args.jsonl, seed=args.seed,
                            max_chars=args.max_doc_chars or None)
        print(f"[tok] {args.tokenizer} vocab={hf.get_vocab_size()} eot={eot}")
    else:
        import tiktoken
        tokenizer = tiktoken.get_encoding("gpt2")
        eot = tokenizer._special_tokens["<|endoftext|>"]
        docs = stream_fineweb(args.fineweb_name)

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    for old in VAL_DIR.glob("val_*.bin"):
        old.unlink()
    writer = PoolWriter(pool_dir)

    val_buf: list[np.ndarray] = []
    val_tokens = 0
    pool_tokens = 0
    for i, doc in enumerate(docs):
        arr = encode(doc, tokenizer, eot)
        if i % HOLDOUT_EVERY == 0:
            if val_tokens < args.val_tokens:
                val_buf.append(arr)
                val_tokens += len(arr)
            continue  # held-out documents NEVER enter the pool
        if pool_tokens < args.pool_tokens:
            writer.add(arr)
            pool_tokens += len(arr)
        if val_tokens >= args.val_tokens and pool_tokens >= args.pool_tokens:
            break
        if i and i % 20000 == 0:
            print(f"  {i} docs | pool {pool_tokens/1e6:.1f}M | "
                  f"val {val_tokens/1e6:.2f}M")

    write_shard(VAL_DIR / "val_00000.bin", np.concatenate(val_buf)[:args.val_tokens])
    stats = writer.close()

    digest = val_digest(VAL_DIR)
    Path("configs").mkdir(exist_ok=True)
    Path("configs/val_pin.txt").write_text(digest + "\n")

    print(f"\n[pool] {stats.n_docs} docs, {stats.n_tokens/1e6:.2f}M tokens -> {pool_dir}")
    print(f"[val]  {min(val_tokens, args.val_tokens)/1e6:.2f}M tokens -> {VAL_DIR}")
    print(f"[val]  pinned {digest[:16]}... -> configs/val_pin.txt")
    print("[val]  COMMIT configs/val_pin.txt NOW -- it anchors every comparison.")


if __name__ == "__main__":
    main()
