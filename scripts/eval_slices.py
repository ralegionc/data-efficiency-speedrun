"""Diagnostic: evaluate every trained arm on SLICES of the held-out distribution.

    python -m scripts.eval_slices --run-dir runs --tokenizer corpus/tokenizer.json

The pinned validation set is the real, unfiltered distribution -- that is the
whole point of it. But when filtering arms lose on that set, the obvious question
is whether they lost because they learned less, or because they learned a
different distribution. This answers it by rebuilding the held-out documents
(deterministically, from the same corpus, stream seed and holdout rule), scoring
them with the same educational classifier, and re-evaluating every arm on:

    val_all   every held-out document           (identical to the pinned set)
    val_high  the top half by educational score
    val_low   the bottom half

If filtering arms lose on val_all but win on val_high, they did not fail -- they
optimised for a different target, and evaluating them on the filtered slice
would have shown a "speedup" that is really just distribution matching. This is
exactly the measurement error the frozen val set exists to prevent, made visible.

These slices are DIAGNOSTIC. They are not the study's metric and no headline
number is computed from them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_pool import stream_jsonl
from speedrun.model import GPT, GPTConfig


def build_holdout_docs(jsonl: str, tokenizer_path: str, holdout_every: int,
                       max_doc_chars: int, val_tokens: int, seed: int):
    """Regenerate the exact held-out documents, keeping them separate."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    eot = tok.token_to_id("<|endoftext|>")
    docs, texts, total = [], [], 0
    for i, text in enumerate(stream_jsonl(jsonl, seed=seed,
                                          max_chars=max_doc_chars or None)):
        if i % holdout_every:
            continue
        ids = tok.encode(text).ids + [eot]
        docs.append(np.array(ids, dtype=np.uint16))
        texts.append(text)
        total += len(ids)
        if total >= val_tokens:
            break
    return docs, texts


@torch.no_grad()
def eval_stream(model, tokens: np.ndarray, seq_len: int, batch: int = 8,
                max_batches: int = 200) -> float:
    n = len(tokens) // (seq_len + 1)
    n = min(n, batch * max_batches)
    if n == 0:
        return float("nan")
    win = tokens[: n * (seq_len + 1)].reshape(n, seq_len + 1).astype(np.int64)
    losses = []
    for s in range(0, n, batch):
        b = torch.from_numpy(win[s: s + batch])
        _, loss = model(b[:, :-1], b[:, 1:])
        losses.append(loss.item() * len(b))
    return float(sum(losses) / n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--jsonl", default="corpus/pypi.jsonl")
    p.add_argument("--tokenizer", default="corpus/tokenizer.json")
    p.add_argument("--edu-clf", default="corpus/edu_clf.joblib")
    p.add_argument("--holdout-every", type=int, default=30)
    p.add_argument("--max-doc-chars", type=int, default=50000)
    p.add_argument("--val-tokens", type=int, default=700000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="analysis/eval_slices.json")
    args = p.parse_args()

    import joblib
    import re
    docs, texts = build_holdout_docs(args.jsonl, args.tokenizer,
                                     args.holdout_every, args.max_doc_chars,
                                     args.val_tokens, args.seed)
    clf = joblib.load(args.edu_clf)["model"]
    excerpts = [re.sub(r"\s+", " ", t).strip()[:420] for t in texts]
    edu = np.clip(clf.predict(excerpts), 0, 5)
    med = float(np.median(edu))
    slices = {
        "val_all": np.concatenate(docs),
        "val_high": np.concatenate([d for d, e in zip(docs, edu) if e >= med]),
        "val_low": np.concatenate([d for d, e in zip(docs, edu) if e < med]),
    }
    print(f"[slices] {len(docs)} held-out docs | edu median {med:.2f}")
    for k, v in slices.items():
        print(f"  {k:9s} {len(v)/1000:7.1f}k tokens")

    # sanity: the reconstructed val_all must match the pinned shard byte for byte
    pinned = Path("data/_val/val_00000.bin")
    if pinned.exists():
        want = np.fromfile(pinned, dtype=np.uint16)
        got = slices["val_all"][: len(want)]
        ok = np.array_equal(want, got)
        print(f"[slices] reconstruction matches the pinned val shard: {ok}")
        if not ok:
            print("[slices] WARNING: reconstruction differs -- the slice results "
                  "are not comparable to the pinned metric. Check corpus, seed, "
                  "holdout-every and max-doc-chars.")

    rows = []
    for res in sorted(Path(args.run_dir).glob("*__seed*/result.json")):
        r = json.loads(res.read_text())
        if r["arm"].startswith("_"):
            continue
        ck = res.parent / "ckpt.pt"
        if not ck.exists():
            continue
        c = r["config"]
        model = GPT(GPTConfig(vocab_size=c["vocab_size"], n_layer=c["n_layer"],
                              n_head=c["n_head"], n_embd=c["n_embd"],
                              seq_len=c["seq_len"]))
        model.load_state_dict(torch.load(ck, map_location="cpu",
                                         weights_only=False)["model"])
        model.eval()
        row = {"arm": r["arm"], "seed": r["seed"]}
        for k, v in slices.items():
            row[k] = round(eval_stream(model, v, c["seq_len"]), 4)
        rows.append(row)
        print(f"  {row['arm']:20s} s{row['seed']} "
              f"all {row['val_all']:.4f}  high {row['val_high']:.4f}  "
              f"low {row['val_low']:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))

    print(f"\n{'arm':20s} {'val_all':>9s} {'val_high':>9s} {'val_low':>9s} "
          f"{'high-low':>9s}")
    print("-" * 62)
    arms = sorted({r["arm"] for r in rows})
    base = None
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        m = {k: float(np.mean([r[k] for r in rs])) for k in slices}
        if a.startswith("A0"):
            base = m
        print(f"{a:20s} {m['val_all']:9.4f} {m['val_high']:9.4f} "
              f"{m['val_low']:9.4f} {m['val_high']-m['val_low']:+9.4f}")
    if base:
        print(f"\nDelta vs baseline (negative = better than random sampling):")
        print(f"{'arm':20s} {'val_all':>9s} {'val_high':>9s} {'val_low':>9s}")
        print("-" * 52)
        for a in arms:
            rs = [r for r in rows if r["arm"] == a]
            m = {k: float(np.mean([r[k] for r in rs])) for k in slices}
            print(f"{a:20s} {m['val_all']-base['val_all']:+9.4f} "
                  f"{m['val_high']-base['val_high']:+9.4f} "
                  f"{m['val_low']-base['val_low']:+9.4f}")
    print(f"\n[slices] -> {args.out}")


if __name__ == "__main__":
    main()
