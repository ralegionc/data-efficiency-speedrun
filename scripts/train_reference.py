"""Train the small reference model used for perplexity-based pruning.

    python -m scripts.train_reference --tokens 20000000

Ankner et al. prune with a 125M reference for 1B-3B final models -- a ~30x
parameter ratio. At our scale the equivalent is a ~2-5M reference for a 20-50M
final model, which is what the defaults here target.

This training run is a REAL selection cost. It is recorded to the ledger under
`_pool/reference_training` and charged against every arm whose policy consumes
the `ppl` signal.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun import ledger
from speedrun.pool import POOL_DIR, DocPool, write_shards_from_ids
from speedrun.train import TrainConfig, train

REF_DIR = Path("data/_reference")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-dir", default=str(POOL_DIR))
    p.add_argument("--tokens", type=int, default=20_000_000)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=50304)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    pool = DocPool(Path(args.pool_dir))
    rng = np.random.default_rng(args.seed)
    ids = rng.permutation(pool.n_docs)

    t0 = time.perf_counter()
    n = write_shards_from_ids(pool, ids, REF_DIR, "train", max_tokens=args.tokens)
    print(f"[ref] {n/1e6:.2f}M tokens of random pool data -> {REF_DIR}")

    # The reference model is scored on the same frozen val set as everything else.
    import os
    for src in sorted(Path("data/_val").glob("val_*.bin")):
        dst = REF_DIR / src.name
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())

    cfg = TrainConfig(
        arm="_reference", seed=args.seed, run_dir=args.run_dir,
        data_dir=str(REF_DIR), n_layer=args.n_layer, n_head=args.n_head,
        n_embd=args.n_embd, seq_len=args.seq_len, vocab_size=args.vocab_size,
        batch_size=args.batch_size, total_tokens=args.tokens,
        eval_interval=200, eval_batches=20, device=args.device, amp=args.amp,
    )
    result = train(cfg)
    elapsed = time.perf_counter() - t0

    ledger.record("_pool", "reference_training", elapsed, device=result["device"],
                  notes=f"{result['n_params_non_embed']/1e6:.1f}M params, "
                        f"{args.tokens/1e6:.0f}M tokens")

    src_ckpt = Path(args.run_dir) / f"_reference__seed{args.seed}" / "ckpt.pt"
    dst_ckpt = Path(args.run_dir) / "_reference" / "ckpt.pt"
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    dst_ckpt.write_bytes(src_ckpt.read_bytes())

    print(f"\n[ref] {result['n_params_non_embed']/1e6:.2f}M params, "
          f"val {result['final_val_loss']:.4f}, {elapsed:.1f}s charged to the ledger")
    print(f"[ref] checkpoint -> {dst_ckpt}")
    print(f"[ref] now: python -m scripts.score_pool --signals ppl "
          f"--ref-ckpt {dst_ckpt}")


if __name__ == "__main__":
    main()
