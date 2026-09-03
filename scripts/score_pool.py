"""Stage 2: compute every selection signal over the pool, once.

    python -m scripts.score_pool --signals edu ppl dedup semdedup \
                                 --ref-ckpt runs/_reference/ckpt.pt

Each signal is timed and written to the ledger under `pool:<signal>`, which is
where the "selection cost" in the headline result comes from. Score once, reuse
for every arm -- the cost is then amortised across the sweep, and the analysis
reports both the raw and the amortised charge.

Signals land in data/_pool/scores.npz:
    edu        float32   educational-quality score (0-5)
    ppl        float32   mean NLL under the reference model
    dup_of     int64     MinHash representative, -1 if kept
    semdup_of  int64     SemDeDup representative, -1 if kept
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun import ledger, scoring
from speedrun.pool import POOL_DIR, DocPool

ALL_SIGNALS = ["edu", "ppl", "dedup", "semdedup"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--signals", nargs="+", default=ALL_SIGNALS,
                   choices=ALL_SIGNALS + ["all"])
    p.add_argument("--pool-dir", default=str(POOL_DIR))
    p.add_argument("--device", default="auto")
    p.add_argument("--ref-ckpt", default="runs/_reference/ckpt.pt")
    p.add_argument("--edu-model", default="HuggingFaceFW/fineweb-edu-classifier")
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--offline-embeddings", action="store_true",
                   help="use hashing embeddings instead of a downloaded model")
    p.add_argument("--synthetic-edu", action="store_true",
                   help="derive a proxy edu score offline (smoke tests only)")
    p.add_argument("--edu-local", default=None,
                   help="path to a classifier from scripts/annotate_edu.py fit")
    p.add_argument("--tokenizer", default="corpus/tokenizer.json")
    p.add_argument("--embeddings", default="transformer",
                   choices=["transformer", "lsa", "hashing"])
    p.add_argument("--minhash-perm", type=int, default=64)
    p.add_argument("--minhash-bands", type=int, default=16)
    p.add_argument("--sem-clusters", type=int, default=64)
    p.add_argument("--sem-eps", type=float, default=0.05)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    signals = ALL_SIGNALS if "all" in args.signals else args.signals
    pool = DocPool(Path(args.pool_dir))
    have = pool.load_scores()
    print(f"[pool] {pool.n_docs} docs, {pool.n_tokens/1e6:.2f}M tokens")
    print(f"[pool] existing signals: {sorted(have) or 'none'}")

    if "edu" in signals and ("edu" not in have or args.force):
        with ledger.timed("_pool", "score:edu", device=args.device):
            if args.synthetic_edu:
                # Offline proxy: type-token ratio, a crude readability stand-in.
                # Real runs use the FineWeb-Edu classifier.
                vals = np.zeros(pool.n_docs, dtype=np.float32)
                for i, toks in pool.iter_docs():
                    vals[i] = len(np.unique(toks)) / max(1, len(toks))
                vals = 5.0 * (vals - vals.min()) / max(1e-8, float(np.ptp(vals)))
            elif args.edu_local:
                vals = scoring.edu_scores_local(pool, args.edu_local,
                                                args.tokenizer)
            else:
                vals = scoring.edu_scores(pool, args.edu_model, device=args.device)
        pool.save_scores(edu=vals)
        print(f"[edu] mean {vals.mean():.3f}, p10 {np.percentile(vals,10):.3f}, "
              f"p90 {np.percentile(vals,90):.3f}")

    if "ppl" in signals and ("ppl" not in have or args.force):
        ckpt = Path(args.ref_ckpt)
        if not ckpt.exists():
            raise SystemExit(
                f"no reference checkpoint at {ckpt}. Run:\n"
                f"  python -m scripts.train_reference --pool-dir {args.pool_dir}"
            )
        with ledger.timed("_pool", "score:ppl", device=args.device,
                          notes=f"ref={ckpt}"):
            vals = scoring.perplexity_scores(pool, ckpt, device=args.device)
        pool.save_scores(ppl=vals)
        print(f"[ppl] mean {vals.mean():.3f}, p10 {np.percentile(vals,10):.3f}, "
              f"p90 {np.percentile(vals,90):.3f}")

    if "dedup" in signals and ("dup_of" not in have or args.force):
        with ledger.timed("_pool", "score:minhash", device="cpu"):
            dup = scoring.minhash_duplicates(pool, n_perm=args.minhash_perm,
                                             bands=args.minhash_bands)
        pool.save_scores(dup_of=dup)
        n = int((dup != -1).sum())
        print(f"[minhash] {n}/{pool.n_docs} near-duplicates "
              f"({100*n/pool.n_docs:.1f}%)")

    if "semdedup" in signals and ("semdup_of" not in have or args.force):
        with ledger.timed("_pool", "score:semdedup", device=args.device):
            mode = "hashing" if args.offline_embeddings else args.embeddings
            if mode == "hashing":
                emb = scoring.hashing_embeddings(pool)
            elif mode == "lsa":
                emb = scoring.lsa_embeddings(pool, args.tokenizer)
            else:
                emb = scoring.transformer_embeddings(pool, args.embed_model,
                                                     device=args.device)
            dup = scoring.semdedup_duplicates(pool, emb,
                                              n_clusters=args.sem_clusters,
                                              eps=args.sem_eps)
        pool.save_scores(semdup_of=dup)
        n = int((dup != -1).sum())
        print(f"[semdedup] {n}/{pool.n_docs} semantic duplicates "
              f"({100*n/pool.n_docs:.1f}%)")

    print(f"\n[scores] stored: {sorted(pool.load_scores())}")
    print(f"[ledger] pool scoring cost so far: "
          f"{ledger.total_for_arm('_pool'):.1f}s")


if __name__ == "__main__":
    main()
