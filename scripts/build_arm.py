"""Stage 3: turn a selection policy into an arm's training shards.

    python -m scripts.build_arm --arm A2_edu_top25 --train-tokens 200000000
    python -m scripts.build_arm --arm A6_edu50_ppl50
    python -m scripts.build_arm --policy "dedup:minhash+edu_top:0.25" --name custom

Named arms come from speedrun.policy.ARMS. Every arm gets exactly the same
number of training tokens, and the val shards are hardlinked from data/_val so
identity is structural rather than merely asserted.

Each arm records which signals its policy consumed, so the analysis can charge
the right slice of the pool scoring cost against it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun import ledger
from speedrun.data import val_digest, write_manifest
from speedrun.policy import ARMS, apply_policy, materialise
from speedrun.pool import POOL_DIR, DocPool, write_shards_from_ids

VAL_DIR = Path("data/_val")

STAGE_SIGNALS = {
    "edu_top": ["edu"], "ppl_band": ["ppl"],
    "dedup:minhash": ["dup_of"], "dedup:sem": ["semdup_of"],
    "curriculum:edu": ["edu"], "curriculum:ppl": ["ppl"],
}


def signals_used(stages: list[str]) -> list[str]:
    out: list[str] = []
    for st in stages:
        for prefix, sigs in STAGE_SIGNALS.items():
            if st.startswith(prefix):
                out += [s for s in sigs if s not in out]
    return out


def link_val_into(arm_dir: Path) -> None:
    import os
    arm_dir.mkdir(parents=True, exist_ok=True)
    vals = sorted(VAL_DIR.glob("val_*.bin"))
    if not vals:
        raise SystemExit("no canonical val split -- run scripts/build_pool.py first")
    for src in vals:
        dst = arm_dir / src.name
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())


def build_one(name: str, spec: str, pool: DocPool, train_tokens: int,
              out_root: Path, seed: int, allow_repeat: bool) -> dict:
    t0 = time.perf_counter()
    sel = apply_policy(pool, spec, seed=seed)
    sel = materialise(sel, train_tokens, seed=seed, allow_repeat=allow_repeat)
    arm_dir = Path(out_root) / name
    written = write_shards_from_ids(pool, sel.ids, arm_dir, "train",
                                    max_tokens=train_tokens)
    build_seconds = time.perf_counter() - t0

    link_val_into(arm_dir)
    used = signals_used(sel.stages)
    ledger.record(name, "arm_build", build_seconds,
                  notes=f"policy={spec} signals={','.join(used) or 'none'}")

    meta = {
        "arm": name, "policy": spec, "stages": sel.stages,
        "signals_used": used,
        "train_tokens": written,
        "unique_tokens": int(sel.n_tokens / max(1, round(sel.repetitions))
                             if sel.repetitions > 1 else sel.n_tokens),
        "n_docs_selected": int(len(sel.ids)),
        "repetitions": round(sel.repetitions, 3),
        "confounded_by_repetition": sel.confounded,
        "build_seconds": round(build_seconds, 2),
        "notes": sel.notes,
    }
    (arm_dir / "arm_meta.json").write_text(json.dumps(meta, indent=2))
    write_manifest(arm_dir, extra={"arm": name, "policy": spec})

    flag = "  [CONFOUNDED >2x repetition]" if sel.confounded else ""
    print(f"[arm] {name:22s} {written/1e6:7.2f}M tok  "
          f"{len(sel.ids):7d} docs  rep {sel.repetitions:.2f}x  "
          f"{build_seconds:5.1f}s{flag}")
    for n in sel.notes:
        print(f"        {n}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default=None, help="a name from speedrun.policy.ARMS")
    p.add_argument("--all", action="store_true", help="build every named arm")
    p.add_argument("--policy", default=None, help="ad-hoc policy string")
    p.add_argument("--name", default=None, help="name for an ad-hoc policy")
    p.add_argument("--train-tokens", type=int, default=40_000_000)
    p.add_argument("--pool-dir", default=str(POOL_DIR))
    p.add_argument("--out-root", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-repeat", action="store_true")
    p.add_argument("--skip-missing", action="store_true",
                   help="skip arms whose signals have not been computed")
    args = p.parse_args()

    pool = DocPool(Path(args.pool_dir))
    available = set(pool.load_scores())
    print(f"[pool] {pool.n_docs} docs, {pool.n_tokens/1e6:.2f}M tokens, "
          f"signals {sorted(available) or 'none'}\n")

    if args.policy:
        todo = {args.name or "custom": args.policy}
    elif args.all:
        todo = dict(ARMS)
    elif args.arm:
        if args.arm not in ARMS:
            raise SystemExit(f"unknown arm '{args.arm}'. Known: {sorted(ARMS)}")
        todo = {args.arm: ARMS[args.arm]}
    else:
        raise SystemExit("pass --arm NAME, --all, or --policy SPEC")

    built, skipped = [], []
    for name, spec in todo.items():
        need = signals_used([s.strip() for s in spec.split("+")])
        missing = [s for s in need if s not in available]
        if missing:
            msg = f"[skip] {name}: needs {missing}"
            if args.skip_missing or args.all:
                print(msg)
                skipped.append((name, missing))
                continue
            raise SystemExit(msg + " -- run scripts/score_pool.py first")
        built.append(build_one(name, spec, pool, args.train_tokens,
                               Path(args.out_root), args.seed, not args.no_repeat))

    print(f"\n[done] built {len(built)} arm(s), skipped {len(skipped)}")
    if built:
        digests = {val_digest(Path(args.out_root) / m["arm"]) for m in built}
        assert len(digests) == 1, "arms disagree on the val split -- ABORT"
        print(f"[val] all arms share val digest {digests.pop()[:16]}...")


if __name__ == "__main__":
    main()
