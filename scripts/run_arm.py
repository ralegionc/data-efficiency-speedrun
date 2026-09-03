"""Multi-seed launcher.

Each seed runs as its own subprocess so that a crash or a preemption takes down
one run, not the sweep. Re-running this command resumes every incomplete seed
from its checkpoint -- that is the intended recovery path after a session dies.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--target-loss", type=float, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    data_dir = args.data_dir or f"data/{args.arm}"
    results = []

    for seed in args.seeds:
        run_dir = Path(args.run_dir) / f"{args.arm}__seed{seed}"
        if (run_dir / "result.json").exists():
            print(f"[skip] {run_dir.name} already complete")
            results.append(json.loads((run_dir / "result.json").read_text()))
            continue

        cmd = [
            sys.executable, "-m", "speedrun.train",
            "--config", args.config,
            "--arm", args.arm,
            "--seed", str(seed),
            "--data-dir", data_dir,
            "--run-dir", args.run_dir,
        ]
        if args.target_loss is not None:
            cmd += ["--target-loss", str(args.target_loss)]

        print(f"\n=== {args.arm} seed {seed} ===\n{' '.join(cmd)}")
        if args.dry_run:
            continue
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[warn] seed {seed} exited {rc} -- rerun this command to "
                  f"resume it from its checkpoint")
            continue
        results.append(json.loads((run_dir / "result.json").read_text()))

    if results:
        losses = [r["final_val_loss"] for r in results]
        print(f"\n=== {args.arm}: {len(results)} seeds ===")
        print(f"final val loss: {sum(losses)/len(losses):.4f} "
              f"(min {min(losses):.4f}, max {max(losses):.4f}, "
              f"spread {max(losses)-min(losses):.4f})")
        ttts = [r["ttt"]["train_seconds"] for r in results if r.get("ttt")]
        if ttts:
            print(f"time-to-target: {sum(ttts)/len(ttts):.1f}s "
                  f"(min {min(ttts):.1f}, max {max(ttts):.1f})")


if __name__ == "__main__":
    main()
