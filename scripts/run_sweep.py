"""Stage 4: run the sweep -- every arm, every seed, resume-safe.

    python -m scripts.run_sweep --config configs/pilot.yaml --seeds 0 1 2 \
                                --target-loss 3.55

Runs each (arm, seed) as its own subprocess. Completed runs are skipped, so
re-issuing the same command after a session dies picks up exactly where it left
off -- that is the intended recovery path on preemptible free-tier hardware.

Order matters: the baseline runs FIRST and with the most seeds, because every
later claim is measured against its noise band.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun.policy import ARMS


def discover_arms(data_root: Path, requested: list[str] | None) -> list[str]:
    names = requested or list(ARMS)
    built = [n for n in names if (data_root / n / "manifest.json").exists()]
    missing = [n for n in names if n not in built]
    if missing:
        print(f"[sweep] not built, skipping: {missing}")
    # baseline first: the noise floor gates everything downstream
    built.sort(key=lambda n: (not n.startswith("A0"), n))
    return built


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--baseline-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                   help="extra seeds for A0; the noise floor needs them")
    p.add_argument("--target-loss", type=float, default=None)
    p.add_argument("--data-root", default="data")
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--stop-at-target", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--time-budget-h", type=float, default=None,
                   help="stop launching new runs after this many hours")
    p.add_argument("--workers", type=int, default=1,
                   help="concurrent runs. On CPU, N single-threaded processes "
                        "beat one N-threaded process by a wide margin: torch's "
                        "intra-op parallelism scales poorly on small models "
                        "(measured 2x1 thread = 1600 tok/s vs 1x2 = 613).")
    args = p.parse_args()

    arms = discover_arms(Path(args.data_root), args.arms)
    if not arms:
        raise SystemExit("no built arms found -- run scripts/build_arm.py --all")

    plan = []
    for arm in arms:
        seeds = args.baseline_seeds if arm.startswith("A0") else args.seeds
        for s in seeds:
            plan.append((arm, s))

    done = [(a, s) for a, s in plan
            if (Path(args.run_dir) / f"{a}__seed{s}" / "result.json").exists()]
    todo = [x for x in plan if x not in done]
    print(f"[sweep] {len(plan)} runs planned | {len(done)} complete | "
          f"{len(todo)} to go\n")
    if args.dry_run:
        for a, s in todo:
            print(f"  {a} seed {s}")
        return

    def build_cmd(arm, seed):
        cmd = [sys.executable, "-m", "speedrun.train",
               "--config", args.config, "--arm", arm, "--seed", str(seed),
               "--data-dir", str(Path(args.data_root) / arm),
               "--run-dir", args.run_dir]
        if args.target_loss is not None:
            cmd += ["--target-loss", str(args.target_loss)]
        return cmd

    t0 = time.perf_counter()
    failures = []

    if args.workers > 1:
        import os
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   TORCH_NUM_THREADS="1")
        print(f"[sweep] {args.workers} concurrent single-threaded workers")
        queue = list(todo)
        running: dict = {}
        launched = 0
        while queue or running:
            while (queue and len(running) < args.workers
                   and not (args.time_budget_h
                            and (time.perf_counter()-t0)/3600 > args.time_budget_h)):
                arm, seed = queue.pop(0)
                launched += 1
                log = Path(args.run_dir) / f"{arm}__seed{seed}"
                log.mkdir(parents=True, exist_ok=True)
                fh = open(log / "stdout.log", "a")
                print(f"[{launched}/{len(todo)}] launch {arm} seed {seed}"
                      f"  ({time.perf_counter()-t0:.0f}s elapsed)")
                running[subprocess.Popen(build_cmd(arm, seed), env=env,
                                         stdout=fh, stderr=subprocess.STDOUT)] = \
                    (arm, seed, fh)
            if not running:
                break
            time.sleep(2)
            for proc in [p_ for p_ in running if p_.poll() is not None]:
                arm, seed, fh = running.pop(proc)
                fh.close()
                if proc.returncode != 0:
                    print(f"[warn] {arm} seed {seed} exited {proc.returncode}")
                    failures.append((arm, seed))
                else:
                    print(f"   done {arm} seed {seed}")
        if queue:
            print(f"[sweep] time budget reached; {len(queue)} runs remain. "
                  f"Re-run this exact command to continue.")
        todo = todo  # noqa
    else:
      for i, (arm, seed) in enumerate(todo, 1):
        if args.time_budget_h and (time.perf_counter() - t0) / 3600 > args.time_budget_h:
            print(f"[sweep] time budget reached; {len(todo)-i+1} runs remain. "
                  f"Re-run this exact command to continue.")
            break
        print(f"\n=== [{i}/{len(todo)}] {arm} seed {seed} ===")
        rc = subprocess.call(build_cmd(arm, seed))
        if rc != 0:
            print(f"[warn] {arm} seed {seed} exited {rc} -- will resume on rerun")
            failures.append((arm, seed))

    print(f"\n[sweep] finished in {(time.perf_counter()-t0)/60:.1f} min")
    if failures:
        print(f"[sweep] {len(failures)} incomplete: {failures}")
        print("[sweep] re-run the same command to resume them from checkpoint")

    results = {}
    for arm in arms:
        rs = [json.loads(f.read_text())
              for f in sorted(Path(args.run_dir).glob(f"{arm}__seed*/result.json"))]
        if rs:
            results[arm] = rs
    if results:
        print(f"\n[sweep] {sum(len(v) for v in results.values())} completed runs "
              f"across {len(results)} arms")
        print("[sweep] next: python -m analysis.figures --all")


if __name__ == "__main__":
    main()
