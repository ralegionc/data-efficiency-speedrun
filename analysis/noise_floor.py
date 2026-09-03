"""Figure 0: the noise floor. Run this before you believe any result.

    python -m analysis.noise_floor --arms A0_baseline A2_edu_top25

Publishing your own run-to-run variance first, and shading it behind every later
comparison, is what separates a measurement from a plausible-looking bar chart.
At these scales seed noise is typically 0.01-0.03 val loss; an intervention that
moves loss by less than the band printed here has measured nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import results as R, style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def plot(arms: dict[str, R.ArmResult], baseline: str, out: Path,
         target: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (name, ar) in enumerate(sorted(arms.items())):
        curves = [np.array(r["eval_history"], float) for r in ar.runs
                  if r.get("eval_history")]
        if not curves:
            continue
        c = style.series(i)
        for cur in curves:  # individual seeds, faint
            ax.plot(cur[:, 0], cur[:, 1], color=c, alpha=0.22, lw=1, zorder=2)
        n = min(len(x) for x in curves)
        stack = np.stack([x[:n] for x in curves])
        t = stack[:, :, 0].mean(axis=0)
        m = stack[:, :, 1].mean(axis=0)
        s = stack[:, :, 1].std(axis=0)
        ax.plot(t, m, color=c, lw=2, zorder=4, label=f"{name} (n={len(curves)})")
        if name == baseline:
            ax.fill_between(t, m - s, m + s, color=c, alpha=0.20, zorder=1,
                            label=f"{name} ±1σ — the noise floor")
        ax.annotate(f"{m[-1]:.3f}", (t[-1], m[-1]), textcoords="offset points",
                    xytext=(7, 0), fontsize=9, color=style.INK_2, va="center")

    if target:
        ax.axhline(target, color=style.INK_2, lw=1, ls="--", zorder=3)
        ax.text(0, target, f" target {target}", fontsize=9, color=style.INK_2,
                va="bottom")

    ax.set_xlabel("training wall-clock (s, eval excluded)")
    ax.set_ylabel("validation loss (frozen val set)")
    ax.set_title("Convergence with seed variance", fontsize=12, color=style.INK,
                 loc="left", pad=12)
    ax.legend(fontsize=9)
    style.save(fig, out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--baseline", default="A0_baseline")
    p.add_argument("--run-dir", nargs="+", default=["runs"],
                   help="one dir per model scale; fig3 needs 2+")
    p.add_argument("--data-root", default="data")
    p.add_argument("--target-loss", type=float, default=None,
                   help="recompute time-to-target from the recorded "
                        "eval curves at this loss (no rerun needed)")
    p.add_argument("--target", type=float, default=None)
    p.add_argument("--out", default="analysis/figures/fig0_noise_floor.png")
    args = p.parse_args()

    style.apply()
    arms = R.load([Path(d) for d in args.run_dir], Path(args.data_root))
    if args.arms:
        arms = {k: v for k, v in arms.items() if k in args.arms}
    if not arms:
        raise SystemExit(f"no completed runs in {args.run_dir}")
    if len(arms) > 8:
        keep = sorted(arms)[:8]
        print(f"[fig0] 8-slot palette: showing {keep}")
        arms = {k: arms[k] for k in keep}

    if args.target_loss:
        R.recompute_ttt(arms, args.target_loss)
    base = arms.get(args.baseline)
    print(f"\n{'arm':24s} {'n':>3s} {'val loss':>18s} {'spread':>8s} {'TTT':>9s}")
    print("-" * 70)
    for name, ar in sorted(arms.items()):
        ttt = f"{ar.ttt_mean():.1f}" if ar.ttt_mean() else "--"
        spread = ar.losses.max() - ar.losses.min() if ar.n_seeds else 0
        print(f"{name:24s} {ar.n_seeds:3d} {ar.loss_mean():.4f} ± "
              f"{ar.loss_std():.4f} {spread:8.4f} {ttt:>9s}")

    if base and base.n_seeds > 1:
        print(f"\nNOISE FLOOR ({args.baseline}, n={base.n_seeds}): "
              f"±1σ = {base.loss_std():.4f}")
        print(f"An effect must exceed ~{2*base.loss_std():.4f} val loss (2σ) to "
              f"be worth reporting. Anything smaller is seed noise.")
        if base.n_seeds < 3:
            print("WARNING: fewer than 3 seeds — the noise estimate is itself noise.")

    plot(arms, args.baseline, Path(args.out), args.target)


if __name__ == "__main__":
    main()
