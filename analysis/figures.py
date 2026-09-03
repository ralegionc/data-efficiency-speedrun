"""The three headline figures.

    python -m analysis.figures --all

  fig1_time_to_target   wall-clock to target loss per arm, with the baseline's
                        seed-noise band shaded. The raw result.
  fig2_cost_adjusted    the same, with selection cost added. Methods that flip
                        from win to loss are the finding most papers omit.
  fig3_scale            speedup vs model scale. Does the effect grow or vanish?

Every bar carries a direct value label: three palette slots sit below 3:1
contrast on the light surface, so identity and magnitude never rest on colour
alone. `--table` prints the same numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import results as R, style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIGDIR = Path("analysis/figures")


def _short(name: str) -> str:
    return name.replace("_", " ", 1).replace("_", "-")


# ---------------------------------------------------------------------------


def fig1_time_to_target(arms: dict[str, R.ArmResult], baseline: str,
                        out: Path) -> None:
    rows = [r for r in R.speedup_table(arms, baseline) if r["ttt"] is not None]
    if not rows:
        print("[fig1] no arm reached the target loss -- nothing to plot")
        return
    rows.sort(key=lambda r: r["ttt"])

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(rows) + 2.2))
    y = np.arange(len(rows))
    ttts = [r["ttt"] for r in rows]
    errs = [arms[r["arm"]].ttt_std() for r in rows]
    colors = [style.series(0) if r["arm"] != baseline else style.BASELINE
              for r in rows]

    ax.barh(y, ttts, xerr=errs, height=0.62, color=colors,
            error_kw=dict(ecolor=style.INK_2, lw=1.2, capsize=3), zorder=3)

    base = arms.get(baseline)
    if base and base.ttt_mean():
        bm, bs = base.ttt_mean(), base.ttt_std()
        ax.axvspan(bm - bs, bm + bs, color=style.BASELINE, alpha=0.35, zorder=1,
                   label=f"baseline ±1σ ({bs:.0f}s)")
        ax.axvline(bm, color=style.INK_2, lw=1, ls="--", zorder=2)

    pad = max(ttts) * 0.02
    for yi, r, e in zip(y, rows, errs):
        label = f"{r['ttt']:.0f}s"
        if r["speedup"]:
            label += f"  ({r['speedup']:.2f}×)"
        if r["confounded"]:
            label += "  ⚠ >2× repetition"
        # clear the error whisker, not just the bar end
        ax.text(r["ttt"] + e + pad, yi, label, va="center",
                fontsize=9, color=style.INK_2, zorder=5,
                bbox=dict(facecolor=style.SURFACE, edgecolor="none", pad=1.2))

    ax.set_yticks(y, [_short(r["arm"]) for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, (max(t + e for t, e in zip(ttts, errs))) * 1.45)
    ax.set_xlabel("training wall-clock to target loss (s, eval excluded)")
    ax.set_title("Time to target loss by data-selection arm", fontsize=12,
                 color=style.INK, loc="left", pad=12)
    ax.grid(axis="y", visible=False)
    if base and base.ttt_mean():
        ax.legend(loc="lower right", fontsize=9,
                  bbox_to_anchor=(1.0, 1.0))
    style.save(fig, out)


def fig2_cost_adjusted(arms: dict[str, R.ArmResult], baseline: str, out: Path,
                       amortised: bool = False) -> None:
    rows = [r for r in R.speedup_table(arms, baseline, amortised)
            if r["ttt"] is not None]
    if not rows:
        print("[fig2] no arm reached the target loss -- nothing to plot")
        return
    rows.sort(key=lambda r: r["ttt_plus_cost"])

    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(rows) + 2.6))
    y = np.arange(len(rows))
    h = 0.36
    train = [r["ttt"] for r in rows]
    cost = [r["cost"] for r in rows]

    ax.barh(y - h / 2 - 0.02, train, height=h, color=style.series(0),
            label="training only", zorder=3)
    ax.barh(y + h / 2 + 0.02, [t + c for t, c in zip(train, cost)], height=h,
            color=style.series(1), label="training + selection cost", zorder=3)

    base = arms.get(baseline)
    bm = base.ttt_mean() if base else None
    if bm:
        ax.axvline(bm, color=style.INK_2, lw=1, ls="--", zorder=2,
                   label="baseline training time")

    xmax = max(t + c for t, c in zip(train, cost))
    for yi, r in zip(y, rows):
        ax.text(r["ttt"] + xmax * 0.02, yi - h / 2 - 0.02,
                f"{r['ttt']:.0f}s", va="center", fontsize=8.5, color=style.INK_2,
                zorder=5, bbox=dict(facecolor=style.SURFACE, edgecolor="none",
                                    pad=1.2))
        flip = (r["speedup"] or 0) > 1.0 >= (r["speedup_adj"] or 0)
        txt = f"{r['ttt_plus_cost']:.0f}s"
        if flip:
            txt += "  ← flips to a loss"
        ax.text(r["ttt_plus_cost"] + xmax * 0.02, yi + h / 2 + 0.02, txt,
                va="center", fontsize=8.5, zorder=5,
                color=style.STATUS["critical"] if flip else style.INK_2,
                bbox=dict(facecolor=style.SURFACE, edgecolor="none", pad=1.2))

    ax.set_yticks(y, [_short(r["arm"]) for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.42)
    ax.set_xlabel("wall-clock (s)")
    kind = "amortised across the sweep" if amortised else "charged in full"
    ax.set_title(f"Selection cost {kind}: which methods still win?",
                 fontsize=12, color=style.INK, loc="left", pad=34)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
    style.save(fig, out)


def fig3_scale(arms: dict[str, R.ArmResult], baseline: str, out: Path) -> None:
    """Speedup vs model scale. Needs runs at 2+ parameter counts."""
    by_scale: dict[int, dict[str, R.ArmResult]] = {}
    for name, ar in arms.items():
        for r in ar.runs:
            n = r["n_params_non_embed"]
            by_scale.setdefault(n, {}).setdefault(
                name, R.ArmResult(arm=name, meta=ar.meta,
                                  build_seconds=ar.build_seconds,
                                  signal_cost_full=ar.signal_cost_full,
                                  signal_cost_amortised=ar.signal_cost_amortised)
            ).runs.append(r)

    scales = sorted(by_scale)
    if len(scales) < 2:
        print(f"[fig3] only one model scale present ({scales}); run the ladder "
              f"(pilot -> main -> scale check) to populate this figure")
        return

    series_names = [n for n in arms if n != baseline]
    curves: dict[str, list[tuple[int, float]]] = {}
    for n in scales:
        base = by_scale[n].get(baseline)
        bm = base.ttt_mean() if base else None
        if not bm:
            continue
        for name in series_names:
            ar = by_scale[n].get(name)
            t = ar.ttt_mean() if ar else None
            if t:
                curves.setdefault(name, []).append((n, bm / t))

    curves = {k: v for k, v in curves.items() if len(v) >= 2}
    if not curves:
        print("[fig3] no arm has target-reaching runs at 2+ scales")
        return
    if len(curves) > 8:
        keep = sorted(curves, key=lambda k: -curves[k][-1][1])[:8]
        print(f"[fig3] showing the 8 strongest arms; dropped {len(curves)-8}")
        curves = {k: curves[k] for k in keep}

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.axhline(1.0, color=style.BASELINE, lw=1.4, zorder=2)

    ends = sorted(((v[-1][1], k) for k, v in curves.items()))
    bump = {}          # nudge labels apart when two lines end close together
    last = None
    for val, name in ends:
        bump[name] = 0 if last is None or abs(val - last) > 0.12 else 11
        last = val

    for i, (name, pts) in enumerate(sorted(curves.items())):
        pts.sort()
        xs = [p[0] / 1e6 for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", color=style.series(i), label=_short(name),
                zorder=3)
        ax.annotate(f"{ys[-1]:.2f}×", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(9, bump[name]),
                    fontsize=9, color=style.INK_2, va="center")

    ax.set_xscale("log")
    ax.set_xlim(min(scales) / 1e6 * 0.8, max(scales) / 1e6 * 1.75)
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.set_xticks([s / 1e6 for s in scales])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.text(0.995, 1.0, "  baseline (no speedup)", transform=ax.get_yaxis_transform(),
            fontsize=8.5, color=style.MUTED, va="bottom", ha="right")
    ax.set_xlabel("non-embedding parameters (M, log scale)")
    ax.set_ylabel("speedup vs baseline (time-to-target)")
    ax.set_title("Does the effect grow with scale?", fontsize=12,
                 color=style.INK, loc="left", pad=34)
    ax.legend(fontsize=9, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    style.save(fig, out)


# ---------------------------------------------------------------------------


def fig4_slices(path: Path, out: Path, baseline: str = "A0_baseline") -> None:
    """Diagnostic: where did filtering help, and where did it hurt?

    Loss delta vs the baseline on three slices of the SAME held-out documents.
    A filter that looks good only on the slice it selected for did not learn
    more -- it matched a different distribution.
    """
    import json
    rows = json.loads(Path(path).read_text())
    arms = sorted({r["arm"] for r in rows})
    keys = ["val_all", "val_high", "val_low"]
    labels = {"val_all": "all held-out docs",
              "val_high": "high-education half",
              "val_low": "low-education half"}
    mean = {a: {k: float(np.mean([r[k] for r in rows if r["arm"] == a]))
                for k in keys} for a in arms}
    base = mean[baseline]
    arms = [a for a in arms if a != baseline]
    arms.sort(key=lambda a: mean[a]["val_all"] - base["val_all"])

    fig, ax = plt.subplots(figsize=(9.5, 0.75 * len(arms) + 2.8))
    y = np.arange(len(arms))
    h = 0.24
    for j, k in enumerate(keys):
        vals = [mean[a][k] - base[k] for a in arms]
        ax.barh(y + (j - 1) * (h + 0.02), vals, height=h, color=style.series(j),
                label=labels[k], zorder=3)
        for yi, v in zip(y, vals):
            ax.text(v + (0.004 if v >= 0 else -0.004), yi + (j - 1) * (h + 0.02),
                    f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right",
                    fontsize=8, color=style.INK_2, zorder=5,
                    bbox=dict(facecolor=style.SURFACE, edgecolor="none", pad=1.0))
    ax.axvline(0, color=style.BASELINE, lw=1.4, zorder=2)
    ax.set_yticks(y, [_short(a) for a in arms], fontsize=9)
    ax.invert_yaxis()
    deltas = [mean[a][k] - base[k] for a in arms for k in keys]
    span = max(deltas) - min(deltas)
    ax.set_xlim(min(deltas) - 0.22 * span, max(deltas) + 0.22 * span)
    ax.set_xlabel("validation loss delta vs random-sampling baseline "
                  "(left = better)")
    ax.set_title("Where filtering helped and where it hurt", fontsize=12,
                 color=style.INK, loc="left", pad=34)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
    style.save(fig, out)


def print_table(arms: dict[str, R.ArmResult], baseline: str,
                amortised: bool = False) -> None:
    rows = R.speedup_table(arms, baseline, amortised)
    base = arms.get(baseline)
    noise = base.loss_std() if base else 0.0

    print(f"\n{'arm':22s} {'n':>2s} {'val loss':>17s} {'TTT':>8s} "
          f"{'cost':>8s} {'TTT+cost':>9s} {'speedup':>8s} {'adj':>6s}  flags")
    print("-" * 100)
    for r in rows:
        ttt = f"{r['ttt']:.0f}" if r["ttt"] else "--"
        tpc = f"{r['ttt_plus_cost']:.0f}" if r["ttt_plus_cost"] else "--"
        sp = f"{r['speedup']:.2f}×" if r["speedup"] else "--"
        adj = f"{r['speedup_adj']:.2f}×" if r["speedup_adj"] else "--"
        flags = []
        if r["arm"] != baseline and not r["beats_noise"]:
            flags.append("within noise")
        if r["confounded"]:
            flags.append("CONFOUNDED >2× rep")
        if r["speedup"] and r["speedup_adj"] and r["speedup"] > 1 >= r["speedup_adj"]:
            flags.append("flips to a loss once cost is charged")
        print(f"{r['arm']:22s} {r['n_seeds']:2d} "
              f"{r['loss_mean']:.4f} ± {r['loss_std']:.4f} {ttt:>8s} "
              f"{r['cost']:8.0f} {tpc:>9s} {sp:>8s} {adj:>6s}  "
              f"{'; '.join(flags)}")

    if noise > 0:
        print(f"\nNoise floor ({baseline}, n={base.n_seeds}): ±1σ = {noise:.4f} "
              f"val loss. An effect must clear ~{2*noise:.4f} (2σ) to be real.")
    print(f"Selection cost basis: {'amortised across the sweep' if amortised else 'charged in full to each arm'}.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--baseline", default="A0_baseline")
    p.add_argument("--run-dir", nargs="+", default=["runs"],
                   help="one dir per model scale; fig3 needs 2+")
    p.add_argument("--data-root", default="data")
    p.add_argument("--target-loss", type=float, default=None,
                   help="recompute time-to-target from the recorded "
                        "eval curves at this loss (no rerun needed)")
    p.add_argument("--figdir", default=str(FIGDIR))
    p.add_argument("--amortised", action="store_true")
    p.add_argument("--table", action="store_true")
    p.add_argument("--slices", default="analysis/eval_slices.json",
                   help="output of scripts/eval_slices.py (diagnostic fig4)")
    p.add_argument("--scale", type=int, default=None,
                   help="non-embedding param count for fig1/fig2")
    args = p.parse_args()

    style.apply()
    arms = R.load([Path(d) for d in args.run_dir], Path(args.data_root))
    if not arms:
        raise SystemExit(f"no completed runs in {args.run_dir}")
    if args.target_loss:
        R.recompute_ttt(arms, args.target_loss)
        print(f"[analysis] TTT recomputed post-hoc at target "
              f"{args.target_loss}")
    print(f"[analysis] {len(arms)} arms, "
          f"{sum(a.n_seeds for a in arms.values())} runs")

    # fig1/fig2 describe ONE model size -- mixing scales in a bar chart is wrong.
    scale = args.scale or R.primary_scale(arms)
    single = R.filter_scale(arms, scale) if scale else arms
    if len(R.scales(arms)) > 1:
        print(f"[analysis] scales present: "
              f"{[f'{s/1e6:.1f}M' for s in R.scales(arms)]}; "
              f"fig1/fig2 use {scale/1e6:.1f}M")

    figdir = Path(args.figdir)
    if args.all or not args.table:
        fig1_time_to_target(single, args.baseline, figdir / "fig1_time_to_target.png")
        fig2_cost_adjusted(single, args.baseline, figdir / "fig2_cost_adjusted.png",
                           amortised=args.amortised)
        fig3_scale(arms, args.baseline, figdir / "fig3_scale.png")
        if Path(args.slices).exists():
            fig4_slices(Path(args.slices), figdir / "fig4_slices.png",
                        args.baseline)
    print_table(single, args.baseline, args.amortised)


if __name__ == "__main__":
    main()
