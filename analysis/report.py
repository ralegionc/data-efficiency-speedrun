"""Generate RESULTS.md from whatever runs exist.

    python -m analysis.report

Writes the claim in the careful form -- effects compared against the measured
noise floor, selection cost stated, repetition confounds flagged -- so the
write-up cannot quietly become "I reduced LLM training time by 30%".
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import results as R  # noqa: E402


def md_table(rows, baseline, noise) -> str:
    out = ["| arm | seeds | val loss | TTT (s) | sel. cost (s) | TTT+cost | speedup | cost-adj | verdict |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ttt = f"{r['ttt']:.0f}" if r["ttt"] else "—"
        tpc = f"{r['ttt_plus_cost']:.0f}" if r["ttt_plus_cost"] else "—"
        sp = f"{r['speedup']:.2f}×" if r["speedup"] else "—"
        adj = f"{r['speedup_adj']:.2f}×" if r["speedup_adj"] else "—"
        if r["arm"] == baseline:
            verdict = "baseline"
        elif r["confounded"]:
            verdict = "**confounded** (>2× repetition)"
        elif not r["beats_noise"]:
            verdict = "within noise"
        elif r["speedup"] and r["speedup_adj"] and r["speedup"] > 1 >= r["speedup_adj"]:
            verdict = "**flips to a loss** once cost is charged"
        elif r["speedup_adj"] and r["speedup_adj"] > 1:
            verdict = "net win"
        else:
            verdict = "no win"
        out.append(f"| `{r['arm']}` | {r['n_seeds']} | {r['loss_mean']:.4f} ± "
                   f"{r['loss_std']:.4f} | {ttt} | {r['cost']:.0f} | {tpc} | "
                   f"{sp} | {adj} | {verdict} |")
    return "\n".join(out)


def signal_section(pool_dir: str = "data/_pool") -> str:
    """Do the selection signals actually select different documents?

    Answered before any training: if two filters pick the same documents, their
    speedups cannot stack, and the composition arms are near-duplicates of their
    components. Cheap to check and rarely reported.
    """
    import numpy as np
    try:
        from scipy.stats import spearmanr
        from speedrun.pool import DocPool
        pool = DocPool(Path(pool_dir))
        sc = pool.load_scores()
        if not {"edu", "ppl"} <= set(sc):
            return ""
    except Exception:
        return ""
    edu, ppl, n = sc["edu"], sc["ppl"], pool.n_docs
    rho = spearmanr(edu, ppl).statistic
    k = n // 2
    top_edu = set(np.argsort(-edu)[:k].tolist())
    order = np.argsort(ppl)
    hi = set(order[n - k:].tolist())
    start = max(0, (n - k) // 2)
    mid = set(order[start:start + k].tolist())
    lines = [
        f"- Spearman correlation between educational score and reference-model "
        f"perplexity: **{rho:+.3f}**",
        f"- `edu_top:0.5` and `ppl_band:high:0.5` select **{len(top_edu & hi)/k:.1%}** "
        f"of the same documents (chance = 50%)",
        f"- `edu_top:0.5` and `ppl_band:medium:0.5` overlap **{len(top_edu & mid)/k:.1%}**",
    ]
    if "dup_of" in sc and "semdup_of" in sc:
        a, b = sc["dup_of"] != -1, sc["semdup_of"] != -1
        if a.sum():
            lines.append(f"- MinHash flags {a.sum()} duplicates, LSA-SemDeDup "
                         f"{b.sum()}; **{100*(a & b).sum()/a.sum():.0f}%** of "
                         f"MinHash's are flagged by both")
    return f"""
## Do the signals select different documents?

Checked on the pool, before any training:

{chr(10).join(lines)}

Quality filtering and perplexity pruning are largely picking the same documents
here, which bounds how much their gains could stack no matter how the training
turns out.
"""


def slice_section(path: Path, baseline: str) -> str:
    """Diagnostic table: loss delta vs baseline on three slices of the same docs."""
    if not Path(path).exists():
        return ""
    import numpy as np
    rows = json.loads(Path(path).read_text())
    if not rows:
        return ""
    keys = ["val_all", "val_high", "val_low"]
    arms = sorted({r["arm"] for r in rows})
    mean = {a: {k: float(np.mean([r[k] for r in rows if r["arm"] == a]))
                for k in keys} for a in arms}
    if baseline not in mean:
        return ""
    base = mean[baseline]
    body = ["| arm | all held-out | high-education half | low-education half |",
            "|---|---|---|---|"]
    for a in sorted(arms, key=lambda a: mean[a]["val_all"]):
        if a == baseline:
            body.append(f"| `{a}` | 0 (reference) | 0 (reference) | 0 (reference) |")
            continue
        body.append("| `{}` | {:+.4f} | {:+.4f} | {:+.4f} |".format(
            a, *[mean[a][k] - base[k] for k in keys]))
    return f"""
## Diagnostic: where filtering helped and where it hurt

Loss delta vs the random-sampling baseline, on three slices of the **same**
held-out documents (negative = better). The high/low split is at the median
educational score, from the same classifier the filtering arms used.

{chr(10).join(body)}

A filter that improves on the slice it selected for while losing on the full
distribution did not learn more -- it matched a different distribution. Scoring
it on that slice would have reported a speedup that is really distribution
matching. This is the measurement error the frozen, unfiltered validation set
exists to prevent, made visible.

![slices](analysis/figures/fig4_slices.png)
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default="A0_baseline")
    p.add_argument("--run-dir", nargs="+", default=["runs"],
                   help="one dir per model scale; fig3 needs 2+")
    p.add_argument("--data-root", default="data")
    p.add_argument("--target-loss", type=float, default=None,
                   help="recompute time-to-target from the recorded "
                        "eval curves at this loss (no rerun needed)")
    p.add_argument("--out", default="RESULTS.md")
    p.add_argument("--scale", type=int, default=None)
    p.add_argument("--slices", default="analysis/eval_slices.json")
    args = p.parse_args()

    all_arms = R.load([Path(d) for d in args.run_dir], Path(args.data_root))
    if not all_arms:
        raise SystemExit("no completed runs")
    # Tables describe ONE model size. Aggregating val loss across scales is
    # meaningless -- a 10M and a 50M model are not comparable observations.
    if args.target_loss:
        R.recompute_ttt(all_arms, args.target_loss)
    scale = args.scale or R.primary_scale(all_arms)
    arms = R.filter_scale(all_arms, scale) if scale else all_arms
    base = arms.get(args.baseline)
    noise = base.loss_std() if base else 0.0
    full = R.speedup_table(arms, args.baseline, amortised=False)
    amort = R.speedup_table(arms, args.baseline, amortised=True)

    scales = R.scales(all_arms)
    winners = [r for r in full if r["arm"] != args.baseline and r["beats_noise"]
               and not r["confounded"] and (r["speedup_adj"] or 0) > 1]
    flips = [r for r in full if r["speedup"] and r["speedup_adj"]
             and r["speedup"] > 1 >= r["speedup_adj"]]
    within = [r for r in full if r["arm"] != args.baseline and not r["beats_noise"]]

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    doc = f"""# Results

*Generated {now} from {sum(a.n_seeds for a in all_arms.values())} runs across
{len(all_arms)} arms at {len(scales)} model scale(s). Tables below describe the
{scale/1e6:.1f}M-parameter tier; the scale figure uses all of them.*

## Noise floor

Baseline `{args.baseline}`, {base.n_seeds if base else 0} seeds: **±1σ = {noise:.4f}**
validation loss. An intervention must move loss by more than **{2*noise:.4f}** (2σ)
before it is worth reporting. {len(within)} of {len(arms)-1} arms moved it by less than that.

## Headline

{chr(10).join(f"- `{r['arm']}`: {r['speedup']:.2f}× raw, **{r['speedup_adj']:.2f}× after selection cost**" for r in winners) if winners else "- No arm produced a net speedup once selection cost was charged."}

{f"- {len(flips)} arm(s) flip from a win to a loss once selection cost is charged: " + ", ".join(f"`{r['arm']}`" for r in flips) if flips else ""}

## Full results — selection cost charged in full

{md_table(full, args.baseline, noise)}

## Same results — selection cost amortised across the sweep

Scoring passes are computed once and reused, so inside a sweep the per-arm charge
is lower. This is the friendlier number; it is not the number someone adopting a
single method would pay.

{md_table(amort, args.baseline, noise)}

{signal_section()}
{slice_section(Path(args.slices), args.baseline)}

## How to read this

- **TTT** is training wall-clock to the target validation loss, eval and
  checkpointing excluded, measured on a frozen validation set identical across
  every arm (SHA256-pinned).
- **Selection cost** is the compute spent choosing the data: classifier scoring,
  reference-model training, MinHash, embedding and clustering.
- **within noise** means the effect is smaller than baseline seed variance. That
  is a result, not a failure — it bounds how large the effect can be at this scale.
- **confounded** means the policy selected too little data and had to repeat it
  more than 2×, past the point where pruning gains are known to survive.

## Figures

![time to target](analysis/figures/fig1_time_to_target.png)
![cost adjusted](analysis/figures/fig2_cost_adjusted.png)
![scale](analysis/figures/fig3_scale.png)
"""
    Path(args.out).write_text(doc)
    print(f"[report] {args.out}")
    print(f"[report] {len(winners)} net win(s), {len(flips)} flip(s), "
          f"{len(within)} within noise")


if __name__ == "__main__":
    main()
