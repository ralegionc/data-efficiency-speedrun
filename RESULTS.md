# Results

*Generated 2026-08-23 from 37 runs across
8 arms at 2 model scale(s). Tables below describe the
0.9M-parameter tier; the scale figure uses all of them.*

## Noise floor

Baseline `A0_baseline`, 5 seeds: **±1σ = 0.0197**
validation loss. An intervention must move loss by more than **0.0393** (2σ)
before it is worth reporting. 0 of 7 arms moved it by less than that.

## Headline

- No arm produced a net speedup once selection cost was charged.



## Full results — selection cost charged in full

| arm | seeds | val loss | TTT (s) | sel. cost (s) | TTT+cost | speedup | cost-adj | verdict |
|---|---|---|---|---|---|---|---|---|
| `A0_baseline` | 5 | 5.1449 ± 0.0197 | 147 | 0 | 147 | 1.00× | 1.00× | baseline |
| `A1_dedup_minhash` | 3 | 5.3902 ± 0.0012 | 199 | 19 | 218 | 0.74× | 0.67× | no win |
| `A4_curr_edu_asc` | 3 | 5.4329 ± 0.0097 | 202 | 17 | 219 | 0.73× | 0.67× | no win |
| `A2_edu_top25` | 3 | 5.4621 ± 0.0143 | 215 | 17 | 232 | 0.68× | 0.63× | no win |
| `A2_edu_top50` | 3 | 5.4686 ± 0.0043 | 217 | 17 | 234 | 0.68× | 0.63× | no win |
| `A3_ppl_medium` | 3 | 5.2729 ± 0.0007 | 163 | 905 | 1068 | 0.90× | 0.14× | no win |
| `A3_ppl_high` | 3 | 5.4709 ± 0.0091 | 219 | 905 | 1124 | 0.67× | 0.13× | no win |
| `A6_edu50_ppl50` | 3 | 5.4970 ± 0.0280 | 216 | 922 | 1138 | 0.68× | 0.13× | no win |

## Same results — selection cost amortised across the sweep

Scoring passes are computed once and reused, so inside a sweep the per-arm charge
is lower. This is the friendlier number; it is not the number someone adopting a
single method would pay.

| arm | seeds | val loss | TTT (s) | sel. cost (s) | TTT+cost | speedup | cost-adj | verdict |
|---|---|---|---|---|---|---|---|---|
| `A0_baseline` | 5 | 5.1449 ± 0.0197 | 147 | 0 | 147 | 1.00× | 1.00× | baseline |
| `A4_curr_edu_asc` | 3 | 5.4329 ± 0.0097 | 202 | 4 | 206 | 0.73× | 0.71× | no win |
| `A1_dedup_minhash` | 3 | 5.3902 ± 0.0012 | 199 | 19 | 218 | 0.74× | 0.67× | no win |
| `A2_edu_top25` | 3 | 5.4621 ± 0.0143 | 215 | 4 | 220 | 0.68× | 0.67× | no win |
| `A2_edu_top50` | 3 | 5.4686 ± 0.0043 | 217 | 4 | 221 | 0.68× | 0.66× | no win |
| `A3_ppl_medium` | 3 | 5.2729 ± 0.0007 | 163 | 302 | 465 | 0.90× | 0.32× | no win |
| `A3_ppl_high` | 3 | 5.4709 ± 0.0091 | 219 | 302 | 520 | 0.67× | 0.28× | no win |
| `A6_edu50_ppl50` | 3 | 5.4970 ± 0.0280 | 216 | 306 | 522 | 0.68× | 0.28× | no win |


## Do the signals select different documents?

Checked on the pool, before any training:

- Spearman correlation between educational score and reference-model perplexity: **+0.687**
- `edu_top:0.5` and `ppl_band:high:0.5` select **75.6%** of the same documents (chance = 50%)
- `edu_top:0.5` and `ppl_band:medium:0.5` overlap **57.7%**
- MinHash flags 694 duplicates, LSA-SemDeDup 691; **72%** of MinHash's are flagged by both

Quality filtering and perplexity pruning are largely picking the same documents
here, which bounds how much their gains could stack no matter how the training
turns out.


## Diagnostic: where filtering helped and where it hurt

Loss delta vs the random-sampling baseline, on three slices of the **same**
held-out documents (negative = better). The high/low split is at the median
educational score, from the same classifier the filtering arms used.

| arm | all held-out | high-education half | low-education half |
|---|---|---|---|
| `A3_ppl_medium` | -0.0222 | -0.0409 | -0.0096 |
| `A1_dedup_minhash` | -0.0138 | -0.0002 | -0.0053 |
| `A0_baseline` | 0 (reference) | 0 (reference) | 0 (reference) |
| `A3_ppl_high` | +0.0047 | -0.0050 | +0.0344 |
| `A6_edu50_ppl50` | +0.0643 | -0.0002 | +0.1336 |
| `A2_edu_top50` | +0.0652 | -0.0290 | +0.1229 |
| `A4_curr_edu_asc` | +0.1237 | +0.0767 | +0.1299 |
| `A2_edu_top25` | +0.2112 | +0.0285 | +0.3216 |

A filter that improves on the slice it selected for while losing on the full
distribution did not learn more -- it matched a different distribution. Scoring
it on that slice would have reported a speedup that is really distribution
matching. This is the measurement error the frozen, unfiltered validation set
exists to prevent, made visible.

*(Figure: the slice comparison, `fig4_slices.png`. The figures are not committed, because
`analysis/figures/` is generated. Rebuild them with `python -m analysis.figures --all`
after a run.)*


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

`python -m analysis.figures --all` writes three figures into `analysis/figures/`, which is
not committed:

- `fig1_time_to_target.png`, training time to the target loss per arm
- `fig2_cost_adjusted.png`, the same with selection cost added in
- `fig3_scale.png`, how the effect changes with model size
