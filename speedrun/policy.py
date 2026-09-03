"""Selection policies: signals -> an ORDERED list of document ids.

A policy is a '+'-separated chain of stages, applied left to right:

    baseline                      keep everything, shuffled
    dedup:minhash                 drop MinHash near-duplicates
    dedup:sem                     drop SemDeDup semantic duplicates
    edu_top:0.25                  keep the top 25% by educational score
    ppl_band:medium:0.5           keep the middle 50% by reference perplexity
    len_min:128                   drop documents under 128 tokens
    curriculum:edu:asc            keep all, ORDER ascending by educational score
    shuffle                       re-shuffle (implicit at the end unless a
                                  curriculum stage set an order)

Composition is what arm A6 tests:

    "dedup:minhash+edu_top:0.25"                  filtering after dedup
    "edu_top:0.5+ppl_band:high:0.5"               do the two gains stack?
    "edu_top:0.25+curriculum:edu:asc"             filter, then order

EQUAL-TOKEN COMPARISON
----------------------
Arms are compared at identical training-token counts, because time-to-target is
a wall-clock measure and steps must cost the same. If a policy selects fewer
tokens than the budget, the selection is repeated -- and the repetition factor
is recorded. Ankner et al. found pruning benefits survive up to ~2 repetitions
and degrade sharply beyond, so a factor above 2 is reported as a warning: the
arm is then confounded and should not be read as a clean result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pool import DocPool

BANDS = {"low", "medium", "high"}


@dataclass
class Selection:
    ids: np.ndarray
    n_tokens: int
    repetitions: float = 1.0
    stages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def confounded(self) -> bool:
        return self.repetitions > 2.0


def _require(scores: dict, name: str, stage: str) -> np.ndarray:
    if name not in scores:
        raise KeyError(
            f"stage '{stage}' needs signal '{name}', which is not in the score "
            f"store. Run scripts/score_pool.py --signals {name} first. "
            f"Available: {sorted(scores) or 'none'}"
        )
    return scores[name]


def apply_policy(pool: DocPool, spec: str, seed: int = 0,
                 scores: dict[str, np.ndarray] | None = None) -> Selection:
    scores = pool.load_scores() if scores is None else scores
    lengths = pool.doc_lengths()
    ids = np.arange(pool.n_docs, dtype=np.int64)
    ordered_by: str | None = None
    stages: list[str] = []
    notes: list[str] = []

    for stage in [s.strip() for s in spec.split("+") if s.strip()]:
        stages.append(stage)
        parts = stage.split(":")
        kind = parts[0]

        if kind in ("baseline", "shuffle"):
            ordered_by = None

        elif kind == "len_min":
            n = int(parts[1])
            ids = ids[lengths[ids] >= n]

        elif kind == "dedup":
            which = parts[1] if len(parts) > 1 else "minhash"
            key = {"minhash": "dup_of", "sem": "semdup_of"}[which]
            dup_of = _require(scores, key, stage)
            before = len(ids)
            ids = ids[dup_of[ids] == -1]
            notes.append(f"{stage}: dropped {before - len(ids)} of {before} docs")

        elif kind == "edu_top":
            frac = float(parts[1])
            s = _require(scores, "edu", stage)[ids]
            k = max(1, int(len(ids) * frac))
            ids = ids[np.argsort(-s, kind="stable")[:k]]
            ordered_by = None

        elif kind == "ppl_band":
            band = parts[1]
            frac = float(parts[2]) if len(parts) > 2 else 0.5
            assert band in BANDS, f"band must be one of {sorted(BANDS)}"
            s = _require(scores, "ppl", stage)[ids]
            order = np.argsort(s, kind="stable")
            n, k = len(ids), max(1, int(len(ids) * frac))
            if band == "low":
                sel = order[:k]
            elif band == "high":
                sel = order[n - k:]
            else:
                start = max(0, (n - k) // 2)
                sel = order[start: start + k]
            ids = ids[sel]
            ordered_by = None

        elif kind == "curriculum":
            signal = parts[1]
            direction = parts[2] if len(parts) > 2 else "asc"
            key = {"edu": "edu", "ppl": "ppl", "len": "__len__"}[signal]
            s = lengths if key == "__len__" else _require(scores, key, stage)
            order = np.argsort(s[ids], kind="stable")
            if direction == "desc":
                order = order[::-1]
            ids = ids[order]
            ordered_by = f"{signal}:{direction}"

        else:
            raise ValueError(f"unknown policy stage: '{stage}'")

    if ordered_by is None:
        rng = np.random.default_rng(seed)
        ids = ids[rng.permutation(len(ids))]

    return Selection(ids=ids, n_tokens=int(lengths[ids].sum()),
                     stages=stages, notes=notes)


def materialise(sel: Selection, target_tokens: int, seed: int = 0,
                allow_repeat: bool = True) -> Selection:
    """Extend the id list until it covers `target_tokens`, recording repetitions."""
    if sel.n_tokens >= target_tokens:
        return sel
    if not allow_repeat:
        raise RuntimeError(
            f"policy selected {sel.n_tokens/1e6:.1f}M tokens but the budget is "
            f"{target_tokens/1e6:.1f}M. Enlarge the pool or relax the policy."
        )
    reps = target_tokens / max(1, sel.n_tokens)
    n_full = int(np.ceil(reps))
    rng = np.random.default_rng(seed + 9973)
    chunks = [sel.ids]
    for r in range(1, n_full):
        chunks.append(sel.ids[rng.permutation(len(sel.ids))])
    ids = np.concatenate(chunks)
    out = Selection(ids=ids, n_tokens=sel.n_tokens * n_full, repetitions=reps,
                    stages=sel.stages, notes=list(sel.notes))
    msg = (f"repeating selection {reps:.2f}x to reach the token budget "
           f"({sel.n_tokens/1e6:.1f}M unique -> {target_tokens/1e6:.1f}M)")
    out.notes.append(msg)
    print(f"[policy] {msg}")
    if out.confounded:
        print("[policy] WARNING: >2 repetitions. Pruning gains are known to "
              "degrade sharply past this point -- this arm is confounded and "
              "should be reported as such, not as a clean comparison.")
    return out


# Canonical arm table. Keys become directory and run names.
ARMS: dict[str, str] = {
    "A0_baseline":        "baseline",
    "A1_dedup_minhash":   "dedup:minhash",
    "A1_dedup_sem":       "dedup:sem",
    "A2_edu_top10":       "edu_top:0.10",
    "A2_edu_top25":       "edu_top:0.25",
    "A2_edu_top50":       "edu_top:0.50",
    "A2_edu_top75":       "edu_top:0.75",
    "A3_ppl_low":         "ppl_band:low:0.5",
    "A3_ppl_medium":      "ppl_band:medium:0.5",
    "A3_ppl_high":        "ppl_band:high:0.5",
    "A4_curr_edu_asc":    "curriculum:edu:asc",
    "A4_curr_edu_desc":   "curriculum:edu:desc",
    "A4_curr_ppl_asc":    "curriculum:ppl:asc",
    "A5_len_min128":      "len_min:128",
    "A6_dedup_edu25":     "dedup:minhash+edu_top:0.25",
    "A6_edu50_ppl50":     "edu_top:0.5+ppl_band:high:0.5",
    "A6_edu25_curr":      "edu_top:0.25+curriculum:edu:asc",
}

SIGNALS_REQUIRED = {
    "edu": ["A2_", "A4_curr_edu", "A6_"],
    "ppl": ["A3_", "A4_curr_ppl", "A6_edu50_ppl50"],
    "dup_of": ["A1_dedup_minhash", "A6_dedup"],
    "semdup_of": ["A1_dedup_sem"],
}
