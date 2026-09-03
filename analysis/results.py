"""Assemble runs, arm metadata, and selection costs into one comparable table.

The cost attribution is the fiddly part and it is where the honesty lives.

A pool signal (edu scoring, MinHash, reference-model training) is computed ONCE
and reused by every arm whose policy consumes it. So there are two defensible
charges, and the report gives both:

  full        the whole signal cost, charged to this arm. What it costs you to
              use this method if it is the only thing you run.
  amortised   the signal cost divided across the arms that consumed it. What it
              costs inside a sweep that reuses the scoring pass.

Neither is "the" answer. `full` is the number that matters to someone deciding
whether to adopt one method; `amortised` is the number that matters inside this
study. Reporting only the smaller one is how selection cost gets hidden.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speedrun import ledger  # noqa: E402

SIGNAL_STAGES = {
    "edu": ["score:edu"],
    "ppl": ["score:ppl", "reference_training"],
    "dup_of": ["score:minhash"],
    "semdup_of": ["score:semdedup"],
}


@dataclass
class ArmResult:
    arm: str
    runs: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    build_seconds: float = 0.0
    signal_cost_full: float = 0.0
    signal_cost_amortised: float = 0.0

    # -- aggregates --
    @property
    def n_seeds(self) -> int:
        return len(self.runs)

    @property
    def losses(self) -> np.ndarray:
        return np.array([r["final_val_loss"] for r in self.runs], float)

    @property
    def ttts(self) -> np.ndarray:
        return np.array([r["ttt"]["train_seconds"] for r in self.runs
                         if r.get("ttt")], float)

    @property
    def n_params(self) -> int:
        return self.runs[0]["n_params_non_embed"] if self.runs else 0

    def loss_mean(self) -> float:
        return float(self.losses.mean()) if self.n_seeds else float("nan")

    def loss_std(self) -> float:
        return float(self.losses.std(ddof=1)) if self.n_seeds > 1 else 0.0

    def ttt_mean(self) -> float | None:
        return float(self.ttts.mean()) if len(self.ttts) else None

    def ttt_std(self) -> float:
        return float(self.ttts.std(ddof=1)) if len(self.ttts) > 1 else 0.0

    def reached_target(self) -> bool:
        return len(self.ttts) > 0 and len(self.ttts) == self.n_seeds

    def total_cost(self, amortised: bool = False) -> float:
        sig = self.signal_cost_amortised if amortised else self.signal_cost_full
        return self.build_seconds + sig

    @property
    def confounded(self) -> bool:
        return bool(self.meta.get("confounded_by_repetition", False))


def load(run_dir: Path | list[Path] = Path("runs"),
         data_root: Path = Path("data"),
         ledger_path: Path = ledger.LEDGER) -> dict[str, ArmResult]:
    """Load runs from one or more run directories.

    Multiple directories are how the model-scale ladder is assembled: each scale
    writes to its own run dir (runs_pilot, runs_main, runs_scale) so that
    `arm__seed0` at 10M and at 50M do not collide.
    """
    run_dirs = [Path(d) for d in
                (run_dir if isinstance(run_dir, (list, tuple)) else [run_dir])]
    data_root = Path(data_root)
    arms: dict[str, ArmResult] = {}

    for d in run_dirs:
        for f in sorted(d.glob("*__seed*/result.json")):
            r = json.loads(f.read_text())
            name = r["arm"]
            if name.startswith("_"):
                continue
            arms.setdefault(name, ArmResult(arm=name)).runs.append(r)

    for name, ar in arms.items():
        meta_path = data_root / name / "arm_meta.json"
        if meta_path.exists():
            ar.meta = json.loads(meta_path.read_text())
            ar.build_seconds = float(ar.meta.get("build_seconds", 0.0))

    # per-stage pool costs
    stage_cost: dict[str, float] = {}
    lp = Path(ledger_path)
    if lp.exists():
        for line in lp.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e["arm"] == "_pool":
                stage_cost[e["stage"]] = stage_cost.get(e["stage"], 0.0) + e["seconds"]

    signal_cost = {
        sig: sum(stage_cost.get(st, 0.0) for st in stages)
        for sig, stages in SIGNAL_STAGES.items()
    }
    users: dict[str, int] = {sig: 0 for sig in SIGNAL_STAGES}
    for ar in arms.values():
        for sig in ar.meta.get("signals_used", []):
            if sig in users:
                users[sig] += 1

    for ar in arms.values():
        for sig in ar.meta.get("signals_used", []):
            c = signal_cost.get(sig, 0.0)
            ar.signal_cost_full += c
            ar.signal_cost_amortised += c / max(1, users.get(sig, 1))

    return arms


def recompute_ttt(arms: dict[str, ArmResult], target: float) -> None:
    """Recompute time-to-target from each run's eval history, in place.

    TTT is a property of the recorded curve, not of the run, so the target can
    be chosen AFTER seeing where the baseline actually lands -- no rerun needed.
    Uses the same interpolation as the trainer, so live and post-hoc TTT agree.
    """
    from speedrun.train import interpolate_crossing
    for ar in arms.values():
        for r in ar.runs:
            hist = [tuple(p) for p in r.get("eval_history", [])]
            r["ttt"] = None
            prev = (0.0, float("inf"))
            for pt in hist:
                if pt[1] <= target:
                    r["ttt"] = {
                        "target_loss": target,
                        "train_seconds": round(
                            interpolate_crossing(prev, pt, target), 3),
                        "interpolated": True, "post_hoc": True,
                    }
                    break
                prev = pt


def scales(arms: dict[str, ArmResult]) -> list[int]:
    return sorted({r["n_params_non_embed"] for a in arms.values() for r in a.runs})


def primary_scale(arms: dict[str, ArmResult]) -> int | None:
    """The scale with the most runs -- the one fig1/fig2 should describe."""
    counts: dict[int, int] = {}
    for a in arms.values():
        for r in a.runs:
            n = r["n_params_non_embed"]
            counts[n] = counts.get(n, 0) + 1
    return max(counts, key=lambda k: (counts[k], -k)) if counts else None


def filter_scale(arms: dict[str, ArmResult], n_params: int) -> dict[str, ArmResult]:
    """Restrict to a single model size. Mixing scales in one bar chart is wrong."""
    out: dict[str, ArmResult] = {}
    for name, a in arms.items():
        runs = [r for r in a.runs if r["n_params_non_embed"] == n_params]
        if runs:
            out[name] = ArmResult(arm=name, runs=runs, meta=a.meta,
                                  build_seconds=a.build_seconds,
                                  signal_cost_full=a.signal_cost_full,
                                  signal_cost_amortised=a.signal_cost_amortised)
    return out


def speedup_table(arms: dict[str, ArmResult], baseline: str = "A0_baseline",
                  amortised: bool = False) -> list[dict]:
    """Rows sorted by cost-adjusted speedup, best first."""
    base = arms.get(baseline)
    base_ttt = base.ttt_mean() if base else None
    noise = base.loss_std() if base else 0.0

    rows = []
    for name, ar in arms.items():
        ttt = ar.ttt_mean()
        cost = ar.total_cost(amortised)
        row = {
            "arm": name,
            "n_seeds": ar.n_seeds,
            "loss_mean": ar.loss_mean(),
            "loss_std": ar.loss_std(),
            "ttt": ttt,
            "cost": cost,
            "ttt_plus_cost": (ttt + cost) if ttt is not None else None,
            "speedup": (base_ttt / ttt) if (ttt and base_ttt) else None,
            "speedup_adj": (base_ttt / (ttt + cost)) if (ttt and base_ttt) else None,
            "confounded": ar.confounded,
            "n_params": ar.n_params,
            "beats_noise": (abs(ar.loss_mean() - base.loss_mean()) > 2 * noise)
                           if (base and noise > 0) else False,
        }
        rows.append(row)
    rows.sort(key=lambda r: (-(r["speedup_adj"] or -1e9), r["arm"]))
    return rows
