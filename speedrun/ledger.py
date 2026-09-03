"""Selection-cost ledger.

Every data-selection method costs compute before training starts: training a
reference model, running a quality classifier over the pool, computing MinHash
signatures. Almost nobody reports it. A method that saves 20 minutes of training
but costs 90 minutes of scoring is a LOSS, and the only way to see that is to
write the cost down at the moment you pay it.

The prep scripts append here; analysis reads it to produce cost-adjusted results.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

LEDGER = Path("runs/selection_cost.jsonl")


def record(arm: str, stage: str, seconds: float, device: str = "unknown",
           notes: str = "", path: Path = LEDGER) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "arm": arm,
        "stage": stage,
        "seconds": round(float(seconds), 3),
        "device": device,
        "notes": notes,
        "ts": time.time(),
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


@contextmanager
def timed(arm: str, stage: str, device: str = "unknown", notes: str = "",
          path: Path = LEDGER):
    """with timed('A2_top25', 'classifier_scoring', device='T4'): ..."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        record(arm, stage, dt, device=device, notes=notes, path=path)
        print(f"[ledger] {arm}/{stage}: {dt:.1f}s")


def total_for_arm(arm: str, path: Path = LEDGER) -> float:
    path = Path(path)
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e["arm"] == arm:
            total += e["seconds"]
    return total


def summary(path: Path = LEDGER) -> dict[str, float]:
    path = Path(path)
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        out[e["arm"]] = out.get(e["arm"], 0.0) + e["seconds"]
    return out
