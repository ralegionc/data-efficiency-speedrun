"""Trainer: preemption-safe, wall-clock-honest, time-to-target instrumented.

Two things here are non-obvious and both matter more than the model code.

1. WALL-CLOCK ACCOUNTING ACROSS PREEMPTION.
   Free-tier sessions die. If you resume and report `time.time() - start`, you
   have measured the wrong thing by an unbounded margin. The clock accumulates
   train-only seconds and is CHECKPOINTED, so a resumed run continues the count
   instead of restarting or inflating it. Eval and checkpoint time are excluded
   from `train_seconds` (eval cadence is a knob you control, so charging it
   would make the comparison depend on a nuisance parameter). `session_seconds`
   records everything, for reference.

2. TIME-TO-TARGET, INTERPOLATED.
   Eval runs periodically, so a naive TTT is quantised to the eval interval,
   which can be a large fraction of the effect you are trying to measure. We
   linearly interpolate the crossing of `target_loss` between the last two eval
   points in (train_seconds, val_loss) space.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import TokenLoader, verify_val_integrity
from .model import GPT, GPTConfig
from .muon import Muon


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    # identity
    arm: str = "A0_baseline"
    seed: int = 0
    run_dir: str = "runs"

    # data
    data_dir: str = "data/A0_baseline"
    val_pin: str = "configs/val_pin.txt"
    order: str = "shuffle"          # shuffle | sequential | file
    order_file: str | None = None   # for curriculum arms

    # model
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    seq_len: int = 1024
    vocab_size: int = 50304

    # optimisation
    batch_size: int = 16
    grad_accum: int = 1
    total_tokens: int = 200_000_000
    muon_lr: float = 0.02
    adamw_lr: float = 6e-4
    weight_decay: float = 0.1
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.4      # trapezoidal: flat, then linear to zero
    grad_clip: float = 1.0

    # evaluation / target
    eval_interval: int = 100
    eval_batches: int = 20
    target_loss: float | None = None   # set for TTT runs; None = just train
    stop_at_target: bool = False

    # runtime
    device: str = "auto"
    amp: bool = True
    compile: bool = False           # flaky on Turing; benchmark before trusting
    checkpoint_every_s: float = 300.0
    log_interval: int = 20

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# wall clock
# ---------------------------------------------------------------------------


class WallClock:
    """Accumulates train-only seconds. Survives checkpoint/resume."""

    def __init__(self, initial: float = 0.0):
        self.train_seconds = float(initial)
        self._t0: float | None = None

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def stop(self, cuda: bool = False) -> float:
        if self._t0 is None:
            return 0.0
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - self._t0
        self.train_seconds += dt
        self._t0 = None
        return dt


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_multiplier(step: int, total_steps: int, warmup_frac: float,
                  cooldown_frac: float) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    cooldown_start = int(total_steps * (1 - cooldown_frac))
    if step < warmup:
        return (step + 1) / warmup
    if step < cooldown_start:
        return 1.0
    remain = total_steps - step
    denom = max(1, total_steps - cooldown_start)
    return max(0.0, remain / denom)


def interpolate_crossing(prev: tuple[float, float], cur: tuple[float, float],
                         target: float) -> float:
    """Linear interpolation of the time at which loss crosses `target`."""
    (t0, l0), (t1, l1) = prev, cur
    if l0 <= target:
        return t0
    if l1 >= l0:
        return t1
    frac = (l0 - target) / (l0 - l1)
    return t0 + frac * (t1 - t0)


@torch.no_grad()
def evaluate(model: GPT, loader: TokenLoader, n_batches: int,
             device: str, amp: bool) -> float:
    model.eval()
    loader.reset()
    losses = []
    autocast = torch.amp.autocast(
        device_type="cuda", dtype=torch.float16, enabled=(amp and device == "cuda")
    )
    for _ in range(n_batches):
        x, y = loader.next_batch()
        with autocast:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# checkpointing (atomic)
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic; a kill mid-write cannot corrupt the good file


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------


def train(cfg: TrainConfig) -> dict:
    device = cfg.resolved_device()
    run_name = f"{cfg.arm}__seed{cfg.seed}"
    run_dir = Path(cfg.run_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt.pt"
    log_path = run_dir / "log.jsonl"

    # -- the invariant, checked before anything expensive happens --
    verify_val_integrity(Path(cfg.data_dir), Path(cfg.val_pin))

    set_seed(cfg.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model_cfg = GPTConfig(
        vocab_size=cfg.vocab_size, n_layer=cfg.n_layer, n_head=cfg.n_head,
        n_embd=cfg.n_embd, seq_len=cfg.seq_len,
    )
    model = GPT(model_cfg).to(device)
    n_params = model.n_params(non_embedding=True)

    muon_params, adamw_params = model.param_groups()
    opt_muon = Muon(muon_params, lr=cfg.muon_lr, weight_decay=0.0)
    opt_adamw = torch.optim.AdamW(
        adamw_params, lr=cfg.adamw_lr, betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )
    optimizers = [opt_muon, opt_adamw]
    base_lrs = [cfg.muon_lr, cfg.adamw_lr]

    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if cfg.compile:
        model = torch.compile(model)

    tokens_per_step = cfg.batch_size * cfg.grad_accum * cfg.seq_len
    total_steps = max(1, cfg.total_tokens // tokens_per_step)

    train_loader = TokenLoader(
        Path(cfg.data_dir), "train", cfg.seq_len, cfg.batch_size,
        seed=cfg.seed, order=cfg.order,
        order_file=Path(cfg.order_file) if cfg.order_file else None,
        device=device,
    )
    val_loader = TokenLoader(
        Path(cfg.data_dir), "val", cfg.seq_len, cfg.batch_size,
        seed=0, order="sequential", device=device,
    )

    clock = WallClock()
    start_step = 0
    ttt: dict | None = None
    eval_history: list[tuple[float, float]] = []

    # -- resume ------------------------------------------------------------
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt_muon.load_state_dict(ck["opt_muon"])
        opt_adamw.load_state_dict(ck["opt_adamw"])
        scaler.load_state_dict(ck["scaler"])
        train_loader.load_state_dict(ck["loader"])
        clock.train_seconds = ck["train_seconds"]
        start_step = ck["step"]
        ttt = ck.get("ttt")
        eval_history = [tuple(p) for p in ck.get("eval_history", [])]
        torch.set_rng_state(ck["cpu_rng"].cpu().to(torch.uint8))
        print(f"[resume] step {start_step}/{total_steps}, "
              f"{clock.train_seconds:.1f}s of training already banked")
    else:
        print(f"[start] {run_name} | {n_params/1e6:.1f}M non-embed params | "
              f"{total_steps} steps x {tokens_per_step} tok = "
              f"{total_steps*tokens_per_step/1e6:.0f}M tokens | device={device}")

    session_t0 = time.perf_counter()
    last_ckpt = time.perf_counter()
    logf = open(log_path, "a")
    autocast = torch.amp.autocast(
        device_type="cuda", dtype=torch.float16, enabled=use_amp
    )

    model.train()
    for step in range(start_step, total_steps):
        mult = lr_multiplier(step, total_steps, cfg.warmup_frac, cfg.cooldown_frac)
        for opt, base in zip(optimizers, base_lrs):
            for g in opt.param_groups:
                g["lr"] = base * mult

        # ---- timed region: training only ----
        clock.start()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(cfg.grad_accum):
            x, y = train_loader.next_batch()
            with autocast:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum
            scaler.scale(loss).backward()
            loss_val += loss.item()
        if cfg.grad_clip > 0:
            for opt in optimizers:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        clock.stop(cuda=(device == "cuda"))
        # ---- end timed region ----

        if step % cfg.log_interval == 0:
            rec = {
                "step": step, "loss": round(loss_val, 4),
                "lr_mult": round(mult, 4),
                "train_seconds": round(clock.train_seconds, 3),
                "tokens": (step + 1) * tokens_per_step,
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"step {step:6d} | loss {loss_val:.4f} | "
                  f"{clock.train_seconds:7.1f}s")

        # ---- evaluation (outside the clock) ----
        is_last = step == total_steps - 1
        if step % cfg.eval_interval == 0 or is_last:
            val_loss = evaluate(model, val_loader, cfg.eval_batches, device, cfg.amp)
            point = (clock.train_seconds, val_loss)
            rec = {"step": step, "val_loss": round(val_loss, 4),
                   "train_seconds": round(clock.train_seconds, 3), "eval": True}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"  eval @ {step:6d} | val {val_loss:.4f} | "
                  f"{clock.train_seconds:7.1f}s")

            if cfg.target_loss is not None and ttt is None and val_loss <= cfg.target_loss:
                prev = eval_history[-1] if eval_history else (0.0, float("inf"))
                t_cross = interpolate_crossing(prev, point, cfg.target_loss)
                ttt = {
                    "target_loss": cfg.target_loss,
                    "train_seconds": round(t_cross, 3),
                    "step": step,
                    "tokens": (step + 1) * tokens_per_step,
                    "interpolated": True,
                }
                print(f"  *** TARGET {cfg.target_loss} reached at "
                      f"{t_cross:.1f}s (step {step}) ***")
                (run_dir / "ttt.json").write_text(json.dumps(ttt, indent=2))
                if cfg.stop_at_target:
                    eval_history.append(point)
                    break
            eval_history.append(point)

        # ---- checkpoint (outside the clock) ----
        if time.perf_counter() - last_ckpt > cfg.checkpoint_every_s or is_last:
            save_checkpoint(ckpt_path, {
                "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                "opt_muon": opt_muon.state_dict(),
                "opt_adamw": opt_adamw.state_dict(),
                "scaler": scaler.state_dict(),
                "loader": train_loader.state_dict(),
                "train_seconds": clock.train_seconds,
                "step": step + 1,
                "ttt": ttt,
                "eval_history": eval_history,
                "cpu_rng": torch.get_rng_state(),
                "cfg": asdict(cfg),
            })
            last_ckpt = time.perf_counter()

    final_val = evaluate(model, val_loader, cfg.eval_batches, device, cfg.amp)
    result = {
        "arm": cfg.arm,
        "seed": cfg.seed,
        "n_params_non_embed": n_params,
        "final_val_loss": round(final_val, 4),
        "train_seconds": round(clock.train_seconds, 3),
        "session_seconds": round(time.perf_counter() - session_t0, 3),
        "total_steps": total_steps,
        "tokens_per_step": tokens_per_step,
        "ttt": ttt,
        "eval_history": eval_history,
        "device": device,
        "config": asdict(cfg),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    logf.close()
    print(f"[done] {run_name} | val {final_val:.4f} | "
          f"train {clock.train_seconds:.1f}s")
    return result


# ---------------------------------------------------------------------------


def load_config(path: str | None, **overrides) -> TrainConfig:
    data: dict = {}
    if path:
        import yaml
        data = yaml.safe_load(Path(path).read_text()) or {}
    data.update({k: v for k, v in overrides.items() if v is not None})
    known = {f for f in TrainConfig.__dataclass_fields__}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return TrainConfig(**data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--arm", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--data-dir", dest="data_dir", type=str, default=None)
    p.add_argument("--total-tokens", dest="total_tokens", type=int, default=None)
    p.add_argument("--target-loss", dest="target_loss", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--run-dir", dest="run_dir", type=str, default=None)
    args = p.parse_args()
    cfg = load_config(args.config, **{k: v for k, v in vars(args).items()
                                      if k != "config"})
    train(cfg)


if __name__ == "__main__":
    main()
