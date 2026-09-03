"""Token shard I/O, and the frozen-validation-set integrity machinery.

THE CENTRAL INVARIANT OF THIS PROJECT:

    Every experimental arm is evaluated on byte-identical validation tokens,
    carved out of the UNFILTERED pool before any selection runs.

If you filter training data, you shift its distribution. Evaluating on data
drawn from the filtered pool makes every filter look good -- you made the test
easier, not the model better. That is the single most common way a data-selection
result turns out to be nothing.

So: the val digest is pinned in configs/val_pin.txt, recomputed from disk at the
start of every run, and asserted. A run whose val set does not match the pin
refuses to start.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DTYPE = np.uint16  # GPT-2 vocab is 50257, fits in uint16
HEADER_MAGIC = 20260814


# ---------------------------------------------------------------------------
# shard read/write
# ---------------------------------------------------------------------------


def write_shard(path: Path, tokens: np.ndarray) -> None:
    assert tokens.dtype == DTYPE, f"expected {DTYPE}, got {tokens.dtype}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tokens.tofile(path)


def read_shard(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=DTYPE, mode="r")


def shard_paths(data_dir: Path, split: str) -> list[Path]:
    return sorted(Path(data_dir).glob(f"{split}_*.bin"))


# ---------------------------------------------------------------------------
# integrity
# ---------------------------------------------------------------------------


def digest_files(paths: list[Path], chunk_bytes: int = 8 << 20) -> str:
    """One SHA256 over the concatenation of the given files, in order."""
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())  # name is part of the identity
        with open(p, "rb") as f:
            while chunk := f.read(chunk_bytes):
                h.update(chunk)
    return h.hexdigest()


def val_digest(data_dir: Path) -> str:
    paths = shard_paths(data_dir, "val")
    if not paths:
        raise FileNotFoundError(f"no val_*.bin shards in {data_dir}")
    return digest_files(paths)


def verify_val_integrity(data_dir: Path, pin_path: Path) -> str:
    """Recompute the val digest and assert it matches the repo-level pin.

    The pin lives in version control, NOT in the generated manifest, so that
    regenerating the data cannot silently move the goalposts.
    """
    actual = val_digest(data_dir)
    pin_path = Path(pin_path)
    if not pin_path.exists():
        pin_path.parent.mkdir(parents=True, exist_ok=True)
        pin_path.write_text(actual + "\n")
        print(f"[data] no pin found -- created {pin_path} = {actual[:16]}...")
        return actual
    expected = pin_path.read_text().strip()
    if actual != expected:
        raise RuntimeError(
            "VALIDATION SET MISMATCH -- refusing to run.\n"
            f"  pinned:   {expected}\n"
            f"  on disk:  {actual}\n"
            "Every arm must be scored on identical val tokens. Either you "
            "regenerated the val split (don't), or you are pointing at a "
            "different data_dir. Cross-arm comparisons are meaningless until "
            "this matches."
        )
    print(f"[data] val integrity OK ({actual[:16]}...)")
    return actual


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------


@dataclass
class LoaderState:
    """Everything needed to resume mid-epoch after preemption."""
    epoch: int = 0
    cursor: int = 0  # index into the current epoch's permutation


class TokenLoader:
    """Deterministic, resumable batch loader over uint16 token shards.

    Samples are non-overlapping windows of (seq_len + 1) tokens. `order`
    controls how they are visited:

      shuffle     - seeded permutation, reshuffled each epoch (default)
      sequential  - on-disk order; use this for CURRICULUM arms, where the data
                    prep step already wrote shards in the intended order
      file        - explicit int64 .npy of sample indices
    """

    def __init__(self, data_dir: Path, split: str, seq_len: int, batch_size: int,
                 seed: int = 0, order: str = "shuffle",
                 order_file: Path | None = None, device: str = "cpu"):
        self.paths = shard_paths(Path(data_dir), split)
        if not self.paths:
            raise FileNotFoundError(f"no {split}_*.bin shards in {data_dir}")
        self.shards = [read_shard(p) for p in self.paths]
        self.lengths = [len(s) for s in self.shards]
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.order = order
        self.device = device

        # global sample index -> (shard, offset), skipping cross-shard spans
        self.samples_per_shard = [max(0, n // (seq_len + 1)) for n in self.lengths]
        self.n_samples = sum(self.samples_per_shard)
        if self.n_samples == 0:
            raise ValueError(f"{split}: shards too small for seq_len={seq_len}")
        self._starts = np.cumsum([0] + self.samples_per_shard)

        self._explicit = None
        if order == "file":
            if order_file is None:
                raise ValueError("order='file' requires order_file")
            self._explicit = np.load(order_file).astype(np.int64)
            assert self._explicit.max() < self.n_samples

        self.state = LoaderState()
        self._perm = self._make_perm(0)

    @property
    def n_tokens(self) -> int:
        return sum(self.lengths)

    def _make_perm(self, epoch: int) -> np.ndarray:
        if self.order == "sequential":
            return np.arange(self.n_samples, dtype=np.int64)
        if self.order == "file":
            return self._explicit
        rng = np.random.default_rng((self.seed, epoch))
        return rng.permutation(self.n_samples).astype(np.int64)

    def _locate(self, sample_idx: int) -> tuple[int, int]:
        shard = int(np.searchsorted(self._starts, sample_idx, side="right") - 1)
        local = sample_idx - self._starts[shard]
        return shard, int(local) * (self.seq_len + 1)

    def _get(self, sample_idx: int) -> np.ndarray:
        shard, offset = self._locate(sample_idx)
        return np.asarray(self.shards[shard][offset: offset + self.seq_len + 1])

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for _ in range(self.batch_size):
            if self.state.cursor >= self.n_samples:
                self.state.epoch += 1
                self.state.cursor = 0
                self._perm = self._make_perm(self.state.epoch)
            rows.append(self._get(int(self._perm[self.state.cursor])))
            self.state.cursor += 1
        buf = torch.from_numpy(np.stack(rows).astype(np.int64))
        x = buf[:, :-1].contiguous()
        y = buf[:, 1:].contiguous()
        if self.device != "cpu":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    def reset(self) -> None:
        self.state = LoaderState()
        self._perm = self._make_perm(0)

    # -- checkpointing --

    def state_dict(self) -> dict:
        return {"epoch": self.state.epoch, "cursor": self.state.cursor}

    def load_state_dict(self, sd: dict) -> None:
        self.state = LoaderState(epoch=int(sd["epoch"]), cursor=int(sd["cursor"]))
        self._perm = self._make_perm(self.state.epoch)


def write_manifest(data_dir: Path, extra: dict | None = None) -> dict:
    data_dir = Path(data_dir)
    man = {
        "tokenizer": "gpt2",
        "dtype": "uint16",
        "val_sha256": val_digest(data_dir),
        "splits": {},
    }
    for split in ("train", "val"):
        paths = shard_paths(data_dir, split)
        man["splits"][split] = {
            "files": [p.name for p in paths],
            "n_tokens": int(sum(p.stat().st_size // 2 for p in paths)),
        }
    if extra:
        man.update(extra)
    (data_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man
