"""The document pool: tokenize the source ONCE, build every arm locally.

Re-streaming FineWeb for each arm would mean re-downloading and re-tokenizing
gigabytes per experiment. Instead one pass writes a pool of tokenized documents:

    data/_pool/tokens.bin     uint16, all training documents concatenated
    data/_pool/offsets.npy    int64, length n_docs+1; doc i is [off[i], off[i+1])
    data/_pool/scores.npz     every signal computed over the pool, keyed by doc id

Arm construction is then a pure local operation: choose document ids, order them,
concatenate their token spans, write shards. Cheap enough to build a dozen arms
in minutes, which is what makes the A6 composition sweep practical.

Sizing: to end up with T training tokens at retention k, the pool needs ~T/k
tokens. 200M tokens at k=0.25 means an 800M-token pool -- 1.6GB as uint16.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import DTYPE

POOL_DIR = Path("data/_pool")


@dataclass
class PoolStats:
    n_docs: int
    n_tokens: int


class PoolWriter:
    """Streaming writer. Appends tokenized docs and records their offsets."""

    def __init__(self, pool_dir: Path = POOL_DIR):
        self.dir = Path(pool_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tokens_path = self.dir / "tokens.bin"
        self.offsets: list[int] = [0]
        self._f = open(self.tokens_path, "wb")
        self._n = 0

    def add(self, tokens: np.ndarray) -> int:
        arr = np.asarray(tokens, dtype=DTYPE)
        self._f.write(arr.tobytes())
        self._n += len(arr)
        self.offsets.append(self._n)
        return len(self.offsets) - 2  # doc id

    def close(self) -> PoolStats:
        self._f.close()
        off = np.array(self.offsets, dtype=np.int64)
        np.save(self.dir / "offsets.npy", off)
        stats = PoolStats(n_docs=len(off) - 1, n_tokens=int(off[-1]))
        (self.dir / "pool_meta.json").write_text(
            json.dumps({"n_docs": stats.n_docs, "n_tokens": stats.n_tokens}, indent=2)
        )
        return stats


class DocPool:
    """Read-only view over a built pool."""

    def __init__(self, pool_dir: Path = POOL_DIR):
        self.dir = Path(pool_dir)
        if not (self.dir / "offsets.npy").exists():
            raise FileNotFoundError(
                f"no pool at {self.dir} -- run scripts/build_pool.py first"
            )
        self.offsets = np.load(self.dir / "offsets.npy")
        self.tokens = np.memmap(self.dir / "tokens.bin", dtype=DTYPE, mode="r")
        self.n_docs = len(self.offsets) - 1
        self.n_tokens = int(self.offsets[-1])

    def __len__(self) -> int:
        return self.n_docs

    def doc(self, i: int) -> np.ndarray:
        return np.asarray(self.tokens[self.offsets[i]: self.offsets[i + 1]])

    def doc_lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def iter_docs(self, ids: np.ndarray | None = None):
        rng = range(self.n_docs) if ids is None else ids
        for i in rng:
            yield int(i), self.doc(int(i))

    # -- signal store ------------------------------------------------------

    @property
    def scores_path(self) -> Path:
        return self.dir / "scores.npz"

    def load_scores(self) -> dict[str, np.ndarray]:
        if not self.scores_path.exists():
            return {}
        with np.load(self.scores_path) as z:
            return {k: z[k] for k in z.files}

    def save_scores(self, **arrays: np.ndarray) -> dict[str, np.ndarray]:
        """Merge new signals into the store; existing signals are preserved."""
        existing = self.load_scores()
        for k, v in arrays.items():
            v = np.asarray(v)
            if len(v) != self.n_docs:
                raise ValueError(
                    f"signal '{k}' has {len(v)} entries, pool has {self.n_docs} docs"
                )
            existing[k] = v
        np.savez_compressed(self.scores_path, **existing)
        return existing

    def has_signal(self, name: str) -> bool:
        return name in self.load_scores()


def write_shards_from_ids(pool: DocPool, ids: np.ndarray, out_dir: Path,
                          split: str, max_tokens: int | None = None,
                          shard_tokens: int = 20_000_000) -> int:
    """Concatenate the given documents, in the given ORDER, into token shards.

    Order matters: curriculum arms differ from their baseline only in the
    sequence of ids handed to this function.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{split}_*.bin"):
        old.unlink()

    buf: list[np.ndarray] = []
    buf_len = written = shard_i = 0
    for i in ids:
        d = pool.doc(int(i))
        buf.append(d)
        buf_len += len(d)
        while buf_len >= shard_tokens:
            flat = np.concatenate(buf)
            chunk = flat[:shard_tokens]
            if max_tokens is not None and written + len(chunk) > max_tokens:
                chunk = chunk[: max_tokens - written]
            chunk.tofile(out_dir / f"{split}_{shard_i:05d}.bin")
            written += len(chunk)
            shard_i += 1
            rest = flat[shard_tokens:]
            buf, buf_len = ([rest], len(rest)) if len(rest) else ([], 0)
            if max_tokens is not None and written >= max_tokens:
                return written
    if buf:
        flat = np.concatenate(buf)
        if max_tokens is not None:
            flat = flat[: max(0, max_tokens - written)]
        if len(flat):
            flat.tofile(out_dir / f"{split}_{shard_i:05d}.bin")
            written += len(flat)
    return written
