"""Tests for the invariants the results depend on.

These are not unit tests for their own sake. Each one guards a property whose
silent violation would produce a plausible-looking but wrong result:

  val identity      an arm scored on different tokens looks better for free
  loader resume     a resumed run that replays data trains on more tokens
  clock accounting  a resumed run reports the wrong wall-clock
  policy semantics  "top 25% by score" quietly selecting something else
  dedup             a dedup pass that finds nothing, or eats everything
  repetition        an arm silently training 5x over a tiny selection
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun.data import DTYPE, TokenLoader, val_digest, verify_val_integrity
from speedrun.model import GPT, GPTConfig
from speedrun.muon import Muon, zeropower_via_newtonschulz5
from speedrun.policy import apply_policy, materialise
from speedrun.pool import DocPool, PoolWriter, write_shards_from_ids
from speedrun.scoring import minhash_duplicates, semdedup_duplicates
from speedrun.train import WallClock, interpolate_crossing, lr_multiplier


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pool(tmp_path):
    rng = np.random.default_rng(0)
    w = PoolWriter(tmp_path / "pool")
    for i in range(200):
        n = int(rng.integers(50, 150))
        w.add(rng.integers(0, 250, size=n).astype(DTYPE))
    w.close()
    p = DocPool(tmp_path / "pool")
    p.save_scores(edu=np.arange(200, dtype=np.float32),
                  ppl=np.arange(200, dtype=np.float32)[::-1].copy())
    return p


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "arm"
    d.mkdir()
    rng = np.random.default_rng(1)
    rng.integers(0, 250, size=40000).astype(DTYPE).tofile(d / "train_00000.bin")
    rng.integers(0, 250, size=8000).astype(DTYPE).tofile(d / "val_00000.bin")
    return d


# ---------------------------------------------------------------------------
# the frozen validation set
# ---------------------------------------------------------------------------


def test_val_pin_created_then_enforced(data_dir, tmp_path):
    pin = tmp_path / "val_pin.txt"
    first = verify_val_integrity(data_dir, pin)
    assert pin.read_text().strip() == first
    assert verify_val_integrity(data_dir, pin) == first  # stable


def test_single_flipped_token_is_rejected(data_dir, tmp_path):
    pin = tmp_path / "val_pin.txt"
    verify_val_integrity(data_dir, pin)
    a = np.fromfile(data_dir / "val_00000.bin", dtype=DTYPE)
    a[0] = (int(a[0]) + 1) % 250
    a.tofile(data_dir / "val_00000.bin")
    with pytest.raises(RuntimeError, match="VALIDATION SET MISMATCH"):
        verify_val_integrity(data_dir, pin)


def test_digest_depends_on_shard_names(data_dir):
    before = val_digest(data_dir)
    (data_dir / "val_00000.bin").rename(data_dir / "val_00001.bin")
    assert val_digest(data_dir) != before


# ---------------------------------------------------------------------------
# loader determinism and resume
# ---------------------------------------------------------------------------


def _batches(loader, n):
    return [loader.next_batch()[0].clone() for _ in range(n)]


def test_same_seed_same_batches(data_dir):
    a = TokenLoader(data_dir, "train", 64, 4, seed=7)
    b = TokenLoader(data_dir, "train", 64, 4, seed=7)
    for x, y in zip(_batches(a, 5), _batches(b, 5)):
        assert torch.equal(x, y)


def test_different_seed_different_order(data_dir):
    a = TokenLoader(data_dir, "train", 64, 4, seed=1)
    b = TokenLoader(data_dir, "train", 64, 4, seed=2)
    assert not all(torch.equal(x, y) for x, y in zip(_batches(a, 5), _batches(b, 5)))


def test_resume_continues_without_replaying(data_dir):
    a = TokenLoader(data_dir, "train", 64, 4, seed=3)
    _batches(a, 6)
    sd = a.state_dict()
    expected = _batches(a, 4)

    b = TokenLoader(data_dir, "train", 64, 4, seed=3)
    b.load_state_dict(sd)
    for x, y in zip(_batches(b, 4), expected):
        assert torch.equal(x, y), "resumed loader diverged from the original"


def test_sequential_order_is_on_disk_order(data_dir):
    a = TokenLoader(data_dir, "train", 64, 2, order="sequential")
    x, _ = a.next_batch()
    raw = np.fromfile(data_dir / "train_00000.bin", dtype=DTYPE)
    assert np.array_equal(x[0].numpy(), raw[:64].astype(np.int64))


def test_targets_are_inputs_shifted_by_one(data_dir):
    a = TokenLoader(data_dir, "train", 32, 3, seed=0)
    x, y = a.next_batch()
    assert torch.equal(x[:, 1:], y[:, :-1])


# ---------------------------------------------------------------------------
# clock and schedule
# ---------------------------------------------------------------------------


def test_wallclock_accumulates_across_restarts():
    c = WallClock()
    c.start(); c.stop()
    first = c.train_seconds
    assert first > 0
    resumed = WallClock(initial=c.train_seconds)  # simulates checkpoint reload
    resumed.start(); resumed.stop()
    assert resumed.train_seconds > first


def test_wallclock_ignores_untimed_regions():
    c = WallClock()
    assert c.stop() == 0.0
    assert c.train_seconds == 0.0


@pytest.mark.parametrize("prev,cur,target,expected", [
    ((0.0, 4.0), (10.0, 2.0), 3.0, 5.0),      # midpoint
    ((0.0, 4.0), (10.0, 2.0), 4.0, 0.0),      # already at target
    ((0.0, 3.5), (10.0, 2.0), 3.0, 10 / 3),   # closer to the start
])
def test_ttt_interpolation(prev, cur, target, expected):
    assert interpolate_crossing(prev, cur, target) == pytest.approx(expected)


def test_lr_schedule_shape():
    total = 1000
    assert lr_multiplier(0, total, 0.02, 0.4) < 1.0        # warming up
    assert lr_multiplier(300, total, 0.02, 0.4) == 1.0     # plateau
    assert lr_multiplier(999, total, 0.02, 0.4) < 0.1      # cooling down
    assert lr_multiplier(999, total, 0.02, 0.4) >= 0.0


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------


def test_edu_top_keeps_the_highest_scoring_quarter(pool):
    sel = apply_policy(pool, "edu_top:0.25", seed=0)
    assert len(sel.ids) == 50
    assert set(sel.ids.tolist()) == set(range(150, 200))  # edu == doc id


def test_ppl_bands_are_disjoint_and_ordered(pool):
    lo = set(apply_policy(pool, "ppl_band:low:0.3").ids.tolist())
    hi = set(apply_policy(pool, "ppl_band:high:0.3").ids.tolist())
    mid = set(apply_policy(pool, "ppl_band:medium:0.3").ids.tolist())
    assert not (lo & hi)
    assert len(lo) == len(hi) == len(mid) == 60
    ppl = pool.load_scores()["ppl"]
    assert max(ppl[list(lo)]) <= min(ppl[list(hi)])


def test_curriculum_orders_without_discarding(pool):
    sel = apply_policy(pool, "curriculum:edu:asc")
    assert len(sel.ids) == pool.n_docs
    assert np.array_equal(sel.ids, np.sort(sel.ids, kind="stable"))
    desc = apply_policy(pool, "curriculum:edu:desc")
    assert np.array_equal(desc.ids, sel.ids[::-1])


def test_composition_applies_stages_left_to_right(pool):
    sel = apply_policy(pool, "edu_top:0.5+ppl_band:high:0.5")
    assert len(sel.ids) == 50
    assert set(sel.ids.tolist()) <= set(range(100, 200))  # survived edu_top first


def test_shuffle_is_seed_dependent(pool):
    a = apply_policy(pool, "baseline", seed=0).ids
    b = apply_policy(pool, "baseline", seed=1).ids
    assert not np.array_equal(a, b)
    assert set(a.tolist()) == set(b.tolist())


def test_unknown_stage_is_an_error(pool):
    with pytest.raises(ValueError, match="unknown policy stage"):
        apply_policy(pool, "nonsense:3")


def test_missing_signal_names_the_fix(pool):
    with pytest.raises(KeyError, match="score_pool"):
        apply_policy(pool, "dedup:minhash")


def test_repetition_is_recorded_and_flagged(pool):
    sel = apply_policy(pool, "edu_top:0.10")
    big = materialise(sel, sel.n_tokens * 3, seed=0)
    assert big.repetitions == pytest.approx(3.0, abs=0.01)
    assert big.confounded
    assert len(big.ids) == 3 * len(sel.ids)
    small = materialise(sel, sel.n_tokens * 2, seed=0)
    assert not small.confounded


def test_no_repeat_raises_instead_of_silently_repeating(pool):
    sel = apply_policy(pool, "edu_top:0.10")
    with pytest.raises(RuntimeError, match="Enlarge the pool"):
        materialise(sel, sel.n_tokens * 3, allow_repeat=False)


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------


def test_minhash_finds_planted_near_duplicates(tmp_path):
    rng = np.random.default_rng(0)
    w = PoolWriter(tmp_path / "p")
    originals = [rng.integers(0, 250, size=300).astype(DTYPE) for _ in range(20)]
    for d in originals:
        w.add(d)
    for d in originals[:10]:                      # near-duplicates: 2% edits
        e = d.copy()
        pos = rng.integers(0, len(e), size=6)
        e[pos] = rng.integers(0, 250, size=6).astype(DTYPE)
        w.add(e)
    w.close()
    dup = minhash_duplicates(DocPool(tmp_path / "p"), n_perm=128, bands=32)
    flagged = set(np.flatnonzero(dup != -1).tolist())
    assert flagged >= set(range(20, 30)), "planted duplicates were missed"
    assert not (flagged & set(range(0, 20))), "originals were wrongly discarded"


def test_minhash_leaves_unrelated_docs_alone(tmp_path):
    rng = np.random.default_rng(1)
    w = PoolWriter(tmp_path / "p")
    for _ in range(40):
        w.add(rng.integers(0, 250, size=300).astype(DTYPE))
    w.close()
    dup = minhash_duplicates(DocPool(tmp_path / "p"), n_perm=64, bands=16)
    assert (dup != -1).sum() == 0


def test_semdedup_collapses_identical_embeddings(tmp_path):
    w = PoolWriter(tmp_path / "p")
    for _ in range(30):
        w.add(np.arange(20, dtype=DTYPE))
    w.close()
    p = DocPool(tmp_path / "p")
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3, 16))
    emb = np.repeat(base, 10, axis=0)  # three clusters of ten identical vectors
    dup = semdedup_duplicates(p, emb, n_clusters=3, eps=0.01)
    assert (dup == -1).sum() == 3, "one representative per cluster expected"


# ---------------------------------------------------------------------------
# shard writing
# ---------------------------------------------------------------------------


def test_shards_respect_order_and_token_cap(pool, tmp_path):
    ids = np.array([5, 2, 9], dtype=np.int64)
    out = tmp_path / "arm"
    n = write_shards_from_ids(pool, ids, out, "train", shard_tokens=1_000_000)
    written = np.fromfile(out / "train_00000.bin", dtype=DTYPE)
    expected = np.concatenate([pool.doc(i) for i in ids])
    assert n == len(expected)
    assert np.array_equal(written, expected), "document order was not preserved"

    capped = write_shards_from_ids(pool, ids, tmp_path / "b", "train",
                                   max_tokens=30, shard_tokens=1_000_000)
    assert capped == 30


# ---------------------------------------------------------------------------
# model and optimiser
# ---------------------------------------------------------------------------


def test_model_forward_backward_and_loss_shape():
    cfg = GPTConfig(vocab_size=256, n_layer=2, n_head=2, n_embd=32, seq_len=16)
    m = GPT(cfg)
    x = torch.randint(0, 256, (2, 16))
    logits, loss = m(x, x)
    assert logits.shape == (2, 16, 256)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_param_groups_route_embeddings_away_from_muon():
    cfg = GPTConfig(vocab_size=256, n_layer=2, n_head=2, n_embd=32, seq_len=16)
    m = GPT(cfg)
    muon, adamw = m.param_groups()
    assert all(p.ndim == 2 for p in muon)
    embeds = {id(m.wte.weight), id(m.lm_head.weight)}
    assert not (embeds & {id(p) for p in muon}), "embeddings must not go to Muon"
    assert embeds <= {id(p) for p in adamw}


def test_newton_schulz_approximately_orthogonalises():
    g = torch.randn(32, 16)
    o = zeropower_via_newtonschulz5(g, steps=8)
    s = torch.linalg.svdvals(o)
    assert s.max() < 1.6 and s.min() > 0.4, f"singular values not flattened: {s}"


def test_muon_step_changes_weights():
    w = torch.nn.Parameter(torch.randn(8, 4))
    opt = Muon([w], lr=0.1)
    before = w.detach().clone()
    w.grad = torch.randn(8, 4)
    opt.step()
    assert not torch.allclose(before, w.detach())


def test_non_embedding_param_count_excludes_embeddings():
    cfg = GPTConfig(vocab_size=1000, n_layer=2, n_head=2, n_embd=32, seq_len=16)
    m = GPT(cfg)
    total = sum(p.numel() for p in m.parameters())
    assert m.n_params(True) == total - 2 * 1000 * 32
