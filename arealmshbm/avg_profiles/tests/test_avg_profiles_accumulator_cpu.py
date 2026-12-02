"""test_avg_profiles_accumulator_cpu.py — the host accumulator behind
step 1's CPU average, and the disk-reading CPU supercall built on it.

What is pinned here:

  * ``HostPackedProfileAccumulator`` fed one session slab at a time
    (the order the CPU stage pipeline feeds it) sums exactly the
    unpacked bits, for D values that are and are not multiples of 8;
  * ``avg_profiles_from_host_accumulator`` takes the mean in place
    (bit-equal to the unpacked sum times ``fp32(1/n)``) and writes the
    ``.npy`` pair byte-for-byte as ``np.save`` does, once: a second
    finalize raises and leaves the means alone, ``add`` refuses further
    sessions;
  * sessions arrive per subject in slot order, the finalize refuses an
    incomplete subject, and every documented precondition raises a
    named error before anything is folded in;
  * the disk-reading ``avg_profiles(backend='cpu')`` gives the same
    mean, skips missing ids, decodes at most ``_DECODE_AHEAD`` subjects
    ahead of the fold, and refuses a cohort whose files disagree.

The finalize and supercall cases skip when the shipped ``avg_mesh``
bundle is not staged in this checkout (see ``arealmshbm/data/README.md``).

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest

from arealmshbm.avg_profiles.avg_profiles import (
    AvgProfilesResult,
    HostPackedProfileAccumulator,
    _hemi_vert_counts,
    _iter_decoded_subjects,
    avg_profiles,
    avg_profiles_from_host_accumulator,
)
from arealmshbm.data_io.profile_io import profile_path
from arealmshbm.data_io.tests._profile_fixture import write_binary_profile

# The package re-exports the ``avg_profiles`` function under the
# module's name, so ``import ... as`` would bind the function.
avg_mod = importlib.import_module("arealmshbm.avg_profiles.avg_profiles")


def _mesh_or_skip():
    """(V_lh, V_rh) for the test mesh, or skip when unstaged."""
    try:
        return _hemi_vert_counts()
    except FileNotFoundError as exc:      # pragma: no cover - env-dependent
        pytest.skip(f"avg_mesh bundle not staged: {exc}")


def _random_profile(rng, T, N, D):
    """Random binary ``(T, N, D)`` + its LSB-first packed bytes."""
    bits = (rng.random((T, N, D)) < 0.3).astype(np.uint8)
    packed = np.ascontiguousarray(
        np.packbits(bits, axis=-1, bitorder="little"))
    return bits, packed


def _feed(subjects_packed, V_lh, V_rh, D):
    """Feed the accumulator the way the stage pipeline does: one
    session slab at a time, in (subject, session) order."""
    acc = HostPackedProfileAccumulator(V_lh, V_rh, D,
                                       int(subjects_packed[0].shape[0]))
    for packed in subjects_packed:
        for t in range(packed.shape[0]):
            acc.add(t, packed[t])
    return acc


def _reference_mean(subjects_bits, V_lh):
    """The unpacked oracle: fp32 sum of the bits, times ``fp32(1/n)``."""
    total = sum(b.astype(np.float32).sum(axis=0) for b in subjects_bits)
    n = sum(b.shape[0] for b in subjects_bits)
    mean = total * np.float32(1.0 / n)
    return mean[:V_lh], mean[V_lh:]


# ─────────────────────────────────────────────────────────────────────
# Accumulator — no mesh needed
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("D", [8, 13, 64, 1175])
def test_session_folds_sum_the_unpacked_bits(D):
    V_lh, V_rh = 5, 9
    rng = np.random.default_rng(3 + D)
    profiles = [_random_profile(rng, 2, V_lh + V_rh, D) for _ in range(3)]

    acc = _feed([p for _, p in profiles], V_lh, V_rh, D)

    assert acc.n_pairs == 6 and acc.n_subjects == 3
    total = sum(b.astype(np.float32).sum(axis=0) for b, _ in profiles)
    assert np.array_equal(acc.lh, total[:V_lh])
    assert np.array_equal(acc.rh, total[V_lh:])


def test_add_validation_folds_nothing_it_refuses():
    V_lh, V_rh, D = 3, 4, 13
    N = V_lh + V_rh
    with pytest.raises(ValueError, match="must all be positive"):
        HostPackedProfileAccumulator(V_lh, V_rh, 0, 1)
    with pytest.raises(ValueError, match="must all be positive"):
        HostPackedProfileAccumulator(V_lh, V_rh, D, 0)
    acc = HostPackedProfileAccumulator(V_lh, V_rh, D, 2)
    assert acc.D_bytes == 2
    ones = np.full((N, 2), 0xFF, dtype=np.uint8)
    with pytest.raises(ValueError, match="must be a numpy ndarray"):
        acc.add(0, ones.tolist())
    with pytest.raises(ValueError, match="slab shape"):
        acc.add(0, np.zeros((N + 1, 2), np.uint8))
    with pytest.raises(ValueError, match="slab shape"):
        acc.add(0, np.zeros(N * 2, np.uint8))
    with pytest.raises(ValueError, match="bytes per row"):
        acc.add(0, np.zeros((N, 1), np.uint8))
    with pytest.raises(ValueError, match="bytes per row"):
        acc.add(0, np.zeros((N, 3), np.uint8))
    with pytest.raises(ValueError, match="must be uint8"):
        acc.add(0, ones.astype(np.int16))
    # Sessions arrive per subject in slot order 0..num_sess-1.
    with pytest.raises(ValueError, match="slot 1 arrived where 0 was due"):
        acc.add(1, ones)
    assert acc.n_pairs == 0
    assert not acc.lh.any() and not acc.rh.any()

    acc.add(0, ones)
    with pytest.raises(ValueError, match="slot 0 arrived where 1 was due"):
        acc.add(0, ones)
    assert acc.n_pairs == 1 and acc.n_subjects == 0
    acc.add(1, ones)
    assert acc.n_pairs == 2 and acc.n_subjects == 1
    # Two sessions of every bit set; the padding bits past D are ignored.
    assert np.array_equal(acc.lh, np.full((V_lh, D), 2, np.float32))
    assert np.array_equal(acc.rh, np.full((V_rh, D), 2, np.float32))


def test_a_strided_slab_is_folded_like_a_contiguous_one():
    """A row block of a bigger array (the leaf's chunk is one) or a
    strided view folds the same bits."""
    V_lh, V_rh, D = 4, 6, 21
    N = V_lh + V_rh
    rng = np.random.default_rng(5)
    _, packed = _random_profile(rng, 1, N, D)
    wide = np.zeros((N, 2 * packed.shape[2]), np.uint8)
    wide[:, ::2] = packed[0]
    a = HostPackedProfileAccumulator(V_lh, V_rh, D, 1)
    b = HostPackedProfileAccumulator(V_lh, V_rh, D, 1)
    a.add(0, packed[0])
    b.add(0, wide[:, ::2])
    assert np.array_equal(a.lh, b.lh) and np.array_equal(a.rh, b.rh)


# ─────────────────────────────────────────────────────────────────────
# Finalize — needs the mesh bundle
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n_sub", [1, 3])
def test_mean_matches_the_unpacked_oracle_and_np_save(tmp_path, n_sub):
    V_lh, V_rh = _mesh_or_skip()
    N, D = V_lh + V_rh, 13
    rng = np.random.default_rng(99 + n_sub)
    profiles = [_random_profile(rng, 2, N, D) for _ in range(n_sub)]
    ref_lh, ref_rh = _reference_mean([b for b, _ in profiles], V_lh)

    acc = _feed([p for _, p in profiles], V_lh, V_rh, D)
    res = avg_profiles_from_host_accumulator(acc, tmp_path, save=True)

    assert isinstance(res, AvgProfilesResult)
    # The mean is taken in place: the result's arrays ARE the sums.
    assert res.lh_avg is acc.lh and res.rh_avg is acc.rh
    assert res.lh_avg_dev is None and res.rh_avg_dev is None
    assert np.array_equal(res.lh_avg, ref_lh)
    assert np.array_equal(res.rh_avg, ref_rh)

    assert res.writer.wait() == (res.lh_path, res.rh_path)
    expect = tmp_path / "expect.npy"
    np.save(expect, ref_lh, allow_pickle=False)
    assert expect.read_bytes() == res.lh_path.read_bytes()
    assert np.array_equal(np.load(res.rh_path), ref_rh)

    # Once only: no more sessions, and a retry must not divide again.
    with pytest.raises(RuntimeError, match="already taken"):
        acc.add(0, profiles[0][1][0])
    with pytest.raises(RuntimeError, match="already taken"):
        avg_profiles_from_host_accumulator(acc, tmp_path, save=False)
    assert np.array_equal(acc.lh, ref_lh)


def test_finalize_validation(tmp_path):
    V_lh, V_rh = _mesh_or_skip()
    N = V_lh + V_rh
    acc = HostPackedProfileAccumulator(V_lh, V_rh, 13, 2)
    with pytest.raises(ValueError, match="no session was accumulated"):
        avg_profiles_from_host_accumulator(acc, tmp_path, save=False)
    acc.add(0, np.zeros((N, 2), np.uint8))
    with pytest.raises(ValueError, match="last subject is incomplete"):
        avg_profiles_from_host_accumulator(acc, tmp_path, save=False)
    other = HostPackedProfileAccumulator(V_lh + 1, V_rh, 13, 1)
    other.add(0, np.zeros((N + 1, 2), np.uint8))
    with pytest.raises(ValueError, match="hemi sizes"):
        avg_profiles_from_host_accumulator(other, tmp_path, save=False)
    acc.add(1, np.zeros((N, 2), np.uint8))

    # save=False writes nothing but still names the canonical paths.
    res = avg_profiles_from_host_accumulator(acc, tmp_path, save=False)
    assert res.writer is None
    assert not res.lh_path.exists()
    assert res.lh_path.name == "lh_avg_profile.npy"


# ─────────────────────────────────────────────────────────────────────
# Disk-reading supercall — needs the mesh bundle
# ─────────────────────────────────────────────────────────────────────
def _write_cohort(tmp_path, ids, T, N, D, seed=7):
    rng = np.random.default_rng(seed)
    bits = {}
    for s in ids:
        b, _ = _random_profile(rng, T, N, D)
        write_binary_profile(profile_path(tmp_path, str(s)), b)
        bits[s] = b
    return bits


def test_disk_supercall_matches_the_oracle_and_skips_missing_ids(tmp_path):
    V_lh, V_rh = _mesh_or_skip()
    N, D, T = V_lh + V_rh, 13, 2
    bits = _write_cohort(tmp_path, (1, 3, 4), T, N, D)     # id 2 missing
    ref_lh, ref_rh = _reference_mean(list(bits.values()), V_lh)

    res = avg_profiles(out_dir=tmp_path, num_sub=4, num_sess=T,
                       verbose=False, backend="cpu")

    assert np.array_equal(res.lh_avg, ref_lh)
    assert np.array_equal(res.rh_avg, ref_rh)
    # The supercall joins its own write.
    assert res.writer.wait() == (res.lh_path, res.rh_path)
    assert np.array_equal(np.load(res.lh_path), ref_lh)
    assert np.array_equal(np.load(res.rh_path), ref_rh)


def test_disk_decodes_stay_a_bounded_window_ahead(tmp_path, monkeypatch):
    """Decodes are submitted at most ``_DECODE_AHEAD`` subjects ahead of
    the one being folded -- the cohort is never decoded whole."""
    V_lh, V_rh = _mesh_or_skip()
    N, D, T = V_lh + V_rh, 9, 1
    _write_cohort(tmp_path, range(1, 7), T, N, D)
    started: list = []
    real_read = avg_mod.read_subject_profile_packed_tnd

    def _read(p):
        started.append(p)
        return real_read(p)

    monkeypatch.setattr(avg_mod, "read_subject_profile_packed_tnd", _read)
    monkeypatch.setattr(avg_mod, "_DECODE_AHEAD", 2)

    seen = []
    for k, (sub, packed, D_got) in enumerate(_iter_decoded_subjects(
            tmp_path, 6, T, V_lh, V_rh, verbose=False)):
        assert len(started) <= k + 1 + 2, (k, len(started))
        assert D_got == D and packed.shape == (T, N, (D + 7) // 8)
        seen.append(sub)
    assert seen == [1, 2, 3, 4, 5, 6]
    assert len(started) == 6


def test_disk_supercall_refuses_a_disagreeing_cohort(tmp_path):
    V_lh, V_rh = _mesh_or_skip()
    N = V_lh + V_rh
    with pytest.raises(FileNotFoundError, match="no per-subject .b2nd"):
        avg_profiles(out_dir=tmp_path, num_sub=3, num_sess=2,
                     verbose=False)

    _write_cohort(tmp_path, (1,), 2, N, 13)
    with pytest.raises(ValueError, match="has T=2 but num_sess=3"):
        avg_profiles(out_dir=tmp_path, num_sub=1, num_sess=3,
                     verbose=False)

    _write_cohort(tmp_path, (2,), 2, N, 14)                # same D_bytes
    with pytest.raises(ValueError, match="D mismatch"):
        avg_profiles(out_dir=tmp_path, num_sub=2, num_sess=2,
                     verbose=False)

    _write_cohort(tmp_path, (2,), 2, N + 1, 13)
    with pytest.raises(ValueError, match="but the mesh"):
        avg_profiles(out_dir=tmp_path, num_sub=2, num_sess=2,
                     verbose=False)
