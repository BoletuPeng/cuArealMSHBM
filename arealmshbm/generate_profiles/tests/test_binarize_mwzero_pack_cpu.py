"""test_binarize_mwzero_pack_cpu.py — bit-exact gate for the CPU leaf's
fused binarize + MW-zero + pack (``profiles._pack_session_profile`` over
``_kernels._binarize_mwzero_pack_kernel``).

Oracle: the unfused host chain, end to end —

    bin_KxV  = (corr_KxV >= threshold).astype(fp32)   # binarize
    bin_KxV[:, mars == 1] = 0                         # MW columns
    bin_VxK  = np.ascontiguousarray(bin_KxV.T)        # vertex-major
    packed   = np.packbits(bin_VxK.astype(uint8), axis=-1, bitorder='little')

with lh rows stacked above rh rows. Checked with ``np.array_equal`` at
the production shape (K = 1175, V = 40962 per hemisphere), on small
shapes with K not a multiple of 8, with ties at the threshold, empty /
full / dense medial walls and all-above / all-below thresholds. Plus
the MARS_label size contract.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""

from __future__ import annotations

import numpy as np
import pytest

from arealmshbm.generate_profiles.profiles import _pack_session_profile


def _oracle(lh_corr, rh_corr, threshold, lh_mars, rh_mars) -> np.ndarray:
    out = []
    for corr, mars in ((lh_corr, lh_mars), (rh_corr, rh_mars)):
        bin_KxV = (corr >= np.float32(threshold)).astype(np.float32)
        bin_KxV[:, np.asarray(mars).ravel() == 1] = 0.0
        bin_VxK = np.ascontiguousarray(bin_KxV.T)
        out.append(np.packbits(bin_VxK.astype(np.uint8), axis=-1,
                               bitorder="little"))
    return np.concatenate(out, axis=0)


def _mars(V: int, mw_idx) -> np.ndarray:
    """(V,) MARS_label: 1 at mw_idx (medial wall), 2 (cortex) elsewhere."""
    mars = np.full(V, 2, dtype=np.int32)
    mars[np.asarray(mw_idx, dtype=np.int64)] = 1
    return mars


def _check(lh_corr, rh_corr, threshold, lh_mars, rh_mars) -> np.ndarray:
    got = _pack_session_profile(lh_corr, rh_corr, np.float32(threshold),
                                lh_mars, rh_mars)
    K = lh_corr.shape[0]
    assert got.dtype == np.uint8 and got.flags.c_contiguous
    assert got.shape == (lh_corr.shape[1] + rh_corr.shape[1], (K + 7) // 8)
    assert np.array_equal(
        got, _oracle(lh_corr, rh_corr, threshold, lh_mars, rh_mars))
    return got


def test_bit_exact_production_shape():
    rng = np.random.default_rng(0xC0FFEE)
    K, V = 1175, 40962
    lh = rng.standard_normal((K, V), dtype=np.float32)
    rh = rng.standard_normal((K, V), dtype=np.float32)
    thr = np.float32(np.quantile(np.concatenate([lh, rh], axis=1), 0.9))
    lh_mars = _mars(V, np.flatnonzero(rng.random(V) < 0.07))
    rh_mars = _mars(V, np.flatnonzero(rng.random(V) < 0.07))
    _check(lh, rh, thr, lh_mars, rh_mars)


@pytest.mark.parametrize("K", [1, 7, 8, 9, 63, 65, 130])
@pytest.mark.parametrize("V_lh,V_rh", [(1, 1), (5, 3), (64, 63), (129, 200)])
def test_bit_exact_small_shapes(K, V_lh, V_rh):
    rng = np.random.default_rng(K * 1000 + V_lh + V_rh)
    lh = rng.standard_normal((K, V_lh), dtype=np.float32)
    rh = rng.standard_normal((K, V_rh), dtype=np.float32)
    lh_mars = _mars(V_lh, np.flatnonzero(rng.random(V_lh) < 0.2))
    rh_mars = _mars(V_rh, np.flatnonzero(rng.random(V_rh) < 0.2))
    got = _check(lh, rh, 0.3, lh_mars, rh_mars)
    # Padding bits past K in the last byte are zero.
    if K % 8:
        assert not (got[:, -1] >> (K % 8)).any()


def test_ties_at_the_threshold_are_kept():
    """``>=``: a cell equal to the threshold is a 1."""
    K, V = 16, 70
    lh = np.full((K, V), 0.25, dtype=np.float32)
    rh = np.zeros((K, V), dtype=np.float32)
    rh[::3, ::5] = 0.25
    got = _check(lh, rh, 0.25, _mars(V, []), _mars(V, []))
    assert np.all(got[:V] == 0xFF)


@pytest.mark.parametrize("threshold", [-np.inf, np.inf])
def test_all_above_and_all_below(threshold):
    rng = np.random.default_rng(5)
    K, V = 13, 90
    lh = rng.standard_normal((K, V), dtype=np.float32)
    rh = rng.standard_normal((K, V), dtype=np.float32)
    _check(lh, rh, threshold, _mars(V, [0, 89]), _mars(V, []))


@pytest.mark.parametrize("mw", ["none", "all", "dense"])
def test_medial_wall_rows_are_zero(mw):
    rng = np.random.default_rng(6)
    K, V = 20, 150
    lh = rng.standard_normal((K, V), dtype=np.float32)
    rh = rng.standard_normal((K, V), dtype=np.float32)
    idx = {"none": [], "all": np.arange(V),
           "dense": np.flatnonzero(rng.random(V) < 0.6)}[mw]
    got = _check(lh, rh, -1.0, _mars(V, idx), _mars(V, idx))
    mw_rows = np.zeros(V, dtype=bool)
    mw_rows[np.asarray(idx, dtype=np.int64)] = True
    assert not got[:V][mw_rows].any() and not got[V:][mw_rows].any()


def test_oversized_mars_is_refused():
    """MARS_label.size must equal V_h: an oversized one would put the
    medial wall on a wrong-vertex prefix."""
    K, V_lh, V_rh = 4, 16, 12
    lh = np.zeros((K, V_lh), dtype=np.float32)
    rh = np.zeros((K, V_rh), dtype=np.float32)
    with pytest.raises(ValueError, match="lh MARS_label.size"):
        _pack_session_profile(lh, rh, np.float32(0.0),
                              _mars(V_lh + 8, [3, 5]), _mars(V_rh, []))


def test_undersized_mars_is_refused():
    K, V_lh, V_rh = 4, 16, 12
    lh = np.zeros((K, V_lh), dtype=np.float32)
    rh = np.zeros((K, V_rh), dtype=np.float32)
    with pytest.raises(ValueError, match="rh MARS_label.size"):
        _pack_session_profile(lh, rh, np.float32(0.0),
                              _mars(V_lh, []), _mars(V_rh - 2, []))
