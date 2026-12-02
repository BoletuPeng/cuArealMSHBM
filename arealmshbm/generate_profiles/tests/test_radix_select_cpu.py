"""test_radix_select_cpu.py

The CPU radix-histogram selector must return **exactly** what
``np.partition(<the arrays, concatenated>, kth)[kth]`` returns -- it
feeds the ``>=`` compare that decides every bit of the packed profile,
so "close" is wrong.

Covered: random normal, joint ranking across several arrays of
different shapes (an empty one included), heavy ties, an all-equal
array, extremes (``+-inf``, denormals, ``+-FLT_MAX``), ``kth`` at both
ends, a size sweep from 1 to 1e7, the threshold wrapper's rank
arithmetic, and the production ``(1175, 40962)`` lh / rh pair once.
The ``+-0.0`` convention (this selector orders ``-0.0`` below ``+0.0``,
numpy treats them equal) is pinned as *numerically* equal, which is
all the downstream ``>=`` can observe.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

import numpy as np
import pytest

from arealmshbm.generate_profiles._kernels import exact_kth_smallest
from arealmshbm.generate_profiles.profiles import (
    _threshold_top_fraction,
    top_fraction_rank,
)


def _oracle(arrays, kth: int) -> float:
    flat = np.concatenate([np.asarray(a).ravel() for a in arrays])
    return float(np.partition(flat, kth)[kth])


def _check(arrays, kth: int) -> None:
    got = float(exact_kth_smallest(arrays, kth))
    want = _oracle(arrays, kth)
    if np.isnan(want):
        assert np.isnan(got)
    else:
        # ``==`` and not array_equal: -0.0 == 0.0 is the documented
        # latitude, and it is invisible to the ``>=`` this feeds.
        assert got == want, (kth, got, want)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 31, 32, 33, 255, 1000, 65537,
                               1_000_003])
def test_matches_np_partition_on_random_normal(n):
    rng = np.random.default_rng(n)
    a = rng.standard_normal(n).astype(np.float32)
    for kth in {0, n // 3, n // 2, n - 1}:
        _check((a,), kth)


def test_ten_million_elements():
    rng = np.random.default_rng(7)
    n = 10_000_000
    a = rng.standard_normal(n).astype(np.float32)
    for kth in (0, 1, n // 10, n - 1):
        _check((a,), kth)


def test_joint_rank_across_arrays():
    """Several arrays ranked as one, whatever their shapes; an empty
    member contributes nothing."""
    rng = np.random.default_rng(5)
    arrays = (
        rng.standard_normal((13, 77)).astype(np.float32),
        np.empty((0, 4), dtype=np.float32),
        (rng.standard_normal(5000) * 3 + 1).astype(np.float32),
        rng.standard_normal((2, 3, 41)).astype(np.float32),
    )
    n = sum(a.size for a in arrays)
    for kth in (0, 1, n // 7, n // 2, n - 2, n - 1):
        _check(arrays, kth)


def test_heavy_ties():
    """Quantized data: 8 distinct values over 2 M elements, split in two."""
    rng = np.random.default_rng(3)
    a = rng.integers(0, 8, size=2_000_000).astype(np.float32) * np.float32(0.125)
    halves = (a[:1_234_567], a[1_234_567:])
    for kth in (0, 1, 999_999, 1_999_999):
        _check(halves, kth)


@pytest.mark.parametrize("v", [0.0, -0.0, 1.0, -3.5, np.inf, -np.inf])
def test_all_equal(v):
    a = np.full(100_000, v, dtype=np.float32)
    for kth in (0, 50_000, 99_999):
        assert float(exact_kth_smallest((a,), kth)) == float(v)


def test_extremes_are_ordered_like_numpy():
    a = np.array([np.inf, -np.inf, 0.0, -0.0,
                  np.float32(1e-45),                 # denormal
                  -np.float32(1e-45),
                  np.finfo(np.float32).max,
                  -np.finfo(np.float32).max,
                  np.finfo(np.float32).tiny], dtype=np.float32)
    for kth in range(a.size):
        _check((a,), kth)


def test_mixed_signed_zeros_are_numerically_equal():
    """-0.0 sorts below +0.0 here and numpy calls them equal; both
    answers are the same number, which is all ``>=`` can see."""
    a = np.array([-0.0, 0.0, -0.0, 0.0, 1.0, -1.0], dtype=np.float32)
    for kth in range(a.size):
        _check((a,), kth)


def test_rejects_bad_input():
    a = np.zeros(16, dtype=np.float32)
    with pytest.raises(ValueError, match="fp32"):
        exact_kth_smallest((np.zeros(16, dtype=np.float64),), 0)
    with pytest.raises(ValueError, match="out of range"):
        exact_kth_smallest((a,), 16)
    with pytest.raises(ValueError, match="out of range"):
        exact_kth_smallest((a,), -1)
    with pytest.raises(ValueError, match="C-contiguous"):
        exact_kth_smallest((np.zeros((4, 8), dtype=np.float32)[:, ::2],), 0)


def test_threshold_wrapper_ranks_lh_and_rh_jointly():
    rng = np.random.default_rng(11)
    lh = rng.standard_normal((37, 211)).astype(np.float32)
    rh = rng.standard_normal((37, 190)).astype(np.float32)
    numel = lh.size + rh.size
    for frac in (0.1, 0.05, 0.5, 1.0, 1e-6):
        kth = numel - top_fraction_rank(numel, frac)
        got = float(_threshold_top_fraction((lh, rh), frac))
        assert got == _oracle((lh, rh), kth), frac


def test_production_shape_matches_np_partition():
    """The real lh / rh pair, (1175, 40962) each, 96.3 M elements."""
    K, V = 1175, 40962
    rng = np.random.default_rng(0)
    lh = rng.standard_normal((K, V), dtype=np.float32) * np.float32(0.3)
    rh = rng.standard_normal((K, V), dtype=np.float32) * np.float32(0.3)
    numel = lh.size + rh.size
    kth = numel - top_fraction_rank(numel, 0.1)
    got = exact_kth_smallest((lh, rh), kth)
    want = np.partition(np.concatenate([lh, rh], axis=1).ravel(), kth)[kth]
    assert got.view(np.uint32) == want.view(np.uint32)
