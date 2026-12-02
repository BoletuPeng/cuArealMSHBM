"""_kernels.py

Numba kernels for the per-session FC-profile leaf — each appears
exactly once.

    _zscore_unit_norm_columns_kernel(x_TxN, out_TxN)
        Per-column zero-mean + L2-unit-norm. Reductions in fp64,
        storage in fp32. Equivalent to
        ``(x - x.mean(0, fp64)) / sqrt(((x-mean)**2).sum(0, fp64))``.

    _nan_to_zero_kernel(x_2d)
        Replace NaN / ±Inf with 0.0 in place. (Constant-vertex BOLD
        produces a zero-variance column, which propagates to NaN in
        the correlation matrix; we want it to score zero, not blow up
        the threshold step.)

    _binarize_mwzero_pack_kernel(corr_KxV, mw_v, threshold, packed_VxDb)
        ``corr >= threshold`` straight to the on-disk bytes: vertex-major
        ``(V, ⌈K/8⌉)`` uint8, cell ``k`` -> bit ``(k & 7)`` of byte
        ``(k >> 3)`` (``numpy.packbits(bitorder='little')``), medial-wall
        rows zero. The host twin of ``_kernels_gpu.binarize_mwzero_pack_cupy``.

    exact_kth_smallest(arrays, kth)
        Exact ``np.partition(<all of arrays, flattened>, kth)[kth]`` by
        two parallel radix-histogram passes over an order-preserving
        uint32 key, reading the arrays in place (no concatenation, no
        permutation buffer). The host twin of
        ``_kernels_gpu.exact_kth_smallest_cupy``, under the same
        ``+-0.0`` / NaN conventions.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numba import get_num_threads, njit, prange


@njit(cache=True, parallel=True)
def _zscore_unit_norm_columns_kernel(x_TxN, out_TxN):
    T = x_TxN.shape[0]
    N = x_TxN.shape[1]
    inv_T = 1.0 / T
    for j in prange(N):
        s = 0.0
        for i in range(T):
            s += x_TxN[i, j]
        m = s * inv_T
        ss = 0.0
        for i in range(T):
            d = float(x_TxN[i, j]) - m
            ss += d * d
        if ss > 0.0:
            inv_norm = np.float32(1.0 / np.sqrt(ss))
        else:
            inv_norm = np.float32(np.inf)
        m32 = np.float32(m)
        for i in range(T):
            out_TxN[i, j] = (x_TxN[i, j] - m32) * inv_norm


@njit(cache=True, parallel=True)
def _nan_to_zero_kernel(x_2d):
    M = x_2d.shape[0]
    N = x_2d.shape[1]
    for i in prange(M):
        for j in range(N):
            v = x_2d[i, j]
            if v != v or v == np.float32(np.inf) or v == np.float32(-np.inf):
                x_2d[i, j] = np.float32(0.0)


# Vertices per task: a task's output rows (64 × ⌈K/8⌉ bytes, 9.4 KB at
# K = 1175) stay in L1 while it walks the K rows of corr, reading a
# contiguous 256 B run of each.
_PACK_BLOCK_V = 64


@njit(cache=True, parallel=True)
def _binarize_mwzero_pack_kernel(corr_KxV, mw_v, threshold, packed_VxDb):
    K = corr_KxV.shape[0]
    V = corr_KxV.shape[1]
    D_bytes = packed_VxDb.shape[1]
    thr = np.float32(threshold)
    n_blocks = (V + _PACK_BLOCK_V - 1) // _PACK_BLOCK_V
    for b in prange(n_blocks):
        v0 = b * _PACK_BLOCK_V
        v1 = min(v0 + _PACK_BLOCK_V, V)
        for v in range(v0, v1):
            for j in range(D_bytes):
                packed_VxDb[v, j] = 0
        for k in range(K):
            kb = k >> 3
            bit = np.uint8(1 << (k & 7))
            for v in range(v0, v1):
                if mw_v[v] == 0 and corr_KxV[k, v] >= thr:
                    packed_VxDb[v, kb] |= bit


# ---------------------------------------------------------------------
# Exact k-th smallest fp32 by two radix-histogram passes
# ---------------------------------------------------------------------
# The key transform and its corner cases (ties, +-inf, the +-0.0
# latitude, NaN) are those of ``_kernels_gpu.exact_kth_smallest_cupy``;
# see the comment block there. Here: 16 + 16 bits, one private
# 2**16-bin histogram per chunk (512 KB, L2-resident), chunks reduced
# per bin after the pass.
_RADIX_BITS = 16
_RADIX_NBINS = 1 << _RADIX_BITS


@njit(cache=True, parallel=True)
def _radix_hist_kernel(u, prefix, prefix_mask, shift, n_chunks, hist):
    # hist[b] += #{i : key & prefix_mask == prefix, (key >> shift) & 0xFFFF == b}
    # with key the order-preserving map of the fp32 bit pattern u[i].
    # All arithmetic in int64: the uint32 bit tricks would otherwise go
    # through numba's integer widening.
    n = u.size
    part = np.zeros((n_chunks, _RADIX_NBINS), dtype=np.int64)
    for c in prange(n_chunks):
        s = c * n // n_chunks
        e = (c + 1) * n // n_chunks
        for i in range(s, e):
            w = np.int64(u[i])
            if w >= 0x80000000:
                key = w ^ 0xFFFFFFFF
            else:
                key = w | 0x80000000
            if (key & prefix_mask) == prefix:
                part[c, (key >> shift) & (_RADIX_NBINS - 1)] += 1
    for b in prange(_RADIX_NBINS):
        acc = 0
        for c in range(n_chunks):
            acc += part[c, b]
        hist[b] += acc


def exact_kth_smallest(arrays: Sequence[np.ndarray], kth: int) -> np.float32:
    """``np.partition(np.concatenate([a.ravel() for a in arrays]), kth)[kth]``,
    exactly, without the concatenation.

    Parameters
    ----------
    arrays : sequence of np.ndarray
        fp32 C-contiguous arrays of any shape, ranked jointly.
    kth : int
        0-based rank in ASCENDING order over all their elements.
    """
    views = []
    for a in arrays:
        if a.dtype != np.float32:
            raise ValueError(f"exact_kth_smallest: arrays must be fp32; got {a.dtype}")
        if not a.flags["C_CONTIGUOUS"]:
            raise ValueError("exact_kth_smallest: arrays must be C-contiguous")
        views.append(a.reshape(-1).view(np.uint32))
    n = sum(v.size for v in views)
    k = int(kth)
    if not (0 <= k < n):
        raise ValueError(f"exact_kth_smallest: kth={k} out of range for size {n}")

    n_chunks = get_num_threads()
    prefix = 0
    prefix_mask = 0
    rank = k
    for shift in (_RADIX_BITS, 0):
        hist = np.zeros(_RADIX_NBINS, dtype=np.int64)
        for v in views:
            _radix_hist_kernel(v, prefix, prefix_mask, shift, n_chunks, hist)
        cum = np.cumsum(hist)
        b = int(np.searchsorted(cum, rank, side="right"))
        rank -= int(cum[b - 1]) if b > 0 else 0
        prefix |= b << shift
        prefix_mask |= (_RADIX_NBINS - 1) << shift

    u = (prefix & 0x7FFFFFFF) if (prefix & 0x80000000) else (~prefix & 0xFFFFFFFF)
    return np.asarray([u], dtype=np.uint32).view(np.float32)[0]
