"""profiles.py

CPU supercall for per-session FC-profile generation. Takes one
session's decoded BOLD runs and returns the session's binarized
top-fraction profile already bit-packed — the ``(N, ⌈K/8⌉)`` uint8
chunk the per-subject ``.b2nd`` stores for that session. The caller
(step-1 pipeline) streams it into
:class:`arealmshbm.data_io.profile_io.SubjectProfileStreamWriter`.

numba kernels in :mod:`._kernels`, called directly; no cupy anywhere on
this path. The GPU path is a different shape entirely — one fused
whole-subject call, :mod:`.profiles_subject_gpu` — not a backend of
this function.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""

from __future__ import annotations

from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from ..data_io.load_avg_mesh import load_avg_mesh
from ._kernels import (
    _zscore_unit_norm_columns_kernel,
    _nan_to_zero_kernel,
    _binarize_mwzero_pack_kernel,
    exact_kth_smallest,
)


def _pack_session_profile(lh_corr_KxV: np.ndarray, rh_corr_KxV: np.ndarray,
                         threshold: np.float32,
                         lh_mars: np.ndarray, rh_mars: np.ndarray,
                         ) -> np.ndarray:
    """Binarize one session's ``(K, V_h)`` correlations at ``threshold``
    and pack them into the session's ``(V_lh + V_rh, ⌈K/8⌉)`` uint8 chunk.

    Cell ``k`` of vertex ``v`` is ``corr[k, v] >= threshold``, stored as
    bit ``(k & 7)`` of byte ``(k >> 3)`` in row ``v`` (lh rows first);
    the padding bits past ``K`` are zero. Rows at ``MARS_label == 1``
    (medial wall) are all-zero — the ``.b2nd`` contract step 2's
    ``SubjectProfileLoader`` checks on load. The GPU leaf writes the same
    bytes with ``binarize_mwzero_pack_cupy``.

    ``MARS_label`` must have exactly ``V_h`` entries per hemisphere: an
    oversized one would otherwise put the medial wall on a wrong-vertex
    prefix.
    """
    K, V_lh = lh_corr_KxV.shape
    V_rh = int(rh_corr_KxV.shape[1])
    mw = []
    for hemi, mars, V in (("lh", lh_mars, V_lh), ("rh", rh_mars, V_rh)):
        flat = np.asarray(mars).ravel()
        if flat.size != V:
            raise ValueError(
                f"{hemi} MARS_label.size={flat.size} != V_{hemi}={V}; "
                f"mesh/BOLD mismatch?")
        mw.append((flat == 1).astype(np.uint8))
    packed = np.empty((V_lh + V_rh, (K + 7) // 8), dtype=np.uint8)
    _binarize_mwzero_pack_kernel(lh_corr_KxV, mw[0], threshold, packed[:V_lh])
    _binarize_mwzero_pack_kernel(rh_corr_KxV, mw[1], threshold, packed[V_lh:])
    return packed


def _read_lines(p: Path) -> List[str]:
    with p.open("r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def _read_censor_vector(p: Path) -> np.ndarray:
    with p.open("r", encoding="utf-8") as f:
        rows = [ln.strip() for ln in f if ln.strip()]
    return np.asarray([int(r) for r in rows], dtype=np.int32)


class _SessionInputs(NamedTuple):
    """Inputs for one (sub, sess) compute call: the decoded runs, mesh
    metadata and censor vectors :func:`compute_profile_arrays` sets up
    before its per-run kernels.
    """
    lh_runs: List           # n_runs × (T, V_lh) host numpy
    rh_runs: List
    n_runs: int
    censor_runs: Optional[List]   # n_runs × (T,) int32 or None per run; None when all-keep.
    lh_mars: np.ndarray
    rh_mars: np.ndarray
    threshold_f: float


# The RSFC seeds are the fsaverage3 vertices. An icosphere's coarser
# levels are a prefix of its vertex list, so they are the first 642
# vertices (10·4³ + 2) of each fsaverage6 hemisphere.
N_SEED_VERTS = 642


def subject_seed_and_mw():
    """``(seed_idx, mw_mask, n_lh, n_rh)`` of the mesh.

    ``seed_idx`` is the ``(K,) int64`` **global** column index into the
    joint ``lh|rh`` axis: the first ``N_SEED_VERTS``
    vertices of each hemi whose ``MARS_label == 2``, with the rh block
    offset by ``n_lh``. ``mw_mask`` is ``(n_lh + n_rh,) uint8``, 1 at
    ``MARS_label == 1`` (medial wall). The GPU leaf gathers its seeds
    with it, and ``step1_runners.make_avg_accumulator`` sizes the
    cohort sums from it on both backends (``K`` = the packed ``D``).
    """
    lh_mars = np.asarray(load_avg_mesh("lh", "inflated")
                         ["MARS_label"]).ravel()
    rh_mars = np.asarray(load_avg_mesh("rh", "inflated")
                         ["MARS_label"]).ravel()
    n_lh = int(lh_mars.shape[0])
    n_rh = int(rh_mars.shape[0])
    lh_seed = np.flatnonzero(lh_mars[:N_SEED_VERTS] == 2).astype(np.int64)
    rh_seed = (np.flatnonzero(rh_mars[:N_SEED_VERTS] == 2).astype(np.int64)
               + np.int64(n_lh))
    seed_idx = np.concatenate([lh_seed, rh_seed])
    mw = np.concatenate([(lh_mars == 1), (rh_mars == 1)]).astype(np.uint8)
    return seed_idx, mw, n_lh, n_rh


def _load_session_inputs(out_dir,
                          sub: str,
                          sess: str,
                          threshold,
                          bold_runs,
                          ) -> _SessionInputs:
    """Mesh + censor setup for :func:`compute_profile_arrays` around
    the session's decoded BOLD runs.
    """
    out_dir = Path(out_dir)
    threshold_f = float(threshold)

    lh_mars = load_avg_mesh("lh", "inflated")["MARS_label"]
    rh_mars = load_avg_mesh("rh", "inflated")["MARS_label"]

    n_runs = len(bold_runs)
    lh_runs: List = [b[0] for b in bold_runs]
    rh_runs: List = [b[1] for b in bold_runs]

    # Censor list — the prefetcher does not cover it.
    censor_path = out_dir / "data_list" / "censor_list" / f"sub{sub}_sess{sess}.txt"
    censor_runs: Optional[List] = None
    if censor_path.exists():
        with censor_path.open("r", encoding="utf-8") as f:
            content = f.read().strip()
        if content and content.upper() != "NONE":
            outlier_paths = [ln.strip() for ln in content.splitlines() if ln.strip()]
            if len(outlier_paths) != n_runs:
                raise ValueError(
                    f"censor list has {len(outlier_paths)} runs, BOLD has {n_runs}"
                )
            censor_runs = [
                _read_censor_vector(Path(p)) if p.upper() != "NONE" else None
                for p in outlier_paths
            ]

    return _SessionInputs(
        lh_runs=lh_runs, rh_runs=rh_runs, n_runs=n_runs,
        censor_runs=censor_runs,
        lh_mars=lh_mars, rh_mars=rh_mars,
        threshold_f=threshold_f,
    )


def top_fraction_rank(numel: int, fraction: float) -> int:
    """1-indexed rank ``round(numel·fraction)`` (half up) in the
    descending order, clipped to ``[1, numel]``: the position of the
    cutoff that admits the top ``fraction`` of ``numel`` values. The CPU
    and GPU selects share it."""
    return max(1, min(int(np.floor(numel * float(fraction) + 0.5)), numel))


def _threshold_top_fraction(corrs: Sequence[np.ndarray],
                            fraction: float) -> np.float32:
    """Threshold value at rank :func:`top_fraction_rank` in the
    descending order over all entries of ``corrs`` jointly — the cutoff
    that admits the top ``fraction`` of them. ``corrs`` are fp32
    C-contiguous (the lh and rh ``(K, V_h)`` blocks), read in place by
    :func:`._kernels.exact_kth_smallest`.
    """
    numel = sum(int(c.size) for c in corrs)
    # k-th smallest = (numel-k)-th largest in ascending
    kth = numel - top_fraction_rank(numel, fraction)
    return exact_kth_smallest(corrs, kth)


def compute_profile_arrays(out_dir,
                            sub: str,
                            sess: str,
                            threshold: float,
                            bold_runs,
                            ):
    """Compute one (sub, sess) FC profile, bit-packed, WITHOUT writing.

    Parameters
    ----------
    threshold : float
        Fraction of the (K, V) correlations kept, in ``[0, 1]``.
    bold_runs : list of (lh_TxV, rh_TxV)
        The session's decoded host BOLD runs, as
        :class:`Step1BoldPrefetcher` hands them over. ``out_dir`` /
        ``sub`` / ``sess`` locate the session's censor list, which the
        prefetcher does not handle.

    Returns
    -------
    (packed, K)
        ``packed`` is the session's ``(V_lh + V_rh, ⌈K/8⌉)`` uint8
        C-contig chunk (see :func:`_pack_session_profile`), ready for
        ``SubjectProfileStreamWriter.write_session``; ``K`` is the seed
        count, the writer's ``D_unpacked``.

    CPU only; the GPU path is
    :func:`~arealmshbm.generate_profiles.profiles_subject_gpu.generate_subject_profiles_gpu`,
    a whole-subject call with its own entry point.
    """
    if not bold_runs:
        raise ValueError(f"sub{sub} sess{sess}: no BOLD runs")
    # Backend-mismatch guard: a caller can hand this CPU leaf device
    # buffers (e.g. straight out of ``iter_subject_bold_gpu``). They
    # would reach the numba kernel below and fail deep in numpy's
    # fancy-index / @ overloads with an opaque error. Surface a named
    # TypeError at the boundary.
    # ``type(...).__module__`` avoids a cupy import on CPU-only systems.
    if type(bold_runs[0][0]).__module__.startswith("cupy"):
        raise TypeError(
            "compute_profile_arrays: bold_runs contains "
            "device cupy arrays — this leaf is CPU-only. Convert to "
            "host numpy first, or use generate_subject_profiles_gpu "
            "for the GPU path."
        )
    inputs = _load_session_inputs(
        out_dir=out_dir,
        sub=sub, sess=sess, threshold=threshold,
        bold_runs=bold_runs,
    )
    lh_runs = inputs.lh_runs
    rh_runs = inputs.rh_runs
    n_runs = inputs.n_runs
    censor_runs = inputs.censor_runs
    lh_mars = inputs.lh_mars
    rh_mars = inputs.rh_mars
    threshold_f = inputs.threshold_f

    V_lh = int(lh_runs[0].shape[1])
    V_rh = int(rh_runs[0].shape[1])
    lh_seed_mask = np.zeros(V_lh, dtype=bool)
    rh_seed_mask = np.zeros(V_rh, dtype=bool)
    lh_seed_mask[:N_SEED_VERTS] = (lh_mars[:N_SEED_VERTS] == 2)
    rh_seed_mask[:N_SEED_VERTS] = (rh_mars[:N_SEED_VERTS] == 2)
    K = int(lh_seed_mask.sum() + rh_seed_mask.sum())

    lh_corr_sum = np.zeros((K, V_lh), dtype=np.float32)
    rh_corr_sum = np.zeros((K, V_rh), dtype=np.float32)

    for r in range(n_runs):
        lh_TxV = lh_runs[r]
        rh_TxV = rh_runs[r]
        if lh_TxV.shape[0] != rh_TxV.shape[0]:
            raise ValueError(
                f"run {r}: lh/rh time-axis mismatch: "
                f"{lh_TxV.shape[0]} vs {rh_TxV.shape[0]}"
            )
        if censor_runs is not None and censor_runs[r] is not None:
            keep = (censor_runs[r] == 1)
            if keep.shape[0] != lh_TxV.shape[0]:
                raise ValueError(
                    f"run {r}: censor length {keep.shape[0]} != T={lh_TxV.shape[0]}"
                )
            lh_TxV = np.ascontiguousarray(lh_TxV[keep], dtype=np.float32)
            rh_TxV = np.ascontiguousarray(rh_TxV[keep], dtype=np.float32)

        lh_seed_TxK = np.ascontiguousarray(lh_TxV[:, lh_seed_mask], dtype=np.float32)
        rh_seed_TxK = np.ascontiguousarray(rh_TxV[:, rh_seed_mask], dtype=np.float32)
        s_series = np.concatenate([lh_seed_TxK, rh_seed_TxK], axis=1)

        s_norm = np.empty_like(s_series)
        lh_norm = np.empty_like(lh_TxV)
        rh_norm = np.empty_like(rh_TxV)
        _zscore_unit_norm_columns_kernel(s_series, s_norm)
        _zscore_unit_norm_columns_kernel(lh_TxV, lh_norm)
        _zscore_unit_norm_columns_kernel(rh_TxV, rh_norm)
        lh_corr = np.ascontiguousarray(s_norm.T @ lh_norm, dtype=np.float32)
        rh_corr = np.ascontiguousarray(s_norm.T @ rh_norm, dtype=np.float32)

        _nan_to_zero_kernel(lh_corr)
        _nan_to_zero_kernel(rh_corr)

        lh_corr_sum += lh_corr
        rh_corr_sum += rh_corr

    inv_n = np.float32(1.0 / n_runs)
    lh_corr_sum *= inv_n
    rh_corr_sum *= inv_n

    t = _threshold_top_fraction((lh_corr_sum, rh_corr_sum), threshold_f)

    # YS-style BOLD preprocessing leaves signal at MW vertices, which
    # the threshold can mark as 1; the pack zeroes those rows.
    packed = _pack_session_profile(lh_corr_sum, rh_corr_sum, t,
                                   lh_mars, rh_mars)
    return packed, K
