"""avg_profiles.py

Average RSFC profiles across (subject × session): fold every packed
``(N, ⌈D/8⌉)`` uint8 session's set bits into ``(V_h, D)`` fp32 sums,
divide by the number of sessions folded in, and write the canonical
``profiles/avg_profile/{lh,rh}_avg_profile.npy`` pair.

Two ways in, on either backend:

    accumulator -- the step-1 chain's way. Built once per cohort
        (``step1_runners.make_avg_accumulator``) and handed to the
        profile leaf, which folds each session in the moment it is
        packed: :class:`HostPackedProfileAccumulator` here (CPU), the
        device ``avg_profiles_gpu.PackedProfileAccumulator`` on GPU.
        :func:`avg_profiles_from_host_accumulator` /
        ``avg_profiles_gpu.avg_profiles_from_accumulator`` then take the
        mean. The sums are the only cohort-wide state, whatever the
        cohort size.

    ``avg_profiles(...)`` -- disk-reading supercall: decodes the
        per-subject ``.b2nd`` files a few at a time
        (:func:`_iter_decoded_subjects`) into the same accumulator.

Output format: raw ``.npy`` ``(V_h, D)`` fp32 C-contig. A project-level
single-shot output (~192 MB / hemi at fsa6, D = 1175) consumed only
by :mod:`arealmshbm.ini_params` -- no streaming benefit from
chunked blosc2, no external MATLAB consumer in the Mode-A pipeline.

CPU path: numba kernels in :mod:`._kernels` called directly.
Dispatch on ``backend='gpu'`` defers to :mod:`.avg_profiles_gpu`
(CUDA RawKernel + cupy in-place scale). cupy is imported lazily -- the
CPU path never touches it.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Tuple

import numpy as np

from arealmshbm.data_io._background_write import (
    BackgroundWriteHandle, submit_background_write,
)
from arealmshbm.data_io.load_avg_mesh import load_avg_mesh
from arealmshbm.data_io.profile_io import (
    profile_path, read_subject_profile_packed_tnd,
)
from ._kernels import (
    _accum_packed_session_inplace_kernel, _scale_inplace_kernel,
)


@dataclass(frozen=True)
class AvgProfilesResult:
    """Result of one ``avg_profiles`` (or GPU twin) invocation.

    Carries both the on-disk artifact paths (cache) and the in-memory
    arrays — so the next subgraph (``generate_ini_params``) can consume
    the fp32 means directly instead of re-reading the .npy files.

    ``lh_avg_dev`` / ``rh_avg_dev`` are the device-resident fp32
    ``(V_h, D)`` accumulators (cupy arrays) when
    ``avg_profiles_from_accumulator`` produced this result
    — ``generate_ini_params_gpu`` consumes them via
    ``precomputed_{lh,rh}_avg_dev`` so the fp32 means never round trip
    through host memory. They are ``None`` on the CPU path AND on the
    disk-reading ``avg_profiles_gpu`` path, which has no device-side
    consumer and drops them so the pool can reclaim ~385 MB.

    ``writer`` is the background ``.npy`` write handle (``None`` when
    ``save=False``); ``writer.wait()`` returns ``(lh_path, rh_path)``
    and callers MUST call it before the process exits. The disk-reading
    supercalls join it before they return.
    """
    lh_path: Path
    rh_path: Path
    lh_avg: np.ndarray   # (V_lh, D) fp32 C-contig
    rh_avg: np.ndarray   # (V_rh, D) fp32 C-contig
    lh_avg_dev: Optional[Any] = None   # (V_lh, D) fp32 cupy, GPU path only
    rh_avg_dev: Optional[Any] = None   # (V_rh, D) fp32 cupy, GPU path only
    writer: Optional[BackgroundWriteHandle] = None


# Subjects the disk path keeps decoding ahead of the fold (one
# (T, N, ⌈D/8⌉) uint8 decode each, ~72 MB at fsa6 with T = 6).
_DECODE_AHEAD = 8


def _hemi_vert_counts() -> Tuple[int, int]:
    """``(V_lh, V_rh)`` of the mesh. The b2nd writer stacks lh + rh
    along the N axis, so we need both counts up front to slice each
    per-session chunk back into hemis."""
    lh = load_avg_mesh("lh", "inflated")
    rh = load_avg_mesh("rh", "inflated")
    return int(lh["MARS_label"].shape[0]), int(rh["MARS_label"].shape[0])


def _avg_paths(out_dir: Path) -> Tuple[Path, Path]:
    base = Path(out_dir) / "profiles" / "avg_profile"
    return base / "lh_avg_profile.npy", base / "rh_avg_profile.npy"


class _PackedAccumulatorBase:
    """What the host and device accumulators share: sizes, the session
    order, and the checks before the mean is taken.

    ``n_pairs`` counts the (subject, session) slabs folded in. Every
    subject feeds its ``num_sess`` sessions in slot order
    ``0 .. num_sess-1`` -- the profile leaves' loop and the disk path's
    -- so ``sess_index`` must equal ``n_pairs % num_sess`` at every
    call: a subject that packs fewer or more sessions than the cohort's
    ``num_sess`` is caught at the call that breaks the order, not
    averaged in. ``n_subjects`` is the number of complete subjects. One
    feeder at a time: ``n_pairs`` is a plain counter.

    Numerics, both backends: every summand is exactly 0.0f or 1.0f and
    partial sums stay far below 2**24, so the fp32 accumulation is
    integer-exact and order-free -- the same bits as summing the
    unpacked profiles, whenever each session is folded in.
    """

    def __init__(self, V_lh: int, V_rh: int, D: int, num_sess: int) -> None:
        V_lh, V_rh, D, num_sess = int(V_lh), int(V_rh), int(D), int(num_sess)
        if V_lh <= 0 or V_rh <= 0 or D <= 0 or num_sess <= 0:
            raise ValueError(
                f"{type(self).__name__}: V_lh={V_lh}, V_rh={V_rh}, D={D}, "
                f"num_sess={num_sess} must all be positive")
        self.V_lh, self.V_rh, self.D = V_lh, V_rh, D
        self.num_sess = num_sess
        self.D_bytes = (D + 7) // 8
        self.n_pairs = 0
        self._finalized = False

    @property
    def n_subjects(self) -> int:
        """Complete subjects folded in so far (``n_pairs // num_sess``)."""
        return self.n_pairs // self.num_sess

    def _admit(self, sess_index: int, shape) -> None:
        """Refuse a slab before anything of it is folded in: after the
        mean was taken, out of slot order, or not a joint ``lh|rh``
        slab."""
        name = type(self).__name__
        if self._finalized:
            raise RuntimeError(
                f"{name}.add: the mean was already taken; nothing can be "
                f"added now")
        due = self.n_pairs % self.num_sess
        if int(sess_index) != due:
            raise ValueError(
                f"{name}.add: session slot {sess_index} arrived where {due} "
                f"was due (subject {self.n_subjects + 1}, "
                f"num_sess={self.num_sess}): every subject must feed "
                f"sessions 0..{self.num_sess - 1} in order")
        if len(shape) != 2 or int(shape[0]) != self.V_lh + self.V_rh:
            raise ValueError(
                f"{name}.add: slab shape {tuple(shape)} != (V_lh+V_rh, "
                f"ceil(D/8)) = {(self.V_lh + self.V_rh, self.D_bytes)}")

    def _check_mean(self, caller: str) -> None:
        """The mean's preconditions: taken at most once, from at least
        one subject, the last one complete, sized for the mesh."""
        if self._finalized:
            raise RuntimeError(
                f"{caller}: the mean was already taken from this "
                f"accumulator; build a new one for another cohort")
        if self.n_pairs <= 0:
            raise ValueError(f"{caller}: no session was accumulated")
        if self.n_pairs % self.num_sess != 0:
            raise ValueError(
                f"{caller}: the last subject is incomplete "
                f"({self.n_pairs % self.num_sess} of "
                f"num_sess={self.num_sess} sessions were folded in)")
        V_lh, V_rh = _hemi_vert_counts()
        if (V_lh, V_rh) != (self.V_lh, self.V_rh):
            raise ValueError(
                f"{caller}: accumulator hemi sizes ({self.V_lh}, "
                f"{self.V_rh}) != the mesh's ({V_lh}, {V_rh})")


class HostPackedProfileAccumulator(_PackedAccumulatorBase):
    """Host sums of set bits over every packed session fed to :meth:`add`.

    ``lh`` / ``rh`` are the ``(V_lh, D)`` / ``(V_rh, D)`` fp32 sums
    (~385 MB together at fsa6, D = 1175). :meth:`add` is the CPU
    profile stage's ``on_packed`` hook
    (``Step1GenerateProfilesStagePipeline``), so every session is folded
    in from the chunk the leaf just packed and no subject is read back
    from disk. Session order and numerics: see
    :class:`_PackedAccumulatorBase`.
    """

    def __init__(self, V_lh: int, V_rh: int, D: int, num_sess: int) -> None:
        super().__init__(V_lh, V_rh, D, num_sess)
        self.lh = np.zeros((self.V_lh, self.D), dtype=np.float32)
        self.rh = np.zeros((self.V_rh, self.D), dtype=np.float32)

    def add(self, sess_index: int, packed_NDb: np.ndarray) -> None:
        """Fold one session's ``(V_lh + V_rh, ceil(D/8))`` uint8 slab
        in. ``sess_index`` is the session's slot and must be the one due
        next for the current subject."""
        a = packed_NDb
        if not isinstance(a, np.ndarray):
            raise ValueError(
                f"HostPackedProfileAccumulator.add: slab must be a numpy "
                f"ndarray; got {type(a).__module__}.{type(a).__name__}")
        self._admit(sess_index, a.shape)
        if a.dtype != np.uint8:
            raise ValueError(
                f"HostPackedProfileAccumulator.add: slab must be uint8; "
                f"got {a.dtype}")
        # The kernel walks D // 8 full bytes per row without bounds
        # checks: a narrower slab would be read past its rows.
        if int(a.shape[1]) != self.D_bytes:
            raise ValueError(
                f"HostPackedProfileAccumulator.add: slab has "
                f"{int(a.shape[1])} bytes per row, D_bytes = ceil(D/8) = "
                f"{self.D_bytes} for D={self.D}")
        _accum_packed_session_inplace_kernel(
            self.lh.reshape(-1), a[:self.V_lh], self.D)
        _accum_packed_session_inplace_kernel(
            self.rh.reshape(-1), a[self.V_lh:], self.D)
        self.n_pairs += 1


def avg_profiles_from_host_accumulator(
    acc: HostPackedProfileAccumulator,
    out_dir,
    *,
    save: bool = True,
) -> AvgProfilesResult:
    """Turn the host sums into the cohort mean and start the ``.npy`` write.

    The CPU twin of ``avg_profiles_gpu.avg_profiles_from_accumulator``,
    with the same preconditions (``acc`` sized for the mesh, fed
    complete subjects only, at least one) and the same once-only rule:
    the mean is taken IN PLACE on ``acc.lh`` / ``acc.rh``, which become
    the result's ``lh_avg`` / ``rh_avg``; a second call raises instead
    of dividing again, and ``acc.add`` refuses further sessions.

    ``save=True`` (default) starts the ``.npy`` pair write on a
    background pool and the result carries a ``writer`` handle the
    caller MUST ``wait()`` before exiting (and before mutating the
    means); ``save=False`` writes nothing (``writer`` is ``None``)
    though the result names the canonical paths.
    """
    acc._check_mean("avg_profiles_from_host_accumulator")
    out_dir = Path(out_dir)
    if save:
        (out_dir / "profiles" / "avg_profile").mkdir(parents=True, exist_ok=True)

    inv_n = np.float32(1.0 / float(acc.n_pairs))
    _scale_inplace_kernel(acc.lh.reshape(-1), inv_n)
    _scale_inplace_kernel(acc.rh.reshape(-1), inv_n)
    acc._finalized = True

    lh_out, rh_out = _avg_paths(out_dir)
    writer: Optional[BackgroundWriteHandle] = None
    if save:
        writer = _start_avg_npy_pair_async(out_dir, acc.lh, acc.rh)
    return AvgProfilesResult(
        lh_path=lh_out, rh_path=rh_out,
        lh_avg=acc.lh, rh_avg=acc.rh,
        writer=writer,
    )


def _iter_decoded_subjects(
    out_dir: Path,
    num_sub: int,
    num_sess: int,
    V_lh: int,
    V_rh: int,
    verbose: bool,
) -> Iterator[Tuple[int, np.ndarray, int]]:
    """Yield ``(sub, packed, D)`` for every per-subject ``.b2nd`` present
    among ids ``1..num_sub``, in id order; ``packed`` is the fresh
    ``(T, N, ⌈D/8⌉)`` uint8 decode. Both disk-reading supercalls fold
    from it; only the accumulator backend differs.

    Decodes run on a worker pool at most ``_DECODE_AHEAD`` subjects
    ahead of the consumer, so the cohort is never held whole. Each
    subject is checked against the mesh (``N == V_lh + V_rh``), the
    cohort (``T == num_sess``) and the first subject (same ``D``) before
    it is yielded.
    """
    sub_paths = []
    for sub in range(1, num_sub + 1):
        p = profile_path(out_dir, str(sub))
        if p.exists():
            sub_paths.append((sub, p))
        elif verbose:
            print(f"Skip: {p}")
    if not sub_paths:
        raise FileNotFoundError(
            f"avg_profiles: no per-subject .b2nd files found under "
            f"{out_dir}/profiles_raw/ for sub=1..{num_sub}."
        )

    todo = iter(sub_paths)
    pending: deque = deque()
    first: Optional[Tuple[int, int]] = None
    pool = ThreadPoolExecutor(
        max_workers=min(len(sub_paths), _DECODE_AHEAD))

    def _submit_next() -> None:
        nxt = next(todo, None)
        if nxt is not None:
            pending.append(
                (nxt[0], pool.submit(read_subject_profile_packed_tnd, nxt[1])))

    try:
        for _ in range(_DECODE_AHEAD):
            _submit_next()
        while pending:
            sub, fut = pending.popleft()
            packed, D = fut.result()
            _submit_next()
            T, N, D_bytes = packed.shape
            D = int(D)
            if N != V_lh + V_rh:
                raise ValueError(
                    f"avg_profiles: sub{sub}'s .b2nd has N={N} but the mesh "
                    f"has V_lh+V_rh={V_lh + V_rh}."
                )
            if T != num_sess:
                raise ValueError(
                    f"avg_profiles: sub{sub}'s .b2nd has T={T} but "
                    f"num_sess={num_sess}."
                )
            if first is None:
                first = (sub, D)
            elif D != first[1]:
                raise ValueError(
                    f"avg_profiles: D mismatch — sub{sub} has D={D}, "
                    f"sub{first[0]} has D={first[1]}"
                )
            yield sub, packed, D
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _fold_subjects_from_disk(
    out_dir: Path,
    num_sub: int,
    num_sess: int,
    verbose: bool,
    make_accumulator: Callable[[int, int, int, int], Any],
    to_backend: Callable[[np.ndarray], Any],
):
    """The disk-reading supercalls' shared loop: fold every decoded
    subject (:func:`_iter_decoded_subjects`) into an accumulator built
    from the first one's ``D``. ``to_backend`` moves one subject's
    ``(T, N, ⌈D/8⌉)`` decode to where the accumulator lives (one H2D
    per subject on GPU, a no-op on host)."""
    V_lh, V_rh = _hemi_vert_counts()
    acc = None
    for sub, packed, D in _iter_decoded_subjects(
            out_dir, num_sub, num_sess, V_lh, V_rh, verbose):
        if acc is None:
            acc = make_accumulator(V_lh, V_rh, D, num_sess)
        slabs = to_backend(packed)
        for t in range(num_sess):
            acc.add(t, slabs[t])
        del slabs, packed
        if verbose:
            print(f"current subject:{sub}")
    return acc


def _start_avg_npy_pair_async(
    out_dir: Path, lh_acc: np.ndarray, rh_acc: np.ndarray,
) -> BackgroundWriteHandle:
    """Kick off the ``.npy`` pair write on two background threads and
    return immediately with a join handle (``wait()`` -> the pair).

    ``np.save`` releases the GIL in ``tofile``, so the caller is not
    slowed. The caller must not mutate ``lh_acc`` / ``rh_acc`` until
    ``wait()`` returns. :mod:`arealmshbm.ini_params` reads the same
    layout back via ``np.load``.
    """
    lh_out, rh_out = _avg_paths(out_dir)
    return submit_background_write(
        (lh_out, rh_out),
        f"avg_profiles .npy pair ({lh_out.name} / {rh_out.name})",
        partial(np.save, lh_out, lh_acc, allow_pickle=False),
        partial(np.save, rh_out, rh_acc, allow_pickle=False),
    )


def avg_profiles(
    out_dir,
    num_sub,
    num_sess,
    *,
    verbose: bool = True,
    backend: str = "cpu",
) -> AvgProfilesResult:
    """Average RSFC profiles across (subject × session) from the
    per-subject ``.b2nd`` files on disk.

    Pipeline: bounded-window per-subject decodes
    (:func:`_iter_decoded_subjects`) → one
    :class:`HostPackedProfileAccumulator` fold per session → divide by
    the session count → ``.npy`` pair, joined before returning (the
    result's ``writer`` is already done).

    ``backend='gpu'`` dispatches to :func:`avg_profiles_gpu.avg_profiles_gpu`
    (CUDA RawKernel accumulator on device; .b2nd decode + .npy writes
    stay CPU-side).
    """
    if backend == "gpu":
        from .avg_profiles_gpu import avg_profiles_gpu
        return avg_profiles_gpu(
            out_dir=out_dir, num_sub=num_sub, num_sess=num_sess,
            verbose=verbose,
        )
    if backend != "cpu":
        raise ValueError(f"avg_profiles: unknown backend {backend!r}")
    out_dir = Path(out_dir)
    acc = _fold_subjects_from_disk(
        out_dir, int(num_sub), int(num_sess), verbose,
        HostPackedProfileAccumulator, lambda packed: packed,
    )
    res = avg_profiles_from_host_accumulator(acc, out_dir, save=True)
    res.writer.wait()
    return res
