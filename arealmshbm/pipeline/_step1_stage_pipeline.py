"""_step1_stage_pipeline.py — phase-pipelined coordinator for the step1
``generate_profiles`` CPU backend.

Background: ``run_generate_profiles(backend='cpu')`` is one numba leaf
call per (sub, sess); each returns that session's packed
``(N, ⌈D/8⌉)`` uint8 chunk (~12 MB). The :class:`Step1BoldPrefetcher`
hides the GIFTI decode ahead of the leaf, and the chunk's blosc2
compression + disk write runs on its own thread, so the leaf thread
does compute only.

This module pipelines those phases, mirroring step0's
``_step0_stage_pipeline.py`` design — worker threads, ``queue.Queue``
with maxsize-backpressure, sentinel termination:

    [GZIP pool]  →  qIN  →  [Stage LEAF]  →  qWRITE  →  [Stage WRITE]
       (8 workers)              (1 thread)                 (1 thread;
                                                            one open
                                                            stream writer
                                                            per subject)

No subject is ever held whole: each session's chunk goes to disk as
soon as it is computed (``SubjectProfileStreamWriter``, the GPU leaf's
writer too). With ``on_packed`` (the cohort average's
``HostPackedProfileAccumulator.add``), LEAF also folds each chunk into
the cohort sums the moment it is packed, the way the fused GPU leaf
does, so the average never reads the ``.b2nd`` files back.

The GPU backend does not come through here at all — it is one fused
whole-subject call per subject
(``generate_profiles.profiles_subject_gpu``), which owns its own
ingest, compute and writer.

NOT thread-safe across runs — one ``Step1GenerateProfilesStagePipeline``
instance per ``run_generate_profiles`` call; that caller owns the
prefetcher's lifecycle, and this coordinator's prime loop keeps its
sliding window filled.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

import queue
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ._progress import ProgressEmitter
from ._step1_bold_prefetcher import Step1BoldPrefetcher


# Sentinel pushed through each queue to signal end-of-stream.
_SENTINEL = "__step1_pipeline_sentinel__"
# Sessions the prime loop keeps decoding ahead of the LEAF consumer.
_LOOKAHEAD = 8


@dataclass
class _SessionWork:
    """One (sub, sess) transit unit through the stage pipeline.

    LEAF fills ``packed`` / ``D`` (or ``failure``); WRITE consumes and
    clears ``packed``.
    """
    sub_id: str
    sess_id: str
    sess_index: int               # t: this session's chunk in the .b2nd
    n_sess: int                   # T: the subject's session count
    out_path: Path                # destination .b2nd for this sub
    # Leaf output, as returned by ``compute_profile_arrays``.
    packed: Optional[np.ndarray] = None   # (N, ⌈D/8⌉) uint8
    D: int = 0
    failure: Optional[BaseException] = None


@dataclass
class _SubjectResult:
    """One subject's pipeline output, ferried through qDone."""
    sub_id: str
    out_path: Path
    failure: Optional[BaseException] = None


class Step1GenerateProfilesStagePipeline:
    """Phase-pipelined executor for the step1 ``generate_profiles`` CPU
    backend.

    Usage::

        with Step1BoldPrefetcher(n_workers=8) as prefetcher:
            coord = Step1GenerateProfilesStagePipeline(
                project_dir=..., bold_paths=..., schedule=...,
                out_paths=..., threshold=...,
                prefetcher=prefetcher, verbose=True,
            )
            results = coord.run()  # -> [(sub_id, out_path), ...]
    """

    def __init__(
        self, *,
        project_dir: Path,
        schedule: List[Tuple[str, str]],
        bold_paths: Dict[Tuple[str, str], Tuple[List[str], List[str]]],
        out_paths: Dict[str, Path],
        threshold: float,
        prefetcher: Step1BoldPrefetcher,
        verbose: bool = True,
        progress: Optional[ProgressEmitter] = None,
        on_packed: Optional[Callable[[int, np.ndarray], None]] = None,
    ):
        self.project_dir = project_dir
        self.schedule = schedule
        self.bold_paths = bold_paths
        self.out_paths = out_paths
        self.threshold = threshold
        self.prefetcher = prefetcher
        self.verbose = bool(verbose)
        # ``on_packed(sess_index, packed)`` runs on the LEAF thread right
        # after each session is packed, in schedule order.
        self.on_packed = on_packed
        # Optional frontend progress sink. Per-subject ``step1``
        # running fires from _prime_loop on the first session of each
        # sub; done/failed fires from _stage_WRITE once the subject's
        # file is closed (or abandoned). ``None`` → standalone tests
        # that don't care about progress (the driver always passes a
        # real emitter). Storing a disabled emitter rather than
        # ``None`` lets every emit call site stay branchless.
        self.progress = (
            progress if progress is not None
            else ProgressEmitter.disabled()
        )

    def run(self) -> List[Tuple[str, Path]]:
        # Backpressure caps.
        # qIN    → LEAF stage : feeds (sub, sess) tags; the LEAF thread
        #                       calls prefetcher.get() to pull host
        #                       BOLD just-in-time. Small cap is fine.
        # qWRITE → WRITE stage: one packed (N, ⌈D/8⌉) chunk per
        #                       session, ~12 MB. Cap=2.
        qIN: queue.Queue = queue.Queue(maxsize=4)
        qWRITE: queue.Queue = queue.Queue(maxsize=2)
        qDone: queue.Queue = queue.Queue()

        threads = [
            threading.Thread(
                target=self._prime_loop, args=(qIN,),
                name="step1-prime", daemon=True),
            threading.Thread(
                target=self._stage_LEAF, args=(qIN, qWRITE),
                name="step1-stageLEAF", daemon=True),
            threading.Thread(
                target=self._stage_WRITE, args=(qWRITE, qDone),
                name="step1-stageWRITE", daemon=True),
        ]
        for t in threads:
            t.start()

        # Collect from qDone: one result per subject, pushed by WRITE
        # once the subject's file is closed or abandoned.
        n_subjects = len(self.out_paths)
        out: List[Tuple[str, Path]] = []
        failures: List[BaseException] = []
        for _ in range(n_subjects):
            res: _SubjectResult = qDone.get()
            if res.failure is not None:
                failures.append(res.failure)
                continue
            out.append((res.sub_id, res.out_path))

        for t in threads:
            t.join()

        if failures:
            raise failures[0]
        return out

    # ─────────────────────────────────────────────────────────────────
    # Prime loop — main coordination: feed qIN with (sub, sess) work
    # items in schedule order, and maintain the prefetcher's sliding
    # lookahead window of ``_LOOKAHEAD`` items ahead of the LEAF
    # consumer. Runs in its own thread so qIN's backpressure (maxsize)
    # naturally throttles us to the LEAF consumer's pace.
    # ─────────────────────────────────────────────────────────────────
    def _prime_loop(self, qIN: queue.Queue) -> None:
        # Prime the first lookahead window so the LEAF consumer never
        # blocks on a cold prime.
        for k in range(min(_LOOKAHEAD, len(self.schedule))):
            sub_id, sess_id = self.schedule[k]
            lh_p, rh_p = self.bold_paths[(sub_id, sess_id)]
            self.prefetcher.prime(sub_id, sess_id, lh_p, rh_p)

        # The schedule is subject-major: a subject's sessions are one
        # contiguous run of entries, of any length.
        n_sess = Counter(sub_id for sub_id, _ in self.schedule)
        n = len(self.schedule)
        sess_index = 0
        try:
            for i, (sub_id, sess_id) in enumerate(self.schedule):
                # Prime the item ``_LOOKAHEAD`` steps ahead of i (if any),
                # so by the time LEAF consumes (i+_LOOKAHEAD)'s entry
                # via prefetcher.get(...), it's already decoded.
                ahead = i + _LOOKAHEAD
                if ahead < n:
                    a_sub, a_sess = self.schedule[ahead]
                    a_lh, a_rh = self.bold_paths[(a_sub, a_sess)]
                    self.prefetcher.prime(a_sub, a_sess, a_lh, a_rh)

                is_first = i == 0 or self.schedule[i - 1][0] != sub_id
                sess_index = 0 if is_first else sess_index + 1

                # First session of this subject enters the pipeline:
                # tag the user-visible ``step1`` slot as running. Done/
                # failed transitions happen in _stage_WRITE (the
                # terminal stage for a subject).
                if is_first:
                    self.progress.emit_state("step1", sub_id, "running")

                qIN.put(_SessionWork(
                    sub_id=sub_id,
                    sess_id=sess_id,
                    sess_index=sess_index,
                    n_sess=n_sess[sub_id],
                    out_path=self.out_paths[sub_id],
                ))
        finally:
            qIN.put(_SENTINEL)

    # ─────────────────────────────────────────────────────────────────
    # Stage LEAF — the numba supercall: seed gather + zscore + GEMM +
    # threshold + binarize/MW-zero/pack, then the ``on_packed`` fold.
    # One thread, owns it end-to-end.
    # ─────────────────────────────────────────────────────────────────
    def _stage_LEAF(self, qIN: queue.Queue, qWRITE: queue.Queue) -> None:
        from arealmshbm.generate_profiles import compute_profile_arrays
        fold = self.on_packed
        try:
            while True:
                work = qIN.get()
                if work is _SENTINEL:
                    return
                try:
                    bold_runs = self.prefetcher.get(work.sub_id, work.sess_id)
                    if self.verbose:
                        print(
                            f"  [1] compute_profile_arrays "
                            f"sub={work.sub_id} sess={work.sess_id}",
                            flush=True,
                        )
                    work.packed, work.D = compute_profile_arrays(
                        out_dir=self.project_dir,
                        sub=work.sub_id,
                        sess=work.sess_id,
                        threshold=self.threshold,
                        bold_runs=bold_runs,
                    )
                    # Drop the prefetched host buffer eagerly — the
                    # leaf has taken what it needs.
                    del bold_runs
                    if fold is not None:
                        fold(work.sess_index, work.packed)
                except BaseException as e:
                    work.failure = e
                    # ``run`` re-raises the first failure once the
                    # pipeline drains, so the sums are never used: stop
                    # folding, or a subject cut short would put every
                    # later session out of the accumulator's slot order.
                    fold = None
                qWRITE.put(work)
        finally:
            qWRITE.put(_SENTINEL)

    # ─────────────────────────────────────────────────────────────────
    # Stage WRITE — one SubjectProfileStreamWriter per subject, opened
    # on its first session, one ``write_session`` (= one blosc2 chunk)
    # per session, closed on its last. A failed session aborts the
    # subject's writer (no partial file left) and drops the subject's
    # remaining sessions.
    # ─────────────────────────────────────────────────────────────────
    def _stage_WRITE(self, qWRITE: queue.Queue, qDone: queue.Queue) -> None:
        from arealmshbm.data_io.profile_io import SubjectProfileStreamWriter

        # sub_ids that have had their terminal (done/failed) state
        # emitted and their qDone result pushed: their later sessions
        # are dropped, so upstream sees exactly one result per subject.
        terminated: set[str] = set()
        writer: Optional[SubjectProfileStreamWriter] = None

        # Single chokepoint for a subject's terminal state; first
        # terminal wins (a ``done`` whose verbose report then raises
        # must not be followed by a second, ``failed``, result).
        def _finish(sub_id: str, out_path: Path,
                    failure: Optional[BaseException] = None) -> None:
            if sub_id in terminated:
                return
            terminated.add(sub_id)
            if failure is None:
                self.progress.emit_state("step1", sub_id, "done")
            else:
                self.progress.emit_state(
                    "step1", sub_id, "failed",
                    error=f"{type(failure).__name__}: {failure}",
                )
            qDone.put(_SubjectResult(
                sub_id=sub_id, out_path=out_path, failure=failure,
            ))

        try:
            while True:
                work = qWRITE.get()
                if work is _SENTINEL:
                    return
                if work.sub_id in terminated:
                    continue
                if work.failure is None:
                    try:
                        if work.sess_index == 0:
                            writer = SubjectProfileStreamWriter(
                                work.out_path, T=work.n_sess,
                                N=work.packed.shape[0], D_unpacked=work.D)
                        writer.write_session(work.sess_index, work.packed)
                        work.packed = None
                        if work.sess_index + 1 == work.n_sess:
                            writer.close()
                            writer = None
                            _finish(work.sub_id, work.out_path)
                            if self.verbose:
                                disk_mb = work.out_path.stat().st_size / 1e6
                                print(
                                    f"      → wrote {work.out_path.name}  "
                                    f"on-disk {disk_mb:.1f} MB",
                                    flush=True,
                                )
                        continue
                    except BaseException as e:
                        work.failure = e
                if writer is not None:
                    writer.abort()
                    writer = None
                _finish(work.sub_id, work.out_path, failure=work.failure)
        finally:
            if writer is not None:
                writer.abort()
