"""test_step1_stage_pipeline.py — the CPU step-1 coordinator
(:class:`Step1GenerateProfilesStagePipeline`) on a synthetic schedule.

The leaf is stubbed; the threads, queues and the per-session
``SubjectProfileStreamWriter`` are the real ones, writing to tmp_path.

  * Each subject's sessions land as the chunks of one ``.b2nd``, in
    schedule order — whatever the subject's session count.
  * The prefetcher is primed once per session, in schedule order.
  * A failing session fails its subject once and leaves no file
    behind, the other subjects are still written, and ``run()`` raises
    the failure.
  * ``on_packed`` sees every packed chunk once, in schedule order,
    with its session slot; a failure (the leaf's or the fold's own)
    stops the folding but not the writing.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

import arealmshbm.generate_profiles as generate_profiles
from arealmshbm.data_io.profile_io import read_subject_profile_packed_tnd
from arealmshbm.pipeline._step1_stage_pipeline import (
    Step1GenerateProfilesStagePipeline,
)

D, N = 11, 9
D_BYTES = (D + 7) // 8


def _leaf_chunk(sub: str, sess: str) -> np.ndarray:
    """``(N, ⌈D/8⌉) uint8`` chunk whose bytes name its (sub, sess)."""
    base = (16 * int(sub) + int(sess)) % 256
    return ((base + np.arange(N * D_BYTES)) % 256).astype(
        np.uint8).reshape(N, D_BYTES)


class _Prefetcher:
    def __init__(self) -> None:
        self.primed: List[Tuple[str, str]] = []

    def prime(self, sub, sess, lh_paths, rh_paths) -> None:
        self.primed.append((sub, sess))

    def get(self, sub, sess):
        return [(sub, sess)]


class _Progress:
    def __init__(self) -> None:
        self.states: List[Tuple[str, str]] = []

    def emit_state(self, step, sub_id, state, *, error=None) -> None:
        self.states.append((sub_id, state))

    def of(self, sub_id: str) -> List[str]:
        return [s for sid, s in self.states if sid == sub_id]


def _run(monkeypatch, tmp_path: Path, schedule: List[Tuple[str, str]],
         fail: Optional[Tuple[str, str]] = None, on_packed=None):
    def leaf(out_dir, sub, sess, threshold, bold_runs):
        assert bold_runs == [(sub, sess)]
        if (sub, sess) == fail:
            raise RuntimeError(f"boom sub{sub} sess{sess}")
        return _leaf_chunk(sub, sess), D

    monkeypatch.setattr(generate_profiles, "compute_profile_arrays", leaf)

    subjects = list(dict.fromkeys(sub for sub, _ in schedule))
    prefetcher, progress = _Prefetcher(), _Progress()
    coord = Step1GenerateProfilesStagePipeline(
        project_dir=tmp_path,
        schedule=schedule,
        bold_paths={key: (["lh"], ["rh"]) for key in schedule},
        out_paths={sub: tmp_path / f"{sub}.b2nd" for sub in subjects},
        threshold=0.1,
        prefetcher=prefetcher,
        verbose=False,
        progress=progress,
        on_packed=on_packed,
    )
    return coord, prefetcher, progress


def _assert_written(tmp_path: Path, sub: str, sessions: List[str]) -> None:
    got, D_read = read_subject_profile_packed_tnd(tmp_path / f"{sub}.b2nd")
    assert D_read == D
    assert got.shape == (len(sessions), N, D_BYTES)
    for t, sess in enumerate(sessions):
        assert np.array_equal(got[t], _leaf_chunk(sub, sess))


def test_ragged_schedule_writes_each_subject(monkeypatch, tmp_path) -> None:
    # 4 + 1 + 6 sessions: unequal counts, and more entries than the
    # prime loop's lookahead window.
    counts = {"1": 4, "2": 1, "3": 6}
    schedule = [(sub, str(s)) for sub, n in counts.items()
                for s in range(1, n + 1)]
    coord, prefetcher, progress = _run(monkeypatch, tmp_path, schedule)

    out = coord.run()

    assert out == [(sub, tmp_path / f"{sub}.b2nd") for sub in counts]
    assert prefetcher.primed == schedule
    for sub, n in counts.items():
        _assert_written(tmp_path, sub, [str(s) for s in range(1, n + 1)])
        assert progress.of(sub) == ["running", "done"]


@pytest.mark.parametrize("fail", [("2", "1"), ("2", "2"), ("2", "3")])
def test_failed_session_fails_its_subject_once(monkeypatch, tmp_path,
                                               fail) -> None:
    # First, middle and last session of subject 2 in turn: the writer
    # is not open yet / open mid-subject / one chunk short of closing.
    schedule = [("1", "1"), ("1", "2"),
                ("2", "1"), ("2", "2"), ("2", "3"),
                ("3", "1")]
    coord, _, progress = _run(monkeypatch, tmp_path, schedule, fail=fail)

    with pytest.raises(RuntimeError, match=f"boom sub2 sess{fail[1]}"):
        coord.run()

    _assert_written(tmp_path, "1", ["1", "2"])
    _assert_written(tmp_path, "3", ["1"])
    assert not (tmp_path / "2.b2nd").exists()
    assert progress.of("1") == ["running", "done"]
    assert progress.of("2") == ["running", "failed"]
    assert progress.of("3") == ["running", "done"]


class _Fold:
    """Records ``on_packed`` calls; raises at the ``raise_at``-th one."""

    def __init__(self, raise_at: Optional[int] = None) -> None:
        self.calls: List[Tuple[int, bytes]] = []
        self.raise_at = raise_at

    def __call__(self, sess_index: int, packed: np.ndarray) -> None:
        if len(self.calls) == self.raise_at:
            raise ValueError("fold refused")
        self.calls.append((sess_index, packed.tobytes()))


def test_on_packed_folds_every_chunk_in_schedule_order(monkeypatch,
                                                       tmp_path) -> None:
    counts = {"1": 3, "2": 1, "3": 4}
    schedule = [(sub, str(s)) for sub, n in counts.items()
                for s in range(1, n + 1)]
    fold = _Fold()
    coord, _, _ = _run(monkeypatch, tmp_path, schedule, on_packed=fold)

    coord.run()

    assert fold.calls == [
        (int(sess) - 1, _leaf_chunk(sub, sess).tobytes())
        for sub, sess in schedule]


@pytest.mark.parametrize("source", ["leaf", "fold"])
def test_a_failure_stops_the_fold_but_not_the_writes(monkeypatch, tmp_path,
                                                     source) -> None:
    """After the first failure ``run()`` will raise, so nothing reads the
    sums: later sessions are not folded (the subject cut short would put
    them out of slot order), and the other subjects are still written."""
    schedule = [("1", "1"), ("1", "2"),
                ("2", "1"), ("2", "2"),
                ("3", "1"), ("3", "2")]
    # Subject 2's second session fails, in the leaf or in the fold.
    fold = _Fold(raise_at=3 if source == "fold" else None)
    coord, _, progress = _run(
        monkeypatch, tmp_path, schedule,
        fail=("2", "2") if source == "leaf" else None, on_packed=fold)

    match = "boom sub2 sess2" if source == "leaf" else "fold refused"
    with pytest.raises((RuntimeError, ValueError), match=match):
        coord.run()

    assert [s for s, _ in fold.calls] == [0, 1, 0]
    _assert_written(tmp_path, "1", ["1", "2"])
    _assert_written(tmp_path, "3", ["1", "2"])
    assert not (tmp_path / "2.b2nd").exists()
    assert progress.of("2") == ["running", "failed"]
    assert progress.of("3") == ["running", "done"]
