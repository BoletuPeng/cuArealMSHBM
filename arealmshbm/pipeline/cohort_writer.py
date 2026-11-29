"""cohort_writer.py — cohort.json writer for the unified driver.

Builds + merges ``<project_dir>/cohort.json`` from the per-subject
artifacts of a run (step 0's gradients, step 1's profiles). The unified
pipeline driver calls this at the end of its step-1 phase.

The cohort.json schema + the field-level merge semantics
(roster-keyed update, artifacts preserved across runs) are owned by
:mod:`arealmshbm.data_io.cohort` — this module is just the
glue between a step-1 run's outputs and that writer.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def write_cohort_manifest(
    *,
    project_dir: Path,
    subjects: Sequence[str],
    sessions: Sequence[str],
    n_grad_components: Optional[int],
    profile_b2nd_paths: Sequence[Tuple[str, Path]],
) -> Path:
    """Field-level merge cohort.json from a run's per-subject outputs.

    Per-subject ``gradient_lh`` / ``gradient_rh`` record the pair step 0
    writes:
    ``project_dir/gradients/sub<S>/{lh,rh}_emb_<N>_distance_matrix.npy``.
    A run without step 0 passes ``n_grad_components=None`` and its
    subjects carry no gradient paths.

    ``profile_b2nd_paths`` is a list of ``(sub_id, path)`` tuples
    produced by :func:`pipeline.step1_runners.run_generate_profiles`.
    """
    from arealmshbm.data_io.cohort import (
        CohortSubject, cohort_json_path, compute_run_id, relpath_or_abs,
        write_cohort_partial,
    )

    subject_ids = [int(s) for s in subjects]
    session_ids = [int(s) for s in sessions]
    if not subject_ids:
        raise ValueError("write_cohort_manifest: subject list is empty.")
    if not session_ids:
        raise ValueError("write_cohort_manifest: session list is empty.")

    nc = None if n_grad_components is None else int(n_grad_components)
    lh_grad_paths: List[Optional[str]] = []
    rh_grad_paths: List[Optional[str]] = []
    for sub_id in subject_ids:
        sub_dir = (project_dir / "gradients" / f"sub{sub_id}")
        for hemi, dst in (("lh", lh_grad_paths),
                           ("rh", rh_grad_paths)):
            dst.append(None if nc is None else relpath_or_abs(
                project_dir,
                sub_dir / f"{hemi}_emb_{nc}_distance_matrix.npy"))

    profile_b2nd_by_id: Dict[str, str] = {
        str(key): relpath_or_abs(project_dir, path)
        for key, path in profile_b2nd_paths
    }

    subjects_cohort = [
        CohortSubject(
            id=str(sub_id),
            sessions=[str(s) for s in session_ids],
            profile_b2nd=profile_b2nd_by_id.get(str(sub_id)),
            gradient_lh=lh_grad_paths[i],
            gradient_rh=rh_grad_paths[i],
        )
        for i, sub_id in enumerate(subject_ids)
    ]
    run_id = compute_run_id(
        subjects=[str(s) for s in subject_ids],
        sessions=[str(s) for s in session_ids],
        n_grad_components=nc,
    )

    write_cohort_partial(
        project_dir,
        subjects=subjects_cohort,
        n_grad_components=nc,
        run_id=run_id,
    )
    return cohort_json_path(project_dir)
