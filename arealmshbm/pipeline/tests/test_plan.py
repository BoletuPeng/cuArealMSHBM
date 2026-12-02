# Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""Unit tests for the run plan: which steps a ``mode`` × ``variant``
run executes.

The plan is the one place that decides it; the config parser, the
driver, the progress plan and ``cohort.json`` read it. Pinned here:

  - the plan of every runnable mode × variant pair
  - the variant fact (which variants read the step-0 gradient) against
    step 3's ``VariantSpec`` — ``plan.py`` is stdlib-only and carries a
    literal
  - ``lib/hyperparameters/modes.json``'s ``steps_executed``, the
    catalog's hand-written copy
  - the driver's dispatch: ``Pipeline.run()`` calls the steps of its
    plan, in order, and step 1 runs its group-init subgraphs only when
    the plan has them
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arealmshbm.pipeline import step1_runners
from arealmshbm.pipeline.config import _VALID_MODES, _VALID_VARIANTS
from arealmshbm.pipeline.driver import Pipeline
from arealmshbm.pipeline.plan import RunPlan, make_run_plan

_REPO_ROOT = Path(__file__).resolve().parents[3]
_STEP0_KEYS = ("backend_step0", "n_grad_components", "step0")

# (mode, variant) -> (run_step0, run_step1_group_init, run_step2).
# cMSHBM x Mode B is not runnable (the parser rejects it).
_PLANS = {
    ("modeA_single", "gMSHBM"): (True, False, False),
    ("modeA_single", "cMSHBM"): (False, False, False),
    ("modeA_single", "dMSHBM"): (False, False, False),
    ("modeA_batch", "gMSHBM"): (True, False, False),
    ("modeA_batch", "cMSHBM"): (False, False, False),
    ("modeA_batch", "dMSHBM"): (False, False, False),
    ("modeB_train_prior", "gMSHBM"): (True, True, True),
    ("modeB_train_prior", "dMSHBM"): (False, True, True),
}


@pytest.mark.parametrize("mode,variant", sorted(_PLANS))
def test_plan_of_every_runnable_pair(mode: str, variant: str) -> None:
    assert make_run_plan(mode, variant) == RunPlan(*_PLANS[(mode, variant)])


def test_plan_table_covers_every_runnable_pair() -> None:
    runnable = {(m, v) for m in _VALID_MODES for v in _VALID_VARIANTS}
    runnable.discard(("modeB_train_prior", "cMSHBM"))
    assert set(_PLANS) == runnable


@pytest.mark.parametrize("variant", _VALID_VARIANTS)
def test_step0_runs_exactly_for_the_variants_that_read_the_gradient(
        variant: str) -> None:
    from arealmshbm.step3_pipeline.variant import VariantSpec
    reads_gradient = VariantSpec.from_pipeline_type(variant).use_connect_prior
    for mode in _VALID_MODES:
        assert make_run_plan(mode, variant).run_step0 == reads_gradient


def test_step_blocks_follow_the_plan() -> None:
    assert RunPlan(True, True, True).step_blocks == {
        "step0", "step1", "step2", "step3"}
    assert RunPlan(False, False, False).step_blocks == {"step1", "step3"}


def test_modes_json_steps_executed_match_the_plan() -> None:
    catalog = json.loads(
        (_REPO_ROOT / "lib" / "hyperparameters" / "modes.json")
        .read_text(encoding="utf-8"))["modes"]
    assert set(catalog) == set(_VALID_MODES)
    listed = {
        (mode, variant): set(steps)
        for mode, entry in catalog.items()
        for variant, steps in entry["constraints"]["steps_executed"].items()
    }
    assert listed == {
        pair: set(make_run_plan(*pair).step_blocks) for pair in _PLANS}


# ─────────────────────────────────────────────────────────────────────
# Driver dispatch
# ─────────────────────────────────────────────────────────────────────
def _write_project(root: Path, mode: str, variant: str,
                   backend_step1: str = "cpu") -> Path:
    """A project ``Pipeline.run()`` can walk with every step stubbed:
    the in-tree sample config for ``mode`` recast to ``variant``, empty
    BOLD files, and an empty prior where the run reads one."""
    mode_a = mode != "modeB_train_prior"
    sample = _REPO_ROOT / "projects" / (
        "sample_modeA_single" if mode_a else "sample_modeB")
    cfg = json.loads(
        (sample / "pipeline_config.json").read_text(encoding="utf-8"))
    cfg["mode"] = mode
    cfg["variant"] = variant
    cfg["backend_step1"] = backend_step1
    if not make_run_plan(mode, variant).run_step0:
        for key in _STEP0_KEYS:
            del cfg[key]
    project = root / "project"
    project.mkdir()
    (project / "pipeline_config.json").write_text(
        json.dumps(cfg), encoding="utf-8")
    sids = ("1",) if mode == "modeA_single" else ("1", "2")
    for sid in sids:
        for hemi in ("lh", "rh"):
            (project / f"{hemi}.{sid}.func.gii").write_bytes(b"")
    (project / "bold_inputs.json").write_text(json.dumps({
        "schema_version": "1",
        "dataset_name": "plan_fixture",
        "subjects": [{"id": sid, "sessions": [
            {"id": "1",
             "lh": str(project / f"lh.{sid}.func.gii"),
             "rh": str(project / f"rh.{sid}.func.gii")},
        ]} for sid in sids],
    }), encoding="utf-8")
    return project


def _pipeline(project: Path) -> Pipeline:
    pipe = Pipeline(project)
    if not pipe.plan.run_step2:
        prior = pipe.layout.prior_path(pipe.config.variant,
                                       pipe.config.beta_scalar,
                                       pipe._prior_includes_beta())
        prior.parent.mkdir(parents=True, exist_ok=True)
        prior.write_bytes(b"")
    return pipe


@pytest.mark.parametrize("mode,variant", sorted(_PLANS))
def test_run_dispatches_the_steps_of_its_plan(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        mode: str, variant: str) -> None:
    pipe = _pipeline(_write_project(tmp_path, mode, variant))
    calls: list[str] = []

    def _stub(name: str, result=None):
        def _run(self, *args, **kwargs):
            calls.append(name)
            return result
        return _run

    monkeypatch.setattr(Pipeline, "_run_step0_all_subjects", _stub("step0"))
    monkeypatch.setattr(Pipeline, "_run_step1_all_subjects",
                        _stub("step1", []))
    monkeypatch.setattr(Pipeline, "_run_step2_train_prior",
                        _stub("step2", tmp_path / "prior.mat"))
    monkeypatch.setattr(Pipeline, "_run_step3_all_subjects", _stub("step3"))

    result = pipe.run()

    plan = make_run_plan(mode, variant)
    expected = (["step0"] if plan.run_step0 else []) + ["step1"] + (
        ["step2"] if plan.run_step2 else []) + ["step3"]
    assert calls == expected
    assert ("step0" in result.timings) == plan.run_step0
    assert ("step2" in result.timings) == plan.run_step2
    assert bool(result.step0_subjects) == plan.run_step0

    cohort = json.loads(
        (pipe.layout.project_dir / "cohort.json").read_text(encoding="utf-8"))
    assert (cohort["n_grad_components"] is not None) == plan.run_step0
    for sub in cohort["subjects"]:
        assert (sub["gradient_lh"] is not None) == plan.run_step0
        assert (sub["gradient_rh"] is not None) == plan.run_step0

    roster = json.loads((pipe.layout.logs_dir / "progress.jsonl")
                        .read_text(encoding="utf-8").splitlines()[0])
    planned = {e["step"] for e in roster["entries"]}
    assert ("step0" in planned) == plan.run_step0
    assert ("step1_avg" in planned) == plan.run_step1_group_init
    assert ("step1_ini" in planned) == plan.run_step1_group_init
    assert ("step2" in planned) == plan.run_step2
    assert {"step1", "step1_mask", "step3"} <= planned


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("mode,variant", sorted(_PLANS))
def test_step1_runs_group_init_only_when_the_plan_has_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        mode: str, variant: str, backend: str) -> None:
    """``avg_profiles`` and ``ini_params`` build ``group.mat``, which
    only step 2 reads; the profiles and the spatial mask always run.
    On both backends the average is summed while the profile leaf
    packs, so the accumulator it folds into exists only with the group
    init, built for the step's backend."""
    pipe = _pipeline(_write_project(tmp_path, mode, variant, backend))
    calls: list[str] = []
    kwargs_of: dict[str, dict] = {}
    accumulator = object()

    class _Avg:
        lh_avg = rh_avg = lh_avg_dev = rh_avg_dev = None
        writer = None

    def _stub(name: str, result=None):
        def _run(**kwargs):
            calls.append(name)
            kwargs_of[name] = kwargs
            return result
        return _run

    monkeypatch.setattr(step1_runners, "resolve_group_labels",
                        lambda **kwargs: (None, None))
    monkeypatch.setattr(step1_runners, "make_avg_accumulator",
                        _stub("make_avg_accumulator", accumulator))
    monkeypatch.setattr(step1_runners, "run_generate_profiles",
                        _stub("generate_profiles", []))
    monkeypatch.setattr(step1_runners, "run_avg_profiles",
                        _stub("avg_profiles", _Avg()))
    monkeypatch.setattr(step1_runners, "run_ini_params",
                        _stub("ini_params"))
    monkeypatch.setattr(step1_runners, "run_radius_mask",
                        _stub("radius_mask"))

    pipe._run_step1_all_subjects()

    group_init = make_run_plan(mode, variant).run_step1_group_init
    assert calls == (
        (["make_avg_accumulator"] if group_init else [])
        + ["generate_profiles"]
        + (["avg_profiles", "ini_params"] if group_init else [])
        + ["radius_mask"])
    expected = accumulator if group_init else None
    assert kwargs_of["generate_profiles"]["avg_accumulator"] is expected
    if group_init:
        assert kwargs_of["make_avg_accumulator"]["backend"] == backend
        assert kwargs_of["avg_profiles"]["accumulator"] is expected
