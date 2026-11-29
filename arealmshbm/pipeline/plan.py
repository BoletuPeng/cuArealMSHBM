"""plan.py — which steps a run executes, as a function of its config.

``mode`` and ``variant`` decide the step sequence and nothing else
does: the plan never looks at what is on disk, so the same config
always runs the same steps.

A step runs when something downstream reads what it writes::

    step 0   gradients                 gMSHBM's step 2 and step 3
    step 1   profiles, spatial mask    step 2 and step 3
    step 1   avg profiles, group.mat   step 2
    step 2   group prior               step 3 (Mode A stages the prior)
    step 3   parcellation              the output

So cMSHBM and dMSHBM run no step 0, and Mode A runs neither step 2 nor
the two step-1 subgraphs that feed it.

One :class:`RunPlan` is read by the config parser (which keys a config
must and must not carry), the driver (the sequence), the progress plan
and the ``cohort.json`` writer.

Stdlib-only, because the parser imports it: the variant fact is a
literal here rather than an import of ``step3_pipeline.variant`` (an
eager package), and ``tests/test_plan.py`` pins it to
``VariantSpec.use_connect_prior``.

Written by Boletu Peng <zesheng.peng.21@ucl.ac.uk>
"""
from __future__ import annotations

from dataclasses import dataclass


_GRADIENT_VARIANTS = frozenset({"gMSHBM"})
_PRIOR_TRAINING_MODES = frozenset({"modeB_train_prior"})


@dataclass(frozen=True)
class RunPlan:
    """The optional parts of one run. Step 1's profiles and spatial
    mask, and step 3, run in every plan.

    run_step0 : the per-subject gradients.
    run_step1_group_init : step 1's ``avg_profiles`` and ``ini_params``
        subgraphs (``group.mat``, step 2's initialisation).
    run_step2 : the group-prior EM. When ``False`` the prior is an
        input the project creator staged.
    """
    run_step0: bool
    run_step1_group_init: bool
    run_step2: bool

    @property
    def step_blocks(self) -> frozenset:
        """Names of the ``pipeline_config.json`` step blocks this plan's
        steps read."""
        blocks = {"step1", "step3"}
        if self.run_step0:
            blocks.add("step0")
        if self.run_step2:
            blocks.add("step2")
        return frozenset(blocks)


def make_run_plan(mode: str, variant: str) -> RunPlan:
    """The plan of a ``mode`` × ``variant`` run."""
    trains_prior = mode in _PRIOR_TRAINING_MODES
    return RunPlan(
        run_step0=variant in _GRADIENT_VARIANTS,
        run_step1_group_init=trains_prior,
        run_step2=trains_prior,
    )


__all__ = ["RunPlan", "make_run_plan"]
