# Pipeline Modes — A vs B

Two distinct usage modes that differ in **where the group prior comes
from** and consequently which pipeline steps run.

Both are dispatched by the unified driver
([`arealmshbm/pipeline/`](../arealmshbm/pipeline/)) via
`pipeline_config.json:mode`. Mode A is the routine personalisation
path (per-subject parallel, no step 2). Mode B trains a group prior on
the local cohort via the step-2 super-call (gMSHBM / dMSHBM) — see
[`step2_flow_and_subgraphs.md`](step2_flow_and_subgraphs.md) for the
call graph.

## At a glance

| Aspect | Mode A — HCP prior | Mode B — self-trained prior |
|---|---|---|
| Group prior source | Pre-trained on 40 HCP subjects (CBIG's `Kong2022_ArealMSHBM/lib/group_priors/`), staged by the project creator | Estimated on your own dataset |
| Steps run | step 1 + step 3, and step 0 for gMSHBM | step 1 + step 2 + step 3, and step 0 for gMSHBM |
| Step 2 (group EM) | skipped | required (heavy coupled EM; 40 subjects: ~16 s `gpu` / ~49 min `cpu`) |
| Subject coupling | none — each subject independent | all subjects coupled in step 2 |
| Parallelization | trivial per-subject parallel | step 2 is one global EM; only step 3 is per-subject |
| Wall time per subject (gMSHBM) | ~6 s `gpu` / ~61 s `cpu` (measured, see [README § Benchmarks](../README.md#benchmarks)) | step 2 once + steps 0, 1, 3 per subject (40 subjects end to end: ~1.2 min `gpu`) |
| Use case | routine personalization, deployment | new dataset where HCP normative doesn't generalize |
| `pipeline_config.json:mode` | `modeA_single` (K=1) / `modeA_batch` (K≥1) | `modeB_train_prior` (K≥2) |

## What runs in each mode

The driver runs the steps whose output something downstream reads
([`arealmshbm/pipeline/plan.py`](../arealmshbm/pipeline/plan.py)). The
plan is a function of `mode` and `variant` alone, never of what is on
disk, and the config carries the keys of the planned steps only:

| | step 0 (gradients) | step 1 profiles + mask | step 1 avg + `group.mat` | step 2 | step 3 |
|---|---|---|---|---|---|
| Mode A × gMSHBM | ✅ | ✅ | — | — | ✅ |
| Mode A × cMSHBM / dMSHBM | — | ✅ | — | — | ✅ |
| Mode B × gMSHBM | ✅ | ✅ | ✅ | ✅ | ✅ |
| Mode B × dMSHBM | — | ✅ | ✅ | ✅ | ✅ |

Only gMSHBM's step 2 and step 3 read the step-0 gradients, and only
step 2 reads `group.mat`. A cMSHBM / dMSHBM config that carries
`step0`, `backend_step0` or `n_grad_components` is rejected, as a
Mode A config that carries `step2` or `backend_step2` is. The config
parser, the driver, the progress plan and the `cohort.json` writer all
read that one plan.

A run overwrites what its plan writes and deletes nothing, so a
project that ran under another mode or variant earlier keeps that
run's files. A Mode A run leaves an earlier Mode B run's
`group/group.mat` and averaged profile in place, at fixed paths that
`cohort.json` does not record: no driver run reads them, a direct
`Step2Pipeline` call on such a project does.

### Mode A — "personalize this subject against the HCP atlas"

```
input: BOLD time series for one subject, N sessions
        ↓
[step 0]  arealmshbm.step0_pipeline                                (gMSHBM only)
          → diffusion embedding (gradients/sub<S>/{lh,rh}_emb_100_distance_matrix.npy)
        ↓
[step 1]  arealmshbm.pipeline.step1_runners.run_generate_profiles  (per subject, all sessions)
          → RSFC profile (correlation with fsaverage3 seeds, packed (sessions, vertices, ⌈D/8⌉) .b2nd per subject)
          arealmshbm.pipeline.step1_runners.run_radius_mask
          → spatial mask (spatial_mask/spatial_mask.mat)
        ↓
[prior]   group prior must already sit at
          project_dir/priors/gMSHBM/beta<X>/Params_Final.mat
          (project creator staged it; no estimation — replaces step 2)
        ↓
[step 3]  arealmshbm.step3_pipeline
          → run EM with the loaded prior held FIXED
          → output: lh_labels, rh_labels (per-vertex parcel assignment)
```

The unified driver chains all of this; each subject runs fully
independently in Mode A.

### Mode B — "build a prior on this dataset, then personalize"

```
inputs: BOLD time series for K subjects (K=40 in our fork), N sessions each
        ↓
[step 0]  arealmshbm.step0_pipeline × K subjects                  (gMSHBM only)
        ↓
[step 1]  arealmshbm.pipeline.step1_runners.run_generate_profiles (K subjects × N sessions)
          + run_avg_profiles → run_ini_params (group/group.mat, step 2's init)
          + run_radius_mask (spatial_mask/spatial_mask.mat)
        ↓
[step 2]  arealmshbm.step2_pipeline
          → run a coupled EM across ALL K subjects to estimate
            mu, theta, epsil, sigma, kappa
          → output: project_dir/priors/gMSHBM/beta<X>/Params_Final.mat
        ↓
[step 3]  arealmshbm.step3_pipeline × K
          → same as Mode A's step 3, but using the freshly-estimated prior
```

The driver orchestrates the steps; step 2 is the heavy coupled
EM. cMSHBM is not wired for step 2 (raises `NotImplementedError`);
gMSHBM and dMSHBM both ship.

## What the prior actually is

A `Params_Final.mat` contains a `Params` struct with fields:

| Field | Shape | Meaning |
|---|---|---|
| `mu` | D × L | Group cluster centroids — typical RSFC profile of each parcel |
| `theta` | N × L | Spatial prior — P(parcel l at vertex n) |
| `epsil` | 1 × L | Inter-subject vMF concentration |
| `sigma` | 1 × L | Intra-subject vMF concentration |
| `kappa` | 1 × L | Inter-region vMF concentration |
| `s_psi`, `s_t_nu`, `s_lambda` | (training-only state) | Empty in CBIG's HCP priors |

With 100 ROIs: `mu = 1175×100`, `theta = 81924×100`. D is the number
of fsaverage3 seed vertices off the medial wall; N = 2 hemis × 40962
fsaverage6 vertices.

In Mode A, only `mu`, `theta`, `epsil`, `sigma` (and `kappa` reset to a
default) are loaded — they enter step 3 as fixed parameters. The
subject-level state (`s_psi`, `s_t_nu`, `s_lambda`) is initialized
fresh and re-estimated by step 3's EM.

## Where the prior lives

At run time the driver reads the Mode A prior from **one place only**:

```
<project>/priors/<variant>/beta<beta_scalar>/Params_Final.mat
```

(dMSHBM has no `beta<beta_scalar>/` folder.)

Putting it there is the project creator's job. The pipeline has no
`prior_source` knob and never reaches outside the project — no HCP/CBIG
fallback, no cross-project lookup. Mode B writes this same slot itself
via step 2.

Sources a creator can copy from (toolkits, never read at run time):

| Source | What | Coverage |
|---|---|---|
| `arealmshbm/data/group_priors/HCP_40sub/<K>/...` | optional local staging of CBIG's fsaverage6 priors — not shipped here (see `arealmshbm/data/README.md`) | whatever was staged |
| `$CBIG_CODE_DIR/.../Kong2022_ArealMSHBM/lib/group_priors/` | CBIG checkout (creator-side; not read at runtime) | full K=100…1000 |
| another project's `priors/<variant>/[beta<X>/]Params_Final.mat` | a prior `modeB_train_prior` run | whatever it trained |

`cp` the chosen `Params_Final.mat` into the project slot above before
running Mode A. The spatial mask is not staged: step 1 builds it
(`spatial_mask/spatial_mask.mat`) in both modes.

## Decision matrix

| Situation | Use |
|---|---|
| ≥1 subject, want individual parcellation, HCP prior exists at your ROI count | Mode A |
| New species / pediatric / clinical population where HCP normative may not generalize | Mode B (estimate on a representative subset, then Mode A on the rest) |
| <40 subjects of your own | Mode A — step 2 needs ≥ several dozen subjects |
