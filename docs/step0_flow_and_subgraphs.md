# Step 0 — call graph + module map

Structural reference for the production Python step-0 super-call.
Maps each call site of CBIG `Kong2022_ArealMSHBM` step 0 to the
Python module that owns it.

The unified driver runs step 0 for gMSHBM only: its step 2 and step 3
are the only readers of the gradients, so a cMSHBM / dMSHBM run has no
step 0 ([`pipeline_modes.md`](pipeline_modes.md) § What runs in each
mode).

For the migration conventions drawn from this design (validate /
profile pattern, leaf module shape, backend dispatch), see
[`strategy.md`](strategy.md).

## The whole flow

```
Step0Pipeline.run(cfg)                                         [arealmshbm/step0_pipeline]
│
├── load_inputs()
│   └── load_inputs_bundle()                                  step0_pipeline/inputs_bundle
│         (shipped asset, read as-is — no runtime computation:
│          sphere + midthickness meshes, medial mask, smoothing /
│          gradient mesh prep, the 74k-source Dijkstra gather CSR
│          (sigma 2.55 mm) + inv weight-sum reused by every iter_a
│          smoothing call, neighbor table + 3-hop neighbors;
│          missing bundle = hard error)
│
├── subgraph A — RSFC gradients
│   ├── for each scan:
│   │   ├── read_surface_bold(lh/rh)                          bold_io
│   │   ├── concat_hemis_drop_medial                          bold_io
│   │   ├── set_downsample_params(scan_idx)                   subsampling
│   │   ├── compute_t_series(curr_data, randinds_FC)          fc_similarity
│   │   └── for each block-a (iter_a iters):
│   │       ├── compute_FC_simi_block(...)                    fc_similarity
│   │       ├── cifti_gradient(FC_simi_block, midthickness)   surface_gradient
│   │       └── accumulate per-block (sum, count)
│   └── for each block-a:
│       ├── avg_grads = sum / count                           inline
│       ├── cifti_smoothing(avg_grads, lh/rh_smooth_gather)   surface_smoothing
│       │     (SpMV + per-row normalize on the bundle's gather)
│       ├── find_minima(smoothed, K_neighbors)                local_minima
│       └── watershed_algorithm_repaired(smoothed, ...)       watershed
│           (per-column threshold sweep; processes all K cols)
│
├── subgraph B — gradient distance (per hemi)
│   ├── make_icosphere(n_target)                              icosphere
│   ├── compute_topology(down_sphere)                         mesh_topology
│   ├── linear_interpolate_sphere(downsample edge_density)    interpolate_sphere
│   └── gradient_geodesic_distance(down_mesh, grad_edge_down) graph_distance
│         (cpu: prange all-pairs Dijkstra; gpu: Δ-stepping SSSP)
│
├── subgraph C — diffusion embedding (per hemi)
│   └── compute_diffusion_map_repaired(dist, n_components)    diffusion_map
│       (A = exp(-D/D.max()) → alpha-norm (alpha = 0.5) → partial Lanczos eigsh;
│        cpu | gpu backend dispatch — scipy / cupyx)
│
├── subgraph D — upsample emb (per hemi)
│   └── linear_interpolate_sphere(emb_down → full sphere)     interpolate_sphere
│
└── save()
    ├── edge_density.npy                     (only with cfg.save_edge_density)
    ├── {lh,rh}_gradient_distance_matrix.npy (only with cfg.save_geodesic_distance)
    └── {lh,rh}_emb_<num_comp>_distance_matrix.npy
```

The embedding files are step 0's whole hand-off: `cohort.json` records
their paths and steps 2 and 3 read them back (33 MB per subject at
fsaverage6 × 100 components). The driver keeps no gradient in memory
between steps.

For `sub_FC=100`, `sub_verts=200`, `downsample=3.2`:

| Quantity | Value |
|---|---|
| `N` (full mesh per hemi) | 40962 |
| `N` (concat L+R) | 81924 |
| medial wall mask (lh+rh) | 6977 verts → cortex = 74947 |
| `num_sample_FC` (N2) | round(74947/100) = 749 |
| `num_sample_S` (N1) | round(74947/200) = 375 |
| `iter_a` (FC_A blocks) | 3 (block_size_a = 125) |
| `iter_b` (FC_B blocks) | 11 (block_size_b = 7494) |
| downsample sphere verts | round(81924 / 6.4) = 12801 → icosphere: **12962** |
| diffusion components | 100 |

## Module / file map

```
arealmshbm/
├── step0_pipeline/                         # top-level Python entry
│   ├── config.py                           Step0Config dataclass
│   ├── inputs_bundle.py                    shipped step-0 inputs bundle reader
│   ├── pipeline.py                         Step0Pipeline lifecycle (single subject)
│   └── profile.py                          per-stage wall-time report
│       # Multi-subject batch runs go through arealmshbm/pipeline/
│       # (unified driver, mode='modeA_batch').
│
├── bold_io/                                FreeSurfer surface .func.gii BOLD (GIFTI only)
├── mesh_topology/                          vertex_nbors / vertex_faces
├── subsampling/                            FC speed-up randinds (numba np.random.seed per scan)
├── fc_similarity/                          block-wise FC-similarity matrix
│                                           (BLAS sgemm + fused numba kernels)
├── surface_gradient/                       per-vertex tangent-plane LS
│                                           (replaces wb -cifti-gradient)
├── surface_smoothing/                      geodesic Gaussian, applied from the
│                                           bundle's gather
│                                           (replaces wb -cifti-smoothing)
├── local_minima/                           K-hop local-min mask
├── watershed/                              watershed_algorithm_all_par_cifti
│   └── watershed_repaired.py               production path (all K cols;
│                                           K-mod-4 column-drop repair)
├── icosphere/                              icosahedral subdivision
│                                           (replaces wb -surface-create-sphere)
├── interpolate_sphere/                     barycentric-on-sphere
│                                           (replaces MARS_linearInterpolate)
├── graph_distance/                         numba prange all-pairs Dijkstra (cpu)
│   ├── graph_distance_gpu.py               Δ-stepping SSSP (gpu)
│   └── _heap.py                            indexed min-heap (also used by
│                                           radius_mask's Dijkstra)
└── diffusion_map/                          distance → affinity + mapalign Lanczos top-k
    ├── diffusion_map_repaired.py           CPU production wrapper: D → A then delegate
    ├── diffusion_map_gpu_repaired.py       GPU production wrapper: D → A then delegate
    ├── diffusion_map.py                    CPU mapalign-class Lanczos body
    │                                       (called by diffusion_map_repaired)
    └── diffusion_map_gpu.py                GPU mapalign-class Lanczos body
                                            (called by diffusion_map_gpu_repaired)
```

Backend selection happens at `Step0Config.backend ∈ {'cpu', 'gpu'}`.
`backend='gpu'` routes these leaves to CuPy (dispatch in
`step0_pipeline/pipeline.py`):

  * **`fc_similarity`** (`fc_similarity_gpu.py`) — `curr_data`,
    `t_series`, `mag_t` stay device-resident across one session's
    iter_a / iter_b loop.
  * **`surface_gradient`** (`cifti_gradient_gpu`) — consumes the
    device `FC_simi_block`; the per-block gradient sums and counts
    accumulate on device.
  * **`surface_smoothing`** (`cifti_smoothing_gpu`), **`local_minima`**
    (`find_minima_gpu`) and **`watershed`** (`watershed_edge_count_gpu`)
    — the per-block avg → smooth → minima → watershed chain.
  * **`graph_distance`** (`gradient_geodesic_distance_gpu_device`,
    Δ-stepping SSSP) — subgraph B.
  * **`diffusion_map`** (`diffusion_map_gpu_repaired.py`) — partial
    Lanczos eigsh (`cupyx.scipy.sparse.linalg.eigsh`) on the dense
    (N_down × N_down) affinity, matvecs on cuBLAS.

## Wall

Mode-B end-to-end on the YS cohort (**40 subjects × 6 sessions ×
fsaverage6 × L=300, gMSHBM**). RTX 5090 Laptop, 24 GB. 2026-05-20.
Source: internal 40-subject × 6-session cohort run; raw timing log
archived internally.

End-to-end wall on the production GPU path: step 0 — **227.41 s** ·
step 1 — 223.85 s · step 2 — 373.94 s · step 3 — 129.35 s ·
**total 954.84 s (15.91 min)**. Step 0 is 24 % of the end-to-end
total.

### Per-subject wall (3 representative subjects, warm cache except sub-001)

| sub        | CPU wall (s) | GPU wall (s) | GPU speedup |
|------------|-------------:|-------------:|------------:|
| sub-001 †  |   28.75      |    4.18      |    6.9×     |
| sub-002    |   25.27      |    4.43      |    5.7×     |
| sub-003    |   25.03      |    4.19      |    6.0×     |
| **median (warm)** | **25.15** | **4.31** | **5.8×**  |

† sub-001 carries the cold numba JIT load (~3 s extra under
``load_inputs``); sub-002 / sub-003 are warm and representative.

### Per-subgraph breakdown (sub-002, warm)

| Subgraph | CPU (s) | GPU (s) | Bottleneck |
|---|---:|---:|---|
| load_inputs            |  0.00 |  0.06 | mesh + smoothing-gather one-shot |
| A — RSFC gradients     |  6.29 |  2.33 | fc_similarity (cuBLAS sgemm + fused demean+norm) |
| B — gradient distance  |  1.69 |  0.93 | Δ-stepping SSSP (CuPy RawKernel); the 0.93 s was measured on the 2026-05 pull Bellman-Ford (§ Subgraph B GPU port) |
| C — diffusion embedding | 17.17 |  0.96 | scipy.eigsh → cupyx.scipy eigsh; dist consumed device-resident |
| D — upsample emb       |  0.06 |  0.07 | trivial |
| **WALL (sub-002)**     | **25.27** | **4.43** | — |

Subgraph C alone is **68 % of the CPU per-subject wall** (Lanczos partial
eigh on the N_down × N_down affinity); the GPU port routes it through
cupyx eigsh and recovers ~17× on that leaf. Subgraph A's GPU win
(~2.7×) is from `fc_similarity` (curr_data + t_series device-resident
across iter_a/iter_b, sgemm via cuBLAS, fused demean+norm RawKernel
replacing the prior fp64-cast-and-reduce chain — see
[`fc_similarity fused demean+norm`](#fc_similarity-fused-demeannorm)
below); the rest of A (surface_gradient, surface_smoothing,
local_minima, watershed) runs on CuPy too under `backend='gpu'`; see
the dispatch list above. Subgraph B's GPU port is
documented inline under [`## Subgraph B GPU port`](#subgraph-b-gpu-port).

### Subgraph B GPU port

The GPU solver is a per-source **Δ-stepping SSSP**
([`_kernels_gpu.py`](../arealmshbm/graph_distance/_kernels_gpu.py)):
one CTA per source, the distance row kept L2-resident, the frontier a
pair of shared-memory bitmasks drained through a compacted int32
worklist, and the transpose + normalisation fused into one 32x32 tiled
pass. Its output is bit-identical to a batched pull-based Bellman-Ford
(same fixed point; the transcribed oracle below, walls at the end of
this section).

* **Hard preconditions**, each a `ValueError` out of
  `graph_distance_gpu.py`: valence
  `M <= EDGE_SLOTS` (8, the packed edge table's slot count),
  `N <= MAX_N` (188352: the two frontier bitmasks must fit the 48 KiB
  static shared-memory budget; a fsaverage6 hemisphere is 40962), and a
  symmetric neighbour table (the kernel pushes
  `v -> nbors[v]`, so an asymmetric one would solve the transposed
  graph). Slots outside the 1-indexed range `[0, N]` and negative / NaN
  weights are refused up front too: the kernel orders distances by
  their uint32 bit pattern and terminates only on strict decreases.
  The worklist is int32, so `downsample < 1.26` (N ≥ 32768 on
  fsaverage6, down to the catalog's 1.0) solves on the GPU like on the
  CPU, bit-identical to the transcribed Bellman-Ford oracle at N=33642
  (the `downsample=1.25` icosphere; 0.41 s vs the oracle's 3.57 s).
* **Bit-stable and deterministic.** `min` / `atomicMin` are order-free,
  so the fixed point of `d[u] = min_v fl(d[v] + w(v, u))` does not
  depend on the relaxation schedule — run-to-run identical, and
  identical to the pull-based Bellman-Ford. Pinned at the production
  shape (N=12962, valence 6) by
  `graph_distance/tests/test_gpu_delta_correctness.py`, which keeps a
  transcribed pull-based Bellman-Ford as its oracle. Δ only decides how
  relaxations are bucketed, never their fixed point, so the throughput
  settings (the `_kernels_gpu.py` constants `DEFAULT_DELTA_MULT`,
  `DEFAULT_BLOCKS_PER_SM`, `DEFAULT_TPB` and the `cap` parameter) are
  all bit-neutral.
* **Cross-leaf fusion.** Sub-B's GPU output stays device-resident;
  subgraph-C's ``compute_diffusion_map_gpu_repaired`` consumes the
  device ``cp.ndarray`` directly, skipping a 670 MB D2H per hemi
  (and the matching H2D inside diffmap that the host-numpy path
  would otherwise pay). Worth another ~150 ms/hemi of round-trip that
  shows up as a subgraph-C reduction (1.02 s → 0.95 s), not as a
  sub-B leaf cost.

Measured on sub-001 (6 sessions, fsaverage6, RTX 5090), whole subgraph
B including the icosphere build and the two host-side sphere
interpolations:

| | subgraph B wall |
|---|---:|
| pull-based Bellman-Ford (2026-09) | 0.77 s |
| Δ-stepping | **0.14 s** |

The residual is host-side `make_icosphere` + `linear_interpolate_sphere`,
not the solver. End-to-end step-0 GPU wall on the same subject:
3.49 s -> 2.16 s.

The CPU/GPU sub-B output comparison on real upstream-A inputs lands
at ``max-abs-diff ≈ 1e-2`` — that delta is the well-known step-0
RNG / Lanczos algorithm-class drift in subgraph A's gradient
production, propagated through into sub-B's input ``grad_data``,
not a regression in the GPU solver. The two backends also publish
opposite orientations: the CPU Dijkstra fills ``D[source, dest]``, the
GPU ``D[dest, source]``, so on this undirected graph each is the
other's transpose up to fp32 path-sum order. On synthetic inputs (same
grad_data fed to both backends) sub-B's CPU/GPU max-abs-diff is
**7.7e-7** — bit-equivalent to fp32 ULP. The final ``emb_up``
top-7 ``|cos|`` between Python CPU and Python GPU stays at **1.0000**
(well above the historical reference bar of 0.96).

#### History — batched pull-based Bellman-Ford (2026-05 → 2026-09)

The first GPU port of sub-B, on the full (N, N) fp32 distance matrix:

* **Layout invariant.** Store ``D[v, s]`` (destination outer, source
  inner). A warp of 32 threads with shared ``v`` and consecutive ``s``
  reads any neighbor row ``D[u, s..s+31]`` as one 128 B coalesced
  transaction.
* **Pre-fused edge weights.** ``(g_v + g_u) / 2`` is computed once
  into ``edge_weights[N, M] fp32`` with a ``+inf`` sentinel for
  absent slots — the iter kernel needs no per-slot validity branch.
* **Bank-conflict-free broadcast shared mem.** Per-block cache of
  the M=6 vertex_nbors + edge_weights for the block's one ``v``;
  all 256 threads read the same ``slot`` index in the hot loop
  → CUDA broadcasts from a single bank in one cycle.
* **Gauss-Seidel in-place updates.** Reads + writes the same buffer
  each iter. Race conditions are benign for SSSP (min-reduction is
  monotone, so stale reads are upper-bound candidates that never
  produce wrong answers). Drops iteration count from 131 (Jacobi
  double-buffer) to 114 — saves both compute and memory traffic.

Per-leaf measurement at fsa6 (N=12962, M=6), both hemis:

| | CPU (numba prange) | GPU (pull-BF) | speedup |
|---|---:|---:|---:|
| sub-B (both hemis) | 1.70 s | **0.78 s** | **2.2×** |

That kernel was bandwidth-bound at ~2.6 ms/iter (theoretical floor
~2 ms/iter for the (N, N) × 7 fp32 read pattern), so the next win had
to be algorithmic — Δ-stepping. A transcribed copy is the oracle in
`graph_distance/tests/test_gpu_delta_correctness.py`.

### fc_similarity fused demean+norm

Sub-A's biggest non-GEMM cost was `_demean_norm_columns` /
`_demean_norm_rows` — a 5-pass implementation with fp64-buffer
materialization:

```python
mean64 = x_d.astype(cp.float64).mean(axis=0, keepdims=True)
x_d -= mean64.astype(cp.float32)
ss64 = (x_d.astype(cp.float64) ** 2).sum(axis=0)
mag = cp.sqrt(ss64).astype(cp.float32)
```

Each `astype(cp.float64)` materialises an fp64 array 2× the size of
the fp32 input; the `.mean` + `**2.sum` then each do another full
scan. Called 576× per subject across the iter_a × iter_b loop,
totalling ~570 ms per subject — about a quarter of sub-A's GPU wall
and 7× the cost of all sgemms combined.

The GPU path runs a [**fused RawKernel**](../arealmshbm/fc_similarity/_kernels_fused_gpu.py)
that does both passes through the fp32 buffer with fp64 accumulators
**in registers** (no global-memory fp64 staging):

* **Pass 1** — accumulate fp64 mean over the reduction axis.
* **Pass 2** — in-place demean + accumulate fp64 SS in the same pass;
  pass-2 reads hit L1 cache from pass-1.

Layout-specific kernels for the two callers — same algorithm, flipped
coalescing pattern:

* `axis0` ((T, K) row-major, reduce over T): block (256, 1); each
  thread owns one column j. Warp loads `x[t, j..j+31]` = 32
  consecutive fp32 → one coalesced 128 B transaction. No shared
  memory, except in the divide-fused variant used on FC_A / FC_B
  (`fused_div_demean_norm_columns_cupy`), which stages its per-row
  divisor in dynamic shared memory.
* `axis1` ((K, T) row-major, reduce over T): block (256, 1), one
  block per row k. Threads cooperate via an 8-byte-per-cell shared
  fp64 array with stride-1 access — no bank conflicts in the tree
  reduce.

Memory traffic per call (B = buffer bytes):

|                            | passes | DRAM traffic | speedup |
|----------------------------|-------:|-------------:|--------:|
| prior `_demean_norm_*`     | 5      | ~16 B        | 1×      |
| fused RawKernel            | 2      | ~3 B         | ~5× theoretical |

Measured on the FC_B-shaped buffer (T=240, K=7833) over 50 reps:

| | wall / call |
|---|---:|
| prior implementation | 0.478 ms |
| fused RawKernel      | **0.065 ms** (**7.37×**) |

Precision contract: the demeaned `x_d` is **bit-identical** to the
prior implementation per cell (same `x - float(mean64)` arithmetic);
`mag` differs by ≤1 ULP fp32 from a different reduction-tree shape.
The final emb_up top-7 |cos| Python-CPU vs Python-GPU stays at
**0.9999** (vs historical reference bar of 0.96).

End-to-end impact on sub-002 sub-A wall: **2.76 → 2.33 s (-15%)**.
Across the 40-subject cohort that's ~17 s saved on step 0 e2e
(roughly noise-band but consistent on multi-run averaging).

### Cohort scaling

End-to-end step 0 wall on GPU is **227.41 s for S=40** (~5.7 s/sub),
matching the warm per-subject median (4.6 s) plus ~1.0 s/sub of
``Step0Pipeline`` per-subject construct/teardown + ``save()`` disk
I/O + ``cohort.json`` hand-off. Extrapolating from the warm CPU
median: 40 × 25.0 ≈ **1002 s (~16.7 min) if step 0 ran CPU**.

### Reproduce

```bash
# end-to-end Mode B (all steps)
python -m arealmshbm.pipeline projects/<name>
```

Per-step wall timing is recorded in the driver's per-run JSON log
under `<project>/logs/`.

## Not merged (2026-09)

A full step-0 GPU rewrite exists on an internal development branch
and is **not** in this tree. What was cherry-picked from it is the bit-exact subset: the
Δ-stepping SSSP above, the reworked `fc_similarity` demean/norm
kernels (bit-identical buffers and magnitudes at the production
shape), and the nogil CPU GIFTI reader. The rest was left out.

Measured on that branch: single-subject warm step-0 wall
**3.22 s → 0.30 s**; on the 10-subject YS cohort step 0 went
**32.8 s → 9.2 s**. Downstream agreement with the MATLAB GT was
**gMSHBM 95.09 %** against a 95.13 % baseline, with cMSHBM and dMSHBM
label sets identical; 1871 step-3 label vertices moved across the 10
subjects. That is inside the same-code run-to-run band measured on
2026-09-04 (1 536–2 614 vertices between two runs of identical code),
so the label delta alone does not distinguish the rewrite from
jitter — the blockers are structural:

* **Assets are not caches.** The rewrite needs an inputs-cache v2 plus
  a `step0_down` bundle written at runtime under
  `arealmshbm/data/precomputed/`. This tree's rule is that everything
  under that path is a shipped asset, never a cache the pipeline fills
  in (see `arealmshbm/data/README.md`), so the rewrite would have to
  ship both bundles as assets first.
* **Subgraph A is not bit-exact.** Its fused stage-A path and the
  block-Krylov subgraph-C solver both move values at the ULP level
  (about 90 % of FC cells), so no per-kernel oracle against the
  current tree exists. Everything merged from the branch is bit-exact
  against what it replaced.

## RNG / orientation tolerances

On `backend='cpu'` every hot-path kernel is `@njit` numba; the
tech-stack exceptions delegate to BLAS sgemm (numpy `@`), a
scipy.sparse SpMV (the shipped smoothing gather) and Lanczos partial
eigh (`scipy.sparse.linalg.eigsh`). `backend='gpu'` runs the leaves in
the dispatch list above on CuPy (subgraph C through
`cupyx.scipy.sparse.linalg.eigsh`); BOLD reads, subsampling, the
icosphere and the sphere interpolations stay on the host. The GPU
watershed numbers catchments in atomic-counter order and runs one
Jacobi pass per threshold step instead of the permutations described
under L10, so for a given input its boundary mask is deterministic.
Three RNG / orientation tolerances are inherent to the algorithm
semantics:

* **L5 `subsampling`** seeds `np.random.seed(scan_idx)` and uses
  `np.random.permutation`. Any uniform permutation is acceptable;
  downstream consumers tolerate the draw.
* **L10 `watershed`** seeds catchments via a permutation of
  ``1..n_min`` and visits below-threshold vertices in a fresh
  permutation per threshold step. The boundary mask (label == 0) is
  statistically stable, which is what the downstream `edge_density`
  accumulator consumes.
* **L11 `icosphere`** orientation depends on the subdivision-
  traversal order; our numba builder produces the canonical
  V/F counts and a valid sphere triangulation, rotated by an
  implementation-defined transform.

A stuck (zero-variance) BOLD vertex, as in one YS sub-005 session,
yields 0/0 = NaN FC-similarity cells; the fc_similarity NaN-clamp
keeps the gradient field in range so subgraph C's Lanczos eigensolver
sees a well-formed input.
