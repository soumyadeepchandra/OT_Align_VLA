# SOT-VLA — Implementation Plan for Claude Code
## Version A — A40 proof of concept (direct GPU runs, no SLURM)

> Companion file: `plan_H200_full.md` (Version B, full training on H200 with SLURM; starts after this plan's Definition of Done). **Work only from this file for now.**

> **Project:** SOT-VLA: Semi-Supervised Alignment of Vision, Language and Action Foundation Models via Partial Structural Optimal Transport
> **Owner:** Soumyadeep Chandra (Purdue)
> **Source of truth for the method:** the proposal slides (`docs/proposal/SOT_VLA_slides.tex` / `.pdf`). Copy both into the repo at Step 0.
> **Time budget:** 14 days → **proof-of-concept (PoC) results**, not the full benchmark. **Compute:** NVIDIA A40s.
> **Audience of this file:** Claude Code. Read it in full before writing any code. Follow the steps **in order**, and do not start step *k+1* until step *k*'s gate passes.

### Scope in one paragraph
**Phase 1 (this sprint, 14 days):** a clean, tested, config-driven codebase plus PoC evidence that partial/structural OT helps in the low-paired regime: CALVIN `task_D_D` (primary) and LIBERO-10 (secondary), paired budgets {5, 10, 100}%, Stages 1→3, 1 seed (2 if time allows), and the sink-validation experiment at small scale. **Phase 2 (later, run by the user on their own GPUs):** the full benchmark grid (§11). Every Phase-2 experiment must be launchable **from configs alone, with no code changes**, so build the sweep configs and a **local multi-GPU launcher with a pluggable backend** in Phase 1 even though you only run the PoC subset. The SLURM backend is **not** built now: it will follow the conventions of the user's H200 SLURM repo (see `plan_H200_full.md`).

### Existing code you must reuse
The user has put their own partial OT / partial FGW solver code (from their REMAP work) in **`ot/fgw/partial_ot/`**. Locate it with `find . -path '*ot/fgw/partial_ot*'`; it may sit at the repo root or under `sot_vla/`. If you cannot find it, **stop and ask** instead of writing a solver from scratch. Treat this folder as **read-only reference code**: do not edit the originals. Wrap them behind the `sot_vla/ot/` API (Step 4) and fix the issues in §1 inside the wrappers, documenting each fix.

---

## 0. Operating rules for Claude Code (read first)

### 0.1 Step protocol (mandatory for every step)

Every step below has the same lifecycle:

1. **Implement** only the files listed for that step.
2. **Mock test**: run the step's `pytest` tests (CPU, synthetic tensors, < 2 min). They must pass.
3. **Real test** (if the step has one): a small run on real data or GPU (see §0.3).
4. **Write docs** in `docs/steps/stepXX_<name>/`:
   - `summary.md`: what was built, the files touched, public APIs with shapes, the commands run, the test results (pasted), and any open issues. Template in §0.4.
   - `decision.md`: every non-trivial choice made in the step, ADR-style (context, options, choice, why, how to revisit). Template in §0.5.
   - `mock_test.log`: raw pytest output (`pytest -v ... | tee`).
   - `real_test.log` (if applicable).
5. **Gate check**: compare the results against the step's pass criteria. If the gate **fails**, stop, record the failure and the hypotheses in `decision.md`, and ask the user. **Do not weaken a test to make it pass.**
6. Append one line to `docs/PROGRESS.md`: `| step | date | gate PASS/FAIL | key number | link |`.

### 0.2 Code-style rules (non-negotiable)

- **Every block is commented** with what it does, its inputs and its outputs, **including tensor shapes and dtypes**. Use this convention everywhere:

```python
def forward(self, x_v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Project frozen vision features into the shared V-L-A space.

    Args:
        x_v:  (B, T, D_v) float16/32 — frozen DINOv2 features, one per frame.
        mask: (B, T) bool — True for valid (non-padded) frames.
    Returns:
        z_v:  (B, T, D_z) float32 — L2-normalised aligned embeddings.
    """
    # --- 1. Linear + MLP projection: (B, T, D_v) -> (B, T, D_z)
    h = self.mlp(x_v.float())
    # --- 2. L2 normalise over the feature dim: (B, T, D_z) -> (B, T, D_z)
    z_v = F.normalize(h, dim=-1)
    return z_v
```

- Inside function bodies, put a `# --- N. <what> : <in shape> -> <out shape>` comment above each logical block.
- Use type hints everywhere. Add a module-level docstring to every file explaining its role in the pipeline.
- Use a shape-assert helper `utils/shapes.py::check_shape(t, "B T D", B=..., D=...)` at public API boundaries.
- Hard-code nothing: every number comes from the config. Fix seeds via `utils/seed.py`.
- Keep imports clean. Simulator packages (`calvin_env`, `libero`) are imported **only** inside `eval/` and `scripts/eval_*.py`.
- Format with `ruff` and `black` (line length 100). Add a pre-commit config.

### 0.3 GPU / long-run protocol

1. At the start of every step that needs a GPU, run `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"`.
2. **If GPUs are visible:** run the job yourself. Use `tmux`/`nohup` for anything longer than about 10 minutes, write logs to `logs/stepXX/`, and poll them.
3. **If GPUs are not visible:**
   - write `scripts/run/stepXX_<name>.sh`: a plain bash script that activates the conda env, sets `CUDA_VISIBLE_DEVICES`, and runs the job under `nohup`/`tmux` with logs to `logs/stepXX/` (no SLURM on the A40 machine);
   - write `docs/steps/stepXX_<name>/EXPECTED_OUTPUT.md` describing exactly which numbers and files the run should produce and the pass criteria;
   - **stop and ask the user** to run it and paste back `logs/stepXX/*.log` and `results/stepXX/*.json`;
   - after the user pastes the outputs, finish `summary.md` and the gate check.
4. Every training or eval script writes a machine-readable `results/<run_name>/metrics.json` plus the resolved config (`config_resolved.yaml`) and the git hash.

### 0.3b A40 execution model (no scheduler)
- **Discover the hardware first** (Step 0) and record it in `docs/HARDWARE.md`: GPU count, memory, CPU cores, RAM, free disk on the data volume, whether the GPUs are NVLink-bridged, and whether EGL rendering works. All batch sizes and worker counts are config values chosen from this file.
- **One training run per GPU.** Training runs on cached features, so a single A40 is enough for every PoC run; there is no DDP in Phase 1. Write the code so DDP can be added later (no global state in the trainer; a `torch.distributed`-ready `setup_device()` stub), and record this as a decision.
- **Local launcher** `scripts/run/launch_local.py --experiment <name> [--gpus 0,1,..] [--dry-run]`:
  - expands a Hydra experiment config into a job list;
  - keeps a simple queue that assigns each job to a free GPU via `CUDA_VISIBLE_DEVICES`;
  - runs each job as a subprocess with stdout/stderr going to `logs/<run_name>.log`;
  - skips jobs whose `results/<run_name>/metrics.json` already exists, so it is resume-safe;
  - writes `results/<experiment>/manifest.csv` (job, GPU, start, end, status, exit code).
  - The launcher has a `Backend` interface (`submit`, `poll`, `cancel`). Implement only `LocalBackend` now; `SlurmBackend` comes in Version B.
- **Simulator rollouts** run on CPU with EGL rendering on the GPU. Use N parallel env workers per eval job (config `eval.num_workers`, default = CPU cores / 4). Running one eval job alongside a training job on the same GPU is allowed only when `docs/HARDWARE.md` shows enough memory.
- Long jobs run inside a named `tmux` session (`sotvla_<run_name>`). `scripts/run/status.py` prints all running/finished jobs from the manifests and the tail of each log.
- Mixed precision is **bf16** on A40. Enable TF32 matmuls. Use `torch.compile` only if a quick test shows a speed-up without errors (log as a decision).
- **A40-specific constraints** (record measured values in `docs/HARDWARE.md`):
  - **48 GB GDDR6 per GPU** with ~700 GB/s bandwidth, roughly 2–3× less than an A100. Log-domain Sinkhorn is bandwidth-bound, so expect OT steps to be the slowest part of training. Profile them in Step 4 and size the OT batches from the measurements.
  - **FP64 is very slow on the A40** (about 1/64 of FP32). All GPU OT runs in **float32 log-domain**. float64 is used **only** in the CPU mock tests. Add a guard that raises if float64 tensors reach a GPU OT call unless `ot.allow_fp64_gpu=true`.
  - **KLOT batch size for the PoC:** default 4096 per side, with 8192 as the maximum to try. One 8k×8k fp32 plan is 256 MB, and Sinkhorn holds several, which is fine in 48 GB. SOTAlign-scale 32k batches are deferred to the H200 (Version B); log this as a decision.
  - A40s have full graphics support, so **EGL rendering for CALVIN/LIBERO should work** on the same GPUs. Running eval rollouts on one GPU while training on the others is the default split; for example, with 4 GPUs, 3 train and 1 evaluates.
  - Multi-GPU communication goes over PCIe unless NVLink bridges exist, which is another reason to keep one run per GPU.

### 0.4 `summary.md` template

```markdown
# Step XX — <name> — Summary
**Date:** YYYY-MM-DD | **Gate:** PASS/FAIL | **Time spent:** ~h
## Goal
## What was built
| File | Purpose | Key API (shapes) |
## How to run
```bash
...
```
## Mock test results (paste)
## Real test results (paste / table)
## Observations & surprises
## Open issues / TODO carried forward
## Next step prerequisites satisfied? (checklist)
```

### 0.5 `decision.md` template (one block per decision)

```markdown
## D-XX.N: <title>
- **Context:** why a decision was needed
- **Options considered:** A / B / C (pros, cons)
- **Decision:** ...
- **Rationale:** (cite slide number / paper / test result)
- **Consequences:** what this commits us to
- **Revisit if:** concrete trigger (e.g. "sink mass > 0.5 on clean data")
```

---

## 1. Known issues in the slides that the code must resolve

These came up while turning the slides into code. **The user has approved all eight resolutions (K1–K8).** Implement the corrected versions and log each one in the `decision.md` of the step where it is implemented. For K1, K4 and K8, first check how the user's code in `ot/fgw/partial_ot/` already handles the issue: if it already does it correctly, reuse it and say so; if it differs, fix it in the wrapper and prove the fix with a test.

| # | Slide | Issue | Required resolution |
|---|---|---|---|
| K1 | "Stage 2a: Partial KLOT", sink-augmented cost | Dummy–dummy entry is written as `-∞`. With `-∞`, all sink mass flows dummy→dummy, which forces **all** real mass to match, i.e. balanced OT. | Follow Chapel et al. (2020): `C̃ = [[C, 0],[0ᵀ, A]]` with `A ≫ max(C)` (effectively `+∞`; in log-domain Sinkhorn, mask that entry). Marginals are `ã=[a, 1-τ]`, `b̃=[b, 1-τ]` with `‖a‖=‖b‖=1`. Unit test: the real-block mass must equal τ. |
| K2 | KLOT vs. partial | SOTAlign defines `OT_ε(K)` on **affinities** K (maximise ⟨T,K⟩), while the partial slide uses **costs** C (minimise). | Use a single internal convention: the solver always takes a cost matrix. `C = -K` for KLOT-style affinity input (or `1-cos`; this is a config switch). Document the sign in `ot/README.md`. |
| K3 | "How Does Alignment Reach the Policy?" vs. "Stage 1" | `L_BC` is defined as an MSE on the latent `ẑ^A` on one slide and as `-log π(a_t \| o_{1:t}, l)` on the other. | Primary (option a): `L_BC = ‖ẑ^A_t − z^A_t‖²` in latent space, **plus** an action-space reconstruction term through the frozen decoder (`‖dec(ẑ^A_t) − a_{t:t+H}‖₁`), weighted by config. Option (b) baseline: direct action regression / NLL. |
| K4 | "Partial FGW" | The quadratic GW term is undefined for the sink row/column. | Compute the GW gradient term on the **real block only**; add the sink only in the linearised Sinkhorn sub-problem (partial-FGW via Frank–Wolfe / mirror descent with a sink-augmented inner solver, as in REMAP). **Wrap the user's solver in `ot/fgw/partial_ot/`** (`ot.fgw.backend: user`). Keep a minimal reference implementation (`backend: reference`) only for cross-checking in tests. |
| K5 | Cycle loss | `diag(T1)^{-1}T` blows up for rows whose mass went mostly to the sink. | Row-normalise over **real** mass with `clamp_min(eps)`, and weight each row's KL by its real mass `r_i = (T_real 1)_i / max_i(...)`. Rows with `r_i < r_min` are skipped. |
| K6 | "Stage 2b", intra-modal distance D | Time `t` is undefined for language segments. | `t_j = (j + 0.5) / n_segments` for instruction segments; `t_i = i / T` for frames and chunks. γ is in the config. |
| K7 | CALVIN data | CALVIN language windows are single sub-tasks (~64 frames), so there are no multi-step instructions natively. | For the within-episode FGW data, **chain consecutive annotated windows** from the same play segment into pseudo-long-horizon episodes, e.g. "open the drawer, then push the blue block left". Record the chaining rule in a decision. LIBERO-10 instructions are naturally multi-step ("... and ..."), so split on `and`/`then`. |
| K8 | Gradient through FGW / OT | The slides say "train heads to reproduce the plan" for KLOT, but L_FGW is a `min`. | KLOT: closed-form gradient `(1/ε)(T_student − T_teacher)` via a custom `autograd.Function`; check it against autograd in a test. FGW: envelope theorem, i.e. solve T with no grad, then evaluate the objective with detached T so that gradients flow into C and D. |

---

## 2. Datasets

### 2.1 What we need and why

| Dataset | Role in SOT-VLA | Modalities | Size (approx., **verify at download**) | Priority |
|---|---|---|---|---|
| **CALVIN `debug`** | Mock tests and dataloader development | V, A, (L) | ~1.3 GB | **P0 (Day 1)** |
| **CALVIN `task_D_D`** | Main benchmark: large unlabelled play data (V+A) plus a small language-annotated subset (V+L+A) — exactly the setting on slide 2 | V, A, L (~1% annotated) | ~166 GB | **P0** |
| **CALVIN `task_ABC_D`** | Generalisation to an unseen environment (stretch) | V, A, L | ~517 GB | P2 |
| **LIBERO** (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`; `libero_90` for unpaired pools) | Controlled suites plus the long-horizon split. Fully paired, so the paired/unpaired regime is **simulated with pairing masks** | V, L, A | ~35 GB total (verify) | **P0** |
| **BridgeData V2** (via Open X-Embodiment) | Cross-source / cross-embodiment pool for partial OT and off-task injection (ρ experiment) | V, L (partial), A | ~400 GB+ full; **use a subset of 5–10k episodes** | P1 |
| **Ego4D narrations** or **EPIC-KITCHENS-100** | Human video + text (V+L, no A) for Example 2 | V, L | TBs; **subset only**, license required | P2 (stretch; needs the user's license) |

**PoC scope (Phase 1):** download and use only CALVIN `debug` + `task_D_D` and LIBERO (`libero_10`, `libero_goal`, `libero_90`). For off-task injection in the ρ experiment, use **other-task samples from LIBERO-90 / other CALVIN tasks**, so that no Bridge download is needed in Phase 1. Implement `bridge_dataloader.py` and `ego_dataloader.py` as tested stubs with their configs, but do the downloads in Phase 2. `task_ABC_D`, Bridge and Ego are Phase 2.

### 2.2 Simulating the semi-supervised regime (`sot_vla/data/pairing.py`)

The same split logic is used for every dataset:

- **Episode-disjoint splits.** Given a fully (or partly) paired dataset, produce with a fixed seed:
  - `paired`: full V+L+A triples, a fraction `p ∈ {1, 5, 10, 25, 100}%` of the annotated windows;
  - `pool_VA`: V+A only (language dropped), from **episodes disjoint from `paired`**;
  - `pool_VL`: V+L only (actions dropped), from disjoint episodes;
  - `pool_A`: action chunks only, from disjoint episodes;
  - `pool_L`: instructions only, drawn from *other* episodes (so many have no counterpart in the batch, as on slide 8).
- **Off-task injection** (`inject_rho`): replace a fraction ρ of a pool with samples from other tasks, other robots (Bridge), or random clips. Keep a boolean `is_injected` label for sink precision/recall.
- Splits are written to `data/splits/<dataset>/<split_name>.json` and are **never regenerated silently**. Each split file carries a hash, and the hash goes into each run's `metrics.json`.

### 2.3 Required `data/README.md` (Claude Code writes this in Step 1)

It must contain: the directory layout below, the download command for each dataset, checksums and expected sizes, licenses, the format of each raw dataset (keys, shapes, dtypes, frequency), the split generation command, and the feature-cache format.

```
data/
├── README.md
├── raw/                                  # untouched downloads (read-only after download)
│   ├── calvin/{debug,task_D_D,task_ABC_D}/{training,validation}/
│   │     episode_XXXXXXX.npz             # rgb_static (200,200,3), rgb_gripper (84,84,3),
│   │                                     # rel_actions (7,), robot_obs (15,), scene_obs (24,)
│   │     lang_annotations/auto_lang_ann.npy
│   ├── libero/{libero_spatial,libero_object,libero_goal,libero_10,libero_90}/*.hdf5
│   ├── bridge_v2/                        # RLDS/TFDS subset
│   └── ego/                              # optional
├── processed/                            # unified episode format (see below)
│   └── <dataset>/episodes/<episode_id>.npz  + index.parquet
├── features/                             # frozen-encoder caches (fp16)
│   └── <dataset>/<encoder_name>/
│        vision.zarr      # (N_frames, D_v)
│        language.zarr    # (N_instr_segments, D_l)   + text table
│        action.zarr      # (N_chunks, D_a)            (per action-encoder)
│        index.parquet    # frame/chunk/segment -> episode, t, split flags
├── splits/<dataset>/{paired_p01,paired_p05,...,pool_VA,pool_VL,pool_A,pool_L,inject_rho*}.json
└── checksums.sha256
```

**Unified processed episode schema** (every dataloader outputs this, whatever the source):

| Key | Shape | dtype | Notes |
|---|---|---|---|
| `rgb_static` | (T, H, W, 3) | uint8 | resized to 224 at feature-extraction time |
| `rgb_wrist` | (T, h, w, 3) | uint8 | optional |
| `actions` | (T, 7) | float32 | Δpose(6) + gripper(1), normalised by per-dataset stats |
| `state` | (T, D_s) | float32 | proprioception (CALVIN 15, LIBERO 9 eef+gripper; configurable) |
| `instructions` | list[str] | — | full instruction(s) |
| `segments` | (S, 2) | int | [start, end) frame ranges per instruction segment, if known (else empty) |
| `has_V/has_L/has_A` | bool | — | modality availability flags |
| `episode_id`, `source`, `task_id` | — | — | provenance, used for disjoint splits and injection |

---

## 3. Repository layout (target)

```
sot-vla/
├── README.md                     # quick start, env, run commands, results table
├── plan.md                       # this file
├── pyproject.toml / environment/
│   ├── env_train.yml             # main env: py3.10, torch 2.x, CUDA 12.x
│   ├── env_calvin.yml            # CALVIN sim eval env
│   └── env_libero.yml            # LIBERO sim eval env
├── configs/                      # Hydra
│   ├── config.yaml               # defaults list
│   ├── data/{calvin_debug,calvin_D,libero_10,libero_goal,bridge_pool,synthetic}.yaml
│   ├── encoders/{vision_dinov2_b14,vision_siglip,lang_mpnet,lang_t5,action_ae,action_dct,action_fast}.yaml
│   ├── ot/{sinkhorn,partial,fgw,cycle}.yaml
│   ├── model/{heads,policy_latent,policy_direct}.yaml
│   ├── train/{stage1_paired,stage2_pklot,stage3_fgw,stage4_cycle}.yaml
│   ├── eval/{calvin,libero,alignment}.yaml
│   └── experiment/               # one file per paper experiment (budget sweeps, ablations)
├── sot_vla/
│   ├── data/
│   │   ├── base.py               # EpisodeDataset ABC + unified schema + collate
│   │   ├── calvin_dataloader.py
│   │   ├── libero_dataloader.py
│   │   ├── bridge_dataloader.py
│   │   ├── ego_dataloader.py     # stub until license/data available
│   │   ├── synthetic_dataloader.py  # planted-structure toy data for tests
│   │   ├── pairing.py            # semi-supervised splits + off-task injection
│   │   ├── feature_dataset.py    # reads features/*.zarr -> tensors (training uses ONLY this)
│   │   ├── samplers.py           # B_p (paired), B_u (unpaired pools), B_e (episodes) samplers
│   │   └── normalization.py      # action/state stats
│   ├── encoders/
│   │   ├── vision.py             # frozen DINOv2 / SigLIP wrappers
│   │   ├── language.py           # frozen sentence encoders
│   │   └── action.py             # ActionEncoder ABC; DCT (exact inverse), chunk-AE, FAST adapter
│   ├── teacher/
│   │   └── gcca.py               # generalized multi-view CCA with missing views
│   ├── ot/
│   │   ├── fgw/partial_ot/       # USER-PROVIDED solver code (read-only; wrapped, never edited)
│   │   ├── backends.py           # adapter: user solver <-> sot_vla.ot API (shapes, dtype, device, batching)
│   │   ├── README.md             # conventions: cost vs affinity, ε, τ, sink layout
│   │   ├── sinkhorn.py           # log-domain batched Sinkhorn
│   │   ├── partial.py            # sink augmentation + extraction of real block / sink mass
│   │   ├── klot.py               # KLOT / partial KLOT autograd.Function
│   │   ├── fgw.py                # entropic partial FGW (+ low-rank option later)
│   │   └── cycle.py              # conditional plans + composition
│   ├── models/
│   │   ├── heads.py              # f_V, f_L, f_A
│   │   ├── policy.py             # latent-action policy (a), direct policy (b), retrieval (c)
│   │   └── action_decoder.py     # frozen decoder wrapper
│   ├── losses/
│   │   ├── bc.py  align.py  pot.py  fgw_loss.py  cycle_loss.py
│   │   └── total.py              # weighted sum + per-term logging
│   ├── training/
│   │   ├── trainer.py            # stage-aware loop, AMP bf16, grad clip, ckpt, W&B/TensorBoard
│   │   └── callbacks.py          # sink monitor, plan visualiser, early stop
│   ├── eval/
│   │   ├── calvin_rollout.py  libero_rollout.py
│   │   ├── retrieval.py  mutual_knn.py  sink_pr.py  stage_localization.py  cycle_error.py
│   │   └── plots.py              # the key plot: success vs % paired
│   └── utils/{shapes.py, seed.py, io.py, logging.py, registry.py}
├── scripts/
│   ├── download/{calvin.sh, libero.sh, bridge.py}
│   ├── preprocess.py             # raw -> processed unified episodes
│   ├── make_splits.py
│   ├── extract_features.py       # frozen encoders -> features/*.zarr (GPU)
│   ├── train_action_ae.py        # pretrain + freeze chunk autoencoder
│   ├── probe_mutual_knn.py       # Step-0 hypothesis probe
│   ├── train.py                  # main entry (Hydra)
│   ├── infer.py                  # load ckpt, run policy on an obs/instr -> action chunk
│   ├── eval_calvin.py  eval_libero.py  eval_alignment.py
│   ├── toy_examples.py           # reproduces slide Examples 1 & 3 numerically
│   └── run/                      # launch_local.py, status.py, per-step .sh scripts (no SLURM in Version A)
├── tests/                        # one test file per module, all CPU + synthetic
├── docs/
│   ├── proposal/                 # slides .tex/.pdf
│   ├── PROGRESS.md
│   └── steps/stepXX_<name>/{summary.md, decision.md, mock_test.log, real_test.log}
├── logs/  results/  checkpoints/   # git-ignored
```

---

## 4. Config system

- **Hydra 1.3 + OmegaConf**, chosen for clean per-experiment overrides and `--multirun` sweeps over budget, τ and ρ. Log this as D-00.1.
- `configs/config.yaml` example:

```yaml
defaults:
  - data: calvin_D
  - encoders@enc.vision: vision_dinov2_b14
  - encoders@enc.language: lang_mpnet
  - encoders@enc.action: action_ae
  - ot: partial
  - model: policy_latent
  - train: stage2_pklot
  - eval: calvin
  - _self_

seed: 0
run_name: ${train.name}_${data.name}_p${data.paired_frac}_s${seed}
paths: {data_root: ./data, out_root: ./results, ckpt_root: ./checkpoints}

dims:            # single place for embedding sizes
  d_v: 768       # DINOv2 ViT-B/14 CLS
  d_l: 768       # all-mpnet-base-v2
  d_a: 256       # action-AE latent
  d_z: 512       # shared space
chunk: {H: 10, state_dim: 15}
loss_weights: {beta_align: 1.0, lambda_pot: 0.5, lambda_fgw: 0.1, lambda_cycle: 0.0,
               lambda_mn: {VL: 1.0, VA: 1.0, LA: 1.0}}
ot:
  cost: one_minus_cos        # or neg_affinity (K2)
  eps_student: 0.05
  eps_teacher: 0.03
  tau: 0.8                   # transported real mass
  tau_mode: fixed            # fixed | prior (penalise |sink - (1-tau0)|)
  sink_dummy_cost: 1.0e4     # K1: large positive, NOT -inf
  n_iters: 100
  fgw: {alpha: 0.5, gamma: 0.5, outer_iters: 10,
        backend: user,                       # user | reference
        user_code_path: ot/fgw/partial_ot}   # user's REMAP-derived solver (read-only)
```

- Every config key used in code must be documented in `configs/README.md` (key, type, default, meaning, which slide).

---

## 5. Environment setup

Three conda envs, because the simulators pin old dependencies and must not constrain training (D-00.2):

| Env | Python | Purpose | Key packages |
|---|---|---|---|
| `sotvla` | 3.10 | preprocessing, feature extraction, training, offline eval | torch 2.x + CUDA 12.x, transformers, timm, sentence-transformers, hydra-core, zarr, pyarrow, POT (reference checks only), einops, wandb/tensorboard, pytest, ruff |
| `sotvla-calvin` | 3.8 (per CALVIN repo) | CALVIN rollouts | calvin_env (pybullet), torch, transformers (for frozen encoders at test time) |
| `sotvla-libero` | 3.8/3.9 (per LIBERO repo) | LIBERO rollouts | libero, robosuite, mujoco, torch, transformers |

- Headless rendering on the A40 nodes: `export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`, and set `EGL_DEVICE_ID` to match `CUDA_VISIBLE_DEVICES`.
- The policy checkpoint is a plain `state_dict` + resolved config. Eval envs import only `sot_vla.models`, `sot_vla.encoders` and `sot_vla.utils`, which must stay importable on Python 3.8: no `match`, no `X | Y` type syntax at runtime in those modules (use `from __future__ import annotations`).
- `scripts/check_env.py` prints versions, CUDA, the EGL test render and HF model availability. It is the Step 0 real test.

---

## 6. Step-by-step build (each step = implement → mock test → real test → docs → gate)

> Timeline assumes Day 1 = Tue Dec 1. Start the big downloads on Day 1 in the background; they gate Step 2's real test.

### Step 0 — Scaffold, environments, config (Day 1)
- **Build:** repo skeleton (§3), `pyproject.toml`, the three env files, Hydra configs with all keys from §4, `utils/` (shapes, seed, io, logging, registry), `scripts/check_env.py`, `docs/PROGRESS.md`, pre-commit.
- **Mock test:** `tests/test_config.py` (every config composes, and every `experiment/*.yaml` resolves with no missing keys); `tests/test_shapes.py`.
- **Real test:** `check_env.py` in all three envs, including an EGL render for CALVIN and LIBERO.
- **Gate:** all envs report OK; the Hydra config prints resolved.
- **Decisions to log:** Hydra vs. plain OmegaConf; env split; logging backend.

### Step 1 — Data download, preprocessing, dataloaders, splits (Days 1–2)
- **Build:**
  - `scripts/download/*` (resumable, with checksums); start `task_D_D` and LIBERO downloads immediately.
  - `data/base.py`: `EpisodeDataset` ABC with the unified schema (§2.3).
  - `calvin_dataloader.py`: reads `episode_XXXXXXX.npz` ranges and `auto_lang_ann.npy` (`info.indx` windows, `language.ann`, `language.task`). Exposes (i) annotated windows → triples, (ii) unannotated play segments → V+A, (iii) chained windows → multi-step episodes (K7).
  - `libero_dataloader.py`: reads HDF5 demos (`data/demo_i/obs/agentview_rgb`, `eye_in_hand_rgb`, `ee_states`, `gripper_states`, `actions`) and gets the language from the task/BDDL name. Note: LIBERO images are stored upside-down, so flip them and log the flip as a decision.
  - `bridge_dataloader.py` (subset, RLDS via `tensorflow_datasets` in a separate preprocessing call only); `ego_dataloader.py` stub.
  - `synthetic_dataloader.py`: planted latent "stage" sequences with known V/L/A correspondences, controllable time-warping, pauses, and off-task samples (used by every later mock test).
  - `pairing.py` + `scripts/make_splits.py` (§2.2), `normalization.py`.
  - `data/README.md` (§2.3).
- **Mock test:** `test_dataloaders.py` (synthetic + CALVIN `debug`: keys, shapes, dtypes, no NaNs, action normalisation round-trip, instruction-window alignment); `test_pairing.py` (episode disjointness across pools, exact fractions, determinism under seed, `is_injected` count = ρ·N).
- **Real test:** iterate one full epoch of CALVIN `debug` and LIBERO-10; report the counts (episodes, frames, annotated windows, chained episodes) in `summary.md`.
- **Gate:** all tests pass; counts match the dataset docs (± documented reason).
- **Decisions:** camera(s) used; action space (CALVIN `rel_actions`); chunk horizon H; chaining rule; LIBERO image flip; state dims.

### Step 2 — Frozen encoders + feature cache + action autoencoder (Days 2–3, GPU)
- **Build:**
  - `encoders/vision.py`: DINOv2 ViT-B/14 (default; CLS + mean-pooled patch, configurable) and SigLIP image tower (alternative). Batched, fp16, `torch.no_grad`, input `(N,3,224,224)` → `(N,D_v)`.
  - `encoders/language.py`: `all-mpnet-base-v2` (default) and T5-base encoder mean-pool (alternative). `list[str]` → `(N, D_l)`.
  - `encoders/action.py`: `ActionEncoder` ABC with `encode(a:(N,H,7), s:(N,H,D_s)) -> (N,D_a)` and `decode(z) -> (N,H,7)`. Implementations:
    1. `DCTActionEncoder`: truncated DCT per dim; exact (lossy-truncation) inverse; no training.
    2. `ChunkAE`: 1D-conv/MLP autoencoder conditioned on state, trained **only on action chunks** (abundant, no pairing needed) by `scripts/train_action_ae.py`, then **frozen**.
    3. `FASTAdapter` (optional): wraps the FAST tokenizer if it is installable; otherwise skip and log.
  - `scripts/extract_features.py`: writes `features/<dataset>/<encoder>/*.zarr` + `index.parquet`. Resumable and sharded across GPUs.
- **Mock test:** `test_encoders.py` (shape and dtype per encoder with tiny random weights / a mocked HF model; DCT encode→decode error < tol; AE overfits 64 chunks to MSE < 1e-3; determinism).
- **Real test (GPU):** extract CALVIN `debug` features, then `task_D_D` + LIBERO. Train the ChunkAE on CALVIN D chunks. Report throughput (frames/s), cache size, and AE reconstruction error on validation (per-dim MAE in original units).
- **Gate:** AE validation reconstruction is good enough for control: gripper-sign accuracy > 99%, translation MAE reported and judged against action scale; caches load in `feature_dataset.py`.
- **Decisions:** encoder defaults; CLS vs. pooled; AE architecture and latent size; whether FAST is included.

### Step 3 — Step-0 hypothesis probe: mutual k-NN (Day 3) — **decision gate for the paper framing**
- **Build:** `eval/mutual_knn.py` (mutual k-NN overlap between two embedding sets of paired items, k ∈ {5,10,20}, with a random-pairing baseline and bootstrap CI); `scripts/probe_mutual_knn.py`.
- **Mock test:** synthetic: identical geometry gives overlap ≈ 1; random gives ≈ k/N; a planted 50% shared subspace gives something in between.
- **Real test:** held-out CALVIN triples + LIBERO: overlap for V–L, V–A, L–A × action encoders {DCT, ChunkAE, (FAST)} × {raw features, CCA-projected}.
- **Gate / decision rule (slide "Step 0: Test the Hypothesis Before Building on It"):** report a table. If V–A/L–A overlap is clearly above random (CI excludes the baseline), proceed with the framing as planned. If not, **stop and ask the user**, because the paper reframes to "which action representations are alignable". Either way the code continues, but the decision is the user's.
- **Decisions:** chosen default action encoder for all later steps.

### Step 4 — OT core library (Day 4) — highest-risk math, most tests

**4a. Audit the user's code first (about 2 h, before writing anything).** Write `docs/steps/step04_ot/USER_CODE_AUDIT.md` covering:
- an inventory of every file and function in `ot/fgw/partial_ot/`: signature, input/output shapes, dtype/device assumptions, framework (NumPy / PyTorch / POT), batched or not, differentiable or not;
- how it implements the sink / partial mass (check against K1), the treatment of the GW term with sinks (K4), entropic vs. exact, the stopping criteria and any hard-coded constants;
- dependencies and whether they install cleanly in `env_train.yml`;
- a mapping table from each `sot_vla.ot` API function to the user function it wraps, or "new" if there is no counterpart (likely new: batched GPU Sinkhorn for 4k–8k KLOT batches on the A40, the KLOT autograd function, cycle);
- **a characterisation test**: run the user's code on 3 fixed random inputs and save the outputs to `tests/fixtures/user_ot_reference.npz`. Every wrapper must reproduce these (to 1e-5) wherever no K-fix changes the semantics.

If the user's code is NumPy/CPU-only, keep it as the `backend: user` path for the episode-level FGW (small n ≲ 100 makes it cheap), and write a PyTorch port only if profiling in Step 9 shows it is the bottleneck (log as a decision).

**4b. Build** (`sot_vla/ot/`, all batched and differentiable where needed; float32 on GPU, float64 allowed on CPU for tests only). Reuse the user's code through `backends.py` wherever the audit maps a function:
  - `sinkhorn.py`: log-domain Sinkhorn `(B,n,m) cost, (B,n) a, (B,m) b → (B,n,m) T`, with convergence check, masking for padded entries, and the ε-scaling option.
  - `partial.py`: `augment_with_sink(C, a, b, tau, dummy_cost)` → `(B,n+1,m+1)`; `split_plan(T̃)` → `T_real (B,n,m)`, `row_sink (B,n)`, `col_sink (B,m)`. Implements **K1**.
  - `klot.py`: `PartialKLOT(autograd.Function)`: forward computes the teacher plan (no grad) and the student plan, and returns `KL(T* ‖ T)` over the **augmented** plan (so the student also learns sink assignments; logged as decision D-04.x, with the real-block-only KL as the ablation). Backward is the closed form `(1/ε)(T − T*)` w.r.t. the student cost/affinity (**K2, K8**).
  - `fgw.py`: entropic partial FGW, square loss, using the tensor trick `O(n²m + nm²)` (Peyré et al. 2016), mirror-descent outer loop, sink-augmented inner Sinkhorn (**K4**), returns `T` and the objective with detached T (**K8**). Leave a `low_rank` hook as a TODO stub.
  - `cycle.py`: `conditional(T_real, eps)` and `compose(P_VL, P_LA)` (**K5**).
  - `ot/README.md`: conventions.
- **Mock tests** (`test_ot_*.py`, CPU, float64):
  1. Balanced Sinkhorn marginals error < 1e-6; matches `POT.sinkhorn` on random inputs.
  2. Partial: real-block mass = τ ± 1e-5 for τ ∈ {0.5,0.8,0.95}; the `-∞` variant fails this test (regression test for K1).
  3. Planted outliers: 20% of rows have no counterpart. With τ=0.8, sink precision/recall > 0.9 at small ε; balanced OT assigns them anyway.
  4. KLOT custom gradient = autograd through unrolled Sinkhorn (rel. err < 1e-3).
  5. FGW: a monotone time-warped sequence with pauses is recovered (≥ 95% of mass on the correct stage), where feature-only OT is worse. This reproduces the spirit of the "Example 3: Different Motions, Shared Task Structure" slide.
  6. Cycle: consistent permutation plans give loss ≈ 0; a corrupted P_VA gives loss > 0; there is no NaN when a row is fully sunk.
  7. Batched == looped; GPU == CPU (when a GPU is available).
  8. `backend: user` and `backend: reference` agree on partial FGW plans (within tolerance) on the synthetic episodes, and the wrappers reproduce `user_ot_reference.npz`.
- **Real test:** `scripts/toy_examples.py` reproduces the numbers on slides "Example 3" (feature-only vs. FGW ≈ 53% vs. 98% on-stage mass) and "How SOT-VLA Finds Correspondences" (NN vs. balanced vs. partial for clip C). Report how close we get; exact equality is not required, but the qualitative ordering must hold. Benchmark runtime and peak memory for n=m ∈ {64, 1k, 4k, 8k} on an A40, in fp32. 16k is optional, only to report the scaling trend.
- **Gate:** all 8 tests pass; the audit is complete; toy ordering reproduced; report Sinkhorn time and memory at 4k and 8k on an A40, then choose the default KLOT batch so that OT takes ≤ 50% of the step time (log as a decision).
- **Decisions:** K1–K8 resolutions; ε defaults; float precision; KL over augmented vs. real block.

### Step 5 — Tri-modal GCCA teacher + heads + supervised losses (Day 5)
- **Build:**
  - `teacher/gcca.py`: generalized CCA on triples (MAXVAR formulation, ridge-regularised), plus pairwise CCA terms from pairs with a missing view (V+A play, V+L video). Fit once on CPU/GPU with closed-form eigendecomposition; save `W_V, W_L, W_A`. `teacher_affinity(x_m, x_n) → (n_m, n_n)`.
  - `models/heads.py`: `f_V, f_L, f_A` (2-layer MLP + LayerNorm + L2-norm, `D_m → D_z`), initialised from the teacher projections when dims allow (warm start, slide "Overall Objective and Training", algorithm line 2).
  - `losses/align.py`: InfoNCE (learnable temperature) and SigLIP-sigmoid variants for VL, VA, LA, with masks for missing modalities.
- **Mock test:** GCCA recovers a planted shared subspace (canonical corr > 0.95; principal-angle check); heads have the right shapes and norms; InfoNCE on perfectly aligned inputs approaches its minimum; the masked loss ignores missing pairs.
- **Real test:** fit the teacher on CALVIN paired p ∈ {1,5,10}%. Report teacher retrieval R@1/5 (V↔L, V↔A, L↔A) on held-out data. This is the "CCA teacher only" baseline row.
- **Gate:** teacher R@1 > random by a clear margin at 10%.
- **Decisions:** CCA regularisation; dims; InfoNCE vs. SigLIP default.

### Step 6 — Policy, BC loss, trainer, inference; Stage 1 = paired-only baseline (Day 6)
- **Build:**
  - `models/policy.py`:
    - (a) `LatentActionPolicy`: a small causal transformer over `(z^V_{t-h+1:t}, z^L)` with state token → `ẑ^A_t (B, D_z)` → linear map to the action-AE latent → frozen `decode` → `a_{t:t+H} (B,H,7)`;
    - (b) `DirectPolicy`: same backbone with an action-regression head (baseline);
    - (c) `RetrievalPolicy`: nearest `z^A` from the paired bank.
  - `losses/bc.py`: K3.
  - `losses/total.py`: weighted sum and per-term logging.
  - `training/trainer.py`: stage-aware loop with three samplers (`B_p`, `B_u`, `B_e`), bf16 AMP, grad clipping, cosine LR, EMA (optional), checkpoints every N steps plus best-by-val, resume, and per-loss/plan-statistic logging (sink mass, plan entropy).
  - `scripts/train.py` (Hydra entry), `scripts/infer.py` (`--ckpt --image --instruction` → prints the action chunk; also a batch mode on held-out episodes that reports action MSE).
- **Mock test:** a 200-step synthetic overfit (loss falls by > 90%); checkpoint save/load gives identical outputs; inference shape `(H,7)`; the trainer runs each stage config for 5 steps on synthetic data with no NaNs.
- **Real test (GPU):** Stage 1 (`L_BC + β L_align`) on CALVIN-D features at p ∈ {5,10,100}%: offline action MSE, retrieval R@k.
- **Gate:** the 100%-paired model reaches sensible offline action error (state it); the trainer is stable.
- **Decisions:** policy size, history length h, chunk execution (open-loop vs. temporal ensembling).

### Step 7 — Simulator evaluation harness (Day 7)
- **Build:** `eval/calvin_rollout.py` (standard 1000 five-instruction chains → success per position + avg. chain length; runs in `sotvla-calvin`); `eval/libero_rollout.py` (50 trials/task, fixed init states → per-task + mean success; runs in `sotvla-libero`). Both support parallel workers, seeds, and saving videos for the first k failures. Add `eval/plots.py`.
- **Mock test:** run each rollout with a **random-action policy** for 2 episodes. It must run end-to-end and report ~0 success; check the metrics JSON schema.
- **Real test (GPU):** evaluate the Step-6 checkpoints and fill in the first rows of the main table.
- **Gate:** the 100%-paired baseline gets non-trivial success (if it is near 0, debug before adding OT, since none of the later comparisons would mean anything).
- **Decisions:** eval protocol details; number of seeds (≥ 3 for the final table).

### Step 8 — Stage 2: + Partial KLOT on unpaired pools (Days 8–9)
- **Build:** `losses/pot.py`: for each pair (VL, VA, LA), sample from the appropriate pools, compute teacher costs from GCCA and student costs from the heads, then apply `PartialKLOT`. Add τ modes (`fixed`, `prior` penalty) and `callbacks.py` sink monitor (which samples sink, with the injected flag).
- **Mock test:** on synthetic pools with 30% injected off-task samples, partial-KLOT training increases retrieval on clean items and pushes sink P/R > 0.8, while balanced-KLOT does not; gradients are non-zero for all heads.
- **Real tests (GPU):**
  1. CALVIN-D at p ∈ {1,5,10}%: success vs. Stage 1 (same budget, same steps; also a **compute-matched** Stage-1 run).
  2. **Sink validation experiment** (slide "Choosing τ and Avoiding a Lazy Sink"), at PoC scale: ρ ∈ {0, 0.3} injected from other CALVIN tasks / LIBERO-90, τ ∈ {1.0 (balanced), 0.7}, reporting sink precision/recall and retrieval. This is alignment-only, so no simulator rollouts and it is cheap. Expected: balanced degrades with ρ, and partial holds when τ ≈ 1−ρ. The full ρ × τ grid is in Phase 2 (`experiment/sink_grid.yaml`).
- **Gate:** partial ≥ balanced at ρ > 0, and Stage 2 ≥ Stage 1 at ≤ 10% paired on at least one benchmark. If not, stop and report to the user with diagnostics.
- **Decisions:** τ default per pool; λ_pot; batch size for OT (A40: 4k default, 8k max; 32k deferred to the H200).

### Step 9 — Stage 3: + Partial FGW within episodes (Day 10)
- **Build:** `losses/fgw_loss.py`. The episode sampler yields chained CALVIN episodes / LIBERO-10 episodes, with frames, instruction segments and chunks. Build `D^m` (feature + temporal, K6) and compute FGW for VA and LA (default); VL is a config switch (ablation). Add `eval/stage_localization.py`: frame→segment accuracy against the known window boundaries in chained CALVIN episodes.
- **Mock test:** synthetic episodes with time-warping, pauses and a "slipped grasp" (as in Example 1): FGW stage accuracy > feature-only by a clear margin; pause frames go to the sink at τ < 1; the loss gradient flows into `f_V` and `f_A`.
- **Real test (GPU):** Stage 3 vs. Stage 2 on CALVIN-D (p = 5, 10%) and LIBERO-10: success plus stage-localisation accuracy.
- **Gate:** stage localisation improves; success is not worse. If success is flat, keep FGW as reported but log it.
- **Decisions:** α, γ, episode length cap, VL-FGW off by default.

### Step 10 — Stage 4: + Cycle consistency (Day 11, optional per slides)
- **Build:** `losses/cycle_loss.py` (K5) on plans computed on the **same** V/L/A samples in a batch; add `eval/cycle_error.py`.
- **Mock test:** as in Step 4 test 6, plus training on synthetic data reduces cycle error.
- **Real test:** cycle error before/after, and success at p = 5%.
- **Gate:** cycle error drops; success is not worse. Otherwise mark it optional and leave it off in the main config.

### Step 11 — PoC experiments + key plot (Days 12–13)
**PoC run matrix (about 20 training runs; run in this order and stop wherever time runs out):**

| Priority | Benchmark | Paired p | Runs | Seeds |
|---|---|---|---|---|
| 1 | CALVIN-D | 5%, 10% | Stage 1 (contrastive-only), Stage 2 (+P-KLOT), Stage 3 (+FGW) | 1 |
| 2 | CALVIN-D | 100% | Stage 1 (upper reference) | 1 |
| 3 | CALVIN-D | 5% | balanced KLOT (SOTAlign pairwise), CCA-teacher-only | 1 |
| 4 | LIBERO-10 | 5%, 100% | Stage 1, Stage 3 | 1 |
| 5 | CALVIN-D | 5% | 2nd seed for Stage 1 and Stage 3 | +1 |
| 6 (if time) | CALVIN-D | 5% | policy (a) vs. (b) ablation | 1 |

- CALVIN eval for the PoC uses **250 chains** (`eval.n_chains=250`), not 1000, to save rollout time; label this clearly in every table. LIBERO uses 20 trials/task (Phase 2: 50).
- **PoC deliverables:** `results/poc_table.csv`, `results/plots/poc_success_vs_paired.pdf` (SOT-VLA vs. contrastive-only at 5/10/100%), `results/plots/poc_sink_pr.pdf`, and a 1-page `docs/POC_REPORT.md`. The report covers: the claim tested, the numbers with eval budget and seed count stated, what worked, what didn't, and a go/no-go recommendation for Phase 2 with the configs to run.
- **Also build (but do not run) the Phase-2 configs** listed in §11: `experiment/main_budget_sweep.yaml`, `experiment/sink_grid.yaml`, `experiment/ablations.yaml`, `experiment/generalization_abc_d.yaml`, and run each through `python scripts/run/launch_local.py --experiment <name> --dry-run` to prove it composes and produces the right job list (job count printed). The PoC runs themselves are launched with the same launcher (`experiment/poc.yaml`).
- **Gate:** every PoC run is logged with config + split hash + seed; plots regenerate from CSV with one command; the Phase-2 dry-runs pass.

### Step 12 — Consolidation (Day 14)
- Write the top-level `README.md` (install, data, train, infer, eval, reproduce-table commands), a results summary, a list of known limitations, and an index of all `decision.md` entries in `docs/DECISIONS_INDEX.md`. Make sure `pytest -q` passes from a clean clone.

---

## 7. Commands the final repo must support (spec for README)

```bash
# Env
conda env create -f environment/env_train.yml && conda activate sotvla && pip install -e .
python scripts/check_env.py

# Data
bash scripts/download/calvin.sh debug D        # -> data/raw/calvin/
bash scripts/download/libero.sh libero_10 libero_goal libero_90
python scripts/preprocess.py data=calvin_D
python scripts/make_splits.py data=calvin_D data.paired_fracs=[0.01,0.05,0.1,0.25,1.0] seed=0
python scripts/extract_features.py data=calvin_D enc.vision=vision_dinov2_b14
python scripts/train_action_ae.py data=calvin_D

# Probe (Step-0 hypothesis)
python scripts/probe_mutual_knn.py data=calvin_D

# Train (stages)
python scripts/train.py train=stage1_paired data=calvin_D data.paired_frac=0.05
python scripts/train.py train=stage2_pklot  data=calvin_D data.paired_frac=0.05 ot.tau=0.8
python scripts/train.py train=stage3_fgw    data=libero_10 data.paired_frac=0.05
python scripts/run/launch_local.py --experiment poc --gpus 0,1,2,3      # PoC grid, one job per GPU
python scripts/run/launch_local.py --experiment main_budget_sweep --dry-run
python scripts/run/status.py

# Inference
python scripts/infer.py ckpt=checkpoints/<run>/best.pt image=path.png instruction="open the drawer"

# Eval
conda activate sotvla-calvin && python scripts/eval_calvin.py ckpt=... eval.n_chains=1000
conda activate sotvla-libero && python scripts/eval_libero.py ckpt=... eval.suite=libero_10
python scripts/eval_alignment.py ckpt=...    # retrieval, mutual kNN, sink P/R, stage loc., cycle err
```

---

## 8. Metrics logged per run (`metrics.json`)

- **Downstream:** CALVIN success@1..5 and avg. chain length; LIBERO per-task and mean success; offline action MSE.
- **Alignment:** R@1/5 for V↔L, V↔A, L↔A; mutual-kNN before/after; sink precision/recall (when injected); stage-localisation accuracy; cycle error.
- **Plan statistics:** real mass, sink mass per modality pair, plan entropy, Sinkhorn iterations to convergence.
- **Efficiency:** step time, peak GPU memory, OT time per step, inference latency per chunk.
- **Provenance:** git hash, config, split hash, seed, data/encoder versions.

---

## 9. Two-week schedule at a glance

| Day | Steps | GPU needed | User input possibly needed |
|---|---|---|---|
| 1 | 0, start downloads, begin 1 | no | confirm data disk path, W&B entity |
| 2 | 1 finish, 2 start | yes (features) | outputs if no GPU access |
| 3 | 2 finish, **3 probe** | yes | **framing decision after probe** |
| 4 | 4 OT library | optional (benchmark) | — |
| 5 | 5 teacher + heads | light | — |
| 6 | 6 policy + Stage 1 | yes | — |
| 7 | 7 sim eval | yes | — |
| 8–9 | 8 partial KLOT + sink exp. | yes | review gate result |
| 10 | 9 FGW | yes | — |
| 11 | 10 cycle | yes | — |
| 12–13 | 11 PoC runs + plots + Phase-2 configs | yes (~20 runs, local launcher) | run `launch_local.py` yourself if Claude Code can't see the GPUs |
| 14 | 12 consolidation + `POC_REPORT.md` | no | final review, go/no-go for Phase 2 |

**Scope notes:** the PoC is about 20 training runs plus reduced-budget rollouts, which fits in 14 days on A40s because training runs on cached features. Simulator rollouts are the bottleneck, so parallelise eval workers in Step 7. If anything slips, cut from the bottom of the Step-11 priority table, **never** the tests or the step docs. Step 10 (cycle) is the first stage to drop if the schedule is tight: its code and tests stay, but its PoC run moves to Phase 2.

---

## 10. Definition of done for Phase 1 (PoC sprint)

- [ ] `pytest -q` is green on CPU from a clean clone.
- [ ] Every step has `summary.md`, `decision.md` and test logs; `PROGRESS.md` is complete.
- [ ] `USER_CODE_AUDIT.md` is done, and the user's `ot/fgw/partial_ot/` code is wrapped (not rewritten) and covered by characterisation tests.
- [ ] The Step-3 probe table and the user's framing decision are recorded.
- [ ] PoC results: Stages 1/2/3 on CALVIN-D at p ∈ {5,10}% plus the 100% reference; LIBERO-10 at 5%/100% (priority-4 rows, if time allows).
- [ ] PoC sink P/R plot; PoC success vs. % paired plot.
- [ ] `docs/POC_REPORT.md` with a go/no-go recommendation.
- [ ] All Phase-2 experiment configs dry-run successfully through `launch_local.py`, and the launcher's `Backend` interface is documented for the future `SlurmBackend`.
- [ ] `docs/HANDOFF_TO_H200.md`: what Version B needs to know (env pins, data paths, checkpoint format, known bottlenecks, measured run times per job on the A40).
- [ ] The README reproduces every number in `results/poc_table.csv`.

---

## 11. Phase 2 — not part of this plan

Full-scale training and the benchmark grid run on the H200 cluster with SLURM and are specified in **`plan_H200_full.md`**. From that phase, this plan only requires:
- the experiment configs `main_budget_sweep`, `sink_grid`, `ablations`, `generalization_abc_d` and `cross_embodiment`, which exist and dry-run;
- the launcher `Backend` interface;
- the code paths for `bridge_dataloader.py`, `ego_dataloader.py` and the `ot.fgw.low_rank` hook (stubs with tests are fine);
- `docs/HANDOFF_TO_H200.md`.
