# Config reference

Hydra 1.3 + OmegaConf (D-00.1). Root: `configs/config.yaml`. Groups: `data/`, `encoders/`
(mounted three times as `enc.vision`, `enc.language`, `enc.action`), `ot/`, `model/`, `train/`,
`eval/`. `experiment/` holds **launcher specs**, not Hydra groups (D-00.7).

`tests/test_config.py::test_every_config_key_is_documented` fails if any key of any composed
config is missing from this file. Add the key here when you add it to a yaml.

Slide references use the slide titles of `docs/proposal/SOT_VLA_slides.pdf`.

## Root (`config.yaml`)

| Key | Type | Default | Meaning | Slide / plan |
|---|---|---|---|---|
| `seed` | int | 0 | Global seed (`utils/seed.py`) | plan 0.2 |
| `run_name` | str | `${train.name}_${data.name}_p${data.paired_frac}_s${seed}` | Run id; keys `results/<run_name>/`. The launcher overrides it with a unique experiment-scoped name | plan 4 |
| `paths.data_root` | path | `./data` | Root of `raw/`, `processed/`, `features/`, `splits/` | plan 2.3 |
| `paths.out_root` | path | `./results` | Metrics / resolved configs | plan 0.3 |
| `paths.ckpt_root` | path | `./checkpoints` | Model + action-AE checkpoints | |
| `paths.log_root` | path | `./logs` | Text logs, Hydra run dirs | |
| `paths.run_dir` | path | `${paths.out_root}/${run_name}` | Where a run writes `metrics.json`, `config_resolved.yaml` | plan 0.3 |
| `dims.d_v` | int | `${enc.vision.out_dim}` (768) | Vision feature dim D_v | D-00.4 |
| `dims.d_l` | int | `${enc.language.out_dim}` (768) | Language feature dim D_l | D-00.4 |
| `dims.d_a` | int | `${enc.action.out_dim}` (256) | Action-encoder latent dim D_a | D-00.4 |
| `dims.d_z` | int | 512 | Shared aligned space D_z | "Overall Objective" |
| `chunk.H` | int | 10 | Action-chunk horizon H (a_{t:t+H}) | Step 1 decision |
| `chunk.action_dim` | int | 7 | Δpose(6) + gripper(1) | plan 2.3 |
| `chunk.state_dim` | int | `${data.state_dim}` | Proprioception dim D_s | plan 2.3 |
| `loss_weights.beta_align` | float | 1.0 | β, weight of paired contrastive L_align | "Overall Objective" |
| `loss_weights.lambda_pot` | float | 0.5 | λ_POT, weight of partial KLOT | "Stage 2a" |
| `loss_weights.lambda_fgw` | float | 0.1 | λ_FGW, weight of within-episode partial FGW | "Stage 2b" |
| `loss_weights.lambda_cycle` | float | 0.0 | λ_cycle (Stage 4, optional) | "Cycle" |
| `loss_weights.lambda_mn.VL` | float | 1.0 | Per-pair weight for V–L terms | "Overall Objective" |
| `loss_weights.lambda_mn.VA` | float | 1.0 | Per-pair weight for V–A terms | |
| `loss_weights.lambda_mn.LA` | float | 1.0 | Per-pair weight for L–A terms | |
| `hardware.device` | str | cuda | `cuda` or `cpu` | plan 0.3b |
| `hardware.gpu_ids` | list/null | null | Visible GPUs (launcher sets `CUDA_VISIBLE_DEVICES` per job) | plan 0.3b |
| `hardware.precision` | str | bf16 | AMP dtype: `bf16` or `fp32` | D-00.5 |
| `hardware.tf32` | bool | true | Enable TF32 matmuls | plan 0.3b |
| `hardware.compile` | bool | false | `torch.compile`; enable only after a measured speed-up | plan 0.3b |
| `hardware.num_workers` | int | 8 | DataLoader workers (from `docs/HARDWARE.md`) | plan 0.3b |
| `hardware.distributed` | bool | false | DDP switch; Phase 1 = one run per GPU, no DDP | D-00.6 |
| `logging.backend` | str | tensorboard | `tensorboard`, `wandb` or `none`; `metrics.jsonl` always written | D-00.3 |
| `logging.wandb_project` | str | sot-vla | W&B project | |
| `logging.wandb_entity` | str/null | null | W&B entity (user to confirm) | |
| `logging.log_every` | int | 50 | Scalar logging period (steps) | |

## `data/` (`calvin_debug`, `calvin_D`, `libero_10`, `libero_goal`, `bridge_pool`, `synthetic`)

| Key | Type | Meaning |
|---|---|---|
| `data.name` | str | Dataset id used in paths and run names |
| `data.dataset` | str | Reader family: `calvin`, `libero`, `bridge`, `synthetic` |
| `data.variant` | str | Sub-dataset (`debug`, `task_D_D`, `libero_10`, ...) |
| `data.raw_dir` | path/null | Raw download location (read-only) |
| `data.processed_dir` | path/null | Unified episodes (`episodes/*.npz` + `index.parquet`) |
| `data.features_dir` | path/null | Frozen-encoder caches (`<encoder>/*.zarr`) |
| `data.splits_dir` | path | Split json files (`paired_pXX`, `pool_*`, `inject_rho*`) |
| `data.cameras` | list[str] | Camera keys used for V (Step 1 decision) |
| `data.image_size` | int | Resize target at feature-extraction time |
| `data.flip_images` | bool | LIBERO only: frames stored upside-down → flip |
| `data.action_key` | str | Raw action key (`rel_actions` for CALVIN) |
| `data.state_dim` | int | Proprioception dim (CALVIN 15, LIBERO 9) |
| `data.control_hz` | int | Control frequency (for docs / temporal features) |
| `data.paired_frac` | float | Paired budget p of this run (fraction of annotated windows) |
| `data.paired_fracs` | list[float] | Budgets materialised by `make_splits.py` |
| `data.chain.enabled` | bool | K7: chain consecutive CALVIN windows into multi-step episodes |
| `data.chain.max_windows` | int | K7: max windows per chained episode |
| `data.chain.max_gap_frames` | int | K7: max frame gap between chained windows |
| `data.chain.connector` | str | K7: text joining sub-instructions ("..., then ...") |
| `data.instruction_split` | list[str] | K7: LIBERO separators used to split multi-step instructions |
| `data.unpaired_pool_suites` | list[str] | LIBERO suites used for unpaired pools / injection |
| `data.injection.rho` | float | ρ, fraction of a pool replaced by off-task samples ("Choosing τ") |
| `data.injection.source` | str | Off-task source: `other_tasks`, `libero_90`, `random_clips`, `bridge` |
| `data.max_episodes` | int | Bridge only: subset size |
| `data.n_episodes` | int | Synthetic: number of episodes |
| `data.n_stages` | int | Synthetic: planted latent stages per episode |
| `data.frames_per_stage` | list[int] | Synthetic: [min, max] frames per stage |
| `data.time_warp` | float | Synthetic: time-warp strength |
| `data.pause_prob` | float | Synthetic: probability of inserting a pause |
| `data.off_task_frac` | float | Synthetic: fraction of off-task clips |

## `encoders/` → `enc.vision`, `enc.language`, `enc.action`

Documented once as `enc.*.<key>`; not every key exists for every encoder.

| Key | Type | Meaning |
|---|---|---|
| `enc.*.modality` | str | `vision`, `language` or `action` (test: must match its slot) |
| `enc.*.name` | str | Encoder id used in `features/<dataset>/<name>/` |
| `enc.*.hf_id` | str | HuggingFace model id |
| `enc.*.pooling` | str | `cls`, `mean_patch`, `cls_mean_patch`, `pooler`, `mean` |
| `enc.*.out_dim` | int | Output feature dim (feeds `dims.d_*`) |
| `enc.*.input_size` | int | Image input resolution |
| `enc.*.mean` | list[float] | Image normalisation mean |
| `enc.*.std` | list[float] | Image normalisation std |
| `enc.*.dtype` | str | Inference dtype (`fp16`) |
| `enc.*.batch_size` | int | Extraction batch size |
| `enc.*.normalize` | bool | L2-normalise sentence embeddings |
| `enc.*.max_length` | int | Tokenizer max length |
| `enc.*.kind` | str | Action encoder: `chunk_ae`, `dct`, `fast` |
| `enc.*.H` | int | Chunk horizon (= `chunk.H`) |
| `enc.*.action_dim` | int | = `chunk.action_dim` |
| `enc.*.state_dim` | int | = `chunk.state_dim` |
| `enc.*.condition_on_state` | bool | Chunk-AE conditions encoder/decoder on state |
| `enc.*.hidden` | int | Chunk-AE hidden width |
| `enc.*.n_layers` | int | Chunk-AE depth |
| `enc.*.ckpt` | path | Frozen chunk-AE checkpoint |
| `enc.*.n_coeffs` | int | DCT coefficients kept per action dim |
| `enc.*.train.steps` | int | Chunk-AE training steps |
| `enc.*.train.batch_size` | int | Chunk-AE batch size |
| `enc.*.train.lr` | float | Chunk-AE learning rate |
| `enc.*.train.weight_decay` | float | Chunk-AE weight decay |
| `enc.*.train.gripper_bce_weight` | float | Weight of the gripper-sign BCE term |

## `ot/` (`partial` default; `sinkhorn` = balanced τ=1; `fgw`, `cycle` = partial for Stages 3/4)

| Key | Type | Default | Meaning | K-fix / slide |
|---|---|---|---|---|
| `ot.name` | str | partial | Variant id | |
| `ot.cost` | str | one_minus_cos | `one_minus_cos` or `neg_affinity` (C = −K); solver always minimises a cost | K2 |
| `ot.eps_student` | float | 0.05 | Entropic ε of the student plan | "Stage 2a" |
| `ot.eps_teacher` | float | 0.03 | Entropic ε of the teacher plan | "Stage 2a" |
| `ot.tau` | float | 0.8 | Transported real mass τ (1.0 = balanced) | K1, "Choosing τ" |
| `ot.tau_mode` | str | fixed | `fixed`, or `prior` (penalise \|sink − (1−τ0)\|) | "Choosing τ" |
| `ot.tau_prior_weight` | float | 1.0 | Weight of the τ-prior penalty | |
| `ot.sink_dummy_cost` | float | 1e4 | Dummy–dummy cost A ≫ max(C); masked in log domain. **Not −∞** | K1 |
| `ot.n_iters` | int | 100 | Max Sinkhorn iterations | |
| `ot.tol` | float | 1e-6 | Marginal-error stopping tolerance | |
| `ot.eps_scaling` | bool | false | ε-scaling warm start | |
| `ot.eps_scaling_steps` | int | 5 | Number of ε-scaling stages | |
| `ot.allow_fp64_gpu` | bool | false | Guard: float64 reaching a GPU OT call raises unless true | plan 0.3b |
| `ot.klot.batch_size` | int | 4096 | KLOT batch per side (A40) | plan 0.3b |
| `ot.klot.max_batch_size` | int | 8192 | Largest KLOT batch to try on A40 | plan 0.3b |
| `ot.klot.kl_over` | str | augmented | KL over the sink-augmented plan, or `real_block` (ablation) | D-04.x |
| `ot.fgw.alpha` | float | 0.5 | Weight of the structural GW term | "Partial FGW" |
| `ot.fgw.gamma` | float | 0.5 | Weight of temporal distance in intra-modal D | K6 |
| `ot.fgw.outer_iters` | int | 10 | Mirror-descent / Frank–Wolfe outer iterations | K4 |
| `ot.fgw.backend` | str | user | `user` (wraps `ot/fgw/partial_ot/`) or `reference` (tests) | K4 |
| `ot.fgw.user_code_path` | path | ot/fgw/partial_ot | Location of the user's REMAP-derived solver (read-only) | K4 |
| `ot.fgw.pairs` | list[str] | [VA, LA] | Modality pairs with FGW; `VL` is an ablation | Step 9 |
| `ot.fgw.max_episode_len` | int | 128 | Cap on frames/chunks per episode in FGW | Step 9 |
| `ot.fgw.low_rank` | bool | false | Low-rank FGW hook (Phase 2 stub) | |
| `ot.cycle.r_min` | float | 0.1 | Skip rows whose relative real mass r_i < r_min | K5 |
| `ot.cycle.clamp_eps` | float | 1e-8 | `clamp_min` for real-mass row normalisation | K5 |

## `model/` (`policy_latent` default, `policy_direct`; both include `heads`)

| Key | Type | Meaning |
|---|---|---|
| `model.name` | str | Model variant id |
| `model.heads.hidden` | int | Head MLP hidden width (f_V, f_L, f_A) |
| `model.heads.n_layers` | int | Head MLP depth |
| `model.heads.layernorm` | bool | LayerNorm in heads |
| `model.heads.dropout` | float | Head dropout |
| `model.heads.l2_normalize` | bool | L2-normalise head outputs |
| `model.heads.init_from_teacher` | bool | Warm-start heads from GCCA projections ("Overall Objective", alg. line 2) |
| `model.policy.type` | str | `latent` (a), `direct` (b), `retrieval` (c) — K3 |
| `model.policy.history` | int | h, number of past frames |
| `model.policy.d_model` | int | Transformer width |
| `model.policy.n_layers` | int | Transformer depth |
| `model.policy.n_heads` | int | Attention heads |
| `model.policy.dropout` | float | Transformer dropout |
| `model.policy.use_state_token` | bool | Add proprioception token |
| `model.policy.execution` | str | `open_loop` or `temporal_ensemble` chunk execution |

## `train/` (`stage1_paired` → `stage2_pklot` → `stage3_fgw` → `stage4_cycle`, each extends the previous)

| Key | Type | Meaning |
|---|---|---|
| `train.name` | str | Stage id used in `run_name` |
| `train.stage` | int | 1–4 |
| `train.steps` | int | Optimiser steps |
| `train.lr` | float | Peak learning rate |
| `train.weight_decay` | float | AdamW weight decay |
| `train.warmup_steps` | int | Linear warm-up steps |
| `train.lr_schedule` | str | `cosine` |
| `train.grad_clip` | float | Grad-norm clip |
| `train.ema.enabled` | bool | EMA of weights |
| `train.ema.decay` | float | EMA decay |
| `train.batch.paired` | int | B_p, paired triples per step |
| `train.batch.unpaired` | int | B_u per side for KLOT (= `ot.klot.batch_size` from Stage 2) |
| `train.batch.episodes` | int | B_e, episodes per step for FGW |
| `train.losses.bc` | bool | Enable L_BC |
| `train.losses.align` | bool | Enable paired L_align |
| `train.losses.pot` | bool | Enable partial KLOT (Stage 2) |
| `train.losses.fgw` | bool | Enable partial FGW (Stage 3) |
| `train.losses.cycle` | bool | Enable cycle loss (Stage 4) |
| `train.align.kind` | str | `infonce` or `siglip` |
| `train.align.init_temperature` | float | Initial contrastive temperature |
| `train.align.learn_temperature` | bool | Learnable temperature |
| `train.bc.latent_weight` | float | K3: weight of ‖ẑ^A − z^A‖² |
| `train.bc.action_recon_weight` | float | K3: weight of ‖dec(ẑ^A) − a_{t:t+H}‖₁ |
| `train.ckpt_every` | int | Checkpoint period (steps) |
| `train.eval_every` | int | Offline-validation period (steps) |
| `train.val_frac` | float | Fraction of paired episodes held out for validation |
| `train.resume` | bool | Resume from the latest checkpoint in the run dir |

## `eval/` (`calvin`, `libero`, `alignment`)

| Key | Type | Meaning |
|---|---|---|
| `eval.name` | str | Eval family |
| `eval.suite` | str | CALVIN split / LIBERO suite |
| `eval.n_chains` | int | CALVIN 5-instruction chains (1000 standard; PoC 250) |
| `eval.chain_len` | int | Instructions per chain |
| `eval.ep_len` | int | CALVIN max steps per subtask |
| `eval.n_trials` | int | LIBERO trials per task (50 standard; PoC 20) |
| `eval.max_steps` | int | LIBERO max steps per trial |
| `eval.num_workers` | int/null | Parallel env workers (null → cpu_cores // 4) |
| `eval.seeds` | list[int] | Eval seeds |
| `eval.save_failure_videos` | int | Videos saved for the first k failures |
| `eval.render_backend` | str | `egl` |
| `eval.recall_ks` | list[int] | Retrieval R@k |
| `eval.mutual_knn_ks` | list[int] | Mutual-kNN k values |
| `eval.n_bootstrap` | int | Bootstrap resamples for CIs |
| `eval.max_items` | int | Max items per retrieval evaluation |

## `experiment/` launcher specs (not composed into the run config)

```yaml
name: <experiment>
description: <text>
sweeps:
  - name: <sweep>
    entrypoint: scripts/train.py        # optional
    overrides: {key: value}             # fixed Hydra overrides for every job of the sweep
    grid: {key: [v1, v2]}               # cartesian product -> one job each
```

Each job gets `run_name=<experiment>__<sweep>__<grid tag>`; see `sot_vla/utils/config.py`.
