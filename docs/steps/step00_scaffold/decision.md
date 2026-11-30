# Step 00 — Decisions

## D-00.1: Hydra 1.3 + OmegaConf for configs
- **Context:** every Phase-2 experiment must launch from configs alone; needs per-experiment overrides and sweeps over budget/τ/ρ.
- **Options considered:** A) plain OmegaConf + argparse (simple, no sweeps, manual merging); B) Hydra 1.3 (config groups, CLI overrides, multirun, compose API for tests); C) gin / ml_collections.
- **Decision:** B.
- **Rationale:** plan §4; config groups map 1:1 to stages/datasets/encoders; the compose API lets tests verify every combination without running anything.
- **Consequences:** `hydra-core==1.3.2` pinned in all envs (sim envs too, so eval scripts can share configs). Hydra needs Python ≤ 3.12 for its antlr wheel.
- **Revisit if:** Hydra blocks Python upgrades or the launcher needs features Hydra lacks.

## D-00.2: three separate conda envs
- **Context:** CALVIN (pybullet) and LIBERO (robosuite 1.4/MuJoCo 2.3) pin old Python/numpy.
- **Options considered:** A) single env (forces py3.8 + old numpy on training); B) train env + one shared sim env (CALVIN and LIBERO pins conflict: gym/numpy); C) three envs.
- **Decision:** C: `sotvla` (py3.10), `sotvla-calvin` (py3.8), `sotvla-libero` (py3.8).
- **Rationale:** plan §5. Eval envs import only `sot_vla.{models,encoders,utils}`, which are kept py3.8-safe (`from __future__ import annotations`, no runtime `X | Y`); checked by an AST parse with `feature_version=(3,8)`.
- **Consequences:** checkpoints are plain `state_dict` + resolved config; the sim envs pin torch 2.1.2 to stay py3.8-compatible.
- **Revisit if:** the A40 driver cannot run cu121/cu124 wheels, or a LIBERO/CALVIN fork supports py3.10.

## D-00.3: logging backend
- **Context:** need machine-readable per-step logs that do not depend on network access or a W&B account.
- **Options considered:** A) W&B only (needs entity/network); B) TensorBoard only; C) always JSONL + optional TB/W&B.
- **Decision:** C, default `logging.backend=tensorboard`.
- **Rationale:** `metrics.jsonl` is what plots/tests read; TB works offline; W&B can be switched on once the user gives an entity. Backend failures degrade to JSONL-only with a warning (never crash a run).
- **Revisit if:** the user wants W&B by default.

## D-00.4: `dims.d_v/d_l/d_a` interpolate from the encoder configs
- **Context:** plan §4 has numeric dims in the root config, but switching `enc.vision=vision_siglip` or `enc.action=action_dct` (out_dim 35) would then silently mismatch.
- **Options considered:** A) numbers in `dims` + runtime check; B) `dims.d_v: ${enc.vision.out_dim}`.
- **Decision:** B; `dims` stays the single place code reads sizes from, `d_z` stays numeric.
- **Consequences:** changing an encoder automatically changes head input dims; a test asserts consistency.
- **Revisit if:** we need to project encoder features to a different size before the heads.

## D-00.5: bf16 AMP + TF32 on A40
- **Context:** A40 supports bf16; fp16 needs loss scaling; FP64 is ~1/64 of FP32.
- **Decision:** `hardware.precision=bf16`, `hardware.tf32=true`; OT stays in fp32 log-domain (Step 4 guard `ot.allow_fp64_gpu=false`).
- **Revisit if:** bf16 causes instability in the contrastive temperature or OT costs (then force fp32 for those ops).

## D-00.6: no DDP in Phase 1, DDP-ready structure
- **Context:** training runs on cached features; one A40 per run is enough (plan 0.3b).
- **Decision:** `hardware.distributed=false`; the trainer (Step 6) will have no global state and a `setup_device()` that can init `torch.distributed` later.
- **Revisit if:** a PoC run takes > 12 h on one A40.

## D-00.7: experiment specs are launcher specs, not Hydra groups
- **Context:** experiments mix several base configs (e.g. Stage 1 vs Stage 2 vs balanced KLOT) with grids; Hydra multirun handles only one cartesian grid per call.
- **Options considered:** A) `+experiment=x` Hydra group + `--multirun`; B) a small YAML spec (`sweeps: [{name, overrides, grid}]`) expanded by `sot_vla.utils.config.expand_experiment` into explicit override lists.
- **Decision:** B. Each job gets a unique `run_name=<exp>__<sweep>__<grid tag>`, so `results/<run_name>/metrics.json` keys resume/skip in the launcher.
- **Consequences:** the Step-11 `launch_local.py` (and the H200 `SlurmBackend`) consume `Job` objects; tests compose every job of every spec.
- **Revisit if:** the H200 repo's SLURM conventions require Hydra's submitit launcher.

## D-00.8: download scripts written in Step 0
- **Context:** plan §6 says to start the 166 GB `task_D_D` + LIBERO downloads on Day 1, while download scripts are formally Step 1.
- **Decision:** ship `scripts/download/{calvin,libero}.sh` now (resumable `wget -c` / `huggingface-cli`, sha256 appended to `data/checksums.sha256`). No official checksums are published for CALVIN, so we record our own at download time.
- **Revisit if:** the CALVIN server or HF mirror URLs change (both are overridable by env vars `CALVIN_BASE_URL`, `LIBERO_HF_REPO`).

## D-00.9: `ot/` group layout
- **Context:** plan lists `ot/{sinkhorn,partial,fgw,cycle}.yaml`, but Stages 3/4 need KLOT and FGW settings together.
- **Decision:** `ot/partial.yaml` holds all OT keys (incl. `ot.fgw.*`, `ot.cycle.*`); `sinkhorn` = partial with τ=1 (balanced baseline); `fgw` and `cycle` inherit partial and exist as sweep handles. Which losses are *active* is decided by `train.losses.*`, not by the OT config.
- **Revisit if:** FGW needs a different ε/τ from KLOT (then add `ot.fgw.eps`, `ot.fgw.tau`).
