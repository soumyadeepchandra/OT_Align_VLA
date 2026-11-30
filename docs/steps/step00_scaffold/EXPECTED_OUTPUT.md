# Step 00 — Expected output of the real test (run on the A40 machine)

```bash
conda env create -f environment/env_train.yml && conda activate sotvla && pip install -e .
# sim envs: follow the header comments of environment/env_calvin.yml and env_libero.yml
bash scripts/run/step00_check_env.sh 0
```

## Files produced
- `logs/step00/nvidia_smi.log` (incl. `nvidia-smi topo -m`)
- `logs/step00/check_env_{train,calvin,libero}.{log,json}`
- `logs/step00/hydra_resolved.log` (resolved default config)
- `docs/HARDWARE.md` (GPU count/memory, NVLink, CPUs, RAM, free disk)

## Pass criteria
| Check | Expected |
|---|---|
| each `check_env_*.json` | `"status": "OK"` |
| `torch.cuda.is_available` | `count = N` (all A40s), each ~47.7 GB (reported as 48.3 GB decimal) |
| `gpuK matmul` | bf16=True; bf16 roughly 2× fp32; order of magnitude: fp32 (TF32 off) ~ 30–37 TFLOPs, bf16 ~ 60–150 TFLOPs |
| `EGL render (pybullet)` in `calvin` | OK, frame (64,64,4), non-blank |
| `EGL render (mujoco)` in `libero` | OK, frame (64,64,3), non-blank |
| `HF ...` (4 models) | `cached` or `hub ok` |
| `import calvin_env`, `import libero` | OK in their envs |
| `hydra_resolved.log` | full config printed with no `???` and no interpolation errors |

Please paste back: `logs/step00/*.log` (or the JSON files) and `docs/HARDWARE.md`.
