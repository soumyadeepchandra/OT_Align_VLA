#!/usr/bin/env bash
# Step 0 real test: run check_env.py in all three conda envs on the A40 machine.
# Usage: bash scripts/run/step00_check_env.sh [gpu_id]       (default gpu 0)
# Outputs: logs/step00/check_env_{train,calvin,libero}.{log,json}, docs/HARDWARE.md
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
GPU="${1:-0}"
mkdir -p logs/step00 results/step00
eval "$(conda shell.bash hook)"
export CUDA_VISIBLE_DEVICES="$GPU" EGL_DEVICE_ID="$GPU" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
echo "== nvidia-smi" | tee logs/step00/nvidia_smi.log
nvidia-smi 2>&1 | tee -a logs/step00/nvidia_smi.log
nvidia-smi topo -m 2>&1 | tee -a logs/step00/nvidia_smi.log
status=0
for env in train calvin libero; do
  case $env in train) name=sotvla;; calvin) name=sotvla-calvin;; libero) name=sotvla-libero;; esac
  echo "== $env ($name)"
  if ! conda activate "$name"; then echo "conda env $name missing" | tee logs/step00/check_env_$env.log; status=1; continue; fi
  extra=""; [[ $env == train ]] && extra="--hardware-md docs/HARDWARE.md"
  python scripts/check_env.py --env $env --egl-device 0 --json-out logs/step00/check_env_$env.json $extra \
    2>&1 | tee logs/step00/check_env_$env.log
  [[ ${PIPESTATUS[0]} -eq 0 ]] || status=1
  conda deactivate
done
conda activate sotvla && python - <<'PY' 2>&1 | tee logs/step00/hydra_resolved.log
from omegaconf import OmegaConf
from sot_vla.utils.config import compose_config
print(OmegaConf.to_yaml(compose_config([]), resolve=True))
PY
echo "== step00 overall: $([[ $status -eq 0 ]] && echo OK || echo FAIL)"
exit $status
