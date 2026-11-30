#!/usr/bin/env python
"""Environment + hardware check (Step 0 real test). Runs in all three conda envs.

Prints package versions, CUDA/GPU details, CPU/RAM/disk, NVLink topology, an
EGL test render (MuJoCo for LIBERO, pybullet for CALVIN) and HF model
availability, then exits non-zero if any *required* check failed.

Usage:
    python scripts/check_env.py --env train  [--json-out logs/step00/check_env_train.json]
    python scripts/check_env.py --env calvin --egl-device 0
    python scripts/check_env.py --env libero --egl-device 0
    python scripts/check_env.py --env train --hardware-md docs/HARDWARE.md   # write hardware table

Py3.8-compatible on purpose (runs in sotvla-calvin / sotvla-libero).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

# Packages per env: (import name, required?)
PACKAGES = {
    "train": [
        ("torch", True),
        ("torchvision", True),
        ("transformers", True),
        ("timm", True),
        ("sentence_transformers", True),
        ("hydra", True),
        ("omegaconf", True),
        ("numpy", True),
        ("scipy", True),
        ("pandas", True),
        ("pyarrow", True),
        ("zarr", True),
        ("h5py", True),
        ("einops", True),
        ("ot", True),
        ("tensorboard", False),
        ("wandb", False),
        ("pytest", True),
        ("sot_vla", True),
    ],
    "calvin": [
        ("torch", True),
        ("transformers", True),
        ("sentence_transformers", True),
        ("numpy", True),
        ("omegaconf", True),
        ("pybullet", True),
        ("calvin_env", True),
        ("cv2", False),
        ("sot_vla", True),
    ],
    "libero": [
        ("torch", True),
        ("transformers", True),
        ("sentence_transformers", True),
        ("numpy", True),
        ("omegaconf", True),
        ("mujoco", True),
        ("robosuite", True),
        ("libero", True),
        ("h5py", True),
        ("sot_vla", True),
    ],
}
HF_MODELS = [
    "facebook/dinov2-base",
    "sentence-transformers/all-mpnet-base-v2",
    "google/siglip-base-patch16-224",
    "google-t5/t5-base",
]


class Report:
    """Accumulates check results: name -> {ok, required, detail}."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self.info: Dict[str, Any] = {}

    def add(self, name: str, ok: bool, detail: str = "", required: bool = True) -> None:
        self.rows.append({"name": name, "ok": bool(ok), "required": required, "detail": detail})
        tag = "OK  " if ok else ("FAIL" if required else "WARN")
        print("[%s] %-38s %s" % (tag, name, detail))

    def run(self, name: str, fn: Callable[[], str], required: bool = True) -> None:
        """Run ``fn`` (returns a detail string); any exception marks the check failed."""
        try:
            self.add(name, True, fn(), required)
        except Exception as e:  # noqa: BLE001
            self.add(
                name, False, "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:160]), required
            )
            if os.environ.get("SOTVLA_DEBUG"):
                traceback.print_exc()

    @property
    def ok(self) -> bool:
        return all(r["ok"] for r in self.rows if r["required"])


# ----------------------------------------------------------------------------- checks
def check_packages(rep: Report, env: str) -> None:
    """Import each package of ``env`` and report ``__version__``."""
    for mod, required in PACKAGES[env]:

        def _imp(mod: str = mod) -> str:
            m = importlib.import_module(mod)
            return str(getattr(m, "__version__", "installed"))

        rep.run("import %s" % mod, _imp, required)


def check_torch(rep: Report, require_gpu: bool) -> None:
    """CUDA availability, device list, memory, bf16/TF32 support, small matmul on each GPU."""
    import torch

    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    rep.info["torch"] = torch.__version__
    rep.info["cuda_runtime"] = torch.version.cuda
    rep.info["gpus"] = []
    rep.add(
        "torch.cuda.is_available",
        n > 0,
        "count=%d cuda=%s" % (n, torch.version.cuda),
        required=require_gpu,
    )
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        rep.info["gpus"].append(
            {
                "index": i,
                "name": p.name,
                "mem_gb": round(p.total_memory / 1e9, 1),
                "cc": "%d.%d" % (p.major, p.minor),
            }
        )

        def _mm(i: int = i, p: Any = p) -> str:
            # --- fp32 vs bf16 matmul timing: (4096, 4096) x (4096, 4096) on GPU i
            dev = torch.device("cuda", i)
            a = torch.randn(4096, 4096, device=dev)
            out = []
            for dt in (torch.float32, torch.bfloat16):
                x = a.to(dt)
                torch.cuda.synchronize(dev)
                t0 = time.time()
                for _ in range(10):
                    x @ x
                torch.cuda.synchronize(dev)
                tflops = 10 * 2 * 4096**3 / (time.time() - t0) / 1e12
                out.append("%s=%.1fTFLOPs" % (str(dt).split(".")[-1], tflops))
            return "%s %.1fGB bf16=%s %s" % (
                p.name,
                p.total_memory / 1e9,
                torch.cuda.is_bf16_supported(),
                " ".join(out),
            )

        rep.run("gpu%d matmul" % i, _mm, required=True)


def check_hardware(rep: Report, data_root: str) -> None:
    """CPU cores, RAM, free disk at ``data_root``, NVLink topology (nvidia-smi topo -m)."""
    rep.info["cpu_cores"] = os.cpu_count()
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
        rep.info["ram_gb"] = round(kb / 1e6, 1)
    except OSError:
        rep.info["ram_gb"] = None
    path = data_root if os.path.exists(data_root) else "."
    du = shutil.disk_usage(path)
    rep.info["disk_free_gb"] = round(du.free / 1e9, 1)
    rep.info["disk_path"] = os.path.abspath(path)
    rep.add(
        "hardware",
        True,
        "cpus=%s ram=%sGB free_disk(%s)=%sGB"
        % (
            rep.info["cpu_cores"],
            rep.info["ram_gb"],
            rep.info["disk_path"],
            rep.info["disk_free_gb"],
        ),
    )
    if shutil.which("nvidia-smi"):
        try:
            topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, timeout=30)
            rep.info["nvidia_topo"] = topo
            rep.info["nvlink"] = any(
                tok.startswith("NV") and tok[2:].isdigit() for tok in topo.split()
            )
            rep.add("nvidia-smi topo", True, "nvlink=%s" % rep.info["nvlink"], required=False)
        except Exception as e:  # noqa: BLE001
            rep.add("nvidia-smi topo", False, str(e), required=False)
        try:
            smi = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=30,
            )
            rep.info["nvidia_smi"] = smi.strip()
        except Exception:  # noqa: BLE001
            pass
    else:
        rep.add("nvidia-smi", False, "not on PATH", required=False)


def check_egl_mujoco(rep: Report, device: int, required: bool) -> None:
    """Render a 64x64 frame of a trivial MuJoCo scene via EGL (LIBERO's backend)."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(device))
    os.environ.setdefault("EGL_DEVICE_ID", str(device))

    def _render() -> str:
        import mujoco
        import numpy as np

        xml = (
            "<mujoco><worldbody><light pos='0 0 3'/><geom type='plane' size='1 1 .1'/>"
            "<body pos='0 0 .2'><geom type='box' size='.1 .1 .1' rgba='1 0 0 1'/></body>"
            "</worldbody></mujoco>"
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 64, 64)
        r.update_scene(d)
        img = r.render()
        assert img.shape == (64, 64, 3) and int(np.asarray(img).std()) > 0, "blank frame"
        return "mujoco %s frame %s mean=%.1f" % (mujoco.__version__, img.shape, img.mean())

    rep.run("EGL render (mujoco)", _render, required)


def check_egl_pybullet(rep: Report, device: int, required: bool) -> None:
    """Render a 64x64 frame with pybullet's eglRenderer plugin (CALVIN's backend)."""
    os.environ.setdefault("EGL_DEVICE_ID", str(device))

    def _render() -> str:
        import numpy as np
        import pybullet as p
        import pybullet_data

        cid = p.connect(p.DIRECT)
        try:
            import pkgutil

            egl = pkgutil.get_loader("eglRenderer")
            plugin = (
                p.loadPlugin(egl.get_filename(), "_eglRendererPlugin", physicsClientId=cid)
                if egl
                else p.loadPlugin("eglRendererPlugin", physicsClientId=cid)
            )
            assert plugin >= 0, "eglRenderer plugin failed to load"
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
            p.loadURDF("plane.urdf", physicsClientId=cid)
            p.loadURDF("r2d2.urdf", [0, 0, 0.5], physicsClientId=cid)
            view = p.computeViewMatrix([1, 1, 1], [0, 0, 0.3], [0, 0, 1])
            proj = p.computeProjectionMatrixFOV(60, 1.0, 0.01, 10)
            _, _, rgb, _, _ = p.getCameraImage(
                64, 64, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL, physicsClientId=cid
            )
            rgb = np.asarray(rgb).reshape(64, 64, 4)
            assert rgb[..., :3].std() > 0, "blank frame"
            return "pybullet frame (64,64,4) mean=%.1f plugin=%d" % (rgb.mean(), plugin)
        finally:
            p.disconnect(cid)

    rep.run("EGL render (pybullet)", _render, required)


def check_hf(rep: Report, offline_ok: bool) -> None:
    """Check each default HF model is cached locally or resolvable on the Hub."""
    for mid in HF_MODELS:

        def _hf(mid: str = mid) -> str:
            from huggingface_hub import model_info, try_to_load_from_cache

            cached = try_to_load_from_cache(mid, "config.json")
            if isinstance(cached, str):
                return "cached"
            info = model_info(mid, timeout=20)
            return "hub ok (sha %s)" % info.sha[:8]

        rep.run("HF %s" % mid, _hf, required=not offline_ok)


# ----------------------------------------------------------------------------- report
def write_hardware_md(rep: Report, path: str) -> None:
    """Write the measured hardware section of docs/HARDWARE.md (plan 0.3b)."""
    gpus = rep.info.get("gpus", [])
    lines = [
        "# Hardware (auto-generated by scripts/check_env.py --hardware-md)",
        "",
        "Generated: %s on host `%s`" % (time.strftime("%Y-%m-%d %H:%M"), platform.node()),
        "",
        "| Item | Value |",
        "|---|---|",
        "| GPUs | %d x %s |" % (len(gpus), gpus[0]["name"] if gpus else "none"),
        "| GPU memory | %s GB each |" % (gpus[0]["mem_gb"] if gpus else "-"),
        "| NVLink | %s |" % rep.info.get("nvlink", "unknown"),
        "| CPU cores | %s |" % rep.info.get("cpu_cores"),
        "| RAM | %s GB |" % rep.info.get("ram_gb"),
        "| Free disk (%s) | %s GB |" % (rep.info.get("disk_path"), rep.info.get("disk_free_gb")),
        "| torch / CUDA | %s / %s |" % (rep.info.get("torch"), rep.info.get("cuda_runtime")),
        "| EGL render | %s |"
        % ", ".join(
            "%s=%s" % (r["name"], r["ok"]) for r in rep.rows if r["name"].startswith("EGL")
        ),
        "",
        "## Derived settings (fill in / confirm)",
        "- `hardware.num_workers` = %s (cores // 4 per job)"
        % ((rep.info.get("cpu_cores") or 4) // 4),
        "- `eval.num_workers` default = cpu_cores // 4",
        "- training/eval GPU split: e.g. N-1 GPUs train, 1 GPU evaluates (plan 0.3b)",
        "",
        "## nvidia-smi topo -m",
        "```",
        rep.info.get("nvidia_topo", "n/a").rstrip(),
        "```",
        "",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--env", choices=sorted(PACKAGES), default="train")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--egl-device", type=int, default=int(os.environ.get("EGL_DEVICE_ID", 0)))
    ap.add_argument("--skip-egl", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--hf-offline-ok", action="store_true", help="HF failures are warnings")
    ap.add_argument("--no-gpu-ok", action="store_true", help="missing GPU is a warning (CI/mock)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--hardware-md", default=None)
    args = ap.parse_args(argv)

    rep = Report()
    print(
        "== check_env: env=%s python=%s (%s)"
        % (args.env, platform.python_version(), sys.executable)
    )
    rep.info["env"] = args.env
    rep.info["python"] = platform.python_version()
    check_packages(rep, args.env)
    check_hardware(rep, args.data_root)
    try:
        check_torch(rep, require_gpu=not args.no_gpu_ok)
    except ImportError as e:
        rep.add("torch", False, str(e))
    if not args.skip_egl:
        if args.env in ("libero", "train"):
            check_egl_mujoco(rep, args.egl_device, required=args.env == "libero")
        if args.env in ("calvin", "train"):
            check_egl_pybullet(rep, args.egl_device, required=args.env == "calvin")
    if not args.skip_hf:
        check_hf(rep, offline_ok=args.hf_offline_ok)

    status = "OK" if rep.ok else "FAIL"
    print(
        "== check_env %s: %s (%d checks, %d required failures)"
        % (
            args.env,
            status,
            len(rep.rows),
            sum(1 for r in rep.rows if r["required"] and not r["ok"]),
        )
    )
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({"status": status, "checks": rep.rows, "info": rep.info}, f, indent=2)
    if args.hardware_md:
        write_hardware_md(rep, args.hardware_md)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
