"""Environment sanity check for a Kaggle 'GPU T4 x2' notebook. Run with the system python.

  python tools/check_env.py
"""
import json
import os
import shutil
import subprocess
import sys

VLLM_PY = os.environ.get("VLLM_PYTHON", "/tmp/vllm-venv/bin/python")


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


print("== GPUs ==")
print(sh(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,compute_cap", "--format=csv"]) if shutil.which("nvidia-smi") else "nvidia-smi not found")
n = len([l for l in sh(["nvidia-smi", "-L"]).splitlines() if l.startswith("GPU")]) if shutil.which("nvidia-smi") else 0
print(f"\nGPU count: {n}  ->", "OK" if n >= 2 else "NEED 2 GPUs: set Accelerator = 'GPU T4 x2' (PD needs both)")
print("\n== topology (P2P/NVLink/PCIe) ==")
print(sh(["nvidia-smi", "topo", "-m"]))
print("\n== client python deps ==")
for m in ("aiohttp", "numpy", "pandas", "matplotlib", "yaml", "transformers"):
    try:
        mod = __import__(m)
        print(f"{m:14s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:  # noqa: BLE001
        print(f"{m:14s} MISSING ({e})")
print("\n== vLLM venv ==")
if os.path.exists(VLLM_PY):
    code = ("import torch,vllm;print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,"
            "'nccl',torch.cuda.nccl.version());print('devices',torch.cuda.device_count());"
            "print('p2p 0<->1:',torch.cuda.can_device_access_peer(0,1) if torch.cuda.device_count()>1 else 'n/a')")
    print(sh([VLLM_PY, "-c", code]))
else:
    print(f"{VLLM_PY} not found -> run: bash server/setup_env.sh")
print("\n== disk / shm ==")
print(sh(["df", "-h", "/kaggle/working", "/tmp", "/dev/shm"]))
