"""Start / stop serving topologies on the 2 GPUs of a Kaggle "GPU T4 x2" notebook.

Topologies (all are fronted by server/pd_proxy.py on :8000 so proxy overhead is identical):
  single : GPU0 vLLM                         (GPU1 idle)            -> baseline, 1 GPU
  dp2    : GPU0 vLLM + GPU1 vLLM, least-loaded routing             -> 2 colocated replicas
  pd     : GPU0 prefill (kv_producer) -> KV over NCCL -> GPU1 decode (kv_consumer)

Env:
  VLLM_PYTHON       python of the vLLM virtualenv (default /tmp/vllm-venv/bin/python)
  HF_HOME           model cache (default /tmp/hf_cache)
  PDBENCH_BACKEND=mock   use tools/mock_server.py instead of vLLM (CPU dry run)

CLI:
  python server/launch.py start --topology pd --model Qwen/Qwen2.5-1.5B-Instruct --set max_model_len=4096
  python server/launch.py stop
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VLLM_PY = os.environ.get("VLLM_PYTHON", "/tmp/vllm-venv/bin/python")
STATE = Path("/tmp/pdbench/state.json")
PROXY_PORT, P0, P1 = 8000, 8100, 8200

DEFAULT_SERVER_CFG = {
    "dtype": "half", "max_model_len": 4096, "gpu_memory_utilization": 0.88, "max_num_seqs": 64,
    "enable_prefix_caching": False, "enable_chunked_prefill": False, "enforce_eager": False,
    "quantization": None, "prompt_tokens_details": False,
    "pd_kv_port": 14579, "nccl_env": {},
}


def server_flags(cfg: dict) -> list[str]:
    f = ["--dtype", str(cfg["dtype"]), "--max-model-len", str(cfg["max_model_len"]),
         "--gpu-memory-utilization", str(cfg["gpu_memory_utilization"]), "--max-num-seqs", str(cfg["max_num_seqs"]),
         "--disable-log-requests", "--uvicorn-log-level", "warning"]
    f.append("--enable-prefix-caching" if cfg.get("enable_prefix_caching") else "--no-enable-prefix-caching")
    if cfg.get("enable_chunked_prefill"):
        f.append("--enable-chunked-prefill")
        if cfg.get("max_num_batched_tokens"):
            f += ["--max-num-batched-tokens", str(cfg["max_num_batched_tokens"])]
    if cfg.get("enforce_eager"):
        f.append("--enforce-eager")
    if cfg.get("quantization"):
        f += ["--quantization", str(cfg["quantization"])]
    if cfg.get("prompt_tokens_details"):
        f.append("--enable-prompt-tokens-details")
    return f


def backend_cmd(model: str, port: int, cfg: dict, role: str | None, rank: int | None) -> list[str]:
    if os.environ.get("PDBENCH_BACKEND") == "mock":
        r = {"producer": "producer", "consumer": "consumer"}.get(role or "", "both")
        return [sys.executable, str(ROOT / "tools" / "mock_server.py"), "--port", str(port), "--role", r]
    cmd = [VLLM_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port),
           "--host", "127.0.0.1"] + server_flags(cfg)
    if role:
        kv = {
            "kv_connector": "LMCacheMPConnector",
            "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "lmcache.mp.host": "127.0.0.1",
                "lmcache.mp.port": 18555,
            },
        }
        cmd += ["--kv-transfer-config", json.dumps(kv)]
    return cmd


def _env(gpu: int, cfg: dict, pd: bool, role: str | None = None) -> dict:
    e = dict(os.environ)
    e.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "VLLM_USE_V1": "0",
        "HF_HOME": os.environ.get("HF_HOME", "/tmp/hf_cache"),
        "VLLM_LOGGING_LEVEL": "INFO",
        "TOKENIZERS_PARALLELISM": "false",
    })
    if pd:
        e.setdefault("NCCL_DEBUG", "WARN")
        e.update({k: str(v) for k, v in (cfg.get("nccl_env") or {}).items()})
    return e


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _tail(path: Path, n: int = 200) -> str:
    try:
        return "".join(path.read_text(errors="replace").splitlines(True)[-n:])
    except Exception:  # noqa: BLE001
        return ""


def parse_load_gib(log: Path) -> float | None:
    """vLLM logs 'Loading model weights took X GiB' (V0) / 'Model loading took X GiB' (V1)."""
    m = re.search(r"(?:Loading model weights|Model loading) took ([\d.]+) Gi?B", log.read_text(errors="replace")) \
        if log.exists() else None
    return float(m.group(1)) if m else None


def start(topology: str, model: str, server_cfg: dict | None, log_dir: Path, ready_timeout: int = 1200) -> dict:
    stop()
    cfg = {**DEFAULT_SERVER_CFG, **(server_cfg or {})}
    log_dir.mkdir(parents=True, exist_ok=True)
    procs, backends = [], {}
    pd = topology == "pd"
    if pd:
        cfg["enable_prefix_caching"] = False      # not supported together with the PyNccl connector here
        cfg["enable_chunked_prefill"] = False
        specs = [("prefill", 0, P0, "producer", 0), ("decode", 1, P1, "consumer", 1)]
    elif topology == "dp2":
        specs = [("gpu0", 0, P0, None, None), ("gpu1", 1, P1, None, None)]
    elif topology == "single":
        specs = [("gpu0", 0, P0, None, None)]
    else:
        raise ValueError(f"unknown topology {topology}")

    lmcache_log = log_dir / f"{topology}_lmcache.log"
    lmcache_bin = str(Path(VLLM_PY).parent / "lmcache")
    lmcache_proc = subprocess.Popen(
        [lmcache_bin, "server", "--host", "127.0.0.1", "--port", "18555",
         "--l1-size-gb", "10", "--eviction-policy", "LRU"],
        stdout=open(lmcache_log, "w"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    procs.append({"name": "lmcache", "pid": lmcache_proc.pid, "log": str(lmcache_log), "gpu": None})
    _popen_keep.append(lmcache_proc)
    
    for name, gpu, port, role, rank in specs:
        log = log_dir / f"{topology}_{name}.log"
        f = open(log, "w")
        p = subprocess.Popen(backend_cmd(model, port, cfg, role, rank), env=_env(gpu, cfg, pd, role), stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True, cwd=str(ROOT))
        procs.append({"name": name, "pid": p.pid, "log": str(log), "gpu": gpu})
        backends[name] = f"http://127.0.0.1:{port}"
        _save({"procs": procs})
        _popen_keep.append(p)
    # proxy
    px = [sys.executable, str(ROOT / "server" / "pd_proxy.py"), "--port", str(PROXY_PORT)]
    px += (["--mode", "pd", "--prefill", backends["prefill"], "--decode", backends["decode"]] if pd
           else ["--mode", "rr", "--backends", *backends.values()])
    plog = log_dir / f"{topology}_proxy.log"
    pp = subprocess.Popen(px, stdout=open(plog, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    procs.append({"name": "proxy", "pid": pp.pid, "log": str(plog), "gpu": None})
    _popen_keep.append(pp)
    _save({"procs": procs})
    # wait for readiness
    t0 = time.time()
    urls = list(backends.values()) + [f"http://127.0.0.1:{PROXY_PORT}"]
    while time.time() - t0 < ready_timeout:
        for p, pr in zip(_popen_keep[-len(procs):], procs):
            if p.poll() is not None:
                msg = f"[launch] {pr['name']} exited with code {p.returncode}. Last log lines:\n{_tail(Path(pr['log']))}"
                stop()
                raise RuntimeError(msg)
        if all(_http_ok(u + "/health") for u in urls):
            break
        time.sleep(3)
    else:
        msg = "[launch] timeout waiting for servers:\n" + "\n".join(_tail(Path(p["log"]), 15) for p in procs)
        stop()
        raise RuntimeError(msg)
    load_gib = parse_load_gib(Path(procs[0]["log"]))
    print(f"[launch] {topology} ready in {time.time() - t0:.0f}s (model load {load_gib} GiB)", flush=True)
    return {"base_url": f"http://127.0.0.1:{PROXY_PORT}", "backends": backends, "topology": topology,
            "model_load_gib": load_gib, "server_cfg": cfg, "log_dir": str(log_dir)}


_popen_keep: list[subprocess.Popen] = []


def _save(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state))


def _gpu_mem_used() -> list[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [int(x) for x in out.split()]
    except Exception:  # noqa: BLE001
        return []


def stop() -> None:
    if STATE.exists():
        try:
            procs = json.loads(STATE.read_text()).get("procs", [])
        except Exception:  # noqa: BLE001
            procs = []
        for p in procs:
            try:
                os.killpg(p["pid"], signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        t0 = time.time()
        while time.time() - t0 < 25:
            alive = []
            for p in procs:
                try:
                    os.kill(p["pid"], 0)
                    alive.append(p)
                except ProcessLookupError:
                    pass
            if not alive:
                break
            time.sleep(1)
        for p in procs:
            try:
                os.killpg(p["pid"], signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        STATE.unlink(missing_ok=True)
    for p in _popen_keep:
        try:
            p.wait(timeout=1)
        except Exception:  # noqa: BLE001
            pass
    _popen_keep.clear()
    # wait until GPU memory is released (matters when immediately starting the next topology)
    t0 = time.time()
    while time.time() - t0 < 90:
        used = _gpu_mem_used()
        if not used or max(used) < 800:
            break
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--topology", choices=["single", "dp2", "pd"], required=True)
    s.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--set", action="append", default=[], help="server option key=value (yaml value)")
    s.add_argument("--log-dir", default=str(ROOT / "results" / "logs"))
    sub.add_parser("stop")
    a = ap.parse_args()
    if a.cmd == "stop":
        stop()
        print("stopped")
        return
    cfg = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.set)}
    info = start(a.topology, a.model, cfg, Path(a.log_dir))
    print(json.dumps({k: info[k] for k in ("base_url", "backends", "model_load_gib")}, indent=2))
    # processes were started detached (new session), so they survive this CLI exiting


if __name__ == "__main__":
    main()
