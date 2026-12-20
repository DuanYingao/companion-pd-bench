"""1 Hz sampler: nvidia-smi (all GPUs) + vLLM Prometheus /metrics of each backend.

Replaces the Prometheus+Grafana stack of the original plan (not practical in a Kaggle notebook).
Silently degrades to "no data" when nvidia-smi or /metrics are unavailable.
"""
from __future__ import annotations

import asyncio
import re
import time

import aiohttp

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|nan|NaN|inf)$")
WANTED = {
    "vllm:gpu_cache_usage_perc": "kv_usage",
    "vllm:num_requests_waiting": "waiting",
    "vllm:num_requests_running": "running",
    "vllm:gpu_prefix_cache_hit_rate": "prefix_hit",
    "vllm:num_preemptions_total": "preempt",
}


def parse_prom(text: str) -> dict:
    out: dict = {}
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            continue
        key = WANTED.get(m.group(1))
        if key and key not in out:
            try:
                out[key] = float(m.group(3))
            except ValueError:
                pass
    return out


async def read_nvidia_smi() -> dict:
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    except Exception:  # noqa: BLE001
        return {}
    gpus = {}
    for line in stdout.decode().strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5:
            continue

        def f(x):
            try:
                return float(x)
            except ValueError:
                return 0.0
        gpus[int(p[0])] = {"util": f(p[1]), "mem_mb": f(p[2]), "power_w": f(p[3]), "temp_c": f(p[4])}
    return gpus


class Monitor:
    def __init__(self, backends: dict[str, str] | None = None, interval: float = 1.0) -> None:
        self.backends = backends or {}  # name -> base_url (e.g. {"prefill": "http://127.0.0.1:8100"})
        self.interval = interval
        self.samples: list[dict] = []
        self._task: asyncio.Task | None = None

    async def _loop(self) -> None:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as http:
            while True:
                s: dict = {"t": time.time(), "gpus": await read_nvidia_smi(), "vllm": {}}
                for name, url in self.backends.items():
                    try:
                        async with http.get(f"{url}/metrics") as r:
                            if r.status == 200:
                                s["vllm"][name] = parse_prom(await r.text())
                    except Exception:  # noqa: BLE001
                        pass
                self.samples.append(s)
                await asyncio.sleep(self.interval)

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> list[dict]:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        return self.samples
