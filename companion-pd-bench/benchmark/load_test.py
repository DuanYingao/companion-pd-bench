"""Closed-loop / open-loop async load tester (usable as a library and as a CLI).

CLI example:
  python benchmark/load_test.py --base-url http://127.0.0.1:8000 --model Qwen/Qwen2.5-1.5B-Instruct \
      --workload roleplay --workload-arg persona_tokens=512 --concurrency 8 --requests 200 \
      --max-tokens 128 --output results/raw/run_001.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from pathlib import Path

import aiohttp
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import workloads  # noqa: E402
from benchmark.client import send  # noqa: E402
from benchmark.metrics import aggregate, gpu_summary  # noqa: E402
from benchmark.monitor import Monitor  # noqa: E402
from benchmark.tokenizer import get_tokenizer  # noqa: E402


async def _run_session(http, base_url, model, session, t0, out: list, sid: int, opts: dict):
    for turn_idx, spec in enumerate(session):
        rec = await send(http, base_url, model, spec, t0, **opts)
        rec["session_id"] = sid
        rec["turn_idx"] = turn_idx
        out.append(rec)


async def run_closed(http, base_url, model, sessions, concurrency, t0, out, opts, sid0=0):
    q: asyncio.Queue = asyncio.Queue()
    for i, s in enumerate(sessions):
        q.put_nowait((sid0 + i, s))

    async def worker():
        while True:
            try:
                sid, s = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            await _run_session(http, base_url, model, s, t0, out, sid, opts)

    await asyncio.gather(*[worker() for _ in range(concurrency)])


async def run_open(http, base_url, model, sessions, rate, t0, out, opts, seed, stop: asyncio.Event | None = None,
                   sid0=100_000, cycle=False):
    """Poisson arrivals at `rate` sessions/s. If `stop` is given, keep cycling sessions until it is set."""
    rng = random.Random(seed)
    tasks: list[asyncio.Task] = []
    i = 0
    while True:
        if stop is None and i >= len(sessions):
            break
        if stop is not None and stop.is_set():
            break
        s = sessions[i % len(sessions)]
        tasks.append(asyncio.create_task(_run_session(http, base_url, model, s, t0, out, sid0 + i, opts)))
        i += 1
        await asyncio.sleep(rng.expovariate(rate))
    return tasks


async def run_load(cfg: dict) -> dict:
    """cfg keys: base_url, model, tokenizer, ctx_limit, seed, mode(closed|open), concurrency, rate, requests,
    max_tokens, workload, workload_args, background{workload,workload_args,rate,max_tokens}, warmup, opts, backends."""
    tok = get_tokenizer(cfg["tokenizer"])
    base_url, model = cfg["base_url"], cfg["model"]
    seed = cfg.get("seed", 0)
    opts = dict(cfg.get("opts") or {})
    fg_sessions = workloads.build(tok, cfg["workload"], cfg["requests"], cfg["max_tokens"], seed,
                                  ctx_limit=cfg.get("ctx_limit"), group="fg", **(cfg.get("workload_args") or {}))
    bg_cfg = cfg.get("background")
    bg_sessions = []
    if bg_cfg:
        bg_sessions = workloads.build(tok, bg_cfg["workload"], int(bg_cfg.get("pool", 256)), bg_cfg["max_tokens"],
                                      seed + 7919, ctx_limit=cfg.get("ctx_limit"), group="bg",
                                      **(bg_cfg.get("workload_args") or {}))
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as http:
        # ---- warmup (not recorded; different seed so it does not pre-populate the prefix cache of the real run)
        nw = int(cfg.get("warmup", 0))
        if nw:
            wsess = workloads.build(tok, cfg["workload"], nw, cfg["max_tokens"], seed + 104729,
                                    ctx_limit=cfg.get("ctx_limit"), **(cfg.get("workload_args") or {}))
            await run_closed(http, base_url, model, wsess, min(4, max(1, cfg.get("concurrency", 4))),
                             time.perf_counter(), [], opts)
        mon = Monitor(cfg.get("backends") or {}, interval=float(cfg.get("sample_interval", 1.0)))
        mon.start()
        records: list[dict] = []
        stop = asyncio.Event()
        bg_task = None
        t0 = time.perf_counter()
        if bg_cfg and bg_cfg.get("rate", 0) > 0 and bg_sessions:
            bg_task = asyncio.create_task(run_open(http, base_url, model, bg_sessions, bg_cfg["rate"], t0, records,
                                                   opts, seed + 1, stop=stop))
        if cfg.get("mode", "closed") == "closed":
            await run_closed(http, base_url, model, fg_sessions, cfg["concurrency"], t0, records, opts)
        else:
            tasks = await run_open(http, base_url, model, fg_sessions, cfg["rate"], t0, records, opts, seed + 2)
            await asyncio.gather(*tasks)
        t_fg_end = time.perf_counter()
        stop.set()
        if bg_task:
            bg_tasks = await bg_task
            _, pending = await asyncio.wait(bg_tasks, timeout=30) if bg_tasks else (set(), set())
            for p in pending:
                p.cancel()
        samples = await mon.stop()
    wall = t_fg_end - t0
    fg = [r for r in records if r["group"] == "fg"]
    summary = aggregate(fg, wall)
    summary["wall_s"] = wall
    for g in ("bg", "summarize"):
        rs = [r for r in records if r["group"] == g and r["end_s"] <= wall + 1e-9]  # only those finished in-window
        if rs:
            a = aggregate(rs, wall)
            summary.update({f"{g}_{k}": v for k, v in a.items() if k in
                            ("n_requests", "n_success", "success_rate", "ttft_p50", "ttft_p95", "e2e_p50",
                             "output_tps", "input_tps", "avg_prompt_tokens", "avg_output_tokens", "rps")})
    summary.update(gpu_summary(samples))
    return {"records": records, "summary": summary, "samples": samples}


def _parse_kv(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer name or 'mock' (default: --model)")
    ap.add_argument("--workload", default="roleplay", choices=sorted(workloads.WORKLOADS))
    ap.add_argument("--workload-arg", action="append", help="key=value, repeatable")
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--rate", type=float, default=2.0, help="sessions/s for open loop")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ctx-limit", type=int, default=None, help="max_model_len of the server")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bg-workload", default=None)
    ap.add_argument("--bg-arg", action="append")
    ap.add_argument("--bg-rate", type=float, default=0.0)
    ap.add_argument("--bg-max-tokens", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    cfg = dict(base_url=a.base_url, model=a.model, tokenizer=a.tokenizer or a.model, ctx_limit=a.ctx_limit,
               seed=a.seed, mode=a.mode, concurrency=a.concurrency, rate=a.rate, requests=a.requests,
               max_tokens=a.max_tokens, workload=a.workload, workload_args=_parse_kv(a.workload_arg), warmup=a.warmup)
    if a.bg_workload:
        cfg["background"] = {"workload": a.bg_workload, "workload_args": _parse_kv(a.bg_arg), "rate": a.bg_rate,
                             "max_tokens": a.bg_max_tokens}
    res = asyncio.run(run_load(cfg))
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, r in enumerate(res["records"]):
            f.write(json.dumps({"request_id": f"{i:05d}", **r}) + "\n")
    out.with_suffix(".summary.json").write_text(json.dumps(res["summary"], indent=2))
    s = res["summary"]
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()
                      if k in ("n_requests", "success_rate", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95",
                               "output_tps", "rps", "wall_s")}, indent=2))


if __name__ == "__main__":
    main()
