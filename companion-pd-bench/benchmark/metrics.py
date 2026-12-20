"""Aggregation of per-request records into summary rows."""
from __future__ import annotations

import numpy as np


def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def aggregate(records: list[dict], wall_s: float, stall_ms: float = 100.0) -> dict:
    """records: one group (e.g. all 'fg'). wall_s: wall-clock window of the run."""
    n = len(records)
    ok = [r for r in records if r["success"]]
    out: dict = {"n_requests": n, "n_success": len(ok), "success_rate": (len(ok) / n) if n else None,
                 "failure_rate": (1 - len(ok) / n) if n else None}
    if not ok:
        return out
    ttft = [r["ttft_ms"] for r in ok]
    tpot = [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None]
    e2e = [r["e2e_ms"] for r in ok]
    gaps = [g for r in ok for g in r["gaps_ms"]]
    out_tok = sum(r["output_tokens"] for r in ok)
    in_tok = sum((r["prompt_tokens"] or r["prompt_tokens_sent"]) for r in ok)
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        for q in (50, 95, 99):
            out[f"{name}_p{q}"] = pct(xs, q)
    out["ttft_mean"] = float(np.mean(ttft))
    out["tpot_mean"] = float(np.mean(tpot)) if tpot else None
    out["gap_p99"] = pct(gaps, 99)
    out["gap_max"] = max(gaps) if gaps else None
    out["stall_ratio"] = float(np.mean([g > stall_ms for g in gaps])) if gaps else None  # share of gaps > stall_ms
    out["output_tps"] = out_tok / wall_s if wall_s > 0 else None
    out["input_tps"] = in_tok / wall_s if wall_s > 0 else None
    out["rps"] = len(ok) / wall_s if wall_s > 0 else None
    out["avg_prompt_tokens"] = in_tok / len(ok)
    out["avg_output_tokens"] = out_tok / len(ok)
    pf = [r["pd_prefill_ms"] for r in ok if r.get("pd_prefill_ms") is not None]
    if pf:
        out["pd_prefill_p50"] = pct(pf, 50)
        out["pd_prefill_p95"] = pct(pf, 95)
        # TTFT minus the prefill hop = KV hand-off + first decode step as seen by the client
        out["pd_after_prefill_p50"] = pct([r["ttft_ms"] - r["pd_prefill_ms"] for r in ok
                                          if r.get("pd_prefill_ms") is not None], 50)
    cached = [r["cached_tokens"] for r in ok if r.get("cached_tokens") is not None]
    if cached:
        prompt = [(r["prompt_tokens"] or r["prompt_tokens_sent"]) for r in ok if r.get("cached_tokens") is not None]
        out["client_cache_hit_rate"] = sum(cached) / max(1, sum(prompt))
    return out


def gpu_summary(samples: list[dict]) -> dict:
    """samples: [{'t':..., 'gpus': {idx: {util, mem_mb, power_w, temp_c}}, 'vllm': {name: {metric: value}}}]"""
    out: dict = {}
    by_gpu: dict[int, list[dict]] = {}
    for s in samples:
        for idx, g in (s.get("gpus") or {}).items():
            by_gpu.setdefault(int(idx), []).append(g)
    for idx, gs in by_gpu.items():
        out[f"gpu{idx}_util_mean"] = float(np.mean([g["util"] for g in gs]))
        out[f"gpu{idx}_util_max"] = float(max(g["util"] for g in gs))
        out[f"gpu{idx}_mem_peak_mb"] = float(max(g["mem_mb"] for g in gs))
        out[f"gpu{idx}_power_mean_w"] = float(np.mean([g["power_w"] for g in gs]))
    names = {n for s in samples for n in (s.get("vllm") or {})}
    for n in names:
        rows = [s["vllm"][n] for s in samples if n in (s.get("vllm") or {})]

        def col(k):
            return [r[k] for r in rows if k in r]

        if col("kv_usage"):
            out[f"{n}_kv_usage_max"] = max(col("kv_usage"))
        if col("waiting"):
            out[f"{n}_waiting_max"] = max(col("waiting"))
        if col("running"):
            out[f"{n}_running_max"] = max(col("running"))
        if col("prefix_hit"):
            out[f"{n}_prefix_hit_rate"] = col("prefix_hit")[-1]
        if col("preempt"):
            out[f"{n}_preemptions"] = col("preempt")[-1] - col("preempt")[0]
    return out
