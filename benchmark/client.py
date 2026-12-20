"""Streaming OpenAI-compatible client that records per-request latency metrics."""
from __future__ import annotations

import json
import time

import aiohttp

from .workloads import ReqSpec


async def send(http: aiohttp.ClientSession, base_url: str, model: str, spec: ReqSpec, t_run0: float,
               *, ignore_eos: bool = True, temperature: float = 0.7, top_p: float = 0.9,
               timeout_s: float = 300.0, save_text: bool = False) -> dict:
    payload = {
        "model": model, "prompt": spec.prompt_ids, "max_tokens": spec.max_tokens,
        "temperature": temperature, "top_p": top_p, "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    rec: dict = {"group": spec.group, **spec.meta, "prompt_tokens_sent": len(spec.prompt_ids),
                 "max_tokens": spec.max_tokens, "success": False, "error": None,
                 "ttft_ms": None, "tpot_ms": None, "e2e_ms": None, "output_tokens": 0,
                 "prompt_tokens": None, "cached_tokens": None, "gaps_ms": [], "pd_prefill_ms": None, "backend": None}
    t0 = time.perf_counter()
    rec["start_s"] = t0 - t_run0
    t_first = None
    t_prev = None
    gaps: list[float] = []
    n_chunks = 0
    text_parts: list[str] = []
    usage = None
    try:
        async with http.post(f"{base_url}/v1/completions", json=payload,
                             timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            rec["http_status"] = resp.status
            h = resp.headers
            if "X-PD-Prefill-Ms" in h:
                rec["pd_prefill_ms"] = float(h["X-PD-Prefill-Ms"])
            rec["backend"] = h.get("X-Backend")
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:300]}"
            else:
                async for raw in resp.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    body = line[5:].strip()
                    if body == b"[DONE]":
                        break
                    now = time.perf_counter()
                    try:
                        obj = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    txt = choices[0].get("text") or ""
                    if choices[0].get("finish_reason"):
                        rec["finish_reason"] = choices[0]["finish_reason"]
                    if txt or t_first is None:
                        n_chunks += 1
                        if t_first is None:
                            t_first = now
                        else:
                            gaps.append((now - t_prev) * 1000.0)
                        t_prev = now
                        if save_text:
                            text_parts.append(txt)
                t_end = time.perf_counter()
                rec["e2e_ms"] = (t_end - t0) * 1000.0
                if t_first is None:
                    rec["error"] = "no tokens received"
                else:
                    rec["ttft_ms"] = (t_first - t0) * 1000.0
                    n_out = (usage or {}).get("completion_tokens") or n_chunks
                    rec["output_tokens"] = n_out
                    if n_out >= 2:
                        rec["tpot_ms"] = (rec["e2e_ms"] - rec["ttft_ms"]) / (n_out - 1)
                    rec["success"] = True
                    rec["n_chunks"] = n_chunks
                    rec["gaps_ms"] = [round(g, 1) for g in gaps]
                if usage:
                    rec["prompt_tokens"] = usage.get("prompt_tokens")
                    det = usage.get("prompt_tokens_details") or {}
                    rec["cached_tokens"] = det.get("cached_tokens")
                if save_text:
                    rec["text"] = "".join(text_parts)
    except Exception as e:  # noqa: BLE001 - we want every failure recorded
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["e2e_ms"] = (time.perf_counter() - t0) * 1000.0
    rec["end_s"] = time.perf_counter() - t_run0
    return rec
