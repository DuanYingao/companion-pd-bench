"""CPU-only fake vLLM server for dry runs (OpenAI /v1/completions streaming + /health + /metrics).

It simulates one GPU with a single engine loop: a waiting request is prefilled in a whole
iteration (all decoders stall, like non-chunked vLLM), otherwise one decode step is run for all
running sequences. `--role consumer` makes prefill ~free (KV arrives from the prefill node).
Numbers are fake; the point is to exercise the whole pipeline before spending Kaggle GPU quota.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import deque

from aiohttp import web


class Req:
    def __init__(self, n_prompt: int, max_tokens: int):
        self.n_prompt, self.max_tokens = n_prompt, max_tokens
        self.q: asyncio.Queue = asyncio.Queue()
        self.done = 0


async def engine(app):
    a = app["args"]
    waiting: deque[Req] = app["waiting"]
    running: list[Req] = app["running"]
    wake: asyncio.Event = app["wake"]
    while True:
        if waiting and len(running) < a.max_seqs:
            r = waiting.popleft()
            scale = 0.03 if a.role == "consumer" else 1.0
            await asyncio.sleep(a.prefill_ms_per_tok * r.n_prompt * scale / 1000)
            r.done = 1
            r.q.put_nowait(("tok", r.done))
            if r.done >= r.max_tokens:
                r.q.put_nowait(("end", None))
            else:
                running.append(r)
        elif running:
            await asyncio.sleep((a.decode_step_ms + a.decode_ms_per_seq * len(running)) / 1000)
            for r in list(running):
                r.done += 1
                r.q.put_nowait(("tok", r.done))
                if r.done >= r.max_tokens:
                    r.q.put_nowait(("end", None))
                    running.remove(r)
        else:
            wake.clear()
            await wake.wait()


async def completions(request: web.Request):
    app = request.app
    body = await request.json()
    prompt = body.get("prompt")
    n_prompt = len(prompt) if isinstance(prompt, list) else len(str(prompt).split())
    r = Req(n_prompt, int(body.get("max_tokens", 16)))
    app["waiting"].append(r)
    app["wake"].set()
    if not body.get("stream"):
        while True:
            kind, _ = await r.q.get()
            if kind == "end":
                break
        return web.json_response({"choices": [{"text": "x" * r.max_tokens, "finish_reason": "length"}],
                                  "usage": {"prompt_tokens": n_prompt, "completion_tokens": r.max_tokens}})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    while True:
        kind, v = await r.q.get()
        if kind == "tok":
            chunk = {"choices": [{"index": 0, "text": " tok", "finish_reason": None}]}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        else:
            break
    last = {"choices": [{"index": 0, "text": "", "finish_reason": "length"}]}
    await resp.write(f"data: {json.dumps(last)}\n\n".encode())
    usage = {"choices": [], "usage": {"prompt_tokens": n_prompt, "completion_tokens": r.done}}
    await resp.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
    return resp


async def health(_):
    return web.json_response({"ok": True})


async def metrics(request):
    app = request.app
    text = (f"vllm:num_requests_running {len(app['running'])}\nvllm:num_requests_waiting {len(app['waiting'])}\n"
            f"vllm:gpu_cache_usage_perc {min(1.0, len(app['running']) / 64):.3f}\n")
    return web.Response(text=text)


async def reset_prefix(_):
    return web.json_response({"ok": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--role", default="both", choices=["both", "producer", "consumer"])
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--prefill-ms-per-tok", type=float, default=0.15)
    ap.add_argument("--decode-step-ms", type=float, default=12.0)
    ap.add_argument("--decode-ms-per-seq", type=float, default=0.4)
    a = ap.parse_args()
    app = web.Application()
    app.update(args=a, waiting=deque(), running=[], wake=asyncio.Event())

    async def start(app):
        app["task"] = asyncio.create_task(engine(app))

    app.on_startup.append(start)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/reset_prefix_cache", reset_prefix)
    app.router.add_post("/v1/completions", completions)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
