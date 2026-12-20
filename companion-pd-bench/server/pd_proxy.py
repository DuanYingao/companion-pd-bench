"""Tiny OpenAI-compatible router used for EVERY topology, so proxy overhead is equal everywhere.

  --mode rr : least-in-flight routing over --backends (1 backend = "single GPU", 2 = "2 replicas")
  --mode pd : prefill/decode disaggregation
              1) POST the request to the prefill instance with max_tokens=1 (computes + ships KV)
              2) POST the original request to the decode instance and stream its response
              Response headers carry X-PD-Prefill-Ms (time spent in step 1) and X-Backend.

Run with the *system* python (needs only aiohttp).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web


def make_app(args) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    state = {"inflight": {b: 0 for b in (args.backends or [])}, "n": 0, "pf_ms_sum": 0.0, "errors": 0}
    app["state"] = state

    async def on_start(app):
        app["http"] = ClientSession(connector=TCPConnector(limit=0),
                                    timeout=ClientTimeout(total=None, sock_connect=10))

    async def on_stop(app):
        await app["http"].close()

    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)

    async def stream_from(request, url, body: bytes, extra_headers: dict):
        http: ClientSession = request.app["http"]
        async with http.post(url, data=body, headers={"Content-Type": "application/json"}) as resp:
            ctype = resp.headers.get("Content-Type", "application/json")
            out = web.StreamResponse(status=resp.status, headers={"Content-Type": ctype, **extra_headers})
            await out.prepare(request)
            try:
                async for chunk in resp.content.iter_any():
                    await out.write(chunk)
                await out.write_eof()
            except (ConnectionResetError, asyncio.CancelledError):
                pass
            return out

    async def handle(request: web.Request):
        body = await request.read()
        path = request.path
        state["n"] += 1
        if args.mode == "rr":
            backend = min(state["inflight"], key=lambda b: state["inflight"][b])
            state["inflight"][backend] += 1
            try:
                return await stream_from(request, backend + path, body, {"X-Backend": backend.rsplit(":", 1)[-1]})
            except Exception as e:  # noqa: BLE001
                state["errors"] += 1
                return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=502)
            finally:
                state["inflight"][backend] -= 1
        # ---- pd mode
        try:
            data = json.loads(body)
            pf = dict(data, max_tokens=1, stream=False)
            pf.pop("stream_options", None)
            pf.pop("min_tokens", None)
            t0 = time.perf_counter()
            async with request.app["http"].post(args.prefill + path, json=pf) as r:
                pf_body = await r.read()
                if r.status != 200:
                    state["errors"] += 1
                    return web.Response(body=pf_body, status=502, content_type="application/json")
            pf_ms = (time.perf_counter() - t0) * 1000.0
            state["pf_ms_sum"] += pf_ms
            return await stream_from(request, args.decode + path, body,
                                     {"X-PD-Prefill-Ms": f"{pf_ms:.2f}", "X-Backend": "pd"})
        except Exception as e:  # noqa: BLE001
            state["errors"] += 1
            return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=502)

    async def health(_):
        return web.json_response({"ok": True})

    async def stats(_):
        n = max(1, state["n"])
        return web.json_response({**state, "avg_prefill_ms": state["pf_ms_sum"] / n})

    app.router.add_get("/health", health)
    app.router.add_get("/stats", stats)
    app.router.add_post("/v1/completions", handle)
    app.router.add_post("/v1/chat/completions", handle)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mode", choices=["rr", "pd"], required=True)
    ap.add_argument("--backends", nargs="*", help="rr mode: backend base urls")
    ap.add_argument("--prefill", help="pd mode: prefill base url")
    ap.add_argument("--decode", help="pd mode: decode base url")
    args = ap.parse_args()
    if args.mode == "rr" and not args.backends:
        ap.error("--backends required for rr mode")
    if args.mode == "pd" and not (args.prefill and args.decode):
        ap.error("--prefill and --decode required for pd mode")
    web.run_app(make_app(args), host="127.0.0.1", port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
