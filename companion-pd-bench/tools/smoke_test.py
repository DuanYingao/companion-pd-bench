"""Start a topology, send 3 requests through the proxy, print output, stop.

  python tools/smoke_test.py --topology pd
  python tools/smoke_test.py --topology single --keep     # leave servers running
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import launch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--topology", default="pd", choices=["single", "dp2", "pd"])
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--keep", action="store_true")
ap.add_argument("--set", action="append", default=[])
a = ap.parse_args()
import yaml  # noqa: E402

cfg = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.set)}
info = launch.start(a.topology, a.model, cfg, ROOT / "results" / "logs" / "smoke")
try:
    for prompt in ("The capital of France is", "Write one sentence about the sea.", "Hello! Who are you?"):
        body = json.dumps({"model": a.model, "prompt": prompt, "max_tokens": 24, "temperature": 0}).encode()
        req = urllib.request.Request(info["base_url"] + "/v1/completions", body, {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
            print(f"[{time.time() - t0:.2f}s, backend={r.headers.get('X-Backend')}, pd_prefill_ms={r.headers.get('X-PD-Prefill-Ms')}] "
                  f"{prompt!r} -> {out['choices'][0]['text']!r}")
    print("SMOKE TEST OK")
finally:
    if not a.keep:
        launch.stop()
