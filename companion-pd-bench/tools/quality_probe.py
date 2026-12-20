"""Cheap character-consistency probe (for the FP16 vs AWQ comparison).

Needs an already running endpoint (e.g. `python server/launch.py start --topology single --model <m> ...`).
For N characters we give a persona with 3 checkable rules (stay in character name, end with a signature phrase,
mention the home city when asked) and score the temperature-0 replies by simple string checks.

  python tools/quality_probe.py --model Qwen/Qwen2.5-1.5B-Instruct --label fp16
  python tools/quality_probe.py --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --tokenizer Qwen/Qwen2.5-1.5B-Instruct --label awq
Writes results/quality_<label>.json
"""
import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.tokenizer import get_tokenizer  # noqa: E402
from benchmark import data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", default="http://127.0.0.1:8000")
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default=None)
ap.add_argument("--label", required=True)
ap.add_argument("--n", type=int, default=40)
a = ap.parse_args()
tok = get_tokenizer(a.tokenizer or a.model)


def build(i):
    rng = random.Random(i)
    name = f"{data.NAMES[i % len(data.NAMES)]}{i}"
    city = data.CITIES[i % len(data.CITIES)]
    sig = ["(waves)", "~ see you soon", "*smiles*", "- stay curious"][i % 4]
    sys_p = (f"You are {name}, a companion who lives in {city}. Rules: 1) Always speak as {name} and never say you are an AI. "
             f"2) Mention the city {city} in every reply. 3) End every reply with the exact phrase \"{sig}\". Keep replies under 60 words.")
    q = ["Hi! Who are you and where are you from?", "I had a rough day. Any advice?", "What are you up to tonight?"][i % 3]
    ids = tok.render_chat([{"role": "system", "content": sys_p}, {"role": "user", "content": q}])
    return ids, name, city, sig


async def one(http, i):
    ids, name, city, sig = build(i)
    body = {"model": a.model, "prompt": ids, "max_tokens": 120, "temperature": 0}
    async with http.post(a.base_url + "/v1/completions", json=body) as r:
        text = (await r.json())["choices"][0]["text"]
    return {"i": i, "text": text, "has_city": city.lower() in text.lower(), "has_sig": sig.lower() in text.lower(),
            "not_ai": "as an ai" not in text.lower() and "language model" not in text.lower()}


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as http:
        rows = await asyncio.gather(*[one(http, i) for i in range(a.n)])
    res = {k: sum(r[k] for r in rows) / len(rows) for k in ("has_city", "has_sig", "not_ai")}
    res["consistency"] = sum(res.values()) / 3
    out = ROOT / "results" / f"quality_{a.label}.json"
    out.write_text(json.dumps({"label": a.label, "model": a.model, "scores": res, "samples": rows[:5]}, indent=2))
    print(a.label, {k: round(v, 3) for k, v in res.items()})


asyncio.run(main())
