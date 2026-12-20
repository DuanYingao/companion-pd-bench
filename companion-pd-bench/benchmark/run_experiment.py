"""Run an experiment YAML: for every server variant start the topology, run every case, save raw + summary.

  python benchmark/run_experiment.py configs/experiments/e1_concurrency.yaml
  python benchmark/run_experiment.py configs/experiments/e2_interference.yaml --scale 0.25 --only-variants pd
  PDBENCH_BACKEND=mock python benchmark/run_experiment.py configs/experiments/e1_concurrency.yaml --scale 0.1 --dry-run

Outputs: results/raw/<exp>/<variant>__<case>__r<k>.jsonl (+ .samples.jsonl) and results/raw/<exp>/summary.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

import launch  # noqa: E402
from benchmark.load_test import run_load  # noqa: E402

GPUS_USED = {"single": 1, "dp2": 2, "pd": 2}


def versions() -> dict:
    out: dict = {}
    try:
        out["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                      "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        code = "import vllm,torch;print(vllm.__version__,torch.__version__,torch.version.cuda)"
        out["vllm_torch_cuda"] = subprocess.run([launch.VLLM_PY, "-c", code], capture_output=True, text=True,
                                                timeout=120).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return out


def post(url: str) -> None:
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=3)
    except Exception:  # noqa: BLE001
        pass


def flatten_case(case: dict) -> dict:
    flat = {k: v for k, v in case.items() if k not in ("workload_args", "background", "variants")}
    flat.update(case.get("workload_args") or {})
    bg = case.get("background") or {}
    if bg:
        flat["bg_rate"] = bg.get("rate", 0)
        flat["bg_input_tokens"] = (bg.get("workload_args") or {}).get("input_tokens")
    return flat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply request counts (0.25 = quick run)")
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--only-variants", default=None, help="comma separated variant names")
    ap.add_argument("--only-cases", default=None, help="comma separated case ids")
    ap.add_argument("--model", default=None, help="override model for all variants (e.g. Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--external-url", default=None, help="skip launching; benchmark an already running endpoint")
    ap.add_argument("--no-resume", action="store_true", help="re-run cases whose raw file already exists")
    ap.add_argument("--dry-run", action="store_true", help="use the mock backend + mock tokenizer (no GPU, no HF)")
    a = ap.parse_args()
    if a.dry_run:
        import os
        os.environ["PDBENCH_BACKEND"] = "mock"

    cfg = yaml.safe_load(Path(a.config).read_text())
    name = cfg["name"]
    defaults = cfg.get("defaults", {})
    raw_dir = ROOT / "results" / "raw" / name
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "results" / "logs" / name
    summary_path = raw_dir / "summary.jsonl"
    repeat = a.repeat or cfg.get("repeat", 1)
    base_model = a.model or defaults.get("model", "Qwen/Qwen2.5-1.5B-Instruct")
    (raw_dir / "meta.json").write_text(json.dumps({"config": cfg, "versions": versions(), "args": vars(a),
                                                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, default=str))
    only_v = set(a.only_variants.split(",")) if a.only_variants else None
    only_c = set(a.only_cases.split(",")) if a.only_cases else None

    for variant in cfg["variants"]:
        vname = variant["name"]
        if only_v and vname not in only_v:
            continue
        cases = [c for c in cfg["cases"] if (not c.get("variants") or vname in c["variants"])
                 and (not only_c or c["id"] in only_c)]
        todo = [(c, r) for c in cases for r in range(repeat)
                if a.no_resume or not (raw_dir / f"{vname}__{c['id']}__r{r}.jsonl").exists()]
        if not todo:
            print(f"[{vname}] nothing to do (use --no-resume to redo)")
            continue
        model = a.model or variant.get("model") or base_model
        tokenizer = "mock" if a.dry_run else (variant.get("tokenizer") or defaults.get("tokenizer") or base_model)
        topology = variant.get("topology", "single")
        scfg = {**defaults.get("server", {}), **variant.get("server", {})}
        print(f"\n=== variant {vname}: topology={topology} model={model} server={scfg}", flush=True)
        if a.external_url:
            info = {"base_url": a.external_url, "backends": {}, "model_load_gib": None, "server_cfg": scfg}
        else:
            info = launch.start(topology, model, scfg, log_dir)
        try:
            ctx_limit = info["server_cfg"].get("max_model_len")
            for case, rep in todo:
                cid = case["id"]
                seed = int(cfg.get("seed", 1234)) + 1000 * rep + sum(map(ord, cid))  # stable across processes
                reqs = max(4, int(math.ceil(case.get("requests", 100) * a.scale)))
                lc = {
                    "base_url": info["base_url"], "model": model, "tokenizer": tokenizer, "ctx_limit": ctx_limit,
                    "seed": seed, "mode": case.get("mode", "closed"), "concurrency": case.get("concurrency", 8),
                    "rate": case.get("rate", 1.0), "requests": reqs, "max_tokens": case.get("max_tokens", 128),
                    "workload": case.get("workload", "fixed"), "workload_args": case.get("workload_args") or {},
                    "background": copy.deepcopy(case.get("background")), "warmup": case.get("warmup", defaults.get("warmup", 8)),
                    "backends": info["backends"], "opts": {"ignore_eos": True, "temperature": 0.7, "top_p": 0.9},
                }
                for url in info["backends"].values():   # cold cache for every case (ignored if endpoint absent)
                    post(url + "/reset_prefix_cache")
                t0 = time.time()
                res = asyncio.run(run_load(lc))
                s = res["summary"]
                row = {"experiment": name, "variant": vname, "topology": topology, "gpus": GPUS_USED[topology],
                       "model": model, "case_id": cid, "rep": rep, **flatten_case(case),
                       "requests": reqs, "model_load_gib": info.get("model_load_gib"), **s}
                stem = f"{vname}__{cid}__r{rep}"
                with (raw_dir / f"{stem}.jsonl").open("w") as f:
                    for i, r in enumerate(res["records"]):
                        f.write(json.dumps({"request_id": f"{i:05d}", **r}) + "\n")
                with (raw_dir / f"{stem}.samples.jsonl").open("w") as f:
                    for smp in res["samples"]:
                        f.write(json.dumps(smp) + "\n")
                with summary_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                p = lambda k: f"{s[k]:.1f}" if isinstance(s.get(k), (int, float)) else "-"  # noqa: E731
                print(f"[{vname}/{cid}/r{rep}] n={s['n_requests']} ok={s.get('success_rate', 0):.2f} "
                      f"ttft_p95={p('ttft_p95')}ms tpot_p95={p('tpot_p95')}ms tps={p('output_tps')} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        finally:
            if not a.external_url:
                launch.stop()
    print(f"\nDone. Summary: {summary_path}")


if __name__ == "__main__":
    main()
