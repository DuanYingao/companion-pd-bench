"""Turn results/raw/<exp>/summary.jsonl into charts + a markdown report (+ SLO and cost tables).

  python benchmark/report.py configs/experiments/e1_concurrency.yaml
  python benchmark/report.py --all [--gpu-hour-usd 0.35]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ["#2a6fbb", "#e07b00", "#2e9d6a", "#b8447a", "#7a5ab8", "#8c8c8c", "#b5a100", "#1aa7b8"]
# fp16 KV bytes / token = 2 * layers * kv_heads * head_dim * 2  (Qwen2.5 configs; see HF config.json)
KV_MODELS = {"Qwen2.5-1.5B": (28, 2, 128), "Qwen2.5-3B": (36, 2, 128), "Qwen2.5-7B": (28, 4, 128)}


def md_table(df: pd.DataFrame, floatfmt: str = ".1f") -> str:
    if df.empty:
        return "_no data_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("-" if np.isnan(v) else format(v, floatfmt if abs(v) >= 10 or v == 0 else ".3g"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load_summary(name: str) -> pd.DataFrame:
    p = ROOT / "results" / "raw" / name / "summary.jsonl"
    if not p.exists():
        return pd.DataFrame()
    df = pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])
    # keep the latest row for duplicate (variant, case, rep) in case of re-runs
    df = df.drop_duplicates(subset=["variant", "case_id", "rep"], keep="last")
    parts = df["variant"].astype(str)
    for extra in ("persona_mode", "order"):
        if extra in df.columns:
            parts = parts + df[extra].map(lambda v: f"/{v}" if isinstance(v, str) else "")
    df["group_label"] = parts
    return df


def _agg(df: pd.DataFrame, by: list[str], y: str) -> pd.DataFrame:
    return df.groupby(by, dropna=False)[y].mean().reset_index()


def chart_line(df, spec, out):
    d = df
    for k, v in (spec.get("where") or {}).items():
        d = d[d[k] == v]
    x, y, hue = spec["x"], spec["y"], spec.get("hue", "variant")
    if d.empty or y not in d.columns or d[y].isna().all():
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, (h, g) in enumerate(sorted(d.groupby(hue))):
        g = _agg(g, [x], y).sort_values(x)
        ax.plot(g[x], g[y], marker="o", color=PALETTE[i % len(PALETTE)], label=str(h), lw=2)
    ax.set_xlabel(x)
    ax.set_ylabel(spec.get("ylabel", y))
    ax.set_title(spec.get("title", y), fontsize=11)
    if spec.get("logy"):
        ax.set_yscale("log")
    if x in ("concurrency",):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(d[x].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def chart_bar(df, spec, out):
    x, y, hue = spec["x"], spec["y"], spec.get("hue", "variant")
    if df.empty or y not in df.columns or df[y].isna().all():
        return False
    g = _agg(df, [x, hue], y)
    xs = sorted(g[x].unique())
    hues = sorted(g[hue].unique())
    w = 0.8 / len(hues)
    fig, ax = plt.subplots(figsize=(7.6, 4))
    for i, h in enumerate(hues):
        vals = [g[(g[x] == xv) & (g[hue] == h)][y].mean() for xv in xs]
        ax.bar(np.arange(len(xs)) + i * w - 0.4 + w / 2, vals, w, label=str(h), color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([str(v) for v in xs])
    ax.set_xlabel(x)
    ax.set_ylabel(spec.get("ylabel", y))
    ax.set_title(spec.get("title", y), fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def chart_ratio_heatmap(df, spec, out):
    x, y, m = spec["x"], spec["y"], spec["metric"]
    a = _agg(df[df["variant"] == spec["num"]], [x, y], m).rename(columns={m: "num"})
    b = _agg(df[df["variant"] == spec["den"]], [x, y], m).rename(columns={m: "den"})
    t = a.merge(b, on=[x, y])
    if t.empty:
        return False
    t["r"] = t["num"] / t["den"]
    piv = t.pivot(index=y, columns=x, values="r").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(5.8, 4))
    vmax = max(1.01, float(np.nanmax(np.abs(np.log2(piv.values)))))  # symmetric in log space around 1.0
    im = ax.imshow(np.log2(piv.values), cmap="RdBu_r" if "TTFT" in spec["title"] or "TPOT" in spec["title"] else "RdBu",
                   vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(spec["title"], fontsize=10)
    fig.colorbar(im, ax=ax, label="log2(ratio)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def chart_turn_line(name, spec, out):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    any_data = False
    for i, cid in enumerate(spec["cases"]):
        recs = []
        for f in glob.glob(str(ROOT / "results" / "raw" / name / f"*__{cid}__r*.jsonl")):
            if f.endswith(".samples.jsonl"):
                continue
            recs += [json.loads(l) for l in open(f)]
        df = pd.DataFrame([r for r in recs if r.get("group") == "fg" and r.get("success") and r.get("turn")])
        if df.empty:
            continue
        y = spec["y"]
        df[y] = df[y].fillna(df.get("prompt_tokens_sent"))
        g = df.groupby("turn")[y].median()
        ax.plot(g.index, g.values, marker="o", lw=2, color=PALETTE[i % len(PALETTE)], label=cid)
        any_data = True
    if not any_data:
        plt.close(fig)
        return False
    ax.set_xlabel("conversation turn")
    ax.set_ylabel(spec.get("ylabel", spec["y"]))
    ax.set_title(spec.get("title", ""), fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def slo_cost_table(df: pd.DataFrame, slo: dict, gpu_hour_usd: float) -> pd.DataFrame:
    """Per variant: best output TPS among cases that meet the SLO (and have <=1% failures) + cost per 1M tokens."""
    rows = []
    for v, g in df.groupby("variant"):
        ok = g[(g["failure_rate"].fillna(1) <= 0.01)]
        if slo.get("ttft_p95_ms") is not None:
            ok = ok[ok["ttft_p95"] <= slo["ttft_p95_ms"]]
        if slo.get("tpot_p95_ms") is not None:
            ok = ok[ok["tpot_p95"] <= slo["tpot_p95_ms"]]
        gpus = int(g["gpus"].iloc[0])
        if ok.empty:
            rows.append({"variant": v, "gpus": gpus, "best_case": "none meets SLO"})
            continue
        b = ok.sort_values("output_tps").iloc[-1]
        cost = gpus * gpu_hour_usd / (b["output_tps"] * 3600) * 1e6
        rows.append({"variant": v, "gpus": gpus, "best_case": b["case_id"], "output_tps": b["output_tps"],
                     "tps_per_gpu": b["output_tps"] / gpus, "ttft_p95_ms": b["ttft_p95"], "tpot_p95_ms": b["tpot_p95"],
                     "usd_per_M_out_tokens": cost})
    return pd.DataFrame(rows)


def kv_table() -> pd.DataFrame:
    rows = []
    for m, (L, h, d) in KV_MODELS.items():
        bpt = 2 * L * h * d * 2
        rows.append({"model": m, "KiB_per_token": bpt / 1024, "MB_for_1k_prompt": bpt * 1024 / 1e6,
                     "ms_at_5GBps": bpt * 1024 / 5e9 * 1e3, "ms_at_10GBps": bpt * 1024 / 10e9 * 1e3})
    return pd.DataFrame(rows)


def build_report(cfg_path: Path, gpu_hour_usd: float) -> Path | None:
    cfg = yaml.safe_load(cfg_path.read_text())
    name = cfg["name"]
    df = load_summary(name)
    if df.empty:
        print(f"[report] no results for {name}")
        return None
    out_dir = ROOT / "results" / "reports" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "table.csv", index=False)
    md = [f"# {name}\n"]
    meta = ROOT / "results" / "raw" / name / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        v = m.get("versions", {})
        md.append(f"_Run: {m.get('time')} | GPUs: {v.get('gpus', 'n/a')} | vLLM/torch/CUDA: {v.get('vllm_torch_cuda', 'n/a')}_\n")
    for i, spec in enumerate(cfg.get("report", [])):
        png = f"chart_{i + 1}_{spec['type']}.png"
        fn = {"line": chart_line, "bar": chart_bar, "ratio_heatmap": chart_ratio_heatmap}.get(spec["type"])
        ok = chart_turn_line(name, spec, out_dir / png) if spec["type"] == "turn_line" else fn(df, spec, out_dir / png)
        if ok:
            md.append(f"![{spec.get('title', png)}]({png})\n")
        else:
            md.append(f"_(chart '{spec.get('title')}' skipped: no data for this metric)_\n")
    cols = [c for c in ["variant", "case_id", "concurrency", "input_tokens", "max_tokens", "bg_rate", "persona_mode",
                        "persona_tokens", "order", "memory_tokens", "change_prob", "success_rate", "ttft_p50",
                        "ttft_p95", "tpot_p50", "tpot_p95", "gap_p99", "output_tps", "rps", "client_cache_hit_rate",
                        "gpu0_util_mean", "gpu1_util_mean", "gpu0_mem_peak_mb", "gpu1_mem_peak_mb"] if c in df.columns]
    md.append("## All runs (mean over repeats)\n")
    num = df.groupby(["variant", "case_id"], sort=False)[[c for c in cols if c not in ("variant", "case_id") and
                                                          pd.api.types.is_numeric_dtype(df[c])]].mean().reset_index()
    txt = df.groupby(["variant", "case_id"], sort=False)[[c for c in cols if c in ("persona_mode", "order")]].first().reset_index() \
        if any(c in df.columns for c in ("persona_mode", "order")) else None
    full = num if txt is None else num.merge(txt, on=["variant", "case_id"])
    md.append(md_table(full))
    if cfg.get("slo"):
        md.append(f"## Best throughput meeting the SLO {cfg['slo']} and cost\n")
        md.append(f"Cost assumption: **{gpu_hour_usd} USD per GPU-hour** (placeholder - replace with your own electricity + "
                  "depreciation or cloud price; `single` is charged 1 GPU, `dp2`/`pd` 2 GPUs).\n")
        md.append(md_table(slo_cost_table(df, cfg["slo"], gpu_hour_usd)))
    if name.startswith("e3") or name.startswith("e1"):
        md.append("## KV-cache size per token (theory) and KV hand-off time for a 1024-token prompt\n")
        md.append(md_table(kv_table()))
    path = out_dir / "report.md"
    path.write_text("\n".join(md))
    print(f"[report] {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--gpu-hour-usd", type=float, default=0.35, help="cost assumption per GPU-hour")
    a = ap.parse_args()
    cfgs = sorted((ROOT / "configs" / "experiments").glob("*.yaml")) if a.all else [Path(a.config)]
    if not a.all and not a.config:
        sys.exit("give a config or --all")
    for c in cfgs:
        build_report(c, a.gpu_hour_usd)


if __name__ == "__main__":
    main()
