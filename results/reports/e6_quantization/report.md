# e6_quantization

_Run: 2026-12-19 15:37:18 | GPUs: Tesla T4, 580.178.04, 15360 MiB
Tesla T4, 580.178.04, 15360 MiB | vLLM/torch/CUDA: 0.35.0 2.16.0+cu132 13.2_

![FP16 vs AWQ: output TPS](chart_1_line.png)

![FP16 vs AWQ: TTFT P95](chart_2_line.png)

![FP16 vs AWQ: TPOT P95](chart_3_line.png)

## All runs (mean over repeats)

| variant | case_id | concurrency | input_tokens | max_tokens | success_rate | ttft_p50 | ttft_p95 | tpot_p50 | tpot_p95 | gap_p99 | output_tps | rps | gpu0_util_mean | gpu1_util_mean | gpu0_mem_peak_mb | gpu1_mem_peak_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | c01 | 1 | 256.0 | 128.0 | 1 | 72.7 | 74.4 | 15.5 | 15.9 | 16.7 | 62.3 | 0.487 | 99.8 | 0.0 | 13455.0 | 3 |
| fp16 | c04 | 4 | 256.0 | 128.0 | 1 | 219.4 | 226.0 | 16.8 | 17.9 | 33.5 | 217.5 | 1.7 | 100.0 | 0.0 | 13483.0 | 3 |
| fp16 | c16 | 16.0 | 256.0 | 128.0 | 1 | 445.3 | 786.3 | 21.7 | 24.5 | 42.2 | 523.2 | 4.09 | 100.0 | 0.0 | 13589.0 | 3 |
| fp16 | c32 | 32.0 | 256.0 | 128.0 | 1 | 1093.8 | 1568.4 | 34.3 | 39.6 | 381.2 | 742.5 | 5.8 | 100.0 | 0.0 | 13589.0 | 3 |
| fp16 | c64 | 64.0 | 256.0 | 128.0 | 1 | 1210.5 | 3120.4 | 55.6 | 61.0 | 385.4 | 894.8 | 6.99 | 100.0 | 0.0 | 13589.0 | 3 |
| awq | c01 | 1 | 256.0 | 128.0 | 1 | 64.7 | 67.5 | 8.31 | 8.37 | 13.4 | 114.2 | 0.892 | 99.8 | 0.0 | 13445.0 | 3 |
| awq | c04 | 4 | 256.0 | 128.0 | 1 | 219.9 | 224.0 | 8.98 | 10.1 | 17.7 | 376.5 | 2.94 | 99.3 | 0.0 | 13487.0 | 3 |
| awq | c16 | 16.0 | 256.0 | 128.0 | 1 | 465.2 | 830.8 | 13.9 | 16.9 | 28.0 | 749.5 | 5.86 | 100.0 | 0.0 | 13593.0 | 3 |
| awq | c32 | 32.0 | 256.0 | 128.0 | 1 | 1151.0 | 1673.9 | 24.5 | 30.1 | 388.0 | 950.3 | 7.42 | 100.0 | 0.0 | 13593.0 | 3 |
| awq | c64 | 64.0 | 256.0 | 128.0 | 1 | 1173.8 | 3300.0 | 49.3 | 54.0 | 401.7 | 1045.4 | 8.17 | 99.5 | 0.0 | 13593.0 | 3 |

## Best throughput meeting the SLO {'ttft_p95_ms': 1000, 'tpot_p95_ms': 100} and cost

Cost assumption: **0.35 USD per GPU-hour** (placeholder - replace with your own electricity + depreciation or cloud price; `single` is charged 1 GPU, `dp2`/`pd` 2 GPUs).

| variant | gpus | best_case | output_tps | tps_per_gpu | ttft_p95_ms | tpot_p95_ms | usd_per_M_out_tokens |
|---|---|---|---|---|---|---|---|
| awq | 1 | c16 | 749.5 | 749.5 | 830.8 | 16.9 | 0.13 |
| fp16 | 1 | c16 | 523.2 | 523.2 | 786.3 | 24.5 | 0.186 |
