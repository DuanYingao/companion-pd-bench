# e2_interference

_Run: 2026-12-19 14:36:31 | GPUs: Tesla T4, 580.178.04, 15360 MiB
Tesla T4, 580.178.04, 15360 MiB | vLLM/torch/CUDA: 0.35.0 2.16.0+cu132 13.2_

![Decode smoothness: TPOT P95 vs long-prompt arrival rate](chart_1_line.png)

![Stream gap P99 vs long-prompt arrival rate](chart_2_line.png)

![Share of stream gaps > 100 ms](chart_3_line.png)

![Chat TTFT P95 vs long-prompt arrival rate](chart_4_line.png)

![Chat output TPS (foreground)](chart_5_line.png)

## All runs (mean over repeats)

| variant | case_id | concurrency | max_tokens | bg_rate | persona_tokens | success_rate | ttft_p50 | ttft_p95 | tpot_p50 | tpot_p95 | gap_p99 | output_tps | rps | gpu0_util_mean | gpu1_util_mean | gpu0_mem_peak_mb | gpu1_mem_peak_mb | persona_mode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dp2 | bg0.0 | 8 | 128.0 | 0.0 | 200.0 | 1 | 176.5 | 192.2 | 16.7 | 17.3 | 33.1 | 374.9 | 2.93 | 71.4 | 100.0 | 13483.0 | 13447.0 | random |
| dp2 | bg0.25 | 8 | 128.0 | 0.25 | 200.0 | 1 | 184.3 | 751.7 | 16.9 | 31.6 | 34.1 | 371.0 | 2.9 | 87.5 | 87.5 | 13589.0 | 13473.0 | random |
| dp2 | bg0.5 | 8 | 128.0 | 0.5 | 200.0 | 1 | 187.7 | 791.0 | 21.8 | 32.6 | 50.5 | 325.4 | 2.54 | 44.4 | 44.4 | 13589.0 | 13579.0 | random |
| dp2 | bg1.0 | 8 | 128.0 | 1 | 200.0 | 1 | 197.7 | 671.3 | 24.3 | 33.1 | 46.0 | 293.0 | 2.29 | 100.0 | 100.0 | 13589.0 | 13579.0 | random |
| dp2 | bg2.0 | 8 | 128.0 | 2 | 200.0 | 1 | 193.2 | 1535.4 | 186.1 | 378.0 | 953.1 | 46.2 | 0.361 | 96.1 | 99.2 | 13589.0 | 13579.0 | random |
| dp2_chunked | bg0.0 | 8 | 128.0 | 0.0 | 200.0 | 1 | 152.2 | 190.4 | 17.1 | 17.6 | 33.7 | 374.6 | 2.93 | 57.1 | 100.0 | 13443.0 | 13435.0 | random |
| dp2_chunked | bg0.25 | 8 | 128.0 | 0.25 | 200.0 | 1 | 156.6 | 211.1 | 17.3 | 31.8 | 166.8 | 368.3 | 2.88 | 87.5 | 81.6 | 13443.0 | 13435.0 | random |
| dp2_chunked | bg0.5 | 8 | 128.0 | 0.5 | 200.0 | 1 | 163.3 | 219.8 | 23.9 | 32.4 | 277.5 | 324.6 | 2.54 | 44.4 | 44.4 | 13443.0 | 13435.0 | random |
| dp2_chunked | bg1.0 | 8 | 128.0 | 1 | 200.0 | 1 | 146.5 | 194.6 | 23.8 | 39.0 | 282.6 | 308.0 | 2.41 | 88.9 | 93.8 | 13443.0 | 13435.0 | random |
| dp2_chunked | bg2.0 | 8 | 128.0 | 2 | 200.0 | 1 | 1050.5 | 2088.9 | 152.9 | 233.5 | 365.2 | 48.8 | 0.382 | 100.0 | 95.1 | 13443.0 | 13435.0 | random |
| pd | bg0.0 | 8 | 128.0 | 0.0 | 200.0 | 1 | 346.4 | 719.1 | 19.0 | 19.3 | 52.2 | 319.5 | 2.5 | 9.12 | 100.0 | 13605.0 | 13709.0 | random |
| pd | bg0.25 | 8 | 128.0 | 0.25 | 200.0 | 1 | 384.3 | 1023.9 | 20.4 | 21.2 | 79.2 | 303.9 | 2.37 | 22.9 | 56.2 | 13675.0 | 13709.0 | random |
| pd | bg0.5 | 8 | 128.0 | 0.5 | 200.0 | 1 | 581.9 | 1096.0 | 21.0 | 22.5 | 170.6 | 273.6 | 2.14 | 24.0 | 50.0 | 13675.0 | 13761.0 | random |
| pd | bg1.0 | 8 | 128.0 | 1 | 200.0 | 1 | 993.8 | 1780.5 | 21.5 | 22.9 | 175.4 | 240.6 | 1.88 | 72.9 | 83.7 | 13675.0 | 13831.0 | random |
| pd | bg2.0 | 8 | 128.0 | 2 | 200.0 | 1 | 5931.6 | 16782.3 | 23.9 | 28.1 | 176.6 | 78.6 | 0.614 | 98.3 | 59.0 | 13675.0 | 13831.0 | random |

## Best throughput meeting the SLO {'ttft_p95_ms': 1500, 'tpot_p95_ms': 60} and cost

Cost assumption: **0.35 USD per GPU-hour** (placeholder - replace with your own electricity + depreciation or cloud price; `single` is charged 1 GPU, `dp2`/`pd` 2 GPUs).

| variant | gpus | best_case | output_tps | tps_per_gpu | ttft_p95_ms | tpot_p95_ms | usd_per_M_out_tokens |
|---|---|---|---|---|---|---|---|
| dp2 | 2 | bg0.0 | 374.9 | 187.4 | 192.2 | 17.3 | 0.519 |
| dp2_chunked | 2 | bg0.0 | 374.6 | 187.3 | 190.4 | 17.6 | 0.519 |
| pd | 2 | bg0.0 | 319.5 | 159.7 | 719.1 | 19.3 | 0.609 |
