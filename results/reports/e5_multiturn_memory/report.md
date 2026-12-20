# e5_multiturn_memory

_Run: 2026-12-19 15:28:11 | GPUs: Tesla T4, 580.178.04, 15360 MiB
Tesla T4, 580.178.04, 15360 MiB | vLLM/torch/CUDA: 0.35.0 2.16.0+cu132 13.2_

![Multi-turn: TTFT by turn (P50)](chart_1_turn_line.png)

![Multi-turn: prompt length by turn](chart_2_turn_line.png)

![Memory length vs TTFT P50 (memory static)](chart_3_line.png)

![Cache hit rate (memory static)](chart_4_line.png)

![Memory edited 50% of requests: TTFT P50](chart_5_line.png)

![Memory edited 50%: cache hit rate](chart_6_line.png)

## All runs (mean over repeats)

| variant | case_id | concurrency | max_tokens | memory_tokens | change_prob | success_rate | ttft_p50 | ttft_p95 | tpot_p50 | tpot_p95 | gap_p99 | output_tps | rps | client_cache_hit_rate | gpu0_util_mean | gpu1_util_mean | gpu0_mem_peak_mb | gpu1_mem_peak_mb | order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| apc_on | mt_full | 8 | 64.0 | - | - | 1 | 304.0 | 596.0 | 20.1 | 26.9 | 32.3 | 159.2 | 2.49 | 0.79 | 99.5 | 0.0 | 13511.0 | 3 | None |
| apc_on | mt_recent | 8 | 64.0 | - | - | 1 | 517.8 | 686.8 | 19.7 | 21.3 | 62.2 | 154.2 | 2.41 | 0.282 | 99.6 | 0.0 | 13605.0 | 3 | None |
| apc_on | mt_summary | 8 | 64.0 | - | - | 1 | 198.4 | 372.7 | 18.0 | 21.0 | 37.0 | 118.4 | 1.85 | 0.595 | 99.9 | 0.0 | 13675.0 | 3 | None |
| apc_on | mem0_char | 8 | 64.0 | 0.0 | 0.0 | 1 | 210.7 | 408.8 | 19.3 | 22.2 | 39.0 | 329.5 | 5.15 | 0.716 | 98.7 | 0.0 | 13675.0 | 3 | char_first |
| apc_on | mem128_char | 8 | 64.0 | 128.0 | 0.0 | 1 | 396.9 | 562.6 | 20.2 | 25.2 | 40.8 | 292.3 | 4.57 | 0.696 | 100.0 | 0.0 | 13675.0 | 3 | char_first |
| apc_on | mem512_char | 8 | 64.0 | 512.0 | 0.0 | 1 | 558.2 | 1431.9 | 23.0 | 36.5 | 96.1 | 206.4 | 3.22 | 0.601 | 100.0 | 0.0 | 13675.0 | 3 | char_first |
| apc_on | mem1024_char | 8 | 64.0 | 1024.0 | 0.0 | 1 | 946.0 | 2472.9 | 30.8 | 52.0 | 354.4 | 148.4 | 2.32 | 0.607 | 100.0 | 0.0 | 13675.0 | 3 | char_first |
| apc_on | mem128_memf | 8 | 64.0 | 128.0 | 0.0 | 1 | 496.3 | 761.3 | 21.3 | 28.0 | 58.1 | 260.0 | 4.06 | 0.445 | 100.0 | 0.0 | 13675.0 | 3 | memory_first |
| apc_on | mem512_memf | 8 | 64.0 | 512.0 | 0.0 | 1 | 516.5 | 1672.1 | 26.0 | 37.5 | 276.4 | 200.3 | 3.13 | 0.51 | 100.0 | 0.0 | 13675.0 | 3 | memory_first |
| apc_on | mem1024_memf | 8 | 64.0 | 1024.0 | 0.0 | 1 | 1091.4 | 3030.3 | 34.9 | 55.3 | 554.4 | 134.7 | 2.1 | 0.47 | 100.0 | 0.0 | 13675.0 | 3 | memory_first |
| apc_on | mem512_char_chg | 8 | 64.0 | 512.0 | 0.5 | 1 | 852.5 | 1587.6 | 25.5 | 40.2 | 227.4 | 185.1 | 2.89 | 0.463 | 100.0 | 0.0 | 13675.0 | 3 | char_first |
| apc_on | mem512_memf_chg | 8 | 64.0 | 512.0 | 0.5 | 1 | 962.5 | 1610.7 | 26.0 | 40.9 | 294.1 | 178.3 | 2.79 | 0.367 | 100.0 | 0.0 | 13675.0 | 3 | memory_first |
| apc_on | mem1024_char_chg | 8 | 64.0 | 1024.0 | 0.5 | 1 | 1436.3 | 3089.1 | 39.4 | 57.1 | 783.6 | 121.5 | 1.9 | 0.438 | 100.0 | 0.0 | 13675.0 | 3 | char_first |
| apc_on | mem1024_memf_chg | 8 | 64.0 | 1024.0 | 0.5 | 1 | 1159.2 | 3031.3 | 41.6 | 64.5 | 672.3 | 115.6 | 1.81 | 0.333 | 100.0 | 0.0 | 13675.0 | 3 | memory_first |
