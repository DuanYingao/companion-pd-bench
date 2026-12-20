# Companion PD Bench

面向角色扮演 / AI 陪伴类对话负载的推理性能实验项目，聚焦 **Prefill / Decode 分离（PD）**，并与单卡推理、双卡数据并行、分块预填充及常见推理优化进行对照。项目可在 Kaggle 双 T4 环境复现实验，也支持 CPU mock 模式验证工作流。

> **实验说明**：仓库包含 Tesla T4 上生成的实验结果和图表。不同实验的配置、并发数与负载各不相同；结果仅代表对应测试设置，不能直接外推到其他 GPU、模型或生产流量。PD 使用 vLLM 0.8.5 的实验性 `PyNcclConnector`，部署前请先运行 smoke test 验证环境。

## 目录

- [实验结果速览](#实验结果速览)
- [项目能力](#项目能力)
- [系统结构](#系统结构)
- [实验设计](#实验设计)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [指标说明](#指标说明)
- [目录结构](#目录结构)

## 实验结果速览

以下图表由仓库中的 `results/reports/` 报告生成。完整指标、运行配置和其余图表见各实验报告。

### E1：并发与拓扑

在该轮 T4 测试中，双副本 `dp2` 在并发 32 时达到 **1152 output tokens/s**；PD 在并发 8 时为 **363 tokens/s**。在设定的 TTFT P95 ≤ 1000 ms、TPOT P95 ≤ 100 ms 条件下，这轮测试中 `dp2` 的吞吐更高。该结果说明 PD 的收益取决于负载形态，不能仅凭拓扑假设其更快。

![并发与输出吞吐](results/reports/e1_concurrency/chart_1_line.png)

![并发与 TTFT P95](results/reports/e1_concurrency/chart_2_line.png)

### E2：长预填充干扰

测试比较双副本、双副本分块预填充与 PD，在后台长 prompt 到达率变化时观察解码抖动与首 token 延迟。

![TPOT P95 与长 prompt 到达率](results/reports/e2_interference/chart_1_line.png)

![流式间隔 P99](results/reports/e2_interference/chart_2_line.png)

### E3：输入 / 输出形状

通过输入长度与输出长度网格比较 PD 和 `dp2`。热图中的比值大于或小于 1 的含义见各图标题；可用于定位 PD 的潜在盈亏平衡区间。

![输出吞吐比值：PD / dp2](results/reports/e3_shapes/chart_1_ratio_heatmap.png)

![TTFT P50 比值：PD / dp2](results/reports/e3_shapes/chart_2_ratio_heatmap.png)

![TPOT P95 比值：PD / dp2](results/reports/e3_shapes/chart_3_ratio_heatmap.png)

### E4：前缀缓存

固定角色设定或多角色交互可以复用 prompt 前缀；随机角色负载通常较难命中缓存。下图展示不同 prompt 形态与 APC 开关下的缓存命中情况。

![前缀缓存命中率](results/reports/e4_prefix_cache/chart_4_bar.png)

### E5：多轮对话与记忆

对比完整历史、近期历史、摘要，以及不同记忆长度、拼接顺序和记忆变更对延迟与缓存的影响。

![多轮对话 TTFT](results/reports/e5_multiturn_memory/chart_1_turn_line.png)

![记忆长度与 TTFT](results/reports/e5_multiturn_memory/chart_3_line.png)

### E6：量化

本轮测试中，AWQ 在并发 16 下达到 **749.5 output tokens/s**，FP16 为 **523.2 output tokens/s**；对应 TTFT P95 分别为 830.8 ms 与 786.3 ms。量化可能影响输出质量，质量探测结果见 `results/quality_*.json`。

![FP16 与 AWQ 输出吞吐](results/reports/e6_quantization/chart_1_line.png)

## 项目能力

- `single`、`dp2`（两张 GPU 上各运行一个副本）和 `pd`（GPU 0 负责 prefill、GPU 1 负责 decode）拓扑。
- 面向对话服务的异步负载生成：可控输入 / 输出长度、角色 prompt、多轮历史与记忆。
- 记录 TTFT、TPOT、流式 chunk 间隔、吞吐、请求成功率、GPU 利用率和显存峰值。
- 六组实验：并发、长 prompt 干扰、输入输出形状、前缀缓存、多轮记忆、FP16/AWQ 量化。
- 每组实验可输出 JSONL 原始数据、汇总表、Markdown 报告与 PNG 图表。
- 支持 mock 后端进行 CPU dry-run；mock 数据不代表真实模型性能。

## 系统结构

```text
workloads → async client → pd_proxy
                           ├─ single / dp2 → vLLM
                           └─ pd → prefill (GPU 0) ─ KV/NCCL → decode (GPU 1)

monitor (nvidia-smi + vLLM metrics) → JSONL → summary / report / charts
```

所有拓扑均经过 proxy，以便尽量保持客户端路径一致。PD 模式还会记录 prefill hop 时间，帮助拆分 TTFT。负载使用模型 chat template 编码为 token IDs，减少不同 PD 阶段间输入不一致。

## 实验设计

| 实验 | 研究问题 | 对照 / 变量 |
|---|---|---|
| E1 并发 | 不同拓扑的饱和点与延迟变化 | single / dp2 / pd |
| E2 干扰 | 长 prompt 到达时解码是否平稳 | dp2 / 分块 prefill / pd |
| E3 形状 | 哪类输入输出组合适合 PD | 输入长度 × 输出长度网格 |
| E4 前缀缓存 | 角色 prompt 复用对延迟的影响 | APC 开关、随机 / 固定 / 多角色、prompt 长度 |
| E5 多轮与记忆 | 历史策略、记忆顺序和变更的影响 | full / recent / summary；记忆长度与变更率 |
| E6 量化 | AWQ 与 FP16 的速度和资源差异 | FP16 / AWQ |

当前配置中，PD 不与前缀缓存或 chunked prefill 组合；E4/E5 在 colocated 拓扑运行。

## 环境要求

- Kaggle Notebook，Accelerator 设为 **GPU T4 ×2**，Internet 打开；或具备两张兼容 CUDA GPU 的 Linux 环境。
- 项目安装脚本固定使用 vLLM `0.8.5.post1`，模型默认 `Qwen/Qwen2.5-1.5B-Instruct`。
- 推荐使用 Python 3.11。安装脚本会创建独立环境 `/tmp/vllm-venv`。
- 两卡 PD 依赖 NCCL 通信；建议先运行 `tools/nccl_p2p_test.py` 和 PD smoke test。

## 快速开始

在 Kaggle 中导入项目 notebook，或将仓库放入 `/kaggle/working/companion-pd-bench` 后执行：

```bash
bash server/setup_env.sh
python tools/check_env.py
/tmp/vllm-venv/bin/python tools/nccl_p2p_test.py

# CPU mock：检查实验流程，不消耗 GPU 配额
PDBENCH_BACKEND=mock python benchmark/run_experiment.py \
  configs/experiments/e1_concurrency.yaml --dry-run --scale 0.1 --only-cases c04

# 在真实模型环境先做小规模验证
python tools/smoke_test.py --topology single
python tools/smoke_test.py --topology pd

# 运行实验并生成报告
python benchmark/run_experiment.py configs/experiments/e1_concurrency.yaml --scale 0.25
python benchmark/report.py --all --gpu-hour-usd 0.35
```

常用选项：`--scale 1` 按配置运行完整负载；`--repeat 3` 设置重复次数；`--only-variants pd` 或 `--only-cases c08,c16` 选择子集；`--model Qwen/Qwen2.5-3B-Instruct` 更换模型。重新执行时已完成的 case 默认跳过，使用 `--no-resume` 重跑。

Kaggle 的 `/tmp` 不会跨会话保留模型和虚拟环境，需要重新安装并下载权重。结果保存在 `results/`，可在 notebook 会话结束前下载。若运行中断，可尝试 `python server/launch.py stop` 清理服务进程。

## 指标说明

- **TTFT**：收到第一个非空流式片段的时间。
- **TPOT**：`(端到端时间 - TTFT) / (输出 token 数 - 1)`，输出 token 数取自服务端 usage。
- **Stream gap**：相邻流式片段之间的时间；stall ratio 表示间隔超过 100 ms 的占比。
- **Output TPS**：前台测试中生成的输出 token 数 / 测试墙钟时间。
- **成功率**：成功请求占比；失败和超时会计入统计。
- **每百万输出 token 成本**：按 GPU 数、每 GPU 小时价格和实测 TPS 估算。默认价格仅为占位值，可通过 `--gpu-hour-usd` 替换。

KV 理论估算（FP16，Qwen2.5-1.5B）约为 **28 KiB/token**，1024 token prompt 对应约 **29.4 MB** KV 数据；实际传输耗时还受 PCIe、NCCL 和运行时开销影响。

## 目录结构

```text
benchmark/                 负载、客户端、指标、监控、实验执行与报告生成
configs/experiments/       E1–E6 实验配置
server/                    环境安装、服务启动、PD proxy
 tools/                    环境检查、NCCL 测试、smoke test、质量探测与 mock server
datasets/                  可选数据集生成工具
results/raw/               原始 JSONL 与实验汇总
results/reports/           Markdown 报告、表格和图表
results/quality_*.json     FP16 / AWQ 质量探测结果
```

## 许可

仓库未包含单独的许可证文件。公开发布前请按项目实际授权补充 `LICENSE`。
