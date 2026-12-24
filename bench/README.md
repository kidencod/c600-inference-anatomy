# bench/

基准与压测脚本（上机后逐步补充）。

计划中的内容：

- `atlas/`：C600 微基准（HBM 带宽、GEMM BF16/FP8、attention、MoE、MCCL、launch/Graph）
- `deepseek/`：DeepSeek 端到端基准（TTFT / TPOT / 吞吐 / 显存）
- `configs/`：可复现的启动配置（vLLM-metax / SGLang）

约定：

- 每个脚本/配置记录它对应的实验编号（`experiments/NNN_*.md`）；
- 性能验收只用 no-prof 结果；profiling 脚本单独放；
- 原始输出写 `results/`（大文件不入库，仅保留汇总与必要 JSON/CSV）。
