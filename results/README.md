# 结果目录

- `atlas/`：微基准结果（汇总 CSV/JSON + 图）
- `deepseek/`：端到端性能结果（汇总）
  - `p0_correctness_summary.json`（实验 007，P0 正确性门禁：E2E 一致性 + dense/MoE kernel 数值对拍）
  - `v4_l4_fp8_bringup_summary.json`（实验 005，V4-Flash-Base-L4 FP8 路径 bring-up，仅功能验证）
  - `v4_base_tp8_summary.json`（实验 006，完整 V4-Flash-Base TP8 首轮 no-prof 基线）
  - `v4_base_profile_rank0_summary.json` / `v4_base_profile_rank0_top15_kernels.csv`（实验 006，诊断 torch trace rank0 汇总）
  - `v2lite_tp1_summary.json`（实验 004，DeepSeek-V2-Lite-Chat TP1 no-prof 基线）
  - `v2lite_profile_summary.json` / `v2lite_profile_top25_kernels.csv`（实验 004，prefill 主导 torch trace 的 kernel 分类汇总）
  - `v2lite_profile_decode_summary.json` / `v2lite_profile_decode_top15_kernels.csv`（实验 004，decode 主导 trace 汇总）
- 原始大文件（profiler trace、原始逐请求日志）不入库，放服务器或 `results/raw/`（gitignored）

每个结果文件需自描述：实验编号、日期、commit、镜像 digest、case、重复次数、口径（no-prof/prof）。
