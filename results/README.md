# 结果目录

- `atlas/`：微基准结果（汇总 CSV/JSON + 图）
- `deepseek/`：端到端性能结果（汇总）
- 原始大文件（profiler trace、原始逐请求日志）不入库，放服务器或 `results/raw/`（gitignored）

每个结果文件需自描述：实验编号、日期、commit、镜像 digest、case、重复次数、口径（no-prof/prof）。
