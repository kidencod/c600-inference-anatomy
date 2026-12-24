# AGENTS.md — c600-inference-anatomy

本文件是本仓库的项目级 agent 工作约定。它与全局约定同时生效；本仓库是独立开源项目，不要引用、复制或提交任何内部工作区的资料、配置、日志、私有路径或平台信息。

## 1. 项目定位

- **目标**：在自有 MetaX C600（8 板 / 16 逻辑卡，实机以 `mx-smi` 为准）上，用 DeepSeek-V4.1-Flash 做系统/模型级推理性能解剖；先打基础（roofline + 瓶颈归因），若发现明确算子瓶颈再做算子向优化。
- **本地目录**：本仓库根目录（实际绝对路径见本地私有笔记，不入库）
- **接入方式**：本地 SSH 到宿主机 → 启动 docker 容器 `c600-anatomy` → `docker exec`。本地用 `scripts/remote_sync.py`（凭据只放环境变量，不写入仓库）。
- **硬件**：MetaX C600，预期 16 逻辑卡（每逻辑卡 72GB / 1.8TB/s / FP8 ~436 TFLOPS；8 板合计 1152GB），以 `mx-smi` 为准
- **模型**：DeepSeek-V4.1-Flash-1214；原生精度 MXFP4 experts + FP8 其余层（约 511GB / 48 shards）；权重路径 `$MODEL_ROOT/deepseek-ai/DeepSeek-V4.1-Flash-1214/`
- **软件栈**：MXMACA + vLLM-metax 0.27.0（MACA / PyTorch 2.10 / Python 3.12）；镜像 tag/digest、主机、账号等只在本地私有记录
- **同步**：工作流 = 本地 commit/push → `remote_sync.py push-repo` 推服务器；产物 `pull-dir` 拉回。不要提交任何私有环境信息。
- **当前状态（2026-12-24）**：准备工作完成，等待上机。**尚无 GPU 实测数据**。

## 2. 首轮上机要做什么

1. 读 `docs/00_plan.md` 与 `docs/01_environment.md`；本地私有笔记里有实际 host/账号/路径/镜像信息（不入库）。
2. 连接与启动（在本地仓库根目录；凭据只放环境变量）：
   ```powershell
   $env:REMOTE_HOST="<host>"; $env:REMOTE_USER="<user>"; $env:REMOTE_PASSWORD="<password>"
   python scripts/remote_sync.py check
   python scripts/remote_sync.py push-repo --remote <workspace>/c600-inference-anatomy
   python scripts/remote_sync.py exec --cmd "bash <workspace>/c600-inference-anatomy/scripts/start_container.sh"
   ```
3. 在容器内运行 `bash scripts/env_report.sh`（原始输出只保存在本地私有文件/不提交；公开记录只写脱敏后的环境事实）并补全 `docs/01_environment.md`：
   - `mx-smi`：真实 GPU 型号、数量、显存、频率/功耗；
   - 镜像 digest、MACA / 驱动 / Python / torch / vLLM-metax 版本（公开时脱敏路径）；
   - import 路径（确认 import 的是哪个 vllm）；
   - 可用 DeepSeek 权重版本/精度/大小/tokenizer；
   - 工作目录与磁盘布局（公开文档用占位符）。
4. 在确认环境前不要直接报性能结论；先完成 G0。

## 3. 实验纪律（硬约束）

- **每次 GPU 运行前记录**：日期、镜像 digest、MACA 版本、`git rev-parse HEAD`、`git status --porcelain`、关键文件 sha256、`mx-smi` 空闲状态。
- **性能结论只用 no-prof 数据**；profiler（mcProfiler / mcTracer / framework profiler）只用于定位瓶颈，不与性能验收混用。
- **单变量**：每轮只改一个因素；保持基线冻结；改动可回滚。
- **A/B 交替**（ABBA）+ 多次重复（建议 ≥3–5 次），记录中位数与尾部指标（p90/p99），固定随机种子。
- **正确性先行**：量化、kernel、调度改动都要做输出对拍/精度检查；正确性不过的结果不进入性能结论。
- **只操作自己的进程/容器**；不 kill 别人的进程；不清理全局资源；结束释放自己的 server 和端口。
- **不把 profiler 数字当性能验收**；不把单算子加速直接当端到端结论；端到端变慢要做同 step 时间账本分解。
- **不编数据**：未跑过的实验写 `planned / TBD`；失败或负结果也记录（含原因）。
- 大文件（profiler trace、权重、日志、压测原始输出）不入库；入库只放脚本、配置、汇总表与可复现命令。
- **隐私与脱敏**：提交前确认 `git diff --cached` 不含主机/IP、账号、密码、内部镜像地址、平台名、私有路径等；公开输出统一用占位符或相对路径。

## 4. 记录位置

- 计划与验收：`docs/00_plan.md`
- 环境事实（脱敏）：`docs/01_environment.md`；原始输出不入库（`docs/env/*.txt` gitignored）
- 每次实验：`experiments/NNN_<slug>.md`（模板 `experiments/000_template.md`）
- 实验流水/踩坑：`docs/notes/YYYY-MM-DD*.md`
- 阶段性结论：`docs/findings/`
- 结果汇总：`results/`、README 结果表（仅填已验证数据，带口径与 commit）
- 算子尝试：`kernels/`（P4 触发后才启用）
- 私有本地信息：`private/`（gitignored，永不推送）

## 5. 工作流

- 先读 `README.md` + `docs/00_plan.md` + 最近一篇 `docs/notes/`；
- 一个实验/一个假设 = 一份 `experiments/NNN_*.md`；
- 改动通过 git commit 记录，commit message 用 `exp:` / `feat:` / `docs:` / `fix:` 前缀；
- 上机前先确认机器状态（`mx-smi` / 使用约定），不知道就问用户；
- 遇到需要删除文件、改共享环境、长时间占用机器、提交上游 PR：先向用户确认。

## 6. 资源与参考

- 参考项目与方法论见 `docs/references.md`。
- 上游官方仓库：`MetaX-MACA/vLLM-metax`、`MetaX-MACA/sglang`、`MetaX-MACA/mcoplib`、`MetaX-MACA/FlashMLA`、`MetaX-MACA/TileOPs-Metax`。
- 待确认问题见 `docs/01_environment.md` 的 “上机时待确认问题”。
