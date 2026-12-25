# c600-inference-anatomy

> 自建 MetaX C600（8 板 / 16 逻辑卡）上 **DeepSeek-V4.1-Flash** 推理的**系统/模型性能解剖**，以及从真实瓶颈出发的算子优化尝试。
>
> 当前状态：**准备阶段（2026-12-24）**，尚未开始 GPU 实测。所有结果将在上机后按 [实验规范](docs/00_plan.md) 逐步补充。

## 目标

1. 先建立 **C600 的实测性能地基**：HBM 有效带宽、BF16/FP8 GEMM 可达算力、MCCL 通信、kernel launch / Graph 开销、roofline。
2. 在 16 逻辑卡 C600 + vLLM-metax 上跑 **DeepSeek-V4.1-Flash-1214**，做**端到端 + 逐层时间归因**：
   - prefill / decode、TTFT / TPOT / 吞吐；
   - DSA/MLA 稀疏 attention、indexer、MoE router + MXFP4/FP8 grouped GEMM、all-reduce、KV cache、调度开销各占多少；
   - 对照实测 roofline，解释「离理论上限还差多少、差在哪」。
3. 如果抓到明确、可复现的算子瓶颈，再进行算子优化尝试（TileLang / mcTriton / mcOpLib），并尽量向上游提 PR 或带复现的 issue。

## 目标环境（上机后逐项核实）

| 项目 | 预期 / 说明 |
|---|---|
| 硬件 | 自有 MetaX C600 机器，预期 8 板 / 16 逻辑卡（每逻辑卡 72GB；实机以 `mx-smi` 为准） |
| 逻辑卡规格（参考，待实测） | 72GiB HBM3e / 1.8 TB/s / FP8 ~436 TFLOPS / BF16 ~218 TFLOPS |
| 8 板合计（参考） | 1152GB / 28.8 TB/s / FP8 ~6.98 PFLOPS / BF16 ~3.49 PFLOPS |
| 软件栈 | MXMACA + vLLM-metax 0.27.0（MACA / PyTorch 2.10 / Python 3.12）；镜像 tag/digest 记录在本地，不公开 |
| 容器 | `c600-anatomy`（`sleep infinity` 常驻，实验用 `docker exec`） |
| 目标模型 | **DeepSeek-V4.1-Flash-1214**（`DeepseekV41ForCausalLM`；备选同架构 1017；镜像已支持 `DeepseekV4ForCausalLM` 的 V4-Flash-Base 可作 P2 备选） |
| 权重精度 | 官方原生：**MXFP4 routed experts + FP8 其余层**，约 511GB / 48 safetensors shards |
| 权重路径 | `$MODEL_ROOT/DeepSeek/DeepSeek-V4.1-Flash-1214/`（`MODEL_ROOT` 为本地权重目录，不写进仓库） |
| 运行框架 | 镜像内 vLLM-metax（`DeepseekV4ForCausalLM` / MXFP4 MoE 路径；实测为准） |

## 计划路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 仓库、计划、环境记录模板、上机脚本准备 | ✅ 2026-12-24 |
| P1 | 上机 + G0 环境确认 | ✅ 2026-12-24（环境已采集；V4.1 加载被镜像 0.27.0 架构支持阻塞，见 `experiments/001_env_g0.md`） |
| P2 | `c600-perf-atlas`：带宽 / GEMM / attention / MoE / MCCL / launch 微基准 + 实测 roofline | 待开始 |
| P3 | `DeepSeek-V4.1-Flash anatomy`：端到端基线、瓶颈归因、配置扫描 | 待开始 |
| P4 | 算子向尝试（若 P3 发现明确瓶颈）：TileLang / mcTriton kernel，对比 mcOpLib，尝试上游 | 条件触发 |

详细计划见 [docs/00_plan.md](docs/00_plan.md)，环境记录见 [docs/01_environment.md](docs/01_environment.md)，参考资料见 [docs/references.md](docs/references.md)。

## 连接、容器与同步

```powershell
# 1. 本地：提交并推送
git add -A; git commit -m "..."; git push origin main

# 2. 本地：配置远程（凭据只放环境变量，不写进仓库）
$env:REMOTE_HOST="<host>"; $env:REMOTE_USER="<user>"; $env:REMOTE_PASSWORD="<password>"

# 3. 推送当前仓库快照到服务器
python scripts/remote_sync.py push-repo --remote <workspace>/c600-inference-anatomy

# 4. 服务器上启动自己的容器
python scripts/remote_sync.py exec --cmd "bash <workspace>/c600-inference-anatomy/scripts/start_container.sh"

# 5. 容器内采集环境（G0）
python scripts/remote_sync.py exec --cmd "docker exec -w <workspace>/c600-inference-anatomy c600-anatomy bash -lc 'bash scripts/env_report.sh > /tmp/env_report.txt && cat /tmp/env_report.txt'"
```

约定：

- 机器为独立自用，但仍只操作自己的容器/进程。
- `scripts/remote_sync.py` 不保存任何主机/账号/密码；通过 `REMOTE_*` 环境变量或参数传入。
- 实际镜像 tag/digest、主机地址、账号、本地路径等只记录在本地私有文件，不提交到仓库。

## 仓库结构

```
c600-inference-anatomy/
├─ README.md
├─ AGENTS.md                  # 项目内 agent 工作约定
├─ docs/
│  ├─ 00_plan.md              # 研究计划、模型选择、实验规范、验收标准
│  ├─ 01_environment.md       # 环境记录（G0，脱敏）
│  ├─ references.md           # 对标项目与资料
│  ├─ env/                    # 上机环境输出（原始文件本地保留，不入库）
│  ├─ notes/                  # 实验流水/踩坑记录
│  └─ findings/               # 结论沉淀
├─ experiments/               # 每次实验一份记录（编号模板）
├─ bench/                     # 基准、压测脚本与配置
├─ kernels/                   # 算子尝试（P4）
├─ scripts/
│  ├─ env_report.sh           # 上机环境采集（容器内执行）
│  ├─ remote_sync.py          # 本地↔服务器 SSH 推送/执行/回传（不保存凭据）
│  └─ start_container.sh      # 服务器上启动本项目容器
└─ results/                   # 结果汇总与原始数据（大文件不入库）
```

## 实验结果

> 尚未上机，暂无结果。上机后每项结论必须附：日期、commit、硬件/环境、case、口径（no-prof / prof）、原始数据路径。

- 2026-12-24：首次上机完成 G0 环境采集（16×C600-A，72GiB/卡；vLLM-metax 0.27.0 / MACA 3.10.0.15）。**当前阻塞**：镜像仅支持 `DeepseekV4ForCausalLM`，不支持 `DeepseekV41ForCausalLM`，V4.1 模型尚未加载；详见 [experiments/001_env_g0.md](experiments/001_env_g0.md)。
- 2026-12-24 晚：换用 0.33.0 镜像（已验证支持 `DeepseekV41ForCausalLM`）后，V4.1-Flash-1214 在 TP8 空闲卡上加载 shards 100% 后卡在权重后处理 46 分钟未 ready；同期 8–16 卡被其他任务占用；无性能数字。详见 [experiments/002_night_v41_load_blocker.md](experiments/002_night_v41_load_blocker.md)。
- 2026-12-25 上午（16 卡空闲）：V4.1 TP16 因 Engram 24 heads 不可整除失败，TP8 可让模型加载并走到 KV/graph 阶段（需容器内绕过 sparse_swa 导入、KV int8 选择、deep_gemm 参数 3 处兼容）；最终阻塞于 MXFP4 MoE MCTLASS 路径（kernel_m=0 / token_ids=None / OOM），fallback V4-Flash-DSpark 亦在 `moe_align_block_size` OOM；无性能数字。详见 [experiments/003_v41_bringup_20261225.md](experiments/003_v41_bringup_20261225.md)。
- 2026-12-25 下午（成熟小模型先跑通）：`DeepSeek-V2-Lite-Chat`（BF16 29.26 GiB，27 层，64 routed experts top-6）在 0.33.0 镜像单卡 TP1 **零补丁**跑通 MLA + TRITON unquantized MoE，KV 1,032,000 tokens。no-prof 初步基线：c=1 decode ~9.1 ms/token（输出 105 tok/s），c=16 聚合 559 tok/s；TTFT 512→32k 为 38→2023 ms。torch profiler（仅定位）显示 decode 主导 kernel 时间为 MoE grouped GEMM 36% + dense GEMV 36%，MoE routing 8.8%，attention 6.6%。详见 [experiments/004_v2lite_tp1.md](experiments/004_v2lite_tp1.md)。
- 2026-12-25 下午（V4 FP8 路径验证）：`DSpark`/`V4-Flash`/`0731` 都是 `expert_dtype=fp4`（与 V4.1 同样卡 MXFP4 MoE）；`V4-Flash-Base`（274.5 GiB）和 4 层验证模型 `V4-Flash-Base-L4`（34.7 GiB）是 `expert_dtype=fp8`。L4 在 TP1 上加 `VLLM_METAX_SUPPORTS_FP8=1` + `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0` **零代码补丁**启动并成功返回请求（仅功能，不作性能结论）；完整 Base 待跑。详见 [experiments/005_v4_fp8_bringup_l4.md](experiments/005_v4_fp8_bringup_l4.md)。
- 2026-12-25 下午（完整 V4-Flash-Base TP8）：同 env 零补丁跑通完整 274.5 GiB 模型；启动 26.6 min，34.91 GiB/卡，KV 33,408 tokens。首轮 no-prof：i64/o16 c1 热后 TTFT 767 ms、TPOT 521 ms（约 1.86 tok/s），c8 10.97 tok/s；TTFT 512→8000 为 1.70→13.0 s。诊断 trace 显示 dense FP8 MCTLASS blockwise GEMM 占 kernel 时间 83.1%，Triton FP8 MoE 8.6%，sparse MLA/attention 仅 0.3%；当前最慢环节是 dense FP8 GEMM（及默认 MoE config），性能仍远未调优。详见 [experiments/006_v4_base_tp8.md](experiments/006_v4_base_tp8.md)。
- 2026-12-25 下午（P0 正确性门禁）：`experiments/007_p0_correctness.md` — conditional pass。单流 repeat/prefix cache bitwise 一致；dense FP8 kernel rel L2 1.66e-3（BF16 舍入下限），Triton FP8 MoE cosine≥0.99969；并发 batch 存在 logprob 漂移（≤0.22，1/5 near-tie 翻转）记为 caveat；BF16 全模型 golden（544 GiB/TP16）延后。后续路线见 [docs/todo.md](docs/todo.md)（P0–P5）。

## 模型选择（摘要）

选择 **DeepSeek-V4.1-Flash-1214**：

- 公开规格约 284B 总参 / 13B 激活 MoE、1M 上下文；MIT；约 511GB 原生权重（MXFP4 experts + FP8 其余层），16×72GB 放得下且留约 640GB 给 KV/workspace；
- 架构包含 DSA 稀疏 attention、indexer、token compression、MoE 等，在 C600 上既有系统课题也有算子课题；
- 镜像对应 vLLM-metax 已有 `DeepseekV4ForCausalLM` / MoE / `deepseek_v4_fp8` 相关代码路径（上机核实）；
- 若 1214 权重缺失或加载失败，备选同一架构的 `1017` 或带 `expert_dtype=fp8` 的 FP8 变体（详见计划文档）。

## 参考项目

- [sm90-h20-llm-perf-cookbook](https://github.com/LeNeLeNeWo/sm90-h20-llm-perf-cookbook)：H20 roofline + ABBAAB 测速规范 + 上游 PR 研究（方法论模板）
- [H20-LLM-Cookbook](https://github.com/CarrotSwordsman/H20-LLM-Cookbook)：Triton fused-MoE 调参
- [warp_decode](https://github.com/ZelinMa557/warp_decode)：Hopper/H20 MoE kernel
- [awesome-metax](https://github.com/stlin256/awesome-metax)：MetaX 生态资源清单
- [vLLM-metax](https://github.com/MetaX-MACA/vLLM-metax) / [sglang](https://github.com/MetaX-MACA/sglang) / [mcoplib](https://github.com/MetaX-MACA/mcoplib) / [FlashMLA](https://github.com/MetaX-MACA/FlashMLA)
- [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)：目标模型权重/模型卡

## 说明

- 本仓库只包含公开模型、公开数据与可复现实验记录；不包含内部工作区信息、私有路径、凭据或未公开权重。
- 硬件公开参数与模型公开规格仅作参考，所有结论以实机测量与实机 `config.json` 为准。
