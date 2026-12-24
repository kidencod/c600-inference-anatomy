# 研究计划：C600 上 DeepSeek-V4.1-Flash 推理性能解剖

更新：2026-12-24（准备阶段；模型与接入方式已定）

## 1. 模型选择与精度（已定）

### 1.1 主模型：`deepseek-ai/DeepSeek-V4.1-Flash-1214`

- **权重路径**：`$MODEL_ROOT/deepseek-ai/DeepSeek-V4.1-Flash-1214/`（`MODEL_ROOT` 为本地权重根目录，实际值只记录在本地私有文件；上机先核实 `config.json` 与分片）。
  - 若实际目录为 `DeepSeek-V4.1-Flash-1017` 或 `DeepSeek-V4.1-Flash`（未带日期），同为 V4.1-Flash 架构，可退用，但必须记录精确目录名、`config.json` 与权重清单。
- **权重精度**：保持官方原生格式 **MXFP4 routed experts + FP8 其余层**（公开口径约 511GB，48 safetensors shards）。不自行转 BF16。
  - 如手头有 `expert_dtype=fp8` 的 Base/FP8 变体，可作为对照实验（vLLM-metax 实现中两者 scale dtype / MoE 路径不同），但不作为首轮主配置。
- **公开规格（待实机 `config.json` 核实）**：MoE 约 284B 总参 / 13B 激活；1M 上下文（最大输出 384K）；DSA 稀疏 attention + token compression；MIT 许可。
- **为什么选它**：
  1. **放得下、留得开**：~511GB 权重在 16×72GB=1152GB 上剩约 640GB 给 KV cache / 激活 / workspace，能做长上下文与并发扫描；比 671B FP8 级模型更从容。
  2. **当前代架构**：DSA 稀疏 attention、indexer、token compression、MoE（FP4/FP8）都在模型里，对应 C600 的 FP8 算力与显存；既有系统（调度/KV/通信）课题，也有算子（indexer、稀疏 attention、MoE GEMM）课题。
  3. **框架路径存在**：vLLM 与 vLLM-metax 源码中已注册 `DeepseekV4ForCausalLM` / `DeepSeekV4MTPModel`，有 DeepSeek V4 的 MetaX 实现（MetaX 上 attention KV 用 bf16、indexer 用 int8 等与上游不同），支持 `expert_dtype=fp4`（Flash）与 `fp8`（Flash-Base）；上机用 import/inspect 核实镜像内版本。
  4. **生态参照多**：模型在 HF/ModelScope 公开、vLLM 有 serving recipe，且已有 8×H20 部署参考，便于与 NVIDIA 侧结论对照。

### 1.2 备选 / 回退顺序

1. 镜像中 vLLM-metax 能加载 V4.1-Flash-1214 → 直接用（首选）。
2. 1214 权重缺失/加载失败，但 1017 存在 → 用 1017（记录差异）。
3. 只有 `expert_dtype=fp8` 变体（Flash-Base 类）→ 用 FP8 变体，确认 KV/attention 路径。
4. 若上述都不可用/显存不足（例如实际只有 8 个逻辑卡，511GB 权重仅剩约 65GB）→ 先停下来汇报实测卡数和显存，再决定（不临时改大模型）。

### 1.3 精度与对照原则

- 主实验：原生 MXFP4 experts + FP8；关注 C600 上 FP4/FP8 路径是否真正走到高效 kernel（还是 fallback/解量化开销）。
- 若需精度基线：优先用原生权重 + 固定 probe 对比输出 token；不把未验证的量化转换结果拿来当性能基线。
- 每轮记录：模型目录、`config.json` sha256、权重分片清单、量化配置（`expert_dtype` / `quantization_config` / `moe_quant_algo` 等）。

## 2. 硬件与环境（预期，待实机核实）

| 维度 | 预期值 | 说明 |
|---|---:|---|
| 机器 | 自有 MetaX C600 单机 | GPU 型号/卡数以 `mx-smi` 为准 |
| GPU | 8 板 / 16 逻辑卡 | 上机复核；若只有 8 逻辑卡需重估显存预算 |
| 每逻辑卡显存/带宽 | 72GiB / 1.8 TB/s | 144GB / 3.6 TB/s 板对半 |
| 每逻辑卡算力 | FP8 ~436 / BF16 ~218 TFLOPS | 公开口径；roofline 以实测为准 |
| 总显存/带宽 | 1152GB / 28.8 TB/s | 16 逻辑卡合计 |
| 软件栈 | MXMACA + vLLM-metax 0.27.0（MACA / torch 2.10 / py 3.12） | 实际镜像 tag/digest 本地记录，不公开 |
| 接入 | 本地 SSH → 宿主机 → docker 容器 | 容器 `c600-anatomy` |
| 同步 | 本地 commit/push → SSH 推服务器 | 见 `scripts/remote_sync.py` |

C600 逻辑卡 roofline 拐点约：BF16 ~121 FLOP/byte，FP8 ~242 FLOP/byte。相对 H20（约 37/74）算力富余得多，重点偏向 **compute-bound 的 prefill、MoE/attention kernel 效率、FP8 路径与框架成熟度**，而不是只看 decode 带宽。

## 3. 阶段与验收

### P0 准备（2026-12-24，已完成）

- [x] 建仓库、计划、环境模板、实验模板、`env_report.sh`、`remote_sync.py`、`start_container.sh`
- [x] 模型/精度/权重路径策略与参考项目调研

### P1 上机与 G0 环境确认

**目标**：确认在什么环境上测什么，能跑通最小推理。

- [ ] 核实实例连接信息（host/账号/密码或密钥；只放本地环境变量）
- [ ] 记录主机信息：`hostname`、核数、内存、磁盘、工作目录、权重根目录（公开记录脱敏）
- [ ] `mx-smi`：实际 GPU 型号、逻辑卡数（预期 16）、显存、频率、功耗
- [ ] 记录镜像 digest、MACA/驱动版本、Python/torch/vLLM-metax 版本与 import 路径
- [ ] 确认 DeepSeek 权重目录真实路径/版本；检查 `config.json`：架构、层数、专家数、`expert_dtype`、量化配置、上下文长度
- [ ] 启动容器（`scripts/start_container.sh`）并在容器内运行 `scripts/env_report.sh`（原始输出本地保留，不入库）
- [ ] 跑通最小加载 + 单条/短 batch 推理，确认输出正常（不调性能）
- [ ] 记录 `experiments/001_env_g0.md`；填完 `docs/01_environment.md`（脱敏）

**G0 通过标准**：版本/权重/路径均有实机证据；能够复现一条正确输出；记录可回溯。

### P2 性能地基：`c600-perf-atlas`

**目标**：知道 C600 上各种操作的真实天花板，用于解释 P3。

- [ ] HBM copy / triad / reduce 有效带宽（GB/s）
- [ ] BF16 / FP8 GEMM 可达 TFLOPS：覆盖 decode 小 batch（M=1,4,16,64,256）与 prefill 常见 shape；对比 mcBLAS/mcOpLib 与 roofline
- [ ] Attention（prefill / decode / 稀疏 MLA 配置不同 seq len）
- [ ] MoE grouped GEMM（MXFP4 / FP8 / BF16，如可单独调用）
- [ ] MCCL：p2p / all-reduce 带宽与延迟（16 逻辑卡 / 8 板拓扑）
- [ ] kernel launch 开销、Graph capture 收益（确认 MACA/vLLM-metax 下支持形态）
- [ ] 汇总：实测 roofline 表 + 图 + 原始 JSON/CSV（`results/atlas/`）

**验收**：每个微基准有脚本、参数、≥5 次重复、中位数与离散度；口径（no-prof/prof）明确。

### P3 核心：DeepSeek-V4.1-Flash 推理解剖

**目标**：在 16 卡 C600 上跑出可信基线，并把时间花到哪说清楚。

- [ ] 模型加载与基线：vLLM-metax（必要时确认是否/如何使用 SGLang 对照），支持精度、TP/EP/DP/PP 拓扑组合
- [ ] 基线指标：TTFT、TPOT、单请求 tok/s、总吞吐 tok/s、KV/显存占用
- [ ] 扫描（一次只改一个变量）：
  - batch/并发（1,4,8,16,32,...）与输入长度（短/中/长，视显存可到 128K-1M）
  - 并行拓扑（TP/EP/DP，8 逻辑卡/16 逻辑卡，跨板/同板）
  - 调度开关：chunked prefill、prefix cache、Graph、MTP/投机解码（若支持）
  - KV cache 精度/布局（MetaX 路径 bf16/int8 等）
- [ ] Profiling（只用于定位）：
  - prefill step 账本：稀疏 MLA/DSA attention、indexer、MoE gate/router/sort/GEMM、通信、KV
  - decode step 账本：权重读取（MXFP4/FP8 解量化与 GEMM）、attention/indexer、MoE、all-reduce、调度
  - 工具：vLLM profiler / mcProfiler / mcTracer（按镜像实际支持）；记录 graphed vs eager
- [ ] 对照 P2 roofline 解释差距：kernel 效率、并行策略、通信、调度还是访存
- [ ] 产出：`experiments/NNN_*.md`、`docs/findings/` 报告、可复现 config/命令

**验收**：
- 性能数字为 no-prof、≥3 次重复、带 commit/环境/case；
- ≥2 条有证据的瓶颈结论（含负结果/踩坑）；
- ≥1 个可复现的优化或配置建议（有 before/after）。

### P4 算子向尝试（条件触发）

触发条件：P3 抓到**明确、稳定、可通过 kernel 优化**的瓶颈，且现有 mcOpLib/FlashMLA/vLLM-metax 路径可对照。

候选方向（按实际瓶颈选 1–2 个，不预先摊大饼）：

- MoE：MXFP4/FP8 expert GEMM、grouped GEMM、router/top-k/align/sort、量化解包布局
- DSA / sparse MLA attention、indexer、token compression、KV 布局
- fused RMSNorm / RoPE / SwiGLU / KV 量化等小算子
- 通信 overlap / all-reduce 融合（如适用）

**验收**：
- 正确性对拍通过；
- 单算子 no-prof before/after（≥5 次，median/p90）+ roofline/计数器解释；
- 端到端 A/B（ABBA，≥3 次），明确“单算子收益 → 端到端收益”是否成立；
- 代码在 `kernels/`，尽量向上游 `MetaX-MACA/TileOPs-Metax` / `mcoplib` / `vLLM-metax` 提 PR/issue。

## 4. 实验规范（通用）

1. **版本锁定**：镜像 digest、git commit、关键文件 sha256、模型路径/哈希；不一致的数据作废。
2. **no-prof vs prof 分栏**：profiling 只用于定位；验收用 no-prof。
3. **A/B 交替**：ABBA 交错；≥3 次（微基准 ≥5 次）；报 median 与 p90/p99。
4. **固定环境**：记录频率/功耗/温度；如允许实验期间锁频/锁功耗；记录是否有环境异常。
5. **单变量**：每轮只改一个变量，改动可回滚，附 patch/commit。
6. **正确性门**：对拍参考/基线，检查输出一致性；负样本必须能被拦截。
7. **端到端优先**：单算子加速 ≠ 端到端加速；变慢时按同 step 做全账本 Δ 分解。
8. **真实优先**：公开模型、公开数据、可复现命令；不编造、不挑选性汇报，负结果写清楚。

## 5. 上机时待确认

- [ ] 实际连接信息（host/端口/用户/密码或密钥，只放本地环境变量）
- [ ] 实际 GPU 型号与逻辑卡数：预期 8 板 / 16 逻辑卡（若只有 8 逻辑卡需重新评估显存预算）
- [ ] docker 可用、工作目录与权重目录权限
- [ ] DeepSeek 权重实际目录/版本/精度；是否有 1214 / 1017 / Base
- [ ] vLLM-metax 版本与 DeepSeek V4 支持情况（import 路径、量化支持、attention backend、MTP）
- [ ] MACA 工具：`mx-smi`、`mxcc`、mcProfiler/mcTracer 命令与可用性
- [ ] 端口/进程约定（只动自己的容器）

## 6. 里程碑

| 里程碑 | 预计 | 验收物 |
|---|---|---|
| M0 准备完成 | 12-24 下午 | 仓库、文档、脚本、模型方案 |
| M1 上机跑通 + G0 | 12-24 晚 | `01_environment.md` 脱敏完整、模型加载 + 输出正常 |
| M2 性能 atlas | 上机后 1–2 天 | 微基准结果表 + roofline 图 |
| M3 DeepSeek 基线 + 归因 | 上机后 3–5 天 | 实验记录 + findings 报告 + 1 条优化/配置建议 |
| M4 算子尝试（可选） | 之后 1–2 周 | kernel + 对拍 + 端到端 A/B + 上游 PR/issue |

> 时间为方向性估计，按实际软件栈成熟度调整。
