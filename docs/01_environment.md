# 环境记录（G0，脱敏公开版）

> 每次上机/换镜像后更新本页。所有字段必须有实机证据（命令 + 输出）。
> 公开记录只写脱敏事实（不写主机/IP/账号/内部镜像地址/私有路径）；原始输出保留在本地，不入库。
> 最近更新：2026-12-24（准备阶段）

## 1. 已知信息（待上机核实）

| 字段 | 值 | 状态 |
|---|---|---|
| 机器 | 自有 MetaX C600 单机（独立使用） | 已知 |
| 目标 GPU | 预期 8 板 / 16 逻辑卡（每逻辑卡 72GB） | 待 `mx-smi` 核实 |
| 软件栈 | MXMACA + vLLM-metax 0.27.0（MACA / PyTorch 2.10 / Python 3.12） | 待核实 |
| 镜像 digest | TBD（本地记录，不公开；公开只写脱敏标识） | 待确认 |
| 容器名 | `c600-anatomy`（`scripts/start_container.sh`） | 约定 |
| 权重根目录 | `$MODEL_ROOT`（本地定义，不入库） | 待确认 |
| 仓库 commit | 上机时填写 `git rev-parse HEAD` | TBD |
| 目标模型 | **DeepSeek-V4.1-Flash-1214**（备选 1017 / FP8 变体） | 已建议，待权重核实 |
| 权重路径 | `$MODEL_ROOT/deepseek-ai/DeepSeek-V4.1-Flash-1214/` | 待核实 |
| 权重精度 | 原生 MXFP4 experts + FP8 其余层（~511GB，48 shards） | 公开口径，待 `config.json` 核实 |
| 运行框架 | vLLM-metax（`DeepseekV4ForCausalLM` / MXFP4 MoE 路径） | 待 import 核实 |

## 2. 环境采集流程

### 2.1 本地推送 + 启动容器（在本地仓库根目录执行）

```powershell
# 凭据只放当前进程环境变量（或先 install-key）
$env:REMOTE_HOST="<host>"; $env:REMOTE_USER="<user>"; $env:REMOTE_PASSWORD="<password>"

python scripts/remote_sync.py push-repo --remote <workspace>/c600-inference-anatomy
python scripts/remote_sync.py exec --cmd "bash <workspace>/c600-inference-anatomy/scripts/start_container.sh"
```

### 2.2 容器内采集（通过本地 SSH 代理执行）

```powershell
python scripts/remote_sync.py exec --cmd "docker exec -w <workspace>/c600-inference-anatomy c600-anatomy bash -lc 'bash scripts/env_report.sh | tee docs/env/$(date +%Y%m%d)_env.txt'"
```

`docs/env/*.txt` 已在 `.gitignore` 中（原始输出含主机名/路径，不入库）；把脱敏后的关键事实填回本页。

### 2.3 直接进入容器交互（可选）

```powershell
python scripts/remote_sync.py exec --cmd "docker exec -it -w <workspace>/c600-inference-anatomy c600-anatomy bash"
```

## 3. G0 检查清单

### 3.1 硬件
- [ ] `mx-smi`：型号、逻辑卡数（预期 16）、显存、频率、功耗
- [ ] 拓扑/互联信息（板内双芯、跨板通讯方式）
- [ ] 宿主机信息：CPU/内存/磁盘、权重目录挂载与剩余空间

### 3.2 软件栈
- [ ] 镜像 digest（本地记录）
- [ ] MACA 版本与路径（`/opt/maca`、`mxcc --version`、环境变量）
- [ ] Python / PyTorch / vLLM-metax / mcOpLib / TileLang 版本
- [ ] `import vllm, vllm_metax` 确认来源路径与 sha256（脱敏记录）
- [ ] profile/trace 工具：mcProfiler / mcTracer（命令与用法）

### 3.3 模型与权重
- [ ] 实际权重目录（`ls -d $MODEL_ROOT/deepseek-ai/*` 或 `find $MODEL_ROOT -maxdepth 4 -name config.json`）
- [ ] 模型精确名称/版本、参数规模、架构（`architectures` / `model_type`）
- [ ] `config.json` 关键字段：`num_hidden_layers`、`n_routed_experts`、`num_experts_per_tok`、`expert_dtype`、`quantization_config`、`max_position_embeddings`
- [ ] 分片数量、总大小、tokenizer 路径；`config.json` sha256
- [ ] 磁盘剩余空间

### 3.4 运行约定
- [ ] 端口使用（vLLM server 等）；容器/进程只用自己的
- [ ] 机器使用窗口；结束时的清理步骤

## 4. 首次跑通记录（待填）

- 启动 vLLM 命令：`TBD`
- 最小请求：`TBD`
- 输出校验方式与结果：`TBD`

## 5. 上机时待确认问题

1. 实际卡数/型号：是否 8 板 / 16 逻辑卡？每逻辑卡显存是否 72GB？
2. DeepSeek 权重实际路径/版本/精度；1214 是否存在？是否有 1017 / Base FP8 变体？
3. vLLM-metax 0.27.0 是否能直接加载 `DeepseekV4ForCausalLM` + MXFP4 experts？需要哪些 env/参数？
4. 支持哪些并行/特性：TP/EP/DP/PP、DSA sparse attention backend、chunked prefill、prefix cache、Graph、MTP？对应 env 是什么？
5. mcProfiler/mcTracer 的调用方式与在 vLLM 中抓 trace 的方式？
6. 模型目录只读挂载是否影响加载？
