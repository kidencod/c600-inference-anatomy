# 环境记录（G0，脱敏公开版）

> 每次上机/换镜像后更新本页。所有字段必须有实机证据（命令 + 输出）。
> 公开记录只写脱敏事实（不写主机/IP/账号/内部镜像地址/私有路径）；原始输出保留在本地，不入库。
> 最近更新：2026-12-24 上机实测（脱敏版）

## 1. 已知信息（待上机核实）

| 字段 | 值 | 状态 |
|---|---|---|
| 机器 | 自有 MetaX C600 单机（独立使用） | 已核实 |
| 目标 GPU | **16 × MetaX C600-A**（每卡 73728 MiB / 72GiB） | 已核实 |
| 软件栈 | 容器内 MACA 3.10.0.15；Python 3.12.11；torch 2.10.0+metax3.10.0.4.exp；vLLM 0.27.1.dev6；vLLM-metax 0.27.0 (d20261202) | 已核实 |
| 镜像 digest | `sha256:e77ed58d4e9af610906f4e1e036ab40ecf1173aa270c84a15ff5cf6c9f1eb230`（镜像仓库地址不公开） | 已核实 |
| 容器名 | `c600-anatomy`（`scripts/start_container.sh`） | 已跑通 |
| 权重根目录 | `$MODEL_ROOT`（本地定义，不入库） | 待确认 |
| 仓库 commit | 上机时填写 `git rev-parse HEAD` | TBD |
| 目标模型 | **DeepSeek-V4.1-Flash-1214**（`DeepseekV41ForCausalLM`，40 层 / hidden 5120 / 384 experts top-6 / 1M 上下文；备选 1017 / V4-Flash-Base） | 权重已在实机核实 |
| 权重路径 | `$MODEL_ROOT/DeepSeek/DeepSeek-V4.1-Flash-1214/`（476G，48 shards） | 已核实 |
| 权重精度 | 原生 MXFP4 experts + FP8 其余层（~511GB，48 shards） | 公开口径，待 `config.json` 核实 |
| 运行框架 | vLLM-metax 0.27.0 (d20261202)（**仅见 DeepseekV4ForCausalLM，未见 V41 支持**） | 已核实（阻塞点） |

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


## 6. 2026-12-24 首次上机实测记录

- 实机 GPU：16 × MetaX C600-A，72GiB/卡。
- 容器内 CPU/内存：255 核 / 2.2TiB；`torch.cuda.is_available()=True`，device_count=16，device_name=`MetaX C600-A`。
- 容器软件：MACA 3.10.0.15、torch 2.10.0+metax3.10.0.4.exp、vLLM 0.27.1.dev6、vLLM-metax 0.27.0 (d20261202)、triton 3.6.0+metax、tilelang 0.1.12+maca、mcoplib 0.4.16。
- 权重：`$MODEL_ROOT/DeepSeek/DeepSeek-V4.1-Flash-1214/`（476G / 48 shards）；`config.json` 架构 `DeepseekV41ForCausalLM`，`model_type=deepseek_v41`，FP8 block 32×32 + `expert_dtype=fp4`；40 层 / hidden 5120 / 384 routed experts (top-6 + 1 shared) / 1M 上下文 / nextn=3 / 多模态 vision。
- **阻塞**：镜像 vLLM-metax 为 2026-12-02 构建，注册表与源码中只有 `DeepseekV4ForCausalLM`，无 `DeepseekV41ForCausalLM`；V4.1 模型加载不可用。
- 容器启动修正：镜像 Entrypoint 为 `["/bin/bash","-c"]`，需用 `--entrypoint /bin/bash ... -c "sleep infinity"` 启动常驻容器（脚本已修复）。
- 原始 `env_report` 输出保存在本地私有目录，不入库。
- 镜像拉取：15.2GB，约 9MB/s，耗时 30+ 分钟；下次请提前拉取候选新镜像（0.33.0 系列 rc4 构建，2026-12-24 构建，约 16.5GB）。
- 备注：容器内 `git` 因属主不同报 dubious ownership，可用 `git config --global --add safe.directory <repo>` 或宿主机属主运行。


## 7. 2026-12-24 夜间机时更新（0.33.0 镜像）

- 新镜像（0.33.0 系列，2026-12-24 构建；manifest `sha256:7db72826c9ce...`，image id `sha256:03fd03fe2f10...`）已验证支持 `DeepseekV41ForCausalLM`（`vllm/models/deepseek_v41` + `vllm_metax/models/deepseek_v41`）；`vllm_metax 0.33.0+gbd6de0.d20261223`。
- 需要 `VLLM_METAX_SUPPORTS_FP8=1` 才能通过 FP8 量化的 device capability 检查（C600-A 报告 capability 8.6；镜像默认阈值为 >=8.9）。
- `DeepSeek-V4.1-Flash-1214`（475.25 GiB / 48 shards）在 8 个空闲逻辑卡上 TP8 加载：shards 100% 于 2m12s 完成，之后权重后处理 >46 分钟无新日志/未 ready（worker PSS 约 59.7GiB/进程，GPU 显存停在 ~40.68GiB/卡）；终止。详见 `experiments/002_night_v41_load_blocker.md`。
- 该时段节点上存在其他任务占用 GPU（20:10 占 8 逻辑卡，21:00 占满 16 卡，均为 `sglang::schedul`），本任务未触碰；安装包和容器环境采集成功（`docs/env/20261224_2_env.txt` 本地私有，不入库）。


## 8. 2026-12-25 上午（16 卡空闲）

- 节点 16×C600-A 全部空闲，重新启动 0.33.0 镜像容器。
- V4.1 在 TP16 失败（`Engram sharding leaves ranks without hash heads: 24 heads over 16 shards`）；TP8 可用（24/8）。
- 容器内依次绕过：上游 sparse_swa 导入、KV dtype 自动选择 int8、deep_gemm `clean_logits` 关键字不匹配；到达 graph capture/KV warmup。
- 最终阻塞于 MXFP4 MoE：MCTLASS `cutlass_moe_mm_mxfp4_w4a16_get_kernel_m` 返回 0（assert）或关闭 env 后 `token_ids=None`；跳过 override 则 `moe_align_block_size` 试图分配 ~1.7TiB（sorted_ids 长度异常）。`DeepSeek-V4-Flash-DSpark`（155.43 GiB）冷加载约 30 分钟后同样在 `moe_align_block_size` OOM（尝试分配 1009 GiB）。无推理输出/性能数字。详见 `experiments/003_v41_bringup_20261225.md`。
