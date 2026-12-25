# 004 — DeepSeek-V2-Lite-Chat 单卡基线（TP1）

- 日期：2026-12-25 下午（13:33–13:50）
- 目的：先跑一个**成熟的小 DeepSeek 模型**，验证 C600 上 vLLM-metax 0.33.0 的 MLA+MoE 路径可端到端跑通，并建立第一组可复现的 no-prof 基线与 kernel 时间分布。
- 模型：`DeepSeek-V2-Lite-Chat`（BF16，29.26 GiB，4 shards；`DeepseekV2ForCausalLM`，27 层，hidden 2048，16 attention heads / 16 KV heads，64 routed experts、top-6，max positions 163840）
- 硬件：1× MetaX C600-A（TP1；本机 16 逻辑卡全部空闲）
- 软件：vLLM 0.33.0；vllm-metax `0.33.0+gbd6de0.d20261223`；MACA runtime 3.10.0.15；torch `2.10.0+metax3.10.0.4.exp`；mcoplib 0.4.18
- 基线 commit：`74ec3f8`
- 结果状态：**done（首轮基线；未做 ABBA 重复，数字为初步基线）**

## 1. 启动配置

没有改任何代码/镜像文件，直接使用 0.33.0 镜像启动：

```bash
vllm serve "$MODEL_ROOT/llm/DeepSeek/DeepSeek-V2-Lite-Chat" \
  --served-model-name deepseek-v2-lite \
  --host 127.0.0.1 --port 58000 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85
```

启动日志关键事实（冷 GPFS，首次加载）：

| 项 | 值 |
|---|---|
| 架构 | `DeepseekV2ForCausalLM` |
| 权重加载 | 4 shards，198.07 s（约 50 s/shard，冷 GPFS/页面缓存冷） |
| 模型显存 | 29.32 GiB |
| Attention | `FLASH_ATTN MLA prefill backend` + MetaX FlashAttention v2；KV block 64；LBNHC KV layout |
| MoE | `TRITON Unquantized MoE backend`（TritonExperts；`MoEPrepareAndFinalizeNoDPEPModular`） |
| torch.compile | 22.81 s（`Not enough SMs to use max_autotune_gemm mode` 警告，不影响运行） |
| CUDA graph | 9 s + 13/14 s，两轮 capture 成功 |
| KV cache | 29.9 GiB → **1,032,000 tokens**；32k 上下文最大并发 31.49× |
| 结果 | 无报错，`Application startup complete`；`/health` 200 |

> 说明：启动器输出里的 `Build_Maca_Version = 3.11.1.7` 是 mcoplib 构建环境版本；运行环境 MACA 为 3.10.0.15，两者兼容性检查通过。

## 2. no-prof 端到端结果

统一用 `bench/client_probe.py`（OpenAI `/v1/completions`，随机 token prompt；只取 `/health` 正常后的 no-prof 数据）。

### 2.1 Smoke

`input_len=64, output_len=16, concurrency=1, requests=1`：1/1 成功，TTFT 44.2 ms，TPOT 9.27 ms，总延迟 183 ms，输出 86.1 tok/s。

### 2.2 并发扫描（input_len=128, output_len=64）

| concurrency | requests | ok | TTFT median (ms) | TPOT median (ms) | 输出 tok/s (wall) | wall (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 8/8 | 31.3 | 9.14 | 105.2 | 4.87 |
| 2 | 8 | 8/8 | 38.9 | 12.05 | 159.3 | 3.21 |
| 4 | 8 | 8/8 | 52.0 | 15.63 | 247.2 | 2.07 |
| 8 | 16 | 16/16 | 74.7 | 20.74 | 366.9 | 2.79 |
| 16 | 32 | 32/32 | 112.9 | 27.06 | 559.4 | 3.66 |

初步观察：单请求 decode 约 9.1 ms/token（~105 tok/s 输出）；并发 16 时聚合输出吞吐 559 tok/s（约 5.3×），同时 TPOT 升到 27 ms；小 batch 下 MoE/路由与 GEMV 固定开销明显。

### 2.3 上下文扫描（concurrency=1, output_len=16）

| input_len | requests | ok | TTFT median (ms) | TPOT median (ms) | 输出 tok/s (wall) |
|---:|---:|---:|---:|---:|---:|
| 512 | 3 | 3/3 | 38.1 | 9.21 | 87.7 |
| 2,048 | 3 | 3/3 | 88.0 | 9.40 | 64.0 |
| 8,192 | 3 | 3/3 | 397.6 | 9.78 | 25.6 |
| 16,000 | 3 | 3/3 | 689.0 | 10.17 | 16.1 |
| 32,000 | 3 | 3/3 | 2022.6 | 10.90 | 6.4 |

初步观察：TTFT 在 8k/16k/32k 分别约为 0.40 s / 0.69 s / 2.02 s（32k 段斜率明显变差）；TPOT 仅从 9.2 缓升到 10.9 ms。

## 3. 诊断性 profiling（torch profiler，仅用于定位瓶颈）

在服务启动时额外加 `--profiler-config '{"profiler":"torch","torch_profiler_dir":"<absolute dir>","torch_profiler_with_stack":false}'`，用 `/start_profile`、一次 `client_probe` 请求、`/stop_profile` 采集。**以下含 profiler 开销，不能当作性能验收数字**；只用于回答“时间花在哪些 kernel 上”。

### 3.1 Prefill 侧（input_len=2048, output_len=16, c=1）

- 10,938 个 kernel 事件，53 种 kernel；kernel 累计时长 225.97 ms。
- 分类占比（按 kernel 累计时长）：

| 类别 | 累计 ms | 占比 |
|---|---:|---:|
| MoE grouped GEMM（`MacaGemmMoe`） | 93.01 | 41.2% |
| dense GEMM/GEMV（`b16gemvt` / `mck_bf16gemm` 等） | 67.05 | 29.7% |
| attention（MLA/Flash MLA + combine） | 20.68 | 9.2% |
| elementwise/fused（SiLU、Triton fused 等） | 19.85 | 8.8% |
| MoE routing/align/sum（`moe_align_block_size`、`topkGating`、`moe_sum`） | 12.67 | 5.6% |
| RMSNorm | 7.97 | 3.5% |
| other | 4.74 | 2.1% |

代表 kernel：4 个 `MacaGemmMoe` 变体合计约 93 ms（最大单个 30.9 ms、30.1 ms）；`b16gemvt_wave_kernel<128,2,8,...>` 29.4 ms；`flash_fwd_splitkv_mla_kernel` 8.45 ms、`flash_fwd_splitkv_mla_combine_kernel` 4.29 ms、`flash_fwd_kernel` 7.93 ms；SiLU/fused ~10.8 ms；RMSNorm 多个 kernel 合计 7.97 ms。

### 3.2 Decode 侧（input_len=16, output_len=64, c=1，decode 主导）

- 43,872 个 kernel 事件，48 种 kernel；kernel 累计 512.90 ms（约 8.0 ms/step 的 GPU kernel 时间；64 个 decode step，含 1 次短 prefill）。
- 分类占比：

| 类别 | 累计 ms | 占比 |
|---|---:|---:|
| MoE grouped GEMM | 186.26 | 36.3% |
| dense GEMM/GEMV（主要是 `b16gemvt` 等 GEMV） | 181.82 | 35.5% |
| MoE routing/align/sum | 44.93 | 8.8% |
| attention（MLA/Flash） | 33.61 | 6.6% |
| elementwise/fused | 26.25 | 5.1% |
| RMSNorm | 22.80 | 4.4% |
| other | 17.22 | 3.4% |

代表 kernel（64 token 累计）：1 个 `MacaGemmMoe` 变体 124.6 ms、1 个 `b16gemvt_wave_kernel` 123.9 ms、另一个 `MacaGemmMoe` 61.6 ms、`flash_fwd_splitkv_mla_kernel` 24.5 ms、`moe_align_block_size_small_batch_expert_kernel` 24.1 ms、`topkGating` 16.3 ms、`FusedAddRMSNormKernelMultiRow` 14.7 ms。

> 解读：V2-Lite 在 C600 单卡 decode 中，**MoE expert GEMM（~36%）+ dense GEMV（~36%）** 已占大头；routing/align 也到 8.8%；attention 仅 6.6%。后续若要算子向优化，优先看 GEMV（LM head / MLA projections / shared）与 MoE grouped GEMM / routing 的 launch 与 shape 效率；但本轮只是单次 trace，需做不同 batch/长度下的复测与 kernel 对照，才能下结论。

## 4. 产物

- 汇总（入库）：`results/deepseek/v2lite_tp1_summary.json`、`results/deepseek/v2lite_profile_summary.json`、`results/deepseek/v2lite_profile_top25_kernels.csv`、`results/deepseek/v2lite_profile_decode_summary.json`、`results/deepseek/v2lite_profile_decode_top15_kernels.csv`
- 原始日志/trace（本地私有，不入库）：`private/remote_logs_v2lite/`、`private/profiles_v2lite/`
- 复现命令：见 §1；压测：`python3 bench/client_probe.py --url http://127.0.0.1:58000 --model deepseek-v2-lite --input-len 128 --output-len 64 --concurrency 16 --requests 32`

## 5. 结论与下一步

**结论**：DeepSeek-V2-Lite-Chat 在 0.33.0 镜像 + C600-A 单卡上**零补丁、一次启动成功**，MLA + 64-expert MoE + TRITON unquantized MoE 路径全部正常；无 profiler 时 c=1 decode ~9.1 ms/token，c=16 聚合 ~559 tok/s；KV 容量充足（1.032M tokens，32k 并发 31.49×）。这给后续 V4.1 的 bring-up 提供了一个可用的对照：小模型证明 C600 上 vLLM 0.33.0 的 MLA/MoE 系统路径本身可用，V4.1 的阻塞集中在 V41 专属的 sparse MLA 与 MXFP4 MCTLASS MoE 路径。

下一步：
1. 在 V2-Lite 上做规范的 **ABBA 重复**（no-prof），并加 batch=1/4/16、prefill/decode 分段 profiles，把 GEMV/MoE 的数据形状与 roofline 对齐（P1/P2）。
2. 同为小模型的 `DeepSeek-R1-Distill-Qwen-7B`（dense Qwen2）可作 attention/GEMM 基线对照；之后再尝试 TP2/TP4 看并行开销。
3. V4.1 路线不变：等平台提供修复后的镜像/配置，或换 `expert_dtype=fp8` 的 V4 checkpoint 验证 MCTLASS 路径。
