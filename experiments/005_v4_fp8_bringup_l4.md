# 005 — V4 架构 FP8 路径验证（DeepSeek-V4-Flash-Base-L4, TP1）

- 日期：2026-12-25 下午（14:15–14:31）
- 目的：确认「V4.1 被 MXFP4 MoE 阻塞时，V4 路线是否可跑」。先用同架构的 4 层极小验证模型 `DeepSeek-V4-Flash-Base-L4` 做 bring-up，再决定是否上完整 `DeepSeek-V4-Flash-Base`。
- 模型：`DeepSeek-V4-Flash-Base-L4`（34.7 GiB，10 shards；`DeepseekV4ForCausalLM`；4 层，hidden 4096，256 routed experts top-6；dense FP8 block128 + `expert_dtype=fp8`）
- 硬件：1× MetaX C600-A（TP1）
- 软件：vLLM 0.33.0 镜像，MACA 3.10.0.15；**零代码补丁**
- 结果状态：**done（仅 bring-up/功能验证；性能数字不作结论）**

## 1. V4-Flash-Base / DSpark 的量化差异（关键）

实际查看权重目录 `config.json` 后发现：

| 模型 | 架构 | 大小 | dense 权重 | routed experts |
|---|---|---:|---|---|
| `DeepSeek-V4-Flash-DSpark` / `V4-Flash` / `0731` | `DeepseekV4ForCausalLM` | 155.4 GiB | FP8 block128 | **`expert_dtype=fp4`（MXFP4）** |
| `DeepSeek-V4-Flash-Base` | `DeepseekV4ForCausalLM` | 274.5 GiB | FP8 block128 | **`expert_dtype=fp8`** |
| `DeepSeek-V4-Flash-Base-L4` | `DeepseekV4ForCausalLM` | 34.7 GiB（4 层） | FP8 block128 | **`expert_dtype=fp8`** |
| `DeepSeek-V4-Flash-BF16` / `Base-BF16` | `DeepseekV4ForCausalLM` | 542 / 544 GiB | BF16 | BF16 |

→ 之前尝试的 `DSpark` 并不是“纯 FP8”救场路线：它同样带 MXFP4 experts，所以和 V4.1 一样卡在 MXFP4 MCTLASS 路径上（`mxfp4 kernel_m=0` 后 `moe_align_block_size` 巨量分配 OOM）。

## 2. Base-L4 的两次启动

启动参数：`--trust-remote-code --tensor-parallel-size 1 --max-model-len 4096 --gpu-memory-utilization 0.85`；`VLLM_METAX_SUPPORTS_FP8=1`。

### 2.1 默认环境：仍在 MCTLASS 的 FP8 kernel_m=0 处失败

```
AssertionError: fp8_w8a8 FusedMoeGEMM.get_kernel_m kernel_m must greater than zero.
  at vllm_metax/model_executor/layers/fused_moe/utils.py:155 maybe_override_stage_block_size_m
```

说明：C600-A 上 FP8 MoE 的 MCTLASS block-size 查询同样返回 0（该镜像的 `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=1` 默认路径不可用）。

### 2.2 加 `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`：启动成功（零代码补丁）

```bash
export VLLM_METAX_SUPPORTS_FP8=1
export MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0
vllm serve "$MODEL_ROOT/llm/DeepSeek/DeepSeek-V4-Flash-Base-L4" \
  --served-model-name v4-l4 --host 127.0.0.1 --port 58000 \
  --trust-remote-code --tensor-parallel-size 1 \
  --max-model-len 4096 --gpu-memory-utilization 0.85
```

日志关键事实：

| 项 | 值 |
|---|---|
| MoE 后端 | `Using TRITON Fp8 MoE backend`（不走 MCTLASS） |
| Dense FP8 | `Selected MctlassFp8BlockScaledMMKernel`（可工作） |
| 权重加载 | 冷 GPFS 185.7 s（27.05 GiB 显存）；第二次热缓存 93.1 s |
| KV / attention | `DEEPSEEK_SPARSE_SWA/FLASHMLA_SPARSE_DSV4/DEEPSEEK_V4_INDEXER/CompressorBackend`；KV block 256；DeepGEMM E8M0 disabled |
| Graph capture | 107 s（breakable CUDA graph，51+51 张） |
| JIT warmup | 48.2 s（16 类/181 compile keys） |
| KV cache | 961,417 tokens（max-model-len 4k 时理论并发 234.7×） |
| 结果 | `Application startup complete`，`/health` 200，无异常 |

## 3. Smoke（no-prof，仅证明可服务）

`input_len=64, output_len=16, concurrency=1`：

- 首次请求：TTFT 1844 ms，TPOT 109.75 ms，总延迟 3.49 s；
- 之后连续 3 请求：全部成功，TTFT median 159 ms，TPOT median 109.7 ms，总延迟 1.805 s。

**不能作为性能结论**：L4 是 4 层极小验证 checkpoint、缺少 H=4096 的 MoE tuned config（Using default config）、MCTLASS 关闭、且仅 1 次/3 次短测；但这些数字足够说明**计算图与推理链路是通的**。

## 4. 结论

1. **V4（V4 架构）在当前镜像上可以跑**，前提是绕开 MXFP4/MCTLASS MoE：
   - 选带 `expert_dtype=fp8` 的 `DeepSeek-V4-Flash-Base`（274.5 GiB）或 4 层验证模型 `V4-Flash-Base-L4`；
   - 启动加 `VLLM_METAX_SUPPORTS_FP8=1` + `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`，让 routed experts 走 TRITON FP8 MoE。
2. **DSpark / V4-Flash / V4-Flash-0731 / V4.1 仍不行**：它们的 routed experts 都是 `expert_dtype=fp4`，共用同一个 MXFP4 MCTLASS 缺陷。
3. 下一步（如需）：用同一 env 启动完整 `DeepSeek-V4-Flash-Base`（TP8，274.5 GiB；加载预计 10–25 分钟），确认 MoE 全层 + 性能；V4.1 则仍需修 MXFP4 MoE 或等更新镜像。

## 5. 产物

- 本地私有日志：`private/remote_logs_v4_l4/`（`v4_l4_tp1.log` 默认失败，`v4_l4_tp1_mctlass0.log` 成功）
- 汇总：`results/deepseek/v4_l4_fp8_bringup_summary.json`
- 容器与进程已清理，节点释放。
