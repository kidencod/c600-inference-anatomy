# 006 — 完整 DeepSeek-V4-Flash-Base TP8 跑通与首轮基线

- 日期：2026-12-25 下午（14:59–15:31）
- 目的：在 C600 上跑通完整 **DeepSeek-V4-Flash-Base**（`DeepseekV4ForCausalLM`，43 层 / 256 routed experts top-6，dense FP8 block128 + `expert_dtype=fp8`），拿到首个可用的「V4 + FP8 MoE + sparse MLA」no-prof 系统基线，并用一次 torch trace 定位当前最慢环节。
- 硬件：8× MetaX C600-A（TP8；16 逻辑卡中选 8 卡，其余空闲）
- 软件：vLLM 0.33.0 镜像，MACA 3.10.0.15；**零代码补丁**
- 结果状态：**done（功能跑通 + 首轮 no-prof 基线 + 诊断 trace；未 ABBA 重复，性能尚未调优）**

## 1. 启动配置

```bash
export VLLM_METAX_SUPPORTS_FP8=1
export MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0

vllm serve "$MODEL_ROOT/llm/DeepSeek/DeepSeek-V4-Flash-Base" \
  --served-model-name v4-flash-base \
  --host 127.0.0.1 --port 58000 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"<abs dir>","torch_profiler_with_stack":false}'
```

（profiler-config 仅在收尾时用来抓一次 trace；no-prof 基线期间未调用 `/start_profile`。）

## 2. 启动事实（冷 GPFS）

| 项 | 值 |
|---|---|
| 架构 / 权重 | `DeepseekV4ForCausalLM`；274.5 GiB，46 个 safetensors shards |
| 权重加载 | 954.05 s（约 15.9 min）；`Model loading took 958 s` |
| 单卡显存 | 34.91 GiB / 卡（TP8） |
| Dense FP8 | `Selected MctlassFp8BlockScaledMMKernel for Fp8LinearMethod` |
| MoE 后端 | `Using TRITON Fp8 MoE backend`；**Using default MoE config**（缺 `H=4096,E=256,N=256,device_name=MXC600-A,dtype=fp8_w8a8,block_shape=[128,128]` tuned config） |
| Attention / KV | `DEEPSEEK_SPARSE_SWA/FLASHMLA_SPARSE_DSV4/DEEPSEEK_V4_INDEXER/CompressorBackend`；KV block 256；BLHNC layout；DeepGEMM E8M0 disabled |
| Graph capture | 第一轮 170 s（1.02 GiB）+ 第二轮 143 s（0.93 GiB，breakable CUDA graph） |
| JIT warmup | ~53 s（16 类 / 181 compile keys） |
| KV cache | **33,408 tokens**；max-model-len 8192 时最大并发 4.08× |
| 总启动 | 14:59:47 → 15:26:28，约 **26.6 min**；`Application startup complete`，`/health` 200 |
| 运行错误 | 无（仅 profiler init callback 提示与缺失 tuned config 警告） |

> KV cache 只有 33k tokens（8k max len 下并发 4×）是 V4 在 0.85 显存利用率下的直接约束；权重 34.9 GiB/卡之外，V4 的 sparse/indexer/compressor KV 组占用不小。后续长上下文/高并发需要压显存或扩卡。

## 3. no-prof 基线（首轮，未 ABBA）

统一 `bench/client_probe.py`；`max_model_len=8192`。

### 3.1 短输入/短输出

| case | ok | TTFT median | TPOT median | 输出 tok/s (wall) | wall |
|---|---:|---:|---:|---:|---:|
| 首个请求 i64/o16 c1（冷后第一次） | 1/1 | 2510 ms | 521.7 ms | 1.55 | 10.34 s |
| i64/o16 c1 ×4（热） | 4/4 | 767.4 ms | 521.3 ms | 1.86 | 34.34 s |
| i64/o16 c2 ×4 | 4/4 | 1075.0 ms | 533.0 ms | 3.40 | 18.83 s |
| i64/o16 c4 ×4 | 4/4 | 2077.9 ms | 558.2 ms | 6.12 | 10.46 s |
| i64/o16 c8 ×8 | 8/8 | 2536.1 ms | 608.2 ms | 10.97 | 11.67 s |

初步观察：单流 decode **~521 ms/token（约 1.9 tok/s 输出）**，比 V2-Lite TP1 的 9.1 ms/token 慢约 57×；并发 8 时聚合只有 10.97 tok/s（5.9×），TPOT 升到 608 ms；首请求 TTFT 2.51 s、热后 0.77 s。

### 3.2 上下文扫描（c1, output_len=8, ×2）

| input_len | ok | TTFT median | TPOT median | 输出 tok/s (wall) |
|---:|---:|---:|---:|---:|
| 512 | 2/2 | 1699.7 ms | 521.6 ms | 1.49 |
| 2,048 | 2/2 | 5376.3 ms | 524.7 ms | 0.88 |
| 8,000 | 2/2 | 13004.7 ms | 521.4 ms | 0.48 |

TTFT 大约按 ~1.6 ms/token 线性增长（512→8000 增 ~11.3 s）；TPOT 基本不随上下文变（~522 ms，仍被固定 per-token 开销主导）。8k 已接近 8192 上限。

## 4. 诊断性 torch profile（rank0，i64/o4 c1）

**仅定位，不作性能验收**；trace 含 profiler 开销。请求：`input_len=64, output_len=4, c1`（实际 TTFT 786 ms，TPOT 528.9 ms）。

- 19,904 个 kernel 事件，102 种 kernel；kernel 累计 2299.99 ms。
- 拆解（rank0）：

| kernel / 类别 | 累计 ms | 占 kernel 总时长 |
|---|---:|---:|
| **dense FP8 MCTLASS blockwise GEMM**（`MacaGemmBlockwise...`） | **1912.05** | **83.1%** |
| Triton FP8 MoE（`fused_moe_kernel`） | 196.96 | 8.6% |
| `mcblas__Mck_tf32gemm_tn_256x256x64...` | 79.66 | 3.5% |
| AllReduce（`mccl...AllReduce` tree 20.46 + ring 13.09） | 33.55 | 1.5% |
| sparse MLA / attention 相关 | 6.52 | 0.3% |
| 其它（elementwise/quant/norm/等） | ~70.3 | ~3.1% |

**关键发现**：当前 V4-Flash-Base 的瓶颈**不是 sparse MLA，也不是 MoE**，而是 **dense FP8 线性层的 `MacaGemmBlockwise`（MCTLASS dense FP8 GEMM）**：占 rank0 kernel 时间 83%。这很可能是 M=1/small-M 下该 blockwise FP8 路径效率很差（或 tile 选择不适合 decode）；同时 MoE 走 TRITON default config（缺 tuned config），占 8.6%；AllReduce 1.5%。
这给后续优化提供了非常明确的第一刀：先查 `MctlassFp8BlockScaledMMKernel` 在小 M（decode）下的 kernel 选择/tile，以及是否可切换 dense FP8 后端或配置 tuned config；其次才是 MoE config 和通信。

## 5. 结论

1. **完整 `DeepSeek-V4-Flash-Base` 在当前 0.33.0 镜像 + 8×C600-A 上可以跑通并服务请求**（零代码补丁，env：`VLLM_METAX_SUPPORTS_FP8=1` + `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`）。
2. 但当前默认配置性能很差：**约 521 ms/token（1.9 tok/s）**，主要时间（83%）耗在 dense FP8 blockwise GEMM，而不是 sparse MLA/MoE；KV 只有 33,408 tokens（8k 下并发 4×）。
3. 这是一份合格的「可运行系统基线」，但**不能作为最终架构性能结论**：缺 tuned MoE/dense FP8 配置，未调 kernel、未做 ABBA、未测长上下文；下一步应针对 dense FP8 GEMM 做后端/tiling 排查，同时补 tuned config 与显存/KV 分析。

## 6. 产物

- 汇总：`results/deepseek/v4_base_tp8_summary.json`、`results/deepseek/v4_base_profile_rank0_summary.json`、`results/deepseek/v4_base_profile_rank0_top15_kernels.csv`
- 原始日志/trace（本地私有）：`private/remote_logs_v4_base/v4_base_tp8.log`、`private/profiles_v4/`（rank0 trace ~1MB gz）
- 容器已删除、节点已释放。
