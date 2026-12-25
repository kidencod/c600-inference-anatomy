# 007 — P0 正确性门禁：V4-Flash-Base（TP8, FP8 MoE/Eager）

- 日期：2026-12-25 下午（16:00–16:18）
- 目的：在进入 P1 性能优化前，验证 V4-Flash-Base 当前可用路径的数值可信度：
  - 端到端固定 prompt 的确定性、prefix cache 一致性、并发批处理一致性、logprobs 有限性与基础输出 sanity；
  - 关键算子在**实际 checkpoint 权重**上的数值对拍：dense FP8 blockwise GEMM（128×128）、Triton FP8 MoE（128×128，`MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`）。
- 配置：`DeepSeek-V4-Flash-Base`，TP8（8×C600-A），`--enforce-eager --max-model-len 2048 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.85`；env `VLLM_METAX_SUPPORTS_FP8=1` + `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`；零代码补丁。
- 结果状态：**conditional pass（可进入 P1；有 2 个已记录 caveat）**

## 0. 启动

- 热页面缓存下权重加载 86.06 s（`Model loading` 89.5 s），模型 34.9 GiB/卡；
- `--enforce-eager` 关闭 graph capture/compile；JIT warmup 仍耗时约 117 s；
- KV cache 37,099 tokens（max len 2048 下并发 18.11×）；
- `TRITON Fp8 MoE backend` + `MctlassFp8BlockScaledMMKernel`。

## 1. 算子数值对拍

### 1.1 Dense FP8 blockwise GEMM（`mctlass_ops.cutlass_fp8_block_scaled_mm`）

真实 checkpoint 权重（`layers.0.attn.wq_a` [1024,4096]、`wq_b` [32768,1024]），输入为随机 BF16→每 1×128 动态 FP8；参考为同一批 FP8 输入/权重反量化后的 FP32 matmul；输出 BF16（如模型线性层）。

| tensor | M | max abs | mean abs | rel L2 | cosine | det | BF16 cast floor |
|---|---:|---:|---:|---:|---:|---|---:|
| wq_a [1024,4096] | 1 | 0.00776 | 8.82e-4 | 1.66e-3 | 0.999999 | True | 1.66e-3 |
| wq_a | 16 | 0.00776 | 8.78e-4 | 1.64e-3 | 1.000000 | True | 1.66e-3 |
| wq_a | 128 | 0.00781 | 8.77e-4 | 1.65e-3 | 0.999997 | True | 1.65e-3 |
| wq_b [32768,1024] | 1 | 0.00632 | 4.42e-4 | 1.66e-3 | 1.000000 | True | 1.66e-3 |
| wq_b | 16 | 0.00759 | 4.41e-4 | 1.66e-3 | 0.999982 | True | 1.66e-3 |
| wq_b | 128 | 0.00781 | 4.38e-4 | 1.66e-3 | 1.000075 | True | 1.66e-3 |

**结论**：dense FP8 kernel 与 FP32 反量化参考的误差**几乎完全等于把参考输出 cast 到 BF16 的舍入误差**（rel L2 ≈ 1.66e-3），cosine≈1.0，重复运行 bitwise 一致。dense FP8 数值路径本身可信；P1 的性能问题不是数学错误。

### 1.2 Triton FP8 MoE（`fused_experts`，实际执行路径 `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`）

小 shape（E=4,K=1024,inter=256,topk=2，block 128×128）与反量化 FP32 参考对拍（同一 FP8 权重/激活，SiLU*up，topk 加权）：

| M | max abs | mean abs | rel L2 | cosine |
|---:|---:|---:|---:|---:|
| 1 | 0.00131 | 3.12e-4 | 1.94% | 0.999813 |
| 8 | 0.00165 | 2.99e-4 | 2.49% | 0.999691 |
| 32 | 0.00209 | 2.83e-4 | 2.38% | 0.999719 |

**结论**：Triton FP8 MoE 与参考仍在 ~2% rel L2 / cosine≥0.9997 内；差异主要可能来自内部激活量化/scale 舍入与参考实现细节，未发现 gross bug。**Caveat**：还需用 BF16 全模型 logits 对拍来定严格阈值（见 §3）。

## 2. 端到端一致性（固定 prompt，greedy/seed=0，max_tokens=8）

脚本：`bench/p0_check.py collect`；5 个固定 prompt（中/英、数学、代码、星期推理、列举）；输出 token_ids/logprobs/top5 全文在本地 `private/p0_fp8.json`，汇总在 `results/deepseek/p0_correctness_summary.json`。

| 检查 | 结果 |
|---|---|
| 相同请求重复（repeat vs seq） | 5/5 prompt 输出 token 完全一致，最大 logprob 差 **0.0** |
| Prefix cache 命中（重复请求 vs seq） | token 完全一致，最大 logprob 差 **0.0** |
| logprobs 有限性 | 0 NaN/Inf；范围约 -5.98 ~ -0.0004 |
| 基础 sanity | `17*23` 输出 `391` 正确；中文梯度下降/代码写函数续写连贯；**注意 Base 模型不是 instruct**，原始 continuation 风格，个别输出看起来偏离指令属模型行为，不能当数值 bug |
| 并发批处理（5 prompts 同时）vs 串行 | 4/5 prompt token 8/8 一致，最大 logprob 差 0.075–0.223；1/5（`en_dehydration`）token 4/8 一致，最大 logprob 差 2.17（step4 是低概率 near-tie：seq token20 logprob -5.981 vs concurrent token19 logprob -6.010 ≈ 概率 0.0025 对 0.0024，随后发散） |
| 同 prompt 并发 ×4 vs 串行 | 4 次全部 token 8/8 一致；最大 logprob 差 0.110–0.194 |

### Caveat（P0 的 WARN）
**batch invariance 不严格**：单流 repeat/prefix-cache 是 bitwise 一致，但并发 batch 与单流之间 logprobs 可差 ~0.1–0.2；在极低概率 near-tie 处会改变 greedy 选择。可能来源：不同 batch token 数触发不同 MoE/GEMM tile/config、FP8/MoE 累加顺序差异。它不一定阻碍 P1（单流/固定 batch 形状的 kernel 微基准），但：
- 后续端到端性能/质量对比必须固定 batch 形状或记录并发形状；
- 若要宣称严格数值正确，需要 **BF16 全模型参考** 或设定 batch-invariance 容差/接受策略；
- 不可在未记录 batch 形状的情况下比较 top-1 token。

## 3. P0 判定

| 项 | 状态 |
|---|---|
| P0-A 端到端确定性/prefix cache | ✅ PASS（单流 bitwise） |
| P0-A 并发 batch invariance | ⚠️ WARN（logprob 差 ≤0.22；1 个低概率 near-tie 翻转） |
| P0-B sanity / finite logprobs | ✅ PASS（Base 模型 continuation 风格需注意） |
| P0-C dense FP8 kernel | ✅ PASS（rel L2 达 BF16 cast 下限，det=True） |
| P0-C Triton FP8 MoE kernel | ✅ PASS（cosine≥0.9997，rel L2 ~2%，待 BF16 阈值确认） |
| P0-D 全模型 BF16 端到端参考 | ⏸ DEFERRED（544 GiB BF16 需 TP16，预计 30+ min 加载；作为可选长跑门禁） |

**总判定：conditional pass — 可以进入 P1（dense FP8 microbenchmark）**；同时保留 batch invariance 与 BF16 全模型参考两项待办。

## 4. 产物

- 脚本：`bench/p0_check.py`、`bench/p0_dense_kernel_check.py`、`bench/p0_moe_kernel_check.py`
- 汇总（入库）：`results/deepseek/p0_correctness_summary.json`
- 原始数据（本地私有）：`private/p0_fp8.json`、`private/p0_dense_kernel.json`、`private/p0_moe_kernel.json`、`private/remote_logs_v4_p0/v4_base_p0.log`
- 容器与进程已清理，节点已释放（结束时其他用户任务已在跑，未触碰）。
