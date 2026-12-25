# TODO — V4-Flash-Base 推理优化路线

> 来源：2026-12-25 完整 `DeepSeek-V4-Flash-Base` TP8 首轮基线（`experiments/006_v4_base_tp8.md`）解读。
> 原则：先过正确性门禁，再按瓶颈占比逐层优化；所有性能结论必须基于 no-prof、固定 seed、ABBA 重复（≥3–5 次）、记录中位数与 p90/p99；每条改动都要可回滚。

## 当前已知事实（基线，未调优）

- 完整 `DeepSeek-V4-Flash-Base` 在 0.33.0 镜像 + 8×C600-A（TP8）可跑通（零代码补丁）：
  `VLLM_METAX_SUPPORTS_FP8=1` + `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0`；max-model-len=8192。
- 启动 26.6 min：权重加载 954 s（冷 GPFS），34.91 GiB/卡，graph capture 170+143 s，JIT warmup ~53 s。
- KV：可用 20.37 GiB/卡 → 33,408 tokens；8k 上下文最大并发 4.08×。
- no-prof：i64/o16 c1 热后 TTFT 767 ms、TPOT 521 ms、1.86 tok/s；c8 10.97 tok/s；TTFT 512→8000 为 1.70→13.0 s。
- 诊断 trace（i64/o4 c1, rank0）：kernel 累计 2300 ms；dense FP8 `MacaGemmBlockwise` 1912 ms（83.1%，944 次、均值 2025 µs），Triton FP8 MoE 197 ms（8.6%），TF32 GEMM 80 ms（3.5%），AllReduce 34 ms（1.5%），sparse MLA/attention 6.5 ms（0.3%）。
- 初步结论：当前主瓶颈是 dense FP8 blockwise GEMM 的小 M 路径（每 decode step ~236 次调用 × ~2 ms ≈ 480–520 ms），不是 sparse MLA/MoE/通信；性能数字是 bring-up 基线，不是上限，且尚未完成正确性对拍。

## P0 — 正确性门禁（conditional pass，可进入 P1）

目标：在优化前确认「FP8 experts + FP8 dense + sparse MLA」路径的输出/数值可信。

- [x] P0-A 端到端确定性与可复现：固定 token prompt 集合，greedy 解码；同请求重复、prefix cache 命中与串行完全一致（token 8/8，max |Δlogprob|=0）；并发 batch **WARN**：4/5 prompt token 一致（max |Δlogprob| 0.075–0.223），1/5 prompt 在低概率 near-tie 处翻转（4/8 token），详见 `experiments/007_p0_correctness.md`。
- [x] P0-B 端到端 sanity：5 个中/英/数学/代码 prompt 均返回有限 logprobs（0 NaN/Inf）；Base 模型为原始 continuation 风格，未 instruct 对齐，输出 sanity 仅作辅助。
- [x] P0-C 关键算子数值对拍：dense FP8 `cutlass_fp8_block_scaled_mm` 在实际权重上 rel L2 ≈1.66e-3（等于 BF16 cast 舍入下限，cosine≈1.0，deterministic）；Triton FP8 MoE 与反量化 FP32 参考 rel L2 1.9–2.5%、cosine ≥0.99969（待 BF16 阈值确认）。
- [ ] P0-D（可选长跑门禁）：加载 `DeepSeek-V4-Flash-Base-BF16`（544 GiB，需 TP16，预计 30+ min 加载）对同一固定 prompt 输出/logits 做端到端对拍；记录一致率与可接受阈值。
- 结果：`experiments/007_p0_correctness.md`、脚本 `bench/p0_check.py`、`bench/p0_dense_kernel_check.py`、`bench/p0_moe_kernel_check.py`、汇总 `results/deepseek/p0_correctness_summary.json`。
- 遗留风险：batch invariance 不严格；BF16 全模型 golden 未跑。P1 期间固定 batch 形状/记录并发形状，并保留该两项跟进。

## P1 — dense FP8 microbenchmark 与瓶颈确认

目标：解释并消除 `MacaGemmBlockwise` 小 M 低效（当前 83% 时间）。

- [ ] 固定真实层 shape（N/K/M，M=1/16/128/1024/8192），直接调用 `mctlass_ops.cutlass_fp8_block_scaled_mm` 做 microbench（或通过最小 wrapper 测 `MctlassFp8BlockScaledMMKernel`）。
- [ ] 每次调用测：kernel 时延（µs）、有效带宽 GB/s、有效算力 TFLOPS、launch 次数/step、M=1 时 rel error。
- [ ] 对照：BF16 mcBLAS/torch matmul、其他 FP8 backend（若存在/可切换）、不同 group/tile、E8M0/scale 处理、`MACA_VLLM_*` 相关开关；确认是 tile、scale 路径、kernel 选择还是 launch 放大。
- [ ] 端到端验证：优化后 single-stream TPOT、c8 吞吐、TTFT；与 baseline ABBA 对比。
- 目标量级：若 236 次/step 的 dense GEMM 从 ~480 ms 降到 10–20 ms/step，TPOT 有 10× 以上空间；记录实际数字，不预设结论。

## P2 — MoE tuned config 与 MoE 专项

- [ ] 生成/寻找 `H=4096,E=256,N=256,device_name=MXC600-A,dtype=fp8_w8a8,block_shape=[128,128]` tuned Moe config，对比 default。
- [ ] 单独测单层 MoE / 端到端，关注 top-6/256 routing、align/padding、grouped GEMM 利用率。
- [ ] 若 dense FP8 修复后 MoE 成为主瓶颈，再决定是否做算子级优化（kernels/）。

## P3 — prefill / decode 与长上下文分开 profile

- [ ] 采纯 prefill 主导（i2048/o1、i8000/o1）与纯 decode 主导（i1/o32、i16/o32）trace，分别拆 dense FP8、MoE、indexer/sparse MLA、TF32 GEMM、通信。
- [ ] 拆解 8k TTFT 13 s 的来源；验证 sparse MLA/indexer 在长上下文下的真实占比（不能用 64-token trace 代表 8k/1M）。
- [ ] 记录 prefill/decode 的 token 吞吐、有效带宽/TFLOPS 与 roofline 差距。

## P4 — KV / 显存 / 并行策略

- [ ] 拆清 KV group sizes (64,64,256,4,8) 各自占用与 33,408 tokens 的构成。
- [ ] 评估 `gpu-memory-utilization`、graph memory 配置、KV dtype/压缩、`max-num-batched-tokens` 对 KV 容量影响。
- [ ] 评估 TP16（V4 没有 V4.1 Engram 24-head 整除限制，需实测）与 TP8 的容量/吞吐/通信 trade-off；目标明确支持上下文/并发 envelope。

## P5 — 工程化迭代与评测规范

- [ ] 权重放本地 NVMe 或热缓存，减少每次 15.9 min 冷加载；保留编译/容器缓存；一次启动跑多组参数。
- [ ] ABBA 压测脚本：固定随机种子、≥3–5 次、中位数 + p90/p99、剔除首请求冷启动；profiler 仅定位，不进性能验收表。
- [ ] 每轮实验记录：日期、commit、镜像 digest、MACA 版本、env、mx-smi、结果汇总与原始日志私有保存。
- [ ] 阶段结论沉淀到 `docs/findings/` 与 README 结果表。
