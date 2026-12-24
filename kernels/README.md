# kernels/

算子向尝试（P4，条件触发：P3 找到明确、稳定、可用 kernel 优化的瓶颈后才启用）。

候选（按实际瓶颈选 1–2 个，不预先摊大饼）：

- Fused MoE grouped GEMM（FP8/BF16）或 gate/sort/align 路径
- MLA / FlashMLA decode / prefill
- fused RMSNorm / RoPE / SwiGLU / KV cache 量化
- 通信 overlap

约定：

- 每个 kernel 有独立目录，含实现、测试、对拍、benchmark、README；
- 正确性对拍通过 + 单算子 no-prof before/after（≥5 次）+ 端到端 A/B（ABBA，≥3 次）；
- 记录基线与上游仓库版本（`MetaX-MACA/mcoplib`、`TileOPs-Metax`、`vLLM-metax` 等）。
