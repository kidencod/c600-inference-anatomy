# 参考资料（2026-12-24 调研）

> 作用：看清别人已经做了什么，避免重复；借鉴方法论与工具。所有外部仓库仅作参考，不保证当前版本/硬件兼容。

## 1. H20 / NVIDIA 侧方法论与内核参考

| 仓库 | 内容 | 借鉴点 |
|---|---|---|
| [LeNeLeNeWo/sm90-h20-llm-perf-cookbook](https://github.com/LeNeLeNeWo/sm90-h20-llm-perf-cookbook) | H20（SM90）roofline 实测、微秒级测速规范、ABBAAB 对照、上游 PR 研究 | 最值得参考的报告结构与实验方法论 |
| [CarrotSwordsman/H20-LLM-Cookbook](https://github.com/CarrotSwordsman/H20-LLM-Cookbook) | H20 上 Triton fused-MoE 的 24 组调参配置与复现数据 | 算子调参的复现方式与结果表 |
| [ZelinMa557/warp_decode](https://github.com/ZelinMa557/warp_decode) | Hopper/H20 上 MoE warp decode 实现，约 2× MoE 层加速 | roofline 论证 + kernel 设计 + 精度验证写法 |
| [naklecha/simple-llm](https://github.com/naklecha/simple-llm) | 1351 行 Python 推理引擎（gpt-oss-20b/120b，Triton kernel） | 单模型垂直优化、与 vLLM 对比的写法 |
| [HJCheng0602/nanoPD](https://github.com/HJCheng0602/nanoPD) | 从零实现 PD 分离推理引擎（H20, Qwen3-8B） | 如果以后要做 PD 分离/成本模型 |
| [psmarter/mini-infer](https://github.com/psmarter/mini-infer) / [GuyOnWifi/vllm-ladder](https://github.com/GuyOnWifi/vllm-ladder) / [52Hz-kiko/mini-vllm-qwen3-serving](https://github.com/52Hz-kiko/mini-vllm-qwen3-serving) | 从零实现推理引擎 / 逐项优化 / Mini-vLLM Qwen3 serving | 学习引擎机制；本项目主线不重复造轮子，优先解剖真实框架 |

## 2. MetaX / MACA 官方资源

| 仓库 | 内容 | 备注 |
|---|---|---|
| [MetaX-MACA/vLLM-metax](https://github.com/MetaX-MACA/vLLM-metax) | MetaX 的 vLLM 硬件插件（约 200★） | 主框架；上机确认镜像内版本/commit |
| [MetaX-MACA/sglang](https://github.com/MetaX-MACA/sglang) | 沐曦 SGLang 分支 | 可选对照框架 |
| [MetaX-MACA/mcoplib](https://github.com/MetaX-MACA/mcoplib) | 高性能算子库；README 含 C600/C600U/C588 多平台编译、vLLM/SGLang 版本对应表 | 算子基线；对照 mcOpLib 版本 |
| [MetaX-MACA/FlashMLA](https://github.com/MetaX-MACA/FlashMLA) | MLA 注意力实现 | DeepSeek MLA 相关瓶颈参考 |
| [MetaX-MACA/flashattn](https://github.com/MetaX-MACA/flashattn) / [McFlashInfer](https://github.com/MetaX-MACA/McFlashInfer) | FlashAttention / FlashInfer 适配 | attention 后端对照 |
| [MetaX-MACA/TileOPs-Metax](https://github.com/MetaX-MACA/TileOPs-Metax) / TileKernels-Metax | TileLang 算子库/kernel | 算子向首选试验田之一 |
| [MetaX-MACA/mcTriton](https://github.com/MetaX-MACA/mcTriton) | Triton 的 MACA 后端 | 算子向备选 |
| [MetaX-MACA/mccl-nccl](https://github.com/MetaX-MACA/mccl-nccl) | 集合通信库 | 通信/overlap 实验 |
| [MetaX-MACA/mcPytorch](https://github.com/MetaX-MACA/mcPytorch) / mcTVM | PyTorch 适配 / 编译器栈 | 环境信息 |
| [MetaX-MACA/op_optimization](https://github.com/MetaX-MACA/op_optimization) | 当前挂着 2026 揭榜赛题：Fused MoE GEMM / MLA / NSA（基于 TileLang + MXMACA，写的是 C500 算力） | 说明这些算子方向是生态刚需；规则以官方为准 |

## 3. 社区资源

| 仓库 | 内容 |
|---|---|
| [stlin256/awesome-metax](https://github.com/stlin256/awesome-metax) | 沐曦 GPU 生态资源清单（软件栈、框架适配、算子、工具、社区项目） |
| [QingCheng-AI/muxi_native_layout_kernels](https://github.com/QingCheng-AI/muxi_native_layout_kernels) | 面向沐曦 GPU 的 native layout GeMV / 窄 GEMM / fused MoE 算子 |
| [shuljyli/MXReady](https://github.com/shuljyli/MXReady) | 面向 PyTorch CUDA 扩展的 MXMACA 迁移准备度静态检查 |
| [stlin256/mx-burner](https://github.com/stlin256/mx-burner) | NVIDIA CUDA / MetaX MACA 的算力与显存基准/烤机工具 |
| MetaX-MACA/gpuBenchmark | MACA 平台基准示例 |

## 4. 调研结论

- H20 侧已有较成熟的公开 roofline/调参/kernel/从零引擎项目；**C600 侧公开、可复现的端到端系统解剖与算子优化项目非常少**。
- 我们的差异化：**基于 C600 实机 + DeepSeek 模型，做严格实验规范下的性能账本与瓶颈归因**；有明确算子瓶颈再下沉到 kernel，并回馈上游。
