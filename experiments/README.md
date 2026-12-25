# 实验记录索引

每次实验一份 `NNN_<slug>.md`，从 `000_template.md` 复制。文件名用递增编号，例如：
- `001_env_g0.md`
- `002_mem_bandwidth.md`
- `003_gemm_roofline.md`
- `004_deepseek_baseline.md`

## 索引

| 编号 | 日期 | 标题 | 状态 | 关键结论 | 关联 commit |
|---|---|---|---|---|---|
| 001 | 2026-12-24 | 上机环境 G0 采集 | done（模型加载被镜像版本阻塞） | 16×C600-A 72GiB；镜像 0.27.0 仅支持 DeepseekV4，不支持 V41 | 536f91a |
| 002 | 2026-12-24 晚 | 0.33.0 镜像验证 + V4.1 加载阻塞 | done（无性能数字） | 0.33.0 支持 V41；V4.1 FP4/FP8 权重加载在 TP8 上 46 分钟无进展；期间 8-16 卡被其他任务占用 | 见文件 |
| 003 | 2026-12-25 上午 | 16 卡空闲时段 V4.1 bring-up | done（无数字；4 个兼容点+MoE 阻塞） | TP16 Engram 失败→TP8；patch sparse_swa 导入/KV int8/deep_gemm 参数后至 graph capture；MXFP4 MoE MCTLASS 失败 | 见文件 |
| 004 | 2026-12-25 下午 | DeepSeek-V2-Lite-Chat 单卡 TP1 基线 + profile | done（初步基线，未 ABBA） | 0.33.0 镜像零补丁跑通 MLA+64-expert MoE；c=1 105 tok/s、c=16 559 tok/s；decode 主要是 MoE grouped GEMM 36% + dense GEMV 36% | 见文件 |
| 005 | 2026-12-25 下午 | V4 FP8 路径验证（V4-Flash-Base-L4, TP1） | done（仅 bring-up/功能） | V4 FP8 专家模型加 `VLLM_METAX_SUPPORTS_FP8=1` + `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0` 可零补丁启动/推理；DSpark/V4.1 为 MXFP4 experts，仍阻塞 | 见文件 |
| 006 | 2026-12-25 下午 | 完整 DeepSeek-V4-Flash-Base TP8 跑通与首轮基线 | done（功能+初步基线+诊断 trace；性能未调优） | 26.6 min 启动，34.91 GiB/卡，KV 33.4k tokens；约 521 ms/token（1.9 tok/s）；trace 显示 dense FP8 MCTLASS blockwise GEMM 占 83%，MoE 8.6%，sparse MLA 0.3% | 见文件 |
| 007 | 2026-12-25 下午 | P0 正确性门禁（V4-Flash-Base TP8） | conditional pass（可进 P1；batch invariance WARN；BF16 golden 未跑） | 单流 repeat/prefix cache bitwise 一致；dense FP8 kernel rel L2 1.66e-3（BF16 舍入下限）；Triton FP8 MoE cosine≥0.99969；并发 logprob 差≤0.22，1/5 near-tie 翻转 | 见文件 |

## 状态约定

- `planned`：只写了假设/方案，未跑
- `running`：正在跑/数据不完整
- `done`：数据完整、可复现
- `invalid`：环境/版本不一致或受干扰，数据作废（注明原因）
- `blocked`：环境可用但被版本/资源/前置条件阻塞（注明下一步）
- `negative`：跑完但结果为负（仍然是有效记录）
