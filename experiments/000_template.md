# NNN — <实验标题>

- **日期**：YYYY-MM-DD
- **状态**：planned / running / done / invalid / negative
- **假设 / 问题**：
- **变量（只改一个）**：
- **基线**：

## 环境

| 项 | 值 |
|---|---|
| 机器/节点 | |
| GPU | 8 × MetaX C600（变体：） |
| 镜像 digest | |
| MACA / 驱动 | |
| Python / torch / vLLM-metax | |
| 模型（名称/路径/精度） | |
| git commit | |
| git status | 干净 / 例外说明 |
| 频率/功耗设置 | |
| 同机占用情况 | |

完整环境见 `docs/01_environment.md`；环境输出 `docs/env/`。

## 配置 / 命令

```bash
# 完整启动/运行命令（可直接复制复现）
```

关键配置 diff / 参数：

```text
```

## 正确性检查

- 方法（对拍/精度/输出）：
- 结果：通过 / 失败（原因）

## 性能结果（no-prof）

| case | 重复次数 | 指标 | median | p90 | p99 | 备注 |
|---|---:|---|---:|---:|---:|---|
| | | TTFT / TPOT / tok/s | | | | |

原始数据：`results/...`

## Profiling（仅用于定位，不作为验收）

- 工具（mcProfiler / mcTracer / framework profiler）：
- step 时间账本 / 占比：
- 观察：

## 结论

- 这个变量是否有效，为什么？
- 是否迁移到端到端？before/after：
- 下一步 / 新问题：
- 负结果/坑：
