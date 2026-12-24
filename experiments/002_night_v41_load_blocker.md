# 002 — 夜间机时：0.33.0 镜像验证与 DeepSeek-V4.1 加载阻塞

- **日期**：2026-12-24 20:00–21:10
- **状态**：done（环境/镜像验证有用；模型未跑通，无性能数字）
- **目标**：拉取/验证支持 `DeepseekV41ForCausalLM` 的新镜像 → 最小加载 DeepSeek-V4.1-Flash-1214 → prefill/decode、batch/context 扫描、profiling

## 环境

| 项 | 值 |
|---|---|
| GPU | 16 × MetaX C600-A（每卡 73728 MiB / 72GiB） |
| 镜像 digest | manifest `sha256:7db72826c9ceb1169b9aa3b57c5a6fe81853dc97faf1bf44c0c510f52cea321b`；image id `sha256:03fd03fe2f106a6d896af048534f4c0e4b2543fec415d1783a883110874236ea` |
| vLLM / vLLM-metax | 0.33.0 / `0.33.0+gbd6de0.d20261223` |
| 容器 MACA / torch | 3.10.0.15 / 2.10.0+metax3.10.0.4.exp |
| mcoplib | 0.4.18（GIT_COMMIT 35c8f04） |
| 仓库 commit | 本轮开始时本地 commit（含 bench client 与 probe_hosts） |
| 实际可见 GPU | 20:10 起有 8 张逻辑卡被其他已有任务占用；21:00 后 16 张全部被占用（非本任务，未触碰他人容器/进程） |

## 镜像验证（通过）

- 新镜像（`0.33.0`，rc4 构建，约 16.5GB；复用旧镜像层，拉取约 1–2 分钟）内确认：
  - `vllm/model_executor/models/registry.py` 注册 `DeepseekV41ForCausalLM`
  - `vllm_metax/models/deepseek_v41/` 存在（`metax/model.py`、`attention.py`、`flashmla.py`、`SPEC.md` 等）
  - `vllm_metax` SPEC 注明当前 scope 为 MetaX C500 source mode（BF16/INT8），FP8/MXFP8/NVFP4 checkpoint/cache 分支 "remain source-adapted but unverified"
- 容器内 `env_report.sh` 成功；`device_count=16`，`device_name=MetaX C600-A`。

## 尝试 1：TP16（全部 16 卡）

- 命令：`vllm serve <DeepSeek-V4.1-Flash-1214> --tensor-parallel-size 16 --max-model-len 4096 --gpu-memory-utilization 0.90`（初始未设 `VLLM_METAX_SUPPORTS_FP8`）
- 结果 A：`ValueError: deepseek_v4_fp8 quantization requires MetaX FP8 support (device capability >= 8.9), but got DeviceCapability(major=8, minor=6)`。
  - 镜像有环境变量 override：`VLLM_METAX_SUPPORTS_FP8=1`（`vllm_metax/platform.py:629`）。
- 结果 B：设置 `VLLM_METAX_SUPPORTS_FP8=1` 后进入 worker 初始化，但 16 个 rank 中 8 个卡在
  `MXKW: mxkwCreateQueueBlock ioctl create queue block timeout ... Retrying.`
  - 对应 8 张逻辑卡被其他任务（`sglang::schedul`，各占约 49.8GB）占用；本任务无法使用这些卡，未触碰他人进程。终止。

## 尝试 2：使用空闲 8 卡 + TP8（V4.1-Flash-1214）

- 可见空闲逻辑卡：0,1,4,5,8,9,12,13（其余 2,3,6,7,10,11,14,15 被其他任务占用）
- 命令（容器内）：

```bash
export VLLM_METAX_SUPPORTS_FP8=1
export MACA_VISIBLE_DEVICES=0,1,4,5,8,9,12,13
/opt/conda/bin/python3.12 -c 'import sys; sys.argv[0]="vllm"; from vllm.entrypoints.cli.main import main; raise SystemExit(main())' \
  serve $MODEL_ROOT/DeepSeek/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-v41-flash --host 127.0.0.1 --port 58000 \
  --trust-remote-code --tensor-parallel-size 8 --max-model-len 4096 --gpu-memory-utilization 0.90
```

- 进展：
  - 20:12:46 `Loading model from scratch...`；`Resolved architecture: DeepseekV41ForCausalLM`；`Selected MctlassFp8BlockScaledMMKernel`
  - 20:12:56 开始读取权重（checkpoint size 475.25 GiB，48 shards，GPFS；auto-prefetch disabled）
  - 20:15:10 `Loading safetensors checkpoint shards: 100% Completed | 48/48 [02:12]`
  - 之后 **46 分钟无新日志**：8 个 worker 进程 PSS 从约 15GiB/worker 持续增长到 59.7GiB/worker；GPU 显存停在 40.68GiB/卡（未继续增长）；worker CPU ≈180–190%，主线程处于 `gpfs_filemap_fault` / GPFS 同步读等待；`/health` 一直 000。
  - 21:01 终止进程（未完成初始化，未产生任何请求）。
- 判断：镜像在 C600-A + 该 FP4/FP8 checkpoint 上的 weight loading/转换路径异常缓慢或卡住（与 SPEC 中 "FP8/FP4 分支 unverified" 一致的可能风险）；不能作为有效基线。

## 尝试 3：fallback 模型 DeepSeek-V4-Flash-DSpark（V4 架构）

- 模型：`DeepSeek-V4-Flash-DSpark`（`DeepseekV4ForCausalLM`，FP8 block 128×128，约 156GB，43 层，256 routed experts top-6，1M 上下文）
- 命令同上，仅换模型与 `--served-model-name deepseek-v4-flash-dspark`。
- 结果：21:04 左右 8 个 worker 全部报 `MXKW create queue block timeout`——此时原空闲的 8 张卡也已被其他任务占用（新的 `sglang::schedul` 进程占 0,1,4,5,8,9,12,13），16 张卡全部被占；终止。未加载模型。

## 结论与未完成项

- 已完成：新镜像拉取与 V41 支持验证、G0 环境采集、模型/镜像/硬件阻塞证据记录、`client_probe.py`/`probe_hosts.py` 准备。
- 未完成：**最小推理、prefill/decode、batch/context 扫描、TP/EP/DP 对比、profiling 逐层时间归因均未执行**（无性能数字）。
- 主要阻塞：
  1. 节点上存在非本任务的长时 GPU 任务（`sglang::schedul`，20:10 占 8 卡、21:00 占满 16 卡）；无法在不影响他人情况下使用 GPU。
  2. DeepSeek-V4.1-Flash-1214 在 0.33.0 镜像 + TP8 上 weight loading 100% 后长时间无响应（46 分钟），符合镜像 SPEC 对 FP8/FP4 分支未验证的提示；后续需换镜像/权重格式或在全空闲 16 卡/其他配置下复测。

## 下一步

1. 申请真正独占的 GPU（全部 16 卡空闲，或明确只分给我们 8 卡且不被其他任务抢占）。
2. 优先排查 V4.1 加载卡点：
   - 试 `--safetensors-load-strategy=prefetch` / 预热 page cache / 本地盘拷贝权重，排除 GPFS mmap 慢；
   - 试 `VLLM_USE_DEEP_GEMM_E8M0=1`、不同 `weight_block_size`/`expert_dtype=fp8` 的 Base/FP8 checkpoint；
   - 查看 vLLM-metax 0.33.0 V4.1 `load_weights` 在 FP4 experts 上是否有 CPU 慢路径；
   - 在 16 卡 FREE 条件下复测 TP16 与 TP8。
3. 若 V4.1 短期无法跑通，可先用 `DeepSeek-V4-Flash-DSpark`（156GB，FP8）做系统基准与 profiling（确认镜像/框架在 C600 上的正常吞吐），再回到 V4.1。
