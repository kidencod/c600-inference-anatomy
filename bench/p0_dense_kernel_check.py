#!/usr/bin/env python3
"""P0-C kernel numeric check for dense FP8 blockwise GEMM (128x128).

Run inside the vLLM container:
  python3 bench/p0_dense_kernel_check.py --model-dir "$MODEL_ROOT/llm/DeepSeek/DeepSeek-V4-Flash-Base"

Loads two real FP8 weight tensors from the checkpoint (wq_a, wq_b) via safetensors
mmap, constructs FP8 act with per-1x128 dynamic scales, runs vLLM/mctlass
block-scaled GEMM, and compares against a float32 dequantized reference using
exactly the same quantized inputs/scales.
"""
import argparse
import json
import math
import time

import torch
from safetensors import safe_open

from vllm_metax.model_executor.layers.quantization import _python_api_ops as mctlass_ops


def load_tensor(shard_path, key):
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def quantize_act_1x128(x_bf16):
    # x: [M,K] bf16 -> fp8_e4m3fn + fp32 scale [M, K/128]
    M, K = x_bf16.shape
    assert K % 128 == 0
    xb = x_bf16.float().view(M, K // 128, 128)
    amax = xb.abs().amax(dim=-1).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)  # [M, K/128]
    q = (xb / scale[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(M, K), scale


def dequant_act(q, scale):
    M, K = q.shape
    return (q.float().view(M, K // 128, 128) * scale[:, :, None]).view(M, K)


def dequant_weight(w, scale):
    # w: [N,K] fp8, scale: [N/128, K/128] fp32
    N, K = w.shape
    nb, kb = N // 128, K // 128
    return (w.float().view(nb, 128, kb, 128) * scale[:, None, :, None]).reshape(N, K)


def check_case(name, w_path, w_key, s_key, M_list, out_dtype=torch.bfloat16):
    w = load_tensor(w_path, w_key).cuda()
    s = load_tensor(w_path, s_key).cuda().float()
    assert w.dtype == torch.float8_e4m3fn, w.dtype
    N, K = w.shape
    assert s.shape == (N // 128, K // 128), (s.shape, N, K)
    w_deq = dequant_weight(w.cpu(), s.cpu()).float()
    out = []
    for M in M_list:
        torch.manual_seed(1234 + M)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
        a_q, a_s = quantize_act_1x128(x.cpu())
        a_q = a_q.cuda()
        a_s = a_s.cuda()
        a_deq = dequant_act(a_q.cpu(), a_s.cpu()).float()
        ref = a_deq @ w_deq.T  # float32 reference, [M,N]
        # actual kernel (output BF16 as in model's linear layers)
        y = mctlass_ops.cutlass_fp8_block_scaled_mm(
            a_q, w, a_s, s, out_dtype, group_size=128
        )
        # deterministic repeat
        y2 = mctlass_ops.cutlass_fp8_block_scaled_mm(
            a_q, w, a_s, s, out_dtype, group_size=128
        )
        det = bool(torch.equal(y, y2))
        yf = y.float().cpu()
        diff = (yf - ref).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        rel_l2 = (diff.norm() / ref.norm().clamp_min(1e-12)).item()
        cos = torch.nn.functional.cosine_similarity(
            yf.flatten(), ref.flatten(), dim=0
        ).item()
        # BF16 rounding of reference for scale context
        rel_l2_bf16_ref = (
            (ref.to(torch.bfloat16).float() - ref).norm() / ref.norm().clamp_min(1e-12)
        ).item()
        out.append({
            "tensor": name,
            "M": M, "N": N, "K": K,
            "out_dtype": str(out_dtype),
            "deterministic": det,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs,
            "rel_l2_err": rel_l2,
            "cosine": cos,
            "ref_bf16_cast_rel_l2": rel_l2_bf16_ref,
            "out_abs_mean": yf.abs().mean().item(),
            "ref_abs_mean": ref.abs().mean().item(),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard", default="model-00002-of-00046.safetensors")
    args = ap.parse_args()
    import os
    shard = os.path.join(args.model_dir, args.shard)
    cases = [
        ("layers.0.attn.wq_a", "layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale"),
        ("layers.0.attn.wq_b", "layers.0.attn.wq_b.weight", "layers.0.attn.wq_b.scale"),
    ]
    results = []
    for name, wk, sk in cases:
        for M in (1, 16, 128):
            pass
        results += check_case(name, shard, wk, sk, [1, 16, 128])
    for r in results:
        print(f"{r['tensor']} M={r['M']} N={r['N']} K={r['K']} det={r['deterministic']} "
              f"max_abs={r['max_abs_err']:.4g} mean_abs={r['mean_abs_err']:.4g} "
              f"rel_l2={r['rel_l2_err']:.4g} cosine={r['cosine']:.6f} "
              f"(bf16_cast_ref={r['ref_bf16_cast_rel_l2']:.4g})", flush=True)
    payload = {"cases": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
