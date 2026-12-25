#!/usr/bin/env python3
"""P0-C kernel numeric check for Triton FP8 blockwise MoE (128x128).

Synthetic small problem sizes but the exact same Triton fused_experts code path /
quant config as V4-Flash-Base when MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0.
Compares kernel output against a float32 dequantized reference using the same
FP8-quantized activations / dequantized weights.
"""
import argparse
import json
import os

import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm_metax.model_executor.layers.fused_moe.fused_moe import fused_experts


def quantize_act_1x128(x):
    M, K = x.shape
    xb = x.float().view(M, K // 128, 128)
    scale = (xb.abs().amax(dim=-1).clamp_min(1e-12) / 448.0).to(torch.float32)
    q = (xb / scale[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(M, K)
    return q, scale


def dequant_act(q, scale):
    M, K = q.shape
    return (q.float().view(M, K // 128, 128) * scale[:, :, None]).view(M, K)


def dequant_block2d(w, scale):
    # w [E, N, K], scale [E, N/128, K/128]
    E, N, K = w.shape
    nb, kb = N // 128, K // 128
    return (w.float().view(E, nb, 128, kb, 128) * scale[:, :, None, :, None]).reshape(E, N, K)


def reference(hidden_deq, w1_deq, w2_deq, topk_weights, topk_ids, inter):
    # hidden_deq [M,K] fp32; w1 [E, 2*inter, K]; w2 [E, K, inter]
    M, K = hidden_deq.shape
    out = torch.zeros(M, K, dtype=torch.float32)
    for m in range(M):
        for j in range(topk_ids.shape[1]):
            e = int(topk_ids[m, j].item())
            w = float(topk_weights[m, j].item())
            g1 = hidden_deq[m] @ w1_deq[e].T  # [2*inter]
            gate = g1[:inter]
            up = g1[inter:]
            act = torch.nn.functional.silu(gate) * up  # [inter]
            y = act @ w2_deq[e].T  # [K]
            out[m] += w * y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--E", type=int, default=4)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=256)
    ap.add_argument("--topk", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(42)
    device = "cuda"
    E, K, inter, topk = args.E, args.K, args.inter, args.topk
    w1_s = (torch.rand(E, 2 * inter // 128, K // 128, device=device) * 0.02 + 0.01).float()
    w2_s = (torch.rand(E, K // 128, inter // 128, device=device) * 0.02 + 0.01).float()
    w1_q = torch.randn(E, 2 * inter, K, device=device).clamp(-448, 448).to(torch.float8_e4m3fn)
    w2_q = torch.randn(E, K, inter, device=device).clamp(-448, 448).to(torch.float8_e4m3fn)
    results = []
    for M in (1, 8, 32):
        torch.manual_seed(100 + M)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.5
        x_q_cpu, x_s_cpu = quantize_act_1x128(x.cpu())
        x_q = x_q_cpu.cuda()
        x_s = x_s_cpu.cuda()
        topk_ids = torch.randint(0, E, (M, topk), device=device, dtype=torch.int32)
        topk_weights = torch.rand(M, topk, device=device, dtype=torch.float32)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        qc = FusedMoEQuantConfig.make(
            quant_dtype=torch.float8_e4m3fn,
            block_shape=[128, 128],
            w1_scale=w1_s,
            w2_scale=w2_s,
        )
        y = fused_experts(
            x,
            w1_q,
            w2_q,
            topk_weights,
            topk_ids,
            inplace=False,
            quant_config=qc,
        )
        # Dequantized reference
        w1_ref = dequant_block2d(w1_q.cpu(), w1_s.cpu()).float()
        w2_ref = dequant_block2d(w2_q.cpu(), w2_s.cpu()).float()
        x_ref = dequant_act(x_q_cpu, x_s_cpu).float()
        y_ref = reference(x_ref, w1_ref, w2_ref, topk_weights.cpu(), topk_ids.cpu(), inter)
        yf = y.float().cpu()
        diff = (yf - y_ref).abs()
        results.append({
            "M": M, "E": E, "K": K, "inter": inter, "topk": topk,
            "max_abs_err": diff.max().item(),
            "mean_abs_err": diff.mean().item(),
            "rel_l2_err": (diff.norm() / y_ref.norm().clamp_min(1e-12)).item(),
            "cosine": torch.nn.functional.cosine_similarity(yf.flatten(), y_ref.flatten(), dim=0).item(),
            "out_abs_mean": yf.abs().mean().item(),
            "ref_abs_mean": y_ref.abs().mean().item(),
        })
        print(f"MoE M={M} E={E} K={K} inter={inter} topk={topk} max_abs={diff.max().item():.4g} "
              f"mean_abs={diff.mean().item():.4g} rel_l2={(diff.norm()/y_ref.norm().clamp_min(1e-12)).item():.4g} "
              f"cosine={torch.nn.functional.cosine_similarity(yf.flatten(), y_ref.flatten(), dim=0).item():.6f}", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"cases": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
