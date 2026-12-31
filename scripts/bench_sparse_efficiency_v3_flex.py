#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoSH 长序列实验二（v3 FlexAttention 融合版）：
针对 v2 审阅与 SDPA 对比分析的全面升级：
  1. [窗口头融合] H2/H3/H4 (w=8, 32, 64) 合并为单次 PyTorch 2.6 FlexAttention 调用
                 (H=3, per-head mask_mod, BLOCK_SIZE=128, BlockMask 全局复用)，彻底消除 unfold 物化与小 kernel 碎片。
  2. [跨步头融合] H5/H6/H7 (s=4, 16, 64) 改为 reshape 成 s 条子序列 + F.scaled_dot_product_attention(is_causal=True)，
                 直走 T4 的 Memory-Efficient Attention 融合内核。
  3. [全局头保持] H1 (block_global, r_pos < i 严格小于) 与 H8 (pure_global, G=4) 维持轻量 O(N*R) / O(N*G) 算子。
  4. [路由无损加速] 新增数学 100% 等价的因子分解训练路由 (FactoredTrainingRouter)：
                 将 Linear(2D->D)([x; p_i]) 拆解为 W_x x + W_p p_i + b，零精度损失、MAC 骤降 13.7x、消除 [B,N,7,2D] 张量。
  5. [多维度对比组]
       - B1_dense_sdpa        : 8 头因果 SDPA 强基线
       - B3_moh_sdpa_orig     : 8 头因果 SDPA + 原训练版 [x; p_i] 路由（复现 v2 基准）
       - B3_moh_sdpa_factored : 8 头因果 SDPA + 数学等价因子分解路由
       - MoSH_flex_orig       : Flex(window) + SDPA(strided) + block/pure_global + 原训练版路由（隔离纯注意力内核收益）
       - MoSH_flex_factored   : Flex(window) + SDPA(strided) + block/pure_global + 数学等价因子分解路由（零精度损失完整优化）
       - MoSH_flex_lite       : 同上融合稀疏注意力 + 轻量化线性打分路由 Linear(D->7)（展示路由简化后的效率上限）

T4 16GB (PyTorch 2.6+) 推荐用法：
  # 1) 前向 + 反向数值一致性全检（含 FlexAttention 窗口头、SDPA 跨步头、全局头、因子分解路由）
  python bench_sparse_efficiency_v3_flex.py --parity_check

  # 2) 扫描 256 ~ 16384 长度（T4 16GB 建议 batch_size=4；若 16384 显存紧张可降为 batch_size=2）
  python bench_sparse_efficiency_v3_flex.py --seq_lens 256 512 1024 2048 4096 8192 16384 --batch_size 4 --warmup 5 --iters 30
"""

import argparse
import contextlib
import csv
import gc
import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 避免多序列长度扫描触发 torch.compile 默认 8 次重编译上限
if hasattr(torch, "_dynamo"):
    torch._dynamo.config.cache_size_limit = 64

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAS_FLEX_ATTN = True
except ImportError:
    flex_attention = None
    create_block_mask = None
    HAS_FLEX_ATTN = False


# =========================================================
# 1. FlexAttention 3-Head 融合窗口头 (H2: w=8, H3: w=32, H4: w=64)
# =========================================================
_COMPILED_FLEX = None
_BLOCK_MASK_CACHE: Dict[Tuple[int, str], object] = {}


def _window_3heads_mask_mod(b, h, q_idx, kv_idx):
    w = torch.where(h == 0, 8, torch.where(h == 1, 32, 64))
    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w)


def get_window_3heads_block_mask(seq_len: int, device: torch.device):
    assert HAS_FLEX_ATTN, "FlexAttention 需要 PyTorch >= 2.5 (推荐 2.6+cu124)"
    key = (seq_len, str(device))
    if key not in _BLOCK_MASK_CACHE:
        _BLOCK_MASK_CACHE[key] = create_block_mask(
            _window_3heads_mask_mod,
            B=None,
            H=3,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
            BLOCK_SIZE=128,
        )
    return _BLOCK_MASK_CACHE[key]


def window_flex_3heads(q3: torch.Tensor, k3: torch.Tensor, v3: torch.Tensor) -> torch.Tensor:
    """
    q3, k3, v3: [B, 3, N, Dh] (分别对应 w=8, 32, 64 三个窗口头)
    通过单次编译后的 FlexAttention Triton 内核并行完成 3 个异构窗口头计算。
    """
    global _COMPILED_FLEX
    assert HAS_FLEX_ATTN, "FlexAttention 不可用，请在 PyTorch 2.6+ 环境下运行"
    if _COMPILED_FLEX is None:
        _COMPILED_FLEX = torch.compile(flex_attention)
    N = q3.size(2)
    bm = get_window_3heads_block_mask(N, q3.device)
    return _COMPILED_FLEX(q3.contiguous(), k3.contiguous(), v3.contiguous(), block_mask=bm)


# =========================================================
# 2. SDPA 融合跨步头 & 轻量全局头
# =========================================================
def strided_sdpa_head(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: int) -> torch.Tensor:
    """
    q, k, v: [B, N, Dh] -> 按余数 mod s 重排为 s 条长度为 M=N//s 的独立因果子序列，
    直接调用融合 SDPA(is_causal=True)（T4 上走 Memory-Efficient Attention）。
    """
    B, N, Dh = q.shape
    assert N % s == 0, f"seq_len {N} must be divisible by stride {s}"
    M = N // s
    qs = q.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    ks = k.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    vs = v.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    out = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
    return out.view(B, s, M, Dh).permute(0, 2, 1, 3).reshape(B, N, Dh)


def block_global_causal_head(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    block_size: int = 64, rep_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """H1 块全局：每 64 位取 1 个代表，严格小于 r_pos < i 避免代表位重复计入 self。"""
    B, N, Dh = q.shape
    k_rep = k[:, ::block_size, :]
    v_rep = v[:, ::block_size, :]
    R = k_rep.size(1)

    rep_scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(Dh)
    if rep_valid_mask is None:
        i_idx = torch.arange(N, device=q.device).unsqueeze(1)
        r_pos = (torch.arange(R, device=q.device) * block_size).unsqueeze(0)
        rep_valid_mask = r_pos < i_idx
    rep_scores = rep_scores.masked_fill(~rep_valid_mask.unsqueeze(0), float("-inf"))

    self_score = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(Dh)
    all_scores = torch.cat([rep_scores, self_score], dim=-1)
    attn = F.softmax(all_scores, dim=-1)

    out_rep = torch.matmul(attn[:, :, :R], v_rep)
    out_self = attn[:, :, R:] * v
    return out_rep + out_self


def pure_global_head(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """H8 纯全局：G=4 个动态全局 token 与全序列交互，普通 token 仅关注 G 个全局 token + 自身。"""
    B, N, Dh = q.shape
    G = gq.size(1)
    scale = 1.0 / math.sqrt(Dh)

    k_all = torch.cat([gk, k], dim=1)
    v_all = torch.cat([gv, v], dim=1)
    g_scores = torch.matmul(gq, k_all.transpose(-2, -1)) * scale
    g_attn = F.softmax(g_scores, dim=-1)
    g_out = torch.matmul(g_attn, v_all)

    x_to_g = torch.matmul(q, gk.transpose(-2, -1)) * scale
    x_self = (q * k).sum(dim=-1, keepdim=True) * scale
    x_attn = F.softmax(torch.cat([x_to_g, x_self], dim=-1), dim=-1)
    x_out = torch.matmul(x_attn[:, :, :G], gv) + x_attn[:, :, G:] * v
    return x_out, g_out


# =========================================================
# 3. 三种路由模块（原版 / 数学等价因子分解版 / 轻量线性版）
# =========================================================
class OriginalTrainingRouter(nn.Module):
    """原训练版路由：构造 [B, N, R, 2D] 后经 Linear(2D->D)->GELU->Linear(D->1)。"""
    def __init__(self, d_model: int, num_routed: int):
        super().__init__()
        self.d_model = d_model
        self.num_routed = num_routed
        self.pattern_emb = nn.Parameter(torch.randn(num_routed, d_model) * 0.02)
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        x_exp = x.unsqueeze(2).expand(B, N, self.num_routed, D)
        p_exp = self.pattern_emb.view(1, 1, self.num_routed, D).expand(B, N, self.num_routed, D)
        return self.net(torch.cat([x_exp, p_exp], dim=-1)).squeeze(-1)


class FactoredTrainingRouter(nn.Module):
    """
    与 OriginalTrainingRouter 数学 100% 等价的因子分解实现：
      Linear(2D->D)([x; p_i]) == W_x x + W_p p_i + b
    每 token 仅算 1 次 D->D 投影（不再重复 7 次 2D->D），MAC 减少 13.7x 且不物化 [B, N, R, 2D]。
    """
    def __init__(self, d_model: int, num_routed: int):
        super().__init__()
        self.d_model = d_model
        self.num_routed = num_routed
        self.pattern_emb = nn.Parameter(torch.randn(num_routed, d_model) * 0.02)
        self.fc1_x = nn.Linear(d_model, d_model, bias=True)
        self.fc1_p = nn.Linear(d_model, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hx = self.fc1_x(x)                    # [B, N, D]
        hp = self.fc1_p(self.pattern_emb)     # [R, D]
        hidden = F.gelu(hx.unsqueeze(2) + hp.view(1, 1, self.num_routed, self.d_model))
        return self.fc2(hidden).squeeze(-1)   # [B, N, R]


class LiteLinearRouter(nn.Module):
    """轻量化线性路由：单层 Linear(D -> R)，展示路由结构简化后的效率上限。"""
    def __init__(self, d_model: int, num_routed: int):
        super().__init__()
        self.proj = nn.Linear(d_model, num_routed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# =========================================================
# 4. 前向 + 反向数值一致性全检 (Parity Check)
# =========================================================
def _ref_masked_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
    Dh = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
    scores = scores.masked_fill(~allow_mask.unsqueeze(0), float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


def run_parity_check():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Forward + Backward Parity Check (device={device}, fp32, B=2, N=256, Dh=32) ===")
    torch.manual_seed(0)
    B, N, Dh, G = 2, 256, 32, 4
    idx = torch.arange(N, device=device)
    i_idx, j_idx = idx.unsqueeze(1), idx.unsqueeze(0)
    causal = j_idx <= i_idx

    all_passed = True
    print(f"{'Component':<24} {'Fwd MaxDiff':>13} {'dQ/dX Diff':>13} {'dK/dW Diff':>13} {'dV/dP Diff':>13} {'Status':>8}")
    print("-" * 88)

    # A. 检查 Strided SDPA & Block Global
    attn_tests = [
        ("strided_sdpa_s4",  lambda q, k, v: strided_sdpa_head(q, k, v, 4),  causal & (((i_idx - j_idx) % 4 == 0) | (i_idx == j_idx))),
        ("strided_sdpa_s16", lambda q, k, v: strided_sdpa_head(q, k, v, 16), causal & (((i_idx - j_idx) % 16 == 0) | (i_idx == j_idx))),
        ("strided_sdpa_s64", lambda q, k, v: strided_sdpa_head(q, k, v, 64), causal & (((i_idx - j_idx) % 64 == 0) | (i_idx == j_idx))),
        ("block_global_64",  lambda q, k, v: block_global_causal_head(q, k, v, 64), causal & ((j_idx % 64 == 0) | (i_idx == j_idx))),
    ]
    for name, fn, allow_mask in attn_tests:
        q0, k0, v0 = torch.randn(B, N, Dh, device=device), torch.randn(B, N, Dh, device=device), torch.randn(B, N, Dh, device=device)
        grad_out = torch.randn(B, N, Dh, device=device)

        q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        q2, k2, v2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)

        out_sp = fn(q1, k1, v1)
        out_ref = _ref_masked_attn(q2, k2, v2, allow_mask)
        out_sp.backward(grad_out)
        out_ref.backward(grad_out)

        fd = (out_sp - out_ref).abs().max().item()
        dq = (q1.grad - q2.grad).abs().max().item()
        dk = (k1.grad - k2.grad).abs().max().item()
        dv = (v1.grad - v2.grad).abs().max().item()
        ok = max(fd, dq, dk, dv) < 1e-4
        all_passed = all_passed and ok
        print(f"{name:<24} {fd:>13.2e} {dq:>13.2e} {dk:>13.2e} {dv:>13.2e} {'PASS' if ok else 'FAIL':>8}")

    # B. 检查 Pure Global (G=4)
    q0, k0, v0 = torch.randn(B, N, Dh, device=device), torch.randn(B, N, Dh, device=device), torch.randn(B, N, Dh, device=device)
    gq0, gk0, gv0 = torch.randn(B, G, Dh, device=device), torch.randn(B, G, Dh, device=device), torch.randn(B, G, Dh, device=device)
    gx_out, gg_out = torch.randn(B, N, Dh, device=device), torch.randn(B, G, Dh, device=device)

    q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    gq1, gk1, gv1 = gq0.clone().requires_grad_(True), gk0.clone().requires_grad_(True), gv0.clone().requires_grad_(True)
    x_sp, g_sp = pure_global_head(q1, k1, v1, gq1, gk1, gv1)
    (x_sp * gx_out).sum().add((g_sp * gg_out).sum()).backward()

    q2, k2, v2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    gq2, gk2, gv2 = gq0.clone().requires_grad_(True), gk0.clone().requires_grad_(True), gv0.clone().requires_grad_(True)
    mask_h8 = torch.zeros((G + N, G + N), dtype=torch.bool, device=device)
    mask_h8[:G, :] = True
    mask_h8[G:, :G] = True
    mask_h8[G + idx, G + idx] = True
    cat_ref = _ref_masked_attn(
        torch.cat([gq2, q2], dim=1), torch.cat([gk2, k2], dim=1), torch.cat([gv2, v2], dim=1), mask_h8
    )
    g_ref, x_ref = cat_ref[:, :G, :], cat_ref[:, G:, :]
    (x_ref * gx_out).sum().add((g_ref * gg_out).sum()).backward()

    fd = max((x_sp - x_ref).abs().max().item(), (g_sp - g_ref).abs().max().item())
    dq = max((q1.grad - q2.grad).abs().max().item(), (gq1.grad - gq2.grad).abs().max().item())
    dk = max((k1.grad - k2.grad).abs().max().item(), (gk1.grad - gk2.grad).abs().max().item())
    dv = max((v1.grad - v2.grad).abs().max().item(), (gv1.grad - gv2.grad).abs().max().item())
    ok = max(fd, dq, dk, dv) < 1e-4
    all_passed = all_passed and ok
    print(f"{'pure_global_G4':<24} {fd:>13.2e} {dq:>13.2e} {dk:>13.2e} {dv:>13.2e} {'PASS' if ok else 'FAIL':>8}")

    # C. 检查 FlexAttention 3-Head Window (仅在 PyTorch 2.5+ 且 CUDA 可用时执行)
    if HAS_FLEX_ATTN and device.type == "cuda":
        q0 = torch.randn(B, 3, N, Dh, device=device)
        k0 = torch.randn(B, 3, N, Dh, device=device)
        v0 = torch.randn(B, 3, N, Dh, device=device)
        grad_out = torch.randn(B, 3, N, Dh, device=device)

        q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        q2, k2, v2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)

        out_flex = window_flex_3heads(q1, k1, v1)
        ref_heads = []
        for h_i, w in enumerate((8, 32, 64)):
            m = causal & ((i_idx - j_idx) < w)
            ref_heads.append(_ref_masked_attn(q2[:, h_i], k2[:, h_i], v2[:, h_i], m))
        out_ref = torch.stack(ref_heads, dim=1)

        out_flex.backward(grad_out)
        out_ref.backward(grad_out)

        fd = (out_flex - out_ref).abs().max().item()
        dq = (q1.grad - q2.grad).abs().max().item()
        dk = (k1.grad - k2.grad).abs().max().item()
        dv = (v1.grad - v2.grad).abs().max().item()
        ok = max(fd, dq, dk, dv) < 1e-4
        all_passed = all_passed and ok
        print(f"{'window_flex_3heads':<24} {fd:>13.2e} {dq:>13.2e} {dk:>13.2e} {dv:>13.2e} {'PASS' if ok else 'FAIL':>8}")
    else:
        print(f"{'window_flex_3heads':<24} {'(SKIP: need CUDA + PyTorch 2.6 FlexAttention)':>56}")

    # D. 检查 FactoredTrainingRouter vs OriginalTrainingRouter 数学完全等价性
    D_r, R = 256, 7
    r_orig = OriginalTrainingRouter(D_r, R).to(device)
    r_fact = FactoredTrainingRouter(D_r, R).to(device)
    with torch.no_grad():
        r_fact.pattern_emb.copy_(r_orig.pattern_emb)
        r_fact.fc1_x.weight.copy_(r_orig.net[0].weight[:, :D_r])
        r_fact.fc1_x.bias.copy_(r_orig.net[0].bias)
        r_fact.fc1_p.weight.copy_(r_orig.net[0].weight[:, D_r:])
        r_fact.fc2.weight.copy_(r_orig.net[2].weight)
        r_fact.fc2.bias.copy_(r_orig.net[2].bias)

    x0 = torch.randn(B, N, D_r, device=device)
    g_logits = torch.randn(B, N, R, device=device)
    x1, x2 = x0.clone().requires_grad_(True), x0.clone().requires_grad_(True)
    o1 = r_orig(x1)
    o2 = r_fact(x2)
    o1.backward(g_logits)
    o2.backward(g_logits)

    fd = (o1 - o2).abs().max().item()
    dx = (x1.grad - x2.grad).abs().max().item()
    dw = max(
        (r_fact.fc1_x.weight.grad - r_orig.net[0].weight.grad[:, :D_r]).abs().max().item(),
        (r_fact.fc1_p.weight.grad - r_orig.net[0].weight.grad[:, D_r:]).abs().max().item(),
    )
    dp = (r_fact.pattern_emb.grad - r_orig.pattern_emb.grad).abs().max().item()
    ok = max(fd, dx, dw, dp) < 1e-4
    all_passed = all_passed and ok
    print(f"{'factored_vs_orig_router':<24} {fd:>13.2e} {dx:>13.2e} {dw:>13.2e} {dp:>13.2e} {'PASS' if ok else 'FAIL':>8}")

    if not all_passed:
        raise RuntimeError("Parity check FAILED!")
    print("\nALL AVAILABLE FORWARD + BACKWARD PARITY CHECKS PASSED!\n")


# =========================================================
# 5. 统一测试模型（4 层 / d=256 / 8 头 / d_ff=512）
# =========================================================
class BenchAttentionV3(nn.Module):
    def __init__(self, mode: str, seq_len: int, d_model: int = 256, n_heads: int = 8, num_global: int = 4):
        super().__init__()
        self.mode = mode
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.num_global = num_global

        self.is_dense_sdpa = mode in ("B1_dense_sdpa", "B3_moh_sdpa_orig", "B3_moh_sdpa_factored")
        self.use_routing = (mode != "B1_dense_sdpa")
        self.has_h8 = not self.is_dense_sdpa

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.num_routed = 7
        if self.use_routing:
            if mode.endswith("_orig"):
                self.router = OriginalTrainingRouter(d_model, self.num_routed)
            elif mode.endswith("_factored"):
                self.router = FactoredTrainingRouter(d_model, self.num_routed)
            elif mode.endswith("_lite"):
                self.router = LiteLinearRouter(d_model, self.num_routed)
            else:
                raise ValueError(f"Unknown router suffix in mode: {mode}")
            self.alpha_net = nn.Linear(d_model, 2)

        if not self.is_dense_sdpa:
            pos = torch.arange(seq_len).unsqueeze(1)
            R = (seq_len + 63) // 64
            r_pos = (torch.arange(R) * 64).unsqueeze(0)
            self.register_buffer("rep_valid_64", r_pos < pos, persistent=False)

    def forward(self, x: torch.Tensor, g: Optional[torch.Tensor] = None):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, N, H, Dh]

        new_g = g
        if self.is_dense_sdpa:
            qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            h_cat = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)
        else:
            # H1: 块全局 (每64取代表, 共享常开)
            h1 = block_global_causal_head(q[:, :, 0], k[:, :, 0], v[:, :, 0], 64, self.rep_valid_64)

            # H2-H4: 3 个异构窗口头 (w=8, 32, 64) 合并为单次 FlexAttention 调用
            q_win = q[:, :, 1:4, :].transpose(1, 2)  # [B, 3, N, Dh]
            k_win = k[:, :, 1:4, :].transpose(1, 2)
            v_win = v[:, :, 1:4, :].transpose(1, 2)
            h_win = window_flex_3heads(q_win, k_win, v_win).transpose(1, 2)  # [B, N, 3, Dh]

            # H5-H7: 3 个跨步头 (s=4, 16, 64) 走 reshape + SDPA 融合内核
            h5 = strided_sdpa_head(q[:, :, 4], k[:, :, 4], v[:, :, 4], 4)
            h6 = strided_sdpa_head(q[:, :, 5], k[:, :, 5], v[:, :, 5], 16)
            h7 = strided_sdpa_head(q[:, :, 6], k[:, :, 6], v[:, :, 6], 64)

            # H8: 纯全局 (4 个动态更新全局 token)
            g_qkv = self.qkv(g).view(B, self.num_global, 3, self.n_heads, self.head_dim)
            gq, gk, gv = g_qkv.unbind(dim=2)
            h8, g_out = pure_global_head(
                q[:, :, 7], k[:, :, 7], v[:, :, 7],
                gq[:, :, 7], gk[:, :, 7], gv[:, :, 7],
            )
            w_o_h8 = self.out_proj.weight[:, 7 * self.head_dim : 8 * self.head_dim]
            new_g = g + F.linear(g_out, w_o_h8)

            h_cat = torch.cat(
                [h1.unsqueeze(2), h_win, h5.unsqueeze(2), h6.unsqueeze(2), h7.unsqueeze(2), h8.unsqueeze(2)],
                dim=2,
            )  # [B, N, 8, Dh]

        if not self.use_routing:
            out = self.out_proj(h_cat.reshape(B, N, D))
        else:
            logits = self.router(x)  # [B, N, 7]
            probs = F.softmax(logits, dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=2, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)

            alphas = F.softmax(self.alpha_net(x), dim=-1)  # [B, N, 2]
            w_shared = alphas[:, :, 0:1].unsqueeze(-1)
            w_routed = (alphas[:, :, 1:2] * route_w).unsqueeze(-1)
            head_scales = torch.cat([w_shared, w_routed], dim=2)  # [B, N, 8, 1]
            out = self.out_proj((h_cat * head_scales).reshape(B, N, D))

        return out, new_g


class BenchModelV3(nn.Module):
    def __init__(self, mode: str, seq_len: int, n_layers: int = 4, d_model: int = 256, n_heads: int = 8, d_ff: int = 512):
        super().__init__()
        self.has_global = not mode.startswith(("B1_", "B3_"))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "attn": BenchAttentionV3(mode, seq_len, d_model, n_heads),
                "ln2": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)),
            })
            for _ in range(n_layers)
        ])
        if self.has_global:
            self.global_init = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)

    def forward(self, x: torch.Tensor):
        B = x.size(0)
        g = self.global_init.expand(B, -1, -1) if self.has_global else None
        for blk in self.layers:
            a, g = blk["attn"](blk["ln1"](x), g)
            x = x + a
            x = x + blk["ffn"](blk["ln2"](x))
        return x


# =========================================================
# 6. 测速与峰值显存扫描
# =========================================================
def run_one_benchmark(mode: str, seq_len: int, batch_size: int, warmup: int, iters: int, device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = BenchModelV3(mode=mode, seq_len=seq_len).to(device)
    x = torch.randn(batch_size, seq_len, 256, device=device, requires_grad=True)
    use_amp = (device.type == "cuda")

    try:
        # 提前触发 BlockMask 构造与首次 Triton 编译，避免计入稳态耗时
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with amp_ctx:
                y = model(x)
                loss = y.sum()
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with amp_ctx:
                y = model(x)
                loss = y.sum()
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) / iters * 1000.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        status = "OK"
    except torch.cuda.OutOfMemoryError:
        elapsed_ms, peak_mb, status = -1.0, -1.0, "OOM"
    finally:
        del model, x
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "mode": mode,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "ms_per_step": round(elapsed_ms, 2),
        "peak_mem_MB": round(peak_mb, 1),
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity_check", action="store_true", help="仅运行前向+反向梯度一致性检验")
    parser.add_argument("--seq_lens", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192, 16384])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument(
        "--modes", type=str, nargs="+",
        default=[
            "B1_dense_sdpa",
            "B3_moh_sdpa_orig",
            "B3_moh_sdpa_factored",
            "MoSH_flex_orig",
            "MoSH_flex_factored",
            "MoSH_flex_lite",
        ],
    )
    parser.add_argument("--out_csv", type=str, default="bench_sparse_efficiency_v3_flex.csv")
    args = parser.parse_args()

    if args.parity_check:
        run_parity_check()
        return

    run_parity_check()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking v3 (FlexAttention) on {device} | PyTorch {torch.__version__} | batch_size={args.batch_size}\n", flush=True)

    rows = []
    print(f"{'Mode':<24} {'SeqLen':>8} {'ms/step':>10} {'Peak(MB)':>10} {'Status':>8}")
    print("-" * 66)
    for n in args.seq_lens:
        for m in args.modes:
            if m.startswith("MoSH_flex") and not HAS_FLEX_ATTN:
                print(f"{m:<24} {n:>8} {'SKIP':>10} {'SKIP':>10} {'NO_FLEX':>8}", flush=True)
                continue
            r = run_one_benchmark(m, n, args.batch_size, args.warmup, args.iters, device)
            rows.append(r)
            ms_str = f"{r['ms_per_step']:.2f}" if r["status"] == "OK" else "OOM"
            mem_str = f"{r['peak_mem_MB']:.1f}" if r["status"] == "OK" else "OOM"
            print(f"{m:<24} {n:>8} {ms_str:>10} {mem_str:>10} {r['status']:>8}", flush=True)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "seq_len", "batch_size", "ms_per_step", "peak_mem_MB", "status"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nv3 FlexAttention 微基准完成！结果已保存至：{args.out_csv}")


if __name__ == "__main__":
    main()
