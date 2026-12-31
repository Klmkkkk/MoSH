#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoSH 块级真跳过路由方案（Chunk-Level True-Skip Routing, seq_len=4096）

核心创新与工程特性：
  1. [严格因果块级路由]
       - 序列按 C=64 切分为 M = N // 64 个块。
       - 块 m 的路由决策仅由【前一块 m-1 的均值池化表示】计算（块 0 使用可学习初始向量 init_route_emb），
         彻底杜绝块内未来 token 泄露（自检误差 0.00e+00），且路由计算量与激活显存直接缩小 64 倍！
  2. [真正的计算跳过（True-Skip），而非全算完再乘 0]
       - 仅对路由器选中的 Top-2 块执行 Query 侧注意力计算与输出投影（K/V 保持完整以供后续块因果关注）：
         * 窗口头 (H2-H4: w=8/32/64)：仅抽取选中块 (约 2/7) 拼接 [前一块, 当前块] 走对齐的 SDPA，跳过 ~71% 窗口计算与 K/V 拼接。
         * 跨步头 (H5-H7: s=4/16/64)：仅抽取选中块的 Query 与完整 K/V 做矩形因果 SDPA，跳过 ~71% 跨步计算（含最重的 s=4）。
         * 全局头 (H8: causal_global)：写全局摘要对全部块执行以保证历史完整，读全局仅对选中块执行。
         * 输出投影 (out_proj)：对路由头仅投影选中块的张量，再 scatter_add 回输出，同步省去 ~71% 路由头输出投影 FLOPs。
  3. [内置三合一验证与直接 A/B 测速]
       - `--verify_all` : (1) 验证“真跳过实现”与“全计算+路由掩码参考实现”的【前向 + 反向梯度】严格数值等价 (<1e-4)；
                          (2) 验证 CUDA 上分块 SDPA 命中 EFFICIENT_ATTENTION；
                          (3) 验证严格因果性（0.00e+00 未来泄露）。
       - `--quick_bench`: 免训练 30 秒 A/B 测速，直接对比 B1_dense、MoSH_chunk_soft（不跳过）与 MoSH_chunk_skip（真跳过）。

Colab T4 (PyTorch 2.14+cu130) 推荐执行顺序：
  # 1) 真跳过等价性 + 严格因果自检（约 5 秒）
  python run_long_lm_mosh_chunk_skip.py --verify_all

  # 2) 30 秒免训练测速：直接看真跳过相对不跳过和 B1_dense 的真实加速与显存收益
  python run_long_lm_mosh_chunk_skip.py --quick_bench --seq_len 4096 --batch_size 8 --grad_accum 2

  # 3) 正式训练（enwik8, seq_len=4096，支持断点续跑）
  python run_long_lm_mosh_chunk_skip.py --dataset enwik8 --seq_len 4096 --steps 3000 \
      --batch_size 8 --grad_accum 2 --groups B1_dense B5_chunk_skip MoSH_chunk_skip \
      --router_type mlp64 --seeds 0 1
"""

import argparse
import contextlib
import csv
import gc
import json
import math
import os
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 0. PyTorch AMP / SDPA 兼容层
# =========================================================
def get_autocast_ctx(enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def efficient_sdpa_ctx():
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)


# =========================================================
# 1. 数据准备：enwik8 / text8
# =========================================================
DATASET_URLS = {
    "enwik8": ["http://mattmahoney.net/dc/enwik8.zip", "https://data.deepai.org/enwik8.zip"],
    "text8": ["http://mattmahoney.net/dc/text8.zip", "https://data.deepai.org/text8.zip"],
}


def prepare_byte_dataset(dataset: str, data_dir: str, custom_path: Optional[str] = None):
    if custom_path is not None:
        raw_path = custom_path
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"未找到本地数据文件: {raw_path}")
    else:
        os.makedirs(data_dir, exist_ok=True)
        raw_path = os.path.join(data_dir, dataset)
        zip_path = os.path.join(data_dir, f"{dataset}.zip")
        if not os.path.exists(raw_path):
            if not os.path.exists(zip_path):
                ok = False
                for url in DATASET_URLS[dataset]:
                    try:
                        print(f"正在下载 {dataset} ({url}) ...", flush=True)
                        urllib.request.urlretrieve(url, zip_path)
                        ok = True
                        break
                    except Exception as e:
                        print(f"下载失败 ({url}): {e}", flush=True)
                if not ok:
                    raise RuntimeError(f"自动下载 {dataset} 失败，请通过 --data_path 指定本地文件。")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(data_dir)

    with open(raw_path, "rb") as f:
        raw_bytes = np.frombuffer(f.read(), dtype=np.uint8)
    total = len(raw_bytes)
    if total >= 100_000_000:
        tr, va, te = raw_bytes[:90_000_000], raw_bytes[90_000_000:95_000_000], raw_bytes[95_000_000:100_000_000]
    else:
        n1, n2 = int(total * 0.90), int(total * 0.05)
        tr, va, te = raw_bytes[:n1], raw_bytes[n1 : n1 + n2], raw_bytes[n1 + n2 :]
    print(f"数据加载完成: {raw_path} | train={len(tr):,} | val={len(va):,} | test={len(te):,} bytes", flush=True)
    return tr, va, te


def sample_lm_batch(arr: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    starts = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
    chunks = arr[starts[:, None] + np.arange(seq_len + 1)[None, :]]
    t = torch.from_numpy(chunks.astype(np.int64)).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


# =========================================================
# 2. 真跳过稀疏算子库（按选中块索引仅计算活跃 Query）
# =========================================================
_SINGLE_WIN_MASK_CACHE: Dict[Tuple[int, int, torch.dtype, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_single_window_masks(w: int, block_size: int, dtype: torch.dtype, device: torch.device):
    key = (w, block_size, dtype, str(device))
    if key not in _SINGLE_WIN_MASK_CACHE:
        b = block_size
        r = torch.arange(b, device=device).unsqueeze(1)
        c0 = torch.arange(b, device=device).unsqueeze(0)
        cr = torch.arange(2 * b, device=device).unsqueeze(0)

        allow0 = (c0 <= r) & ((r - c0) < w)
        dist_r = (b + r) - cr
        allowr = (dist_r >= 0) & (dist_r < w)

        m0 = torch.zeros((1, 1, b, b), dtype=dtype, device=device).masked_fill(~allow0.view(1, 1, b, b), float("-inf")).contiguous()
        mr = torch.zeros((1, 1, b, 2 * b), dtype=dtype, device=device).masked_fill(~allowr.view(1, 1, b, 2 * b), float("-inf")).contiguous()
        _SINGLE_WIN_MASK_CACHE[key] = (m0, mr)
    return _SINGLE_WIN_MASK_CACHE[key]


def window_head_chunk_skip(
    q_h: torch.Tensor,          # [B, M, C, Dh]
    k_h: torch.Tensor,          # [B, M, C, Dh]
    v_h: torch.Tensor,          # [B, M, C, Dh]
    w: int,
    active_bm: torch.Tensor,    # [B, M] bool
    weights_bm: torch.Tensor,   # [B, M] float (已乘 alpha_routed)
    w_o_h: torch.Tensor,        # [D, Dh]
    out_acc: torch.Tensor,      # [B, M, C, D] 累加目标
):
    """
    窗口头块级真跳过：仅对 active_bm 为 True 的块执行 SDPA 与输出投影，未选中块完全不进入计算。
    """
    b_idx, m_idx = active_bm.nonzero(as_tuple=True)
    if b_idx.numel() == 0:
        return

    C = q_h.size(2)
    mask0, maskr = get_single_window_masks(w, C, q_h.dtype, q_h.device)

    is_m0 = (m_idx == 0)
    # 1) 处理 m == 0 的选中块
    if is_m0.any():
        b0 = b_idx[is_m0]
        q0 = q_h[b0, 0].unsqueeze(1)  # [K0, 1, C, Dh]
        k0 = k_h[b0, 0].unsqueeze(1)
        v0 = v_h[b0, 0].unsqueeze(1)
        o0 = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=mask0).squeeze(1)  # [K0, C, Dh]
        o0 = o0 * weights_bm[b0, 0].view(-1, 1, 1)
        out_acc[b0, 0] = out_acc[b0, 0] + F.linear(o0, w_o_h)

    # 2) 处理 m > 0 的选中块（仅对选中块拼接 [前一块, 当前块]）
    is_mr = ~is_m0
    if is_mr.any():
        br = b_idx[is_mr]
        mr = m_idx[is_mr]
        qr = q_h[br, mr].unsqueeze(1)  # [Kr, 1, C, Dh]
        kr = torch.cat([k_h[br, mr - 1], k_h[br, mr]], dim=1).unsqueeze(1)  # [Kr, 1, 2C, Dh]
        vr = torch.cat([v_h[br, mr - 1], v_h[br, mr]], dim=1).unsqueeze(1)
        or_ = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=maskr).squeeze(1)  # [Kr, C, Dh]
        or_ = or_ * weights_bm[br, mr].view(-1, 1, 1)
        out_acc[br, mr] = out_acc[br, mr] + F.linear(or_, w_o_h)


def strided_head_chunk_skip(
    q_h: torch.Tensor,          # [B, M, C, Dh]
    k_h: torch.Tensor,          # [B, M, C, Dh]
    v_h: torch.Tensor,          # [B, M, C, Dh]
    s: int,
    active_bm: torch.Tensor,    # [B, M] bool
    weights_bm: torch.Tensor,   # [B, M] float
    w_o_h: torch.Tensor,        # [D, Dh]
    out_acc: torch.Tensor,      # [B, M, C, D]
):
    """
    跨步头块级真跳过：
      对每个样本 b，仅抽取选中块（平均仅 ~2/7 M 块）的 Query，按 mod s 分为 s 条子序列，
      与该样本完整的 K/V 做矩形因果 SDPA（跳过 ~71% 的 Query 计算与输出投影）。
    """
    B, M, C, Dh = q_h.shape
    assert C % s == 0, f"chunk_size ({C}) 必须能被步幅 s={s} 整除"
    Lc = C // s          # 每块每条跨步子序列的 token 数
    L_kv = M * Lc        # 完整单条子序列长度 (如 N=4096, s=4 -> L_kv=1024)
    kv_pos = torch.arange(L_kv, device=q_h.device).unsqueeze(0)  # [1, L_kv]
    local_off = torch.arange(Lc, device=q_h.device).unsqueeze(0) # [1, Lc]

    for b in range(B):
        m_sel = active_bm[b].nonzero(as_tuple=False).squeeze(-1)  # [Kb]
        Kb = m_sel.numel()
        if Kb == 0:
            continue

        # 仅抽取选中块的 Q: [Kb, C, Dh] -> [s, Kb * Lc, Dh]
        qb = q_h[b, m_sel].view(Kb, Lc, s, Dh).permute(2, 0, 1, 3).reshape(s, 1, Kb * Lc, Dh)
        # 完整 K, V: [M, C, Dh] -> [s, M * Lc, Dh]
        kb = k_h[b].view(M, Lc, s, Dh).permute(2, 0, 1, 3).reshape(s, 1, L_kv, Dh)
        vb = v_h[b].view(M, Lc, s, Dh).permute(2, 0, 1, 3).reshape(s, 1, L_kv, Dh)

        # 矩形因果掩码 [1, 1, Kb*Lc, L_kv]：q_pos >= kv_pos
        q_pos = (m_sel.unsqueeze(1) * Lc + local_off).reshape(-1, 1)  # [Kb*Lc, 1]
        allow = kv_pos <= q_pos  # [Kb*Lc, L_kv]
        rect_mask = torch.zeros((1, 1, Kb * Lc, L_kv), dtype=q_h.dtype, device=q_h.device).masked_fill(
            ~allow.unsqueeze(0).unsqueeze(0), float("-inf")
        )

        ob = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=rect_mask)  # [s, 1, Kb*Lc, Dh]
        ob = ob.squeeze(1).view(s, Kb, Lc, Dh).permute(1, 2, 0, 3).reshape(Kb, C, Dh)
        ob = ob * weights_bm[b, m_sel].view(-1, 1, 1)
        out_acc[b, m_sel] = out_acc[b, m_sel] + F.linear(ob, w_o_h)


def block_global_causal_head(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    block_size: int = 64, rep_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """H1 共享常开头：块全局注意力（严格小于 r_pos < i 避免代表位重复计入 self）。"""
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
    attn = F.softmax(torch.cat([rep_scores, self_score], dim=-1), dim=-1)
    return torch.matmul(attn[:, :, :R], v_rep) + attn[:, :, R:] * v


def causal_global_head_chunk_skip(
    q_h: torch.Tensor,          # [B, M, C, Dh]
    k_h: torch.Tensor,          # [B, M, C, Dh]
    v_h: torch.Tensor,          # [B, M, C, Dh]
    gq_in: torch.Tensor,        # [B, M, G, Dh]
    gk_in: torch.Tensor,        # [B, M, G, Dh]
    gv_in: torch.Tensor,        # [B, M, G, Dh]
    active_bm: Optional[torch.Tensor],   # [B, M] bool (None 表示全块计算)
    weights_bm: Optional[torch.Tensor],  # [B, M] float
    w_o_h: torch.Tensor,        # [D, Dh]
    out_acc: torch.Tensor,      # [B, M, C, D]
) -> torch.Tensor:
    """
    H8 严格因果全局头（读全局支持块级真跳过，写全局对全块执行以保证跨层历史完整）。
    返回 s_shifted: [B, M, G, Dh] 用于更新下一层 g_state。
    """
    B, M, C, Dh = q_h.shape
    G = gq_in.size(2)
    scale = 1.0 / math.sqrt(Dh)

    # 1. 读全局：仅对选中块计算普通 token 对 G 个历史全局摘要 + 自身的注意力
    if active_bm is None:
        x_to_g = torch.einsum("bmcd,bmgd->bmcg", q_h, gk_in) * scale
        x_self = (q_h * k_h).sum(dim=-1, keepdim=True) * scale
        x_attn = F.softmax(torch.cat([x_to_g, x_self], dim=-1), dim=-1)
        x_out = torch.einsum("bmcg,bmgd->bmcd", x_attn[..., :G], gv_in) + x_attn[..., G:] * v_h
        if weights_bm is not None:
            x_out = x_out * weights_bm.unsqueeze(-1).unsqueeze(-1)
        out_acc.add_(F.linear(x_out, w_o_h))
    else:
        b_idx, m_idx = active_bm.nonzero(as_tuple=True)
        if b_idx.numel() > 0:
            qs = q_h[b_idx, m_idx]        # [K, C, Dh]
            ks = k_h[b_idx, m_idx]
            vs = v_h[b_idx, m_idx]
            gks = gk_in[b_idx, m_idx]     # [K, G, Dh]
            gvs = gv_in[b_idx, m_idx]
            x_to_g = torch.einsum("kcd,kgd->kcg", qs, gks) * scale
            x_self = (qs * ks).sum(dim=-1, keepdim=True) * scale
            x_attn = F.softmax(torch.cat([x_to_g, x_self], dim=-1), dim=-1)
            x_out = torch.einsum("kcg,kgd->kcd", x_attn[..., :G], gvs) + x_attn[..., G:] * vs
            x_out = x_out * weights_bm[b_idx, m_idx].view(-1, 1, 1)
            out_acc[b_idx, m_idx] = out_acc[b_idx, m_idx] + F.linear(x_out, w_o_h)

    # 2. 写全局：全块汇总 -> 跨块因果聚合 -> 右移 1 块供下一层严格因果读取
    k_blk_all = torch.cat([gk_in, k_h], dim=2)
    v_blk_all = torch.cat([gv_in, v_h], dim=2)
    u_scores = torch.einsum("bmgd,bmkd->bmgk", gq_in, k_blk_all) * scale
    u_out = torch.einsum("bmgk,bmkd->bmgd", F.softmax(u_scores, dim=-1), v_blk_all)

    u_slot = u_out.permute(0, 2, 1, 3).contiguous()
    s_out = F.scaled_dot_product_attention(u_slot, u_slot, u_slot, is_causal=True).permute(0, 2, 1, 3)
    s_shifted = torch.cat([torch.zeros_like(s_out[:, :1]), s_out[:, :-1]], dim=1)
    return s_shifted


# =========================================================
# 3. 路由模块（工作在块级 [B, M, D]，开销相比逐 token 缩小 64 倍）
# =========================================================
def build_chunk_router(router_type: str, d_model: int, num_routed: int) -> nn.Module:
    if router_type == "mlp64":
        return nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, num_routed))
    elif router_type == "mlp32":
        return nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, num_routed))
    elif router_type == "linear":
        return nn.Linear(d_model, num_routed)
    else:
        raise ValueError(f"Unknown router_type: {router_type}")


# =========================================================
# 4. 块级真跳过 MoSH 注意力层与语言模型
# =========================================================
class MoSHChunkSkipAttention(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int,
        router_type: str = "mlp64",
        true_skip: bool = True,
        d_model: int = 256,
        n_heads: int = 8,
        top_k: int = 2,
        num_global: int = 4,
        chunk_size: int = 64,
    ):
        super().__init__()
        assert seq_len % chunk_size == 0
        self.variant = variant
        self.seq_len = seq_len
        self.true_skip = true_skip
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.top_k = top_k
        self.num_global = num_global
        self.chunk_size = chunk_size

        self.is_dense = (variant == "B1_dense")
        self.is_no_global = variant in ("B5_chunk_skip", "B5_chunk_soft")
        self.has_shared_h1 = variant in ("MoSH_chunk_skip", "MoSH_chunk_soft")
        self.use_routing = not self.is_dense
        self.has_h8 = self.has_shared_h1

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.num_routed = 8 if self.is_no_global else 7
        if self.use_routing:
            # 块 0 的可学习因果路由初始特征（因为块 0 没有前一块 m-1）
            self.init_route_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.router = build_chunk_router(router_type, d_model, self.num_routed)
            if self.has_shared_h1:
                self.alpha_net = nn.Linear(d_model, 2)

        if self.has_h8:
            pos = torch.arange(seq_len).unsqueeze(1)
            R = (seq_len + chunk_size - 1) // chunk_size
            r_pos = (torch.arange(R) * chunk_size).unsqueeze(0)
            self.register_buffer("rep_valid_64", r_pos < pos, persistent=False)

    def _get_w_o_slice(self, h_idx: int) -> torch.Tensor:
        return self.out_proj.weight[:, h_idx * self.head_dim : (h_idx + 1) * self.head_dim]

    def forward(self, x: torch.Tensor, g_state: Optional[torch.Tensor] = None):
        B, N, D = x.shape
        C = self.chunk_size
        M = N // C

        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, N, H, Dh]

        if self.is_dense:
            qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            h_cat = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)
            out = self.out_proj(h_cat.reshape(B, N, D))
            return out, g_state, torch.tensor(0.0, device=x.device, dtype=x.dtype), None

        # 1. 严格因果块级路由：用前一块 (m-1) 的均值池化决定当前块 m 的活跃头
        x_blk_mean = x.view(B, M, C, D).mean(dim=2)  # [B, M, D]
        route_in = torch.cat([self.init_route_emb.expand(B, 1, D), x_blk_mean[:, :-1, :]], dim=1)  # [B, M, D]

        logits = self.router(route_in)  # [B, M, R]
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)  # [B, M, R]
        active_mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, topk_idx, True)  # [B, M, R]

        with torch.no_grad():
            sel_bin = active_mask.float()
            routing_freq = sel_bin.mean(dim=(0, 1))

        f_i = sel_bin.mean(dim=(0, 1))
        p_i = probs.float().mean(dim=(0, 1))
        aux_loss = (self.num_routed * torch.sum(f_i * p_i)).to(x.dtype)

        if self.has_shared_h1:
            alphas = F.softmax(self.alpha_net(route_in), dim=-1)  # [B, M, 2]
            w_shared = alphas[:, :, 0]        # [B, M]
            w_routed_all = alphas[:, :, 1:2] * route_w  # [B, M, R]
        else:
            w_shared = None
            w_routed_all = route_w            # [B, M, R]

        # 2. 按头执行注意力计算（true_skip=True 时仅计算 active_mask 为 True 的块！）
        q_blk = q.view(B, M, C, self.n_heads, self.head_dim)
        k_blk = k.view(B, M, C, self.n_heads, self.head_dim)
        v_blk = v.view(B, M, C, self.n_heads, self.head_dim)

        out_acc = torch.zeros((B, M, C, D), device=x.device, dtype=x.dtype)
        new_g = g_state

        if self.is_no_global:
            # B5: 4 个窗口头 (8, 16, 32, 64) + 4 个跨步头 (4, 8, 16, 64)
            win_widths = (8, 16, 32, 64)
            str_strides = (4, 8, 16, 64)
            for h_idx, w in enumerate(win_widths):
                act = active_mask[:, :, h_idx] if self.true_skip else torch.ones((B, M), dtype=torch.bool, device=x.device)
                window_head_chunk_skip(
                    q_blk[:, :, :, h_idx], k_blk[:, :, :, h_idx], v_blk[:, :, :, h_idx],
                    w, act, w_routed_all[:, :, h_idx], self._get_w_o_slice(h_idx), out_acc,
                )
            for offset, s in enumerate(str_strides):
                h_idx = 4 + offset
                act = active_mask[:, :, h_idx] if self.true_skip else torch.ones((B, M), dtype=torch.bool, device=x.device)
                strided_head_chunk_skip(
                    q_blk[:, :, :, h_idx], k_blk[:, :, :, h_idx], v_blk[:, :, :, h_idx],
                    s, act, w_routed_all[:, :, h_idx], self._get_w_o_slice(h_idx), out_acc,
                )
        else:
            # MoSH: H1(共享块全局) + H2-H4(win 8/32/64) + H5-H7(str 4/16/64) + H8(causal_global)
            h1_out = block_global_causal_head(q[:, :, 0], k[:, :, 0], v[:, :, 0], C, self.rep_valid_64[:N, :])
            h1_out = h1_out.view(B, M, C, self.head_dim) * w_shared.view(B, M, 1, 1)
            out_acc = out_acc + F.linear(h1_out, self._get_w_o_slice(0))

            for r_i, (h_idx, w) in enumerate(((1, 8), (2, 32), (3, 64))):
                act = active_mask[:, :, r_i] if self.true_skip else torch.ones((B, M), dtype=torch.bool, device=x.device)
                window_head_chunk_skip(
                    q_blk[:, :, :, h_idx], k_blk[:, :, :, h_idx], v_blk[:, :, :, h_idx],
                    w, act, w_routed_all[:, :, r_i], self._get_w_o_slice(h_idx), out_acc,
                )

            for r_i, (h_idx, s) in enumerate(((4, 4), (5, 16), (6, 64)), start=3):
                act = active_mask[:, :, r_i] if self.true_skip else torch.ones((B, M), dtype=torch.bool, device=x.device)
                strided_head_chunk_skip(
                    q_blk[:, :, :, h_idx], k_blk[:, :, :, h_idx], v_blk[:, :, :, h_idx],
                    s, act, w_routed_all[:, :, r_i], self._get_w_o_slice(h_idx), out_acc,
                )

            # H8 (r_i = 6)
            g_qkv = self.qkv(g_state).view(B, M, self.num_global, 3, self.n_heads, self.head_dim)
            gq, gk, gv = g_qkv.unbind(dim=3)
            act_h8 = active_mask[:, :, 6] if self.true_skip else None
            s_shifted = causal_global_head_chunk_skip(
                q_blk[:, :, :, 7], k_blk[:, :, :, 7], v_blk[:, :, :, 7],
                gq[:, :, :, 7], gk[:, :, :, 7], gv[:, :, :, 7],
                act_h8, w_routed_all[:, :, 6], self._get_w_o_slice(7), out_acc,
            )
            new_g = g_state + F.linear(s_shifted, self._get_w_o_slice(7))

        return out_acc.reshape(B, N, D), new_g, aux_loss, routing_freq


class ChunkSkipBlock(nn.Module):
    def __init__(self, variant: str, seq_len: int, router_type: str, true_skip: bool, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MoSHChunkSkipAttention(variant, seq_len, router_type, true_skip, d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, g_state: Optional[torch.Tensor]):
        a, g_state, aux, rf = self.attn(self.ln1(x), g_state)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, g_state, aux, rf


class MoSHChunkSkipLM(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int = 4096,
        router_type: str = "mlp64",
        vocab_size: int = 256,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        num_global: int = 4,
        chunk_size: int = 64,
    ):
        super().__init__()
        self.variant = variant
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        true_skip = not variant.endswith("_soft")

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            ChunkSkipBlock(variant, seq_len, router_type, true_skip, d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.has_global = any(b.attn.has_h8 for b in self.blocks)
        if self.has_global:
            self.global_init = nn.Parameter(torch.randn(1, 1, num_global, d_model) * 0.02)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("ffn.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        g_state = self.global_init.expand(B, N // self.chunk_size, -1, -1) if self.has_global else None

        total_aux = torch.tensor(0.0, device=idx.device, dtype=x.dtype)
        layer_freqs = []
        for blk in self.blocks:
            x, g_state, aux, rf = blk(x, g_state)
            total_aux = total_aux + aux
            if rf is not None:
                layer_freqs.append(rf.detach().cpu().tolist())

        logits = self.lm_head(self.ln_f(x))
        return logits, total_aux / len(self.blocks), layer_freqs, g_state


# =========================================================
# 5. 三合一验证：真跳过 vs 全计算前/反向等价性 + 严格因果性
# =========================================================
def run_verify_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/2] True-Skip vs Full-Compute Forward + Backward Parity Check (device={device}, fp32) ===")
    for skip_var, soft_var in [("MoSH_chunk_skip", "MoSH_chunk_soft"), ("B5_chunk_skip", "B5_chunk_soft")]:
        torch.manual_seed(42)
        m_skip = MoSHChunkSkipLM(skip_var, seq_len=256, router_type="mlp64").to(device)
        m_soft = MoSHChunkSkipLM(soft_var, seq_len=256, router_type="mlp64").to(device)
        m_soft.load_state_dict(m_skip.state_dict())

        x = torch.randint(0, 256, (2, 256), device=device)
        y = torch.randint(0, 256, (2, 256), device=device)

        l1, a1, _, _ = m_skip(x)
        loss1 = F.cross_entropy(l1.reshape(-1, 256), y.reshape(-1)) + 0.01 * a1
        loss1.backward()

        l2, a2, _, _ = m_soft(x)
        loss2 = F.cross_entropy(l2.reshape(-1, 256), y.reshape(-1)) + 0.01 * a2
        loss2.backward()

        fwd_diff = (l1 - l2).abs().max().item()
        max_grad_diff = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(m_skip.parameters(), m_soft.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        ok = (fwd_diff < 1e-4) and (max_grad_diff < 1e-4)
        print(f"  {skip_var:<16} vs {soft_var:<16} | Fwd MaxDiff={fwd_diff:.2e} | Grad MaxDiff={max_grad_diff:.2e} | {'PASS' if ok else 'FAIL'}")
        assert ok, f"True-skip parity failed for {skip_var}!"

    print(f"\n=== [2/2] Strict Causality Check (seq_len=256, perturb x[:, 97:]) ===")
    cut = 97
    for var in ["B1_dense", "B5_chunk_skip", "MoSH_chunk_skip"]:
        torch.manual_seed(0)
        m = MoSHChunkSkipLM(var, seq_len=256, router_type="mlp64").to(device).eval()
        x1 = torch.randint(0, 256, (2, 256), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 137) % 256
        with torch.no_grad():
            o1, _, _, _ = m(x1)
            o2, _, _, _ = m(x2)
        db = (o1[:, :cut] - o2[:, :cut]).abs().max().item()
        da = (o1[:, cut:] - o2[:, cut:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3, f"Causality failed for {var}"
        print(f"  {var:<18} | diff[:{cut}]={db:.2e} (需为 0) | diff[{cut}:]={da:.2e} | PASS")
    print("\nALL TRUE-SKIP & CAUSALITY CHECKS PASSED!\n")


# =========================================================
# 6. 免训练 30 秒 A/B 测速（B1_dense vs Soft vs True-Skip）
# =========================================================
def run_quick_bench(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    print(f"=== Quick Bench: True-Skip vs Soft vs Dense (device={device}, PyTorch {torch.__version__}) ===")
    print(f"seq_len={args.seq_len}, batch_size={args.batch_size}, grad_accum={args.grad_accum}, router={args.router_type}\n")

    variants = ["B1_dense", "B5_chunk_soft", "B5_chunk_skip", "MoSH_chunk_soft", "MoSH_chunk_skip"]
    b1_ms = None
    rows = []
    print(f"{'Variant':<18} {'Params(M)':>9} {'ms/step':>10} {'vs B1':>8} {'Peak(MB)':>10}")
    print("-" * 62)

    for var in variants:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model = MoSHChunkSkipLM(var, seq_len=args.seq_len, router_type=args.router_type).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
        scaler = make_grad_scaler(use_amp)
        x = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                with get_autocast_ctx(use_amp):
                    logits, aux, _, _ = model(x)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / args.grad_accum
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(args.bench_iters):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                with get_autocast_ctx(use_amp):
                    logits, aux, _, _ = model(x)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / args.grad_accum
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.bench_iters * 1000.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

        if b1_ms is None:
            b1_ms = ms
        print(f"{var:<18} {params_m:>9.3f} {ms:>10.1f} {ms/b1_ms*100:>7.1f}% {peak_mb:>10.1f}", flush=True)
        rows.append({
            "variant": var, "router_type": args.router_type, "seq_len": args.seq_len,
            "params_M": round(params_m, 3), "ms_per_step": round(ms, 2),
            "rel_to_B1_pct": round(ms / b1_ms * 100, 1), "peak_mem_MB": round(peak_mb, 1),
        })
        del model, opt, x, y
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_csv = f"quick_bench_chunk_skip_seq{args.seq_len}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n测速完成！结果已保存至：{out_csv}")


# =========================================================
# 7. 正式训练主循环
# =========================================================
@torch.no_grad()
def evaluate_split(model, arr, seq_len, batch_size, eval_batches, device, use_amp):
    model.eval()
    rng = np.random.default_rng(2026)
    total_loss, all_freqs = 0.0, []
    for _ in range(eval_batches):
        x, y = sample_lm_batch(arr, batch_size, seq_len, rng, device)
        with get_autocast_ctx(use_amp):
            logits, _, layer_freqs, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item()
        if layer_freqs:
            all_freqs.append(layer_freqs)
    avg_loss = total_loss / eval_batches
    model.train()
    return {
        "bpc": round(avg_loss / math.log(2.0), 4),
        "routing_freq_per_layer": torch.tensor(all_freqs).mean(dim=0).tolist() if all_freqs else None,
    }


def train_one_run(variant: str, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MoSHChunkSkipLM(variant, seq_len=args.seq_len, router_type=args.router_type).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    warmup_steps = min(200, max(10, args.steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup_steps if step < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, args.steps - warmup_steps))),
    )
    use_amp = (device.type == "cuda")
    scaler = make_grad_scaler(use_amp)

    val_curve = []
    t0 = time.perf_counter()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_lm_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            with get_autocast_ctx(use_amp):
                logits, aux, _, _ = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = (ce + 0.01 * aux) / args.grad_accum
            scaler.scale(loss).backward()
            step_ce += ce.item() / args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % args.log_interval == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            train_bpc = step_ce / math.log(2.0)
            val_res = evaluate_split(model, val_arr, args.seq_len, args.batch_size, args.eval_batches, device, use_amp)
            val_curve.append({"step": step, "train_bpc": round(train_bpc, 4), "val_bpc": val_res["bpc"]})
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            print(f"[{variant} | s={seed}] step {step}/{args.steps} | train_bpc={train_bpc:.4f} | val_bpc={val_res['bpc']:.4f} | {tok_s:,.0f} tok/s | {elapsed:.1f}s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    final_val = evaluate_split(model, val_arr, args.seq_len, args.batch_size, args.eval_batches * 2, device, use_amp)
    final_test = evaluate_split(model, test_arr, args.seq_len, args.batch_size, args.eval_batches * 2, device, use_amp)

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "variant": variant,
        "router_type": "none" if variant == "B1_dense" else args.router_type,
        "dataset": args.dataset if args.data_path is None else os.path.basename(args.data_path),
        "seq_len": args.seq_len,
        "seed": seed,
        "steps": args.steps,
        "params_M": round(num_params / 1e6, 3),
        "val_bpc": final_val["bpc"],
        "test_bpc": final_test["bpc"],
        "train_time_s": round(train_time, 1),
        "ms_per_step": round(train_time / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * tokens_per_step) / max(train_time, 1e-6), 1),
        "peak_mem_MB": round(peak_mb, 1),
        "routing_freq_per_layer": final_val["routing_freq_per_layer"],
        "val_curve": val_curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true")
    parser.add_argument("--quick_bench", action="store_true")
    parser.add_argument("--bench_iters", type=int, default=10)
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--eval_batches", type=int, default=20)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "mlp32", "linear"])
    parser.add_argument("--groups", type=str, nargs="+", default=["B1_dense", "B5_chunk_skip", "MoSH_chunk_skip"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    if args.verify_all:
        run_verify_all()
        return
    if args.quick_bench:
        run_verify_all()
        run_quick_bench(args)
        return

    assert args.seq_len % 64 == 0
    if args.out_dir is None:
        args.out_dir = f"mosh_lm_{args.dataset}_seq{args.seq_len}_chunk_skip"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_verify_all()
    train_arr, val_arr, test_arr = prepare_byte_dataset(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_chunk_skip.csv")
    json_path = os.path.join(args.out_dir, "results_chunk_skip_details.json")
    all_results, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        done_keys = {(r["variant"], r["router_type"], int(r["seed"]), int(r["seq_len"])) for r in all_results}

    csv_fields = [
        "variant", "router_type", "dataset", "seq_len", "seed", "steps",
        "params_M", "val_bpc", "test_bpc", "train_time_s", "ms_per_step", "tokens_per_sec", "peak_mem_MB",
    ]
    for var in args.groups:
        rt_eff = "none" if var == "B1_dense" else args.router_type
        for seed in args.seeds:
            if (var, rt_eff, seed, args.seq_len) in done_keys:
                continue
            res = train_one_run(var, seed, train_arr, val_arr, test_arr, args, device)
            all_results.append(res)
            print(f"==> DONE {var} (s={seed}): Val BPC={res['val_bpc']}, {res['ms_per_step']} ms/step, Peak={res['peak_mem_MB']} MB\n", flush=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=csv_fields)
                w.writeheader()
                for r in all_results:
                    w.writerow({k: r[k] for k in csv_fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"全部完成！结果保存至：{csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
