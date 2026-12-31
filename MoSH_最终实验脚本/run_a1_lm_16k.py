#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A1 + A4 实验脚本：16K/4K 真实字节级语言建模（enwik8 / text8）+ 官方自回归 Longformer 外部基线

支持变体（等参 ~2.19M @ RoPE 或 ~3.22M @ learned_pos @ 4096）：
  1. B1_dense          : 标准稠密因果 SDPA（FlashAttention-2 / Efficient SDPA）
  2. B5_no_routing     : 本文主方法——等参静态异构多尺度稀疏（4窗口[8,16,32,64] + 4跨步[4,8,16,64]）
  3. B5_no_global      : 4窗口+4跨步 + mlp64 动态门控路由（默认 top_k=4, route_scale=8.0）
  4. MoSH_no_routing   : 8头全激活 MoSH（H1块全局 + 3窗口[8,32,64] + 3跨步[4,16,64] + H8因果全局）
  5. MoSH_full         : 完整路由 MoSH（H1共享 + top_k/7, route_scale=8.0, alpha零权精确对齐[1,7]）
  6. Longformer_ar     : 外部标准基线——Beltagy et al. (2020) Sec. 4.1 自回归 enwik8/text8 Longformer 风格：
                         逐层递增局部窗口 [32, 64, 128, 256]（平均 w=120，严格 O(N)），
                         低层(L0/L1)零空洞专注局部，高层(L2/L3)仅在 2 个头上施加递增空洞(d=2 / d=4)！
                         通过余数重排+分块重叠 SDPA 实现，与显式空洞因果掩码数学完全等价。
  7. Longformer_fixed  : 外部对照基线——全 4 层固定局部滑动窗口 w=128（Beltagy et al. Table 4 固定窗口对照，
                         每层 1024 keys/token，与 B5_no_routing 在 4096 下的 1048 keys/token 近乎等算力）。
  8. B5_nr_win         : 等参纯局部窗口基线（Window-Only: 8窗口，宽度 8/16/32/64 各重复两次）
  9. B5_nr_str         : 等参纯跨步基线（Strided-Only: 8跨步，步幅 4/8/16/64 各重复两次）

推荐执行命令（L4 24GB，PyTorch 2.6~2.14+，BF16）：
  # 1) 全量自检（Longformer 空洞窗口数值等价性 + 全变体严格因果 + alpha 非零输入对齐）
  python run_a1_lm_16k.py --verify_all

  # 2) L4 16K 吞吐与显存摸底（含 Longformer_ar 与 Longformer_fixed）
  python run_a1_lm_16k.py --quick_bench --seq_len 16384 --batch_size 4 --grad_accum 1

  # 3) A1 核心 16K 真文本主实验（L4 约 1.5h/2 seeds，2.2h/3 seeds）
  python run_a1_lm_16k.py --dataset enwik8 --seq_len 16384 --pos_type rope --steps 3000 \
      --batch_size 4 --grad_accum 1 --top_k 4 --route_scale 8.0 --aux_weight 0.01 \
      --groups B1_dense B5_no_routing Longformer_ar B5_no_global MoSH_full --seeds 0 1 2

  # 4) A4 4096 外部 Longformer 基线补齐（T4 上对齐论文主表 3.219M 等参设定）
  python run_a1_lm_16k.py --dataset enwik8 --seq_len 4096 --pos_type learned --steps 3000 \
      --batch_size 8 --grad_accum 2 --groups Longformer_ar Longformer_fixed --seeds 0 1 2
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
# 0. AMP / 混合精度工具
# =========================================================
def get_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    """L4 (sm89) 自动启用原生 BF16（无 GradScaler）；T4 (sm75) 自动启用 FP16 + GradScaler。"""
    if device.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def get_autocast_ctx(use_amp: bool, amp_dtype: torch.dtype):
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return torch.cuda.amp.autocast(dtype=amp_dtype)


def make_grad_scaler(use_scaler: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_scaler)
    return torch.cuda.amp.GradScaler(enabled=use_scaler)


# =========================================================
# 1. enwik8 / text8 字节级语料加载（标准 90M / 5M / 5M 切分）
# =========================================================
DATASET_URLS = {
    "enwik8": ["http://mattmahoney.net/dc/enwik8.zip", "https://data.deepai.org/enwik8.zip"],
    "text8": ["http://mattmahoney.net/dc/text8.zip", "https://data.deepai.org/text8.zip"],
}


def prepare_byte_corpus(dataset: str, data_dir: str, custom_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "synthetic_demo":
        base = (
            b"Long-context language modeling requires capturing both fine-grained local spelling and long-range semantic structure. "
            b"Heterogeneous multi-scale sparse attention combines sliding windows and strided heads efficiently on consumer GPUs. "
        ) * 2000
        raw_bytes = np.frombuffer(base, dtype=np.uint8)
        n1, n2 = int(len(raw_bytes) * 0.8), int(len(raw_bytes) * 0.1)
        return raw_bytes[:n1], raw_bytes[n1 : n1 + n2], raw_bytes[n1 + n2 :]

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
    print(f"语料加载完成: {raw_path} | train={len(tr):,} | val={len(va):,} | test={len(te):,} bytes", flush=True)
    return tr, va, te


def sample_lm_batch(arr: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    max_start = len(arr) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
    chunk = arr[idx].astype(np.int64)
    x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
    y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
    return x, y


# =========================================================
# 2. 旋转位置编码 RoPE（适用于 16K/32K 长上下文）
# =========================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 32768, base: float = 100000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, :, None, :], persistent=False)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        N = x.size(1)
        cos = self.cos_cached[:, :N].to(dtype=x.dtype)
        sin = self.sin_cached[:, :N].to(dtype=x.dtype)
        x1 = x[..., : x.size(-1) // 2]
        x2 = x[..., x.size(-1) // 2 :]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin


# =========================================================
# 3. 高效稀疏算子（chunk_sdpa 局部窗口 + 空洞滑动窗口 + 跨步 + 因果全局）
# =========================================================
_CHUNK_MASK_CACHE: Dict[Tuple[Tuple[int, ...], int, torch.dtype, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_chunk_sdpa_masks(widths: Tuple[int, ...], block_size: int, dtype: torch.dtype, device: torch.device):
    key = (widths, block_size, dtype, str(device))
    if key not in _CHUNK_MASK_CACHE:
        b = block_size
        r = torch.arange(b, device=device).unsqueeze(1)
        c0 = torch.arange(b, device=device).unsqueeze(0)
        cr = torch.arange(2 * b, device=device).unsqueeze(0)
        m0_list, mr_list = [], []
        for w in widths:
            assert w <= b, f"窗口宽度 w={w} 必须 <= block_size={b}"
            allow0 = (c0 <= r) & ((r - c0) < w)
            dist_r = (b + r) - cr
            allowr = (dist_r >= 0) & (dist_r < w)
            m0_list.append(torch.zeros((b, b), dtype=dtype, device=device).masked_fill(~allow0, float("-inf")))
            mr_list.append(torch.zeros((b, 2 * b), dtype=dtype, device=device).masked_fill(~allowr, float("-inf")))
        mask_first = torch.stack(m0_list, dim=0).unsqueeze(0).contiguous()
        mask_rest = torch.stack(mr_list, dim=0).unsqueeze(0).contiguous()
        _CHUNK_MASK_CACHE[key] = (mask_first, mask_rest)
    return _CHUNK_MASK_CACHE[key]


def window_chunk_sdpa_multi_heads(
    q_win: torch.Tensor, k_win: torch.Tensor, v_win: torch.Tensor,
    widths: Tuple[int, ...], block_size: int = 64,
) -> torch.Tensor:
    """
    分块重叠融合 SDPA 局部窗口算子：支持任意 8 倍数 block_size >= max(widths)。
    q_win, k_win, v_win: [B, N, Hw, Dh] -> [B, N, Hw, Dh]
    """
    B, N, Hw, Dh = q_win.shape
    b = block_size
    assert N % b == 0, f"序列长度 N={N} 必须是 block_size={b} 的整数倍"
    M = N // b
    mask_first, mask_rest = get_chunk_sdpa_masks(widths, b, q_win.dtype, q_win.device)

    q_blk = q_win.reshape(B, M, b, Hw, Dh)
    k_blk = k_win.reshape(B, M, b, Hw, Dh)
    v_blk = v_win.reshape(B, M, b, Hw, Dh)

    out0 = F.scaled_dot_product_attention(
        q_blk[:, 0].transpose(1, 2), k_blk[:, 0].transpose(1, 2), v_blk[:, 0].transpose(1, 2),
        attn_mask=mask_first,
    ).transpose(1, 2).unsqueeze(1)
    if M == 1:
        return out0.reshape(B, N, Hw, Dh)

    qr = q_blk[:, 1:].transpose(2, 3).reshape(B * (M - 1), Hw, b, Dh)
    kr = torch.cat([k_blk[:, :-1], k_blk[:, 1:]], dim=2).transpose(2, 3).reshape(B * (M - 1), Hw, 2 * b, Dh)
    vr = torch.cat([v_blk[:, :-1], v_blk[:, 1:]], dim=2).transpose(2, 3).reshape(B * (M - 1), Hw, 2 * b, Dh)
    outr = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=mask_rest)
    outr = outr.view(B, M - 1, Hw, b, Dh).transpose(2, 3)
    return torch.cat([out0, outr], dim=1).reshape(B, N, Hw, Dh)


def dilated_window_chunk_sdpa_multi_heads(
    q_dil: torch.Tensor, k_dil: torch.Tensor, v_dil: torch.Tensor,
    width: int, dilation: int,
) -> torch.Tensor:
    """
    Longformer 因果空洞滑动窗口（Beltagy et al., 2020 Fig. 2b）的高效融合实现：
    位置 i 严格关注 {i - k*dilation | 0 <= k < width, i - k*dilation >= 0}。
    等价性原理：按索引 mod dilation 拆分为 d 条长为 N/d 的子序列后，空洞窗口 (width, dilation)
    数学上完全等价于各子序列上的标准因果滑动窗口 (width, dilation=1)，可直接复用 chunk_sdpa 融合内核。
    """
    if dilation == 1:
        b = max(64, width)
        return window_chunk_sdpa_multi_heads(q_dil, k_dil, v_dil, tuple([width] * q_dil.size(2)), block_size=b)

    B, N, Hd, Dh = q_dil.shape
    assert N % dilation == 0, f"N={N} 必须被 dilation={dilation} 整除"
    M_sub = N // dilation
    b = max(64, width)
    assert M_sub % b == 0, f"子序列长 N//d={M_sub} 必须被 block_size={b} 整除"

    # [B, M_sub, d, Hd, Dh] -> [B*d, M_sub, Hd, Dh]
    qs = q_dil.view(B, M_sub, dilation, Hd, Dh).permute(0, 2, 1, 3, 4).reshape(B * dilation, M_sub, Hd, Dh)
    ks = k_dil.view(B, M_sub, dilation, Hd, Dh).permute(0, 2, 1, 3, 4).reshape(B * dilation, M_sub, Hd, Dh)
    vs = v_dil.view(B, M_sub, dilation, Hd, Dh).permute(0, 2, 1, 3, 4).reshape(B * dilation, M_sub, Hd, Dh)

    out_s = window_chunk_sdpa_multi_heads(qs, ks, vs, tuple([width] * Hd), block_size=b)
    return out_s.view(B, dilation, M_sub, Hd, Dh).permute(0, 2, 1, 3, 4).reshape(B, N, Hd, Dh)


def strided_sdpa_head(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: int) -> torch.Tensor:
    B, N, Dh = q.shape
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
    attn = F.softmax(torch.cat([rep_scores, self_score], dim=-1).float(), dim=-1).to(v.dtype)
    return torch.matmul(attn[:, :, :R], v_rep) + attn[:, :, R:] * v


def causal_global_token_head(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    gq_in: torch.Tensor, gk_in: torch.Tensor, gv_in: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, N, Dh = q.shape
    M, G = gq_in.size(1), gq_in.size(2)
    C = chunk_size
    scale = 1.0 / math.sqrt(Dh)

    q_blk = q.view(B, M, C, Dh)
    k_blk = k.view(B, M, C, Dh)
    v_blk = v.view(B, M, C, Dh)

    x_to_g = torch.einsum("bmcd,bmgd->bmcg", q_blk, gk_in) * scale
    x_self = (q_blk * k_blk).sum(dim=-1, keepdim=True) * scale
    x_attn = F.softmax(torch.cat([x_to_g, x_self], dim=-1).float(), dim=-1).to(v_blk.dtype)
    x_out = (torch.einsum("bmcg,bmgd->bmcd", x_attn[..., :G], gv_in) + x_attn[..., G:] * v_blk).reshape(B, N, Dh)

    k_blk_all = torch.cat([gk_in, k_blk], dim=2)
    v_blk_all = torch.cat([gv_in, v_blk], dim=2)
    u_scores = torch.einsum("bmgd,bmkd->bmgk", gq_in, k_blk_all) * scale
    u_attn = F.softmax(u_scores.float(), dim=-1).to(v_blk_all.dtype)
    u_out = torch.einsum("bmgk,bmkd->bmgd", u_attn, v_blk_all)

    u_slot = u_out.permute(0, 2, 1, 3).contiguous()
    s_out = F.scaled_dot_product_attention(u_slot, u_slot, u_slot, is_causal=True).permute(0, 2, 1, 3)
    s_shifted = torch.cat([torch.zeros_like(s_out[:, :1]), s_out[:, :-1]], dim=1)
    return x_out, s_shifted


# =========================================================
# 4. 统一长序列语言模型（支持 9 种内部/外部稀疏与稠密变体）
# =========================================================
# Beltagy et al. (2020) Sec. 4.1 自回归 Longformer 4层递增窗口+高层2头空洞配置:
# (local_window, n_dilated_heads, dilation_rate)
LONGFORMER_AR_SCHEDULE = [
    (32,  0, 1),  # L0: 8 heads local w=32 (低层零空洞，专注局部)
    (64,  0, 1),  # L1: 8 heads local w=64
    (128, 2, 2),  # L2: 6 heads local w=128 + 2 heads dilated (w=128, d=2, span=256)
    (256, 2, 4),  # L3: 6 heads local w=256 + 2 heads dilated (w=256, d=4, span=1024)
]

VALID_VARIANTS = (
    "B1_dense",
    "B5_no_routing",
    "B5_no_global",
    "MoSH_no_routing",
    "MoSH_full",
    "Longformer_ar",
    "Longformer_fixed",
    "B5_nr_win",
    "B5_nr_str",
)


class UnifiedLongAttention(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        variant: str,
        seq_len: int,
        d_model: int = 256,
        n_heads: int = 8,
        router_type: str = "mlp64",
        top_k: int = 4,
        route_scale: float = 8.0,
        num_global: int = 4,
        chunk_size: int = 64,
    ):
        super().__init__()
        assert variant in VALID_VARIANTS, f"Unknown variant: {variant}"
        self.layer_idx = layer_idx
        self.variant = variant
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.route_scale = route_scale
        self.num_global = num_global
        self.chunk_size = chunk_size

        self.use_routing = variant in ("B5_no_global", "MoSH_full")
        self.has_shared_h1 = (variant == "MoSH_full")
        self.has_h8 = variant in ("MoSH_no_routing", "MoSH_full")
        self.num_routed = 7 if self.has_shared_h1 else n_heads
        self.top_k = min(top_k, self.num_routed)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if self.use_routing:
            if router_type == "mlp64":
                self.router = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, self.num_routed))
            elif router_type == "linear":
                self.router = nn.Linear(d_model, self.num_routed)
            else:
                raise ValueError(f"Unknown router_type: {router_type}")
            if self.has_shared_h1:
                self.alpha_net = nn.Linear(d_model, 2)

        if self.has_h8:
            pos = torch.arange(seq_len).unsqueeze(1)
            R = (seq_len + chunk_size - 1) // chunk_size
            r_pos = (torch.arange(R) * chunk_size).unsqueeze(0)
            self.register_buffer("rep_valid_64", r_pos < pos, persistent=False)

    def reset_alpha_init(self):
        if self.has_shared_h1 and hasattr(self, "alpha_net"):
            with torch.no_grad():
                self.alpha_net.weight.zero_()
                self.alpha_net.bias[0] = 0.0
                self.alpha_net.bias[1] = math.log(float(self.num_routed))

    def forward(self, x: torch.Tensor, rope: Optional[RotaryEmbedding], g_state: Optional[torch.Tensor] = None):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q_raw, k_raw, v = qkv.unbind(dim=2)  # [B, N, H, Dh]

        if rope is not None:
            q_rot = rope.apply_rotary(q_raw)
            k_rot = rope.apply_rotary(k_raw)
        else:
            q_rot, k_rot = q_raw, k_raw

        new_g = g_state
        vname = self.variant

        if vname == "B1_dense":
            qh, kh, vh = q_rot.transpose(1, 2), k_rot.transpose(1, 2), v.transpose(1, 2)
            h_cat = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)

        elif vname in ("B5_no_routing", "B5_no_global"):
            h_win = window_chunk_sdpa_multi_heads(q_rot[:, :, 0:4], k_rot[:, :, 0:4], v[:, :, 0:4], (8, 16, 32, 64), 64)
            h_str = [
                strided_sdpa_head(q_rot[:, :, 4], k_rot[:, :, 4], v[:, :, 4], 4),
                strided_sdpa_head(q_rot[:, :, 5], k_rot[:, :, 5], v[:, :, 5], 8),
                strided_sdpa_head(q_rot[:, :, 6], k_rot[:, :, 6], v[:, :, 6], 16),
                strided_sdpa_head(q_rot[:, :, 7], k_rot[:, :, 7], v[:, :, 7], 64),
            ]
            h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)

        elif vname == "B5_nr_win":
            h_cat = window_chunk_sdpa_multi_heads(q_rot, k_rot, v, (8, 16, 32, 64, 8, 16, 32, 64), 64)

        elif vname == "B5_nr_str":
            strides = (4, 8, 16, 64, 4, 8, 16, 64)
            h_cat = torch.stack([strided_sdpa_head(q_rot[:, :, i], k_rot[:, :, i], v[:, :, i], s) for i, s in enumerate(strides)], dim=2)

        elif vname == "Longformer_ar":
            # Beltagy et al. (2020) Sec. 4.1: 逐层递增局部窗口 + 高层 2 头递增空洞滑动窗口
            sched = LONGFORMER_AR_SCHEDULE[min(self.layer_idx, len(LONGFORMER_AR_SCHEDULE) - 1)]
            w_cur, n_dil, d_cur = sched
            b_cur = max(64, w_cur)
            if n_dil == 0 or d_cur == 1:
                h_cat = window_chunk_sdpa_multi_heads(q_rot, k_rot, v, tuple([w_cur] * self.n_heads), block_size=b_cur)
            else:
                n_loc = self.n_heads - n_dil
                h_loc = window_chunk_sdpa_multi_heads(
                    q_rot[:, :, :n_loc], k_rot[:, :, :n_loc], v[:, :, :n_loc],
                    tuple([w_cur] * n_loc), block_size=b_cur,
                )
                h_dil = dilated_window_chunk_sdpa_multi_heads(
                    q_rot[:, :, n_loc:], k_rot[:, :, n_loc:], v[:, :, n_loc:],
                    width=w_cur, dilation=d_cur,
                )
                h_cat = torch.cat([h_loc, h_dil], dim=2)

        elif vname == "Longformer_fixed":
            h_cat = window_chunk_sdpa_multi_heads(q_rot, k_rot, v, tuple([128] * self.n_heads), block_size=128)

        else:
            # MoSH_no_routing / MoSH_full
            h1 = block_global_causal_head(q_rot[:, :, 0], k_rot[:, :, 0], v[:, :, 0], self.chunk_size, self.rep_valid_64[:N, :])
            h_win = window_chunk_sdpa_multi_heads(q_rot[:, :, 1:4], k_rot[:, :, 1:4], v[:, :, 1:4], (8, 32, 64), 64)
            h5 = strided_sdpa_head(q_rot[:, :, 4], k_rot[:, :, 4], v[:, :, 4], 4)
            h6 = strided_sdpa_head(q_rot[:, :, 5], k_rot[:, :, 5], v[:, :, 5], 16)
            h7 = strided_sdpa_head(q_rot[:, :, 6], k_rot[:, :, 6], v[:, :, 6], 64)

            M = N // self.chunk_size
            g_qkv = self.qkv(g_state).view(B, M, self.num_global, 3, self.n_heads, self.head_dim)
            gq, gk, gv = g_qkv.unbind(dim=3)
            h8, s_shifted = causal_global_token_head(
                q_raw[:, :, 7], k_raw[:, :, 7], v[:, :, 7],
                gq[:, :, :, 7], gk[:, :, :, 7], gv[:, :, :, 7],
                chunk_size=self.chunk_size,
            )
            w_o_h8 = self.out_proj.weight[:, 7 * self.head_dim : 8 * self.head_dim]
            new_g = g_state + F.linear(s_shifted, w_o_h8)
            h_cat = torch.cat([h1.unsqueeze(2), h_win, h5.unsqueeze(2), h6.unsqueeze(2), h7.unsqueeze(2), h8.unsqueeze(2)], dim=2)

        aux_loss = x.new_tensor(0.0)
        if not self.use_routing:
            out = self.out_proj(h_cat.reshape(B, N, D))
        else:
            logits = self.router(x)
            probs = F.softmax(logits.float(), dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)
            with torch.no_grad():
                sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)
            f_i = sel_bin.mean(dim=(0, 1))
            p_i = probs.mean(dim=(0, 1))
            aux_loss = (self.num_routed * torch.sum(f_i * p_i)).to(x.dtype)

            if self.has_shared_h1:
                alphas = F.softmax(self.alpha_net(x).float(), dim=-1).to(x.dtype)
                w_shared = alphas[:, :, 0:1].unsqueeze(-1)
                w_routed = (alphas[:, :, 1:2] * route_w.to(x.dtype)).unsqueeze(-1)
                head_scales = torch.cat([w_shared, w_routed], dim=2) * self.route_scale
            else:
                head_scales = (route_w.to(x.dtype) * self.route_scale).unsqueeze(-1)
            out = self.out_proj((h_cat * head_scales).reshape(B, N, D))

        return out, new_g, aux_loss


class UnifiedLongBlock(nn.Module):
    def __init__(self, layer_idx: int, variant: str, seq_len: int, d_model: int, n_heads: int, d_ff: int,
                 router_type: str, top_k: int, route_scale: float, num_global: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = UnifiedLongAttention(
            layer_idx=layer_idx, variant=variant, seq_len=seq_len, d_model=d_model, n_heads=n_heads,
            router_type=router_type, top_k=top_k, route_scale=route_scale, num_global=num_global,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, rope: Optional[RotaryEmbedding], g_state: Optional[torch.Tensor]):
        a, g_state, aux = self.attn(self.ln1(x), rope, g_state)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, g_state, aux


class UnifiedByteLM(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int = 16384,
        pos_type: str = "rope",
        vocab_size: int = 256,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        router_type: str = "mlp64",
        top_k: int = 4,
        route_scale: float = 8.0,
        num_global: int = 4,
        chunk_size: int = 64,
        rope_base: float = 100000.0,
    ):
        super().__init__()
        self.variant = variant
        self.seq_len = seq_len
        self.pos_type = pos_type
        self.chunk_size = chunk_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        if pos_type == "rope":
            self.pos_emb = None
            self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max(seq_len, 32768), base=rope_base)
        elif pos_type == "learned":
            self.pos_emb = nn.Embedding(seq_len, d_model)
            self.rope = None
        else:
            raise ValueError(f"Unknown pos_type: {pos_type}")

        self.blocks = nn.ModuleList([
            UnifiedLongBlock(l, variant, seq_len, d_model, n_heads, d_ff, router_type, top_k, route_scale, num_global)
            for l in range(n_layers)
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
        for blk in self.blocks:
            blk.attn.reset_alpha_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor):
        B, N = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(N, device=idx.device).unsqueeze(0))
        g_state = self.global_init.expand(B, N // self.chunk_size, -1, -1) if self.has_global else None

        total_aux = x.new_tensor(0.0)
        for blk in self.blocks:
            x, g_state, aux = blk(x, self.rope, g_state)
            total_aux = total_aux + aux
        logits = self.lm_head(self.ln_f(x))
        return logits, total_aux / len(self.blocks)


# =========================================================
# 5. 全量自检（空洞窗口数值等价 + 全变体严格因果 + alpha 精确对齐）
# =========================================================
def run_verify_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/3] Longformer 空洞滑动窗口数值等价性自检 (device={device}) ===")
    for N, w, d in [(256, 32, 2), (512, 64, 4), (512, 128, 2)]:
        torch.manual_seed(0)
        q = torch.randn(2, N, 2, 32, device=device)
        k = torch.randn(2, N, 2, 32, device=device)
        v = torch.randn(2, N, 2, 32, device=device)
        out_fast = dilated_window_chunk_sdpa_multi_heads(q, k, v, width=w, dilation=d)

        # 显式 O(N^2) 因果空洞布尔掩码参考实现
        i_idx = torch.arange(N, device=device).unsqueeze(1)
        j_idx = torch.arange(N, device=device).unsqueeze(0)
        diff = i_idx - j_idx
        allow = (diff >= 0) & ((diff % d) == 0) & ((diff // d) < w)
        attn_bias = torch.zeros((1, 1, N, N), device=device).masked_fill(~allow, float("-inf"))
        out_ref = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_bias
        ).transpose(1, 2)
        err = (out_fast - out_ref).abs().max().item()
        assert err < 1e-5, f"Dilated window mismatch (N={N}, w={w}, d={d}): err={err}"
        print(f"  N={N:4d}, w={w:3d}, d={d} | max_abs_err = {err:.2e} (< 1e-5) | PASS")

    print("\n=== [2/3] 非零输入 alpha 初始幅值对齐校验 (H1=1.0, Routed_Sum=7.0) ===")
    m = UnifiedByteLM("MoSH_full", seq_len=1024, pos_type="rope", top_k=4, route_scale=8.0).eval()
    rand_x = torch.randn(2, 16, 256)
    with torch.no_grad():
        attn = m.blocks[0].attn
        assert attn.alpha_net.weight.abs().max().item() == 0.0
        a = F.softmax(attn.alpha_net(rand_x).float(), dim=-1) * 8.0
        err_a = max((a[..., 0] - 1.0).abs().max().item(), (a[..., 1] - 7.0).abs().max().item())
        assert err_a < 1e-5
    print(f"  MoSH_full non-zero input max_err = {err_a:.2e} | PASS")

    print("\n=== [3/3] 全部 9 种变体严格因果零泄露自检 (seq_len=1024, cut=389) ===")
    N_chk, cut = 1024, 389
    for vname in VALID_VARIANTS:
        torch.manual_seed(0)
        model = UnifiedByteLM(vname, seq_len=N_chk, pos_type="rope", top_k=4, route_scale=8.0).to(device).eval()
        x1 = torch.randint(0, 256, (2, N_chk), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 57) % 256
        with torch.no_grad():
            o1, _ = model(x1)
            o2, _ = model(x2)
        db = (o1[:, :cut] - o2[:, :cut]).abs().max().item()
        da = (o1[:, cut:] - o2[:, cut:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3, f"Causality failed for {vname}: db={db}, da={da}"
        p_m = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  {vname:<18} | params={p_m:.3f}M | diff[:{cut}]={db:.2e} | diff[{cut}:]={da:.2e} | PASS")
    print("\nALL A1+A4 VERIFICATION CHECKS PASSED!\n")


# =========================================================
# 6. Quick Bench & 训练/评估主循环
# =========================================================
def run_quick_bench(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    print(f"=== A1 Quick Bench (device={device}, dtype={amp_dtype}, seq_len={args.seq_len}, pos={args.pos_type}) ===")
    print(f"{'Variant':<18} {'Params(M)':>9} {'ms/step':>10} {'vs B1':>8} {'tok/s':>11} {'Peak(MB)':>10}")
    print("-" * 74)
    b1_ms = None
    for vname in args.groups:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model = UnifiedByteLM(
            vname, seq_len=args.seq_len, pos_type=args.pos_type,
            router_type=args.router_type, top_k=args.top_k, route_scale=args.route_scale,
        ).to(device)
        p_m = sum(p.numel() for p in model.parameters()) / 1e6
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = make_grad_scaler(use_scaler)
        x = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                with get_autocast_ctx(use_amp, amp_dtype):
                    logits, aux = model(x)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + args.aux_weight * aux) / args.grad_accum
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
                with get_autocast_ctx(use_amp, amp_dtype):
                    logits, aux = model(x)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + args.aux_weight * aux) / args.grad_accum
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.bench_iters * 1000.0
        tok_s = (args.batch_size * args.grad_accum * args.seq_len) / (ms / 1000.0)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        if b1_ms is None:
            b1_ms = ms
        print(f"{vname:<18} {p_m:>9.3f} {ms:>10.1f} {ms/b1_ms*100:>7.1f}% {tok_s:>11,.0f} {peak_mb:>10.1f}", flush=True)
        del model, opt, x, y
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_bpc(model: UnifiedByteLM, arr: np.ndarray, seq_len: int, batch_size: int, eval_chunks: int,
                 device: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> float:
    """严格按连续无重叠分块评估验证集/测试集 BPC（跨变体与跨种子完全确定）。"""
    model.eval()
    max_chunks = (len(arr) - 1) // seq_len
    n_chunks = min(eval_chunks, max_chunks)
    total_loss, total_toks = 0.0, 0
    for s in range(0, n_chunks, batch_size):
        cur_b = min(batch_size, n_chunks - s)
        starts = np.arange(s, s + cur_b) * seq_len
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = arr[idx].astype(np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
        with get_autocast_ctx(use_amp, amp_dtype):
            logits, _ = model(x)
            loss_sum = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
        total_loss += float(loss_sum.item())
        total_toks += y.numel()
    model.train()
    return round((total_loss / max(1, total_toks)) / math.log(2.0), 4)


def train_one_run(variant: str, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)

    model = UnifiedByteLM(
        variant=variant, seq_len=args.seq_len, pos_type=args.pos_type,
        router_type=args.router_type, top_k=args.top_k, route_scale=args.route_scale,
    ).to(device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = min(200, max(10, args.steps // 15))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )
    scaler = make_grad_scaler(use_scaler)

    val_curve = []
    t0 = time.perf_counter()
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = sample_lm_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            with get_autocast_ctx(use_amp, amp_dtype):
                logits, aux = model(x)
                ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
                loss = (ce + args.aux_weight * aux) / args.grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % args.log_interval == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            vbpc = evaluate_bpc(model, val_arr, args.seq_len, args.batch_size, args.eval_chunks, device, use_amp, amp_dtype)
            tok_s = (step * toks_per_step) / max(elapsed, 1e-6)
            print(f"[{variant:<16} | s={seed} | N={args.seq_len}] step {step:4d}/{args.steps} | val_bpc={vbpc:.4f} | {tok_s:,.0f} tok/s | {elapsed:.1f}s", flush=True)
            val_curve.append({"step": step, "val_bpc": vbpc})

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # 最终使用完整验证集与测试集（5M 字节无重叠全评）
    full_chunks = (len(val_arr) - 1) // args.seq_len
    final_val = evaluate_bpc(model, val_arr, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype)
    final_test = evaluate_bpc(model, test_arr, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype)

    ckpt_path = ""
    if not args.no_save_ckpt:
        cdir = os.path.join(args.out_dir, "checkpoints")
        os.makedirs(cdir, exist_ok=True)
        ckpt_path = os.path.join(cdir, f"ckpt_{variant}_s{seed}_N{args.seq_len}_{args.pos_type}.pt")
        torch.save({"variant": variant, "seed": seed, "args": vars(args), "state_dict": model.state_dict(), "val_bpc": final_val, "test_bpc": final_test}, ckpt_path)

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "variant": variant,
        "dataset": args.dataset,
        "seq_len": args.seq_len,
        "pos_type": args.pos_type,
        "seed": seed,
        "steps": args.steps,
        "top_k": args.top_k if variant in ("B5_no_global", "MoSH_full") else 8,
        "route_scale": args.route_scale,
        "params_M": params_m,
        "val_bpc": final_val,
        "test_bpc": final_test,
        "ms_per_step": round(train_sec / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * toks_per_step) / max(train_sec, 1e-6), 1),
        "peak_mem_MB": round(peak_mb, 1),
        "ckpt_path": ckpt_path,
        "val_curve": val_curve,
    }


def make_key(r: Dict) -> Tuple:
    return (r["variant"], r["dataset"], int(r["seq_len"]), r["pos_type"], int(r["seed"]), int(r["steps"]), int(r["top_k"]), float(r["route_scale"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true")
    parser.add_argument("--quick_bench", action="store_true")
    parser.add_argument("--bench_iters", type=int, default=10)
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=16384)
    parser.add_argument("--pos_type", type=str, default="rope", choices=["rope", "learned"], help="16K 推荐 rope；4096 补表对齐用 learned")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "linear"])
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--route_scale", type=float, default=8.0)
    parser.add_argument("--aux_weight", type=float, default=0.01)
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--eval_chunks", type=int, default=32, help="训练中途快速评估的连续分块数（最终自动全评 5M 验证/测试集）")
    parser.add_argument("--no_save_ckpt", action="store_true")
    parser.add_argument(
        "--groups", type=str, nargs="+",
        default=["B1_dense", "B5_no_routing", "Longformer_ar", "B5_no_global", "MoSH_full"],
        help=f"可选: {' '.join(VALID_VARIANTS)}",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    if args.verify_all:
        run_verify_all()
        return
    if args.quick_bench:
        run_verify_all()
        run_quick_bench(args)
        return

    assert args.seq_len % 1024 == 0, "--seq_len 必须是 1024 的整数倍（保证 Longformer_ar L3 d=4, w=256 整除对齐）"
    if args.out_dir is None:
        args.out_dir = f"a1_lm_{args.dataset}_seq{args.seq_len}_{args.pos_type}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_verify_all()
    tr, va, te = prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_a1_lm.csv")
    json_path = os.path.join(args.out_dir, "results_a1_lm_details.json")
    all_res, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_res = json.load(f)
        done_keys = {make_key(r) for r in all_res}
        print(f"[resume] 跳过已完成 {len(done_keys)} 组。\n", flush=True)

    fields = ["variant", "dataset", "seq_len", "pos_type", "seed", "steps", "top_k", "route_scale",
              "params_M", "val_bpc", "test_bpc", "ms_per_step", "tokens_per_sec", "peak_mem_MB", "ckpt_path"]
    for var in args.groups:
        for seed in args.seeds:
            k_eff = args.top_k if var in ("B5_no_global", "MoSH_full") else 8
            cur_key = (var, args.dataset, int(args.seq_len), args.pos_type, int(seed), int(args.steps), int(k_eff), float(args.route_scale))
            if cur_key in done_keys:
                continue
            r = train_one_run(var, seed, tr, va, te, args, device)
            all_res.append(r)
            done_keys.add(cur_key)
            print(f"==> DONE {var} (s={seed}): Val={r['val_bpc']:.4f} | Test={r['test_bpc']:.4f} | {r['ms_per_step']} ms/step | Peak={r['peak_mem_MB']} MB\n", flush=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for item in all_res:
                    w.writerow({k: item.get(k, "") for k in fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_res, f, indent=2, ensure_ascii=False)

    print("\n================ A1/A4 真文本语言建模汇总（均值 ± 标准差） ================")
    print(f"{'Variant':<18} {'n':>2} {'Params(M)':>9} {'Val BPC':>16} {'Test BPC':>16} {'ms/step':>9} {'Peak(MB)':>9}")
    print("-" * 86)
    for var in args.groups:
        sub = [r for r in all_res if r["variant"] == var and r["seq_len"] == args.seq_len and r["pos_type"] == args.pos_type]
        if not sub:
            continue
        v_arr = np.array([r["val_bpc"] for r in sub])
        t_arr = np.array([r["test_bpc"] for r in sub])
        v_sd = v_arr.std(ddof=1) if len(sub) > 1 else 0.0
        t_sd = t_arr.std(ddof=1) if len(sub) > 1 else 0.0
        print(
            f"{var:<18} {len(sub):>2} {sub[0]['params_M']:>9.3f} "
            f"{v_arr.mean():7.4f} ± {v_sd:6.4f} {t_arr.mean():7.4f} ± {t_sd:6.4f} "
            f"{np.mean([r['ms_per_step'] for r in sub]):>9.1f} {np.mean([r['peak_mem_MB'] for r in sub]):>9.1f}"
        )
    print(f"\n结果已保存至: {csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
