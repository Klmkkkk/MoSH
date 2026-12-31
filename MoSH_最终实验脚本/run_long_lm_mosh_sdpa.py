#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoSH 长序列文本语言建模（分块重叠 SDPA 窗口优化 + 路由消融整合版）

核心改进（针对 PyTorch 2.14 / Triton 3.8 下 FlexAttention 回归与路由显存瓶颈）：
  1. [P0 窗口头替换] 新增 `chunk_sdpa` 后端（默认；`MoSH_lite` 已移除，不再支持）：
       - 将序列按块大小 b=64 切分，每个 query 块仅关注 [前一块, 当前块] 共 128 个 key，
         用两次批处理 F.scaled_dot_product_attention（首块一次 + 其余块合并一次）同时算完全部 3/4 个异构窗口头（w=8/16/32/64）。
       - 使用对齐的 float 加性偏置掩码（64/128 为 8 的倍数），在 T4 (sm75) 上直走 Memory-Efficient Attention，
         免疫 FlexAttention/Triton 跨版本回归，且零编译开销。
       - 保留 `--window_backend {chunk_sdpa, flex, eager}` 方便同环境 A/B 对比。
  1b. [无路由对照组 `B5_no_routing`] 与 B5 完全相同的 8 个头（4 窗口 8/16/32/64 + 4 跨步 4/8/16/64），
      但 8 个头全激活、不做路由（无 router / 无 aux loss / 无 alpha_net），用于隔离“路由”本身的作用。
  2. [路由消融矩阵] 新增 `--router_types` 一键消融：
       - `factored`         : 原训练版数学等价因子分解路由（r=256，4层约 533K 参数）
       - `factored_compile` : 对 `factored` 套用 torch.compile 算子融合（零精度损失，消除 4D 中间张量写回）
       - `mlp64`            : 标准 2 层非线性 MLP 路由 256->64->GELU->R（4层 67.6K 参数，无 4D 张量，显存降 28x）
       - `mlp32`            : 紧凑 2 层非线性 MLP 路由 256->32->GELU->R（4层 34K 参数，无 4D 张量）
       - `linear`           : 单层线性路由 256->R（MoH/Switch 原版，4层 7.2K 参数，最轻量公平基线）
  3. [内置三大自检与快速测速]
       - `--verify_all` : 自动校验 (a) chunk_sdpa 前向+反向梯度数值等价性 (<1e-4)；
                                   (b) CUDA 上强制校验 EFFICIENT_ATTENTION 后端命中（无 MATH 回退）；
                                   (c) 全变体 & 全路由严格因果性 (0.00e+00 未来泄露)。
       - `--quick_bench`: 30 秒免训练测速，直接对比 `B1_dense`、`B5_no_global`、`MoSH_full` 在不同
                          `window_backend × router_type` 组合下的单步耗时与峰值显存。

Colab T4 (PyTorch 2.14+cu130) 推荐执行顺序：
  # 第 1 步：前/反向数值等价性 + EFFICIENT_ATTENTION 命中 + 严格因果自检（约 10–60 秒；含 N=4096 抽查）
  python run_long_lm_mosh_sdpa.py --verify_all

  # 第 2 步：免训练 A/B 测速（seq_len=4096, batch_size=8；默认 repeats=3 取中位数，约 2–3 分钟）
  python run_long_lm_mosh_sdpa.py --quick_bench --seq_len 4096 --batch_size 8

  # 第 3 步：正式训练（主对照 + 路由消融一键跑完，支持断点续跑）
  python run_long_lm_mosh_sdpa.py --dataset enwik8 --seq_len 4096 --steps 3000 \
      --batch_size 8 --grad_accum 2 --window_backend chunk_sdpa \
      --groups B1_dense B5_no_global MoSH_full \
      --router_types factored factored_compile mlp64 mlp32 linear \
      --seeds 0 1 --out_dir mosh_lm_enwik8_4096_sdpa_ablation
"""

import argparse
import contextlib
import csv
import gc
import json
import math
import os
import statistics
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch, "_dynamo"):
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.automatic_dynamic_shapes = False  # 保留 flex 后端时防旧版 dynamo 的 flex lowering 崩溃

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAS_FLEX_ATTN = True
except ImportError:
    flex_attention = None
    create_block_mask = None
    HAS_FLEX_ATTN = False

SUPPORTED_VARIANTS = ("B1_dense", "B2_sparse_all", "B3_moh", "B4_random_route", "B5_no_global", "B5_no_routing", "B5_nr_win", "B5_nr_str", "MoSH_full")


# =========================================================
# 0. PyTorch 2.2 ~ 2.14+ AMP / SDPA 兼容层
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
    """仅用于自检时强制要求走 Memory-Efficient Attention 后端（验证不回退 MATH）。"""
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)


# =========================================================
# 1. 数据准备：enwik8 / text8 自动下载与标准 90M / 5M / 5M 切分
# =========================================================
DATASET_URLS = {
    "enwik8": [
        "http://mattmahoney.net/dc/enwik8.zip",
        "https://data.deepai.org/enwik8.zip",
    ],
    "text8": [
        "http://mattmahoney.net/dc/text8.zip",
        "https://data.deepai.org/text8.zip",
    ],
}


def prepare_byte_dataset(dataset: str, data_dir: str, custom_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                downloaded = False
                for url in DATASET_URLS[dataset]:
                    try:
                        print(f"正在下载 {dataset} ({url}) ...", flush=True)
                        urllib.request.urlretrieve(url, zip_path)
                        downloaded = True
                        break
                    except Exception as e:
                        print(f"下载失败 ({url}): {e}", flush=True)
                if not downloaded:
                    raise RuntimeError(f"自动下载 {dataset} 失败，请通过 --data_path 指定本地文件。")
            print(f"正在解压 {zip_path} ...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(data_dir)

    with open(raw_path, "rb") as f:
        raw_bytes = np.frombuffer(f.read(), dtype=np.uint8)

    total_len = len(raw_bytes)
    if total_len >= 100_000_000:
        train_arr = raw_bytes[:90_000_000]
        val_arr = raw_bytes[90_000_000:95_000_000]
        test_arr = raw_bytes[95_000_000:100_000_000]
    else:
        n_train = int(total_len * 0.90)
        n_val = int(total_len * 0.05)
        train_arr = raw_bytes[:n_train]
        val_arr = raw_bytes[n_train : n_train + n_val]
        test_arr = raw_bytes[n_train + n_val :]

    print(f"数据加载完成: {raw_path} | train={len(train_arr):,} | val={len(val_arr):,} | test={len(test_arr):,} bytes", flush=True)
    return train_arr, val_arr, test_arr


def sample_lm_batch(arr: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(arr) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(seq_len + 1)[None, :]
    chunks = arr[starts[:, None] + offsets]
    t = torch.from_numpy(chunks.astype(np.int64)).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


# =========================================================
# 2. 窗口头多后端实现：P0 分块重叠 SDPA / FlexAttention / Eager
# =========================================================
_CHUNK_MASK_CACHE: Dict[Tuple[Tuple[int, ...], int, torch.dtype, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_COMPILED_FLEX = None
_FLEX_BM_CACHE: Dict[Tuple[Tuple[int, ...], int, str], object] = {}


def get_chunk_sdpa_masks(
    widths: Tuple[int, ...],
    block_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    预构造并缓存分块重叠 SDPA 所需的两张极小加性浮点偏置掩码（对齐到 8 的倍数，直走 EFFICIENT_ATTENTION）：
      - mask_first: [1, Hw, b, b]   仅用于第 0 块 (m=0)，不存在左侧前驱块
      - mask_rest : [1, Hw, b, 2*b] 用于后续所有块 (m=1..M-1)，每个 query 块关注 [前一块, 当前块]
    """
    key = (widths, block_size, dtype, str(device))
    if key not in _CHUNK_MASK_CACHE:
        b = block_size
        r = torch.arange(b, device=device).unsqueeze(1)       # [b, 1]
        c0 = torch.arange(b, device=device).unsqueeze(0)      # [1, b]
        cr = torch.arange(2 * b, device=device).unsqueeze(0)  # [1, 2b]

        m0_list, mr_list = [], []
        for w in widths:
            allow0 = (c0 <= r) & ((r - c0) < w)
            dist_r = (b + r) - cr
            allowr = (dist_r >= 0) & (dist_r < w)
            m0 = torch.zeros((b, b), dtype=dtype, device=device).masked_fill(~allow0, float("-inf"))
            mr = torch.zeros((b, 2 * b), dtype=dtype, device=device).masked_fill(~allowr, float("-inf"))
            m0_list.append(m0)
            mr_list.append(mr)

        mask_first = torch.stack(m0_list, dim=0).unsqueeze(0).contiguous()  # [1, Hw, b, b]
        mask_rest = torch.stack(mr_list, dim=0).unsqueeze(0).contiguous()   # [1, Hw, b, 2b]
        _CHUNK_MASK_CACHE[key] = (mask_first, mask_rest)
    return _CHUNK_MASK_CACHE[key]


def window_chunk_sdpa_multi_heads(
    q_win: torch.Tensor,
    k_win: torch.Tensor,
    v_win: torch.Tensor,
    widths: Tuple[int, ...],
    block_size: int = 64,
) -> torch.Tensor:
    """
    P0 核心算子：分块重叠 SDPA 窗口注意力（支持同时批处理多宽度窗口头）。
      输入 q_win, k_win, v_win: [B, N, Hw, Dh]
      要求：max(widths) <= block_size 且 N % block_size == 0
      输出: [B, N, Hw, Dh]
    复杂度严格 O(N * block_size)，单次融合内核完成所有块与所有窗口头，无 Flex/Triton 回归风险。
    """
    B, N, Hw, Dh = q_win.shape
    b = block_size
    assert max(widths) <= b, f"窗口宽度 {widths} 超过分块大小 block_size={b}"
    assert N % b == 0, f"seq_len ({N}) 必须能被 block_size={b} 整除"
    M = N // b

    mask_first, mask_rest = get_chunk_sdpa_masks(widths, b, q_win.dtype, q_win.device)

    # 零拷贝 reshape 成块：[B, M, b, Hw, Dh]
    q_blk = q_win.reshape(B, M, b, Hw, Dh)
    k_blk = k_win.reshape(B, M, b, Hw, Dh)
    v_blk = v_win.reshape(B, M, b, Hw, Dh)

    # 1. 第 0 块 (m=0): [B, Hw, b, Dh]
    q0 = q_blk[:, 0].transpose(1, 2)
    k0 = k_blk[:, 0].transpose(1, 2)
    v0 = v_blk[:, 0].transpose(1, 2)
    out0 = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=mask_first)  # [B, Hw, b, Dh]
    out0 = out0.transpose(1, 2).unsqueeze(1)  # [B, 1, b, Hw, Dh]

    if M == 1:
        return out0.reshape(B, N, Hw, Dh)

    # 2. 其余所有块 (m=1..M-1): 拼接 [前一块, 当前块] -> [B, M-1, 2b, Hw, Dh]
    qr = q_blk[:, 1:].transpose(2, 3).reshape(B * (M - 1), Hw, b, Dh)
    kr = torch.cat([k_blk[:, :-1], k_blk[:, 1:]], dim=2).transpose(2, 3).reshape(B * (M - 1), Hw, 2 * b, Dh)
    vr = torch.cat([v_blk[:, :-1], v_blk[:, 1:]], dim=2).transpose(2, 3).reshape(B * (M - 1), Hw, 2 * b, Dh)

    outr = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=mask_rest)  # [B*(M-1), Hw, b, Dh]
    outr = outr.view(B, M - 1, Hw, b, Dh).transpose(2, 3)  # [B, M-1, b, Hw, Dh]

    return torch.cat([out0, outr], dim=1).reshape(B, N, Hw, Dh)


def _make_window_mask_mod(widths: Tuple[int, ...]):
    def mask_mod(b, h, q_idx, kv_idx):
        w = torch.full_like(h, widths[0])
        for idx, width in enumerate(widths[1:], start=1):
            w = torch.where(h == idx, width, w)
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w)
    return mask_mod


def window_flex_multi_heads(q_win: torch.Tensor, k_win: torch.Tensor, v_win: torch.Tensor, widths: Tuple[int, ...]) -> torch.Tensor:
    """保留 FlexAttention 后端用于同环境 A/B 测速对比。输入/输出: [B, N, Hw, Dh]"""
    global _COMPILED_FLEX
    assert HAS_FLEX_ATTN and q_win.is_cuda, "FlexAttention 需要 CUDA + PyTorch >= 2.5"
    if _COMPILED_FLEX is None:
        _COMPILED_FLEX = torch.compile(flex_attention)
    N = q_win.size(1)
    key = (widths, N, str(q_win.device))
    if key not in _FLEX_BM_CACHE:
        _FLEX_BM_CACHE[key] = create_block_mask(
            _make_window_mask_mod(widths),
            B=None, H=len(widths), Q_LEN=N, KV_LEN=N, device=q_win.device, BLOCK_SIZE=128,
        )
    q_t = q_win.transpose(1, 2).contiguous()
    k_t = k_win.transpose(1, 2).contiguous()
    v_t = v_win.transpose(1, 2).contiguous()
    return _COMPILED_FLEX(q_t, k_t, v_t, block_mask=_FLEX_BM_CACHE[key]).transpose(1, 2)


def window_eager_multi_heads(q_win: torch.Tensor, k_win: torch.Tensor, v_win: torch.Tensor, widths: Tuple[int, ...]) -> torch.Tensor:
    B, N, Hw, Dh = q_win.shape
    outs = []
    for hi, w in enumerate(widths):
        w_eff = min(w, N)
        qh, kh, vh = q_win[:, :, hi], k_win[:, :, hi], v_win[:, :, hi]
        k_win_t = F.pad(kh, (0, 0, w_eff - 1, 0)).unfold(1, w_eff, 1)
        v_win_t = F.pad(vh, (0, 0, w_eff - 1, 0)).unfold(1, w_eff, 1)
        scores = torch.einsum("bnd,bndw->bnw", qh, k_win_t) / math.sqrt(Dh)
        pos = torch.arange(N, device=qh.device).unsqueeze(1)
        off = torch.arange(w_eff - 1, -1, -1, device=qh.device).unsqueeze(0)
        scores = scores.masked_fill(~((pos - off) >= 0).unsqueeze(0), float("-inf"))
        outs.append(torch.einsum("bnw,bndw->bnd", F.softmax(scores, dim=-1), v_win_t))
    return torch.stack(outs, dim=2)


def window_dispatch(q_win: torch.Tensor, k_win: torch.Tensor, v_win: torch.Tensor, widths: Tuple[int, ...], backend: str) -> torch.Tensor:
    if backend == "chunk_sdpa":
        return window_chunk_sdpa_multi_heads(q_win, k_win, v_win, widths, block_size=max(64, max(widths)))
    elif backend == "flex":
        if HAS_FLEX_ATTN and q_win.is_cuda:
            return window_flex_multi_heads(q_win, k_win, v_win, widths)
        return window_chunk_sdpa_multi_heads(q_win, k_win, v_win, widths, block_size=max(64, max(widths)))
    elif backend == "eager":
        return window_eager_multi_heads(q_win, k_win, v_win, widths)
    else:
        raise ValueError(f"Unknown window backend: {backend}")


# =========================================================
# 3. 跨步 SDPA 与 因果全局算子
# =========================================================
def strided_sdpa_head(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: int) -> torch.Tensor:
    B, N, Dh = q.shape
    assert N % s == 0, f"seq_len ({N}) 必须能被步幅 s={s} 整除"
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
    all_scores = torch.cat([rep_scores, self_score], dim=-1)
    attn = F.softmax(all_scores, dim=-1)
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
    x_attn = F.softmax(torch.cat([x_to_g, x_self], dim=-1), dim=-1)
    x_out = (torch.einsum("bmcg,bmgd->bmcd", x_attn[..., :G], gv_in) + x_attn[..., G:] * v_blk).reshape(B, N, Dh)

    k_blk_all = torch.cat([gk_in, k_blk], dim=2)
    v_blk_all = torch.cat([gv_in, v_blk], dim=2)
    u_scores = torch.einsum("bmgd,bmkd->bmgk", gq_in, k_blk_all) * scale
    u_out = torch.einsum("bmgk,bmkd->bmgd", F.softmax(u_scores, dim=-1), v_blk_all)

    u_slot = u_out.permute(0, 2, 1, 3).contiguous()
    s_out = F.scaled_dot_product_attention(u_slot, u_slot, u_slot, is_causal=True).permute(0, 2, 1, 3)
    s_shifted = torch.cat([torch.zeros_like(s_out[:, :1]), s_out[:, :-1]], dim=1)
    return x_out, s_shifted


# =========================================================
# 4. 路由消融模块集合（5 种路由）
# =========================================================
class FactoredTrainingRouter(nn.Module):
    """原训练版数学 100% 等价因子分解路由（r=256）。"""
    def __init__(self, d_model: int, num_routed: int):
        super().__init__()
        self.d_model = d_model
        self.num_routed = num_routed
        self.pattern_emb = nn.Parameter(torch.randn(num_routed, d_model) * 0.02)
        self.fc1_x = nn.Linear(d_model, d_model, bias=True)
        self.fc1_p = nn.Linear(d_model, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hx = self.fc1_x(x)
        hp = self.fc1_p(self.pattern_emb)
        hidden = F.gelu(hx.unsqueeze(2) + hp.view(1, 1, self.num_routed, self.d_model))
        return self.fc2(hidden).squeeze(-1)


class StandardMLPRouter(nn.Module):
    """标准 2 层非线性 MLP 路由：Linear(d -> hidden) -> GELU -> Linear(hidden -> R)，无 4D 张量。"""
    def __init__(self, d_model: int, num_routed: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_routed),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LinearRouter(nn.Module):
    """单层线性路由：Linear(d -> R)，与 MoH / Switch Transformer 原版一致。"""
    def __init__(self, d_model: int, num_routed: int):
        super().__init__()
        self.proj = nn.Linear(d_model, num_routed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def build_router(router_type: str, d_model: int, num_routed: int, device_is_cuda: bool) -> nn.Module:
    if router_type == "factored":
        return FactoredTrainingRouter(d_model, num_routed)
    elif router_type == "factored_compile":
        r = FactoredTrainingRouter(d_model, num_routed)
        if device_is_cuda and hasattr(torch, "compile"):
            return torch.compile(r, fullgraph=True)
        return r
    elif router_type == "mlp64":
        return StandardMLPRouter(d_model, num_routed, hidden_dim=64)
    elif router_type == "mlp32":
        return StandardMLPRouter(d_model, num_routed, hidden_dim=32)
    elif router_type == "linear":
        return LinearRouter(d_model, num_routed)
    else:
        raise ValueError(f"Unknown router_type: {router_type}")


# =========================================================
# 5. MoSH 语言模型主体（4 层 / d=256 / 8 头 / d_ff=512）
# =========================================================
class MoSHLMAttentionV2(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int,
        window_backend: str = "chunk_sdpa",
        router_type: str = "factored",
        device_is_cuda: bool = False,
        d_model: int = 256,
        n_heads: int = 8,
        top_k: int = 2,
        num_global: int = 4,
        chunk_size: int = 64,
    ):
        super().__init__()
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"Unsupported variant: {variant}. 支持: {SUPPORTED_VARIANTS}")
        assert seq_len % chunk_size == 0, f"seq_len ({seq_len}) 必须是 {chunk_size} 的整数倍"
        self.variant = variant
        self.seq_len = seq_len
        self.window_backend = window_backend
        self.router_type = router_type
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.top_k = top_k
        self.route_scale = 1.0  # 幅值缩放：route_w *= route_scale（H=8 实验用）
        self.num_global = num_global
        self.chunk_size = chunk_size

        self.is_dense = variant in ("B1_dense", "B3_moh")
        # B5 头组：4 个窗口头 (8/16/32/64) + 4 个跨步头 (4/8/16/64)。
        #   B5_no_global  = 同组头 + top-2/8 路由
        #   B5_no_routing = 同组头全激活、无路由（无 router / aux / alpha_net）
        self.uses_b5_heads = variant in ("B5_no_global", "B5_no_routing", "B5_nr_win", "B5_nr_str")
        self.is_no_global = (variant == "B5_no_global")
        self.has_shared_h1 = variant in ("B3_moh", "B4_random_route", "MoSH_full")
        self.use_routing = variant in ("B3_moh", "B4_random_route", "B5_no_global", "MoSH_full")
        self.random_routing = (variant == "B4_random_route")
        self.has_h8 = variant in ("B2_sparse_all", "B4_random_route", "MoSH_full")

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.num_routed = 8 if self.uses_b5_heads else 7
        if self.use_routing and not self.random_routing:
            self.router = build_router(router_type, d_model, self.num_routed, device_is_cuda)
            if self.has_shared_h1:
                self.alpha_net = nn.Linear(d_model, 2)

        if self.has_h8:
            pos = torch.arange(seq_len).unsqueeze(1)
            R = (seq_len + chunk_size - 1) // chunk_size
            r_pos = (torch.arange(R) * chunk_size).unsqueeze(0)
            self.register_buffer("rep_valid_64", r_pos < pos, persistent=False)

    def forward(self, x: torch.Tensor, g_state: Optional[torch.Tensor] = None):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, N, H, Dh]

        new_g = g_state
        if self.is_dense:
            qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            h_cat = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)
        elif self.uses_b5_heads:
            if self.variant == "B5_nr_win":
                h_cat = window_dispatch(q, k, v, (8, 16, 32, 64, 8, 16, 32, 64), self.window_backend)
            elif self.variant == "B5_nr_str":
                h_str = [
                    strided_sdpa_head(q[:, :, i], k[:, :, i], v[:, :, i], s)
                    for i, s in enumerate((4, 8, 16, 64, 4, 8, 16, 64))
                ]
                h_cat = torch.stack(h_str, dim=2)
            else:
                h_win = window_dispatch(q[:, :, 0:4], k[:, :, 0:4], v[:, :, 0:4], (8, 16, 32, 64), self.window_backend)
                h_str = [
                    strided_sdpa_head(q[:, :, 4], k[:, :, 4], v[:, :, 4], 4),
                    strided_sdpa_head(q[:, :, 5], k[:, :, 5], v[:, :, 5], 8),
                    strided_sdpa_head(q[:, :, 6], k[:, :, 6], v[:, :, 6], 16),
                    strided_sdpa_head(q[:, :, 7], k[:, :, 7], v[:, :, 7], 64),
                ]
                h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)
        else:
            h1 = block_global_causal_head(q[:, :, 0], k[:, :, 0], v[:, :, 0], self.chunk_size, self.rep_valid_64[:N, :])
            h_win = window_dispatch(q[:, :, 1:4], k[:, :, 1:4], v[:, :, 1:4], (8, 32, 64), self.window_backend)
            h5 = strided_sdpa_head(q[:, :, 4], k[:, :, 4], v[:, :, 4], 4)
            h6 = strided_sdpa_head(q[:, :, 5], k[:, :, 5], v[:, :, 5], 16)
            h7 = strided_sdpa_head(q[:, :, 6], k[:, :, 6], v[:, :, 6], 64)

            M = N // self.chunk_size
            g_qkv = self.qkv(g_state).view(B, M, self.num_global, 3, self.n_heads, self.head_dim)
            gq, gk, gv = g_qkv.unbind(dim=3)
            h8, s_shifted = causal_global_token_head(
                q[:, :, 7], k[:, :, 7], v[:, :, 7],
                gq[:, :, :, 7], gk[:, :, :, 7], gv[:, :, :, 7],
                chunk_size=self.chunk_size,
            )
            w_o_h8 = self.out_proj.weight[:, 7 * self.head_dim : 8 * self.head_dim]
            new_g = g_state + F.linear(s_shifted, w_o_h8)

            h_cat = torch.cat(
                [h1.unsqueeze(2), h_win, h5.unsqueeze(2), h6.unsqueeze(2), h7.unsqueeze(2), h8.unsqueeze(2)],
                dim=2,
            )

        aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        routing_freq = None

        if not self.use_routing:
            out = self.out_proj(h_cat.reshape(B, N, D))
        else:
            if self.random_routing:
                probs = F.softmax(torch.randn(B, N, self.num_routed, device=x.device, dtype=x.dtype), dim=-1)
            else:
                logits = self.router(x)
                probs = F.softmax(logits, dim=-1)

            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)
            if self.route_scale != 1.0:
                route_w = route_w * self.route_scale

            with torch.no_grad():
                sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)
                routing_freq = sel_bin.float().mean(dim=(0, 1))

            if not self.random_routing:
                f_i = sel_bin.float().mean(dim=(0, 1))
                p_i = probs.float().mean(dim=(0, 1))
                aux_loss = (self.num_routed * torch.sum(f_i * p_i)).to(x.dtype)

            if self.has_shared_h1:
                if self.random_routing:
                    w_shared = torch.full((B, N, 1, 1), 0.5, device=x.device, dtype=x.dtype)
                    w_routed = (0.5 * route_w).unsqueeze(-1)
                else:
                    alphas = F.softmax(self.alpha_net(x), dim=-1)
                    w_shared = alphas[:, :, 0:1].unsqueeze(-1)
                    w_routed = (alphas[:, :, 1:2] * route_w).unsqueeze(-1)
                head_scales = torch.cat([w_shared, w_routed], dim=2)
            else:
                head_scales = route_w.unsqueeze(-1)

            out = self.out_proj((h_cat * head_scales).reshape(B, N, D))

        return out, new_g, aux_loss, routing_freq


class LMBlockV2(nn.Module):
    def __init__(self, variant: str, seq_len: int, window_backend: str, router_type: str, device_is_cuda: bool, d_model: int, n_heads: int, d_ff: int, top_k: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MoSHLMAttentionV2(variant, seq_len, window_backend, router_type, device_is_cuda, d_model, n_heads, top_k=top_k)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, g_state: Optional[torch.Tensor]):
        a, g_state, aux, rf = self.attn(self.ln1(x), g_state)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, g_state, aux, rf


class MoSHByteLMV2(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int = 4096,
        window_backend: str = "chunk_sdpa",
        router_type: str = "factored",
        device_is_cuda: bool = False,
        vocab_size: int = 256,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        num_global: int = 4,
        chunk_size: int = 64,
        top_k: int = 2,
    ):
        super().__init__()
        self.variant = variant
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            LMBlockV2(variant, seq_len, window_backend, router_type, device_is_cuda, d_model, n_heads, d_ff, top_k)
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
# 6. 三合一自检：前/反向数值等价性 + EFFICIENT_ATTENTION 校验 + 严格因果性
# =========================================================
def run_verify_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/4] Chunk-SDPA Window Forward + Backward Parity Check (device={device}, fp32) ===")
    torch.manual_seed(0)
    B, N, Dh = 2, 256, 32
    widths = (8, 16, 32, 64)
    Hw = len(widths)

    q0 = torch.randn(B, N, Hw, Dh, device=device)
    k0 = torch.randn(B, N, Hw, Dh, device=device)
    v0 = torch.randn(B, N, Hw, Dh, device=device)
    grad_out = torch.randn(B, N, Hw, Dh, device=device)

    q1, k1, v1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    q2, k2, v2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)

    out_chunk = window_chunk_sdpa_multi_heads(q1, k1, v1, widths, block_size=64)
    out_chunk.backward(grad_out)

    # 显式 N x N bool mask 参考实现
    idx = torch.arange(N, device=device)
    i_idx, j_idx = idx.unsqueeze(1), idx.unsqueeze(0)
    ref_heads = []
    for hi, w in enumerate(widths):
        allow = (j_idx <= i_idx) & ((i_idx - j_idx) < w)
        sc = torch.matmul(q2[:, :, hi], k2[:, :, hi].transpose(-2, -1)) / math.sqrt(Dh)
        sc = sc.masked_fill(~allow.unsqueeze(0), float("-inf"))
        ref_heads.append(torch.matmul(F.softmax(sc, dim=-1), v2[:, :, hi]))
    out_ref = torch.stack(ref_heads, dim=2)
    out_ref.backward(grad_out)

    fd = (out_chunk - out_ref).abs().max().item()
    dq = (q1.grad - q2.grad).abs().max().item()
    dk = (k1.grad - k2.grad).abs().max().item()
    dv = (v1.grad - v2.grad).abs().max().item()
    print(f"  widths={widths} | Fwd={fd:.2e} | dQ={dq:.2e} | dK={dk:.2e} | dV={dv:.2e} | {'PASS' if max(fd,dq,dk,dv)<1e-4 else 'FAIL'}")
    assert max(fd, dq, dk, dv) < 1e-4, "Chunk-SDPA parity check failed!"

    print(f"\n=== [2/4] CUDA EFFICIENT_ATTENTION Kernel Enforcement Check ===")
    if device.type == "cuda":
        qh = torch.randn(2, 256, 4, 32, device=device, dtype=torch.float16, requires_grad=True)
        kh = torch.randn(2, 256, 4, 32, device=device, dtype=torch.float16, requires_grad=True)
        vh = torch.randn(2, 256, 4, 32, device=device, dtype=torch.float16, requires_grad=True)
        with efficient_sdpa_ctx():
            oh = window_chunk_sdpa_multi_heads(qh, kh, vh, (8, 16, 32, 64), block_size=64)
            oh.sum().backward()
        print("  Chunk-SDPA (fp16) fwd+bwd ran strictly inside SDPBackend.EFFICIENT_ATTENTION: PASS (no MATH fallback!)")
    else:
        print("  (Skipped: CPU mode; will auto-verify on T4 CUDA)")

    print(f"\n=== [3/4] Strict Causality Check Across Variants & Router Types (seq_len=256) ===")
    check_cases = [
        ("B1_dense", "factored"),
        ("B5_no_global", "factored"),
        ("B5_no_global", "mlp64"),
        ("B5_no_routing", "factored"),
        ("B5_nr_win", "factored"),
        ("B5_nr_str", "factored"),
        ("MoSH_full", "factored"),
        ("MoSH_full", "mlp64"),
        ("MoSH_full", "mlp32"),
        ("MoSH_full", "linear"),
    ]
    cut = 97
    for var, rtype in check_cases:
        torch.manual_seed(0)
        m = MoSHByteLMV2(var, seq_len=256, window_backend="chunk_sdpa", router_type=rtype, device_is_cuda=(device.type=="cuda")).to(device).eval()
        x1 = torch.randint(0, 256, (2, 256), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 137) % 256
        with torch.no_grad():
            o1, _, _, _ = m(x1)
            o2, _, _, _ = m(x2)
        db = (o1[:, :cut] - o2[:, :cut]).abs().max().item()
        da = (o1[:, cut:] - o2[:, cut:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3, f"Causality failed for {var}/{rtype}"
        print(f"  {var:<14} | router={rtype:<10} | diff[:{cut}]={db:.2e} | diff[{cut}:]={da:.2e} | PASS")

    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"\n=== [4/4] Long-seq (seq_len=4096, B=1) chunk_sdpa causality spot-check ===")
    torch.manual_seed(0)
    ml = MoSHByteLMV2("MoSH_full", seq_len=4096, window_backend="chunk_sdpa", router_type="factored",
                      device_is_cuda=(device.type == "cuda")).to(device).eval()
    cut_l = 2000
    xl1 = torch.randint(0, 256, (1, 4096), device=device)
    xl2 = xl1.clone()
    xl2[:, cut_l:] = (xl2[:, cut_l:] + 137) % 256
    with torch.no_grad():
        ol1, _, _, _ = ml(xl1)
        ol2, _, _, _ = ml(xl2)
    db_l = (ol1[:, :cut_l] - ol2[:, :cut_l]).abs().max().item()
    da_l = (ol1[:, cut_l:] - ol2[:, cut_l:]).abs().max().item()
    assert db_l < 1e-5 and da_l > 1e-3, f"Long-seq causality failed: {db_l}, {da_l}"
    print(f"  MoSH_full/chunk_sdpa | N=4096 | diff[:{cut_l}]={db_l:.2e} | diff[{cut_l}:]={da_l:.2e} | PASS")
    del ml, ol1, ol2
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("\nALL VERIFICATION CHECKS PASSED!\n")


# =========================================================
# 7. 免训练 30 秒 A/B 测速（Window Backend × Router Type）
# =========================================================
def run_quick_bench(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    print(f"=== Quick A/B Speed & Memory Bench (device={device}, PyTorch {torch.__version__}) ===")
    print(f"seq_len={args.seq_len}, batch_size={args.batch_size}, grad_accum={args.grad_accum} (tokens/step={args.batch_size*args.grad_accum*args.seq_len})\n")

    configs = [
        ("B1_dense",     "chunk_sdpa", "linear"),
        ("B5_no_routing", "chunk_sdpa", "none"),
        ("B5_no_routing", "flex",       "none"),
        ("B5_no_global", "flex",       "factored"),
        ("B5_no_global", "chunk_sdpa", "factored"),
        ("B5_no_global", "chunk_sdpa", "factored_compile"),
        ("B5_no_global", "chunk_sdpa", "mlp64"),
        ("B5_no_global", "chunk_sdpa", "linear"),
        ("MoSH_full",    "flex",       "factored"),
        ("MoSH_full",    "chunk_sdpa", "factored"),
        ("MoSH_full",    "chunk_sdpa", "factored_compile"),
        ("MoSH_full",    "chunk_sdpa", "mlp64"),
        ("MoSH_full",    "chunk_sdpa", "mlp32"),
        ("MoSH_full",    "chunk_sdpa", "linear"),
    ]

    rows = []
    b1_ms = None
    print(f"{'Variant':<14} {'WinBackend':<11} {'Router':<17} {'Params(M)':>9} {'ms/step':>9} {'vs B1':>8} {'Peak(MB)':>9}")
    print("-" * 85)
    for var, wb, rt in configs:
        if wb == "flex" and not (HAS_FLEX_ATTN and device.type == "cuda"):
            continue
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model = MoSHByteLMV2(
            variant=var, seq_len=args.seq_len, window_backend=wb, router_type=rt, device_is_cuda=(device.type == "cuda"),
            top_k=args.top_k
        ).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
        scaler = make_grad_scaler(use_amp)
        x = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)

        # Warmup (3 steps)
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

        iters = args.bench_iters
        repeats = args.bench_repeats
        rep_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(iters):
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
            rep_ms.append((time.perf_counter() - t0) / iters * 1000.0)
        ms = statistics.median(rep_ms)
        ms_min, ms_max = min(rep_ms), max(rep_ms)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

        if b1_ms is None:
            b1_ms = ms
        rel = f"{ms / b1_ms * 100:.1f}%"
        print(f"{var:<14} {wb:<11} {rt:<17} {params_m:>9.3f} {ms:>9.1f} {rel:>8} {peak_mb:>9.1f}  (min {ms_min:.1f} / max {ms_max:.1f})", flush=True)
        rows.append({
            "variant": var, "window_backend": wb, "router_type": rt,
            "seq_len": args.seq_len, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "params_M": round(params_m, 3), "ms_per_step": round(ms, 2),
            "ms_min": round(ms_min, 2), "ms_max": round(ms_max, 2), "bench_repeats": repeats, "bench_iters": iters,
            "rel_to_B1_pct": round(ms / b1_ms * 100, 1), "peak_mem_MB": round(peak_mb, 1),
            "torch_version": torch.__version__,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        })
        del model, opt, x, y
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_csv = os.path.join(args.out_dir, f"quick_bench_seq{args.seq_len}.csv") if args.out_dir else f"quick_bench_seq{args.seq_len}.csv"
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n快速测速完成！结果已保存至：{out_csv}")


# =========================================================
# 8. 正式训练与路由消融主循环
# =========================================================
def compute_global_cos_sim(g_state: Optional[torch.Tensor]) -> Optional[float]:
    if g_state is None:
        return None
    g_use = g_state[:, 1:, :, :] if g_state.size(1) > 1 else g_state
    g_norm = F.normalize(g_use.float(), dim=-1)
    sim_mat = torch.matmul(g_norm, g_norm.transpose(-2, -1))
    G = sim_mat.size(-1)
    off_diag = ~torch.eye(G, dtype=torch.bool, device=sim_mat.device)
    return round(sim_mat[..., off_diag].mean().item(), 4)


@torch.no_grad()
def evaluate_split(model, arr, seq_len, batch_size, eval_batches, device, use_amp):
    model.eval()
    rng = np.random.default_rng(2026)
    total_loss, all_freqs, cos_sims = 0.0, [], []
    for _ in range(eval_batches):
        x, y = sample_lm_batch(arr, batch_size, seq_len, rng, device)
        with get_autocast_ctx(use_amp):
            logits, _, layer_freqs, g_state = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item()
        if layer_freqs:
            all_freqs.append(layer_freqs)
        cs = compute_global_cos_sim(g_state)
        if cs is not None:
            cos_sims.append(cs)
    avg_loss = total_loss / eval_batches
    model.train()
    return {
        "loss": round(avg_loss, 4),
        "bpc": round(avg_loss / math.log(2.0), 4),
        "routing_freq_per_layer": torch.tensor(all_freqs).mean(dim=0).tolist() if all_freqs else None,
        "h8_cos_sim": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
    }


def train_one_run(variant: str, router_type: str, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = MoSHByteLMV2(
        variant=variant,
        seq_len=args.seq_len,
        window_backend=args.window_backend,
        router_type=router_type,
        device_is_cuda=(device.type == "cuda"),
        top_k=args.top_k,
    ).to(device)
    for _blk in model.blocks:
        _blk.attn.route_scale = args.route_scale

    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    warmup_steps = min(200, max(10, args.steps // 15))
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = (device.type == "cuda")
    scaler = make_grad_scaler(use_amp)

    # 预热 2 步完成编译/缓存初始化
    model.train()
    for _ in range(2):
        x, y = sample_lm_batch(train_arr, args.batch_size, args.seq_len, rng, device)
        optimizer.zero_grad(set_to_none=True)
        with get_autocast_ctx(use_amp):
            logits, aux, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) + 0.01 * aux
        scaler.scale(loss).backward()
        optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    val_curve = []
    t0 = time.perf_counter()
    tokens_per_opt_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_lm_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            with get_autocast_ctx(use_amp):
                logits, aux_loss, _, _ = model(x)
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = (ce_loss + 0.01 * aux_loss) / args.grad_accum
            scaler.scale(loss).backward()
            step_ce += ce_loss.item() / args.grad_accum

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
            tok_s = (step * tokens_per_opt_step) / max(elapsed, 1e-6)
            print(
                f"[{variant} | {router_type} | s={seed}] step {step}/{args.steps} "
                f"| train_bpc={train_bpc:.4f} | val_bpc={val_res['bpc']:.4f} "
                f"| {tok_s:,.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )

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
        "window_backend": args.window_backend if variant not in ("B1_dense", "B3_moh") else "sdpa_dense",
        "router_type": router_type if variant not in ("B1_dense", "B2_sparse_all", "B4_random_route", "B5_no_routing", "B5_nr_win", "B5_nr_str") else "none",
        "dataset": args.dataset if args.data_path is None else os.path.basename(args.data_path),
        "seq_len": args.seq_len,
        "seed": seed,
        "steps": args.steps,
        "top_k": int(args.top_k),
        "route_scale": float(args.route_scale),
        "params_M": round(num_params / 1e6, 3),
        "val_bpc": final_val["bpc"],
        "test_bpc": final_test["bpc"],
        "train_time_s": round(train_time, 1),
        "ms_per_step": round(train_time / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * tokens_per_opt_step) / max(train_time, 1e-6), 1),
        "peak_mem_MB": round(peak_mb, 1),
        "h8_cos_sim": final_val["h8_cos_sim"],
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "routing_freq_per_layer": final_val["routing_freq_per_layer"],
        "val_curve": val_curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true", help="运行前/反向数值等价性、SDPA后端命中与严格因果自检")
    parser.add_argument("--quick_bench", action="store_true", help="运行免训练 30 秒 Window Backend × Router Type 测速")
    parser.add_argument("--bench_iters", type=int, default=10, help="quick_bench 每个 repeat 的计时步数")
    parser.add_argument("--bench_repeats", type=int, default=3, help="quick_bench 重复次数（取中位数）")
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
    parser.add_argument("--top_k", type=int, default=2, help="top-k routed heads (top_k sweep)")
    parser.add_argument("--route_scale", type=float, default=1.0, help="route_w *= route_scale (amplitude scaling; H=8 -> 8.0)")
    parser.add_argument("--window_backend", type=str, default="chunk_sdpa", choices=["chunk_sdpa", "flex", "eager"])
    parser.add_argument(
        "--groups", type=str, nargs="+", choices=SUPPORTED_VARIANTS,
        default=["B1_dense", "B5_no_routing", "B5_no_global", "MoSH_full"],
    )
    parser.add_argument(
        "--router_types", type=str, nargs="+",
        default=["factored", "mlp64", "mlp32", "linear"],
        help="路由消融列表：factored / factored_compile / mlp64 / mlp32 / linear",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    if args.verify_all:
        run_verify_all()
        return

    if args.quick_bench:
        run_verify_all()
        run_quick_bench(args)
        return

    assert args.seq_len % 64 == 0, f"--seq_len ({args.seq_len}) 必须是 64 的倍数"
    if args.out_dir is None:
        args.out_dir = f"mosh_lm_{args.dataset}_seq{args.seq_len}_{args.window_backend}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__} | window_backend={args.window_backend}\n", flush=True)

    run_verify_all()
    train_arr, val_arr, test_arr = prepare_byte_dataset(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_lm_ablation.csv")
    json_path = os.path.join(args.out_dir, "results_lm_ablation_details.json")

    all_results = []
    done_keys = set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        done_keys = {
            (r["variant"], r["window_backend"], r["router_type"], int(r["seed"]), int(r["seq_len"]), int(r.get("top_k", 2)), float(r.get("route_scale", 1.0)))
            for r in all_results
        }
        print(f"[resume] 跳过已完成 {len(done_keys)} 组。\n", flush=True)

    csv_fields = [
        "variant", "window_backend", "router_type", "dataset", "seq_len", "seed", "steps",
        "params_M", "val_bpc", "test_bpc", "train_time_s", "ms_per_step", "tokens_per_sec", "peak_mem_MB", "h8_cos_sim",
        "torch_version", "device_name", "top_k", "route_scale",
    ]

    # 生成任务列表：无路由变体 (B1_dense / B2_sparse_all / B4_random_route / B5_no_routing) 只跑 1 次，避免重复
    task_plan = []
    for var in args.groups:
        if var in ("B1_dense", "B2_sparse_all", "B4_random_route", "B5_no_routing", "B5_nr_win", "B5_nr_str"):
            task_plan.append((var, "none"))
        else:
            for rt in args.router_types:
                task_plan.append((var, rt))

    for var, rt in task_plan:
        wb_eff = args.window_backend if var not in ("B1_dense", "B3_moh") else "sdpa_dense"
        for seed in args.seeds:
            if (var, wb_eff, rt, seed, args.seq_len, args.top_k, args.route_scale) in done_keys:
                continue
            rt_arg = "linear" if rt == "none" else rt
            res = train_one_run(var, rt_arg, seed, train_arr, val_arr, test_arr, args, device)
            all_results.append(res)
            print(
                f"==> DONE {var} | win={res['window_backend']} | router={res['router_type']} | s={seed}: "
                f"Val BPC={res['val_bpc']}, Test BPC={res['test_bpc']}, "
                f"{res['ms_per_step']} ms/step, Peak={res['peak_mem_MB']} MB\n",
                flush=True,
            )
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writeheader()
                for r in all_results:
                    writer.writerow({k: r.get(k, "") for k in csv_fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"全部实验与消融完成！结果已保存至：{csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
