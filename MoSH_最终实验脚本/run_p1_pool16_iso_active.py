#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1 实验脚本：Iso-Active-FLOPs 16 头异构专家池扩充验证（H=16, top_k=8 vs 静态 H=8）

研究假设（回应 TMLR 审阅意见 §3.2(b) 与论文 Discussion 未来方向）：
  - 在 8 头小模型上，"8 选 K" 属于等总头数减法（iso-total-head subtraction），天然受限于活跃头容量不足。
  - 若保持单头维度 Dh=32 不变，将注意力头池扩充至 H=16（内部注意力宽度 512 = 2*d_model），
    每个 token 动态激活 top_k=8 个头（活跃宽度 8*32 = 256，与静态 8 头 B5_static_H8 实现严格
    【等活跃头维度 + 等活跃注意力 FLOPs + 等活跃线性投影 FLOPs】），并配合零开销幅度对齐（route_scale=8.0，
    使活跃头权重均值=1.0、权重总和=8.0），检验“从减法转向等活跃算力加法”能否突破静态 8 头基线。

内置对照变体（均采用 4 层、d_model=256、d_ff=512 主干，默认 L4 BF16 + RoPE 对齐 P0）：
  1. B1_dense_H8           : 标准 8 头稠密基线（H=8, Dh=32，全部 8 头活跃）
  2. B5_static_H8          : 等活跃算力静态基线（即 B5_no_routing：4 窗口 [8,16,32,64] + 4 跨步 [4,8,16,64]，Dh=32）
  3. Pool16_K8_dup         : [核心扩池实验组 1] 16 头 = 2×复制 B5 拓扑，Dh=32，mlp64 路由选 top_k=8，route_scale=8.0；
                             平衡激活下与 B5_static_H8 拥有【严格一致的理想活跃注意力与投影 FLOPs】与 2× 专家容量
  4. Pool16_K8_div         : [核心扩池实验组 2] 16 头多元多尺度池（8 窗口 [4,8,12,16,24,32,48,64] + 4 跨步 [4,8,16,64]
                             + 4 空洞滑动窗口 [w64d2, w64d4, w128d2, w128d4]），Dh=32，top_k=8，route_scale=8.0；
                             检验补齐 65~512 中程感受野后的扩池动态路由收益
  5. Pool16_static_all_dup : [等总参数静态上界 1] 与 Pool16_K8_dup 完全同构同参数，全部 16 头激活并乘 0.5 对齐权重总和=8.0
  6. Pool16_static_all_div : [等总参数静态上界 2] 与 Pool16_K8_div 完全同构同参数，全部 16 头激活并乘 0.5 对齐权重总和=8.0
  7. Pool16_K8_dup_unscaled: [幅度消融对照] 同 Pool16_K8_dup 但 route_scale=1.0，验证 H=16 扩池下幅度对齐是否同样关键
  8. IsoParam_H16_K8_dh16  : [可选等总参对照] d_model=256 拆成 16 个半宽头 Dh=16（2×B5 拓扑），top_k=8，route_scale=16.0

严格工程与统计口径：
  - [P0-1] get_chunk_sdpa_masks 强制在 torch.inference_mode(False) 下创建普通张量缓存，杜绝 autograd 崩溃。
  - [M1]   纯训练单步耗时精确扣除循环内周期性 eval_sec，另行落盘 eval_sec / wall_sec。
  - [M2]   理论 FLOPs 账本同时报告“当前软掩码全算口径（all_heads_computed）”与“理想活跃头下界（ideal_active）”，绝不混用。
  - [诊断] 验证集自动统计逐层专家使用率、负载均衡度、有效专家数 exp(H_avg) 与路由熵，确认无路由塌缩。
  - [统计] 自动输出相对 B5_static_H8 的按 seed 配对差值、95% t-CI 与配对 t 检验 p 值。

Colab L4 (24GB, BF16) 推荐执行命令：
  # 1) 全量自检（空洞窗口等价 + inference->autograd 隔离 + 8变体因果零泄露 + 理论 FLOPs 账本，~5秒）
  python run_p1_pool16_iso_active.py --verify_all

  # 2) L4 4K 吞吐与显存摸底（~30秒）
  python run_p1_pool16_iso_active.py --quick_bench --seq_len 4096 --pos_type rope --batch_size 8 --grad_accum 2

  # 3) P1 核心正式实验（enwik8 4K, RoPE, 3000步, 3 seeds，L4 约 60~80 分钟）
  python run_p1_pool16_iso_active.py --dataset enwik8 --seq_len 4096 --pos_type rope --steps 3000 \
      --batch_size 8 --grad_accum 2 --aux_weight 0.01 \
      --groups B5_static_H8 Pool16_K8_dup Pool16_K8_div Pool16_static_all_dup --seeds 0 1 2 \
      --out_dir p1_pool16_4k_rope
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

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


# =========================================================
# 0. AMP / 统计 / 语料工具
# =========================================================
def get_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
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


_T975_TABLE = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
}


def paired_ttest_summary(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """计算配对差值 d = a - b 的均值、SD、95% CI、t 值、双侧 p 值与 Cohen's dz。"""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean_d = float(d.mean())
    if n < 2:
        return {"n": n, "mean": mean_d, "sd": 0.0, "ci_lo": mean_d, "ci_hi": mean_d, "t_stat": float("nan"), "p_val": float("nan"), "cohens_dz": float("nan")}
    sd_d = float(d.std(ddof=1))
    se_d = sd_d / math.sqrt(n)
    df = n - 1
    if scipy_stats is not None:
        t_crit = float(scipy_stats.t.ppf(0.975, df))
        t_stat = mean_d / se_d if se_d > 1e-12 else (0.0 if abs(mean_d) < 1e-12 else math.copysign(1e6, mean_d))
        p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df))
    else:
        t_crit = _T975_TABLE.get(df, 1.96)
        t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
        p_val = float("nan")
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    dz = mean_d / sd_d if sd_d > 1e-12 else float("nan")
    return {"n": n, "mean": mean_d, "sd": sd_d, "ci_lo": ci_lo, "ci_hi": ci_hi, "t_stat": t_stat, "p_val": p_val, "cohens_dz": dz}


DATASET_URLS = {
    "enwik8": ["http://mattmahoney.net/dc/enwik8.zip", "https://data.deepai.org/enwik8.zip"],
    "text8": ["http://mattmahoney.net/dc/text8.zip", "https://data.deepai.org/text8.zip"],
}


def prepare_byte_corpus(dataset: str, data_dir: str, custom_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "synthetic_demo":
        base = (
            b"Expanding the heterogeneous sparse head pool under iso-active FLOPs tests whether routing capacity overcomes subtraction bottlenecks. "
            b"Multi-scale windows, strided heads, and dilated windows capture complementary local and mid-range dependencies in byte-level language modeling. "
        ) * 120
        raw_bytes = np.frombuffer(base, dtype=np.uint8)
        n1, n2 = int(len(raw_bytes) * 0.70), int(len(raw_bytes) * 0.15)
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
# 1. RoPE 与稀疏算子（含 P0-1 inference_mode 隔离）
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


_CHUNK_MASK_CACHE: Dict[Tuple[Tuple[int, ...], int, torch.dtype, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_chunk_sdpa_masks(widths: Tuple[int, ...], block_size: int, dtype: torch.dtype, device: torch.device):
    key = (widths, block_size, dtype, str(device))
    cached = _CHUNK_MASK_CACHE.get(key)
    if cached is not None and not cached[0].is_inference() and not cached[1].is_inference():
        return cached
    with torch.inference_mode(False):
        with torch.no_grad():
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
    B, N, Hw, Dh = q_win.shape
    b = block_size
    assert N % b == 0, f"N={N} 必须是 block_size={b} 的整数倍"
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


def dilated_window_chunk_sdpa_head(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, width: int, dilation: int
) -> torch.Tensor:
    B, N, Dh = q.shape
    q1, k1, v1 = q.unsqueeze(2), k.unsqueeze(2), v.unsqueeze(2)
    if dilation == 1:
        return window_chunk_sdpa_multi_heads(q1, k1, v1, (width,), block_size=max(64, width)).squeeze(2)
    assert N % dilation == 0
    M_sub = N // dilation
    b = max(64, width)
    assert M_sub % b == 0, f"N//d={M_sub} 必须被 block_size={b} 整除"
    qs = q1.view(B, M_sub, dilation, 1, Dh).permute(0, 2, 1, 3, 4).reshape(B * dilation, M_sub, 1, Dh)
    ks = k1.view(B, M_sub, dilation, 1, Dh).permute(0, 2, 1, 3, 4).reshape(B * dilation, M_sub, 1, Dh)
    vs = v1.view(B, M_sub, dilation, 1, Dh).permute(0, 2, 1, 3, 4).reshape(B * dilation, M_sub, 1, Dh)
    out_s = window_chunk_sdpa_multi_heads(qs, ks, vs, (width,), block_size=b)
    return out_s.view(B, dilation, M_sub, 1, Dh).permute(0, 2, 1, 3, 4).reshape(B, N, Dh)


def strided_sdpa_head(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: int) -> torch.Tensor:
    B, N, Dh = q.shape
    M = N // s
    qs = q.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    ks = k.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    vs = v.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    out = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
    return out.view(B, s, M, Dh).permute(0, 2, 1, 3).reshape(B, N, Dh)


# =========================================================
# 2. P1 架构配置表与精确理论 FLOPs 账本
# =========================================================
B5_H8_WIN = (8, 16, 32, 64)
B5_H8_STR = (4, 8, 16, 64)

POOL16_DUP_WIN = (8, 16, 32, 64, 8, 16, 32, 64)
POOL16_DUP_STR = (4, 8, 16, 64, 4, 8, 16, 64)

POOL16_DIV_WIN = (4, 8, 12, 16, 24, 32, 48, 64)
POOL16_DIV_STR = (4, 8, 16, 64)
POOL16_DIV_DIL = ((64, 2), (64, 4), (128, 2), (128, 4))

P1_SPECS: Dict[str, Dict] = {
    "B1_dense_H8": {
        "n_heads": 8, "head_dim": 32, "topology": "dense",
        "use_routing": False, "top_k": 8, "route_scale": 1.0, "static_out_scale": 1.0,
    },
    "B5_static_H8": {
        "n_heads": 8, "head_dim": 32, "topology": "b5_h8",
        "use_routing": False, "top_k": 8, "route_scale": 1.0, "static_out_scale": 1.0,
    },
    "Pool16_K8_dup": {
        "n_heads": 16, "head_dim": 32, "topology": "pool16_dup",
        "use_routing": True, "top_k": 8, "route_scale": 8.0, "static_out_scale": 1.0,
    },
    "Pool16_K8_div": {
        "n_heads": 16, "head_dim": 32, "topology": "pool16_div",
        "use_routing": True, "top_k": 8, "route_scale": 8.0, "static_out_scale": 1.0,
    },
    "Pool16_static_all_dup": {
        "n_heads": 16, "head_dim": 32, "topology": "pool16_dup",
        "use_routing": False, "top_k": 16, "route_scale": 1.0, "static_out_scale": 0.5,
    },
    "Pool16_static_all_div": {
        "n_heads": 16, "head_dim": 32, "topology": "pool16_div",
        "use_routing": False, "top_k": 16, "route_scale": 1.0, "static_out_scale": 0.5,
    },
    "Pool16_K8_dup_unscaled": {
        "n_heads": 16, "head_dim": 32, "topology": "pool16_dup",
        "use_routing": True, "top_k": 8, "route_scale": 1.0, "static_out_scale": 1.0,
    },
    "IsoParam_H16_K8_dh16": {
        "n_heads": 16, "head_dim": 16, "topology": "pool16_dup",
        "use_routing": True, "top_k": 8, "route_scale": 16.0, "static_out_scale": 1.0,
    },
}


def _causal_win_pairs(N: int, w: int) -> float:
    we = min(N, w)
    return float(we * (we + 1) // 2 + (N - we) * we)


def _causal_str_pairs(N: int, s: int) -> float:
    m = N // s
    return float(s * (m * (m + 1) // 2))


def _causal_dil_pairs(N: int, w: int, d: int) -> float:
    return d * _causal_win_pairs(N // d, w)


def compute_p1_flops(variant: str, seq_len: int, n_layers: int = 4, d_model: int = 256, d_ff: int = 512, vocab_size: int = 256) -> Dict:
    cfg = P1_SPECS[variant]
    H, Dh, K = cfg["n_heads"], cfg["head_dim"], cfg["top_k"]
    inner_d = H * Dh
    act_ratio = K / float(H)
    N = seq_len

    topo = cfg["topology"]
    if topo == "dense":
        pairs_per_layer = H * (N * (N + 1) / 2.0)
    elif topo == "b5_h8":
        pairs_per_layer = sum(_causal_win_pairs(N, w) for w in B5_H8_WIN) + sum(_causal_str_pairs(N, s) for s in B5_H8_STR)
    elif topo == "pool16_dup":
        pairs_per_layer = sum(_causal_win_pairs(N, w) for w in POOL16_DUP_WIN) + sum(_causal_str_pairs(N, s) for s in POOL16_DUP_STR)
    elif topo == "pool16_div":
        pairs_per_layer = (
            sum(_causal_win_pairs(N, w) for w in POOL16_DIV_WIN)
            + sum(_causal_str_pairs(N, s) for s in POOL16_DIV_STR)
            + sum(_causal_dil_pairs(N, w, d) for (w, d) in POOL16_DIV_DIL)
        )
    else:
        raise ValueError(topo)

    all_attn_flops = n_layers * 4.0 * Dh * pairs_per_layer
    ideal_attn_flops = all_attn_flops * act_ratio
    qkv_o_all = n_layers * 2.0 * N * (4.0 * d_model * inner_d)
    qkv_o_ideal = qkv_o_all * act_ratio
    ffn_lm = n_layers * 2.0 * N * (2.0 * d_model * d_ff) + 2.0 * N * d_model * vocab_size
    router_flops = n_layers * 2.0 * N * (d_model * 64 + 64 * H) if cfg["use_routing"] else 0.0

    all_total = all_attn_flops + qkv_o_all + ffn_lm + router_flops
    ideal_total = ideal_attn_flops + qkv_o_ideal + ffn_lm + router_flops

    return {
        "variant": variant,
        "H_Dh_K": f"H{H}-Dh{Dh}-K{K}",
        "active_dim": K * Dh,
        "compute_mode": "soft_mask_all_heads" if cfg["use_routing"] else "static_all_heads",
        "all_attn_gf": round(all_attn_flops / 1e9, 4),
        "ideal_act_attn_gf": round(ideal_attn_flops / 1e9, 4),
        "all_total_gf": round(all_total / 1e9, 4),
        "ideal_act_total_gf": round(ideal_total / 1e9, 4),
    }


def print_flops_ledger(variants: List[str], seq_len: int):
    print(f"\n================ P1 理论前向 FLOPs 账本 (seq_len={seq_len}, 单序列) ================")
    print("注：AllTot 为当前软掩码全算口径；IdlAttn / IdlTot 为理想真跳过活跃 K 头理论下界（Pool16_K8_dup 与 B5_static_H8 严格等活跃算力）。")
    print(f"{'Variant':<24} {'Spec':<13} {'ActDim':>6} {'AllAttn':>8} {'IdlAttn':>8} {'AllTot':>8} {'IdlTot':>8}")
    print("-" * 82)
    rows = []
    for v in variants:
        r = compute_p1_flops(v, seq_len)
        rows.append(r)
        print(
            f"{r['variant']:<24} {r['H_Dh_K']:<13} {r['active_dim']:>6d} "
            f"{r['all_attn_gf']:>8.4f} {r['ideal_act_attn_gf']:>8.4f} "
            f"{r['all_total_gf']:>8.4f} {r['ideal_act_total_gf']:>8.4f}"
        )
    print("-" * 82)
    return rows


# =========================================================
# 3. 16 头扩池异构注意力模型
# =========================================================
class PoolSparseAttention(nn.Module):
    def __init__(self, variant: str, d_model: int = 256, router_type: str = "mlp64"):
        super().__init__()
        assert variant in P1_SPECS, f"Unknown P1 variant: {variant}"
        cfg = P1_SPECS[variant]
        self.variant = variant
        self.d_model = d_model
        self.n_heads = cfg["n_heads"]
        self.head_dim = cfg["head_dim"]
        self.inner_dim = self.n_heads * self.head_dim
        self.topology = cfg["topology"]
        self.use_routing = cfg["use_routing"]
        self.top_k = cfg["top_k"]
        self.route_scale = cfg["route_scale"]
        self.static_out_scale = cfg["static_out_scale"]

        self.qkv = nn.Linear(d_model, 3 * self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        if self.use_routing:
            if router_type == "mlp64":
                self.router = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, self.n_heads))
            elif router_type == "linear":
                self.router = nn.Linear(d_model, self.n_heads)
            else:
                raise ValueError(router_type)

    def forward(self, x: torch.Tensor, rope: Optional[RotaryEmbedding], return_diag: bool = False):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        if rope is not None:
            q = rope.apply_rotary(q)
            k = rope.apply_rotary(k)

        if self.topology == "dense":
            h_cat = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            ).transpose(1, 2)
        elif self.topology == "b5_h8":
            h_win = window_chunk_sdpa_multi_heads(q[:, :, 0:4], k[:, :, 0:4], v[:, :, 0:4], B5_H8_WIN, 64)
            h_str = [strided_sdpa_head(q[:, :, 4 + i], k[:, :, 4 + i], v[:, :, 4 + i], s) for i, s in enumerate(B5_H8_STR)]
            h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)
        elif self.topology == "pool16_dup":
            h_win = window_chunk_sdpa_multi_heads(q[:, :, 0:8], k[:, :, 0:8], v[:, :, 0:8], POOL16_DUP_WIN, 64)
            h_str = [strided_sdpa_head(q[:, :, 8 + i], k[:, :, 8 + i], v[:, :, 8 + i], s) for i, s in enumerate(POOL16_DUP_STR)]
            h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)
        elif self.topology == "pool16_div":
            h_win = window_chunk_sdpa_multi_heads(q[:, :, 0:8], k[:, :, 0:8], v[:, :, 0:8], POOL16_DIV_WIN, 64)
            h_str = [strided_sdpa_head(q[:, :, 8 + i], k[:, :, 8 + i], v[:, :, 8 + i], s) for i, s in enumerate(POOL16_DIV_STR)]
            h_dil = [
                dilated_window_chunk_sdpa_head(q[:, :, 12 + i], k[:, :, 12 + i], v[:, :, 12 + i], w, d)
                for i, (w, d) in enumerate(POOL16_DIV_DIL)
            ]
            h_cat = torch.cat([h_win, torch.stack(h_str + h_dil, dim=2)], dim=2)
        else:
            raise ValueError(self.topology)

        aux_loss = x.new_tensor(0.0)
        diag = None
        if not self.use_routing:
            if self.static_out_scale != 1.0:
                h_cat = h_cat * self.static_out_scale
            out = self.out_proj(h_cat.reshape(B, N, self.inner_dim))
        else:
            logits = self.router(x)
            probs = F.softmax(logits.float(), dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)
            with torch.no_grad():
                sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)
                if return_diag:
                    ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1) / math.log(self.n_heads)
                    diag = {"sel_freq": sel_bin.mean(dim=(0, 1)).detach(), "norm_ent": float(ent.mean().item())}
            f_i = sel_bin.mean(dim=(0, 1))
            p_i = probs.mean(dim=(0, 1))
            aux_loss = (self.n_heads * torch.sum(f_i * p_i)).to(x.dtype)
            head_scales = (route_w.to(x.dtype) * self.route_scale).unsqueeze(-1)
            out = self.out_proj((h_cat * head_scales).reshape(B, N, self.inner_dim))

        return out, aux_loss, diag


class PoolSparseBlock(nn.Module):
    def __init__(self, variant: str, d_model: int, d_ff: int, router_type: str):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = PoolSparseAttention(variant, d_model=d_model, router_type=router_type)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, rope: Optional[RotaryEmbedding], return_diag: bool = False):
        a, aux, diag = self.attn(self.ln1(x), rope, return_diag=return_diag)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, aux, diag


class PoolByteLM(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int = 4096,
        pos_type: str = "rope",
        vocab_size: int = 256,
        n_layers: int = 4,
        d_model: int = 256,
        d_ff: int = 512,
        router_type: str = "mlp64",
        rope_base: float = 100000.0,
    ):
        super().__init__()
        cfg = P1_SPECS[variant]
        self.variant = variant
        self.seq_len = seq_len
        self.pos_type = pos_type
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        if pos_type == "rope":
            self.pos_emb = None
            self.rope = RotaryEmbedding(cfg["head_dim"], max_seq_len=max(seq_len, 32768), base=rope_base)
        elif pos_type == "learned":
            self.pos_emb = nn.Embedding(seq_len, d_model)
            self.rope = None
        else:
            raise ValueError(pos_type)

        self.blocks = nn.ModuleList([PoolSparseBlock(variant, d_model, d_ff, router_type) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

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

    def forward(self, idx: torch.Tensor, return_diag: bool = False):
        B, N = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(N, device=idx.device).unsqueeze(0))
        total_aux = x.new_tensor(0.0)
        diags = []
        for blk in self.blocks:
            x, aux, d = blk(x, self.rope, return_diag=return_diag)
            total_aux = total_aux + aux
            if return_diag and d is not None:
                diags.append(d)
        logits = self.lm_head(self.ln_f(x))
        return logits, total_aux / len(self.blocks), diags


# =========================================================
# 4. 全量自检
# =========================================================
def run_verify_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/4] Pool16 空洞窗口数值等价性自检 (device={device}) ===")
    for N, w, d in [(512, 64, 2), (512, 64, 4), (512, 128, 2), (512, 128, 4)]:
        torch.manual_seed(0)
        q = torch.randn(2, N, 32, device=device)
        k = torch.randn(2, N, 32, device=device)
        v = torch.randn(2, N, 32, device=device)
        out_fast = dilated_window_chunk_sdpa_head(q, k, v, w, d)
        i_idx = torch.arange(N, device=device).unsqueeze(1)
        j_idx = torch.arange(N, device=device).unsqueeze(0)
        diff = i_idx - j_idx
        allow = (diff >= 0) & ((diff % d) == 0) & ((diff // d) < w)
        bias = torch.zeros((1, 1, N, N), device=device).masked_fill(~allow, float("-inf"))
        out_ref = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), attn_mask=bias).squeeze(1)
        err = (out_fast - out_ref).abs().max().item()
        assert err < 1e-5, f"Mismatch (N={N},w={w},d={d}): {err}"
        print(f"  N={N}, w={w:3d}, d={d} | max_abs_err={err:.2e} | PASS")

    print("\n=== [2/4] P0-1 回归校验：inference_mode 缓存后同进程 autograd backward 安全 ===")
    _CHUNK_MASK_CACHE.clear()
    for vchk in ("B5_static_H8", "Pool16_K8_dup", "Pool16_K8_div"):
        m = PoolByteLM(vchk, seq_len=512, pos_type="rope").to(device)
        x = torch.randint(0, 256, (1, 512), device=device)
        y = torch.randint(0, 256, (1, 512), device=device)
        m.eval()
        with torch.inference_mode():
            _ = m(x)
        for kc, (m0, mr) in _CHUNK_MASK_CACHE.items():
            assert not m0.is_inference() and not mr.is_inference()
        m.train()
        logits, aux, _ = m(x)
        (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux).backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.parameters())
        print(f"  {vchk:<22} | cache_non_inference=True | autograd=PASS")
        del m, x, y

    print("\n=== [3/4] 全部 8 种 P1 变体严格因果零泄露自检 (seq_len=512, cut=197) ===")
    N_chk, cut = 512, 197
    for vname in P1_SPECS.keys():
        torch.manual_seed(0)
        m = PoolByteLM(vname, seq_len=N_chk, pos_type="rope").to(device).eval()
        x1 = torch.randint(0, 256, (2, N_chk), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 41) % 256
        with torch.no_grad():
            o1, _, _ = m(x1)
            o2, _, _ = m(x2)
        db = (o1[:, :cut] - o2[:, :cut]).abs().max().item()
        da = (o1[:, cut:] - o2[:, cut:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3, f"Causality fail for {vname}: db={db}, da={da}"
        pm = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"  {vname:<24} | params={pm:.3f}M | diff[:{cut}]={db:.2e} | diff[{cut}:]={da:.2e} | PASS")

    print("\n=== [4/4] Iso-Active-FLOPs 精确校验 (Pool16_K8_dup vs B5_static_H8) ===")
    f_b5 = compute_p1_flops("B5_static_H8", 4096)
    f_p16 = compute_p1_flops("Pool16_K8_dup", 4096)
    assert abs(f_b5["ideal_act_attn_gf"] - f_p16["ideal_act_attn_gf"]) < 1e-6
    print_flops_ledger(list(P1_SPECS.keys()), 4096)
    print("ALL P1 VERIFICATION CHECKS PASSED!\n")


# =========================================================
# 5. Quick Bench & 评估 / 训练主循环
# =========================================================
def run_quick_bench(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    print(f"=== P1 Quick Bench (device={device}, dtype={amp_dtype}, seq_len={args.seq_len}, pos={args.pos_type}) ===")
    print(f"{'Variant':<24} {'Params(M)':>9} {'ms/step':>10} {'vs first':>9} {'tok/s':>11} {'Peak(MB)':>10}")
    print("-" * 80)
    ref_ms = None
    for vname in args.groups:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        m = PoolByteLM(vname, seq_len=args.seq_len, pos_type=args.pos_type, router_type=args.router_type).to(device)
        pm = sum(p.numel() for p in m.parameters()) / 1e6
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr)
        scaler = make_grad_scaler(use_scaler)
        x = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                with get_autocast_ctx(use_amp, amp_dtype):
                    logits, aux, _ = m(x)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + args.aux_weight * aux) / args.grad_accum
                scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(args.bench_iters):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                with get_autocast_ctx(use_amp, amp_dtype):
                    logits, aux, _ = m(x)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + args.aux_weight * aux) / args.grad_accum
                scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.bench_iters * 1000.0
        tok_s = (args.batch_size * args.grad_accum * args.seq_len) / (ms / 1000.0)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        if ref_ms is None:
            ref_ms = ms
        print(f"{vname:<24} {pm:>9.3f} {ms:>10.1f} {ms/ref_ms*100:>8.1f}% {tok_s:>11,.0f} {peak_mb:>10.1f}", flush=True)
        del m, opt, x, y
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_bpc_and_routing(
    model: PoolByteLM, arr: np.ndarray, seq_len: int, batch_size: int, eval_chunks: int,
    device: torch.device, use_amp: bool, amp_dtype: torch.dtype, collect_routing: bool = False,
) -> Tuple[float, Optional[Dict]]:
    model.eval()
    max_chunks = (len(arr) - 1) // seq_len
    n_chunks = min(eval_chunks, max_chunks)
    total_loss, total_toks = 0.0, 0
    is_routed = P1_SPECS[model.variant]["use_routing"]
    do_diag = collect_routing and is_routed
    freq_accum = None
    ent_accum = []
    n_batches = 0

    for s in range(0, n_chunks, batch_size):
        cur_b = min(batch_size, n_chunks - s)
        starts = np.arange(s, s + cur_b) * seq_len
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = arr[idx].astype(np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
        with get_autocast_ctx(use_amp, amp_dtype):
            logits, _, diags = model(x, return_diag=do_diag)
            loss_sum = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
        total_loss += float(loss_sum.item())
        total_toks += y.numel()
        if do_diag and diags:
            cur_f = np.stack([d["sel_freq"].cpu().numpy() for d in diags], axis=0)
            freq_accum = cur_f if freq_accum is None else (freq_accum + cur_f)
            ent_accum.append([d["norm_ent"] for d in diags])
            n_batches += 1

    model.train()
    bpc = round((total_loss / max(1, total_toks)) / math.log(2.0), 4)
    r_diag = None
    if do_diag and freq_accum is not None and n_batches > 0:
        avg_f = freq_accum / n_batches
        p_norm = avg_f / np.maximum(avg_f.sum(axis=-1, keepdims=True), 1e-9)
        eff_experts = np.exp(-(p_norm * np.log(np.maximum(p_norm, 1e-9))).sum(axis=-1))
        r_diag = {
            "mean_norm_entropy": round(float(np.mean(ent_accum)), 4),
            "layer_norm_entropy": [round(float(x), 4) for x in np.mean(ent_accum, axis=0)],
            "mean_eff_experts": round(float(np.mean(eff_experts)), 2),
            "min_head_freq": round(float(avg_f.min()), 4),
            "max_head_freq": round(float(avg_f.max()), 4),
            "layer_head_freq": np.round(avg_f, 4).tolist(),
        }
    return bpc, r_diag


def train_one_run(variant: str, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)

    model = PoolByteLM(variant=variant, seq_len=args.seq_len, pos_type=args.pos_type, router_type=args.router_type).to(device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    fl = compute_p1_flops(variant, args.seq_len)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = min(200, max(10, args.steps // 15))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )
    scaler = make_grad_scaler(use_scaler)

    val_curve = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    eval_sec = 0.0
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = sample_lm_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            with get_autocast_ctx(use_amp, amp_dtype):
                logits, aux, _ = model(x)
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
            te0 = time.perf_counter()
            vbpc, _ = evaluate_bpc_and_routing(model, val_arr, args.seq_len, args.batch_size, args.eval_chunks, device, use_amp, amp_dtype, False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_sec += time.perf_counter() - te0
            wall_el = time.perf_counter() - t0
            pure_el = max(wall_el - eval_sec, 1e-6)
            print(
                f"[P1 {variant:<22} | s={seed}] step {step:4d}/{args.steps} | val_bpc={vbpc:.4f} "
                f"| pure={pure_el/step*1000.0:.1f} ms/st ({(step*toks_per_step)/pure_el:,.0f} tok/s) | wall={wall_el:.1f}s",
                flush=True,
            )
            val_curve.append({"step": step, "val_bpc": vbpc})

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    pure_train_sec = max(wall_sec - eval_sec, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    full_chunks = (len(val_arr) - 1) // args.seq_len
    final_val, r_diag = evaluate_bpc_and_routing(model, val_arr, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype, True)
    final_test, _ = evaluate_bpc_and_routing(model, test_arr, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype, False)

    ckpt_path = ""
    if not args.no_save_ckpt:
        cdir = os.path.join(args.out_dir, "checkpoints")
        os.makedirs(cdir, exist_ok=True)
        ckpt_path = os.path.join(cdir, f"ckpt_p1_{variant}_s{seed}_N{args.seq_len}_{args.pos_type}.pt")
        torch.save({"variant": variant, "seed": seed, "args": vars(args), "state_dict": model.state_dict(), "val_bpc": final_val, "test_bpc": final_test}, ckpt_path)

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cfg = P1_SPECS[variant]
    return {
        "variant": variant,
        "dataset": args.dataset,
        "seq_len": int(args.seq_len),
        "pos_type": args.pos_type,
        "seed": int(seed),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "router_type": args.router_type if cfg["use_routing"] else "none",
        "aux_weight": float(args.aux_weight) if cfg["use_routing"] else 0.0,
        "H_Dh_K": fl["H_Dh_K"],
        "active_dim": fl["active_dim"],
        "params_M": params_m,
        "all_total_gf": fl["all_total_gf"],
        "ideal_act_total_gf": fl["ideal_act_total_gf"],
        "val_bpc": final_val,
        "test_bpc": final_test,
        "ms_per_step": round(pure_train_sec / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * toks_per_step) / pure_train_sec, 1),
        "pure_train_sec": round(pure_train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "peak_mem_MB": round(peak_mb, 1),
        "mean_norm_entropy": r_diag["mean_norm_entropy"] if r_diag else 0.0,
        "mean_eff_experts": r_diag["mean_eff_experts"] if r_diag else cfg["n_heads"],
        "min_head_freq": r_diag["min_head_freq"] if r_diag else 1.0,
        "max_head_freq": r_diag["max_head_freq"] if r_diag else 1.0,
        "ckpt_path": ckpt_path,
        "routing_diag": r_diag,
        "val_curve": val_curve,
    }


def make_key(r: Dict) -> Tuple:
    return (
        str(r["variant"]), str(r["dataset"]), int(r["seq_len"]), str(r["pos_type"]),
        int(r["seed"]), int(r["steps"]), int(r["batch_size"]), int(r["grad_accum"]),
        round(float(r["lr"]), 8), str(r["router_type"]), round(float(r["aux_weight"]), 8),
    )


def make_cur_key(var: str, seed: int, args) -> Tuple:
    routed = P1_SPECS[var]["use_routing"]
    return (
        str(var), str(args.dataset), int(args.seq_len), str(args.pos_type),
        int(seed), int(args.steps), int(args.batch_size), int(args.grad_accum),
        round(float(args.lr), 8), str(args.router_type) if routed else "none",
        round(float(args.aux_weight), 8) if routed else 0.0,
    )


def print_p1_summary(all_res: List[Dict], args):
    print("\n================ P1 16 头等活跃算力扩池实验汇总（纯训练耗时不含 eval） ================")
    print(f"{'Variant':<24} {'n':>2} {'Params':>7} {'IdlGF':>6} {'Val BPC (mean±sd)':>18} {'Test BPC (mean±sd)':>18} {'ms/st':>7} {'EffExp':>6}")
    print("-" * 96)
    by_var = {}
    for var in args.groups:
        wkeys = {make_cur_key(var, s, args) for s in args.seeds}
        sub = sorted([r for r in all_res if make_key(r) in wkeys], key=lambda x: x["seed"])
        if not sub:
            continue
        by_var[var] = sub
        va = np.array([r["val_bpc"] for r in sub])
        ta = np.array([r["test_bpc"] for r in sub])
        vsd = va.std(ddof=1) if len(sub) > 1 else 0.0
        tsd = ta.std(ddof=1) if len(sub) > 1 else 0.0
        print(
            f"{var:<24} {len(sub):>2} {sub[0]['params_M']:>7.3f} {sub[0]['ideal_act_total_gf']:>6.2f} "
            f"{va.mean():7.4f} ± {vsd:6.4f}   {ta.mean():7.4f} ± {tsd:6.4f}   "
            f"{np.mean([r['ms_per_step'] for r in sub]):>7.1f} {np.mean([r['mean_eff_experts'] for r in sub]):>6.1f}"
        )

    if "B5_static_H8" in by_var:
        ref_map = {r["seed"]: r for r in by_var["B5_static_H8"]}
        print("\n--- 按 Seed 配对差值（相对等活跃算力基线 B5_static_H8，负值表示更优） ---")
        for var, sub in by_var.items():
            if var == "B5_static_H8":
                continue
            common = [r["seed"] for r in sub if r["seed"] in ref_map]
            if not common:
                continue
            cur_v = np.array([next(r["val_bpc"] for r in sub if r["seed"] == s) for s in common])
            ref_v = np.array([ref_map[s]["val_bpc"] for s in common])
            st = paired_ttest_summary(cur_v, ref_v)
            wins = int(np.sum(cur_v < ref_v))
            print(
                f"  {var:<24} vs B5_static_H8 (n={st['n']}, wins={wins}/{st['n']}): "
                f"ΔVal = {st['mean']:+.4f} ± {st['sd']:.4f} | 95% CI [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}] "
                f"| t={st['t_stat']:.2f}, p={st['p_val']:.4f}"
            )
    print("=" * 96)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true")
    parser.add_argument("--flops_only", action="store_true")
    parser.add_argument("--quick_bench", action="store_true")
    parser.add_argument("--bench_iters", type=int, default=10)
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--pos_type", type=str, default="rope", choices=["rope", "learned"])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "linear"])
    parser.add_argument("--aux_weight", type=float, default=0.01)
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--eval_chunks", type=int, default=32)
    parser.add_argument("--no_save_ckpt", action="store_true")
    parser.add_argument(
        "--groups", type=str, nargs="+",
        default=["B5_static_H8", "Pool16_K8_dup", "Pool16_K8_div", "Pool16_static_all_dup"],
        help=f"可选: {' '.join(P1_SPECS.keys())}",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    if args.flops_only:
        print_flops_ledger(args.groups, args.seq_len)
        return
    if args.verify_all:
        run_verify_all()
        return
    if args.quick_bench:
        run_verify_all()
        run_quick_bench(args)
        return

    assert args.seq_len % 512 == 0, "--seq_len 需为 512 的整数倍（满足 d=4, w=128 空洞窗口整除）"
    if args.out_dir is None:
        args.out_dir = f"p1_pool16_{args.dataset}_seq{args.seq_len}_{args.pos_type}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_verify_all()
    tr, va, te = prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_p1_pool16.csv")
    json_path = os.path.join(args.out_dir, "results_p1_pool16_details.json")
    all_res, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_res = json.load(f)
        done_keys = {make_key(r) for r in all_res}
        print(f"[resume] 识别到 {len(done_keys)} 组已完成记录。\n", flush=True)

    fields = [
        "variant", "dataset", "seq_len", "pos_type", "seed", "steps", "batch_size", "grad_accum", "lr",
        "router_type", "aux_weight", "H_Dh_K", "active_dim", "params_M", "all_total_gf", "ideal_act_total_gf",
        "val_bpc", "test_bpc", "ms_per_step", "tokens_per_sec", "pure_train_sec", "eval_sec", "wall_sec",
        "peak_mem_MB", "mean_norm_entropy", "mean_eff_experts", "min_head_freq", "max_head_freq", "ckpt_path",
    ]
    for var in args.groups:
        for seed in args.seeds:
            ck = make_cur_key(var, seed, args)
            if ck in done_keys:
                continue
            r = train_one_run(var, seed, tr, va, te, args, device)
            all_res.append(r)
            done_keys.add(ck)
            print(
                f"==> DONE {var} (s={seed}): Val={r['val_bpc']:.4f} | Test={r['test_bpc']:.4f} "
                f"| pure={r['ms_per_step']} ms/st | eff_exp={r['mean_eff_experts']}\n",
                flush=True,
            )
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for item in all_res:
                    w.writerow({k: item.get(k, "") for k in fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_res, f, indent=2, ensure_ascii=False)

    print_p1_summary(all_res, args)
    print(f"结果已保存至: {csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
