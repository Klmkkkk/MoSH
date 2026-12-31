#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2 实验脚本：5-Seed 严格配对统计验证（激活头数 K 扫描 + 零开销 H=8 幅度对齐）

研究目标（回应 TMLR 审阅意见 §3.3）：
  - 原 Table 5 仅用 2 seeds（且与 5-seed T4 Ref 混比），缺少按 seed 配对的 95% 置信区间与显著性检验。
  - 本脚本在完全一致的硬件、精度与位置编码协议下，对【相同 5 粒随机种子 0,1,2,3,4】严格配对运行：
      1) B5_no_routing（100% 全激活静态基线，n=5）
      2) B5_no_global（mlp64 路由）× K ∈ {2, 4, 6} × route_scale ∈ {1.0 (无缩放), 8.0 (H=8 幅度对齐)}
  - 自动计算并落盘完整配对统计表（summary_p2_paired_stats.csv）与可直接粘贴进 TMLR 的 LaTeX 表格
    （table5_p2_5seed_latex.tex）：
      * 每个 K 的均值 ± SD（Val & Test BPC）
      * 按 seed 配对缩放收益 Δ_s = Scaled_s - Unscaled_s 的均值、SD、95% t-CI、双侧配对 t 检验 p 值与 Cohen's dz
      * 按 seed 配对的距全激活基线差距 g0_s / g1_s 及每粒种子的差距闭合率 (g0_s - g1_s) / g0_s（含均值 ± SD 与 95% CI）

可选省时特性：
  - 若已跑完 P0（4K L4 BF16 RoPE 的 B5_no_routing seeds 0,1,2），可通过 --import_ref_json 传入 P0 的
    results_a1_lm_details.json，脚本会自动核对全部超参一致后复用 seeds 0,1,2，仅补跑 seeds 3,4！
  - 也支持拆分多次 Colab 会话断点续跑（例如先跑 --seeds 0 1 2，再跑 --seeds 0 1 2 3 4）。

Colab L4 (24GB, BF16) 推荐执行命令：
  # 1) 全量自检（幅度缩放精确 8x 校验 + P0-1 缓存隔离 + 因果零泄露，~5秒）
  python run_p2_amp_scale_5seed.py --verify_all

  # 2) P2 完整 5-seed 配对实验（统一 L4 BF16 + RoPE 对齐 P0/P1；如需对齐旧 4K learned 主表改 --pos_type learned）
  python run_p2_amp_scale_5seed.py --dataset enwik8 --seq_len 4096 --pos_type rope --steps 3000 \
      --batch_size 8 --grad_accum 2 --router_type mlp64 --aux_weight 0.01 \
      --ks 2 4 6 --seeds 0 1 2 3 4 --no_save_ckpt --out_dir p2_amp_scale_5seed_4k_rope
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
}


def one_sample_ci(arr: np.ndarray) -> Dict[str, float]:
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return {"n": n, "mean": m, "sd": 0.0, "ci_lo": m, "ci_hi": m}
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, n - 1)) if scipy_stats is not None else _T975_TABLE.get(n - 1, 1.96)
    return {"n": n, "mean": m, "sd": sd, "ci_lo": m - t_crit * se, "ci_hi": m + t_crit * se}


def paired_ttest(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """计算配对差值 d = a - b 的统计量。"""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    st = one_sample_ci(d)
    n = st["n"]
    if n < 2:
        st.update({"t_stat": float("nan"), "p_val": float("nan"), "cohens_dz": float("nan")})
        return st
    se = st["sd"] / math.sqrt(n)
    t_stat = st["mean"] / se if se > 1e-12 else (0.0 if abs(st["mean"]) < 1e-12 else math.copysign(1e6, st["mean"]))
    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), n - 1)) if scipy_stats is not None else float("nan")
    dz = st["mean"] / st["sd"] if st["sd"] > 1e-12 else float("nan")
    st.update({"t_stat": t_stat, "p_val": p_val, "cohens_dz": dz})
    return st


DATASET_URLS = {
    "enwik8": ["http://mattmahoney.net/dc/enwik8.zip", "https://data.deepai.org/enwik8.zip"],
    "text8": ["http://mattmahoney.net/dc/text8.zip", "https://data.deepai.org/text8.zip"],
}


def prepare_byte_corpus(dataset: str, data_dir: str, custom_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "synthetic_demo":
        base = (
            b"Zero-overhead amplitude alignment scales Top-K renormalized routing weights by total head count H to prevent output contraction. "
            b"Paired multi-seed testing separates normalization contraction at medium activation from head capacity bottlenecks at low activation. "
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
# 1. RoPE 与 B5 稀疏算子（含 P0-1 inference_mode 隔离）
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


def strided_sdpa_head(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: int) -> torch.Tensor:
    B, N, Dh = q.shape
    M = N // s
    qs = q.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    ks = k.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    vs = v.view(B, M, s, Dh).permute(0, 2, 1, 3).reshape(B * s, 1, M, Dh)
    out = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
    return out.view(B, s, M, Dh).permute(0, 2, 1, 3).reshape(B, N, Dh)


# =========================================================
# 2. B5 模型（与 run_a1_lm_16k 严格同构：B5_no_routing 与 B5_no_global）
# =========================================================
class B5Attention(nn.Module):
    def __init__(self, use_routing: bool, d_model: int = 256, n_heads: int = 8,
                 router_type: str = "mlp64", top_k: int = 4, route_scale: float = 8.0):
        super().__init__()
        self.use_routing = use_routing
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.top_k = min(top_k, n_heads)
        self.route_scale = route_scale

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if self.use_routing:
            if router_type == "mlp64":
                self.router = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, n_heads))
            elif router_type == "linear":
                self.router = nn.Linear(d_model, n_heads)
            else:
                raise ValueError(router_type)

    def forward(self, x: torch.Tensor, rope: Optional[RotaryEmbedding], return_diag: bool = False):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        if rope is not None:
            q = rope.apply_rotary(q)
            k = rope.apply_rotary(k)

        h_win = window_chunk_sdpa_multi_heads(q[:, :, 0:4], k[:, :, 0:4], v[:, :, 0:4], (8, 16, 32, 64), 64)
        h_str = [
            strided_sdpa_head(q[:, :, 4], k[:, :, 4], v[:, :, 4], 4),
            strided_sdpa_head(q[:, :, 5], k[:, :, 5], v[:, :, 5], 8),
            strided_sdpa_head(q[:, :, 6], k[:, :, 6], v[:, :, 6], 16),
            strided_sdpa_head(q[:, :, 7], k[:, :, 7], v[:, :, 7], 64),
        ]
        h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)

        aux_loss = x.new_tensor(0.0)
        diag = None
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
                if return_diag:
                    ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1) / math.log(self.n_heads)
                    diag = {"sel_freq": sel_bin.mean(dim=(0, 1)).detach(), "norm_ent": float(ent.mean().item())}
            f_i = sel_bin.mean(dim=(0, 1))
            p_i = probs.mean(dim=(0, 1))
            aux_loss = (self.n_heads * torch.sum(f_i * p_i)).to(x.dtype)
            head_scales = (route_w.to(x.dtype) * self.route_scale).unsqueeze(-1)
            out = self.out_proj((h_cat * head_scales).reshape(B, N, D))
        return out, aux_loss, diag


class B5Block(nn.Module):
    def __init__(self, use_routing: bool, d_model: int, n_heads: int, d_ff: int, router_type: str, top_k: int, route_scale: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = B5Attention(use_routing, d_model, n_heads, router_type, top_k, route_scale)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, rope: Optional[RotaryEmbedding], return_diag: bool = False):
        a, aux, diag = self.attn(self.ln1(x), rope, return_diag=return_diag)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, aux, diag


class B5ByteLM(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int = 4096,
        pos_type: str = "rope",
        vocab_size: int = 256,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        router_type: str = "mlp64",
        top_k: int = 4,
        route_scale: float = 8.0,
        rope_base: float = 100000.0,
    ):
        super().__init__()
        assert variant in ("B5_no_routing", "B5_no_global")
        self.variant = variant
        self.use_routing = (variant == "B5_no_global")
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        if pos_type == "rope":
            self.pos_emb = None
            self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max(seq_len, 32768), base=rope_base)
        elif pos_type == "learned":
            self.pos_emb = nn.Embedding(seq_len, d_model)
            self.rope = None
        else:
            raise ValueError(pos_type)

        self.blocks = nn.ModuleList([
            B5Block(self.use_routing, d_model, n_heads, d_ff, router_type, top_k, route_scale)
            for _ in range(n_layers)
        ])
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
# 3. 自检（精确 8.0x 幅度缩放 + P0-1 缓存安全 + 严格因果）
# =========================================================
def run_verify_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/3] 注意力层 H=8 幅度缩放精确线性比例自检 (device={device}) ===")
    torch.manual_seed(0)
    a1 = B5Attention(True, top_k=4, route_scale=1.0).to(device).eval()
    a8 = B5Attention(True, top_k=4, route_scale=8.0).to(device).eval()
    a8.load_state_dict(a1.state_dict())
    rope = RotaryEmbedding(32, 1024).to(device)
    x = torch.randn(2, 256, 256, device=device)
    with torch.no_grad():
        o1, aux1, _ = a1(x, rope)
        o8, aux8, _ = a8(x, rope)
    err = (o8 - 8.0 * o1).abs().max().item()
    assert err < 1e-5 and abs((aux8 - aux1).item()) < 1e-6
    print(f"  max|out(scale=8) - 8*out(scale=1)| = {err:.2e} | aux_diff = {abs((aux8-aux1).item()):.2e} | PASS")

    print("\n=== [2/3] P0-1 回归校验：inference_mode 缓存后同进程 autograd backward 安全 ===")
    _CHUNK_MASK_CACHE.clear()
    m = B5ByteLM("B5_no_global", seq_len=512, pos_type="rope", top_k=4, route_scale=8.0).to(device)
    xi = torch.randint(0, 256, (1, 512), device=device)
    yi = torch.randint(0, 256, (1, 512), device=device)
    m.eval()
    with torch.inference_mode():
        _ = m(xi)
    for kc, (m0, mr) in _CHUNK_MASK_CACHE.items():
        assert not m0.is_inference() and not mr.is_inference()
    m.train()
    lg, ax, _ = m(xi)
    (F.cross_entropy(lg.reshape(-1, 256), yi.reshape(-1)) + 0.01 * ax).backward()
    print("  B5_no_global inference_mode -> autograd backward | PASS")
    del m, xi, yi

    print("\n=== [3/3] 严格因果零泄露自检 (seq_len=512, cut=197) ===")
    for var, k, sc in [("B5_no_routing", 8, 1.0), ("B5_no_global", 2, 1.0), ("B5_no_global", 4, 8.0), ("B5_no_global", 6, 8.0)]:
        torch.manual_seed(0)
        m = B5ByteLM(var, seq_len=512, pos_type="rope", top_k=k, route_scale=sc).to(device).eval()
        x1 = torch.randint(0, 256, (2, 512), device=device)
        x2 = x1.clone()
        x2[:, 197:] = (x2[:, 197:] + 53) % 256
        with torch.no_grad():
            o1, _, _ = m(x1)
            o2, _, _ = m(x2)
        db = (o1[:, :197] - o2[:, :197]).abs().max().item()
        da = (o1[:, 197:] - o2[:, 197:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3
        print(f"  {var:<15} K={k} scale={sc:.1f} | diff[:197]={db:.2e} | diff[197:]={da:.2e} | PASS")
    print("\nALL P2 VERIFICATION CHECKS PASSED!\n")


# =========================================================
# 4. 评估与单次训练
# =========================================================
@torch.no_grad()
def evaluate_bpc(model: B5ByteLM, arr: np.ndarray, seq_len: int, batch_size: int, eval_chunks: int,
                 device: torch.device, use_amp: bool, amp_dtype: torch.dtype, collect_diag: bool = False):
    model.eval()
    max_chunks = (len(arr) - 1) // seq_len
    n_chunks = min(eval_chunks, max_chunks)
    total_loss, total_toks = 0.0, 0
    do_d = collect_diag and model.use_routing
    ent_list, freq_sum, n_b = [], None, 0

    for s in range(0, n_chunks, batch_size):
        cur_b = min(batch_size, n_chunks - s)
        starts = np.arange(s, s + cur_b) * seq_len
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = arr[idx].astype(np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
        with get_autocast_ctx(use_amp, amp_dtype):
            logits, _, diags = model(x, return_diag=do_d)
            loss_sum = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
        total_loss += float(loss_sum.item())
        total_toks += y.numel()
        if do_d and diags:
            cf = np.stack([d["sel_freq"].cpu().numpy() for d in diags], axis=0)
            freq_sum = cf if freq_sum is None else (freq_sum + cf)
            ent_list.append([d["norm_ent"] for d in diags])
            n_b += 1

    model.train()
    bpc = round((total_loss / max(1, total_toks)) / math.log(2.0), 4)
    r_diag = None
    if do_d and freq_sum is not None and n_b > 0:
        avg_f = freq_sum / n_b
        r_diag = {
            "mean_norm_entropy": round(float(np.mean(ent_list)), 4),
            "min_head_freq": round(float(avg_f.min()), 4),
            "max_head_freq": round(float(avg_f.max()), 4),
        }
    return bpc, r_diag


def train_one_run(variant: str, top_k: int, route_scale: float, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    is_routed = (variant == "B5_no_global")

    model = B5ByteLM(
        variant=variant, seq_len=args.seq_len, pos_type=args.pos_type,
        router_type=args.router_type, top_k=top_k, route_scale=route_scale,
    ).to(device)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = min(200, max(10, args.steps // 15))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
    )
    scaler = make_grad_scaler(use_scaler)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    eval_sec = 0.0
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    tag = "B5_no_routing" if not is_routed else f"K{top_k}_sc{int(route_scale)}"

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = sample_lm_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            with get_autocast_ctx(use_amp, amp_dtype):
                logits, aux, _ = model(x)
                ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
                loss = (ce + (args.aux_weight if is_routed else 0.0) * aux) / args.grad_accum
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
            vbpc, _ = evaluate_bpc(model, val_arr, args.seq_len, args.batch_size, args.eval_chunks, device, use_amp, amp_dtype, False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_sec += time.perf_counter() - te0
            wall_el = time.perf_counter() - t0
            pure_el = max(wall_el - eval_sec, 1e-6)
            print(
                f"[P2 {tag:<14} | s={seed}] step {step:4d}/{args.steps} | val_bpc={vbpc:.4f} "
                f"| pure={pure_el/step*1000.0:.1f} ms/st ({(step*toks_per_step)/pure_el:,.0f} tok/s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    pure_train_sec = max(wall_sec - eval_sec, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    full_chunks = (len(val_arr) - 1) // args.seq_len
    final_val, r_diag = evaluate_bpc(model, val_arr, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype, True)
    final_test, _ = evaluate_bpc(model, test_arr, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype, False)

    ckpt_path = ""
    if not args.no_save_ckpt:
        cdir = os.path.join(args.out_dir, "checkpoints")
        os.makedirs(cdir, exist_ok=True)
        ckpt_path = os.path.join(cdir, f"ckpt_p2_{tag}_s{seed}_N{args.seq_len}_{args.pos_type}.pt")
        torch.save({"variant": variant, "top_k": top_k, "route_scale": route_scale, "seed": seed, "state_dict": model.state_dict()}, ckpt_path)

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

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
        "router_type": args.router_type if is_routed else "none",
        "top_k": int(top_k) if is_routed else 8,
        "route_scale": float(route_scale) if is_routed else 1.0,
        "aux_weight": float(args.aux_weight) if is_routed else 0.0,
        "params_M": params_m,
        "val_bpc": final_val,
        "test_bpc": final_test,
        "ms_per_step": round(pure_train_sec / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * toks_per_step) / pure_train_sec, 1),
        "pure_train_sec": round(pure_train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "peak_mem_MB": round(peak_mb, 1),
        "mean_norm_entropy": r_diag["mean_norm_entropy"] if r_diag else 0.0,
        "min_head_freq": r_diag["min_head_freq"] if r_diag else 1.0,
        "max_head_freq": r_diag["max_head_freq"] if r_diag else 1.0,
        "ckpt_path": ckpt_path,
    }


def make_key(r: Dict) -> Tuple:
    return (
        str(r["variant"]), str(r["dataset"]), int(r["seq_len"]), str(r["pos_type"]),
        int(r["seed"]), int(r["steps"]), int(r["batch_size"]), int(r["grad_accum"]),
        round(float(r["lr"]), 8), str(r["router_type"]), int(r["top_k"]),
        round(float(r["route_scale"]), 4), round(float(r["aux_weight"]), 8),
    )


def make_cur_key(var: str, k: int, sc: float, seed: int, args) -> Tuple:
    is_r = (var == "B5_no_global")
    return (
        str(var), str(args.dataset), int(args.seq_len), str(args.pos_type),
        int(seed), int(args.steps), int(args.batch_size), int(args.grad_accum),
        round(float(args.lr), 8), str(args.router_type) if is_r else "none",
        int(k) if is_r else 8, round(float(sc), 4) if is_r else 1.0,
        round(float(args.aux_weight), 8) if is_r else 0.0,
    )


# =========================================================
# 5. 配对统计汇总 + TMLR LaTeX 自动导出
# =========================================================
def build_paired_summary(all_res: List[Dict], args):
    idx_map = {make_key(r): r for r in all_res}
    ref_by_seed = {}
    for s in args.seeds:
        rk = make_cur_key("B5_no_routing", 8, 1.0, s, args)
        if rk in idx_map:
            ref_by_seed[s] = idx_map[rk]

    ref_val_arr = np.array([ref_by_seed[s]["val_bpc"] for s in sorted(ref_by_seed)]) if ref_by_seed else np.array([])
    ref_tst_arr = np.array([ref_by_seed[s]["test_bpc"] for s in sorted(ref_by_seed)]) if ref_by_seed else np.array([])
    ref_v_ci = one_sample_ci(ref_val_arr) if len(ref_val_arr) > 0 else None
    ref_t_ci = one_sample_ci(ref_tst_arr) if len(ref_tst_arr) > 0 else None

    print(f"\n================ P2 严格配对多粒种子幅度对齐统计汇总 (pos={args.pos_type}, N={args.seq_len}, seeds={args.seeds}) ================")
    if ref_v_ci is not None:
        print(
            f"All-Active Ref B5_no_routing (n={ref_v_ci['n']}): "
            f"Val={ref_v_ci['mean']:.4f} ± {ref_v_ci['sd']:.4f} (95% CI [{ref_v_ci['ci_lo']:.4f}, {ref_v_ci['ci_hi']:.4f}]) | "
            f"Test={ref_t_ci['mean']:.4f} ± {ref_t_ci['sd']:.4f}"
        )

    summary_rows = []
    latex_lines = [
        r"\begin{table}[t]",
        r"  \centering",
        f"  \\caption{{Paired {len(args.seeds)}-seed active-head $K$ scan and zero-overhead $H=8$ amplitude alignment on \\texttt{{{args.dataset}}} ($n={args.seq_len}$, \\texttt{{{args.pos_type}}}, \\texttt{{{args.router_type}}}). Paired scaling gains ($\\Delta\\mathrm{{Val}}$) and gap closures are computed per seed against same-seed all-active \\texttt{{B5\\_no\\_routing}}.}}",
        r"  \label{tab:topk_scale_5seed}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{@{}lcccccc@{}}",
        r"    \toprule",
        r"    Setting & Unscaled Val & $H=8$ Scaled Val & Paired $\Delta$Val [95\% CI] & $p$-val & Paired Gap Closure & Pure ms/st \\",
        r"    \midrule",
    ]

    for k in args.ks:
        common_s = [
            s for s in args.seeds
            if make_cur_key("B5_no_global", k, 1.0, s, args) in idx_map
            and make_cur_key("B5_no_global", k, 8.0, s, args) in idx_map
        ]
        if not common_s:
            continue
        u_val = np.array([idx_map[make_cur_key("B5_no_global", k, 1.0, s, args)]["val_bpc"] for s in common_s])
        s_val = np.array([idx_map[make_cur_key("B5_no_global", k, 8.0, s, args)]["val_bpc"] for s in common_s])
        u_tst = np.array([idx_map[make_cur_key("B5_no_global", k, 1.0, s, args)]["test_bpc"] for s in common_s])
        s_tst = np.array([idx_map[make_cur_key("B5_no_global", k, 8.0, s, args)]["test_bpc"] for s in common_s])
        s_ms  = float(np.mean([idx_map[make_cur_key("B5_no_global", k, 8.0, s, args)]["ms_per_step"] for s in common_s]))

        uv_ci = one_sample_ci(u_val)
        sv_ci = one_sample_ci(s_val)
        dv_st = paired_ttest(s_val, u_val)
        dt_st = paired_ttest(s_tst, u_tst)
        wins_val = int(np.sum(s_val < u_val))

        # Same-seed gap closure against B5_no_routing
        ref_common = [s for s in common_s if s in ref_by_seed]
        closure_str = "—"
        row_out = {
            "K": k, "act_pct": round(k / 8.0 * 100.0, 1), "n_paired": len(common_s),
            "unscaled_val_mean": round(uv_ci["mean"], 4), "unscaled_val_sd": round(uv_ci["sd"], 4),
            "scaled_val_mean": round(sv_ci["mean"], 4), "scaled_val_sd": round(sv_ci["sd"], 4),
            "paired_dval_mean": round(dv_st["mean"], 4), "paired_dval_sd": round(dv_st["sd"], 4),
            "paired_dval_ci_lo": round(dv_st["ci_lo"], 4), "paired_dval_ci_hi": round(dv_st["ci_hi"], 4),
            "paired_dval_t": round(dv_st["t_stat"], 3) if not math.isnan(dv_st["t_stat"]) else "",
            "paired_dval_p": round(dv_st["p_val"], 5) if not math.isnan(dv_st["p_val"]) else "",
            "paired_dval_dz": round(dv_st["cohens_dz"], 3) if not math.isnan(dv_st["cohens_dz"]) else "",
            "wins_val": f"{wins_val}/{len(common_s)}",
            "unscaled_test_mean": round(float(u_tst.mean()), 4), "scaled_test_mean": round(float(s_tst.mean()), 4),
            "paired_dtest_mean": round(dt_st["mean"], 4), "paired_dtest_p": round(dt_st["p_val"], 5) if not math.isnan(dt_st["p_val"]) else "",
            "scaled_ms_per_step": round(s_ms, 1),
        }

        if ref_common:
            g0 = np.array([idx_map[make_cur_key("B5_no_global", k, 1.0, s, args)]["val_bpc"] - ref_by_seed[s]["val_bpc"] for s in ref_common])
            g1 = np.array([idx_map[make_cur_key("B5_no_global", k, 8.0, s, args)]["val_bpc"] - ref_by_seed[s]["val_bpc"] for s in ref_common])
            g0_ci, g1_ci = one_sample_ci(g0), one_sample_ci(g1)
            valid_g0 = np.abs(g0) > 1e-6
            if np.all(valid_g0):
                cl_arr = (g0 - g1) / g0 * 100.0
                cl_ci = one_sample_ci(cl_arr)
                ratio_means_cl = float((g0.mean() - g1.mean()) / g0.mean() * 100.0)
                closure_str = f"{cl_ci['mean']:.1f}% ± {cl_ci['sd']:.1f}% (ratio-of-means {ratio_means_cl:.1f}%)"
                row_out.update({
                    "gap_unscaled_mean": round(g0_ci["mean"], 4), "gap_scaled_mean": round(g1_ci["mean"], 4),
                    "paired_gap_closure_mean_pct": round(cl_ci["mean"], 2),
                    "paired_gap_closure_sd_pct": round(cl_ci["sd"], 2),
                    "paired_gap_closure_ci_lo_pct": round(cl_ci["ci_lo"], 2),
                    "paired_gap_closure_ci_hi_pct": round(cl_ci["ci_hi"], 2),
                    "ratio_of_means_closure_pct": round(ratio_means_cl, 2),
                })

        summary_rows.append(row_out)
        p_disp = f"{dv_st['p_val']:.4f}" if not math.isnan(dv_st["p_val"]) else "n/a"
        print(
            f"\n  [K={k} ({int(k/8*100)}%)] n={len(common_s)} | wins={wins_val}/{len(common_s)}\n"
            f"    Unscaled Val : {uv_ci['mean']:.4f} ± {uv_ci['sd']:.4f}   | Scaled Val : {sv_ci['mean']:.4f} ± {sv_ci['sd']:.4f}\n"
            f"    Paired ΔVal  : {dv_st['mean']:+.4f} ± {dv_st['sd']:.4f} | 95% CI [{dv_st['ci_lo']:+.4f}, {dv_st['ci_hi']:+.4f}] | t={dv_st['t_stat']:.2f}, p={p_disp}, dz={dv_st['cohens_dz']:.2f}\n"
            f"    Gap Closure  : {closure_str} | PureTrain={s_ms:.1f} ms/st"
        )

        cl_tex = f"{row_out['paired_gap_closure_mean_pct']:.1f}\\% $\\pm$ {row_out['paired_gap_closure_sd_pct']:.1f}\\%" if "paired_gap_closure_mean_pct" in row_out else "---"
        latex_lines.append(
            f"    $K={k}$ ({int(k/8*100)}\\%) & ${uv_ci['mean']:.4f} \\pm {uv_ci['sd']:.4f}$ & "
            f"${sv_ci['mean']:.4f} \\pm {sv_ci['sd']:.4f}$ & "
            f"${dv_st['mean']:+.4f}$ $[{dv_st['ci_lo']:+.4f}, {dv_st['ci_hi']:+.4f}]$ & {p_disp} & {cl_tex} & {s_ms:.1f} \\\\"
        )

    if ref_v_ci is not None:
        ref_ms = float(np.mean([ref_by_seed[s]["ms_per_step"] for s in ref_by_seed]))
        latex_lines.extend([
            r"    \midrule",
            f"    Ref: \\texttt{{B5\\_no\\_routing}} (100\\%, $n={ref_v_ci['n']}$) & ${ref_v_ci['mean']:.4f} \\pm {ref_v_ci['sd']:.4f}$ & --- & --- & --- & 0 & {ref_ms:.1f} \\\\",
        ])
    latex_lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])

    if summary_rows:
        sp = os.path.join(args.out_dir, "summary_p2_paired_stats.csv")
        all_keys = list(dict.fromkeys(k for row in summary_rows for k in row.keys()))
        with open(sp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: r.get(k, "") for k in all_keys})
        lp = os.path.join(args.out_dir, "table5_p2_5seed_latex.tex")
        with open(lp, "w", encoding="utf-8") as f:
            f.write("\n".join(latex_lines) + "\n")
        print(f"\n配对统计表与 LaTeX 源码已保存至:\n  - {sp}\n  - {lp}")
    print("=" * 98)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true")
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--pos_type", type=str, default="rope", choices=["rope", "learned"], help="rope 与 P0/P1/16K 统一；learned 对齐旧 Table 5")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "linear"])
    parser.add_argument("--aux_weight", type=float, default=0.01)
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6], help="要扫描的激活头数列表，默认 2 4 6")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--eval_chunks", type=int, default=32)
    parser.add_argument("--no_save_ckpt", action="store_true")
    parser.add_argument("--import_ref_json", type=str, default=None, help="可选：导入同协议 P0 的 results_a1_lm_details.json 复用 B5_no_routing 种子")
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    if args.verify_all:
        run_verify_all()
        return

    assert args.seq_len % 64 == 0
    if args.out_dir is None:
        args.out_dir = f"p2_amp_scale_{args.dataset}_seq{args.seq_len}_{args.pos_type}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_verify_all()
    tr, va, te = prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_p2_amp_scale.csv")
    json_path = os.path.join(args.out_dir, "results_p2_amp_scale_details.json")
    all_res, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_res = json.load(f)
        done_keys = {make_key(r) for r in all_res}
        print(f"[resume] 识别到 {len(done_keys)} 组历史记录。\n", flush=True)

    # 可选复用同协议 P0 的 B5_no_routing
    if args.import_ref_json and os.path.exists(args.import_ref_json):
        with open(args.import_ref_json, "r", encoding="utf-8") as f:
            ext = json.load(f)
        imported = 0
        for r in ext:
            if r.get("variant") != "B5_no_routing":
                continue
            rk = make_cur_key("B5_no_routing", 8, 1.0, int(r["seed"]), args)
            if make_key(r) == rk and rk not in done_keys:
                all_res.append(r)
                done_keys.add(rk)
                imported += 1
        if imported > 0:
            print(f"[import_ref] 从 {args.import_ref_json} 精确复用 {imported} 粒同协议 B5_no_routing 种子。\n", flush=True)

    # 规划全部待运行任务：先跑全激活参照 B5_no_routing，再按 K 与 scale 成对跑
    tasks: List[Tuple[str, int, float]] = [("B5_no_routing", 8, 1.0)]
    for k in args.ks:
        tasks.append(("B5_no_global", k, 1.0))
        tasks.append(("B5_no_global", k, 8.0))

    fields = [
        "variant", "dataset", "seq_len", "pos_type", "seed", "steps", "batch_size", "grad_accum", "lr",
        "router_type", "top_k", "route_scale", "aux_weight", "params_M", "val_bpc", "test_bpc",
        "ms_per_step", "tokens_per_sec", "pure_train_sec", "eval_sec", "wall_sec", "peak_mem_MB",
        "mean_norm_entropy", "min_head_freq", "max_head_freq", "ckpt_path",
    ]
    for seed in args.seeds:
        # 按 seed 外循环：每完成一粒 seed 即可立刻看到该 seed 的完整配对结果！
        for var, k, sc in tasks:
            ck = make_cur_key(var, k, sc, seed, args)
            if ck in done_keys:
                continue
            r = train_one_run(var, k, sc, seed, tr, va, te, args, device)
            all_res.append(r)
            done_keys.add(ck)
            print(
                f"==> DONE {var} (K={k}, sc={sc:.1f}, s={seed}): Val={r['val_bpc']:.4f} | Test={r['test_bpc']:.4f} "
                f"| pure={r['ms_per_step']} ms/st\n",
                flush=True,
            )
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for item in all_res:
                    w.writerow({fk: item.get(fk, "") for fk in fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_res, f, indent=2, ensure_ascii=False)

    build_paired_summary(all_res, args)
    print(f"结果已保存至: {csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
