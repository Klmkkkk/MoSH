#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
63M-Parameter Subword (GPT-2 BPE) Scaling Verification for Mixture of Sparse Heads (MoSH)
=========================================================================================
Controlled paired multi-seed experiment evaluating whether the core P2 findings
(amplitude contraction under unscaled softmax routing vs. zero-overhead H=8
amplitude alignment) transfer from 2.2M byte-level models to a 63.5M-parameter
subword Transformer (12 layers, d_model=512, H=8, D_h=64, d_ff=2048, RoPE,
tied GPT-2 BPE vocab=50,257, seq_len=1024) on WikiText-103.

Default paired variants:
  - B5_no_routing   : Static 8-head heterogeneous sparse baseline (4 windows + 4 strided)
  - B5_k8_unscaled  : Gated Top-8 (all active) mlp64 router, route_scale = 1.0
  - B5_k8_scaled    : Gated Top-8 (all active) mlp64 router, route_scale = 8.0 (H-scaled)

Optional variants (pass via --variants):
  - B1_dense        : Standard 8-head causal dense SDPA (FlashAttention-2) baseline
  - B5_k6_scaled / B5_k6_unscaled / B5_k4_scaled / B5_k4_unscaled

Usage:
  # 1) Self-verification (parameter count, H=8 linearity, causal zero-leakage, grad-ckpt)
  python run_p2_subword_63m.py --verify_all

  # 2) Full 3-seed paired run on WikiText-103 (NVIDIA L4 24GB BF16 recommended)
  python run_p2_subword_63m.py --dataset wikitext103 --seq_len 1024 --steps 3000 \
      --batch_size 4 --grad_accum 8 --seeds 0 1 2 --grad_ckpt \
      --data_dir ./data_wt103 --out_dir ./results_subword_63m
"""

import argparse
import contextlib
import csv
import gc
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


# =========================================================
# 0. AMP, Statistics, and Tokenization / Corpus Utilities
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
    """Paired statistics for d = a - b."""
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


def _load_gpt2_encoder():
    """Return a callable encode(text: str) -> List[int] and eot_id using tiktoken or transformers."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return lambda s: enc.encode_ordinary(s), enc.eot_token
    except ImportError:
        pass
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        return lambda s: tok.encode(s, add_special_tokens=False), tok.eos_token_id
    except ImportError as e:
        raise RuntimeError(
            "Neither `tiktoken` nor `transformers` is installed. "
            "Install with: pip install tiktoken datasets"
        ) from e


def prepare_subword_corpus(dataset: str, data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load or build uint16 memmap token arrays for train/val/test."""
    if dataset == "synthetic_demo":
        rng = np.random.default_rng(1234)
        vocab_size = 50257
        tr = rng.integers(0, vocab_size, size=65536, dtype=np.uint16)
        va = rng.integers(0, vocab_size, size=16384, dtype=np.uint16)
        te = rng.integers(0, vocab_size, size=16384, dtype=np.uint16)
        return tr, va, te, vocab_size

    if dataset not in ("wikitext103", "wikitext2"):
        raise ValueError(f"Unsupported dataset: {dataset}. Use 'wikitext103', 'wikitext2', or 'synthetic_demo'.")

    os.makedirs(data_dir, exist_ok=True)
    tr_path = os.path.join(data_dir, f"{dataset}_gpt2_train.bin")
    va_path = os.path.join(data_dir, f"{dataset}_gpt2_val.bin")
    te_path = os.path.join(data_dir, f"{dataset}_gpt2_test.bin")

    if not (os.path.exists(tr_path) and os.path.exists(va_path) and os.path.exists(te_path)):
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise RuntimeError("`datasets` package required. Install with: pip install datasets tiktoken") from e

        hf_name = "wikitext-103-raw-v1" if dataset == "wikitext103" else "wikitext-2-raw-v1"
        print(f"Downloading and tokenizing {hf_name} with GPT-2 BPE...", flush=True)
        ds = load_dataset("Salesforce/wikitext", hf_name)
        encode_fn, eot_id = _load_gpt2_encoder()

        def encode_split(split_name: str, out_path: str):
            t0 = time.time()
            chunks: List[np.ndarray] = []
            buf: List[int] = []
            for row in ds[split_name]:
                txt = row["text"]
                if not txt:
                    continue
                buf.extend(encode_fn(txt))
                if len(buf) >= 2_000_000:
                    chunks.append(np.asarray(buf, dtype=np.uint16))
                    buf.clear()
            if buf:
                chunks.append(np.asarray(buf, dtype=np.uint16))
            arr = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.uint16)
            arr.tofile(out_path)
            print(f"  Saved {split_name}: {len(arr):,} tokens -> {out_path} ({time.time() - t0:.1f}s)", flush=True)

        encode_split("train", tr_path)
        encode_split("validation", va_path)
        encode_split("test", te_path)

    tr = np.memmap(tr_path, dtype=np.uint16, mode="r")
    va = np.memmap(va_path, dtype=np.uint16, mode="r")
    te = np.memmap(te_path, dtype=np.uint16, mode="r")
    print(f"Loaded {dataset} GPT-2 BPE: train={len(tr):,} | val={len(va):,} | test={len(te):,} tokens", flush=True)
    return tr, va, te, 50257


def sample_lm_batch(arr: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    max_start = len(arr) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
    chunk = arr[idx].astype(np.int64)
    x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
    y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
    return x, y


# =========================================================
# 1. RoPE and B5 Sparse Operators (Exact Match to Suite 3)
# =========================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 8192, base: float = 100000.0):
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
# 2. 63M Subword Model (B1_dense, B5_no_routing, B5_no_global)
# =========================================================
VARIANT_SPECS = {
    "B1_dense":        {"mode": "dense",  "top_k": 8, "route_scale": 1.0},
    "B5_no_routing":   {"mode": "static", "top_k": 8, "route_scale": 1.0},
    "B5_k8_unscaled":  {"mode": "routed", "top_k": 8, "route_scale": 1.0},
    "B5_k8_scaled":    {"mode": "routed", "top_k": 8, "route_scale": 8.0},
    "B5_k6_unscaled":  {"mode": "routed", "top_k": 6, "route_scale": 1.0},
    "B5_k6_scaled":    {"mode": "routed", "top_k": 6, "route_scale": 8.0},
    "B5_k4_unscaled":  {"mode": "routed", "top_k": 4, "route_scale": 1.0},
    "B5_k4_scaled":    {"mode": "routed", "top_k": 4, "route_scale": 8.0},
}


class SubwordAttention(nn.Module):
    def __init__(self, mode: str, d_model: int = 512, n_heads: int = 8,
                 router_type: str = "mlp64", top_k: int = 8, route_scale: float = 8.0):
        super().__init__()
        assert mode in ("dense", "static", "routed")
        assert n_heads == 8, "Heterogeneous B5 topology uses 8 heads (4 windows + 4 strided)."
        self.mode = mode
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.top_k = min(top_k, n_heads)
        self.route_scale = route_scale

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if self.mode == "routed":
            if router_type == "mlp64":
                self.router = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, n_heads))
            elif router_type == "linear":
                self.router = nn.Linear(d_model, n_heads)
            else:
                raise ValueError(router_type)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, return_diag: bool = False):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = rope.apply_rotary(q)
        k = rope.apply_rotary(k)

        aux_loss = x.new_tensor(0.0)
        diag = None

        if self.mode == "dense":
            out_h = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            ).transpose(1, 2)
            out = self.out_proj(out_h.reshape(B, N, D))
            return out, aux_loss, diag

        h_win = window_chunk_sdpa_multi_heads(q[:, :, 0:4], k[:, :, 0:4], v[:, :, 0:4], (8, 16, 32, 64), 64)
        h_str = [
            strided_sdpa_head(q[:, :, 4], k[:, :, 4], v[:, :, 4], 4),
            strided_sdpa_head(q[:, :, 5], k[:, :, 5], v[:, :, 5], 8),
            strided_sdpa_head(q[:, :, 6], k[:, :, 6], v[:, :, 6], 16),
            strided_sdpa_head(q[:, :, 7], k[:, :, 7], v[:, :, 7], 64),
        ]
        h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)

        if self.mode == "static":
            out = self.out_proj(h_cat.reshape(B, N, D))
            return out, aux_loss, diag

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


class SubwordBlock(nn.Module):
    def __init__(self, mode: str, d_model: int, n_heads: int, d_ff: int,
                 router_type: str, top_k: int, route_scale: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SubwordAttention(mode, d_model, n_heads, router_type, top_k, route_scale)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, return_diag: bool = False):
        a, aux, diag = self.attn(self.ln1(x), rope, return_diag=return_diag)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, aux, diag


class SubwordMoSHLM(nn.Module):
    def __init__(
        self,
        variant: str,
        vocab_size: int = 50257,
        seq_len: int = 1024,
        n_layers: int = 12,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        router_type: str = "mlp64",
        rope_base: float = 100000.0,
        use_grad_ckpt: bool = True,
    ):
        super().__init__()
        spec = VARIANT_SPECS[variant]
        self.variant = variant
        self.mode = spec["mode"]
        self.use_grad_ckpt = use_grad_ckpt
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max(seq_len, 4096), base=rope_base)
        self.blocks = nn.ModuleList([
            SubwordBlock(
                self.mode, d_model, n_heads, d_ff,
                router_type, spec["top_k"], spec["route_scale"],
            )
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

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
        x = self.tok_emb(idx)
        total_aux = x.new_tensor(0.0)
        diags = []
        for blk in self.blocks:
            if self.training and self.use_grad_ckpt and not return_diag:
                def _blk_fn(h, _b=blk):
                    out_h, out_aux, _ = _b(h, self.rope, return_diag=False)
                    return out_h, out_aux
                x, aux = grad_checkpoint(_blk_fn, x, use_reentrant=False)
                d = None
            else:
                x, aux, d = blk(x, self.rope, return_diag=return_diag)
            total_aux = total_aux + aux
            if return_diag and d is not None:
                diags.append(d)
        logits = self.lm_head(self.ln_f(x))
        return logits, total_aux / len(self.blocks), diags


# =========================================================
# 3. Verification Suite (--verify_all)
# =========================================================
def run_verify_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/4] 63M Parameter Count Check (device={device}) ===")
    m_stat = SubwordMoSHLM("B5_no_routing", use_grad_ckpt=False)
    m_rout = SubwordMoSHLM("B5_k8_scaled", use_grad_ckpt=False)
    n_stat = sum(p.numel() for p in m_stat.parameters())
    n_rout = sum(p.numel() for p in m_rout.parameters())
    print(f"  B5_no_routing / B1_dense: {n_stat / 1e6:.3f}M params")
    print(f"  B5_k8_scaled  (mlp64)   : {n_rout / 1e6:.3f}M params (+{(n_rout - n_stat) / 1e6:.3f}M, +{(n_rout - n_stat) / n_stat * 100:.2f}%)")
    assert 63.0e6 <= n_stat <= 64.5e6, f"Unexpected static param count: {n_stat}"
    del m_stat, m_rout

    print("\n=== [2/4] Exact H=8 Amplitude Scaling Linearity Check ===")
    torch.manual_seed(0)
    a1 = SubwordAttention("routed", d_model=512, n_heads=8, top_k=8, route_scale=1.0).to(device).eval()
    a8 = SubwordAttention("routed", d_model=512, n_heads=8, top_k=8, route_scale=8.0).to(device).eval()
    a8.load_state_dict(a1.state_dict())
    rope = RotaryEmbedding(64, 1024).to(device)
    x = torch.randn(2, 256, 512, device=device)
    with torch.no_grad():
        o1, aux1, _ = a1(x, rope)
        o8, aux8, _ = a8(x, rope)
    err = (o8 - 8.0 * o1).abs().max().item()
    assert err < 1e-4 and abs((aux8 - aux1).item()) < 1e-6
    print(f"  max|out(scale=8) - 8*out(scale=1)| = {err:.2e} | PASS")

    print("\n=== [3/4] Strict Causal Zero-Leakage Check ===")
    m_small = SubwordMoSHLM("B5_k8_scaled", vocab_size=256, seq_len=256, n_layers=2, d_model=128, d_ff=256, use_grad_ckpt=False).to(device).eval()
    torch.manual_seed(42)
    x1 = torch.randint(0, 256, (1, 256), device=device)
    x2 = x1.clone()
    x2[:, 128:] = torch.randint(0, 256, (1, 128), device=device)
    with torch.no_grad():
        y1, _, _ = m_small(x1)
        y2, _, _ = m_small(x2)
    leak = (y1[:, :128] - y2[:, :128]).abs().max().item()
    assert leak < 1e-5, f"Causal leakage detected: {leak}"
    print(f"  max|logits_prefix_diff| = {leak:.2e} | PASS")

    print("\n=== [4/4] Inference-Mode Cache Safety + Gradient Checkpointing Backward ===")
    _CHUNK_MASK_CACHE.clear()
    m_ckpt = SubwordMoSHLM("B5_k8_scaled", vocab_size=512, seq_len=256, n_layers=2, d_model=128, d_ff=256, use_grad_ckpt=True).to(device)
    xi = torch.randint(0, 512, (2, 256), device=device)
    yi = torch.randint(0, 512, (2, 256), device=device)
    m_ckpt.eval()
    with torch.inference_mode():
        _ = m_ckpt(xi)
    m_ckpt.train()
    lg, ax, _ = m_ckpt(xi)
    loss = F.cross_entropy(lg.reshape(-1, 512), yi.reshape(-1)) + 0.01 * ax
    loss.backward()
    assert m_ckpt.tok_emb.weight.grad is not None
    print(f"  Backward with grad_ckpt succeeded (loss={loss.item():.4f}) | PASS")
    print("\nAll verification checks passed.")


# =========================================================
# 4. Evaluation, Training, and Paired Statistics
# =========================================================
@torch.no_grad()
def evaluate_lm(
    model: SubwordMoSHLM, arr: np.ndarray, seq_len: int, eval_batches: int,
    eval_batch_size: int, device: torch.device, use_amp: bool, amp_dtype: torch.dtype,
    eval_seed: int = 2026,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(eval_seed)
    total_nll = 0.0
    total_tokens = 0
    ent_vals = []
    for i in range(eval_batches):
        x, y = sample_lm_batch(arr, eval_batch_size, seq_len, rng, device)
        with get_autocast_ctx(use_amp, amp_dtype):
            logits, _, diags = model(x, return_diag=(i < 4))
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tokens += int(y.numel())
        if diags:
            ent_vals.append(float(np.mean([d["norm_ent"] for d in diags])))
    nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(nll, 20.0))
    bpt = nll / math.log(2.0)
    return {
        "nll": nll,
        "ppl": ppl,
        "bpt": bpt,
        "mean_norm_ent": float(np.mean(ent_vals)) if ent_vals else float("nan"),
    }


def train_one_run(
    variant: str, seed: int, tr: np.ndarray, va: np.ndarray, te: np.ndarray,
    vocab_size: int, args, device: torch.device,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    model = SubwordMoSHLM(
        variant=variant,
        vocab_size=vocab_size,
        seq_len=args.seq_len,
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=8,
        d_ff=args.d_ff,
        router_type=args.router_type,
        use_grad_ckpt=args.grad_ckpt,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = make_grad_scaler(use_scaler)

    def lr_for_step(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(args.warmup_steps, 1)
        prog = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{variant}_s{seed}.pt")

    start_step = 0
    best_val_nll = float("inf")
    rng = np.random.default_rng(seed * 10007 + 17)
    step_times = []

    if os.path.exists(ckpt_path):
        print(f"  [Resume] Loading checkpoint {ckpt_path}", flush=True)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        best_val_nll = float(ck.get("best_val_nll", float("inf")))
        rng.bit_generator.state = ck["rng_state"]

    print(
        f"\n>>> [{variant}] seed={seed} | params={n_params/1e6:.2f}M | "
        f"steps={start_step}->{args.steps} | eff_batch={args.batch_size*args.grad_accum} "
        f"({args.batch_size*args.grad_accum*args.seq_len:,} tok/step) | amp={amp_dtype}",
        flush=True,
    )

    model.train()
    for step in range(start_step, args.steps):
        t0 = time.perf_counter()
        cur_lr = lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_ce = 0.0
        accum_aux = 0.0

        for _ in range(args.grad_accum):
            x, y = sample_lm_batch(tr, args.batch_size, args.seq_len, rng, device)
            with get_autocast_ctx(use_amp, amp_dtype):
                logits, aux_loss, _ = model(x, return_diag=False)
                ce_loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1))
                loss = (ce_loss + args.aux_weight * aux_loss) / args.grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_ce += float(ce_loss.item()) / args.grad_accum
            accum_aux += float(aux_loss.item()) / args.grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step >= start_step + 5:
            step_times.append(dt_ms)

        cur_step = step + 1
        if cur_step % args.log_every == 0 or cur_step == args.steps:
            val_res = evaluate_lm(
                model, va, args.seq_len, args.eval_batches, args.eval_batch_size,
                device, use_amp, amp_dtype, eval_seed=2026,
            )
            best_val_nll = min(best_val_nll, val_res["nll"])
            print(
                f"  step {cur_step:4d}/{args.steps} | lr={cur_lr:.2e} | train_nll={accum_ce:.4f} | "
                f"val_nll={val_res['nll']:.4f} (ppl={val_res['ppl']:.2f}) | "
                f"ent={val_res['mean_norm_ent']:.3f} | {dt_ms:.1f} ms/st",
                flush=True,
            )
            model.train()

        if args.ckpt_every > 0 and cur_step % args.ckpt_every == 0 and cur_step < args.steps:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": cur_step,
                "best_val_nll": best_val_nll,
                "rng_state": rng.bit_generator.state,
            }, ckpt_path)

    val_final = evaluate_lm(
        model, va, args.seq_len, args.final_eval_batches, args.eval_batch_size,
        device, use_amp, amp_dtype, eval_seed=2026,
    )
    test_final = evaluate_lm(
        model, te, args.seq_len, args.final_eval_batches, args.eval_batch_size,
        device, use_amp, amp_dtype, eval_seed=9090,
    )
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    ms_per_step = float(np.median(step_times)) if step_times else 0.0

    if not args.keep_ckpts and os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    rec = {
        "variant": variant,
        "seed": seed,
        "params_m": round(n_params / 1e6, 4),
        "val_nll": val_final["nll"],
        "val_ppl": val_final["ppl"],
        "val_bpt": val_final["bpt"],
        "test_nll": test_final["nll"],
        "test_ppl": test_final["ppl"],
        "test_bpt": test_final["bpt"],
        "best_val_nll": min(best_val_nll, val_final["nll"]),
        "val_norm_ent": val_final["mean_norm_ent"],
        "ms_per_step": ms_per_step,
        "peak_mem_mb": peak_mb,
        "tokens_seen": int(args.steps * args.batch_size * args.grad_accum * args.seq_len),
    }
    print(
        f"<<< DONE [{variant}] s={seed} | Val PPL={rec['val_ppl']:.2f} (NLL={rec['val_nll']:.4f}) | "
        f"Test PPL={rec['test_ppl']:.2f} (NLL={rec['test_nll']:.4f}) | {ms_per_step:.1f} ms/st | {peak_mb:.0f} MB",
        flush=True,
    )

    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def write_paired_summaries(records: List[Dict], out_dir: str):
    by_var: Dict[str, Dict[int, Dict]] = {}
    for r in records:
        by_var.setdefault(r["variant"], {})[int(r["seed"])] = r

    # 1) Per-variant summary CSV
    var_csv = os.path.join(out_dir, "summary_subword_63m_variants.csv")
    with open(var_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "n_seeds", "params_m", "val_ppl_mean", "val_ppl_sd", "test_ppl_mean", "test_ppl_sd", "val_nll_mean", "test_nll_mean", "ms_per_step", "peak_mem_mb"])
        for v, sd_map in by_var.items():
            rows = [sd_map[s] for s in sorted(sd_map)]
            vp = one_sample_ci([r["val_ppl"] for r in rows])
            tp = one_sample_ci([r["test_ppl"] for r in rows])
            vn = one_sample_ci([r["val_nll"] for r in rows])
            tn = one_sample_ci([r["test_nll"] for r in rows])
            w.writerow([
                v, len(rows), rows[0]["params_m"],
                f"{vp['mean']:.4f}", f"{vp['sd']:.4f}",
                f"{tp['mean']:.4f}", f"{tp['sd']:.4f}",
                f"{vn['mean']:.5f}", f"{tn['mean']:.5f}",
                f"{np.mean([r['ms_per_step'] for r in rows]):.1f}",
                f"{np.mean([r['peak_mem_mb'] for r in rows]):.0f}",
            ])

    # 2) Paired comparisons CSV
    pairs = [
        ("B5_k8_scaled", "B5_k8_unscaled"),
        ("B5_k8_scaled", "B5_no_routing"),
        ("B5_k8_unscaled", "B5_no_routing"),
        ("B5_k6_scaled", "B5_k6_unscaled"),
        ("B5_k6_scaled", "B5_no_routing"),
        ("B5_k8_scaled", "B1_dense"),
        ("B5_no_routing", "B1_dense"),
    ]
    pair_csv = os.path.join(out_dir, "summary_subword_63m_paired_stats.csv")
    with open(pair_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["var_a", "var_b", "n_paired", "metric", "delta_mean", "delta_sd", "ci95_lo", "ci95_hi", "t_stat", "p_val", "cohens_dz", "wins_a_lower"])
        for va_name, vb_name in pairs:
            if va_name not in by_var or vb_name not in by_var:
                continue
            common_seeds = sorted(set(by_var[va_name].keys()) & set(by_var[vb_name].keys()))
            if not common_seeds:
                continue
            for metric in ("val_ppl", "test_ppl", "val_nll", "test_nll"):
                a_vals = np.array([by_var[va_name][s][metric] for s in common_seeds])
                b_vals = np.array([by_var[vb_name][s][metric] for s in common_seeds])
                st = paired_ttest(a_vals, b_vals)
                wins = int(np.sum(a_vals < b_vals))
                w.writerow([
                    va_name, vb_name, len(common_seeds), metric,
                    f"{st['mean']:.5f}", f"{st['sd']:.5f}",
                    f"{st['ci_lo']:.5f}", f"{st['ci_hi']:.5f}",
                    f"{st['t_stat']:.4f}", f"{st['p_val']:.6g}", f"{st['cohens_dz']:.4f}",
                    f"{wins}/{len(common_seeds)}",
                ])
    print(f"\nSaved summaries -> {var_csv} and {pair_csv}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="63M Subword MoSH P2 Scaling Verification")
    parser.add_argument("--verify_all", action="store_true", help="Run verification suite and exit.")
    parser.add_argument("--dataset", type=str, default="wikitext103", choices=["wikitext103", "wikitext2", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="./data_wt103")
    parser.add_argument("--out_dir", type=str, default="./results_subword_63m")
    parser.add_argument("--variants", nargs="+", default=["B5_no_routing", "B5_k8_unscaled", "B5_k8_scaled"],
                        choices=list(VARIANT_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "linear"])
    parser.add_argument("--aux_weight", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=4, help="Micro-batch size per accumulation step.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps (eff batch = batch_size * grad_accum).")
    parser.add_argument("--eval_batches", type=int, default=20)
    parser.add_argument("--final_eval_batches", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--ckpt_every", type=int, default=500)
    parser.add_argument("--grad_ckpt", action="store_true", help="Enable activation checkpointing.")
    parser.add_argument("--keep_ckpts", action="store_true", help="Keep per-run checkpoints after completion.")
    args = parser.parse_args()

    if args.verify_all:
        run_verify_all()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name}) | PyTorch {torch.__version__}", flush=True)

    tr, va, te, vocab_size = prepare_subword_corpus(args.dataset, args.data_dir)
    json_path = os.path.join(args.out_dir, "results_subword_63m.json")

    records: List[Dict] = []
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
            records = payload.get("records", [])

    done_keys = {(r["variant"], int(r["seed"])) for r in records}

    for seed in args.seeds:
        for variant in args.variants:
            if (variant, seed) in done_keys:
                print(f"[Skip] Already completed: {variant} seed={seed}", flush=True)
                continue
            rec = train_one_run(variant, seed, tr, va, te, vocab_size, args, device)
            records.append(rec)
            done_keys.add((variant, seed))
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "meta": {
                        "gpu": gpu_name,
                        "torch_version": torch.__version__,
                        "config": vars(args),
                    },
                    "records": records,
                }, f, indent=2)
            write_paired_summaries(records, args.out_dir)


if __name__ == "__main__":
    main()