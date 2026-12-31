#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoSH 长序列多模式混合任务实验脚本（Multi-Mode Mixed-Regime Benchmark，专为 L4 24GB 设计）

核心设计与审阅修订要点：
  1. [削弱位置捷径 + 精确位置统计控混杂]
       - 架构层：移除残差流绝对位置编码 `pos_emb`，改为仅作用于注意力 Q/K 的旋转位置编码 RoPE（默认 rope_base=100000，
                 支持 4096 / 8192 / 16384 / 32768 长上下文），避免路由器直接从输入 x 读取绝对位置。
       - 任务层：在同一长序列内随机交错拼接三种拓扑需求不同的段落，显著削弱位置–模式相关性（注：受 <MEM> 早期写入与
                 min_recall_dist>=256 约束，序列最前端天然不含 RET，因此在诊断层采用【精确位置 t 条件化 + 位置内置换检验】
                 彻底消除残余位置混杂，而非空口假设位置–模式严格独立）。
  2. [三种密集监督、无泄露的子任务模式]
       - Mode 0 (TXT, 局部语言建模)：`<TXT>` + enwik8/text8 真实字节流（紧随 `<TXT>` 的段首第 1 字节不可预测，故监督从段内
                 第 2 字节起，偏好局部窗口头 H2-H4）。
       - Mode 1 (PER, 跨距周期复制)：`<PER>` + 周期 P=129（相对预测偏移 P-1=128，严格超出所有窗口头 w<=64，
                 且 128 同时被步幅 4/8/16/64 整除，满足 y[t] == x[t-128]，跨步头可一跳直达）。
       - Mode 2 (RET, 超长距多查询召回)：`<MEM>` 写入 16 组唯一 KV；`<RECALL>` 块内无放回采样并实时更新每个 Key 的
                 last_seen_pos，严格保证任意查询键在过去 min_recall_dist (>=256) token 内从未出现，杜绝局部窗口作弊。
       - 三模式兜底：每条序列确保同时包含 TXT / PER / RET，使均衡损失 (L_txt + L_per + L_ret) / 3 权重恒定。
  3. [精确幅值对齐与口径说明]
       - `route_scale=8.0` 且 `alpha_net.weight` 零初始化、`bias=[0, ln(7)]`，保证任意真实输入下开局严格满足
         H1=1.0、路由头总和=7.0（与全激活 8 头基线 `MoSH_no_routing` 严格对齐；第 1 步即正常接收梯度更新）。
       - 激活率口径：`top_k=4` 时，`B5_no_global` 激活 4/8 (50.0%)，而含共享头 H1 的 `MoSH_full` / `S3_static_pos`
         激活 1+4 = 5/8 (62.5%)。
       - 路由参数口径：`S3_static_pos` 的纯位置表含 seq_len×(7+2) 参数（16384 下约 14.7 万），显著多于 `MoSH_full`
         的 `mlp64` 路由（约 1.7 万），因此 `S3_static_pos` 是高容量位置强基线而非低参弱基线。
  4. [精确位置条件化 JS / CMI + 位置内置换检验 + MoSH−S3 差值]
       - 主诊断指标在【每个精确位置 t】上计算条件 JS 散度与条件互信息 I(Top1_Head; Regime | T=t)（全三模式与词表子集重叠的
         TXT vs PER [PER 32..95 ⊂ TXT 0..255] 分别汇报）。
       - 在精确位置口径下，纯位置表 `S3_static_pos` 理论与实测均严格为 0.00000；同时在每个精确位置 t 内做跨样本置换检验，
         报告扣除有限样本上偏后的净增量 `excess_js_div` 与 `excess_cmi_bits`，并在汇总阶段直接打印 `MoSH_full − S3_static_pos`。

NVIDIA L4 (24GB, PyTorch 2.6~2.14+) 推荐执行命令：
  # 1) 全量自检：零窗口泄露 + 精确 128 步幅 + I(PosBin;Regime) + 非零输入 alpha 对齐 + S3 精确位置零检验 + 严格因果
  python run_multimode_long_mosh.py --verify_all --seq_len 16384

  # 2) 免训练 30 秒 L4 显存与吞吐摸底
  python run_multimode_long_mosh.py --quick_bench --seq_len 16384 --batch_size 4 --grad_accum 1

  # 3) 小步数冒烟验证（建议先跑 200 步确认曲线与日志）
  python run_multimode_long_mosh.py --dataset enwik8 --seq_len 16384 --steps 200 --log_interval 100 \
      --batch_size 4 --grad_accum 1 --groups S3_static_pos MoSH_full --seeds 0 --out_dir mosh_smoke_seq16384

  # 4) 正式对比实验（seq_len=16384）
  python run_multimode_long_mosh.py --dataset enwik8 --seq_len 16384 --steps 3000 \
      --batch_size 4 --grad_accum 1 --top_k 4 --route_scale 8.0 --aux_weight 0.001 \
      --groups B1_dense B5_no_routing MoSH_no_routing S3_static_pos MoSH_full --seeds 0 1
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
# 0. 特殊词表定义（总词表 336，对齐 16 的倍数利于 Tensor Core）
# =========================================================
VOCAB_SIZE = 336
TOK_TXT = 256      # 局部语言建模段起始符
TOK_PER = 257      # 跨距周期复制段起始符
TOK_MEM = 258      # 长距记忆写入块起始符
TOK_RECALL = 259   # 长距多查询召回段起始符
TOK_SEP = 260      # 通用分隔符
KEY_START = 264    # 32 个专用 Key token: 264..295
NUM_KEYS = 16      # 每条序列活跃 16 组唯一 (Key, Value)
VAL_START = 296    # 32 个专用 Value token: 296..327
NUM_VALS = 16

MODE_TXT = 0
MODE_PER = 1
MODE_RET = 2
MODE_OTHER = -1    # 不可预测的随机头 / TXT段首字节 / <MEM>写入段 / 特殊标记


def get_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    """L4 (sm89) 自动启用原生 BF16（免 GradScaler）；T4 (sm75) 自动启用 FP16 + GradScaler。"""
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
# 1. 文本底料加载（enwik8 / text8 / 离线内置测试语料）
# =========================================================
DATASET_URLS = {
    "enwik8": ["http://mattmahoney.net/dc/enwik8.zip", "https://data.deepai.org/enwik8.zip"],
    "text8": ["http://mattmahoney.net/dc/text8.zip", "https://data.deepai.org/text8.zip"],
}


def prepare_byte_corpus(dataset: str, data_dir: str, custom_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "synthetic_demo":
        base = (
            b"The transformer architecture relies on self-attention mechanisms to model long-range dependencies. "
            b"Sparse attention reduces quadratic complexity by combining local windows with strided and global heads. "
            b"Dynamic routing selects specialized attention patterns conditioned on token semantics and context. "
        ) * 1500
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
    print(f"文本底料加载完成: {raw_path} | train={len(tr):,} | val={len(va):,} | test={len(te):,} bytes", flush=True)
    return tr, va, te


# =========================================================
# 2. 多模式混合序列生成器（无窗口泄露 + 精确步幅对齐 + 三模式兜底）
# =========================================================
def generate_multimode_batch(
    corpus: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    period: int = 129,
    min_recall_dist: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    动态构造 [B, seq_len] 多模式混合序列（要求 seq_len >= 1024），返回:
      - x         : [B, seq_len] int64 输入 token
      - y         : [B, seq_len] int64 自回归目标（不可预测位置置 -100）
      - regime    : [B, seq_len] int8  每个位置的监督模式标签（0=TXT, 1=PER, 2=RET, -1=OTHER）
      - stats     : 诊断统计（严格按最近一次出现位置计算的最小/平均检索距离）
    """
    assert seq_len >= 1024, f"seq_len ({seq_len}) 过短，无法保证三模式齐全与 >=256 检索距离"
    L_full = seq_len + 1
    seq_arr = np.full((batch_size, L_full), TOK_SEP, dtype=np.int64)
    mode_arr = np.full((batch_size, seq_len), MODE_OTHER, dtype=np.int8)

    corpus_len = len(corpus)
    all_ret_dists = []

    for b in range(batch_size):
        kv_vals = rng.integers(VAL_START, VAL_START + NUM_VALS, size=NUM_KEYS)
        key_perm = rng.permutation(NUM_KEYS)
        mem_chunks = [key_perm[i * 4 : (i + 1) * 4] for i in range(4)]
        next_mem_idx = 0

        # 记录每个已写入 Key 的【最近一次出现位置（Value 位置）】，确保任意召回距最近一次出现 >= min_recall_dist
        last_seen_pos: Dict[int, int] = {}

        # 第 1 块落在前 8% 内，其余 3 块随机分布在前 50%，保证中后段拥有充足的无重复召回池
        t_first = int(rng.integers(0, max(32, int(seq_len * 0.08))))
        t_rest = sorted(rng.integers(max(32, int(seq_len * 0.08)), max(64, int(seq_len * 0.50)), size=3).tolist())
        mem_triggers = [t_first] + t_rest

        has_txt, has_per, has_ret = False, False, False

        pos = 0
        while pos < L_full - 4:
            rem = L_full - pos

            # A) 插入 <MEM> 写入块
            if next_mem_idx < len(mem_chunks) and pos >= mem_triggers[next_mem_idx] and rem >= 12:
                keys_sub = mem_chunks[next_mem_idx]
                seg_len = 1 + 2 * len(keys_sub)
                if seg_len <= rem:
                    seq_arr[b, pos] = TOK_MEM
                    cur = pos + 1
                    for k_id in keys_sub:
                        seq_arr[b, cur] = KEY_START + int(k_id)
                        seq_arr[b, cur + 1] = int(kv_vals[k_id])
                        last_seen_pos[int(k_id)] = cur + 1
                        cur += 2
                    pos = cur
                    next_mem_idx += 1
                    continue

            eligible_keys = [
                (k_id, lpos) for k_id, lpos in last_seen_pos.items()
                if (pos - lpos) >= min_recall_dist
            ]

            # 序列末段三模式覆盖兜底，确保每条序列均含 TXT / PER / RET，避免均衡损失权重漂移
            per_min_len = 1 + 2 * period
            force_per = (not has_per and rem <= (per_min_len + 420) and rem >= per_min_len)
            force_ret = (not force_per and not has_ret and len(eligible_keys) >= 4 and rem <= 380 and rem >= 10)
            force_txt = (not force_per and not force_ret and not has_txt and rem <= 260 and rem >= 16)

            u = rng.random()
            if force_per or (not force_ret and not force_txt and 0.45 <= u < 0.72 and rem >= per_min_len):
                # --- Mode 1: PER (周期 P=129 => 相对偏移 P-1=128，被 s=4/8/16/64 一跳整除) ---
                n_reps = 2 if force_per else int(rng.integers(2, 4))
                max_reps = (rem - 1) // period
                n_reps = max(2, min(n_reps, max_reps))
                template = rng.integers(32, 96, size=period, dtype=np.int64)
                seq_arr[b, pos] = TOK_PER
                cur = pos + 1
                for rep_i in range(n_reps):
                    seq_arr[b, cur : cur + period] = template
                    if rep_i >= 1:
                        s_start = cur - 1
                        s_end = min(seq_len, cur + period - 1)
                        if s_end > s_start:
                            mode_arr[b, s_start:s_end] = MODE_PER
                            has_per = True
                    cur += period
                pos = cur

            elif force_ret or (not force_txt and len(eligible_keys) >= 4 and u < 0.45 and rem >= 10):
                # --- Mode 2: RET (严格无放回长距多查询召回段) ---
                max_q = min(len(eligible_keys), (rem - 1) // 2)
                min_q = min(4, max_q)
                n_q = int(rng.integers(min_q, max_q + 1))
                chosen_idx = rng.choice(len(eligible_keys), size=n_q, replace=False)

                seq_arr[b, pos] = TOK_RECALL
                cur = pos + 1
                for ci in chosen_idx:
                    k_id, lpos = eligible_keys[int(ci)]
                    seq_arr[b, cur] = KEY_START + k_id
                    seq_arr[b, cur + 1] = int(kv_vals[k_id])
                    if cur < seq_len:
                        mode_arr[b, cur] = MODE_RET
                        all_ret_dists.append(cur - lpos)
                        has_ret = True
                    last_seen_pos[k_id] = cur + 1
                    cur += 2
                pos = cur

            else:
                # --- Mode 0: TXT (真实 enwik8/text8 字节流；段首第 1 字节紧随 <TXT> 不可预测，监督从 pos+1 起) ---
                max_txt = 220 if force_txt else 512
                seg_txt_len = min(int(rng.integers(192, max_txt + 1)), rem - 1)
                if seg_txt_len < 4:
                    break
                c_start = int(rng.integers(0, corpus_len - seg_txt_len))
                seq_arr[b, pos] = TOK_TXT
                seq_arr[b, pos + 1 : pos + 1 + seg_txt_len] = corpus[c_start : c_start + seg_txt_len]
                s_start = pos + 1
                s_end = min(seq_len, pos + seg_txt_len)
                if s_end > s_start:
                    mode_arr[b, s_start:s_end] = MODE_TXT
                    has_txt = True
                pos = pos + 1 + seg_txt_len

    x_np = seq_arr[:, :-1]
    y_np = seq_arr[:, 1:].copy()
    y_np[mode_arr == MODE_OTHER] = -100

    x = torch.from_numpy(x_np).to(device, non_blocking=True)
    y = torch.from_numpy(y_np).to(device, non_blocking=True)
    regime = torch.from_numpy(mode_arr).to(device, non_blocking=True)

    stats = {
        "ret_count": len(all_ret_dists),
        "min_ret_dist": float(min(all_ret_dists)) if all_ret_dists else float("nan"),
        "mean_ret_dist": float(np.mean(all_ret_dists)) if all_ret_dists else float("nan"),
    }
    return x, y, regime, stats


# =========================================================
# 3. 旋转位置编码 RoPE（仅作用于 Q/K，不进入残差流 x）
# =========================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 32768, base: float = 100000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # [N, Dh/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [N, Dh]
        self.register_buffer("cos_cached", emb.cos()[None, :, None, :], persistent=False)  # [1, N, 1, Dh]
        self.register_buffer("sin_cached", emb.sin()[None, :, None, :], persistent=False)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, H, Dh]"""
        N = x.size(1)
        cos = self.cos_cached[:, :N].to(dtype=x.dtype)
        sin = self.sin_cached[:, :N].to(dtype=x.dtype)
        x1 = x[..., : x.size(-1) // 2]
        x2 = x[..., x.size(-1) // 2 :]
        x_rot = torch.cat([-x2, x1], dim=-1)
        return x * cos + x_rot * sin


# =========================================================
# 4. 高效稀疏算子（chunk_sdpa 窗口 + 跨步 SDPA + 严格因果全局）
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
    """q_win, k_win, v_win: [B, N, Hw, Dh] -> [B, N, Hw, Dh]"""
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
    """
    H8 严格因果动态全局 token 头（不施加 RoPE，纯内容寻址，利于跨 10,000+ token 精确检索）。
    """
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
# 5. 支持 7 种变体的 RoPE + MoSH 多模式模型
# =========================================================
class MultiModeMoSHAttention(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int,
        router_type: str = "mlp64",
        top_k: int = 4,
        route_scale: float = 8.0,
        d_model: int = 256,
        n_heads: int = 8,
        num_global: int = 8,
        chunk_size: int = 64,
    ):
        super().__init__()
        assert seq_len % chunk_size == 0
        self.variant = variant
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.route_scale = route_scale
        self.num_global = num_global
        self.chunk_size = chunk_size

        self.is_dense = (variant == "B1_dense")
        self.is_b5_family = variant in ("B5_no_routing", "B5_no_global")
        self.is_mosh_family = variant in ("MoSH_no_routing", "B4_random_route", "S3_static_pos", "MoSH_full")
        assert self.is_dense or self.is_b5_family or self.is_mosh_family, f"Unknown variant: {variant}"

        self.use_routing = variant in ("B5_no_global", "B4_random_route", "S3_static_pos", "MoSH_full")
        self.random_routing = (variant == "B4_random_route")
        self.static_pos_routing = (variant == "S3_static_pos")
        self.has_shared_h1 = variant in ("B4_random_route", "S3_static_pos", "MoSH_full")
        self.has_h8 = self.is_mosh_family

        self.num_routed = 8 if self.is_b5_family else 7
        self.top_k = min(top_k, self.num_routed)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if self.use_routing and not self.random_routing:
            if self.static_pos_routing:
                # 纯位置表强基线：完全不看内容 x，仅按精确位置索引 t 查表（seq_len×9 参数）
                self.pos_logits = nn.Parameter(torch.randn(seq_len, self.num_routed) * 0.02)
                self.pos_alpha = nn.Parameter(torch.zeros(seq_len, 2))
            else:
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
        """
        将共享头 H1 与其余 7 个路由头的初始分配精确对齐为 1/8 : 7/8：
        对 MoSH_full 将 alpha_net.weight 显式清零并设 bias=[0, ln(7)]，
        使【任意非零输入 x】下开局严格满足 w_shared*8 = 1.0, sum(w_routed)*8 = 7.0。
        必须在模型全局 _init_weights 之后调用。
        """
        if not self.has_shared_h1 or self.random_routing:
            return
        init_bias = [0.0, math.log(float(self.num_routed))]  # softmax -> [1/8, 7/8]
        with torch.no_grad():
            if self.static_pos_routing:
                self.pos_alpha[:, 0].fill_(init_bias[0])
                self.pos_alpha[:, 1].fill_(init_bias[1])
            elif hasattr(self, "alpha_net"):
                self.alpha_net.weight.zero_()
                self.alpha_net.bias[0] = init_bias[0]
                self.alpha_net.bias[1] = init_bias[1]

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, g_state: Optional[torch.Tensor] = None, return_diag: bool = False):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q_raw, k_raw, v = qkv.unbind(dim=2)  # [B, N, H, Dh]

        q_rot = rope.apply_rotary(q_raw)
        k_rot = rope.apply_rotary(k_raw)

        new_g = g_state
        if self.is_dense:
            qh, kh, vh = q_rot.transpose(1, 2), k_rot.transpose(1, 2), v.transpose(1, 2)
            h_cat = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)
        elif self.is_b5_family:
            h_win = window_chunk_sdpa_multi_heads(q_rot[:, :, 0:4], k_rot[:, :, 0:4], v[:, :, 0:4], (8, 16, 32, 64), 64)
            h_str = [
                strided_sdpa_head(q_rot[:, :, 4], k_rot[:, :, 4], v[:, :, 4], 4),
                strided_sdpa_head(q_rot[:, :, 5], k_rot[:, :, 5], v[:, :, 5], 8),
                strided_sdpa_head(q_rot[:, :, 6], k_rot[:, :, 6], v[:, :, 6], 16),
                strided_sdpa_head(q_rot[:, :, 7], k_rot[:, :, 7], v[:, :, 7], 64),
            ]
            h_cat = torch.cat([h_win, torch.stack(h_str, dim=2)], dim=2)
        else:
            # MoSH 8 头异构：H1(block64) + H2-H4(win 8/32/64) + H5-H7(str 4/16/64) + H8(causal_global)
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
        diag_info = None

        if not self.use_routing:
            out = self.out_proj(h_cat.reshape(B, N, D))
        else:
            if self.random_routing:
                logits = torch.randn(B, N, self.num_routed, device=x.device, dtype=x.dtype)
            elif self.static_pos_routing:
                logits = self.pos_logits[:N].unsqueeze(0).expand(B, N, self.num_routed).to(x.dtype)
            else:
                logits = self.router(x)

            probs = F.softmax(logits.float(), dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)

            with torch.no_grad():
                sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)
                if return_diag:
                    ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1) / math.log(self.num_routed)
                    diag_info = {
                        "sel_bin": sel_bin.detach(),                            # [B, N, R]
                        "top1_idx": topk_idx[:, :, 0].to(torch.int8).detach(),  # [B, N]
                        "norm_ent": ent.detach(),                               # [B, N]
                    }

            if not self.random_routing:
                f_i = sel_bin.mean(dim=(0, 1))
                p_i = probs.mean(dim=(0, 1))
                aux_loss = (self.num_routed * torch.sum(f_i * p_i)).to(x.dtype)

            if self.has_shared_h1:
                if self.random_routing:
                    w_shared = torch.full((B, N, 1, 1), 1.0 / self.n_heads, device=x.device, dtype=x.dtype)
                    w_routed = ((self.num_routed / self.n_heads) * route_w.to(x.dtype)).unsqueeze(-1)
                elif self.static_pos_routing:
                    alphas = F.softmax(self.pos_alpha[:N].float(), dim=-1).to(x.dtype).unsqueeze(0).expand(B, N, 2)
                    w_shared = alphas[:, :, 0:1].unsqueeze(-1)
                    w_routed = (alphas[:, :, 1:2] * route_w.to(x.dtype)).unsqueeze(-1)
                else:
                    alphas = F.softmax(self.alpha_net(x).float(), dim=-1).to(x.dtype)
                    w_shared = alphas[:, :, 0:1].unsqueeze(-1)
                    w_routed = (alphas[:, :, 1:2] * route_w.to(x.dtype)).unsqueeze(-1)
                head_scales = torch.cat([w_shared, w_routed], dim=2) * self.route_scale
            else:
                head_scales = (route_w.to(x.dtype) * self.route_scale).unsqueeze(-1)

            out = self.out_proj((h_cat * head_scales).reshape(B, N, D))

        return out, new_g, aux_loss, diag_info


class MultiModeBlock(nn.Module):
    def __init__(self, variant: str, seq_len: int, router_type: str, top_k: int, route_scale: float, d_model: int, n_heads: int, d_ff: int, num_global: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiModeMoSHAttention(variant, seq_len, router_type, top_k, route_scale, d_model, n_heads, num_global=num_global)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, g_state: Optional[torch.Tensor], return_diag: bool = False):
        a, g_state, aux, d_info = self.attn(self.ln1(x), rope, g_state, return_diag=return_diag)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, g_state, aux, d_info


class MultiModeMoSHLM(nn.Module):
    def __init__(
        self,
        variant: str,
        seq_len: int = 16384,
        router_type: str = "mlp64",
        top_k: int = 4,
        route_scale: float = 8.0,
        vocab_size: int = VOCAB_SIZE,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        num_global: int = 8,
        chunk_size: int = 64,
        rope_base: float = 100000.0,
    ):
        super().__init__()
        self.variant = variant
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # 无 pos_emb，采用 RoPE 避免路由器从残差流直接读取绝对位置
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max(seq_len, 32768), base=rope_base)
        self.blocks = nn.ModuleList([
            MultiModeBlock(variant, seq_len, router_type, top_k, route_scale, d_model, n_heads, d_ff, num_global)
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
        # 全局初始化之后再精确设置 alpha 零权与偏置，避免被覆盖
        for blk in self.blocks:
            blk.attn.reset_alpha_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def router_param_count(self) -> int:
        total = 0
        for blk in self.blocks:
            for name, p in blk.attn.named_parameters():
                if any(k in name for k in ("router", "alpha_net", "pos_logits", "pos_alpha")):
                    total += p.numel()
        return total

    def forward(self, idx: torch.Tensor, return_diag: bool = False):
        B, N = idx.shape
        x = self.tok_emb(idx)
        g_state = self.global_init.expand(B, N // self.chunk_size, -1, -1) if self.has_global else None

        total_aux = x.new_tensor(0.0)
        diags = []
        for blk in self.blocks:
            x, g_state, aux, d_info = blk(x, self.rope, g_state, return_diag=return_diag)
            total_aux = total_aux + aux
            if return_diag and d_info is not None:
                diags.append(d_info)

        logits = self.lm_head(self.ln_f(x))
        return logits, total_aux / len(self.blocks), diags, g_state


# =========================================================
# 6. 多模式均衡损失与【精确位置条件化 + 位置内置换检验】诊断指标
# =========================================================
def compute_multimode_loss(logits: torch.Tensor, y: torch.Tensor, regime: torch.Tensor, loss_mode: str = "balanced"):
    """返回 (ce_loss, metrics)，metrics 同时提供逐 token 累加量供严格 token 加权评估。"""
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_y = y.reshape(-1)
    flat_reg = regime.reshape(-1)

    per_tok_loss = F.cross_entropy(flat_logits, flat_y, ignore_index=-100, reduction="none")
    preds = flat_logits.argmax(dim=-1)

    metrics = {}
    valid_losses = []
    for m_id, name in ((MODE_TXT, "txt"), (MODE_PER, "per"), (MODE_RET, "ret")):
        mask = (flat_reg == m_id)
        cnt = int(mask.sum().item())
        if cnt > 0:
            m_loss_sum = per_tok_loss[mask].sum()
            m_loss = m_loss_sum / cnt
            m_correct = int((preds[mask] == flat_y[mask]).sum().item())
            valid_losses.append(m_loss)
            metrics[f"{name}_loss_sum"] = float(m_loss_sum.item())
            metrics[f"{name}_correct"] = m_correct
            metrics[f"{name}_cnt"] = cnt
        else:
            metrics[f"{name}_loss_sum"] = 0.0
            metrics[f"{name}_correct"] = 0
            metrics[f"{name}_cnt"] = 0

    if loss_mode == "balanced" and len(valid_losses) > 0:
        ce_loss = sum(valid_losses) / len(valid_losses)
    else:
        valid_mask = (flat_y != -100)
        ce_loss = per_tok_loss[valid_mask].mean()
    return ce_loss, metrics


def _build_exact_pos_counts(
    top1_l: np.ndarray, reg_all: np.ndarray, mode_indices: Tuple[int, ...], num_routed: int
) -> np.ndarray:
    """向量化构造精确位置列联表: top1_l [N_seq, N], reg_all [N_seq, N] -> [N, M_sub, R]。"""
    N = top1_l.shape[1]
    M_sub = len(mode_indices)
    counts = np.zeros((N, M_sub, num_routed), dtype=np.float64)
    for mi, m_val in enumerate(mode_indices):
        seq_ids, pos_ids = np.nonzero(reg_all == m_val)
        if len(pos_ids) == 0:
            continue
        h_ids = top1_l[seq_ids, pos_ids].astype(np.int64)
        flat = pos_ids.astype(np.int64) * num_routed + h_ids
        counts[:, mi, :] = np.bincount(flat, minlength=N * num_routed).reshape(N, num_routed)
    return counts


def _js_cmi_from_exact_counts(counts: np.ndarray, min_mode_cnt: int = 3) -> Tuple[float, float]:
    """在精确位置列联表 [N, M_sub, R] 上计算两两模式平均 JS 散度与条件互信息 I(H; M | T=t)。"""
    _, M_sub, _ = counts.shape
    n_t = counts.sum(axis=(1, 2))  # [N]
    tot_n = n_t.sum()
    if tot_n < 1.0:
        return 0.0, 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        p_mh = counts / np.maximum(n_t[:, None, None], 1.0)
        p_m = p_mh.sum(axis=2, keepdims=True)
        p_h = p_mh.sum(axis=1, keepdims=True)
        denom = p_m * p_h
        valid = p_mh > 1e-12
        ratio = np.where(valid, p_mh / np.maximum(denom, 1e-12), 1.0)
        mi_t = np.where(valid, p_mh * np.log2(ratio), 0.0).sum(axis=(1, 2))
        cmi = float((mi_t * n_t).sum() / tot_n)

        mode_cnt = counts.sum(axis=2)  # [N, M_sub]
        js_vals = []
        for i in range(M_sub):
            for j in range(i + 1, M_sub):
                ok = (mode_cnt[:, i] >= min_mode_cnt) & (mode_cnt[:, j] >= min_mode_cnt)
                if not np.any(ok):
                    continue
                p = counts[ok, i, :] / mode_cnt[ok, i : i + 1]
                q = counts[ok, j, :] / mode_cnt[ok, j : j + 1]
                m = 0.5 * (p + q)
                vp, vq = (p > 1e-12), (q > 1e-12)
                kl_pm = np.where(vp, p * np.log2(np.where(vp, p / np.maximum(m, 1e-12), 1.0)), 0.0).sum(axis=1)
                kl_qm = np.where(vq, q * np.log2(np.where(vq, q / np.maximum(m, 1e-12), 1.0)), 0.0).sum(axis=1)
                js_vals.append(0.5 * (kl_pm + kl_qm))

    mean_js = float(np.concatenate(js_vals).mean()) if js_vals else 0.0
    return mean_js, cmi


def _compute_exact_subset_with_perm_null(
    top1_all: np.ndarray,      # [n_layers, N_seq, N]
    reg_all: np.ndarray,       # [N_seq, N]
    mode_indices: Tuple[int, ...],
    num_routed: int,
    n_perm: int = 5,
    min_mode_cnt: int = 3,
) -> Dict[str, object]:
    """
    计算精确位置条件化的 JS / CMI 及其位置内置换零假设基线（扣除有限样本上偏）：
      - 对 S3_static_pos：每个精确位置 t 的选头跨样本恒定 -> raw=0, null=0, excess=0；
      - 对 B4_random_route：raw≈null -> excess≈0；
      - 对真实动态路由：excess >> 0。
    """
    n_layers = top1_all.shape[0]
    js_raw_l, cmi_raw_l = [], []
    js_null_l, cmi_null_l = [], []
    js_exc_l, cmi_exc_l = [], []

    for l in range(n_layers):
        top1_l = top1_all[l]
        counts = _build_exact_pos_counts(top1_l, reg_all, mode_indices, num_routed)
        js_r, cmi_r = _js_cmi_from_exact_counts(counts, min_mode_cnt=min_mode_cnt)

        perm_rng = np.random.default_rng(20260 + l * 100 + len(mode_indices))
        p_js_list, p_cmi_list = [], []
        for _ in range(n_perm):
            order = np.argsort(perm_rng.random(top1_l.shape), axis=0)
            top1_perm = np.take_along_axis(top1_l, order, axis=0)
            p_counts = _build_exact_pos_counts(top1_perm, reg_all, mode_indices, num_routed)
            pj, pc = _js_cmi_from_exact_counts(p_counts, min_mode_cnt=min_mode_cnt)
            p_js_list.append(pj)
            p_cmi_list.append(pc)

        js_n = float(np.mean(p_js_list))
        cmi_n = float(np.mean(p_cmi_list))
        js_raw_l.append(round(js_r, 5))
        cmi_raw_l.append(round(cmi_r, 5))
        js_null_l.append(round(js_n, 5))
        cmi_null_l.append(round(cmi_n, 5))
        js_exc_l.append(round(js_r - js_n, 5))
        cmi_exc_l.append(round(cmi_r - cmi_n, 5))

    return {
        "js_raw_per_layer": js_raw_l,
        "cmi_raw_per_layer": cmi_raw_l,
        "js_null_per_layer": js_null_l,
        "cmi_null_per_layer": cmi_null_l,
        "js_excess_per_layer": js_exc_l,
        "cmi_excess_per_layer": cmi_exc_l,
        "mean_js_raw": round(float(np.mean(js_raw_l)), 5),
        "mean_cmi_raw": round(float(np.mean(cmi_raw_l)), 5),
        "mean_js_null": round(float(np.mean(js_null_l)), 5),
        "mean_cmi_null": round(float(np.mean(cmi_null_l)), 5),
        "mean_js_excess": round(float(np.mean(js_exc_l)), 5),
        "mean_cmi_excess": round(float(np.mean(cmi_exc_l)), 5),
    }


def compute_dynamic_specialization_metrics(
    top1_all: np.ndarray,       # [n_layers, N_seq, N]
    reg_all: np.ndarray,        # [N_seq, N]
    sel_mode_head: np.ndarray,  # [n_layers, 3, R]
    ent_mode: np.ndarray,       # [n_layers, 3]
    num_routed: int,
    n_perm: int = 5,
) -> Dict:
    """
    精确位置条件化动态专精诊断：
      - all_modes (TXT / PER / RET)
      - txt_vs_per (词表子集重叠：PER 32..95 ⊂ TXT 0..255，排除独立词表查表嫌疑)
    """
    res_all = _compute_exact_subset_with_perm_null(
        top1_all, reg_all, (MODE_TXT, MODE_PER, MODE_RET), num_routed, n_perm=n_perm
    )
    res_tp = _compute_exact_subset_with_perm_null(
        top1_all, reg_all, (MODE_TXT, MODE_PER), num_routed, n_perm=n_perm
    )
    return {
        "regime_routing_freq": np.round(sel_mode_head, 4).tolist(),
        "regime_norm_entropy": np.round(ent_mode, 4).tolist(),
        "exact_all": res_all,
        "exact_txt_per": res_tp,
        "mean_exact_js_div": res_all["mean_js_raw"],
        "mean_exact_cmi_bits": res_all["mean_cmi_raw"],
        "mean_exact_js_excess": res_all["mean_js_excess"],
        "mean_exact_cmi_excess": res_all["mean_cmi_excess"],
        "mean_txt_per_exact_js_div": res_tp["mean_js_raw"],
        "mean_txt_per_exact_cmi_bits": res_tp["mean_cmi_raw"],
        "mean_txt_per_exact_js_excess": res_tp["mean_js_excess"],
        "mean_txt_per_exact_cmi_excess": res_tp["mean_cmi_excess"],
    }


def compute_pos_regime_mi(pos_bin_mode: np.ndarray, mode_indices: Tuple[int, ...]) -> float:
    """计算粗位置分桶与模式标签的互信息 I(PosBin; Regime) (bits)，量化位置–模式解耦程度。"""
    sub = pos_bin_mode[:, list(mode_indices)].astype(np.float64)
    tot = sub.sum()
    if tot < 1.0:
        return 0.0
    p = sub / tot
    p_b = p.sum(axis=1, keepdims=True)
    p_m = p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = p > 1e-12
        mi = float(np.where(valid, p * np.log2(np.where(valid, p / np.maximum(p_b * p_m, 1e-12), 1.0)), 0.0).sum())
    return mi


def compute_global_cos_sim(g_state: Optional[torch.Tensor]) -> Optional[float]:
    if g_state is None:
        return None
    g_use = g_state[:, 1:, :, :] if g_state.size(1) > 1 else g_state
    g_norm = F.normalize(g_use.float(), dim=-1)
    sim_mat = torch.matmul(g_norm, g_norm.transpose(-2, -1))
    G = sim_mat.size(-1)
    off_diag = ~torch.eye(G, dtype=torch.bool, device=sim_mat.device)
    return round(sim_mat[..., off_diag].mean().item(), 4)


# =========================================================
# 7. 四项全量自检（数据/泄露/独立性 + 非零输入 alpha + S3 精确零值 + 严格因果）
# =========================================================
def run_verify_all(seq_len: int = 16384, period: int = 129, min_recall_dist: int = 256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [1/4] Data Generator: Zero-Leakage, Stride Alignment & Mode Coverage (seq_len={seq_len}, period={period}) ===")
    assert (period - 1) % 64 == 0, f"period-1 ({period - 1}) 应为 64 的倍数以保证跨步头 s=4/8/16/64 一跳直达"
    tr, _, _ = prepare_byte_corpus("synthetic_demo", "data")
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    n_check_batches = 8
    mode_counts = np.zeros(3, dtype=np.int64)
    n_bins = 16
    pos_bin_mode = np.zeros((n_bins, 3), dtype=np.int64)
    min_dists, mean_dists = [], []
    per_stride_checked, ret_leak_checked = 0, 0

    for bi_batch in range(n_check_batches):
        x, y, reg, st = generate_multimode_batch(
            tr, 4, seq_len, rng, torch.device("cpu"), period=period, min_recall_dist=min_recall_dist
        )
        x_np, y_np, reg_np = x.numpy(), y.numpy(), reg.numpy()

        # 硬校验 0：断言每个 batch 三模式齐全，且检索距离记录非空
        for m_id, m_name in ((MODE_TXT, "TXT"), (MODE_PER, "PER"), (MODE_RET, "RET")):
            assert int((reg_np == m_id).sum()) > 0, f"Batch {bi_batch} 缺少 {m_name} 监督样本！"
        assert st["ret_count"] > 0 and not math.isnan(st["min_ret_dist"]), f"Batch {bi_batch} RET 距离统计为空！"
        min_dists.append(st["min_ret_dist"])
        mean_dists.append(st["mean_ret_dist"])

        # 硬校验 1：每个被监督 PER 位置严格满足 y[t] == x[t - (period - 1)]
        b_p, t_p = np.nonzero(reg_np == MODE_PER)
        assert np.all(t_p >= period - 1), "PER 监督位置早于周期偏移"
        assert np.all(y_np[b_p, t_p] == x_np[b_p, t_p - (period - 1)]), "PER 预测目标未对齐 x[t - (period - 1)]!"
        per_stride_checked += len(t_p)

        # 硬校验 2：扫描原始张量 x，任意 RET 查询键在过去 min_recall_dist 内零出现
        b_r, t_r = np.nonzero(reg_np == MODE_RET)
        for bi, ti in zip(b_r, t_r):
            q_tok = x_np[bi, ti]
            win_start = max(0, int(ti) - min_recall_dist)
            assert q_tok not in x_np[bi, win_start:ti], f"检测到 RET 窗口泄露: b={bi}, t={ti}, tok={q_tok}"
            ret_leak_checked += 1

        for m in range(3):
            mode_counts[m] += (reg_np == m).sum()
        bin_sz = seq_len // n_bins
        for pb in range(n_bins):
            sub = reg_np[:, pb * bin_sz : (pb + 1) * bin_sz]
            for m in range(3):
                pos_bin_mode[pb, m] += (sub == m).sum()

    gen_ms = (time.perf_counter() - t0) / n_check_batches * 1000.0
    tot_sup = mode_counts.sum()
    assert len(min_dists) > 0 and min(min_dists) >= min_recall_dist, "Retrieval distance violated!"
    mi_pos_all = compute_pos_regime_mi(pos_bin_mode, (MODE_TXT, MODE_PER, MODE_RET))
    mi_pos_tp = compute_pos_regime_mi(pos_bin_mode, (MODE_TXT, MODE_PER))

    print(f"  Batch gen speed (B=4, N={seq_len}): {gen_ms:.2f} ms/batch")
    print(f"  All {n_check_batches} batches have TXT/PER/RET present -> PASS")
    print(f"  Supervised share: TXT={mode_counts[0]/tot_sup*100:.1f}% | PER={mode_counts[1]/tot_sup*100:.1f}% | RET={mode_counts[2]/tot_sup*100:.1f}%")
    print(f"  PER exact stride-(period-1={period-1}) match checked: {per_stride_checked:,} tokens -> PASS")
    print(f"  RET zero-window-leakage checked: {ret_leak_checked:,} queries | min_dist={min(min_dists):.0f}, mean_dist={np.mean(mean_dists):.0f} -> PASS")
    print(f"  Empirical I(PosBin_16; Regime): 3-mode={mi_pos_all:.4f} bits | TXT vs PER={mi_pos_tp:.4f} bits (精确位置条件化将消除残余位置混杂)")

    print("\n=== [2/4] Non-Zero Input Alpha Amplitude Alignment Check (Target: H1=1.0, Routed_Sum=7.0) ===")
    rand_x = torch.randn(2, 16, 256)
    for v in ("MoSH_full", "S3_static_pos"):
        m = MultiModeMoSHLM(v, seq_len=1024, top_k=4, route_scale=8.0).eval()
        attn = m.blocks[0].attn
        with torch.no_grad():
            if v == "S3_static_pos":
                a = F.softmax(attn.pos_alpha[:16].float(), dim=-1) * 8.0
                max_err = max((a[:, 0] - 1.0).abs().max().item(), (a[:, 1] - 7.0).abs().max().item())
            else:
                assert attn.alpha_net.weight.abs().max().item() == 0.0, "alpha_net.weight 未清零!"
                a = F.softmax(attn.alpha_net(rand_x).float(), dim=-1) * 8.0
                max_err = max((a[..., 0] - 1.0).abs().max().item(), (a[..., 1] - 7.0).abs().max().item())
        assert max_err < 1e-5, f"Alpha init mismatch for {v}: max_err={max_err}"
        print(f"  {v:<18} | non-zero input max_err={max_err:.2e} (H1=1.0, Routed_Sum=7.0) | router_params={m.router_param_count():,} | PASS")

    print("\n=== [3/4] Exact-Position Null Check on S3_static_pos (Must Be Strictly 0.0) ===")
    null_len = min(max(seq_len, 1024), 4096)
    m_s3 = MultiModeMoSHLM("S3_static_pos", seq_len=null_len, top_k=4, route_scale=8.0).to(device).eval()
    use_amp, amp_dtype, _ = get_amp_dtype(device)
    s3_ev = evaluate_multimode(
        m_s3, tr, null_len, batch_size=4, eval_batches=4, device=device,
        use_amp=use_amp, amp_dtype=amp_dtype, loss_mode="balanced",
        period=period, min_recall_dist=min_recall_dist, n_perm=3,
    )
    dd = s3_ev["dynamic_diag"]
    for k in (
        "mean_exact_js_div", "mean_exact_cmi_bits", "mean_exact_js_excess", "mean_exact_cmi_excess",
        "mean_txt_per_exact_js_div", "mean_txt_per_exact_cmi_bits",
    ):
        assert abs(dd[k]) < 1e-9, f"S3_static_pos exact-pos metric {k} != 0: {dd[k]}"
    print(f"  S3_static_pos (N={null_len}) | exact_JS={dd['mean_exact_js_div']:.5f} | exact_CMI={dd['mean_exact_cmi_bits']:.5f} | TP_JS={dd['mean_txt_per_exact_js_div']:.5f} | PASS")
    del m_s3

    print(f"\n=== [4/4] Strict Causality Check Across All 7 Variants (device={device}, seq_len=256) ===")
    check_len, cut = 256, 97
    variants = ["B1_dense", "B5_no_routing", "MoSH_no_routing", "B4_random_route", "S3_static_pos", "B5_no_global", "MoSH_full"]
    for v in variants:
        torch.manual_seed(0)
        m = MultiModeMoSHLM(v, seq_len=check_len, top_k=4, route_scale=8.0).to(device).eval()
        x1 = torch.randint(0, VOCAB_SIZE, (2, check_len), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 73) % VOCAB_SIZE
        with torch.no_grad():
            torch.manual_seed(123)
            o1, _, _, _ = m(x1)
            torch.manual_seed(123)
            o2, _, _, _ = m(x2)
        db = (o1[:, :cut] - o2[:, :cut]).abs().max().item()
        da = (o1[:, cut:] - o2[:, cut:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3, f"Causality failed for {v}: db={db}"
        print(f"  {v:<18} | diff[:{cut}]={db:.2e} (需为 0) | diff[{cut}:]={da:.2e} | PASS")
    print("\nALL 4 MULTIMODE VERIFICATION CHECKS PASSED!\n")


def run_quick_bench(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    print(f"=== L4 Quick Speed & VRAM Bench (device={device}, dtype={amp_dtype}, PyTorch {torch.__version__}) ===")
    print(f"seq_len={args.seq_len}, batch={args.batch_size}x{args.grad_accum} (tokens/step={args.batch_size*args.grad_accum*args.seq_len})\n")

    variants = ["B1_dense", "B5_no_routing", "MoSH_no_routing", "S3_static_pos", "B5_no_global", "MoSH_full"]
    b1_ms = None
    print(f"{'Variant':<18} {'Params(M)':>9} {'Router(K)':>10} {'ms/step':>10} {'vs B1':>8} {'tok/s':>11} {'Peak(MB)':>10}")
    print("-" * 86)
    for var in variants:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model = MultiModeMoSHLM(
            var, seq_len=args.seq_len, router_type=args.router_type,
            top_k=args.top_k, route_scale=args.route_scale, num_global=args.num_global,
        ).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        r_params_k = model.router_param_count() / 1e3
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = make_grad_scaler(use_scaler)
        x = torch.randint(0, VOCAB_SIZE, (args.batch_size, args.seq_len), device=device)
        y = torch.randint(0, VOCAB_SIZE, (args.batch_size, args.seq_len), device=device)
        reg = torch.randint(0, 3, (args.batch_size, args.seq_len), device=device, dtype=torch.int8)

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                with get_autocast_ctx(use_amp, amp_dtype):
                    logits, aux, _, _ = model(x)
                    ce, _ = compute_multimode_loss(logits, y, reg, args.loss_mode)
                    loss = (ce + args.aux_weight * aux) / args.grad_accum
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
                    logits, aux, _, _ = model(x)
                    ce, _ = compute_multimode_loss(logits, y, reg, args.loss_mode)
                    loss = (ce + args.aux_weight * aux) / args.grad_accum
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
        print(f"{var:<18} {params_m:>9.3f} {r_params_k:>9.1f}K {ms:>10.1f} {ms/b1_ms*100:>7.1f}% {tok_s:>11,.0f} {peak_mb:>10.1f}", flush=True)
        del model, opt, x, y, reg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =========================================================
# 8. 评估与训练主循环（严格 token 加权指标 + 精确位置诊断 + Checkpoint）
# =========================================================
@torch.no_grad()
def evaluate_multimode(
    model: MultiModeMoSHLM, corpus: np.ndarray, seq_len: int, batch_size: int,
    eval_batches: int, device: torch.device, use_amp: bool, amp_dtype: torch.dtype,
    loss_mode: str, period: int = 129, min_recall_dist: int = 256, n_perm: int = 5,
) -> Dict:
    model.eval()
    rng = np.random.default_rng(2026)

    loss_num = {"txt": 0.0, "per": 0.0, "ret": 0.0}
    correct_num = {"txt": 0, "per": 0, "ret": 0}
    tok_cnt = {"txt": 0, "per": 0, "ret": 0}
    cos_sims = []

    has_router = any(b.attn.use_routing for b in model.blocks)
    n_layers = len(model.blocks)
    num_routed = model.blocks[0].attn.num_routed
    sel_sum = np.zeros((n_layers, 3, num_routed), dtype=np.float64)
    ent_sum = np.zeros((n_layers, 3), dtype=np.float64)
    mode_tok_cnt = np.zeros((n_layers, 3), dtype=np.float64)

    reg_chunks = []
    top1_chunks = [[] for _ in range(n_layers)]

    for _ in range(eval_batches):
        x, y, reg, _ = generate_multimode_batch(
            corpus, batch_size, seq_len, rng, device, period=period, min_recall_dist=min_recall_dist
        )
        with get_autocast_ctx(use_amp, amp_dtype):
            logits, _, diags, g_state = model(x, return_diag=has_router)
            _, m = compute_multimode_loss(logits, y, reg, loss_mode)

        for name in ("txt", "per", "ret"):
            loss_num[name] += m[f"{name}_loss_sum"]
            correct_num[name] += m[f"{name}_correct"]
            tok_cnt[name] += m[f"{name}_cnt"]

        cs = compute_global_cos_sim(g_state)
        if cs is not None:
            cos_sims.append(cs)

        if has_router and diags:
            reg_np = reg.cpu().numpy()  # [B, N] int8
            reg_chunks.append(reg_np)
            for l, d_info in enumerate(diags):
                sel_np = d_info["sel_bin"].cpu().numpy()
                top1_np = d_info["top1_idx"].cpu().numpy()
                ent_np = d_info["norm_ent"].cpu().numpy()
                top1_chunks[l].append(top1_np)
                for mode_id in (0, 1, 2):
                    mask = (reg_np == mode_id)
                    cnt = int(mask.sum())
                    if cnt == 0:
                        continue
                    sel_sum[l, mode_id] += sel_np[mask].sum(axis=0)
                    ent_sum[l, mode_id] += ent_np[mask].sum()
                    mode_tok_cnt[l, mode_id] += cnt

    txt_loss = loss_num["txt"] / max(1, tok_cnt["txt"])
    per_loss = loss_num["per"] / max(1, tok_cnt["per"])
    ret_loss = loss_num["ret"] / max(1, tok_cnt["ret"])
    balanced_loss = (txt_loss + per_loss + ret_loss) / 3.0
    per_acc = correct_num["per"] / max(1, tok_cnt["per"]) * 100.0
    ret_acc = correct_num["ret"] / max(1, tok_cnt["ret"]) * 100.0

    dyn_diag = None
    if has_router and reg_chunks:
        reg_all = np.concatenate(reg_chunks, axis=0)  # [N_seq, N]
        top1_all = np.stack([np.concatenate(top1_chunks[l], axis=0) for l in range(n_layers)], axis=0)  # [L, N_seq, N]
        sel_avg = sel_sum / np.maximum(mode_tok_cnt[:, :, None], 1.0)
        ent_avg = ent_sum / np.maximum(mode_tok_cnt, 1.0)
        dyn_diag = compute_dynamic_specialization_metrics(
            top1_all, reg_all, sel_avg, ent_avg, num_routed=num_routed, n_perm=n_perm
        )

    model.train()
    return {
        "balanced_loss": round(balanced_loss, 4),
        "txt_bpc": round(txt_loss / math.log(2.0), 4),
        "per_loss": round(per_loss, 4),
        "per_acc": round(per_acc, 2),
        "ret_loss": round(ret_loss, 4),
        "ret_acc": round(ret_acc, 2),
        "h8_cos_sim": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
        "dynamic_diag": dyn_diag,
    }


def make_run_key(r: Dict) -> Tuple:
    return (
        str(r["variant"]),
        int(r["seed"]),
        int(r["seq_len"]),
        int(r["period"]),
        int(r["min_recall_dist"]),
        int(r["cfg_top_k"]),
        float(r["route_scale"]),
        float(r["aux_weight"]),
        str(r["router_type"]),
        str(r["loss_mode"]),
        int(r["steps"]),
        str(r["dataset"]),
    )


def train_one_run(variant: str, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)

    model = MultiModeMoSHLM(
        variant=variant, seq_len=args.seq_len, router_type=args.router_type,
        top_k=args.top_k, route_scale=args.route_scale, num_global=args.num_global,
        rope_base=args.rope_base,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    router_params = model.router_param_count()
    active_heads = 8 if variant in ("B1_dense", "B5_no_routing", "MoSH_no_routing") else (
        args.top_k + (1 if model.blocks[0].attn.has_shared_h1 else 0)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    warmup_steps = min(200, max(10, args.steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, args.steps - warmup_steps))),
    )
    scaler = make_grad_scaler(use_scaler)

    val_curve = []
    t0 = time.perf_counter()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y, reg, _ = generate_multimode_batch(
                train_arr, args.batch_size, args.seq_len, rng, device,
                period=args.period, min_recall_dist=args.min_recall_dist,
            )
            with get_autocast_ctx(use_amp, amp_dtype):
                logits, aux, _, _ = model(x)
                ce, _ = compute_multimode_loss(logits, y, reg, args.loss_mode)
                loss = (ce + args.aux_weight * aux) / args.grad_accum
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % args.log_interval == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            vr = evaluate_multimode(
                model, val_arr, args.seq_len, args.batch_size, args.eval_batches,
                device, use_amp, amp_dtype, args.loss_mode,
                period=args.period, min_recall_dist=args.min_recall_dist, n_perm=3,
            )
            if vr["dynamic_diag"]:
                dd = vr["dynamic_diag"]
                js_str = (
                    f" | exJS={dd['mean_exact_js_div']:.4f}(+{dd['mean_exact_js_excess']:.4f})"
                    f" exCMI={dd['mean_exact_cmi_bits']:.4f}b(+{dd['mean_exact_cmi_excess']:.4f})"
                    f" | TP_exCMI={dd['mean_txt_per_exact_cmi_bits']:.4f}b(+{dd['mean_txt_per_exact_cmi_excess']:.4f})"
                )
            else:
                js_str = ""
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            print(
                f"[{variant} | s={seed} | N={args.seq_len}] step {step}/{args.steps} "
                f"| TXT_BPC={vr['txt_bpc']:.4f} | PER={vr['per_acc']:5.1f}% | RET={vr['ret_acc']:5.1f}%"
                f"{js_str} | {tok_s:,.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )
            val_curve.append({
                "step": step,
                "txt_bpc": vr["txt_bpc"],
                "per_acc": vr["per_acc"],
                "ret_acc": vr["ret_acc"],
                "balanced_loss": vr["balanced_loss"],
            })

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    final_val = evaluate_multimode(
        model, val_arr, args.seq_len, args.batch_size, args.eval_batches * 2,
        device, use_amp, amp_dtype, args.loss_mode,
        period=args.period, min_recall_dist=args.min_recall_dist, n_perm=args.n_perm,
    )
    final_test = evaluate_multimode(
        model, test_arr, args.seq_len, args.batch_size, args.eval_batches * 2,
        device, use_amp, amp_dtype, args.loss_mode,
        period=args.period, min_recall_dist=args.min_recall_dist, n_perm=args.n_perm,
    )

    ckpt_path = ""
    if not args.no_save_ckpt:
        ckpt_dir = os.path.join(args.out_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"ckpt_{variant}_s{seed}_N{args.seq_len}.pt")
        torch.save(
            {
                "variant": variant,
                "seed": seed,
                "args": vars(args),
                "state_dict": model.state_dict(),
                "val_metrics": {k: v for k, v in final_val.items() if k != "dynamic_diag"},
            },
            ckpt_path,
        )

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dd = final_val["dynamic_diag"]
    return {
        "variant": variant,
        "dataset": args.dataset,
        "seq_len": args.seq_len,
        "period": args.period,
        "min_recall_dist": args.min_recall_dist,
        "seed": seed,
        "steps": args.steps,
        "cfg_top_k": args.top_k,
        "active_heads": f"{active_heads}/8 ({active_heads/8*100:.1f}%)",
        "route_scale": args.route_scale,
        "aux_weight": args.aux_weight,
        "router_type": args.router_type,
        "loss_mode": args.loss_mode,
        "params_M": round(num_params / 1e6, 3),
        "router_params_K": round(router_params / 1e3, 2),
        "val_balanced_loss": final_val["balanced_loss"],
        "val_txt_bpc": final_val["txt_bpc"],
        "val_per_acc": final_val["per_acc"],
        "val_ret_acc": final_val["ret_acc"],
        "test_txt_bpc": final_test["txt_bpc"],
        "test_per_acc": final_test["per_acc"],
        "test_ret_acc": final_test["ret_acc"],
        "mean_exact_js_div": dd["mean_exact_js_div"] if dd else 0.0,
        "mean_exact_cmi_bits": dd["mean_exact_cmi_bits"] if dd else 0.0,
        "mean_exact_js_excess": dd["mean_exact_js_excess"] if dd else 0.0,
        "mean_exact_cmi_excess": dd["mean_exact_cmi_excess"] if dd else 0.0,
        "mean_txt_per_exact_js_div": dd["mean_txt_per_exact_js_div"] if dd else 0.0,
        "mean_txt_per_exact_cmi_bits": dd["mean_txt_per_exact_cmi_bits"] if dd else 0.0,
        "mean_txt_per_exact_js_excess": dd["mean_txt_per_exact_js_excess"] if dd else 0.0,
        "mean_txt_per_exact_cmi_excess": dd["mean_txt_per_exact_cmi_excess"] if dd else 0.0,
        "ms_per_step": round(train_time / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * tokens_per_step) / max(train_time, 1e-6), 1),
        "peak_mem_MB": round(peak_mb, 1),
        "h8_cos_sim": final_val["h8_cos_sim"],
        "ckpt_path": ckpt_path,
        "dynamic_diag": dd,
        "val_curve": val_curve,
    }


def print_summary_and_deltas(all_results: List[Dict], args):
    cur = [
        r for r in all_results
        if r.get("seq_len") == args.seq_len
        and r.get("period") == args.period
        and r.get("min_recall_dist") == args.min_recall_dist
        and r.get("dataset") == args.dataset
    ]
    if not cur:
        return
    print("\n================ 汇总结果（当前配置均值） ================")
    print(f"{'Variant':<17} {'n':>2} {'Active':<11} {'Rtr(K)':>7} {'BalLoss':>8} {'TXT_BPC':>8} {'PER%':>6} {'RET%':>6} {'exCMI_exc':>10} {'TP_CMI_exc':>11} {'ms/st':>7}")
    print("-" * 106)
    by_var = {}
    for var in args.groups:
        sub = [r for r in cur if r["variant"] == var]
        if not sub:
            continue
        by_var[var] = sub
        mean = lambda k: float(np.mean([r[k] for r in sub]))
        print(
            f"{var:<17} {len(sub):>2} {sub[0]['active_heads']:<11} {sub[0]['router_params_K']:>6.1f}K "
            f"{mean('val_balanced_loss'):>8.4f} {mean('val_txt_bpc'):>8.4f} {mean('val_per_acc'):>6.2f} {mean('val_ret_acc'):>6.2f} "
            f"{mean('mean_exact_cmi_excess'):>10.5f} {mean('mean_txt_per_exact_cmi_excess'):>11.5f} {mean('ms_per_step'):>7.1f}"
        )

    if "MoSH_full" in by_var and "S3_static_pos" in by_var:
        m_sub, s_sub = by_var["MoSH_full"], by_var["S3_static_pos"]
        diff = lambda k: float(np.mean([r[k] for r in m_sub]) - np.mean([r[k] for r in s_sub]))
        print("\n--- 核心对照差值：MoSH_full − S3_static_pos ---")
        print(
            f"  ΔBalLoss = {diff('val_balanced_loss'):+.4f} (负好) | ΔTXT_BPC = {diff('val_txt_bpc'):+.4f} (负好) "
            f"| ΔPER_Acc = {diff('val_per_acc'):+.2f}% (正好) | ΔRET_Acc = {diff('val_ret_acc'):+.2f}% (正好)"
        )
        print(
            f"  Δexact_JS_exc = {diff('mean_exact_js_excess'):+.5f} | Δexact_CMI_exc = {diff('mean_exact_cmi_excess'):+.5f} bits "
            f"| ΔTP_JS_exc = {diff('mean_txt_per_exact_js_excess'):+.5f} | ΔTP_CMI_exc = {diff('mean_txt_per_exact_cmi_excess'):+.5f} bits"
        )
    print("=" * 106)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true")
    parser.add_argument("--quick_bench", action="store_true")
    parser.add_argument("--bench_iters", type=int, default=10)
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=16384, help="L4 推荐 16384（可设 4096/8192/16384/32768）")
    parser.add_argument("--period", type=int, default=129, help="PER 周期长度（默认 129 => 偏移 128，被 s=4/8/16/64 整除）")
    parser.add_argument("--min_recall_dist", type=int, default=256, help="RET 距最近一次出现的最小间隔（>=256 杜绝窗口作弊）")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "linear"])
    parser.add_argument("--top_k", type=int, default=4, help="路由头激活数（B5_no_global=4/8=50%, MoSH_full=H1+4/7=5/8=62.5%）")
    parser.add_argument("--route_scale", type=float, default=8.0, help="幅值对齐缩放因子（默认 8.0）")
    parser.add_argument("--aux_weight", type=float, default=0.001, help="温和负载均衡权重")
    parser.add_argument("--num_global", type=int, default=8, help="H8 因果全局槽位数")
    parser.add_argument("--rope_base", type=float, default=100000.0)
    parser.add_argument("--loss_mode", type=str, default="balanced", choices=["balanced", "token_avg"])
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--eval_batches", type=int, default=12)
    parser.add_argument("--n_perm", type=int, default=5, help="最终评估位置内置换检验次数")
    parser.add_argument("--no_save_ckpt", action="store_true", help="跳过保存 checkpoint")
    parser.add_argument(
        "--groups", type=str, nargs="+",
        default=["B1_dense", "B5_no_routing", "MoSH_no_routing", "S3_static_pos", "MoSH_full"],
        help="可选：B1_dense B5_no_routing MoSH_no_routing B4_random_route S3_static_pos B5_no_global MoSH_full",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    assert args.seq_len % 64 == 0 and args.seq_len >= 1024, "--seq_len 必须是 >=1024 且为 64 的整数倍"

    if args.verify_all:
        run_verify_all(args.seq_len, period=args.period, min_recall_dist=args.min_recall_dist)
        return
    if args.quick_bench:
        run_verify_all(min(args.seq_len, 4096), period=args.period, min_recall_dist=args.min_recall_dist)
        run_quick_bench(args)
        return

    if args.out_dir is None:
        args.out_dir = f"mosh_multimode_{args.dataset}_seq{args.seq_len}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, _ = get_amp_dtype(device)
    print(
        f"Device: {device} | AMP: {amp_dtype} | seq_len={args.seq_len} | period={args.period} "
        f"| min_dist={args.min_recall_dist} | batch={args.batch_size}x{args.grad_accum} "
        f"| top_k={args.top_k} | scale={args.route_scale} | aux={args.aux_weight}\n",
        flush=True,
    )

    run_verify_all(min(args.seq_len, 4096), period=args.period, min_recall_dist=args.min_recall_dist)
    train_arr, val_arr, test_arr = prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_multimode.csv")
    json_path = os.path.join(args.out_dir, "results_multimode_details.json")
    all_results, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        for r in all_results:
            if "cfg_top_k" in r and "dataset" in r:
                done_keys.add(make_run_key(r))
        print(f"[resume] 识别到 {len(done_keys)} 组同配置已完成记录。\n", flush=True)

    csv_fields = [
        "variant", "dataset", "seq_len", "period", "min_recall_dist", "seed", "steps",
        "cfg_top_k", "active_heads", "route_scale", "aux_weight", "router_type", "loss_mode",
        "params_M", "router_params_K",
        "val_balanced_loss", "val_txt_bpc", "val_per_acc", "val_ret_acc",
        "test_txt_bpc", "test_per_acc", "test_ret_acc",
        "mean_exact_js_div", "mean_exact_cmi_bits", "mean_exact_js_excess", "mean_exact_cmi_excess",
        "mean_txt_per_exact_js_div", "mean_txt_per_exact_cmi_bits", "mean_txt_per_exact_js_excess", "mean_txt_per_exact_cmi_excess",
        "ms_per_step", "tokens_per_sec", "peak_mem_MB", "h8_cos_sim", "ckpt_path",
    ]

    for var in args.groups:
        for seed in args.seeds:
            cur_key = (
                var, int(seed), int(args.seq_len), int(args.period), int(args.min_recall_dist),
                int(args.top_k), float(args.route_scale), float(args.aux_weight),
                str(args.router_type), str(args.loss_mode), int(args.steps), str(args.dataset),
            )
            if cur_key in done_keys:
                continue
            res = train_one_run(var, seed, train_arr, val_arr, test_arr, args, device)
            all_results.append(res)
            done_keys.add(cur_key)
            print(
                f"==> DONE {var} (s={seed}): BalLoss={res['val_balanced_loss']} | TXT_BPC={res['val_txt_bpc']}, "
                f"PER={res['val_per_acc']}%, RET={res['val_ret_acc']}% | "
                f"exJS={res['mean_exact_js_div']}(+{res['mean_exact_js_excess']}), "
                f"exCMI={res['mean_exact_cmi_bits']}b(+{res['mean_exact_cmi_excess']}), "
                f"TP_exCMI={res['mean_txt_per_exact_cmi_bits']}b(+{res['mean_txt_per_exact_cmi_excess']}) | "
                f"{res['ms_per_step']} ms/step, Peak={res['peak_mem_MB']} MB\n",
                flush=True,
            )
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=csv_fields)
                w.writeheader()
                for r in all_results:
                    w.writerow({k: r.get(k, "") for k in csv_fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    print_summary_and_deltas(all_results, args)
    print(f"全部多模式混合实验完成！结果已保存至：{csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
