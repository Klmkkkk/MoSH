#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B2 实验脚本 v2：RET 难度校准版 16K 多模式混合基准（审阅修复版，段首明确指示周期）

相对 v1 的全部审阅修复（P0 / P1 / P2）：
  1. [P0-1 多周期 PER 段首明确指示周期，彻底消除首次重复首字节歧义]
       - 词表分配独立段首标记：129 -> 257 (<PER_129>)，193 -> 261 (<PER_193>)，257 -> 262 (<PER_257>)，
         321 -> 263 (<PER_321>)，额外自定义周期自动映射至 552..559（与字节/特殊符/Key/Val 严格无冲突）。
       - 模型从段首即可确定性知晓当前周期 P，首次重复第 0 字节完全可预测且对齐 64 的倍数步幅。
  2. [P0-2 精确位置 JS/CMI 改为三对等权宏平均 + 独立 RET 专项诊断]
       - 精确位置 JS 改为对 (TXT, PER)、(TXT, RET)、(PER, RET) 三对各自求有效位置均值后再取等权宏平均，
         避免占比 0.7% 的 RET 被占比 99% 的 (TXT, PER) 淹没。
       - 同一次位置内置换中同步输出：
           * `exact_all`（三模式宏观净 JS、净 CMI 及三对各自净 JS）；
           * `exact_txt_per`（词表重叠子集 TXT vs PER 净 JS/CMI）；
           * `exact_ret_vs_nonret`（精确位置 RET vs 非RET 二分类净 JS/CMI）；
           * `binned16_ret_vs_nonret`（16 桶高覆盖度 RET vs 非RET 净 JS/CMI，精确位置置换下 S3 净增量亦严格为 0）。
       - 置换循环合并为单次 bincount，相比 v1 额外输出更多指标的同时置换耗时反降约 50%。
  3. [P1 探针转全量防混杂 / 防覆盖 / 完整超参键]
       - `make_run_key` 与 `print_calib_verdict` 统一覆盖全部超参（补齐 `num_global / rope_base / batch_size / grad_accum`），
         同目录先跑 1500 步探针再跑 3000 步全量绝不混算均值、绝不误跳过。
       - Checkpoint 文件名追加 `st{steps}_k{num_keys}_d{min}-{max}_tk{top_k}_{cfg_hash8}`，杜绝静默覆盖。
  4. [P2 性能优化与边界防护]
       - `final_test` 跳过无用诊断收集与置换检验（`compute_diag=False`），并在 CSV 补齐 `test_balanced_loss / test_weighted_loss`。
       - 若 32K 或自定义高密度情景触发 256 Key 池重洗，打印一次性警告日志。

Colab L4 (24GB, BF16) 推荐执行顺序：
  # 1) 全量硬自检（独立周期段首 + 零窗口泄露 + 唯一可解性 + P0-1 + alpha对齐 + S3=0 + 严格因果，约 5 秒）
  python run_multimode_b2_ret_calib_v2.py --verify_all --preset medium --seq_len 16384

  # 2) 第一步探针测试（medium 预设 1500 步、3 组核心对照 × seed 0，L4 约 12~15 分钟）
  python run_multimode_b2_ret_calib_v2.py --dataset enwik8 --preset medium --seq_len 16384 --steps 1500 \
      --batch_size 4 --grad_accum 1 --log_interval 300 --eval_batches 8 --n_perm 5 \
      --groups B1_dense S3_static_pos MoSH_full --seeds 0 --out_dir b2_probe_medium_16k

  # 3) 若 medium 探针的 RET 落在甜点带，扩展到全 5 组 × 2 种子正式实验（3000 步）：
  python run_multimode_b2_ret_calib_v2.py --dataset enwik8 --preset medium --seq_len 16384 --steps 3000 \
      --batch_size 4 --grad_accum 1 --top_k 4 --route_scale 8.0 --aux_weight 0.001 --n_perm 20 \
      --groups B1_dense B5_no_routing MoSH_no_routing S3_static_pos MoSH_full --seeds 0 1 \
      --out_dir b2_full_medium_16k
"""

import argparse
import contextlib
import csv
import gc
import hashlib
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
# 0. 词表与预设定义（总词表 576，对齐 64 倍数利于 Tensor Core）
# =========================================================
VOCAB_SIZE = 576
TOK_TXT = 256      # 局部语言建模段起始符
TOK_PER = 257      # 兼容默认：PER 周期 129 段起始符 (<PER_129>)
TOK_MEM = 258      # 长距记忆写入块起始符
TOK_RECALL = 259   # 长距多查询召回段起始符
TOK_SEP = 260      # 通用分隔符
# 独立多周期段首映射（彻底消除多周期首次重复首字节歧义）
CANONICAL_PER_TOKENS: Dict[int, int] = {
    129: 257,      # <PER_129> (lag=128)
    193: 261,      # <PER_193> (lag=192)
    257: 262,      # <PER_257> (lag=256)
    321: 263,      # <PER_321> (lag=320)
}
EXTRA_PER_TOKEN_SLOTS: Tuple[int, ...] = (552, 553, 554, 555, 556, 557, 558, 559)

KEY_START = 264    # 256 个专用 Key token: 264..519（支撑整条 16K 序列全局唯一无冲突）
KEY_POOL_SIZE = 256
VAL_START = 520    # 32 个专用 Value token: 520..551
VAL_POOL_SIZE = 32

MODE_TXT = 0
MODE_PER = 1
MODE_RET = 2
MODE_OTHER = -1

_KEY_POOL_WARNED = False

PRESETS = {
    "easy": {
        "num_keys": 4,
        "num_vals": 8,
        "min_recall_dist": 256,
        "max_recall_dist": 768,
        "per_periods": [129],
        "loss_weights": [1.0, 0.25, 2.0],
    },
    "medium": {
        "num_keys": 6,
        "num_vals": 8,
        "min_recall_dist": 256,
        "max_recall_dist": 1536,
        "per_periods": [129, 193],
        "loss_weights": [1.0, 0.3, 1.5],
    },
    "hard": {
        "num_keys": 8,
        "num_vals": 16,
        "min_recall_dist": 512,
        "max_recall_dist": 2560,
        "per_periods": [129, 193, 257],
        "loss_weights": [1.0, 0.3, 1.5],
    },
}


def build_per_token_map(per_periods: Tuple[int, ...]) -> Dict[int, int]:
    """为每个 PER 周期分配唯一且不与字节/特殊符/Key/Val 冲突的段首 token ID。"""
    mapping: Dict[int, int] = {}
    extra_idx = 0
    for p in sorted(set(int(x) for x in per_periods)):
        if p in CANONICAL_PER_TOKENS:
            tok_id = CANONICAL_PER_TOKENS[p]
        else:
            if extra_idx >= len(EXTRA_PER_TOKEN_SLOTS):
                raise ValueError(
                    f"自定义 PER 周期种类过多，最多额外支持 {len(EXTRA_PER_TOKEN_SLOTS)} 种非标准周期。"
                )
            tok_id = EXTRA_PER_TOKEN_SLOTS[extra_idx]
            extra_idx += 1
        assert tok_id < VOCAB_SIZE and tok_id not in (TOK_TXT, TOK_MEM, TOK_RECALL, TOK_SEP)
        assert not (KEY_START <= tok_id < KEY_START + KEY_POOL_SIZE)
        assert not (VAL_START <= tok_id < VAL_START + VAL_POOL_SIZE)
        mapping[p] = tok_id
    return mapping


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
# 2. 情景式无冲突多模式序列生成器（独立多周期段首 + 精确距离窗 + 全局唯一 Key）
# =========================================================
def _fill_txt_per_span(
    seq_row: np.ndarray,
    mode_row: np.ndarray,
    per_period_row: Optional[np.ndarray],
    per_start_row: Optional[np.ndarray],
    pos: int,
    target_len: int,
    seq_len: int,
    corpus: np.ndarray,
    rng: np.random.Generator,
    per_periods: Tuple[int, ...],
    per_tok_map: Dict[int, int],
    per_prob: float = 0.42,
    force_per_once: bool = False,
    force_txt_once: bool = False,
) -> Tuple[int, bool, bool]:
    """用随机交错的 TXT 与 PER（段首明确指示周期）段落精确填满 [pos, pos + target_len)。"""
    end_pos = min(len(seq_row), pos + target_len)
    corpus_len = len(corpus)
    did_txt, did_per = False, False
    min_per_len = 1 + 2 * min(per_periods)

    while pos < end_pos:
        rem = end_pos - pos
        if rem <= 2:
            seq_row[pos:end_pos] = TOK_SEP
            pos = end_pos
            break

        valid_ps = [p for p in per_periods if (1 + 2 * p) <= rem]
        need_per_now = (force_per_once and not did_per and len(valid_ps) > 0)
        need_txt_now = (force_txt_once and not did_txt and not need_per_now)

        if valid_ps and (need_per_now or (not need_txt_now and rng.random() < per_prob)):
            p_cur = int(valid_ps[int(rng.integers(0, len(valid_ps)))])
            max_reps = (rem - 1) // p_cur
            n_reps = 2 if max_reps == 2 else int(rng.integers(2, min(4, max_reps + 1)))
            template = rng.integers(32, 96, size=p_cur, dtype=np.int64)
            seg_start_pos = pos
            # 段首使用该周期专属标记 <PER_P>，彻底消除多周期首次重复首字节歧义
            seq_row[pos] = per_tok_map[p_cur]
            cur = pos + 1
            for rep_i in range(n_reps):
                seq_row[cur : cur + p_cur] = template
                if rep_i >= 1:
                    s_start = cur - 1
                    s_end = min(seq_len, cur + p_cur - 1)
                    if s_end > s_start:
                        mode_row[s_start:s_end] = MODE_PER
                        if per_period_row is not None:
                            per_period_row[s_start:s_end] = p_cur
                        if per_start_row is not None:
                            per_start_row[s_start:s_end] = seg_start_pos
                        did_per = True
                cur += p_cur
            pos = cur
        else:
            max_txt_cap = rem - 1
            if force_per_once and not did_per and (rem - min_per_len) >= 32:
                max_txt_cap = min(max_txt_cap, rem - min_per_len - 1)
            if max_txt_cap < 2:
                seq_row[pos:end_pos] = TOK_SEP
                pos = end_pos
                break
            hi = min(max_txt_cap, 384)
            lo = min(hi, 96)
            seg_len = hi if rem <= 160 else int(rng.integers(lo, hi + 1))
            c_start = int(rng.integers(0, corpus_len - seg_len))
            seq_row[pos] = TOK_TXT
            seq_row[pos + 1 : pos + 1 + seg_len] = corpus[c_start : c_start + seg_len]
            s_start = pos + 1
            s_end = min(seq_len, pos + seg_len)
            if s_end > s_start:
                mode_row[s_start:s_end] = MODE_TXT
                did_txt = True
            pos = pos + 1 + seg_len

    return pos, did_txt, did_per


def generate_episodic_multimode_batch(
    corpus: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    num_keys: int = 6,
    num_vals: int = 8,
    min_recall_dist: int = 256,
    max_recall_dist: int = 1536,
    per_periods: Tuple[int, ...] = (129, 193),
    return_per_meta: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """
    构造 [B, seq_len] 情景式无冲突多模式混合序列：
      每个情景 = <MEM>(num_keys对唯一KV) + TXT/PER随机干扰段(长 D_gap) + <RECALL>(无放回查询全部 num_keys) + 随机情景间隔。
      严格保证每个 RET 查询的写入距离 ∈ [min_recall_dist, max_recall_dist]，且窗口 [t-min_recall_dist, t) 零泄露；
      每个 PER 段落以对应周期的专属 token (<PER_P>) 开头，彻底消除多周期首次重复首字节歧义。
    """
    global _KEY_POOL_WARNED
    assert seq_len >= 1024, f"seq_len ({seq_len}) 需 >= 1024"
    assert 2 <= num_keys <= 32 and 2 <= num_vals <= VAL_POOL_SIZE
    assert min_recall_dist >= 128 and max_recall_dist >= min_recall_dist + 4 * num_keys + 32

    per_tok_map = build_per_token_map(per_periods)
    L_full = seq_len + 1
    seq_arr = np.full((batch_size, L_full), TOK_SEP, dtype=np.int64)
    mode_arr = np.full((batch_size, seq_len), MODE_OTHER, dtype=np.int8)
    per_period_arr = np.zeros((batch_size, seq_len), dtype=np.int16) if return_per_meta else None
    per_start_arr = np.full((batch_size, seq_len), -1, dtype=np.int32) if return_per_meta else None

    all_ret_dists: List[int] = []
    mem_block_len = 1 + 2 * num_keys
    rec_block_len = 1 + 2 * num_keys
    gap_lo = min_recall_dist
    gap_hi = max(gap_lo + 16, max_recall_dist - 4 * num_keys)
    min_episode_len = mem_block_len + gap_lo + rec_block_len
    key_pool_exhaustions = 0

    for b in range(batch_size):
        key_pool = rng.permutation(KEY_POOL_SIZE).tolist()
        pool_ptr = 0
        has_txt, has_per, has_ret = False, False, False

        max_init = min(640, max(0, seq_len - min_episode_len - 32))
        init_prefix = int(rng.integers(0, max_init + 1)) if max_init > 0 else 0
        pos = 0
        if init_prefix > 0:
            pos, dt, dp = _fill_txt_per_span(
                seq_arr[b], mode_arr[b],
                per_period_arr[b] if return_per_meta else None,
                per_start_arr[b] if return_per_meta else None,
                pos, init_prefix, seq_len, corpus, rng, per_periods, per_tok_map,
            )
            has_txt = has_txt or dt
            has_per = has_per or dp

        while (L_full - pos) >= min_episode_len:
            if pool_ptr + num_keys > KEY_POOL_SIZE:
                key_pool_exhaustions += 1
                if not _KEY_POOL_WARNED:
                    print(
                        f"[WARN] 单条序列消耗 Key 超过 KEY_POOL_SIZE={KEY_POOL_SIZE}，触发 Key 池重洗"
                        f"（seq_len={seq_len}, K={num_keys}, dist=[{min_recall_dist},{max_recall_dist}]），"
                        f"跨情景可能出现 Key 复用。",
                        flush=True,
                    )
                    _KEY_POOL_WARNED = True
                key_pool = rng.permutation(KEY_POOL_SIZE).tolist()
                pool_ptr = 0
            ep_keys = key_pool[pool_ptr : pool_ptr + num_keys]
            pool_ptr += num_keys
            ep_vals = rng.integers(VAL_START, VAL_START + num_vals, size=num_keys)

            seq_arr[b, pos] = TOK_MEM
            cur = pos + 1
            wpos_map: Dict[int, int] = {}
            val_map: Dict[int, int] = {}
            for ki, vi in zip(ep_keys, ep_vals):
                seq_arr[b, cur] = KEY_START + int(ki)
                seq_arr[b, cur + 1] = int(vi)
                wpos_map[int(ki)] = cur + 1
                val_map[int(ki)] = int(vi)
                cur += 2
            pos = cur

            rem_for_gap = (L_full - pos) - rec_block_len
            hi_eff = min(gap_hi, rem_for_gap)
            d_gap = gap_lo if hi_eff <= gap_lo else int(rng.integers(gap_lo, hi_eff + 1))

            need_per = (not has_per) and (d_gap >= 1 + 2 * min(per_periods))
            need_txt = (not has_txt)
            pos, dt, dp = _fill_txt_per_span(
                seq_arr[b], mode_arr[b],
                per_period_arr[b] if return_per_meta else None,
                per_start_arr[b] if return_per_meta else None,
                pos, d_gap, seq_len, corpus, rng, per_periods, per_tok_map,
                force_per_once=need_per, force_txt_once=need_txt,
            )
            has_txt = has_txt or dt
            has_per = has_per or dp

            q_order = rng.permutation(ep_keys)
            seq_arr[b, pos] = TOK_RECALL
            cur = pos + 1
            for ki in q_order:
                ki = int(ki)
                seq_arr[b, cur] = KEY_START + ki
                seq_arr[b, cur + 1] = val_map[ki]
                if cur < seq_len:
                    mode_arr[b, cur] = MODE_RET
                    all_ret_dists.append(cur - wpos_map[ki])
                    has_ret = True
                cur += 2
            pos = cur

            rem_after = L_full - pos
            if rem_after > min_episode_len:
                spacer = int(rng.integers(0, min(321, rem_after - min_episode_len + 1)))
                if spacer >= 16:
                    pos, dt, dp = _fill_txt_per_span(
                        seq_arr[b], mode_arr[b],
                        per_period_arr[b] if return_per_meta else None,
                        per_start_arr[b] if return_per_meta else None,
                        pos, spacer, seq_len, corpus, rng, per_periods, per_tok_map,
                    )
                    has_txt = has_txt or dt
                    has_per = has_per or dp

        if pos < L_full:
            pos, dt, dp = _fill_txt_per_span(
                seq_arr[b], mode_arr[b],
                per_period_arr[b] if return_per_meta else None,
                per_start_arr[b] if return_per_meta else None,
                pos, L_full - pos, seq_len, corpus, rng, per_periods, per_tok_map,
                force_per_once=(not has_per), force_txt_once=(not has_txt),
            )
            has_txt = has_txt or dt
            has_per = has_per or dp

    x_np = seq_arr[:, :-1]
    y_np = seq_arr[:, 1:].copy()
    y_np[mode_arr == MODE_OTHER] = -100

    x = torch.from_numpy(x_np).to(device, non_blocking=True)
    y = torch.from_numpy(y_np).to(device, non_blocking=True)
    regime = torch.from_numpy(mode_arr).to(device, non_blocking=True)

    stats: Dict = {
        "ret_count": len(all_ret_dists),
        "min_ret_dist": float(min(all_ret_dists)) if all_ret_dists else float("nan"),
        "mean_ret_dist": float(np.mean(all_ret_dists)) if all_ret_dists else float("nan"),
        "max_ret_dist": float(max(all_ret_dists)) if all_ret_dists else float("nan"),
        "key_pool_exhaustions": key_pool_exhaustions,
    }
    if return_per_meta:
        stats["per_period_arr"] = per_period_arr
        stats["per_start_arr"] = per_start_arr
        stats["per_tok_map"] = per_tok_map
    return x, y, regime, stats


# =========================================================
# 3. RoPE 与高效稀疏算子（含 inference_mode 隔离修复）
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
    """强制在 inference_mode(False) 下创建缓存掩码，避免污染 autograd。"""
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
# 4. 支持 7 种变体的 RoPE + MoSH 多模式模型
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
        if not self.has_shared_h1 or self.random_routing:
            return
        init_bias = [0.0, math.log(float(self.num_routed))]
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
        q_raw, k_raw, v = qkv.unbind(dim=2)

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
                        "sel_bin": sel_bin.detach(),
                        "top1_idx": topk_idx[:, :, 0].to(torch.int8).detach(),
                        "norm_ent": ent.detach(),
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
# 5. 加权均衡损失与精确位置条件化动态专精指标（宏平均 JS + RET 专项诊断）
# =========================================================
def compute_multimode_loss(
    logits: torch.Tensor, y: torch.Tensor, regime: torch.Tensor,
    loss_weights: Tuple[float, float, float] = (1.0, 0.3, 1.5),
):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_y = y.reshape(-1)
    flat_reg = regime.reshape(-1)

    per_tok_loss = F.cross_entropy(flat_logits, flat_y, ignore_index=-100, reduction="none")
    preds = flat_logits.argmax(dim=-1)

    metrics = {}
    w_sum = 0.0
    loss_weighted = flat_logits.new_tensor(0.0)

    for m_id, name, w_m in ((MODE_TXT, "txt", loss_weights[0]), (MODE_PER, "per", loss_weights[1]), (MODE_RET, "ret", loss_weights[2])):
        mask = (flat_reg == m_id)
        cnt = int(mask.sum().item())
        if cnt > 0:
            m_loss_sum = per_tok_loss[mask].sum()
            m_loss = m_loss_sum / cnt
            m_correct = int((preds[mask] == flat_y[mask]).sum().item())
            loss_weighted = loss_weighted + w_m * m_loss
            w_sum += w_m
            metrics[f"{name}_loss_sum"] = float(m_loss_sum.item())
            metrics[f"{name}_correct"] = m_correct
            metrics[f"{name}_cnt"] = cnt
        else:
            metrics[f"{name}_loss_sum"] = 0.0
            metrics[f"{name}_correct"] = 0
            metrics[f"{name}_cnt"] = 0

    ce_loss = loss_weighted / max(w_sum, 1e-9)
    return ce_loss, metrics


def _build_exact_pos_counts_3mode(top1_l: np.ndarray, reg_all: np.ndarray, num_routed: int) -> np.ndarray:
    """一次性构建 [N, 3, num_routed] 精确位置计数张量，供全部子集/分桶指标复用。"""
    N = top1_l.shape[1]
    counts = np.zeros((N, 3, num_routed), dtype=np.float64)
    for mi, m_val in enumerate((MODE_TXT, MODE_PER, MODE_RET)):
        seq_ids, pos_ids = np.nonzero(reg_all == m_val)
        if len(pos_ids) == 0:
            continue
        h_ids = top1_l[seq_ids, pos_ids].astype(np.int64)
        flat = pos_ids.astype(np.int64) * num_routed + h_ids
        counts[:, mi, :] = np.bincount(flat, minlength=N * num_routed).reshape(N, num_routed)
    return counts


def _cmi_from_counts(counts: np.ndarray) -> float:
    """counts: [K_pos, M, R] -> I(Head ; Mode | Pos) (bits)."""
    n_t = counts.sum(axis=(1, 2))
    tot_n = n_t.sum()
    if tot_n < 1.0:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        p_mh = counts / np.maximum(n_t[:, None, None], 1.0)
        p_m = p_mh.sum(axis=2, keepdims=True)
        p_h = p_mh.sum(axis=1, keepdims=True)
        valid = p_mh > 1e-12
        ratio = np.where(valid, p_mh / np.maximum(p_m * p_h, 1e-12), 1.0)
        mi_t = np.where(valid, p_mh * np.log2(ratio), 0.0).sum(axis=(1, 2))
        return float((mi_t * n_t).sum() / tot_n)


def _pair_js_from_counts(counts: np.ndarray, i: int, j: int, min_mode_cnt: int = 3) -> Tuple[float, int]:
    """计算第 i 与第 j 个模式在所有达标位置上的平均 JS 散度及有效位置数。"""
    mode_cnt = counts.sum(axis=2)
    ok = (mode_cnt[:, i] >= min_mode_cnt) & (mode_cnt[:, j] >= min_mode_cnt)
    n_ok = int(ok.sum())
    if n_ok == 0:
        return float("nan"), 0
    with np.errstate(divide="ignore", invalid="ignore"):
        p = counts[ok, i, :] / mode_cnt[ok, i : i + 1]
        q = counts[ok, j, :] / mode_cnt[ok, j : j + 1]
        m = 0.5 * (p + q)
        vp, vq = (p > 1e-12), (q > 1e-12)
        kl_pm = np.where(vp, p * np.log2(np.where(vp, p / np.maximum(m, 1e-12), 1.0)), 0.0).sum(axis=1)
        kl_qm = np.where(vq, q * np.log2(np.where(vq, q / np.maximum(m, 1e-12), 1.0)), 0.0).sum(axis=1)
        return float(0.5 * (kl_pm + kl_qm).mean()), n_ok


def _eval_all_metrics_from_3mode_counts(counts3: np.ndarray, min_mode_cnt: int = 3, n_bins: int = 16) -> Dict[str, float]:
    """从单次构建的 [N, 3, R] 精确位置计数派生全部 4 套指标（零额外 bincount）。"""
    # 1) 全三模式精确位置：三对等权宏平均 JS + CMI + 各对明细
    cmi_all = _cmi_from_counts(counts3)
    js_tp, n_tp = _pair_js_from_counts(counts3, 0, 1, min_mode_cnt=min_mode_cnt)
    js_tr, n_tr = _pair_js_from_counts(counts3, 0, 2, min_mode_cnt=min_mode_cnt)
    js_pr, n_pr = _pair_js_from_counts(counts3, 1, 2, min_mode_cnt=min_mode_cnt)
    valid_pair_js = [v for v in (js_tp, js_tr, js_pr) if not math.isnan(v)]
    macro_js_all = float(np.mean(valid_pair_js)) if valid_pair_js else 0.0

    # 2) TXT vs PER 精确位置（词表重叠子集）
    counts_tp = counts3[:, [0, 1], :]
    cmi_tp = _cmi_from_counts(counts_tp)

    # 3) RET vs Non-RET 精确位置（二分类，直接量化 RET 切头）
    counts_ret_bin = np.stack([counts3[:, 0, :] + counts3[:, 1, :], counts3[:, 2, :]], axis=1)  # [N, 2, R]
    cmi_ret_ex = _cmi_from_counts(counts_ret_bin)
    js_ret_ex, n_ret_ex = _pair_js_from_counts(counts_ret_bin, 0, 1, min_mode_cnt=min_mode_cnt)

    # 4) RET vs Non-RET 16 桶高覆盖补充（对精确位置计数聚合至 16 桶；在精确位置内置换下 S3 净增量严格为 0）
    N = counts3.shape[0]
    if N >= n_bins and N % n_bins == 0:
        b_ret = counts_ret_bin.reshape(n_bins, N // n_bins, 2, -1).sum(axis=1)
    else:
        b_edges = np.linspace(0, N, n_bins + 1, dtype=int)
        b_ret = np.stack([counts_ret_bin[b_edges[i] : b_edges[i + 1]].sum(axis=0) for i in range(n_bins)], axis=0)
    cmi_ret_b16 = _cmi_from_counts(b_ret)
    js_ret_b16, _ = _pair_js_from_counts(b_ret, 0, 1, min_mode_cnt=min_mode_cnt)

    return {
        "macro_js_all": macro_js_all,
        "cmi_all": cmi_all,
        "js_txt_per": 0.0 if math.isnan(js_tp) else js_tp,
        "js_txt_ret": 0.0 if math.isnan(js_tr) else js_tr,
        "js_per_ret": 0.0 if math.isnan(js_pr) else js_pr,
        "n_valid_txt_per": float(n_tp),
        "n_valid_txt_ret": float(n_tr),
        "n_valid_per_ret": float(n_pr),
        "cmi_txt_per": cmi_tp,
        "js_ret_exact": 0.0 if math.isnan(js_ret_ex) else js_ret_ex,
        "cmi_ret_exact": cmi_ret_ex,
        "n_valid_ret_exact": float(n_ret_ex),
        "js_ret_bin16": 0.0 if math.isnan(js_ret_b16) else js_ret_b16,
        "cmi_ret_bin16": cmi_ret_b16,
    }


def compute_dynamic_specialization_metrics(
    top1_all: np.ndarray, reg_all: np.ndarray, sel_mode_head: np.ndarray,
    ent_mode: np.ndarray, num_routed: int, n_perm: int = 5, min_mode_cnt: int = 3,
) -> Dict:
    """
    单次精确位置置换循环同步产出：
      - 全三模式宏平均 JS 与 CMI（含三对明细 TXT-PER / TXT-RET / PER-RET）；
      - TXT vs PER 专项精确位置 JS/CMI；
      - RET vs Non-RET 精确位置 & 16 桶高覆盖度净 JS/CMI。
    """
    n_layers = top1_all.shape[0]
    track_keys = (
        "macro_js_all", "cmi_all", "js_txt_per", "js_txt_ret", "js_per_ret",
        "cmi_txt_per", "js_ret_exact", "cmi_ret_exact", "js_ret_bin16", "cmi_ret_bin16",
    )
    raw_by_l: Dict[str, List[float]] = {k: [] for k in track_keys}
    null_by_l: Dict[str, List[float]] = {k: [] for k in track_keys}
    exc_by_l: Dict[str, List[float]] = {k: [] for k in track_keys}
    valid_pos_counts = {"txt_per": 0, "txt_ret": 0, "per_ret": 0, "ret_exact": 0}

    for l in range(n_layers):
        top1_l = top1_all[l]
        counts3 = _build_exact_pos_counts_3mode(top1_l, reg_all, num_routed)
        raw_m = _eval_all_metrics_from_3mode_counts(counts3, min_mode_cnt=min_mode_cnt)
        if l == 0:
            valid_pos_counts = {
                "txt_per": int(raw_m["n_valid_txt_per"]),
                "txt_ret": int(raw_m["n_valid_txt_ret"]),
                "per_ret": int(raw_m["n_valid_per_ret"]),
                "ret_exact": int(raw_m["n_valid_ret_exact"]),
            }

        perm_acc: Dict[str, List[float]] = {k: [] for k in track_keys}
        if n_perm > 0:
            perm_rng = np.random.default_rng(20260 + l * 100)
            for _ in range(n_perm):
                order = np.argsort(perm_rng.random(top1_l.shape), axis=0)
                top1_perm = np.take_along_axis(top1_l, order, axis=0)
                p_counts3 = _build_exact_pos_counts_3mode(top1_perm, reg_all, num_routed)
                pm = _eval_all_metrics_from_3mode_counts(p_counts3, min_mode_cnt=min_mode_cnt)
                for k in track_keys:
                    perm_acc[k].append(pm[k])

        for k in track_keys:
            r_val = raw_m[k]
            n_val = float(np.mean(perm_acc[k])) if n_perm > 0 else 0.0
            raw_by_l[k].append(round(r_val, 5))
            null_by_l[k].append(round(n_val, 5))
            exc_by_l[k].append(round(r_val - n_val, 5))

    def _pack(js_k: str, cmi_k: str) -> Dict[str, object]:
        return {
            "js_raw_per_layer": raw_by_l[js_k],
            "cmi_raw_per_layer": raw_by_l[cmi_k],
            "js_null_per_layer": null_by_l[js_k],
            "cmi_null_per_layer": null_by_l[cmi_k],
            "js_excess_per_layer": exc_by_l[js_k],
            "cmi_excess_per_layer": exc_by_l[cmi_k],
            "mean_js_raw": round(float(np.mean(raw_by_l[js_k])), 5),
            "mean_cmi_raw": round(float(np.mean(raw_by_l[cmi_k])), 5),
            "mean_js_null": round(float(np.mean(null_by_l[js_k])), 5),
            "mean_cmi_null": round(float(np.mean(null_by_l[cmi_k])), 5),
            "mean_js_excess": round(float(np.mean(exc_by_l[js_k])), 5),
            "mean_cmi_excess": round(float(np.mean(exc_by_l[cmi_k])), 5),
        }

    res_all = _pack("macro_js_all", "cmi_all")
    res_tp = _pack("js_txt_per", "cmi_txt_per")
    res_ret_ex = _pack("js_ret_exact", "cmi_ret_exact")
    res_ret_b16 = _pack("js_ret_bin16", "cmi_ret_bin16")

    return {
        "regime_routing_freq": np.round(sel_mode_head, 4).tolist(),
        "regime_norm_entropy": np.round(ent_mode, 4).tolist(),
        "valid_exact_pos_counts": valid_pos_counts,
        "exact_all_macro": res_all,
        "exact_pairwise_js_excess": {
            "txt_per_per_layer": exc_by_l["js_txt_per"],
            "txt_ret_per_layer": exc_by_l["js_txt_ret"],
            "per_ret_per_layer": exc_by_l["js_per_ret"],
            "mean_txt_per": round(float(np.mean(exc_by_l["js_txt_per"])), 5),
            "mean_txt_ret": round(float(np.mean(exc_by_l["js_txt_ret"])), 5),
            "mean_per_ret": round(float(np.mean(exc_by_l["js_per_ret"])), 5),
        },
        "exact_txt_per": res_tp,
        "exact_ret_vs_nonret": res_ret_ex,
        "binned16_ret_vs_nonret": res_ret_b16,
        # 顶层快捷汇总字段
        "mean_exact_macro_js_div": res_all["mean_js_raw"],
        "mean_exact_cmi_bits": res_all["mean_cmi_raw"],
        "mean_exact_macro_js_excess": res_all["mean_js_excess"],
        "mean_exact_cmi_excess": res_all["mean_cmi_excess"],
        "mean_txt_per_exact_js_excess": res_tp["mean_js_excess"],
        "mean_txt_per_exact_cmi_bits": res_tp["mean_cmi_raw"],
        "mean_txt_per_exact_cmi_excess": res_tp["mean_cmi_excess"],
        "mean_txt_ret_exact_js_excess": round(float(np.mean(exc_by_l["js_txt_ret"])), 5),
        "mean_per_ret_exact_js_excess": round(float(np.mean(exc_by_l["js_per_ret"])), 5),
        "mean_ret_exact_js_excess": res_ret_ex["mean_js_excess"],
        "mean_ret_exact_cmi_excess": res_ret_ex["mean_cmi_excess"],
        "mean_ret_bin16_js_excess": res_ret_b16["mean_js_excess"],
        "mean_ret_bin16_cmi_excess": res_ret_b16["mean_cmi_excess"],
    }


def compute_pos_regime_mi(pos_bin_mode: np.ndarray, mode_indices: Tuple[int, ...]) -> float:
    sub = pos_bin_mode[:, list(mode_indices)].astype(np.float64)
    tot = sub.sum()
    if tot < 1.0:
        return 0.0
    p = sub / tot
    p_b = p.sum(axis=1, keepdims=True)
    p_m = p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = p > 1e-12
        return float(np.where(valid, p * np.log2(np.where(valid, p / np.maximum(p_b * p_m, 1e-12), 1.0)), 0.0).sum())


# =========================================================
# 6. 全量硬自检（独立周期段首 + 零窗口泄露 + 唯一可解性 + P0-1 + S3=0 + 严格因果）
# =========================================================
def run_verify_all(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_periods = tuple(args.per_periods)
    for p in per_periods:
        assert (p - 1) % 64 == 0, f"PER 周期 {p} 减 1 必须为 64 倍数以对齐跨步头"
    per_tok_map = build_per_token_map(per_periods)

    print(
        f"=== [1/5] B2 v2 情景式数据生成器硬校验 (seq_len={args.seq_len}, K={args.num_keys}, V={args.num_vals}, "
        f"dist=[{args.min_recall_dist},{args.max_recall_dist}], per_tok_map={per_tok_map}) ==="
    )
    tr, _, _ = prepare_byte_corpus("synthetic_demo", "data")
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    n_check = 6
    mode_counts = np.zeros(3, dtype=np.int64)
    pos_bin_mode = np.zeros((16, 3), dtype=np.int64)
    min_dists, mean_dists, max_dists = [], [], []
    per_checked, ret_checked = 0, 0
    per_tok_counts = {p: 0 for p in per_periods}

    for bi_b in range(n_check):
        x, y, reg, st = generate_episodic_multimode_batch(
            tr, 4, args.seq_len, rng, torch.device("cpu"),
            num_keys=args.num_keys, num_vals=args.num_vals,
            min_recall_dist=args.min_recall_dist, max_recall_dist=args.max_recall_dist,
            per_periods=per_periods, return_per_meta=True,
        )
        x_np, y_np, reg_np = x.numpy(), y.numpy(), reg.numpy()
        pp_np, ps_np = st["per_period_arr"], st["per_start_arr"]

        for m_id, m_name in ((MODE_TXT, "TXT"), (MODE_PER, "PER"), (MODE_RET, "RET")):
            assert int((reg_np == m_id).sum()) > 0, f"Batch {bi_b} 缺少 {m_name}"
        min_dists.append(st["min_ret_dist"])
        mean_dists.append(st["mean_ret_dist"])
        max_dists.append(st["max_ret_dist"])

        # 硬校验 1：PER 多周期精确步幅对齐 + 段首 token 唯一指示当前周期（零歧义）
        b_p, t_p = np.nonzero(reg_np == MODE_PER)
        p_vals = pp_np[b_p, t_p].astype(np.int64)
        s_pos = ps_np[b_p, t_p].astype(np.int64)
        assert np.all(t_p >= (p_vals - 1))
        assert np.all(y_np[b_p, t_p] == x_np[b_p, t_p - (p_vals - 1)]), "PER 多周期标签未对齐!"
        expected_start_toks = np.array([per_tok_map[int(pv)] for pv in p_vals], dtype=np.int64)
        actual_start_toks = x_np[b_p, s_pos]
        assert np.all(actual_start_toks == expected_start_toks), "PER 段首周期指示符与实际周期不匹配!"
        for pv in per_periods:
            per_tok_counts[pv] += int((p_vals == pv).sum())
        per_checked += len(t_p)

        # 硬校验 2：RET 零窗口泄露 + 精确区间内唯一可解性
        b_r, t_r = np.nonzero(reg_np == MODE_RET)
        for bi, ti in zip(b_r, t_r):
            ti = int(ti)
            q_tok = x_np[bi, ti]
            target_val = y_np[bi, ti]
            assert q_tok not in x_np[bi, max(0, ti - args.min_recall_dist) : ti], f"窗口泄露: b={bi}, t={ti}"
            lo_search = max(0, ti - args.max_recall_dist - 4)
            hi_search = ti - args.min_recall_dist + 2
            hits = np.nonzero(x_np[bi, lo_search:hi_search] == q_tok)[0] + lo_search
            assert len(hits) >= 1, f"RET 查询在目标距离窗内未找到写入源: b={bi}, t={ti}"
            latest_k_pos = int(hits[-1])
            assert x_np[bi, latest_k_pos + 1] == target_val, "RET 写入值与监督标签不一致!"
            ret_checked += 1

        for m in range(3):
            mode_counts[m] += (reg_np == m).sum()
        bin_sz = args.seq_len // 16
        for pb in range(16):
            sub = reg_np[:, pb * bin_sz : (pb + 1) * bin_sz]
            for m in range(3):
                pos_bin_mode[pb, m] += (sub == m).sum()

    gen_ms = (time.perf_counter() - t0) / n_check * 1000.0
    tot_sup = mode_counts.sum()
    mi_3 = compute_pos_regime_mi(pos_bin_mode, (MODE_TXT, MODE_PER, MODE_RET))
    mi_tp = compute_pos_regime_mi(pos_bin_mode, (MODE_TXT, MODE_PER))
    print(f"  Batch gen speed (B=4, N={args.seq_len}): {gen_ms:.2f} ms/batch")
    print(f"  Supervised share: TXT={mode_counts[0]/tot_sup*100:.1f}% | PER={mode_counts[1]/tot_sup*100:.1f}% | RET={mode_counts[2]/tot_sup*100:.2f}% ({ret_checked//(n_check*4):.1f} queries/seq)")
    print(f"  PER explicit-header exact match checked: {per_checked:,} tokens (per_counts={per_tok_counts}) -> PASS")
    print(f"  RET zero-leak & exact-solvable checked: {ret_checked:,} queries | dist=[{min(min_dists):.0f}, mean={np.mean(mean_dists):.0f}, max={max(max_dists):.0f}] -> PASS")
    print(f"  Empirical I(PosBin_16; Regime): 3-mode={mi_3:.5f} bits | TXT vs PER={mi_tp:.5f} bits")

    print("\n=== [2/5] inference_mode 缓存后同进程 autograd backward 安全 ===")
    _CHUNK_MASK_CACHE.clear()
    m_p0 = MultiModeMoSHLM("MoSH_full", seq_len=1024, top_k=4, route_scale=8.0).to(device)
    x_p0 = torch.randint(0, VOCAB_SIZE, (1, 1024), device=device)
    with torch.inference_mode():
        _ = m_p0(x_p0)
    for _, (m0, mr) in _CHUNK_MASK_CACHE.items():
        assert not m0.is_inference() and not mr.is_inference()
    m_p0.train()
    o_p0, aux_p0, _, _ = m_p0(x_p0)
    (o_p0.mean() + 0.001 * aux_p0).backward()
    print("  MoSH_full inference_mode -> autograd backward | PASS")
    del m_p0, x_p0

    print("\n=== [3/5] 非零输入 alpha 初始幅值对齐校验 (H1=1.0, Routed_Sum=7.0) ===")
    rand_x = torch.randn(2, 16, 256)
    for v in ("MoSH_full", "S3_static_pos"):
        m = MultiModeMoSHLM(v, seq_len=1024, top_k=4, route_scale=8.0).eval()
        attn = m.blocks[0].attn
        with torch.no_grad():
            if v == "S3_static_pos":
                a = F.softmax(attn.pos_alpha[:16].float(), dim=-1) * 8.0
                err = max((a[:, 0] - 1.0).abs().max().item(), (a[:, 1] - 7.0).abs().max().item())
            else:
                assert attn.alpha_net.weight.abs().max().item() == 0.0
                a = F.softmax(attn.alpha_net(rand_x).float(), dim=-1) * 8.0
                err = max((a[..., 0] - 1.0).abs().max().item(), (a[..., 1] - 7.0).abs().max().item())
        assert err < 1e-5
        print(f"  {v:<18} | non-zero max_err={err:.2e} | router_params={m.router_param_count():,} | PASS")

    print("\n=== [4/5] 精确位置条件化零基线校验 (S3_static_pos 全部净指标必须严格为 0.0) ===")
    null_len = min(max(args.seq_len, 2048), 4096)
    m_s3 = MultiModeMoSHLM("S3_static_pos", seq_len=null_len, top_k=4, route_scale=8.0).to(device).eval()
    use_amp, amp_dtype, _ = get_amp_dtype(device)
    ev = evaluate_multimode(
        m_s3, tr, null_len, 4, 3, device, use_amp, amp_dtype, args, n_perm=3, compute_diag=True,
    )
    dd = ev["dynamic_diag"]
    zero_check_keys = (
        "mean_exact_macro_js_div", "mean_exact_cmi_bits",
        "mean_exact_macro_js_excess", "mean_exact_cmi_excess",
        "mean_txt_per_exact_js_excess", "mean_txt_per_exact_cmi_bits", "mean_txt_per_exact_cmi_excess",
        "mean_txt_ret_exact_js_excess", "mean_per_ret_exact_js_excess",
        "mean_ret_exact_js_excess", "mean_ret_exact_cmi_excess",
        "mean_ret_bin16_js_excess", "mean_ret_bin16_cmi_excess",
    )
    for k in zero_check_keys:
        assert abs(dd[k]) < 1e-9, f"S3 {k} != 0: {dd[k]}"
    print(
        f"  S3_static_pos (N={null_len}) | macroJS_exc={dd['mean_exact_macro_js_excess']:.5f} "
        f"| exCMI_exc={dd['mean_exact_cmi_excess']:.5f} | retB16_exc={dd['mean_ret_bin16_js_excess']:.5f} | PASS"
    )
    del m_s3

    print(f"\n=== [5/5] 全部 7 种变体严格因果零泄露自检 (device={device}, seq_len=256) ===")
    check_len, cut = 256, 97
    for v in ("B1_dense", "B5_no_routing", "MoSH_no_routing", "B4_random_route", "S3_static_pos", "B5_no_global", "MoSH_full"):
        torch.manual_seed(0)
        m = MultiModeMoSHLM(v, seq_len=check_len, top_k=4, route_scale=8.0).to(device).eval()
        x1 = torch.randint(0, VOCAB_SIZE, (2, check_len), device=device)
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 73) % VOCAB_SIZE
        with torch.no_grad():
            torch.manual_seed(123); o1, _, _, _ = m(x1)
            torch.manual_seed(123); o2, _, _, _ = m(x2)
        db = (o1[:, :cut] - o2[:, :cut]).abs().max().item()
        da = (o1[:, cut:] - o2[:, cut:]).abs().max().item()
        assert db < 1e-5 and da > 1e-3, f"Causality failed for {v}: db={db}"
        print(f"  {v:<18} | diff[:{cut}]={db:.2e} | diff[{cut}:]={da:.2e} | PASS")
    print("\nALL 5 B2 v2 VERIFICATION CHECKS PASSED!\n")


# =========================================================
# 7. 评估、完整超参键、训练主循环与甜点位自动判定
# =========================================================
@torch.no_grad()
def evaluate_multimode(
    model: MultiModeMoSHLM, corpus: np.ndarray, seq_len: int, batch_size: int,
    eval_batches: int, device: torch.device, use_amp: bool, amp_dtype: torch.dtype,
    args, n_perm: int = 5, compute_diag: bool = True,
) -> Dict:
    model.eval()
    rng = np.random.default_rng(2026)
    loss_weights = tuple(args.loss_weights)
    per_periods = tuple(args.per_periods)

    loss_num = {"txt": 0.0, "per": 0.0, "ret": 0.0}
    correct_num = {"txt": 0, "per": 0, "ret": 0}
    tok_cnt = {"txt": 0, "per": 0, "ret": 0}

    has_router = any(b.attn.use_routing for b in model.blocks)
    do_diag = bool(compute_diag and has_router)
    n_layers = len(model.blocks)
    num_routed = model.blocks[0].attn.num_routed
    sel_sum = np.zeros((n_layers, 3, num_routed), dtype=np.float64)
    ent_sum = np.zeros((n_layers, 3), dtype=np.float64)
    mode_tok_cnt = np.zeros((n_layers, 3), dtype=np.float64)
    reg_chunks = []
    top1_chunks = [[] for _ in range(n_layers)]

    for _ in range(eval_batches):
        x, y, reg, _ = generate_episodic_multimode_batch(
            corpus, batch_size, seq_len, rng, device,
            num_keys=args.num_keys, num_vals=args.num_vals,
            min_recall_dist=args.min_recall_dist, max_recall_dist=args.max_recall_dist,
            per_periods=per_periods,
        )
        with get_autocast_ctx(use_amp, amp_dtype):
            logits, _, diags, _ = model(x, return_diag=do_diag)
            _, m = compute_multimode_loss(logits, y, reg, loss_weights)

        for name in ("txt", "per", "ret"):
            loss_num[name] += m[f"{name}_loss_sum"]
            correct_num[name] += m[f"{name}_correct"]
            tok_cnt[name] += m[f"{name}_cnt"]

        if do_diag and diags:
            reg_np = reg.cpu().numpy()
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
    unweighted_bal = (txt_loss + per_loss + ret_loss) / 3.0
    w_tot = sum(loss_weights)
    weighted_loss = (loss_weights[0] * txt_loss + loss_weights[1] * per_loss + loss_weights[2] * ret_loss) / max(w_tot, 1e-9)
    per_acc = correct_num["per"] / max(1, tok_cnt["per"]) * 100.0
    ret_acc = correct_num["ret"] / max(1, tok_cnt["ret"]) * 100.0

    dyn_diag = None
    if do_diag and reg_chunks:
        reg_all = np.concatenate(reg_chunks, axis=0)
        top1_all = np.stack([np.concatenate(top1_chunks[l], axis=0) for l in range(n_layers)], axis=0)
        sel_avg = sel_sum / np.maximum(mode_tok_cnt[:, :, None], 1.0)
        ent_avg = ent_sum / np.maximum(mode_tok_cnt, 1.0)
        dyn_diag = compute_dynamic_specialization_metrics(top1_all, reg_all, sel_avg, ent_avg, num_routed=num_routed, n_perm=n_perm)

    model.train()
    return {
        "weighted_loss": round(weighted_loss, 4),
        "balanced_loss": round(unweighted_bal, 4),
        "txt_bpc": round(txt_loss / math.log(2.0), 4),
        "per_loss": round(per_loss, 4),
        "per_acc": round(per_acc, 2),
        "ret_loss": round(ret_loss, 4),
        "ret_acc": round(ret_acc, 2),
        "dynamic_diag": dyn_diag,
    }


def make_config_key_from_args(args) -> Tuple:
    """不含 (variant, seed) 的完整实验配置键，用于断点匹配、汇总过滤与 checkpoint 哈希。"""
    return (
        str(args.dataset), int(args.seq_len), int(args.steps),
        int(args.batch_size), int(args.grad_accum),
        int(args.num_keys), int(args.num_vals), int(args.min_recall_dist), int(args.max_recall_dist),
        ",".join(str(p) for p in args.per_periods),
        ",".join(str(w) for w in args.loss_weights),
        int(args.top_k), round(float(args.route_scale), 4), round(float(args.aux_weight), 6),
        str(args.router_type), int(args.num_global), round(float(args.rope_base), 2), round(float(args.lr), 8),
    )


def make_config_key_from_record(r: Dict) -> Tuple:
    return (
        str(r["dataset"]), int(r["seq_len"]), int(r["steps"]),
        int(r.get("batch_size", 4)), int(r.get("grad_accum", 1)),
        int(r["num_keys"]), int(r["num_vals"]), int(r["min_recall_dist"]), int(r["max_recall_dist"]),
        str(r["per_periods"]), str(r["loss_weights"]),
        int(r["cfg_top_k"]), round(float(r["route_scale"]), 4), round(float(r["aux_weight"]), 6),
        str(r["router_type"]), int(r.get("num_global", 8)), round(float(r.get("rope_base", 100000.0)), 2),
        round(float(r["lr"]), 8),
    )


def make_run_key(r: Dict) -> Tuple:
    return (str(r["variant"]), int(r["seed"])) + make_config_key_from_record(r)


def make_args_run_key(variant: str, seed: int, args) -> Tuple:
    return (str(variant), int(seed)) + make_config_key_from_args(args)


def make_cfg_short_hash(args) -> str:
    raw = "|".join(str(x) for x in make_config_key_from_args(args)).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:8]


def train_one_run(variant: str, seed: int, train_arr, val_arr, test_arr, args, device) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    loss_weights = tuple(args.loss_weights)
    per_periods = tuple(args.per_periods)

    model = MultiModeMoSHLM(
        variant=variant, seq_len=args.seq_len, router_type=args.router_type,
        top_k=args.top_k, route_scale=args.route_scale, num_global=args.num_global,
        rope_base=args.rope_base,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    router_params = model.router_param_count()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    warmup_steps = min(200, max(10, args.steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, args.steps - warmup_steps))),
    )
    scaler = make_grad_scaler(use_scaler)

    val_curve = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    eval_sec = 0.0
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y, reg, _ = generate_episodic_multimode_batch(
                train_arr, args.batch_size, args.seq_len, rng, device,
                num_keys=args.num_keys, num_vals=args.num_vals,
                min_recall_dist=args.min_recall_dist, max_recall_dist=args.max_recall_dist,
                per_periods=per_periods,
            )
            with get_autocast_ctx(use_amp, amp_dtype):
                logits, aux, _, _ = model(x)
                ce, _ = compute_multimode_loss(logits, y, reg, loss_weights)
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
            te0 = time.perf_counter()
            vr = evaluate_multimode(
                model, val_arr, args.seq_len, args.batch_size, args.eval_batches,
                device, use_amp, amp_dtype, args, n_perm=3, compute_diag=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_sec += time.perf_counter() - te0

            wall_el = time.perf_counter() - t0
            pure_el = max(wall_el - eval_sec, 1e-6)
            js_str = ""
            if vr["dynamic_diag"]:
                dd = vr["dynamic_diag"]
                js_str = (
                    f" | mJS={dd['mean_exact_macro_js_excess']:.4f} "
                    f"exCMI={dd['mean_exact_cmi_excess']:.4f}b "
                    f"retJS16={dd['mean_ret_bin16_js_excess']:.4f}"
                )
            print(
                f"[{variant:<15} | s={seed} | N={args.seq_len}] step {step:4d}/{args.steps} "
                f"| TXT={vr['txt_bpc']:.4f} | PER={vr['per_acc']:5.1f}% | RET={vr['ret_acc']:5.1f}% "
                f"| Bal={vr['balanced_loss']:.4f}{js_str} | pure={pure_el/step*1000:.1f}ms/st",
                flush=True,
            )
            val_curve.append({"step": step, "txt_bpc": vr["txt_bpc"], "per_acc": vr["per_acc"], "ret_acc": vr["ret_acc"], "balanced_loss": vr["balanced_loss"]})

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    pure_train_sec = max(wall_sec - eval_sec, 1e-6)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # final_val 做完整精确位置与置换诊断；final_test 跳过冗余诊断以节省 ~20s CPU 时间
    final_val = evaluate_multimode(
        model, val_arr, args.seq_len, args.batch_size, args.eval_batches * 2,
        device, use_amp, amp_dtype, args, n_perm=args.n_perm, compute_diag=True,
    )
    final_test = evaluate_multimode(
        model, test_arr, args.seq_len, args.batch_size, args.eval_batches * 2,
        device, use_amp, amp_dtype, args, n_perm=0, compute_diag=False,
    )

    ckpt_path = ""
    if not args.no_save_ckpt:
        cdir = os.path.join(args.out_dir, "checkpoints")
        os.makedirs(cdir, exist_ok=True)
        cfg_hash = make_cfg_short_hash(args)
        ckpt_name = (
            f"ckpt_{variant}_s{seed}_N{args.seq_len}_{args.preset}"
            f"_st{args.steps}_k{args.num_keys}_d{args.min_recall_dist}-{args.max_recall_dist}"
            f"_tk{args.top_k}_{cfg_hash}.pt"
        )
        ckpt_path = os.path.join(cdir, ckpt_name)
        torch.save({"variant": variant, "seed": seed, "args": vars(args), "state_dict": model.state_dict()}, ckpt_path)

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dd = final_val["dynamic_diag"]
    return {
        "variant": variant,
        "preset": args.preset,
        "dataset": args.dataset,
        "seq_len": int(args.seq_len),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "num_keys": int(args.num_keys),
        "num_vals": int(args.num_vals),
        "min_recall_dist": int(args.min_recall_dist),
        "max_recall_dist": int(args.max_recall_dist),
        "per_periods": ",".join(str(p) for p in args.per_periods),
        "loss_weights": ",".join(str(w) for w in args.loss_weights),
        "seed": int(seed),
        "steps": int(args.steps),
        "cfg_top_k": int(args.top_k),
        "route_scale": float(args.route_scale),
        "aux_weight": float(args.aux_weight),
        "router_type": args.router_type,
        "num_global": int(args.num_global),
        "rope_base": float(args.rope_base),
        "lr": float(args.lr),
        "params_M": round(num_params / 1e6, 3),
        "router_params_K": round(router_params / 1e3, 2),
        "val_weighted_loss": final_val["weighted_loss"],
        "val_balanced_loss": final_val["balanced_loss"],
        "val_txt_bpc": final_val["txt_bpc"],
        "val_per_acc": final_val["per_acc"],
        "val_ret_acc": final_val["ret_acc"],
        "test_weighted_loss": final_test["weighted_loss"],
        "test_balanced_loss": final_test["balanced_loss"],
        "test_txt_bpc": final_test["txt_bpc"],
        "test_per_acc": final_test["per_acc"],
        "test_ret_acc": final_test["ret_acc"],
        "mean_exact_macro_js_excess": dd["mean_exact_macro_js_excess"] if dd else 0.0,
        "mean_exact_cmi_excess": dd["mean_exact_cmi_excess"] if dd else 0.0,
        "mean_txt_per_exact_js_excess": dd["mean_txt_per_exact_js_excess"] if dd else 0.0,
        "mean_txt_per_exact_cmi_excess": dd["mean_txt_per_exact_cmi_excess"] if dd else 0.0,
        "mean_txt_ret_exact_js_excess": dd["mean_txt_ret_exact_js_excess"] if dd else 0.0,
        "mean_per_ret_exact_js_excess": dd["mean_per_ret_exact_js_excess"] if dd else 0.0,
        "mean_ret_exact_js_excess": dd["mean_ret_exact_js_excess"] if dd else 0.0,
        "mean_ret_exact_cmi_excess": dd["mean_ret_exact_cmi_excess"] if dd else 0.0,
        "mean_ret_bin16_js_excess": dd["mean_ret_bin16_js_excess"] if dd else 0.0,
        "mean_ret_bin16_cmi_excess": dd["mean_ret_bin16_cmi_excess"] if dd else 0.0,
        "ms_per_step": round(pure_train_sec / args.steps * 1000.0, 2),
        "tokens_per_sec": round((args.steps * tokens_per_step) / pure_train_sec, 1),
        "pure_train_sec": round(pure_train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "peak_mem_MB": round(peak_mb, 1),
        "ckpt_path": ckpt_path,
        "dynamic_diag": dd,
        "val_curve": val_curve,
    }


def print_calib_verdict(all_results: List[Dict], args):
    target_cfg = make_config_key_from_args(args)
    cur = [r for r in all_results if make_config_key_from_record(r) == target_cfg]
    if not cur:
        return

    chance = 100.0 / args.num_vals
    print(f"\n================ B2 v2 RET 校准汇总 (preset={args.preset}, steps={args.steps}, RET随机基线={chance:.1f}%) ================")
    print(f"{'Variant':<16} {'n':>2} {'TXT_BPC':>8} {'PER%':>6} {'RET%':>7} {'BalLoss':>8} {'mJS_exc':>8} {'exCMI':>8} {'retJS16':>8} {'ms/st':>7}")
    print("-" * 92)
    ret_means = {}
    for var in dict.fromkeys(args.groups):
        sub = [r for r in cur if r["variant"] == var]
        if not sub:
            continue
        m = lambda k: float(np.mean([r[k] for r in sub]))
        ret_means[var] = m("val_ret_acc")
        print(
            f"{var:<16} {len(sub):>2} {m('val_txt_bpc'):>8.4f} {m('val_per_acc'):>6.2f} {m('val_ret_acc'):>7.2f} "
            f"{m('val_balanced_loss'):>8.4f} {m('mean_exact_macro_js_excess'):>8.4f} {m('mean_exact_cmi_excess'):>8.4f} "
            f"{m('mean_ret_bin16_js_excess'):>8.4f} {m('ms_per_step'):>7.1f}"
        )

    if ret_means:
        best_ret = max(ret_means.values())
        worst_ret = min(ret_means.values())
        spread = best_ret - worst_ret
        print("\n--- RET 校准甜点位自动诊断 ---")
        if best_ret < 45.0:
            verdict = "TOO_HARD (尚未充分学会) -> 建议改用 --preset easy 或延长 --steps 至 3000~4500"
        elif worst_ret > 94.0:
            verdict = "TOO_EASY (全员饱和) -> 建议改用 --preset hard（增大 num_keys / max_recall_dist）"
        else:
            verdict = f"SWEET_SPOT (有效可区分带! RET范围 {worst_ret:.1f}%~{best_ret:.1f}%, 跨变体极差 {spread:.1f}pp) -> 可直接扩跑全 5 组×2 种子！"
        print(f"  Verdict: {verdict}")
    print("=" * 92)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify_all", action="store_true")
    parser.add_argument("--preset", type=str, default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=16384)
    parser.add_argument("--num_keys", type=int, default=None)
    parser.add_argument("--num_vals", type=int, default=None)
    parser.add_argument("--min_recall_dist", type=int, default=None)
    parser.add_argument("--max_recall_dist", type=int, default=None)
    parser.add_argument("--per_periods", type=int, nargs="+", default=None)
    parser.add_argument("--loss_weights", type=float, nargs=3, default=None, help="TXT PER RET 三模式损失权重")

    parser.add_argument("--steps", type=int, default=1500, help="探针测试建议 1500；正式全量建议 3000")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--router_type", type=str, default="mlp64", choices=["mlp64", "linear"])
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--route_scale", type=float, default=8.0)
    parser.add_argument("--aux_weight", type=float, default=0.001)
    parser.add_argument("--num_global", type=int, default=8)
    parser.add_argument("--rope_base", type=float, default=100000.0)
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--eval_batches", type=int, default=8)
    parser.add_argument("--n_perm", type=int, default=5)
    parser.add_argument("--no_save_ckpt", action="store_true")
    parser.add_argument(
        "--groups", type=str, nargs="+",
        default=["B1_dense", "S3_static_pos", "MoSH_full"],
        help="探针默认 3 组；全量可设为 B1_dense B5_no_routing MoSH_no_routing S3_static_pos MoSH_full",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    for k, v in cfg.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    assert args.seq_len % 64 == 0 and args.seq_len >= 1024

    if args.verify_all:
        run_verify_all(args)
        return

    if args.out_dir is None:
        args.out_dir = f"b2_multimode_v2_{args.preset}_{args.dataset}_seq{args.seq_len}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, _ = get_amp_dtype(device)
    per_tok_map = build_per_token_map(tuple(args.per_periods))
    print(
        f"Device: {device} | AMP: {amp_dtype} | preset={args.preset} | N={args.seq_len} "
        f"| K={args.num_keys}, V={args.num_vals}, dist=[{args.min_recall_dist},{args.max_recall_dist}] "
        f"| per_tok_map={per_tok_map} | loss_w={args.loss_weights}\n",
        flush=True,
    )

    run_verify_all(args)
    train_arr, val_arr, test_arr = prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

    csv_path = os.path.join(args.out_dir, "results_b2_multimode.csv")
    json_path = os.path.join(args.out_dir, "results_b2_multimode_details.json")
    all_results, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        done_keys = {make_run_key(r) for r in all_results}
        print(f"[resume] 识别到 {len(done_keys)} 组历史完成记录。\n", flush=True)

    csv_fields = [
        "variant", "preset", "dataset", "seq_len", "batch_size", "grad_accum",
        "num_keys", "num_vals", "min_recall_dist", "max_recall_dist", "per_periods", "loss_weights",
        "seed", "steps", "cfg_top_k", "route_scale", "aux_weight", "router_type", "num_global", "rope_base", "lr",
        "params_M", "router_params_K",
        "val_weighted_loss", "val_balanced_loss", "val_txt_bpc", "val_per_acc", "val_ret_acc",
        "test_weighted_loss", "test_balanced_loss", "test_txt_bpc", "test_per_acc", "test_ret_acc",
        "mean_exact_macro_js_excess", "mean_exact_cmi_excess",
        "mean_txt_per_exact_js_excess", "mean_txt_per_exact_cmi_excess",
        "mean_txt_ret_exact_js_excess", "mean_per_ret_exact_js_excess",
        "mean_ret_exact_js_excess", "mean_ret_exact_cmi_excess",
        "mean_ret_bin16_js_excess", "mean_ret_bin16_cmi_excess",
        "ms_per_step", "tokens_per_sec", "pure_train_sec", "eval_sec", "peak_mem_MB", "ckpt_path",
    ]

    for var in args.groups:
        for seed in args.seeds:
            cur_key = make_args_run_key(var, seed, args)
            if cur_key in done_keys:
                continue
            res = train_one_run(var, seed, train_arr, val_arr, test_arr, args, device)
            all_results.append(res)
            done_keys.add(cur_key)
            print(
                f"==> DONE {var} (s={seed}): TXT={res['val_txt_bpc']}, PER={res['val_per_acc']}%, "
                f"RET={res['val_ret_acc']}%, Bal={res['val_balanced_loss']}, "
                f"mJS_exc={res['mean_exact_macro_js_excess']}, exCMI_exc={res['mean_exact_cmi_excess']}b, "
                f"retJS16={res['mean_ret_bin16_js_excess']}, pure={res['ms_per_step']} ms/st\n",
                flush=True,
            )
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=csv_fields)
                w.writeheader()
                for r in all_results:
                    w.writerow({k: r.get(k, "") for k in csv_fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    print_calib_verdict(all_results, args)
    print(f"结果已保存至: {csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
