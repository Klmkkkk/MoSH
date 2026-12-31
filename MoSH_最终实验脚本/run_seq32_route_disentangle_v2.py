#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
seq32 关联召回路由剥离对照与全序列逐位置一致性诊断脚本（v2 审阅修订版）
对应论文 4.2.2 / 4.2.3 节封口实验（与原 2.666M MoSH_full 同参数量重实现；对比请以同脚本 MoSH_full 为基线）

包含 5 组同脚本对照：
  1. MoSH_full                : 内容+位置完整因子分解门控路由 (2,665,996 参数 ≈ 2.666M)
  2. S1b_freeze_query_only    : 仅冻结末位 query(t=31) 为 L4 重训 seed=42(98.8%) 诊断的等权 Top-2 (0.5/0.5)；
                                非 query(0..30) 保留内容路由，alpha 可学；aux_loss 仅在非 query 位计算
  3. S1c_freeze_nonquery_only : 对称对照——仅保留末位 query(t=31) 内容路由与 alpha；
                                非 query(0..30) 固定 7 头均匀平均 (1/7) 且 alpha 固定 0.5/0.5；
                                aux_loss 默认仅在 query 位计算（--s1c_aux_mode 可选 query_only / full / none）
  4. S3_pos_mlp               : 同参数量纯位置路由 (2,665,996 参数)——严格屏蔽内容 x，
                                仅将 LayerNorm(pos_vec) 送入同款因子分解路由 + alpha_net
  5. S3_pos_mlp_warmstart     : 几乎等参纯位置路由 (+896 参数 = 4层×224 -> 2,666,892 参数)——在 S3_pos_mlp 基础上，
                                仅对 t=31 的 L4 seed=42 诊断 Top-2 初始化可学习热启动偏置 (+5.0)

时间预算参考（Colab T4, 8000 步, batch_size=32）：
  - 单组单种子约 10~12 分钟；
  - 5 组 × 1 种子 (推荐先跑 seed 42 冒烟)：约 50~60 分钟；
  - 5 组 × 3 种子 (seeds 42 0 1 完整)：约 2.5~3 小时（每完成一组实时落盘，断点续跑键覆盖完整超参）。

推荐执行命令：
  # 1) 全量自检（校验 legacy/std02 初始化、精确参数量断言、S1b/S1c 冻结常数断言、S3 零内容依赖断言，约 2 秒）
  python run_seq32_route_disentangle_v2.py --verify

  # 2) 单种子快速摸底（推荐先跑 seed=42，约 50~60 分钟）
  python run_seq32_route_disentangle_v2.py --init legacy --s1c_aux_mode query_only --seeds 42

  # 3) 完整 5 组 × 3 种子封口对照（同目录自动续跑已完成项）
  python run_seq32_route_disentangle_v2.py --init legacy --s1c_aux_mode query_only --seeds 42 0 1

  # 4) 如需补充 S1c 全 token aux 对照（按 s1c_aux_mode 自动区分 done_key，不会误跳过）：
  python run_seq32_route_disentangle_v2.py --init legacy --s1c_aux_mode full --groups S1c_freeze_nonquery_only --seeds 42 0 1
"""

import argparse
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


# =========================================================
# 0. 任务与表 4-2 诊断常量
# =========================================================
SEQ_LEN = 32
NUM_KV_PAIRS = 15   # 15 对 KV = 30 token；位置 30 为 SEP，位置 31 为 query_k
VOCAB_SIZE = 32     # 0..14: Keys, 15..29: Values, 30: SEP, 31: unused
VAL_OFFSET = 15
TOK_SEP = 30

# 7 个路由头顺序（对应表 3-1 中的 H2..H8）：
ROUTED_HEAD_NAMES = ["win8", "win32", "win64", "str4", "str16", "str64", "global"]

# 来源：L4 上重训的收敛 seed=42（测试准确率 98.8%，见表 4-2，非旧 T4 的 99.8%）
# 在查询位置 (t=31) 学到的各层 Top-2 路由头成员（用于 S1b 等权 0.5/0.5 固定与 S3 热启动）：
#   L0: strided4(3), win32(1)
#   L1: window32(1), pure_global(6)
#   L2: window64(2), strided64(5)
#   L3: window8(0),  strided4(3)
DIAG_SEED42_TOP2 = [
    (3, 1),  # L0
    (1, 6),  # L1
    (2, 5),  # L2
    (0, 3),  # L3
]

EXPECTED_BASE_PARAMS = 2_665_996
EXPECTED_WARM_PARAMS = EXPECTED_BASE_PARAMS + 4 * SEQ_LEN * 7  # 2,666,892 (+896 = 4层 × 224)


# =========================================================
# 1. seq32 合成关联召回数据生成器
# =========================================================
def generate_ar_batch(
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
    unique_keys: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    默认 unique_keys=False（有放回采样、末次出现覆盖），与原任务一分布一致。
    返回：
      x         : [B, 32] int64  ([k0, v0, ..., k14, v14, SEP, query_k])
      y         : [B]     int64  目标值 token ID (15..29)
      val_pos   : [B]     int64  目标值最后一次出现在序列中的位置 (奇数 1..29)，用于诊断 attention mass
    """
    x_np = np.empty((batch_size, SEQ_LEN), dtype=np.int64)
    y_np = np.empty(batch_size, dtype=np.int64)
    vpos_np = np.empty(batch_size, dtype=np.int64)

    for b in range(batch_size):
        if unique_keys:
            keys = rng.permutation(NUM_KV_PAIRS)
        else:
            keys = rng.integers(0, NUM_KV_PAIRS, size=NUM_KV_PAIRS)
        vals = rng.integers(VAL_OFFSET, VAL_OFFSET + NUM_KV_PAIRS, size=NUM_KV_PAIRS)
        x_np[b, 0 : 2 * NUM_KV_PAIRS : 2] = keys
        x_np[b, 1 : 2 * NUM_KV_PAIRS : 2] = vals
        x_np[b, 2 * NUM_KV_PAIRS] = TOK_SEP

        kv_last = {}
        for i in range(NUM_KV_PAIRS):
            kv_last[int(keys[i])] = (int(vals[i]), 2 * i + 1)
        present_keys = list(kv_last.keys())
        qk = present_keys[int(rng.integers(0, len(present_keys)))]
        x_np[b, 2 * NUM_KV_PAIRS + 1] = qk
        y_np[b], vpos_np[b] = kv_last[qk]

    return (
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(y_np).to(device),
        torch.from_numpy(vpos_np).to(device),
    )


# =========================================================
# 2. 因子分解路由 + 8 头异构稀疏注意力（同参数量重实现 2.666M）
# =========================================================
class FactoredRouter(nn.Module):
    """论文式 (3-3) 数学等价因子分解路由：w2^T GELU(W_x inp + W_p p_i + b1) + b2"""
    def __init__(self, d_model: int = 256, num_routed: int = 7):
        super().__init__()
        self.num_routed = num_routed
        self.p_emb = nn.Parameter(torch.randn(num_routed, d_model) * 0.02)
        self.w_x = nn.Linear(d_model, d_model, bias=False)
        self.w_p = nn.Linear(d_model, d_model, bias=False)
        self.b1 = nn.Parameter(torch.zeros(d_model))
        self.w2 = nn.Linear(d_model, 1, bias=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        hx = self.w_x(inp).unsqueeze(2)                         # [B, N, 1, D]
        hp = self.w_p(self.p_emb).view(1, 1, -1, inp.size(-1))  # [1, 1, R, D]
        h = F.gelu(hx + hp + self.b1)
        return self.w2(h).squeeze(-1)


class Seq32MoSHAttention(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        variant: str,
        s1c_aux_mode: str = "query_only",
        seq_len: int = SEQ_LEN,
        d_model: int = 256,
        n_heads: int = 8,
        num_global: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.variant = variant
        self.s1c_aux_mode = s1c_aux_mode
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.num_routed = 7
        self.num_global = num_global
        self.top_k = top_k

        valid_variants = (
            "MoSH_full",
            "S1b_freeze_query_only",
            "S1c_freeze_nonquery_only",
            "S3_pos_mlp",
            "S3_pos_mlp_warmstart",
        )
        assert variant in valid_variants, f"Unknown variant: {variant}"
        assert s1c_aux_mode in ("query_only", "full", "none"), f"Unknown s1c_aux_mode: {s1c_aux_mode}"

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.router = FactoredRouter(d_model=d_model, num_routed=self.num_routed)
        self.alpha_net = nn.Linear(d_model, 2, bias=True)

        # S3_pos_mlp_warmstart：每层 [1, 32, 7] (224 参数，4 层共 +896)，仅 t=31 诊断 Top-2 设为 +5.0
        if variant == "S3_pos_mlp_warmstart":
            warm = torch.zeros(1, seq_len, self.num_routed)
            h_a, h_b = DIAG_SEED42_TOP2[layer_idx]
            warm[0, -1, h_a] = 5.0
            warm[0, -1, h_b] = 5.0
            self.warm_bias = nn.Parameter(warm)

        # 预注册 6 个静态稀疏头掩码（H2..H7：win 8/32/64, str 4/16/64）及 H1 块全局掩码
        i_idx = torch.arange(seq_len).unsqueeze(1)
        j_idx = torch.arange(seq_len).unsqueeze(0)
        causal = j_idx <= i_idx

        masks = [
            causal & ((i_idx - j_idx) < 8),                  # H2: win8
            causal & ((i_idx - j_idx) < 32),                 # H3: win32
            causal & ((i_idx - j_idx) < 64),                 # H4: win64
            causal & (((i_idx - j_idx) % 4) == 0),           # H5: str4
            causal & (((i_idx - j_idx) % 16) == 0),          # H6: str16
            causal & (((i_idx - j_idx) % 64) == 0),          # H7: str64
        ]
        self.register_buffer("sparse_masks", torch.stack(masks, dim=0), persistent=False)  # [6, N, N]

        # H1 分块全局（每 64 取块首，r < i 去重 + 独立自环）
        r_pos = (torch.arange((seq_len + 63) // 64) * 64).unsqueeze(0)
        self.register_buffer("h1_rep_valid", r_pos < i_idx, persistent=False)  # [N, R_blk]

        # 固定查询位置等权 Top-2 权重向量（来自 L4 重训 seed=42 诊断，0.5/0.5 等权，供 S1b 使用）
        fixed_q = torch.zeros(1, 1, self.num_routed)
        h_a, h_b = DIAG_SEED42_TOP2[layer_idx]
        fixed_q[0, 0, h_a] = 0.5
        fixed_q[0, 0, h_b] = 0.5
        self.register_buffer("fixed_query_w", fixed_q, persistent=False)

    def _masked_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allow_mask: torch.Tensor):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allow_mask.unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, v), attn

    def forward(
        self,
        x: torch.Tensor,
        pos_vec: torch.Tensor,
        g_state: torch.Tensor,
        return_diag: bool = False,
    ):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, N, 8, Dh]
        scale = 1.0 / math.sqrt(self.head_dim)

        # --- H1: 分块全局共享头 (r < i 去重 + 独立自环) ---
        k_rep, v_rep = k[:, ::64, 0], v[:, ::64, 0]
        R_blk = k_rep.size(1)
        rep_scores = torch.matmul(q[:, :, 0], k_rep.transpose(-2, -1)) * scale
        rep_scores = rep_scores.masked_fill(~self.h1_rep_valid[:N, :R_blk].unsqueeze(0), float("-inf"))
        self_score = (q[:, :, 0] * k[:, :, 0]).sum(dim=-1, keepdim=True) * scale
        h1_attn = F.softmax(torch.cat([rep_scores, self_score], dim=-1), dim=-1)
        h1_out = torch.matmul(h1_attn[:, :, :R_blk], v_rep) + h1_attn[:, :, R_blk:] * v[:, :, 0]

        # --- H2..H7: 6 个异构窗口/跨步头 ---
        routed_outs = []
        query_attn_maps = []
        for idx in range(6):
            ho, ha = self._masked_attn(q[:, :, idx + 1], k[:, :, idx + 1], v[:, :, idx + 1], self.sparse_masks[idx])
            routed_outs.append(ho)
            if return_diag:
                query_attn_maps.append(ha[:, -1, :].detach())  # [B, N]

        # --- H8: 双向动态全局 token 头 (g=4，seq32 末位单查询监督设置) ---
        g_qkv = self.qkv(g_state).view(B, self.num_global, 3, self.n_heads, self.head_dim)
        gq, gk, gv = g_qkv.unbind(dim=2)
        gq8, gk8, gv8 = gq[:, :, 7], gk[:, :, 7], gv[:, :, 7]

        x_to_g = torch.matmul(q[:, :, 7], gk8.transpose(-2, -1)) * scale
        x_self = (q[:, :, 7] * k[:, :, 7]).sum(dim=-1, keepdim=True) * scale
        h8_read_attn = F.softmax(torch.cat([x_to_g, x_self], dim=-1), dim=-1)
        h8_out = torch.matmul(h8_read_attn[:, :, : self.num_global], gv8) + h8_read_attn[:, :, self.num_global :] * v[:, :, 7]
        routed_outs.append(h8_out)

        k_all = torch.cat([gk8, k[:, :, 7]], dim=1)
        v_all = torch.cat([gv8, v[:, :, 7]], dim=1)
        g_attn = F.softmax(torch.matmul(gq8, k_all.transpose(-2, -1)) * scale, dim=-1)
        g_out = torch.matmul(g_attn, v_all)
        w_o_h8 = self.out_proj.weight[:, 7 * self.head_dim : 8 * self.head_dim]
        new_g = g_state + F.linear(g_out, w_o_h8)

        h_cat = torch.cat([h1_out.unsqueeze(2), torch.stack(routed_outs, dim=2)], dim=2)  # [B, N, 8, Dh]

        # --- 路由输入选择：纯位置路由组严格只用归一化后的 pos_vec，与 ln1(x) 同方差(≈1.0)且零内容泄露 ---
        if self.variant in ("S3_pos_mlp", "S3_pos_mlp_warmstart"):
            router_inp = F.layer_norm(pos_vec, (D,)).expand(B, N, D)
        else:
            router_inp = x

        logits = self.router(router_inp)  # [B, N, 7]
        if self.variant == "S3_pos_mlp_warmstart":
            logits = logits + self.warm_bias

        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
        route_w = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)
        sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)

        # --- 应用 S1b / S1c 角色冻结掩码（out-of-place，autograd 安全）---
        mask_q = torch.zeros((1, N, 1), device=x.device, dtype=x.dtype)
        mask_q[:, -1, :] = 1.0

        if self.variant == "S1b_freeze_query_only":
            # 仅冻结末位 query(t=31) 为等权 Top-2，非 query(0..30) 保留内容路由；aux 仅在非 query 位计算
            route_w = route_w * (1.0 - mask_q) + self.fixed_query_w.to(x.dtype) * mask_q
            f_i = sel_bin[:, :-1, :].mean(dim=(0, 1))
            p_i = probs[:, :-1, :].mean(dim=(0, 1))
            aux_loss = self.num_routed * torch.sum(f_i * p_i)
        elif self.variant == "S1c_freeze_nonquery_only":
            # 仅冻结非 query(0..30) 为均匀平均 (1/7) 且 alpha 固定 0.5/0.5，末位 query(t=31) 保留内容路由与 alpha
            unif = torch.full_like(route_w, 1.0 / self.num_routed)
            route_w = route_w * mask_q + unif * (1.0 - mask_q)
            if self.s1c_aux_mode == "query_only":
                f_i = sel_bin[:, -1:, :].mean(dim=(0, 1))
                p_i = probs[:, -1:, :].mean(dim=(0, 1))
                aux_loss = self.num_routed * torch.sum(f_i * p_i)
            elif self.s1c_aux_mode == "full":
                f_i = sel_bin.mean(dim=(0, 1))
                p_i = probs.mean(dim=(0, 1))
                aux_loss = self.num_routed * torch.sum(f_i * p_i)
            else:  # none
                aux_loss = x.new_tensor(0.0)
        else:
            f_i = sel_bin.mean(dim=(0, 1))
            p_i = probs.mean(dim=(0, 1))
            aux_loss = self.num_routed * torch.sum(f_i * p_i)

        alphas = F.softmax(self.alpha_net(router_inp), dim=-1)  # [B, N, 2]
        if self.variant == "S1c_freeze_nonquery_only":
            alphas = alphas * mask_q + 0.5 * (1.0 - mask_q)
        w_shared = alphas[:, :, 0:1].unsqueeze(-1)              # [B, N, 1, 1]
        w_routed = (alphas[:, :, 1:2] * route_w).unsqueeze(-1)  # [B, N, 7, 1]
        head_scales = torch.cat([w_shared, w_routed], dim=2)    # [B, N, 8, 1]

        out = self.out_proj((h_cat * head_scales).reshape(B, N, D))

        diag_info = None
        if return_diag:
            eff_probs = probs.detach()
            if self.variant == "S1b_freeze_query_only":
                eff_probs = eff_probs * (1.0 - mask_q) + self.fixed_query_w * mask_q
            elif self.variant == "S1c_freeze_nonquery_only":
                eff_probs = eff_probs * mask_q + (1.0 / self.num_routed) * (1.0 - mask_q)
            tok_ent = -(eff_probs * torch.log(eff_probs.clamp_min(1e-9))).sum(dim=-1) / math.log(self.num_routed)
            diag_info = {
                "top1_idx": eff_probs.argmax(dim=-1).detach(),        # [B, N]
                "eff_route_w": route_w.detach(),                      # [B, N, 7]
                "tok_ent": tok_ent.detach(),                          # [B, N]
                "alpha_shared": alphas[:, :, 0].detach(),             # [B, N]
                "query_attn_6": torch.stack(query_attn_maps, dim=1),  # [B, 6, N] (H2..H7)
            }

        return out, new_g, aux_loss, diag_info


class Seq32MoSHBlock(nn.Module):
    def __init__(self, layer_idx: int, variant: str, s1c_aux_mode: str = "query_only", d_model: int = 256, d_ff: int = 512):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Seq32MoSHAttention(layer_idx=layer_idx, variant=variant, s1c_aux_mode=s1c_aux_mode, d_model=d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, pos_vec: torch.Tensor, g_state: torch.Tensor, return_diag: bool = False):
        a, g_state, aux, d_info = self.attn(self.ln1(x), pos_vec, g_state, return_diag=return_diag)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, g_state, aux, d_info


class Seq32MoSHModel(nn.Module):
    def __init__(
        self,
        variant: str,
        init_mode: str = "legacy",
        s1c_aux_mode: str = "query_only",
        n_layers: int = 4,
        d_model: int = 256,
        d_ff: int = 512,
        num_global: int = 4,
    ):
        super().__init__()
        assert init_mode in ("legacy", "std02"), f"Unknown init_mode: {init_mode}"
        self.variant = variant
        self.init_mode = init_mode
        self.s1c_aux_mode = s1c_aux_mode

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(SEQ_LEN, d_model)
        self.global_init = nn.Parameter(torch.randn(1, num_global, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            Seq32MoSHBlock(l, variant, s1c_aux_mode=s1c_aux_mode, d_model=d_model, d_ff=d_ff)
            for l in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

        if init_mode == "std02":
            self.apply(self._init_weights_std02)

        # 始终确保 warmstart 偏置精确为 t=31 诊断 Top-2 处 +5.0
        if variant == "S3_pos_mlp_warmstart":
            with torch.no_grad():
                for l, blk in enumerate(self.blocks):
                    blk.attn.warm_bias.zero_()
                    h_a, h_b = DIAG_SEED42_TOP2[l]
                    blk.attn.warm_bias[0, -1, h_a] = 5.0
                    blk.attn.warm_bias[0, -1, h_b] = 5.0

    def _init_weights_std02(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, return_diag: bool = False):
        B, N = idx.shape
        pos_ids = torch.arange(N, device=idx.device).unsqueeze(0)  # [1, N]
        pos_vec = self.pos_emb(pos_ids)                            # [1, N, D]
        x = self.tok_emb(idx) + pos_vec
        g_state = self.global_init.expand(B, -1, -1)

        total_aux = x.new_tensor(0.0)
        diags = []
        for blk in self.blocks:
            x, g_state, aux, d_info = blk(x, pos_vec, g_state, return_diag=return_diag)
            total_aux = total_aux + aux
            if return_diag:
                diags.append(d_info)

        logits = self.lm_head(self.ln_f(x[:, -1, :]))
        return logits, total_aux / len(self.blocks), diags


# =========================================================
# 3. 全序列（位置 0..31）逐位置路由一致性与内容依赖诊断（默认 1000 样本）
# =========================================================
@torch.no_grad()
def diagnose_all_positions(
    model: Seq32MoSHModel,
    device: torch.device,
    n_samples: int = 1000,
    unique_keys: bool = False,
    fixed_test: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Dict:
    model.eval()
    n_layers = len(model.blocks)

    all_top1 = [[] for _ in range(n_layers)]
    all_ent = [[] for _ in range(n_layers)]
    all_alpha = [[] for _ in range(n_layers)]
    mass_sum = np.zeros((n_layers, 6), dtype=np.float64)
    correct, total = 0, 0

    bs = 100
    if fixed_test is not None:
        fx, fy, fvpos = fixed_test
        n_total = fx.size(0)
        for start in range(0, n_total, bs):
            x = fx[start : start + bs]
            y = fy[start : start + bs]
            vpos = fvpos[start : start + bs]
            cur_bs = x.size(0)
            logits, _, diags = model(x, return_diag=True)
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += cur_bs
            b_arange = torch.arange(cur_bs, device=device)
            for l in range(n_layers):
                all_top1[l].append(diags[l]["top1_idx"].cpu().numpy())
                all_ent[l].append(diags[l]["tok_ent"].cpu().numpy())
                all_alpha[l].append(diags[l]["alpha_shared"].cpu().numpy())
                mass_sum[l] += diags[l]["query_attn_6"][b_arange, :, vpos].sum(dim=0).cpu().numpy()
    else:
        rng = np.random.default_rng(77777)
        for start in range(0, n_samples, bs):
            cur_bs = min(bs, n_samples - start)
            x, y, vpos = generate_ar_batch(cur_bs, rng, device, unique_keys=unique_keys)
            logits, _, diags = model(x, return_diag=True)
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += cur_bs
            b_arange = torch.arange(cur_bs, device=device)
            for l in range(n_layers):
                all_top1[l].append(diags[l]["top1_idx"].cpu().numpy())
                all_ent[l].append(diags[l]["tok_ent"].cpu().numpy())
                all_alpha[l].append(diags[l]["alpha_shared"].cpu().numpy())
                mass_sum[l] += diags[l]["query_attn_6"][b_arange, :, vpos].sum(dim=0).cpu().numpy()

    role_groups = {
        "keys_even(0..28)": list(range(0, 30, 2)),
        "vals_odd(1..29)": list(range(1, 30, 2)),
        "sep(30)": [30],
        "query(31)": [31],
    }

    report = {
        "diag_acc": round(correct / total * 100.0, 2),
        "n_samples": total,
        "layers": [],
    }
    print(f"\n--- 全序列逐位置路由一致性诊断 [{model.variant}] (acc={report['diag_acc']:.1f}%, n={total}) ---")
    print(f"{'Layer':<6} {'Role':<17} {'Top1一致率':>10} {'跨样本Top1熵':>12} {'逐词元熵':>9} {'alpha_sd':>9} {'Query最常见头(占比)'}")
    print("-" * 88)

    for l in range(n_layers):
        t1 = np.concatenate(all_top1[l], axis=0)
        en = np.concatenate(all_ent[l], axis=0)
        al = np.concatenate(all_alpha[l], axis=0)

        pos_stats = []
        for t in range(SEQ_LEN):
            counts = np.bincount(t1[:, t], minlength=7).astype(np.float64)
            p_emp = counts / counts.sum()
            mode_h = int(np.argmax(counts))
            cons = float(p_emp[mode_h])
            cs_ent = float(-np.sum(np.where(p_emp > 1e-12, p_emp * np.log(p_emp + 1e-12), 0.0)) / math.log(7))
            pos_stats.append({
                "pos": t,
                "mode_head": ROUTED_HEAD_NAMES[mode_h],
                "top1_consistency": round(cons, 4),
                "cross_sample_top1_ent": round(cs_ent, 4),
                "mean_tok_ent": round(float(en[:, t].mean()), 4),
                "alpha_std": round(float(al[:, t].std()), 4),
            })

        role_summary = {}
        for rname, idxs in role_groups.items():
            sub = [pos_stats[i] for i in idxs]
            r_cons = float(np.mean([s["top1_consistency"] for s in sub]))
            r_cs_ent = float(np.mean([s["cross_sample_top1_ent"] for s in sub]))
            r_tok_ent = float(np.mean([s["mean_tok_ent"] for s in sub]))
            r_al_sd = float(np.mean([s["alpha_std"] for s in sub]))
            role_summary[rname] = {
                "top1_consistency": round(r_cons, 4),
                "cross_sample_top1_ent": round(r_cs_ent, 4),
                "mean_tok_ent": round(r_tok_ent, 4),
                "alpha_std": round(r_al_sd, 4),
            }
            extra = f"{pos_stats[31]['mode_head']} ({pos_stats[31]['top1_consistency']*100:.1f}%)" if rname == "query(31)" else ""
            print(f"L{l:<5} {rname:<17} {r_cons*100:>9.2f}% {r_cs_ent:>12.4f} {r_tok_ent:>9.4f} {r_al_sd:>9.4f}  {extra}")

        mean_mass = mass_sum[l] / total
        best_m_idx = int(np.argmax(mean_mass))
        report["layers"].append({
            "layer": l,
            "role_summary": role_summary,
            "query_target_mass_H2_H7": {ROUTED_HEAD_NAMES[i]: round(float(mean_mass[i]), 4) for i in range(6)},
            "max_mass_head": ROUTED_HEAD_NAMES[best_m_idx],
            "max_mass_val": round(float(mean_mass[best_m_idx]), 4),
            "per_position": pos_stats,
        })
    print("-" * 88)
    model.train()
    return report


# =========================================================
# 4. 严格自检（legacy/std02 参数断言 + S1b/S1c 冻结常数断言 + S3 零内容泄露断言）
# =========================================================
def run_verify():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = ["MoSH_full", "S1b_freeze_query_only", "S1c_freeze_nonquery_only", "S3_pos_mlp", "S3_pos_mlp_warmstart"]

    for init_mode in ("legacy", "std02"):
        print(f"=== 自检 [init={init_mode}] (device={device}) ===")
        for v in variants:
            torch.manual_seed(0)
            m = Seq32MoSHModel(v, init_mode=init_mode, s1c_aux_mode="query_only").to(device).eval()
            n_params = sum(p.numel() for p in m.parameters())
            exp_params = EXPECTED_WARM_PARAMS if v == "S3_pos_mlp_warmstart" else EXPECTED_BASE_PARAMS
            assert n_params == exp_params, f"{v} 参数量异常: got {n_params}, expected {exp_params}"

            x1 = torch.randint(0, VOCAB_SIZE, (4, SEQ_LEN), device=device)
            x2 = torch.randint(0, VOCAB_SIZE, (4, SEQ_LEN), device=device)
            with torch.no_grad():
                _, aux1, d1 = m(x1, return_diag=True)
                _, aux2, d2 = m(x2, return_diag=True)

            # 1) S1b: 断言 t=31 路由权重严格等于诊断等权 Top-2，不受输入 x 影响
            if v == "S1b_freeze_query_only":
                for l in range(4):
                    expected_q = m.blocks[l].attn.fixed_query_w.expand(4, 1, 7)
                    assert torch.allclose(d1[l]["eff_route_w"][:, -1:, :], expected_q, atol=1e-6), f"S1b L{l} query 未冻结!"
                    assert torch.allclose(d2[l]["eff_route_w"][:, -1:, :], expected_q, atol=1e-6), f"S1b L{l} query 随输入变化!"

            # 2) S1c: 断言 0..30 路由权重严格等于 1/7 且 alpha_shared 严格等于 0.5，且 query_only aux > 0
            if v == "S1c_freeze_nonquery_only":
                assert aux1.item() > 0.0, "S1c query_only 模式 aux_loss 不应为 0!"
                for l in range(4):
                    unif_ref = torch.full((4, SEQ_LEN - 1, 7), 1.0 / 7.0, device=device)
                    half_ref = torch.full((4, SEQ_LEN - 1), 0.5, device=device)
                    assert torch.allclose(d1[l]["eff_route_w"][:, :-1, :], unif_ref, atol=1e-6), f"S1c L{l} 非query路由未冻结!"
                    assert torch.allclose(d1[l]["alpha_shared"][:, :-1], half_ref, atol=1e-6), f"S1c L{l} 非query alpha未冻结!"

            # 3) S3_pos_*: 断言在完全不同的输入 x1/x2 下全序列路由与 alpha 严格恒等（零内容泄露）
            if v.startswith("S3_pos"):
                for l in range(4):
                    assert torch.equal(d1[l]["top1_idx"], d2[l]["top1_idx"]), f"{v} L{l} 存在内容泄露!"
                    assert torch.allclose(d1[l]["eff_route_w"], d2[l]["eff_route_w"], atol=1e-6), f"{v} L{l} route_w 存在内容泄露!"
                    assert torch.allclose(d1[l]["alpha_shared"], d2[l]["alpha_shared"], atol=1e-6), f"{v} L{l} alpha 存在内容泄露!"

            q_top1 = [ROUTED_HEAD_NAMES[int(d1[l]["top1_idx"][0, -1].item())] for l in range(4)]
            print(f"  {v:<26} | params={n_params:,} ({n_params/1e6:.4f}M) | aux={aux1.item():.3f} | q_top1={q_top1} | PASS")
        print()
    print("ALL VERIFICATION ASSERTIONS PASSED (legacy & std02)!\n")


# =========================================================
# 5. 训练与评估主循环
# =========================================================
@torch.no_grad()
def evaluate_ar(model: Seq32MoSHModel, test_x: torch.Tensor, test_y: torch.Tensor, batch_size: int = 100) -> float:
    model.eval()
    correct, total = 0, test_x.size(0)
    for s in range(0, total, batch_size):
        logits, _, _ = model(test_x[s : s + batch_size])
        correct += (logits.argmax(dim=-1) == test_y[s : s + batch_size]).sum().item()
    model.train()
    return round(correct / total * 100.0, 2)


def train_one_run(
    variant: str,
    seed: int,
    args,
    device: torch.device,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    test_vpos: torch.Tensor,
) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = Seq32MoSHModel(
        variant=variant,
        init_mode=args.init,
        s1c_aux_mode=args.s1c_aux_mode,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    params_m = round(n_params / 1e6, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    first_train90 = None
    t0 = time.perf_counter()
    running_correct, running_total = 0, 0

    for step in range(1, args.steps + 1):
        x, y, _ = generate_ar_batch(args.batch_size, rng, device, unique_keys=args.unique_keys)
        optimizer.zero_grad(set_to_none=True)
        logits, aux_loss, _ = model(x)
        ce_loss = F.cross_entropy(logits, y)
        loss = ce_loss + args.aux_weight * aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            running_correct += (logits.argmax(dim=-1) == y).sum().item()
            running_total += y.size(0)

        if step % args.log_interval == 0 or step == args.steps:
            tr_acc = running_correct / max(1, running_total) * 100.0
            running_correct, running_total = 0, 0
            if first_train90 is None and tr_acc >= 90.0:
                first_train90 = step
            te_acc = evaluate_ar(model, test_x, test_y)
            elapsed = time.perf_counter() - t0
            print(
                f"[{variant:<24} | init={args.init} | s={seed:2d}] step {step:4d}/{args.steps} "
                f"| loss={ce_loss.item():.4f} | train_acc={tr_acc:5.1f}% | test_acc={te_acc:5.1f}% | {elapsed:.1f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    final_acc = evaluate_ar(model, test_x, test_y)

    s1c_tag = f"_{args.s1c_aux_mode}" if variant == "S1c_freeze_nonquery_only" else ""
    ckpt_path = os.path.join(args.out_dir, f"ckpt_{variant}_{args.init}{s1c_tag}_s{seed}.pt")
    torch.save({
        "variant": variant,
        "init_mode": args.init,
        "s1c_aux_mode": args.s1c_aux_mode,
        "seed": seed,
        "state_dict": model.state_dict(),
        "test_acc": final_acc,
    }, ckpt_path)

    # 对 MoSH_full 及任何收敛 (>=80%) 或指定的模型运行全位置一致性诊断（直接复用 1000 样本固定测试集）
    diag_report = None
    if variant == "MoSH_full" or final_acc >= 80.0 or args.diag_all:
        fixed_tuple = (test_x, test_y, test_vpos) if args.diag_samples == test_x.size(0) else None
        diag_report = diagnose_all_positions(
            model, device, n_samples=args.diag_samples, unique_keys=args.unique_keys, fixed_test=fixed_tuple
        )

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "variant": variant,
        "seed": seed,
        "init": args.init,
        "s1c_aux_mode": args.s1c_aux_mode if variant == "S1c_freeze_nonquery_only" else "default",
        "steps": args.steps,
        "lr": args.lr,
        "unique_keys": bool(args.unique_keys),
        "params": n_params,
        "params_M": params_m,
        "test_acc": final_acc,
        "first_step_train90": first_train90 if first_train90 is not None else -1,
        "ms_per_step": round(total_time / args.steps * 1000.0, 2),
        "ckpt_path": ckpt_path,
        "all_pos_diag": diag_report,
    }


def make_done_key(r: Dict) -> Tuple:
    return (
        r["variant"],
        int(r["seed"]),
        r.get("init", "legacy"),
        r.get("s1c_aux_mode", "default"),
        int(r.get("steps", 8000)),
        round(float(r.get("lr", 3e-4)), 8),
        bool(r.get("unique_keys", False)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--diag_ckpt", type=str, default=None, help="加载已有 checkpoint 直接跑全序列逐位置诊断")
    parser.add_argument("--diag_samples", type=int, default=1000, help="全位置一致性诊断样本数（默认 1000）")
    parser.add_argument("--diag_all", action="store_true", help="对所有变体（含未收敛）都跑全位置诊断")
    parser.add_argument("--init", type=str, default="legacy", choices=["legacy", "std02"], help="legacy=PyTorch默认初始化(对齐旧脚本); std02=N(0,0.02)")
    parser.add_argument("--s1c_aux_mode", type=str, default="query_only", choices=["query_only", "full", "none"], help="S1c 的 aux_loss 作用范围")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--aux_weight", type=float, default=0.01)
    parser.add_argument("--log_interval", type=int, default=800)
    parser.add_argument("--test_samples", type=int, default=1000)
    parser.add_argument("--unique_keys", action="store_true", help="若开启则改用无放回15个唯一键；默认关闭以对齐原任务一")
    parser.add_argument(
        "--groups", type=str, nargs="+",
        default=["MoSH_full", "S1b_freeze_query_only", "S1c_freeze_nonquery_only", "S3_pos_mlp", "S3_pos_mlp_warmstart"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--out_dir", type=str, default="seq32_disentangle_out")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.verify:
        run_verify()
        return

    if args.diag_ckpt is not None:
        ckpt = torch.load(args.diag_ckpt, map_location=device)
        m = Seq32MoSHModel(
            ckpt["variant"],
            init_mode=ckpt.get("init_mode", "legacy"),
            s1c_aux_mode=ckpt.get("s1c_aux_mode", "query_only"),
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        rep = diagnose_all_positions(m, device, n_samples=args.diag_samples, unique_keys=args.unique_keys)
        out_p = args.diag_ckpt.replace(".pt", "_allpos_diag.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"诊断结果已保存至: {out_p}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    run_verify()

    # 构造固定独立测试集（1000 样本，跨所有变体严格共享）
    rng_test = np.random.default_rng(99999)
    test_x, test_y, test_vpos = generate_ar_batch(args.test_samples, rng_test, device, unique_keys=args.unique_keys)

    csv_path = os.path.join(args.out_dir, "results_disentangle.csv")
    json_path = os.path.join(args.out_dir, "results_disentangle_details.json")
    all_results, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        done_keys = {make_done_key(r) for r in all_results}
        print(f"[resume] 跳过已完成 {len(done_keys)} 组。\n", flush=True)

    csv_fields = [
        "variant", "seed", "init", "s1c_aux_mode", "steps", "lr", "unique_keys",
        "params", "params_M", "test_acc", "first_step_train90", "ms_per_step",
    ]
    for var in args.groups:
        s1c_eff = args.s1c_aux_mode if var == "S1c_freeze_nonquery_only" else "default"
        for seed in args.seeds:
            key = (var, int(seed), args.init, s1c_eff, int(args.steps), round(float(args.lr), 8), bool(args.unique_keys))
            if key in done_keys:
                continue
            res = train_one_run(var, seed, args, device, test_x, test_y, test_vpos)
            all_results.append(res)
            done_keys.add(key)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=csv_fields)
                w.writeheader()
                for r in all_results:
                    w.writerow({k: r[k] for k in csv_fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n================ 汇总结果 (init={args.init}, s1c_aux={args.s1c_aux_mode}) ================")
    for var in args.groups:
        s1c_eff = args.s1c_aux_mode if var == "S1c_freeze_nonquery_only" else "default"
        sub = [
            r["test_acc"] for r in all_results
            if r["variant"] == var and r.get("init") == args.init and r.get("s1c_aux_mode") == s1c_eff
            and int(r.get("steps", 8000)) == int(args.steps)
        ]
        if sub:
            arr = np.array(sub, dtype=np.float64)
            print(f"{var:<26} | n={len(sub)} | mean={arr.mean():5.2f} ± {arr.std(ddof=1) if len(sub)>1 else 0.0:5.2f}% | seeds={sub}")
    print(f"\n结果已保存至: {csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
