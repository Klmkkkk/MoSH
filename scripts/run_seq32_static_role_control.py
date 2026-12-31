#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoSH 任务一（seq_len=32）静态角色路由对照实验脚本
用于论文 4.2.3 节：验证 seq_len=32 上门控路由的收益究竟源于“位置/角色专精”还是“内容依赖动态切换”。

包含三组严格无内容依赖的静态路由对照（严格复用原 4层 / d=256 / 8头 / FFN=512 / seq_len=32 配置）：
  1. S1_static_role_top2 : 零路由参数（~2.130M）。依据 seed=42 逐词元诊断结果，在末位查询位置按层固定激活 Top-2 头：
                           L0: (strided4, window32), L1: (window32, pure_global),
                           L2: (window64, strided64), L3: (window8, strided4)；
                           非查询位置采用 7 个路由头均匀平均，并与共享头 H1 按 0.5/0.5 融合。
  2. S2_static_role_top1 : 零路由参数（~2.130M）。仅在末位查询位置按层固定激活诊断出的单个最大 Mass 检索头：
                           L0: strided4, L1: window32, L2: window64, L3: window8；
                           非查询位置采用 7 个路由头均匀平均，与 H1 按 0.5/0.5 融合。
  3. S3_static_pos_table : 纯位置静态路由表（~2.131M，仅增加 1.2K 位置表参数）。
                           完全屏蔽输入内容 x，仅基于位置索引 t ∈ [0..31] 学习静态 Top-2 路由分布与 alpha 权重。
                           若 S3 与 S1/S2 同样收敛至 ~99%，即可直接证明 seq_len=32 无需内容依赖动态路由。

Colab GPU（T4 / L4）推荐一键运行命令：
  # 1) 快速冒烟测试（约 3 秒）
  python run_seq32_static_role_control.py --steps 10 --seeds 42

  # 2) 正式 3 种子对照（seed 42, 0, 1；L4 上约 15 分钟，T4 上约 35 分钟，支持断点续跑）
  python run_seq32_static_role_control.py --steps 8000 --batch_size 32 --lr 3e-4 --seeds 42 0 1
"""

import argparse
import csv
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. 合成关联召回数据生成器（与 run_task1_mosh.py 完全一致）
# =========================================================
def generate_associative_recall_batch(
    batch_size: int,
    seq_len: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    vocab=32: 0..14 keys, 15..29 values, 30 SEP, 31 PAD.
    seq_len=32 -> 15 对 (k, v) + [SEP, query_k]。
    """
    num_pairs = (seq_len - 2) // 2
    x = torch.full((batch_size, seq_len), 31, dtype=torch.long, device=device)
    y = torch.zeros(batch_size, dtype=torch.long, device=device)

    for b in range(batch_size):
        kv_map = {}
        for i in range(num_pairs):
            k = int(torch.randint(0, 15, (1,)).item())
            v = int(torch.randint(15, 30, (1,)).item())
            x[b, 2 * i] = k
            x[b, 2 * i + 1] = v
            kv_map[k] = v
        keys_present = list(kv_map.keys())
        qk = keys_present[int(torch.randint(0, len(keys_present), (1,)).item())]
        x[b, seq_len - 2] = 30
        x[b, seq_len - 1] = qk
        y[b] = kv_map[qk]
    return x, y


def build_sparse_mask(mode: str, seq_len: int, param: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    i = idx.unsqueeze(1)
    j = idx.unsqueeze(0)
    causal = j <= i
    if mode == "dense":
        return causal
    elif mode == "window":
        return causal & ((i - j) < param)
    elif mode == "strided":
        return causal & (((i - j) % param == 0) | (i == j))
    elif mode == "block_global":
        return causal & ((j % param == 0) | (i == j))
    else:
        raise ValueError(f"Unknown mode: {mode}")


# =========================================================
# 2. 静态角色路由注意力层（与 MoSH_full 主干完全对齐）
# =========================================================
# 路由头编号映射 (对应 head_specs[1..7]):
#   0: H2 (window8), 1: H3 (window32), 2: H4 (window64),
#   3: H5 (strided4), 4: H6 (strided16), 5: H7 (strided64), 6: H8 (pure_global)
SEED42_QUERY_TOP2_PER_LAYER = [
    (3, 1),  # L0: strided4 + window32
    (1, 6),  # L1: window32 + pure_global
    (2, 5),  # L2: window64 + strided64
    (0, 3),  # L3: window8  + strided4
]

SEED42_QUERY_TOP1_PER_LAYER = [
    (3,),    # L0: strided4
    (1,),    # L1: window32
    (2,),    # L2: window64
    (0,),    # L3: window8
]


class StaticRoleMoSHAttention(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        variant: str,
        d_model: int = 256,
        n_heads: int = 8,
        seq_len: int = 32,
        top_k: int = 2,
        num_global_tokens: int = 4,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.variant = variant
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.seq_len = seq_len
        self.top_k = top_k
        self.num_global_tokens = num_global_tokens

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.head_specs = [
            ("block_global", 64),  # H1 (共享常开)
            ("window", 8),         # H2 (r=0)
            ("window", 32),        # H3 (r=1)
            ("window", 64),        # H4 (r=2)
            ("strided", 4),        # H5 (r=3)
            ("strided", 16),       # H6 (r=4)
            ("strided", 64),       # H7 (r=5)
            ("pure_global", num_global_tokens),  # H8 (r=6)
        ]
        self.routed_indices = [1, 2, 3, 4, 5, 6, 7]
        self.num_routed = 7

        # 预注册静态稀疏掩码
        for h_idx, (mode, param) in enumerate(self.head_specs):
            if mode != "pure_global":
                self.register_buffer(f"mask_{h_idx}", build_sparse_mask(mode, seq_len, param, torch.device("cpu")), persistent=False)

        # 预构建 H8 掩码
        G = num_global_tokens
        mask_h8 = torch.zeros((G + seq_len, G + seq_len), dtype=torch.bool)
        mask_h8[:G, :] = True
        mask_h8[G:, :G] = True
        diag = torch.arange(seq_len)
        mask_h8[G + diag, G + diag] = True
        self.register_buffer("mask_h8", mask_h8, persistent=False)

        # 按变体配置路由机制
        if variant in ("S1_static_role_top2", "S2_static_role_top1"):
            # 完全静态写死权重表 [seq_len, 7]：非查询位均匀 1/7，末位查询按 seed42 诊断结果固定选头
            static_w = torch.full((seq_len, self.num_routed), 1.0 / self.num_routed)
            static_w[-1, :] = 0.0
            sel = SEED42_QUERY_TOP2_PER_LAYER[layer_idx] if variant == "S1_static_role_top2" else SEED42_QUERY_TOP1_PER_LAYER[layer_idx]
            for r_idx in sel:
                static_w[-1, r_idx] = 1.0 / len(sel)
            self.register_buffer("static_route_w", static_w, persistent=False)
        elif variant == "S3_static_pos_table":
            # 纯位置可学习静态路由表（完全看不到内容 x，仅依赖位置索引 t）
            self.pos_logits = nn.Parameter(torch.randn(seq_len, self.num_routed) * 0.02)
            self.pos_alpha = nn.Parameter(torch.zeros(seq_len, 2))
        elif variant == "MoSH_full":
            # 可选对照：原内容+位置路由
            self.pattern_emb = nn.Parameter(torch.randn(self.num_routed, d_model) * 0.02)
            self.router = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            self.alpha_net = nn.Linear(d_model, 2)
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def _single_head_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        return torch.matmul(F.softmax(scores, dim=-1), v)

    def forward(self, x: torch.Tensor, global_tokens: torch.Tensor):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)

        head_outputs = []
        updated_global = global_tokens
        for h_idx, (mode, _) in enumerate(self.head_specs):
            qh, kh, vh = q[:, :, h_idx, :], k[:, :, h_idx, :], v[:, :, h_idx, :]
            if mode == "pure_global":
                G = self.num_global_tokens
                g_qkv = self.qkv(global_tokens).view(B, G, 3, self.n_heads, self.head_dim)
                gq, gk, gv = g_qkv.unbind(dim=2)
                out_cat = self._single_head_attn(
                    torch.cat([gq[:, :, h_idx, :], qh], dim=1),
                    torch.cat([gk[:, :, h_idx, :], kh], dim=1),
                    torch.cat([gv[:, :, h_idx, :], vh], dim=1),
                    self.mask_h8[:G + N, :G + N],
                )
                head_outputs.append(out_cat[:, G:, :])
                w_o_h = self.out_proj.weight[:, h_idx * self.head_dim : (h_idx + 1) * self.head_dim]
                updated_global = global_tokens + F.linear(out_cat[:, :G, :], w_o_h)
            else:
                head_outputs.append(self._single_head_attn(qh, kh, vh, getattr(self, f"mask_{h_idx}")[:N, :N]))

        # 按头输出投影
        proj_heads = []
        for h_idx in range(self.n_heads):
            w_o_h = self.out_proj.weight[:, h_idx * self.head_dim : (h_idx + 1) * self.head_dim]
            proj_heads.append(F.linear(head_outputs[h_idx], w_o_h))
        proj_stack = torch.stack(proj_heads, dim=2)  # [B, N, H, D]

        shared_out = proj_stack[:, :, 0, :]
        routed_stack = proj_stack[:, :, self.routed_indices, :]  # [B, N, 7, D]
        aux_loss = x.new_tensor(0.0)
        query_top_heads = None

        if self.variant in ("S1_static_role_top2", "S2_static_role_top1"):
            rw = self.static_route_w[:N].unsqueeze(0).unsqueeze(-1)  # [1, N, 7, 1]
            routed_out = torch.sum(routed_stack * rw, dim=2)
            out = 0.5 * shared_out + 0.5 * routed_out
            query_top_heads = self.static_route_w[N - 1].detach().cpu().tolist()
        elif self.variant == "S3_static_pos_table":
            # 仅按位置查表路由，彻底不看 x
            probs = F.softmax(self.pos_logits[:N], dim=-1)  # [N, 7]
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_mask = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)  # [N, 7]

            with torch.no_grad():
                sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)
                query_top_heads = route_mask[N - 1].detach().cpu().tolist()
            f_i = sel_bin.mean(dim=0)
            p_i = probs.mean(dim=0)
            aux_loss = self.num_routed * torch.sum(f_i * p_i)

            routed_out = torch.sum(routed_stack * route_mask.unsqueeze(0).unsqueeze(-1), dim=2)
            alphas = F.softmax(self.pos_alpha[:N], dim=-1).unsqueeze(0)  # [1, N, 2]
            out = alphas[:, :, 0:1] * shared_out + alphas[:, :, 1:2] * routed_out
        else:
            x_exp = x.unsqueeze(2).expand(B, N, self.num_routed, D)
            p_exp = self.pattern_emb.view(1, 1, self.num_routed, D).expand(B, N, self.num_routed, D)
            logits = self.router(torch.cat([x_exp, p_exp], dim=-1)).squeeze(-1)
            probs = F.softmax(logits, dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_w = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            route_mask = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_w)
            with torch.no_grad():
                sel_bin = torch.zeros_like(probs).scatter_(-1, topk_idx, 1.0)
                query_top_heads = route_mask[:, N - 1, :].mean(dim=0).detach().cpu().tolist()
            aux_loss = self.num_routed * torch.sum(sel_bin.mean(dim=(0, 1)) * probs.mean(dim=(0, 1)))
            routed_out = torch.sum(routed_stack * route_mask.unsqueeze(-1), dim=2)
            alphas = F.softmax(self.alpha_net(x), dim=-1)
            out = alphas[:, :, 0:1] * shared_out + alphas[:, :, 1:2] * routed_out

        return out, updated_global, aux_loss, query_top_heads


class Block(nn.Module):
    def __init__(self, layer_idx: int, variant: str, d_model: int, n_heads: int, d_ff: int, seq_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = StaticRoleMoSHAttention(layer_idx, variant, d_model, n_heads, seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, g: torch.Tensor):
        a, g, aux, qw = self.attn(self.ln1(x), g)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, g, aux, qw


class StaticRoleMoSHModel(nn.Module):
    def __init__(
        self,
        variant: str,
        vocab_size: int = 32,
        seq_len: int = 32,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        num_global_tokens: int = 4,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            Block(l_idx, variant, d_model, n_heads, d_ff, seq_len) for l_idx in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.global_init = nn.Parameter(torch.randn(1, num_global_tokens, d_model) * 0.02)

    def forward(self, idx: torch.Tensor):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        g = self.global_init.expand(B, -1, -1)
        total_aux = x.new_tensor(0.0)
        q_weights = []
        for blk in self.blocks:
            x, g, aux, qw = blk(x, g)
            total_aux = total_aux + aux
            q_weights.append(qw)
        return self.head(self.ln_f(x)), total_aux / len(self.blocks), q_weights


# =========================================================
# 3. 训练与 1000 样本独立评估
# =========================================================
def train_and_eval(variant: str, seed: int, seq_len: int, steps: int, batch_size: int, lr: float, device: torch.device) -> Dict:
    torch.manual_seed(seed)
    model = StaticRoleMoSHModel(variant=variant, seq_len=seq_len).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.time()
    first_ge90_step = None
    log_interval = max(1, steps // 5)
    model.train()
    for step in range(1, steps + 1):
        x, y = generate_associative_recall_batch(batch_size, seq_len, device)
        logits, aux_loss, _ = model(x)
        loss = F.cross_entropy(logits[:, -1, :], y) + 0.01 * aux_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % log_interval == 0 or step == steps:
            acc = (logits[:, -1, :].argmax(dim=-1) == y).float().mean().item() * 100.0
            if first_ge90_step is None and acc >= 90.0:
                first_ge90_step = step
            print(f"[{variant} | seed={seed}] step {step}/{steps} | loss={loss.item():.4f} | train_acc={acc:.1f}% | {time.time()-t0:.1f}s", flush=True)

    train_time = time.time() - t0

    # 1000 个独立测试样本评估
    model.eval()
    correct, total = 0, 0
    last_qw = None
    with torch.no_grad():
        for _ in range(20):
            x, y = generate_associative_recall_batch(50, seq_len, device)
            logits, _, qw = model(x)
            correct += (logits[:, -1, :].argmax(dim=-1) == y).sum().item()
            total += y.size(0)
            last_qw = qw

    return {
        "variant": variant,
        "seed": seed,
        "seq_len": seq_len,
        "params_M": round(num_params / 1e6, 3),
        "eval_acc_pct": round(correct / total * 100.0, 2),
        "first_ge90_step": first_ge90_step,
        "train_time_s": round(train_time, 1),
        "ms_per_step": round(train_time / steps * 1000.0, 2),
        "query_route_weights_per_layer": last_qw,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument(
        "--groups", type=str, nargs="+",
        default=["S1_static_role_top2", "S2_static_role_top1", "S3_static_pos_table"],
        help="可选追加 MoSH_full 做同会话复现对照",
    )
    parser.add_argument("--out_dir", type=str, default="mosh_seq32_static_role_control")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__} | seq_len={args.seq_len} | steps={args.steps}\n", flush=True)

    csv_path = os.path.join(args.out_dir, "results_static_role.csv")
    json_path = os.path.join(args.out_dir, "results_static_role_details.json")

    all_results, done_keys = [], set()
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        done_keys = {(r["variant"], int(r["seed"])) for r in all_results}
        print(f"[resume] 跳过已完成 {len(done_keys)} 组: {sorted(done_keys)}\n", flush=True)

    fields = ["variant", "seed", "seq_len", "params_M", "eval_acc_pct", "first_ge90_step", "train_time_s", "ms_per_step"]
    for var in args.groups:
        for seed in args.seeds:
            if (var, seed) in done_keys:
                continue
            res = train_and_eval(var, seed, args.seq_len, args.steps, args.batch_size, args.lr, device)
            all_results.append(res)
            print(f"==> DONE {var} (seed={seed}): Eval Acc = {res['eval_acc_pct']}%, Time = {res['train_time_s']}s\n", flush=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in all_results:
                    w.writerow({k: r[k] for k in fields})
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"静态角色路由对照完成！结果已保存至：{csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
