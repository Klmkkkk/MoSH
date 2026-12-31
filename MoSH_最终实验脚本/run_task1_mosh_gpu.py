#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoSH (Mixture of Sparse Heads) - 任务一：合成关联召回 / 复制实验
严格遵循原设计参数：
  - 层数 L = 4, 隐藏维度 d = 256, 头数 h = 8 (每头 32 维), FFN = 512
  - 词表大小 = 32, 序列长度 n = 128
  - 8 个异构稀疏头：
      H1: 块全局 (每64取1个代表, 共享常开)
      H2/H3/H4: 局部窗口 (w=8, 32, 64, 路由)
      H5/H6/H7: 跨步注意力 (s=4, 16, 64, 路由)
      H8: 纯全局 (4个可学习动态更新全局token, 路由)
  - 6 组基线对照：B1_dense, B2_sparse_all, B3_moh, B4_random_route, B5_no_global, MoSH_full

用法示例 (WSL + tmux):
  python run_task1_mosh.py --steps 1500 --batch_size 32 --seeds 42

云 GPU 上跑 8000 步（本文件为 GPU 优化版，分布与原版一致）：
  python run_task1_mosh_gpu.py --steps 8000 --batch_size 32 --lr 3e-4 --seeds 42 --out_dir mosh_task1_results_8000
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
# 1. 合成数据集：关联召回 (Associative Recall)
#    格式：[k1, v1, k2, v2, ..., SEP, query_k] -> 预测 target_v
#    同时支持长距离依赖检验（key-value 分布在序列前部，query 在末尾）
# =========================================================
def generate_associative_recall_batch(
    batch_size: int,
    seq_len: int = 128,
    vocab_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    vocab:
      0..14: keys (15个)
      15..29: values (15个)
      30: SEP token
      31: PAD / filler token
    每个样本包含多组 (k, v) 对，最后 2 个位置为 [SEP, query_k]，
    模型需要在最后一个位置准确召回对应的 value。

    GPU 版：全部在 CPU 上向量化生成，最后一次性搬到 device。
    原版在 GPU 上跑时，每个 batch 要做 63*32 = 2016 次标量赋值 x[b, 2*i] = k，
    每次都会触发独立的 kernel / 同步，开销远大于模型本身。
    这里改成等价的张量运算，分布保持不变：
      - 63 组 (k, v)，k ∈ [0,15)、v ∈ [15,30) 独立均匀
      - query key 从"出现过的不重复 key"中均匀抽取
      - 目标是该 key 最后一次出现时对应的 value
    """
    num_pairs = (seq_len - 2) // 2  # 63 对

    # 1) 所有随机数都在 CPU 上生成（不占用 GPU，也不触发同步）
    keys = torch.randint(0, 15, (batch_size, num_pairs))
    vals = torch.randint(15, 30, (batch_size, num_pairs))

    # 2) 每个 key 最后一次出现的 value：倒序扫描，第一次遇到（即最后一次出现）时写入
    last_val = torch.zeros(batch_size, 15, dtype=torch.long)
    seen = torch.zeros(batch_size, 15, dtype=torch.bool)
    for i in range(num_pairs - 1, -1, -1):
        k = keys[:, i].unsqueeze(1)              # [B,1]
        v = vals[:, i].unsqueeze(1)              # [B,1]
        already = seen.gather(1, k)
        cur = last_val.gather(1, k)
        last_val.scatter_(1, k, torch.where(already, cur, v))
        seen.scatter_(1, k, torch.ones_like(already))

    # 3) 从"出现过的不重复 key"里均匀抽一个 query（给出现过的 key 随机打分取 argmax）
    scores = torch.rand(batch_size, 15).masked_fill(~seen, -1.0)
    qk = scores.argmax(dim=1)                    # [B]
    y = last_val.gather(1, qk.unsqueeze(1)).squeeze(1)

    # 4) 拼出输入序列：[k1,v1,...,k63,v63, SEP, qk]
    x = torch.full((batch_size, seq_len), 31, dtype=torch.long)
    x[:, 0:2 * num_pairs:2] = keys
    x[:, 1:2 * num_pairs:2] = vals
    x[:, seq_len - 2] = 30                       # SEP
    x[:, seq_len - 1] = qk

    return x.to(device), y.to(device)


# =========================================================
# 2. 稀疏注意力掩码构造 (因果掩码 + 异构稀疏模式)
# =========================================================
def build_sparse_mask(mode: str, seq_len: int, param: int, device: torch.device) -> torch.Tensor:
    """
    返回 bool 掩码 [seq_len, seq_len]，True 表示允许关注，False 表示屏蔽。
    均包含自环 (假设1.1) 与因果约束 (j <= i)。
    """
    idx = torch.arange(seq_len, device=device)
    i = idx.unsqueeze(1)  # [n, 1]
    j = idx.unsqueeze(0)  # [1, n]
    causal = j <= i

    if mode == "dense":
        return causal
    elif mode == "window":
        # 局部窗口：关注自己及前 param-1 个 token
        return causal & ((i - j) < param)
    elif mode == "strided":
        # 跨步：每 param 个取一个，并始终关注自身
        return causal & (((i - j) % param == 0) | (i == j))
    elif mode == "block_global":
        # 块全局：每 param (64) 个 token 取块首作为代表，所有后续 token 可关注代表 + 自身
        is_rep = (j % param == 0)
        return causal & (is_rep | (i == j))
    else:
        raise ValueError(f"Unknown sparse mode: {mode}")


# =========================================================
# 3. MoSH 异构稀疏注意力层
# =========================================================
class MoSHAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        seq_len: int = 128,
        variant: str = "MoSH_full",
        top_k: int = 2,
        num_global_tokens: int = 4,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.seq_len = seq_len
        self.variant = variant
        self.top_k = top_k
        self.num_global_tokens = num_global_tokens

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # 按 MoH 求和形式：每个头对应独立的输出投影块 W^O_i
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # 8 个头的配置定义
        if variant in ("B1_dense", "B3_moh"):
            self.head_specs = [("dense", 0) for _ in range(n_heads)]
        elif variant == "B5_no_global":
            # 全局部稀疏头（无 H1 块全局、无 H8 纯全局）
            self.head_specs = [
                ("window", 8), ("window", 16), ("window", 32), ("window", 64),
                ("strided", 4), ("strided", 8), ("strided", 16), ("strided", 64),
            ]
        else:
            # 原设计 8 头异构配置 (H1..H8)
            self.head_specs = [
                ("block_global", 64),  # H1 (共享常开)
                ("window", 8),         # H2
                ("window", 32),        # H3
                ("window", 64),        # H4
                ("strided", 4),        # H5
                ("strided", 16),       # H6
                ("strided", 64),       # H7
                ("pure_global", num_global_tokens),  # H8
            ]

        self.has_shared_h1 = variant in ("B3_moh", "B4_random_route", "MoSH_full")
        self.use_routing = variant in ("B3_moh", "B4_random_route", "B5_no_global", "MoSH_full")
        self.random_routing = (variant == "B4_random_route")
        self.has_h8 = any(m == "pure_global" for m, _ in self.head_specs)

        self.routed_indices = [i for i in range(n_heads) if not (self.has_shared_h1 and i == 0)]
        self.num_routed = len(self.routed_indices)

        # 门控路由网络：支持模式嵌入 p_i 与 token 表示 x_t 拼接打分
        if self.use_routing and not self.random_routing:
            self.pattern_emb = nn.Parameter(torch.randn(self.num_routed, d_model) * 0.02)
            self.router = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )
            # 两阶段平衡系数 (参考 MoH)
            if self.has_shared_h1:
                self.alpha_net = nn.Linear(d_model, 2)

        # 预注册静态稀疏掩码缓存
        for h_idx, (mode, param) in enumerate(self.head_specs):
            if mode != "pure_global":
                mask = build_sparse_mask(mode, seq_len, param, torch.device("cpu"))
                self.register_buffer(f"mask_{h_idx}", mask, persistent=False)

    def _single_head_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # q, k, v: [B, N, Dh]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, v)

    def forward(
        self,
        x: torch.Tensor,
        global_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """
        返回: (output, updated_global_tokens, aux_balance_loss, routing_freq)
        """
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: [B, N, H, Dh]

        head_outputs = []
        updated_global = global_tokens

        for h_idx, (mode, param) in enumerate(self.head_specs):
            qh = q[:, :, h_idx, :]
            kh = k[:, :, h_idx, :]
            vh = v[:, :, h_idx, :]

            if mode == "pure_global":
                # H8: 拼接 4 个可学习全局 token，序列长度为 N + 4，单独计算并动态更新
                assert global_tokens is not None
                g_qkv = self.qkv(global_tokens).view(B, self.num_global_tokens, 3, self.n_heads, self.head_dim)
                gq, gk, gv = g_qkv.unbind(dim=2)
                qh_cat = torch.cat([gq[:, :, h_idx, :], qh], dim=1)  # [B, G+N, Dh]
                kh_cat = torch.cat([gk[:, :, h_idx, :], kh], dim=1)
                vh_cat = torch.cat([gv[:, :, h_idx, :], vh], dim=1)

                G = self.num_global_tokens
                # 全局 token 与所有位置互通，普通 token 仅可关注全局 token 和自身 (1跳全局)
                mask_h8 = torch.zeros((G + N, G + N), dtype=torch.bool, device=x.device)
                mask_h8[:G, :] = True        # 全局 token 看全序列
                mask_h8[G:, :G] = True       # 普通 token 看所有全局 token
                diag_idx = torch.arange(N, device=x.device)
                mask_h8[G + diag_idx, G + diag_idx] = True  # 自环

                out_cat = self._single_head_attn(qh_cat, kh_cat, vh_cat, mask_h8)
                g_out_h = out_cat[:, :G, :]  # [B, G, Dh]
                x_out_h = out_cat[:, G:, :]  # [B, N, Dh]
                head_outputs.append(x_out_h)

                # 将 H8 的全局头输出投影回 d_model 维度，残差更新 global_tokens
                w_o_h = self.out_proj.weight[:, h_idx * self.head_dim : (h_idx + 1) * self.head_dim]
                updated_global = global_tokens + F.linear(g_out_h, w_o_h)
            else:
                mask = getattr(self, f"mask_{h_idx}")[:N, :N]
                head_outputs.append(self._single_head_attn(qh, kh, vh, mask))

        # 将各头输出投影到 d_model 空间，便于按 MoH 求和形式加权组合
        # W^O 按列分块，每块 [D, Dh]
        proj_heads = []
        for h_idx in range(self.n_heads):
            w_o_h = self.out_proj.weight[:, h_idx * self.head_dim : (h_idx + 1) * self.head_dim]
            proj_heads.append(F.linear(head_outputs[h_idx], w_o_h))  # [B, N, D]
        proj_stack = torch.stack(proj_heads, dim=2)  # [B, N, H, D]

        aux_loss = torch.tensor(0.0, device=x.device)
        routing_freq = None

        if not self.use_routing:
            # B1 / B2: 全部头直接求和
            out = proj_stack.sum(dim=2)
        else:
            if self.random_routing:
                # B4: 随机选 Top-K 个路由头
                logits = torch.randn(B, N, self.num_routed, device=x.device)
                probs = F.softmax(logits, dim=-1)
            else:
                # 拼接 [x_t ; p_i] 送入路由网络打分
                x_exp = x.unsqueeze(2).expand(B, N, self.num_routed, D)
                p_exp = self.pattern_emb.view(1, 1, self.num_routed, D).expand(B, N, self.num_routed, D)
                router_in = torch.cat([x_exp, p_exp], dim=-1)  # [B, N, R, 2D]
                logits = self.router(router_in).squeeze(-1)     # [B, N, R]
                probs = F.softmax(logits, dim=-1)

            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

            # 构造稀疏路由权重矩阵 [B, N, R]
            route_mask = torch.zeros_like(probs)
            route_mask.scatter_(-1, topk_idx, topk_weights)

            # 统计各路由头被选中的频率
            with torch.no_grad():
                sel_bin = torch.zeros_like(probs)
                sel_bin.scatter_(-1, topk_idx, 1.0)
                routing_freq = sel_bin.mean(dim=(0, 1))  # [R]

            # 负载均衡损失 (参考 Switch / MoH)
            if not self.random_routing:
                f_i = sel_bin.mean(dim=(0, 1))
                p_i = probs.mean(dim=(0, 1))
                aux_loss = self.num_routed * torch.sum(f_i * p_i)

            routed_stack = proj_stack[:, :, self.routed_indices, :]  # [B, N, R, D]
            routed_out = torch.sum(routed_stack * route_mask.unsqueeze(-1), dim=2)

            if self.has_shared_h1:
                shared_out = proj_stack[:, :, 0, :]
                if not self.random_routing:
                    alphas = F.softmax(self.alpha_net(x), dim=-1)  # [B, N, 2]
                    out = alphas[:, :, 0:1] * shared_out + alphas[:, :, 1:2] * routed_out
                else:
                    out = 0.5 * shared_out + 0.5 * routed_out
            else:
                out = routed_out

        return out, updated_global, aux_loss, routing_freq


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, seq_len: int, variant: str):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MoSHAttention(d_model=d_model, n_heads=n_heads, seq_len=seq_len, variant=variant)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, global_tokens: Optional[torch.Tensor]):
        attn_out, global_tokens, aux_loss, r_freq = self.attn(self.ln1(x), global_tokens)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, global_tokens, aux_loss, r_freq


class MoSHModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        seq_len: int = 128,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 512,
        variant: str = "MoSH_full",
        num_global_tokens: int = 4,
    ):
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, seq_len, variant)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.has_global = any(b.attn.has_h8 for b in self.blocks)
        if self.has_global:
            self.global_init = nn.Parameter(torch.randn(1, num_global_tokens, d_model) * 0.02)

    def forward(self, idx: torch.Tensor):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        g = self.global_init.expand(B, -1, -1) if self.has_global else None

        total_aux = torch.tensor(0.0, device=idx.device)
        layer_freqs = []
        for blk in self.blocks:
            x, g, aux, r_freq = blk(x, g)
            total_aux = total_aux + aux
            if r_freq is not None:
                layer_freqs.append(r_freq.detach().cpu().tolist())

        logits = self.head(self.ln_f(x))
        return logits, total_aux / len(self.blocks), layer_freqs


# =========================================================
# 4. 训练与评估主循环
# =========================================================
def train_and_eval(
    variant: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seq_len: int = 128,
) -> Dict:
    torch.manual_seed(seed)
    model = MoSHModel(
        vocab_size=32, seq_len=seq_len, n_layers=4, d_model=256, n_heads=8, d_ff=512, variant=variant
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        x, y = generate_associative_recall_batch(batch_size, seq_len, 32, device)
        logits, aux_loss, _ = model(x)
        # 仅在最后一个位置预测召回的 value
        loss = F.cross_entropy(logits[:, -1, :], y) + 0.01 * aux_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % max(1, steps // 5) == 0 or step == steps:
            acc = (logits[:, -1, :].argmax(dim=-1) == y).float().mean().item()
            elapsed = time.time() - t0
            print(f"[{variant} | seed={seed}] step {step}/{steps} | loss={loss.item():.4f} | train_acc={acc*100:.1f}% | {elapsed:.1f}s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()  # 等 GPU 真正算完再停表，否则计时会偏小
    train_time = time.time() - t0

    # 评估 (1000 个独立测试样本)
    model.eval()
    correct, total = 0, 0
    all_freqs = []
    with torch.no_grad():
        for _ in range(20):
            x, y = generate_associative_recall_batch(50, seq_len, 32, device)
            logits, _, layer_freqs = model(x)
            correct += (logits[:, -1, :].argmax(dim=-1) == y).sum().item()
            total += y.size(0)
            if layer_freqs:
                all_freqs.append(layer_freqs)

    eval_acc = correct / total
    avg_routing_freq = None
    if all_freqs:
        avg_routing_freq = torch.tensor(all_freqs).mean(dim=0).tolist()  # [n_layers, num_routed]

    return {
        "variant": variant,
        "seed": seed,
        "params_M": round(num_params / 1e6, 3),
        "eval_acc_pct": round(eval_acc * 100, 2),
        "train_time_s": round(train_time, 1),
        "ms_per_step": round(train_time / steps * 1000, 2),
        "routing_freq_per_layer": avg_routing_freq,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500, help="每组训练步数")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        default=["B1_dense", "B2_sparse_all", "B3_moh", "B4_random_route", "B5_no_global", "MoSH_full"],
    )
    parser.add_argument("--out_dir", type=str, default="mosh_task1_results")
    parser.add_argument("--seq_len", type=int, default=128, help="合成序列长度（默认 128；调小 = 降低难度）")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | PyTorch {torch.__version__}", flush=True)

    csv_path = os.path.join(args.out_dir, "results_task1.csv")
    json_path = os.path.join(args.out_dir, "routing_stats.json")

    # 断点续跑：out_dir 里已有结果的 (variant, seed) 直接跳过（前提：步数/超参一致）
    all_results = []
    done = set()
    if os.path.exists(csv_path) and os.path.exists(json_path):
        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                done = {(r["variant"], str(r["seed"])) for r in csv.DictReader(f)}
            with open(json_path, "r", encoding="utf-8") as f:
                all_results = json.load(f)
            print(f"[resume] 发现已完成 {len(done)} 组：{sorted(done)}，将跳过它们", flush=True)
        except Exception as e:
            print(f"[resume] 读取已有结果失败（{e}），从头开始", flush=True)
            all_results, done = [], set()

    for variant in args.groups:
        for seed in args.seeds:
            if (variant, str(seed)) in done:
                print(f"==> SKIP {variant} (seed={seed}): already done", flush=True)
                continue
            res = train_and_eval(variant, seed, args.steps, args.batch_size, args.lr, device, seq_len=args.seq_len)
            all_results.append(res)
            done.add((variant, str(seed)))
            print(f"==> DONE {variant} (seed={seed}): Eval Acc = {res['eval_acc_pct']}%, Time = {res['train_time_s']}s\n", flush=True)

            # 每跑完一组立即落盘，防止中途中断丢数据
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["variant", "seed", "params_M", "eval_acc_pct", "train_time_s", "ms_per_step"]
                )
                writer.writeheader()
                for r in all_results:
                    writer.writerow({k: r[k] for k in writer.fieldnames})

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"全部实验完成！结果已保存至：{csv_path} 与 {json_path}")


if __name__ == "__main__":
    main()
