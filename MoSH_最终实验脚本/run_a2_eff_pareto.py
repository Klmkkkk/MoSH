#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A2 实验脚本（v2 审阅修订版）：推理 Prefill 基准 + 理论 FLOPs 账本 + 等延迟缩小 Dense Pareto 对照

依赖：与 run_a1_lm_16k.py (v2) 放在同一目录。

v2 修订清单：
  - [P0-1] 双重防护：(1) 底层 run_a1_lm_16k.get_chunk_sdpa_masks 已在 inference_mode(False) 下创建普通张量；
           (2) 本脚本在 [A2-1] 推理结束、进入 [A2-2] 训练计时前显式调用 _CHUNK_MASK_CACHE.clear()，彻底根除
           `RuntimeError: Inference tensors cannot be saved for backward`。
  - [M1]   run_train_pareto 精确扣除循环内周期性 evaluate_bpc 耗时，train_ms_per_step 为严格纯训练单步耗时，
           并额外落盘 pure_train_sec / eval_sec / wall_sec。
  - [M2]   理论 FLOPs 账本新增 compute_mode / active_head_ratio / ideal_active_attn_gflops / ideal_total_gflops，
           明确区分“当前实现全算 8 头（all_heads_computed）”与“理想零开销真跳过下界（未实现）”。
  - [M3]   --pos_type 新增 auto 模式（seq_len<=4096 自动用 learned 对齐 4K 主表，seq_len>4096 自动用 rope 对齐 A1 16K），
           仍支持显式指定 rope 或 learned。
  - [M4]   run_train_pareto 断点签名补齐 dataset / batch_size / grad_accum / lr / top_k / route_scale。
  - [M5/M6] 默认 --specs 纳入 MoSH_no_routing；Longformer_ar 明确标注为 Longformer-style 重实现。

推荐执行命令：
  # 1) 零成本打印 4096 & 16384 理论 FLOPs 账本（含全算 vs 理想活跃下界）
  python run_a2_eff_pareto.py --mode flops_only

  # 2) L4 上一键跑完推理 Prefill + 训练等延迟摸底（--pos_type auto 自动 4K=learned, 16K=rope；也可显式 --pos_type rope）
  python run_a2_eff_pareto.py --mode bench_infer --seq_lens 4096 16384 --pos_type auto --out_dir a2_eff_out

  # 3) T4 上训练 4096 等延迟缩小 Dense Pareto 对照（对齐论文主表 4096 learned_pos, 3000步）
  python run_a2_eff_pareto.py --mode train_pareto --dataset enwik8 --seq_len 4096 --pos_type learned \
      --steps 3000 --batch_size 8 --grad_accum 2 \
      --pareto_configs Dense_L2_d256 Dense_L3_d256 Dense_L4_d192 --seeds 0 1 --out_dir a2_pareto_4k

  # 4) L4 上训练 16K 等延迟缩小 Dense Pareto 对照（对齐 A1 16K rope, 3000步）
  python run_a2_eff_pareto.py --mode train_pareto --dataset enwik8 --seq_len 16384 --pos_type rope \
      --steps 3000 --batch_size 4 --grad_accum 1 \
      --pareto_configs Dense_L2_d256 Dense_L3_d256 Dense_L4_d192 --seeds 0 1 --out_dir a2_pareto_16k
"""

import argparse
import csv
import gc
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from run_a1_lm_16k import (
    _CHUNK_MASK_CACHE,
    LONGFORMER_AR_SCHEDULE,
    UnifiedByteLM,
    evaluate_bpc,
    get_amp_dtype,
    get_autocast_ctx,
    make_grad_scaler,
    prepare_byte_corpus,
    sample_lm_batch,
)


# =========================================================
# 0. 候选架构规格表（主架构 + Longformer-style 重实现 + 缩小版 Dense）
# =========================================================
# (name, variant, n_layers, d_model, n_heads, d_ff)
MODEL_SPECS: Dict[str, Tuple[str, int, int, int, int]] = {
    "B1_dense":         ("B1_dense",         4, 256, 8, 512),
    "B5_no_routing":    ("B5_no_routing",    4, 256, 8, 512),
    "MoSH_no_routing":  ("MoSH_no_routing",  4, 256, 8, 512),
    "Longformer_ar":    ("Longformer_ar",    4, 256, 8, 512),
    "Longformer_fixed": ("Longformer_fixed", 4, 256, 8, 512),
    "B5_nr_win":        ("B5_nr_win",        4, 256, 8, 512),
    "B5_no_global":     ("B5_no_global",     4, 256, 8, 512),
    "MoSH_full":        ("MoSH_full",        4, 256, 8, 512),
    # 等算力 / 等延迟缩小版 Dense 候选（用于画 Quality-Latency Pareto 前沿）
    "Dense_L3_d256":    ("B1_dense",         3, 256, 8, 512),
    "Dense_L2_d256":    ("B1_dense",         2, 256, 8, 512),
    "Dense_L4_d192":    ("B1_dense",         4, 192, 6, 384),
    "Dense_L4_d160":    ("B1_dense",         4, 160, 5, 320),
    "Dense_L3_d192":    ("B1_dense",         3, 192, 6, 384),
}


def resolve_pos_type(pos_type_arg: str, seq_len: int) -> str:
    """[M3] auto 模式：seq_len<=4096 对齐 4K learned 主表，seq_len>4096 对齐 16K rope。"""
    if pos_type_arg == "auto":
        return "learned" if seq_len <= 4096 else "rope"
    return pos_type_arg


# =========================================================
# 1. 精确理论活跃键数与前向 FLOPs 账本（全算 FLOPs + 理想活跃下界）
# =========================================================
def causal_window_pairs(N: int, w: int) -> float:
    w_eff = min(N, w)
    return float(w_eff * (w_eff + 1) // 2 + (N - w_eff) * w_eff)


def causal_dilated_window_pairs(N: int, w: int, d: int) -> float:
    m = N // d
    return d * causal_window_pairs(m, w)


def causal_strided_pairs(N: int, s: int) -> float:
    m = N // s
    return float(s * (m * (m + 1) // 2))


def causal_block_global_pairs(N: int, C: int = 64) -> float:
    M = N // C
    total = 0.0
    for m in range(M):
        total += (m + 1) + (C - 1) * (m + 2)
    return total


def compute_theoretical_flops(
    spec_name: str, seq_len: int, vocab_size: int = 256, top_k: int = 4, num_global: int = 4, chunk_size: int = 64
) -> Dict:
    """
    [M2] 计算单条长度为 seq_len 的序列的前向理论 FLOPs（1 MAC = 2 FLOPs）：
      - attn_gflops / total_gflops : 当前实际执行口径（路由变体当前软掩码实现全算全部 8 个头，标记为 all_heads_computed）；
      - active_head_ratio          : 路由版名义活跃头比例（B5_no_global=top_k/8, MoSH_full=(1+top_k)/8；其余为 1.0）；
      - ideal_active_attn_gflops   : 若未选中路由头在理想零开销下完全跳过计算的理论注意力下界（当前未实现）；
      - ideal_total_gflops         : ideal_active_attn_gflops + non_attn_gflops（理想零开销总前向 FLOPs 下界）。
    """
    variant, L, d, H, d_ff = MODEL_SPECS[spec_name]
    Dh = d // H
    N = seq_len

    total_pairs = 0.0
    ideal_active_pairs = 0.0

    for l in range(L):
        if variant == "B1_dense":
            p_l = H * (N * (N + 1) / 2.0)
            total_pairs += p_l
            ideal_active_pairs += p_l
        elif variant in ("B5_no_routing", "B5_no_global"):
            p_l = 0.0
            for w in (8, 16, 32, 64):
                p_l += causal_window_pairs(N, w)
            for s in (4, 8, 16, 64):
                p_l += causal_strided_pairs(N, s)
            total_pairs += p_l
            if variant == "B5_no_global":
                ideal_active_pairs += p_l * (min(top_k, H) / float(H))
            else:
                ideal_active_pairs += p_l
        elif variant == "B5_nr_win":
            p_l = sum(causal_window_pairs(N, w) for w in (8, 16, 32, 64, 8, 16, 32, 64))
            total_pairs += p_l
            ideal_active_pairs += p_l
        elif variant == "B5_nr_str":
            p_l = sum(causal_strided_pairs(N, s) for s in (4, 8, 16, 64, 4, 8, 16, 64))
            total_pairs += p_l
            ideal_active_pairs += p_l
        elif variant == "Longformer_ar":
            w_cur, n_dil, d_cur = LONGFORMER_AR_SCHEDULE[min(l, len(LONGFORMER_AR_SCHEDULE) - 1)]
            p_l = (H - n_dil) * causal_window_pairs(N, w_cur)
            if n_dil > 0:
                p_l += n_dil * causal_dilated_window_pairs(N, w_cur, d_cur)
            total_pairs += p_l
            ideal_active_pairs += p_l
        elif variant == "Longformer_fixed":
            p_l = H * causal_window_pairs(N, 128)
            total_pairs += p_l
            ideal_active_pairs += p_l
        else:
            # MoSH_no_routing / MoSH_full: H1(block64常开) + 7路由头(win 8/32/64 + str 4/16/64 + H8)
            p_h1 = causal_block_global_pairs(N, chunk_size)
            p_r = 0.0
            for w in (8, 32, 64):
                p_r += causal_window_pairs(N, w)
            for s in (4, 16, 64):
                p_r += causal_strided_pairs(N, s)
            M = N // chunk_size
            p_r += N * (num_global + 1) + M * num_global * (num_global + chunk_size) + num_global * (M * (M + 1) / 2.0)
            total_pairs += p_h1 + p_r
            if variant == "MoSH_full":
                ideal_active_pairs += p_h1 + p_r * (min(top_k, 7) / 7.0)
            else:
                ideal_active_pairs += p_h1 + p_r

    attn_flops = 4.0 * Dh * total_pairs
    ideal_active_attn_flops = 4.0 * Dh * ideal_active_pairs
    lin_flops_per_layer = 2.0 * N * (4.0 * d * d + 2.0 * d * d_ff)
    router_flops = 0.0
    if variant == "B5_no_global":
        router_flops = L * 2.0 * N * (d * 64 + 64 * 8)
        active_head_ratio = min(top_k, H) / float(H)
        compute_mode = "all_heads_computed(routed_soft)"
    elif variant == "MoSH_full":
        router_flops = L * 2.0 * N * (d * 64 + 64 * 7 + d * 2)
        active_head_ratio = (1 + min(top_k, 7)) / float(H)
        compute_mode = "all_heads_computed(routed_soft)"
    else:
        active_head_ratio = 1.0
        compute_mode = "all_heads_computed(static)"

    lm_head_flops = 2.0 * N * d * vocab_size
    non_attn_flops = L * lin_flops_per_layer + router_flops + lm_head_flops
    total_flops = attn_flops + non_attn_flops
    ideal_total_flops = ideal_active_attn_flops + non_attn_flops

    avg_keys_per_tok_layer = total_pairs / (L * N)
    return {
        "spec": spec_name,
        "seq_len": N,
        "L_d_H": f"L{L}-d{d}-H{H}",
        "compute_mode": compute_mode,
        "active_head_ratio": round(active_head_ratio, 4),
        "avg_keys_per_tok_layer": round(avg_keys_per_tok_layer, 1),
        "attn_gflops": round(attn_flops / 1e9, 4),
        "non_attn_gflops": round(non_attn_flops / 1e9, 4),
        "total_gflops": round(total_flops / 1e9, 4),
        "attn_share_pct": round(attn_flops / total_flops * 100.0, 1),
        "ideal_active_attn_gflops": round(ideal_active_attn_flops / 1e9, 4),
        "ideal_total_gflops": round(ideal_total_flops / 1e9, 4),
    }


def run_flops_report(seq_lens: List[int], specs: List[str], out_dir: str, top_k: int = 4):
    os.makedirs(out_dir, exist_ok=True)
    all_rows = []
    for N in seq_lens:
        b1 = compute_theoretical_flops("B1_dense", N, top_k=top_k)
        print(f"\n================ 理论前向 FLOPs 账本 (seq_len={N}, 单条序列, top_k={top_k}) ================")
        print("注：Attn(GF)/Total(GF) 为当前实际全算口径（路由版软掩码仍全算 8 头）；IdealTot 为理想零开销跳过下界（未实现）。")
        print(f"{'Model Spec':<18} {'ActRatio':>8} {'Keys/t/L':>9} {'Attn(GF)':>9} {'Total(GF)':>10} {'Attn%':>6} {'Tot省':>7} {'IdealTot':>9} {'Idl省':>7}")
        print("-" * 96)
        for sp in specs:
            r = compute_theoretical_flops(sp, N, top_k=top_k)
            r["attn_speedup_vs_b1"] = round(b1["attn_gflops"] / max(r["attn_gflops"], 1e-9), 2)
            r["total_speedup_vs_b1"] = round(b1["total_gflops"] / max(r["total_gflops"], 1e-9), 2)
            r["ideal_total_speedup_vs_b1"] = round(b1["total_gflops"] / max(r["ideal_total_gflops"], 1e-9), 2)
            all_rows.append(r)
            print(
                f"{r['spec']:<18} {r['active_head_ratio']*100:>7.1f}% {r['avg_keys_per_tok_layer']:>9.1f} "
                f"{r['attn_gflops']:>9.4f} {r['total_gflops']:>10.4f} "
                f"{r['attn_share_pct']:>5.1f}% {r['total_speedup_vs_b1']:>6.2f}x "
                f"{r['ideal_total_gflops']:>9.4f} {r['ideal_total_speedup_vs_b1']:>6.2f}x"
            )
    csv_p = os.path.join(out_dir, "a2_theoretical_flops.csv")
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n理论 FLOPs 账本已保存至: {csv_p}\n", flush=True)


# =========================================================
# 2. 推理 Prefill Benchmark + 训练等延迟候选摸底（修复 P0-1）
# =========================================================
def build_model_from_spec(spec_name: str, seq_len: int, pos_type: str, top_k: int = 4, route_scale: float = 8.0) -> UnifiedByteLM:
    variant, L, d, H, d_ff = MODEL_SPECS[spec_name]
    return UnifiedByteLM(
        variant=variant, seq_len=seq_len, pos_type=pos_type,
        n_layers=L, d_model=d, n_heads=H, d_ff=d_ff,
        top_k=top_k, route_scale=route_scale,
    )


def run_bench_infer_and_train_match(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    os.makedirs(args.out_dir, exist_ok=True)

    run_flops_report(args.seq_lens, args.specs, args.out_dir, top_k=args.top_k)

    infer_rows = []
    print(f"=== [A2-1] 推理 Prefill 基准 (device={device}, dtype={amp_dtype}, PyTorch {torch.__version__}) ===")
    for N in args.seq_lens:
        pos_eff = resolve_pos_type(args.pos_type, N)
        for bs in args.infer_batches:
            print(f"\n--- Prefill Bench: seq_len={N}, pos_type={pos_eff}, batch_size={bs} (total_toks={N*bs:,}) ---")
            print(f"{'Model Spec':<18} {'Params(M)':>9} {'Prefill(ms)':>12} {'vs B1':>8} {'tok/s':>12} {'Peak(MB)':>10}")
            print("-" * 76)
            b1_ms = None
            for sp in args.specs:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                model = build_model_from_spec(sp, N, pos_eff, args.top_k, args.route_scale).to(device).eval()
                p_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
                x = torch.randint(0, 256, (bs, N), device=device)

                with torch.inference_mode():
                    for _ in range(args.warmup_iters):
                        with get_autocast_ctx(use_amp, amp_dtype):
                            _ = model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    for _ in range(args.bench_iters):
                        with get_autocast_ctx(use_amp, amp_dtype):
                            _ = model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) / args.bench_iters * 1000.0
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                tok_s = (bs * N) / (ms / 1000.0)
                if b1_ms is None:
                    b1_ms = ms
                spd = b1_ms / max(ms, 1e-9)
                print(f"{sp:<18} {p_m:>9.3f} {ms:>12.2f} {spd:>7.2f}x {tok_s:>12,.0f} {peak_mb:>10.1f}", flush=True)
                infer_rows.append({
                    "seq_len": N, "batch_size": bs, "pos_type": pos_eff, "dtype": str(amp_dtype).replace("torch.", ""),
                    "spec": sp, "params_M": p_m, "prefill_ms": round(ms, 3), "speedup_vs_b1": round(spd, 3),
                    "tokens_per_sec": round(tok_s, 1), "peak_mem_MB": round(peak_mb, 1),
                })
                del model, x
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    infer_csv = os.path.join(args.out_dir, "a2_infer_prefill_bench.csv")
    with open(infer_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(infer_rows[0].keys()))
        w.writeheader()
        w.writerows(infer_rows)

    # [P0-1 防护 2] 显式清空全局窗口掩码缓存，再进入 [A2-2] autograd 训练计时
    _CHUNK_MASK_CACHE.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 训练单步耗时摸底（纯训练单步计时，不含任何 eval）
    train_rows = []
    print(f"\n=== [A2-2] 纯训练单步耗时摸底（寻找与 B5_no_routing 等延迟的缩小版 Dense） ===")
    for N in args.seq_lens:
        pos_eff = resolve_pos_type(args.pos_type, N)
        bs, ga = (8, 2) if N <= 4096 else (4, 1)  # 4096 & 16384 统一 65,536 tok/step
        if N < 4096:
            bs, ga = 2, 1  # CPU/冒烟短长度友好
        print(f"\n--- Train Step Match: seq_len={N}, pos_type={pos_eff}, batch={bs}x{ga} ({bs*ga*N:,} tok/step) ---")
        print(f"{'Model Spec':<18} {'Params(M)':>9} {'ms/step':>10} {'vs B1':>8} {'tok/s':>11} {'Peak(MB)':>10}")
        print("-" * 74)
        b1_ms = None
        for sp in args.specs:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            model = build_model_from_spec(sp, N, pos_eff, args.top_k, args.route_scale).to(device)
            p_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
            opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
            scaler = make_grad_scaler(use_scaler)
            x = torch.randint(0, 256, (bs, N), device=device)
            y = torch.randint(0, 256, (bs, N), device=device)

            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                for _ in range(ga):
                    with get_autocast_ctx(use_amp, amp_dtype):
                        logits, aux = model(x)
                        loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / ga
                    scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            for _ in range(args.bench_iters):
                opt.zero_grad(set_to_none=True)
                for _ in range(ga):
                    with get_autocast_ctx(use_amp, amp_dtype):
                        logits, aux = model(x)
                        loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / ga
                    scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / args.bench_iters * 1000.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            tok_s = (bs * ga * N) / (ms / 1000.0)
            if b1_ms is None:
                b1_ms = ms
            spd = b1_ms / max(ms, 1e-9)
            print(f"{sp:<18} {p_m:>9.3f} {ms:>10.1f} {spd:>7.2f}x {tok_s:>11,.0f} {peak_mb:>10.1f}", flush=True)
            train_rows.append({
                "seq_len": N, "batch": f"{bs}x{ga}", "pos_type": pos_eff, "dtype": str(amp_dtype).replace("torch.", ""),
                "spec": sp, "params_M": p_m, "train_ms_per_step": round(ms, 2), "speedup_vs_b1": round(spd, 3),
                "tokens_per_sec": round(tok_s, 1), "peak_mem_MB": round(peak_mb, 1),
            })
            del model, opt, x, y
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    train_csv = os.path.join(args.out_dir, "a2_train_latency_match.csv")
    with open(train_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()))
        w.writeheader()
        w.writerows(train_rows)
    print(f"\nA2 推理与训练摸底全部完成！结果已保存至:\n  - {infer_csv} ({len(infer_rows)} 行)\n  - {train_csv} ({len(train_rows)} 行)")


# =========================================================
# 3. 等延迟缩小版 Dense Pareto 训练（纯训练计时，不含周期 eval）
# =========================================================
def make_pareto_key(r: Dict) -> Tuple:
    return (
        str(r["spec"]),
        str(r["dataset"]),
        int(r["seq_len"]),
        str(r["pos_type"]),
        int(r["seed"]),
        int(r["steps"]),
        int(r.get("batch_size", -1)),
        int(r.get("grad_accum", -1)),
        round(float(r.get("lr", -1.0)), 8),
    )


def run_train_pareto(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_dtype(device)
    os.makedirs(args.out_dir, exist_ok=True)
    pos_eff = resolve_pos_type(args.pos_type, args.seq_len)
    tr, va, te = prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

    csv_p = os.path.join(args.out_dir, "a2_pareto_train_results.csv")
    json_p = os.path.join(args.out_dir, "a2_pareto_train_details.json")
    all_res, done_keys = [], set()
    if os.path.exists(json_p):
        with open(json_p, "r", encoding="utf-8") as f:
            all_res = json.load(f)
        done_keys = {make_pareto_key(r) for r in all_res}
        print(f"[resume] 跳过已完成 {len(done_keys)} 组。\n", flush=True)

    fields = [
        "spec", "dataset", "seq_len", "pos_type", "seed", "steps", "batch_size", "grad_accum", "lr",
        "params_M", "attn_gflops", "total_gflops", "val_bpc", "test_bpc",
        "train_ms_per_step", "pure_train_sec", "eval_sec", "wall_sec", "prefill_b1_ms", "peak_mem_MB",
    ]
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len

    for sp in args.pareto_configs:
        fl = compute_theoretical_flops(sp, args.seq_len, top_k=args.top_k)
        for seed in args.seeds:
            cur_key = (
                str(sp), str(args.dataset), int(args.seq_len), str(pos_eff),
                int(seed), int(args.steps), int(args.batch_size), int(args.grad_accum), round(float(args.lr), 8),
            )
            if cur_key in done_keys:
                continue
            _CHUNK_MASK_CACHE.clear()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = build_model_from_spec(sp, args.seq_len, pos_eff, args.top_k, args.route_scale).to(device)
            p_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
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
            eval_sec = 0.0  # [M1] 精确扣除周期性验证耗时

            for step in range(1, args.steps + 1):
                opt.zero_grad(set_to_none=True)
                for _ in range(args.grad_accum):
                    x, y = sample_lm_batch(tr, args.batch_size, args.seq_len, rng, device)
                    with get_autocast_ctx(use_amp, amp_dtype):
                        logits, aux = model(x)
                        loss = (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / args.grad_accum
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
                    vbpc = evaluate_bpc(model, va, args.seq_len, args.batch_size, 32, device, use_amp, amp_dtype)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    eval_sec += time.perf_counter() - te0
                    wall_el = time.perf_counter() - t0
                    pure_el = max(wall_el - eval_sec, 1e-6)
                    print(
                        f"[Pareto {sp:<14} | s={seed}] step {step:4d}/{args.steps} | val_bpc={vbpc:.4f} "
                        f"| pure_train={pure_el/step*1000.0:.1f} ms/st ({(step*toks_per_step)/pure_el:,.0f} tok/s) | wall={wall_el:.1f}s",
                        flush=True,
                    )

            if device.type == "cuda":
                torch.cuda.synchronize()
            wall_sec = time.perf_counter() - t0
            pure_train_sec = max(wall_sec - eval_sec, 1e-6)
            train_ms = pure_train_sec / args.steps * 1000.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

            full_chunks = (len(va) - 1) // args.seq_len
            val_bpc = evaluate_bpc(model, va, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype)
            test_bpc = evaluate_bpc(model, te, args.seq_len, args.batch_size, full_chunks, device, use_amp, amp_dtype)

            model.eval()
            x1 = torch.randint(0, 256, (1, args.seq_len), device=device)
            with torch.inference_mode():
                for _ in range(3):
                    with get_autocast_ctx(use_amp, amp_dtype):
                        _ = model(x1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                for _ in range(10):
                    with get_autocast_ctx(use_amp, amp_dtype):
                        _ = model(x1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                prefill_b1_ms = (time.perf_counter() - tp0) / 10.0 * 1000.0

            _CHUNK_MASK_CACHE.clear()
            rec = {
                "spec": sp, "dataset": args.dataset, "seq_len": int(args.seq_len), "pos_type": pos_eff,
                "seed": int(seed), "steps": int(args.steps), "batch_size": int(args.batch_size),
                "grad_accum": int(args.grad_accum), "lr": float(args.lr), "params_M": p_m,
                "attn_gflops": fl["attn_gflops"], "total_gflops": fl["total_gflops"],
                "val_bpc": val_bpc, "test_bpc": test_bpc,
                "train_ms_per_step": round(train_ms, 2), "pure_train_sec": round(pure_train_sec, 2),
                "eval_sec": round(eval_sec, 2), "wall_sec": round(wall_sec, 2),
                "prefill_b1_ms": round(prefill_b1_ms, 2), "peak_mem_MB": round(peak_mb, 1),
            }
            all_res.append(rec)
            done_keys.add(cur_key)
            print(
                f"==> DONE {sp} (s={seed}): Val={val_bpc:.4f}, Test={test_bpc:.4f}, "
                f"PureTrain={train_ms:.1f} ms/st, Prefill(B=1)={prefill_b1_ms:.2f} ms\n",
                flush=True,
            )
            with open(csv_p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for item in all_res:
                    w.writerow({k: item.get(k, "") for k in fields})
            with open(json_p, "w", encoding="utf-8") as f:
                json.dump(all_res, f, indent=2, ensure_ascii=False)
            del model, opt, x1
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"Pareto 训练全部完成！结果已保存至: {csv_p}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["flops_only", "bench_infer", "train_pareto"])
    parser.add_argument("--seq_lens", type=int, nargs="+", default=[4096, 16384], help="flops_only / bench_infer 使用的序列长度")
    parser.add_argument("--infer_batches", type=int, nargs="+", default=[1, 4], help="推理 Prefill batch size 列表")
    parser.add_argument("--pos_type", type=str, default="auto", choices=["auto", "rope", "learned"], help="auto: <=4096用learned, >4096用rope")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--route_scale", type=float, default=8.0)
    parser.add_argument("--warmup_iters", type=int, default=5)
    parser.add_argument("--bench_iters", type=int, default=15)
    parser.add_argument(
        "--specs", type=str, nargs="+",
        default=[
            "B1_dense", "B5_no_routing", "MoSH_no_routing", "Longformer_ar", "Longformer_fixed",
            "B5_nr_win", "B5_no_global", "MoSH_full",
            "Dense_L3_d256", "Dense_L2_d256", "Dense_L4_d192", "Dense_L4_d160",
        ],
    )
    # train_pareto 专用参数
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--log_interval", type=int, default=300)
    parser.add_argument("--pareto_configs", type=str, nargs="+", default=["Dense_L2_d256", "Dense_L3_d256", "Dense_L4_d192"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out_dir", type=str, default="a2_eff_out")
    args = parser.parse_args()

    if args.mode == "flops_only":
        run_flops_report(args.seq_lens, args.specs, args.out_dir, top_k=args.top_k)
    elif args.mode == "bench_infer":
        run_bench_infer_and_train_match(args)
    else:
        run_train_pareto(args)


if __name__ == "__main__":
    main()
