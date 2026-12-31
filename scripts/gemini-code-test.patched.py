#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
MoSH 16K 多模式混合实验：选头热图绘制 + 免训练跨模式路由因果干预分析脚本

功能：
  1. 读取 results_multimode_details.json，绘制 MoSH_full 的 4层×3模式×7路由头选择频率热图与逐层净 CMI 图
     （支持 --lang zh 用于中文毕设，--lang en 用于英文投稿）。
  2. 加载已保存的 MoSH_full checkpoint，在验证集上执行 6 组免训练路由因果干预（两遍前向，避免层间污染）：
       - clean             : 正常前向基线
       - within_mode_mean  : 保留模式间分化，将同模式内各 token 路由 logits 替换为该模式均值（剥离模式内动态性）
       - patch_TXT<-PER    : 仅将 TXT 位置路由 logits 替换为同层真实 PER logits（检验 TXT 对专属头的因果依赖）
       - patch_PER<-TXT    : 仅将 PER 位置路由 logits 替换为同层真实 TXT logits（检验 PER 对专属头的因果依赖）
       - patch_RET<-TXT    : 仅将 RET 位置路由 logits 替换为同层真实 TXT logits（检验 RET 对专属头的因果依赖）
       - same_pos_roll     : 在精确相同位置 t 上沿 batch 维循环错位 logits（保位置边际分布、破内容对齐）
       - random_logits     : 将路由 logits 替换为标准正态噪声（随机 Top-K 下界）

使用示例：
  # 仅画热图与逐层 CMI 图（无需加载权重，1 秒完成）：
  python analyze_multimode_causal.py --json_path results_multimode_details.json --out_dir analysis_out --lang zh

  # 全套运行（画图 + 对 s0/s1 两个 MoSH_full 权重做因果干预）：
  python analyze_multimode_causal.py \
      --model_script C:\Users\chuny\Desktop\gemini-code-mixed.py \
      --json_path results_multimode_details.json \
      --ckpts checkpoints/ckpt_MoSH_full_s0_N16384.pt checkpoints/ckpt_MoSH_full_s1_N16384.pt \
      --dataset enwik8 --data_dir data --eval_batches 6 --batch_size 4 \
      --out_dir analysis_out --lang zh
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


MODE_TXT = 0
MODE_PER = 1
MODE_RET = 2

ROUTED_HEAD_LABELS = [
    "H2\n(w=8)", "H3\n(w=32)", "H4\n(w=64)",
    "H5\n(s=4)", "H6\n(s=16)", "H7\n(s=64)",
    "H8\n(global)",
]


def setup_matplotlib_fonts(lang: str = "zh"):
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = [
            "SimHei", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False


def load_module_from_path(script_path: str):
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"未找到模型脚本: {script_path}")
    spec = importlib.util.spec_from_file_location("multimode_mosh_mod", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safe_torch_load(ckpt_path: str, device: torch.device) -> Dict:
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


# =========================================================
# 1. 绘制 4层 × 3模式 选头分化热图 & 逐层精确 CMI 图
# =========================================================
def plot_routing_heatmaps_and_cmi(json_path: str, out_dir: str, lang: str = "zh"):
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    mosh_recs = [r for r in records if r.get("variant") == "MoSH_full" and r.get("dynamic_diag")]
    if not mosh_recs:
        print(f"[Warn] 在 {json_path} 中未找到包含 dynamic_diag 的 MoSH_full 记录，跳过热图绘制。")
        return

    freqs = np.stack([np.array(r["dynamic_diag"]["regime_routing_freq"], dtype=np.float64) for r in mosh_recs], axis=0)
    mean_freq = freqs.mean(axis=0)  # [L, 3, 7]
    std_freq = freqs.std(axis=0, ddof=1) if len(mosh_recs) > 1 else np.zeros_like(mean_freq)

    cmi_all_l = np.mean([r["dynamic_diag"]["exact_all"]["cmi_excess_per_layer"] for r in mosh_recs], axis=0)
    cmi_tp_l = np.mean([r["dynamic_diag"]["exact_txt_per"]["cmi_excess_per_layer"] for r in mosh_recs], axis=0)
    js_all_l = np.mean([r["dynamic_diag"]["exact_all"]["js_excess_per_layer"] for r in mosh_recs], axis=0)

    n_layers = mean_freq.shape[0]
    mode_labels = ["TXT\n(局部文本)", "PER\n(跨距周期)", "RET\n(长距召回)"] if lang == "zh" else ["TXT\n(Local LM)", "PER\n(Periodic)", "RET\n(Recall)"]

    # --- 图 1：2x2 逐层路由选择频率热图 ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), constrained_layout=True)
    axes_flat = axes.ravel()
    im = None
    for l in range(min(4, n_layers)):
        ax = axes_flat[l]
        mat = mean_freq[l] * 100.0  # 百分比显示更直观
        im = ax.imshow(mat, vmin=0.0, vmax=100.0, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(ROUTED_HEAD_LABELS)))
        ax.set_xticklabels(ROUTED_HEAD_LABELS, fontsize=9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(mode_labels, fontsize=9.5)

        if lang == "zh":
            title = f"第 {l} 层（L{l}）｜净 CMI={cmi_all_l[l]:.3f}b，TXT-PER 净 CMI={cmi_tp_l[l]:.3f}b"
        else:
            title = f"Layer {l} | Excess CMI={cmi_all_l[l]:.3f}b, TXT-PER={cmi_tp_l[l]:.3f}b"
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)

        for i in range(3):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if val >= 62.0 else "#1a1a1a"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
    cbar.set_label("Top-4 平均选中频率 (%)" if lang == "zh" else "Top-4 Selection Frequency (%)", fontsize=10)

    seeds_str = ",".join(str(r.get("seed", "?")) for r in mosh_recs)
    seq_len = mosh_recs[0].get("seq_len", 16384)
    suptitle = (
        f"MoSH_full（seq_len={seq_len}, seeds={seeds_str} 均值）逐层跨模式路由选择频率热图"
        if lang == "zh"
        else f"MoSH_full (seq_len={seq_len}, seeds={seeds_str} mean) Per-Layer Regime Routing Heatmaps"
    )
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold")

    hm_png = os.path.join(out_dir, f"fig_routing_heatmap_{lang}.png")
    hm_pdf = os.path.join(out_dir, f"fig_routing_heatmap_{lang}.pdf")
    fig.savefig(hm_png, dpi=300, bbox_inches="tight")
    fig.savefig(hm_pdf, bbox_inches="tight")
    plt.close(fig)

    # --- 图 2：逐层精确位置条件化净 CMI & 净 JS 柱状图 ---
    fig2, ax2 = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    x = np.arange(n_layers)
    w = 0.26
    b1 = ax2.bar(x - w, cmi_all_l, width=w, color="#1f77b4", label="全三模式 净 CMI (bits)" if lang == "zh" else "3-Mode Excess CMI (bits)")
    b2 = ax2.bar(x, cmi_tp_l, width=w, color="#ff7f0e", label="TXT vs PER 净 CMI (bits)" if lang == "zh" else "TXT vs PER Excess CMI (bits)")
    b3 = ax2.bar(x + w, js_all_l, width=w, color="#2ca02c", label="全三模式 净 JS 散度" if lang == "zh" else "3-Mode Excess JS Div.")
    ax2.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, label="S3_static_pos 纯位置零基线 (=0)" if lang == "zh" else "S3_static_pos Null (=0)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"L{l}" for l in range(n_layers)], fontsize=10)
    ax2.set_ylabel("扣除置换零假设后的净动态指标" if lang == "zh" else "Permutation-Corrected Excess Metric", fontsize=10)
    ax2.set_title(
        "MoSH_full 逐层精确位置条件化动态切换强度（对比 S3=0）" if lang == "zh"
        else "MoSH_full Per-Layer Exact-Position Dynamic Specialization (vs S3=0)",
        fontsize=11, fontweight="bold",
    )
    ax2.set_ylim(0, max(float(np.max(cmi_all_l)), float(np.max(js_all_l))) * 1.22)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, fontsize=8.8)

    cmi_png = os.path.join(out_dir, f"fig_layer_cmi_{lang}.png")
    cmi_pdf = os.path.join(out_dir, f"fig_layer_cmi_{lang}.pdf")
    fig2.savefig(cmi_png, dpi=300, bbox_inches="tight")
    fig2.savefig(cmi_pdf, bbox_inches="tight")
    plt.close(fig2)

    print(f"[Plot] 热图与逐层 CMI 图已保存:\n  - {hm_png}\n  - {cmi_png}", flush=True)
    print(f"[Plot] 逐层净 CMI (3-mode): {[round(float(v), 4) for v in cmi_all_l]} | (TXT-PER): {[round(float(v), 4) for v in cmi_tp_l]}")
    print(f"[Plot] 跨种子选中频率最大标准差: {float(std_freq.max())*100:.2f}% (种子间一致性参考)\n", flush=True)


# =========================================================
# 2. 免训练跨模式路由因果干预测试（两遍前向 + Clean Logits 缓存）
# =========================================================
INTERVENTIONS = [
    "clean",
    "within_mode_mean",
    "patch_TXT<-PER",
    "patch_PER<-TXT",
    "patch_RET<-TXT",
    "same_pos_roll",
    "random_logits",
]


def _apply_logit_intervention(
    clean_logits: torch.Tensor,
    regime: torch.Tensor,
    mode_name: str,
    gen_cpu: torch.Generator,
) -> torch.Tensor:
    """
    基于 Pass-1 缓存的 clean_logits ([B, N, C]) 与当前 batch 的 regime ([B, N]) 生成干预后的张量。
    仅修改对应模式位置，其余位置严格保留 clean_logits，杜绝副效应混杂。
    """
    if mode_name == "clean":
        return clean_logits

    out = clean_logits.clone()
    B, N, C = out.shape

    if mode_name == "within_mode_mean":
        for m_id in (MODE_TXT, MODE_PER, MODE_RET):
            mask = (regime == m_id)
            if mask.any():
                mean_vec = clean_logits[mask].float().mean(dim=0).to(clean_logits.dtype)
                out[mask] = mean_vec
        return out

    if mode_name in ("patch_TXT<-PER", "patch_PER<-TXT", "patch_RET<-TXT"):
        pair_map = {
            "patch_TXT<-PER": (MODE_TXT, MODE_PER),
            "patch_PER<-TXT": (MODE_PER, MODE_TXT),
            "patch_RET<-TXT": (MODE_RET, MODE_TXT),
        }
        dst_m, src_m = pair_map[mode_name]
        dst_mask = (regime == dst_m)
        src_mask = (regime == src_m)
        n_dst = int(dst_mask.sum().item())
        n_src = int(src_mask.sum().item())
        if n_dst > 0 and n_src > 0:
            src_pool = clean_logits[src_mask]  # [n_src, C]
            pick = torch.randint(0, n_src, (n_dst,), generator=gen_cpu).to(src_pool.device)
            out[dst_mask] = src_pool[pick]
        return out

    if mode_name == "same_pos_roll":
        if B < 2:
            return out
        # 沿 batch 维循环错位 1 位：保持每个精确位置 t 的边际路由分布，切断样本/内容对齐
        return torch.roll(clean_logits, shifts=1, dims=0)

    if mode_name == "random_logits":
        noise = torch.randn((B, N, C), generator=gen_cpu, dtype=torch.float32).to(device=out.device, dtype=out.dtype)
        sup_mask = (regime >= 0)
        out[sup_mask] = noise[sup_mask]
        return out

    raise ValueError(f"Unknown intervention: {mode_name}")


@torch.no_grad()
def run_causal_interventions_for_ckpt(
    ckpt_path: str,
    mod,
    val_arr: np.ndarray,
    args,
    device: torch.device,
) -> List[Dict]:
    ckpt = safe_torch_load(ckpt_path, device)
    ckpt_args = ckpt.get("args", {})
    variant = ckpt.get("variant", "MoSH_full")
    seed = ckpt.get("seed", -1)
    assert variant == "MoSH_full", f"因果干预脚本预期 MoSH_full 权重，收到: {variant}"

    seq_len = args.eval_seq_len if args.eval_seq_len is not None else int(ckpt_args.get("seq_len", 16384))
    period = int(ckpt_args.get("period", 129))
    min_recall_dist = int(ckpt_args.get("min_recall_dist", 256))
    loss_mode = str(ckpt_args.get("loss_mode", "balanced"))

    model = mod.MultiModeMoSHLM(
        variant=variant,
        seq_len=seq_len,
        router_type=str(ckpt_args.get("router_type", "mlp64")),
        top_k=int(ckpt_args.get("top_k", 4)),
        route_scale=float(ckpt_args.get("route_scale", 8.0)),
        num_global=int(ckpt_args.get("num_global", 8)),
        rope_base=float(ckpt_args.get("rope_base", 100000.0)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    use_amp, amp_dtype, _ = mod.get_amp_dtype(device)
    n_layers = len(model.blocks)

    # 共享 hook 上下文
    ctx = {
        "stage": "clean",          # "clean" 或干预名称
        "regime": None,            # [B, N]
        "clean_router": {},        # layer -> [B, N, 7]
        "clean_alpha": {},         # layer -> [B, N, 2]
        "batch_idx": 0,
    }

    handles = []
    for l, blk in enumerate(model.blocks):
        def make_router_hook(layer_idx: int):
            def _hook(_module, _inp, output):
                if ctx["stage"] == "clean":
                    ctx["clean_router"][layer_idx] = output.detach()
                    return output
                gen = torch.Generator().manual_seed(202600 + ctx["batch_idx"] * 100 + layer_idx)
                return _apply_logit_intervention(ctx["clean_router"][layer_idx], ctx["regime"], ctx["stage"], gen)
            return _hook
        handles.append(blk.attn.router.register_forward_hook(make_router_hook(l)))

        if args.patch_alpha and hasattr(blk.attn, "alpha_net"):
            def make_alpha_hook(layer_idx: int):
                def _hook(_module, _inp, output):
                    if ctx["stage"] == "clean":
                        ctx["clean_alpha"][layer_idx] = output.detach()
                        return output
                    gen = torch.Generator().manual_seed(302600 + ctx["batch_idx"] * 100 + layer_idx)
                    return _apply_logit_intervention(ctx["clean_alpha"][layer_idx], ctx["regime"], ctx["stage"], gen)
                return _hook
            handles.append(blk.attn.alpha_net.register_forward_hook(make_alpha_hook(l)))

    # 预生成固定评估 batch（保证全部 7 组条件看到完全一致的验证数据）
    rng = np.random.default_rng(args.eval_seed)
    acc_stats = {
        name: {"txt_loss_sum": 0.0, "per_loss_sum": 0.0, "ret_loss_sum": 0.0,
               "per_correct": 0, "ret_correct": 0, "txt_cnt": 0, "per_cnt": 0, "ret_cnt": 0}
        for name in INTERVENTIONS
    }
    roll_regime_changed, roll_regime_total = 0, 0

    t0 = time.perf_counter()
    print(f"=== 开始因果干预评估: {os.path.basename(ckpt_path)} (seed={seed}, N={seq_len}, B={args.batch_size}x{args.eval_batches}, device={device}, patch_alpha={args.patch_alpha}) ===", flush=True)

    try:
        for b_idx in range(args.eval_batches):
            x, y, reg, _ = mod.generate_multimode_batch(
                val_arr, args.batch_size, seq_len, rng, device,
                period=period, min_recall_dist=min_recall_dist,
            )
            ctx["regime"] = reg
            ctx["batch_idx"] = b_idx
            ctx["clean_router"].clear()
            ctx["clean_alpha"].clear()

            if args.batch_size >= 2:
                sup = (reg >= 0)
                reg_rolled = torch.roll(reg, shifts=1, dims=0)
                roll_regime_changed += int(((reg != reg_rolled) & sup).sum().item())
                roll_regime_total += int(sup.sum().item())

            for cond in INTERVENTIONS:
                if cond == "same_pos_roll" and args.batch_size < 2:
                    continue
                ctx["stage"] = cond
                with mod.get_autocast_ctx(use_amp, amp_dtype):
                    logits, _, _, _ = model(x, return_diag=False)
                    _, m = mod.compute_multimode_loss(logits, y, reg, loss_mode)
                st = acc_stats[cond]
                for k in ("txt", "per", "ret"):
                    st[f"{k}_loss_sum"] += m[f"{k}_loss_sum"]
                    st[f"{k}_cnt"] += m[f"{k}_cnt"]
                st["per_correct"] += m["per_correct"]
                st["ret_correct"] += m["ret_correct"]

            if (b_idx + 1) % max(1, args.eval_batches // 3) == 0 or (b_idx + 1) == args.eval_batches:
                print(f"  progress: batch {b_idx + 1}/{args.eval_batches} ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    # 汇总当前 checkpoint 的逐条件指标与相对 clean 的变化量
    rows = []
    clean_ref = None
    for cond in INTERVENTIONS:
        if cond == "same_pos_roll" and args.batch_size < 2:
            continue
        st = acc_stats[cond]
        txt_loss = st["txt_loss_sum"] / max(1, st["txt_cnt"])
        per_loss = st["per_loss_sum"] / max(1, st["per_cnt"])
        ret_loss = st["ret_loss_sum"] / max(1, st["ret_cnt"])
        bal_loss = (txt_loss + per_loss + ret_loss) / 3.0
        txt_bpc = txt_loss / math.log(2.0)
        per_acc = st["per_correct"] / max(1, st["per_cnt"]) * 100.0
        ret_acc = st["ret_correct"] / max(1, st["ret_cnt"]) * 100.0

        row = {
            "ckpt": os.path.basename(ckpt_path),
            "seed": seed,
            "seq_len": seq_len,
            "patch_alpha": args.patch_alpha,
            "intervention": cond,
            "val_balanced_loss": round(bal_loss, 4),
            "val_txt_bpc": round(txt_bpc, 4),
            "val_per_acc": round(per_acc, 2),
            "val_ret_acc": round(ret_acc, 2),
        }
        if cond == "clean":
            clean_ref = row
            row["delta_bal_loss"] = 0.0
            row["delta_txt_bpc"] = 0.0
            row["delta_per_acc"] = 0.0
            row["delta_ret_acc"] = 0.0
        else:
            row["delta_bal_loss"] = round(row["val_balanced_loss"] - clean_ref["val_balanced_loss"], 4)
            row["delta_txt_bpc"] = round(row["val_txt_bpc"] - clean_ref["val_txt_bpc"], 4)
            row["delta_per_acc"] = round(row["val_per_acc"] - clean_ref["val_per_acc"], 2)
            row["delta_ret_acc"] = round(row["val_ret_acc"] - clean_ref["val_ret_acc"], 2)
        rows.append(row)

    if roll_regime_total > 0:
        print(f"  [注] same_pos_roll 下监督词元实际发生跨模式切换比例: {roll_regime_changed / roll_regime_total * 100:.1f}%")
    return rows


def plot_causal_summary(summary_rows: List[Dict], out_dir: str, lang: str = "zh"):
    non_clean = [r for r in summary_rows if r["intervention"] != "clean"]
    if not non_clean:
        return

    labels_zh = {
        "within_mode_mean": "同模式均值化\n(去模式内动态)",
        "patch_TXT<-PER": "TXT←PER\n(替换文本路由)",
        "patch_PER<-TXT": "PER←TXT\n(替换周期路由)",
        "patch_RET<-TXT": "RET←TXT\n(替换召回路由)",
        "same_pos_roll": "同位置跨样本错位\n(保位置破内容)",
        "random_logits": "随机路由噪声\n(Random Top-K)",
    }
    labels_en = {
        "within_mode_mean": "Within-Mode\nMean",
        "patch_TXT<-PER": "Patch\nTXT←PER",
        "patch_PER<-TXT": "Patch\nPER←TXT",
        "patch_RET<-TXT": "Patch\nRET←TXT",
        "same_pos_roll": "Same-Pos\nRoll",
        "random_logits": "Random\nLogits",
    }
    lmap = labels_zh if lang == "zh" else labels_en
    x_labels = [lmap.get(r["intervention"], r["intervention"]) for r in non_clean]
    x = np.arange(len(non_clean))

    d_txt = [r["delta_txt_bpc"] for r in non_clean]
    d_per = [r["delta_per_acc"] for r in non_clean]
    d_ret = [r["delta_ret_acc"] for r in non_clean]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    # 1) ΔTXT_BPC (上升表示性能恶化)
    colors_txt = ["#d62728" if v > 0.02 else "#4c72b0" for v in d_txt]
    axes[0].bar(x, d_txt, color=colors_txt, width=0.58)
    axes[0].axhline(0, color="#555", linewidth=0.9)
    for xi, v in zip(x, d_txt):
        axes[0].text(xi, v + (0.005 if v >= 0 else -0.012), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    axes[0].set_title("ΔTXT_BPC（↑ 越大表示恶化越重）" if lang == "zh" else "ΔTXT_BPC (↑ = Worse)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(x_labels, fontsize=8.3)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # 2) ΔPER_Acc (下降表示性能恶化)
    colors_per = ["#d62728" if v < -1.0 else "#2ca02c" for v in d_per]
    axes[1].bar(x, d_per, color=colors_per, width=0.58)
    axes[1].axhline(0, color="#555", linewidth=0.9)
    for xi, v in zip(x, d_per):
        axes[1].text(xi, v - (0.8 if v <= 0 else -0.5), f"{v:+.1f}%", ha="center", va="top" if v <= 0 else "bottom", fontsize=8.5)
    axes[1].set_title("ΔPER 准确率（↓ 越负表示恶化越重）" if lang == "zh" else "ΔPER Acc (↓ = Worse)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels, fontsize=8.3)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # 3) ΔRET_Acc (下降表示性能恶化)
    colors_ret = ["#d62728" if v < -1.0 else "#ff7f0e" for v in d_ret]
    axes[2].bar(x, d_ret, color=colors_ret, width=0.58)
    axes[2].axhline(0, color="#555", linewidth=0.9)
    for xi, v in zip(x, d_ret):
        axes[2].text(xi, v - (0.3 if v <= 0 else -0.2), f"{v:+.1f}%", ha="center", va="top" if v <= 0 else "bottom", fontsize=8.5)
    axes[2].set_title("ΔRET 准确率（↓ 越负表示恶化越重）" if lang == "zh" else "ΔRET Acc (↓ = Worse)", fontsize=10.5, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(x_labels, fontsize=8.3)
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "MoSH_full 跨模式路由因果干预结果（相对 Clean 基线变化量）" if lang == "zh"
        else "MoSH_full Cross-Regime Causal Routing Interventions (Delta vs. Clean)",
        fontsize=12, fontweight="bold",
    )
    png_p = os.path.join(out_dir, f"fig_causal_intervention_{lang}.png")
    pdf_p = os.path.join(out_dir, f"fig_causal_intervention_{lang}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] 因果干预对比图已保存:\n  - {png_p}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_path", type=str, default=None, help="results_multimode_details.json 路径（用于画热图与逐层 CMI）")
    parser.add_argument("--model_script", type=str, default=None, help="gemini-code-mixed.py 路径（跑因果干预时必填）")
    parser.add_argument("--ckpts", type=str, nargs="+", default=None, help="MoSH_full checkpoint 路径列表")
    parser.add_argument("--dataset", type=str, default="enwik8", choices=["enwik8", "text8", "synthetic_demo"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--eval_seq_len", type=int, default=None, help="默认沿用 ckpt 长度 16384；纯 CPU 调试可临时改小如 4096")
    parser.add_argument("--batch_size", type=int, default=4, help="建议 >=2 以启用 same_pos_roll（GPU 推荐 4，CPU 推荐 2）")
    parser.add_argument("--eval_batches", type=int, default=6, help="每组评估 batch 数（B=4×6=24 条 16K 序列 ≈ 39万 token）")
    parser.add_argument("--eval_seed", type=int, default=2026)
    parser.add_argument("--patch_alpha", action="store_true", help="是否同步干预 alpha_net（默认仅干预 router 选头）")
    parser.add_argument("--lang", type=str, default="zh", choices=["zh", "en"], help="图表语言：zh(毕设) / en(英文投稿)")
    parser.add_argument("--out_dir", type=str, default="multimode_analysis_out")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    setup_matplotlib_fonts(args.lang)

    if args.json_path:
        plot_routing_heatmaps_and_cmi(args.json_path, args.out_dir, lang=args.lang)

    if args.ckpts:
        if not args.model_script:
            raise ValueError("运行因果干预必须通过 --model_script 指定 gemini-code-mixed.py 路径！")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mod = load_module_from_path(args.model_script)
        _, val_arr, _ = mod.prepare_byte_corpus(args.dataset, args.data_dir, args.data_path)

        all_rows = []
        for cp in args.ckpts:
            all_rows.extend(run_causal_interventions_for_ckpt(cp, mod, val_arr, args, device))

        # 跨多种子均值汇总
        summary_rows = []
        print("\n================ MoSH_full 跨模式路由因果干预汇总（多种子均值） ================")
        print(f"{'Intervention':<18} {'BalLoss':>8} {'ΔBal':>8} {'TXT_BPC':>8} {'ΔTXT':>8} {'PER%':>7} {'ΔPER':>7} {'RET%':>7} {'ΔRET':>7}")
        print("-" * 88)
        for cond in INTERVENTIONS:
            sub = [r for r in all_rows if r["intervention"] == cond]
            if not sub:
                continue
            avg = lambda k: float(np.mean([r[k] for r in sub]))
            srow = {
                "intervention": cond,
                "n_seeds": len(sub),
                "val_balanced_loss": round(avg("val_balanced_loss"), 4),
                "delta_bal_loss": round(avg("delta_bal_loss"), 4),
                "val_txt_bpc": round(avg("val_txt_bpc"), 4),
                "delta_txt_bpc": round(avg("delta_txt_bpc"), 4),
                "val_per_acc": round(avg("val_per_acc"), 2),
                "delta_per_acc": round(avg("delta_per_acc"), 2),
                "val_ret_acc": round(avg("val_ret_acc"), 2),
                "delta_ret_acc": round(avg("delta_ret_acc"), 2),
            }
            summary_rows.append(srow)
            print(
                f"{cond:<18} {srow['val_balanced_loss']:>8.4f} {srow['delta_bal_loss']:>+8.4f} "
                f"{srow['val_txt_bpc']:>8.4f} {srow['delta_txt_bpc']:>+8.4f} "
                f"{srow['val_per_acc']:>7.2f} {srow['delta_per_acc']:>+7.2f} "
                f"{srow['val_ret_acc']:>7.2f} {srow['delta_ret_acc']:>+7.2f}"
            )
        print("=" * 88)

        csv_p = os.path.join(args.out_dir, "causal_intervention_results.csv")
        json_p = os.path.join(args.out_dir, "causal_intervention_results.json")
        fields = [
            "ckpt", "seed", "seq_len", "patch_alpha", "intervention",
            "val_balanced_loss", "delta_bal_loss", "val_txt_bpc", "delta_txt_bpc",
            "val_per_acc", "delta_per_acc", "val_ret_acc", "delta_ret_acc",
        ]
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump({"summary": summary_rows, "per_seed": all_rows}, f, indent=2, ensure_ascii=False)
        print(f"因果干预明细已保存至:\n  - {csv_p}\n  - {json_p}\n", flush=True)

        plot_causal_summary(summary_rows, args.out_dir, lang=args.lang)


if __name__ == "__main__":
    main()
