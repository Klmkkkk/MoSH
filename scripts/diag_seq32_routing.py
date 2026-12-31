# -*- coding: utf-8 -*-
"""seq32 路由诊断：重训 MoSH_full(seed0) 并分析 token 级路由。
输出 JSON：各层 query 位置 / 其他位置的 top-2 选择分布、归一化熵、top1 置信度；
以及各头在 query 位置对正确 value 的 attention mass。
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import run_task1_mosh_gpu as base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="MoSH_full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seq_len", type=int, default=32)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--eval_bs", type=int, default=50)
    ap.add_argument("--out_dir", default="/content/routing_diag_seq32")
    ap.add_argument("--load_state", default="", help="与上同 seed 已保存的 model_state.pt，跳过重训只做诊断")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    print("device", torch.cuda.get_device_name(0), torch.__version__, flush=True)

    torch.manual_seed(args.seed)
    model = base.MoSHModel(vocab_size=32, seq_len=args.seq_len, n_layers=4, d_model=256,
                           n_heads=8, d_ff=512, variant=args.variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.load_state:
        model.load_state_dict(torch.load(args.load_state, map_location=device))
        train_time = 0.0
        print("loaded", args.load_state, flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            x, y = base.generate_associative_recall_batch(args.batch_size, args.seq_len, 32, device)
            logits, aux, _ = model(x)
            loss = F.cross_entropy(logits[:, -1, :], y) + 0.01 * aux
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % max(1, args.steps // 8) == 0 or step == args.steps:
                acc = (logits[:, -1, :].argmax(-1) == y).float().mean().item()
                print(f"step {step}/{args.steps} loss={loss.item():.4f} train_acc={acc*100:.1f}% {time.time()-t0:.1f}s", flush=True)
        train_time = time.time() - t0
        torch.save(model.state_dict(), os.path.join(args.out_dir, "model_state.pt"))

    # hooks: capture attention inputs (= ln1(x)) for each block
    caps = []
    hooks = []

    def make_hook(i):
        def hook(m, inputs, output):
            caps.append((i, inputs[0].detach()))
        return hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.attn.register_forward_hook(make_hook(i)))
    # NOTE: hooks fire in forward order; clear each step.

    model.eval()
    n_layers = len(model.blocks)
    n_heads = model.blocks[0].attn.n_heads
    attn0 = model.blocks[0].attn
    head_names = [f"{m}{p}" if m != "block_global" else "block_global64" for m, p in attn0.head_specs]
    routed_idx = attn0.routed_indices
    print("head_specs", attn0.head_specs, "routed_idx", routed_idx, flush=True)

    R = attn0.num_routed
    # accumulators
    sel_q = torch.zeros(n_layers, R).to(device)
    sel_o = torch.zeros(n_layers, R).to(device)
    top1_q = torch.zeros(n_layers, R).to(device)
    ent_q = torch.zeros(n_layers).to(device); ent_o = torch.zeros(n_layers).to(device)
    p1_q = torch.zeros(n_layers).to(device); p1_o = torch.zeros(n_layers).to(device)
    mass_sum = torch.zeros(n_layers, n_heads).to(device)
    mass_n = torch.zeros(n_layers).to(device)
    tokens_other = 0; samples = 0
    correct_n = 0; total_n = 0

    with torch.no_grad():
        for bi in range(args.eval_batches):
            x, y = base.generate_associative_recall_batch(args.eval_bs, args.seq_len, 32, device)
            caps.clear()
            logits, aux, _ = model(x)
            pred = logits[:, -1, :].argmax(-1)
            correct_n += (pred == y).sum().item(); total_n += y.numel()
            B = x.size(0); N = x.size(1)
            # target position (last occurrence of query key) and its value pos
            qk = x[:, -1]
            match = (x[:, : args.seq_len - 2] == qk[:, None])
            rev = match.flip(1).float().argmax(1)
            qpos = (args.seq_len - 3) - rev
            tpos = qpos + 1

            # caps appended: (i, h)
            for l in range(n_layers):
                h = [hh for (ii, hh) in caps if ii == l][0]  # [B,N,D]
                attn = model.blocks[l].attn
                D = attn.d_model
                # --- recompute routing probs ---
                x_exp = h.unsqueeze(2).expand(B, N, R, D)
                p_exp = attn.pattern_emb.view(1, 1, R, D).expand(B, N, R, D)
                rlogits = attn.router(torch.cat([x_exp, p_exp], dim=-1)).squeeze(-1)  # [B,N,R]
                probs = F.softmax(rlogits, dim=-1)
                top2v, top2i = torch.topk(probs, k=attn.top_k, dim=-1)
                # membership selection freq: query vs others
                onehot = F.one_hot(top2i, num_classes=R).float().sum(dim=-2)  # [B,N,R]
                sel_q[l] += onehot[:, -1, :].sum(0)
                sel_o[l] += onehot[:, :-1, :].sum((0, 1))
                top1 = probs.argmax(-1)
                top1_q[l] += F.one_hot(top1[:, -1], num_classes=R).float().sum(0)
                # entropy normalized by log R
                ent = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(-1) / math.log(R)
                ent_q[l] += ent[:, -1].sum(); ent_o[l] += ent[:, :-1].sum()
                p1max = probs.max(-1).values
                p1_q[l] += p1max[:, -1].sum(); p1_o[l] += p1max[:, :-1].sum()
                # --- attention mass at query to correct value position ---
                qkv = attn.qkv(h).view(B, N, 3, attn.n_heads, attn.head_dim)
                qh, kh, vh = qkv.unbind(dim=2)  # [B,N,H,Dh]
                for hi, (mode, param) in enumerate(attn.head_specs):
                    if mode == "pure_global":
                        continue
                    mask = getattr(attn, f"mask_{hi}")[:N, :N]
                    sc = torch.einsum("bd,bnd->bn", qh[:, -1, hi, :], kh[:, :, hi, :]) / math.sqrt(attn.head_dim)
                    sc = sc.masked_fill(~mask[-1].unsqueeze(0), float("-inf"))
                    pa = F.softmax(sc, dim=-1)
                    mass = pa.gather(1, tpos[:, None])[:, 0]
                    mass_sum[l, hi] += mass.sum()
                mass_n[l] += B
            samples += args.eval_bs
            tokens_other += B * (N - 1)
            if (bi + 1) % 5 == 0:
                print(f"diag batch {bi+1}/{args.eval_batches} acc={correct_n/total_n:.4f}", flush=True)

    for hh in hooks:
        hh.remove()

    acc = correct_n / total_n
    out = {"variant": args.variant, "seed": args.seed, "steps": args.steps, "seq_len": args.seq_len,
           "params_M": round(n_params / 1e6, 3), "eval_acc_pct": round(acc * 100, 2),
           "train_time_s": round(train_time, 1), "head_specs": attn0.head_specs,
           "routed_indices": routed_idx, "samples": samples, "layers": []}
    for l in range(n_layers):
        selr_q = (sel_q[l] / samples).cpu().tolist()
        selr_o = (sel_o[l] / tokens_other).cpu().tolist()
        t1 = (top1_q[l] / samples).cpu().tolist()
        mass = (mass_sum[l] / mass_n[l]).cpu().tolist()
        out["layers"].append({
            "layer": l,
            "q_top2_sel_rate": [round(v, 4) for v in selr_q],
            "other_top2_sel_rate": [round(v, 4) for v in selr_o],
            "q_top1_rate": [round(v, 4) for v in t1],
            "q_entropy_norm": round((ent_q[l] / samples).item(), 4),
            "other_entropy_norm": round((ent_o[l] / tokens_other).item(), 4),
            "q_top1_prob": round((p1_q[l] / samples).item(), 4),
            "other_top1_prob": round((p1_o[l] / tokens_other).item(), 4),
            "attn_mass_query_to_target": [round(v, 4) for v in mass],
        })
        print(f"L{l} q_sel {[round(v,2) for v in selr_q]} q_top1 {[round(v,2) for v in t1]} "
              f"Hq {out['layers'][-1]['q_entropy_norm']} Ho {out['layers'][-1]['other_entropy_norm']} "
              f"p1q {out['layers'][-1]['q_top1_prob']} p1o {out['layers'][-1]['other_top1_prob']}\n"
              f"     mass {[round(v,3) for v in mass]}", flush=True)

    with open(os.path.join(args.out_dir, "routing_diag.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("SAVED", os.path.join(args.out_dir, "routing_diag.json"), "acc", acc, flush=True)


if __name__ == "__main__":
    main()
