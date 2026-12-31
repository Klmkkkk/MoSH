# -*- coding: utf-8 -*-
import sys, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_long_lm_mosh_chunk_skip as m

dev = "cuda"
torch.manual_seed(0)
var = "B5_chunk_skip"
model = m.MoSHChunkSkipLM(var, seq_len=4096, router_type="mlp64").to(dev).train()
x = torch.randint(0, 256, (8, 4096), device=dev)
y = torch.randint(0, 256, (8, 4096), device=dev)
opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
scaler = torch.amp.GradScaler("cuda", enabled=True)
for i in range(2):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits, aux, _, _ = model(x)
        loss = (torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / 2
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, aux, _, _ = model(x)
            loss = (torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.01 * aux) / 2
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()

evs = prof.key_averages()
def cuda_us(e):
    v = getattr(e, "self_device_time_total", None)
    if v is None:
        v = getattr(e, "self_cuda_time_total", 0)
    return v
rows = sorted(((cuda_us(e), e.key, e.count) for e in evs if cuda_us(e) > 0), reverse=True)
print("TOP 30 by self CUDA (2 micro steps):")
for us, name, cnt in rows[:30]:
    print(f"{us/1000:8.1f} ms  n={cnt:<6} {name[:130]}")
cats = {"sdpa_attn": 0.0, "copy_clone_select": 0.0, "add_fill_zero_index": 0.0, "elementwise": 0.0, "other": 0.0}
for us, name, cnt in rows:
    n = name.lower()
    if any(k in n for k in ["fmha", "flash", "efficient_attention", "scaled_dot_product", "attention"]):
        cats["sdpa_attn"] += us
    elif any(k in n for k in ["copy", "clone", "select", "cat", "memcpy", "contiguous"]):
        cats["copy_clone_select"] += us
    elif any(k in n for k in ["index", "fill", "zero", "add_", "index_put"]):
        cats["add_fill_zero_index"] += us
    elif any(k in n for k in ["elementwise", "gelu", "layer_norm", "nll_loss", "cross_entropy", "softmax", "embedding"]):
        cats["elementwise"] += us
    else:
        cats["other"] += us
print("\nCATEGORY TOTALS (self CUDA ms):")
tot = sum(cats.values())
for k, v in cats.items():
    print(f"{k:22s} {v/1000:8.1f} ms  {v/tot*100:5.1f}%")
print("TOTAL %.1f ms for 2 micro-steps" % (tot/1000))
