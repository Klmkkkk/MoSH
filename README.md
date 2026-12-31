# Why Sparse Attention Wins—and When It Doesn't: Positional Bias, Head Diversity, and Routing Trade-offs

Official anonymized code and per-seed experimental logs for the TMLR submission *"Why Sparse Attention Wins—and When It Doesn't: Positional Bias, Head Diversity, and Routing Trade-offs"*.

## Environment

- **Primary Hardware**: NVIDIA L4 (24 GB, native BF16), PyTorch `2.14.1+cu130` (CUDA 13.0)
- **Cross-Hardware / Legacy T4 Diagnostics**: NVIDIA T4 (16 GB, FP16/FP32)

Install dependencies:
```bash
pip install -r requirements.txt
```

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── results/                                      # Raw per-seed CSV and JSON logs
│   ├── p0_4k_l4_bf16_rope_results.csv
│   ├── p0_4k_l4_bf16_rope_details.json
│   ├── p0_4k_l4_bf16_learned_results.csv
│   ├── p0_4k_l4_bf16_learned_details.json
│   ├── p1_pool16_4k_rope_results.csv
│   ├── p1_pool16_4k_rope_details.json
│   ├── p2_amp_scale_5seed_4k_rope_results.csv
│   ├── p2_amp_scale_5seed_4k_rope_details.json
│   └── p2_amp_scale_5seed_paired_stats.csv
└── MoSH_最终实验脚本/                            # Core training, diagnostic, and profiling scripts
    ├── run_p2_amp_scale_5seed.py                 # Suite 1 (P2): 5-seed paired K-scan + H=8 scaling
    ├── run_a1_lm_16k.py                          # Suite 2 (P0 / 16K): 4K learned-pos vs RoPE & 16K crossover
    ├── run_p1_pool16_iso_active.py               # Suite 3 (P1): 16-head iso-active-FLOPs & iso-param controls
    ├── run_a2_eff_pareto.py                      # Suite 4: FLOPs, prefill/training latency & 16K Pareto frontier
    ├── run_long_lm_mosh_sdpa.py                  # 4K T4 FP16 main & ablation scripts (enwik8 / text8)
    ├── run_long_lm_mosh_chunk_skip.py            # Causal block-level true-skip prototype
    ├── profile_chunk_skip2.py                    # PyTorch CUDA operator profiler for chunk_skip
    ├── bench_sparse_efficiency_v3_flex.py        # FlexAttention vs chunk_sdpa latency benchmark
    ├── run_task1_mosh_gpu.py                     # Suite 5a: seq32 associative recall main benchmark
    ├── diag_seq32_routing.py                     # Suite 5a: per-token routing & attention mass diagnostics
    ├── run_seq32_static_role_control.py          # Suite 5a: Stage 1 static-role / positional controls
    ├── run_seq32_route_disentangle_v2.py         # Suite 5a: Stage 2 parameter-matched disentanglement
    ├── gemini-code-mixed.py                      # Suite 5b: 16K RoPE multi-mode benchmark (TXT/PER/RET)
    ├── gemini-code-test.patched.py               # Suite 5b: training-free router-only causal interventions
    └── run_multimode_b2_ret_calib_v2.py          # Suite 5b: calibrated episodic recall benchmark
```

## Dataset Preparation

Language modeling suites use standard byte-level `enwik8` (and `text8` for cross-corpus ablations). The training scripts automatically download/read `enwik8` (first 90M/5M/5M bytes for train/val/test) when `--dataset enwik8` is passed, or read from a local data path if already cached in the working directory.

## Automated Verification Tests

Before running training suites, verify causal zero-leakage, dilated-window numerical equivalence ($<10^{-5}$), and exact $H$-scaling:
```bash
cd "MoSH_最终实验脚本"
python run_a1_lm_16k.py --verify_all
python run_p1_pool16_iso_active.py --verify_all
python run_p2_amp_scale_5seed.py --verify_all
```

## Exact CLI Invocations

### Suite 1 (P2): 5-Seed Paired Active-Head $K$-Scan & $H=8$ Amplitude Alignment (4K RoPE, L4 BF16)
```bash
python run_p2_amp_scale_5seed.py \
  --dataset enwik8 --seq_len 4096 --pos_type rope --steps 3000 \
  --batch_size 8 --grad_accum 2 --router_type mlp64 --aux_weight 0.01 \
  --ks 2 4 6 8 --seeds 0 1 2 3 4 --no_save_ckpt \
  --import_ref_json out_p0_4k_l4_bf16_rope/results_a1_lm_details.json \
  --out_dir out_p2_amp_scale_5seed_4k_rope
```

### Suite 2 (P0 & 16K): Same-Hardware 4K Positional Confounder & 16K Crossover (L4 BF16)
```bash
# 4K RoPE (3 seeds)
python run_a1_lm_16k.py \
  --dataset enwik8 --seq_len 4096 --pos_type rope --steps 3000 \
  --batch_size 8 --grad_accum 2 --aux_weight 0.01 --no_save_ckpt \
  --groups B1_dense B5_no_routing Longformer_ar Longformer_fixed --seeds 0 1 2 \
  --out_dir out_p0_4k_l4_bf16_rope

# 4K Learned Absolute Positions on identical L4 BF16 hardware (3 seeds)
python run_a1_lm_16k.py \
  --dataset enwik8 --seq_len 4096 --pos_type learned --steps 3000 \
  --batch_size 8 --grad_accum 2 --no_save_ckpt \
  --groups B1_dense B5_no_routing --seeds 0 1 2 \
  --out_dir out_p0_4k_l4_bf16_learned

# 16K RoPE Crossover (3 seeds)
python run_a1_lm_16k.py \
  --dataset enwik8 --seq_len 16384 --pos_type rope --steps 3000 \
  --batch_size 2 --grad_accum 2 --aux_weight 0.01 --no_save_ckpt \
  --groups B1_dense B5_no_routing Longformer_ar B5_no_global MoSH_full --seeds 0 1 2 \
  --out_dir out_a1_16k_l4_bf16_rope
```

### Suite 3 (P1): Iso-Active-FLOPs 16-Head Pool Expansion & Iso-Parameter Control (4K RoPE, L4 BF16)
```bash
python run_p1_pool16_iso_active.py \
  --dataset enwik8 --seq_len 4096 --pos_type rope --steps 3000 \
  --batch_size 8 --grad_accum 2 --aux_weight 0.01 --no_save_ckpt \
  --groups B5_static_H8 Pool16_K8_dup Pool16_K8_div Pool16_static_all_dup Pool16_static_all_div IsoParam_H16_K8_dh16 \
  --seeds 0 1 2 --out_dir out_p1_pool16_4k_rope
```

### Suite 4: Cross-Length Latency, FLOPs & 16K Pareto Frontier (L4 BF16)
```bash
python run_a2_eff_pareto.py --out_dir out_a2_eff_pareto
```

### Suite 5: `seq32` Positional Disentanglement & 16K Multi-Mode Causal Interventions
```bash
# seq32 main benchmark & two-stage controls
python run_task1_mosh_gpu.py
python diag_seq32_routing.py
python run_seq32_static_role_control.py
python run_seq32_route_disentangle_v2.py

# 16K RoPE multi-mode benchmark, causal interventions, and calibrated episodic recall
python gemini-code-mixed.py
python gemini-code-test.patched.py --model_script gemini-code-mixed.py
python run_multimode_b2_ret_calib_v2.py
```

## License

Released under the MIT License (see `LICENSE`).
