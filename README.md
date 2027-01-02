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
├── results/                                      # Per-seed CSV/JSON results and aggregate timing tables
│   ├── p0_4k_l4_bf16_rope_results.csv / _details.json
│   ├── p0_4k_l4_bf16_learned_results.csv / _details.json
│   ├── p1_pool16_4k_rope_results.csv / _details.json
│   ├── p2_amp_scale_5seed_4k_rope_results.csv / _details.json
│   ├── p2_amp_scale_5seed_paired_stats.csv
│   ├── a1_16k_l4_bf16_rope_results.csv / _details.json
│   ├── a4_4k_l4_bf16_learned_longformer_results.csv / _details.json
│   ├── a2_infer_prefill_bench.csv              # prefill timing (mean over timed iterations)
│   ├── a2_train_latency_match.csv              # pure training-step timing (eval excluded)
│   ├── a2_theoretical_flops.csv                # FLOPs ledger (all-head + ideal bounds)
│   ├── a2_pareto_16k_l4_bf16_rope_results.csv / _details.json / .log
│   ├── a2_bench_l4_bf16.log                    # latency-benchmark console log
│   ├── seq32_main_results.csv / seq32_main_routing_stats.json
│   ├── seq32_routing_diag_seed42.json
│   ├── seq32_static_role_results.csv / _details.json
│   ├── seq32_disentangle_v2_results.csv / _details.json
│   ├── multimode_16k_results.csv / _details.json
│   ├── multimode_16k_causal_intervention_results.csv / .json
│   ├── b2_probe_medium_16k_results.csv / _details.json
│   ├── b2_probe_easy_16k_results.csv / _details.json
│   └── b2_full_easy_16k_results.csv / _details.json
└── scripts/                            # Core training, diagnostic, and profiling scripts
    ├── run_p2_amp_scale_5seed.py                 # Suite 1 (P2): 5-seed paired K-scan + H=8 scaling
    ├── run_a1_lm_16k.py                          # Suite 2 (P0 / 16K): 4K learned-pos vs RoPE & 16K crossover
    ├── run_p1_pool16_iso_active.py               # Suite 3 (P1): 16-head iso-active-FLOPs & iso-param controls
    ├── run_a2_eff_pareto.py                      # Suite 4: FLOPs, prefill/training latency & 16K Pareto frontier
    ├── run_long_lm_mosh_sdpa.py                  # 4K T4 FP16 main & ablation scripts (enwik8 / text8)
    ├── run_long_lm_mosh_chunk_skip.py            # Causal block-level true-skip prototype
    ├── profile_chunk_skip.py                    # PyTorch CUDA operator profiler for chunk_skip
    ├── bench_sparse_efficiency_v3_flex.py        # FlexAttention vs chunk_sdpa latency benchmark
    ├── run_task1_mosh_gpu.py                     # Suite 5a: seq32 associative recall main benchmark
    ├── diag_seq32_routing.py                     # Suite 5a: per-token routing & attention mass diagnostics
    ├── run_seq32_static_role_control.py          # Suite 5a: Stage 1 static-role / positional controls
    ├── run_seq32_route_disentangle_v2.py         # Suite 5a: Stage 2 parameter-matched disentanglement
    ├── run_multimode_16k.py                      # Suite 5b: 16K RoPE multi-mode benchmark (TXT/PER/RET)
    ├── run_multimode_causal_patch.py               # Suite 5b: training-free router-only causal interventions
    └── run_multimode_b2_ret_calib_v2.py          # Suite 5b: calibrated episodic recall benchmark
```

## Dataset Preparation

Language modeling suites use standard byte-level `enwik8` (and `text8` for cross-corpus ablations). The training scripts automatically download/read `enwik8` (first 90M/5M/5M bytes for train/val/test) when `--dataset enwik8` is passed, or read from a local data path if already cached in the working directory.

## Automated Verification Tests

Before running training suites, verify causal zero-leakage, dilated-window numerical equivalence ($<10^{-5}$), and exact $H$-scaling:
```bash
cd "scripts"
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
# 1) FLOPs ledger (no GPU needed)
python run_a2_eff_pareto.py --mode flops_only --out_dir out_a2_eff_pareto

# 2) Prefill/training latency benchmarks for 4K and 16K
python run_a2_eff_pareto.py --mode bench_infer --seq_lens 4096 16384 --pos_type auto --out_dir out_a2_eff_pareto

# 3) 16K scaled-dense Pareto runs (reproduces the Dense_L3_d256 / Dense_L4_d192 14.45 ms prefill values in Table 7)
python run_a2_eff_pareto.py --mode train_pareto --dataset enwik8 --seq_len 16384 --pos_type rope \
  --steps 3000 --batch_size 4 --grad_accum 1 \
  --pareto_configs Dense_L2_d256 Dense_L3_d256 Dense_L4_d192 --seeds 0 1 --out_dir out_a2_pareto_16k
```
Table 7 timing results are included as per-seed aggregate CSV/JSON and console logs in `results/` (means over timed iterations); they are not raw per-iteration traces and can be regenerated with the commands above.

### Suite 5: `seq32` Positional Disentanglement & 16K Multi-Mode Causal Interventions
```bash
# seq32 main benchmark & two-stage controls
python run_task1_mosh_gpu.py
python diag_seq32_routing.py
python run_seq32_static_role_control.py
python run_seq32_route_disentangle_v2.py

# 16K RoPE multi-mode benchmark, causal interventions, and calibrated episodic recall
python run_multimode_16k.py
python run_multimode_causal_patch.py --model_script run_multimode_16k.py
python run_multimode_b2_ret_calib_v2.py
```

### Suite 6: 63.5M Subword WikiText-103 Transfer Verification (L4 BF16)
- **Script:** `scripts/run_p2_subword_63m.py`
- **Configuration:** 12-layer 63.5M-parameter GPT-2 BPE subword Transformer (`d_model=512`, `H=8`, `D_h=64`, `d_ff=2048`, RoPE, `seq_len=1024`, WikiText-103, 3,000 steps, 98.3M tokens/run, paired seeds 0–2, NVIDIA L4 BF16)
- **Key Results (3-seed paired):**
  - `B1_dense`: Val PPL 36.77 ± 0.40, Test PPL 33.04 ± 0.17, 844.9 ms/step
  - `B5_no_routing`: Val PPL 40.26 ± 0.10, Test PPL 36.23 ± 0.22
  - `B5_k8_unscaled`: Val PPL 40.81 ± 0.15, Test PPL 36.79 ± 0.11
  - `B5_k8_scaled`: Val PPL 38.62 ± 0.24, Test PPL 34.72 ± 0.12 (-2.19 Val / -2.07 Test PPL vs. unscaled, p <= 0.0024; -1.65 Val / -1.51 Test PPL vs. static, p <= 0.0040, 3/3 seeds, +0.63% router params); closes 47.1% Val / 47.3% Test of the sparse-vs-dense gap
- **Result Files:**
  - `results/results_subword_63m.json`
  - `results/summary_subword_63m_variants.csv`
  - `results/summary_subword_63m_paired_stats.csv`

```bash
python scripts/run_p2_subword_63m.py --verify_all --seeds 0,1,2 --steps 3000 --out_dir results
```

### Suite 7: 16K `Longformer_ar` + $H$-Scaled Soft Gating 5-Seed Cross-Topology Transfer
- **Script:** `scripts/run_longformer_16k_routed.py`
- **Configuration:** `enwik8`, `n=16,384`, 5 paired seeds 0–4, NVIDIA L4 BF16
- **Key Results (5-seed paired):**
  - `Longformer_ar`: Val 1.6417 ± 0.0099 / Test 1.6201 ± 0.0106
  - `Longformer_ar_k8_unscaled`: Val 1.6939 / Test 1.6862
  - `Longformer_ar_k8_scaled`: Val 1.6274 ± 0.0096 / Test 1.6085 ± 0.0114 (-0.0665 Val p=0.00013 and -0.0777 Test p=9.8e-5 vs unscaled, 5/5 wins; -0.0144 Val p=0.0456, 5/5 wins and -0.0116 Test p=0.176, 4/5 wins vs static)
- **Result Files:**
  - `results/results_longformer_16k_routed.json`
  - `results/summary_longformer_16k_variants.csv`
  - `results/summary_longformer_16k_paired_stats.csv`

```bash
python scripts/run_longformer_16k_routed.py --verify_all && python scripts/run_longformer_16k_routed.py --seeds 0 1 2 3 4 --steps 3000 --out_dir results
```

## License

Released under the MIT License (see `LICENSE`).
