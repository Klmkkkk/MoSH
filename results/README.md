# Results / logs

Per-seed CSV and JSON results for the TMLR submission. Added for the final paper's tables; all files are copies of the locally stored outputs.

## Suites
- `p0_*`, `p1_*`, `p2_*`: 4K RoPE/learned-pos P0 audit, P1 16-head pool, P2 5-seed paired K scan (already in repo).
- `a1_16k_l4_bf16_rope_*`: 16K enwik8 main experiment (`run_a1_lm_16k.py`), 3 seeds.
- `a4_4k_l4_bf16_learned_longformer_*`: 4K learned-position Longformer-style baselines (`run_a1_lm_16k.py`), 3 seeds.
- `seq32_*`: seq32 main results, routing statistics/diagnostics, Stage-1 static-role controls and Stage-2 disentanglement v2 (`run_task1_mosh_gpu.py`, `diag_seq32_routing.py`, `run_seq32_static_role_control.py`, `run_seq32_route_disentangle_v2.py`).
- `multimode_16k_*`: 16K multi-mode main results/details and causal-intervention results (`gemini-code-mixed.py`, `gemini-code-test.patched.py`).
- `b2_*`: calibrated episodic-recall probes (medium/easy, seed 0) and the full easy run (5 groups × seeds 0/1, 3000 steps; `run_multimode_b2_ret_calib_v2.py`).
- `a2_*`: timing/FLOPs/Pareto outputs from `run_a2_eff_pareto.py` (L4 BF16, `--pos_type auto` → learned at 4K, RoPE at 16K).

## Timing files (important)
- `a2_infer_prefill_bench.csv`: per-spec/batch prefill latency, mean of timed iterations (warm-up excluded).
- `a2_train_latency_match.csv`: per-spec pure training-step latency, eval excluded (mean over timed iterations).
- `a2_pareto_16k_l4_bf16_rope_results.csv` / `_details.json`: per-seed values from the 16K dense Pareto runs, including `prefill_b1_ms` (mean over 10 timed iterations).
- `a2_bench_l4_bf16.log`, `a2_pareto_16k_l4_bf16_rope.log`: console logs of those runs.

These are aggregate timing measurements, **not raw per-iteration timing traces**. The Table 7 timings can be reproduced via `run_a2_eff_pareto.py` (`--mode bench_infer --seq_lens 4096 16384 --pos_type auto` and `--mode train_pareto --seq_len 16384 --pos_type rope ...`, see main README).
