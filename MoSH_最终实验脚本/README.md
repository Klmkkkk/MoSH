# MoSH 最终实验脚本（正式结果所用版本）

整理日期：2026-12-31。这里只收 **正式报告/论文结果实际使用的最终版本**；旧的 v1、审阅稿、报告生成脚本、分析/绘图辅助脚本不在此夹。各原文件仍在原位保留，本夹为汇总副本。

| 实验/用途 | 脚本 | 说明 |
|---|---|---|
| 4K/长文本字节级 LM 主实验 + top_k/router/head/6000步/route_scale 消融 | `run_long_lm_mosh_sdpa.py` | 旧 4K learned-pos 主表与消融用的最终 SDPA 版 |
| 4K 真跳过 chunk_skip 训练/测速 | `run_long_lm_mosh_chunk_skip.py` | 块级 true-skip 实现 |
| chunk_skip CUDA 内核剖析 | `profile_chunk_skip2.py` | import `run_long_lm_mosh_chunk_skip`；原文件来自 work/sdpa_script_review |
| 稀疏/FlexAttention 效率基准 | `bench_sparse_efficiency_v3_flex.py` | v3 最终版 |
| seq32 合成关联召回主对照（六组多种子） | `run_task1_mosh_gpu.py` | B1/B2/B3/B4/B5/MoSH_full；与 `diag_seq32_routing.py` 配套 |
| seq32 逐词元路由/注意力质量诊断 | `diag_seq32_routing.py` | import `run_task1_mosh_gpu`；原文件来自 C:\Users\chuny\model |
| seq32 第一阶段静态角色/低参位置对照 | `run_seq32_static_role_control.py` | S1/S2/S3 对照 |
| seq32 第二阶段等参剥离/热启动对照 | `run_seq32_route_disentangle_v2.py` | final v2；不是 v1 |
| 16K 多模式混合主实验（TXT/PER/RET，旧版只作探索） | `gemini-code-mixed.py` | 10 runs × 2 seeds，含 exact-position JS/CMI 诊断 |
| 16K 多模式因果干预分析 | `gemini-code-test.patched.py` | 原始 `gemini-code-test.py` 只是 docstring 语法错误；正式跑的是这个 raw-docstring 修复副本（仅改首 docstring 为 r"""） |
| A1（16K enwik8，RoPE，5组×3seeds）+ A4（4K learned-pos Longformer-style 基线） | `run_a1_lm_16k.py` | 来自 `mosh_a1_a2_scripts_v2.zip`，正式 A1/A4 用的版本；A1 即后续文书中的 P0 参照 |
| A2（理论 FLOPs 账本、prefill、纯训练延迟、4K/16K 缩小 Dense Pareto） | `run_a2_eff_pareto.py` | v2（P0 mask-cache 修复、auto pos_type、纯训练计时）；import `run_a1_lm_16k` |
| P1：Iso-Active-FLOPs 16 头专家池扩充 | `run_p1_pool16_iso_active.py` | 来自 `mosh_p1_p2_scripts.zip`（最终版） |
| P2：5-seed 配对 K 扫描 + H=8 幅度对齐 | `run_p2_amp_scale_5seed.py` | 来自 `mosh_p1_p2_scripts.zip`（最终版） |
| B2：16K 多模式 RET 难度校准 + easy 全量 | `run_multimode_b2_ret_calib_v2.py` | 最终提交的 v2（原文；verdict 判据未改） |

## 依赖备注
- `run_a2_eff_pareto.py` → 同目录 `run_a1_lm_16k.py`（已满足）。
- `diag_seq32_routing.py` → 同目录 `run_task1_mosh_gpu.py`（已满足）。
- `profile_chunk_skip2.py` → 同目录 `run_long_lm_mosh_chunk_skip.py`（已满足；其内部仍有 `/content` 路径，需按实际运行环境调整；这是当时在 Colab 跑的原始形式）。
- `gemini-code-test.patched.py` 需以 `--model_script` 指向 `gemini-code-mixed.py`（当时命令见审阅记录；原文件原始名 `gemini-code-test.py` 在桌面，有语法错误，不列入最终）。

## 源路径（供核对）
- Desktop 原文件保留：`run_long_lm_mosh_sdpa.py`、`run_long_lm_mosh_chunk_skip.py`、`bench_sparse_efficiency_v3_flex.py`、`run_seq32_static_role_control.py`、`run_seq32_route_disentangle_v2.py`、`gemini-code-mixed.py`、`run_multimode_b2_ret_calib_v2.py`
- `work\mosh_a1_a2_review_v2`：`run_a1_lm_16k.py`、`run_a2_eff_pareto.py`（v2 最终）
- `work\mosh_p1_p2_scripts`（由桌面 `mosh_p1_p2_scripts.zip` 解出）：P1/P2
- `work\MoSH_seq32_3seeds_pack\scripts`：`run_task1_mosh_gpu.py`
- `C:\Users\chuny\model`：`diag_seq32_routing.py`
- `work\sdpa_script_review`：`profile_chunk_skip2.py`
- `work`：`gemini-code-test.patched.py`

## 没有收入这个文件夹的文件（避免混淆）
- 旧/中间版本：`run_seq32_route_disentangle.py`(v1)、`run_multimode_long_mosh.py`、`run_long_lm_mosh.py`、`bench_sparse_efficiency.py`、`bench_sparse_efficiency_v2.py`、`mosh_b2_ret_calib.zip` 里的 v1、`mosh_a1_a2_scripts.zip` 里的 v1、`gemini-code-补丁.py`、`gemini-code-test.py`(语法错误原稿) 等。
- 报告/分析/绘图/Colab 连接脚本与实验无关。
- 上述“旧/中间版本”仍保留在桌面/work 原位置，未删除。
