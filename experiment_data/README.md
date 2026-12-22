# `experiment_data/` — Experimental Results, Statistical Audits & Fitted Convex Heads

For the complete mapping from these files to **SCI Paper Tables 1–6 and Figures**, see **[`../docs/04_Experimental_Data_Dictionary.md`](../docs/04_Experimental_Data_Dictionary.md)**.

## Quick File Summary

- **Stage-1 / EPIC-v1 & Cross-Backbone / Cross-Domain Tables**:
  - `cle_main_results.csv` — 8-configuration step-by-step ablation chain on CLE (`seeds 42–46`, 9 overall metrics + 3 per-class sensitivities).
  - `cle_comparison_backbones.csv` — Matched 5-seed comparison against 9 classical and 2024–2025 lightweight SOTA backbones + latency/throughput.
  - `ft_strategy_comparison.csv` — Matched 5-seed comparison against `LP-FT`, `L2-SP`, `Surgical FT`, `cRT`, `τ-norm`, plus cross-backbone EPIC transfer (`ConvNeXt-Tiny`, `StarNet-S2`, `FasterNet-T0`).
  - `transferability_gate.csv` & `crossdomain_ablation.csv` & `R6_GATE_PREREG.md` — 6-domain validation-only transferability gate evaluation (`CLE`, `BUSI`, `heelBone`, `covid`, `CUB-200`, and pre-registered out-of-sample `TCGA`).
  - `significance.csv` & `error_structure.csv` — Paired bootstrap 95% CIs, McNemar p-values, paired t-test ($p = 3.40 \times 10^{-5}$), and clinical subtype error breakdown (`63 → 18` missed malignancies).
  - `model_complexity.csv` — Params, MACs, CPU 1/4-thread latency, GPU `bs=1` latency & `bs=64` throughput.
  - `negative_screening_summary.csv` — 14 rejected R6 architectural/loss candidates.
  - `run_meta/` — Stage-1 & Stage-2 run metadata and checkpoint SHA-256 provenance.

- **`followup/` — Stage-2 / EPIC-v2 (Orbit-Consistent Optimal & Efficient Models)**:
  - `selected/` — **EPIC-v2 Optimal (`98.385%` Macro-F1, `8.00` fwd/img)**: `recipe.json`, fitted `.npz` convex head weights (`head42_1..head44_2.npz`), `replay.json`, and 576-image test predictions `seed{42,43,44}.csv`.
  - `efficient/` — **EPIC-v2 Efficient (`98.271%` Macro-F1, `1.52` fwd/img, 100% validation-selected)**: `recipe.json`, fitted `.npz` head weights (`head{42,43,44}_1.npz`), `replay.json`, and per-image test predictions `seed{42,43,44}.csv`.
  - `reference_v1/` — EPIC-v1 single-view per-image test predictions `seed{42,43,44}.csv` aligned row-by-row with `selected/` and `efficient/`.
  - `replayed_metrics.csv` — Raw-image verified metrics across 11 configurations × 3 seeds.
  - `invariant_head_val_and_test_grid.csv` — Complete 180-configuration grid with **both `val` and `test` Macro-F1** for strict validation-only model selection and $\eta$ dose–response curves.
  - `paired_mcnemar_v1_vs_v2.csv` — Exact paired McNemar tests comparing EPIC-v2 Optimal and Efficient against EPIC-v1 single-view.
  - `rankings/` & `trained/` — Full ablation rankings across 13 exploration families and epoch curves for adapter/distillation/learnable-pool controls.
