# EPIC-MobileNet: Evidence-Preserving, FOV-Integrated, Orbit-Consistent Convex Network for CLE Diagnosis

[CLE 消融实验与 AI 写作指南](SCI_Ablation_CLE/README.md) · [中文总结](SCI_Ablation_CLE/EPIC-MobileNet消融实验总结.md) · [源码核验](SCI_Ablation_CLE/source_audit.csv)

历史三种子双头、五种子复核和事后追加单头请分开引用。

[![Task](https://img.shields.io/badge/Task-CLE%20Gastric%20Diagnosis-blue)](#1-overview--evolution-from-baseline-to-optimal-method)
[![Backbone](https://img.shields.io/badge/Baseline-MobileNetV3--Large-lightgrey)](models/MobileNetV3.py)
[![Params](https://img.shields.io/badge/Params-2.98M%20(-29.3%25)-success)](#2-main-experimental-results-cle-test-576-images)
[![AI-Ready](https://img.shields.io/badge/SCI%20Paper%20Docs-AI--Friendly-orange)](#4-ai-assisted-sci-paper-writing-navigation)

**EPIC-MobileNet** is a lightweight, mathematically grounded deep learning framework tailored for **Confocal Laser Endomicroscopy (CLE)** gastric mucosal three-class diagnosis (`Benign_lesions`, `Malignant_lesions`, `body_of_stomach_normal`).

> **Using AI to Read This Repo for SCI Paper Writing?**
> Start directly with **[`CLAUDE.md`](CLAUDE.md)** and the structured documentation suite under **[`docs/`](docs/)**:
> - **[`docs/01_Method_Innovation_Analysis_Claude.md`](docs/01_Method_Innovation_Analysis_Claude.md)** — Comprehensive method innovation statement (analyzed by Claude) anchored on the optimal model vs. Baseline.
> - **[`docs/02_Mathematical_Formulation_for_Paper.md`](docs/02_Mathematical_Formulation_for_Paper.md)** — Unified mathematical notation, equations (1)–(18), and 1-to-1 code line mappings for **Section 3 (Methodology)**.
> - **[`docs/03_Code_Map_and_Intermediate_Explorations.md`](docs/03_Code_Map_and_Intermediate_Explorations.md)** — Exact taxonomy separating **Baseline**, **Adopted Core Modules**, and **Intermediate/Negative Ablation Controls**.
> - **[`docs/04_Experimental_Data_Dictionary.md`](docs/04_Experimental_Data_Dictionary.md)** — Complete dictionary mapping every CSV/JSON/NPZ file to **Paper Tables 1–6 & Statistical Tests**.

---

## 1. Overview & Evolution from Baseline to Optimal Method

CLE imagery exhibits three domain-specific physical properties that standard end-to-end CNN fine-tuning fails to exploit:
1. **Small-sample mid-level structural richness**: Pretrained `/16` features already achieve `0.997` benign-vs-malignant linear probe AUROC, whereas full fine-tuning distorts them (`0.988`) and cold-started wide MLP heads suffer severe decision-boundary drift.
2. **Circular fiber-bundle Field of View (FOV)**: `25%–31%` of each square frame is dark out-of-field background that dilutes Global Average Pooling (GAP), alongside optical center-to-periphery illumination/focus variation.
3. **Orientation invariance ($D_4$ dihedral symmetry)**: Endoscope probe rotation or reflection does not alter mucosal histopathology, yet standard single-view heads exhibit substantial prediction variance across symmetric views.

### Methodological Progression (`cle_ac_v1`: 2,077 train / 427 val / 576 test)

```mermaid
flowchart LR
    B["Baseline: MobileNetV3-L<br/>Full FT + GAP + 1.23M MLP Head<br/>4.206M params | F1: 94.08%"]
    V1["EPIC-v1 (Stage 1+2 Base)<br/>① Freeze /2~/16 (+BN eval) & Gate<br/>② Decoupled L2 Convex Head<br/>③ 4-Scale Circular FOV Pooling<br/>2.975M params | F1: 96.43% (5-seed: 96.51%)"]
    EFF["EPIC-v2 Efficient (Val-Selected)<br/>④ D4 Orbit-Consistent Convex Head<br/>⑥ Uncertainty-Routed Selective Views<br/>1.52 fwd/img | F1: 98.27%"]
    OPT["EPIC-v2 Optimal (Anchor)<br/>④ Dual Orbit-Consistent Convex Heads<br/>⑤ Radial Center–Periphery FOV Contrast<br/>+ Val Fusion & Calibration<br/>8.00 fwd/img | F1: 98.39%"]

    B --> V1
    V1 --> EFF
    V1 --> OPT
```

### Four Core Innovations (Anchored on Optimal EPIC-MobileNet vs. Baseline)

| # | Innovation Module | Problem Solved vs. Baseline | Key Mechanism & Code Location |
|---|---|---|---|
| **1** | **Transferability-Gated Evidence-Preserving Decoupled Learning** | Prevents mid-level (`/16`) feature distortion and eliminates cold-start MLP head variance (`1.23M → 3.4K–10.2K` head params; `-29.3%` total params). | Validation-only gate (`epic_gate.py`) selects freezing depth; Stage 1 freezes `features[0..12]` weights **and** ImageNet BN eval statistics (`MBV3R6` in `models/optimize/mbv3_cle_r6.py`); Stage 2 fits strictly convex classifier (`epic_refit.py`). |
| **2** | **Parameter-Free FOV-Aware Multi-Scale & Radial Evidence** | Eliminates `25%–31%` dark corner dilution, exposes mid/low-level `/4,/8,/16,/32` cues (1136-D), and encodes center–periphery optical contrast (1112-D). | Fast quarter-resolution smoothed luminance mask (`fov_weights` in `mbv3_cle_r6.py`, `+1.4%` CPU overhead; degrades to GAP on natural images) + parabolic center contrast $(1-r^2)_+$ (`Evidence` in `models/optimize/epic_evidence.py`). |
| **3** | **Dihedral ($D_4$) Orbit-Consistent Convex Evidence Head** | Enforces orientation invariance across the 8-element square dihedral group without re-training the backbone or sacrificing convexity. | Penalizes within-image $D_4$ feature variance via positive-semidefinite orbit covariance $\frac{\eta}{2}\operatorname{tr}(W^\top C_{\text{orbit}} W)$ (`fit()` in `audit/epic_invariant_head.py`), acting as an anisotropic spectral filter with a unique global optimum. |
| **4** | **Uncertainty-Routed Selective Multi-View Inference** | Avoids $4\times–8\times$ multi-view latency on confident frames during real-time endoscopy. | Evaluates single view first; routes only top-10% uncertain cases ($1-(p_{(1)}-p_{(2)}) \ge \tau_{\text{val},0.90}$) to 3 flip views (`audit/epic_route.py`, `audit/epic_multi_replay.py`), matching 4-view accuracy at **1.52 forwards/image**. |

---

## 2. Main Experimental Results (`cle_ac_v1` Test, 576 Images)

| Configuration | Seeds | Macro-F1 (%) | Accuracy (%) | Macro-AUROC (%) | Cohen's $\kappa$ (%) | Malignant Sens. (%) | Params (M) | Avg. Forwards / Img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV3-L (Baseline)** | 5 (42–46) | 94.16 ± 0.56 | 94.17 ± 0.56 | 99.10 | 91.22 | 90.00 | 4.206 | 1.00 |
| **MobileNetV3-L (Baseline, matched 3 seeds)** | 3 (42–44) | 94.08 | 94.10 | 99.21 | 91.11 | 89.02 | 4.206 | 1.00 |
| **EPIC-v1 (`① + ② + ③`)** | 5 (42–46) | 96.51 ± 0.40 | 96.49 ± 0.40 | 99.57 | 94.73 | 96.70 | **2.975** | 1.00 |
| **EPIC-v1 (`① + ② + ③`, matched 3 seeds)** | 3 (42–44) | 96.43 | 96.41 | 99.58 | 94.61 | 96.78 | **2.975** | 1.00 |
| EPIC-v1 + 8-view $D_4$ TTA (Control) | 3 (42–44) | 97.47 | 97.45 | 99.74 | 96.17 | 97.54 | 2.975 | 8.00 |
| **EPIC-v2 Single-View (`+ ④`, strict val-selected)** | 3 (42–44) | **97.36** | — | — | — | — | **2.975** | **1.00** |
| **EPIC-v2 Efficient (`+ ④ + ⑥`, strict val-selected)** | 3 (42–44) | **98.27** | **98.26** | **99.81** | **97.39** | **97.92** | **2.975** | **1.52** |
| **EPIC-v2 Optimal (`+ ④ + ⑤` Dual-Head Fusion)** | 3 (42–44) | **98.39** | **98.38** | **99.83** | **97.56** | **97.92** | **2.982** | 8.00 |

**Additional Validated Highlights** (all raw CSVs included in `experiment_data/`):
- **Clinical Safety**: Missed malignancies (gastric cancer / dysplasia misclassified as benign) drop from **63 → 18 (-71.4%)** across 5 seeds (`experiment_data/error_structure.csv`); v2 fixes **35–36** further test errors over v1 with only **2–3** breaks (exact McNemar $p < 7 \times 10^{-8}$, `experiment_data/followup/paired_mcnemar_v1_vs_v2.csv`).
- **Outperforms 9 Lightweight Backbones (5 seeds, matched protocol)**: Beats `iFormer-T` (ICLR'25, 94.26%), `EfficientViM-M1` (CVPR'25, 94.08%), `StarNet-S2` (CVPR'24, 93.47%), `SHViT-S1` (CVPR'24, 93.41%), `GhostNet` (93.08%), `FasterNet-T0` (CVPR'23, 93.06%), `ShuffleNetV2` (92.49%), `LSNet-T` (CVPR'25, 91.23%), and `MobileNetV4-Conv-S` (ECCV'24, 89.71%) across 5/5 seeds (`experiment_data/cle_comparison_backbones.csv`).
- **Outperforms Classical Fine-Tuning Strategies**: Beats `LP-FT` (93.16%), `L2-SP` (92.82%), `Surgical FT` (93.25%), `cRT` (94.19%), and `τ-norm` (94.06%) under identical 5-seed protocols (`experiment_data/ft_strategy_comparison.csv`).
- **Cross-Domain & Cross-Backbone Generalization**: Validation-only transferability gate selects the optimal freezing tier on **6/6 domains** (`CLE`, `BUSI`, `heelBone`, `COVID-CT`, `CUB-200`, plus pre-registered out-of-sample `TCGA`, `experiment_data/transferability_gate.csv`), and EPIC modules consistently improve `ConvNeXt-Tiny`, `FasterNet-T0`, and `StarNet-S2`.

---

## 3. Repository Structure

```text
EPIC-MobileNet/
├── CLAUDE.md / AGENTS.md                # ★ AI assistant entrypoint & rules for SCI paper writing
├── README.md                            # Project overview, results & quick start
├── requirements.txt / class_indices.json
│
├── docs/                                # ★ Structured SCI Paper Writing Documentation
│   ├── 01_Method_Innovation_Analysis_Claude.md   # Method innovation report (by Claude)
│   ├── 02_Mathematical_Formulation_for_Paper.md  # Unified equations (1)-(18) ↔ exact code lines
│   ├── 03_Code_Map_and_Intermediate_Explorations.md # Core vs. Baseline vs. Negative/Ablation map
│   ├── 04_Experimental_Data_Dictionary.md        # Paper Tables 1-6 ↔ CSV/JSON mapping
│   └── original_notes/                           # Archived original Chinese lab notes (v1 & v2)
│
├── models/                              # Backbone & EPIC Architecture Definitions
│   ├── README.md                        # Module role tags ([BASELINE], [CORE], [ABLATION])
│   ├── MobileNetV3.py                   # [BASELINE] Standard MobileNetV3-Large (4.206M)
│   ├── timm_light.py                    # [COMPARISON] Recent lightweight backbones via timm
│   └── optimize/
│       ├── mbv3_cle_r6.py               # [CORE-V1] Evidence-preserving freeze, FOV mask, DCE head (+ archived R6 negative candidates)
│       ├── epic_evidence.py             # [CORE-V2] Multi-scale FOV mean & radial center-periphery descriptors (+ moment controls)
│       ├── epic_adapter.py              # [ABLATION] /16 FOV-mean-conserving residual adapter control
│       └── epic_fov_gate.py             # [ABLATION] Learnable texture/radial FOV pooling gate control
│
├── epic_gate.py                         # [CORE-V1/V2] Train/val-only transferability gate
├── epic_refit.py                        # [CORE-V1] Stage-2 decoupled L2 convex head refitting
├── train_cle_fair.py                    # [PIPELINE] Stage-1 fair training & strict weight audit
├── evaluate.py / cle_fair_common.py     # [PIPELINE] 9-metric + clinical sensitivity + bootstrap CI evaluator
├── train.py / my_dataset.py / utils.py / consensus_manifest.py
├── demo.py / selftest.py                # [VERIFY] Dataset-free forward demo & unit self-tests
│
├── audit/                               # Stage-2 Orbit-Consistent Optimization & Reproduction Suite
│   ├── README.md                        # Categorizes all 22 scripts into Core-v2 vs. Ablation Controls
│   ├── epic_protocol.py                 # Matched-seed CLE loader, SHA-256 verification & scoring
│   ├── epic_bank.py                     # D4 (8-view) group transforms & feature bank builder
│   ├── epic_invariant_head.py           # [CORE-V2] Dihedral orbit-consistent convex head solver
│   ├── epic_combo.py                    # [CORE-V2] Validation-fitted dual-head probability fusion
│   ├── epic_calibration.py              # [CORE-V2] Validation-fitted soft-F1 temperature/offset calibration
│   ├── epic_route.py                    # [CORE-V2] Uncertainty-routed selective multi-view inference
│   ├── epic_multi_replay.py             # [CORE-V2] End-to-end reproduction from raw CLE images
│   └── ...                              # Reference replay & 12 controlled exploratory ablations
│
└── experiment_data/                     # Complete Experimental Results & Fitted Convex Heads
    ├── README.md                        # Quick index of experimental tables
    ├── cle_main_results.csv             # 5-seed step-by-step main ablation chain
    ├── cle_comparison_backbones.csv     # 5-seed comparison vs. 9 lightweight SOTA backbones
    ├── ft_strategy_comparison.csv       # Comparison vs. LP-FT/L2-SP/Surgical-FT/cRT + cross-backbone
    ├── transferability_gate.csv         # 6-domain transferability gate results
    ├── crossdomain_ablation.csv         # 5 external domains × 6 configs × 3 seeds
    ├── R6_GATE_PREREG.md                # Out-of-sample TCGA gate pre-registration record
    ├── significance.csv                 # Paired bootstrap 95% CIs, McNemar & paired t-test
    ├── error_structure.csv              # Subtype-level clinical error reduction (63 -> 18 missed malignancies)
    ├── model_complexity.csv             # Params, MACs, CPU & GPU latency/throughput
    ├── negative_screening_summary.csv   # 14 rejected R6 architectural candidates
    ├── run_meta/                        # Stage-1 & Stage-2 provenance metadata (seeds 42-46)
    └── followup/                        # Stage-2 (EPIC-v2) archived weights, predictions & grids
        ├── selected/                    # ★ EPIC-v2 Optimal locked recipe, .npz heads & per-image CSVs
        ├── efficient/                   # ★ EPIC-v2 Efficient (1.52 fwd/img) recipe, .npz heads & CSVs
        ├── reference_v1/                # EPIC-v1 per-image test predictions for paired statistical tests
        ├── replayed_metrics.csv         # End-to-end raw-image verified metrics across 11 variants
        ├── invariant_head_val_and_test_grid.csv # Full 180-config validation & test grid for strict val-selection
        ├── paired_mcnemar_v1_vs_v2.csv  # Exact paired McNemar tests (v2 Optimal & Efficient vs. v1)
        ├── rankings/                    # Full ablation rankings across 13 hypothesis families
        └── trained/                     # Epoch logs for adapter, distillation & learnable-pool controls
```

---

## 4. AI-Assisted SCI Paper Writing Navigation

When prompting an AI (Claude, ChatGPT, Cursor, etc.) on this repository:
- **"Write Section 3 (Methodology)"** → Point the AI to [`CLAUDE.md`](CLAUDE.md) and [`docs/02_Mathematical_Formulation_for_Paper.md`](docs/02_Mathematical_Formulation_for_Paper.md).
- **"Generate LaTeX tables and statistical analysis for Section 4 (Experiments)"** → Point the AI to [`docs/04_Experimental_Data_Dictionary.md`](docs/04_Experimental_Data_Dictionary.md).
- **"Write Ablation Study & Discussion explaining why simpler structural priors beat complex dynamic modules"** → Point the AI to [`docs/03_Code_Map_and_Intermediate_Explorations.md`](docs/03_Code_Map_and_Intermediate_Explorations.md).

---

## 5. Quick Verification & Reproduction

### A. Dataset-Free Self-Test (Runs Anywhere on CPU/GPU)
```bash
pip install -r requirements.txt
python selftest.py        # Verifies imports, freeze+BN semantics, sklearn==torch convex head, FOV mask properties
python demo.py --cpu      # Runs synthetic circular-FOV CLE image forward pass (2.975M params, 1136-D evidence)
```

### B. Full Training & Stage-2 Reproduction (With `cle_ac_v1` Dataset)
1. **Stage 1 & Gate & EPIC-v1 Refit**: See [`docs/original_notes/运行与测试说明.md`](docs/original_notes/运行与测试说明.md) (`train_cle_fair.py` → `epic_gate.py` → `epic_refit.py` → `evaluate.py`).
2. **EPIC-v2 Optimal & Efficient Raw-Image Replay**:
   ```bash
   export EPIC_CLE_DATA=/path/to/cle_ac_v1
   export EPIC_WEIGHTS_ROOT=/path/to/weights_cle_ac_v1_r6

   # Reproduce EPIC-v2 Optimal (98.385% Macro-F1, 8.00 forwards/img)
   python -m audit.epic_multi_replay --recipe experiment_data/followup/selected/recipe.json --out runs/repro_optimal

   # Reproduce EPIC-v2 Efficient (98.271% Macro-F1, 1.52 forwards/img)
   python -m audit.epic_multi_replay --recipe experiment_data/followup/efficient/recipe.json --out runs/repro_efficient
   ```
