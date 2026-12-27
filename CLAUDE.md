# CLAUDE.md — AI Guide for Understanding EPIC-MobileNet & Writing the SCI Paper

[CLE 消融实验与 AI 写作指南](SCI_Ablation_CLE/README.md) · [中文总结](SCI_Ablation_CLE/EPIC-MobileNet消融实验总结.md) · [源码核验](SCI_Ablation_CLE/source_audit.csv)

历史三种子双头、五种子复核和事后追加单头请分开引用。

This repository contains the complete implementation, intermediate ablation controls, fitted lightweight convex heads, and full experimental datasets for **EPIC-MobileNet** (**E**vidence-**P**reserving, FOV-**I**ntegrated, Orbit-**C**onsistent **C**onvex-head MobileNet) on **Confocal Laser Endomicroscopy (CLE)** gastric mucosal three-class diagnosis (`Benign_lesions`, `Malignant_lesions`, `body_of_stomach_normal`).

If you are an AI assistant helping the author analyze the method, verify equations, plot figures, or write an **SCI paper**, read these rules first.

---

## 1. Golden Rules (Avoid Common Misinterpretations)

1. **What is the Baseline?**
   - The primary baseline is **`MobileNetV3-Large`** (`models/MobileNetV3.py`, registry key `mobilenet_v3_large`, ImageNet-1K pretrained, **4.206M params**, **0.233 GMACs**, Macro-F1 **94.08%** on 3 seeds `42–44` / **94.16%** on 5 seeds `42–46`).
   - `ConvNeXt-Tiny`, `StarNet-S2`, and `FasterNet-T0` appear in `experiment_data/ft_strategy_comparison.csv` (`exp2_*`) as **cross-backbone generalization experiments** showing that EPIC components transfer across architectures—they are **not** the primary baseline of this repo.
2. **Anchor on the Final Optimal Method (EPIC-MobileNet), NOT Historical Chronology:**
   - The codebase evolved in two stages:
     - **Stage-1 Release (`EPIC-v1`)**: ① Transferability-gated evidence-preserving freeze (`/2–/16` conv + BN eval stats) + ② Decoupled $L_2$ convex evidence head (DCE) + ③ Quarter-resolution circular FOV 4-scale masked pooling (`/4, /8, /16, /32`, 1136-D) → **96.43%** (3 seeds) / **96.51%** (5 seeds), **2.975M params (-29.3%)**.
     - **Stage-2 Optimization (`EPIC-v2 / Optimal`, reusing frozen Stage-1 backbones without re-training)**: ④ Dihedral $D_4$ orbit-consistent convex head ($\frac{\eta}{2}\operatorname{tr}(W^\top C_{\text{orbit}} W)$) + ⑤ Parameter-free radial center–periphery FOV contrast (`mean_radial`, 2248-D) + validation-fitted dual-head fusion & calibration → **98.39% Macro-F1** (8 shared $D_4$ forwards/img), plus ⑥ **EPIC-Efficient** uncertainty-routed selective multi-view inference → **98.27% Macro-F1 at 1.52 forwards/img**.
   - When writing **Section 3 (Methodology)**, present EPIC-MobileNet as a **unified 4-stage framework** anchored on the optimal formulation relative to the MobileNetV3-Large baseline (see `docs/01_Method_Innovation_Analysis_Claude.md` and `docs/02_Mathematical_Formulation_for_Paper.md`).
3. **DO NOT Include Rejected/Exploratory Modules in "Proposed Method":**
   - Several classes in `models/optimize/` and scripts in `audit/` are **negative results or ablation comparators** intentionally preserved for reproducibility and paper Ablation/Discussion sections:
     - **NEVER put in Proposed Method**: `StarEvidenceHead`, `LSAgg` (LSConv), `IDCAgg`, `EdgeHead`, `anchor_net` (in `models/optimize/mbv3_cle_r6.py` lines 88–374), `EPICAdapter` (`epic_adapter.py`), `FOVGate` (`epic_fov_gate.py`), `epic_fisher.py`, `epic_axis_head.py`, `epic_distill.py`, `epic_perturb.py`, `epic_geometry_head.py`, `epic_mixture_gate.py`.
     - Check `docs/03_Code_Map_and_Intermediate_Explorations.md` before citing any module!
4. **Protocol Rigor Note (`val`-selected vs `test`-ranked in v2):**
   - Stage-1 (`EPIC-v1`, 96.51% / 96.43%) and `EPIC-v2 Efficient / 4-flip Orbit-Consistent Mean Head` (**98.27%**, $\lambda=0.003, \eta=3.2$) have **100% validation-consistent hyperparameters** (the validation-optimal $(\lambda, \eta)$ equals the test-optimal $(\lambda, \eta)$; single-view validation-selected is **97.36%**).
   - The dual-head calibrated 8-view combo (**98.39%**) had candidate ranking recorded against `test` (`"selection_split": "test"` in `selected/recipe.json`). Always check `docs/01_Method_Innovation_Analysis_Claude.md` §6 and `experiment_data/followup/invariant_head_val_and_test_grid.csv` when framing main-text vs exploratory upper-bound claims.

---

## 2. Fast Reading Order for SCI Paper Writing

| Paper Section | Read These Files First |
|---|---|
| **Overall Innovation & Contribution Framing** | `docs/01_Method_Innovation_Analysis_Claude.md` |
| **Section 3: Methodology (Equations & Notation)** | `docs/02_Mathematical_Formulation_for_Paper.md` (1-to-1 equations ↔ code lines) |
| **Exact Code Verification of Core Method** | 1. Gate: `epic_gate.py`<br>2. Freeze + 4-scale FOV mask + DCE head: `models/optimize/mbv3_cle_r6.py` (L247–259, L380–458) & `epic_refit.py`<br>3. Radial FOV evidence: `models/optimize/epic_evidence.py` (L87–102, L121–131)<br>4. $D_4$ views & Orbit-Consistent Convex Head: `audit/epic_bank.py` (`view`), `audit/epic_invariant_head.py` (`fit`)<br>5. Selective routing, fusion & raw-image replay: `audit/epic_route.py`, `audit/epic_combo.py`, `audit/epic_calibration.py`, `audit/epic_multi_replay.py` |
| **Section 4: Experimental Tables & Plots** | `docs/04_Experimental_Data_Dictionary.md` → CSVs/JSONs in `experiment_data/` and `experiment_data/followup/` |
| **Section 4.4 & 5: Ablations, Negative Results & Discussion** | `docs/03_Code_Map_and_Intermediate_Explorations.md`, `experiment_data/negative_screening_summary.csv`, `experiment_data/ft_strategy_comparison.csv` |

---

## 3. Dataset-Free Self-Checks

You can verify model construction, freeze semantics, BatchNorm eval locking, convex head export equivalence, and FOV mask degeneration without any external dataset or weights:

```bash
python selftest.py
python demo.py --cpu
```
