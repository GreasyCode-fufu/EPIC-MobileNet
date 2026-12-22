# `audit/` — Stage-2 Orbit-Consistent Convex Optimization, Selective Routing & Ablation Suite

All scripts in `audit/` operate on the frozen Stage-1 EPIC-MobileNet backbones (`seeds 42, 43, 44`, SHA-256 verified) under the fixed `cle_ac_v1` split (`2077 train / 427 val / 576 test`).

## 1. Core Optimal & Efficient EPIC-v2 Pipeline (`[CORE-V2]`)

| Script | Role in Final Proposed Method |
|---|---|
| `epic_protocol.py` | Matched-seed CLE dataset loader, deterministic RNG setup, checkpoint SHA-256 verification, and 9-metric evaluation wrapper. Supports `EPIC_CLE_DATA` and `EPIC_WEIGHTS_ROOT` env vars. |
| `epic_bank.py` | Defines exact pixel-permutation $D_4$ dihedral group views (`view(x, i)`, $i \in \{0..7\}$) and extracts multi-view FOV descriptors (`mean`, `radial`, etc.) from a single shared forward pass per view. |
| `epic_invariant_head.py` | **Core Innovation ③**: Solves the strictly convex multinomial logistic objective with within-image $D_4$ orbit covariance penalty $\frac{\eta}{2}\operatorname{tr}(W^\top C_{\text{orbit}} W)$ via L-BFGS-B. |
| `epic_combo.py` | Fits bounded linear/log-linear fusion weights $\alpha \in [0.12, 0.88]$ on `val` between complementary heads (`mean` on 4 flips + `mean_radial` on 8 $D_4$ views). |
| `epic_calibration.py` | Fits bounded temperature scaling and class decision offsets on `val` using NLL + soft Macro-F1 reward. |
| `epic_route.py` | **Core Innovation ④ (Efficiency)**: Computes single-view margin uncertainty $1 - (p_{(1)} - p_{(2)})$, locks threshold at the 90th percentile of `val`, and routes only ~17% uncertain test images to 3 flip views (**1.52 forwards/image**). |
| `epic_multi_replay.py` | End-to-end verifier that loads `experiment_data/followup/{selected,efficient}/recipe.json` and `.npz` heads, runs inference directly from raw CLE test images, verifies SHA-256 digests, and outputs per-image predictions. |

## 2. Reference Replay & Archiving (`[REFERENCE]`)

| Script | Purpose |
|---|---|
| `epic_reference.py` | Replays original single-view EPIC-v1 (`mbv3_fz16_dce4m`) on raw CLE `val`/`test` images for exact paired comparison. |
| `epic_replay.py` | Single-head raw-image replay and 8-view $D_4$ test-time augmentation (TTA) control on original EPIC-v1 head (`97.47%`). |
| `epic_archive.py` | Packages verified raw-image replay metrics, `.npz` head weights, rankings, and training logs into `experiment_data/followup/`. |

## 3. Intermediate Hypotheses & Ablation Controls (`[ABLATION CONTROL]`)

These scripts are **not** part of the final deployed model; their outputs in `experiment_data/followup/rankings/` and `trained/` provide rigorous ablation comparisons for the SCI paper:

- `epic_convex.py` — Unconstrained ($\eta=0$) convex head baseline & FOV descriptor screening (`GROUPS`, `SCHEMES`, `design`, `transform` helpers here are also imported by core modules).
- `epic_views.py` — Test-time multi-view weighting & variance penalty without orbit-consistent head training.
- `epic_fisher.py` — Closed-form orbit-shrunk Fisher linear discriminant comparator.
- `epic_axis_head.py` — Hierarchical conditional clinical-axis head (Normal vs. Lesion $\to$ Benign vs. Malignant).
- `epic_perturb.py` & `epic_geometry_head.py` — 24-view continuous scale/shift/exposure perturbation bank vs. clean 8-view algebraic $D_4$ group.
- `epic_groups.py` & `epic_group_head.py` — Patient-group vs. class-balanced weighting in orbit covariance.
- `epic_mixture_gate.py` — Case-wise entropy/JS-divergence adaptive gating vs. static validation-fitted fusion weight.
- `epic_distill.py` — Distilling the 8-view orbit teacher back into a fine-tuned single-view backbone.
- `epic_train_adapter.py` — Training `/16` FOV-mean-conserving residual adapter (`models/optimize/epic_adapter.py`).
- `epic_train_pool.py` — Training learnable texture/radial FOV pooling gates (`models/optimize/epic_fov_gate.py`).
- `run_epic_*.sh` — Reproducible shell recipes used to run each audit batch on the GPU server.
