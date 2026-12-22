"""EPIC-MobileNet Stage-2 Optimization, Verification & Exploratory Ablation Suite (`audit`).

Module Taxonomy (for developers and AI paper-writing assistants):
  [CORE-V2 / OPTIMAL METHOD]
    - epic_protocol.py       : Matched-seed CLE dataset protocol, checkpoint SHA-256 verification, metrics.
    - epic_bank.py           : Dihedral D4 (8-view) group transforms & multi-view FOV evidence extraction.
    - epic_invariant_head.py : Core Innovation — D4 Orbit-Consistent Convex Evidence Head (L-BFGS-B).
    - epic_combo.py          : Validation-fitted probability fusion of Mean Head (4 flips) & Radial Head (8 D4).
    - epic_calibration.py    : Validation-fitted decision calibration (temperature + bounded class offsets).
    - epic_route.py          : Efficiency Extension — Uncertainty-routed selective multi-view inference (1.52 fwd/img).
    - epic_multi_replay.py   : End-to-end raw-image reproduction of Optimal (`selected`) and Efficient (`efficient`) recipes.

  [REFERENCE & ARCHIVING]
    - epic_reference.py      : Single-view raw-image replay of EPIC-v1 (`mbv3_fz16_dce4m`).
    - epic_replay.py         : Single-head & 8-view D4 TTA control replay from raw CLE images.
    - epic_archive.py        : Packages verified runs, rankings, and `.npz` heads into `experiment_data/followup/`.

  [INTERMEDIATE / ABLATION / NEGATIVE CONTROLS] (Not part of final inference architecture)
    - epic_convex.py         : Unconstrained (eta=0) convex head baseline & FOV descriptor screening helpers.
    - epic_axis_head.py      : Hierarchical conditional clinical-axis head (Normal vs Lesion, Benign vs Malignant).
    - epic_views.py          : Test-time view weighting baseline without orbit-consistent head training.
    - epic_fisher.py         : Closed-form orbit-shrunk Fisher discriminant comparator.
    - epic_perturb.py        : Continuous geometric/photometric perturbation feature bank (24 views).
    - epic_geometry_head.py  : Separate geometric/exposure nuisance covariance penalties vs algebraic D4 orbit.
    - epic_groups.py         : Historical patient-group SHA-256 matching helper.
    - epic_group_head.py     : Patient-balanced vs class-balanced orbit covariance weighting control.
    - epic_mixture_gate.py   : Sample-wise entropy/JS-divergence gating comparator vs static validation weight.
    - epic_distill.py        : Single-view backbone distillation from 8-view orbit teacher.
    - epic_train_adapter.py  : FOV-mean-conserving `/16` spatial residual adapter training control.
    - epic_train_pool.py     : Learnable texture/radial FOV confidence pooling training control.
"""
