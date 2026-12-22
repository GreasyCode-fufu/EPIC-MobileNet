# `models/` — Baseline, Core EPIC Modules & Archived Ablation Candidates

To prevent confusion during code review or AI-assisted paper writing, every file and class under `models/` is explicitly tagged below.

## Role Taxonomy

| File | Class / Function | Status Tag | Description |
|---|---|---|---|
| `MobileNetV3.py` | `MobileNetV3`, `mobilenet_v3_large` | **`[BASELINE]`** | Standard torchvision-identical MobileNetV3-Large (`4.206M` params, `/32` GAP + `960→1280→3` MLP head). Primary baseline of the paper. |
| `timm_light.py` | `mobilenetv4_conv_small`, `starnet_s2` | **`[COMPARISON]`** | Wrapper for recent lightweight comparison backbones via `timm`. |
| `optimize/mbv3_cle_r6.py` | `MBV3R6` (`freeze_upto=12, freeze_bn=True`), `mbv3_r6_fz16` | **`[CORE-V1/V2]`** | **Innovation ① (Stage 1)**: Freezes `features[0..12]` (`/2–/16`) weights and locks BatchNorm in `.eval()` mode to preserve pretrained mid-level tissue evidence. |
| `optimize/mbv3_cle_r6.py` | `fov_weights`, `ConvexEvidenceHead`, `MBV3Convex`, `mbv3_dce4m` | **`[CORE-V1/V2]`** | **Innovations ② & ③**: Quarter-resolution parameter-free circular FOV mask (`fov_weights`), 4-scale (`/4,/8,/16,/32`, 1136-D) masked tissue pooling, and linear convex deployment head (`2.975M` total params). |
| `optimize/epic_evidence.py` | `Evidence` (`"mean"` & `"radial"` keys) | **`[CORE-V2 / OPTIMAL]`** | **Innovation ② (Radial Extension)**: Simultaneous extraction of 1136-D 4-scale FOV mean evidence and 1112-D 3-scale (`/8,/16,/32`) center–periphery radial contrast $(1-r^2)_+$. |
| `optimize/epic_evidence.py` | `fov_completion`, `paired_variation`, `paired_scales` (`"soft"`, `"dispersion"`, `"roughness"`, `"cross_*"`) | `[ABLATION CONTROL]` | Alternative second-order spatial/cross-scale FOV statistics evaluated as paired controls against `"mean"` + `"radial"`. |
| `optimize/mbv3_cle_r6.py` | `StarEvidenceHead`, `LSAgg`, `IDCAgg`, `EdgeHead`, `anchor_net`, `mbv3_r6_fz16bn` | `[REJECTED R6 CANDIDATE]` | Historical end-to-end heads/modules (StarNet bilinear head, LSConv, InceptionNeXt IDC, Sobel edge auxiliary head, `/16` L2 anchor, TinyTL BN-adaptive freeze). All rejected by paired multi-seed screening (`experiment_data/negative_screening_summary.csv`). **Do NOT include in the Proposed Method section.** |
| `optimize/epic_adapter.py` | `LocalResidual`, `EPICAdapter` | `[ABLATION CONTROL]` | Exploratory `/16` FOV-mean-conserving residual adapter control (`experiment_data/followup/trained/adapter/`). Not used in final EPIC-MobileNet. |
| `optimize/epic_fov_gate.py` | `FOVGate` | `[ABLATION CONTROL]` | Exploratory learnable texture/radial exponential FOV pooling gate (`experiment_data/followup/trained/pool/`). Outperformed by parameter-free FOV + convex head. |
