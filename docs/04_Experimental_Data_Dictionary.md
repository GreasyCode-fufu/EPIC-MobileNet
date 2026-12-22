# 实验数据字典与 SCI 论文图表映射指南

本仓库将所有实验指标、跨种子统计检验、复杂度测试、预注册门控记录以及训练好的轻量凸分类头（`.npz`）完整保存在 `experiment_data/` 目录下。AI 助手在生成论文表格、统计检验结论或绘制图表时，请直接按本指南索引对应的数据文件，**切勿凭空编造任何数字**。

---

## 1. 论文标准表格与数据源一一对应表

| 建议论文表格 | 表格主题 | 直接对应的数据文件 |
|---|---|---|
| **Table 1** | **CLE 主数据集与 9 种轻量级 SOTA 主干对比**（含参数量、MACs、CPU/GPU 延迟与吞吐） | `experiment_data/cle_comparison_backbones.csv`<br>`experiment_data/model_complexity.csv`<br>`experiment_data/followup/replayed_metrics.csv`（补充 EPIC-v2 Optimal & Efficient） |
| **Table 2** | **从 Baseline 到最优方法的完整递进消融表**（Baseline → +① → +①+② → +③ 四尺度 FOV → +④ 轨道一致性凸头 → +⑤/⑥ 融合校准与选择性路由） | Stage 1/v1 (5 seeds & 3 seeds): `experiment_data/cle_main_results.csv`<br>Stage 2/v2 (3 seeds 42–44): `experiment_data/followup/replayed_metrics.csv` & `experiment_data/followup/invariant_head_val_and_test_grid.csv` |
| **Table 3** | **与主流迁移微调/解耦策略的同协议对比**（LP-FT, L2-SP, Surgical FT, cRT, $\tau$-norm, TinyTL BN-adaptive） | `experiment_data/ft_strategy_comparison.csv` (`section == exp1_ft_strategies`) + `experiment_data/negative_screening_summary.csv` |
| **Table 4** | **轨道一致性惩罚 $\eta$ 的剂量-响应与严格验证集选参消融**（$\eta \in \{0, 1.6, 3.2, 6.4, 12.8\}$ × 单视图/4 翻转/8 D4 视图） | `experiment_data/followup/invariant_head_val_and_test_grid.csv`<br>`experiment_data/followup/rankings/invariant_expanded/rank.csv` |
| **Table 5** | **跨主干通用性（ConvNeXt-T, StarNet-S2, FasterNet-T0）与 6 数据集跨域可迁移性门控验证**（含 TCGA 预注册样本外盲测） | 跨主干：`experiment_data/ft_strategy_comparison.csv` (`exp2_*`) & `experiment_data/cross_backbone_gate.json`<br>跨域：`experiment_data/transferability_gate.csv`、`experiment_data/crossdomain_ablation.csv`、`experiment_data/R6_GATE_PREREG.md` |
| **Table 6 / Fig** | **临床亚型误差结构分析与逐图配对显著性检验**（恶性胃癌/异型增生漏诊率下降 71%，配对 Bootstrap CI & McNemar $p$ 值） | v1 vs Baseline: `experiment_data/significance.csv` & `experiment_data/error_structure.csv`<br>v2 vs v1: `experiment_data/followup/paired_mcnemar_v1_vs_v2.csv`<br>逐图预测概率（可画 ROC / PR / 混淆矩阵 / 可靠性曲线）：`experiment_data/followup/{reference_v1,efficient,selected}/seed{42,43,44}.csv` |

---

## 2. `experiment_data/` 一级目录文件详解（Stage 1 / EPIC-v1 及多域多主干基准）

| 文件名 | 行数 / 粒度 | 内容与关键字段解读 |
|---|---|---|
| `cle_main_results.csv` | 8 配置 × (5 seeds + MEAN + STD) | 主域核心消融链：含 `Macro-F1, Accuracy, Weighted-F1, BalAcc, mSens, mSpec, Kappa, MCC, AUROC` 9 项总体指标及 `sens_Benign, sens_Malignant, sens_Normal` 三类敏感度。注意：可从中同时提取 5 seeds（42–46）均值和与 v2 严格对齐的 3 seeds（42–44）均值。 |
| `cle_comparison_backbones.csv` | 11 模型（5 seeds） | MobileNetV3-L、StarNet-S2 (CVPR'24)、MobileNetV4-Conv-S (ECCV'24)、FasterNet-T0 (CVPR'23)、GhostNet、ShuffleNetV2、LSNet-T (CVPR'25)、SHViT-S1 (CVPR'24)、iFormer-T (ICLR'25)、EfficientViM-M1 (CVPR'25) 与 EPIC-v1 的同协议精度与实测硬件延迟。 |
| `ft_strategy_comparison.csv` | 2 部分共 37 行 | ① `exp1_ft_strategies`：同主干下 EPIC 与 LP-FT、L2-SP、Surgical FT（各分块及 val 选块）、cRT、$\tau$-norm 的 5-seed 公平对比；<br>② `exp2_*`：将 EPIC 门控与 ①②③ 组件迁移至 `convnext_tiny`、`starnet_s2`、`fast_t0` 的 5-seed 消融结果。 |
| `transferability_gate.csv` | 6 个数据集 | `CLE, BUSI, heelBone, covid, CUB-200, TCGA` 上的 `LP_val_F1`、`FT_val_F1`、`gap`、门控自动选档 `gate_v2_pick`、三档实测 `test` F1 与相对同批 baseline 增益（6/6 域全正）。 |
| `crossdomain_ablation.csv` | 5 外部域 × 6 配置 × 3 seeds | 外部 5 域上每个随机种子的逐配置（`baseline, ①, ①+②, ①+②+③, ②+③, LP-arm+②③`）明细数据。 |
| `R6_GATE_PREREG.md` | 预注册时间戳档案 | 记录了在查看 TCGA 任何测试结果前锁定的三档门控阈值（$0, 1.5$）及对 TCGA（$\text{gap}=+1.71$）的样本外预测验证全过程。 |
| `significance.csv` | 5 seeds + paired-t | EPIC-v1 vs Baseline 逐种子 `dF1`、10,000 次配对 Bootstrap 95% CI、`fixes/breaks` 计数、McNemar $p$ 值及跨种子配对 $t$ 检验（$t=20.42, p=3.40\times 10^{-5}$）。 |
| `error_structure.csv` | 10 类亚型错误方向 | 5 seeds 累计亚型混淆统计（如 `M:cance->B` 从 35 降至 13，`M:dyspl->B` 从 28 降至 5，合计恶性漏判为良性 `63 -> 18`）。 |
| `model_complexity.csv` | 12 注册模型 | 参数量（M）、MACs（G）、CPU 单线程/4 线程延迟（ms）、GPU `bs=1` 延迟（ms）与 `bs=64` AMP 吞吐（img/s）。 |
| `negative_screening_summary.csv` | 14 项被否决候选 | R6 阶段所有未通过配对种子检验的架构/辅助损失候选及其实测 `paired_dF1`（用于论文消融与讨论）。 |
| `run_meta/*.json` | 5 seeds × 2 阶段 | 阶段 1 主干训练（含预训练权重严格加载审计 `unexpected=0`）与阶段 2 凸头重拟合（含源权重 SHA-256 与 $C$ 网格选择）的完整溯源元数据。 |
| `_build_data.py` | 溯源汇总脚本 | 展示上述全部 CSV 如何从 `evaluate.py` 原始 `results.json` 自动汇总生成（零人工抄录）。 |

---

## 3. `experiment_data/followup/` 二级目录详解（Stage 2 / EPIC-v2 轨道一致性与最优/高效配方）

| 路径 | 内容与用途 |
|---|---|
| `rollup.json` | 核心汇总 JSON：对比 `mean_original_native`（EPIC-v1 单视图 96.430%）、`mean_original_d4`（EPIC-v1 八视图 TTA 对照 97.470%）与 `mean_selected`（EPIC-v2 最优版 **98.385%**）。 |
| `replayed_metrics.csv` | **从原始 CLE 测试图直接端到端复跑验证过**的 11 组配置 × 3 seeds（42–44）完整 9 项指标 + `malignant_recall` + `forwards`（平均每图主干前向次数）。 |
| `invariant_head_val_and_test_grid.csv` | **【重要】** 轨道一致性凸证据头全部 180 组配置（3 种特征模式 × 3 种评测视图 × 4 档 $\lambda$ × 5 档 $\eta$）在 3 seeds 上的 **`val` Macro-F1 与 `test` Macro-F1/AUROC/AUPRC 完整对照表**。可用于严格执行“仅按 `val` 选超参、在 `test` 报告一次”的无偏学术评测！ |
| `paired_mcnemar_v1_vs_v2.csv` | EPIC-v2 最优版（8.00 fwd/img）与 EPIC-v2 高效版（1.52 fwd/img）相对 EPIC-v1 单视图在 seeds 42/43/44 上的逐图纠正数、新错数与精确双侧 McNemar $p$ 值。 |
| `selected/` | **EPIC-v2 最优版（98.385% Macro-F1）锁定归档**：<br>- `recipe.json`：完整超参、融合权重（0.88）、校准参数及源主干/分类头 SHA-256；<br>- `head{42,43,44}_1.npz`（1136 维均值轨道一致性凸头权重）与 `head{42,43,44}_2.npz`（2248 维均值+径向轨道一致性凸头权重）；<br>- `replay.json`：复跑混淆矩阵与逐类详细指标；<br>- `seed{42,43,44}.csv`：576 张测试图每张图的真实标签、预测类别与三类输出概率。 |
| `efficient/` | **EPIC-v2 高效版（98.271% Macro-F1，平均 1.52 次前向/图）锁定归档**：<br>- `recipe.json`：路由门限（`val` 第 90 百分位）、路由张数（95/100/107 张）与 SHA-256；<br>- `head{42,43,44}_1.npz`、`replay.json`、`seed{42,43,44}.csv`（576 张测试图逐图预测概率）。 |
| `reference_v1/` | `seed{42,43,44}.csv`：EPIC-v1 单视图在相同 576 张测试图上的逐图预测概率（与 `selected/`、`efficient/` 文件名逐行对齐，可直接用于绘制配对 ROC/PR 曲线、混淆矩阵对比和 Bootstrap 显著性计算）。 |
| `rankings/*/rank.csv` | 13 个探索子方向的完整排名表（`invariant_expanded`, `invariant`, `convex`, `views`, `route`, `combo`, `calibration`, `axes`, `fisher`, `geometry_head`, `mixture_gate`, `cross_scale`）。 |
| `trained/{adapter,distill,pool}/` | 三个需要反向传播梯度更新的对照实验（`/16` 均值守恒适配器、单视图学生蒸馏、可学习 FOV 池化门控）逐 epoch 训练损失与验证集 Macro-F1/NLL 轨迹日志。 |
| `cutoff.json` & `实验设计.md` | 实验冻结时间戳、数据集精确张数（2077/427/576）以及阶段 2 五组科学假设的配对对照设计说明。 |
