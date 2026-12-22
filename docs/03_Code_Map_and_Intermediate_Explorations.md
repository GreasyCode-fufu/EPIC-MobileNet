# 代码逻辑地图与中间探索/负结果归档说明

> **给 AI 论文写作助手的核心提示（CRITICAL RULE FOR AI ASSISTANTS）**：
> 本仓库为了保证学术可复现性与消融实验完整性，**同时保留了最终入选方法（EPIC-MobileNet）与研发过程中被严格证伪/淘汰的中间候选模块**。
> - 在撰写论文 **Section 3 (Proposed Method)** 时，**只能**引用标记为 `[CORE-V1]` 与 `[CORE-V2 / OPTIMAL]` 的模块；
> - **严禁**将标记为 `[REJECTED / ABLATION CONTROL]` 的模块（如 `StarEvidenceHead`、`LSAgg`、`IDCAgg`、`EdgeHead`、`EPICAdapter`、`FOVGate`、蒸馏、Fisher 判别头等）误写进最终网络架构；
> - 这些中间探索模块是撰写论文 **Section 4.4 (Ablation Study)** 与 **Section 5 (Discussion: Why Simple Structural Priors Outperform Heavy Learnable Modules on Small-Sample CLE)** 的宝贵实证素材！

---

## 1. 全仓库代码角色分类总表

### A. 基线与对比主干（`[BASELINE & BACKBONES]`）

| 文件路径 | 关键类 / 函数 | 角色定位 | 论文对应章节 |
|---|---|---|---|
| `models/MobileNetV3.py` | `MobileNetV3`, `mobilenet_v3_large` | **主 Baseline**（torchvision 同构，4.206M 参数，末层 GAP + `960→1280→3` MLP 头） | Sec 4.1 Baseline & Implementation |
| `models/timm_light.py` | `mobilenetv4_conv_small`, `starnet_s2` | 近年轻量级主干对比封装（配合上游实验测试了 9 种轻量 SOTA 主干） | Sec 4.2 Comparison with Lightweight Backbones |
| `train_cle_fair.py` | `main`, `load_pretrained_weights_strict` | 公平对比训练入口（AdamW, cosine, AMP, val Macro-F1 选点, 预训练权重严格加载审计） | Sec 4.1 Training Protocol |
| `evaluate.py` | `compute_metrics`, `main` | 统一评估脚本（9 项总体指标 + 逐类敏感度/特异度 + bootstrap CI + 延迟/吞吐） | Sec 4.1 Evaluation Metrics |
| `cle_fair_common.py` | `MODEL_REGISTRY`, `build_model` | 模型注册表与公共构建器（注：注册表中包含上游仓库的 ResNet/ViT/Swin/ConvNeXt 键名，本项目仅运行 MobileNetV3 与 EPIC 系列） | — |

---

### B. 最终入选核心方法（`[CORE-V1]` + `[CORE-V2 / OPTIMAL]`）

| 文件路径 | 关键类 / 函数 | 对应创新点 | 说明 |
|---|---|---|---|
| `epic_gate.py` | `evidence()`, `main()` | **创新点 1（门控）** | `[CORE-V1/V2]` 仅用 `train/val` 计算 $\text{gap}=\text{FT}_{\text{val}}-\text{LP}_{\text{val}}$，三档决定主干冻结深度 |
| `models/optimize/mbv3_cle_r6.py` | `MBV3R6` (`freeze_upto=12, freeze_bn=True`), `mbv3_r6_fz16` | **创新点 1（证据保持冻结）** | `[CORE-V1/V2]` 阶段 1 冻结 `features[0..12]` 卷积权重且强制 `.eval()` 锁定 ImageNet BN 统计量 |
| `models/optimize/mbv3_cle_r6.py` | `fov_weights()`, `ConvexEvidenceHead`, `MBV3Convex`, `mbv3_dce4m` | **创新点 2（多尺度 FOV 池化）& 创新点 1（解耦凸头）** | `[CORE-V1/V2]` $1/4$ 分辨率无参数圆形视野掩码；`/4,/8,/16,/32` 四抽头 1136 维掩码均值池化与线性部署头 |
| `epic_refit.py` | `refit_one()`, `main()` | **创新点 1（阶段 2 DCE 重拟合）** | `[CORE-V1]` 在冻结主干上用 `train` 拟合强 $L_2$ 逻辑回归、仅用 `val` 选正则 $C$，导出 PyTorch 单层 `Linear` 权重 |
| `models/optimize/epic_evidence.py` | `Evidence`（其中 `"mean"` 与 `"radial"` 分支） | **创新点 2（径向中心-周边对比证据）** | `[CORE-V2]` 在同一主干前向中同时提取 1136 维四尺度 FOV 均值与 1112 维三尺度中心-周边径向差分 $(1-r^2)_+$ |
| `audit/epic_bank.py` | `view(x, i)`, `main()` | **创新点 3（$D_4$ 群轨道构建）** | `[CORE-V2]` 生成精确无插值的 8 个正方形二面体对称视图（4 翻转 $\times$ 转置）并抽取多视图证据库 |
| `audit/epic_invariant_head.py` | `fit()`, `main()` | **创新点 3（轨道一致性凸证据头）** | `[CORE-V2]` 核心公式实现：求解含半正定同图轨道协方差惩罚 $\frac{\eta}{2}\operatorname{tr}(W^\top C_{\text{orbit}}W)$ 的严格凸分类头 |
| `audit/epic_combo.py` | `combine()`, `fit()` | **Stage 4（双头融合）** | `[CORE-V2]` 在 `val` 上拟合 4 翻转均值头与 8 视图径向头的有界凸组合系数 $\alpha \in [0.12, 0.88]$ |
| `audit/epic_calibration.py` | `change()`, `fit()` | **Stage 4（决策校准）** | `[CORE-V2]` 在 `val` 上拟合有界温度缩放 $\tau$ 与类别偏移（含软 Macro-F1 奖励） |
| `audit/epic_route.py` | `route_score()`, `evaluate()` | **创新点 4（选择性多视图路由）** | `[CORE-V2]` 基于 top-2 概率间隔不确定性在 `val` 第 90 百分位定阈值，平均 1.52 次前向/图复现多视图精度 |
| `audit/epic_multi_replay.py` | `replay()`, `main()` | **端到端原图验证入口** | `[CORE-V2]` 读取锁定的 `recipe.json` 与 `.npz` 头权重，直接从原始 CLE 测试图复跑最优版与高效版并校验 SHA-256 |
| `demo.py` / `selftest.py` | `main()` | **无数据快速自检** | 验证冻结语义、BN 状态、sklearn 凸头导出等价性、FOV 掩码覆盖率与无暗边退化为 GAP 性质 |

---

### C. 中间探索与负结果对照代码（`[REJECTED / ABLATION CONTROL]`）

以下模块记录了从“堆叠复杂可学习注意力/动态卷积模块”转向“证据保持 + 几何先验 + 严格凸一致性优化”的完整科学证伪过程。

#### 第一轮探索（R6 阶段，代码保留在 `models/optimize/mbv3_cle_r6.py` 前半部，结果归档于 `experiment_data/negative_screening_summary.csv`）

在发现“证据保持 + 解耦凸头”之前，曾尝试在端到端训练中引入近年顶会模块，**在同协议配对种子检验下全部失败（$\Delta\text{F1} < 0$）**：

| 模块 / 注册名 | 代码位置 | 核心设计思路 | 实测配对 $\Delta\text{F1}$ | 失败原因（论文 Discussion 极佳论据） |
|---|---|---|---:|---|
| `StarEvidenceHead` (`mbv3_r6_star2/1/3/2x`) | `mbv3_cle_r6.py` L88–109 | 借鉴 StarNet (CVPR'24) 星乘 `ReLU6(u)⊙v` 做 `/16` 与 `/32` 跨尺度低秩双线性融合 | -0.04% ~ -1.07% | 3 seeds 下曾呈 +0.31% 假阳性，扩至 5 seeds 后为 -0.04%；小样本端到端训练非线性交互头仍存在严重决策面过拟合波动 |
| `mbv3_r6_mlp256` / `mbv3_r6_lin` | `mbv3_cle_r6.py` L212–216 | 端到端训练窄 MLP 头（256 维）或端到端无强正则线性头 | -0.10% / -1.03% | 证明**仅缩减头宽度不够**，“冻结主干 + 强 $L_2$ 凸优化全局求解 + 验证集选正则”才是稳定决策面的关键 |
| `LSAgg` (`mbv3_r6_s2_lsbb` / `lsside`) | `mbv3_cle_r6.py` L111–138 | 借鉴 LSNet (CVPR'25) 大核感知 LKP + 小核动态聚合 SKA 接在 `/16` | -1.71% / -0.90% | 在 `/16` 插入可学习动态核破坏了预训练特征流形，加剧 2,077 张小样本过拟合 |
| `IDCAgg` (`mbv3_r6_s2_idcbb`) | `mbv3_cle_r6.py` L140–158 | 借鉴 InceptionNeXt (CVPR'24) 条带大核深度可分离卷积 `3×3 + 1×11 + 11×1` | -1.10% | 同上，额外空间卷积参数在小样本 CLE 上百害无一利 |
| `anchor_net` (`mbv3_r6_s2_anc1` / `anc03`) | `mbv3_cle_r6.py` L235–242, L270 | $L_2$ 特征锚定损失 $\lVert f_{12} - f_{12}^{\text{pre}}\rVert^2$ 软约束 `/16` 不偏离预训练 | -2.09% / -1.11% | 软惩罚仍允许梯度微扰中层核与 BN 统计量，远不如硬冻结 `/2–/16`（+1.46%）彻底干净 |
| `EdgeHead` (`mbv3_r6_s2_edge`) | `mbv3_cle_r6.py` L160–195 | 借鉴 MatchED (CVPR'26) 在 `/16` 辅助回归 FOV 内 Sobel 边缘密度 | -1.24% | 多任务辅助梯度干扰了预训练中层本身已高达 0.997 AUC 的良恶性判别子空间 |
| `mbv3_r6_fz16bn` | `mbv3_cle_r6.py` L250–254, L462 | TinyTL 式“只冻结 `/2–/16` 卷积核，放开 BN 统计量与仿射适应目标域” | **-1.49%** | **极具洞察力的关键消融**：放开 BN 破坏了冻结卷积层之间的激活分布契约，证明必须连同 BN 运行统计量一并锁定！ |

#### 第二轮探索（v2 阶段，代码位于 `models/optimize/` 其余文件与 `audit/` 辅助脚本，结果归档于 `experiment_data/followup/rankings/` 与 `trained/`）

在冻结的 EPIC-v1 主干（96.43%）之上，系统对比了多条改进路线，最终**轨道一致性凸头 + 径向对比证据**胜出，其余作为严格对照归档：

| 对照模块 | 代码文件 | 实验结果摘要（见 `followup/`） | 为何未入选最终方案 |
|---|---|---|---|
| 其他高阶 FOV 统计量（`soft`, `dispersion`, `roughness`, `fov_completion`, `cross_scale`） | `models/optimize/epic_evidence.py`, `audit/epic_convex.py` | 跨尺度外积协方差 `cross_correlation` 最高 97.47%（等同原头 D4 TTA）；`mean_roughness` 轨道头 97.80% < `mean` 98.27% / `mean_radial` 98.21% | 二阶方差/半方差对局部噪声更敏感，不如一阶 FOV 均值 + 径向中心-周边线性对比稳健 |
| `/16` 均值守恒空间适配器（`EPICAdapter`） | `models/optimize/epic_adapter.py`, `audit/epic_train_adapter.py` | 验证集曲线见 `followup/trained/adapter/{conserve,free,late}/` | 微调新增的瓶颈残差卷积在小样本上极易迅速过拟合验证集 NLL，不及纯冻结特征上的轨道凸优化 |
| 可学习纹理/径向池化门控（`FOVGate`） | `models/optimize/epic_fov_gate.py`, `audit/epic_train_pool.py` | 见 `followup/trained/pool/{radial,texture,uniform}/` | 固定无参数抛物线径向差分已能由凸头线性组合出最优中心权重，无需非线性指数池化参数 |
| 8 视图轨道教师向单视图主干蒸馏 | `audit/epic_distill.py` | 见 `followup/trained/distill/{ce,distill,margin}/` | 解冻主干做蒸馏再次引发特征漂移风险，而**直接用轨道一致性凸头做单视图推理**无需触碰主干即可提升至 97.36%/97.59%，配合 1.52 次选择性路由更达 98.27% |
| 闭式轨道收缩 Fisher 判别头 | `audit/epic_fisher.py` | `rankings/fisher/rank.csv` 最优 97.37% | 高斯同协方差假设不如多项逻辑回归交叉熵对边界样本敏感（逻辑凸头达 98.27%） |
| 分层临床条件轴头（正常 vs 病变 $\to$ 良 vs 恶） | `audit/epic_axis_head.py` | `rankings/axes/rank.csv` 最优 98.20% | 与直接三分类平坦 softmax 轨道一致性凸头（98.27%）表现接近但多出条件耦合超参，遵循奥卡姆剃刀采用更简洁的三分类凸头 |
| 24 视图连续几何缩放/平移/曝光扰动库 | `audit/epic_perturb.py`, `audit/epic_geometry_head.py` | `rankings/geometry_head/rank.csv` 最优 98.21% | 连续缩放/平移引入插值与边界裁剪伪影，纯粹的 8 元精确代数对称群 $D_4$ 已足以捕获朝向不变性（98.27%）且特征提取快 3 倍 |
| 逐样本熵/JS 散度自适应混合门控 | `audit/epic_mixture_gate.py` | `rankings/mixture_gate/rank.csv` | 在 427 张小验证集上拟合多维自适应门控不如单标量有界融合系数 $\alpha$ 稳健 |

---

## 2. AI 撰写论文各章节时的推荐阅读顺序

1. **写 Abstract & Introduction**：
   - 读 `README.md` → `docs/01_Method_Innovation_Analysis_Claude.md`（§0, §1, §4, §7）。
2. **写 Section 3 (Proposed Methodology)**：
   - 读 `docs/02_Mathematical_Formulation_for_Paper.md`（全部公式与符号已配齐）；
   - 对照核查核心代码：`epic_gate.py`、`models/optimize/mbv3_cle_r6.py`（仅 L247–259, L380–458）、`models/optimize/epic_evidence.py`（仅 L87–102, L121–131）、`audit/epic_bank.py`（`view`）、`audit/epic_invariant_head.py`（`fit`）、`audit/epic_route.py`、`audit/epic_multi_replay.py`。
3. **写 Section 4 (Experiments & Ablation Studies)**：
   - 读 `docs/04_Experimental_Data_Dictionary.md`（每个 CSV 文件与论文 Table 1–6 的对应表）；
   - 直接读取 `experiment_data/*.csv` 与 `experiment_data/followup/*.csv` 生成精确 LaTeX 表格。
4. **写 Section 5 (Discussion & Insights)**：
   - 读本文档 §1.C 的负结果归档 + `experiment_data/negative_screening_summary.csv` + `experiment_data/ft_strategy_comparison.csv`，深入讨论：**为什么在小样本共聚焦内镜图像上，“冻结中层证据（含 BN）+ 物理视野先验 + 二面体群凸协方差正则”能够全面击败各种端到端复杂注意力/动态卷积改造以及传统微调正则方法（LP-FT / L2-SP / Surgical FT）**。这一讨论将大幅提升 SCI 论文的学术深度与审稿人好感度！
