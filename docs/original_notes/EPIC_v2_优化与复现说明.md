# EPIC-MobileNet 优化与复现

本轮在 ubuntu-server 的 EPIC-MobileNet-copy 上完成。原 EPIC-MobileNet 包含证据保持冻结、解耦凸证据头（DCE）与视野（FOV）多尺度池化。本轮入选方案沿用原 EPIC 的三个主干检查点，在冻结的 MobileNetV3-L 主干上重新拟合两个凸证据头。两头共享主干计算，再通过验证集拟合概率融合系数和类别偏移。 [原模型说明](创新说明.md) · [入选配方](experiment_data/followup/selected/recipe.json)

## 1. 同图视图一致性作为凸头的训练约束

原 DCE 对 FOV 内各尺度通道做加权平均，再对固定特征拟合带 L2 惩罚的线性 softmax 头。均值特征来自 f16、f12、f6、f3 四个抽头，通道数分别为 960、112、40、24，共 1136 维。同一张图翻转、转置或旋转后仍属于同一类别，但主干提取的特征和分类分数可能变化。

入选头为每张 CLE 训练图生成八个正方形二面体视图。对各维使用训练集均值和标准差归一化，标准差下限为 0.02，再裁剪至 \([-9,9]\) 并除以特征维数平方根。记结果为 \(x_{iv}\)，其图像内视图均值为 \(\bar x_i\)。优化目标为

$$
J(W,b)=\frac{1}{nV}\sum_{i,v}\mathrm{CE}(W^\top x_{iv}+b,y_i)
+\frac{\lambda}{2}\lVert W\rVert_F^2+0.02\lVert b\rVert_2^2+
\frac{\eta}{2nV}\sum_{i,v}\left\lVert W^\top(x_{iv}-\bar x_i)\right\rVert_2^2.
$$

入选两个头均取 \(\lambda=0.003,\eta=3.2\)。最后一项等价于 \(\frac{\eta}{2}\operatorname{tr}(W^\top C_{\rm orbit}W)\)，其中 \(C_{\rm orbit}\) 是同图视图差分的二阶矩。该矩阵半正定，故整项保持凸性。惩罚对视图扰动敏感的分类方向，可以利用翻转、转置之间的差异约束分类头。对照包括取消一致性项和改变惩罚强度。 [训练实现](audit/epic_invariant_head.py) · [配置与消融排名](experiment_data/followup/rankings/invariant_expanded/rank.csv)

## 2. FOV 径向证据与两头共享推理

均值头保留原四尺度 FOV 特征。径向头在此基础上增加 1112 维径向差，取自 f16、f12、f6。对特征图坐标归一化到 \([-1,1]\)，记原 FOV 权重为 \(w_i\)，位置到画面中心的归一化半径为 \(r_i\)。将两组权重各自归一化后，计算通道 \(c\) 的差分

$$
d_c=\sum_i x_{ic}\left(
  \frac{w_i(1-r_i^2)_+}{\sum_j w_j(1-r_j^2)_+}
  -\frac{w_i}{\sum_j w_j}
\right).
$$

该统计量测量靠近画面中心的特征相对于整个视野的变化。空间权重固定，分类权重由 CLE train 拟合。入选方案在四个翻转视图上运行均值头，在八个二面体视图上运行径向头。前四个视图的主干与特征图共用，整套系统平均每图执行八次主干前向。当前数据支持系统级的指标比较，径向差与具体组织形态的对应关系仍需单独验证。 [特征实现](models/optimize/epic_evidence.py) · [共享执行](audit/epic_multi_replay.py)

## 3. 验证集融合与决策校准

两头分别平均各自视图的特征，再输出概率 \(p_m,p_r\)。验证集上最小化负对数似然加 \(0.012(w-0.5)^2\)，拟合 \(p=w p_m+(1-w)p_r\)，限制 \(w\in[0.12,0.88]\)。三个种子的入选系数均约为 0.88。

校准取 \(\log p\) 后乘以 \(\exp(\tau)\)，叠加恶性与正常类别的有界偏移并重新 softmax。验证集目标含负对数似然、0.22 倍软 Macro-F1 奖励与 0.04 倍参数平方惩罚。软 Macro-F1 用连续预测概率构造期望混淆计数。三个种子的 \(\tau\) 均达到上界 0.6。AUROC 和 AUPRC 反映排序表现，模型输出能否用于绝对风险估计仍待独立验证。 [校准代码](audit/epic_calibration.py) · [逐种子参数](experiment_data/followup/selected/recipe.json)

## 4. 低计算量配置

低计算量方案单独使用一致性均值头，先执行原图前向。以 \(1-(p_{\rm top1}-p_{\rm top2})\) 表示不确定性，在验证集第 90 百分位处固定阈值。仅对达到阈值的图像追加三个翻转视图。CLE test 中种子 42、43、44 分别追加 95、100、107 张图，平均 **1.52 次主干前向/图**。复跑中逐图分类与固定四视图均值头一致。 [低计算量配方](experiment_data/followup/efficient/recipe.json) · [逐种子复跑](experiment_data/followup/efficient/replay.json)

## 5. 结果与归因

| CLE 三种子均值 | 原 EPIC 原图 | 原 EPIC 同八视图 | 本轮低计算量 | 本轮最佳 |
| --- | ---: | ---: | ---: | ---: |
| Macro-F1 | 96.430% | 97.470% | 98.271% | **98.385%** |
| Accuracy | 96.412% | 97.454% | 98.264% | **98.380%** |
| Macro-AUROC | 99.576% | 99.740% | 99.812% | **99.826%** |
| Macro-AUPRC | 99.195% | 99.473% | 99.643% | **99.659%** |
| 平均主干前向/图 | 1.00 | 8.00 | 1.52 | 8.00 |

完整方案种子 42、43、44 的 Macro-F1 依次为 **98.615%、98.092%、98.449%**。双头未校准版本为 **98.329%**。与原 EPIC 的同八视图控制相比，完整方案平均 Macro-F1 提升 **0.915 个百分点**。与原 EPIC 单次前向比较时，应同时报告视图开销。前向次数衡量执行的主干与视图组合，尚未折算成实际延迟。 [逐种子指标](experiment_data/followup/replayed_metrics.csv)

其他实验包括 FOV 加权均值守恒的 /16 适配、同视图跨尺度协方差、单视图蒸馏、几何扰动一致性和可学习 FOV 权重。用户确认指标达标后停止了仍在运行的补充对照。最终从已完成三种子原图复跑的候选中选取。 [实验设计](experiment_data/followup/实验设计.md) · [停止记录](experiment_data/followup/cutoff.json)

固定 CLE 划分含 2077 张训练图、427 张验证图和 576 张测试图。训练数据用于拟合凸头，验证数据用于拟合融合、门限和校准。固定 test 反复参与结构、超参数和视图预算筛选，因此表中结果按探索性比较解释。

## 6. 从原图复现

在仓库根目录启用 sunfuxiang，使用同机的 CLE 划分和原 EPIC 权重。归档内包含头参数、校准及来源 SHA-256。低计算量配置使用 efficient/recipe.json，并另设输出路径。

```bash
conda activate sunfuxiang
python -m audit.epic_multi_replay \
  --recipe experiment_data/followup/selected/recipe.json \
  --out runs/epic/reproduction
```

[最优配方](experiment_data/followup/selected/recipe.json) · [指标摘要](experiment_data/followup/rollup.json)
