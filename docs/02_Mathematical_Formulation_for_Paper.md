# EPIC-MobileNet 统一数学建模与符号体系（SCI 论文 Method 章节蓝本）

本文档将代码库中的所有核心实现转化为**符号统一、无冲突、可直接写入 SCI 论文 Section 3 (Methodology)** 的数学公式，并给出**每一个公式与代码文件/行号的精确一一对应关系**。AI 辅助写作 Method 章节时应严格以本文档的公式和代码映射为准。

---

## 1. 全局符号对照表（Unified Notation Table）

| 符号 | 维度 / 定义域 | 物理与数学含义 | 对应代码变量 |
|---|---|---|---|
| $I \in \mathbb{R}^{3 \times H \times W}$ | $3 \times 224 \times 224$ | ImageNet 标准化后的输入 CLE 图像 | `x` (`mbv3_cle_r6.py`) |
| $\boldsymbol{\mu}_{\text{IN}}, \boldsymbol{\sigma}_{\text{IN}}$ | $\mathbb{R}^3$ | ImageNet 均值 $(0.485, 0.456, 0.406)$ 与标准差 $(0.229, 0.224, 0.225)$ | `_IMNET_MEAN`, `_IMNET_STD` |
| $\mathcal{S} = \{s_1, s_2, s_3, s_4\}$ | $\{/4, /8, /16, /32\}$ | 多尺度特征抽头集合，对应 `features` 索引 $\{3, 6, 12, 16\}$ | `CVX_TAP_IDX` (`f3, f6, f12, f16`) |
| $C_s$ | $\{24, 40, 112, 960\}$ | 各抽头通道数，四尺度总维度 $D_{\text{mean}} = \sum_{s \in \mathcal{S}} C_s = 1136$ | `CVX_TAP_CH` |
| $\mathcal{S}_{\text{rad}}$ | $\{/8, /16, /32\}$ | 径向中心-周边对比抽头集合，总维度 $D_{\text{rad}} = 40+112+960 = 1112$ | `EVIDENCE_TAPS` (`epic_evidence.py`) |
| $F^{(s)}(I) \in \mathbb{R}^{C_s \times H_s \times W_s}$ | $H_s \in \{56, 28, 14, 7\}$ | 阶段 1 主干在第 $s$ 个尺度输出的特征图 | `x` inside `features` loop |
| $M \in \{0, 1\}^{\frac{H}{4} \times \frac{W}{4}}$ | $56 \times 56$ | $1/4$ 分辨率圆形视野（FOV）组织二值掩码 | `fov_weights(x)` |
| $\tilde{w}^{(s)}_{u,v} \in [0, 1]$ | $\sum_{u,v} \tilde{w}^{(s)}_{u,v} = 1$ | 尺度 $s$ 下的归一化 FOV 空间池化权重 | `old` / `normalized(w)` |
| $\boldsymbol{\mu}(I) \in \mathbb{R}^{1136}$ | $\mathbb{R}^{D_{\text{mean}}}$ | 四尺度拼接的 FOV 掩码一阶均值证据向量 | `output["mean"]` |
| $\mathbf{d}(I) \in \mathbb{R}^{1112}$ | $\mathbb{R}^{D_{\text{rad}}}$ | 三尺度拼接的 FOV 径向中心-周边差分证据向量 | `output["radial"]` |
| $G = D_4$ | $|G| = 8$ | 正方形二面体对称群（4 个翻转 $\times$ 是否转置），子群 $G_{\text{flip}} \subset D_4$（$|G_{\text{flip}}|=4$） | `view(x, i)` (`audit/epic_bank.py`) |
| $\mathbf{z}_{i,g} \in \mathbb{R}^D$ | $D \in \{1136, 2248\}$ | 第 $i$ 张图像在第 $g \in G$ 个视图下的原始证据向量 | `data[split][key]` |
| $\mathbf{x}_{i,g} \in \mathbb{R}^D$ | $\mathbb{R}^D$ | 经训练集统计量标准化、截断与维度缩放后的设计特征 | `transform(...)` (`audit/epic_convex.py`) |
| $C_{\text{orbit}} \in \mathbb{R}^{D \times D}$ | $C_{\text{orbit}} \succeq 0$ | 同图像跨对称视图特征波动的轨道内协方差矩阵 | `cov` (`audit/epic_invariant_head.py`) |
| $W \in \mathbb{R}^{D \times K}, \mathbf{b} \in \mathbb{R}^K$ | $K = 3$ | 凸证据头线性投影权重矩阵与类别偏置（$K=3$ 类） | `weights`, `bias` |
| $\lambda, \eta > 0$ | $\lambda=0.003, \eta=3.2$ | 各向同性 $L_2$ 正则系数与轨道一致性协方差惩罚强度 | `regularization`, `consistency` |

---

## 2. 模块一：可迁移性门控与证据保持主干学习（Stage 1）

### 2.1 可迁移性门控（Transferability Gate，仅依赖 `train` 与 `val`）
代码对应：`epic_gate.py` 第 56–111 行。

给定目标域训练集 $\mathcal{D}_{\text{tr}}$ 与验证集 $\mathcal{D}_{\text{val}}$：
1. **冻结线性探针基准 $\text{F1}_{\text{val}}^{\text{LP}}$**：保持 ImageNet 预训练 `MobileNetV3-Large` 全部参数冻结，提取四尺度全局池化特征并标准化，在 $\mathcal{D}_{\text{tr}}$ 上求解 $L_2$ 正则多项逻辑回归（正则倒数 $C \in \{3\times 10^{-4}, \dots, 1.0\}$ 在 $\mathcal{D}_{\text{val}}$ 上取最优），记最高验证集 Macro-F1（百分制）为 $\text{F1}_{\text{val}}^{\text{LP}}$。
2. **全量微调基准 $\text{F1}_{\text{val}}^{\text{FT}}$**：按标准训练协议对基线模型全量微调，取验证集 Macro-F1 为 $\text{F1}_{\text{val}}^{\text{FT}}$。
3. **三档自适应冻结准则**：定义可迁移性差距 $\Delta_{\text{trans}} = \text{F1}_{\text{val}}^{\text{FT}} - \text{F1}_{\text{val}}^{\text{LP}}$，阶段 1 冻结策略由分段准则决定：

$$
\text{Freezing Tier}(\Delta_{\text{trans}}) =
\begin{cases}
\text{Preserve-All (跳过微调，纯 ImageNet 主干)}, & \Delta_{\text{trans}} \le 0, \\
\text{Evidence-Preserving Freeze (冻结 } /2 \sim /16 \text{ 含 BN)}, & 0 < \Delta_{\text{trans}} \le \gamma_0, \\
\text{Full Fine-Tuning (全量微调主干)}, & \Delta_{\text{trans}} > \gamma_0,
\end{cases}
\tag{1}
$$

其中经验阈值 $\gamma_0 = 1.5$（百分制 Macro-F1）。在 CLE 胃黏膜数据集上，$\text{F1}_{\text{val}}^{\text{LP}} = 95.56\%$，$\text{F1}_{\text{val}}^{\text{FT}} = 96.17\%$，$\Delta_{\text{trans}} = +0.61\% \in (0, 1.5]$，自动触发**证据保持冻结档**。

### 2.2 证据保持微调（Evidence-Preserving Fine-Tuning）
代码对应：`models/optimize/mbv3_cle_r6.py` 中 `MBV3R6.__init__`（第 247–254 行）与 `MBV3R6.train`（第 255–259 行），工厂函数 `mbv3_r6_fz16`（第 456 行）。

将 MobileNetV3-Large 的特征主干分解为前中段通用几何特征提取器 $\Phi_{0:12}$（对应 `features[0..12]`，下采样率 `/2` 至 `/16`）与高层语义适配段 $\Phi_{13:16}$（对应 `features[13..16]`，下采样率 `/32`）。在阶段 1 训练期间：

$$
\theta_{0:12} \equiv \theta_{0:12}^{\text{IN}} \quad (\nabla_{\theta_{0:12}} \mathcal{L} = \mathbf{0}), \qquad
\forall l \in [0, 12],\ \text{BN}_l(\mathbf{h}) = \gamma_l^{\text{IN}} \frac{\mathbf{h} - \boldsymbol{\mu}_l^{\text{IN}}}{\sqrt{(\boldsymbol{\sigma}_l^{\text{IN}})^2 + \epsilon}} + \beta_l^{\text{IN}},
\tag{2}
$$

即不仅冻结 $\Phi_{0:12}$ 的卷积核与仿射参数，而且**在训练态下强制其所有 BatchNorm 层锁定为推理态（使用 ImageNet 预训练运行均值/方差 $\boldsymbol{\mu}_l^{\text{IN}}, \boldsymbol{\sigma}_l^{\text{IN}}$，不随小样本 mini-batch 更新）**，仅优化 $\theta_{13:16}$ 与阶段 1 临时分类头 $\theta_{\text{cls}}$。训练完成后丢弃临时头 $\theta_{\text{cls}}$，固定全部主干参数 $\theta^* = (\theta_{0:12}^{\text{IN}}, \theta_{13:16}^*)$ 进入后续凸证据建模。

---

## 3. 模块二：FOV 感知多尺度与径向对比证据提取（Stage 2）

### 3.1 四分之一分辨率圆形视野掩码（Quarter-Resolution FOV Tissue Mask）
代码对应：`models/optimize/mbv3_cle_r6.py` 中 `fov_weights(x)`（第 398–408 行）。

首先将标准化输入 $I \in \mathbb{R}^{3 \times H \times W}$ 还原为 $[0,1]$ 近似亮度灰度图，并通过 $4\times 4$ 步长平均池化降采样至 $1/4$ 分辨率（与最细抽头 `/4` 的 $56\times 56$ 网格对齐），再经 $3\times 3$ 无填充边界计数的局部均值平滑以填平腺腔局部微暗孔洞：

$$
G_0(I) = \frac{1}{3}\sum_{c=1}^{3} \left( \sigma_{\text{IN},c} I_c + \mu_{\text{IN},c} \right), \qquad
\bar{G}(I) = \mathrm{AvgPool}_{3\times 3, \text{stride}=1}\!\left(\mathrm{AvgPool}_{4\times 4, \text{stride}=4}(G_0(I))\right).
\tag{3}
$$

对平滑亮度场施加阈值 $\tau_{\text{fov}} = 0.03$ 得到组织区域指示掩码：

$$
M(I)_{u,v} = \mathbb{I}\!\left[\bar{G}(I)_{u,v} > \tau_{\text{fov}}\right] \in \{0, 1\}^{\frac{H}{4}\times \frac{W}{4}}.
\tag{4}
$$

> **性质**：当输入为无暗边框的自然图像（$\bar{G} > 0.03$ 处处成立）时，$M(I) \equiv \mathbf{1}$，下述掩码池化精确退化为标准全局平均池化（`selftest.py` 第 83–90 行验证 $\max|\Delta| < 10^{-4}$）。

### 3.2 多尺度 FOV 一阶均值证据（Multi-Scale FOV Mean Evidence）
代码对应：`models/optimize/mbv3_cle_r6.py` 第 421–433 行及 `models/optimize/epic_evidence.py` 第 99–102 行。

对每个抽头尺度 $s \in \mathcal{S} = \{/4, /8, /16, /32\}$（空间尺寸 $H_s \times W_s$），将 $M(I)$ 自适应平均池化对齐到该尺度空间网格：

$$
w^{(s)} = \mathrm{AdaptiveAvgPool}_{(H_s, W_s)}(M(I)), \qquad
\tilde{w}^{(s)}_{u,v} = \frac{w^{(s)}_{u,v}}{\max\!\left(\sum_{u',v'} w^{(s)}_{u',v'},\ \varepsilon\right)}.
\tag{5}
$$

各尺度通道 $c$ 的一阶视野均值证据及四尺度拼接向量 $\boldsymbol{\mu}(I) \in \mathbb{R}^{1136}$ 定义为：

$$
\mu^{(s)}_c(I) = \sum_{u=1}^{H_s}\sum_{v=1}^{W_s} \tilde{w}^{(s)}_{u,v}\, F^{(s)}_{c,u,v}(I), \qquad
\boldsymbol{\mu}(I) = \Big[\boldsymbol{\mu}^{(/32)}(I)^\top,\ \boldsymbol{\mu}^{(/16)}(I)^\top,\ \boldsymbol{\mu}^{(/8)}(I)^\top,\ \boldsymbol{\mu}^{(/4)}(I)^\top\Big]^\top.
\tag{6}
$$

*(注：代码中拼接顺序由 `taps=("f16", "f12", "f6", "f3")` 指定，即 $960 + 112 + 40 + 24 = 1136$ 维。)*

### 3.3 FOV 径向中心-周边对比证据（Radial Center–Periphery Contrast Evidence）
代码对应：`models/optimize/epic_evidence.py` 第 121–127 行。

对于尺度 $s \in \mathcal{S}_{\text{rad}} = \{/8, /16, /32\}$，在 $H_s \times W_s$ 特征网格上建立对称归一化笛卡尔坐标 $\xi_u = -1 + \frac{2(u-1)}{H_s - 1}$、$\zeta_v = -1 + \frac{2(v-1)}{W_s - 1}$，定义平方径向距离 $r_{u,v}^2 = \xi_u^2 + \zeta_v^2$。构造视野内抛物线中心聚焦核权重：

$$
\tilde{w}^{(s,\text{in})}_{u,v} = \frac{w^{(s)}_{u,v} \max(0,\ 1 - r_{u,v}^2)}{\max\!\left(\sum_{u',v'} w^{(s)}_{u',v'} \max(0,\ 1 - r_{u',v'}^2),\ \varepsilon\right)}.
\tag{7}
$$

通道 $c$ 的径向中心-周边差分统计量测量视野光学中心相对于全视野组织均值的响应变化：

$$
d^{(s)}_c(I) = \sum_{u=1}^{H_s}\sum_{v=1}^{W_s} \left(\tilde{w}^{(s,\text{in})}_{u,v} - \tilde{w}^{(s)}_{u,v}\right) F^{(s)}_{c,u,v}(I), \qquad
\mathbf{d}(I) = \Big[\mathbf{d}^{(/32)}(I)^\top,\ \mathbf{d}^{(/16)}(I)^\top,\ \mathbf{d}^{(/8)}(I)^\top\Big]^\top \in \mathbb{R}^{1112}.
\tag{8}
$$

由此构成两类互补证据表征：
- **均值头表征**（`method="hard"`）：$\mathbf{z}^{(m)}(I) = \boldsymbol{\mu}(I) \in \mathbb{R}^{1136}$；
- **径向增强头表征**（`method="mean_radial"`）：$\mathbf{z}^{(r)}(I) = [\boldsymbol{\mu}(I)^\top,\ \mathbf{d}(I)^\top]^\top \in \mathbb{R}^{2248}$。

---

## 4. 模块三：二面体轨道一致性凸证据头（Stage 3）

### 4.1 二面体对称群 $D_4$ 轨道与特征标准化
代码对应：`audit/epic_bank.py` 中 `view(x, i)`（第 13–20 行）、`audit/epic_convex.py` 中 `transform`（第 50–51 行）、`audit/epic_invariant_head.py`（第 78–81 行）。

令 $G = D_4 = \{g_0, g_1, \dots, g_7\}$ 表示作用在方形图像网格上的 8 元正方形二面体群（$g_0, \dots, g_3$ 为恒等、水平翻转、垂直翻转、双轴翻转构成的 Klein 四元子群 $G_{\text{flip}}$；$g_4, \dots, g_7$ 为转置后再接上述四种翻转）。该群变换均为精确整数像素重排，不引入任何双线性插值模糊。

对训练集 $n$ 张图像的全部 $|G|=8$ 个对称视图提取证据 $\mathbf{z}_{i,g} \in \mathbb{R}^D$，计算训练集全局通道均值 $\mathbf{c} \in \mathbb{R}^D$ 与带下限截断的标准差 $\mathbf{s} \in \mathbb{R}^D$（下限 $s_{\min}=0.02$ 防止低方差维噪声放大），再经有界限幅 $[-9, 9]$ 与维度归一化 $1/\sqrt{D}$ 得到设计向量 $\mathbf{x}_{i,g}$：

$$
c_j = \frac{1}{n|G|}\sum_{i=1}^{n}\sum_{g \in G} z_{i,g,j}, \qquad
s_j = \max\!\left(0.02,\ \sqrt{\frac{1}{n|G|}\sum_{i=1}^{n}\sum_{g \in G} (z_{i,g,j} - c_j)^2}\right),
\tag{9}
$$

$$
\mathbf{x}_{i,g} = \frac{1}{\sqrt{D}}\, \mathrm{clip}\!\left(\frac{\mathbf{z}_{i,g} - \mathbf{c}}{\mathbf{s}},\ -9,\ 9\right) \in \mathbb{R}^D.
\tag{10}
$$

### 4.2 轨道内协方差与严格凸优化目标
代码对应：`audit/epic_invariant_head.py` 中 `fit()`（第 16–49 行）。

记第 $i$ 张训练图在 $D_4$ 轨道上的平均特征为 $\bar{\mathbf{x}}_i = \frac{1}{|G|}\sum_{g \in G} \mathbf{x}_{i,g}$。定义**同图轨道内特征波动协方差矩阵** $C_{\text{orbit}} \in \mathbb{R}^{D \times D}$：

$$
C_{\text{orbit}} = \frac{1}{n|G|} \sum_{i=1}^{n}\sum_{g \in G} (\mathbf{x}_{i,g} - \bar{\mathbf{x}}_i)(\mathbf{x}_{i,g} - \bar{\mathbf{x}}_i)^\top \succeq 0.
\tag{11}
$$

学习线性分类头参数 $(W, \mathbf{b}) \in \mathbb{R}^{D \times K} \times \mathbb{R}^K$ 的目标函数定义为：

$$
\min_{W, \mathbf{b}}\ \mathcal{J}(W, \mathbf{b})
= -\frac{1}{n|G|}\sum_{i=1}^{n}\sum_{g \in G} \log \frac{\exp(\mathbf{w}_{y_i}^\top \mathbf{x}_{i,g} + b_{y_i})}{\sum_{k=1}^{K}\exp(\mathbf{w}_k^\top \mathbf{x}_{i,g} + b_k)}
+ \frac{\lambda}{2}\lVert W \rVert_F^2 + \frac{\lambda_b}{2}\lVert \mathbf{b} \rVert_2^2
+ \frac{\eta}{2n|G|}\sum_{i=1}^{n}\sum_{g \in G} \left\lVert W^\top (\mathbf{x}_{i,g} - \bar{\mathbf{x}}_i) \right\rVert_2^2,
\tag{12}
$$

其中偏置正则 $\lambda_b = 0.04$（即 $\frac{\lambda_b}{2}=0.02$），入选超参数为 $\lambda = 0.003$、$\eta = 3.2$。注意到最后一项恒等于二次迹惩罚：

$$
\frac{\eta}{2n|G|}\sum_{i,g} \left\lVert W^\top (\mathbf{x}_{i,g} - \bar{\mathbf{x}}_i) \right\rVert_2^2 = \frac{\eta}{2}\operatorname{tr}\!\left(W^\top C_{\text{orbit}} W\right),
\tag{13}
$$

其关于 $W$ 的海森贡献为分块对角半正定矩阵 $\eta (I_K \otimes C_{\text{orbit}}) \succeq 0$。结合交叉熵的凸性与 $\lambda I \succ 0$，$\mathcal{J}(W, \mathbf{b})$ **关于 $(W, \mathbf{b})$ 严格凸**，使用解析梯度通过 L-BFGS-B 即可求得唯一全局最小值，对分类头参数随机初始化完全免疫。

*(注：若取 $|G|=1,\ \eta=0$ 且不做限幅缩放，式 (12) 即退化为 EPIC-v1 `epic_refit.py` 中的标准解耦凸证据头 DCE。)*

---

## 5. 模块四：推理、选择性路由与验证集校准（Stage 4）

### 5.1 视图轨道特征聚合预测
代码对应：`audit/epic_convex.py` 中 `design()`（第 25–27 行）与 `audit/epic_combo.py` 中 `predict_head()`（第 24–30 行）。

给定测试图像 $I$ 及其选定推理视图子集 $V \subseteq G$，首先在特征空间对各视图原始证据取平均（由于式 (10) 中除边界截断外为仿射变换，近似等价于视图 logits 平均，且对极端离群激活更稳健），再变换并输出类别概率：

$$
\bar{\mathbf{z}}_V(I) = \frac{1}{|V|}\sum_{g \in V} \mathbf{z}(g \cdot I), \qquad
\mathbf{x}_V(I) = \frac{1}{\sqrt{D}}\,\mathrm{clip}\!\left(\frac{\bar{\mathbf{z}}_V(I) - \mathbf{c}}{\mathbf{s}},\ -9,\ 9\right), \qquad
\mathbf{p}_V(I) = \mathrm{softmax}\!\left(W^\top \mathbf{x}_V(I) + \mathbf{b}\right).
\tag{14}
$$

### 5.2 高精度配置（EPIC-Optimal）：共享主干双头概率融合与验证集校准
代码对应：`audit/epic_combo.py`（第 44–60 行）、`audit/epic_calibration.py`（第 21–47 行）、`audit/epic_multi_replay.py`（第 52–90, 119–122 行）。

1. **共享主干前向**：对测试图 $I$ 执行 $g \in D_4$ 共 8 次主干前向，同时缓存 $\boldsymbol{\mu}(g \cdot I)$ 与 $\mathbf{d}(g \cdot I)$：
   - 均值头 $h_m$ 在 4 个翻转视图 $V_m = G_{\text{flip}}$ 上输出 $\mathbf{p}^{(m)}(I)$；
   - 径向头 $h_r$ 在全部 8 个视图 $V_r = D_4$ 上输出 $\mathbf{p}^{(r)}(I)$（前 4 个视图特征与 $h_m$ 完全共享，总主干前向仍为 8 次）。
2. **验证集有界凸线性融合**：在验证集 $\mathcal{D}_{\text{val}}$ 上最小化带向 $0.5$ 收缩惩罚的负对数似然以确定融合权重 $\alpha \in [0.12, 0.88]$：
   $$
   \alpha^* = \arg\min_{\alpha \in [0.12, 0.88]} \left\{ -\frac{1}{|\mathcal{D}_{\text{val}}|}\sum_{(I,y)\in\mathcal{D}_{\text{val}}} \log \Big(\alpha p^{(m)}_y(I) + (1-\alpha) p^{(r)}_y(I)\Big) + \rho_\alpha (\alpha - 0.5)^2 \right\},
   \tag{15}
   $$
   其中 $\rho_\alpha = 0.012$，融合概率为 $\tilde{\mathbf{p}}(I) = \alpha^* \mathbf{p}^{(m)}(I) + (1-\alpha^*)\mathbf{p}^{(r)}(I)$。
3. **验证集软 Macro-F1 决策校准**：引入温度参数 $\tau \in [-0.50, 0.60]$ 与非基准类有界阈值偏移 $\boldsymbol{\delta} = (0, \delta_1, \delta_2)^\top$（$\delta_1, \delta_2 \in [-0.45, 0.45]$），校准后概率为：
   $$
   \hat{\mathbf{p}}(I) = \mathrm{softmax}\!\left(e^\tau \log \tilde{\mathbf{p}}(I) + \boldsymbol{\delta}\right),
   \tag{16}
   $$
   其中 $(\tau^*, \delta_1^*, \delta_2^*)$ 仅在验证集上通过最小化“NLL $-$ $0.22 \times \text{SoftMacroF1}$ $+$ $0.04(\tau^2+\delta_1^2+\delta_2^2)$”求得。

### 5.3 低计算量配置（EPIC-Efficient）：不确定性路由选择性多视图推理
代码对应：`audit/epic_route.py`、`audit/epic_multi_replay.py`（第 78–89 行）与 `experiment_data/followup/efficient/recipe.json`。

仅使用单头 $h_m$（无需径向分支与后处理校准）：
1. **快速单视图初判**：仅计算恒等视图 $V_0 = \{g_0\}$（1 次主干前向），得 $\mathbf{p}_{\{g_0\}}(I)$。将预测概率降序排列为 $p_{(1)} \ge p_{(2)} \ge p_{(3)}$，定义间隔不确定性评分为：
   $$
   u(I) = 1 - \big(p_{(1)}(I) - p_{(2)}(I)\big) \in [0, 1].
   \tag{17}
   $$
2. **验证集分位数门限选择性路由**：令 $\tau_{\text{route}} = \mathrm{Quantile}_{0.90}\!\left(\{u(I) : I \in \mathcal{D}_{\text{val}}\}\right)$ 为验证集第 90 百分位阈值。最终预测为：
   $$
   \hat{\mathbf{p}}_{\text{eff}}(I) =
   \begin{cases}
   \mathbf{p}_{\{g_0\}}(I), & \text{if } u(I) < \tau_{\text{route}} \quad (\text{共 } 1 \text{ 次前向}), \\
   \mathbf{p}_{G_{\text{flip}}}(I), & \text{if } u(I) \ge \tau_{\text{route}} \quad (\text{追加 3 个翻转视图，共 } 4 \text{ 次前向}).
   \end{cases}
   \tag{18}
   $$
   在 CLE 测试集上约 82.6% 的高置信样本一次通过，仅约 17.4% 的边界样本追加翻转视图，平均计算预算为 $1 + 3 \times 0.174 \approx \mathbf{1.52}$ 次前向/图。

---

## 6. 参数量与计算复杂度精确拆解表

| 模块 / 配置 | 主干参数 | 分类头参数 | 部署总参数 | 单次前向 MACs | 平均前向次数/图 | 等效总 MACs/图 |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (`mobilenet_v3_large`)** | 2.972M | 1.234M (`960→1280→3`) | **4.206M** | 0.233G | 1.00 | 0.233G |
| **EPIC-v1 (`mbv3_fz16_dce4m`)** | 2.972M | 3.41K (`1136×3+3`) | **2.975M (-29.3%)** | 0.232G | 1.00 | 0.232G |
| **EPIC-v2 Efficient (选择性路由)** | 2.972M | 3.41K (`1136×3+3`) | **2.975M (-29.3%)** | 0.232G | **1.52** | **0.353G** |
| **EPIC-v2 Optimal (双头共享融合)** | 2.972M | 10.16K (`3.41K + 6.75K`) | **2.982M (-29.1%)** | 0.232G | 8.00 | 1.854G |

*(注：标准化向量 $(\mathbf{c}, \mathbf{s})$ 在部署时可直接代数折叠进线性层权重 $\tilde{W} = \mathrm{diag}(\mathbf{s}\sqrt{D})^{-1}W,\ \tilde{\mathbf{b}} = \mathbf{b} - \tilde{W}^\top \mathbf{c}$，推理期完全等价于零额外归一化层的单层 `nn.Linear`。)*
