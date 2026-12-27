# EPIC-MobileNet | CLE 消融与论文证据导航

[中文总报告](EPIC-MobileNet消融实验总结.md) · [主实验](report_zh.md) · [追加实验](supplement_report_zh.md) · [原版五种子结果](../experiment_data/cle_main_results.csv)

## 先辨认版本

|研究问题|对应实现与结果|
|---|---|
|原版怎样保持预训练特征、聚合视野内证据？|[冻结、FOV、四尺度池化](../models/optimize/mbv3_cle_r6.py) 与 [原分类头拟合](../epic_refit.py)。原版 EPIC 五种子为 96.508%，MobileNetV3-L 基线约 94.16%。|
|历史最优系统如何推理？|[入选配方](../experiment_data/followup/selected/recipe.json) 和 [共享推理](../audit/epic_multi_replay.py)。均值头 4 视图、径向增强头 8 视图，共用 8 次主干前向。配方顶层 macro_f1 对应校准后，mean_macro_f1 对应未校准融合。|
|为何引入几何一致性？|[固定特征上的凸优化](../audit/epic_invariant_head.py) 对同一图像八种变换下的分类分数变化施加二次惩罚。比较 C 与 D、两项原图对照，勿把多视图推理的贡献归给正则项。|
|径向差分、融合和校准各自贡献多少？|[特征构造](../models/optimize/epic_evidence.py)、[融合](../audit/epic_combo.py)、[校准](../audit/epic_calibration.py)。分别看 E−D、G−F、H−G、D_cal−D。G−F 同时增加视图预算。|

## 引用规则

- 主实验 8 配置 × 5 种子，追加 3 配置 × 5 种子。共 55 组评估复用五个主干。追加表还复列 C、D、H，不能重复计数。指标文件通常为比例，原版 cle_main_results.csv 已为百分数，paired_ci.csv 中带 pp 的列项为百分点。
- [历史回放](../experiment_data/followup/replayed_metrics.csv) 中完整 H 为 98.385%（42–44），[五种子 H](formal/verified.csv) 为 98.299%（42–46）。[历史逐图分类核对](formal/historical.csv) 显示分类一致，部分概率有差异。详见主报告的缓存差异记录。
- [追加对照](supplement/audit_summary.csv) 中单头 D_cal 为 98.367%，是在观察早期结果后追加的候选。H−D_cal 的 [区间](supplement/paired_ci.csv) 跨零，无法证明双头优越或两者等效。两者均需 8 次主干前向。不要把原版单次推理的 MACs、参数量或延迟直接转给完整双头。
- [方向分歧率](supplement/disagreement_summary.csv) 比较每个头内部的八方向预测，从 9.340% 降至 4.861%。一致性在原图推理下提高 Macro-F1 1.462 个百分点，但恶性召回率下降 1.023 个百分点。[混淆矩阵](supplement/confusion.csv) 中五个种子共享图像，不能累加成独立病例。
- 原项目的 AGENTS、CLAUDE 和 docs 描述历史开发。涉及新消融时优先核对本目录逐种子表和代码。历史 recipe 标注 selection_split=test，验证集拟合参数与测试集参与历史筛选是两件事。限于固定划分探索性比较，不主张独立外部验证或首次提出一致性学习。

## 核验与公开范围

在仓库根运行 `python SCI_Ablation_CLE/check_release.py` 可离线核对文件和关键结果。主实验入口 [core.py](core.py)，追加入口 [supplement.py](supplement.py)，审计脚本 [verify.py](verify.py) 与 [paired_audit.py](paired_audit.py)。原始实验代码以项目根为工作目录，依赖外部数据、既有权重、历史回放及私有缓存。core.py 从配方读取权重路径，迁移时还要核对本地路径。公开表格足够复算主要统计量，无法独立重建全部图像级 bootstrap。

发布主表、逐种子配置、拟合的数值分类头与追加汇总。未发布原始图像、逐图路径及预测、特征缓存、主干权重、测试临时目录或机器调度日志。文档中出现的未发布文件是服务器溯源记录。原始 42–44 入选头仍在 experiment_data 下，与 formal 中重拟合的头分开。

[版本校验表](source_audit.csv) 对照 GitHub 7917c84a 与服务器 b8026398。共 166 个对应文件，152 个字节一致，11 个只差换行。42 个对应 Python 文件中的另外三处差异为 epic_gate 的文档字符串，以及 epic_protocol 和 epic_groups 的可选环境路径。GitHub 另有 audit/__init__.py。最优模型计算、六个历史分类头、配方及回放结果一致。核对范围为源文件和归档，不代表重新训练。
