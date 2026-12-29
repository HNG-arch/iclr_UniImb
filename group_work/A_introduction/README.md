# UniImb 论文简介、实验设置与讨论结论

[成员 A 报告初稿](./01_UniImb_岗位A报告合稿.docx) 共四页，可按以下位置并入小组报告。

| 文件页码 | 报告位置 | 主要内容 |
| --- | --- | --- |
| 第 1 至 2 页 | 第 1 章 | 研究背景、问题定义、相关工作、动机与核心贡献 |
| 第 3 页 | 第 3 章 3.1 和 3.2 | 数据集、评价指标、对比方法、实验环境和训练配置 |
| 第 4 页 | 第 5 章 | 综合讨论、研究局限、经验反思与未来工作 |

第 3 页和成员 C 初稿的 3.1、3.2 内容有重叠，合稿时可使用本页衔接 C 的 3.3、3.4。第 2 页末的参考文献可并入全组文献表，统一调整引用编号。

## AI 工具使用说明

本部分使用 Codex 辅助阅读论文、代码和实验材料，核对汇总数据，起草与修改文字，并整理表格和排版。实验数据来自小组成员的运行记录与技术报告。

## 证据与复核记录

### 原文及实现

[ICLR 正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/9dc72fd18cdd0bfbf0876ef58a86efef-Paper-Conference.pdf) 的第 1、2 节给出定义和相关工作，第 4 节说明方法，第 5.1 节给出原论文条件，表 8 列原始图数量和规模。对比目标为表 2、表 3 和图 3。原型选择见 [BalOpt.py](https://github.com/ALWAYS1815/iclr_UniImb/blob/main/model/BalOpt.py)。

### 核心复现 E01 至 E03

1. [训练脚本](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/run_core.py) 与 [PROTEINS 混合实验配置](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/E03/UniImb/seed_1/config.json)。种子 1 的原始训练集、验证集按 [类别](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/E01/UniImb/seed_1/split.json)、[拓扑](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/E02/UniImb/seed_1/split.json) 和 [混合](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/E03/UniImb/seed_1/split.json) 分别读取。表 1-1 只列训练集。
2. [200 轮上限汇总](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_200/all_datasets/summary.csv) 中，按数据集和场景比较各方法 8 个种子的 Macro-F1 均值，UniImb 在 16/18 组最高。E02 只有 GIN 对照，E01、E03 另有 GIN-up。
3. [1,000 轮上限汇总](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/all_datasets/summary.csv) 与 [逐次记录](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/all_datasets/per_seed.csv) 中，主模型 15 × 11 + 3 × 20 = 225 次，逐次计时合计约 22.61 小时，不能把并发任务的累计用时当成实际经过时间。另有 30 次单种子基线。18 组中有 11 组 Macro-F1 与论文的绝对差不超过 2 个百分点。D&D 的 E01 调整类别配额，剔除后才比较 17 组的综合偏差。
4. D&D 混合实验的种子 20 在第 121 轮取得最低验证损失。第 136 轮只有验证成绩，见 [逐轮记录](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/DD/E03/UniImb/seed_20/epochs.csv) 和 [测试混淆矩阵](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/runs/epochs_1000/DD/E03/UniImb/seed_20/confusion.json)。对照 [混合不平衡脚本](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/main/main_class_topology_imbalance.py#L133-L198) 与 [选轮代码](https://github.com/HNG-arch/iclr_UniImb/blob/exp/core/group_work/C_core/run_core.py#L277-L300)，训练损失未累加不影响每批反向传播。固定验证集和批量大小时，损失归一化方式不会改变最低损失轮次。

### 消融与扰动改进

- [A0 至 A5 定义与训练设置](https://github.com/HNG-arch/iclr_UniImb/blob/exp/ablation/group_work/E_improvement/E_improvement/ablation/README.md)、[消融汇总](https://github.com/HNG-arch/iclr_UniImb/blob/exp/ablation/group_work/E_improvement/E_improvement/results_summary.csv)、[COLLAB 限幅对照](https://github.com/HNG-arch/iclr_UniImb/blob/exp/ablation/group_work/E_improvement/E_improvement/collab_summary.csv)。消融表为 3 个数据集 × 2 种场景 × 6 个版本，每项 1 个种子。A0 为完整模型，A4 移除 DBP，A5 关闭负载均衡。20% 扰动率上限只用于 COLLAB 类别场景的单独改进实验。
- [环境文件](https://github.com/HNG-arch/iclr_UniImb/blob/exp/ablation/group_work/E_improvement/E_improvement/environment.yml) 列出 Python 3.11.11、PyTorch 2.3.0 CPU 版及 PyG 2.6.1。没有依据把核心复现的显卡型号填给该分支。
- 本次核对时，exp/ablation 与 exp/analysis 未见独立的 E05 参数扫描结果。各数据集的 K、Top-K1、Top-K2 固定配置无法单独证明参数敏感性。如后续有曲线，可补充同一数据集、同一划分下改变单个参数的观察。

### 持久化原型改进

- [改进报告](https://github.com/HNG-arch/iclr_UniImb/blob/feat/improvement/group_work/E_improvement/uniimb_mp/E_GROUP_FINAL_REPORT.md) 第四、七、八节给出对照和局限。PROTEINS 类别任务使用 20 个种子，PROTEINS 拓扑、MUTAG 和 PTC-MR 各 5 个。319,300 是重复重排后对齐的预测比较次数，来自 205,200 + 88,900 + 8,800 + 16,400，并非独立图的数量。
- A_ss 是打乱验证与测试顺序的批次原型对照，Macro-F1 为 61.03%。UniImb-MP 的 61.34% 来自报告中的 20 种子参考结果，前 5 个种子另做验证顺序复核。二者差异不显著。改进实验的原始运行日志由实验成员本地保存，本稿引用 [已提交报告和说明](https://github.com/HNG-arch/iclr_UniImb/blob/feat/improvement/group_work/E_improvement/uniimb_mp/README.md)，未独立重跑。
- [早期基线](https://github.com/HNG-arch/iclr_UniImb/blob/feat/improvement/group_work/E_improvement/proteins_reproduction/README.md) 使用两张 24 GB RTX 4090，报告的 68.12% 对应另一评估设置。该硬件和得分不直接套用于其他阶段。
