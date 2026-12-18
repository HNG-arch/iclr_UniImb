# C 核心复现实验 — PROTEINS

本目录对应原论文 Table 2（E01 类别不平衡）、Table 3（E02 拓扑不平衡）、Figure 3（E03 混合不平衡）。
第一阶段仅处理 PROTEINS。运行日志的 result.json 是完成标记；epochs.csv 是逐轮验证记录；split.json 保留训练、验证、测试索引及原始类别计数。
论文对照值来自 ICLR 2026 正式版第 7–9 页，Figure 3 未报告标准差，因此其对照 CSV 留空。

## 实验配置

- 运行环境为 Windows、Python 3.11、PyTorch 2.3.0+cu121、PyG 2.6.1、RTX 4060 Laptop 8 GB。
- E01 遵循官方 Class.sh 的 PROTEINS 配置与表 9，训练和验证分别 300 个样本、9:1 类别比例。
- E02 采用官方 Split/Topology_split.py 的 high 模式，训练、验证约各 10%，保持每类图数相同。
- E03 采用官方 Split/Class_Topology_split.py 的 high 模式，训练和验证约各 10%，并同时引入类别和图规模不平衡。
- UniImb 的训练、验证与测试函数调用官方实现，保留最低验证损失选轮及原始早停策略。
- 采用官方脚本的 PROTEINS 显存配置 memory_error=True（跳过 LapPE）。E02/E03 使用 TopK_1=32，E01 使用 TopK_1=16。论文表 13 E02 的 TopK_1 为 24，官方脚本为 32，本复现遵循可执行脚本。
- 官方脚本对 E01/E03 的训练与验证集合执行上采样。GIN 对照为 PyG 五层 GIN、图级 sum pooling 与线性分类器的本地实现。GIN 的验证使用原始验证集，GIN-up 仅对训练集上采样。
- 数据划分按每个种子生成，并验证互斥、全覆盖及两类均存在。原文未公开其精确样本索引，故实际拓扑比率和结果可能存在差异。
- 当前方案使用 3 个种子（1、2、3），原论文采用 20 次。不同训练轮次预算的结果放在不同目录。

## 本地运行

在仓库根目录执行（环境与数据已就绪时）：

    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --epochs 50 --seeds 1 2 3 --methods UniImb GIN
    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --epochs 50 --seeds 1 2 3 --scenarios E01 E03 --methods GIN-up
    .venv/Scripts/python.exe group_work/C_core/summarize.py --epochs 50

如需按官方最大训练轮数重复实验，可将 50 改为 1000。

如需重新跑某项，使用不同的训练预算或保留旧结果后移走相应运行目录。脚本会跳过已有有效 result.json 的任务。

## AI 使用记录

使用 Codex 辅助阅读论文设置、适配 Windows、编写实验调度与统计脚本、运行官方模型和检查日志。最终报告必须核对实际结果及其限制，组员亲自理解代码和实验设置。

## 六数据集运行补充

第二阶段在原 PROTEINS 基础上扩展 D&D（DD）、NCI1、REDDIT-BINARY、COLLAB、IMDB-MULTI。单个数据集使用 --dataset 参数，批量运行使用：

    powershell -ExecutionPolicy Bypass -File group_work/C_core/run_all.ps1 -Epochs 50

六数据集统一使用 3 个种子，50 轮上限。每个数据集有 8 个配置（E01/E03 各含 UniImb、GIN、GIN-up，E02 含 UniImb、GIN），完整规模为 144 次独立训练。PROTEINS 的旧结果继续保留，其余数据集位于 runs/epochs_50/<dataset>/。

执行细节与原文的差异：

- D&D 的官方类别配额 [30,270] 在训练和验证各使用一次会耗尽类别 1 的全部样本，故 E01 反转为 [270,30]，保留 9:1 比例和测试集类别覆盖。记录与原论文存在划分方向差异。
- E03 使用同一个数据集的拓扑配置。多类配额沿用官方函数，比例四舍五入会产生实际训练样本数与标称比例的差异，实际索引与类别计数保存在 split.json。
- NCI1、D&D、REDDIT-BINARY 使用批量化的图扰动过程，所用概率分布、边独立保留机制、固定数量节点掩码保持一致。随机数调用顺序变化可能令相同种子产生不同结果。
- 官方关闭 LapPE 的数据集跳过未使用的谱分解预处理。COLLAB 的长维随机游走编码使用对称矩阵特征分解计算相同的返回概率，对随机无向图的数值验证差异低于 2e-6。原始 COLLAB 边表使用低内存读取与去重。
- 社交图节点特征遵循官方 dataset1.py 的全 1 特征实现。论文实验设置描述为节点度 one-hot，存在实现差异。
- 本地 GPU/CPU 与原文 A100 不同，训练计时含加载和评估，并行运行的耗时会受资源竞争影响。
## 原始数据

原始 TU 数据集 ZIP 下载地址为 https://www.chrsmrrs.com/graphkerneldatasets/ 。各数据集名与代码参数一致。解压 *_A.txt、*_graph_indicator.txt、*_graph_labels.txt 以及数据集中存在的节点属性与标签文件至 data/TU/<dataset>/raw/。代码首次运行自动生成数据缓存。实验成果包仅包含实验代码、结果和记录，完整模型及数据目录位于小组仓库及本机数据目录中。

## 200 轮重点补充实验

从 50 轮复现中选择 Macro-F1 降幅最大的四个组合，保持原模型配置、种子和样本索引，仅将训练上限改为 200，仍由官方提前停止逻辑决定实际轮数。

    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset DD --scenarios E03 --epochs 200 --seeds 1 2 3 --methods UniImb GIN GIN-up
    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset COLLAB --scenarios E03 --epochs 200 --seeds 1 2 3 --methods UniImb GIN GIN-up
    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset IMDB-MULTI --scenarios E03 --epochs 200 --seeds 1 2 3 --methods UniImb GIN GIN-up
    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset NCI1 --scenarios E02 --epochs 200 --seeds 1 2 3 --methods UniImb GIN
    .venv/Scripts/python.exe group_work/C_core/summarize.py --epochs 200 --all
    .venv/Scripts/python.exe group_work/C_core/compare_budgets.py

该补充实验共 33 次训练。输出保存在 runs/epochs_200 中，50 轮结果继续保留供对照，两批训练的划分一致性由 compare_budgets.py 核验。

## 第二批 200 轮补充实验

在第一批 33 次补跑的基础上，继续选择原始 50 轮结果与论文差距次大的三个场景（COLLAB E02、NCI1 E01、REDDIT-BINARY E01）。使用相同的 3 个种子、200 轮上限及对应基线。

    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset COLLAB --scenarios E02 --epochs 200 --seeds 1 2 3 --methods UniImb GIN
    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset NCI1 --scenarios E01 --epochs 200 --seeds 1 2 3 --methods UniImb GIN GIN-up
    .venv/Scripts/python.exe -u group_work/C_core/run_core.py --dataset REDDIT-BINARY --scenarios E01 --epochs 200 --seeds 1 2 3 --methods UniImb GIN GIN-up
    .venv/Scripts/python.exe group_work/C_core/summarize.py --epochs 200 --all
    .venv/Scripts/python.exe group_work/C_core/compare_budgets.py

本批次计划新增 24 次训练，两批总计 57 次 200 轮上限训练。各场景仍与原版 50 轮使用相同的样本索引。

## 全部 200 轮实验

第三批补齐剩余 11 个数据集/场景组合，共新增 87 次实验。所有六个数据集均已完成 50 轮上限和 200 轮上限两套独立实验，每个预算 144 次，共 288 次有效训练（另有早期 3 轮短测记录，不计入正式结果）。

    powershell -ExecutionPolicy Bypass -File group_work/C_core/run_all.ps1 -Epochs 200
    .venv/Scripts/python.exe group_work/C_core/verify_and_report.py --epochs 200
    .venv/Scripts/python.exe group_work/C_core/compare_budgets.py

执行脚本会自动跳过已有 result.json 的完整运行记录。完整 200 轮分析见 C六数据集200轮实验结果说明.md；同一数据划分与种子下的训练预算对比见 C成员200轮补充实验说明.md。原始 50/200 轮实验配置、日志与统计结果均保留。
