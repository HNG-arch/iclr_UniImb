# C 核心复现实验

本目录对应原论文 Table 2（E01 类别不平衡）、Table 3（E02 拓扑不平衡）、Figure 3（E03 混合不平衡）。
第一阶段仅处理 PROTEINS，后续扩展至全部六个数据集。运行日志的 result.json 是完成标记；epochs.csv 是逐轮验证记录；split.json 保留训练、验证、测试索引及原始类别计数。
论文对照值来自 ICLR 2026 正式版第 7–9 页，Figure 3 未报告标准差，因此其对照 CSV 留空。

## 最新结果（2026-12-24）

| 训练上限 | 配置数 | 随机种子 | 完成训练 |
|---:|---:|---:|---:|
| 50 轮 | 48 | 3 | 144 |
| 200 轮 | 48 | 8 | 384 |
| 1000 轮（UniImb） | 18 | 11 或 20 | 225 |
| 1000 轮（GIN、GIN-up） | 30 | 1 | 30 |

合计 783 次有效训练。1000 轮主模型 18 组均完成种子 1–11，D&D、COLLAB、IMDB-MULTI 的 E03 另补种子 12–20。基线试跑使用种子 1。

- [第 3 章核心实验及差异分析](C第3章核心实验.md)
- [两页汇报素材与讲解要点](C汇报素材.md)
- [附录 C 复现日志](C复现日志.md)
- [实验结果工作簿](UniImb_核心实验结果.xlsx)

- [1000 轮主模型实验报告](C六数据集1000轮主模型实验结果说明.md)
- [1000 轮汇总](runs/epochs_1000/all_datasets/summary.csv) 和 [200 / 1000 轮同种子对照](runs/epochs_1000/all_datasets/paired_200_1000.csv)
- [200 轮八种子实验报告](C六数据集200轮8种子实验结果说明.md)
- [200 轮八种子汇总](runs/epochs_200/all_datasets/summary.csv)

50/200 轮的历史预算对照 `budget_comparison.csv` 固定使用种子 1–3。

## 实验配置

- 运行环境为 Windows、Python 3.11、PyTorch 2.3.0+cu121、PyG 2.6.1、RTX 4060 Laptop 8 GB。
- E01 遵循官方 Class.sh 的 PROTEINS 配置与表 9，训练和验证分别 300 个样本、9:1 类别比例。
- E02 采用官方 Split/Topology_split.py 的 high 模式，训练、验证约各 10%，保持每类图数相同。
- E03 采用官方 Split/Class_Topology_split.py 的 high 模式，训练和验证约各 10%，并同时引入类别和图规模不平衡。
- UniImb 的训练、验证与测试函数调用官方实现，保留最低验证损失选轮及原始早停策略。
- 采用官方脚本的 PROTEINS 显存配置 memory_error=True（跳过 LapPE）。E02/E03 使用 TopK_1=32，E01 使用 TopK_1=16。论文表 13 E02 的 TopK_1 为 24，官方脚本为 32，本复现遵循可执行脚本。
- 官方脚本对 E01/E03 的训练与验证集合执行上采样。GIN 对照为 PyG 五层 GIN、图级 sum pooling 与线性分类器的本地实现。GIN 的验证使用原始验证集，GIN-up 仅对训练集上采样。
- 数据划分按每个种子生成，并验证互斥、全覆盖及两类均存在。原文未公开其精确样本索引，故实际拓扑比率和结果可能存在差异。
- 第一阶段使用 3 个种子（1、2、3），后续增加至 8、11 或 20 个，原论文采用 20 次。不同训练轮次预算的结果放在不同目录。

## 复现环境与运行

在仓库根目录使用 Windows PowerShell 和 Python 3.11.14。该实验实测使用 CUDA 12.1 版 PyTorch 及对应的 PyG 扩展，完整依赖见 [requirements.txt](requirements.txt)。原始数据目录见下方“原始数据”。在新的检出目录中运行可独立复现，现有结果目录中的已完成训练会自动跳过。

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r group_work/C_core/requirements.txt
.venv/Scripts/python.exe -c "import torch, torch_geometric, torch_sparse, torch_scatter; print(torch.__version__, torch_geometric.__version__, torch.cuda.get_device_name(0))"
```

先检查 PROTEINS 数据划分，再按以下命令复现 1000 轮的提交范围。第一条训练命令覆盖全部主模型配置，第二条补齐三个混合不平衡场景，第三条执行单种子基线。

```powershell
.venv/Scripts/python.exe group_work/C_core/run_core.py --dataset PROTEINS --prepare-only --seeds 1
.venv/Scripts/python.exe -u group_work/C_core/schedule_core.py --epochs 1000 --seeds 1 2 3 4 5 6 7 8 9 10 11 --methods UniImb
.venv/Scripts/python.exe -u group_work/C_core/schedule_core.py --epochs 1000 --datasets DD COLLAB IMDB-MULTI --scenarios E03 --seeds 12 13 14 15 16 17 18 19 20 --methods UniImb
.venv/Scripts/python.exe -u group_work/C_core/schedule_core.py --epochs 1000 --seeds 1 --methods GIN GIN-up
```

检查本次提交的记录时可直接运行以下命令。1000 轮核验脚本以本次 255 次训练为准，也会读取 200 轮对应划分。50 和 200 轮的复现入口为 `run_all.ps1`，分别使用 3 和 8 个种子。

```powershell
.venv/Scripts/python.exe group_work/C_core/verify_and_report.py --epochs 50 --seed-count 3
.venv/Scripts/python.exe group_work/C_core/verify_and_report.py --epochs 200 --seed-count 8
.venv/Scripts/python.exe group_work/C_core/verify_1000.py
```

每次运行的 `config.json` 记录实际超参数与设备，`split.json` 记录划分，`epochs.csv` 记录逐轮验证，`result.json` 记录实际停止轮次和耗时。新增的 29 组 E03 训练还提供 `confusion.json`。共享入口 `main/main_class_topology_imbalance.py` 增加了默认关闭的混淆矩阵选项。

## 初期单数据集运行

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

## 自动调度（1000 轮上限、20 个种子）

`schedule_core.py` 默认连续执行 6 个数据集、3 个场景、UniImb 主模型、种子 1–20，共 360 次训练。已有完整结果会自动跳过，失败批次中的未完种子会单独重试，其他配置继续运行。重启脚本可从已完成实验之后继续；中断中的单个训练需要从头跑，已完成的训练会保留。结果仍采用现有目录结构，调度日志在 `runs/epochs_1000/scheduler/`。没有网络 API 或 AI 调用。默认每批最多五个种子，可用 `--batch-seeds 1` 缩短暂停等待时间。

Windows（仓库根目录，使用现有 `.venv`）：

```powershell
New-Item -ItemType Directory -Force group_work/C_core/runs/epochs_1000/scheduler | Out-Null
Start-Process -FilePath "$PWD/.venv/Scripts/python.exe" -ArgumentList '-u group_work/C_core/schedule_core.py --gpus 0' -WorkingDirectory "$PWD" -WindowStyle Hidden -RedirectStandardOutput group_work/C_core/runs/epochs_1000/scheduler/launcher.log -RedirectStandardError group_work/C_core/runs/epochs_1000/scheduler/launcher.err.log
.venv/Scripts/python.exe group_work/C_core/schedule_core.py --status
```

Linux 云服务器（先安装 README 对应的 CUDA、PyTorch、PyG 和依赖，并准备原始数据）：

```bash
mkdir -p group_work/C_core/runs/epochs_1000/scheduler
nohup python -u group_work/C_core/schedule_core.py --gpus 0 1 > group_work/C_core/runs/epochs_1000/scheduler/launcher.log 2>&1 </dev/null &
python group_work/C_core/schedule_core.py --status
```

单卡服务器用 `--gpus 0`。多卡以数据集为单位分配独立训练任务，每个数据集同时仅由一张卡处理，避免争用预处理缓存；可用 `--dry-run` 查看计划。若要执行已有三种算法的 960 次配置，用 `--methods UniImb GIN GIN-up`，查询状态时传入相同选项。

如需暂停，在 `runs/epochs_1000/scheduler/` 创建空文件 `STOP`。本批训练结束后程序暂停启动新任务，保留已完成结果并生成当前汇总。删除该文件后重复启动命令即可恢复。机器须保持在线，系统休眠或关机时无法继续计算。

## 优先补齐 200 轮、5 个种子

`run_200_first.py` 在单卡上暂停已启动的 1000 轮主模型任务，等待当前种子批次结束，然后以 200 轮上限运行 6 数据集、3 场景、UniImb / GIN / GIN-up 的全部 48 个配置（E02 不含 GIN-up）、种子 1–5。已有种子 1–3 的 144 次完整记录自动跳过，新增 96 次。完成后 `runs/epochs_200/all_datasets/` 中将生成包含 240 次实验的汇总文件。传入 `--resume-1000` 则在这一批完成后恢复原有 1000 轮计划。

```powershell
.venv/Scripts/python.exe -u group_work/C_core/run_200_first.py --gpu 0 --resume-1000
.venv/Scripts/python.exe group_work/C_core/schedule_core.py --epochs 200 --seeds 1 2 3 4 5 --methods UniImb GIN GIN-up --status
```

若希望在原有 144 次训练基础上继续增加至 8 个种子，共 384 次训练，新增 240 次，可运行以下命令。当前 1000 轮批次结束后，将依次补齐 200 轮的种子 1–8，之后保持 1000 轮任务暂停。

```powershell
.venv/Scripts/python.exe -u group_work/C_core/run_200_first.py --gpu 0 --seed-count 8
.venv/Scripts/python.exe group_work/C_core/schedule_core.py --epochs 200 --seeds 1 2 3 4 5 6 7 8 --methods UniImb GIN GIN-up --status
```

## 1000 轮优先复现与同种子对照

`run_1000_followup.py` 优先补跑 200 轮结果中差距明显的 D&D E03、NCI1 E01/E02（种子 1–8），随后补齐所有场景的前 8 个种子，最后扩大至 20 个种子，共 360 次 UniImb 主模型训练。已完成的 1000 轮结果会跳过。每个阶段结束更新 `runs/epochs_1000/all_datasets/paired_200_1000.csv`，仅纳入划分完全相同的共同种子，比较 Macro-F1 和 Micro-F1 的均值、标准差与原论文数值。

```powershell
.venv/Scripts/python.exe -u group_work/C_core/run_1000_followup.py --gpu 0 --resume
.venv/Scripts/python.exe group_work/C_core/schedule_core.py --epochs 1000 --status
```

若只需要几小时的重点复现，可使用 `--short --wait --resume --max-hours 3.5`。该计划补跑 D&D E03 的 8 个种子和 NCI1 E01/E02 各 4 个种子。达到时间预算后，等待当前单个种子训练结束便暂停。

继续补跑其他与论文差距较大的场景可使用 `--additional --resume --max-hours 3.5`。按顺序执行 IMDB-MULTI E03、COLLAB E03、PROTEINS E03、REDDIT-BINARY E01、COLLAB E02、DD E02、IMDB-MULTI E01，每组最多 4 个种子。到达时间预算后完成正在运行的种子并暂停。

`--remaining --resume --max-hours 3.5` 用于补齐此前未完成 1000 轮实验的 7 个场景。先覆盖每组种子 1–2，再补齐种子 3–4，新增最多 28 次训练。所有阶段使用相同的官方模型设置与已有 200 轮种子进行对照。

`--balanced-eight --resume --max-hours 5.5` 在全部 18 个场景已经有 1000 轮结果的基础上，优先统一补到 6、7、8 个种子。每次只启动一个种子，达到时间预算后完成当前种子并暂停。已有有效结果立即跳过，阶段结束更新同种子对照表。

`--extend-eleven --resume --max-hours 4.5` 首先确认并补齐全部 18 个场景的前 8 个种子。前 8 个种子齐全后开始计算新增 4.5 小时预算，依次补到 9、10、11 个种子，到时完成当前种子便暂停。已完成的额外种子继续保留。

## 4.3 小时补跑计划

```powershell
.venv/Scripts/python.exe -u group_work/C_core/run_1000_followup.py --gpu 0 --pilot --resume --max-hours 4.3
```

先补齐 18 组 UniImb 的前 11 个种子，再为 D&D、COLLAB、IMDB-MULTI 的 E03 补种子 12–20，最后以种子 1 试跑 30 组 GIN 和 GIN-up 基线。所有任务的训练上限为 1000 轮。时间预算覆盖整个计划，达到预算后完成当前种子再暂停。重复执行会跳过已完成的任务。

新增的 E03 主模型训练在种子目录保存 `confusion.json`，记录验证损失最低轮次的测试集混淆矩阵和预测类别计数。矩阵行表示真实类别，列表示预测类别。基线对比需使用同一场景、同一种子的主模型结果。
