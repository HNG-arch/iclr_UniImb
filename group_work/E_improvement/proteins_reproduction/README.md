# UniImb 在 PROTEINS 上的类别不平衡复现

2026-12-19 在学校两张 RTX 4090 24 GB 上完成了 20 个种子的训练。两项 F1 均值均低于仓库所附表格。此次只覆盖 PROTEINS 的类别不平衡实验。

| 指标 | 本次 20 次运行（%） | 仓库表格（%） | 均值差（百分点） |
| --- | ---: | ---: | ---: |
| Macro-F1 | 68.12 ± 4.85 | 70.44 ± 4.72 | −2.32 |
| Micro-F1 | 71.79 ± 5.72 | 74.50 ± 4.99 | −2.71 |

本次结果取自 [seeds.csv](seeds.csv)，对各次 F1 等权计算均值和总体标准差，差值为本次减去参照值。参照见[仓库附图](../../../figs/table1.png)中标为 Table 2 的 PROTEINS 列、UniImb 行。CSV 中 F1 用 0 到 1 表示，混淆矩阵以真实类别为行、预测类别为列。

## 运行设置

- 代码版本为 `7b0d8f341a8454222f6619ed07ce93f9c214504f`。按 [Class.sh 第 12 行](../../../Class.sh#L12) 运行，种子 1–10、11–20 各占一张卡。运行副本调整了路径和可见设备编号，增加了日志和数据检查。MUTAG 和 PROTEINS 各 4 轮的短测均未计入汇总。
- 从 [TU 原始 ZIP](https://www.chrsmrrs.com/graphkerneldatasets/PROTEINS.zip) 生成缓存。按原入口逐种子划分 1,113 张图。训练集、验证集各含 270 个类别 0 和 30 个类别 1 样本，分别上采样到 540 张。测试集保留 123 个类别 0 和 390 个类别 1 样本。
- [原入口](../../../main/main_class_imbalance.py#L65) 最多训练 1,000 轮，按最低验证损失选择测试结果。最佳轮次为第 3–477 轮，实际在第 502–539 轮早停。沿用脚本的 `--memory_error=True`，因此 [GIN](../../../backbone/GIN.py#L53) 将 LapPE 分支置零。
- 使用 Python 3.11.18、PyTorch 2.6.0+cu124、PyG 2.6.1、NumPy 2.1.3、SciPy 1.15.3 和 scikit-learn 1.6.1。PyTorch、NumPy、SciPy 与 [requirements.txt](../../../requirements.txt) 的固定版本有差异。[扰动模块](../../../model/Pertu.py#L26) 在评估时也会随机删边和遮蔽节点。本次没有对照实验可将分差归因于某个因素。

## 复核记录

已按原始图标签逐种子检查划分互斥、完整覆盖、测试集顺序、验证损失最小轮次和早停条件。根据每次的 513 个预测重新计算两项 F1，全部与训练日志一致。两个正式进程和看守均以 0 退出，清理状态均为 `clean`。看守记录过无法判定是否重叠的时段，本次不报告独占计时。

本机同目录的 `evidence.tar.gz` 仅供本地复核，已排除出 Git。包中有运行参数、运行副本补丁、环境版本、划分、逐轮验证损失、预测和复核脚本。原始数据集另行从 TU 获取。在本目录执行以下命令可重建 CSV。

```bash
set -eu
work=$(mktemp -d)
tar -xzf evidence.tar.gz -C "$work"
curl -fsSL https://www.chrsmrrs.com/graphkerneldatasets/PROTEINS.zip -o "$work/PROTEINS.zip"
python3 -I -B "$work/verify.py" "$work" --csv "$work/recomputed.csv"
cmp seeds.csv "$work/recomputed.csv"
```
