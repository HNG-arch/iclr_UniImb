# UniImb 消融实验代码说明（A0–A5）

本目录为小组作业中「消融实验」部分的复现代码，基于官方仓库 `iclr_UniImb` 扩展，官方代码本身不含 A0–A5 消融开关。

## 1. 目录内容与运行方式

```text
ablation/
  __init__.py
  models.py         # AblationUniImb：按 ablation_variant 切换六个模块开关
  runner.py         # 训练 / 评估入口（与官方主脚本机制一致）
  backbones/        # GCN.py / GIN.py / GraphSAGE.py
  configs/          # class_params.json、topology_params.json
  scripts/          # 各数据集 × 失衡类型 × 变体的批量运行脚本
  PERTU_CLAMP.md    # model/Pertu.py 两行限幅改动说明
  README.md         # 本文件
```

`runner.py` 与 `models.py` 依赖仓库根目录的官方模块（`model/`、`dataset1.py`、`parse.py`、`data/` 等），因此**运行前请把本 `ablation/` 目录复制到仓库根目录**（与 `model/`、`main/` 平级），再执行：

```bash
cd <仓库根目录>
conda activate uniimb
python -u -m ablation.runner \
  --variant A0 --imbalance-type class --dataset COLLAB
```

批量运行可直接用 `scripts/` 中的脚本（脚本前四行需按本机实际路径修改）：

```bash
bash ablation/scripts/run_class_collab_A0.sh
bash ablation/scripts/run_class_collab_A1_A5.sh
bash ablation/scripts/run_topology_COLLAB_A0_A5.sh
```

## 2. 变体定义（仅切换 `ablation_variant`）

| 变体 | 定义          | 代码实现                                                         |
| -- | ----------- | ------------------------------------------------------------ |
| A0 | 完整 UniImb   | 默认分支                                                         |
| A1 | w/o ImMix   | forward 中按变体关闭 ImMix                                         |
| A2 | w/o TopoEnc | `args.use_topo_enc = self.variant != "A2"`（同时关 RWPE 与 LapPE） |
| A3 | w/o Pertu   | `self.Pertu = bool(args.Pertu) and self.variant != "A3"`     |
| A4 | w/o DBP     | `self.DBP = None`                                            |
| A5 | w/o BalOpt  | `self.DBP = DBPNoBalance(...)`                               |

A0–A5 共用同一训练循环、数据划分、优化器与评估流程，配置上只差 `ablation_variant` 一项。注意 **`Pertu` 在所有配置中必须字面设为 `1`**，A3 由 `variant != "A3"` 自动关闭；若设 `Pertu=0`，A0 会退化为 A3，不构成完整模型对照。

## 3. 与论文超参数配置的对齐（Table 12 / Table 13）

通用：`Adam`、`lr=0.001`、`dim=n_hidden=128`、`bb=gin`、`head=4`、`gnn_layers=5`、`weight_decay=0.0005`；论文 20 runs，本组受算力限制每变体 `runs=1, seed=1, epochs=1000`。

| 数据集      | 场景       | batch_size | Prototypes (K) | TopK_1 | TopK_2 | 对齐 |
| -------- | -------- | ---------- | -------------- | ------ | ------ | -- |
| PROTEINS | Class    | 32         | 16             | 16     | 8      | ✅  |
| DD       | Class    | 64         | 16             | 32     | 8      | ✅  |
| NCI1     | Class    | 64         | 24             | 32     | 12     | ✅  |
| COLLAB   | Class    | 64         | 32             | 32     | 16     | ✅  |
| PROTEINS | Topology | 32         | 16             | 24     | 8      | ✅  |
| DD       | Topology | 64         | 8              | 32     | 4      | ✅  |
| NCI1     | Topology | 64         | 8              | 32     | 4      | ✅  |
| COLLAB   | Topology | 64         | 16             | 32     | 8      | ✅  |

## 4. 与官方代码的差异（如实披露）

1. **新增 `ablation/` 框架**：官方 `main_class_imbalance.py` 只跑完整模型，因此新增 `AblationUniImb` 与 `runner.py`；前向调用、数据加载（`dataset1.py`）、偏置更新公式、评估 `alpha=0`、按 `val_loss` 选模均与官方逐项核对一致。
2. **`model/Pertu.py` 两行 0.2 上限约束（改进实验 E06）**：见 `PERTU_CLAMP.md`，是本组针对 COLLAB 扰动饱和设计的独立改进实验，非论文原始实现。官方文件本身未改动，改进结果单独报告，与正式 A0–A5 对照表不混用。
3. **`memory_error`**：Class 侧 PROTEINS / DD / COLLAB 为 `true`（跳过 LapPE），NCI1 及 Topology 侧为默认 `false`；官方 `parse.py` 默认 `False`。
4. **单种子 vs 20 runs**：算力受限，仅报告趋势并如实列出数值。

## 5. COLLAB 崩塌归因与恢复

在不限幅的官方 Pertu 实现下，可学习扰动率 `drop_ratio` / `mask_ratio` 由 MLP 按图平均度无约束输出；COLLAB 平均度 65.97，扰动率饱和至 `0.74–1.0`，边数 `210638 → 71700`，导致 A0 / A1 / A4 / A5 在类别与拓扑两侧均崩塌（A0 Class `40.72`、Topology `6.62`；论文 Figure 4 为 `75.7 / 73.5`）。仅 A2（关掉 TopoEnc）与 A3（关掉 Pertu）未崩，说明扰动饱和需与拓扑编码叠加才表现为灾难性崩塌。

**改进实验（E06）不是关闭 Pertu，而是把扰动率上限约束在 0.2**：`Pertu=1` 与 `self.aug(data)` 保持不变，A0 类别 Macro-F1 由 `40.72` 提升至 `77.60`（+36.88 pp；Micro `42.03 → 78.26`，best epoch `7 → 81`，test loss `67.90 → 32.50`），与论文 Table 2 的 `75.73±2.52`、Figure 4 类别 `75.7` 同量级；且高于关闭扰动的 A3（`68.57`，+9.03 pp），说明扰动机制本身确有正贡献，问题在于无约束的扰动强度。

统计口径分三层并列呈现：论文原文 / 官方不限幅复现（正式 A0–A5 表） / 0.2 上限约束改进实验（单独报告，目前仅验证 COLLAB 类别侧 A0），不把改进结果宣称为严格复现或超越论文。
