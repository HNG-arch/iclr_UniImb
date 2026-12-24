# UniImb-MP：不平衡图分类中的批次依赖问题与持久化原型改进

本目录存放 E 组（`feat/improvement` 分支）针对 UniImb 动态平衡原型（DBP）模块的完整改进代码、13 项 CPU 单元测试、6 张 300 DPI 灰度学术图表及最终技术报告（Stages 1–5 原始实验日志保留于本地 `runs/` 归档，已通过 `.gitignore` 排除出 Git 以保持仓库整洁）。所有文件均严格隔离在 `group_work/E_improvement/uniimb_mp/` 下，**未修改仓库根目录的任何官方实现，也未改动 `proteins_reproduction/` 归档**。

> **完整研究结论、公式、统计检验与全部实验表格**：请直接查看 [`E_GROUP_FINAL_REPORT.md`](E_GROUP_FINAL_REPORT.md)。

## 1. 目录与文件清单

| 路径 | 作用 |
|---|---|
| `E_GROUP_FINAL_REPORT.md` | **E 组最终技术报告**（围绕六大核心问题整合 Stages 1–5 全量结果、因果干预、2×2 公平性矩阵、跨数据集验证与 6 张高清图表） |
| `balopt_mp.py` | 核心 `BalOptMP`：逐头偏置更新、偏差修正 EMA + STE 融合读取、5 种原型聚合（`sigmoid_sum`、`sigmoid_mean`、`softmax`、`softmax_sqrtk`、`sigmoid_mean_sqrtk`）与严格 JSON 安全诊断 |
| `dbp_mp.py` / `model_mp.py` | `DynamicBalancedPrototypeMP`（兼容官方权重加载需设置 `strict=False`）与 `UniImbMP`（内置 `baseline` 及 `A`–`E` 消融预设） |
| `splits_io.py` / `data_utils.py` | 固定划分加载与强校验器、严格 CUDA 解析、`isolate_rng_state()`、独立 `torch.Generator` DataLoader（含 `drop_last` 支持）与首层权重指纹 |
| `run_class_experiment.py` | 类别不平衡实验入口（支持固定/官方划分、`--val_eval_mode shuffled_fixed_k` 固定打乱验证选模、`--train_pad_mode drop_short_tail` 短尾处理及逐轮负载均衡诊断） |
| `run_topology_experiment.py` | 拓扑不平衡实验入口（复用官方 `Split/Topology_split.py`，输出头/尾图细分 Micro-F1 并兼容稳定性评测） |
| `eval_stability.py` | 5 项推理稳定性基准（20 次重排、上下文替换、无填充多批量含 `bs=1`、100 次重复推理、逐头激活热力图）与 Stage 1 同权重三列对照 |
| `eval_homophily_intervention.py` | **WP1 同批类别构成受控因果干预**（40,000 共享批次，主动扫描 `k_same ∈ {0,8,16,24,31}`）与已有重排日志的观测复核脚本 |
| `stage5_eval.py` / `stage5_metrics.py` / `stage5_summary.py` | 统一检查点零差异回放、20 次重排、反事实 `beta=-1e9` 原型置零检验、精确中秩 Wilcoxon 检验及批量验证汇总 |
| `audit_reproduction.py` / `analyze_stage1.py` / `analyze_stage2.py` / `aggregate_and_plot.py` | 静态审计、Stage 1–4 深度诊断报表与配对统计工具 |
| `build_final_deliverables.py` | 6 张 300 DPI 灰度学术图表（`figures/fig1`–`fig6`）一键生成脚本 |
| `tests/test_uniimb_mp.py` | 本地纯 PyTorch CPU 单元测试与回归测试套件（**13/13 通过**） |
| `artifacts/local_audit_report.json` | 零 GPU 静态审计报告 |
| `figures/` | 6 张最终 300 DPI 黑白学术图表（`fig1`–`fig6`） |
| `runs/`（本地归档，不入库） | Stages 1–5 完整实验原始日志与汇总（已通过 `.gitignore` 留存本地备查，不推送至远端仓库） |

## 2. 最终定案方法与核心结论

- **机制改进主方法：`UniImb-MP (E_ema_ste)`**（`--variant E_ema --ema_train_read ste_blend --proto_agg sigmoid_sum`）：
  1. **逐头负载均衡（`per_head`）**：独立维护 $\boldsymbol{\eta} \in \mathbb{R}^{H \times K}$，在 PROTEINS 类别/拓扑、`MUTAG` 与 `PTC_MR` 全部 4 个场景中将全同号更新轮次由 `33.7%–75.0%` 清零至 **`0.0%`**，64 槽死槽数削减 **54%–68%**。
  2. **持久化 EMA 原型记忆 + STE 融合读取**：前向读取偏差修正全局库 $M_t$、反向通过 STE 代理梯度经当前批 $V_t$ 回传，测试期严格只读冻结记忆库。在 4 个场景累计 **319,300 次**对齐重排预测中实现 **绝对零翻转** 并全面支持单图（`bs=1`）推理。
  3. **因果与公平性实证**：
     - **WP1 受控同质性干预**（20-seed × 40,000 共享批）：`A` 的真类概率随同类同伴从 `0→31` 单调上升 `+6.01 pp`（20/20, `p = 1.91e-6`）、准确率飙升 `+12.46 pp`（`p = 5.72e-6`），而 `E_ema_ste` 保持水平（`0` 翻转），在 50/50 平衡批下准确率 **`70.19%` 高于 `A`（`69.28%`）**；
     - **WP2 2×2 公平性矩阵**（20-seed）：同时打乱验证选模与测试评估后，`A` 总计下降 `-5.71 pp` Macro-F1（`p = 1.05e-4`）至 `61.03 ± 5.07%`，而无序依赖的 `E_ema_ste` 为 **`61.34 ± 3.97%`**（三项综合指标均数值占优且方差更低）；
     - **反事实原型贡献检验（`beta=-1e9`）**：20-seed PROTEINS 上 `E_ema_ste` 原型开启显著提升 Macro-F1 **`+1.071 pp`**（`p = 0.020`）与 Micro-F1 **`+1.170 pp`**（`p = 0.012`），净修正 `+120` 次；显著高于 `Softmax` 消融（`+0.084 pp`, `p = 0.427`）。
- **聚合方式消融对照**：`E_ema_ste_softmax` 及 WP5 三种归一化变体（`sigmoid_mean`、`softmax_sqrtk`、`sigmoid_mean_sqrtk`）均完整保留在实验与报告中；三项归一化候选均未通过预设的活跃原型贡献 Gate 2，故维持 `sigmoid_sum` 主方案。

## 3. 本地验证与复现命令

```bash
# 1. 本地 CPU 单元测试与回归测试（13/13 OK）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s group_work/E_improvement/uniimb_mp/tests -v

# 2. 零 GPU 静态历史归档与合成同号审计
PYTHONDONTWRITEBYTECODE=1 python3 group_work/E_improvement/uniimb_mp/audit_reproduction.py

# 3. 若本地包含 runs/ 原始归档，可一键重绘 6 张 300 DPI 最终图表
PYTHONDONTWRITEBYTECODE=1 python3 group_work/E_improvement/uniimb_mp/build_final_deliverables.py
```

- **本地 CPU 验证**：13/13 单元与回归测试全部通过；6 张 300 DPI 图表已生成并人工逐张核验无遮挡。
- **GPU 实验验证**：Stages 1–5 全部类别不平衡（PROTEINS / `MUTAG` / `PTC_MR`）、拓扑不平衡（PROTEINS 5-seed）、2×2 验证选模对照、40,000 批次受控同质性干预与 3-seed 归一化聚合筛查均已完成、经检查点哈希与零差异回放核验并归档至本地 `runs/`。
