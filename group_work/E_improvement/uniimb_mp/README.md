# UniImb-MP：持久化原型与逐头负载均衡改进

本目录存放第五组岗位 E（`feat/improvement` 分支）针对 UniImb 动态平衡原型（DBP）模块的改进代码、单元测试、实验图表与报告。改动都放在 `group_work/E_improvement/uniimb_mp/` 内，没有修改仓库根目录的官方代码。

完整分析与全组主表对照见 [E_GROUP_FINAL_REPORT.md](E_GROUP_FINAL_REPORT.md)，工作日志见 [../E复现日志.md](../E复现日志.md)。

## 目录说明

| 文件或目录 | 作用 |
|---|---|
| `E_GROUP_FINAL_REPORT.md` | 岗位 E 改进实验报告与全组主表对照 |
| `balopt_mp.py` | 改进核心模块 `BalOptMP`（逐头偏置、滑动平均全局原型库、直通估计读取） |
| `dbp_mp.py` / `model_mp.py` | `DynamicBalancedPrototypeMP` 与 `UniImbMP` 封装及消融变体 |
| `splits_io.py` / `data_utils.py` | 固定数据划分读取、随机流隔离与 DataLoader 封装 |
| `run_class_experiment.py` | 类别不平衡训练与评测入口（含打乱验证选模与短尾批次处理） |
| `run_topology_experiment.py` | 拓扑不平衡训练与评测入口（复用官方拓扑划分并支持打乱测试） |
| `eval_stability.py` | 推理稳定性评测（20 次重排、换同批邻居、多批量含单图、重复一致率与热力图） |
| `eval_homophily_intervention.py` | 调节同批同类图比例的 40,000 批次对照脚本 |
| `stage5_eval.py` / `stage5_metrics.py` / `stage5_summary.py` | 检查点回放、20 次打乱、关掉原型分支（`beta=-1e9`）与 Wilcoxon 检验脚本 |
| `audit_reproduction.py` / `analyze_stage1.py` / `analyze_stage2.py` / `aggregate_and_plot.py` | 源码核查与实验统计脚本 |
| `build_final_deliverables.py` | 生成 `figures/` 下 6 张彩色实验图的脚本 |
| `run_full_table23_audit.py` | 论文表 2 / 表 3 全数据集 20 种子顺序与打乱对比批量评测脚本 |
| `tests/test_uniimb_mp.py` | CPU 单元测试与回归测试（15 项） |
| `artifacts/local_audit_report.json` | 源码静态核查输出 |
| `figures/` | 实验对比图（`fig1`–`fig6`） |
| `runs/`（已排除出 Git） | 原始训练日志、权重和汇总数据，保留在本地备查 |

## 主要结果

1. **逐头负载均衡**：将全局偏置拆分为 $H \times K$ 逐头独立偏置，按单头频率对照 $1/K$ 更新。在 PROTEINS 类别/拓扑、`MUTAG` 和 `PTC_MR` 四个场景中，整轮同向减分轮次占比从 33.7%–75.0% 降至 0.0%，未激活原型空位减少 49%–68%。
2. **固定原型库与单图推理**：训练期用指数滑动平均维护全局原型库、前向借直通估计读取、反向经批原型传梯度，评估期只读冻结库并关闭扰动。四个场景 20 次打乱测试中预测变化率均为 0.00%，单图（`bs=1`）全部正常推理。
3. **批次依赖与打乱对照**：在 PROTEINS 20 个种子上，同批同类图从 0 增至 31 张时对照 A（关闭评估扰动、真实尾批）准确率上升 12.46 个百分点，`UniImb-MP` 稳定在 70.19%；验证集和测试集同时打乱后，对照 A 的 Macro-F1 下降 5.71 个百分点至 61.03%，与 `UniImb-MP`（61.34%）水平接近（$p = 0.812$），但较保留评估扰动与官方顺序的早期基线（68.12%）低 6.77 个百分点。
4. **原型分支检验**：在 PROTEINS 类别 20 个种子上屏蔽原型分支后，主方案 Macro-F1 下降 1.07 个百分点（$p = 0.020$），其余三个场景变化不显著；Softmax 或均值归一化聚合会明显削弱原型输出，因此沿用原版 `sigmoid_sum`。

## 本地验证命令

```bash
# 运行 15 项本地 CPU 单元测试
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s group_work/E_improvement/uniimb_mp/tests -v

# 运行源码与基线静态核查
PYTHONDONTWRITEBYTECODE=1 python3 group_work/E_improvement/uniimb_mp/audit_reproduction.py
```

## AI 工具使用说明

本目录的源码梳理、方案与实验设计讨论、脚本编写与 GPU 运行调试、结果核对、图表绘制及文档整理使用了 Antigravity 与 Codex 两款 AI 工具辅助，实验结果均来自实际运行记录。
