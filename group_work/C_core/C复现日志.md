# 附录 C 复现日志

成员 C，GitHub 账号 Sunny060130。日期按本机结果文件完成时间归档。用时为当日完成的训练记录中 `seconds` 字段的累计值，包含训练与评估。并发任务可能重叠，个人阅读、开发及报告整理时间未计入。跨日训练按完成日计入。

| 日期 | 成员 | 工作内容 | 用时 | 遇到的问题 | 解决方法 | 产出 |
|---|---|---|---:|---|---|---|
| 2026-12-18 | C | Windows 环境适配，完成 50 轮 144 次、200 轮 144 次及 1000 轮 2 次 | 4.49 小时 | D&D E01 原配额耗尽一类，COLLAB 预处理内存占用高 | 反转类别配额，保留两类测试样本。用对称矩阵谱分解计算随机游走编码 | [运行入口](run_core.py) [首批提交](https://github.com/HNG-arch/iclr_UniImb/commit/b5b9288) [200 轮提交](https://github.com/HNG-arch/iclr_UniImb/commit/649d016) |
| 2026-12-19 | C | 200 轮新增 240 次，1000 轮新增 80 次，覆盖 18 组主模型 | 17.23 小时 | 三个种子的结果波动较大，长训练占用单卡 | 200 轮补到 8 个种子，分批调度长训练，按已完成结果续跑 | [八种子报告](C六数据集200轮8种子实验结果说明.md) [调度脚本](schedule_core.py) |
| 2026-12-20 | C | 新增 111 次 1000 轮主模型训练，累计 193 次 | 10.47 小时 | 时间预算结束时 5 组缺第 11 个种子 | 完成当前种子后暂停，保留完成标记，核验前 8 个种子的划分 | [阶段提交](https://github.com/HNG-arch/iclr_UniImb/commit/eb2df17) [预算对照](runs/epochs_1000/all_datasets/paired_200_1000.csv) |
| 2026-12-24 | C | 补齐 5 次主模型训练，三个 E03 场景增加 27 次，试跑 30 次基线 | 3.45 小时 | D&D E03 低分原因难以从均值判断，单种子基线容易与多种子均值混用 | 新增混淆矩阵和预测计数，基线仅与种子 1 的主模型比较 | [调度日志](runs/epochs_1000/scheduler/followup_pilot.log) [结果表](UniImb_核心实验结果.xlsx) [核验代码](verify_1000.py) |

累计 783 次正式训练，记录耗时 35.64 小时。早期 3 轮功能短测另存于 `runs/epochs_3`。按各预算查看[50 轮](runs/epochs_50/all_datasets/per_seed.csv)、[200 轮](runs/epochs_200/all_datasets/per_seed.csv)和[1000 轮](runs/epochs_1000/all_datasets/per_seed.csv)的逐次耗时。

个人提交记录见 [exp/core 的 C 成员目录](https://github.com/HNG-arch/iclr_UniImb/commits/exp/core/group_work/C_core)。实验调度、代码调整、运行核验及材料整理使用 Codex 辅助，具体范围见[第 3 章](C第3章核心实验.md)。
