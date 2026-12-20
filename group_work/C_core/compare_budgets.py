"""Verify and compare the targeted 200-epoch runs with the 50-epoch runs."""
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DATASETS = ["PROTEINS", "DD", "NCI1", "REDDIT-BINARY", "COLLAB", "IMDB-MULTI"]
SCENARIOS = ["E01", "E02", "E03"]
TARGETS = [(dataset, scenario) for scenario in SCENARIOS for dataset in DATASETS]

def read_csv(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def run_path(budget, dataset, scenario, method, seed):
    base = RUNS / f"epochs_{budget}"
    if dataset != "PROTEINS":
        base = base / dataset
    return base / scenario / method / f"seed_{seed}"

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def main():
    data = {budget: {(r["dataset"],r["scenario"],r["method"]): r
            for r in read_csv(RUNS/f"epochs_{budget}"/"all_datasets"/"summary.csv")}
            for budget in (50,200)}
    comparison=[]
    total=0
    for dataset, scenario in TARGETS:
        methods=["UniImb","GIN"]+(["GIN-up"] if scenario!="E02" else [])
        for method in methods:
            stopped=[]
            paired={50:[],200:[]}
            for seed in (1,2,3):
                old=run_path(50,dataset,scenario,method,seed)
                new=run_path(200,dataset,scenario,method,seed)
                result=load(new/"result.json")
                assert result["seed"]==seed and result["dataset"]==dataset and result["scenario"]==scenario
                assert result["method"]==method and result["max_epochs"]==200
                assert 1<=result["best_epoch"]<=result["stop_epoch"]<=200
                assert all(math.isfinite(result[m]) and 0<=result[m]<=1 for m in ("macro_f1","micro_f1"))
                assert load(old/"split.json")==load(new/"split.json"),f"Split changed: {new}"
                assert len(read_csv(new/"epochs.csv"))==result["stop_epoch"]
                stopped.append(result["stop_epoch"])
                paired[50].append(load(old/"result.json"))
                paired[200].append(result)
                total+=1
            row={"dataset":dataset,"scenario":scenario,"method":method,"n":3,
                 "mean_stop_epoch_200":statistics.mean(stopped)}
            for metric in ("macro","micro"):
                for budget in (50,200):
                    values=[100*item[f"{metric}_f1"] for item in paired[budget]]
                    row[f"{metric}_{budget}_mean"]=statistics.mean(values)
                    row[f"{metric}_{budget}_std"]=statistics.pstdev(values)
                row[f"{metric}_change_pp"]=row[f"{metric}_200_mean"]-row[f"{metric}_50_mean"]
                if method=="UniImb":
                    paper=float(data[50][dataset,scenario,method][f"paper_{metric}_mean"])
                    row[f"{metric}_paper"]=paper
                    row[f"{metric}_distance_200_pp"]=row[f"{metric}_200_mean"]-paper
            comparison.append(row)
    assert total==144
    folder=RUNS/"epochs_200"/"all_datasets"
    fields=list(dict.fromkeys(k for r in comparison for k in r))
    with (folder/"budget_comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(comparison)
    uni=[r for r in comparison if r["method"]=="UniImb"]
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained",sharey=True)
    x=range(len(DATASETS))
    for col,scenario in enumerate(SCENARIOS):
        group=[r for r in uni if r["scenario"]==scenario]
        for row,m in enumerate(("macro","micro")):
            ax=axes[row,col]
            ax.bar([i-.24 for i in x],[r[f"{m}_50_mean"] for r in group],.24,
                   yerr=[r[f"{m}_50_std"] for r in group],capsize=3,label="50 epochs",color="#8ca9bf")
            ax.bar(x,[r[f"{m}_200_mean"] for r in group],.24,
                   yerr=[r[f"{m}_200_std"] for r in group],capsize=3,label="200 epochs",color="#28618e")
            ax.bar([i+.24 for i in x],[r[f"{m}_paper"] for r in group],.24,
                   label="Paper",color="#df8a51")
            ax.set_xticks(list(x),["REDDIT-B" if r["dataset"]=="REDDIT-BINARY" else r["dataset"] for r in group],
                          rotation=25,ha="right",fontsize=9)
            ax.set_title(f"{scenario} | {m.title()}-F1")
            ax.set_ylim(0,100); ax.grid(axis="y",alpha=.25)
            if col==0:
                ax.set_ylabel("F1 (%)")
    axes[0,0].legend(loc="upper right",fontsize=8)
    fig.suptitle("Complete six-dataset training comparison | UniImb, 3 seeds")
    fig.savefig(folder/"budget_comparison.png",dpi=180)
    plt.close(fig)
    lines=["# C 成员 200 轮补充实验","",
           "在 RTX 4060 Laptop 8GB（CUDA）上，对六个数据集的全部三类不平衡场景进行补充训练。每个场景保持原有数据划分、模型与随机种子，训练轮数上限增加到 200，使用官方早停流程。共 144 次补充训练，含 UniImb 与本地 GIN / GIN-up（拓扑不平衡场景只使用 GIN）。","",
           "## UniImb 结果比较","","| 数据集 | 场景 | 50 轮 Macro-F1 | 200 轮 Macro-F1 | 论文 Macro-F1 | 50 轮 Micro-F1 | 200 轮 Micro-F1 | 论文 Micro-F1 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(row,metric,budget):
        return f"{row[f'{metric}_{budget}_mean']:.2f} ± {row[f'{metric}_{budget}_std']:.2f}"
    for r in uni:
        lines.append(f"| {r['dataset']} | {r['scenario']} | {fmt(r,'macro',50)} | {fmt(r,'macro',200)} | {r['macro_paper']:.2f} | {fmt(r,'micro',50)} | {fmt(r,'micro',200)} | {r['micro_paper']:.2f} |")
    lines+=["","![训练轮数对比](runs/epochs_200/all_datasets/budget_comparison.png)","","## 观察",""]
    lines.append(f"18 个数据集/场景组合中，{sum(r['macro_change_pp']>0 for r in uni)} 个场景的 Macro-F1 提高。")
    lines.append("")
    for r in uni:
        sign="提高" if r["macro_change_pp"]>=0 else "降低"
        lines.append(f"- {r['dataset']} {r['scenario']} 的 Macro-F1 {sign} {abs(r['macro_change_pp']):.2f} 个百分点，200 轮实际平均停止轮数为 {r['mean_stop_epoch_200']:.1f}。")
    dd_collapsed=True
    for seed in (1,2,3):
        path=run_path(200,"DD","E03","UniImb",seed)
        counts=load(path/"split.json")["test"]["class_counts"]
        result=load(path/"result.json")
        expected_micro=counts[1]/sum(counts)
        expected_macro=counts[1]/(sum(counts)+counts[1])
        dd_collapsed &= math.isclose(result["micro_f1"],expected_micro) and math.isclose(result["macro_f1"],expected_macro)
    if dd_collapsed:
        lines+=["",f"D&D E03 三个种子的指标均与始终预测类别 1 的情况精确一致。测试集类别 1 共 {counts[1]}/{sum(counts)} 个样本，说明延长训练仍未缓解该场景的退化。"]
    rare=load(run_path(200,"IMDB-MULTI","E03","UniImb",1)/"split.json")["train"]["class_counts"]
    lines+=["",f"IMDB-MULTI E03 的训练集各类别实际样本数为 {rare}。极少的尾类独立样本限制了模型可获得的类别信息，重复训练后仍需考虑少数类过拟合。","",
             "本轮对照使用相同的 3 个种子和数据划分，所有 144 次实验均验证过与 50 轮版索引一致。原文为 20 次重复，官方默认最大 1000 轮。结果应当作为延长训练的补充证据。","",
             "## 原始结果","","- runs/epochs_200/all_datasets/budget_comparison.csv 包含每个方法的 50、200 轮统计和相应变化。",
             "- runs/epochs_200/all_datasets/per_seed.csv 包含后续扩充实验，本对照使用其中种子 1–3 的 144 次记录。",
             "- 每次训练的配置、样本索引、逐轮验证日志与结果 JSON 保存在对应种子文件夹。"]
    (ROOT/"C成员200轮补充实验说明.md").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    print(f"Verified {total} additional runs and matching splits")

if __name__=="__main__":
    main()
