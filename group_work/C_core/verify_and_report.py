"""Verify completed C experiments and generate the Chinese result overview."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = {"PROTEINS":1113, "DD":1178, "NCI1":4110, "REDDIT-BINARY":2000, "COLLAB":5000, "IMDB-MULTI":1500}
SCENARIOS = {"E01":"类别不平衡（表 2）", "E02":"拓扑不平衡（表 3）", "E03":"混合不平衡（图 3）"}
METHODS = {"E01":("UniImb","GIN","GIN-up"), "E02":("UniImb","GIN"), "E03":("UniImb","GIN","GIN-up")}

def metric(row, name):
    return f"{float(row[name+'_mean']):.2f} ± {float(row[name+'_std']):.2f}"

def paper_metric(row, name):
    value = f"{float(row['paper_'+name+'_mean']):.2f}"
    std = row.get("paper_"+name+"_std")
    return value+(f" ± {float(std):.2f}" if std else "")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=50)
    parser.add_argument("--seed-count",type=int,default=3)
    args=parser.parse_args()
    if args.seed_count < 1:
        parser.error("seed-count must be positive")
    run_root=ROOT/"runs"/f"epochs_{args.epochs}"
    counts=Counter()
    for name,total in DATASETS.items():
        base=run_root if name=="PROTEINS" else run_root/name
        for scenario,methods in METHODS.items():
            for seed in range(1,args.seed_count+1):
                reference=None
                for method in methods:
                    folder=base/scenario/method/f"seed_{seed}"
                    result=json.loads((folder/"result.json").read_text(encoding="utf-8"))
                    config=json.loads((folder/"config.json").read_text(encoding="utf-8"))
                    split=json.loads((folder/"split.json").read_text(encoding="utf-8"))
                    assert (result["dataset"],result["scenario"],result["method"],result["seed"])==(name,scenario,method,seed), folder
                    assert result["max_epochs"]==config["epochs"]==args.epochs, folder
                    assert 1<=result["best_epoch"]<=result["stop_epoch"]<=args.epochs, folder
                    assert all(math.isfinite(result[m]) and 0<=result[m]<=1 for m in ("macro_f1","micro_f1")), folder
                    with (folder/"epochs.csv").open() as stream:
                        epochs=list(csv.DictReader(stream))
                    assert len(epochs)==result["stop_epoch"],folder
                    indices=[split[k]["indices"] for k in ("train","validation","test")]
                    assert sorted(sum(indices,[]))==list(range(total)),folder
                    assert all(min(split[k]["class_counts"])>0 for k in ("train","validation","test")),folder
                    if reference is None:
                        reference=split
                    else:
                        assert reference==split,folder
                    counts[name]+=1
    assert all(counts[name]==8*args.seed_count for name in DATASETS)
    with (run_root/"all_datasets"/"summary.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==48 and all(int(r["n"])==args.seed_count for r in rows)
    by={(r["dataset"],r["scenario"],r["method"]):r for r in rows}
    lines=[f"# UniImb 成员 C 六数据集核心实验结果（{args.epochs} 轮上限）","",
           f"在 Windows RTX 4060 Laptop 8GB 上完成 6 个数据集、3 类不平衡场景、8 种配置组合（每数据集）、{args.seed_count} 个随机种子、合计 {sum(counts.values())} 次有效训练。每次训练最多 {args.epochs} 轮。Macro-F1、Micro-F1 均报告百分比和总体标准差（ddof=0），与官方统计方式一致。原论文采用 20 次运行，官方入口默认 1000 轮。","",
           "下列表格直接对应原论文表 2、表 3、图 3。图 3 原文只提供均值。差值为本机均值减去原论文均值，单位为百分点。",""]
    for s,title in SCENARIOS.items():
        lines += ["## "+s+" "+title,"","| 数据集 | 本地 Macro-F1 | 原文 Macro-F1 | 差值 | 本地 Micro-F1 | 原文 Micro-F1 | 差值 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for d in DATASETS:
            r=by[d,s,"UniImb"]
            lines.append(f"| {d} | {metric(r,'macro')} | {paper_metric(r,'macro')} | {float(r['delta_macro_pp']):+.2f} | {metric(r,'micro')} | {paper_metric(r,'micro')} | {float(r['delta_micro_pp']):+.2f} |")
        lines.append("")
        lines += ["本地对照实验 Macro-F1 / Micro-F1（均值±标准差）","",
                  "| 数据集 | GIN | GIN-up | UniImb |","|---|---:|---:|---:|"]
        for d in DATASETS:
            def both(method):
                r=by.get((d,s,method))
                return f"{metric(r,'macro')} / {metric(r,'micro')}" if r else "—"
            lines.append(f"| {d} | {both('GIN')} | {both('GIN-up')} | {both('UniImb')} |")
        lines.append("")
    uni=[r for r in rows if r["method"]=="UniImb"]
    better=sum(float(r["macro_mean"])>max(float(by[r["dataset"],r["scenario"],m]["macro_mean"]) for m in METHODS[r["scenario"]] if m!="UniImb") for r in uni)
    closest=sorted(uni,key=lambda r:abs(float(r["delta_macro_pp"])))[:3]
    worst=sorted(uni,key=lambda r:float(r["delta_macro_pp"]))[:3]
    lines += ["## 结果分析","",
              f"- 18 个数据集/场景组合中，UniImb 的 Macro-F1 在 {better} 个组合中高于所有本地对应对照方法。",
              "- Macro-F1 最接近原论文的组合："+ "、".join(f"{r['dataset']} {r['scenario']}（{float(r['delta_macro_pp']):+.2f} 个百分点）" for r in closest)+"。",
              "- Macro-F1 降幅较大的组合："+ "、".join(f"{r['dataset']} {r['scenario']}（{float(r['delta_macro_pp']):+.2f} 个百分点）" for r in worst)+"。",
              f"- {args.epochs} 轮与 {args.seed_count} 种子是课程规模设置，原文 20 次运行与默认 1000 轮配置具有不同统计基础。原文没有发布逐样本索引，因此重新划分也可能影响结果。",
              "- D&D E01 将不可行的官方二分类配额反向，使训练与验证仍保持 9:1，同时测试集两类均存在。该场景与论文对照需考虑划分方向不同。",
              "- NCI1、D&D 和 REDDIT-BINARY 对官方逐图扰动执行批量化，保持概率分布与掩码方式，随机数调用顺序不同。COLLAB 32 维随机游走编码采用数学等价的对称矩阵谱分解。其他具体实现与参数差异见 README。",
              "- GIN 和 GIN-up 是本地实现的五层 GIN 基线。UniImb 对 E01/E03 的验证集也采用官方上采样流程，基线使用原验证集，这一选择可能影响最佳轮选择。",
              "",
              "## 结果图与记录","",
              f"![六数据集结果对照](runs/epochs_{args.epochs}/all_datasets/core_results.png)","",
              f"[主模型与论文均值对照](runs/epochs_{args.epochs}/all_datasets/uniimb_paper_comparison.png)","",
              f"- runs/epochs_{args.epochs}/all_datasets/summary.csv 包含全部 48 组配置汇总。",
              f"- runs/epochs_{args.epochs}/all_datasets/per_seed.csv 包含 {sum(counts.values())} 次训练原始结果。",
              "- 每个种子文件夹保留 config.json、split.json、epochs.csv、result.json。",
              "- 已验证全部结果的种子与配置一致性、指标有效范围、轮次记录数量、数据划分完整互斥、同场景同种子不同方法共用索引。"]
    if args.seed_count == 3:
        filename = "C六数据集实验结果说明.md" if args.epochs==50 else f"C六数据集{args.epochs}轮实验结果说明.md"
    else:
        filename = f"C六数据集{args.epochs}轮{args.seed_count}种子实验结果说明.md"
    (ROOT/filename).write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    print("Verified", dict(counts), "total",sum(counts.values()))

if __name__=="__main__":
    main()
