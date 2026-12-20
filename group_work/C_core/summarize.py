"""Aggregate only completed result.json files and create reproducible plots."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--all", action="store_true", help="Aggregate all data sets")
    ns = parser.parse_args()
    folder = ROOT / "runs" / f"epochs_{ns.epochs}"
    if ns.all:
        paths = list(folder.glob("*/*/*/result.json")) + list(folder.glob("*/*/*/*/result.json"))
        folder = folder / "all_datasets"
        folder.mkdir(exist_ok=True)
    else:
        if ns.dataset != "PROTEINS":
            folder = folder / ns.dataset
        paths = list(folder.glob("*/*/*/result.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(paths)]
    if not records:
        raise SystemExit("No completed training runs")
    with (ROOT/"paper_reference.csv").open(encoding="utf-8-sig") as f:
        refs = {(r["dataset"],r["scenario"]):r for r in csv.DictReader(f)}
    with (folder/"per_seed.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    summary = []
    combinations = sorted({(r["dataset"],r["scenario"],r["method"]) for r in records})
    for dataset, scenario, method in combinations:
        group = [r for r in records if (r["dataset"],r["scenario"],r["method"]) == (dataset,scenario,method)]
        row = {"dataset":dataset, "scenario":scenario, "method":method, "n":len(group), "epochs":ns.epochs}
        for name in ("macro","micro"):
            values = [100*r[f"{name}_f1"] for r in group]
            row[f"{name}_mean"] = statistics.mean(values)
            row[f"{name}_std"] = statistics.pstdev(values) if len(values)>1 else ""
            if method=="UniImb" and (dataset,scenario) in refs:
                reference = refs[dataset,scenario]
                row[f"paper_{name}_mean"] = float(reference[f"paper_{name}_mean"])
                paper_std = reference[f"paper_{name}_std"]
                row[f"paper_{name}_std"] = float(paper_std) if paper_std else ""
                row[f"delta_{name}_pp"] = row[f"{name}_mean"]-row[f"paper_{name}_mean"]
        row["mean_seconds"] = statistics.mean([r["seconds"] for r in group])
        summary.append(row)
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with (folder/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)
    dataset_names = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(len(dataset_names), 2, figsize=(10,4*len(dataset_names)), squeeze=False, layout="constrained")
    for dataset, panel in zip(dataset_names, axes):
        rows = [r for r in summary if r["dataset"]==dataset]
        for ax, metric in zip(panel,("macro","micro")):
            for j,r in enumerate(rows):
                err=r[f"{metric}_std"] or 0
                ax.bar(j,r[f"{metric}_mean"],yerr=err,color="#356a93" if r["method"]=="UniImb" else "#9ca6ae",capsize=3)
                if r["method"]=="UniImb" and f"paper_{metric}_mean" in r:
                    ax.scatter(j,r[f"paper_{metric}_mean"],color="#de7830",marker="D",zorder=5)
            ax.set_xticks(range(len(rows)),[r["scenario"]+"\n"+r["method"]+"\n(n="+str(r["n"])+")" for r in rows],fontsize=8)
            ax.set_ylabel(metric.title()+"-F1 (%)")
            ax.set_title(dataset)
            ax.set_ylim(0,100); ax.grid(axis="y",alpha=.25)
    fig.suptitle(f"{ns.epochs}-epoch budget | diamond = paper mean")
    fig.savefig(folder/"core_results.png",dpi=180)
    plt.close(fig)
    if ns.all:
        models = {(r["dataset"],r["scenario"]):r for r in summary if r["method"]=="UniImb"}
        fig, axes = plt.subplots(2,3,figsize=(14,7),layout="constrained",sharey=True)
        x = list(range(len(dataset_names)))
        labels = ["REDDIT-B" if d=="REDDIT-BINARY" else d for d in dataset_names]
        for column, scenario in enumerate(("E01","E02","E03")):
            for row, metric in enumerate(("macro","micro")):
                ax = axes[row,column]
                local = [models.get((d,scenario),{}) for d in dataset_names]
                actual = [r.get(f"{metric}_mean",float("nan")) for r in local]
                error = [r.get(f"{metric}_std",0) or 0 for r in local]
                paper = [r.get(f"paper_{metric}_mean",float("nan")) for r in local]
                ax.bar([i-.18 for i in x],actual,.36,yerr=error,capsize=3,color="#356a93",label="Local UniImb")
                ax.bar([i+.18 for i in x],paper,.36,color="#de7830",alpha=.8,label="Paper UniImb")
                ax.set_xticks(x,labels,rotation=28,ha="right")
                ax.set_ylim(0,100); ax.grid(axis="y",alpha=.2)
                ax.set_title(f"{scenario} | {metric.title()}-F1")
                if column==0: ax.set_ylabel("F1 (%)")
                if row==0 and column==2: ax.legend(loc="upper right",fontsize=8)
        seed_counts = [r["n"] for r in models.values()]
        seed_range = (f"{min(seed_counts)}–{max(seed_counts)} seeds" if len(set(seed_counts)) > 1
                      else f"{seed_counts[0]} seeds" if seed_counts else "no UniImb results")
        fig.suptitle(f"UniImb: {len(dataset_names)} datasets, {ns.epochs}-epoch budget, {seed_range}")
        fig.savefig(folder/"uniimb_paper_comparison.png",dpi=200)
        plt.close(fig)
    print(folder/"summary.csv")

if __name__=="__main__":
    main()
