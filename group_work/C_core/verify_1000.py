"""Check the submitted mixed-seed experiment matrix and rebuild the C result table."""
import csv
import json
import math
from statistics import mean, pstdev

from schedule_core import result_path
from verify_and_report import ROOT, DATASETS, METHODS, SCENARIOS, metric, paper_metric


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    runs = ROOT / "runs"
    budget = runs / "epochs_1000"
    folder = budget / "all_datasets"
    rows = read_csv(folder / "summary.csv")
    summary = {(r["dataset"], r["scenario"], r["method"]): r for r in rows}
    records = read_csv(folder / "per_seed.csv")
    raw = {(r["dataset"], r["scenario"], r["method"], int(r["seed"])): r for r in records}
    paper = {(r["dataset"], r["scenario"]): r for r in read_csv(ROOT / "paper_reference.csv")}
    assert len(rows) == len(summary) == 48
    assert len(records) == len(raw) == 255
    checked = set()
    confusion_count = 0
    for dataset, size in DATASETS.items():
        for scenario, methods in METHODS.items():
            for method in methods:
                key = (dataset, scenario, method)
                row = summary[key]
                n = 20 if scenario == "E03" and dataset in ("DD", "COLLAB", "IMDB-MULTI") else 11
                if method != "UniImb":
                    n = 1
                assert int(row["n"]) == n
                samples = []
                for seed in range(1, n + 1):
                    path = result_path(budget, *key, seed)
                    result = load(path)
                    config = load(path.with_name("config.json"))
                    split = load(path.with_name("split.json"))
                    for item in (config, result):
                        assert tuple(item[k] for k in ("dataset", "scenario", "method", "seed")) == (*key, seed), path
                    assert result["max_epochs"] == config["epochs"] == 1000
                    assert result["seconds"] > 0 and math.isfinite(result["seconds"])
                    assert 1 <= result["best_epoch"] <= result["stop_epoch"] <= 1000
                    trace = read_csv(path.with_name("epochs.csv"))
                    assert len(trace) == result["stop_epoch"]
                    assert int(trace[-1]["best_epoch"]) == result["best_epoch"]
                    assert all(math.isfinite(result[k]) and 0 <= result[k] <= 1 for k in ("macro_f1", "micro_f1"))
                    parts = [split[k] for k in ("train", "validation", "test")]
                    assert sorted(i for part in parts for i in part["indices"]) == list(range(size))
                    assert all(min(p["class_counts"]) > 0 and sum(p["class_counts"]) == len(p["indices"]) for p in parts)
                    reference = result_path(budget, dataset, scenario, "UniImb", seed)
                    assert split == load(reference.with_name("split.json")), path
                    if seed <= 8:
                        short = result_path(runs / "epochs_200", *key, seed)
                        assert split == load(short.with_name("split.json")), path
                    diagnostic = path.with_name("confusion.json")
                    if diagnostic.exists():
                        assert method == "UniImb" and scenario == "E03"
                        diag = load(diagnostic)
                        matrix = diag["matrix"]
                        assert diag["best_epoch"] == result["best_epoch"]
                        assert [sum(line) for line in matrix] == split["test"]["class_counts"]
                        assert [sum(col) for col in zip(*matrix)] == diag["predicted_counts"]
                        assert math.isclose(sum(line[i] for i, line in enumerate(matrix)) / sum(diag["predicted_counts"]), result["micro_f1"])
                        confusion_count += 1
                    record = raw[*key, seed]
                    for k in ("macro_f1", "micro_f1", "seconds", "stop_epoch", "best_epoch"):
                        assert float(record[k]) == result[k], path
                    checked.add(path)
                    samples.append(result)
                for name in ("macro", "micro"):
                    values = [100 * x[name + "_f1"] for x in samples]
                    assert math.isclose(mean(values), float(row[name + "_mean"]))
                    if n > 1:
                        assert math.isclose(pstdev(values), float(row[name + "_std"]))
                    if method == "UniImb":
                        ref = float(paper[dataset, scenario]["paper_" + name + "_mean"])
                        assert ref == float(row["paper_" + name + "_mean"])
                        assert math.isclose(mean(values) - ref, float(row["delta_" + name + "_pp"]))
    assert checked == set(budget.glob("**/result.json"))
    assert confusion_count == 29
    print(f"Verified {len(checked)} runs, {len(rows)} configurations, {confusion_count} confusion matrices.")
    return summary


def write_report(summary):
    lines = [
        "# C 核心实验复现结果（2026-12-24）", "",
        "在 RTX 4060 Laptop 8 GB 上完成 225 次 UniImb 训练和 30 次基线试跑。训练上限为 1000 轮，按验证损失最低的轮次报告测试集结果。原论文每组重复 20 次。本地 3 组达到 20 次，其余主模型配置各 11 次。", "",
        "## 主模型与原文对照", "",
        "表 1 对应原论文表 2、表 3 和图 3。数值为百分比，标准差按总体标准差计算。差值为本地均值减去原文均值，单位为百分点。原论文图 3 仅列均值。", "",
        "| 数据集 | 场景 | 种子数 | 本地 Macro-F1 | 论文 Macro-F1 | 差值 | 本地 Micro-F1 | 论文 Micro-F1 | 差值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for scenario in SCENARIOS:
            row = summary[dataset, scenario, "UniImb"]
            fields = [dataset, scenario, row["n"]]
            for name in ("macro", "micro"):
                fields.extend([metric(row, name), paper_metric(row, name), f"{float(row['delta_' + name + '_pp']):+.2f}"])
            lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "![图 1 六个数据集的主模型与论文均值对比](runs/epochs_1000/all_datasets/uniimb_paper_comparison.png)", "",
              "图 1 中的误差线表示本地总体标准差。各组重复次数见表 1。", "",
              "## 基线试跑", "",
              "表 2 使用同一划分、种子 1 和 1000 轮上限。每格依次给出 Macro-F1 和 Micro-F1（%）。E02 只设置 GIN 基线。", "",
              "| 数据集 | 场景 | UniImb | GIN | GIN-up |", "|---|---|---:|---:|---:|"]
    raw = read_csv(ROOT / "runs/epochs_1000/all_datasets/per_seed.csv")
    seed_one = {(r["dataset"], r["scenario"], r["method"]): r for r in raw if int(r["seed"]) == 1}
    for dataset in DATASETS:
        for scenario in SCENARIOS:
            cells = [dataset, scenario]
            for method in ("UniImb", "GIN", "GIN-up"):
                row = seed_one.get((dataset, scenario, method))
                cells.append(" / ".join(f"{100 * float(row[k]):.2f}" for k in ("macro_f1", "micro_f1")) if row else "—")
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 复现记录", "",
              "已核验 255 次训练的配置、逐轮记录、样本划分和指标，以及 29 份混淆矩阵。同一场景同一种子的不同方法共用原始索引。前 8 个种子的 144 次主模型实验与 200 轮版本逐样本匹配。", "",
              "- [原始数据与程序说明](README.md)",
              "- [逐次结果](runs/epochs_1000/all_datasets/per_seed.csv)",
              "- [48 组统计数据](runs/epochs_1000/all_datasets/summary.csv)",
              "- [200 与 1000 轮同种子对照](runs/epochs_1000/all_datasets/paired_200_1000.csv)",
              "- [报告第 3 章与差异分析](C第3章核心实验.md)"]
    (ROOT / "C六数据集1000轮主模型实验结果说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_report(verify())
