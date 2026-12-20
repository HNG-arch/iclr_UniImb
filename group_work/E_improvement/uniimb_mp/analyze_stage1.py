"""Summarize Stage 1 diagnostic training runs and 3-column stability benchmarks.

Reads:
  <stage1_dir>/baseline/{runs.jsonl, epochs.jsonl, seeds.csv}
  <stage1_dir>/stability_col1_original.json
  <stage1_dir>/stability_col2_original_clean.json
  <stage1_dir>/stability_col3_frozen_posthoc.json
And emits a clean Markdown report + strict JSON summary for Stage 2 decision-making.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.data_utils import strict_json_dumps


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_stability_column(entries: List[dict]) -> Dict[str, object]:
    n = len(entries)
    off_macros = [e["test_1_permutation"]["official_order_macro_f1"] * 100.0 for e in entries]
    off_micros = [e["test_1_permutation"]["official_order_micro_f1"] * 100.0 for e in entries]
    perm_means = [e["test_1_permutation"]["perm_macro_mean"] * 100.0 for e in entries]
    perm_stds = [e["test_1_permutation"]["perm_macro_std"] * 100.0 for e in entries]
    perm_ranges = [e["test_1_permutation"]["perm_macro_range"] * 100.0 for e in entries]
    off_minus_perm = [e["test_1_permutation"]["official_minus_perm_macro"] * 100.0 for e in entries]
    perm_flip = [e["test_1_permutation"]["sample_any_flip_rate"] * 100.0 for e in entries]

    ctx_max = [e["test_2_context_swap"]["max_prob_shift"] for e in entries]
    ctx_mean = [e["test_2_context_swap"]["mean_prob_shift"] for e in entries]
    ctx_flip = [e["test_2_context_swap"]["target_flip_rate"] * 100.0 for e in entries]

    full_runnable_counts = [
        sum(1 for v in e["test_3a_batch_size_full_unpadded"]["results"].values() if v["runnable"])
        for e in entries
    ]
    div_runnable_counts = [
        sum(1 for v in e["test_3b_batch_size_divisible_subset"]["results"].values() if v["runnable"])
        for e in entries
    ]
    bs16_vs_anchor = [
        e["test_3b_batch_size_divisible_subset"]["results"]["16"].get("max_prob_diff_vs_anchor")
        for e in entries
        if e["test_3b_batch_size_divisible_subset"]["results"].get("16", {}).get("runnable")
    ]
    bs64_vs_anchor = [
        e["test_3b_batch_size_divisible_subset"]["results"]["64"].get("max_prob_diff_vs_anchor")
        for e in entries
        if e["test_3b_batch_size_divisible_subset"]["results"].get("64", {}).get("runnable")
    ]

    rep_agree = [e["test_4_repeat_100"]["all_repeats_consistent_graph_rate"] * 100.0 for e in entries]
    rep_max_range = [e["test_4_repeat_100"]["max_prob_range_across_repeats"] for e in entries]

    eval_ratio = [e["test_1_permutation"]["official_order_eval_diag"]["eval_proto_to_x_norm_ratio_mean"] for e in entries]
    eval_vnorm = [e["test_1_permutation"]["official_order_eval_diag"]["eval_v_proto_norm_mean"] for e in entries]
    beta_means = [float(np.mean(e["balopt_weights"]["sigmoid_beta"])) for e in entries]

    return {
        "control_label": entries[0].get("control_label", "unknown"),
        "num_seeds": n,
        "official_macro_mean_pct": float(np.mean(off_macros)),
        "official_micro_mean_pct": float(np.mean(off_micros)),
        "perm_macro_mean_pct": float(np.mean(perm_means)),
        "perm_macro_std_mean_pp": float(np.mean(perm_stds)),
        "perm_macro_range_mean_pp": float(np.mean(perm_ranges)),
        "perm_macro_range_max_pp": float(np.max(perm_ranges)),
        "official_minus_perm_macro_mean_pp": float(np.mean(off_minus_perm)),
        "perm_sample_any_flip_mean_pct": float(np.mean(perm_flip)),
        "ctx_max_prob_shift_mean": float(np.mean(ctx_max)),
        "ctx_max_prob_shift_max": float(np.max(ctx_max)),
        "ctx_mean_prob_shift_mean": float(np.mean(ctx_mean)),
        "ctx_target_flip_mean_pct": float(np.mean(ctx_flip)),
        "bs_full_513_runnable_of_5": sorted(set(full_runnable_counts)),
        "bs_div_512_runnable_of_5": sorted(set(div_runnable_counts)),
        "bs_div_512_bs16_max_prob_diff_mean": float(np.mean(bs16_vs_anchor)) if bs16_vs_anchor else None,
        "bs_div_512_bs64_max_prob_diff_mean": float(np.mean(bs64_vs_anchor)) if bs64_vs_anchor else None,
        "repeat100_consistent_mean_pct": float(np.mean(rep_agree)),
        "repeat100_max_prob_range_max": float(np.max(rep_max_range)),
        "sigmoid_beta_mean": float(np.mean(beta_means)),
        "eval_proto_to_x_norm_ratio_mean": float(np.mean(eval_ratio)),
        "eval_v_proto_norm_mean": float(np.mean(eval_vnorm)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Stage 1 baseline diagnostics and 3-column stability results")
    parser.add_argument("--stage1_dir", type=Path, required=True)
    parser.add_argument(
        "--reference_csv",
        type=Path,
        default=REPO_ROOT / "group_work" / "E_improvement" / "proteins_reproduction" / "seeds.csv",
    )
    parser.add_argument("--output_md", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    s1 = Path(args.stage1_dir)
    runs = load_jsonl(s1 / "baseline" / "runs.jsonl")
    epochs = load_jsonl(s1 / "baseline" / "epochs.jsonl")

    ref_by_seed: Dict[int, dict] = {}
    if args.reference_csv.exists():
        with args.reference_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref_by_seed[int(row["seed"])] = row

    ep_by_seed: Dict[int, List[dict]] = collections.defaultdict(list)
    for row in epochs:
        ep_by_seed[int(row["seed"])].append(row)

    seed_summaries = []
    for r in runs:
        s = int(r["seed"])
        truth = r["truth"]
        pred = r["pred"]
        cm = collections.Counter(zip(truth, pred))
        rec0 = cm[0, 0] / max(cm[0, 0] + cm[0, 1], 1)
        rec1 = cm[1, 1] / max(cm[1, 0] + cm[1, 1], 1)
        ref = ref_by_seed.get(s)
        seed_summaries.append(
            {
                "seed": s,
                "best_epoch": r["best_epoch"],
                "stop_epoch": r["stop_epoch"],
                "val_loss": r["val_loss"],
                "macro_f1_pct": r["macro"] * 100.0,
                "micro_f1_pct": r["micro"] * 100.0,
                "ref_macro_f1_pct": float(ref["macro_f1"]) * 100.0 if ref else None,
                "ref_best_epoch": int(ref["best_epoch"]) if ref else None,
                "class0_recall_pct": rec0 * 100.0,
                "class1_recall_pct": rec1 * 100.0,
                "same_sign_epochs": r["same_sign_epochs"],
                "same_sign_ratio_pct": r["same_sign_ratio"] * 100.0,
                "global_entropy_best": r["best_diag"]["activation"]["global_entropy_norm"],
                "per_head_entropy_mean_best": r["best_diag"]["activation"]["per_head_entropy_mean"],
                "per_head_entropy_min_best": r["best_diag"]["activation"]["per_head_entropy_min"],
                "inactive_global_best": r["best_diag"]["activation"]["inactive_prototypes_global"],
                "sigmoid_beta_mean_best": float(np.mean(r["best_diag"]["train_balopt"]["sigmoid_beta"])),
                "train_proto_ratio_best": r["best_diag"]["train_balopt"]["train_proto_to_x_norm_ratio_mean"],
                "val_proto_ratio_best": r["best_diag"]["val_balopt"]["eval_proto_to_x_norm_ratio_mean"],
            }
        )

    col_files = [
        ("Original", s1 / "stability_col1_original.json"),
        ("Original-Clean", s1 / "stability_col2_original_clean.json"),
        ("Frozen-Posthoc", s1 / "stability_col3_frozen_posthoc.json"),
    ]
    col_summaries = {}
    for name, path in col_files:
        if path.exists():
            col_summaries[name] = summarize_stability_column(json.loads(path.read_text(encoding="utf-8")))

    report = {
        "stage1_dir": str(s1),
        "baseline_seeds": seed_summaries,
        "stability_columns": col_summaries,
    }

    lines = [
        "# Stage 1 Baseline Diagnostics & 3-Column Stability Summary",
        "",
        "## 1. Training & Load-Balancing Diagnostics (Official Baseline)",
        "",
        "| Seed | Best/Stop Ep | Macro-F1 (%) | Ref Macro (%) | C0/C1 Rec (%) | All-Same-Sign Ep (%) | Global / H-Min Ent | mean σ(β) | Train / Val Proto Ratio |",
        "|---:|:---:|---:|---:|:---:|---:|:---:|---:|:---:|",
    ]
    for x in seed_summaries:
        ref_m = f"{x['ref_macro_f1_pct']:.2f}" if x["ref_macro_f1_pct"] is not None else "—"
        lines.append(
            f"| {x['seed']} | {x['best_epoch']}/{x['stop_epoch']} | {x['macro_f1_pct']:.2f} | {ref_m} "
            f"| {x['class0_recall_pct']:.1f}/{x['class1_recall_pct']:.1f} "
            f"| {x['same_sign_epochs']}/{x['stop_epoch']} ({x['same_sign_ratio_pct']:.1f}%) "
            f"| {x['global_entropy_best']:.3f} / {x['per_head_entropy_min_best']:.3f} "
            f"| {x['sigmoid_beta_mean_best']:.4f} "
            f"| {x['train_proto_ratio_best']:.3f} / {x['val_proto_ratio_best']:.3f} |"
        )

    if col_summaries:
        cols = list(col_summaries.keys())
        lines.extend([
            "",
            "## 2. Shared-Checkpoint 3-Column Stability Comparison (Mean over 3 Seeds)",
            "",
            "| Metric | " + " | ".join(cols) + " |",
            "|---|" + "|".join(["---:"] * len(cols)) + "|",
        ])

        def _row(label: str, fn):
            lines.append("| " + label + " | " + " | ".join(fn(col_summaries[c]) for c in cols) + " |")

        _row("Official-Order Macro-F1 (%)", lambda d: f"{d['official_macro_mean_pct']:.2f}")
        _row("20-Perm Shuffled Macro-F1 (%)", lambda d: f"{d['perm_macro_mean_pct']:.2f}")
        _row("Official − Shuffled Macro (pp)", lambda d: f"{d['official_minus_perm_macro_mean_pp']:+.2f}")
        _row("20-Perm Macro Range (pp, mean / max)", lambda d: f"{d['perm_macro_range_mean_pp']:.2f} / {d['perm_macro_range_max_pp']:.2f}")
        _row("20-Perm Sample Flip Rate (%)", lambda d: f"{d['perm_sample_any_flip_mean_pct']:.2f}")
        _row("Context Swap Max Prob Shift (mean / max)", lambda d: f"{d['ctx_max_prob_shift_mean']:.5f} / {d['ctx_max_prob_shift_max']:.5f}")
        _row("Context Swap Target Flip Rate (%)", lambda d: f"{d['ctx_target_flip_mean_pct']:.2f}")
        _row("Full 513 Unpadded Runnable (/5)", lambda d: ",".join(str(x) for x in d["bs_full_513_runnable_of_5"]))
        _row("Divisible 512 Unpadded Runnable (/5)", lambda d: ",".join(str(x) for x in d["bs_div_512_runnable_of_5"]))
        _row("512 bs=16 vs Anchor Max Prob Diff", lambda d: "N/A" if d["bs_div_512_bs16_max_prob_diff_mean"] is None else f"{d['bs_div_512_bs16_max_prob_diff_mean']:.5f}")
        _row("100x Repeat Consistent Graph Rate (%)", lambda d: f"{d['repeat100_consistent_mean_pct']:.2f}")
        _row("Eval Proto/x Norm Ratio", lambda d: f"{d['eval_proto_to_x_norm_ratio_mean']:.4f}")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(strict_json_dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
