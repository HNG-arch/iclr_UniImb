"""Aggregate ablation results, run strict paired statistical tests, and render academic figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.data_utils import compute_code_digests, strict_json_dumps


def load_seeds_csv(path: Path) -> Dict[int, Dict[str, float]]:
    rows: Dict[int, Dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            rows[seed] = {
                "macro_f1": float(row["macro_f1"]) * 100.0,
                "micro_f1": float(row["micro_f1"]) * 100.0,
                "best_epoch": int(row["best_epoch"]),
                "stop_epoch": int(row["stop_epoch"]),
                "val_loss": float(row["val_loss"]),
            }
    return rows


def _finite_or_none(val: float) -> Optional[float]:
    return float(val) if math.isfinite(float(val)) else None


def paired_comparison(
    base_map: Dict[int, Dict[str, float]],
    cand_map: Dict[int, Dict[str, float]],
    metric: str,
    *,
    allow_subset: bool = False,
) -> Dict[str, object]:
    base_keys = set(base_map.keys())
    cand_keys = set(cand_map.keys())
    if not allow_subset and base_keys != cand_keys:
        raise ValueError(
            f"Paired comparison seed sets differ: baseline={sorted(base_keys)} vs candidate={sorted(cand_keys)}. "
            "Pass --allow_subset only for exploratory partial comparisons."
        )
    common = sorted(base_keys & cand_keys)
    if not common:
        raise ValueError("No overlapping seeds for paired comparison")

    b = np.array([base_map[s][metric] for s in common], dtype=np.float64)
    c = np.array([cand_map[s][metric] for s in common], dtype=np.float64)
    diff = c - b

    wins = int((diff > 1e-12).sum())
    ties = int((np.abs(diff) <= 1e-12).sum())
    losses = int((diff < -1e-12).sum())

    if len(common) >= 2 and np.std(diff, ddof=1) > 0:
        t_stat_raw, t_p_raw = stats.ttest_rel(c, b)
        t_stat, t_p = _finite_or_none(t_stat_raw), _finite_or_none(t_p_raw)
    else:
        t_stat, t_p = None, None

    if len(common) >= 5 and np.any(np.abs(diff) > 1e-12):
        w_stat_raw, w_p_raw = stats.wilcoxon(c, b, zero_method="wilcox")
        w_stat, w_p = _finite_or_none(w_stat_raw), _finite_or_none(w_p_raw)
    else:
        w_stat, w_p = None, None

    return {
        "n_seeds": len(common),
        "seeds": common,
        "exact_seed_match": base_keys == cand_keys,
        "base_mean": float(np.mean(b)),
        "base_std": float(np.std(b, ddof=0)),
        "cand_mean": float(np.mean(c)),
        "cand_std": float(np.std(c, ddof=0)),
        "mean_diff_pp": float(np.mean(diff)),
        "median_diff_pp": float(np.median(diff)),
        "wins_ties_losses": [wins, ties, losses],
        "paired_t_stat": t_stat,
        "paired_t_p": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
    }


def plot_activation_heatmaps(stability_json: Path, out_png: Path) -> None:
    """Plot side-by-side per-head prototype activation frequency heatmaps (grayscale academic style)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = json.loads(stability_json.read_text(encoding="utf-8"))
    if not entries:
        return

    n = len(entries)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 3.2), squeeze=False, constrained_layout=True)
    for idx, entry in enumerate(entries):
        ax = axes[0, idx]
        act = entry["test_5_activation_heatmaps"].get("train_unique") or entry["test_5_activation_heatmaps"].get(
            "test_shuffled_mean_counts"
        )
        counts = np.array(act["head_counts"], dtype=np.float64)
        probs = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(probs, aspect="auto", cmap="Greys", vmin=0.0, vmax=max(0.15, float(probs.max())))
        label = entry.get("control_label") or entry.get("source_variant") or f"Model {idx + 1}"
        ax.set_title(
            f"{label} (H-Ent={act['per_head_entropy_mean']:.3f})",
            fontsize=10,
            color="black",
        )
        ax.set_xlabel("Prototype Index", fontsize=9)
        ax.set_ylabel("Attention Head", fontsize=9)
        ax.set_yticks(range(probs.shape[0]))
        ax.set_yticklabels([f"H{h}" for h in range(probs.shape[0])], fontsize=8)
        ax.set_xticks(range(0, probs.shape[1], max(1, probs.shape[1] // 8)))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Activation Prob.")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate UniImb-MP experiment results and render plots")
    parser.add_argument("--baseline_csv", type=Path, required=True)
    parser.add_argument(
        "--variant_csvs",
        nargs="+",
        required=True,
        help="Pairs of NAME=PATH, e.g., A=runs/A/seeds.csv E_frozen=runs/E_frozen/seeds.csv",
    )
    parser.add_argument("--output_md", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--allow_subset", action="store_true", default=False)
    parser.add_argument("--stability_json", type=Path, default=None)
    parser.add_argument("--heatmap_png", type=Path, default=None)
    args = parser.parse_args()

    base = load_seeds_csv(args.baseline_csv)
    report: Dict[str, object] = {
        "baseline_csv": str(args.baseline_csv),
        "baseline_seeds": sorted(base.keys()),
        "code_sha256": compute_code_digests(),
        "variants": {},
    }
    lines: List[str] = [
        "# UniImb-MP Paired Comparison Summary",
        "",
        "| Variant | Seeds | Macro-F1 (%) | ΔMacro (pp) | Micro-F1 (%) | ΔMicro (pp) | W/T/L (Macro) | Wilcoxon p (Macro) |",
        "|---|---:|---:|---:|---:|---:|:---:|---:|",
    ]

    b_vals_m = [v["macro_f1"] for v in base.values()]
    b_vals_mi = [v["micro_f1"] for v in base.values()]
    lines.append(
        f"| Baseline | {len(base)} | {np.mean(b_vals_m):.2f} ± {np.std(b_vals_m, ddof=0):.2f} | — "
        f"| {np.mean(b_vals_mi):.2f} ± {np.std(b_vals_mi, ddof=0):.2f} | — | — | — |"
    )

    for item in args.variant_csvs:
        name, path_s = item.split("=", 1)
        cand = load_seeds_csv(Path(path_s))
        cmp_m = paired_comparison(base, cand, "macro_f1", allow_subset=args.allow_subset)
        cmp_mi = paired_comparison(base, cand, "micro_f1", allow_subset=args.allow_subset)
        report["variants"][name] = {"macro_f1": cmp_m, "micro_f1": cmp_mi}
        wtl = "/".join(str(x) for x in cmp_m["wins_ties_losses"])
        wp = f"{cmp_m['wilcoxon_p']:.4f}" if cmp_m["wilcoxon_p"] is not None else "N/A"
        lines.append(
            f"| {name} | {cmp_m['n_seeds']} | {cmp_m['cand_mean']:.2f} ± {cmp_m['cand_std']:.2f} "
            f"| {cmp_m['mean_diff_pp']:+.2f} | {cmp_mi['cand_mean']:.2f} ± {cmp_mi['cand_std']:.2f} "
            f"| {cmp_mi['mean_diff_pp']:+.2f} | {wtl} | {wp} |"
        )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(strict_json_dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.stability_json is not None and args.heatmap_png is not None:
        plot_activation_heatmaps(args.stability_json, args.heatmap_png)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
