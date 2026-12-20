"""Deep diagnostic aggregator for Stage 2 (3-seed 8-variant ablation) and Stage 3 (20-seed).

Combines:
- Macro-F1 / Micro-F1 paired against Stage 1 baseline (or 20-seed reproduction baseline)
- Class 0 / Class 1 recall breakdown
- Load-balancing diagnostics (all-same-sign epoch ratio, global/head-min entropy, inactive prototypes)
- Prototype scale diagnostics (mean sigmoid(beta), train vs val/test proto_to_x_norm_ratio)
- Stability summary for E_frozen vs E_ema (if stability JSONs are present)
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.aggregate_and_plot import load_seeds_csv, paired_comparison
from uniimb_mp.analyze_stage1 import load_jsonl, summarize_stability_column
from uniimb_mp.data_utils import strict_json_dumps


DEFAULT_ORDER = [
    "A_official_pad",
    "A",
    "B",
    "C",
    "D_frozen",
    "D_ema",
    "E_frozen",
    "E_ema",
]


def summarize_variant_runs(variant_dir: Path) -> Dict[str, object]:
    runs = load_jsonl(variant_dir / "runs.jsonl")
    rec0s, rec1s, same_sign_pcts = [], [], []
    g_ents, h_min_ents, inact_g, inact_h_sum = [], [], [], []
    betas, tr_ratios, val_ratios, te_ratios, best_eps = [], [], [], [], []

    for r in runs:
        truth, pred = r["truth"], r["pred"]
        cm = collections.Counter(zip(truth, pred))
        rec0s.append(cm[0, 0] / max(cm[0, 0] + cm[0, 1], 1) * 100.0)
        rec1s.append(cm[1, 1] / max(cm[1, 0] + cm[1, 1], 1) * 100.0)
        same_sign_pcts.append(float(r["same_sign_ratio"]) * 100.0)
        best_eps.append(int(r["best_epoch"]))

        bd = r.get("best_diag") or {}
        act = bd.get("activation") or {}
        tb = bd.get("train_balopt") or {}
        vb = bd.get("val_balopt") or {}
        teb = bd.get("test_balopt") or {}

        if "global_entropy_norm" in act:
            g_ents.append(float(act["global_entropy_norm"]))
            h_min_ents.append(float(act["per_head_entropy_min"]))
            inact_g.append(int(act["inactive_prototypes_global"]))
            inact_h_sum.append(sum(int(x) for x in act["inactive_prototypes_per_head"]))
        if tb.get("sigmoid_beta"):
            betas.append(float(np.mean(tb["sigmoid_beta"])))
        if "train_proto_to_x_norm_ratio_mean" in tb:
            tr_ratios.append(float(tb["train_proto_to_x_norm_ratio_mean"]))
        if "eval_proto_to_x_norm_ratio_mean" in vb:
            val_ratios.append(float(vb["eval_proto_to_x_norm_ratio_mean"]))
        if "eval_proto_to_x_norm_ratio_mean" in teb:
            te_ratios.append(float(teb["eval_proto_to_x_norm_ratio_mean"]))

    return {
        "num_seeds": len(runs),
        "best_epoch_median": float(np.median(best_eps)),
        "class0_recall_mean_pct": float(np.mean(rec0s)),
        "class1_recall_mean_pct": float(np.mean(rec1s)),
        "same_sign_ratio_mean_pct": float(np.mean(same_sign_pcts)),
        "global_entropy_mean": float(np.mean(g_ents)) if g_ents else None,
        "per_head_entropy_min_mean": float(np.mean(h_min_ents)) if h_min_ents else None,
        "inactive_global_mean": float(np.mean(inact_g)) if inact_g else None,
        "inactive_head_slots_mean": float(np.mean(inact_h_sum)) if inact_h_sum else None,
        "sigmoid_beta_mean": float(np.mean(betas)) if betas else None,
        "train_proto_ratio_mean": float(np.mean(tr_ratios)) if tr_ratios else None,
        "val_proto_ratio_mean": float(np.mean(val_ratios)) if val_ratios else None,
        "test_proto_ratio_mean": float(np.mean(te_ratios)) if te_ratios else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep diagnostic summary for Stage 2 / Stage 3 ablations")
    parser.add_argument("--stage_dir", type=Path, required=True)
    parser.add_argument("--baseline_dir", type=Path, required=True, help="Directory with baseline seeds.csv (and optional runs.jsonl)")
    parser.add_argument("--variants", type=str, default=",".join(DEFAULT_ORDER))
    parser.add_argument("--output_md", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--allow_subset", action="store_true", default=False)
    args = parser.parse_args()

    stage_dir = Path(args.stage_dir)
    base_csv = load_seeds_csv(Path(args.baseline_dir) / "seeds.csv")
    base_diag = (
        summarize_variant_runs(Path(args.baseline_dir))
        if (Path(args.baseline_dir) / "runs.jsonl").exists()
        else None
    )

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    rows = []
    report_variants = {}

    for v in variants:
        vdir = stage_dir / v
        if not (vdir / "seeds.csv").exists():
            continue
        v_csv = load_seeds_csv(vdir / "seeds.csv")
        cmp_m = paired_comparison(base_csv, v_csv, "macro_f1", allow_subset=args.allow_subset)
        cmp_mi = paired_comparison(base_csv, v_csv, "micro_f1", allow_subset=args.allow_subset)
        diag = summarize_variant_runs(vdir) if (vdir / "runs.jsonl").exists() else {}
        report_variants[v] = {"macro_f1": cmp_m, "micro_f1": cmp_mi, "diagnostics": diag}
        rows.append((v, cmp_m, cmp_mi, diag))

    stab_summaries = {}
    for sfile in sorted(stage_dir.glob("stability_*.json")):
        entries = json.loads(sfile.read_text(encoding="utf-8"))
        if entries:
            stab_summaries[sfile.stem] = summarize_stability_column(entries)

    lines = [
        "# Stage Ablation Deep Diagnostic Report",
        "",
        "## 1. Classification & Paired Delta vs. Baseline",
        "",
        "| Variant | Seeds | Macro-F1 (%) | ΔMacro (pp) | Micro-F1 (%) | ΔMicro (pp) | W/T/L | C0/C1 Rec (%) | Best Ep Med |",
        "|---|---:|---:|---:|---:|---:|:---:|:---:|---:|",
    ]
    bm = [x["macro_f1"] for x in base_csv.values()]
    bmi = [x["micro_f1"] for x in base_csv.values()]
    b_rec = (
        f"{base_diag['class0_recall_mean_pct']:.1f}/{base_diag['class1_recall_mean_pct']:.1f}"
        if base_diag
        else "—"
    )
    b_ep = f"{base_diag['best_epoch_median']:.0f}" if base_diag else "—"
    lines.append(
        f"| Baseline | {len(base_csv)} | {np.mean(bm):.2f} ± {np.std(bm, ddof=0):.2f} | — "
        f"| {np.mean(bmi):.2f} ± {np.std(bmi, ddof=0):.2f} | — | — | {b_rec} | {b_ep} |"
    )

    for v, cm, cmi, d in rows:
        wtl = "/".join(str(x) for x in cm["wins_ties_losses"])
        rec = f"{d['class0_recall_mean_pct']:.1f}/{d['class1_recall_mean_pct']:.1f}" if d else "—"
        ep = f"{d['best_epoch_median']:.0f}" if d else "—"
        lines.append(
            f"| {v} | {cm['n_seeds']} | {cm['cand_mean']:.2f} ± {cm['cand_std']:.2f} | {cm['mean_diff_pp']:+.2f} "
            f"| {cmi['cand_mean']:.2f} ± {cmi['cand_std']:.2f} | {cmi['mean_diff_pp']:+.2f} | {wtl} | {rec} | {ep} |"
        )

    lines.extend([
        "",
        "## 2. Prototype Load-Balancing & Scale Diagnostics",
        "",
        "| Variant | Same-Sign Ep (%) | Global / H-Min Ent | Dead Protos (Glob / 64 Head-Slots) | mean σ(β) | Train / Val / Test Proto Ratio |",
        "|---|---:|:---:|:---:|---:|:---:|",
    ])
    if base_diag:
        lines.append(
            f"| Baseline | {base_diag['same_sign_ratio_mean_pct']:.1f}% "
            f"| {base_diag['global_entropy_mean']:.3f} / {base_diag['per_head_entropy_min_mean']:.3f} "
            f"| {base_diag['inactive_global_mean']:.2f} / {base_diag['inactive_head_slots_mean']:.2f} "
            f"| {base_diag['sigmoid_beta_mean']:.4f} "
            f"| {base_diag['train_proto_ratio_mean']:.3f} / {base_diag['val_proto_ratio_mean']:.3f} / {base_diag['test_proto_ratio_mean']:.3f} |"
        )
    for v, _cm, _cmi, d in rows:
        if not d:
            continue
        lines.append(
            f"| {v} | {d['same_sign_ratio_mean_pct']:.1f}% "
            f"| {d['global_entropy_mean']:.3f} / {d['per_head_entropy_min_mean']:.3f} "
            f"| {d['inactive_global_mean']:.2f} / {d['inactive_head_slots_mean']:.2f} "
            f"| {d['sigmoid_beta_mean']:.4f} "
            f"| {d['train_proto_ratio_mean']:.3f} / {d['val_proto_ratio_mean']:.3f} / {d['test_proto_ratio_mean']:.3f} |"
        )

    if stab_summaries:
        lines.extend([
            "",
            "## 3. Stability Summary",
            "",
            "| File | Off Macro (%) | Perm Range (pp) | Perm Flip (%) | Ctx Max Shift | 513 Run (/5) | 512 Run (/5) | 100x Agree (%) | Eval Proto Ratio |",
            "|---|---:|---:|---:|---:|:---:|:---:|---:|---:|",
        ])
        for name, st in stab_summaries.items():
            lines.append(
                f"| {name} | {st['official_macro_mean_pct']:.2f} | {st['perm_macro_range_mean_pp']:.2f} "
                f"| {st['perm_sample_any_flip_mean_pct']:.2f} | {st['ctx_max_prob_shift_max']:.6f} "
                f"| {','.join(str(x) for x in st['bs_full_513_runnable_of_5'])} "
                f"| {','.join(str(x) for x in st['bs_div_512_runnable_of_5'])} "
                f"| {st['repeat100_consistent_mean_pct']:.2f} | {st['eval_proto_to_x_norm_ratio_mean']:.4f} |"
            )

    payload = {
        "stage_dir": str(stage_dir),
        "baseline_dir": str(args.baseline_dir),
        "baseline_diagnostics": base_diag,
        "variants": report_variants,
        "stability": stab_summaries,
    }
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(strict_json_dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
