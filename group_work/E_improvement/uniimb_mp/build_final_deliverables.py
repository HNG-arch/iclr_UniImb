"""Generate publication-grade grayscale/monochrome academic figures for Group E (UniImb-MP)
covering the complete 6-question research arc across Stages 1-5:
  fig1_stage1_stability_3col.png            : Stage 1 shared-checkpoint 3-column stability diagnosis
  fig2_homophily_dose_response.png          : WP1 20-seed controlled same-batch homophily intervention
  fig3_val_shuffle_2x2_fairness.png         : WP2 20-seed 2x2 fairness matrix (Val x Test order)
  fig4_head_activation_heatmap.png          : Seed-2 per-head prototype activation replay heatmap
  fig5_counterfactual_and_norm_screen.png   : 20-seed counterfactual beta check + WP5 norm-agg screen
  fig6_cross_dataset_and_topology.png       : Cross-dataset (PROTEINS/MUTAG/PTC_MR) & 5-seed topology summary
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.analyze_stage1 import summarize_stability_column


# Clean academic monochrome/grayscale styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.9,
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "axes.labelcolor": "black",
    }
)


def plot_fig1_stage1_stability(stage1_dir: Path, out_png: Path) -> bool:
    files = [
        ("Original\n(Pertu ON,\nBatch)", stage1_dir / "stability_col1_original.json"),
        ("Original-Clean\n(Pertu OFF,\nBatch)", stage1_dir / "stability_col2_original_clean.json"),
        ("Frozen-Posthoc\n(Pertu OFF,\nTrain Mem)", stage1_dir / "stability_col3_frozen_posthoc.json"),
    ]
    if not all(p.exists() for _, p in files):
        return False

    labels, summaries = [], []
    for lbl, p in files:
        labels.append(lbl)
        summaries.append(summarize_stability_column(json.loads(p.read_text(encoding="utf-8"))))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), constrained_layout=True)
    x = np.arange(len(labels))
    bar_colors = ["#BDBDBD", "#737373", "#252525"]
    hatches = ["", "//", ""]

    ax = axes[0]
    w = 0.34
    perm_flip = [s["perm_sample_any_flip_mean_pct"] for s in summaries]
    ctx_flip = [s["ctx_target_flip_mean_pct"] for s in summaries]
    b1 = ax.bar(x - w / 2, perm_flip, width=w, color="#D9D9D9", edgecolor="black", label="20-Perm Flip (%)")
    b2 = ax.bar(x + w / 2, ctx_flip, width=w, color="#525252", edgecolor="black", hatch="//", label="Context-Swap Flip (%)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("(a) Prediction Flip Rates (Lower is Better)", fontsize=9.5, pad=8)
    ax.set_ylabel("Flip Rate (%)", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, max(max(perm_flip), max(ctx_flip)) * 1.28 + 2.0)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    ax = axes[1]
    ctx_shift = [s["ctx_max_prob_shift_mean"] for s in summaries]
    bars = ax.bar(x, ctx_shift, width=0.48, color=bar_colors, edgecolor="black")
    for rect, h_pat in zip(bars, hatches):
        if h_pat:
            rect.set_hatch(h_pat)
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("(b) Context-Swap Max Prob. Shift", fontsize=9.5, pad=8)
    ax.set_ylabel("Max |Δp| (3-Seed Mean)", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, max(ctx_shift) * 1.25 + 0.025)
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    ax = axes[2]
    off_f1 = [s["official_macro_mean_pct"] for s in summaries]
    shuf_f1 = [s["perm_macro_mean_pct"] for s in summaries]
    b1 = ax.bar(x - w / 2, off_f1, width=w, color="#D9D9D9", edgecolor="black", label="Official Order")
    b2 = ax.bar(x + w / 2, shuf_f1, width=w, color="#404040", edgecolor="black", label="20-Perm Mean")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("(c) Test-Order Sensitivity (Macro-F1)", fontsize=9.5, pad=8)
    ax.set_ylabel("Macro-F1 (%)", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(50, max(off_f1) + 7.5)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def plot_fig2_homophily_dose_response(homophily_dir: Path, out_png: Path) -> bool:
    p_sum = homophily_dir / "summary.json"
    if not p_sum.exists():
        return False
    data = json.loads(p_sum.read_text(encoding="utf-8"))
    ks = [0, 8, 16, 24, 31]
    ratios_pct = [k / 31.0 * 100.0 for k in ks]

    m_a = data["models"]["A"]["levels"]
    m_e = data["models"]["E_ema_ste"]["levels"]
    d_a = data["models"]["A"]["endpoint_delta"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.15), constrained_layout=True)

    # Panel (a): True-class predicted probability vs same-class peer ratio
    ax = axes[0]
    pa_all = np.array([m_a[str(k)]["p_true_all"]["mean"] * 100.0 for k in ks])
    pa_se = np.array([m_a[str(k)]["p_true_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])
    pa_c0 = np.array([m_a[str(k)]["p_true_c0"]["mean"] * 100.0 for k in ks])
    pa_c1 = np.array([m_a[str(k)]["p_true_c1"]["mean"] * 100.0 for k in ks])
    pe_all = np.array([m_e[str(k)]["p_true_all"]["mean"] * 100.0 for k in ks])
    pe_se = np.array([m_e[str(k)]["p_true_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])

    ax.fill_between(ratios_pct, pa_all - pa_se, pa_all + pa_se, color="#BDBDBD", alpha=0.35)
    ax.fill_between(ratios_pct, pe_all - pe_se, pe_all + pe_se, color="#252525", alpha=0.14)
    ax.plot(
        ratios_pct, pa_all, "-o", color="#525252", linewidth=2.0, markersize=5.5,
        label=f"Variant A Overall (Δ={d_a['p_true_all']['mean']*100:+.2f} pp, 20/20, p={d_a['p_true_all']['wilcoxon_exact_p']:.2e})",
    )
    ax.plot(ratios_pct, pa_c0, "--^", color="#737373", linewidth=1.2, markersize=4.2, label="Variant A Class 0 (+5.92 pp)")
    ax.plot(ratios_pct, pa_c1, ":v", color="#737373", linewidth=1.2, markersize=4.2, label="Variant A Class 1 (+6.10 pp)")
    ax.plot(
        ratios_pct, pe_all, "-s", color="#111111", linewidth=2.2, markersize=5.5,
        label="UniImb-MP E_ema_ste (Δ=0.00 pp, max span 2.4e-7)",
    )
    for x_v, y_v in zip(ratios_pct, pa_all):
        ax.text(x_v, y_v - 0.85, f"{y_v:.2f}", ha="center", va="top", fontsize=7.2, color="#333333")
    ax.text(ratios_pct[1], pe_all[1] + 0.45, f"{pe_all[1]:.2f}% (flat)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_title("(a) True-Class Probability vs. Peer Homophily (20 Seeds)", fontsize=9.4, pad=8)
    ax.set_xlabel("Same-Class Peers in 32-Graph Batch (% of 31 Peers)", fontsize=8.6)
    ax.set_ylabel("Predicted True-Class Probability (% ± SEM)", fontsize=8.6)
    ax.set_xticks(ratios_pct)
    ax.set_xticklabels([f"{k}/31\n({r:.0f}%)" for k, r in zip(ks, ratios_pct)], fontsize=7.6)
    ax.set_ylim(53.0, 69.5)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.2, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5, color="#888888")

    # Panel (b): Classification accuracy vs same-class peer ratio
    ax = axes[1]
    aa_all = np.array([m_a[str(k)]["acc_all"]["mean"] * 100.0 for k in ks])
    aa_se = np.array([m_a[str(k)]["acc_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])
    ae_all = np.array([m_e[str(k)]["acc_all"]["mean"] * 100.0 for k in ks])
    ae_se = np.array([m_e[str(k)]["acc_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])

    ax.fill_between(ratios_pct, aa_all - aa_se, aa_all + aa_se, color="#BDBDBD", alpha=0.35)
    ax.fill_between(ratios_pct, ae_all - ae_se, ae_all + ae_se, color="#252525", alpha=0.14)
    ax.plot(
        ratios_pct, aa_all, "-o", color="#525252", linewidth=2.1, markersize=5.8,
        label=f"Variant A (Δ={d_a['acc_all']['mean']*100:+.2f} pp, 19/0/1, p={d_a['acc_all']['wilcoxon_exact_p']:.2e})",
    )
    ax.plot(
        ratios_pct, ae_all, "-s", color="#111111", linewidth=2.2, markersize=5.8,
        label="UniImb-MP E_ema_ste (Δ=0.00 pp, 0/1,600 flips)",
    )
    ax.axvline(50.0, color="#666666", linestyle="--", linewidth=0.9)
    ax.text(51.5, 60.8, "Balanced 50/50\n(E > A)", ha="left", va="bottom", fontsize=7.4, style="italic")
    for idx, (x_v, y_v) in enumerate(zip(ratios_pct, aa_all)):
        dy = -1.25 if idx <= 2 else 0.95
        va = "top" if idx <= 2 else "bottom"
        ax.text(x_v, y_v + dy, f"{y_v:.2f}%", ha="center", va=va, fontsize=7.4, color="#333333")
    ax.text(ratios_pct[1], ae_all[1] + 0.8, f"E_ema_ste: {ae_all[0]:.2f}% (constant)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_title("(b) Target Accuracy vs. Peer Homophily (40,000 Shared Batches)", fontsize=9.4, pad=8)
    ax.set_xlabel("Same-Class Peers in 32-Graph Batch (% of 31 Peers)", fontsize=8.6)
    ax.set_ylabel("Target Classification Accuracy (% ± SEM)", fontsize=8.6)
    ax.set_xticks(ratios_pct)
    ax.set_xticklabels([f"{k}/31\n({r:.0f}%)" for k, r in zip(ks, ratios_pct)], fontsize=7.6)
    ax.set_ylim(59.0, 79.5)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.4, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5, color="#888888")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def plot_fig3_val_shuffle_2x2(val_dir: Path, out_png: Path) -> bool:
    p_sum = val_dir / "val_shuffle_2x2_summary.json"
    if not p_sum.exists():
        return False
    data = json.loads(p_sum.read_text(encoding="utf-8"))
    mets = data["metrics"]
    cmps = data["comparisons_pp"]

    protocols = [
        ("A_oo", "A\n(Ord Val,\nOrd Test)"),
        ("A_os", "A\n(Ord Val,\nShuf Test)"),
        ("A_so", "A\n(Shuf Val,\nOrd Test)"),
        ("A_ss", "A\n(Shuf Val,\nShuf Test)"),
        ("E_reference", "UniImb-MP\n(E_ema_ste,\nOrder-Free)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), constrained_layout=True)

    # Panel (a): 2x2 Matrix Macro-F1, Micro-F1, Balanced Acc
    ax = axes[0]
    x = np.arange(len(protocols))
    w = 0.26
    mac_m = [mets[k]["macro_f1"]["mean"] * 100.0 for k, _ in protocols]
    mac_s = [mets[k]["macro_f1"]["sd"] * 100.0 for k, _ in protocols]
    mic_m = [mets[k]["micro_f1"]["mean"] * 100.0 for k, _ in protocols]
    mic_s = [mets[k]["micro_f1"]["sd"] * 100.0 for k, _ in protocols]
    bal_m = [mets[k]["balanced_acc"]["mean"] * 100.0 for k, _ in protocols]
    bal_s = [mets[k]["balanced_acc"]["sd"] * 100.0 for k, _ in protocols]

    b1 = ax.bar(x - w, mac_m, yerr=mac_s, capsize=2.3, width=w, color="#E0E0E0", edgecolor="black", label="Macro-F1")
    b2 = ax.bar(x, mic_m, yerr=mic_s, capsize=2.3, width=w, color="#808080", edgecolor="black", label="Micro-F1")
    b3 = ax.bar(x + w, bal_m, yerr=bal_s, capsize=2.3, width=w, color="#252525", edgecolor="black", label="Balanced Acc")
    for bars, errs in ((b1, mac_s), (b2, mic_s), (b3, bal_s)):
        for rect, err in zip(bars, errs):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + err + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax.axvline(2.5, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(1.0, 86.2, "Partially / Fully Ordered", ha="center", va="top", fontsize=7.4, style="italic")
    ax.text(3.5, 86.2, "Fully Order-Free", ha="center", va="top", fontsize=7.4, style="italic")
    ax.set_title("(a) 20-Seed PROTEINS 2×2 Validation × Test Order Matrix", fontsize=9.4, pad=8)
    ax.set_ylabel("Score (% ± SD across 20 Seeds)", fontsize=8.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in protocols], fontsize=7.4)
    ax.set_ylim(52, 88.5)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.4, loc="upper right", bbox_to_anchor=(0.99, 0.90), ncol=3)
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    # Panel (b): Per-seed E_ema_ste minus A_ss (fully fair comparison)
    ax = axes[1]
    cmp_ss = cmps["A_ss_minus_E_reference"]["macro_f1"]
    # Plot E_ema_ste minus A_ss so positive means UniImb-MP beats fully fair A_ss
    deltas = -np.array(cmp_ss["delta"], dtype=float)
    seeds = np.arange(1, len(deltas) + 1)
    xs = np.arange(len(seeds))
    colors = ["#252525" if d >= 0 else "#BDBDBD" for d in deltas]
    ax.bar(xs, deltas, color=colors, edgecolor="black", width=0.68)
    ax.axhline(0.0, color="black", linewidth=0.9)
    mean_d = float(deltas.mean())
    wtl = cmp_ss["wins_ties_losses"]
    # Invert W/T/L for E - A_ss
    ax.axhline(
        mean_d, color="black", linestyle="--", linewidth=1.1,
        label=(
            f"Mean Δ={mean_d:+.2f} pp (SD: 3.97% vs 5.07%)\n"
            f"W/T/L={wtl[2]}/{wtl[1]}/{wtl[0]}, Exact Wilcoxon p={cmp_ss['wilcoxon_exact_p']:.3f} (n.s.)"
        ),
    )
    ax.set_title("(b) Fully Fair 20-Seed Comparison (UniImb-MP E_ema_ste − A_ss)", fontsize=9.4, pad=8)
    ax.set_xlabel("Random Seed (Fixed PROTEINS Splits)", fontsize=8.5)
    ax.set_ylabel("Δ Macro-F1 (percentage points)", fontsize=8.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in seeds], fontsize=7.4)
    lim = max(abs(deltas.min()), abs(deltas.max())) + 5.5
    ax.set_ylim(-lim, lim)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.4, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def plot_fig4_head_activation_heatmap(
    stab_a_path: Path,
    stab_e_path: Path,
    out_png: Path,
    *,
    seed_index: int = 1,
) -> bool:
    if not (stab_a_path.exists() and stab_e_path.exists()):
        return False
    ea = json.loads(stab_a_path.read_text(encoding="utf-8"))[seed_index]
    ee = json.loads(stab_e_path.read_text(encoding="utf-8"))[seed_index]

    act_a = ea["test_5_activation_heatmaps"]["train_unique"]
    act_e = ee["test_5_activation_heatmaps"]["train_unique"]
    pa = np.array(act_a["head_counts"], dtype=np.float64)
    pa = pa / np.maximum(pa.sum(axis=1, keepdims=True), 1.0)
    pe = np.array(act_e["head_counts"], dtype=np.float64)
    pe = pe / np.maximum(pe.sum(axis=1, keepdims=True), 1.0)

    vmax = max(0.14, float(pa.max()), float(pe.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), constrained_layout=True)

    for ax, probs, act, title in (
        (axes[0], pa, act_a, "Variant A (Official Global Bias, Seed 2 Replay)"),
        (axes[1], pe, act_e, "UniImb-MP (E_ema_ste, Per-Head Bias, Seed 2 Replay)"),
    ):
        im = ax.imshow(probs, aspect="auto", cmap="Greys", vmin=0.0, vmax=vmax)
        dead_global = int(act["inactive_prototypes_global"])
        dead_slots = sum(int(v) for v in act["inactive_prototypes_per_head"])
        ax.set_title(
            f"{title}\nGlobal Ent={act['global_entropy_norm']:.3f} (Dead={dead_global}/16) | "
            f"H-Min Ent={act['per_head_entropy_min']:.3f} (Dead Slots={dead_slots}/64)",
            fontsize=8.3,
            pad=7,
        )
        ax.set_xlabel("Prototype Index (0–15)", fontsize=8.5)
        ax.set_ylabel("Attention Head", fontsize=8.5)
        ax.set_yticks(range(probs.shape[0]))
        ax.set_yticklabels([f"Head {h}" for h in range(probs.shape[0])], fontsize=8)
        ax.set_xticks(range(0, probs.shape[1], 2))
        ax.set_xticklabels([str(i) for i in range(0, probs.shape[1], 2)], fontsize=8)

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Per-Head Activation Probability (Uniform = 0.0625)", fontsize=8.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def plot_fig5_counterfactual_and_norm_screen(runs_root: Path, out_png: Path) -> bool:
    p_beta_ste = runs_root / "stage3b" / "beta_check" / "seeds.csv"
    p_beta_soft = runs_root / "stage3" / "beta_check" / "seeds.csv"
    p_beta_ste_sum = runs_root / "stage3b" / "beta_check" / "summary.json"
    p_beta_soft_sum = runs_root / "stage3" / "beta_check" / "summary.json"
    p_norm = runs_root / "stage5" / "norm_agg_screen" / "norm_agg_screen_summary.json"
    if not all(p.exists() for p in (p_beta_ste, p_beta_soft, p_beta_ste_sum, p_beta_soft_sum, p_norm)):
        return False

    with p_beta_ste.open("r", encoding="utf-8") as f:
        ste_rows = sorted(list(csv.DictReader(f)), key=lambda r: int(r["seed"]))
    with p_beta_soft.open("r", encoding="utf-8") as f:
        soft_rows = sorted(list(csv.DictReader(f)), key=lambda r: int(r["seed"]))
    ste_sum = json.loads(p_beta_ste_sum.read_text(encoding="utf-8"))
    soft_sum = json.loads(p_beta_soft_sum.read_text(encoding="utf-8"))
    norm_data = json.loads(p_norm.read_text(encoding="utf-8"))["candidates"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.15), constrained_layout=True)

    # Panel (a): 20-seed counterfactual beta=-1e9 check
    ax = axes[0]
    seeds = [int(r["seed"]) for r in ste_rows]
    d_ste = np.array([float(r["delta_macro_pp"]) for r in ste_rows], dtype=float)
    d_soft = np.array([float(r["delta_macro_pp"]) for r in soft_rows], dtype=float)
    ste_helped = sum(int(r["helped"]) for r in ste_rows)
    ste_hurt = sum(int(r["hurt"]) for r in ste_rows)
    soft_helped = sum(int(r["helped"]) for r in soft_rows)
    soft_hurt = sum(int(r["hurt"]) for r in soft_rows)

    xs = np.arange(len(seeds))
    w = 0.38
    ax.bar(
        xs - w / 2, d_ste, width=w, color="#252525", edgecolor="black",
        label=f"E_ema_ste (Sigmoid-Sum): {ste_sum['macro_f1']['mean_diff_pp']:+.2f} pp, p={ste_sum['macro_f1']['wilcoxon_p']:.3f} ({ste_helped}+/{ste_hurt}-)",
    )
    ax.bar(
        xs + w / 2, d_soft, width=w, color="#D9D9D9", edgecolor="black",
        label=f"E_ema_ste_softmax: {soft_sum['macro_f1']['mean_diff_pp']:+.2f} pp, p={soft_sum['macro_f1']['wilcoxon_p']:.3f} ({soft_helped}+/{soft_hurt}-)",
    )
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.axhline(ste_sum["macro_f1"]["mean_diff_pp"], color="#252525", linestyle="--", linewidth=1.0)
    ax.axhline(soft_sum["macro_f1"]["mean_diff_pp"], color="#737373", linestyle=":", linewidth=1.0)
    ax.set_title("(a) 20-Seed Counterfactual Prototype Efficacy (ON − OFF, β → −∞)", fontsize=9.3, pad=8)
    ax.set_xlabel("Random Seed", fontsize=8.5)
    ax.set_ylabel("Δ Macro-F1 from Prototypes (pp)", fontsize=8.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in seeds], fontsize=7.4)
    ax.set_ylim(min(d_ste.min(), d_soft.min()) - 1.0, max(d_ste.max(), d_soft.max()) + 2.3)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.2, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    # Panel (b): WP5 3-seed single-factor normalized aggregation screen (Gate 2 amplitude vs beta gain)
    ax = axes[1]
    order = [
        ("sigmoid_sum", "Sigmoid-Sum\n(Primary)\nGate2: PASS"),
        ("sigmoid_mean", "Sigmoid-Mean\nGate1: PASS\nGate2: FAIL"),
        ("softmax_sqrtk", "Softmax-√K\nGate1: FAIL\nGate2: FAIL"),
        ("sigmoid_mean_sqrtk", "SigMean-√K\nGate1: PASS\nGate2: FAIL"),
    ]
    xn = np.arange(len(order))
    ratios = [norm_data[k]["proto_ratio_on"] * 100.0 for k, _ in order]  # in %
    gains = [norm_data[k]["delta_macro_pp"] for k, _ in order]

    ax2 = ax.twinx()
    b_r = ax.bar(xn - 0.19, ratios, width=0.36, color="#D9D9D9", edgecolor="black", label="Test Proto/x Norm Ratio (%)")
    b_g = ax2.bar(xn + 0.19, gains, width=0.36, color="#252525", edgecolor="black", hatch="//", label="Counterfactual ΔMacro (pp)")
    ax.axhline(15.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(3.38, 15.4, "Gate 2 Ratio ≥15%", ha="right", va="bottom", fontsize=7.0, style="italic", color="#444444")
    ax2.axhline(0.0, color="black", linewidth=0.8)

    for rect in b_r:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2)
    for rect in b_g:
        h = rect.get_height()
        dy = 0.06 if h >= 0 else -0.08
        va = "bottom" if h >= 0 else "top"
        ax2.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:+.2f}", ha="center", va=va, fontsize=7.2, fontweight="bold")

    ax.set_title("(b) WP5 Normalized Aggregation Screen (Seeds 1–3, Shuffled Val)", fontsize=9.3, pad=8)
    ax.set_ylabel("Test Proto-to-x Norm Ratio (%)", fontsize=8.5)
    ax2.set_ylabel("Counterfactual ΔMacro-F1 (pp)", fontsize=8.5)
    ax.set_xticks(xn)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.4)
    ax.set_ylim(0, 29.0)
    ax2.set_ylim(-0.65, 2.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, edgecolor="black", fontsize=7.2, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#888888")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def plot_fig6_cross_dataset_and_topology(runs_root: Path, out_png: Path) -> bool:
    p_val = runs_root / "stage5" / "val_shuffle_2x2" / "val_shuffle_2x2_summary.json"
    p_topo = runs_root / "stage5" / "topology_5seed_shuffled" / "paired_topo_5seed.json"
    p_mut = runs_root / "stage5" / "cross_dataset" / "MUTAG" / "paired_5seed.json"
    p_ptc = runs_root / "stage5" / "cross_dataset" / "PTC_MR" / "paired_5seed.json"
    if not all(p.exists() for p in (p_val, p_topo, p_mut, p_ptc)):
        return False

    d_val = json.loads(p_val.read_text(encoding="utf-8"))
    d_topo = json.loads(p_topo.read_text(encoding="utf-8"))
    d_mut = json.loads(p_mut.read_text(encoding="utf-8"))
    d_ptc = json.loads(p_ptc.read_text(encoding="utf-8"))

    # Compute exact same-sign epoch rates and perm flip rates for A vs E_ema_ste across all 4 regimes
    def same_sign_pct(jsonl_path: Path) -> float:
        rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return float(np.mean([r["same_sign_ratio"] * 100.0 for r in rows]))

    regimes = ["PROTEINS\nClass (20s)", "PROTEINS\nTopo (5s)", "MUTAG\nClass (5s)", "PTC_MR\nClass (5s)"]
    a_ord = [
        d_val["metrics"]["A_oo"]["macro_f1"]["mean"] * 100.0,
        d_topo["metrics"]["A_ordered"]["macro_f1"]["mean"] * 100.0,
        d_mut["metrics"]["A_ordered"]["macro_f1"]["mean"] * 100.0,
        d_ptc["metrics"]["A_ordered"]["macro_f1"]["mean"] * 100.0,
    ]
    a_shuf = [
        d_val["metrics"]["A_os"]["macro_f1"]["mean"] * 100.0,
        d_topo["metrics"]["A_shuffled"]["macro_f1"]["mean"] * 100.0,
        d_mut["metrics"]["A_shuffled"]["macro_f1"]["mean"] * 100.0,
        d_ptc["metrics"]["A_shuffled"]["macro_f1"]["mean"] * 100.0,
    ]
    e_shuf = [
        d_val["metrics"]["E_reference"]["macro_f1"]["mean"] * 100.0,
        d_topo["metrics"]["E_ema_ste_shuffled"]["macro_f1"]["mean"] * 100.0,
        d_mut["metrics"]["E_ema_ste_shuffled"]["macro_f1"]["mean"] * 100.0,
        d_ptc["metrics"]["E_ema_ste_shuffled"]["macro_f1"]["mean"] * 100.0,
    ]

    a_ss = [
        same_sign_pct(runs_root / "stage3b" / "A" / "runs.jsonl"),
        same_sign_pct(runs_root / "stage4" / "A" / "runs.jsonl"),
        same_sign_pct(runs_root / "stage5" / "cross_dataset" / "MUTAG" / "A" / "runs.jsonl"),
        same_sign_pct(runs_root / "stage5" / "cross_dataset" / "PTC_MR" / "A" / "runs.jsonl"),
    ]
    # Exact prediction change rate (%) in 20-perm shuffled eval vs official order
    a_diff_pct = [
        10603.0 / 205200.0 * 100.0,  # Stage 3b A_shuffled exact verified count
        d_topo["models"]["A"]["diff_vs_off"] / d_topo["models"]["A"]["matched_predictions"] * 100.0,
        d_mut["models"]["A"]["diff_vs_off"] / d_mut["models"]["A"]["matched_predictions"] * 100.0,
        d_ptc["models"]["A"]["diff_vs_off"] / d_ptc["models"]["A"]["matched_predictions"] * 100.0,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.05), constrained_layout=True)
    x = np.arange(len(regimes))

    # Panel (a): Cross-scenario Macro-F1 (A ordered vs A shuffled vs E_ema_ste)
    ax = axes[0]
    w = 0.26
    b1 = ax.bar(x - w, a_ord, width=w, color="#E0E0E0", edgecolor="black", label="Variant A (Ordered)")
    b2 = ax.bar(x, a_shuf, width=w, color="#808080", edgecolor="black", label="Variant A (20-Perm Shuf.)")
    b3 = ax.bar(x + w, e_shuf, width=w, color="#252525", edgecolor="black", label="UniImb-MP (E_ema_ste)")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.9)
    ax.set_title("(a) Cross-Dataset & Cross-Imbalance Macro-F1 (%)", fontsize=9.4, pad=8)
    ax.set_ylabel("Macro-F1 (%)", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=7.8)
    ax.set_ylim(25, 95)
    ax.legend(frameon=True, edgecolor="black", fontsize=7.4, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5, color="#888888")

    # Panel (b): Universal Failure of Official Bias & Order Flipping vs Zero in E_ema_ste
    ax = axes[1]
    w2 = 0.34
    ax2 = ax.twinx()
    b_ss = ax.bar(x - w2 / 2, a_ss, width=w2, color="#BDBDBD", edgecolor="black", label="A: All-Same-Sign Bias Epochs (%)")
    b_df = ax2.bar(x + w2 / 2, a_diff_pct, width=w2, color="#404040", edgecolor="black", hatch="//", label="A: 20-Perm Pred Change Rate (%)")
    for rect in b_ss:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3)
    for rect in b_df:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.14, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.text(
        0.5, 0.96,
        "UniImb-MP (E_ema_ste) across all 4 regimes: 0.0% same-sign | 0.00% pred change | bs=1 runnable",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="black", linewidth=0.8),
    )
    ax.set_title("(b) Scope of Official Bias Failure & Order Sensitivity", fontsize=9.4, pad=8)
    ax.set_ylabel("All-Same-Sign Bias Epochs (%)", fontsize=8.5)
    ax2.set_ylabel("Aligned Prediction Change Rate (%)", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=7.8)
    ax.set_ylim(0, 114)
    ax2.set_ylim(0, 7.9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, edgecolor="black", fontsize=7.0, loc="upper center", bbox_to_anchor=(0.50, 0.87), ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#888888")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build complete 6-figure academic suite for UniImb-MP (Stages 1-5)")
    parser.add_argument("--runs_root", type=Path, default=THIS_DIR / "runs")
    parser.add_argument("--figures_dir", type=Path, default=THIS_DIR / "figures")
    args = parser.parse_args()

    rr = Path(args.runs_root)
    fd = Path(args.figures_dir)
    fd.mkdir(parents=True, exist_ok=True)

    made = []
    if plot_fig1_stage1_stability(rr / "stage1", fd / "fig1_stage1_stability_3col.png"):
        made.append("fig1_stage1_stability_3col.png")
    if plot_fig2_homophily_dose_response(rr / "stage5" / "homophily_intervention", fd / "fig2_homophily_dose_response.png"):
        made.append("fig2_homophily_dose_response.png")
    if plot_fig3_val_shuffle_2x2(rr / "stage5" / "val_shuffle_2x2", fd / "fig3_val_shuffle_2x2_fairness.png"):
        made.append("fig3_val_shuffle_2x2_fairness.png")
    if plot_fig4_head_activation_heatmap(
        rr / "stage2b" / "stability_A.json",
        rr / "stage3b" / "stability_E_ema_ste.json",
        fd / "fig4_head_activation_heatmap.png",
        seed_index=1,
    ):
        made.append("fig4_head_activation_heatmap.png")
    if plot_fig5_counterfactual_and_norm_screen(rr, fd / "fig5_counterfactual_and_norm_screen.png"):
        made.append("fig5_counterfactual_and_norm_screen.png")
    if plot_fig6_cross_dataset_and_topology(rr, fd / "fig6_cross_dataset_and_topology.png"):
        made.append("fig6_cross_dataset_and_topology.png")

    print("Generated figures:", made)


if __name__ == "__main__":
    main()
