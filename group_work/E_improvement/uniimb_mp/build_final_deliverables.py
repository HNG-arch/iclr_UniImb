"""Generate Nature (NPG) palette, cleanly chunked Chinese scientific figures for UniImb-MP from runs/."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.analyze_stage1 import summarize_stability_column

# Nature Publishing Group (NPG / ggsci) high-contrast scientific palette
NPG_RED = "#E64B35"     # Cinnabar / Coral Red: original baseline / defect metrics
NPG_CYAN = "#4DBBD5"    # Sky Cyan: shuffled control / intermediate comparison
NPG_TEAL = "#00A087"    # Persian Teal: UniImb-MP (improved, stable)
NPG_BLUE = "#3C5488"    # Oxford Blue: secondary structural metric / strong reference
NPG_SALMON = "#F39B7F"  # Soft Salmon: secondary warm highlight
NPG_SLATE = "#8491B4"   # Slate Blue-Gray: neutral accent

INK_DARK = "#1F2937"
INK_MUTED = "#4B5563"
SPINE_GRAY = "#9CA3AF"
GRID_GRAY = "#E5E7EB"
BAND_BG = "#F3F6FA"
CARD_BG = "#FAFBFC"


def setup_cjk_style() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    chosen = []
    for n in ("PingFang SC", "Hiragino Sans GB", "Heiti SC", "STHeiti", "Songti SC", "Arial Unicode MS"):
        if n in names:
            chosen.append(n)
            break
    chosen.append("DejaVu Sans")
    plt.rcParams.update(
        {
            "font.sans-serif": chosen,
            "axes.unicode_minus": False,
            "axes.edgecolor": SPINE_GRAY,
            "axes.linewidth": 0.85,
            "xtick.color": INK_DARK,
            "ytick.color": INK_DARK,
            "text.color": INK_DARK,
            "axes.labelcolor": INK_DARK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "hatch.linewidth": 0.7,
        }
    )


def style_panel(ax, panel_tag: str, title: str, grid_axis: str = "y", framed: bool = True, title_x: float = 0.068) -> None:
    if framed:
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#E2E8F0")
            ax.spines[side].set_linewidth(0.8)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#64748B")
            ax.spines[side].set_linewidth(0.95)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748B")
        ax.spines["bottom"].set_color("#64748B")

    ax.set_facecolor("#FFFFFF")
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_GRAY, linestyle="--", linewidth=0.65, alpha=0.9)
        ax.set_axisbelow(True)

    # Nature-style panel tag + clear title
    ax.text(
        0.0, 1.055, panel_tag, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", facecolor=NPG_BLUE, edgecolor="none"),
    )
    ax.text(
        title_x, 1.055, title, transform=ax.transAxes,
        fontsize=10.2, fontweight="bold", color=INK_DARK, ha="left", va="bottom",
    )


def add_group_bands(ax, n_groups: int, centers: np.ndarray, half_w: float = 0.46) -> None:
    for i in range(n_groups):
        if i % 2 == 1:
            ax.axvspan(centers[i] - half_w, centers[i] + half_w, color=BAND_BG, zorder=0)


def plot_fig1_stage1_stability(stage1_dir: Path, out_png: Path) -> bool:
    files = [
        ("原实现\n开扰动·批原型", stage1_dir / "stability_col1_original.json"),
        ("仅关扰动\n关扰动·批原型", stage1_dir / "stability_col2_original_clean.json"),
        ("事后冻结\n关扰动·冻结原型", stage1_dir / "stability_col3_frozen_posthoc.json"),
    ]
    if not all(p.exists() for _, p in files):
        return False

    labels, summaries = [], []
    for lbl, p in files:
        labels.append(lbl)
        summaries.append(summarize_stability_column(json.loads(p.read_text(encoding="utf-8"))))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65), constrained_layout=True)
    x = np.arange(len(labels))
    w = 0.34

    ax = axes[0]
    add_group_bands(ax, len(labels), x, half_w=0.45)
    perm_flip = [s["perm_sample_any_flip_mean_pct"] for s in summaries]
    ctx_flip = [s["ctx_target_flip_mean_pct"] for s in summaries]
    b1 = ax.bar(x - w / 2, perm_flip, width=w, color=NPG_CYAN, edgecolor="white", lw=0.7, label="20 次打乱改判率")
    b2 = ax.bar(x + w / 2, ctx_flip, width=w, color=NPG_RED, edgecolor="white", lw=0.7, label="换同批邻居改判率")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    style_panel(ax, "A", "预测改判率（越低越稳）", title_x=0.105)
    ax.set_ylabel("改判率（%）", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, max(max(perm_flip), max(ctx_flip)) * 1.34 + 2.0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    ax = axes[1]
    add_group_bands(ax, len(labels), x, half_w=0.45)
    ctx_shift = [s["ctx_max_prob_shift_mean"] for s in summaries]
    bars = ax.bar(x, ctx_shift, width=0.44, color=[NPG_RED, NPG_CYAN, NPG_TEAL], edgecolor="white", lw=0.7)
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    style_panel(ax, "B", "换邻居最大概率偏移", title_x=0.105)
    ax.set_ylabel("最大概率差 |Δp|", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, max(ctx_shift) * 1.25 + 0.02)

    ax = axes[2]
    add_group_bands(ax, len(labels), x, half_w=0.45)
    off_f1 = [s["official_macro_mean_pct"] for s in summaries]
    shuf_f1 = [s["perm_macro_mean_pct"] for s in summaries]
    b1 = ax.bar(x - w / 2, off_f1, width=w, color=NPG_BLUE, edgecolor="white", lw=0.7, label="官方顺序")
    b2 = ax.bar(x + w / 2, shuf_f1, width=w, color=NPG_TEAL, edgecolor="white", lw=0.7, hatch="///", label="20 次打乱均值")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    style_panel(ax, "C", "顺序对 Macro-F1 影响", title_x=0.105)
    ax.set_ylabel("Macro-F1（%）", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(50, max(off_f1) + 8.0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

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

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.05), constrained_layout=True)

    # Panel A: True-class probability
    ax = axes[0]
    ax.axvspan(42.0, 58.0, color="#EEF6F5", zorder=0)
    pa_all = np.array([m_a[str(k)]["p_true_all"]["mean"] * 100.0 for k in ks])
    pa_se = np.array([m_a[str(k)]["p_true_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])
    pe_all = np.array([m_e[str(k)]["p_true_all"]["mean"] * 100.0 for k in ks])
    pe_se = np.array([m_e[str(k)]["p_true_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])

    ax.fill_between(ratios_pct, pa_all - pa_se, pa_all + pa_se, color=NPG_RED, alpha=0.14, linewidth=0, zorder=2)
    ax.fill_between(ratios_pct, pe_all - pe_se, pe_all + pe_se, color=NPG_TEAL, alpha=0.14, linewidth=0, zorder=2)
    ax.plot(ratios_pct, pa_all, "-o", color=NPG_RED, lw=2.3, ms=6.6, markeredgecolor="white", markeredgewidth=1.0,
            label="对照 A·批原型（+6.01 个百分点）", zorder=4)
    ax.plot(ratios_pct, pe_all, "-s", color=NPG_TEAL, lw=2.3, ms=6.0, markeredgecolor="white", markeredgewidth=1.0,
            label=f"UniImb-MP（恒定 {pe_all[0]:.2f}%）", zorder=4)
    for idx, (x_v, y_v) in enumerate(zip(ratios_pct, pa_all)):
        dy = -0.68 if idx <= 1 else 0.56
        va = "top" if idx <= 1 else "bottom"
        ax.text(x_v, y_v + dy, f"{y_v:.2f}%", ha="center", va=va, fontsize=8.3, fontweight="bold", color="#B91C1C")
    style_panel(ax, "A", "真实类别预测概率变化（20 种子）")
    ax.set_xlabel("同批 31 张邻居图中的同类图数", fontsize=9.3)
    ax.set_ylabel("真实类别预测概率（%）", fontsize=9.3)
    ax.set_xticks(ratios_pct)
    ax.set_xticklabels([f"{k}/31\n({r:.0f}%)" for k, r in zip(ks, ratios_pct)], fontsize=8.5)
    ax.set_xlim(-8.5, 108.5)
    ax.set_ylim(55.0, 67.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5, loc="upper left")

    # Panel B: Target accuracy
    ax = axes[1]
    ax.axvspan(42.0, 58.0, color="#EEF6F5", zorder=0)
    aa_all = np.array([m_a[str(k)]["acc_all"]["mean"] * 100.0 for k in ks])
    aa_se = np.array([m_a[str(k)]["acc_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])
    ae_all = np.array([m_e[str(k)]["acc_all"]["mean"] * 100.0 for k in ks])
    ae_se = np.array([m_e[str(k)]["acc_all"]["sd"] * 100.0 / np.sqrt(20.0) for k in ks])

    ax.fill_between(ratios_pct, aa_all - aa_se, aa_all + aa_se, color=NPG_RED, alpha=0.14, linewidth=0, zorder=2)
    ax.fill_between(ratios_pct, ae_all - ae_se, ae_all + ae_se, color=NPG_TEAL, alpha=0.14, linewidth=0, zorder=2)
    ax.plot(ratios_pct, aa_all, "-o", color=NPG_RED, lw=2.3, ms=6.6, markeredgecolor="white", markeredgewidth=1.0,
            label="对照 A·批原型（+12.46 个百分点，293 次改判）", zorder=4)
    ax.plot(ratios_pct, ae_all, "-s", color=NPG_TEAL, lw=2.3, ms=6.0, markeredgecolor="white", markeredgewidth=1.0,
            label=f"UniImb-MP（恒定 {ae_all[0]:.2f}%，0 次改判）", zorder=4)
    ax.plot([50.0, 50.0], [59.0, 72.5], color=NPG_TEAL, linestyle="--", linewidth=0.95, alpha=0.75, zorder=1)
    ax.text(
        50.0, 60.5, "50/50 混合批\n改进版略高", ha="center", va="bottom", fontsize=8.1,
        color="#0F766E", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#99D6CC", linewidth=0.8),
    )
    for idx, (x_v, y_v) in enumerate(zip(ratios_pct, aa_all)):
        dy = -1.25 if idx <= 2 else 0.92
        va = "top" if idx <= 2 else "bottom"
        bbox_kw = dict(boxstyle="round,pad=0.12", facecolor="#EEF6F5", edgecolor="none") if idx == 2 else None
        ax.text(x_v, y_v + dy, f"{y_v:.2f}%", ha="center", va=va, fontsize=8.3, fontweight="bold", color="#B91C1C", bbox=bbox_kw, zorder=5)
    style_panel(ax, "B", "目标图分类准确率变化（40000 批次）")
    ax.set_xlabel("同批 31 张邻居图中的同类图数", fontsize=9.3)
    ax.set_ylabel("目标图分类准确率（%）", fontsize=9.3)
    ax.set_xticks(ratios_pct)
    ax.set_xticklabels([f"{k}/31\n({r:.0f}%)" for k, r in zip(ks, ratios_pct)], fontsize=8.5)
    ax.set_xlim(-8.5, 108.5)
    ax.set_ylim(59.0, 79.8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3, loc="upper left")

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
        ("A_oo", "原序验证\n原序测试"),
        ("A_os", "原序验证\n打乱测试"),
        ("A_so", "打乱验证\n原序测试"),
        ("A_ss", "打乱验证\n打乱测试"),
        ("E_reference", "UniImb-MP\n固定库"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

    ax = axes[0]
    ax.axvspan(2.5, 4.6, color="#EEF6F5", zorder=0)
    x = np.arange(len(protocols))
    w = 0.34
    mac_m = [mets[k]["macro_f1"]["mean"] * 100.0 for k, _ in protocols]
    mac_s = [mets[k]["macro_f1"]["sd"] * 100.0 for k, _ in protocols]
    bal_m = [mets[k]["balanced_acc"]["mean"] * 100.0 for k, _ in protocols]
    bal_s = [mets[k]["balanced_acc"]["sd"] * 100.0 for k, _ in protocols]

    b1 = ax.bar(x - w / 2, mac_m, yerr=mac_s, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": INK_MUTED},
                width=w, color=NPG_BLUE, edgecolor="white", lw=0.7, label="Macro-F1")
    b2 = ax.bar(x + w / 2, bal_m, yerr=bal_s, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": INK_MUTED},
                width=w, color=NPG_CYAN, edgecolor="white", lw=0.7, label="平衡准确率")
    for bars, errs in ((b1, mac_s), (b2, bal_s)):
        for rect, err in zip(bars, errs):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + err + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.axvline(2.5, color=NPG_TEAL, linestyle="--", linewidth=1.0)
    ax.text(3.5, 84.5, "完全无序对比区", ha="center", va="top", fontsize=8.0, color="#0F766E", fontweight="bold")
    style_panel(ax, "A", "验证与测试打乱对比（20 种子）")
    ax.set_ylabel("得分（%）", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in protocols], fontsize=8.1)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(52, 87.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2, loc="upper left", ncol=2)

    ax = axes[1]
    cmp_ss = cmps["A_ss_minus_E_reference"]["macro_f1"]
    deltas = -np.array(cmp_ss["delta"], dtype=float)
    seeds = np.arange(1, len(deltas) + 1)
    xs = np.arange(len(seeds))
    colors = [NPG_TEAL if d >= 0 else NPG_RED for d in deltas]
    ax.bar(xs, deltas, color=colors, edgecolor="white", lw=0.5, width=0.68)
    ax.axhline(0.0, color=INK_MUTED, linewidth=0.9)
    mean_d = float(deltas.mean())
    ax.axhline(mean_d, color=NPG_BLUE, linestyle="--", linewidth=1.2,
               label=f"均值差 {mean_d:+.2f} 个百分点（p = {cmp_ss['wilcoxon_exact_p']:.3f}）")
    style_panel(ax, "B", "双打乱下逐种子差值（UniImb-MP - 对照 A）")
    ax.set_xlabel("随机种子编号", fontsize=9.2)
    ax.set_ylabel("Macro-F1 差值（百分点）", fontsize=9.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in seeds], fontsize=7.9)
    lim = max(abs(deltas.min()), abs(deltas.max())) + 4.8
    ax.set_ylim(-lim, lim)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3, loc="upper right")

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
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_under("#F1F5F9")  # Soft neutral gray tile for exact 0-activation dead slots

    panels = (
        (axes[0], pa, act_a, "A", "对照 A·全局偏置（种子 2）", NPG_RED, "#FEF2F2", "#FECACA"),
        (axes[1], pe, act_e, "B", "UniImb-MP·逐头偏置（种子 2）", NPG_TEAL, "#ECFDF5", "#A7F3D0"),
    )
    for ax, probs, act, tag, title, badge_ink, badge_bg, badge_bd in panels:
        # Use pcolormesh with crisp white tile borders so every 4x16 cell is a distinct block
        H, K = probs.shape
        im = ax.pcolormesh(
            np.arange(K + 1), np.arange(H + 1), probs,
            cmap=cmap, vmin=1e-6, vmax=vmax,
            edgecolors="white", linewidth=1.3,
        )
        ax.invert_yaxis()
        # Mark exact zero-activation (dead) slots with subtle crisp '×'
        for h in range(H):
            for k in range(K):
                if probs[h, k] <= 1e-12:
                    ax.text(k + 0.5, h + 0.5, "×", ha="center", va="center", fontsize=8.5, color="#94A3B8", fontweight="bold")

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#94A3B8")
            spine.set_linewidth(0.85)

        dead_global = int(act["inactive_prototypes_global"])
        dead_slots = sum(int(v) for v in act["inactive_prototypes_per_head"])

        ax.text(
            0.0, 1.15, tag, transform=ax.transAxes,
            fontsize=10.2, fontweight="bold", color="#FFFFFF", ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.18", facecolor=NPG_BLUE, edgecolor="none"),
        )
        ax.text(
            0.065, 1.15, title, transform=ax.transAxes,
            fontsize=10.0, fontweight="bold", color=INK_DARK, ha="left", va="bottom",
        )
        ax.text(
            0.5, 1.03,
            f"未激活原型 {dead_global}/16 个  |  逐头空位（×）{dead_slots}/64 个",
            transform=ax.transAxes, fontsize=8.3, fontweight="bold", color=badge_ink,
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.24", facecolor=badge_bg, edgecolor=badge_bd, linewidth=0.8),
        )
        ax.set_xlabel("原型编号（0 - 15）", fontsize=9.2)
        ax.set_ylabel("注意力头", fontsize=9.2)
        ax.set_yticks(np.arange(H) + 0.5)
        ax.set_yticklabels([f"头 {h}" for h in range(H)], fontsize=8.8)
        ax.set_xticks(np.arange(0, K, 2) + 0.5)
        ax.set_xticklabels([str(i) for i in range(0, K, 2)], fontsize=8.6)
        ax.tick_params(length=0)

    cbar = fig.colorbar(im, ax=axes, fraction=0.023, pad=0.02, extend="min")
    cbar.outline.set_edgecolor("#94A3B8")
    cbar.set_label("单头激活概率（均匀值 0.0625，× 表示 0 激活）", fontsize=8.7)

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

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.95), constrained_layout=True)

    ax = axes[0]
    seeds = [int(r["seed"]) for r in ste_rows]
    d_ste = np.array([float(r["delta_macro_pp"]) for r in ste_rows], dtype=float)
    d_soft = np.array([float(r["delta_macro_pp"]) for r in soft_rows], dtype=float)
    xs = np.arange(len(seeds))
    w = 0.38
    ax.bar(xs - w / 2, d_ste, width=w, color=NPG_TEAL, edgecolor="white", lw=0.4,
           label=f"Sigmoid 求和（均值 {ste_sum['macro_f1']['mean_diff_pp']:+.2f}）")
    ax.bar(xs + w / 2, d_soft, width=w, color=NPG_SALMON, edgecolor="white", lw=0.4,
           label=f"Softmax（均值 {soft_sum['macro_f1']['mean_diff_pp']:+.2f}）")
    ax.axhline(0.0, color=INK_MUTED, linewidth=0.85)
    style_panel(ax, "A", "关掉原型分支后的 Macro-F1 变化")
    ax.set_xlabel("随机种子编号", fontsize=9.0)
    ax.set_ylabel("开启 - 关掉原型（百分点）", fontsize=9.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in seeds], fontsize=7.8)
    ax.set_ylim(min(d_ste.min(), d_soft.min()) - 0.8, max(d_ste.max(), d_soft.max()) + 2.2)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2, loc="upper right")

    ax = axes[1]
    order = [
        ("sigmoid_sum", "Sigmoid 求和\n（采用）"),
        ("sigmoid_mean", "Sigmoid 均值"),
        ("softmax_sqrtk", "Softmax-√K"),
        ("sigmoid_mean_sqrtk", "SigMean-√K"),
    ]
    xn = np.arange(len(order))
    add_group_bands(ax, len(order), xn, half_w=0.45)
    ratios = [norm_data[k]["proto_ratio_on"] * 100.0 for k, _ in order]
    gains = [norm_data[k]["delta_macro_pp"] for k, _ in order]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#64748B")
    b_r = ax.bar(xn - 0.19, ratios, width=0.36, color=NPG_CYAN, edgecolor="white", lw=0.7, label="原型相对主干幅度（%）")
    b_g = ax2.bar(xn + 0.19, gains, width=0.36, color=NPG_RED, edgecolor="white", lw=0.7, label="原型分支贡献（百分点）")
    ax2.axhline(0.0, color=INK_MUTED, linewidth=0.8)
    for rect in b_r:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=NPG_BLUE)
    for rect in b_g:
        h = rect.get_height()
        dy = 0.06 if h >= 0 else -0.08
        va = "bottom" if h >= 0 else "top"
        ax2.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:+.2f}", ha="center", va=va, fontsize=8.1, fontweight="bold", color="#B91C1C")
    style_panel(ax, "B", "四种原型聚合方式对比（前 3 种子）")
    ax.set_ylabel("原型相对主干幅度（%）", fontsize=9.0)
    ax2.set_ylabel("开启 - 关掉原型（百分点）", fontsize=9.0)
    ax.set_xticks(xn)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.1)
    ax.set_ylim(0, 29.5)
    ax2.set_ylim(-0.65, 2.05)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def plot_fig6_cross_dataset_and_topology(runs_root: Path, out_png: Path) -> bool:
    """Clean 3-block scientific layout (no confusing dual-axis): A top full-width, B & C bottom."""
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

    def same_sign_pct(jsonl_path: Path) -> float:
        rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return float(np.mean([r["same_sign_ratio"] * 100.0 for r in rows]))

    regimes = ["PROTEINS\n类别（20 种子）", "PROTEINS\n拓扑（5 种子）", "MUTAG\n类别（5 种子）", "PTC_MR\n类别（5 种子）"]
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
    a_diff_pct = [
        10603.0 / 205200.0 * 100.0,
        d_topo["models"]["A"]["diff_vs_off"] / d_topo["models"]["A"]["matched_predictions"] * 100.0,
        d_mut["models"]["A"]["diff_vs_off"] / d_mut["models"]["A"]["matched_predictions"] * 100.0,
        d_ptc["models"]["A"]["diff_vs_off"] / d_ptc["models"]["A"]["matched_predictions"] * 100.0,
    ]

    fig = plt.figure(figsize=(10.4, 5.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.14, wspace=0.10)

    # Block A (Top full-width): 4-scenario Macro-F1 in crisp NPG Red / Cyan / Teal
    ax_a = fig.add_subplot(gs[0, :])
    x_a = np.arange(len(regimes)) * 1.25
    add_group_bands(ax_a, len(regimes), x_a, half_w=0.56)
    w = 0.28
    b1 = ax_a.bar(x_a - w - 0.03, a_ord, width=w, color=NPG_RED, edgecolor="white", lw=0.8, label="对照 A（官方顺序）")
    b2 = ax_a.bar(x_a, a_shuf, width=w, color=NPG_CYAN, edgecolor="white", lw=0.8, hatch="///", label="对照 A（打乱测试）")
    b3 = ax_a.bar(x_a + w + 0.03, e_shuf, width=w, color=NPG_TEAL, edgecolor="white", lw=0.8, label="UniImb-MP（固定原型库）")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax_a.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    style_panel(ax_a, "A", "四个场景 Macro-F1 对比（官方顺序 vs 打乱测试 vs UniImb-MP）", title_x=0.030)
    ax_a.set_ylabel("Macro-F1（%）", fontsize=9.3)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([r.replace("\n", " · ") for r in regimes], fontsize=9.0, fontweight="bold")
    ax_a.set_xlim(-0.62, x_a[-1] + 0.62)
    ax_a.set_ylim(24, 102)
    ax_a.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6, loc="upper right", ncol=3)

    # Block B (Bottom-left): Load-balance dead epochs (single clean y-axis)
    ax_b = fig.add_subplot(gs[1, 0])
    x = np.arange(len(regimes))
    add_group_bands(ax_b, len(regimes), x, half_w=0.46)
    bars_b = ax_b.bar(x, a_ss, width=0.48, color=NPG_BLUE, edgecolor="white", lw=0.8, label="对照 A")
    for rect in bars_b:
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NPG_BLUE)
    ax_b.text(
        0.04, 0.91, "UniImb-MP 四个场景均为 0.0%", transform=ax_b.transAxes,
        fontsize=8.3, fontweight="bold", color="#0F766E", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.9),
    )
    style_panel(ax_b, "B", "对照 A 负载均衡空转轮次占比")
    ax_b.set_ylabel("同向减分轮次占比（%）", fontsize=9.2)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(regimes, fontsize=8.3)
    ax_b.set_ylim(0, 96)

    # Block C (Bottom-right): Shuffle prediction flip rate (single clean y-axis)
    ax_c = fig.add_subplot(gs[1, 1])
    add_group_bands(ax_c, len(regimes), x, half_w=0.46)
    bars_c = ax_c.bar(x, a_diff_pct, width=0.48, color=NPG_RED, edgecolor="white", lw=0.8, label="对照 A")
    for rect in bars_c:
        h = rect.get_height()
        ax_c.text(rect.get_x() + rect.get_width() / 2, h + 0.14, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#B91C1C")
    ax_c.text(
        0.96, 0.91, "UniImb-MP 四个场景均为 0.00%", transform=ax_c.transAxes,
        fontsize=8.3, fontweight="bold", color="#0F766E", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.9),
    )
    style_panel(ax_c, "C", "对照 A 20 次打乱测试改判率")
    ax_c.set_ylabel("重排改判率（%）", fontsize=9.2)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(regimes, fontsize=8.3)
    ax_c.set_ylim(0, 6.7)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def main() -> None:
    setup_cjk_style()
    parser = argparse.ArgumentParser(description="Build Nature NPG Chinese scientific figures for UniImb-MP")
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

    print("Generated NPG figures:", made)


if __name__ == "__main__":
    main()
