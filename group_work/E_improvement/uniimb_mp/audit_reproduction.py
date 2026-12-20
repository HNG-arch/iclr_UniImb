"""CPU-only audit of existing 20-seed PROTEINS reproduction evidence and official BalOpt properties.

Produces verifiable quantitative diagnostics directly from:
1. ``group_work/E_improvement/proteins_reproduction/evidence.tar.gz`` (20-seed splits, runs, epochs)
2. Official ``model/BalOpt.py`` vs. ``BalOptMP`` (synthetic load-balancing & batch-dependence checks)
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import tarfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from model.BalOpt import BalOpt as OfficialBalOpt
from uniimb_mp.balopt_mp import BalOptMP, update_routing_bias
from uniimb_mp.data_utils import compute_code_digests, strict_json_dumps
from uniimb_mp.splits_io import analyze_batch_label_purity


def audit_evidence_archive(archive_path: Path, batch_size: int = 32) -> Dict[str, object]:
    runs: Dict[int, dict] = {}
    splits: Dict[int, dict] = {}
    epochs_by_seed: Dict[int, List[dict]] = collections.defaultdict(list)

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or member.name.startswith("smoke_"):
                continue
            if member.name.endswith("runs.jsonl"):
                for line in tf.extractfile(member).read().decode("utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        runs[int(row["seed"])] = row
            elif member.name.endswith("splits.jsonl"):
                for line in tf.extractfile(member).read().decode("utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        splits[int(row["seed"])] = row
            elif member.name.endswith("epochs.jsonl"):
                for line in tf.extractfile(member).read().decode("utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        epochs_by_seed[int(row["seed"])].append(row)

    seeds = sorted(runs.keys())
    assert seeds == list(range(1, 21)), f"Expected seeds 1..20, got {seeds}"

    # 1. Test-set & validation-set single-class batch purity across all 20 seeds
    test_single_counts = []
    test_num_batches = []
    val_single_counts = []
    val_num_batches = []

    recalls_0, recalls_1, macros, micros = [], [], [], []
    best_epochs, stop_epochs = [], []
    val_loss_step_abs_diffs = []
    val_loss_stds_last100 = []

    for s in seeds:
        r = runs[s]
        sp = splits[s]
        truth = r["truth"]
        pred = r["pred"]

        # Test batch purity (sequential, shuffle=False)
        tp = analyze_batch_label_purity(truth, batch_size)
        test_single_counts.append(tp["single_class_batches"])
        test_num_batches.append(tp["num_batches"])

        # Validation batch purity (official upsample appends 240 copies of class 1 after [270 c0, 30 c1])
        val_labels_seq = [0] * sp["class_counts"]["validation"][0] + [1] * sp["class_counts"]["validation"][1]
        val_labels_up = val_labels_seq + [1] * (
            sp["class_counts"]["validation"][0] - sp["class_counts"]["validation"][1]
        )
        vp = analyze_batch_label_purity(val_labels_up, batch_size)
        val_single_counts.append(vp["single_class_batches"])
        val_num_batches.append(vp["num_batches"])

        cm = collections.Counter(zip(truth, pred))
        recalls_0.append(cm[0, 0] / (cm[0, 0] + cm[0, 1]))
        recalls_1.append(cm[1, 1] / (cm[1, 0] + cm[1, 1]))
        macros.append(r["macro"])
        micros.append(r["micro"])
        best_epochs.append(r["best_epoch"])
        stop_epochs.append(r["stop_epoch"])

        ep_losses = [e["val_loss"] for e in sorted(epochs_by_seed[s], key=lambda x: x["epoch"])]
        diffs = [abs(ep_losses[i] - ep_losses[i - 1]) for i in range(1, len(ep_losses))]
        val_loss_step_abs_diffs.append(statistics.fmean(diffs))
        val_loss_stds_last100.append(statistics.pstdev(ep_losses[-100:]))

    return {
        "num_seeds": len(seeds),
        "macro_f1_mean_pct": statistics.fmean(macros) * 100.0,
        "macro_f1_std_pct": statistics.pstdev(macros) * 100.0,
        "micro_f1_mean_pct": statistics.fmean(micros) * 100.0,
        "micro_f1_std_pct": statistics.pstdev(micros) * 100.0,
        "class0_recall_mean_pct": statistics.fmean(recalls_0) * 100.0,
        "class1_recall_mean_pct": statistics.fmean(recalls_1) * 100.0,
        "best_epoch_min": min(best_epochs),
        "best_epoch_max": max(best_epochs),
        "best_epoch_median": statistics.median(best_epochs),
        "stop_epoch_min": min(stop_epochs),
        "stop_epoch_max": max(stop_epochs),
        "val_loss_mean_abs_epoch_jump": statistics.fmean(val_loss_step_abs_diffs),
        "val_loss_mean_last100_std": statistics.fmean(val_loss_stds_last100),
        "test_batch_purity": {
            "batch_size": batch_size,
            "num_batches": sorted(set(test_num_batches)),
            "single_class_batches_per_seed": sorted(set(test_single_counts)),
            "seeds_with_16_of_17_single_class": sum(
                1 for a, b in zip(test_single_counts, test_num_batches) if a == 16 and b == 17
            ),
        },
        "val_upsampled_batch_purity": {
            "batch_size": batch_size,
            "num_batches": sorted(set(val_num_batches)),
            "single_class_batches_per_seed": sorted(set(val_single_counts)),
            "seeds_with_16_of_17_single_class": sum(
                1 for a, b in zip(val_single_counts, val_num_batches) if a == 16 and b == 17
            ),
        },
    }


@torch.no_grad()
def audit_official_vs_mp_modules() -> Dict[str, object]:
    """Synthetic CPU checks matching PROTEINS hyperparameters (B=32, 2N=64, H=4, K=16, TopK1=16, TopK2=8)."""
    dim, head, K, topk1, topk2, bs = 128, 4, 16, 16, 8, 32
    n_train_batch = 2 * bs

    # 1. Load-balancing update check across 3 seeds x 100 batches = 300 batches
    official_same_sign = 0
    fixed_same_sign = 0
    per_head_same_sign = 0
    min_count, max_count = 10**9, 0

    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        mod = OfficialBalOpt(dim, dim, K, head, topk2, topk1)
        mod.eval()
        bias_off = torch.zeros(K)
        bias_fix = torch.zeros(K)
        bias_ph = torch.zeros((head, K))
        for _ in range(100):
            x = torch.randn(n_train_batch, dim)
            _, topk_idx = mod(x, bias_off)
            merged = torch.bincount(topk_idx.reshape(-1), minlength=K)
            min_count = min(min_count, int(merged.min().item()))
            max_count = max(max_count, int(merged.max().item()))

            hc = torch.stack(
                [torch.bincount(topk_idx[:, h, :].reshape(-1), minlength=K) for h in range(head)], dim=0
            )
            _, info_off = update_routing_bias(
                bias_off,
                mode="official",
                step_size=0.001,
                num_prototypes=K,
                last_batch_counts=merged,
                batch_size=bs,
                topk_2=topk2,
                mixup_factor=2,
            )
            _, info_fix = update_routing_bias(
                bias_fix, mode="global_fixed", step_size=0.001, num_prototypes=K, epoch_head_counts=hc
            )
            _, info_ph = update_routing_bias(
                bias_ph, mode="per_head", step_size=0.001, num_prototypes=K, epoch_head_counts=hc
            )
            official_same_sign += int(info_off["all_same_sign"])
            fixed_same_sign += int(info_fix["all_same_sign"])
            per_head_same_sign += int(info_ph["all_same_sign"])

    # 2. Batch-peer dependence & single-sample runnability check (official vs persistent BalOptMP)
    torch.manual_seed(42)
    off = OfficialBalOpt(dim, dim, K, head, topk2, topk1).eval()
    mp = BalOptMP(dim, dim, K, head, topk2, topk1, memory_mode="frozen_train").eval()
    mp.load_state_dict(off.state_dict(), strict=False)

    # Build deterministic frozen prototype memory from synthetic "training set" of 540 graphs
    x_train = torch.randn(540, dim)
    _, x_val_tr, attn_tr = mp.project_qv(x_train)
    mp.set_frozen_memory_from_bank(attn_tr, x_val_tr, ref_batch_size=bs, mixup_factor=2)

    bias0 = torch.zeros(K)
    target_x = torch.randn(1, dim)
    off_outs = []
    mp_outs = []
    for ctx_seed in range(20):
        torch.manual_seed(100 + ctx_seed)
        peers = torch.randn(bs - 1, dim)
        batch_x = torch.cat([target_x, peers], dim=0)
        o_off, _ = off(batch_x, bias0)
        o_mp, _ = mp(batch_x, bias0)
        off_outs.append(o_off[0])
        mp_outs.append(o_mp[0])

    off_stack = torch.stack(off_outs, dim=0)
    mp_stack = torch.stack(mp_outs, dim=0)
    off_max_shift = float((off_stack.max(dim=0).values - off_stack.min(dim=0).values).abs().max().item())
    mp_max_shift = float((mp_stack.max(dim=0).values - mp_stack.min(dim=0).values).abs().max().item())

    # Single-sample inference check
    try:
        off(target_x, bias0)
        off_bs1_ok = True
        off_bs1_err = None
    except Exception as exc:
        off_bs1_ok = False
        off_bs1_err = f"{type(exc).__name__}: {exc}"

    mp_bs1_out, _ = mp(target_x, bias0)
    mp_bs1_vs_bs32 = float((mp_bs1_out[0] - mp_outs[0]).abs().max().item())

    return {
        "load_balance_300_batches": {
            "total_batches": 300,
            "merged_count_min": min_count,
            "merged_count_max": max_count,
            "official_target_used": topk2 * 2 * bs / K,
            "true_merged_target": topk2 * 2 * bs * head / K,
            "official_all_same_sign_batches": official_same_sign,
            "global_fixed_all_same_sign_batches": fixed_same_sign,
            "per_head_all_same_sign_batches": per_head_same_sign,
        },
        "batch_dependence_20_contexts": {
            "official_target_max_abs_shift": off_max_shift,
            "mp_frozen_target_max_abs_shift": mp_max_shift,
            "official_bs1_runnable": off_bs1_ok,
            "official_bs1_error": off_bs1_err,
            "mp_frozen_bs1_runnable": True,
            "mp_frozen_bs1_vs_bs32_max_abs_diff": mp_bs1_vs_bs32,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit 20-seed PROTEINS evidence & official BalOpt behavior")
    parser.add_argument(
        "--archive",
        type=Path,
        default=REPO_ROOT / "group_work" / "E_improvement" / "proteins_reproduction" / "evidence.tar.gz",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=THIS_DIR / "artifacts" / "local_audit_report.json",
    )
    args = parser.parse_args()

    report = {
        "evidence_archive": str(args.archive),
        "code_sha256": compute_code_digests(),
        "reproduction_20seed_audit": audit_evidence_archive(args.archive, batch_size=32),
        "synthetic_module_audit": audit_official_vs_mp_modules(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    text = strict_json_dumps(report, indent=2)
    args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
