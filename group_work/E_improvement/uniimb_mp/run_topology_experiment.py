"""Stage 4 topological-imbalance experiment runner for UniImb-MP.

Reuses official ``Split/Topology_split.py`` split logic (shared ``split_<mode>.pt`` across
all variants), aligns RNG isolation & padding decoupling with ``run_class_experiment.py``,
uses strict CUDA resolution and RFC-8259 JSON serialization, and saves checkpoints directly
compatible with ``eval_stability.py``.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.balopt_mp import compute_activation_metrics, update_routing_bias
from uniimb_mp.data_utils import (
    batch_to_device,
    compute_code_digests,
    isolate_rng_state,
    load_tu_dataset_local,
    make_loader,
    model_init_fingerprint,
    resolve_device_strict,
    seed_all,
    strict_json_dumps,
)
from uniimb_mp.model_mp import VARIANT_PRESETS, UniImbMP
from uniimb_mp.run_class_experiment import (
    append_jsonl,
    evaluate_model,
    evaluate_validation,
    git_revision,
    init_routing_bias,
    resolve_variant_config,
    train_one_epoch,
    training_tail,
    validation_loaders,
)
from uniimb_mp.splits_io import analyze_batch_label_purity, parse_seed_spec


def load_or_create_topology_split(dataset, split_file: Path, split_mode: str, seed_for_split: int = 42):
    """Load an existing topology split .pt file or deterministically create one via official Split/Topology_split.py."""
    from Split.Topology_split import get_split

    if split_file.exists():
        loaded = torch.load(split_file, map_location="cpu", weights_only=False)
        return (
            loaded["train_mask"].bool(),
            loaded["val_mask"].bool(),
            loaded["test_mask"].bool(),
            int(loaded["boundary_size"]),
        )

    seed_all(seed_for_split)
    train_mask, val_mask, test_mask, boundary_size, _ = get_split(
        dataset, from_head=True, mode=split_mode
    )
    split_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_mask": train_mask.cpu(),
            "val_mask": val_mask.cpu(),
            "test_mask": test_mask.cpu(),
            "boundary_size": int(boundary_size),
        },
        split_file,
    )
    return train_mask.bool(), val_mask.bool(), test_mask.bool(), int(boundary_size)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run UniImb-MP topological-imbalance experiments (Stage 4)")
    parser.add_argument("--variant", type=str, default="E_frozen", choices=sorted(VARIANT_PRESETS.keys()))
    parser.add_argument("--dataset", type=str, default="PROTEINS")
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "data" / "TU")
    parser.add_argument("--split_mode", type=str, default="high", choices=["low", "medium", "high"])
    parser.add_argument("--split_file", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="1-5")

    # Defaults match Topology.sh PROTEINS line 6
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--early_stopping", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--head", type=int, default=4)
    parser.add_argument("--Prototypes", type=int, default=16)
    parser.add_argument("--TopK_1", type=int, default=32)
    parser.add_argument("--TopK_2", type=int, default=8)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--n_hidden", type=int, default=128)
    parser.add_argument("--bb", type=str, default="gin", choices=["gin", "gcn", "sage"])
    parser.add_argument("--Pertu", type=int, default=1)
    parser.add_argument("--pos_enc", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--memory_error", action="store_true", default=True)
    parser.add_argument("--no_memory_error", dest="memory_error", action="store_false")
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--scheduler", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda:0")

    # UniImb-MP fine-grained overrides
    parser.add_argument("--eval_pertu", type=int, default=None, choices=[0, 1])
    parser.add_argument("--balance_mode", type=str, default=None, choices=["official", "global_fixed", "per_head"])
    parser.add_argument("--memory_mode", type=str, default=None, choices=["batch", "frozen_train", "ema"])
    parser.add_argument("--proto_agg", type=str, default=None, choices=["sigmoid_sum", "sigmoid_mean", "softmax"])
    parser.add_argument("--val_eval_mode", choices=["official", "shuffled_fixed_k"], default="official")
    parser.add_argument("--val_num_perms", type=int, default=5)
    parser.add_argument(
        "--train_pad_mode",
        type=str,
        default=None,
        choices=["official_pad", "real_last_batch", "masked_pad", "drop_short_tail"],
        help=(
            "Training tail-batch handling: official_pad, real_last_batch (recommended), "
            "drop_short_tail (only if TopK is infeasible), or masked_pad."
        ),
    )
    parser.add_argument("--isolate_eval_rng", type=int, default=None, choices=[0, 1])
    parser.add_argument("--ema_decay", type=float, default=0.95)
    parser.add_argument("--ema_train_read", type=str, default="batch", choices=["batch", "ste_blend"])
    parser.add_argument("--eval_use_bias", type=int, default=1, choices=[0, 1])
    parser.add_argument("--phi", type=float, default=0.001)
    parser.add_argument("--save_checkpoints", action="store_true", default=True)
    parser.add_argument("--no_save_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = resolve_variant_config(args)
    seeds = parse_seed_spec(args.seeds)

    out_dir = Path(args.output_dir)
    epochs_log = out_dir / "epochs.jsonl"
    runs_log = out_dir / "runs.jsonl"

    existing = [p for p in (epochs_log, runs_log) if p.exists() and p.stat().st_size > 0]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output logs already exist in {out_dir} ({[p.name for p in existing]}). "
            "Use a new --output_dir or pass --overwrite to replace them."
        )

    device = resolve_device_strict(args.device)

    out_dir.mkdir(parents=True, exist_ok=True)
    for p in existing:
        p.unlink()
    ckpt_dir = out_dir / "checkpoints"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    from generator import cal_imbalance_ratio

    dataset, args.n_feat, args.n_class = load_tu_dataset_local(
        args.dataset, pos_enc_dim=args.pos_enc, data_root=args.data_root, skip_lappe=bool(args.memory_error)
    )
    split_file = (
        args.split_file
        if args.split_file is not None
        else (args.data_root / args.dataset / f"split_{args.split_mode}.pt")
    )
    train_mask, val_mask, test_mask, boundary_size = load_or_create_topology_split(
        dataset, split_file, args.split_mode
    )

    train_indices = torch.where(train_mask)[0].tolist()
    val_indices = torch.where(val_mask)[0].tolist()
    test_indices = torch.where(test_mask)[0].tolist()
    assert sorted(train_indices + val_indices + test_indices) == list(range(len(dataset)))

    train_raw = dataset[train_mask]
    val_raw = dataset[val_mask]
    test_raw = dataset[test_mask]
    head_avg, tail_avg, topo_imb_ratio = cal_imbalance_ratio(train_raw, boundary_size)

    split_record = {
        "split_mode": args.split_mode,
        "boundary_size": boundary_size,
        "head_avg": float(head_avg),
        "tail_avg": float(tail_avg),
        "topo_imbalance_ratio": float(topo_imb_ratio),
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices,
    }

    meta = {
        "task": "topology_imbalance",
        "variant": args.variant,
        "resolved_config": cfg,
        "dataset": args.dataset,
        "split_file": str(split_file),
        "split_stats": {k: v for k, v in split_record.items() if k not in {"train", "validation", "test"}},
        "seeds": seeds,
        "git_revision": git_revision(),
        "code_sha256": compute_code_digests(),
        "device": str(device),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "config.json").write_text(strict_json_dumps(meta, indent=2) + "\n", encoding="utf-8")

    train_pad_mode = str(cfg["train_pad_mode"])
    train_pad = train_pad_mode in ("official_pad", "masked_pad")
    eval_pad = cfg["memory_mode"] == "batch"
    isolate_eval = bool(cfg["isolate_eval_rng"]) or args.val_eval_mode == "shuffled_fixed_k"
    if args.val_eval_mode == "shuffled_fixed_k":
        meta["validation_rng"] = dict(
            generator="numpy.default_rng",
            seed_offset=50000,
            loader_seed="20000 + seed * 100 + k",
            k=args.val_num_perms,
        )

    train_list = list(train_raw)
    val_list = list(val_raw)
    test_list = list(test_raw)

    tail_info = training_tail(len(train_list), args.batch_size, args.alpha, args.TopK_1, train_pad_mode)
    meta.update(tail_info)
    (out_dir / "config.json").write_text(strict_json_dumps(meta, indent=2) + "\n", encoding="utf-8")

    csv_rows: List[dict] = []
    macros, micros, bal_accs, aurocs = [], [], [], []

    for seed in seeds:
        t0 = time.time()
        seed_all(seed)

        train_loader = make_loader(
            train_list,
            args.batch_size,
            shuffle=True,
            pad_to_batch_size=train_pad,
            drop_last=tail_info["train_drop_last"],
        )
        train_mem_loader = make_loader(
            train_list,
            args.batch_size,
            shuffle=False,
            pad_to_batch_size=False,
            generator_seed=10000 + seed if isolate_eval else None,
        )
        val_loaders = validation_loaders(val_list, args, seed, eval_pad, isolate_eval)
        test_loader = make_loader(
            test_list,
            args.batch_size,
            shuffle=False,
            pad_to_batch_size=eval_pad,
            generator_seed=30000 + seed if isolate_eval else None,
        )

        model = UniImbMP(
            args,
            eval_pertu=bool(cfg["eval_pertu"]),
            memory_mode=str(cfg["memory_mode"]),
            proto_agg=str(cfg["proto_agg"]),
            ema_decay=float(cfg["ema_decay"]),
            ema_train_read=str(cfg["ema_train_read"]),
            eval_use_bias=bool(cfg["eval_use_bias"]),
        ).to(device)
        init_fp = model_init_fingerprint(model)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
        bias = init_routing_bias(str(cfg["balance_mode"]), args.head, args.Prototypes, device)

        best_val_loss = math.inf
        best_epoch = 0
        best_test_eval: Optional[Dict[str, object]] = None
        best_state = None
        best_bias = None
        best_diag = None
        epoch1_first_batch_ids: List[int] = []
        val_loss_hist: List[float] = []
        same_sign_epochs = 0

        for epoch in range(args.epochs):
            train_loss, last_counts, epoch_head_counts, train_balopt, first_ids = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                args,
                device,
                bias,
                train_pad_mode=train_pad_mode,
            )
            if epoch == 0:
                epoch1_first_batch_ids = first_ids

            with isolate_rng_state(isolate_eval):
                mem_info: Dict[str, object] = {}
                if cfg["memory_mode"] == "frozen_train":
                    mem_info = model.refresh_prototype_memory(
                        train_mem_loader,
                        device,
                        ref_batch_size=args.batch_size,
                        mixup_factor=2 if args.alpha > 0 else 1,
                        batch_to_gpu_fn=batch_to_device,
                    )

                val_eval = evaluate_validation(model, val_loaders, args, device, bias)
                act_metrics = compute_activation_metrics(epoch_head_counts)

                is_best = val_eval["loss"] < best_val_loss
                if is_best:
                    best_val_loss = float(val_eval["loss"])
                    best_epoch = epoch + 1
                    best_test_eval = evaluate_model(model, test_loader, args, device, bias)
                    best_bias = bias.detach().cpu().clone()
                    best_diag = {
                        "activation": act_metrics,
                        "train_balopt": train_balopt,
                        "val_balopt": val_eval["eval_balopt"],
                        "test_balopt": best_test_eval["eval_balopt"],
                        "memory": mem_info,
                    }
                    if args.save_checkpoints:
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            bias, bias_info = update_routing_bias(
                bias,
                mode=str(cfg["balance_mode"]),
                step_size=float(cfg["phi"]),
                num_prototypes=args.Prototypes,
                last_batch_counts=last_counts,
                epoch_head_counts=epoch_head_counts,
                batch_size=args.batch_size,
                topk_2=args.TopK_2,
                mixup_factor=2 if args.alpha > 0 else 1,
            )
            if bias_info["all_same_sign"]:
                same_sign_epochs += 1

            append_jsonl(
                epochs_log,
                {
                    "seed": seed,
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": float(val_eval["loss"]),
                    "val_macro": float(val_eval["F1-macro"]),
                    "val_micro": float(val_eval["F1-micro"]),
                    "is_best": is_best,
                    "global_entropy_norm": act_metrics["global_entropy_norm"],
                    "per_head_entropy_mean": act_metrics["per_head_entropy_mean"],
                    "per_head_entropy_min": act_metrics["per_head_entropy_min"],
                    "inactive_prototypes_global": act_metrics["inactive_prototypes_global"],
                    "inactive_prototypes_per_head": act_metrics["inactive_prototypes_per_head"],
                    "all_same_sign": bias_info["all_same_sign"],
                    "sigmoid_beta_mean": float(np.mean(train_balopt["sigmoid_beta"])),
                    "train_proto_to_x_norm_ratio": train_balopt["train_proto_to_x_norm_ratio_mean"],
                    "val_proto_to_x_norm_ratio": val_eval["eval_balopt"]["eval_proto_to_x_norm_ratio_mean"],
                },
            )

            val_loss_hist.append(float(val_eval["loss"]))
            if args.early_stopping > 0 and epoch > args.epochs // 2:
                tmp = torch.tensor(val_loss_hist[-(args.early_stopping + 1) : -1], dtype=torch.float32)
                if val_eval["loss"] > tmp.mean().item():
                    break

        stop_epoch = epoch + 1
        assert best_test_eval is not None and best_bias is not None

        if args.save_checkpoints and best_state is not None:
            torch.save(
                {
                    "seed": seed,
                    "variant": args.variant,
                    "resolved_config": cfg,
                    "best_epoch": best_epoch,
                    "stop_epoch": stop_epoch,
                    "val_loss": best_val_loss,
                    "model_state_dict": best_state,
                    "bias": best_bias,
                    "args": meta["args"],
                    "split": split_record,
                    "init_fingerprint": init_fp,
                    "epoch1_first_batch_ids": epoch1_first_batch_ids,
                    "best_diag": best_diag,
                    "code_sha256": meta["code_sha256"],
                },
                ckpt_dir / f"best_seed{seed}.pt",
            )

        truth = np.array(best_test_eval["truth"])
        pred = np.array(best_test_eval["pred"])
        probs = np.array(best_test_eval["probs"])

        macro = float(best_test_eval["F1-macro"])
        micro = float(best_test_eval["F1-micro"])
        bal_acc = float(balanced_accuracy_score(truth, pred))
        try:
            auroc: Optional[float] = float(roc_auc_score(np.eye(args.n_class)[truth], probs, multi_class="ovr"))
        except ValueError:
            auroc = None

        test_sizes = np.array([int(g.num_nodes) for g in test_list])
        tail_mask = test_sizes <= boundary_size
        head_mask = ~tail_mask
        tail_micro: Optional[float] = float((truth[tail_mask] == pred[tail_mask]).mean()) if tail_mask.any() else None
        head_micro: Optional[float] = float((truth[head_mask] == pred[head_mask]).mean()) if head_mask.any() else None

        macros.append(macro)
        micros.append(micro)
        bal_accs.append(bal_acc)
        if auroc is not None:
            aurocs.append(auroc)
        elapsed = time.time() - t0

        append_jsonl(
            runs_log,
            {
                **tail_info,
                "val_eval_mode": args.val_eval_mode,
                "seed": seed,
                "variant": args.variant,
                "best_epoch": best_epoch,
                "stop_epoch": stop_epoch,
                "val_loss": best_val_loss,
                "macro": macro,
                "micro": micro,
                "balanced_accuracy": bal_acc,
                "auroc": auroc,
                "head_micro_f1": head_micro,
                "tail_micro_f1": tail_micro,
                "same_sign_epochs": same_sign_epochs,
                "same_sign_ratio": same_sign_epochs / stop_epoch,
                "init_fingerprint": init_fp,
                "epoch1_first_batch_ids": epoch1_first_batch_ids,
                "best_diag": best_diag,
                "test_purity": analyze_batch_label_purity(truth.tolist(), args.batch_size),
                "elapsed_sec": round(elapsed, 2),
                "pred": pred.tolist(),
                "truth": truth.tolist(),
            },
        )
        csv_rows.append(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "stop_epoch": stop_epoch,
                "val_loss": best_val_loss,
                "macro_f1": macro,
                "micro_f1": micro,
                "balanced_accuracy": bal_acc,
                "auroc": "" if auroc is None else auroc,
                "head_micro_f1": "" if head_micro is None else head_micro,
                "tail_micro_f1": "" if tail_micro is None else tail_micro,
            }
        )
        print(
            f"[topo:{args.variant}] seed={seed} best_ep={best_epoch}/{stop_epoch} "
            f"macro={macro*100:.2f}% micro={micro*100:.2f}% ({elapsed:.1f}s)",
            flush=True,
        )

    with (out_dir / "seeds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {
        "task": "topology_imbalance",
        "variant": args.variant,
        "dataset": args.dataset,
        "split_mode": args.split_mode,
        "num_seeds": len(seeds),
        "macro_f1_mean_pct": float(np.mean(macros) * 100.0),
        "macro_f1_std_pct": float(np.std(macros, ddof=0) * 100.0),
        "micro_f1_mean_pct": float(np.mean(micros) * 100.0),
        "micro_f1_std_pct": float(np.std(micros, ddof=0) * 100.0),
        "balanced_acc_mean_pct": float(np.mean(bal_accs) * 100.0),
        "auroc_mean_pct": float(np.mean(aurocs) * 100.0) if aurocs else None,
        "code_sha256": meta["code_sha256"],
    }
    (out_dir / "summary.json").write_text(strict_json_dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE [topo:{args.variant}] Macro-F1: {summary['macro_f1_mean_pct']:.2f} ± {summary['macro_f1_std_pct']:.2f} | "
        f"Micro-F1: {summary['micro_f1_mean_pct']:.2f} ± {summary['micro_f1_std_pct']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
