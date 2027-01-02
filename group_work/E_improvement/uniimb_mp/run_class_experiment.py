"""Unified class-imbalance experiment runner for UniImb-MP (Stages 1, 2, and 3).

Supports:
- Exact baseline reproduction (matching official RNG consumption, init weights, and padding)
- Controlled ablation chain A -> B -> C -> D_frozen / D_ema -> E_frozen / E_ema with decoupled
  padding policy and isolated evaluation/refresh RNG states
- Strict JSON serialization (never emits NaN/Infinity), code SHA256 digests, and overwrite guard
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.balopt_mp import BalOptMP, compute_activation_metrics, update_routing_bias
from uniimb_mp.data_utils import (
    batch_to_device,
    build_valid_mixup_index,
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
from uniimb_mp.splits_io import (
    analyze_batch_label_purity,
    load_splits_map,
    parse_seed_spec,
    verify_split,
)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(strict_json_dumps(row) + "\n")


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def init_routing_bias(balance_mode: str, head: int, num_prototypes: int, device: torch.device) -> torch.Tensor:
    if balance_mode == "per_head":
        return torch.zeros((head, num_prototypes), device=device)
    return torch.zeros((num_prototypes,), device=device)


def accumulate_head_counts(
    head_counts: torch.Tensor,
    topk_indices: torch.Tensor,
    valid_mask_2n: Optional[torch.Tensor],
    num_prototypes: int,
) -> None:
    """Accumulate per-head activation counts ``(H, K)`` from ``topk_indices`` ``(N, H, TopK_2)``."""
    selected = topk_indices[valid_mask_2n] if valid_mask_2n is not None else topk_indices
    num_heads = selected.shape[1]
    for h in range(num_heads):
        c_h = torch.bincount(selected[:, h, :].reshape(-1), minlength=num_prototypes)
        head_counts[h] += c_h.to(head_counts.device)


def train_one_epoch(
    model: UniImbMP,
    train_loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    args,
    device: torch.device,
    bias: torch.Tensor,
    *,
    train_pad_mode: str,
) -> Tuple[float, torch.Tensor, torch.Tensor, Dict[str, object], List[int]]:
    """Train one epoch with consistent valid-sample semantics across loss, DBP, EMA, and counts.

    Args:
        train_pad_mode:
            * ``official_pad``: Official repeat-padding, unmasked v_batch/loss/counts.
            * ``real_last_batch``: No repeat-padding on training batches; every row is real.
            * ``masked_pad``: Repeat-padded batch with strict ``valid_mask`` isolation on Mixup,
              prototype perception ``v_batch``, EMA update, loss, and head counts.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    epoch_head_counts = torch.zeros((args.head, args.Prototypes), dtype=torch.long, device=device)
    last_batch_merged_counts = torch.zeros((args.Prototypes,), dtype=torch.long, device=device)
    first_batch_graph_ids: List[int] = []

    ratio_sum = 0.0
    v_norm_sum = 0.0
    last_balopt_diag: Dict[str, object] = {}

    use_mask = train_pad_mode == "masked_pad"

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx == 0 and "graph_ids" in batch:
            first_batch_graph_ids = [int(v) for v in batch["graph_ids"]]

        batch_to_device(batch, device)
        data = batch["data"]
        train_idx = batch["train_idx"]
        batch_size = int(data.y.shape[0])
        valid_len = int(train_idx.shape[0])

        index = build_valid_mixup_index(batch_size, valid_len, respect_valid_len=use_mask)

        valid_mask = None
        if use_mask:
            valid_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            valid_mask[train_idx] = True

        logits, topk_indices = model(
            data,
            data.x,
            data.pos_enc,
            data.adj_t,
            data.ptr,
            index,
            bias,
            args.alpha,
            valid_mask=valid_mask,
        )

        # Official last-batch merged count (mirrors main_class_imbalance.py line 106)
        last_batch_merged_counts = torch.bincount(
            topk_indices.reshape(-1), minlength=args.Prototypes
        )

        # Full-epoch valid-sample per-head counts
        if use_mask and valid_mask is not None:
            valid_mask_2n = (
                torch.cat([valid_mask, valid_mask[index]], dim=0)
                if args.alpha > 0
                else valid_mask
            )
        else:
            valid_mask_2n = None
        accumulate_head_counts(epoch_head_counts, topk_indices, valid_mask_2n, args.Prototypes)

        # Classification loss on original rows (consistent with valid_mask under masked_pad)
        if use_mask:
            loss = F.nll_loss(logits[:batch_size, : args.n_class][train_idx], data.y[train_idx])
        else:
            loss = F.nll_loss(logits[:batch_size, : args.n_class], data.y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if args.scheduler:
            scheduler.step()

        total_loss += float(loss.item())
        num_batches += 1

        last_balopt_diag = dict(model.DBP.balopt.last_diag)
        ratio_sum += float(last_balopt_diag["proto_to_x_norm_ratio"])
        v_norm_sum += float(last_balopt_diag["v_proto_norm"])

    avg_loss = total_loss / max(num_batches, 1)
    train_balopt_summary = {
        "sigmoid_alpha": last_balopt_diag.get("sigmoid_alpha", []),
        "sigmoid_beta": last_balopt_diag.get("sigmoid_beta", []),
        "train_proto_to_x_norm_ratio_mean": ratio_sum / max(num_batches, 1),
        "train_v_proto_norm_mean": v_norm_sum / max(num_batches, 1),
        "last_batch_proto_to_x_norm_ratio": last_balopt_diag.get("proto_to_x_norm_ratio", 0.0),
        "last_batch_v_proto_norm": last_balopt_diag.get("v_proto_norm", 0.0),
    }
    return avg_loss, last_batch_merged_counts, epoch_head_counts, train_balopt_summary, first_batch_graph_ids


@torch.no_grad()
def evaluate_model(
    model: UniImbMP,
    data_loader,
    args,
    device: torch.device,
    bias: torch.Tensor,
) -> Dict[str, object]:
    model.eval()
    preds: List[int] = []
    truths: List[int] = []
    probs_all: List[List[float]] = []
    total_loss = 0.0
    num_batches = 0
    eval_ratio_sum = 0.0
    eval_v_norm_sum = 0.0
    last_eval_diag: Dict[str, object] = {}

    for batch in data_loader:
        batch_to_device(batch, device)
        data = batch["data"]
        train_idx = batch["train_idx"]
        logits, _ = model(
            data,
            data.x,
            data.pos_enc,
            data.adj_t,
            data.ptr,
            None,
            bias,
            alpha=0.0,
        )
        logits_valid = logits[:, : args.n_class][train_idx]
        y_valid = data.y[train_idx]
        loss = F.nll_loss(logits_valid, y_valid)
        total_loss += float((loss * train_idx.shape[0]).item())
        num_batches += 1

        last_eval_diag = dict(model.DBP.balopt.last_diag)
        eval_ratio_sum += float(last_eval_diag["proto_to_x_norm_ratio"])
        eval_v_norm_sum += float(last_eval_diag["v_proto_norm"])

        probs = torch.exp(logits_valid)
        preds.extend(logits_valid.argmax(dim=-1).cpu().tolist())
        truths.extend(y_valid.cpu().tolist())
        probs_all.extend(probs.cpu().tolist())

    f1_per_class = f1_score(
        truths, preds, labels=np.arange(0, args.n_class), average=None, zero_division=0
    )
    micro = float((np.array(preds) == np.array(truths)).mean())
    macro = float(np.mean(f1_per_class))
    return {
        "loss": total_loss / max(num_batches, 1),
        "F1-macro": macro,
        "F1-micro": micro,
        "F1-per-class": [float(v) for v in f1_per_class],
        "pred": preds,
        "truth": truths,
        "probs": probs_all,
        "eval_balopt": {
            "eval_proto_to_x_norm_ratio_mean": eval_ratio_sum / max(num_batches, 1),
            "eval_v_proto_norm_mean": eval_v_norm_sum / max(num_batches, 1),
            "used_persistent_memory": bool(last_eval_diag.get("used_persistent_memory", False)),
            "sigmoid_alpha": last_eval_diag.get("sigmoid_alpha", []),
            "sigmoid_beta": last_eval_diag.get("sigmoid_beta", []),
        },
    }


def training_tail(n, batch_size, alpha, topk, mode):
    tail = n % batch_size
    drop = mode == "drop_short_tail" and 0 < tail * (2 if alpha > 0 else 1) < topk
    if drop and n == tail:
        raise ValueError("Dropping the tail would remove the entire training set")
    return dict(train_drop_last=drop, dropped_tail_graphs_per_epoch=tail if drop else 0)


def validation_loaders(graphs, args, seed, eval_pad, isolate_eval):
    common = dict(batch_size=args.batch_size, shuffle=False, pad_to_batch_size=eval_pad)
    if args.val_eval_mode == "official":
        return [make_loader(graphs, generator_seed=20000 + seed if isolate_eval else None, **common)]
    if args.val_num_perms < 1:
        raise ValueError("val_num_perms must be positive")
    with isolate_rng_state(True):
        rng = np.random.default_rng(50000 + seed)
        return [
            make_loader([graphs[i] for i in rng.permutation(len(graphs))],
                        generator_seed=20000 + seed * 100 + k, **common)
            for k in range(args.val_num_perms)
        ]


def evaluate_validation(model, loaders, args, device, bias):
    results = [evaluate_model(model, loader, args, device, bias) for loader in loaders]
    metrics = {key: float(np.mean([r[key] for r in results])) for key in ("loss", "F1-macro", "F1-micro")}
    diag = dict(results[0]["eval_balopt"])
    for key in ("eval_proto_to_x_norm_ratio_mean", "eval_v_proto_norm_mean"):
        diag[key] = float(np.mean([r["eval_balopt"][key] for r in results]))
    losses = [r["loss"] for r in results]
    return dict(metrics, eval_balopt=diag, val_loss_perm_std=float(np.std(losses)), losses=losses)


def resolve_variant_config(args) -> Dict[str, object]:
    cfg = dict(VARIANT_PRESETS[args.variant])
    if args.eval_pertu is not None:
        cfg["eval_pertu"] = bool(args.eval_pertu)
    if args.balance_mode is not None:
        cfg["balance_mode"] = args.balance_mode
    if args.memory_mode is not None:
        cfg["memory_mode"] = args.memory_mode
    if args.proto_agg is not None:
        cfg["proto_agg"] = args.proto_agg
    if args.train_pad_mode is not None:
        cfg["train_pad_mode"] = args.train_pad_mode
    if args.isolate_eval_rng is not None:
        cfg["isolate_eval_rng"] = bool(args.isolate_eval_rng)
    cfg["ema_decay"] = float(args.ema_decay)
    cfg["ema_train_read"] = args.ema_train_read
    cfg["eval_use_bias"] = bool(args.eval_use_bias)
    cfg["phi"] = float(args.phi)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run UniImb-MP class-imbalance experiments")
    parser.add_argument("--variant", type=str, default="E_frozen", choices=sorted(VARIANT_PRESETS.keys()))
    parser.add_argument("--dataset", type=str, default="PROTEINS")
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "data" / "TU")
    parser.add_argument(
        "--splits_source",
        type=Path,
        default=REPO_ROOT / "group_work" / "E_improvement" / "proteins_reproduction" / "evidence.tar.gz",
        help="Fixed split source (.tar.gz / .jsonl / .json / dir). Pass 'none' to use official shuffle() only.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="1,2,3")

    # Core UniImb hyperparameters (defaults match Class.sh PROTEINS line 12)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--early_stopping", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_train", type=int, default=300)
    parser.add_argument("--num_val", type=int, default=300)
    parser.add_argument("--imb_ratio", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--head", type=int, default=4)
    parser.add_argument("--Prototypes", type=int, default=16)
    parser.add_argument("--TopK_1", type=int, default=16)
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
    parser.add_argument("--proto_agg", type=str, default=None, choices=BalOptMP.VALID_PROTO_AGGS)
    parser.add_argument("--val_eval_mode", choices=["official", "shuffled_fixed_k"], default="official")
    parser.add_argument("--val_num_perms", type=int, default=5)
    parser.add_argument(
        "--train_pad_mode",
        type=str,
        default=None,
        choices=["official_pad", "real_last_batch", "masked_pad", "drop_short_tail"],
        help=(
            "Training tail-batch handling: official_pad (official repeat padding), "
            "real_last_batch (default for ablations), drop_short_tail (only if TopK is infeasible), or masked_pad "
            "(experimental: masks DBP/EMA/loss only; GNN BatchNorm still sees padded nodes)."
        ),
    )
    parser.add_argument("--isolate_eval_rng", type=int, default=None, choices=[0, 1])
    parser.add_argument("--ema_decay", type=float, default=0.95)
    parser.add_argument("--ema_train_read", type=str, default="batch", choices=["batch", "ste_blend"])
    parser.add_argument("--eval_use_bias", type=int, default=1, choices=[0, 1])
    parser.add_argument("--phi", type=float, default=0.001)
    parser.add_argument("--sync_official_shuffle_rng", type=int, default=1, choices=[0, 1])
    parser.add_argument("--save_checkpoints", action="store_true", default=True)
    parser.add_argument("--no_save_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser


def resolve_binary_quotas(c_train_num, c_val_num, n_data, n_class: int):
    """Reverse binary class quotas if upstream convention exhausts a class (e.g. DD: 540 > 487)."""
    tr = list(c_train_num)
    va = list(c_val_num)
    reversed_flag = False
    if n_class == 2 and any(t + v >= int(c) for t, v, c in zip(tr, va, n_data)):
        tr, va = tr[::-1], va[::-1]
        reversed_flag = True
    if any(t + v >= int(c) or min(t, v) < 1 for t, v, c in zip(tr, va, n_data)):
        raise ValueError(f"Infeasible class quotas: train={tr}, val={va}, n_data={list(n_data)}")
    return tr, va, reversed_flag


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = resolve_variant_config(args)
    seeds = parse_seed_spec(args.seeds)

    out_dir = Path(args.output_dir)
    epochs_log = out_dir / "epochs.jsonl"
    runs_log = out_dir / "runs.jsonl"
    splits_log = out_dir / "splits.jsonl"

    # Check existing outputs BEFORE writing config.json so rejected runs never touch prior artifacts.
    existing = [p for p in (epochs_log, runs_log, splits_log) if p.exists() and p.stat().st_size > 0]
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

    from generator import get_class_num, shuffle as official_shuffle, upsample

    dataset, args.n_feat, args.n_class = load_tu_dataset_local(
        args.dataset, pos_enc_dim=args.pos_enc, data_root=args.data_root, skip_lappe=bool(args.memory_error)
    )
    labels = [int(data.y.item()) for data in dataset]
    args.y = torch.tensor(labels, dtype=torch.long)

    n_data = np.array([labels.count(c) for c in range(args.n_class)])
    if args.dataset in ["IMDB-MULTI", "COLLAB", "ENZYMES", "Synthie"]:
        args.num_train = int(len(dataset) * 0.25)
        args.num_val = int(len(dataset) * 0.1 / args.n_class)
    raw_train_num, raw_val_num = get_class_num(
        args.imb_ratio, args.num_train, args.num_val, args.dataset, args.n_class, n_data
    )
    args.c_train_num, args.c_val_num, quota_reversed = resolve_binary_quotas(
        raw_train_num, raw_val_num, n_data, args.n_class
    )
    if quota_reversed:
        print(
            f"Adjusted binary quotas for {args.dataset} to retain both test classes: "
            f"train={args.c_train_num}, val={args.c_val_num}",
            flush=True,
        )

    use_fixed_splits = str(args.splits_source).lower() != "none"
    splits_map = load_splits_map(args.splits_source) if use_fixed_splits else {}

    meta = {
        "variant": args.variant,
        "resolved_config": cfg,
        "dataset": args.dataset,
        "seeds": seeds,
        "use_fixed_splits": use_fixed_splits,
        "splits_source": str(args.splits_source),
        "quota_reversed": quota_reversed,
        "git_revision": git_revision(),
        "code_sha256": compute_code_digests(),
        "device": str(device),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "y"},
    }
    (out_dir / "config.json").write_text(strict_json_dumps(meta, indent=2) + "\n", encoding="utf-8")

    csv_rows: List[dict] = []
    macros: List[float] = []
    micros: List[float] = []

    train_pad_mode = str(cfg["train_pad_mode"])
    train_pad = train_pad_mode in ("official_pad", "masked_pad")
    eval_pad = cfg["memory_mode"] == "batch"
    isolate_eval = bool(cfg["isolate_eval_rng"]) or args.val_eval_mode == "shuffled_fixed_k"
    if args.val_eval_mode == "shuffled_fixed_k":
        meta["validation_rng"] = dict(generator="numpy.default_rng", seed_offset=50000,
                                      loader_seed="20000 + seed * 100 + k", k=args.val_num_perms)

    for seed in seeds:
        t0 = time.time()
        seed_all(seed)

        if use_fixed_splits:
            split = splits_map[seed]
            counts = verify_split(
                split,
                labels,
                args.n_class,
                expected_train_counts=args.c_train_num,
                expected_val_counts=args.c_val_num,
            )
            if args.sync_official_shuffle_rng:
                # Consume exact official torch.randperm RNG state and assert exact split & order match.
                shuf_tr, shuf_val, shuf_te = official_shuffle(
                    dataset, args.c_train_num, args.c_val_num, args.y
                )
                for key, part in (("train", shuf_tr), ("validation", shuf_val), ("test", shuf_te)):
                    gen_idx = [int(i) for i in part.indices()]
                    arc_idx = [int(i) for i in split[key]]
                    if gen_idx != arc_idx:
                        raise AssertionError(
                            f"Seed {seed} official_shuffle() {key} indices differ from archived split"
                        )
            train_raw = dataset[torch.tensor(split["train"], dtype=torch.long)]
            val_raw = dataset[torch.tensor(split["validation"], dtype=torch.long)]
            test_raw = dataset[torch.tensor(split["test"], dtype=torch.long)]
            split_record = {
                "seed": seed,
                "class_counts": counts,
                "train": [int(i) for i in split["train"]],
                "validation": [int(i) for i in split["validation"]],
                "test": [int(i) for i in split["test"]],
            }
        else:
            train_raw, val_raw, test_raw = official_shuffle(dataset, args.c_train_num, args.c_val_num, args.y)
            split_record = {
                "seed": seed,
                "train": [int(i) for i in train_raw.indices()],
                "validation": [int(i) for i in val_raw.indices()],
                "test": [int(i) for i in test_raw.indices()],
            }
            split_record["class_counts"] = verify_split(
                split_record,
                labels,
                args.n_class,
                expected_train_counts=args.c_train_num,
                expected_val_counts=args.c_val_num,
            )

        append_jsonl(splits_log, split_record)

        # Match official upsample behavior for train & val
        train_up = upsample(train_raw)
        val_up = upsample(val_raw)
        test_list = list(test_raw)

        # Isolated generators for non-training loaders prevent DataLoader iteration from shifting global RNG
        tail_info = training_tail(len(train_up), args.batch_size, args.alpha, args.TopK_1, train_pad_mode)
        if seed == seeds[0]:
            meta.update(tail_info)
            (out_dir / "config.json").write_text(strict_json_dumps(meta, indent=2) + "\n", encoding="utf-8")
        else:
            assert all(meta[key] == value for key, value in tail_info.items())
        train_loader = make_loader(train_up, args.batch_size, shuffle=True, pad_to_batch_size=train_pad,
                                   drop_last=tail_info["train_drop_last"])
        train_mem_loader = make_loader(
            train_up,
            args.batch_size,
            shuffle=False,
            pad_to_batch_size=False,
            generator_seed=10000 + seed if isolate_eval else None,
        )
        val_loaders = validation_loaders(val_up, args, seed, eval_pad, isolate_eval)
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
                    best_val_macro = val_eval["F1-macro"]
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

            # Update routing bias AFTER eval (matches official main_class_imbalance.py line 79)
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
                    "val_loss_perm_std": val_eval["val_loss_perm_std"],
                    "val_losses": val_eval["losses"],
                    "val_macro": float(val_eval["F1-macro"]),
                    "val_micro": float(val_eval["F1-micro"]),
                    "is_best": is_best,
                    "global_entropy_norm": act_metrics["global_entropy_norm"],
                    "per_head_entropy_mean": act_metrics["per_head_entropy_mean"],
                    "per_head_entropy_min": act_metrics["per_head_entropy_min"],
                    "inactive_prototypes_global": act_metrics["inactive_prototypes_global"],
                    "inactive_prototypes_per_head": act_metrics["inactive_prototypes_per_head"],
                    "all_same_sign": bias_info["all_same_sign"],
                    "bias_mean": bias_info["bias_mean"],
                    "bias_std": bias_info["bias_std"],
                    "sigmoid_beta_mean": float(np.mean(train_balopt["sigmoid_beta"])),
                    "train_proto_to_x_norm_ratio": train_balopt["train_proto_to_x_norm_ratio_mean"],
                    "train_v_proto_norm": train_balopt["train_v_proto_norm_mean"],
                    "val_proto_to_x_norm_ratio": val_eval["eval_balopt"]["eval_proto_to_x_norm_ratio_mean"],
                    "val_v_proto_norm": val_eval["eval_balopt"]["eval_v_proto_norm_mean"],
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

        truth = best_test_eval["truth"]
        pred = best_test_eval["pred"]
        macro = float(best_test_eval["F1-macro"])
        micro = float(best_test_eval["F1-micro"])
        macros.append(macro)
        micros.append(micro)

        cm = collections.Counter(zip(truth, pred))
        elapsed = time.time() - t0
        run_row = {
            **tail_info,
            "val_macro": best_val_macro,
            "val_eval_mode": args.val_eval_mode,
            "seed": seed,
            "variant": args.variant,
            "best_epoch": best_epoch,
            "stop_epoch": stop_epoch,
            "val_loss": best_val_loss,
            "macro": macro,
            "micro": micro,
            "f1_per_class": best_test_eval["F1-per-class"],
            "same_sign_epochs": same_sign_epochs,
            "same_sign_ratio": same_sign_epochs / stop_epoch,
            "init_fingerprint": init_fp,
            "epoch1_first_batch_ids": epoch1_first_batch_ids,
            "best_diag": best_diag,
            "test_purity": analyze_batch_label_purity(truth, args.batch_size),
            "elapsed_sec": round(elapsed, 2),
            "pred": pred,
            "truth": truth,
        }
        append_jsonl(runs_log, run_row)

        if args.n_class == 2:
            csv_rows.append(
                {
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "stop_epoch": stop_epoch,
                    "val_loss": best_val_loss,
                    "true0_pred0": cm[0, 0],
                    "true0_pred1": cm[0, 1],
                    "true1_pred0": cm[1, 0],
                    "true1_pred1": cm[1, 1],
                    "macro_f1": macro,
                    "micro_f1": micro,
                }
            )
        else:
            csv_rows.append(
                {
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "stop_epoch": stop_epoch,
                    "val_loss": best_val_loss,
                    "macro_f1": macro,
                    "micro_f1": micro,
                }
            )

        print(
            f"[{args.variant}] seed={seed} best_ep={best_epoch}/{stop_epoch} "
            f"macro={macro*100:.2f}% micro={micro*100:.2f}% "
            f"same_sign={same_sign_epochs}/{stop_epoch} ({elapsed:.1f}s)",
            flush=True,
        )

    if csv_rows:
        with (out_dir / "seeds.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(csv_rows)

    summary = {
        "variant": args.variant,
        "resolved_config": cfg,
        "dataset": args.dataset,
        "num_seeds": len(seeds),
        "seeds": seeds,
        "macro_f1_mean_pct": float(np.mean(macros) * 100.0),
        "macro_f1_std_pct": float(np.std(macros, ddof=0) * 100.0),
        "micro_f1_mean_pct": float(np.mean(micros) * 100.0),
        "micro_f1_std_pct": float(np.std(micros, ddof=0) * 100.0),
        "code_sha256": meta["code_sha256"],
    }
    (out_dir / "summary.json").write_text(strict_json_dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE [{args.variant}] Macro-F1: {summary['macro_f1_mean_pct']:.2f} ± {summary['macro_f1_std_pct']:.2f} | "
        f"Micro-F1: {summary['micro_f1_mean_pct']:.2f} ± {summary['micro_f1_std_pct']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
