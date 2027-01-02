"""Comprehensive inference-stability and prototype-diagnostics benchmark for saved checkpoints.

Supports the exact 3-column controlled comparison on shared baseline checkpoints:
  1. Original:       --override_eval_pertu 1 (batch-dynamic DBP + eval pertu ON)
  2. Original-Clean: --override_eval_pertu 0 (batch-dynamic DBP + eval pertu OFF)
  3. Frozen-Posthoc: --override_eval_pertu 0 --posthoc_frozen_train
                     (same weights, eval pertu OFF, frozen prototype bank computed strictly from
                      that seed's training graphs only — never touching val or test graphs)
And also runs directly on natively trained UniImb-MP checkpoints (E_frozen, E_ema, etc.).

Implements 5 audited stability tests:
  1. Official sequential order vs. 20 random test-set permutations
  2. Fixed target graphs paired with 20 identical peer-context sets (shared IDs saved in JSON)
  3. Two independent variable batch-size evaluations (only catches InsufficientBatchSizeForTopKError):
       3a. Full test set (e.g. 513 graphs) without padding
       3b. Divisible prefix subset (e.g. 512 graphs) without padding to compare bs=16/32/64 cleanly
  4. 100 repeated forward passes (fixed initial seed, no reset inside loop, float64 dispersion)
  5. Per-head prototype activation heatmaps (separating mean counts / merged entropy vs. per-perm mean entropy)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from uniimb_mp.balopt_mp import InsufficientBatchSizeForTopKError, compute_activation_metrics
from uniimb_mp.data_utils import (
    batch_to_device,
    compute_code_digests,
    load_tu_dataset_local,
    make_loader,
    resolve_device_strict,
    seed_all,
    strict_json_dumps,
)
from uniimb_mp.model_mp import UniImbMP
from uniimb_mp.splits_io import analyze_batch_label_purity


@torch.no_grad()
def predict_ordered(
    model: UniImbMP,
    graphs: List,
    batch_size: int,
    n_class: int,
    device: torch.device,
    bias: torch.Tensor,
    *,
    pad_to_batch_size: bool,
    record_head_counts: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[torch.Tensor], Dict[str, float]]:
    model.eval()
    loader = make_loader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        pad_to_batch_size=pad_to_batch_size,
        generator_seed=77777,
    )
    probs_list: List[np.ndarray] = []
    preds_list: List[int] = []
    truths_list: List[int] = []
    head_counts = (
        torch.zeros((model.DBP.balopt.head, model.DBP.balopt.Prototypes), dtype=torch.long)
        if record_head_counts
        else None
    )

    processed_graphs = 0
    ratio_sum = 0.0
    v_norm_sum = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(loader):
        valid_len = int(batch["train_idx"].shape[0])
        batch_to_device(batch, device)
        data = batch["data"]
        valid_idx = batch["train_idx"]
        try:
            logits, topk_indices = model(
                data, data.x, data.pos_enc, data.adj_t, data.ptr, None, bias, alpha=0.0
            )
        except InsufficientBatchSizeForTopKError as exc:
            # Annotate exact batch index and processed graph count before re-raising
            exc.failed_batch_index = batch_idx  # type: ignore[attr-defined]
            exc.failed_batch_num_graphs = int(data.y.shape[0])  # type: ignore[attr-defined]
            exc.processed_graphs_before_failure = processed_graphs  # type: ignore[attr-defined]
            raise

        logits_v = logits[:, :n_class][valid_idx]
        probs_v = torch.exp(logits_v).to(dtype=torch.float64).cpu().numpy()
        preds_v = logits_v.argmax(dim=-1).cpu().tolist()
        truths_v = data.y[valid_idx].cpu().tolist()

        probs_list.append(probs_v)
        preds_list.extend(preds_v)
        truths_list.extend(truths_v)
        processed_graphs += valid_len
        num_batches += 1

        diag = model.DBP.balopt.last_diag
        ratio_sum += float(diag.get("proto_to_x_norm_ratio", 0.0))
        v_norm_sum += float(diag.get("v_proto_norm", 0.0))

        if head_counts is not None:
            sel = topk_indices[valid_idx].cpu()
            for h in range(sel.shape[1]):
                head_counts[h] += torch.bincount(
                    sel[:, h, :].reshape(-1), minlength=model.DBP.balopt.Prototypes
                )

    probs = np.concatenate(probs_list, axis=0)
    diag_summary = {
        "eval_proto_to_x_norm_ratio_mean": ratio_sum / max(num_batches, 1),
        "eval_v_proto_norm_mean": v_norm_sum / max(num_batches, 1),
    }
    return (
        probs,
        np.array(preds_list, dtype=np.int64),
        np.array(truths_list, dtype=np.int64),
        head_counts,
        diag_summary,
    )


def compute_f1(truth: np.ndarray, pred: np.ndarray, n_class: int) -> Tuple[float, float]:
    per_cls = f1_score(truth, pred, labels=np.arange(0, n_class), average=None, zero_division=0)
    macro = float(np.mean(per_cls))
    micro = float((truth == pred).mean())
    return macro, micro


def run_batch_size_eval_on_graphs(
    model: UniImbMP,
    graphs: List,
    *,
    batch_sizes: List[int],
    base_bs: int,
    n_class: int,
    device: torch.device,
    bias: torch.Tensor,
    require_all_runnable: bool,
) -> Dict[str, object]:
    """Run unpadded batch-size evaluation on a fixed graph list.

    Only catches ``InsufficientBatchSizeForTopKError``; any unexpected error is propagated.
    When ``require_all_runnable`` is True (persistent memory modes), any failure raises immediately.
    """
    results: Dict[str, object] = {}
    outputs_by_bs: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    topk_1 = int(model.DBP.balopt.TopK_1)

    for bs in batch_sizes:
        try:
            seed_all(4000)
            b_probs, b_preds, b_truth, _, diag_s = predict_ordered(
                model,
                graphs,
                batch_size=bs,
                n_class=n_class,
                device=device,
                bias=bias,
                pad_to_batch_size=False,
            )
            b_macro, b_micro = compute_f1(b_truth, b_preds, n_class)
            outputs_by_bs[bs] = (b_probs, b_preds, b_truth)
            results[str(bs)] = {
                "runnable": True,
                "num_graphs": len(graphs),
                "macro_f1": b_macro,
                "micro_f1": b_micro,
                "eval_proto_to_x_norm_ratio_mean": diag_s["eval_proto_to_x_norm_ratio_mean"],
                "eval_v_proto_norm_mean": diag_s["eval_v_proto_norm_mean"],
            }
        except InsufficientBatchSizeForTopKError as exc:
            if require_all_runnable:
                raise RuntimeError(
                    f"Persistent memory mode failed at batch_size={bs} on {len(graphs)} graphs: {exc}"
                ) from exc
            structural_unsupported = bs < topk_1
            results[str(bs)] = {
                "runnable": False,
                "num_graphs": len(graphs),
                "structural_unsupported": structural_unsupported,
                "reason": (
                    f"batch_size ({bs}) < TopK_1 ({topk_1})"
                    if structural_unsupported
                    else f"tail batch graphs ({getattr(exc, 'failed_batch_num_graphs', exc.num_graphs)}) < TopK_1 ({topk_1})"
                ),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "failed_batch_index": int(getattr(exc, "failed_batch_index", -1)),
                "failed_batch_num_graphs": int(getattr(exc, "failed_batch_num_graphs", exc.num_graphs)),
                "processed_graphs_before_failure": int(getattr(exc, "processed_graphs_before_failure", 0)),
            }

    # Compare every runnable batch_size against base_bs (if runnable) or the largest runnable bs
    anchor_bs = base_bs if base_bs in outputs_by_bs else (max(outputs_by_bs.keys()) if outputs_by_bs else None)
    if anchor_bs is not None:
        anchor_probs, anchor_preds, _ = outputs_by_bs[anchor_bs]
        for bs, (b_probs, b_preds, _) in outputs_by_bs.items():
            entry = results[str(bs)]
            entry["anchor_batch_size"] = anchor_bs
            entry["max_prob_diff_vs_anchor"] = float(np.max(np.abs(b_probs - anchor_probs)))
            entry["mean_prob_diff_vs_anchor"] = float(np.mean(np.abs(b_probs - anchor_probs)))
            entry["pred_agreement_vs_anchor"] = float((b_preds == anchor_preds).mean())

    return results


def load_checkpoint_and_model(
    ckpt_path: Path,
    device: torch.device,
    *,
    override_eval_pertu: Optional[bool] = None,
    posthoc_frozen_train: bool = False,
):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = SimpleNamespace(**ckpt["args"])
    cfg = dict(ckpt["resolved_config"])
    if override_eval_pertu is not None:
        cfg["eval_pertu"] = bool(override_eval_pertu)
    if posthoc_frozen_train:
        cfg["memory_mode"] = "frozen_train"
        cfg["eval_pertu"] = False if override_eval_pertu is None else bool(override_eval_pertu)

    model = UniImbMP(
        saved_args,
        eval_pertu=bool(cfg["eval_pertu"]),
        memory_mode=str(cfg["memory_mode"]),
        proto_agg=str(cfg["proto_agg"]),
        ema_decay=float(cfg.get("ema_decay", 0.95)),
        ema_train_read=str(cfg.get("ema_train_read", "batch")),
        eval_use_bias=bool(cfg.get("eval_use_bias", True)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    bias = ckpt["bias"].to(device)
    return ckpt, saved_args, cfg, model, bias


def run_stability_suite(
    ckpt_path: Path,
    *,
    data_root: Path,
    device: torch.device,
    num_permutations: int = 20,
    num_context_targets: int = 20,
    num_contexts: int = 20,
    num_repeats: int = 100,
    batch_sizes: List[int] = [1, 8, 16, 32, 64],
    override_eval_pertu: Optional[bool] = None,
    posthoc_frozen_train: bool = False,
    posthoc_use_upsampled_train: bool = True,
    control_label: Optional[str] = None,
) -> Dict[str, object]:
    ckpt, saved_args, cfg, model, bias = load_checkpoint_and_model(
        ckpt_path,
        device,
        override_eval_pertu=override_eval_pertu,
        posthoc_frozen_train=posthoc_frozen_train,
    )

    dataset, n_feat, n_class = load_tu_dataset_local(
        saved_args.dataset,
        pos_enc_dim=int(saved_args.pos_enc),
        data_root=data_root,
        skip_lappe=bool(getattr(saved_args, "memory_error", False)),
    )
    assert n_feat == int(saved_args.n_feat) and n_class == int(saved_args.n_class)

    split = ckpt["split"]
    seed = int(ckpt["seed"])
    train_raw = dataset[torch.tensor(split["train"], dtype=torch.long)]
    test_graphs = [dataset[i] for i in split["test"]]
    n_test = len(test_graphs)
    base_bs = int(saved_args.batch_size)

    # Optionally build a post-hoc frozen prototype bank strictly from this seed's training split
    posthoc_bank_info: Optional[Dict[str, object]] = None
    if posthoc_frozen_train:
        if posthoc_use_upsampled_train and "class_counts" in split:
            from generator import upsample

            # Deterministic upsample using seed-matched Python RNG (strictly train graphs only)
            seed_all(seed)
            train_for_bank = upsample(train_raw)
        else:
            train_for_bank = list(train_raw)

        # Verify zero overlap with val/test graph IDs
        allowed_train_set = set(int(i) for i in split["train"])
        for g in train_for_bank:
            if hasattr(g, "id") and int(g.id) not in allowed_train_set:
                raise AssertionError(f"Non-training graph {int(g.id)} leaked into frozen prototype bank")

        bank_loader = make_loader(
            train_for_bank,
            batch_size=base_bs,
            shuffle=False,
            pad_to_batch_size=False,
            generator_seed=99000 + seed,
        )
        posthoc_bank_info = model.refresh_prototype_memory(
            bank_loader,
            device,
            ref_batch_size=base_bs,
            mixup_factor=2 if float(saved_args.alpha) > 0 else 1,
            batch_to_gpu_fn=batch_to_device,
        )
        posthoc_bank_info["used_upsampled_train"] = bool(posthoc_use_upsampled_train and "class_counts" in split)
        posthoc_bank_info["is_posthoc_frozen_control"] = True

    is_persistent = cfg["memory_mode"] != "batch"
    eval_pad_official = not is_persistent
    eval_pertu_on = bool(cfg["eval_pertu"])

    # Reference evaluation in official sequential order
    seed_all(1000)
    ref_probs, ref_preds, ref_truth, test_head_counts_seq, ref_diag = predict_ordered(
        model,
        test_graphs,
        batch_size=base_bs,
        n_class=n_class,
        device=device,
        bias=bias,
        pad_to_batch_size=eval_pad_official,
        record_head_counts=True,
    )
    ref_macro, ref_micro = compute_f1(ref_truth, ref_preds, n_class)

    # 1. Test-set permutation test (20 random permutations, deterministic across all controls)
    rng_perm = np.random.default_rng(2026)
    perm_macros: List[float] = []
    perm_micros: List[float] = []
    aligned_probs: List[np.ndarray] = []
    aligned_preds: List[np.ndarray] = []
    shuffled_head_counts_sum = torch.zeros(
        (model.DBP.balopt.head, model.DBP.balopt.Prototypes), dtype=torch.float64
    )
    per_perm_act_metrics: List[Dict[str, object]] = []

    for p_idx in range(num_permutations):
        perm = rng_perm.permutation(n_test)
        inv_perm = np.argsort(perm)
        perm_graphs = [test_graphs[i] for i in perm]
        seed_all(2000 + p_idx)
        p_probs, p_preds, p_truth, hc, _ = predict_ordered(
            model,
            perm_graphs,
            batch_size=base_bs,
            n_class=n_class,
            device=device,
            bias=bias,
            pad_to_batch_size=eval_pad_official,
            record_head_counts=True,
        )
        m_f1, mi_f1 = compute_f1(p_truth, p_preds, n_class)
        perm_macros.append(m_f1)
        perm_micros.append(mi_f1)
        aligned_probs.append(p_probs[inv_perm])
        aligned_preds.append(p_preds[inv_perm])
        if hc is not None:
            shuffled_head_counts_sum += hc.to(dtype=torch.float64)
            per_perm_act_metrics.append(compute_activation_metrics(hc))

    stacked_probs = np.stack(aligned_probs, axis=0)  # (P, N_test, C), float64
    stacked_preds = np.stack(aligned_preds, axis=0)  # (P, N_test)
    prob_range_per_graph = stacked_probs.max(axis=0) - stacked_probs.min(axis=0)
    pred_flip_mask = (stacked_preds != stacked_preds[0:1, :]).any(axis=0)
    pred_vs_ref_flip = (stacked_preds != ref_preds[None, :]).mean(axis=0)

    perm_result = {
        "includes_eval_pertu_stochasticity": eval_pertu_on,
        "effect_note": (
            "Combined effect of eval graph perturbation stochasticity and batch permutation"
            if eval_pertu_on
            else "Pure test-order / batch-composition effect (eval perturbation disabled)"
        ),
        "official_order_purity": analyze_batch_label_purity(ref_truth.tolist(), base_bs),
        "official_order_macro_f1": ref_macro,
        "official_order_micro_f1": ref_micro,
        "official_order_eval_diag": ref_diag,
        "num_permutations": num_permutations,
        "perm_macro_mean": float(np.mean(perm_macros)),
        "perm_macro_std": float(np.std(perm_macros, ddof=0)),
        "perm_macro_min": float(np.min(perm_macros)),
        "perm_macro_max": float(np.max(perm_macros)),
        "perm_macro_range": float(np.max(perm_macros) - np.min(perm_macros)),
        "perm_micro_mean": float(np.mean(perm_micros)),
        "perm_micro_std": float(np.std(perm_micros, ddof=0)),
        "perm_micro_range": float(np.max(perm_micros) - np.min(perm_micros)),
        "official_minus_perm_macro": float(ref_macro - np.mean(perm_macros)),
        "official_minus_perm_micro": float(ref_micro - np.mean(perm_micros)),
        "max_prob_shift_across_perms": float(prob_range_per_graph.max()),
        "mean_prob_shift_across_perms": float(prob_range_per_graph.mean()),
        "sample_any_flip_rate": float(pred_flip_mask.mean()),
        "mean_flip_rate_vs_official": float(pred_vs_ref_flip.mean()),
    }

    # 2. Fixed target graph with replaced batch peers (deterministic shared IDs saved for auditing)
    rng_ctx = np.random.default_rng(3026)
    target_indices: List[int] = []
    per_cls_n = max(1, num_context_targets // n_class)
    for c in range(n_class):
        cls_pos = np.where(ref_truth == c)[0]
        chosen = rng_ctx.choice(cls_pos, size=min(per_cls_n, len(cls_pos)), replace=False)
        target_indices.extend(chosen.tolist())

    target_max_prob_shifts: List[float] = []
    target_flipped = 0
    sampling_records: List[Dict[str, object]] = []

    for t_i, tidx in enumerate(target_indices):
        others = np.array([j for j in range(n_test) if j != tidx], dtype=np.int64)
        peer_k = min(base_bs - 1, len(others))
        ctx_probs = []
        ctx_preds = []
        peer_graph_id_sets: List[List[int]] = []

        for c_i in range(num_contexts):
            peers = rng_ctx.choice(others, size=peer_k, replace=False).tolist()
            peer_graph_id_sets.append([int(split["test"][p]) for p in peers])
            batch_graphs = [test_graphs[tidx]] + [test_graphs[p] for p in peers]
            seed_all(3000 + t_i * 100 + c_i)
            probs_b, preds_b, _, _, _ = predict_ordered(
                model,
                batch_graphs,
                batch_size=base_bs,
                n_class=n_class,
                device=device,
                bias=bias,
                pad_to_batch_size=False,
            )
            ctx_probs.append(probs_b[0])
            ctx_preds.append(int(preds_b[0]))

        ctx_probs_arr = np.stack(ctx_probs, axis=0)
        shift = float((ctx_probs_arr.max(axis=0) - ctx_probs_arr.min(axis=0)).max())
        target_max_prob_shifts.append(shift)
        flipped = len(set(ctx_preds)) > 1
        if flipped:
            target_flipped += 1
        sampling_records.append(
            {
                "test_pos": int(tidx),
                "graph_id": int(split["test"][tidx]),
                "label": int(ref_truth[tidx]),
                "max_prob_shift": shift,
                "flipped": flipped,
                "peer_graph_ids": peer_graph_id_sets,
            }
        )

    context_result = {
        "includes_eval_pertu_stochasticity": eval_pertu_on,
        "num_targets": len(target_indices),
        "num_contexts_per_target": num_contexts,
        "max_prob_shift": float(np.max(target_max_prob_shifts)),
        "mean_prob_shift": float(np.mean(target_max_prob_shifts)),
        "target_flip_rate": float(target_flipped / max(len(target_indices), 1)),
        "target_graph_ids": [int(split["test"][i]) for i in target_indices],
        "sampling_records": sampling_records,
    }

    # 3a. Full unpadded test set (e.g. 513 graphs)
    bs_full_results = run_batch_size_eval_on_graphs(
        model,
        test_graphs,
        batch_sizes=batch_sizes,
        base_bs=base_bs,
        n_class=n_class,
        device=device,
        bias=bias,
        require_all_runnable=is_persistent,
    )

    # 3b. Divisible prefix subset (e.g. 512 graphs) so bs=16/32/64 have exact full batches
    max_bs = max(batch_sizes)
    divisible_n = (n_test // max_bs) * max_bs
    if divisible_n == 0:
        divisible_n = n_test
    divisible_graphs = test_graphs[:divisible_n]
    bs_divisible_results = run_batch_size_eval_on_graphs(
        model,
        divisible_graphs,
        batch_sizes=batch_sizes,
        base_bs=base_bs,
        n_class=n_class,
        device=device,
        bias=bias,
        require_all_runnable=is_persistent,
    )

    # 4. Repeated identical forward passes (100x): independent initial seed, NO reset inside loop, float64 stats
    seed_all(5000)
    rep_preds = []
    rep_probs = []
    for _ in range(num_repeats):
        r_probs, r_preds, _, _, _ = predict_ordered(
            model,
            test_graphs,
            batch_size=base_bs,
            n_class=n_class,
            device=device,
            bias=bias,
            pad_to_batch_size=eval_pad_official,
        )
        rep_probs.append(r_probs.astype(np.float64, copy=False))
        rep_preds.append(r_preds)

    rep_probs_arr = np.stack(rep_probs, axis=0)  # (R, N_test, C), float64
    rep_preds_arr = np.stack(rep_preds, axis=0)  # (R, N_test)
    consistent_per_graph = (rep_preds_arr == rep_preds_arr[0:1, :]).all(axis=0)
    repeat_result = {
        "initial_seed": 5000,
        "num_repeats": num_repeats,
        "all_repeats_consistent_graph_rate": float(consistent_per_graph.mean()),
        "mean_prob_std_across_repeats": float(rep_probs_arr.std(axis=0, dtype=np.float64).mean()),
        "max_prob_std_across_repeats": float(rep_probs_arr.std(axis=0, dtype=np.float64).max()),
        "max_prob_range_across_repeats": float((rep_probs_arr.max(axis=0) - rep_probs_arr.min(axis=0)).max()),
    }

    # 5. Prototype activation frequency matrices (train + sequential test + shuffled mean counts + per-perm avg metrics)
    train_unique_graphs = [dataset[i] for i in split["train"]]
    seed_all(6000)
    _, _, _, train_hc, _ = predict_ordered(
        model,
        train_unique_graphs,
        batch_size=base_bs,
        n_class=n_class,
        device=device,
        bias=bias,
        pad_to_batch_size=eval_pad_official,
        record_head_counts=True,
    )

    shuffled_mean_counts = shuffled_head_counts_sum / float(num_permutations)
    per_perm_summary = {
        "num_permutations": len(per_perm_act_metrics),
        "global_total_per_perm_mean": float(np.mean([m["global_total"] for m in per_perm_act_metrics])),
        "global_entropy_norm_mean": float(np.mean([m["global_entropy_norm"] for m in per_perm_act_metrics])),
        "global_tv_distance_mean": float(np.mean([m["global_tv_distance"] for m in per_perm_act_metrics])),
        "per_head_entropy_mean_avg": float(np.mean([m["per_head_entropy_mean"] for m in per_perm_act_metrics])),
        "per_head_entropy_min_avg": float(np.mean([m["per_head_entropy_min"] for m in per_perm_act_metrics])),
        "per_head_tv_mean_avg": float(np.mean([m["per_head_tv_mean"] for m in per_perm_act_metrics])),
    }

    act_result = {
        "train_unique": compute_activation_metrics(train_hc) if train_hc is not None else None,
        "test_official_order": (
            compute_activation_metrics(test_head_counts_seq) if test_head_counts_seq is not None else None
        ),
        "test_shuffled_mean_counts": compute_activation_metrics(shuffled_mean_counts),
        "test_shuffled_per_perm_metrics_mean": per_perm_summary,
    }

    return {
        "control_label": control_label or ckpt["variant"],
        "checkpoint": str(ckpt_path),
        "seed": seed,
        "source_variant": ckpt["variant"],
        "is_posthoc_frozen_control": bool(posthoc_frozen_train),
        "posthoc_bank_info": posthoc_bank_info,
        "effective_config": cfg,
        "code_sha256": compute_code_digests(),
        "balopt_weights": {
            "sigmoid_alpha": torch.sigmoid(model.DBP.balopt.alpha).squeeze(-1).detach().cpu().tolist(),
            "sigmoid_beta": torch.sigmoid(model.DBP.balopt.beta).squeeze(-1).detach().cpu().tolist(),
            "proto_memory_initialized": bool(model.DBP.balopt.memory_initialized.item()),
            "proto_memory_norm": float(model.DBP.balopt.proto_memory.norm().item()),
        },
        "test_1_permutation": perm_result,
        "test_2_context_swap": context_result,
        "test_3a_batch_size_full_unpadded": {
            "num_graphs": n_test,
            "results": bs_full_results,
        },
        "test_3b_batch_size_divisible_subset": {
            "num_graphs": divisible_n,
            "max_batch_size": max_bs,
            "results": bs_divisible_results,
        },
        "test_4_repeat_100": repeat_result,
        "test_5_activation_heatmaps": act_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference stability benchmark on UniImb-MP checkpoints")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "data" / "TU")
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_permutations", type=int, default=20)
    parser.add_argument("--num_context_targets", type=int, default=20)
    parser.add_argument("--num_contexts", type=int, default=20)
    parser.add_argument("--num_repeats", type=int, default=100)
    parser.add_argument("--batch_sizes", type=str, default="1,8,16,32,64")
    parser.add_argument("--override_eval_pertu", type=int, default=None, choices=[0, 1])
    parser.add_argument(
        "--posthoc_frozen_train",
        action="store_true",
        default=False,
        help="Build a post-hoc frozen prototype bank strictly from the checkpoint's training split.",
    )
    parser.add_argument("--posthoc_unique_train_only", action="store_true", default=False)
    parser.add_argument("--control_label", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device_strict(args.device)
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    override_ep = None if args.override_eval_pertu is None else bool(args.override_eval_pertu)

    results = []
    for ckpt_path in args.checkpoints:
        res = run_stability_suite(
            ckpt_path,
            data_root=args.data_root,
            device=device,
            num_permutations=args.num_permutations,
            num_context_targets=args.num_context_targets,
            num_contexts=args.num_contexts,
            num_repeats=args.num_repeats,
            batch_sizes=batch_sizes,
            override_eval_pertu=override_ep,
            posthoc_frozen_train=args.posthoc_frozen_train,
            posthoc_use_upsampled_train=not args.posthoc_unique_train_only,
            control_label=args.control_label,
        )
        results.append(res)
        t1 = res["test_1_permutation"]
        t2 = res["test_2_context_swap"]
        t3b = res["test_3b_batch_size_divisible_subset"]["results"]
        t4 = res["test_4_repeat_100"]
        print(
            f"[stability] {ckpt_path.name} ({res['control_label']}, eval_pertu={res['effective_config']['eval_pertu']}, "
            f"mem={res['effective_config']['memory_mode']}) | "
            f"perm_range={t1['perm_macro_range']*100:.2f}pp | "
            f"ctx_shift={t2['max_prob_shift']:.5f} | "
            f"div512_bs1_ok={t3b.get('1', {}).get('runnable')} | "
            f"rep100={t4['all_repeats_consistent_graph_rate']*100:.2f}%",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(strict_json_dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
