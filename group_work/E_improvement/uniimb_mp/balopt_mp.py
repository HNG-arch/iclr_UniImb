"""Core BalOptMP module: head-wise routing bias, persistent prototype memory, and diagnostics.

Design notes:
- Keeps exact parameter names and initialization from official ``model/BalOpt.py`` so
  official checkpoints/weights load seamlessly for equivalence tests and post-hoc controls.
- Raises a dedicated ``InsufficientBatchSizeForTopKError`` when batch-dynamic perception
  receives fewer valid graphs than ``TopK_1`` so stability suites never swallow unrelated bugs.
- Supports strict ``valid_mask`` isolation so padded rows cannot affect valid graph outputs,
  prototype perception ``v_batch``, EMA memory updates, or activation counts.
- Supports deterministic tie-breaking via ``entry_ids`` when building a frozen training-set
  prototype bank.
- Never emits non-finite floats (``inf``/``nan``) in diagnostics: undefined ratios return
  ``None`` (JSON ``null``) accompanied by explicit ``inactive_prototypes_*`` counts.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InsufficientBatchSizeForTopKError(RuntimeError):
    """Raised when batch-dynamic prototype perception receives fewer graphs than TopK_1."""

    def __init__(self, num_graphs: int, topk_1: int, context: str = ""):
        self.num_graphs = int(num_graphs)
        self.topk_1 = int(topk_1)
        self.context = context
        detail = f" ({context})" if context else ""
        super().__init__(
            f"Batch-dynamic TopK_1={self.topk_1} exceeds available graphs={self.num_graphs}{detail}"
        )


def format_routing_bias(
    bias: Optional[torch.Tensor],
    head: int,
    num_prototypes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize routing bias to broadcastable shape ``(1, 1, K)`` or ``(1, H, K)``."""
    if bias is None:
        return torch.zeros((1, 1, num_prototypes), device=device, dtype=dtype)
    b = bias.to(device=device, dtype=dtype)
    if b.ndim == 1:
        if b.shape[0] != num_prototypes:
            raise ValueError(f"Expected 1D bias of length {num_prototypes}, got {tuple(b.shape)}")
        return b.view(1, 1, num_prototypes)
    if b.ndim == 2:
        if b.shape != (head, num_prototypes):
            raise ValueError(
                f"Expected 2D bias of shape {(head, num_prototypes)}, got {tuple(b.shape)}"
            )
        return b.unsqueeze(0)
    if b.ndim == 3 and b.shape[0] == 1 and b.shape[2] == num_prototypes and b.shape[1] in (1, head):
        return b
    raise ValueError(f"Unsupported routing bias shape {tuple(b.shape)}")


def compute_activation_metrics(head_counts: torch.Tensor) -> Dict[str, object]:
    """Compute strict-JSON-safe head-wise and merged prototype load-balancing diagnostics.

    Args:
        head_counts: Tensor of shape ``(H, K)`` with non-negative activation counts (int or float).
    """
    counts = head_counts.detach().to(dtype=torch.float64, device="cpu")
    if counts.ndim != 2:
        raise ValueError(f"Expected head_counts of shape (H, K), got {tuple(counts.shape)}")
    num_heads, num_prototypes = counts.shape
    log_k = math.log(num_prototypes) if num_prototypes > 1 else 1.0

    global_counts = counts.sum(dim=0)
    global_total = float(global_counts.sum().item())
    inactive_global = int((global_counts <= 0).sum().item())

    if global_total > 0:
        gp = global_counts / global_total
        gp_nz = gp[gp > 0]
        global_entropy = float(-(gp_nz * gp_nz.log()).sum().item() / log_k)
        global_l1_dev = float((gp - 1.0 / num_prototypes).abs().sum().item() * 0.5)
        g_min = float(global_counts.min().item())
        g_max = float(global_counts.max().item())
        global_max_min: Optional[float] = float(g_max / g_min) if g_min > 0 else None
    else:
        global_entropy = 0.0
        global_l1_dev = 1.0
        global_max_min = None

    per_head_entropy = []
    per_head_l1_dev = []
    per_head_max_min: list[Optional[float]] = []
    inactive_per_head = []

    for h in range(num_heads):
        hc = counts[h]
        ht = float(hc.sum().item())
        inactive_per_head.append(int((hc <= 0).sum().item()))
        if ht > 0:
            hp = hc / ht
            hp_nz = hp[hp > 0]
            per_head_entropy.append(float(-(hp_nz * hp_nz.log()).sum().item() / log_k))
            per_head_l1_dev.append(float((hp - 1.0 / num_prototypes).abs().sum().item() * 0.5))
            h_min = float(hc.min().item())
            h_max = float(hc.max().item())
            per_head_max_min.append(float(h_max / h_min) if h_min > 0 else None)
        else:
            per_head_entropy.append(0.0)
            per_head_l1_dev.append(1.0)
            per_head_max_min.append(None)

    return {
        "head_counts": counts.tolist(),
        "global_counts": global_counts.tolist(),
        "global_total": global_total,
        "inactive_prototypes_global": inactive_global,
        "inactive_prototypes_per_head": inactive_per_head,
        "global_entropy_norm": global_entropy,
        "global_tv_distance": global_l1_dev,
        "global_max_min_ratio": global_max_min,
        "per_head_entropy_norm": per_head_entropy,
        "per_head_entropy_mean": sum(per_head_entropy) / num_heads,
        "per_head_entropy_min": min(per_head_entropy),
        "per_head_tv_distance": per_head_l1_dev,
        "per_head_tv_mean": sum(per_head_l1_dev) / num_heads,
        "per_head_max_min_ratio": per_head_max_min,
    }


def update_routing_bias(
    bias: torch.Tensor,
    *,
    mode: str,
    step_size: float,
    num_prototypes: int,
    last_batch_counts: Optional[torch.Tensor] = None,
    epoch_head_counts: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    topk_2: Optional[int] = None,
    mixup_factor: int = 2,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Update routing bias according to ``mode`` and return strict-JSON-safe diagnostics."""
    if mode == "official":
        if last_batch_counts is None or batch_size is None or topk_2 is None:
            raise ValueError("official mode requires last_batch_counts, batch_size, and topk_2")
        target = topk_2 * mixup_factor * batch_size / num_prototypes
        delta_raw = last_batch_counts.to(device=bias.device, dtype=bias.dtype) - target
        signs = torch.sgn(delta_raw)
        new_bias = bias - step_size * signs
        all_same_sign = bool((signs == signs[0]).all().item())
        return new_bias, {
            "mode": mode,
            "target": float(target),
            "all_same_sign": all_same_sign,
            "frac_positive_sign": float((signs > 0).float().mean().item()),
            "frac_negative_sign": float((signs < 0).float().mean().item()),
            "frac_zero_sign": float((signs == 0).float().mean().item()),
            "bias_min": float(new_bias.min().item()),
            "bias_max": float(new_bias.max().item()),
            "bias_mean": float(new_bias.mean().item()),
            "bias_std": float(new_bias.std(unbiased=False).item()),
        }

    if mode == "global_fixed":
        if epoch_head_counts is None:
            raise ValueError("global_fixed mode requires epoch_head_counts")
        global_counts = epoch_head_counts.to(device=bias.device, dtype=bias.dtype).sum(dim=0)
        total = global_counts.sum()
        if total <= 0:
            signs = torch.zeros_like(bias)
        else:
            probs = global_counts / total
            signs = torch.sgn(probs - 1.0 / num_prototypes)
        new_bias = bias - step_size * signs
        all_same_sign = bool((signs == signs[0]).all().item())
        return new_bias, {
            "mode": mode,
            "target_prob": 1.0 / num_prototypes,
            "all_same_sign": all_same_sign,
            "frac_positive_sign": float((signs > 0).float().mean().item()),
            "frac_negative_sign": float((signs < 0).float().mean().item()),
            "frac_zero_sign": float((signs == 0).float().mean().item()),
            "bias_min": float(new_bias.min().item()),
            "bias_max": float(new_bias.max().item()),
            "bias_mean": float(new_bias.mean().item()),
            "bias_std": float(new_bias.std(unbiased=False).item()),
        }

    if mode == "per_head":
        if epoch_head_counts is None:
            raise ValueError("per_head mode requires epoch_head_counts")
        hc = epoch_head_counts.to(device=bias.device, dtype=bias.dtype)
        if bias.shape != hc.shape:
            raise ValueError(f"per_head bias shape {tuple(bias.shape)} != counts shape {tuple(hc.shape)}")
        totals = hc.sum(dim=-1, keepdim=True)
        probs = torch.where(
            totals > 0, hc / totals.clamp(min=1.0), torch.full_like(hc, 1.0 / num_prototypes)
        )
        signs = torch.sgn(probs - 1.0 / num_prototypes)
        new_bias = bias - step_size * signs
        per_head_same = [bool((signs[h] == signs[h, 0]).all().item()) for h in range(signs.shape[0])]
        return new_bias, {
            "mode": mode,
            "target_prob": 1.0 / num_prototypes,
            "all_same_sign": all(per_head_same),
            "per_head_all_same_sign": per_head_same,
            "frac_positive_sign": float((signs > 0).float().mean().item()),
            "frac_negative_sign": float((signs < 0).float().mean().item()),
            "frac_zero_sign": float((signs == 0).float().mean().item()),
            "bias_min": float(new_bias.min().item()),
            "bias_max": float(new_bias.max().item()),
            "bias_mean": float(new_bias.mean().item()),
            "bias_std": float(new_bias.std(unbiased=False).item()),
        }

    raise ValueError(f"Unknown balance mode: {mode}")


class BalOptMP(nn.Module):
    """Balanced prototype attention with head-wise routing and persistent prototype memory."""

    VALID_MEMORY_MODES = ("batch", "frozen_train", "ema")
    VALID_PROTO_AGGS = ("sigmoid_sum", "sigmoid_mean", "softmax", "softmax_sqrtk", "sigmoid_mean_sqrtk")
    VALID_EMA_TRAIN_READS = ("batch", "ste_blend")

    def __init__(
        self,
        dim: int,
        dim_attn: int,
        Prototypes: int,
        head: int,
        TopK_2: int,
        TopK_1: int,
        *,
        memory_mode: str = "batch",
        proto_agg: str = "sigmoid_sum",
        ema_decay: float = 0.95,
        ema_train_read: str = "batch",
        eval_use_bias: bool = True,
    ) -> None:
        super().__init__()
        if Prototypes <= 0:
            raise ValueError(f"Prototypes must be > 0, got {Prototypes}")
        if TopK_1 <= 0:
            raise ValueError(f"TopK_1 must be > 0, got {TopK_1}")
        if TopK_2 <= 0 or TopK_2 > Prototypes:
            raise ValueError(f"TopK_2 must be in [1, {Prototypes}], got {TopK_2}")
        if dim_attn % head != 0:
            raise ValueError(f"dim_attn ({dim_attn}) must be divisible by head ({head})")
        if memory_mode not in self.VALID_MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {self.VALID_MEMORY_MODES}, got {memory_mode}")
        if proto_agg not in self.VALID_PROTO_AGGS:
            raise ValueError(f"proto_agg must be one of {self.VALID_PROTO_AGGS}, got {proto_agg}")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if ema_train_read not in self.VALID_EMA_TRAIN_READS:
            raise ValueError(
                f"ema_train_read must be one of {self.VALID_EMA_TRAIN_READS}, got {ema_train_read}"
            )

        self.head_dim = dim_attn // head
        self.query = nn.Linear(dim, dim_attn)
        self.key = nn.Parameter(torch.randn((Prototypes, head, self.head_dim)))
        self.value = nn.Linear(dim, dim)

        self.emb = nn.Parameter(torch.full((head, Prototypes), 0).unsqueeze(0).float())
        if proto_agg in ("softmax", "softmax_sqrtk"):
            # ``softmax`` perception does not use ``emb``; freeze explicitly so unused grad is clear.
            self.emb.requires_grad_(False)
        self.alpha = nn.Parameter(torch.tensor([math.log(9) for _ in range(head)]).unsqueeze(-1))
        self.beta = nn.Parameter(torch.tensor([math.log(0.01) for _ in range(head)]).unsqueeze(-1))

        self.Prototypes = Prototypes
        self.head = head
        self.TopK_2 = TopK_2
        self.TopK_1 = TopK_1

        self.memory_mode = memory_mode
        self.proto_agg = proto_agg
        self.ema_decay = float(ema_decay)
        self.ema_train_read = ema_train_read
        self.eval_use_bias = bool(eval_use_bias)

        # Persistent prototype memory bank: shape (K, H, D)
        self.register_buffer("proto_memory", torch.zeros((Prototypes, head, self.head_dim)))
        self.register_buffer("proto_memory_raw", torch.zeros((Prototypes, head, self.head_dim)))
        self.register_buffer("memory_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("memory_steps", torch.tensor(0, dtype=torch.long))

        self.last_diag: Dict[str, object] = {}

    def reset_memory(self) -> None:
        self.proto_memory.zero_()
        self.proto_memory_raw.zero_()
        self.memory_initialized.fill_(False)
        self.memory_steps.zero_()

    def project_qv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project input ``x`` of shape ``(N, F)`` to ``(q, x_val, attn)``."""
        n = x.shape[0]
        q = self.query(x).reshape(n, self.head, self.head_dim)
        attn = torch.einsum("nhd, rhd -> nhr", q, self.key) / (self.head_dim ** 0.5)
        x_val = self.value(x).reshape(n, self.head, self.head_dim)
        return q, x_val, attn

    def aggregate_prototypes(
        self,
        attn: torch.Tensor,
        x_val: torch.Tensor,
        *,
        topk_1: Optional[int] = None,
        scale_factor: float = 1.0,
        stable_tie_break: bool = False,
        context: str = "",
    ) -> torch.Tensor:
        """Aggregate prototype values ``v`` of shape ``(K, H, D)`` from ``(attn, x_val)``."""
        n_avail = int(attn.shape[0])
        k1 = self.TopK_1 if topk_1 is None else int(topk_1)
        if n_avail < k1:
            raise InsufficientBatchSizeForTopKError(n_avail, k1, context=context)

        if stable_tie_break:
            # Deterministic stable descending sort breaks ties purely by canonical row order.
            _, sorted_idx = torch.sort(attn, dim=0, descending=True, stable=True)
            topk_indices2 = sorted_idx[:k1]
        else:
            _, topk_indices2 = torch.topk(attn, k1, dim=0)

        mask2 = torch.zeros_like(attn, dtype=torch.bool).scatter_(0, topk_indices2, True)

        if self.proto_agg == "sigmoid_sum":
            logits = attn.masked_fill(~mask2, float("-inf")) + self.emb
            weights = F.sigmoid(logits)
            v = torch.einsum("nhr, nhd -> rhd", weights, x_val)
            if scale_factor != 1.0:
                v = v * scale_factor
            return v

        if self.proto_agg in ("sigmoid_mean", "sigmoid_mean_sqrtk"):
            logits = attn.masked_fill(~mask2, float("-inf")) + self.emb
            weights = F.sigmoid(logits)
            denom = weights.sum(dim=0, keepdim=True).clamp(min=1e-8)
            weights = weights / denom
        elif self.proto_agg in ("softmax", "softmax_sqrtk"):
            logits = attn.masked_fill(~mask2, float("-inf"))
            weights = F.softmax(logits, dim=0)
        else:
            raise ValueError(self.proto_agg)
        if self.proto_agg.endswith("_sqrtk"):
            weights = weights * math.sqrt(float(k1))
        v = torch.einsum("nhr, nhd -> rhd", weights, x_val)
        return v * scale_factor if scale_factor != 1.0 else v

    @torch.no_grad()
    def set_frozen_memory_from_bank(
        self,
        attn_all: torch.Tensor,
        x_val_all: torch.Tensor,
        *,
        ref_batch_size: int,
        mixup_factor: int = 2,
        entry_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Build a deterministic frozen prototype bank from all training graphs.

        If ``entry_ids`` (shape ``(N_train,)``) is provided, rows are first canonically sorted
        by ``entry_ids`` and Top-K uses a stable descending sort so equal attention scores
        always break ties identically regardless of training-set input permutation.
        """
        n_total = int(attn_all.shape[0])
        if n_total <= 0:
            raise ValueError("Cannot build prototype memory from empty training representations")

        if entry_ids is not None:
            if entry_ids.shape[0] != n_total:
                raise ValueError(
                    f"entry_ids length ({entry_ids.shape[0]}) != attn_all length ({n_total})"
                )
            order = torch.argsort(entry_ids.to(attn_all.device), stable=True)
            attn_all = attn_all[order]
            x_val_all = x_val_all[order]

        ref_n = max(1, int(ref_batch_size) * int(mixup_factor))
        k_global = max(1, min(n_total, int(round(self.TopK_1 * n_total / ref_n))))
        scale = (self.TopK_1 / float(k_global)) if self.proto_agg == "sigmoid_sum" else 1.0
        if self.proto_agg.endswith("_sqrtk"):
            scale = math.sqrt(self.TopK_1 / float(k_global))

        v_bank = self.aggregate_prototypes(
            attn_all,
            x_val_all,
            topk_1=k_global,
            scale_factor=scale,
            stable_tie_break=True,
            context="frozen_train_bank",
        )
        self.proto_memory.copy_(v_bank)
        self.proto_memory_raw.copy_(v_bank)
        self.memory_initialized.fill_(True)
        self.memory_steps.fill_(1)

        return {
            "num_entries": n_total,
            "k_global": k_global,
            "scale_factor": float(scale),
            "proto_memory_norm": float(self.proto_memory.norm().item()),
            "canonical_tie_break": entry_ids is not None,
        }

    @torch.no_grad()
    def set_frozen_memory_direct(self, proto_values: torch.Tensor) -> None:
        """Directly assign pre-aggregated prototype values of shape ``(K, H, D)``."""
        if proto_values.shape != self.proto_memory.shape:
            raise ValueError(
                f"Expected proto_values shape {tuple(self.proto_memory.shape)}, got {tuple(proto_values.shape)}"
            )
        self.proto_memory.copy_(proto_values)
        self.proto_memory_raw.copy_(proto_values)
        self.memory_initialized.fill_(True)
        self.memory_steps.fill_(1)

    @torch.no_grad()
    def update_ema_memory(self, v_batch: torch.Tensor) -> torch.Tensor:
        """Update online bias-corrected EMA prototype memory from ``v_batch`` ``(K, H, D)``."""
        v_det = v_batch.detach()
        mu = self.ema_decay
        self.memory_steps.add_(1)
        step = int(self.memory_steps.item())
        self.proto_memory_raw.mul_(mu).add_(v_det, alpha=(1.0 - mu))
        correction = 1.0 - (mu ** step)
        self.proto_memory.copy_(self.proto_memory_raw / max(correction, 1e-12))
        self.memory_initialized.fill_(True)
        return self.proto_memory

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_memory: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        When ``valid_mask`` (shape ``(N,)``, bool) is provided in batch-dynamic training:
        - ``v_batch`` is aggregated strictly from valid rows ``attn[valid_mask], x_val[valid_mask]``
          (never touching padded tail rows).
        - If ``valid_mask`` has fewer than ``TopK_1`` True entries, ``InsufficientBatchSizeForTopKError``
          is raised rather than silently falling back to padded rows.
        """
        n, f = x.shape
        _, x_val, attn = self.project_qv(x)

        effective_bias = bias if (self.training or self.eval_use_bias) else None
        bias_b = format_routing_bias(effective_bias, self.head, self.Prototypes, attn.device, attn.dtype)

        _, topk_indices = torch.topk(F.sigmoid(attn) + bias_b, self.TopK_2, dim=-1)
        mask = torch.zeros_like(attn, dtype=torch.bool).scatter_(-1, topk_indices, True)

        should_update_ema = (
            (self.training and self.memory_mode == "ema")
            if update_memory is None
            else bool(update_memory)
        )

        if self.training or self.memory_mode == "batch":
            if valid_mask is not None:
                vm = valid_mask.to(device=attn.device, dtype=torch.bool)
                if vm.ndim != 1 or vm.shape[0] != n:
                    raise ValueError(f"Expected valid_mask of shape ({n},), got {tuple(vm.shape)}")
                v_batch = self.aggregate_prototypes(
                    attn[vm],
                    x_val[vm],
                    topk_1=self.TopK_1,
                    context="valid_masked_batch",
                )
            else:
                v_batch = self.aggregate_prototypes(
                    attn,
                    x_val,
                    topk_1=self.TopK_1,
                    context="train_batch" if self.training else "eval_batch",
                )

            if should_update_ema:
                v_mem = self.update_ema_memory(v_batch)
                if self.ema_train_read == "ste_blend":
                    v_proto = v_batch + (v_mem - v_batch).detach()
                else:
                    v_proto = v_batch
            else:
                v_proto = v_batch
        else:
            if not bool(self.memory_initialized.item()):
                raise RuntimeError(
                    f"BalOptMP(memory_mode='{self.memory_mode}') called in eval() before "
                    "prototype memory was initialized."
                )
            v_proto = self.proto_memory.to(device=x.device, dtype=x.dtype)

        proto_weights = F.softmax(attn.masked_fill(~mask, float("-inf")), dim=-1)
        v_enh = torch.einsum("nhr, rhd -> nhd", proto_weights, v_proto)

        alpha_sig = F.sigmoid(self.alpha)
        beta_sig = F.sigmoid(self.beta)
        term_x = alpha_sig * x_val
        term_v = beta_sig * v_enh
        out = term_x + term_v

        with torch.no_grad():
            if valid_mask is not None:
                vm = valid_mask.to(device=attn.device, dtype=torch.bool)
                tx_eval = term_x[vm]
                tv_eval = term_v[vm]
            else:
                tx_eval = term_x
                tv_eval = term_v
            x_norm = float(tx_eval.norm().item())
            v_norm = float(tv_eval.norm().item())
            self.last_diag = {
                "sigmoid_alpha": alpha_sig.squeeze(-1).detach().cpu().tolist(),
                "sigmoid_beta": beta_sig.squeeze(-1).detach().cpu().tolist(),
                "term_x_norm": x_norm,
                "term_v_norm": v_norm,
                "proto_to_x_norm_ratio": float(v_norm / max(x_norm, 1e-12)),
                "v_proto_norm": float(v_proto.detach().norm().item()),
                "used_persistent_memory": bool((not self.training) and (self.memory_mode != "batch")),
            }

        return out.reshape(n, f), topk_indices
