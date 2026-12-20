"""UniImbMP model with configurable evaluation perturbation, head-wise balance, and prototype memory."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dbp_mp import DynamicBalancedPrototypeMP, FFN, RMSNorm


# Padding / RNG control policies:
# - ``official_pad``: official repeat-padding + official unmasked loss/v_batch + official RNG stream
# - ``real_last_batch``: real unpadded last training batch (for PROTEINS: 28 graphs -> 56 after Mixup >= TopK1=16),
#   consistent valid-sample definition across loss, prototype perception, EMA, and head counts, plus isolated eval RNG.
VARIANT_PRESETS: Dict[str, Dict[str, object]] = {
    "baseline": {
        "eval_pertu": True,
        "balance_mode": "official",
        "memory_mode": "batch",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "official_pad",
        "isolate_eval_rng": False,
    },
    # Optional control: disable eval perturbation only, keeping official padding & official RNG
    "A_official_pad": {
        "eval_pertu": False,
        "balance_mode": "official",
        "memory_mode": "batch",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "official_pad",
        "isolate_eval_rng": True,
    },
    # Controlled ablation chain A -> B -> C -> D -> E shares the exact same clean real-last-batch
    # training batch definition and isolated eval RNG so each step changes only one factor.
    "A": {
        "eval_pertu": False,
        "balance_mode": "official",
        "memory_mode": "batch",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
    "B": {
        "eval_pertu": False,
        "balance_mode": "global_fixed",
        "memory_mode": "batch",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
    "C": {
        "eval_pertu": False,
        "balance_mode": "per_head",
        "memory_mode": "batch",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
    "D_frozen": {
        "eval_pertu": False,
        "balance_mode": "official",
        "memory_mode": "frozen_train",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
    "D_ema": {
        "eval_pertu": False,
        "balance_mode": "official",
        "memory_mode": "ema",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
    "E_frozen": {
        "eval_pertu": False,
        "balance_mode": "per_head",
        "memory_mode": "frozen_train",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
    "E_ema": {
        "eval_pertu": False,
        "balance_mode": "per_head",
        "memory_mode": "ema",
        "proto_agg": "sigmoid_sum",
        "train_pad_mode": "real_last_batch",
        "isolate_eval_rng": True,
    },
}


class UniImbMP(nn.Module):
    """UniImb with head-wise load balancing, persistent prototype memory, and clean eval mode."""

    def __init__(
        self,
        args,
        *,
        eval_pertu: bool = False,
        memory_mode: str = "batch",
        proto_agg: str = "sigmoid_sum",
        ema_decay: float = 0.95,
        ema_train_read: str = "batch",
        eval_use_bias: bool = True,
        embedding_module: Optional[nn.Module] = None,
        aug_module: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()

        self.encoder = FFN(args.dim, args.dim)
        self.decoder = FFN(args.dim, args.n_class)
        self.norm = RMSNorm(args.dim)
        self.DBP = DynamicBalancedPrototypeMP(
            args.dim,
            args.TopK_2,
            args.TopK_1,
            args.head,
            args.Prototypes,
            memory_mode=memory_mode,
            proto_agg=proto_agg,
            ema_decay=ema_decay,
            ema_train_read=ema_train_read,
            eval_use_bias=eval_use_bias,
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

        if embedding_module is not None:
            self.embedding = embedding_module
        else:
            if args.bb == "gin":
                from backbone.GIN import GIN

                self.embedding = GIN(args)
            elif args.bb == "gcn":
                from backbone.GCN import GCN

                self.embedding = GCN(args)
            else:
                from backbone.GraphSAGE import SAGE

                self.embedding = SAGE(args)

        if aug_module is not None:
            self.aug = aug_module
        else:
            from model.Pertu import Graph_Pertu_Strategy

            self.aug = Graph_Pertu_Strategy()

        self.TopK_1 = args.TopK_1
        self.TopK_2 = args.TopK_2
        self.Pertu = bool(args.Pertu)
        self.eval_pertu = bool(eval_pertu)
        self.memory_mode = memory_mode
        self.proto_agg = proto_agg

    def encode_pre_balopt(
        self,
        data,
        x: torch.Tensor,
        RWPE: torch.Tensor,
        adj_t,
        batch: torch.Tensor,
        *,
        apply_pertu: bool,
    ) -> torch.Tensor:
        """Compute normalized representations right before ``BalOptMP`` (shape ``(N, dim)``)."""
        if apply_pertu and self.Pertu:
            adj_t, x = self.aug(data)
        h = self.embedding(data, x, RWPE, adj_t, batch)
        h = self.encoder(h)
        return self.DBP.pre_balopt(h)

    @torch.no_grad()
    def refresh_prototype_memory(
        self,
        train_loader,
        device: torch.device,
        *,
        ref_batch_size: int,
        mixup_factor: int = 2,
        batch_to_gpu_fn=None,
    ) -> Dict[str, object]:
        """Recompute and freeze deterministic training-set prototype memory.

        Strictly uses clean training graphs (no perturbation, no Mixup, padding excluded via
        ``batch['train_idx']``). Builds canonical ``entry_ids`` from graph IDs plus occurrence
        multiplicity so ties are broken identically regardless of DataLoader ordering.
        """
        was_training = self.training
        self.eval()
        attn_list = []
        xval_list = []
        entry_id_list = []
        graph_id_counts: Dict[int, int] = {}
        class_counts: Dict[int, int] = {}
        unique_graph_ids = set()

        for batch in train_loader:
            if batch_to_gpu_fn is not None:
                batch_to_gpu_fn(batch, device)
            data = batch["data"]
            train_idx = batch["train_idx"]
            h_pre = self.encode_pre_balopt(
                data, data.x, data.pos_enc, data.adj_t, data.ptr, apply_pertu=False
            )
            h_valid = h_pre[train_idx]
            _, x_val, attn = self.DBP.balopt.project_qv(h_valid)
            attn_list.append(attn)
            xval_list.append(x_val)

            # Build stable canonical entry IDs from graph.id (or sequential fallback)
            if "graph_ids" in batch:
                gids = [int(v) for v in batch["graph_ids"][: int(train_idx.shape[0])]]
            elif hasattr(data, "id"):
                gids = [int(v) for v in data.id[train_idx].detach().cpu().tolist()]
            else:
                base = len(entry_id_list)
                gids = list(range(base, base + int(train_idx.shape[0])))

            ys = data.y[train_idx].detach().cpu().tolist() if hasattr(data, "y") and data.y is not None else []
            for yv in ys:
                yi = int(yv)
                class_counts[yi] = class_counts.get(yi, 0) + 1

            for gid in gids:
                unique_graph_ids.add(gid)
                occ = graph_id_counts.get(gid, 0)
                graph_id_counts[gid] = occ + 1
                # Pack (gid, occ) monotonically into a 64-bit integer key
                entry_id_list.append(gid * 1000003 + occ)

        attn_all = torch.cat(attn_list, dim=0)
        xval_all = torch.cat(xval_list, dim=0)
        entry_ids = torch.tensor(entry_id_list, dtype=torch.long, device=attn_all.device)

        bank_info = self.DBP.balopt.set_frozen_memory_from_bank(
            attn_all,
            xval_all,
            ref_batch_size=ref_batch_size,
            mixup_factor=mixup_factor,
            entry_ids=entry_ids,
        )
        if was_training:
            self.train()

        bank_info["num_unique_train_graphs"] = len(unique_graph_ids)
        bank_info["train_entry_class_counts"] = {str(k): v for k, v in sorted(class_counts.items())}
        return bank_info

    def forward(
        self,
        data,
        x: torch.Tensor,
        RWPE: torch.Tensor,
        adj_t,
        batch: torch.Tensor,
        index: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        alpha: float,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_memory: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.Pertu and (self.training or self.eval_pertu):
            adj_t, x = self.aug(data)

        h = self.embedding(data, x, RWPE, adj_t, batch)

        if alpha > 0:
            if index is None:
                raise ValueError("index must be provided when alpha > 0 (Mixup enabled)")
            lam = np.random.beta(alpha, alpha)
            mixed_h = lam * h + (1.0 - lam) * h[index, :]
            h = torch.cat((h, mixed_h), dim=0)
            if valid_mask is not None:
                valid_mask = torch.cat((valid_mask, valid_mask[index]), dim=0)

        h = self.encoder(h)
        c, topk_indices = self.DBP(
            h,
            bias,
            valid_mask=valid_mask,
            update_memory=update_memory,
        )
        out = F.sigmoid(self.alpha) * c
        out = self.decoder(out)
        return F.log_softmax(out, dim=1), topk_indices
