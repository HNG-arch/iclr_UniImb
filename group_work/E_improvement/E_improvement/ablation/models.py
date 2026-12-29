import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.DBP import FFN, RMSNorm
from model.Pertu import Graph_Pertu_Strategy

from ablation.backbones.GIN import GIN
from ablation.backbones.GCN import GCN
from ablation.backbones.GraphSAGE import SAGE


class BalOptNoBalance(nn.Module):
    """
    A5 implementation assumption:
    Keep prototype attention and both TopK operations,
    but remove the dynamic balancing bias from prototype selection.
    """

    def __init__(self, dim, dim_attn, Prototypes, head, TopK_2, TopK_1):
        super(BalOptNoBalance, self).__init__()

        if Prototypes == 0:
            raise ValueError("Prototypes must be greater than zero")
        if TopK_1 == 0 or TopK_2 == 0:
            raise ValueError("TopK_1 and TopK_2 must be greater than zero")

        self.head_dim = dim_attn // head
        self.query = nn.Linear(dim, dim_attn)
        self.key = nn.Parameter(
            torch.randn((Prototypes, head, self.head_dim))
        )
        self.value = nn.Linear(dim, dim)
        self.emb = nn.Parameter(
            torch.full((head, Prototypes), 0).unsqueeze(0).float()
        )
        self.alpha = nn.Parameter(
            torch.tensor([math.log(9) for _ in range(head)]).unsqueeze(-1)
        )
        self.beta = nn.Parameter(
            torch.tensor([math.log(0.01) for _ in range(head)]).unsqueeze(-1)
        )

        self.Prototypes = Prototypes
        self.head = head
        self.TopK_2 = TopK_2
        self.TopK_1 = TopK_1

    def forward(self, x, bias=None):
        n, f = x.shape

        q = self.query(x).reshape(n, self.head, self.head_dim)

        attn = torch.einsum(
            "nhd,rhd->nhr", q, self.key
        ) / (self.head_dim ** 0.5)

        _, topk_indices = torch.topk(
            F.sigmoid(attn), self.TopK_2, dim=-1
        )
        mask = torch.zeros_like(
            attn, dtype=torch.bool
        ).scatter_(-1, topk_indices, 1)

        _, topk_indices2 = torch.topk(
            attn, self.TopK_1, dim=0
        )
        mask2 = torch.zeros_like(
            attn, dtype=torch.bool
        ).scatter_(0, topk_indices2, 1)

        x_value = self.value(x).reshape(
            n, self.head, self.head_dim
        )

        v = torch.einsum(
            "nhr,nhd->rhd",
            F.sigmoid(attn + mask2.log() + self.emb),
            x_value,
        )

        v = torch.einsum(
            "nhr,rhd->nhd",
            F.softmax(attn + mask.log(), dim=-1),
            v,
        )

        v = (
            F.sigmoid(self.alpha) * x_value
            + F.sigmoid(self.beta) * v
        )

        return v.reshape(n, f), topk_indices


class DBPNoBalance(nn.Module):
    """DBP with the A5 BalOptNoBalance implementation."""

    def __init__(
        self, dim, TopK_2, TopK_1, head=4, Prototypes=16
    ):
        super(DBPNoBalance, self).__init__()

        self.balopt = BalOptNoBalance(
            dim, dim, Prototypes, head, TopK_2, TopK_1
        )
        self.FFN = FFN(dim, dim)
        self.norm1 = RMSNorm(dim)

        self.alpha = nn.Parameter(torch.tensor(math.log(9)))
        self.beta = nn.Parameter(
            torch.tensor(math.log(math.sqrt(2) + 1))
        )
        self.gamma = nn.Parameter(torch.tensor(math.log(9)))
        self.delta = nn.Parameter(
            torch.tensor(math.log(math.sqrt(2) + 1))
        )

    def forward(self, x, bias=None):
        x = self.norm1(F.sigmoid(self.gamma) * x)
        a, topk_indices = self.balopt(x, bias)

        out = (
            F.sigmoid(self.alpha) * self.FFN(x)
            + F.sigmoid(self.beta) * a
        )

        return out, topk_indices


class AblationUniImb(nn.Module):
    """
    Unified A0-A5 model.

    Set args.ablation_variant to one of:
    A0, A1, A2, A3, A4, A5.
    """

    VALID_VARIANTS = {"A0", "A1", "A2", "A3", "A4", "A5"}

    def __init__(self, args):
        super(AblationUniImb, self).__init__()

        self.variant = getattr(args, "ablation_variant", "A0")
        if self.variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"Unknown ablation variant: {self.variant}"
            )

        args.use_topo_enc = self.variant != "A2"

        self.encoder = FFN(args.dim, args.dim)
        self.decoder = FFN(args.dim, args.n_class)
        self.norm = RMSNorm(args.dim)

        self.alpha = nn.Parameter(torch.tensor(0.))
        self.beta = nn.Parameter(torch.tensor(0.))

        if args.bb == "gin":
            self.embedding = GIN(args)
        elif args.bb == "gcn":
            self.embedding = GCN(args)
        elif args.bb in ("sage", "graphsage"):
            self.embedding = SAGE(args)
        else:
            raise ValueError(f"Unsupported backbone: {args.bb}")

        self.aug = Graph_Pertu_Strategy()

        self.TopK_1 = args.TopK_1
        self.TopK_2 = args.TopK_2

        self.Pertu = (
            bool(args.Pertu) and self.variant != "A3"
        )

        if self.variant == "A4":
            self.DBP = None
        elif self.variant == "A5":
            self.DBP = DBPNoBalance(
                args.dim,
                args.TopK_2,
                args.TopK_1,
                args.head,
                args.Prototypes,
            )
        else:
            from model.DBP import Dynamic_Balnaced_Prototype

            self.DBP = Dynamic_Balnaced_Prototype(
                args.dim,
                args.TopK_2,
                args.TopK_1,
                args.head,
                args.Prototypes,
            )

    def forward(
        self, data, x, RWPE, adj_t, batch,
        index, bias, alpha
    ):
        if self.Pertu:
            adj_t, x = self.aug(data)
            x = x.to(dtype=data.x.dtype)

        x = self.embedding(data, x, RWPE, adj_t, batch)

        mixup_alpha = 0 if self.variant == "A1" else alpha

        if mixup_alpha > 0:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            mixed_x = lam * x + (1 - lam) * x[index, :]
            x = torch.cat((x, mixed_x), dim=0)

        x = self.encoder(x)

        if self.variant == "A4":
            logits = self.decoder(x)
            return F.log_softmax(logits, dim=1), None

        c, topk_indices = self.DBP(x, bias)

        x = F.sigmoid(self.alpha) * c
        logits = self.decoder(x)

        return F.log_softmax(logits, dim=1), topk_indices
