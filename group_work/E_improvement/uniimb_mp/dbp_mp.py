"""DynamicBalancedPrototypeMP wrapping BalOptMP with official DBP structure."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .balopt_mp import BalOptMP


class FFN(nn.Module):
    """SwiGLU feed-forward layer matching official ``model/DBP.py``."""

    def __init__(self, dim_in: int, dim_out: int, expand_ratio: int = 4, dropout: float = 0.3):
        super().__init__()
        self.W1 = nn.Linear(dim_in, expand_ratio * dim_in)
        self.W2 = nn.Linear(dim_in, expand_ratio * dim_in)
        self.W3 = nn.Linear(expand_ratio * dim_in, dim_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W3(self.dropout(F.silu(self.W1(x)) * self.W2(x)))


class RMSNorm(nn.Module):
    """Root Mean Square normalization matching official ``model/DBP.py``."""

    def __init__(self, d: int, p: float = -1.0, eps: float = 1e-8, bias: bool = False):
        super().__init__()
        self.eps = eps
        self.d = d
        self.p = p
        self.bias = bias
        self.scale = nn.Parameter(torch.ones(d))
        self.register_parameter("scale", self.scale)
        if self.bias:
            self.offset = nn.Parameter(torch.zeros(d))
            self.register_parameter("offset", self.offset)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p < 0.0 or self.p > 1.0:
            norm_x = x.norm(2, dim=-1, keepdim=True)
            d_x = self.d
        else:
            partial_size = int(self.d * self.p)
            partial_x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)
            norm_x = partial_x.norm(2, dim=-1, keepdim=True)
            d_x = partial_size
        rms_x = norm_x * (d_x ** (-0.5))
        x_normed = x / (rms_x + self.eps)
        if self.bias:
            return self.scale * x_normed + self.offset
        return self.scale * x_normed


class DynamicBalancedPrototypeMP(nn.Module):
    """Drop-in replacement for ``Dynamic_Balnaced_Prototype`` backed by ``BalOptMP``."""

    def __init__(
        self,
        dim: int,
        TopK_2: int,
        TopK_1: int,
        head: int = 4,
        Prototypes: int = 16,
        *,
        memory_mode: str = "batch",
        proto_agg: str = "sigmoid_sum",
        ema_decay: float = 0.95,
        ema_train_read: str = "batch",
        eval_use_bias: bool = True,
    ) -> None:
        super().__init__()
        self.balopt = BalOptMP(
            dim,
            dim,
            Prototypes,
            head,
            TopK_2,
            TopK_1,
            memory_mode=memory_mode,
            proto_agg=proto_agg,
            ema_decay=ema_decay,
            ema_train_read=ema_train_read,
            eval_use_bias=eval_use_bias,
        )
        self.FFN = FFN(dim, dim)
        self.norm1 = RMSNorm(dim)
        self.alpha = nn.Parameter(torch.tensor(math.log(9)))
        self.beta = nn.Parameter(torch.tensor(math.log(math.sqrt(2) + 1)))
        self.gamma = nn.Parameter(torch.tensor(math.log(9)))
        self.delta = nn.Parameter(torch.tensor(math.log(math.sqrt(2) + 1)))

    def pre_balopt(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm1(F.sigmoid(self.gamma) * x)

    def forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        valid_mask: Optional[torch.Tensor] = None,
        update_memory: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_norm = self.pre_balopt(x)
        a, topk_indices = self.balopt(
            x_norm,
            bias,
            valid_mask=valid_mask,
            update_memory=update_memory,
        )
        out = F.sigmoid(self.alpha) * self.FFN(x_norm) + F.sigmoid(self.beta) * a
        return out, topk_indices
