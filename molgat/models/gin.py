from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_max_pool, global_mean_pool


@dataclass
class GINConfig:
    in_dim: int
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1
    eps: float = 0.0
    train_eps: bool = False
    pool: Literal["mean", "add", "max"] = "mean"
    out_dim: int = 1


def make_mlp(in_dim: int, hidden_dim: int, dropout: float) -> nn.Module:
    # 经典 GIN MLP：Linear -> ReLU -> Linear
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Dropout(dropout),
    )


class GINGraphModel(nn.Module):
    """
    图级 GIN：
    - 多层 GINConv(MLP)
    - pooling 得到图表征
    - MLP head 输出
    """

    def __init__(self, cfg: GINConfig):
        super().__init__()
        self.cfg = cfg

        self.convs = nn.ModuleList()

        # 第一层：in_dim -> hidden_dim
        nn1 = make_mlp(cfg.in_dim, cfg.hidden_dim, cfg.dropout)
        self.convs.append(GINConv(nn1, eps=cfg.eps, train_eps=cfg.train_eps))

        # 后续层：hidden_dim -> hidden_dim
        for _ in range(cfg.num_layers - 1):
            nnk = make_mlp(cfg.hidden_dim, cfg.hidden_dim, cfg.dropout)
            self.convs.append(GINConv(nnk, eps=cfg.eps, train_eps=cfg.train_eps))

        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.out_dim),
        )

    def pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if self.cfg.pool == "mean":
            return global_mean_pool(x, batch)
        if self.cfg.pool == "add":
            return global_add_pool(x, batch)
        if self.cfg.pool == "max":
            return global_max_pool(x, batch)
        raise ValueError(f"Unknown pool {self.cfg.pool}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = x.float()

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.cfg.dropout, training=self.training)

        g = self.pool(x, batch)
        return self.head(g)