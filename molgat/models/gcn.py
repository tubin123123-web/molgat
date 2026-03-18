from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_add_pool, global_max_pool, global_mean_pool


@dataclass
class GCNConfig:
    in_dim: int
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1
    pool: Literal["mean", "add", "max"] = "mean"
    out_dim: int = 1


class GCNGraphModel(nn.Module):
    """
    图级 GCN：
    - 多层 GCNConv
    - pooling 得到图表征
    - MLP 输出 [B, out_dim]
    """

    def __init__(self, cfg: GCNConfig):
        super().__init__()
        self.cfg = cfg

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(cfg.in_dim, cfg.hidden_dim))
        for _ in range(cfg.num_layers - 1):
            self.convs.append(GCNConv(cfg.hidden_dim, cfg.hidden_dim))

        self.mlp = nn.Sequential(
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
        return self.mlp(g)