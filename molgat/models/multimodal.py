from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool


@dataclass
class MultiModalConfig:
    # graph branch
    in_dim: int
    graph_hidden_dim: int = 128
    graph_num_layers: int = 3
    graph_type: Literal["gat", "gcn"] = "gat"
    heads: int = 4
    attn_dropout: float = 0.1
    dropout: float = 0.1

    # smiles branch
    vocab_size: int = 128
    pad_id: int = 0
    smiles_emb_dim: int = 128
    smiles_hidden_dim: int = 256
    smiles_num_layers: int = 2
    smiles_bidirectional: bool = False

    # fusion + head
    fusion_hidden_dim: int = 256
    out_dim: int = 1


class GraphSmilesLateFusionModel(nn.Module):
    """
    图 + SMILES(LSTM) 的 late fusion.
    """

    def __init__(self, cfg: MultiModalConfig):
        super().__init__()
        self.cfg = cfg

        # ---- graph encoder ----
        self.convs = nn.ModuleList()
        if cfg.graph_type == "gat":
            self.convs.append(
                GATConv(cfg.in_dim, cfg.graph_hidden_dim, heads=cfg.heads, concat=False, dropout=cfg.attn_dropout)
            )
            for _ in range(cfg.graph_num_layers - 1):
                self.convs.append(
                    GATConv(cfg.graph_hidden_dim, cfg.graph_hidden_dim, heads=cfg.heads, concat=False, dropout=cfg.attn_dropout)
                )
        elif cfg.graph_type == "gcn":
            self.convs.append(GCNConv(cfg.in_dim, cfg.graph_hidden_dim))
            for _ in range(cfg.graph_num_layers - 1):
                self.convs.append(GCNConv(cfg.graph_hidden_dim, cfg.graph_hidden_dim))
        else:
            raise ValueError(f"Unknown graph_type: {cfg.graph_type}")

        # ---- smiles encoder (LSTM) ----
        self.emb = nn.Embedding(cfg.vocab_size, cfg.smiles_emb_dim, padding_idx=cfg.pad_id)
        self.lstm = nn.LSTM(
            input_size=cfg.smiles_emb_dim,
            hidden_size=cfg.smiles_hidden_dim,
            num_layers=cfg.smiles_num_layers,
            dropout=cfg.dropout if cfg.smiles_num_layers > 1 else 0.0,
            bidirectional=cfg.smiles_bidirectional,
            batch_first=True,
        )
        self.smiles_out_dim = cfg.smiles_hidden_dim * (2 if cfg.smiles_bidirectional else 1)

        # ---- fusion ----
        fusion_in = cfg.graph_hidden_dim + self.smiles_out_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_in, cfg.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_hidden_dim, cfg.out_dim),
        )

    def encode_graph(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = x.float()

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.elu(x) if self.cfg.graph_type == "gat" else F.relu(x)
            x = F.dropout(x, p=self.cfg.dropout, training=self.training)

        return global_mean_pool(x, batch)  # [B, graph_hidden_dim]

    def encode_smiles(self, smiles_ids: torch.Tensor, smiles_lengths: torch.Tensor) -> torch.Tensor:
        """
        smiles_ids: [B, Lmax]
        smiles_lengths: [B]
        """
        x = self.emb(smiles_ids)  # [B, L, emb]
        packed = nn.utils.rnn.pack_padded_sequence(
            x, smiles_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)

        if self.cfg.smiles_bidirectional:
            h_f = h_n[-2]
            h_b = h_n[-1]
            h = torch.cat([h_f, h_b], dim=-1)
        else:
            h = h_n[-1]
        return h  # [B, smiles_out_dim]

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        smiles_ids: torch.Tensor,
        smiles_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        完整 forward：图分支 + 文本分支 + concat 融合 + head 输出
        """
        h_graph = self.encode_graph(x, edge_index, batch)                  # [B, Hg]
        h_smiles = self.encode_smiles(smiles_ids, smiles_lengths)          # [B, Hs]
        h = torch.cat([h_graph, h_smiles], dim=-1)                         # [B, Hg+Hs]
        out = self.fusion_mlp(h)                                           # [B, out_dim]
        return out