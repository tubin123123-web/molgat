from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_add_pool, global_max_pool, global_mean_pool


@dataclass
class GATConfig:
    """
    中文解释：
    用 dataclass 管理 GAT 的超参数，便于从 yaml 读取后构建模型。
    """
    in_dim: int                 # 输入节点特征维度（来自 data.x.size(-1)）
    hidden_dim: int = 128       # 每层隐藏维度
    num_layers: int = 3         # GATConv 层数
    heads: int = 4              # multi-head attention 头数
    dropout: float = 0.1        # dropout 概率
    attn_dropout: float = 0.1   # GATConv 内部 attention dropout
    pool: Literal["mean", "add", "max"] = "mean"  # 图级聚合方式
    out_dim: int = 1            # 输出维度=任务数（分类/回归都适用）


class GATGraphModel(nn.Module):
    """
    中文解释：
    一个用于“图级预测”的 GAT 模型：
    - 多层 GATConv 对节点进行消息传递
    - pooling 把节点表征聚合成图表征
    - MLP head 输出每个任务的预测值（logit 或回归值）
    """

    def __init__(self, cfg: GATConfig):
        super().__init__()
        self.cfg = cfg

        # 中文解释：
        # GATConv 的输出维度规则：
        # - 当 concat=True（默认）时，输出维度 = out_channels * heads
        # 因此我们每层设置 out_channels = hidden_dim // heads（或直接 hidden_dim）要小心维度。
        #
        # 这里采用一种常见做法：
        # - 每层设置 out_channels = hidden_dim
        # - concat=True => 实际输出维度为 hidden_dim * heads
        # 然后下一层的输入维度就相应变大。
        #
        # 优点：表达能力强；缺点���维度膨胀。
        # 为了控制规模，我们采用 concat=False（让多头平均），这样输出维度就是 hidden_dim。
        self.convs = nn.ModuleList()

        # 第一层：in_dim -> hidden_dim
        self.convs.append(
            GATConv(
                in_channels=cfg.in_dim,
                out_channels=cfg.hidden_dim,
                heads=cfg.heads,
                concat=False,          # 中文解释：多头不拼接，输出仍是 hidden_dim
                dropout=cfg.attn_dropout,
                add_self_loops=True,
            )
        )

        # 中间层：hidden_dim -> hidden_dim
        for _ in range(cfg.num_layers - 1):
            self.convs.append(
                GATConv(
                    in_channels=cfg.hidden_dim,
                    out_channels=cfg.hidden_dim,
                    heads=cfg.heads,
                    concat=False,
                    dropout=cfg.attn_dropout,
                    add_self_loops=True,
                )
            )

        # 图级 head：pool 后接两层 MLP
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.out_dim),
        )

    def pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        # 中文解释：
        # batch 是 PyG DataLoader 自动拼接多个图时生成的向量，
        # 表示每个节点属于哪个图（0..B-1）。
        if self.cfg.pool == "mean":
            return global_mean_pool(x, batch)
        if self.cfg.pool == "add":
            return global_add_pool(x, batch)
        if self.cfg.pool == "max":
            return global_max_pool(x, batch)
        raise ValueError(f"Unknown pool {self.cfg.pool}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        中文解释：
        输入是一个“batch of graphs”拼接后的大图：
        - x: [total_nodes, in_dim]
        - edge_index: [2, total_edges]
        - batch: [total_nodes] 每个节点属于哪个图
        输出：
        - out: [batch_size, out_dim]
        """
        # 中文解释（非常关键）：
        # MoleculeNet 里节点特征 x 有时是整型（torch.long），但 GATConv 内部会做线性层，
        # CUDA 上不支持 Long 的 addmm，所以需要统一转 float。
        #
        # 这不会改变 one-hot 语义，只是把 0/1 从整数变成浮点数。
        if not x.is_floating_point():
            x = x.float()

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.elu(x)  # GAT 常用激活：ELU
            x = F.dropout(x, p=self.cfg.dropout, training=self.training)

        g = self.pool(x, batch)  # [B, hidden_dim]
        out = self.mlp(g)        # [B, out_dim]
        return out