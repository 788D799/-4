from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv


class GATEncoder(nn.Module):
    """PyTorch Geometric heterogeneous GAT encoder, Section 4.1."""

    def __init__(self, n_layers: int, embed_dim: int, n_heads: int, metadata=None):
        super().__init__()
        self.n_layers = n_layers
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.metadata = metadata or (
            ["task", "group", "server"],
            [
                ("task", "depends", "task"),
                ("task", "match", "group"),
                ("group", "rev_match", "task"),
                ("group", "served_by", "server"),
                ("server", "rev_served_by", "group"),
            ],
        )
        self.input_proj = nn.ModuleDict({
            "task": nn.Linear(4, embed_dim),
            "group": nn.Linear(4, embed_dim),
            "server": nn.Linear(3, embed_dim),
        })
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            convs = {}
            for edge_type in self.metadata[1]:
                convs[edge_type] = GATConv(
                    (-1, -1),
                    embed_dim // n_heads,
                    heads=n_heads,
                    concat=True,
                    add_self_loops=False,
                )
            self.layers.append(HeteroConv(convs, aggr="sum"))
        self.activation = nn.ELU()
        self.frozen_layers = 0

    def freeze_layers(self, n_layers: int) -> None:
        self.frozen_layers = min(n_layers, self.n_layers)
        for idx, layer in enumerate(self.layers):
            requires_grad = idx >= self.frozen_layers
            for param in layer.parameters():
                param.requires_grad = requires_grad

    def forward(self, hetero_graph: HeteroData) -> torch.Tensor:
        x_dict = {node_type: self.activation(self.input_proj[node_type](hetero_graph[node_type].x)) for node_type in hetero_graph.node_types}
        for layer in self.layers:
            updated = layer(x_dict, hetero_graph.edge_index_dict)
            x_dict = {key: self.activation(updated.get(key, x_dict[key])) for key in x_dict}
        group_x = x_dict["group"]
        if group_x.numel() == 0:
            return torch.zeros(self.embed_dim, dtype=torch.float32)
        return group_x.mean(dim=0)
