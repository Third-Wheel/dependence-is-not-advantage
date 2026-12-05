"""Undirected graphs stored as PyTorch Geometric ``edge_index`` tensors."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor


def undirected_pairs(edge_index: Tensor, num_nodes: int) -> tuple[Tensor, int]:
    """One column (u < v) per edge of an undirected graph, and how many self-loops were dropped."""
    u, v = edge_index.cpu()
    loops = int((u == v).sum())
    keys = torch.unique((u * num_nodes + v)[u != v])
    reverse = (keys % num_nodes) * num_nodes + keys // num_nodes
    if not torch.isin(reverse, keys).all():
        raise ValueError(
            "the graph is directed: some edge (u, v) has no (v, u). Degree-preserving "
            "double-edge swaps are defined here for undirected graphs; pass "
            "torch_geometric.utils.to_undirected(edge_index) if direction can be ignored."
        )
    keys = keys[keys // num_nodes < keys % num_nodes]
    return torch.stack([keys // num_nodes, keys % num_nodes]), loops


def both_directions(pairs: Tensor) -> Tensor:
    """An ``edge_index`` holding each pair in both directions."""
    return torch.cat([pairs, pairs.flip(0)], dim=1)


def drop_pairs(edge_index: Tensor, pairs: Tensor, num_nodes: int) -> Tensor:
    """``edge_index`` without the given node pairs, in either direction."""
    keys = edge_index[0] * num_nodes + edge_index[1]
    gone = torch.cat([pairs[0] * num_nodes + pairs[1], pairs[1] * num_nodes + pairs[0]])
    return edge_index[:, ~torch.isin(keys, gone)]


def with_degree(data: Any, graph: Tensor) -> Any:
    """``data`` with one more feature: the standardized log degree of each node in ``graph``."""
    degree = torch.bincount(graph[0].cpu(), minlength=data.num_nodes).double().log1p()
    spread = degree.std()
    column = (degree - degree.mean()) / spread if spread > 0 else torch.zeros_like(degree)
    out = copy.copy(data)
    out.x = torch.cat([data.x, column.to(data.x.dtype).unsqueeze(1).to(data.x.device)], dim=1)
    return out
