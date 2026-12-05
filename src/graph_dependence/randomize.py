"""Degree-preserving randomization of an undirected graph given as an ``edge_index``."""

from __future__ import annotations

import random

import torch
from torch import Tensor

from .graph import both_directions, undirected_pairs


def randomize_edges(
    edge_index: Tensor,
    num_nodes: int,
    *,
    forbidden: Tensor | None = None,
    swaps_per_edge: int = 10,
    seed: int = 0,
) -> Tensor:
    """Randomize an undirected simple graph so that every node keeps its degree.

    One double-edge swap is attempted at a time: two edges (a, b) and (c, d)
    are drawn uniformly, and (a, d), (c, b) or (a, c), (b, d) is proposed with
    equal probability. A proposal that would create a self-loop, a repeated
    edge or a ``forbidden`` pair is rejected, and the graph stays as it is for
    that step. Rejected steps count, which is what makes the chain's
    stationary distribution uniform over the simple graphs it can reach with
    these degrees (Fosdick et al., SIAM Review 2018). Applying many swaps at
    once from one pairing of the edges does not have this property.

    ``edge_index`` holds both directions of every edge, as PyTorch Geometric
    stores undirected graphs, and so does the result. ``forbidden`` is a
    [2, F] tensor of node pairs that must not become edges, for example the
    held-out pairs of a link-prediction split.

    To train your own model on a randomized graph::

        data.edge_index = randomize_edges(data.edge_index, data.num_nodes, seed=seed)
    """
    pairs, _ = undirected_pairs(edge_index, num_nodes)
    edges = pairs.t().tolist()
    if len(edges) < 2:
        raise ValueError("the graph needs at least two edges to randomize")
    banned = set()
    if forbidden is not None:
        banned = {_key(a, b, num_nodes) for a, b in forbidden.t().tolist()}
    _swap_chain(edges, num_nodes, banned, swaps_per_edge * len(edges), random.Random(seed))
    return both_directions(torch.tensor(edges, dtype=torch.long).t())


def _key(a: int, b: int, num_nodes: int) -> int:
    """One integer per unordered node pair."""
    return a * num_nodes + b if a < b else b * num_nodes + a


def _swap_chain(
    edges: list[list[int]], num_nodes: int, banned: set[int], steps: int, rng: random.Random
) -> None:
    """Attempt ``steps`` double-edge swaps on ``edges`` in place; rejected steps still count."""
    present = {_key(a, b, num_nodes) for a, b in edges}
    m = len(edges)
    for _ in range(steps):
        i, j = rng.randrange(m), rng.randrange(m)
        if i == j:
            continue
        (a, b), (c, d) = edges[i], edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        new = (_key(a, d, num_nodes), _key(c, b, num_nodes))
        if a == d or c == b or not present.isdisjoint(new) or not banned.isdisjoint(new):
            continue
        present.difference_update((_key(a, b, num_nodes), _key(c, d, num_nodes)))
        present.update(new)
        edges[i], edges[j] = [a, d], [c, b]
