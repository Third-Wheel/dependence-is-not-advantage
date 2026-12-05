"""Node classification: class logits for every node, scored on the split masks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .graph import both_directions, undirected_pairs
from .task import Task, loop_note


def accuracy(logits: Tensor, y: Tensor) -> float:
    return float((logits.argmax(dim=1) == y).float().mean())


def node_task(
    make_model: Callable, data: Any, metric: str | Callable | None, device: torch.device
) -> Task:
    masks = _masks(data)
    pairs, loops = undirected_pairs(data.edge_index, data.num_nodes)
    measure = _measure(metric)
    x, y = data.x.to(device), data.y.to(device)
    masks = {k: m.to(device) for k, m in masks.items()}
    classes = int(y.max()) + 1

    def loss(model: torch.nn.Module, graph: Tensor, _: torch.Generator) -> Tensor:
        return F.cross_entropy(model(x, graph)[masks["train"]], y[masks["train"]])

    def score(model: torch.nn.Module, graph: Tensor, split: str) -> float:
        return float(measure(model(x, graph)[masks[split]], y[masks[split]]))

    return Task(
        name="node classification",
        metric=getattr(metric, "__name__", "accuracy"),
        graph=both_directions(pairs),
        num_nodes=data.num_nodes,
        forbidden=None,
        build=lambda: make_model(x.size(1), classes),
        loss=loss,
        score=score,
        clip=False,
        notes=loop_note(loops),
    )


def _masks(data: Any) -> dict[str, Tensor]:
    for name in ("x", "y", "train_mask", "val_mask", "test_mask"):
        if getattr(data, name, None) is None:
            raise ValueError(f"node classification needs data.{name}")
    masks = {"train": data.train_mask, "valid": data.val_mask, "test": data.test_mask}
    if any(m.dim() != 1 for m in masks.values()):
        raise ValueError(
            "the masks hold several splits; pick one, e.g. data.train_mask = data.train_mask[:, 0]"
        )
    return masks


def _measure(metric: str | Callable | None) -> Callable[[Tensor, Tensor], float]:
    if callable(metric):
        return metric
    if metric in (None, "accuracy"):
        return accuracy
    raise ValueError(
        "node classification: metric is 'accuracy' or a function (logits, labels) -> float"
    )
