"""What the trainer needs to know about a task: its graph, model, loss and score."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass
class Task:
    """What differs between node classification and link prediction."""

    name: str
    metric: str
    graph: Tensor  # the real message-passing graph, both directions
    num_nodes: int
    forbidden: Tensor | None  # pairs the randomized graph must not contain
    build: Callable[[], torch.nn.Module]
    loss: Callable[[Any, Tensor, torch.Generator], Tensor]
    score: Callable[[Any, Tensor, str], float]
    clip: bool
    notes: list[str]


def loop_note(loops: int) -> list[str]:
    """The report note for self-loops removed from the input graph, if there were any."""
    return [f"{loops} self-loops were removed from all three graphs."] if loops else []
