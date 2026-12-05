"""Train one model on one graph until validation performance stops improving."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from .task import Task


@dataclass(frozen=True)
class Budget:
    """The tuning every arm gets: the same learning rates, decay and stopping rule."""

    lrs: tuple[float, ...]
    weight_decay: float
    max_epochs: int
    patience: int


class Run(NamedTuple):
    valid: float
    test: float
    epoch: int  # the epoch with the best validation score
    trained: int  # how many epochs the run lasted
    converged: bool
    state: dict[str, Tensor] | None
    lr: float


def best_fit(
    task: Task, graph: Tensor, seed: int, budget: Budget, keep_state: bool, device: torch.device
) -> Run:
    """For each learning rate, fit once and keep the run with the best validation score."""
    fits = [fit(task, graph, seed, lr, budget, keep_state, device) for lr in budget.lrs]
    return max(fits, key=lambda run: run.valid)


def fit(
    task: Task,
    graph: Tensor,
    seed: int,
    lr: float,
    budget: Budget,
    keep_state: bool,
    device: torch.device,
) -> Run:
    """Train one model on one graph; the test score is read once, at the best validation epoch."""
    torch.manual_seed(seed)  # the same initialization on all three graphs
    model = task.build().to(device)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=budget.weight_decay)
    best = Run(-math.inf, math.nan, 0, 0, False, None, lr)
    for epoch in range(1, budget.max_epochs + 1):
        if not _step(model, optimizer, task, graph, generator):
            if best.epoch == 0:
                raise RuntimeError(
                    f"the loss is not finite at the first step (learning rate {lr:g})"
                )
            # diverged: an earlier epoch, or another learning rate, is kept
            return best._replace(trained=epoch, converged=True)
        best = _keep_best(model, task, graph, epoch, best, keep_state)
        if epoch - best.epoch >= budget.patience:
            return best._replace(trained=epoch, converged=True)
    return best._replace(trained=budget.max_epochs)


def _step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    task: Task,
    graph: Tensor,
    generator: torch.Generator,
) -> bool:
    """One optimizer step. Returns False, without updating, if the loss is not finite."""
    model.train()
    optimizer.zero_grad()
    loss = task.loss(model, graph, generator)
    if not torch.isfinite(loss):
        return False
    loss.backward()
    if task.clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return True


def _keep_best(
    model: torch.nn.Module, task: Task, graph: Tensor, epoch: int, best: Run, keep_state: bool
) -> Run:
    """This epoch's run if it beats ``best`` on validation, otherwise ``best``."""
    model.eval()
    with torch.no_grad():
        valid = task.score(model, graph, "valid")
        if not valid > best.valid:
            return best
        state = copy.deepcopy(model.state_dict()) if keep_state else None
        test = task.score(model, graph, "test")
    return Run(valid, test, epoch, epoch, False, state, best.lr)


def score_on(task: Task, state: dict[str, Tensor], graph: Tensor, device: torch.device) -> float:
    """The test score of weights trained on one graph and applied to another, without retraining."""
    model = task.build().to(device)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return task.score(model, graph, "test")
