"""Train one model on the real graph, a randomized graph and no edges, and split its drop."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import torch
from torch import Tensor

from .fit import Budget, Run, best_fit, score_on
from .graph import with_degree
from .link import link_task
from .node import node_task
from .randomize import randomize_edges
from .report import ARMS, LABEL_WIDTH, LABELS, Report, seed_note
from .task import Task

RUNS = {
    "real": "real-graph",
    "no_edges": "no-edge",
    "randomized": "randomized-graph",
    "no_edges_with_degree": "no-edge with degree",
    "real_with_degree": "real-graph with degree",
}
# The degree arms use the same real and empty graphs; they differ only in the input features.
GRAPH_OF = {
    "real": "real",
    "no_edges": "no_edges",
    "randomized": "randomized",
    "no_edges_with_degree": "no_edges",
    "real_with_degree": "real",
}


def gain_penalty(
    make_model: Callable[[int, int], torch.nn.Module],
    data: Any,
    task: str,
    *,
    seeds: int | Iterable[int] = 5,
    lrs: Iterable[float] = (0.01, 0.001),
    max_epochs: int = 10_000,
    patience: int = 1000,
    metric: str | Callable[[Tensor, Tensor], float] | None = None,
    test_time_drop: bool = False,
    splits: dict[str, Tensor] | None = None,
    hide_targets: float = 0.3,
    embedding_dim: int = 64,
    swaps_per_edge: int = 10,
    weight_decay: float = 0.0,
    degree_control: bool = False,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> Report:
    """Train one model on the real graph, a randomized graph and no edges, and split the drop.

    Parameters
    ----------
    make_model
        ``make_model(in_channels, out_channels)`` returns a fresh module whose
        ``forward(x, edge_index)`` gives one row per node, for example
        ``lambda i, o: torch_geometric.nn.GCN(i, 64, num_layers=2, out_channels=o)``.
        For node classification the rows are class logits. For link prediction,
        they are embeddings of size ``embedding_dim``, and a pair is scored by
        an MLP on their elementwise product.
    data
        A PyTorch Geometric ``Data`` object, or a dataset holding one. The graph
        must be undirected. Node classification needs ``x``, ``y`` and
        one-dimensional ``train_mask``, ``val_mask`` and ``test_mask``.
    task
        ``"node"`` or ``"link"``.
    seeds
        How many seeds, or a list of distinct seeds. Arms with the same input
        features start from the same weights for each seed. Each seed gets its
        own randomized graph.
    lrs
        Learning rates tried for every run; each run keeps the one with the
        best validation score, so the arms get the same tuning effort.
    max_epochs, patience
        Training stops after ``patience`` epochs with no improvement on
        validation. The report names any run still improving at ``max_epochs``.
        Stopping early is not proof of convergence: a randomized-graph run can
        sit on a plateau and improve much later, so if its best epoch is small,
        double ``patience`` and see whether the penalty moves.
    metric
        Node classification: ``"accuracy"`` (default) or a function
        ``(logits, labels) -> float`` in [0, 1], higher better. Link
        prediction: ``"hits@K"`` (default ``"hits@20"``) or ``"mrr"``.
    test_time_drop
        Also evaluate each real-graph model on the randomized graph without
        retraining, and report that fall separately.
    splits
        Link prediction only. A dict of node-pair tensors: ``train``, ``valid``
        and ``test`` of shape [2, E], and ``valid_neg`` and ``test_neg`` of
        shape [2, M] (shared negatives) or [E, K, 2] (K per positive). Without
        it the edges of ``data`` are split at random, the same way every time.
    hide_targets
        Link prediction only. The share of training links drawn as each
        epoch's positives and removed from message passing for that epoch.
        0 trains on all links while the model reads them.
    embedding_dim
        Link prediction only. The width of the output row of each node.
    swaps_per_edge
        Attempted double-edge swaps per edge when randomizing the graph.
    degree_control
        Train two additional arms: one with real edges and one with no edges.
        Both receive the standardized log-degree feature computed from the
        original graph (from training links only for link prediction). The
        report separates the improvement of adding degree to the edgeless model
        from the improvement of adding edges while degree is fixed.
    weight_decay
        Weight decay passed to Adam for every run.
    device
        Where to train. Defaults to CUDA, falling back to CPU if CUDA is unavailable.
    verbose
        Print one line as each run finishes.

    Returns
    -------
    Report
        Each arm's scores and the contrasts between them.
    """
    if task not in ("node", "link"):
        raise ValueError("task is 'node' or 'link'")
    seeds = _seed_list(seeds)
    budget = Budget(tuple(float(lr) for lr in lrs), weight_decay, max_epochs, patience)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = _one_graph(data)
    task_for = _task_maker(task, make_model, metric, splits, hide_targets, embedding_dim, device)
    spec = task_for(data)
    tasks = _arm_tasks(spec, data, degree_control, task_for)

    results = [
        _train_seed(seed, tasks, budget, swaps_per_edge, test_time_drop, device, verbose)
        for seed in seeds
    ]
    if verbose:
        print(flush=True)
    return _report(spec, seeds, budget, results)


class _SeedResult(NamedTuple):
    runs: dict[str, Run]  # one run per arm, weights dropped
    on_randomized: float | None  # the real-graph model read on the randomized graph


def _train_seed(
    seed: int,
    tasks: dict[str, Task],
    budget: Budget,
    swaps_per_edge: int,
    test_time_drop: bool,
    device: torch.device,
    verbose: bool,
) -> _SeedResult:
    """Fit every arm for one seed, each on its graph from this seed's randomization."""
    spec = tasks["real"]
    graphs = _seed_graphs(spec, seed, swaps_per_edge, device)
    runs: dict[str, Run] = {}
    on_randomized = None
    for arm, arm_task in tasks.items():
        keep = test_time_drop and arm == "real"
        run = best_fit(arm_task, graphs[GRAPH_OF[arm]], seed, budget, keep, device)
        if verbose:
            print(_progress(seed, arm, run), flush=True)
        if run.state is not None:
            on_randomized = 100 * score_on(spec, run.state, graphs["randomized"], device)
        runs[arm] = run._replace(state=None)
    return _SeedResult(runs, on_randomized)


def _seed_list(seeds: int | Iterable[int]) -> list[int]:
    seeds = list(range(seeds)) if isinstance(seeds, int) else [int(s) for s in seeds]
    if len(seeds) < 2:
        raise ValueError("at least two seeds are needed for a paired interval")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    return seeds


def _one_graph(data: Any) -> Any:
    """The graph, when ``data`` is a dataset containing a single graph."""
    if not isinstance(data, torch.utils.data.Dataset):
        return data
    if len(data) != 1:  # type: ignore[arg-type]
        raise ValueError("the dataset holds several graphs; pass the one graph to train on")
    return data[0]


def _task_maker(
    task: str,
    make_model: Callable,
    metric: str | Callable | None,
    splits: dict[str, Tensor] | None,
    hide_targets: float,
    embedding_dim: int,
    device: torch.device,
) -> Callable[[Any], Task]:
    """A function from node features to the task, allowing degree to be added as a feature."""
    if task == "node":
        return lambda features: node_task(make_model, features, metric, device)
    if metric is not None and not isinstance(metric, str):
        raise ValueError("link prediction: metric is 'hits@K' or 'mrr'")
    return lambda features: link_task(
        make_model, features, metric, splits, hide_targets, embedding_dim, device
    )


def _arm_tasks(
    spec: Task, data: Any, degree_control: bool, task_for: Callable[[Any], Task]
) -> dict[str, Task]:
    tasks: dict[str, Task] = dict.fromkeys(ARMS, spec)
    if degree_control:
        degree_spec = task_for(with_degree(data, spec.graph))
        tasks["no_edges_with_degree"] = degree_spec
        tasks["real_with_degree"] = degree_spec
    return tasks


def _seed_graphs(
    spec: Task, seed: int, swaps_per_edge: int, device: torch.device
) -> dict[str, Tensor]:
    """The real graph, no edges, and this seed's randomized graph."""
    randomized = randomize_edges(
        spec.graph,
        spec.num_nodes,
        forbidden=spec.forbidden,
        swaps_per_edge=swaps_per_edge,
        seed=seed,
    )
    graphs = {"real": spec.graph, "no_edges": spec.graph[:, :0], "randomized": randomized}
    return {g: e.to(device) for g, e in graphs.items()}


def _progress(seed: int, arm: str, run: Run) -> str:
    return (
        f"seed {seed}  {LABELS[arm]:<{LABEL_WIDTH}} lr {run.lr:<7g} best epoch {run.epoch:>5}  "
        f"validation {100 * run.valid:5.1f}  test {100 * run.test:5.1f}"
    )


def _report(spec: Task, seeds: list[int], budget: Budget, results: list[_SeedResult]) -> Report:
    runs = {arm: [result.runs[arm] for result in results] for arm in results[0].runs}
    scores = {arm: [100 * r.test for r in arm_runs] for arm, arm_runs in runs.items()}
    if results[0].on_randomized is not None:
        scores["real_on_randomized"] = [
            r.on_randomized for r in results if r.on_randomized is not None
        ]
    return Report(
        scores=scores,
        metric=f"{spec.metric} on a 0-100 scale",
        task=spec.name,
        run_ids=tuple(seeds),
        seeds=seeds,
        lrs=budget.lrs,
        best_epoch={arm: [r.epoch for r in arm_runs] for arm, arm_runs in runs.items()},
        epochs_trained={arm: [r.trained for r in arm_runs] for arm, arm_runs in runs.items()},
        chosen_lr={arm: [r.lr for r in arm_runs] for arm, arm_runs in runs.items()},
        notes=_notes(spec, len(seeds), runs, budget.max_epochs),
    )


def _notes(spec: Task, n_seeds: int, runs: dict[str, list[Run]], max_epochs: int) -> list[str]:
    notes = list(spec.notes)
    if n_seeds < 5:
        notes.append(seed_note(n_seeds))
    for arm, arm_runs in runs.items():
        unfinished = sum(not r.converged for r in arm_runs)
        if unfinished:
            notes.append(
                f"{unfinished} of {n_seeds} {RUNS[arm]} runs reached max_epochs={max_epochs} "
                "without stopping early. Raise max_epochs: the drop depends on how long these "
                "runs train."
            )
    return notes
