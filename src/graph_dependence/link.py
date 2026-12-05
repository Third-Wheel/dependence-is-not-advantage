"""Link prediction: use node embeddings to rank held-out links against non-links."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .graph import both_directions, drop_pairs, undirected_pairs
from .task import Task, loop_note

# The built-in split, used when no ``splits`` are passed.
VALID_SHARE = 0.05
TEST_SHARE = 0.10
EVAL_NEGATIVES = 1000  # shared non-links that every validation (or test) link is ranked against
SPLIT_SEED = 0
SPLIT_KEYS = {"train", "valid", "test", "valid_neg", "test_neg"}


class LinkModel(torch.nn.Module):
    """The user's encoder, then an MLP scoring a node pair from the product of its embeddings."""

    def __init__(self, encoder: torch.nn.Module, dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Sequential(
            torch.nn.Linear(dim, dim),
            torch.nn.ReLU(),
            torch.nn.Linear(dim, dim),
            torch.nn.ReLU(),
            torch.nn.Linear(dim, 1),
        )

    def pair_scores(self, z: Tensor, pairs: Tensor) -> Tensor:
        """Scores for pairs given as [2, M], or as [E, K, 2] with K pairs per row."""
        if pairs.dim() == 3:
            return self.head(z[pairs[..., 0]] * z[pairs[..., 1]]).squeeze(-1)
        return self.head(z[pairs[0]] * z[pairs[1]]).squeeze(-1)


def link_task(
    make_model: Callable,
    data: Any,
    metric: str | None,
    splits: dict[str, Tensor] | None,
    hide_targets: float,
    embedding_dim: int,
    device: torch.device,
) -> Task:
    metric = _check(data, metric, hide_targets)
    n = data.num_nodes
    splits, notes = _resolve_splits(data, splits)
    train, _ = undirected_pairs(both_directions(splits["train"]), n)
    x = data.x.to(device)
    train_dev = train.to(device)
    held = {k: v.to(device) for k, v in splits.items() if k != "train"}
    n_hidden = max(1, round(hide_targets * train.size(1))) if hide_targets else 0

    def build() -> torch.nn.Module:
        return LinkModel(make_model(x.size(1), embedding_dim), embedding_dim)

    def loss(model: LinkModel, graph: Tensor, generator: torch.Generator) -> Tensor:
        # The generator comes from the seed, so all three graphs use the same pairs.
        if n_hidden:
            order = torch.randperm(train.size(1), generator=generator)
            pos = train_dev[:, order[:n_hidden].to(device)]
            graph = drop_pairs(graph, pos, n)
        else:
            pos = train_dev
        neg = torch.randint(n, (2, pos.size(1)), generator=generator).to(device)
        z = model.encoder(x, graph)
        out = torch.cat([model.pair_scores(z, pos), model.pair_scores(z, neg)])
        target = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))])
        return F.binary_cross_entropy_with_logits(out, target.to(device))

    def score(model: LinkModel, graph: Tensor, split: str) -> float:
        z = model.encoder(x, graph)
        return rank_metric(
            model.pair_scores(z, held[split]),
            model.pair_scores(z, held[f"{split}_neg"]),
            metric,
        )

    return Task(
        name="link prediction",
        metric=metric,
        graph=both_directions(train),
        num_nodes=n,
        forbidden=_evaluation_pairs(splits),
        build=build,
        loss=loss,
        score=score,
        clip=True,
        notes=notes,
    )


def _check(data: Any, metric: str | None, hide_targets: float) -> str:
    """The metric to use, after checking the arguments that only link prediction reads."""
    if getattr(data, "x", None) is None:
        raise ValueError("link prediction needs node features in data.x")
    metric = metric or "hits@20"
    if not (metric == "mrr" or (metric.startswith("hits@") and metric[5:].isdigit())):
        raise ValueError("link prediction: metric is 'hits@K' or 'mrr'")
    if not 0 <= hide_targets < 1:
        raise ValueError("hide_targets is the share of training links hidden each epoch, in [0, 1)")
    return metric


def _resolve_splits(
    data: Any, splits: dict[str, Tensor] | None
) -> tuple[dict[str, Tensor], list[str]]:
    """The user's splits, or the built-in one, with notes on how the graph was changed."""
    notes = []
    loops = 0
    if splits is None:
        pairs, loops = undirected_pairs(data.edge_index, data.num_nodes)
        splits = link_split(pairs, data.num_nodes)
        notes.append(
            f"built-in split: {VALID_SHARE:.0%} of links for validation and {TEST_SHARE:.0%}"
            f" for test, each ranked against {EVAL_NEGATIVES} shared random non-links."
            " Pass splits= to use the benchmark's own splits."
        )
    missing = SPLIT_KEYS - set(splits)
    if missing:
        raise ValueError(f"splits is missing {sorted(missing)}")
    loops += int((splits["train"][0] == splits["train"][1]).sum())
    return splits, notes + loop_note(loops)


def _evaluation_pairs(splits: dict[str, Tensor]) -> Tensor:
    """Every validation and test pair, links and non-links, as one [2, P] tensor."""
    # Negatives are [2, M] when shared, or [E, K, 2] with K per positive.
    negatives = [
        splits[k] if splits[k].dim() == 2 else splits[k].reshape(-1, 2).t()
        for k in ("valid_neg", "test_neg")
    ]
    return torch.cat([p.cpu() for p in (splits["valid"], splits["test"], *negatives)], dim=1)


def link_split(pairs: Tensor, num_nodes: int) -> dict[str, Tensor]:
    """A fixed random split of the edges, with shared random non-links to rank against."""
    g = torch.Generator().manual_seed(SPLIT_SEED)
    order = torch.randperm(pairs.size(1), generator=g)
    n_valid = max(1, round(VALID_SHARE * pairs.size(1)))
    n_test = max(1, round(TEST_SHARE * pairs.size(1)))
    negatives = _random_non_edges(pairs, num_nodes, 2 * EVAL_NEGATIVES, g)
    return {
        "valid": pairs[:, order[:n_valid]],
        "test": pairs[:, order[n_valid : n_valid + n_test]],
        "train": pairs[:, order[n_valid + n_test :]],
        "valid_neg": negatives[:, :EVAL_NEGATIVES],
        "test_neg": negatives[:, EVAL_NEGATIVES:],
    }


def _random_non_edges(
    pairs: Tensor, num_nodes: int, count: int, generator: torch.Generator
) -> Tensor:
    """``count`` distinct node pairs that are not edges, drawn uniformly."""
    taken = set((pairs[0] * num_nodes + pairs[1]).tolist())
    if count > num_nodes * (num_nodes - 1) // 2 - len(taken):
        raise ValueError("the graph has too few non-edges to draw evaluation negatives from")
    found: list[int] = []
    while len(found) < count:
        u, v = torch.randint(num_nodes, (2, 2 * count), generator=generator)
        lo, hi = torch.minimum(u, v), torch.maximum(u, v)
        for k in (lo * num_nodes + hi)[lo != hi].tolist():
            if k not in taken and len(found) < count:
                taken.add(k)
                found.append(k)
    keys = torch.tensor(found)
    return torch.stack([keys // num_nodes, keys % num_nodes])


def rank_metric(pos: Tensor, neg: Tensor, metric: str) -> float:
    """Hits@K or MRR of positive scores against negative scores.

    ``neg`` is a single set of scores shared by all positives, [M], or one row
    per positive, [E, K]. A negative that ties with a positive is ranked above
    it, so a model that gives every pair the same score gets no credit.
    """
    if neg.dim() == 1:
        ordered = torch.sort(neg).values
        rank = 1 + neg.numel() - torch.searchsorted(ordered, pos, right=False)
    else:
        rank = 1 + (neg >= pos.unsqueeze(1)).sum(dim=1)
    if metric == "mrr":
        return float((1.0 / rank).mean())
    return float((rank <= int(metric.removeprefix("hits@"))).float().mean())
