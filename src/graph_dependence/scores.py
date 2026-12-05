"""Compare test scores from your own fits, matched by run ID."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping
from typing import TypeVar

from .report import Report

RunID = TypeVar("RunID", bound=Hashable)
ScoreInput = Mapping[RunID, float] | Iterable[tuple[RunID, float]]


def split_drop(
    real: ScoreInput[RunID],
    no_edges: ScoreInput[RunID],
    randomized: ScoreInput[RunID] | None = None,
    *,
    no_edges_with_degree: ScoreInput[RunID] | None = None,
    real_with_degree: ScoreInput[RunID] | None = None,
    real_on_randomized: ScoreInput[RunID] | None = None,
    metric: str = "score",
    intervals: bool = False,
) -> Report:
    """Compare fits made with your own training code, matching scores by run ID.

    Pass mappings such as ``{seed: score}`` or iterables of ``(run_id, score)``
    pairs. Use IDs such as ``(split, seed)`` when using several splits. All
    supplied arms need exactly the same IDs; row order does not matter. Use
    the same metric (higher is better) and held-out examples in each pair.

    Without ``randomized``, the report gives the gain but no drop or penalty.
    ``no_edges_with_degree`` measures the gain from adding the original degree
    feature to the edgeless model. Supply ``real_with_degree`` with that same
    feature to also measure the gain from edges when degree is held fixed.
    ``real_on_randomized`` is the real-graph model evaluated without retraining.

    By default, report means only. Set ``intervals=True`` for paired t-intervals
    when the run differences are independent, such as independent seeds on a
    fixed split. Matching IDs does not make overlapping folds independent.
    """
    if real_with_degree is not None and no_edges_with_degree is None:
        raise ValueError("real_with_degree needs no_edges_with_degree for a matched comparison")
    real_scores = _scores_by_run("real", real)
    run_ids = tuple(real_scores)
    if not run_ids:
        raise ValueError("pass at least one matched run")
    if intervals and len(run_ids) < 2:
        raise ValueError("at least two matched runs are needed for a paired interval")
    others = {
        "no_edges": no_edges,
        "randomized": randomized,
        "no_edges_with_degree": no_edges_with_degree,
        "real_with_degree": real_with_degree,
        "real_on_randomized": real_on_randomized,
    }
    scores = {"real": list(real_scores.values())}
    for arm, rows in others.items():
        if rows is not None:
            scores[arm] = _in_run_order(arm, rows, run_ids)
    return Report(scores=scores, metric=metric, run_ids=run_ids, intervals=intervals)


def _in_run_order(arm: str, rows: ScoreInput[RunID], run_ids: tuple[Hashable, ...]) -> list[float]:
    """The arm's scores in the order of ``run_ids``, which must be exactly its IDs."""
    by_run = _scores_by_run(arm, rows)
    if by_run.keys() != set(run_ids):
        missing = len(set(run_ids) - by_run.keys())
        extra = len(by_run.keys() - set(run_ids))
        raise ValueError(
            f"{arm}: expected the same run IDs as real ({missing} missing, {extra} unexpected)"
        )
    return [by_run[run_id] for run_id in run_ids]


def _scores_by_run(arm: str, rows: ScoreInput[RunID]) -> dict[Hashable, float]:
    scores: dict[Hashable, float] = {}
    for row in rows.items() if isinstance(rows, Mapping) else rows:
        run_id, score = _unpack(arm, row)
        if run_id in scores:
            raise ValueError(f"{arm}: duplicate run ID {run_id!r}")
        scores[run_id] = _finite(arm, run_id, score)
    return scores


def _unpack(arm: str, row: object) -> tuple[Hashable, object]:
    """A ``(run_id, score)`` row; strings are not rows even when they have two characters."""
    try:
        if isinstance(row, (str, bytes)):
            raise ValueError
        run_id, score = row  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError(f"{arm}: pass a mapping or (run ID, score) pairs") from None
    return run_id, score


def _finite(arm: str, run_id: Hashable, score: object) -> float:
    try:
        value = float(score)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{arm}: score for {run_id!r} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{arm}: score for {run_id!r} must be finite")
    return value
