"""Compare scores from matched runs on different graphs."""

from __future__ import annotations

import math
import statistics
import textwrap
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple, TypeVar

ARMS = ("real", "no_edges", "randomized")
LABELS = {
    "real": "real graph",
    "no_edges": "no edges",
    "randomized": "randomized",
    "no_edges_with_degree": "no edges+deg",
    "real_with_degree": "real+deg",
}
WIDTH = 80

RunID = TypeVar("RunID", bound=Hashable)
ScoreInput = Mapping[RunID, float] | Iterable[tuple[RunID, float]]

# Two-sided 95% t quantiles for 1 to 30 degrees of freedom.
_T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


class Estimate(NamedTuple):
    """Mean of the paired differences, with optional endpoints of a 95% t-interval."""

    mean: float
    low: float | None = None
    high: float | None = None


@dataclass
class Report:
    """Scores and contrasts from ``gain_penalty`` or ``split_drop``.

    ``scores[arm][i]`` is the test score for ``run_ids[i]``. Each arm uses
    the same run order. A contrast is ``None`` if its arms were not run.
    ``print(report)`` shows the scores and which arms each contrast uses.
    The training details (``seeds``, ``best_epoch``, etc.) are only filled
    in by ``gain_penalty``.
    """

    scores: dict[str, list[float]]
    metric: str = "score"
    task: str | None = None
    seeds: list[int] | None = None
    lrs: tuple[float, ...] | None = None
    best_epoch: dict[str, list[int]] | None = None
    epochs_trained: dict[str, list[int]] | None = None
    chosen_lr: dict[str, list[float]] | None = None
    notes: list[str] = field(default_factory=list)
    run_ids: tuple[Hashable, ...] = ()
    intervals: bool = True

    def _compare(self, a: str, b: str) -> Estimate:
        return paired(self.scores[a], self.scores[b], intervals=self.intervals)

    @property
    def gain(self) -> Estimate:
        """Real graph minus no edges, without adding degree to either arm."""
        return self._compare("real", "no_edges")

    @property
    def penalty(self) -> Estimate | None:
        """No edges minus randomized graph: the cost of random neighbors."""
        if "randomized" in self.scores:
            return self._compare("no_edges", "randomized")
        return None

    @property
    def drop(self) -> Estimate | None:
        """Real graph minus randomized graph, both trained: gain plus penalty."""
        if "randomized" in self.scores:
            return self._compare("real", "randomized")
        return None

    @property
    def degree_gain(self) -> Estimate | None:
        """The improvement from giving the edgeless model the original degree feature."""
        if "no_edges_with_degree" in self.scores:
            return self._compare("no_edges_with_degree", "no_edges")
        return None

    @property
    def degree_recovery(self) -> float | None:
        """Degree gain as a fraction of the original gain, if the latter is positive."""
        gain, degree_gain = self.gain.mean, self.degree_gain
        return degree_gain.mean / gain if degree_gain is not None and gain > 0 else None

    @property
    def edge_gain_with_degree(self) -> Estimate | None:
        """Real graph minus no edges, with the same degree features in both arms."""
        if {"real_with_degree", "no_edges_with_degree"} <= self.scores.keys():
            return self._compare("real_with_degree", "no_edges_with_degree")
        return None

    @property
    def test_time_drop(self) -> Estimate | None:
        """The real-graph model scored on the real and randomized graphs."""
        if "real_on_randomized" in self.scores:
            return self._compare("real", "real_on_randomized")
        return None

    def _score_table(self, digits: int) -> list[str]:
        columns = [arm for arm in LABELS if arm in self.scores]
        rows = [
            f"{'':<15}" + "".join(f"{LABELS[arm]:>13}" for arm in columns),
            f"{'score':<15}"
            + "".join(f"{statistics.fmean(self.scores[a]):>13.{digits}f}" for a in columns),
        ]
        for name, values in (
            ("best epoch", self.best_epoch),
            ("epochs trained", self.epochs_trained),
        ):
            if values:
                rows.append(
                    f"{name:<15}"
                    + "".join(f"{statistics.fmean(values[a]):>13.0f}" for a in columns)
                )
        return rows

    def __str__(self) -> str:
        n = len(self.scores["real"])
        unit = "seed" if self.seeds is not None else "run"
        count = f"{n} paired {unit}" + ("s" if n != 1 else "")
        digits = 1 if max(abs(s) for values in self.scores.values() for s in values) > 1.5 else 3
        gain, penalty, drop = self.gain, self.penalty, self.drop
        degree_gain, matched_gain = self.degree_gain, self.edge_gain_with_degree
        test_time = self.test_time_drop

        lines = [", ".join(p for p in (self.task, self.metric, count) if p)]
        if self.lrs:
            lines.append(f"learning rate chosen for each run on validation from {self.lrs}")
        heading = f"{'':<43}{'mean':>8}" + ("   95% t-interval" if self.intervals else "")
        lines.extend(["", *self._score_table(digits), "", heading])
        contrasts = (
            ("gain", "real - no edges", gain),
            ("penalty", "no edges - randomized", penalty),
            ("drop", "real - randomized", drop),
            ("degree gain", "no edges+deg - no edges", degree_gain),
            ("gain with degree", "real+deg - no edges+deg", matched_gain),
            ("test-time drop", "no retraining", test_time),
        )
        lines.extend(_line(name, what, e, digits) for name, what, e in contrasts if e is not None)

        paragraphs = []
        if penalty is not None and drop is not None and self.intervals:
            paragraphs.append("Reading: " + reading(gain, penalty, drop))
        recovery = self.degree_recovery
        if recovery is not None and (gain.low is None or gain.low > 0):
            paragraphs.append(f"The degree gain is {recovery:.0%} of the original gain.")
        if degree_gain is not None and matched_gain is None:
            paragraphs.append(
                "Edge gain with degree was not measured. Train on real edges with the same "
                "degree feature to measure it."
            )
        paragraphs.extend(f"Note: {note}" for note in self.notes)
        for text in paragraphs:
            lines += ["", textwrap.fill(text, WIDTH)]
        return "\n".join(lines)


def _scores_by_run(arm: str, rows: ScoreInput[RunID]) -> dict[Hashable, float]:
    scores: dict[Hashable, float] = {}
    for row in rows.items() if isinstance(rows, Mapping) else rows:
        try:
            if isinstance(row, (str, bytes)):
                raise ValueError
            run_id, score = row
        except (TypeError, ValueError):
            raise ValueError(f"{arm}: pass a mapping or (run ID, score) pairs") from None
        if run_id in scores:
            raise ValueError(f"{arm}: duplicate run ID {run_id!r}")
        try:
            value = float(score)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{arm}: score for {run_id!r} must be a number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{arm}: score for {run_id!r} must be finite")
        scores[run_id] = value
    return scores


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
    scores = {"real": list(real_scores.values())}
    for arm, rows in (
        ("no_edges", no_edges),
        ("randomized", randomized),
        ("no_edges_with_degree", no_edges_with_degree),
        ("real_with_degree", real_with_degree),
        ("real_on_randomized", real_on_randomized),
    ):
        if rows is None:
            continue
        by_run = _scores_by_run(arm, rows)
        if by_run.keys() != real_scores.keys():
            missing = len(real_scores.keys() - by_run.keys())
            extra = len(by_run.keys() - real_scores.keys())
            raise ValueError(
                f"{arm}: expected the same run IDs as real ({missing} missing, {extra} unexpected)"
            )
        scores[arm] = [by_run[run_id] for run_id in run_ids]
    return Report(scores=scores, metric=metric, run_ids=run_ids, intervals=intervals)


def reading(gain: Estimate, penalty: Estimate, drop: Estimate) -> str:
    """One or two sentences that claim no more than the intervals show."""
    assert gain.low is not None and gain.high is not None and drop.low is not None
    if gain.low > 0:
        text = "the gain interval is above zero, so the graph helps this model."
        if penalty.mean > 0:
            text += (
                f" Gain is {100 * gain.mean / drop.mean:.0f}% of the drop and penalty is the rest."
            )
        return text
    if gain.high < 0:
        text = (
            "the gain interval is below zero: this model scores higher with no edges"
            " than with the real graph."
        )
        if drop.low > 0:
            text += " The drop is positive only because random edges cost it more than real ones."
        return text
    text = (
        "the gain interval includes zero, so these runs do not show that the graph"
        " helps this model."
    )
    if drop.low > 0:
        text += " A positive drop here means only that real edges beat random ones."
    return text


def seed_note(n: int) -> str:
    return (
        f"with {n} seeds a 95% interval is {t975(n - 1):.1f} standard errors either side of "
        "the mean; five or more seeds give much tighter intervals."
    )


def t975(df: int) -> float:
    """The two-sided 95% quantile of Student's t with ``df`` degrees of freedom."""
    if df <= len(_T975):
        return _T975[df - 1]
    z = 1.959964  # Cornish-Fisher expansion around the normal quantile; exact to 3 decimals here
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def paired(a: list[float], b: list[float], *, intervals: bool = True) -> Estimate:
    """Mean of the corresponding differences, optionally with a t-interval."""
    differences = [x - y for x, y in zip(a, b, strict=True)]
    mean = statistics.fmean(differences)
    if not intervals:
        return Estimate(mean)
    n = len(differences)
    half = t975(n - 1) * statistics.stdev(differences) / math.sqrt(n)
    return Estimate(mean, mean - half, mean + half)


def _line(name: str, what: str, e: Estimate, digits: int) -> str:
    line = f"{name:<18}{what:<25}{e.mean:>+8.{digits}f}"
    if e.low is not None and e.high is not None:
        line += f"   [{e.low:+.{digits}f}, {e.high:+.{digits}f}]"
    return line
