"""The report: scores for each arm, the contrasts between arms, and how to read them."""

from __future__ import annotations

import statistics
import textwrap
from collections.abc import Hashable
from dataclasses import dataclass, field

from .stats import Estimate, paired, t975

ARMS = ("real", "no_edges", "randomized")
LABELS = {
    "real": "real graph",
    "no_edges": "no edges",
    "randomized": "randomized",
    "no_edges_with_degree": "no edges+deg",
    "real_with_degree": "real+deg",
}
LABEL_WIDTH = max(map(len, LABELS.values()))
WIDTH = 80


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
    """Test scores by arm: ``real``, ``no_edges``, ``randomized``, and when run,
    ``no_edges_with_degree``, ``real_with_degree`` and ``real_on_randomized``."""
    metric: str = "score"
    """Name of the score, shown in the report."""
    task: str | None = None
    """``"node"`` or ``"link"``."""
    seeds: list[int] | None = None
    """The seeds, one run per arm each."""
    lrs: tuple[float, ...] | None = None
    """The learning rates tried for every run."""
    best_epoch: dict[str, list[int]] | None = None
    """By arm, the epoch in each run with the best validation score."""
    epochs_trained: dict[str, list[int]] | None = None
    """By arm, the number of epochs each run lasted."""
    chosen_lr: dict[str, list[float]] | None = None
    """By arm, the learning rate kept for each run."""
    notes: list[str] = field(default_factory=list)
    """Warnings under the report, including when runs are still improving at ``max_epochs``."""
    run_ids: tuple[Hashable, ...] = ()
    """The identifier of each run, in the same order as ``scores``."""
    intervals: bool = True
    """Whether contrasts include 95% paired t-intervals."""

    def _compare(self, a: str, b: str) -> Estimate | None:
        if {a, b} <= self.scores.keys():
            return paired(self.scores[a], self.scores[b], intervals=self.intervals)
        return None

    @property
    def gain(self) -> Estimate:
        """Real graph minus no edges, without adding degree to either arm."""
        return paired(self.scores["real"], self.scores["no_edges"], intervals=self.intervals)

    @property
    def penalty(self) -> Estimate | None:
        """No edges minus randomized graph: the cost of random neighbors."""
        return self._compare("no_edges", "randomized")

    @property
    def drop(self) -> Estimate | None:
        """Real graph minus randomized graph, both trained: gain plus penalty."""
        return self._compare("real", "randomized")

    @property
    def degree_gain(self) -> Estimate | None:
        """The improvement from adding the original degree feature to the edgeless model."""
        return self._compare("no_edges_with_degree", "no_edges")

    @property
    def degree_recovery(self) -> float | None:
        """Degree gain as a fraction of the original gain, if the latter is positive."""
        gain, degree_gain = self.gain.mean, self.degree_gain
        return degree_gain.mean / gain if degree_gain is not None and gain > 0 else None

    @property
    def edge_gain_with_degree(self) -> Estimate | None:
        """Real graph minus no edges, with the same degree features in both arms."""
        return self._compare("real_with_degree", "no_edges_with_degree")

    @property
    def test_time_drop(self) -> Estimate | None:
        """The model trained on the real graph scored on both the real and randomized graphs."""
        return self._compare("real", "real_on_randomized")

    def __str__(self) -> str:
        digits = 1 if max(abs(s) for values in self.scores.values() for s in values) > 1.5 else 3
        lines = [*self._header(), "", *self._score_table(digits), "", *self._contrasts(digits)]
        for text in self._paragraphs():
            lines += ["", textwrap.fill(text, WIDTH)]
        return "\n".join(lines)

    def _header(self) -> list[str]:
        n = len(self.scores["real"])
        unit = "seed" if self.seeds is not None else "run"
        count = f"{n} paired {unit}" + ("s" if n != 1 else "")
        lines = [", ".join(p for p in (self.task, self.metric, count) if p)]
        if self.lrs:
            lines.append(f"learning rate chosen for each run on validation from {self.lrs}")
        return lines

    def _score_table(self, digits: int) -> list[str]:
        columns = [arm for arm in LABELS if arm in self.scores]
        rows = [
            f"{'':<15}" + "".join(f"{LABELS[arm]:>14}" for arm in columns),
            f"{'score':<15}"
            + "".join(f"{statistics.fmean(self.scores[a]):>14.{digits}f}" for a in columns),
        ]
        for name, values in (
            ("best epoch", self.best_epoch),
            ("epochs trained", self.epochs_trained),
        ):
            if values:
                rows.append(
                    f"{name:<15}"
                    + "".join(f"{statistics.fmean(values[a]):>14.0f}" for a in columns)
                )
        return rows

    def _contrasts(self, digits: int) -> list[str]:
        heading = f"{'':<43}{'mean':>8}" + ("   95% t-interval" if self.intervals else "")
        contrasts = (
            ("gain", "real - no edges", self.gain),
            ("penalty", "no edges - randomized", self.penalty),
            ("drop", "real - randomized", self.drop),
            ("degree gain", "no edges+deg - no edges", self.degree_gain),
            ("gain with degree", "real+deg - no edges+deg", self.edge_gain_with_degree),
            ("test-time drop", "no retraining", self.test_time_drop),
        )
        rows = [_line(name, what, e, digits) for name, what, e in contrasts if e is not None]
        return [heading, *rows]

    def _paragraphs(self) -> list[str]:
        gain, penalty, drop = self.gain, self.penalty, self.drop
        paragraphs = []
        if penalty is not None and drop is not None and self.intervals:
            paragraphs.append("Reading: " + reading(gain, penalty, drop))
        recovery = self.degree_recovery
        if recovery is not None and (gain.low is None or gain.low > 0):
            paragraphs.append(f"The degree gain is {recovery:.0%} of the original gain.")
        if self.degree_gain is not None and self.edge_gain_with_degree is None:
            paragraphs.append(
                "Edge gain with degree was not measured. Train on real edges with the same "
                "degree feature to measure it."
            )
        return paragraphs + [f"Note: {note}" for note in self.notes]


def _line(name: str, what: str, e: Estimate, digits: int) -> str:
    line = f"{name:<18}{what:<25}{e.mean:>+8.{digits}f}"
    if e.low is not None and e.high is not None:
        line += f"   [{e.low:+.{digits}f}, {e.high:+.{digits}f}]"
    return line


def reading(gain: Estimate, penalty: Estimate, drop: Estimate) -> str:
    """One or two sentences that claim no more than the intervals show."""
    assert gain.low is not None and gain.high is not None and drop.low is not None
    if gain.low > 0:
        text = "the gain interval is above zero, so the graph helps this model."
        if penalty.mean > 0:
            text += (
                f" The gain is {100 * gain.mean / drop.mean:.0f}% of the drop,"
                " while the penalty is the rest."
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
