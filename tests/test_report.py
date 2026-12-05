"""Tests for the report: intervals, the reading, and split_drop."""

from __future__ import annotations

import pytest

from graph_dependence import Estimate, split_drop
from graph_dependence.report import reading
from graph_dependence.stats import paired, t975


def test_t_quantiles():
    for df, value in {
        4: 2.776,
        9: 2.262,
        30: 2.042,
        40: 2.021,
        60: 2.000,
        120: 1.980,
    }.items():
        assert t975(df) == pytest.approx(value, abs=5e-4)


def test_paired_interval():
    e = paired([3.0, 5.0, 4.0], [1.0, 2.0, 3.0])  # differences 2, 3, 1
    assert e.mean == pytest.approx(2.0)
    assert e.high is not None
    assert e.high - e.mean == pytest.approx(4.303 * 1.0 / 3**0.5)


def test_the_reading_claims_no_more_than_the_intervals_show():
    above, below, across = (
        Estimate(5, 3, 7),
        Estimate(-5, -7, -3),
        Estimate(5, -3, 13),
    )
    assert "the graph helps this model" in reading(above, above, Estimate(10, 8, 12))
    # A positive drop beside a gain whose interval includes zero is not called "all penalty".
    text = reading(across, across, above)
    assert "do not show that the graph helps" in text and "only because" not in text
    assert "only because random edges cost it more" in reading(below, above, above)


def test_split_drop_on_your_own_scores():
    report = split_drop(
        real={1: 0.750, 2: 0.752, 3: 0.749},
        no_edges={1: 0.748, 2: 0.751, 3: 0.743},
        randomized={1: 0.735, 2: 0.741, 3: 0.732},
        real_on_randomized={1: 0.31, 2: 0.30, 3: 0.32},
        metric="AUPRC",
    )
    assert report.drop is not None and report.penalty is not None
    assert report.drop.mean == pytest.approx(report.gain.mean + report.penalty.mean)
    assert report.test_time_drop is not None and report.test_time_drop.mean > 0.4
    assert report.gain.low is None and report.gain.high is None
    text = str(report)
    assert text.startswith("AUPRC, 3 paired runs")
    assert "0.750" in text  # scores on a 0-1 scale keep three decimals
    assert "95%" not in text and "best epoch" not in text


def test_shuffling_score_rows_preserves_the_pairs():
    real = {("a", 0): 60.0, ("b", 0): 70.0, ("a", 1): 80.0}
    none = {key: value - 1 for key, value in real.items()}
    report = split_drop(real, reversed(list(none.items())), intervals=True)
    assert report.run_ids == tuple(real)
    assert report.scores["no_edges"] == list(none.values())
    assert report.gain == Estimate(1, 1, 1)  # pairing positionally would widen this interval


def test_split_drop_refuses_scores_it_cannot_pair():
    real = {0: 1.0, 1: 2.0}
    with pytest.raises(ValueError, match="same run IDs"):
        split_drop(real, {0: 1.0, 2: 2.0})
    with pytest.raises(ValueError, match="duplicate run ID"):
        split_drop(real, [(0, 1.0), (1, 2.0), (1, 3.0)])
    with pytest.raises(ValueError, match="same run IDs"):
        split_drop(real, {0: 0.5})
    with pytest.raises(ValueError, match="at least one"):
        split_drop({}, {})
    with pytest.raises(ValueError, match="two matched runs"):
        split_drop({0: 1.0}, {0: 0.0}, intervals=True)
    with pytest.raises(ValueError, match="finite"):
        split_drop(real, {0: 0.0, 1: float("nan")})


def test_degree_recovery_is_not_the_gain_with_degree():
    report = split_drop(
        real={0: 80.0, 1: 82.0, 2: 81.0},
        no_edges={0: 60.0, 1: 61.0, 2: 59.0},
        no_edges_with_degree={0: 75.0, 1: 77.0, 2: 76.0},
        real_with_degree={0: 76.0, 1: 78.0, 2: 77.0},
    )
    assert report.degree_gain == Estimate(16)
    assert report.degree_recovery == pytest.approx(16 / 21)
    assert report.edge_gain_with_degree == Estimate(1)  # real minus no-edges+degree would be 5
    assert report.penalty is None and report.drop is None
    text = " ".join(str(report).split())
    assert "The degree gain is 76% of the original gain" in text
    assert "real+deg - no edges+deg" in text


def test_a_missing_degree_arm_does_not_yield_a_matched_gain():
    real, none, degree = {0: 80.0}, {0: 60.0}, {0: 75.0}
    report = split_drop(real, none, no_edges_with_degree=degree)
    assert report.degree_gain == Estimate(15)
    assert report.edge_gain_with_degree is None
    assert "Edge gain with degree was not measured" in str(report)
    with pytest.raises(ValueError, match="needs no_edges_with_degree"):
        split_drop(real, none, real_with_degree=real)


def test_recovery_is_undefined_without_a_positive_base_gain():
    report = split_drop({0: 50.0}, {0: 50.0}, no_edges_with_degree={0: 55.0})
    assert report.degree_gain == Estimate(5)
    assert report.degree_recovery is None
