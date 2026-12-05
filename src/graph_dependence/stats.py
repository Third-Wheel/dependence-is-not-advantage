"""Paired differences between arms, with Student-t intervals."""

from __future__ import annotations

import math
import statistics
from typing import NamedTuple

# Two-sided 95% t quantiles for 1 to 30 degrees of freedom.
_T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


class Estimate(NamedTuple):
    """Mean of the paired differences, with optional endpoints of a 95% t-interval."""

    mean: float
    """Average of the paired differences."""
    low: float | None = None
    """The lower end of the interval, or ``None`` if there are no intervals."""
    high: float | None = None
    """The upper end of the interval, or ``None`` if there are no intervals."""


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
