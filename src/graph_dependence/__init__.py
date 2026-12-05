"""Measure what real neighbors add by comparing matched runs with and without edges.

``gain_penalty`` fits a PyTorch Geometric model on real, randomized and
edgeless reference graphs. ``split_drop`` compares test scores from your own
fits, matched by run ID. Each can tell the difference between giving degree to
an edgeless model and adding edges when both models start with degree.
``print(report)`` shows the arms and score differences.
"""

from .randomize import randomize_edges
from .report import Report
from .scores import split_drop
from .stats import Estimate
from .train import gain_penalty

# The API reference lists them in this order.
__all__ = ["gain_penalty", "split_drop", "randomize_edges", "Report", "Estimate"]  # noqa: RUF022
__version__ = "0.3.0"
