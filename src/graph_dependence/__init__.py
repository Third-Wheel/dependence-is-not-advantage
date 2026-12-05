"""Measure what real neighbors add by comparing matched runs with and without edges.

``gain_penalty`` fits a PyTorch Geometric model on real, randomized and edgeless
reference graphs. ``split_drop`` compares test scores from your own fits, matched
by run ID. Both can distinguish giving degree to an edgeless model from adding
edges when both models already get degree. Use ``print(report)`` to see the arms
and the score differences.
"""

from .randomize import randomize_edges
from .report import Report
from .scores import split_drop
from .stats import Estimate
from .train import gain_penalty

__all__ = ["Estimate", "Report", "gain_penalty", "randomize_edges", "split_drop"]
__version__ = "0.3.0"
