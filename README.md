# graph-dependence

[![PyPI](https://img.shields.io/pypi/v/graph-dependence)](https://pypi.org/project/graph-dependence/)
[![Tests](https://github.com/Third-Wheel/dependence-is-not-advantage/actions/workflows/tests.yml/badge.svg)](https://github.com/Third-Wheel/dependence-is-not-advantage/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.83249%2Fqxmf--k129-blue)](https://doi.org/10.83249/qxmf-k129)
[![Docs](https://img.shields.io/badge/docs-API%20reference-1f4e79)](https://third-wheel.github.io/dependence-is-not-advantage/api/)

How much do the original neighbors help a graph neural network? Train the same model with real edges and no edges, then compare test scores. Training on a rewire answers a different question: how well can the model learn from different neighbors?

With all three scores, the drop under rewiring splits into two differences in the original metric's units:

```text
Real − rewired = (real − no edges) + (no edges − rewired)
     drop              gain                penalty
```

A large penalty can cause a large drop even when real edges help little. The package can do these comparisons for PyTorch Geometric models or use your own training results.

## Try it

```bash
pip install graph-dependence==0.3.0
python -m graph_dependence.example
```

The example trains a small GCN on an in-memory graph. It runs on CPU and does not download datasets. Alongside gain, penalty, and drop, the report separates two questions:

| Question                                                 | Compare                                                            |
| -------------------------------------------------------- | ------------------------------------------------------------------ |
| How much does giving degree help the edgeless model?     | No edges with degree − no edges                                    |
| How much do real edges add when degree is already known? | Real edges with degree − no edges with the **same** degree feature |

Those two differences need not add to the original gain. Giving degree can also change the real-graph score.

## Train with PyTorch Geometric

```python
from graph_dependence import gain_penalty
from torch_geometric.nn import GCN


def make_model(in_channels, out_channels):
    return GCN(in_channels, 64, num_layers=2, out_channels=out_channels)


# data is a PyG Data object with an undirected graph and train/val/test masks.
report = gain_penalty(make_model, data, "node", seeds=5, degree_control=True)
print(report)
```

The no-edge model retains the layers of the original model, including any self-loop or root-feature path. Each arm goes through the same learning-rate search and selects its best fit on validation data. The report gives paired t-intervals over training seeds on the chosen split; these intervals do not cover variation across datasets.

`degree_control=True` adds two fits per seed. Both use the standardized `log(1 + degree)` feature extracted from the original graph. For the edgeless improvement, use `report.degree_gain`, and for the comparison with degree held fixed, use `report.edge_gain_with_degree`. When the original gain is positive, `report.degree_recovery` divides the edgeless improvement by that gain.

For link prediction, use `task="link"`, and pass the benchmark's `splits` if available. In this mode both the graph and degree features use only training edges. `test_time_drop=True` also scores the real-graph fit on the rewire **without retraining**; the report lists that difference separately. See the [API reference](https://third-wheel.github.io/dependence-is-not-advantage/api/) or `help(gain_penalty)` for model and split formats.

## Compare scores from your own fits

```python
from graph_dependence import split_drop

report = split_drop(
    real={0: 0.81, 1: 0.83},
    no_edges={1: 0.61, 0: 0.60},
    no_edges_with_degree={0: 0.76, 1: 0.77},
    real_with_degree={0: 0.77, 1: 0.78},
    metric="average precision",
)
print(report)
```

Here degree improves the edgeless model by 16 points, and real edges add 1 point when both get degree. There is no penalty or drop because no fit for the rewired graph was provided. If you ran one, pass `randomized=` with its scores under the same IDs. If you omit `real_with_degree=`, the report still gives the degree gain, but not the edge gain while holding degree fixed.

Use the same held-out examples and metric in every arm. The keys determine which runs match: use a seed on a single split or use `(split, seed)` across splits. You can also supply `(run_id, score)` rows from a file; the function rejects duplicate IDs and mismatched arms rather than matching by position. By default it reports means. Pass `intervals=True` only for independent run differences, not overlapping cross-validation folds just because they have different IDs.

To generate rewires for your own trainer, `randomize_edges(edge_index, num_nodes, seed=seed)` takes an undirected PyG edge index with both directions stored. It uses edge swaps that preserve degrees. Use `forbidden=` to prevent held-out pairs from appearing in the training graph.

### Upgrading from 0.2

`gain_penalty(make_model, data, task)` works as before. `split_drop` now takes scores keyed by run ID rather than parallel lists. If the previous lists are in a confirmed common order, convert them with `list(zip(run_ids, scores, strict=True))`. Use `intervals=True` to get the old-style paired intervals where the run differences are independent.

## Paper

Prahas Duggireddy. [_Dependence Is Not Advantage: What Edge Randomization Measures in GNNs_](https://www.alphaxiv.org/abs/2608.dependence-is-not-advantage). Preprint, 2026. [doi:10.83249/qxmf-k129](https://doi.org/10.83249/qxmf-k129). If you use the package, please cite the paper and report the package version.

Apache-2.0 licensed. Written by [Prahas Duggireddy](https://orcid.org/0009-0008-6106-0759) at [Third Wheel](https://thirdwheel.ai).
