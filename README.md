# graph-dependence

How much do the original neighbors help a graph neural network? Train the same model with real edges and with no edges, then compare its test scores. Training on a rewire answers a different question: how well can the model learn from different neighbors?

With all three scores, the drop under rewiring splits into two differences in the original metric's units:

```text
Real − rewired = (real − no edges) + (no edges − rewired)
     drop              gain                penalty
```

A large penalty can produce a large drop even when real edges help very little. The package runs these comparisons for PyTorch Geometric models or compares test scores from your own training code.

## Try it

```bash
pip install graph-dependence==0.3.0
python -m graph_dependence.example
```

The example trains a small GCN on a graph made in memory. It runs on CPU and needs no dataset download. Alongside gain, penalty, and drop, the report separates two questions:

| Question | Compare |
|---|---|
| How much does giving degree help the edgeless model? | No edges with degree − no edges |
| How much do real edges add when degree is already known? | Real edges with degree − no edges with the **same** degree feature |

Those two differences do not have to add to the original gain. Adding degree can change the real-graph score, too.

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

The no-edge fit keeps the model's layers, including any self-loop or root-feature path. Each arm gets the same learning-rate search and selects its fit on validation data. The report gives paired t-intervals over training seeds on the chosen split; these intervals do not cover variation across datasets.

`degree_control=True` adds two fits per seed. Both get the same standardized `log(1 + degree)` feature from the original graph. Use `report.degree_gain` for the edgeless improvement and `report.edge_gain_with_degree` for the comparison with degree held fixed. `report.degree_recovery` divides the edgeless improvement by the original gain when that gain is positive.

Use `task="link"` for link prediction and pass the benchmark's `splits` if available. In this mode the graph and degree feature come from training links only. `test_time_drop=True` also scores the real-graph fit on the rewire **without retraining**; the report lists that difference separately. See `help(gain_penalty)` for model and split formats.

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

Here degree adds 16 points to the edgeless model, and real edges add 1 point when both fits get degree. There is no penalty or drop because no rewired fit was supplied. If you ran one, pass `randomized=` with its scores under the same IDs. If you leave out `real_with_degree=`, the report still gives the degree gain but cannot give the edge gain with degree held fixed.

Use the same held-out examples and metric in every arm. The keys identify matched runs: use a seed on a single split or a `(split, seed)` tuple across splits. You can also pass `(run_id, score)` rows from a file; the function rejects duplicate IDs and mismatched arms rather than pairing by position. It reports means by default. Pass `intervals=True` only for independent run differences, not overlapping cross-validation folds just because they have different IDs.

To generate rewires for your own trainer, `randomize_edges(edge_index, num_nodes, seed=seed)` takes an undirected PyG edge index with both directions stored. It uses degree-preserving edge swaps. Use `forbidden=` to keep held-out pairs out of the training graph.

### Upgrading from 0.2

`gain_penalty(make_model, data, task)` works as before. `split_drop` now takes scores keyed by run ID rather than parallel lists. If the old lists are in a verified common order, convert each with `list(zip(run_ids, scores, strict=True))`. Use `intervals=True` to request the old paired intervals where the run differences are independent.

## Paper

Prahas Duggireddy. [*Dependence Is Not Advantage: What Edge Randomization Measures in GNNs*](https://www.alphaxiv.org/abs/2608.dependence-is-not-advantage). Preprint, 2026. If you use the package, cite the paper and report the package version.

Apache-2.0 licensed. Written by [Prahas Duggireddy](https://orcid.org/0009-0008-6106-0759) at [Third Wheel](https://thirdwheel.ai).
