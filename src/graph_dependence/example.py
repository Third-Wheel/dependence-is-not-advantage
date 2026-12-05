"""Try both degree comparisons on CPU: python -m graph_dependence.example."""

import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCN
from torch_geometric.utils import to_undirected

from graph_dependence import gain_penalty


def toy_graph() -> Data:
    """Two communities whose degrees overlap but predict the label."""
    rng = torch.Generator().manual_seed(25)
    community_size = 120
    num_nodes = 2 * community_size
    nodes = torch.arange(num_nodes)
    labels = nodes // community_size
    features = torch.randn(num_nodes, 4, generator=rng)
    features[:, 0] += 0.7 * (2 * labels - 1)

    # Connect each community in a ring. Add more chords to the second ring.
    start = labels * community_size
    ring = torch.stack([nodes, start + (nodes + 1) % community_size])
    even = nodes[::2]
    chord_rate = torch.where(labels[even] == 0, 0.2, 0.9)
    extra = even[torch.rand(even.numel(), generator=rng) < chord_rate]
    chords = torch.stack([extra, start[extra] + (extra + 4) % community_size])
    edges = to_undirected(torch.cat([ring, chords], dim=1), num_nodes=num_nodes)

    masks = []
    for split in torch.randperm(num_nodes, generator=rng).chunk(3):
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        mask[split] = True
        masks.append(mask)
    train, val, test = masks
    return Data(
        x=features, y=labels, edge_index=edges, train_mask=train, val_mask=val, test_mask=test
    )


def make_model(in_channels: int, out_channels: int) -> GCN:
    return GCN(in_channels, 24, num_layers=2, out_channels=out_channels)


def main() -> None:
    torch.set_num_threads(1)
    report = gain_penalty(
        make_model,
        toy_graph(),
        "node",
        seeds=5,
        lrs=(0.01, 0.03),
        max_epochs=120,
        patience=25,
        degree_control=True,
        device="cpu",
        verbose=False,
    )
    print(report)


if __name__ == "__main__":
    main()
