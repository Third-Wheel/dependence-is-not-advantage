from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCN

from graph_dependence import gain_penalty


def make_model(in_channels, out_channels):
    return GCN(in_channels, 64, num_layers=2, out_channels=out_channels, dropout=0.5)


data = Planetoid("data", "Cora")[0]
report = gain_penalty(make_model, data, "node", seeds=5, degree_control=True)
print(report)
