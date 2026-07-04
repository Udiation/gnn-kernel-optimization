"""
OPTIONAL — same 2-layer GCN in DGL, for framework comparison.

Why it exists: DGL ships fused, CSR-backed message-passing kernels
(its g.update_all / GraphConv path), so out of the box it already applies
the COO->CSR lesson from 02_coo_vs_csr_benchmark.py.

Heavier install:  pip install dgl  (see dgl.ai for the wheel matching
your torch/CUDA version)
"""

import torch
import torch.nn.functional as F
import dgl
from dgl.data import CoraGraphDataset
from dgl.nn import GraphConv


class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.conv1 = GraphConv(in_dim, hidden)
        self.conv2 = GraphConv(hidden, n_classes)

    def forward(self, g, x):
        x = F.relu(self.conv1(g, x))
        return self.conv2(g, x)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = CoraGraphDataset()[0].to(device)
    g = dgl.add_self_loop(g)
    x, y = g.ndata["feat"], g.ndata["label"]
    train_mask, test_mask = g.ndata["train_mask"], g.ndata["test_mask"]

    model = GCN(x.shape[1], 64, 7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(100):
        model.train()
        opt.zero_grad()
        out = model(g, x)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        acc = (model(g, x).argmax(1)[test_mask] == y[test_mask]).float().mean()
    print(f"DGL GCN test accuracy on Cora: {acc.item() * 100:.1f}%")


if __name__ == "__main__":
    main()
