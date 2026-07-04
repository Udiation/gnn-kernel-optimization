"""
Step 1 — Profile GNN training with torch.profiler: find the bottleneck.

We train a small 2-layer GCN on Cora (2,708 paper nodes, 10,556 citation
edges, task: classify each paper's topic) and let the profiler tell us
where time actually goes.

What you should see in the table: scatter/gather-style ops
(scatter_add / index_select / index_add and their backward passes)
dominating kernel time — NOT the dense matmuls. Message passing
("every node sums its neighbours' features") is the expensive part of a
GNN, and it's a MEMORY access problem, which step 2 then fixes.
"""

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, n_classes)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))   # aggregate + transform
        return self.conv2(x, edge_index)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Planetoid(root="data", name="Cora")[0].to(device)
    model = GCN(data.num_node_features, 64, 7).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    def train_step():
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

    for _ in range(5):                      # warmup outside the profiler
        train_step()

    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=True) as prof:
        for _ in range(20):
            train_step()

    sort_key = "cuda_time_total" if device == "cuda" else "cpu_time_total"
    print(prof.key_averages().table(sort_by=sort_key, row_limit=15))
    print("\nWhat to look for: scatter_add_ / index_select / index_add_ "
          "(the neighbour-aggregation ops) near the top — the GNN "
          "bottleneck is irregular memory access, not math.")


if __name__ == "__main__":
    main()
