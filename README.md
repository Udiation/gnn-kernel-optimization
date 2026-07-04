# GPU-Accelerated GNN Kernel Optimization

Find the real bottleneck in GNN training with `torch.profiler`, then fix it by restructuring the graph from **COO to CSR** for coalesced memory access.

| Step | File | What it shows |
|------|------|---------------|
| 1 | `01_profile_gcn.py` | 2-layer GCN on Cora under `torch.profiler` — scatter/gather aggregation ops dominate kernel time, not matmuls |
| 2 | `02_coo_vs_csr_benchmark.py` | The same neighbour aggregation two ways: COO `index_add_` (scatter) vs CSR sparse matmul, correctness-checked and timed with CUDA events |
| — | `optional_dgl_gcn.py` | Same GCN in DGL, whose built-in kernels already use the CSR path |

## Run it (free Colab T4)

```bash
pip install -r requirements.txt
python 01_profile_gcn.py
python 02_coo_vs_csr_benchmark.py
# optional: pip install dgl && python optional_dgl_gcn.py
```

Both scripts fall back to CPU automatically, but the memory-layout effect is most dramatic on GPU.

## The idea in plain words

A GNN layer does two things: aggregate ("each node sums its neighbours' features") and transform (a dense matmul). Profiling shows the **aggregation** is the expensive part — it's an irregular memory-access problem, not a math problem.

Aggregation over raw **COO** edge lists means writes land at random destination rows (uncoalesced, cache-hostile) and many edges update the same row simultaneously (**atomic** additions that serialize GPU threads).

Converting the graph to **CSR** — edges sorted by destination row plus a `row_ptr` array — turns the same computation into a sparse-matrix × dense-matrix product (SpMM): each output row is built from contiguous reads, one block owns one row, no atomic collisions. Same math, different memory layout, large speedup.

That's the same lesson as shared-memory tiling in my [CUDA GEMM project](../cuda-gemm-optimization): **GPU optimization is mostly about arranging memory access.**

## Results (fill in from your own T4 run)

100k nodes, 2M random edges, 64-dim features:

| Method | ms/iter | 
|--------|---------|
| COO `index_add_` (scatter) | __ |
| CSR sparse `@` (SpMM) | __ |
| **speedup** | __× |

Profiler top-3 ops by kernel time: `__`, `__`, `__` (expect scatter/index ops around ~2/3 of aggregation-path time).

Run the scripts and replace the blanks with your measured numbers before quoting them.
