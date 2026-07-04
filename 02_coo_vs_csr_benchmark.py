"""
Step 2 — The fix: COO scatter-add vs CSR sparse matmul for aggregation.

The GNN bottleneck from step 1 is neighbour aggregation:
    for every edge (src -> dst):  out[dst] += x[src]

Two ways to compute the exact same thing:

  COO / scatter_add:  walk the raw edge list in whatever order it comes.
    Problem 1: destinations are in RANDOM order -> uncoalesced,
               cache-hostile memory writes.
    Problem 2: many edges hit the same destination row at once ->
               ATOMIC additions that serialize threads.

  CSR sparse matmul:  first sort edges by destination row (that IS the
    CSR format: row_ptr + sorted col_indices), then compute out = A @ x.
    Each output row is now produced by contiguous, coalesced reads,
    one thread block owns one row -> NO atomic collisions.

Same math, different memory layout, big speedup. This mirrors the tiling
lesson from my CUDA GEMM project: GPU performance is about arranging
memory access, not changing the math.
"""

import time
import torch

N_NODES = 100_000
N_EDGES = 2_000_000
FEAT = 64
ITERS = 20


def gpu_ms(fn, iters=ITERS, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iters


def cpu_ms(fn, iters=5, warmup=1):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1000


def main():
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    timer = gpu_ms if use_cuda else cpu_ms
    print(f"device={device}  nodes={N_NODES:,}  edges={N_EDGES:,}  "
          f"features={FEAT}\n")

    torch.manual_seed(0)
    src = torch.randint(0, N_NODES, (N_EDGES,), device=device)
    dst = torch.randint(0, N_NODES, (N_EDGES,), device=device)
    x = torch.randn(N_NODES, FEAT, device=device)

    # ---------- method 1: COO-style scatter add over the edge list ----------
    def coo_aggregate():
        out = torch.zeros(N_NODES, FEAT, device=device)
        out.index_add_(0, dst, x[src])      # out[dst] += x[src], atomics on GPU
        return out

    # ---------- method 2: CSR sparse-matrix times dense features ----------
    # Build adjacency A (N x N) with A[dst, src] = 1, stored as CSR.
    # .coalesce() sorts the indices; .to_sparse_csr() builds row_ptr.
    # This one-time restructuring is what buys the fast kernel.
    A = torch.sparse_coo_tensor(
        torch.stack([dst, src]),
        torch.ones(N_EDGES, device=device),
        (N_NODES, N_NODES),
    ).coalesce().to_sparse_csr()

    def csr_aggregate():
        return A @ x                        # cuSPARSE / MKL SpMM kernel

    # ---------- correctness: both must produce the same tensor ----------
    diff = (coo_aggregate() - csr_aggregate()).abs().max().item()
    print(f"max |COO - CSR| = {diff:.2e}  (float rounding only)\n")

    # ---------- benchmark ----------
    t_coo = timer(coo_aggregate)
    t_csr = timer(csr_aggregate)
    print(f"COO scatter_add : {t_coo:8.2f} ms")
    print(f"CSR sparse @ x  : {t_csr:8.2f} ms")
    print(f"speedup         : {t_coo / t_csr:8.2f}x")

    print("\nWhy CSR wins: edges sorted by destination row -> coalesced "
          "reads, no atomic write collisions. Same math, better memory "
          "layout.")


if __name__ == "__main__":
    main()
