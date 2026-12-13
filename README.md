# MPI Prefix Sum & Matrix Multiplication

Parallel implementations in **C + MPI** of two classic data-parallel problems, with built-in correctness checks, an automated benchmark script, and a written performance analysis:

1. **Prefix sum (inclusive scan)** of 2048 random integers, implemented two ways:
   - **Manual**: only local loops + `MPI_Scatter` / `MPI_Gather`
   - **Library**: `MPI_Exscan` to compute per-rank offsets
2. **Matrix multiplication** `C = A × B` with row-block decomposition using `MPI_Bcast`, `MPI_Scatter`, `MPI_Gather`.

Every program verifies its own result on rank 0 against a sequential reference and prints `Test PASSED` or `Test FAILED with K errors`.

> Developed as a university parallel-computing lab (HIAST). Results come from real runs on a small 2-core laptop under WSL2, so the scaling numbers illustrate overhead and oversubscription rather than ideal speedup. See [Results](#results) and [Limitations](#limitations).

---

## Repository layout

```
.
├── prefix_sum_manual.c    # prefix sum: Scatter + local scan + Gather offsets + Scatter + Gather
├── prefix_sum_exscan.c    # prefix sum: local scan + MPI_Exscan offsets
├── matmul.c               # row-block matrix multiplication (A[i][j]=i+j, B=identity)
├── run_all.sh             # builds, tests, benchmarks (median of 3), writes results.md
├── results.md             # output of run_all.sh from my machine
└── docs/
    └── report.pdf         # full report (design, measurements, analysis)
```

## How each program works

### `prefix_sum_manual.c`
1. Rank 0 generates 2048 integers in `[0, 10]`; `MPI_Scatter` gives each rank `2048/P` elements.
2. Each rank computes a local inclusive scan and keeps its chunk total.
3. `MPI_Gather` collects the totals on rank 0, which converts them to exclusive offsets.
4. `MPI_Scatter` sends one offset to each rank; each rank adds it to its chunk.
5. `MPI_Gather` collects the final array; rank 0 verifies it.

No `MPI_Scan` / `MPI_Exscan` is used.

### `prefix_sum_exscan.c`
Same pipeline, but steps 3–4 are replaced by one call:
`MPI_Exscan(&total, &offset, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD)`.
The result of `MPI_Exscan` on rank 0 is undefined by the MPI standard, so rank 0 sets `offset = 0` explicitly.

### `matmul.c`
- `A[i][j] = i + j`, `B` = identity, so the result must satisfy `C == A`.
- Matrices are flat, row-major 1D arrays.
- `MPI_Scatter` splits `A` by rows, `MPI_Bcast` sends all of `B` to every rank, each rank computes its block of `C` (purely local triple loop), `MPI_Gather` collects `C`.
- If `N % size != 0` the program prints a divisibility error and calls `MPI_Abort`.
- `N` is a command-line argument (default `256`).

## Requirements

- A C compiler and an MPI implementation (tested with **Open MPI 4.1.6**, gcc 13.3.0, Ubuntu 24.04 on WSL2). MPICH also works.

```bash
sudo apt update
sudo apt install -y build-essential openmpi-bin libopenmpi-dev
```

## Build and run

```bash
mpicc -O2 -o prefix_sum_manual prefix_sum_manual.c
mpicc -O2 -o prefix_sum_exscan prefix_sum_exscan.c
mpicc -O2 -o matmul matmul.c

mpirun -np 4 ./prefix_sum_manual
mpirun -np 4 ./prefix_sum_exscan
mpirun -np 4 ./matmul 8           # N = 8
mpirun -np 8 ./matmul 4           # aborts: 4 is not divisible by 8
```

Add `--oversubscribe` (Open MPI) if you ask for more processes than cores. Example output:

```
Test PASSED
np=4 N=2048 TIME_SECONDS: 0.000260220
```

### Run everything (tests + benchmarks)

```bash
bash run_all.sh
```

The script compiles all programs, runs the correctness tests, benchmarks `np = 1, 2, 4, 8, 16` (median of 3 runs) and writes `results.md`. With MPICH, run `export MPIRUN_FLAGS=""` first (the default flag is Open MPI-specific).

Timing uses `MPI_Wtime()` around the parallel section only (after an `MPI_Barrier`, excluding `MPI_Init`/`MPI_Finalize`, data generation and verification). The reported time is the maximum over all ranks.

## Limitations

- Only 2 logical CPUs were available, so results for `np > 2` reflect oversubscription, not true parallel scaling. A fair scalability study needs a machine with at least 16 cores.
- Timing on WSL2 is noisy; single runs show large outliers, which is why medians of 3 are reported.
- `N` for the prefix sum is fixed at 2048 (must be divisible by the process count).

## Possible extensions

- Larger `N` and a multi-core / multi-node cluster to study real speedup.
- Compare `MPI_Scan`, `MPI_Exscan` and a hand-written log-step scan (recursive doubling) with point-to-point calls.
- Cache-blocked or transposed-`B` local multiplication to speed up the compute phase.
- Non-divisible sizes with `MPI_Scatterv` / `MPI_Gatherv`.
