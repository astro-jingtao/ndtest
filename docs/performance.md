# Performance

This document holds the measured running times, route crossovers, block-sizing behaviour and peak device memory of the Kolmogorov–Smirnov and energy tests in `ndtest`. The usage is in the [README](../README.md), [ks_usage.md](ks_usage.md) and [energy_usage.md](energy_usage.md); the statistical definitions, p-value properties and backend algorithms are in [ks_theory.md](ks_theory.md) and [energy_theory.md](energy_theory.md).

Unless stated otherwise, CPU timings are measured on an Intel Xeon Gold 6248 CPU @ 2.50GHz with gfortran 8.5.0, Python 3.9 and numpy 2.0.2 (jax 0.4.30 for the jax CPU device), and GPU timings on a Tesla V100-PCIE-32GB with CUDA 12 and jax 0.4.30. Every reported time is the minimum of several batches after warm-up; the first call in a process to `ksnd2s_jax` or `energynd2s_jax` also pays JIT compilation (about 2 s at 1,000 points per sample on the Tesla V100). Each table names its protocol: one run on the CPU, or one job of 20 logical processors of that CPU for the jax backend on both devices.

## 1. Kolmogorov–Smirnov test

### Two dimensions: Fortran kernel and worker backends

`tools/benchmark_ks.py` times one evaluation of the statistic in one direction and one call of `ksnd2s` in two dimensions with its analytic p-value (`permutations=None`) on two samples of standard normal points (the second with $y = x + \varepsilon$). The times below are the minimum of 7 batches:

| Dimensions | Points per sample | One direction | `ksnd2s` with `permutations=None` |
|---|---|---|---|
| 2 | 1,000 | 0.14 ms | 0.55 ms |
| 2 | 5,000 | 0.73 ms | 1.8 ms |
| 2 | 10,000 | 1.6 ms | 3.5 ms |
| 2 | 20,000 | 3.6 ms | 7.8 ms |
| 2 | 50,000 | 10 ms | 21 ms |
| 2 | 100,000 | 22 ms | 45 ms |

One direction sorts both samples by $x$, ranks the $y$ coordinates and runs the Fortran kernel, so its time grows as $(n_1 + n_2) \log(n_1 + n_2)$; `ksnd2s` in two dimensions evaluates both directions and averages them. By contrast, forcing the matrix-product route (`ksnd2s(..., method="matmul")`) at 10,000 points per sample takes 1.64 s for the statistic alone and 2.86 s for 100 relabellings, against 3.5 ms and 0.23 s for the kernel.

A permutation p-value sorts and ranks the pooled sample once and evaluates the statistic once per direction for every relabelling: serially, 100 relabellings take about 0.23 s at 10,000 points per sample (0.47 s for 200 relabellings) and 1.4 s at 50,000 points per sample. `n_jobs` spreads the relabellings over workers and `backend` chooses the joblib backend (threads by default). First-call times in a process with `permutations=100`:

| Dimensions | Points per sample | `n_jobs=2`, threads (default) | `n_jobs=4`, threads (default) | `n_jobs=2`, processes (`backend="loky"`) | `n_jobs=4`, processes |
|---|---|---|---|---|---|
| 2 | 10,000 | 0.12 s | 0.073 s | 0.80 s | 0.74 s |
| 2 | 50,000 | 0.67 s | 0.35 s | 1.4 s | 1.2 s |

The Fortran kernel and numpy sorting release the GIL, so threads run concurrently without spawning worker processes. Processes pay about 0.65 s of worker start-up on the first call; subsequent calls in the same process reuse the workers (0.45 s with `n_jobs=4` at 50,000 points per sample, against 0.34 s with four threads). Setting `backend=None` defers to an enclosing `joblib.parallel_backend` context.

### One dimension: the linear kernel

`ksnd2s` in one dimension takes the Fortran kernel at every size under `method="auto"`: the pooled sample is sorted once and every split is one pass over its labels in that order, so the kernel itself takes microseconds and the time of a permutation p-value is that of drawing the relabellings. `tools/benchmark_ks.py --dims 1 --method kernel matmul` times both routes on two samples of standard normal points, the second with its coordinate doubled in one dimension, and the call with the analytic p-value (`permutations=None`) (minima of 5 batches over two rounds in a 20-processor job of the Xeon Gold 6248):

| Points per sample | `ksnd2s`, statistic alone | `ksnd2s` with `permutations=None` | `ksnd2s`, 200 relabellings | `ksnd2s`, 200 relabellings, `n_jobs=4` | `ksnd2s`, matrix products, statistic alone | `ksnd2s`, matrix products, 200 relabellings |
|---|---|---|---|---|---|---|
| 1,000 | 0.18 ms | 0.62 ms | 8.5 ms | 17 ms | 4.3 ms | 28 ms |
| 2,000 | 0.33 ms | 1.1 ms | 17 ms | 23 ms | 24 ms | 65 ms |
| 10,000 | 1.8 ms | 5.5 ms | 0.11 s | 0.089 s | 0.31 s | 0.77 s |
| 30,000 | 5.9 ms | 6.0 ms | 0.37 s | 0.31 s | 2.6 s | 6.6 s |

The kernel returns the whole numbers of the matrix products and draws the same relabellings from the same `rng`, so the two routes give the same p-values; the matrix products lose at every size, and `n_jobs` gains little because the relabelling draw, which is serial, makes most of the time of the kernel route. `permutations=None` adds the evaluation of `scipy.stats.kstwo` on the host, whose cost depends on the statistic: `scipy` branches on $n_e D^2$, with $n_e$ the effective sample size — below 2.2 the exact or asymptotic CDF, from 2.2 to 370 `scipy.special.smirnov`, whose time grows linearly with $n_e$, and from 370 on the survival function is 0 and returns at once. The second sample of the table, twice as wide as the first, gives a statistic near 0.17 and takes the middle branch; two standard normal samples take the first (minima of 5 batches on the CPU above at rest, scipy 1.13.1; the same within 0.05 ms on scipy 1.10.1 and 1.18.1):

| Points per sample | $n_e D^2$, two standard normal samples | `kstwo` cost, two standard normal samples | $n_e D^2$, second sample twice as wide | `kstwo` cost, second sample twice as wide |
|---|---|---|---|---|
| 1,000 | 1.3 | 0.17 ms | 19 | 0.38 ms |
| 2,000 | 0.32 | 0.15 ms | 29 | 0.67 ms |
| 10,000 | 0.24 | 0.15 ms | 139 | 3.6 ms |
| 30,000 | 0.75 | 0.16 ms | 417 | 0.07 ms |

`ksnd2s_jax` in one dimension computes by matrix products: on the CPU device 200 relabellings take 22 ms at 1,000 points per sample, 0.30 s at 10,000 and 2.1 s at 30,000; on a Tesla V100 1.1 ms, 24 ms and 169 ms.

### Three and four dimensions: CPU and jax device

Under `method="auto"`, `ksnd2s` selects between the sub-quadratic Fortran kernels and the quadratic matrix-product route by sample size: in three dimensions the $n \log^2 n$ kernel runs from 8,192 pooled points on and at every size when `permutations=0`; in four dimensions the $n \log^3 n$ kernel runs from 8,192 pooled points on and, with `permutations=0`, from 1,024 pooled points on. One and two dimensions always take their Fortran kernels and five or more dimensions the matrix-product route. `method="kernel"` (one, two, three and four dimensions) and `method="matmul"` (any dimension) select either route explicitly.

Measured `ksnd2s` times on the CPU (minima of 3 calls up to 10,000 points per sample; minima of 5 batches in a 20-core job at 50,000 points per sample):

| Dimensions | Points per sample | `ksnd2s`, statistic alone | `ksnd2s`, 200 relabellings | `ksnd2s`, 200 relabellings, `n_jobs=4` |
|---|---|---|---|---|
| 3 | 1,000 | 5.2 ms | 0.10 s | 63 ms |
| 3 | 3,000 | 17 ms | 0.73 s | 0.41 s |
| 3 | 10,000 | 71 ms | 2.3 s | 0.74 s |
| 3 | 50,000 | 0.44 s | 14.6 s | 4.4 s |
| 4 | 1,000 | 35 ms | 0.21 s | 0.13 s |
| 4 | 3,000 | 0.11 s | 1.68 s | 0.91 s |
| 4 | 10,000 | 0.45 s | 9.6 s | 2.84 s |
| 4 | 50,000 | — | — | 20.4 s |

The statistic alone runs the kernel in every row above; with 200 relabellings, the rows at 1,000 and 3,000 points per sample lie below 8,192 pooled points and run the matrix products, the faster route there when relabellings are asked, while the rows at 10,000 and 50,000 points per sample run the kernel. When `n_jobs > 1` runs on the matrix-product route, each worker thread calls BLAS, so oversubscribing BLAS threads hurts throughput: in a 20-core job at 3,000 points per sample in three dimensions with `n_jobs=4`, `OPENBLAS_NUM_THREADS=20` takes 0.85 s (median 2.37 s), whereas `OPENBLAS_NUM_THREADS=5` takes 0.43 s and `OPENBLAS_NUM_THREADS=1` takes 0.37 s.

`ksnd2s_jax` runs the matrix-product route on a jax device, so its time grows with the square of the pooled sample size. Measured under the default `indicator_bytes=2**29` (512 MiB) and `max_block_rows=1024` (one job of 20 logical processors of the CPU, minima of 5 batches; the CPU device and a Tesla V100). On the Tesla V100 the relabellings are drawn inside the jitted kernel, so a call with relabellings is one dispatch. The draw ran as about six eager operations in the earlier measurements of this document, each a fixed host dispatch whatever the sample size (about 3.5 ms per call), then as one jitted call of its own, and runs inside the kernel now. In one job on the last two states, a call with 200 relabellings at 1,000 points per sample went from 2.4 ms to 1.8 ms in two dimensions, from 3.6 to 2.9 ms in three and from 5.5 to 4.8 ms in four; the draw alone takes 0.29 ms for 200 rows of 2,000 points and 3.5 ms for 20,000, where the eager draw took 3.6 and 6.7 ms, and the rows with the eager draw were 6.1, 7.0 and 9.6 ms. The statistic alone draws nothing and gained as well, its label being built on the host instead of by eager device operations: the rows at 1,000 points per sample went from 2.1, 2.7 and 2.8 ms to 1.2, 1.4 and 2.3 ms. The key of the relabellings is built inside the kernel from the seed, which saves the host the 0.25 to 0.30 ms that `jax.random.PRNGKey` costs there: in one job on both states, 200 relabellings at 1,000 points per sample went from 1.76 to 1.52 ms in two dimensions, from 3.04 to 2.62 ms in three and from 5.04 to 4.76 ms in four, the statistic alone, which draws no key, unchanged within 0.05 ms. From 10,000 points per sample on the kernel dominates and the rows move by less than 3%:

| Dimensions | Points per sample | `ksnd2s_jax` on the CPU device, statistic alone | `ksnd2s_jax` on the CPU device, 200 relabellings | `ksnd2s_jax` on a Tesla V100, statistic alone | `ksnd2s_jax` on a Tesla V100, 200 relabellings |
|---|---|---|---|---|---|
| 2 | 1,000 | 4.4 ms | 23 ms | 0.87 ms | 1.7 ms |
| 2 | 10,000 | 0.27 s | 0.68 s | 18 ms | 60 ms |
| 3 | 1,000 | 9.0 ms | 36 ms | 1.5 ms | 2.6 ms |
| 3 | 3,000 | 57 ms | 0.19 s | 7.0 ms | 16 ms |
| 3 | 10,000 | 0.54 s | 1.49 s | 39 ms | 0.14 s |
| 3 | 50,000 | 15.3 s | 50 s | 1.0 s | 3.21 s |
| 4 | 1,000 | 25 ms | 70 ms | 2.4 ms | 4.8 ms |
| 4 | 3,000 | 0.13 s | 0.38 s | 13 ms | 31 ms |
| 4 | 10,000 | 1.22 s | 3.63 s | 96 ms | 0.32 s |
| 4 | 50,000 | — | — | 2.5 s | 7.7 s |

At 50,000 points per sample, the Tesla V100 returns 200 relabellings faster than the CPU kernel with four jobs in both three dimensions (3.19 s against 4.4 s) and four dimensions (7.7 s against 20.4 s); for the statistic alone in three dimensions the CPU kernel is faster, 0.44 s against 1.0 s.

The numerators of the device are int32 while $n_1 n_2$ over the greatest common divisor of the two sizes stays below $2^{31}$, which holds at every size for two samples of one size; two sizes without a common factor reach the bound at 46,341 points per sample, where the numerators become int64 under jax's 64-bit mode (`JAX_ENABLE_X64=1`), and a call without the mode raises `ValueError` there. On the Tesla V100 the int64 variant takes the time of the int32 path and the same device memory: at 49,999 against 50,000 points per sample, with 200 relabellings, 1.365 s against 1.368 s in two dimensions and 3.211 s against 3.211 s in three, with a peak of 671 MiB in both, and the 64-bit mode itself costs nothing measurable (1.364 s with the mode off in two dimensions). Where the product of the sizes reaches $2^{31}$, their common factor is divided out before the products, so two samples of one size never leave int32. On the CPU device at 50,000 points per sample in three dimensions, raising the default budget from 256 MiB to 512 MiB cuts 200 relabellings from 91.0 s to 56 s and the statistic alone from 21.2 s to 15.9 s; at 3,000 points per sample the two budgets take the same time on both devices (59.7 against 58.7 ms and 216 against 213 ms on the CPU device in three dimensions, with 200 relabellings and without; 13.3 against 14.3 ms and 36.8 against 37.2 ms on the V100 in four).

### Route crossovers and why `permutations=0` favours the kernel

Three scaling effects separate the matrix-product route and the Fortran kernels as the number of splits $S = 1 + P$ grows from $S = 1$ (`permutations=0`) to $S = 201$ (`permutations=200`).

1. **Fixed $O(2^d N^2)$ indicator construction in `matmul`.** Building the $2^d - 1$ comparison and product matrices costs $O(2^d N^2)$ work once per call, independent of $S$. At $S = 1$ that single split bears 100% of the build cost, which accounts for 81% to 92% of the entire `matmul` runtime across the sizes measured below; at $S = 201$ the same build is amortized over 201 splits.
2. **Level-2 versus Level-3 BLAS throughput in `matmul`.** Multiplying each $(r, N)$ indicator matrix by the $(N, S + 1)$ label matrix streams the same $r \times N$ indicator entries from memory regardless of $S$. At $S = 1$ (`both` has 2 columns) each loaded float32 performs only 2 multiply-adds and the product is memory-bandwidth bound; at $S = 201$ (`both` has 202 columns) each loaded float32 is reused across 202 columns inside Level-3 BLAS `SGEMM`. Scaling from 1 split to 201 splits raises the multiplication time by only about $10\times$ (roughly $20\times$ higher throughput per split), and total `matmul` time by only $2.2\times$ to $2.8\times$.
3. **Linear per-split cost in the kernel.** Inside `ksnd3eval` and `ksnd4eval`, the Fenwick trees hold scalar counts for one labelling at a time, so each split re-walks the $O(N \log^{d-1} N)$ plan from scratch. Total kernel time therefore grows as $T_{\mathrm{plan}}(N) + S \cdot T_{\mathrm{eval}}(N)$: dropping from $S = 201$ to $S = 1$ cuts kernel time by $17\times$ to $31\times$ while cutting `matmul` time by less than $3\times$, widening the kernel's relative lead by an order of magnitude at `permutations=0`.

Measured single-job cost breakdown on the CPU (all times in milliseconds):

| Dimensions | Pooled points $N$ | `matmul` $P = 0$ (build / GEMM / fold = total) | `matmul` $P = 200$ (build / GEMM / fold = total) | Kernel (plan + $1\times$ eval = $P = 0$) | Kernel ($P = 200$) |
|---|---|---|---|---|---|
| 3 | 2,000 | 41.9 / 3.2 / 0.7 = 45.8 | 34.9 / 36.4 / 27.9 = 99.2 | 5.1 + 0.84 = 6.0 | 173.9 |
| 3 | 6,000 | 311 / 24.2 / 3.3 = 339 | 331 / 230 / 80.4 = 642 | 16.2 + 2.83 = 19.1 | 584 |
| 4 | 2,000 | 76.8 / 9.8 / 1.4 = 87.9 | 61.6 / 97.6 / 50.1 = 209 | 38.7 + 2.95 = 41.7 | 632 |
| 4 | 6,000 | 582 / 73.6 / 6.9 = 662 | 641 / 764 / 159 = 1,564 | 119 + 10.4 = 129 | 2,206 |
| 4 | 20,000 | 6,100 / 1,337 / 54 = 7,491 | 7,453 / 12,980 / 575 = 21,008 | 409 + 44.9 = 454 | 9,427 |

Because `permutations=0` removes the $201\times$ amortization of `matmul`, the crossover drops steeply when no relabellings are requested: in three dimensions the kernel wins at every size, and in four dimensions from about 800 pooled points on (routed at 1,024 under `method="auto"`, below which the 4-D plan build outweighs the tiny matrix product). With 200 relabellings, the two routes take the same time at about 6,000 pooled points with one job and 2,000 with four in three dimensions, and at about 8,200 pooled points with one job and 4,200 with four in four dimensions (routed at 8,192 in both dimensions); four jobs favour the kernel further because its threads evaluate independent splits against a read-only plan whereas the matrix products split the origins and contend on memory bandwidth.

Direct four-dimensional comparison on the CPU (minima of two or three calls):

| Dimensions | Pooled points | Relabellings | Jobs | Matrix products | Kernel |
|---|---|---|---|---|---|
| 4 | 1,000 | 0 | 1 | 32 ms | 19 ms |
| 4 | 6,000 | 0 | 1 | 701 ms | 111 ms |
| 4 | 20,000 | 0 | 1 | 8.07 s | 0.44 s |
| 4 | 6,000 | 200 | 1 | 1.63 s | 2.22 s |
| 4 | 6,000 | 200 | 4 | 0.82 s | 0.67 s |
| 4 | 8,000 | 200 | 1 | 3.00 s | 3.06 s |
| 4 | 20,000 | 200 | 1 | 22.2 s | 9.6 s |
| 4 | 20,000 | 200 | 4 | 12.4 s | 2.84 s |
| 4 | 100,000 | 200 | 4 | — | 20.4 s |

The four-dimensional kernel plan occupies 23.7 MB at 20,000 pooled points and 140 MB at 100,000. Because the matrix products grow with the square of the pooled size from 12.4 s at 20,000 pooled points with four jobs, they would take about five minutes at 100,000 pooled points with four jobs, against 20.4 s for the kernel.

### Block sizing and peak device memory

In the matrix-product route, the pooled points are walked in origin blocks sized by three keyword-only limits: `indicator_bytes` (byte budget for the $2^d - 1$ float32 indicator matrices, $(2^d - 1) \cdot r \cdot N \cdot 4$ bytes for $r$ origin rows and $N = n_1 + n_2$ pooled points), `count_entries` (entry cap on the orthant-count tensor), and `max_block_rows` (hard upper bound on $r$). A block therefore holds few origins when the sample, the number of dimensions or the number of relabellings is large: the memory of a walk stays bounded and a walk of more blocks takes longer.

- On the CPU (`ksnd2s`), `indicator_bytes=None` keeps a standing budget of 60 MiB per job up to four jobs (capped at about 240 MiB total beyond four jobs), `count_entries=None` caps each int64 count buffer at $2^{19}$ entries (scaling proportionally when `indicator_bytes` is passed explicitly), and `max_block_rows=None` applies no row cap. Every block reuses the same C-contiguous workspace buffers to avoid per-block allocation and page-fault overhead.
- On a jax device (`ksnd2s_jax`), the defaults are `indicator_bytes=2**29` (512 MiB), `count_entries=None` (no count cap), and `max_block_rows=1024`.

On the CPU matrix-product route, the best `indicator_bytes` moves in opposite directions for a single split (`permutations=0`) and for many splits (`permutations=200`). Measured with `python tools/benchmark_ks.py --dims D --n 1000 3000 --permutations 200 --method matmul --indicator-bytes 4 8 16 32 60 128 --repeats 5` in a 20-core job on the CPU above (minima of 5 batches, 1 job; 5-D measured at `n = 1,000`):

| Dimensions | Points per sample | `indicator_bytes` | Statistic alone ($P = 0$) | 200 relabellings ($P = 200$) |
|---|---|---|---|---|
| 3 | 1,000 | 4 MiB | 28.0 ms | 180 ms |
| 3 | 1,000 | 8 MiB | 28.1 ms | 147 ms |
| 3 | 1,000 | 16 MiB | 36.4 ms | 122 ms |
| 3 | 1,000 | 32 MiB | 37.2 ms | 108 ms |
| 3 | 1,000 | 60 MiB (default) | 49.4 ms | 96.9 ms |
| 3 | 1,000 | 128 MiB | 56.3 ms | 113 ms |
| 3 | 3,000 | 4 MiB | 254 ms | 1.33 s |
| 3 | 3,000 | 8 MiB | 247 ms | 0.98 s |
| 3 | 3,000 | 16 MiB | 281 ms | 0.89 s |
| 3 | 3,000 | 32 MiB | 337 ms | 0.85 s |
| 3 | 3,000 | 60 MiB (default) | 357 ms | 0.74 s |
| 3 | 3,000 | 128 MiB | 383 ms | 0.71 s |
| 4 | 1,000 | 4 MiB | 51.5 ms | 476 ms |
| 4 | 1,000 | 8 MiB | 52.6 ms | 369 ms |
| 4 | 1,000 | 16 MiB | 59.3 ms | 294 ms |
| 4 | 1,000 | 32 MiB | 79.6 ms | 247 ms |
| 4 | 1,000 | 60 MiB (default) | 86.7 ms | 222 ms |
| 4 | 1,000 | 128 MiB | 98.3 ms | 220 ms |
| 4 | 3,000 | 4 MiB | 474 ms | 3.32 s |
| 4 | 3,000 | 8 MiB | 467 ms | 2.73 s |
| 4 | 3,000 | 16 MiB | 483 ms | 1.91 s |
| 4 | 3,000 | 32 MiB | 667 ms | 1.88 s |
| 4 | 3,000 | 60 MiB (default) | 658 ms | 1.76 s |
| 4 | 3,000 | 128 MiB | 763 ms | 1.49 s |
| 5 | 1,000 | 4 MiB | 103 ms | 1.47 s |
| 5 | 1,000 | 8 MiB | 95.1 ms | 0.94 s |
| 5 | 1,000 | 16 MiB | 98.8 ms | 0.72 s |
| 5 | 1,000 | 32 MiB | 131 ms | 0.56 s |
| 5 | 1,000 | 60 MiB (default) | 166 ms | 0.47 s |
| 5 | 1,000 | 128 MiB | 176 ms | 0.47 s |

With `permutations=0`, `both` has only two columns, so building and streaming the indicator matrices is memory-bandwidth bound: a 4 to 8 MiB budget keeps the block's indicator matrices inside the CPU L2/L3 cache (27.5 MiB shared L3 on the Xeon Gold 6248) and runs 29% to 43% faster than the standing 60 MiB default across all five settings above (including 5-D, where `method="auto"` always takes `matmul`: 95.1 ms against 166 ms). With `permutations=200`, `both` has 202 columns and Level-3 BLAS `SGEMM` needs taller blocks to amortize loading the label matrix, so shrinking `indicator_bytes` to 8 MiB slows 200 relabellings by $1.3\times$ to $2.0\times$ (and 4 MiB by $1.9\times$ to $3.1\times$). The standing default stays at 60 MiB per job to favour permutation tests (and in 2–4 dimensions `method="auto"` already routes `permutations=0` to the Fortran kernels); callers computing `ksnd2s(..., permutations=0)` in five or more dimensions or under explicit `method="matmul"` can pass `indicator_bytes=8 * 2**20` directly.

On a Tesla V100 (CUDA 12, jax 0.4.30), actual peak device memory (`device.memory_stats()["peak_bytes_in_use"]`) is governed by two regimes:

- **Block-buffer regime (`_numerators_of_labels`).** Inside each compiled call, XLA allocates the indicator matrices together with the boolean `below` tensor ($r N d$ bytes, about $11\%$ of the indicator budget in 3-D and $6.7\%$ in 4-D), the int32 `counts`/`orthant` tensors ($2^d r (S + 1) \cdot 4$ bytes, about $1\%$ at $N = 20{,}000, P = 200$ and $36\%$ at $N = 6{,}000, P = 2{,}000$), and 15–70 MiB of XLA/cuBLAS scratch. Where the budget and not the row cap sets the block, the runtime peak stays within $1.02\times$ to $1.21\times$ of a budget of 512 MiB or more and within $1.45\times$ of 256 MiB; at 64 and 128 MiB a constant of 70 to 90 MiB lies on top of the temporaries.
- **Relabelling-sort floor (`_drawn_numerators`).** The call with relabellings draws `permutations` random splits by sorting a $(P, N)$ array of 32-bit random keys on the device, inside the same jitted call that counts the orthants; the sort peaks at about 28 bytes per $(P, N)$ entry on CUDA: 535 MiB at $N = 100{,}000, P = 200$ and 393 MiB at $N = 6{,}000, P = 2{,}000$ (839 and 504 MiB with the eager draw of the earlier measurements, whose intermediates the jitted draw no longer materializes; 168 MiB at $N = 20{,}000, P = 200$, below the block there). The sort and the block buffers do not overlap: the peak is the larger of the two, as it was when the draw was a call of its own. Lowering `indicator_bytes` or `count_entries` below this floor does not reduce the call's peak device memory; it only shrinks the block height and slows the walk.

Measured with `python tools/benchmark_ks.py --jax-only --device gpu --memory --repeats 5` on a Tesla V100-PCIE-32GB (jax 0.4.30, CUDA 12), in a job of 20 logical processors of the CPU above on an idle card: every row is the minimum of 5 timed batches in a process of its own, the peak is that of the calls alone, and the XLA temporaries are those of the one compiled call that draws the relabellings and counts the orthants:

| Dimensions | Pooled points $N$ | Relabellings $P$ | `indicator_bytes` | `max_block_rows` | `count_entries` | Block rows | XLA temporaries | Peak device memory | Time |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 20,000 | 200 | 64 MiB | 1024 | — | 119 | 107 MiB | 164 MiB | 175 ms |
| 3 | 20,000 | 200 | 128 MiB | 1024 | — | 239 | 163 MiB | 163 MiB | 147 ms |
| 3 | 20,000 | 200 | 256 MiB | 1024 | — | 479 | 291 MiB | 291 MiB | 150 ms |
| 3 | 20,000 | 200 | 512 MiB | 1024 | — | 958 | 547 MiB | 547 MiB | 139 ms |
| 3 | 20,000 | 200 | 1,024 MiB | 1024 | — | 1,024 | 582 MiB | 583 MiB | 135 ms |
| 3 | 20,000 | 200 | 2,048 MiB | None | — | 3,834 | 2,085 MiB | 2,086 MiB | 143 ms |
| 3 | 100,000 | 200 | 64 MiB | 1024 | — | 23 | 534 MiB | 535 MiB | 5.25 s |
| 3 | 100,000 | 200 | 128 MiB | 1024 | — | 47 | 534 MiB | 535 MiB | 4.51 s |
| 3 | 100,000 | 200 | 256 MiB | 1024 | — | 95 | 534 MiB | 535 MiB | 3.33 s |
| 3 | 100,000 | 200 | 512 MiB | 1024 | — | 191 | 669 MiB | 670 MiB | 3.20 s |
| 3 | 100,000 | 200 | 1,024 MiB | 1024 | — | 383 | 1,181 MiB | 1,182 MiB | 3.48 s |
| 3 | 100,000 | 200 | 2,048 MiB | None | — | 766 | 2,204 MiB | 2,205 MiB | 3.20 s |
| 4 | 6,000 | 200 | 64 MiB | 1024 | — | 186 | 79 MiB | 157 MiB | 32 ms |
| 4 | 6,000 | 200 | 256 MiB | 1024 | — | 745 | 278 MiB | 362 MiB | 34 ms |
| 4 | 6,000 | 200 | 512 MiB | 1024 | — | 1,024 | 377 MiB | 464 MiB | 31 ms |
| 4 | 6,000 | 200 | 1,024 MiB | None | — | 2,982 | 1,039 MiB | 1,039 MiB | 39 ms |
| 4 | 20,000 | 200 | 64 MiB | 1024 | — | 55 | 107 MiB | 164 MiB | 343 ms |
| 4 | 20,000 | 200 | 256 MiB | 1024 | — | 223 | 303 MiB | 303 MiB | 321 ms |
| 4 | 20,000 | 200 | 512 MiB | 1024 | — | 447 | 576 MiB | 577 MiB | 319 ms |
| 4 | 20,000 | 200 | 1,024 MiB | 1024 | — | 894 | 1,122 MiB | 1,122 MiB | 303 ms |
| 4 | 20,000 | 200 | 2,048 MiB | 1024 | — | 1,024 | 1,281 MiB | 1,281 MiB | 296 ms |
| 4 | 20,000 | 200 | 2,048 MiB | None | — | 1,789 | 2,215 MiB | 2,215 MiB | 303 ms |
| 4 | 20,000 | 200 | 4,096 MiB | None | — | 3,579 | 4,400 MiB | 4,400 MiB | 301 ms |
| 4 | 20,000 | 0 | 256 MiB | 1024 | — | 223 | 281 MiB | 340 MiB | 139 ms |
| 4 | 20,000 | 0 | 512 MiB | 1024 | — | 447 | 546 MiB | 546 MiB | 95 ms |
| 4 | 100,000 | 200 | 64 MiB | 1024 | — | 11 | 534 MiB | 536 MiB | 20.5 s |
| 4 | 100,000 | 200 | 128 MiB | 1024 | — | 22 | 534 MiB | 536 MiB | 11.4 s |
| 4 | 100,000 | 200 | 256 MiB | 1024 | — | 44 | 534 MiB | 536 MiB | 9.98 s |
| 4 | 100,000 | 200 | 512 MiB | 1024 | — | 89 | 699 MiB | 700 MiB | 7.70 s |
| 4 | 100,000 | 200 | 1,024 MiB | 1024 | — | 178 | 1,241 MiB | 1,243 MiB | 7.42 s |
| 4 | 100,000 | 200 | 2,048 MiB | 1024 | — | 357 | 2,333 MiB | 2,335 MiB | 8.04 s |
| 4 | 6,000 | 2,000 | 256 MiB | 1024 | — | 745 | 393 MiB | 393 MiB | 219 ms |
| 4 | 6,000 | 2,000 | 256 MiB | 1024 | 2^21 | 65 | 320 MiB | 321 MiB | 316 ms |
| 4 | 6,000 | 2,000 | 256 MiB | 1024 | 2^19 | 16 | 320 MiB | 321 MiB | 575 ms |
| 4 | 6,000 | 2,000 | 512 MiB | 1024 | — | 1,024 | 498 MiB | 498 MiB | 194 ms |

The default `indicator_bytes=2**29` (512 MiB) with `max_block_rows=1024` is close to the fastest setting at every size measured. Against 256 MiB it cuts 4-D $N = 100{,}000, P = 200$ from 9.98 s to 7.70 s, at a peak that rises from the 536 MiB sort floor to 700 MiB, and 4-D $N = 20{,}000, P = 0$ from 139 ms to 95 ms at a peak that rises from 340 to 546 MiB; with 200 relabellings at $N \le 20{,}000$ it changes the time by a tenth at most (150 to 139 ms in 3-D at $N = 20{,}000$, 321 to 319 ms in 4-D, 34 to 31 ms in 4-D at $N = 6{,}000$) at a peak that rises from about 300 to about 550–580 MiB at $N = 20{,}000$ and from 362 to 464 MiB at $N = 6{,}000$. A budget of 1,024 MiB or more buys at most a further 3% (135 ms against 139 ms in 3-D at $N = 20{,}000$; 296 ms against 319 ms in 4-D) for up to twice the device memory, and in 3-D at $N = 100{,}000$ the capped 1,024 MiB block is slower (3.48 s against 3.20 s). Removing `max_block_rows=1024` adds device memory without speeding up the walk: at $N = 20{,}000$, 1,024 rows at 2,048 MiB take 296 ms at 1,281 MiB in 4-D against 303 ms at 2,215 MiB with the cap off, and in 3-D 3,834 rows at 2,048 MiB take 143 ms at 2,086 MiB against 135 ms for 1,024 rows at 1,024 MiB; in 4-D at $N = 6{,}000$ the capped 512 MiB block takes 31 ms and the uncapped 1,024 MiB block 39 ms. With many relabellings (4-D, $N = 6{,}000, P = 2{,}000$) the default takes 194 ms (1,024 rows, XLA temporaries 498 MiB, peak 498 MiB); at 256 MiB it takes 219 ms (745 rows, `counts` adding 91 MiB on top of the 256 MiB indicators, temporaries 393 MiB, peak 393 MiB), and setting `count_entries=2**21` or `2**19` drops block rows to 65 or 16 and slows execution to 316 ms or 575 ms while the peak stays at 321 MiB.

## 2. Energy test

### Whole-sample and chunked tests

The whole-sample energy test builds the pooled pairwise distance matrix: 8 bytes per pair with numpy (800 MB at 5,000 points per sample) and 4 bytes per pair in float32 on a jax device. The chunked test builds no pooled distance matrix.

In three dimensions on the CPU (minima of 5 calls of `tools/benchmark_energy.py`, jax 0.4.30):

| Dimensions | Points per sample | `energy_distance` | `energy_distance_jax` (CPU) | `energynd2s`, 200 relabellings | `energynd2s_jax` (CPU), 200 relabellings | `energy_null` | `energynd2s_jax` (CPU), closed-form p-value |
|---|---|---|---|---|---|---|---|
| 3 | 1,000 | 15 ms | 3.0 ms | 49 ms | 19 ms | 0.13 s | 37 ms |
| 3 | 2,000 | 82 ms | 10 ms | 0.17 s | 59 ms | 0.52 s | 0.20 s |
| 3 | 5,000 | 0.52 s | 73 ms | 0.77 s | 0.23 s | 3.6 s | 1.9 s |

`energy_distance_jax` is timed by `--jax-only --device cpu` in the same job (minima of 5 batches); on the CPU device its host check costs a few tens of microseconds next to the jitted kernel.

With `batch_size=2000` (accumulating the pooled distance matrix in row blocks instead of materializing it whole), `energynd2s_jax` on the CPU takes 19 ms, 60 ms and 0.26 s for 200 relabellings at the three sizes above, and 39 ms, 0.20 s and 1.6 s for the closed-form three-moment p-value.

On a Tesla V100 (minima of 5 batches in the 20-core job on an idle card), whole-sample `energynd2s_jax` and `energy_distance_jax` take the following; the relabellings are drawn inside the jitted kernel, one dispatch per call. With the eager draw of the earlier measurements (host dispatches of about 3.5 ms per call) the rows with 200 relabellings at 1,000, 2,000 and 5,000 points per sample took 4.5, 4.9 and 9.5 ms, with the draw as a jitted call of its own 1.3, 2.0 and 6.4 ms, and 1.2, 1.9 and 6.4 ms with the draw inside the kernel (one job on the last two states); the closed-form rows draw no relabelling and did not move. The host side of a call was then the larger part at 1,000 points: the key that `jax.random.PRNGKey` built on the host cost 0.25 to 0.30 ms (eager operations, each a dispatch) and the three scalar reads of the output one dispatch each. The key is built inside the jitted kernel from the seed and the output is read in one transfer: 0.85, 1.6 and 6.0 ms at 1,000, 2,000 and 5,000 points per sample, from 1.33, 2.00 and 6.39 ms (one job, both states). What remains on the host is the validation and conversion of the samples, 0.27 ms at 1,000 points: `energy_distance_jax`, `energynd2s_jax` and `energy_null_jax` check their samples on the host and then run one jitted call, and on device-resident samples with `skip_check=True` the call is the kernel alone. Measured in one job on an idle card: `energy_distance_jax` takes 0.060, 0.058 and 0.81 ms at 100, 1,000 and 10,000 points per sample with `skip_check=True`, within 7 microseconds of the jitted kernel alone (0.053, 0.056 and 0.81 ms), where the default call copies the samples back to the host for the check and takes 0.31, 0.31 and 1.04 ms; on host inputs the default takes 0.30, 0.32 and 1.12 ms and the check is worth 30 to 70 microseconds. `energynd2s_jax` with 200 relabellings takes 0.56 ms at 1,000 points per sample on device-resident samples with `skip_check=True`, the jitted kernel alone 0.56 ms, against 0.87 ms with the check on the same samples and 0.90 ms on host inputs; at 5,000 points per sample 5.5 ms against 5.9 ms. `ksnd2s_jax` gained the same way at 1,000 points per sample: 1.76 to 1.52 ms in two dimensions, 3.04 to 2.62 ms in three and 5.04 to 4.76 ms in four, its statistic alone (no key) unchanged within 0.05 ms. The table:

| Dimensions | Points per sample | `energy_distance_jax` (V100) | `energynd2s_jax` (V100), 200 relabellings | `energynd2s_jax` (V100), closed-form p-value |
|---|---|---|---|---|
| 3 | 1,000 | 0.43 ms | 0.85 ms | 2.5 ms |
| 3 | 2,000 | 0.44 ms | 1.6 ms | 11 ms |
| 3 | 5,000 | 0.56 ms | 6.0 ms | 0.16 s |

`energy_distance_jax` is timed on host inputs, as the table's other rows are.

For the chunked test with `chunk_size=500` and `chunk_iter=10` (the CPU columns as above; the V100 column from one job of 20 cores of that CPU, minima of 5 batches):

| Dimensions | Points per sample | `energynd2s`, chunked, 200 relabellings | `energynd2s_jax` (CPU), chunked, 200 relabellings | `energynd2s_jax` (V100), chunked, 200 relabellings |
|---|---|---|---|---|
| 3 | 20,000 | 7.8 s | 1.6 s | 18 ms |
| 3 | 100,000 | 9.7 s | 2.5 s | 68 ms |

On the Tesla V100 each block of relabelling orders, and the order of the observed split, is drawn inside its jitted call: the chunked call went from 18.4 to 17.5 ms at 20,000 points per sample and from 67.7 to 67.0 ms at 100,000 when the draw moved inside (one job on both states), and 18.2 and 68 ms since the whole-sample output is read in one transfer; the sub-sample distances dominate at both sizes.

The relabellings of the CPU chunked test run in `chunk_n_jobs` joblib jobs of `chunk_backend` without changing the result: every statistic draws its random numbers from a generator that `rng` spawns for it. Measured with `python tools/benchmark_energy.py --n 20000 100000 --chunk 500 --chunk-iter 10 --permutations 200 --chunk-n-jobs 1 4 20 --repeats 3` in a 20-core job on the CPU above (minima of 3 batches; the default `chunk_backend="threading"`, and `loky` in brackets):

| Dimensions | Points per sample | 1 job | 4 jobs | 20 jobs |
|---|---|---|---|---|
| 3 | 20,000 | 8.18 s (7.93 s) | 2.37 s (2.30 s) | 0.98 s (0.79 s) |
| 3 | 100,000 | 11.5 s (9.66 s) | 2.77 s (2.85 s) | 0.91 s (0.97 s) |

Threads scale like processes, because `cdist` and the draws release the GIL, so the default backend is `"threading"`. With 20 jobs the CPU test takes less time than the jax backend on the CPU device at 20,000 points per sample (0.98 s against 1.6 s) and at 100,000 (0.91 s against 2.5 s).

### The cost of the three laws

Measured CPU times of `energy_null` on two samples of standard normal points in three dimensions, the second shifted by 0.1 in every coordinate (minima of 3 calls):

| Dimensions | Points per sample | Rank-one law | Three-moment law | Quadratic law |
|---|---|---|---|---|
| 3 | 1,000 | 65 ms | 0.15 s | 0.60 s |
| 3 | 2,000 | 0.29 s | 0.52 s | 2.2 s |
| 3 | 5,000 | 1.8 s | 3.4 s | 23 s |

The rank-one law needs the pooled distance matrix and three sums of it. The three-moment law adds one matrix product (80 ms, 0.23 s and 1.6 s at the three sizes). The quadratic law adds the eigendecomposition (0.35 s, 1.4 s and 20 s) and Imhof's inversion (0.12 s, 0.25 s and 0.81 s).

### The quadratic law on a spectrum of few terms

Imhof's inversion integrates the characteristic function period by period, and the period shortens as the statistic moves away from its mean. On a form with one coefficient one p-value takes 2.1 s at $z = 0.5$, 6.3 s at $z = 3$ and 18 s at $z = 9$, and with two coefficients 0.76 s at $z = 1$ and 2.2 s at $z = 4.5$. Real samples give spectra of thousands of terms, whose inversion takes less than a second; their time lies in the eigendecomposition.

### Resource budgets

Four keyword-only resource budgets govern memory and integration work in the energy tests:

- **`block_bytes` on `energynd2s` (default `2**28`, 256 MiB).** Bounds the three `(block, N)` 8-byte arrays (permutation indices, membership masks and `masks @ d`) materialized per relabelling block in the whole-sample permutation test. Once `block_bytes` holds all `permutations` (48 MiB at $N = 10{,}000, P = 200$), every relabelling finishes in one `DGEMM` pass over the pooled distance matrix; budgets far below that re-stream the $O(N^2)$ distance matrix on every block.
- **`chunk_block_bytes` on `energynd2s_jax` (default `2**26`, 64 MiB).** Bounds the `(block, N)` int32 relabelling-order array drawn per block in chunked mode (holding $2^{24}$ order entries by default). Whole-sample `energynd2s_jax` uses `batch_size` instead to walk the pooled distance matrix in row slabs.
- **`batch_size` (default `None`) on both backends.** With `None` the pooled distance matrix is held whole: 8 bytes per pair with numpy (800 MB at 5,000 points per sample, 12.8 GB at 20,000), 4 in float32 on a jax device. With `batch_size` the matrix is walked in row slabs of that many pooled points, one slab alive at a time, in `energynd2s`, `energy_null`, `energynd2s_jax` and `energy_null_jax`; the chunked mode builds no pooled matrix and the quadratic law needs all of it, so both refuse it.
- **`work_cap` (default `20_000_000`; `None` removes the cap) and `inversion_bytes` (default `2**24`, 16 MiB).** Control Imhof's inversion under `law="quadratic"` in `energy_null`, `energynd2s`, `energynd2s_jax` and `energy_null_jax`: `work_cap` caps `n_panels * len(mu)` before falling back to the three-moment law, and `inversion_bytes` bounds one chunk's `(panels, 16, len(mu))` float64 tensor.

Measured with `tools/benchmark_energy.py` in a 20-core job on the CPU above (minima of 5 batches for whole-sample `energynd2s`, minima of 3 batches for jax CPU chunked mode and `energy_null(..., law="quadratic")`):

| Dimensions | Points per sample | Mode | Budget | Time |
|---|---|---|---|---|
| 3 | 2,000 | `energynd2s`, 200 relabellings | `block_bytes=1 MiB` | 571 ms |
| 3 | 2,000 | `energynd2s`, 200 relabellings | `block_bytes=16 MiB` | 185 ms |
| 3 | 2,000 | `energynd2s`, 200 relabellings | `block_bytes=64 MiB` | 161 ms |
| 3 | 2,000 | `energynd2s`, 200 relabellings | `block_bytes=256 MiB` (default) | 162 ms |
| 3 | 5,000 | `energynd2s`, 200 relabellings | `block_bytes=1 MiB` | 7.79 s |
| 3 | 5,000 | `energynd2s`, 200 relabellings | `block_bytes=16 MiB` | 1.18 s |
| 3 | 5,000 | `energynd2s`, 200 relabellings | `block_bytes=64 MiB` | 0.89 s |
| 3 | 5,000 | `energynd2s`, 200 relabellings | `block_bytes=256 MiB` (default) | 0.75 s |
| 3 | 20,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=4 MiB` | 1.57 s |
| 3 | 20,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=16 MiB` | 1.49 s |
| 3 | 20,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=64 MiB` (default) | 1.54 s |
| 3 | 20,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=256 MiB` | 1.51 s |
| 3 | 100,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=4 MiB` | 2.55 s |
| 3 | 100,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=16 MiB` | 2.22 s |
| 3 | 100,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=64 MiB` (default) | 2.22 s |
| 3 | 100,000 | `energynd2s_jax` (CPU), chunked (`chunk_size=500`), 200 relabellings | `chunk_block_bytes=256 MiB` | 2.27 s |
| 3 | 1,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=1 MiB` | 403 ms |
| 3 | 1,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=4 MiB` | 409 ms |
| 3 | 1,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=16 MiB` (default) | 426 ms |
| 3 | 1,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=152 MiB` | 463 ms |
| 3 | 2,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=1 MiB` | 1.93 s |
| 3 | 2,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=16 MiB` (default) | 1.90 s |
| 3 | 2,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=152 MiB` | 2.05 s |
| 3 | 5,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=1 MiB` | 25.8 s |
| 3 | 5,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=4 MiB` | 25.3 s |
| 3 | 5,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=16 MiB` (default) | 24.8 s |
| 3 | 5,000 | `energy_null`, `law="quadratic"` | `inversion_bytes=64 MiB` | 23.9 s |

In whole-sample `energynd2s` at 5,000 points per sample (an 800 MB distance matrix), cutting `block_bytes` to 1 MiB forces 50 four-row passes over the distance matrix and slows 200 relabellings from 0.75 s to 7.79 s. In chunked `energynd2s_jax`, sub-sample distance evaluation dominates, so cutting `chunk_block_bytes` from 64 MiB to 16 MiB reduces relabelling-order memory by four without slowing the test (2.22 s at 100,000 points per sample), and 4 MiB adds 15%. In `energy_null(..., law="quadratic")` the eigendecomposition dominates the end-to-end time, so `inversion_bytes` moves the total by 8% to 14% at 1,000 and 2,000 points per sample; the inversion alone, timed on the same spectra with the eigendecomposition left out, takes 30% to 48% less at 16 MiB than at 160 MB and a further 10% to 20% less at 1 to 4 MiB, on every sample measured, from 500 to 5,000 points per sample in 1, 2, 3 and 10 dimensions, in the lower tail and on spectra of 1 to 20,000 terms, because the integration chunk stays inside the CPU caches.

`batch_size` trades memory for time, and the sign of the trade depends on the number of relabellings. Measured on the CPU in the same job (minima of 3 batches), in three dimensions:

| Points per sample | Relabellings | `energynd2s`, whole matrix | `energynd2s`, `batch_size=1000` | `energynd2s`, `batch_size=2500` |
|---|---|---|---|---|
| 2,000 | 200 | 167 ms | 207 ms | 147 ms |
| 5,000 | 200 | 885 ms | 837 ms | 823 ms |
| 10,000 | 200 | 7.77 s | 4.17 s | 3.72 s |
| 2,000 | 20 | 133 ms | 111 ms | 134 ms |
| 5,000 | 20 | 674 ms | 691 ms | 1.24 s |
| 10,000 | 20 | 2.96 s | 3.04 s | 3.98 s |

With 200 relabellings a slab is built once and multiplied with 201 mask columns. At 10,000 points per sample the walk in slabs of 2,500 rows takes the time of the whole matrix on a quiet machine (3.0 s against 3.1 s; under a load of 40, measured on 2026-12-14, the whole matrix with its 3.2 GB to stream took 7.8 s against 3.7 s) at a third of its peak resident memory (1.0 GB against 3.4 GB; 0.5 GB with slabs of 1,000 rows, `tools/benchmark_energy.py --memory`). With 20 relabellings each slab serves 21 columns only, the rebuild of the distances is no longer amortized, and the walk takes as long (2.6 s against 2.5 s). Under the closed-form null the blocked walk is slower at every size: `rank_one` needs only sums of the distances, so the slab walk repeats the distance computation for no gain (411 ms whole against 325 to 358 ms blocked at 2,000 points per sample, 1.79 s against 2.13 s at 5,000), and `three_moment` rebuilds every slab once more per slab for the products of two slabs that the trace of its cube needs, 0.65 s whole against 0.78 to 0.79 s blocked at 2,000 points per sample, 4.13 s against 9.27 to 12.8 s at 5,000 and 20.6 s against 34.3 to 72.5 s at 10,000. `batch_size` is for a sample whose distance matrix does not fit in memory: the permutation test with many relabellings then loses nothing, the closed-form null pays for it. On the jax CPU device the same holds, `energy_null_jax` taking the time of the closed-form p-value of `energynd2s_jax` it shares its kernel with: at 5,000 points per sample 2.45 s whole against 2.37 to 2.72 s blocked under `three_moment`, 536 ms against 571 to 633 ms under `rank_one`, and the permutation test 180 ms whole against 165 to 187 ms blocked.

## 3. Reproducing the measurements

Install the package (with `pip install ".[jax]"` for the jax rows) and run the scripts under `tools/`:

- **Kolmogorov–Smirnov, two dimensions:** `python tools/benchmark_ks.py --n 1000 5000 10000 20000 50000 100000` (add `--generic` to compare against matrix products).
- **Kolmogorov–Smirnov, one dimension:** `python tools/benchmark_ks.py --dims 1 --n 1000 2000 10000 30000 --method kernel matmul --permutations 200 --n-jobs 4 --repeats 5` (add `--jax --device cpu` or `--jax-only --device gpu` for the jax backend).
- **Kolmogorov–Smirnov, workers:** `python tools/benchmark_ks.py --n 10000 50000 --permutations 100 --n-jobs 2 4` (add `--backend loky` for processes).
- **Kolmogorov–Smirnov, three and four dimensions:** `python tools/benchmark_ks.py --dims 3 --n 1000 3000 10000 50000 --permutations 200 --n-jobs 4 --jax --repeats 5` (replace `--dims 3` with `--dims 4`; add `--device cpu` or `--device gpu`, `--jax-only`, or `--method kernel matmul` to compare the Fortran kernel against matrix products side by side).
- **Kolmogorov–Smirnov, the int64 numerators of the device:** `JAX_ENABLE_X64=1 python tools/benchmark_ks.py --dims 2 --n 49999 --n2 50000 --permutations 200 --jax-only --device gpu --memory --repeats 5` (replace `--dims 2` by `--dims 3`; `--n 50000` without `--n2` is the int32 path of the same size, in and out of the mode).
- **Kolmogorov–Smirnov, block budgets and peak device memory:** `python tools/benchmark_ks.py --dims 4 --n 10000 50000 --permutations 200 --jax-only --device gpu --indicator-bytes 256 512 1024 --memory --repeats 5` (add `--max-block-rows none` or `--count-entries N`; omit `--jax-only` and pass `--method matmul` to sweep CPU block budgets).
- **Energy test, whole samples:** `python tools/benchmark_energy.py --n 1000 2000 5000 --permutations 200 --jax --repeats 5` (add `--device cpu` or `--device gpu`, `--jax-only`, `--law rank_one` / `three_moment` / `quadratic`, `--batch-size 1000 2500` for the row-block walk of the distance matrix on the CPU and on the device, `--memory` for the peak resident memory of every CPU row, `--block-bytes 1 16 64 256` on CPU, or `--work-cap N|none` / `--inversion-bytes 1 4 16 152` under `--law quadratic`).
- **Energy test, chunked mode:** `python tools/benchmark_energy.py --n 20000 100000 --chunk 500 --permutations 200 --jax --repeats 5` (add `--block-bytes 4 16 64 256` with `--jax` or `--jax-only`).
