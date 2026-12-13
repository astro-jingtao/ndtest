# ndtest

ndtest holds two tests of whether two samples of points come from one distribution, in any number of dimensions: the Kolmogorov–Smirnov test, which compares the fractions of the two samples in the regions that a data point cuts out, and the energy test, which compares the samples through their mean pairwise distances. Both run with numpy on the CPU and on a jax device:

| Test | CPU | jax device |
|---|---|---|
| Kolmogorov–Smirnov | `ks2d2s` in two dimensions, `ksnd2s` in any number | `ksnd2s_jax` |
| Energy | `energynd2s` | `energynd2s_jax` |

Each test function returns the statistic and a p-value; a small p-value means that the two samples are significantly different. The p-value is a permutation p-value: `N` random relabellings of the pooled sample give `(1 + number of relabellings whose statistic is at least the observed one) / (1 + N)`. Under the null hypothesis the two samples come from one distribution and the pooled sample is exchangeable, so the test is exact at every sample size, the p-value is a multiple of `1 / (N + 1)` and it is never 0. Two modes give another p-value: `ks2d2s` without `permutations` uses an analytic approximation, and the energy tests without `permutations` the closed-form approximation of the null that their section describes. On the CPU `rng` takes a seed or a `numpy.random.Generator`, as `numpy.random.default_rng` does; on a jax device `seed` takes an integer. Both make the relabellings repeatable.

## Kolmogorov–Smirnov test

`ks2d2s` is the test in two dimensions, with the Fortran kernel:

```python
import numpy as np
from ndtest.ks import ks2d2s

rng = np.random.default_rng(0)
x1, y1 = rng.normal(size=(2, 1000))
x2, y2 = rng.normal(size=(2, 1000))
D, p = ks2d2s(x1, y1, x2, y2)
```

It takes the coordinates of the two samples and returns the statistic `D`, computed in double precision, and the two-tailed p-value `p`. The coordinates are one-dimensional array-likes of equal length within each sample, and the two samples may have different sizes. `permutations=N` selects the permutation p-value with `N` relabellings. `n_jobs` sets the number of parallel jobs (`-1` uses all CPUs) and `backend` the joblib backend that runs them, threads by default (see Performance). All four are keyword arguments.

`ksnd2s` runs the test in any number of dimensions:

```python
import numpy as np
from ndtest.ks import ksnd2s

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(1000, 3)) + 0.1
D, p = ksnd2s(x1, x2, permutations=200, rng=0)
```

Each sample is an array of shape (n, d), one row per point. At every point of each sample the space is cut into the 2^d orthants and the fractions of both samples in each orthant are compared: the statistic of `ks2d2s` in d dimensions. In two dimensions `ksnd2s` calls the Fortran kernel by default and returns what `ks2d2s` returns. `permutations=None` is the analytic approximation, which exists for two dimensions only, and `permutations=0` returns the statistic with a p-value of 1. `n_jobs`, `rng` and `backend` are those of `ks2d2s`: with the kernels of three and four dimensions the jobs share the ranked plan and take the relabellings, and where the matrix products compute the statistic `n_jobs` splits the points into contiguous ranges over the jobs. In three dimensions a pooled sample of 8,192 points or more, and any call with `permutations=0`, takes a kernel as well; in four dimensions a pooled sample of 8,192 points or more, and with `permutations=0` one of 1,024 points or more, takes a kernel; `method` (`"auto"`, `"kernel"` or `"matmul"`) lets a caller choose the route explicitly (`"kernel"` is available in two, three and four dimensions). For the matrix-product route, `block_bytes`, `count_entries` and `max_block_rows` adjust the memory and row limits of each origin block without changing the defaults. In five or more dimensions the time grows with the square of the size of the pooled sample (see Performance), and `ksnd2s_jax` is the faster choice for large samples there.

`ksnd2s_jax` computes the test of `ksnd2s` on a jax device:

```python
import numpy as np
from ndtest.ks_jax import ksnd2s_jax

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(1000, 3)) + 0.1
D, p = ksnd2s_jax(x1, x2, permutations=200, seed=0)
```

`permutations` is the one of `ksnd2s`. `seed` is an integer: the relabellings are those of `jax.random`, so they are not those of the CPU tests, whose `rng` is a seed or a generator of numpy. `block_bytes` (default `256 MiB`), `count_entries` and `max_block_rows` (default `1024`) adjust the device block limits. The statistic is the same. The counts are exact while `n1 * n2` stays below `2^31`. In two dimensions, 200 relabellings take about 5 ms with 1,000 points per sample and about 63 ms with 10,000 on a Tesla V100, and about 23 ms and 0.65 s on a CPU, against 0.55 ms and 3.5 ms for `ks2d2s` with its analytic p-value and 47 ms and 0.45 s with the same relabellings on that CPU (see Performance).

jax is an optional dependency: `pip install ".[jax]"` installs it with the package.

## Energy test

`energynd2s` compares two samples of any number of dimensions through the energy distance, the difference `2 E|x - y| - E|x - x'| - E|y - y'|` between the mean distance from a point of one sample to the points of the other and the mean distances within each sample:

```python
import numpy as np
from ndtest.energy import energy_null, energynd2s

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(800, 3)) + 0.1
statistic, p = energynd2s(x1, x2, permutations=200, rng=0)
null = energy_null(x1, x2)
```

Each sample is an array of shape (n, d), one row per point, and `permutations` is the number of relabellings. The pooled distance matrix is computed once, and every relabelling costs one matrix product with its membership mask. `energy_distance` returns the statistic alone.

With `permutations=None` no relabelling is drawn: the p-value comes from the closed-form null of the statistic, the one `energy_null` returns. Its mean and standard deviation are exact over every split of the pooled sample, and its shape is a law read from the spectrum of the centred distance matrix, selected by `law`: `"three_moment"` by default, `"rank_one"` or `"quadratic"`. That p-value has no floor and is exact at no level; with `two_tailed=True` only `law="quadratic"` is accepted because the other two laws put zero mass in the deep lower tail. The theory document measures how far each law is from the null in both tails.

With `two_tailed=True` the p-value doubles the smaller of the two tails, and a third value `overfit` says whether the observed statistic lies in the lower tail at level `alpha`: the two samples are closer together than random splits of the pooled sample are, which is what a fit evaluated on the samples it was fitted to produces. `scale` weighs the features before the distances: a vector of positive multipliers, or `"unit_variance"` for the inverse standard deviation of the pooled sample. With `chunk_size` and `chunk_iter` every statistic is a Monte Carlo estimate: the average of `chunk_iter` energy distances, each between random sub-samples of `chunk_size` points of the two samples; the time stays within reach for large samples and the test stays exact, while the default estimate keeps a bias of order `1 / chunk_size` that `chunk_unbiased=True` removes by scaling the sub-sample within-sample means back to the whole samples' self-pair share ([the theory document](docs/energy_theory.md#2-the-permutation-test)). `permutation_resolution`, in `ndtest.permutation`, gives the smallest p-value a count can return (`permutations=N`) and the smallest count that can reject at a level (`alpha=a`).

`energy_null(x1, x2)` is the closed-form null of the energy distance over the relabellings of the pooled sample: its exact mean and standard deviation over every split, and a p-value that has no floor, read from the spectrum of the centred distance matrix. `law` selects the law that gives the p-value: `"three_moment"` (the default), `"rank_one"` or `"quadratic"`.

`energynd2s_jax` runs the same test on a jax device, in float32 unless jax's 64-bit mode is on:

```python
import numpy as np
from ndtest.energy_jax import energynd2s_jax

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(800, 3)) + 0.1
statistic, p = energynd2s_jax(x1, x2, permutations=200, seed=0)
```

It takes the options of `energynd2s` but `rng`, which `seed` replaces: the relabellings are those of `jax.random`. `batch_size` makes it accumulate the pooled distance matrix in row blocks instead of holding it whole on the device; the chunked mode builds none of it, and the quadratic law needs all of it. `energy_distance_jax` is the statistic on the device.

The test on the whole samples holds the pooled distance matrix, 8 bytes per pair of points with numpy and 4 on the device: 800 MB at 5,000 points per sample. The chunked test holds none of it. In three dimensions, on the CPU described under Performance with jax 0.4.30, the minima of 5 calls of `tools/benchmark_energy.py` are, for the tests on the whole samples:

| Dimensions | Points per sample | `energy_distance` | `energynd2s`, 200 relabellings | `energynd2s_jax` on the CPU, 200 relabellings | `energy_null` | `energynd2s_jax` on the CPU, closed-form p-value |
|------------|-------------------|-------------------|--------------------------------|-----------------------------------------------|---------------|-------------------------------------------------|
| 3          | 1,000             | 15 ms             | 49 ms                          | 19 ms                                         | 0.13 s        | 37 ms                                           |
| 3          | 2,000             | 82 ms             | 0.17 s                         | 59 ms                                         | 0.52 s        | 0.20 s                                          |
| 3          | 5,000             | 0.52 s            | 0.77 s                         | 0.23 s                                        | 3.6 s         | 1.9 s                                           |

and for the chunked test with `chunk_size=500` and `chunk_iter=10`:

| Dimensions | Points per sample | `energynd2s`, chunked, 200 relabellings | `energynd2s_jax` on the CPU, chunked, 200 relabellings | `energynd2s_jax` on a Tesla V100, chunked, 200 relabellings |
|------------|-------------------|-----------------------------------------|--------------------------------------------------------|-------------------------------------------------------------|
| 3          | 20,000            | 7.8 s                                   | 1.6 s                                                  | 28 ms                                                       |
| 3          | 100,000           | 9.7 s                                   | 2.5 s                                                  | 85 ms                                                       |

On a Tesla V100, in the job of 20 cores of that CPU described under Performance, `energynd2s_jax` takes the minima of 5 batches of a run, in the chunked test in the last column above and on the whole samples here:

| Dimensions | Points per sample | 200 relabellings | Closed-form p-value |
|------------|-------------------|------------------|---------------------|
| 3          | 1,000             | 4.5 ms           | 2.5 ms              |
| 3          | 2,000             | 4.9 ms           | 11 ms               |
| 3          | 5,000             | 9.5 ms           | 0.16 s              |

With `batch_size=2000` the device on the CPU takes 19 ms, 60 ms and 0.26 s for the 200 relabellings at the three sizes of the table of the whole samples, and 39 ms, 0.20 s and 1.6 s for the closed-form p-value. To measure on your machine, install the package and run `python tools/benchmark_energy.py --n 1000 2000 5000 --permutations 200 --jax --repeats 5` for the whole-sample tables (add `--device cpu` or `--device gpu`, `--jax-only`, `--law`, or `--batch-size 2000`), and `python tools/benchmark_energy.py --n 20000 100000 --chunk 500 --permutations 200 --jax --repeats 5` for the chunked table.

## Kolmogorov–Smirnov test or energy test

The two statistics see an alternative through different quantities. The Kolmogorov–Smirnov statistic is built from the difference between two fractions of the samples, so it responds to an alternative in proportion to how far that alternative moves a distribution function. The energy distance averages the pairwise distances, so every feature weighs by its spread. The table measures both tests on two samples of 1,000 points in the plane. The first sample has x standard normal and y = x + noise with standard normal noise; the second sample changes one thing, the noise or the location of y. Each entry is the fraction of pairs of samples whose p-value from 199 relabellings is at most 0.05: 200 pairs, except 500 in the first row.

| Second sample | Kolmogorov–Smirnov test | Energy test |
|---|---|---|
| same as the first | 0.050 | 0.042 |
| noise of y given x wider by 20% | 0.170 | 0.290 |
| noise of y given x wider by 50% | 0.965 | 1.000 |
| y shifted by 0.1 | 0.265 | 0.275 |
| y shifted by 0.3 | 1.000 | 1.000 |

Both tests reject in every pair when y is shifted by 0.3 and in almost every pair when the noise is 50% wider. The energy test rejects more often, 0.290 against 0.170, when the noise is 20% wider; for a shift of 0.1 the two rates are within one standard error of each other. The spread of the features moves this balance. With the first feature a hundred times as wide as the second, on 200 pairs of samples of 400 points, a shift of 0.5 in the narrow feature is rejected by the Kolmogorov–Smirnov test in every pair and by the energy test in 0.065 of them, within two standard errors of its rate under the null (0.03); with `scale=[0.01, 1]` the energy test rejects in every pair.

The definitions of the two statistics and their p-values are in [docs/ks_theory.md](docs/ks_theory.md) and [docs/energy_theory.md](docs/energy_theory.md).

## Documentation

- [The Kolmogorov–Smirnov test in several dimensions](docs/ks_theory.md): the definition of the statistic, what it detects, its analytic and permutation p-values, and how the backends compute.
- [The energy test: theory](docs/energy_theory.md): the energy distance, the permutation test with its two-tailed mode, and the closed-form null with the measured calibration and cost of its three laws.

## Installation

The Fortran kernel is compiled when the package is installed, so a Fortran compiler must be on `PATH`. One way to provide it is `gfortran` from a system package manager (`sudo apt install gfortran` on Debian and Ubuntu, `brew install gfortran` on macOS). Everything else that the build needs, and the runtime dependencies `numpy`, `scipy` and `joblib`, are installed by pip; jax comes with the `jax` extra only.

```
pip install git+https://github.com/astro-jingtao/ndtest.git

# or use gitee mirror if the user have trouble with using github
# pip install git+https://gitee.com/the-wind-is-still-like-snow/ndtest.git
```

Python 3.9 to 3.15 are supported. If the installation stops with `ERROR: Unknown compiler(s): [['gfortran'], ['flang-new'], ...]`, no Fortran compiler was found.

### Windows

On Windows a [MinGW-w64](https://www.mingw-w64.org/) toolchain provides both the C and the Fortran compiler that the build needs, for example the `mingw` package of [Chocolatey](https://chocolatey.org/) (`choco install mingw`), whose `bin` directory the package adds to `PATH` for new shells. The toolchain is needed to install only: its runtime libraries are linked into the extension, so `ndtest` imports without the toolchain on `PATH`.

## Performance

`tools/benchmark_ks2d2s.py` times one evaluation of the statistic in one direction and one call of `ks2d2s` with its analytic p-value, in two dimensions, on two samples of standard normal points each (the second one with y = x + noise). The times below are the minimum of 7 batches of one run, measured on an Intel Xeon Gold 6248 CPU @ 2.50GHz with gfortran 8.5.0, Python 3.9 and numpy 2.0.2.

| Dimensions | Points per sample | One direction | `ks2d2s` with analytic p-value |
|------------|-------------------|---------------|-------------------------------|
| 2          | 1,000             | 0.14 ms       | 0.55 ms                       |
| 2          | 5,000             | 0.73 ms       | 1.8 ms                        |
| 2          | 10,000            | 1.6 ms        | 3.5 ms                        |
| 2          | 20,000            | 3.6 ms        | 7.8 ms                        |
| 2          | 50,000            | 10 ms         | 21 ms                         |
| 2          | 100,000           | 22 ms         | 45 ms                         |

One direction sorts both samples by x, ranks the y coordinates and runs the Fortran kernel, so its running time grows with (n1 + n2) log(n1 + n2). `ks2d2s` evaluates the statistic once per direction and averages the two.

A permutation p-value sorts and ranks the pooled sample once and evaluates the statistic once per direction for every relabelling: with `permutations=100` and 10,000 points per sample, the 200 evaluations take about 0.23 s serially, and 50,000 points per sample take 1.4 s. `n_jobs` spreads the relabellings over workers; `backend` chooses what joblib runs them in, threads by default, and the times below are those of the first call in a process with `permutations=100`, in two dimensions:

| Dimensions | Points per sample | `n_jobs=2`, threads (default) | `n_jobs=4`, threads (default) | `n_jobs=2`, processes (`backend="loky"`) | `n_jobs=4`, processes |
|------------|-------------------|-------------------------------|-------------------------------|------------------------------------------|-----------------------|
| 2          | 10,000            | 0.12 s                        | 0.073 s                       | 0.80 s                                   | 0.74 s                |
| 2          | 50,000            | 0.67 s                        | 0.35 s                        | 1.4 s                                    | 1.2 s                 |

The Fortran kernel and the numpy sorting release the GIL, so the threads run at the same time and start no worker processes. Processes pay about 0.65 s of worker start-up on the first call; a process that calls `ks2d2s` again reuses the workers, and 50,000 points then take 0.45 s with `n_jobs=4`, against 0.34 s with four threads. `backend` takes every backend joblib knows, and `None` leaves the choice to joblib, so a `joblib.parallel_backend` context of the caller applies.

Outside two dimensions, `ksnd2s` compares every pair of pooled points once and takes the counts of the observed split and of every relabelling as matrix products of the 0/1 comparison matrices with the labels; `ksnd2s_jax` does the same on the device. The time of both grows with the square of the size of the pooled sample. In three dimensions, from 8,192 pooled points on and whenever `permutations=0`, `ksnd2s` takes a kernel instead, whose time grows with n log² n: the pooled sample is ranked once, and the count of every orthant of an origin comes from three sweeps and a divide and conquer that every relabelling shares; below 8,192 pooled points the matrix products are the faster route when relabellings are asked. In three dimensions, on standard normal points, `ksnd2s` takes on the CPU above:

| Dimensions | Points per sample | `ksnd2s`, statistic alone | `ksnd2s`, 200 relabellings | `ksnd2s`, 200 relabellings, `n_jobs=4` |
|------------|-------------------|---------------------------|----------------------------|----------------------------------------|
| 3          | 1,000             | 5.2 ms                    | 0.10 s                     | 63 ms                                  |
| 3          | 3,000             | 17 ms                     | 0.73 s                     | 0.41 s                                 |
| 3          | 10,000            | 71 ms                     | 2.3 s                      | 0.74 s                                 |
| 3          | 50,000            | 0.44 s                    | 14.6 s                     | 4.4 s                                  |

The statistic alone runs the kernel at every size; with relabellings, the first two rows lie below 8,192 pooled points, where `ksnd2s` runs the matrix products, and in the last two the kernel runs. `ksnd2s_jax` takes on a jax device:

| Dimensions | Points per sample | On the CPU, statistic alone | On the CPU, 200 relabellings | On a Tesla V100, statistic alone | On a Tesla V100, 200 relabellings |
|------------|-------------------|-----------------------------|------------------------------|-----------------------------------|------------------------------------|
| 3          | 1,000             | 8.9 ms                      | 38 ms                        | 1.7 ms                            | 6.7 ms                             |
| 3          | 3,000             | 59 ms                       | 0.17 s                       | 7.5 ms                            | 19 ms                              |
| 3          | 10,000            | 0.65 s                      | 1.7 s                        | 40 ms                             | 0.15 s                             |
| 3          | 50,000            | 22 s                        | 99 s                         | 1.0 s                             | 3.3 s                              |

The rows up to 10,000 points per sample of both tables are the minima of 3 calls on the CPU above, with jax 0.4.30 on the device; the row of 50,000 points and the columns of the V100 are the minima of 5 batches of one job of 20 cores of that CPU and a Tesla V100 (jax 0.4.30 for CUDA 12). On the device the time grows with the square of the size of the pooled sample. At 50,000 points per sample, the largest size measured, the V100 returns the permutation p-value of 200 relabellings in less time than the CPU with four jobs, 3.3 s against 4.4 s, and the statistic alone in more, 1.0 s against 0.44 s. The first call in a process also compiles the kernel for the device: about 2 s more for `ksnd2s_jax` and for `energynd2s_jax` at 1,000 points per sample on the V100.

In four dimensions `ksnd2s` takes a kernel of n log³ n from 8,192 pooled points on, and with `permutations=0` from 1,024 pooled points on; below those sizes the matrix products run. On the CPU above, in four dimensions:

| Dimensions | Points per sample | `ksnd2s`, statistic alone | `ksnd2s`, 200 relabellings | `ksnd2s`, 200 relabellings, `n_jobs=4` |
|---|---|---|---|---|
| 4 | 1,000 | 35 ms | 0.21 s | 0.13 s |
| 4 | 3,000 | 0.11 s | 1.68 s | 0.91 s |
| 4 | 10,000 | 0.45 s | 9.6 s | 2.84 s |

The statistic alone runs the kernel at every one of these sizes; with relabellings, the first two rows lie below 8,192 pooled points, where `ksnd2s` runs the matrix products, and in the last row the kernel runs. The rows are the minima of 3 calls. At 50,000 points per sample the kernel returns the permutation p-value of 200 relabellings with four jobs in 20.4 s, with a plan of 140 MB. On a Tesla V100 with the default 256 MiB block budget, `ksnd2s_jax` in four dimensions takes 2.7 ms / 8.6 ms at 1,000 points per sample, 14 ms / 37 ms at 3,000, and 0.14 s / 0.32 s at 10,000 (statistic alone / 200 relabellings), and 10.0 s for 200 relabellings at 50,000 (7.7 s with `block_bytes=512 * 2**20`; see [docs/ks_theory.md](docs/ks_theory.md#gpu-block-sizing-and-peak-device-memory) for the GPU block-budget and peak VRAM measurements).

To measure on your machine, install the package and run `python tools/benchmark_ks2d2s.py --n 1000 5000 10000 20000 50000 100000` for the two-dimensional table, `python tools/benchmark_ks2d2s.py --n 10000 50000 --permutations 100 --n-jobs 2 4` for the worker table (add `--backend loky` for processes), `python tools/benchmark_ks2d2s.py --dims 3 --n 1000 3000 10000 50000 --permutations 200 --n-jobs 4 --jax --repeats 5` for the three-dimensional tables (add `--device cpu` or `--device gpu`, `--jax-only`, `--method kernel matmul` to compare the Fortran kernel against matrix products side by side, or `--generic` in two dimensions), or `python tools/benchmark_ks2d2s.py --dims 4 --n 1000 3000 10000 --permutations 200 --n-jobs 4 --repeats 3` for the four-dimensional table.

## Development

```
git clone https://github.com/astro-jingtao/ndtest.git
cd ndtest
pip install meson-python numpy ninja
pip install --no-build-isolation -e .[test]
pytest
```

An editable install keeps the build tools in the environment itself and is therefore installed without build isolation: the package rebuilds the Fortran kernel at the next import after a source changed. The build tools must be on `PATH` at that import, which an activated environment provides.

The sources are formatted and linted with ruff; `ruff format --check .` and `ruff check .` report nothing. The version of the package is declared in `meson.build`. `python -m build` creates the source distribution and the wheel from a git checkout.

## Acknowledgements

This package started from the Python code of [syrte/ndtest](https://github.com/syrte/ndtest): the two-dimensional Kolmogorov–Smirnov test with the analytic approximation of its p-value. Its energy test follows [pted](https://github.com/ConnorStoneAstro/pted): the formula of the two-tailed permutation p-value and the chunked estimation of the statistic. The copyright notices and the MIT license of the two projects are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the license of this package is in [LICENSE](LICENSE).
