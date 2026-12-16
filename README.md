# ndtest

ndtest holds two tests of whether two samples of points come from one distribution, in any number of dimensions: the Kolmogorov–Smirnov test, which compares the fractions of the two samples in the regions that a data point cuts out, and the energy test, which compares the samples through their mean pairwise distances. Both run with numpy on the CPU and on a jax device:

| Test | CPU | jax device |
|---|---|---|
| Kolmogorov–Smirnov | `ksnd2s` | `ksnd2s_jax` |
| Energy | `energynd2s` | `energynd2s_jax` |

Each test function returns the statistic and a p-value; a small p-value means that the two samples are significantly different. The p-value is a permutation p-value: `permutations` random relabellings of the pooled sample, 200 by default, give `(1 + number of relabellings whose statistic is at least the observed one) / (1 + permutations)`. Under the null hypothesis the two samples come from one distribution and the pooled sample is exchangeable, so the test is exact at every sample size, the p-value is a multiple of `1 / (permutations + 1)` and it is never 0. Two modes give another p-value: `ksnd2s` in two dimensions with `permutations=None` uses an analytic approximation, and the energy tests with `permutations=None` the closed-form approximation of the null that their section describes. On the CPU `rng` takes a seed or a `numpy.random.Generator`, as `numpy.random.default_rng` does; on a jax device `seed` takes an integer. Both make the relabellings repeatable.

## Kolmogorov–Smirnov test

`ksnd2s` runs the test in any number of dimensions; in two dimensions the Fortran kernel computes the statistic:

```python
import numpy as np
from ndtest.ks import ksnd2s

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 2))
x2 = rng.normal(size=(1000, 2))
D, p = ksnd2s(x1, x2)
```

Each sample is an array of shape (n, d), one row per point; in two dimensions the columns are the x and y coordinates, and the two samples may have different sizes. At every point of each sample the space is cut into the 2^d orthants and the fractions of both samples in each orthant are compared: the statistic is the largest absolute difference between the two fractions, averaged over the two samples as origins, computed in double precision. The call above returns it with the permutation p-value of 200 relabellings; `permutations=N` selects another count, `permutations=0` returns the statistic with a p-value of 1, and `permutations=None` the analytic approximation of the p-value of Press et al. (2007), which exists for two dimensions only:

```python
import numpy as np
from ndtest.ks import ksnd2s

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(1000, 3)) + 0.1
D, p = ksnd2s(x1, x2, permutations=200, rng=0)
```

Sub-quadratic Fortran kernels handle two (`n log n`), three (`n log^2 n`) and four (`n log^3 n`) dimensions; in five or more dimensions every pair of pooled points is compared once, so the time grows with the square of the size of the pooled sample, and `ksnd2s_jax` is the faster choice for large samples there. `n_jobs` sets the number of parallel jobs (`-1` uses all CPUs) and `backend` the joblib backend that runs them, threads by default: with the kernels the jobs share the ranked plan and take the relabellings, and where the matrix products compute the statistic `n_jobs` splits the points into contiguous ranges over the jobs. Under `method="auto"`, three and four dimensions switch between the sub-quadratic Fortran kernels and matrix products by sample size; `method` (`"auto"`, `"kernel"` or `"matmul"`) lets a caller choose the route explicitly (`"kernel"` is available in two, three and four dimensions), and `indicator_bytes`, `count_entries` and `max_block_rows` adjust the memory and row limits of each origin block on the matrix-product route (see [Performance](docs/performance.md)).

With `two_tailed=True` the permutation p-value doubles the smaller of the two tails of the permutation null, and a third value `overfit` reports whether the observed statistic lies in its lower tail at level `alpha` (`0.05` by default): the two samples are closer together than random relabellings of the pooled sample make them. The analytic approximation has no lower tail, so the mode needs a number of relabellings. `ksnd2s_jax` takes the same two options.

`ksnd2s_jax` computes the test on a jax device:

```python
import numpy as np
from ndtest.ks_jax import ksnd2s_jax

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(1000, 3)) + 0.1
D, p = ksnd2s_jax(x1, x2, permutations=200, seed=0)
```

`permutations` is the one of `ksnd2s`. `seed` is an integer: the relabellings are those of `jax.random`, so they are not those of the CPU tests, whose `rng` is a seed or a generator of numpy. `indicator_bytes` (default `512 MiB`), `count_entries` and `max_block_rows` (default `1024`) adjust the device block limits. The statistic is the same, and the counts are exact while `n1 * n2` stays below `2^31`. CPU and GPU timings and peak device memory are in [docs/performance.md](docs/performance.md).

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

Each sample is an array of shape (n, d), one row per point, and `permutations` is the number of relabellings. The pooled distance matrix is computed once, and every relabelling costs one matrix product with its membership mask, evaluated in relabelling blocks sized to `block_bytes` (default `256 MiB`). `batch_size` walks the matrix in row blocks of that many points, one alive at a time, instead of holding it whole: 800 MB at 5,000 points per sample and 12.8 GB at 20,000. It serves the test on the whole samples and the closed-form null under `"rank_one"` and `"three_moment"`; the chunked mode builds no pooled matrix and `"quadratic"` needs all of it, so both refuse it. `energy_distance` returns the statistic alone.

With `permutations=None` no relabelling is drawn: the p-value comes from the closed-form null of the statistic, the one `energy_null` returns. Its mean and standard deviation are exact over every split of the pooled sample, and its shape is a law read from the spectrum of the centred distance matrix, selected by `law`: `"three_moment"` by default, `"rank_one"` or `"quadratic"`. That p-value has no floor and is exact at no level; with `two_tailed=True` only `law="quadratic"` is accepted because the other two laws put zero mass in the deep lower tail. The theory document measures how far each law is from the null in both tails.

With `two_tailed=True` the p-value doubles the smaller of the two tails, and a third value `overfit` says whether the observed statistic lies in the lower tail at level `alpha`: the two samples are closer together than random splits of the pooled sample are, which is what a fit evaluated on the samples it was fitted to produces. `scale` weighs the features before the distances: a vector of positive multipliers, or `"unit_variance"` for the inverse standard deviation of the pooled sample. With `chunk_size` and `chunk_iter` every statistic is a Monte Carlo estimate: the average of `chunk_iter` energy distances, each between random sub-samples of `chunk_size` points of the two samples; the time stays within reach for large samples and the test stays exact, while the default estimate keeps a bias of order `1 / chunk_size` that `chunk_unbiased=True` removes by scaling the sub-sample within-sample means back to the whole samples' self-pair share ([the theory document](docs/energy_theory.md#2-the-permutation-test)). `chunk_n_jobs` evaluates the relabellings in joblib jobs (`chunk_backend`, threads by default) without changing the result: every statistic draws its random numbers from a generator that `rng` spawns for it. `permutation_resolution`, in `ndtest.permutation`, gives the smallest p-value a count can return (`permutations=N`) and the smallest count that can reject at a level (`alpha=a`).

`energy_null(x1, x2)` is the closed-form null of the energy distance over the relabellings of the pooled sample: its exact mean and standard deviation over every split, and a p-value that has no floor, read from the spectrum of the centred distance matrix. `law` selects the law that gives the p-value: `"three_moment"` (the default), `"rank_one"` or `"quadratic"`. Under `law="quadratic"`, `work_cap` (default `20_000_000`; `None` removes the cap) bounds the panel-and-term work of Imhof's inversion before falling back to the three-moment law, and `inversion_bytes` (default `16 MiB`) bounds the float64 tensor of each integration chunk; `energynd2s` and `energynd2s_jax` accept the same two options with `permutations=None` and `law="quadratic"`. `energy_null` takes the same `batch_size` as the test, with the same refusals.

`energynd2s_jax` runs the same test on a jax device, in float32 unless jax's 64-bit mode is on:

```python
import numpy as np
from ndtest.energy_jax import energynd2s_jax

rng = np.random.default_rng(0)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(800, 3)) + 0.1
statistic, p = energynd2s_jax(x1, x2, permutations=200, seed=0)
```

It takes the options of `energynd2s` but `rng`, which `seed` replaces: the relabellings are those of `jax.random`. `batch_size` makes it accumulate the pooled distance matrix in row blocks instead of holding it whole on the device; the chunked mode builds none of it (and sizes its relabelling-order blocks with `chunk_block_bytes`, default `64 MiB`), and the quadratic law needs all of it. `energy_distance_jax` is the statistic on the device, and `energy_null_jax(x1, x2, *, scale, law, batch_size, work_cap, inversion_bytes)` the closed-form null of `energy_null` on the device, returning the same `EnergyNull`.

The whole-sample test holds the pooled distance matrix (8 bytes per pair with numpy, 4 bytes per pair in float32 on a jax device), while the chunked test holds none of it and `batch_size` holds one row block of it at a time. CPU and GPU timings for the whole-sample, chunked, blocked (`batch_size`) and closed-form modes are in [docs/performance.md](docs/performance.md#2-energy-test).

## The options side by side

Every option has one meaning across the four test functions; a cell holds the default value, or the reason why the function takes no such option. The docstrings give the details of each option.

| Option | Meaning | `ksnd2s` | `ksnd2s_jax` | `energynd2s` | `energynd2s_jax` |
|---|---|---|---|---|---|
| `x1, x2` | the two samples, arrays of shape (n, d) | taken | taken | taken | taken |
| `permutations` | number of random relabellings behind the p-value; None draws none and takes the p-value from the analytic approximation of the null | `200` | `200` | `200` | `200` |
| `rng` | seed or generator of the relabellings, as `numpy.random.default_rng` takes one | `None` | drawn from `seed` | `None` | drawn from `seed` |
| `seed` | integer seed of the relabellings that `jax.random` draws | drawn from `rng` | `None` | drawn from `rng` | `None` |
| `n_jobs`, `backend` | joblib jobs that share the relabellings (kernels) or the origins (matrix products), and their backend | `1`, `"threading"` | one call on the device | the matrix products run in the threads of the BLAS | one call on the device |
| `method` | route of the statistic | `"auto"` | matrix products only | one route | one route |
| `indicator_bytes` | byte budget of the indicator matrices of a block of origins | `None` (60 MiB per job, 240 MiB at most) | `2**29` | no indicator matrices: one matrix product with the distance matrix | no indicator matrices |
| `count_entries` | entry cap of the count buffers of a block of origins | `None` (`2**19`, scaled with `indicator_bytes`) | `None` (no cap) | no count buffers | no count buffers |
| `max_block_rows` | row cap of a block of origins | `None` (no cap) | `1024` | no blocks of origins | no blocks of origins |
| `two_tailed`, `alpha` | two-tailed p-value, and the level of the `overfit` flag in the lower tail | `False`, `0.05` | `False`, `0.05` | `False`, `0.05` | `False`, `0.05` |
| `scale` | per-feature multipliers applied before the distances | the statistic depends on the ranks alone | the statistic depends on the ranks alone | `None` | `None` |
| `batch_size` | rows of one slab of the pooled distance matrix, held one slab at a time | no distance matrix | no distance matrix | `None` (whole matrix) | `None` (whole matrix) |
| `chunk_size`, `chunk_iter` | points of a sub-sample and draws per Monte Carlo estimate of the statistic | the statistic is exact at every size, no estimate | the statistic is exact at every size, no estimate | `None`, `None` | `None`, `None` |
| `chunk_unbiased` | drop the self-pairs of the sub-samples from the estimate | no chunked mode | no chunked mode | `False` | `False` |
| `chunk_n_jobs`, `chunk_backend` | joblib jobs that evaluate the relabellings of the chunked test, and their backend | no chunked mode | one jitted call per block of relabellings | `1`, `"threading"` | one jitted call per block of relabellings |
| `chunk_block_bytes` | byte budget of one block of relabelling orders of the chunked test | no chunked mode | no chunked mode | one relabelling drawn at a time | `2**26` |
| `block_bytes` | byte budget of one block of relabellings of the whole-sample test | relabellings not blocked: the labels of all of them at once, 8 bytes per relabelling and point | relabellings not blocked, same | `2**28` | relabellings not blocked: the masks of all of them at once, 4 bytes per relabelling and point |
| `law` | law of the closed-form null that gives the p-value with `permutations=None` | one approximation, in two dimensions | one approximation, in two dimensions | `None` (`"three_moment"`) | `None` (`"three_moment"`) |
| `work_cap`, `inversion_bytes` | work cap and byte budget of Imhof's inversion under `law="quadratic"` | no inversion | no inversion | `20_000_000`, `2**24` | `20_000_000`, `2**24` |

With `permutations=None` the Kolmogorov–Smirnov tests take the analytic approximation of Press et al. (2007), which exists in two dimensions only, and the energy tests the closed-form null of `law`. Every byte budget, cap and count is validated as a positive integer, and a budget that a mode does not use is refused in that mode when it is not left at its default.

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

- [The Kolmogorov–Smirnov test in several dimensions](docs/ks_theory.md): the definition of the statistic, what it detects, its analytic and permutation p-values, and the algorithms behind the backends.
- [The energy test: theory](docs/energy_theory.md): the energy distance, the permutation test with its two-tailed mode, and the closed-form null with the measured calibration of its three laws.
- [Performance](docs/performance.md): CPU and GPU timings, route crossovers, block-budget and peak VRAM measurements, energy-test timings, and commands to reproduce them.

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

In two, three and four dimensions `ksnd2s` runs sub-quadratic Fortran kernels (n log n, n log² n and n log³ n) that release the GIL, so the relabellings of `n_jobs` threads run at the same time and start no worker processes; outside those dimensions (and below the 3-D/4-D crossover with relabellings, or on a jax device) the Kolmogorov–Smirnov test compares every pair of pooled points once, in origin blocks of a fixed memory budget. The energy test computes the pooled distance matrix once, or estimates the statistic on sub-samples in chunked mode. Representative times on an Intel Xeon Gold 6248 CPU and a Tesla V100:

| Test | Dimensions | Points per sample | CPU (numpy / Fortran) | Tesla V100 (`_jax`) |
|---|---|---|---|---|
| Kolmogorov–Smirnov | 2 | 10,000 | 0.47 s (3.5 ms with `permutations=None`) | 63 ms |
| Kolmogorov–Smirnov | 3 | 10,000 | 2.3 s (0.74 s, `n_jobs=4`) | 0.14 s |
| Kolmogorov–Smirnov | 4 | 10,000 | 9.6 s (2.84 s, `n_jobs=4`) | 0.32 s |
| Energy (whole sample) | 3 | 5,000 | 0.77 s (3.6 s `energy_null`) | 9.5 ms |
| Energy (chunked, `chunk_size=500`) | 3 | 100,000 | 9.7 s (0.91 s, `chunk_n_jobs=20`) | 85 ms |

Full timing tables across sample sizes, worker backends, 3-D/4-D route crossovers, GPU block budgets and peak VRAM, closed-form law costs, and the commands for `tools/benchmark_ks.py` and `tools/benchmark_energy.py` are in [docs/performance.md](docs/performance.md).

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
