# ndtest

ndtest holds two tests of whether two samples of points come from one distribution, in any number of dimensions: the Kolmogorov–Smirnov test, which compares the fractions of the two samples in the regions that a data point cuts out, and the energy test, which compares the samples through their mean pairwise distances. Both run with numpy on the CPU and on a jax device:

| Test | CPU | jax device |
|---|---|---|
| Kolmogorov–Smirnov | `ksnd2s` | `ksnd2s_jax` |
| Energy | `energynd2s` | `energynd2s_jax` |

Each test function returns the statistic and the two one-sided p-values of the permutation null, `p_upper` and `p_lower`; a small `p_upper` means that the two samples are significantly different. The p-value of a tail is `(1 + number of relabellings whose statistic lies in that tail at least as far as the observed one) / (1 + permutations)`, over `permutations` random relabellings of the pooled sample, 200 by default. Under the null hypothesis the two samples come from one distribution and the pooled sample is exchangeable, so the test is exact at every sample size, each p-value is a multiple of `1 / (permutations + 1)` and never 0. `p_upper` is the p-value of the usual test, the two samples lying further apart than chance produces; `p_lower` is the one of the other tail, the two samples closer together than random relabellings of the pooled sample make them, the signal of a sample drawn from a model fitted to the other. The two-tailed p-value is `min(1, 2 min(p_upper, p_lower))`, exact at the levels it can attain, with the floor `2 / (permutations + 1)`. Two modes give p-values from an approximation of the null instead: `ksnd2s` with `permutations=None` uses an analytic approximation in one and two dimensions that has no lower tail and returns `p_lower` as None, and the energy tests with `permutations=None` the closed-form approximation of the null that their section describes, without a lower tail under two of its three laws. On the CPU `rng` takes a seed or a `numpy.random.Generator`, as `numpy.random.default_rng` does; on a jax device `seed` takes an integer. Both make the relabellings repeatable.

## Kolmogorov–Smirnov test

`ksnd2s` runs the test in any number of dimensions; in one and two dimensions the Fortran kernel computes the statistic at every size:

```python
import numpy as np
from ndtest.ks import ksnd2s

rng = np.random.default_rng(42)
x1 = rng.normal(size=(1000, 2))
x2 = rng.normal(size=(1000, 2))
D, p_upper, p_lower = ksnd2s(x1, x2, rng=0)
```

Each sample is an array of shape (n, d), one row per point; in two dimensions the columns are the x and y coordinates, and the two samples may have different sizes. At every point of each sample the space is cut into the 2^d orthants and the fractions of both samples in each orthant are compared: the statistic is the largest absolute difference between the two fractions, averaged over the two samples as origins, computed in double precision. The call above returns it with the two permutation p-values of 200 relabellings; `permutations=N` selects another count, `permutations=0` returns the statistic with both p-values of 1, and `permutations=None` an analytic p-value, which exists in one and two dimensions and returns `p_lower` as None: the distribution of the classic statistic at the effective sample size in one dimension, the approximation of Press et al. (2007) in two. In every other number of dimensions the permutation p-value is the one route, and `rng` seeds it:

```python
import numpy as np
from ndtest.ks import ksnd2s

rng = np.random.default_rng(42)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(1000, 3)) + 0.1
D, p_upper, p_lower = ksnd2s(x1, x2, permutations=200, rng=0)
```

A linear Fortran kernel handles one dimension, sub-quadratic kernels two (`n log n`), three (`n log^2 n`) and four (`n log^3 n`) dimensions, and matrix products every other number of dimensions: `method` selects the route, `n_jobs` and `backend` run the relabellings in parallel jobs, `indicator_bytes`, `count_entries` and `max_block_rows` bound the memory of the matrix-product route. [The usage guide](docs/ks_usage.md) describes each option with the measurements behind its default; [the theory document](docs/ks_theory.md) defines the statistic and its p-values.

`ksnd2s_jax` computes the test on a jax device:

```python
import numpy as np
from ndtest.ks_jax import ksnd2s_jax

rng = np.random.default_rng(42)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(1000, 3)) + 0.1
D, p_upper, p_lower = ksnd2s_jax(x1, x2, permutations=200, seed=0)
```

`seed` is an integer: the relabellings are those of `jax.random`, so they are not those of the CPU test, whose `rng` is a seed or a generator of numpy. The function takes the options of `ksnd2s` but `rng`, `method`, `n_jobs` and `backend`: one call on the device draws the relabellings from `seed` and computes by matrix products only. The statistic is the same, and the counts are exact: their numerators fit int32 while `n1 * n2 / gcd(n1, n2)` stays below `2^31`, which holds at every size for two samples of one size; beyond they are int64 and the call needs jax's 64-bit mode (`JAX_ENABLE_X64=1`), without which it raises `ValueError`. CPU and GPU timings and peak device memory are in [docs/performance.md](docs/performance.md). jax is an optional dependency: `pip install ".[jax]"` installs it with the package.

## Energy test

`energynd2s` compares two samples of any number of dimensions through the energy distance, the difference `2 E|x - y| - E|x - x'| - E|y - y'|` between the mean distance from a point of one sample to the points of the other and the mean distances within each sample:

```python
import numpy as np
from ndtest.energy import energy_null, energynd2s

rng = np.random.default_rng(42)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(800, 3)) + 0.1
statistic, p_upper, p_lower = energynd2s(x1, x2, permutations=200, rng=0)
null = energy_null(x1, x2)
```

Each sample is an array of shape (n, d), one row per point. The pooled distance matrix is computed once, and the energy distance of every relabelling of the pooled sample is one matrix product with its membership mask. `energy_null(x1, x2)` is the closed-form null of the statistic over the relabellings of the pooled sample, whose p-value `energynd2s` returns with `permutations=None` under `law`: `"three_moment"` by default, `"rank_one"` or `"quadratic"`. `scale` weighs the features before the distances, `batch_size` walks the pooled distance matrix in row blocks instead of holding it whole, `chunk_size` with `chunk_iter` estimates every statistic on random sub-samples, which keeps samples beyond the reach of the pooled matrix within reach. With `permutations=None`, `p_lower` is None under `"three_moment"` and `"rank_one"`, which put no probability below their lower support boundary, and the lower tail of the law under `"quadratic"`. [The usage guide](docs/energy_usage.md) describes each option with the measurements behind its default; [the theory document](docs/energy_theory.md) defines the statistic, the permutation test and the closed-form null with the measured calibration of each law.

`energynd2s_jax` runs the same test on a jax device, in float32 unless jax's 64-bit mode is on:

```python
import numpy as np
from ndtest.energy_jax import energynd2s_jax

rng = np.random.default_rng(42)
x1 = rng.normal(size=(1000, 3))
x2 = rng.normal(size=(800, 3)) + 0.1
statistic, p_upper, p_lower = energynd2s_jax(x1, x2, permutations=200, seed=0)
```

It takes the options of `energynd2s` but `rng` (replaced by `seed`), `block_bytes`, `chunk_n_jobs` and `chunk_backend`, and adds `chunk_block_bytes`, the budget of one block of relabelling orders of its chunked mode. `energy_distance_jax` is the statistic on the device and `energy_null_jax` the closed-form null, returning the same `EnergyNull` as `energy_null`. The tests take the samples as they are and are right within the range of float32; `normalize(x1, x2)` centres and scales two samples into that range for samples in units it cannot hold, and returns the scale to undo on the statistic. CPU and GPU timings for the whole-sample, chunked, blocked (`batch_size`) and closed-form modes are in [docs/performance.md](docs/performance.md#2-energy-test).

## The options side by side

Every option has one meaning across the four test functions. A cell holds the default value, or `--` with the reason why the function takes no such option; the type is the one of the signature. The usage guides, [ks_usage.md](docs/ks_usage.md) and [energy_usage.md](docs/energy_usage.md), describe each option and the measurements behind its default; the docstrings give every detail.

| Option | Type | Meaning | `ksnd2s` | `ksnd2s_jax` | `energynd2s` | `energynd2s_jax` |
|---|---|---|---|---|---|---|
| `x1, x2` | `ArrayLike`, shape (n, d) | the two samples | taken | taken | taken | taken |
| `permutations` | `int \| None` | number of random relabellings behind the p-value; None draws none and takes the p-value from the analytic approximation of the null (Kolmogorov–Smirnov, one and two dimensions) or from the closed-form null (energy) | `200` | `200` | `200` | `200` |
| `rng` | `numpy.random.Generator \| int \| None` | seed or generator of the relabellings, as `numpy.random.default_rng` takes one | `None` | -- (drawn from `seed`) | `None` | -- (drawn from `seed`) |
| `seed` | `int \| None` | integer seed of the relabellings that `jax.random` draws | -- (drawn from `rng`) | `None` | -- (drawn from `rng`) | `None` |
| `skip_check` | `bool` | skip the validation of the samples, which reads them on the host and copies back a sample that lies on the device | -- (validation and computation both run in numpy) | -- (the ranks are computed on the host anyway) | -- (validation and computation both run in numpy) | `False` |
| `n_jobs`, `backend` | `int`, `str \| None` | joblib jobs that share the relabellings (`kernel` method) or the origins (`matmul` method), and their backend | `1`, `"threading"` | -- (one call on the device) | -- (the matrix products run in the threads of the BLAS) | -- (one call on the device) |
| `method` | `str` | route of the statistic: the Fortran kernel (`kernel`) or the matrix products (`matmul`) | `"auto"` (the Fortran kernel in one and two dimensions, in three from 8,192 pooled points on and at every size with `permutations=0`, in four from 8,192 pooled points on and from 1,024 with `permutations=0`; the matrix products elsewhere) | -- (matrix products only) | -- (one route) | -- (one route) |
| `indicator_bytes` | `int \| None` on `ksnd2s`, `int` on `ksnd2s_jax` | byte budget of the indicator matrices of a block of origins | `None` (60 MiB per job, 240 MiB at most) | `2**29` | -- (no indicator matrices) | -- (no indicator matrices) |
| `count_entries` | `int \| None` | entry cap of the count buffers of a block of origins | `None` (`2**19`, scaled with `indicator_bytes`) | `None` (no cap) | -- (no count buffers) | -- (no count buffers) |
| `max_block_rows` | `int \| None` | row cap of a block of origins | `None` (no cap) | `1024` | -- (no blocks of origins) | -- (no blocks of origins) |
| `scale` | `ArrayLike \| None` | per-feature multipliers applied before the distances | -- (the statistic depends on the ranks alone) | -- (the statistic depends on the ranks alone) | `None` | `None` |
| `batch_size` | `int \| None` | rows of one slab of the pooled distance matrix, held one slab at a time | -- (no distance matrix) | -- (no distance matrix) | `None` (whole matrix) | `None` (whole matrix) |
| `chunk_size`, `chunk_iter` | `int \| None` | points of a sub-sample and draws per Monte Carlo estimate of the statistic | -- (no chunked mode) | -- (no chunked mode) | `None`, `None` | `None`, `None` |
| `chunk_unbiased` | `bool` | drop the self-pairs of the sub-samples from the estimate | -- (no chunked mode) | -- (no chunked mode) | `False` | `False` |
| `chunk_n_jobs`, `chunk_backend` | `int`, `str \| None` | joblib jobs that evaluate the relabellings of the chunked test, and their backend | -- (no chunked mode) | -- (no chunked mode) | `1`, `"threading"` | -- (no chunked-mode jobs: the chunked relabellings run in one jitted call per block) |
| `chunk_block_bytes` | `int` | byte budget of one block of relabelling orders of the chunked test | -- (no chunked mode) | -- (no chunked mode) | -- (one relabelling drawn at a time: no block of orders) | `2**26` |
| `block_bytes` | `int` | byte budget of one block of relabellings of the whole-sample test | -- (relabellings not blocked) | -- (relabellings not blocked) | `2**28` | -- (relabellings not blocked) |
| `r_tol` | `float` | ties of the permutation comparison: a relabelled statistic within `r_tol` times the mean distance behind the observed one (the pooled matrix, or the sub-samples of a chunked estimate) counts in both tails | -- (whole numbers compared exactly) | -- (whole numbers compared exactly) | `1e-8` | `0` (compares exactly; the float32 of the device rounds a tie to where other statistics lie) |
| `law` | `str \| None` | law of the closed-form null that gives the p-value with `permutations=None` | -- (one approximation, in two dimensions) | -- (one approximation, in two dimensions) | `None` (`"three_moment"` with `permutations=None`; refused beside a count) | `None` (`"three_moment"` with `permutations=None`; refused beside a count) |
| `work_cap`, `inversion_bytes` | `int \| None`, `int` | work cap and byte budget of Imhof's inversion under `law="quadratic"` | -- (no inversion) | -- (no inversion) | `20_000_000`, `2**24` | `20_000_000`, `2**24` |

Every byte budget, cap and count is validated as a positive integer, `r_tol` as a finite number of at least 0, and a budget or tolerance that a mode does not use is refused in that mode when it is not left at its default.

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

- [Using the Kolmogorov–Smirnov test](docs/ks_usage.md): every option of `ksnd2s` and `ksnd2s_jax`, with the measurements behind their defaults.
- [The Kolmogorov–Smirnov test in several dimensions](docs/ks_theory.md): the definition of the statistic, what it detects, its analytic and permutation p-values, and the algorithms behind the backends.
- [Using the energy test](docs/energy_usage.md): every option of `energynd2s`, `energynd2s_jax`, `energy_null` and `energy_null_jax`, with the measurements behind their defaults.
- [The energy test: theory](docs/energy_theory.md): the energy distance, the permutation test with its two one-sided p-values, and the closed-form null with the measured calibration of its three laws.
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

In one dimension `ksnd2s` runs a linear Fortran kernel, in two, three and four dimensions sub-quadratic ones (n log n, n log² n and n log³ n), all of which release the GIL, so the relabellings of `n_jobs` threads run at the same time and start no worker processes; outside those dimensions (and below the 3-D/4-D crossover with relabellings, or on a jax device) the Kolmogorov–Smirnov test compares every pair of pooled points once, in origin blocks of a fixed memory budget. The energy test computes the pooled distance matrix once, or estimates the statistic on sub-samples in chunked mode. Representative times on an Intel Xeon Gold 6248 CPU and a Tesla V100:

| Test | Dimensions | Points per sample | CPU (numpy / Fortran) | Tesla V100 (`_jax`) |
|---|---|---|---|---|
| Kolmogorov–Smirnov | 1 | 10,000 | 0.11 s (5.5 ms with `permutations=None`) | 24 ms |
| Kolmogorov–Smirnov | 2 | 10,000 | 0.47 s (3.5 ms with `permutations=None`) | 61 ms |
| Kolmogorov–Smirnov | 3 | 10,000 | 2.3 s (0.74 s, `n_jobs=4`) | 0.14 s |
| Kolmogorov–Smirnov | 4 | 10,000 | 9.6 s (2.84 s, `n_jobs=4`) | 0.32 s |
| Energy (whole sample) | 3 | 5,000 | 0.77 s (3.6 s `energy_null`) | 6.0 ms |
| Energy (chunked, `chunk_size=500`) | 3 | 100,000 | 9.7 s (0.91 s, `chunk_n_jobs=20`) | 67 ms |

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

The sources are formatted and linted with ruff; `ruff format --check .` and `ruff check .` report nothing. The version of the package is declared in `meson.build`, and `ndtest.__version__` reports the version of the installed package. The package is marked as typed (`py.typed`), so type checkers read the annotations of its functions. `python -m build` creates the source distribution and the wheel from a git checkout.

## Acknowledgements

This package started from the Python code of [syrte/ndtest](https://github.com/syrte/ndtest): the two-dimensional Kolmogorov–Smirnov test with the analytic approximation of its p-value. Its energy test follows [pted](https://github.com/ConnorStoneAstro/pted): the formula of the two-tailed permutation p-value and the chunked estimation of the statistic. The copyright notices and the MIT license of the two projects are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the license of this package is in [LICENSE](LICENSE).
