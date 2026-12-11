# Changelog

## Unreleased

### Added

- The `jax` extra: `pip install ".[jax]"` installs jax next to the package, which the backends of the tests that run on a jax device need. Without the extra the package installs without jax. The CI matrix installs with the extra on Linux, macOS and Windows for Python 3.9 to 3.15.
- `ksnd2s(x1, x2, *, permutations=None, n_jobs=1, rng=None, backend="threading", method="auto")`: the Kolmogorov-Smirnov test of two samples of any number of dimensions on the CPU; `ksnd2s_jax` runs it on a jax device. Each sample is an array of shape (n, d). Under `method="auto"`, two dimensions take the linearithmic Fortran kernel, three dimensions take a Fortran kernel whose time grows with n log^2 n from 8,192 pooled points on or when `permutations=0`, and everywhere else every pair of pooled points is compared once and the counts of every split are matrix products (quadratic in the size of the pooled sample); `method="kernel"` forces the Fortran kernel (two and three dimensions only) and `method="matmul"` forces the matrix products in any number of dimensions. With the three-dimensional kernel the pooled sample is ranked once, and every relabelling reads the corner counts of the orthants from three sweeps and a divide and conquer that share that order; the kernel returns the whole numbers of the matrix products. In three dimensions, with 1,000 points per sample, the statistic takes about 5.2 ms (kernel) and 200 relabellings 0.10 s (matrix products); with 10,000 points per sample, where the kernel runs, 71 ms and 2.3 s with one job and 0.74 s with four, against 3.6 s and 8.4 s for the matrix products; with 50,000 points per sample 0.44 s and 14.6 s with one job and 4.4 s with four. `permutations=None` is the analytic approximation, which exists for two dimensions only. `tools/benchmark_ks2d2s.py --dims D` times the tests in D dimensions; `--jax` adds the jax backend, `--n-jobs` the permutation p-value with several jobs and `--generic` the matrix products in two dimensions, where the Fortran kernel takes 3.5 ms for the statistic and 0.24 s with 100 relabellings at 10,000 points per sample against 1.6 s and 2.5 s.
- `ksnd2s_jax(x1, x2, *, permutations=None, seed=None)`: the Kolmogorov-Smirnov test of two samples of any number of dimensions on a jax device. The statistic is the one of `ks2d2s` in d dimensions: at every point of each sample the fractions of both samples in the 2^d orthants are compared. Each sample is an array of shape (n, d); the points are compared through their ranks, computed in double precision on the host, so in two dimensions the statistic is the Fortran kernel's. `permutations` is the count of `ks2d2s` and `seed` the seed of the relabellings, an integer: they are those of `jax.random`, so they are not those of the CPU tests. `permutations=None` gives the analytic approximation, which exists for two dimensions only. The counts are exact while n1 * n2 stays below 2^31. In two dimensions on a CPU, 200 relabellings take about 23 ms with 1,000 points per sample and 0.65 s with 10,000, where `ks2d2s` takes 47 ms and 0.45 s; on a Tesla V100 they take 5 ms and 63 ms, and in three dimensions with 10,000 points per sample 0.15 s against 2.3 s for `ksnd2s`. The tests of the module are skipped when jax is not installed.
- `energynd2s(x1, x2, *, permutations=200, rng=None, scale=None, chunk_size=None, chunk_iter=None, two_tailed=False, alpha=0.05, law=None)`: a two-sample permutation test on the energy distance `2 E|x - y| - E|x - x'| - E|y - y'|`, in any number of dimensions, with numpy. Each sample is an array of shape (n, d). The pooled distance matrix is computed once and the statistic of every relabelling of the pooled sample is one matrix product with its membership mask; the p-value is `(1 + number of relabellings whose statistic is at least the observed one) / (1 + permutations)`. With `two_tailed=True` the p-value doubles the smaller tail and a third value, `overfit`, reports a statistic in the lower tail at level `alpha`. `scale` weighs the features before the distances, and `is_unit_variance` tells whether it is the `"unit_variance"` preset; `chunk_size` with `chunk_iter` estimates every statistic on random sub-samples, which keeps large samples within reach. With `permutations=None` no relabelling is drawn: the p-value is that of the closed-form null under `law` (`"three_moment"`, `"rank_one"` or `"quadratic"`; None is the first), with no floor and exact at no level. That mode refuses the chunk options, and with `two_tailed=True` accepts `law="quadratic"` only (refusing `"rank_one"` and `"three_moment"`, which assign zero probability below their lower support boundary); the chunk options must be positive. With 1,000 points per sample in three dimensions, 200 relabellings take 49 ms; the chunked test takes 7.8 s at 20,000 points per sample and 9.7 s at 100,000.
- `energy_distance(x1, x2)`: the energy distance of two samples, the statistic of `energynd2s`.
- `energy_null(x1, x2, *, scale=None, law="three_moment")`: the closed-form permutation null of the energy distance: its exact mean and standard deviation over every split of the pooled sample, and a p-value without a floor, read from the spectrum of the centred distance matrix. Returns an `EnergyNull`; `law` selects `"three_moment"`, `"rank_one"` or `"quadratic"`.
- `ndtest.permutation` holds what the permutation tests share, and `ndtest.permutation_jax` what their backends on a jax device share. `permutation_resolution(*, permutations=None, alpha=None, two_tailed=False)` is public in it: the smallest p-value a number of relabellings can return, or the smallest number that can reject at a level. Returns a `PermutationResolution`.
- `energynd2s_jax(x1, x2, *, permutations=200, seed=None, scale=None, two_tailed=False, alpha=0.05, batch_size=None, chunk_size=None, chunk_iter=None, law=None)`: the energy test on a jax device, with every option of `energynd2s` but `rng`. `permutations=None` gives the closed-form p-value on the device, with `batch_size` for every law but the quadratic one; the chunked mode estimates on the device and takes no `batch_size`. The relabellings are those of `jax.random` from the integer `seed`, so they are not those of `energynd2s`, whose `rng` is a seed or a generator of numpy. `batch_size` accumulates the pooled distance matrix in row blocks instead of holding it whole on the device. It computes in float32 unless jax's 64-bit mode is on and the inputs are float64. In three dimensions with 1,000 points per sample on a CPU, 200 relabellings take 19 ms, against 49 ms with numpy, and the closed-form p-value 37 ms, against 0.13 s; the chunked test takes 1.6 s at 20,000 points per sample, against 7.8 s with numpy, and 2.5 s at 100,000. On a Tesla V100, 200 relabellings take 4.5 ms with 1,000 points per sample and the chunked test 28 ms at 20,000. The module is skipped by the tests when jax is not installed.
- `energy_distance_jax(x1, x2)`: the energy distance of two samples on a jax device, the statistic of `energynd2s_jax`.
- `tools/benchmark_energy.py` times the energy test; `--chunk` times its chunked mode, `--jax` adds the jax backend with its closed-form p-value and, with `--chunk`, its chunked test, and `--batch-size` the device with row blocks.
- Python 3.15 is supported: `pyproject.toml` declares it, the README lists it and the CI matrix tests it on Linux, macOS and Windows.
- `ks2d2s` takes the keyword argument `backend`, the joblib backend that runs the relabellings when `n_jobs` is not 1. It is `"threading"` by default: the relabellings run in threads of the calling process and start no worker processes, and the Fortran kernel and the numpy sorting release the GIL, so the threads run at the same time. With `permutations=100` and `n_jobs=2`, 10,000 points per sample take 0.12 s, against 0.8 s with processes (`backend="loky"`), which pay the start-up of their workers. `None` leaves the choice to joblib, so a `joblib.parallel_backend` context of the caller applies.
- `docs/ks_theory.md` and `docs/energy_theory.md` state the theory of the two tests. The first gives the definition of the Kolmogorov-Smirnov statistic in several dimensions, what it detects and its analytic and permutation p-values. The second gives the energy distance, the permutation test in one and two tails, and the closed-form null with its three laws, each with its measured calibration and cost. The README links both and compares the two tests on one design.
- `THIRD_PARTY_NOTICES.md` names the two third-party projects credited by the package, syrte/ndtest and pted, with their copyright lines and the MIT license. It ships next to `LICENSE`, and the README names both projects in its acknowledgements.

### Changed

- The Kolmogorov-Smirnov statistic is the largest absolute difference between the fractions of the two samples in the orthants around the points of each sample, averaged over the two samples as origins; every point is counted where it lies. Before, the positive term of every orthant counted one point of the sample of the origin more than the orthant holds, so two identical samples gave `1/n` and the statistic lay above the largest absolute difference in about nine pairs of ten, by at most `1/n_k`. Two identical samples give 0 now. In one dimension the larger of the two directions is the statistic of `scipy.stats.ks_2samp`, ties included, and the returned average is at most that. A strictly decreasing transformation of a coordinate moved nothing while no two points shared it; it moves every origin into its opposite orthant and can change the statistic now: on 1,000 pairs of 1,000 + 1,000 standard normal points, reflecting one coordinate changes `D` in 17% of the pairs, by at most `1/n`. The analytic approximation rejects a true null at level 0.05 in 5.7% to 6.5% of 1,000 pairs, against 5.9% to 7.0% before, and at level 0.2 in 20% to 38%, against 21% to 40%.
- **Breaking.** The module `ndtest.ksnd` is named `ndtest.ks`: `ks2d2s`, `ksnd2s` and `avgmaxdist` are imported from `ndtest.ks`.
- **Breaking.** `nboot`, the number of random splits of the pooled sample in `ks2d2s`, is named `permutations`, as in every other test of the package.
- `permutations` of `ks2d2s` counts random relabellings of the pooled sample instead of bootstrap resamples drawn with replacement. The p-value is `(1 + number of relabellings whose statistic is at least the observed one) / (1 + permutations)`: under the null hypothesis the pooled sample is exchangeable, so the test is exact at every sample size, the p-value is a multiple of `1 / (permutations + 1)`, and it is never 0. The bootstrap p-value of 0.4.0 counted the resamples with a larger statistic only, without the 1 in the numerator, and was too small on small samples: on 300 pairs of samples of 40 points it rejected a true null in 7.0% of the cases at level 0.05 and returned 0 in 2.3% of them, where the permutation p-value rejects in 4.7%. The pooled sample is sorted and ranked once and a relabelling only splits it, so `permutations=100` takes 0.23 s instead of 0.36 s serially at 10,000 points per sample and 1.4 s instead of 2.2 s at 50,000. The p-value is a double-precision number; the bootstrap p-value of 0.4.0 was single precision. `tools/benchmark_ks2d2s.py --permutations N` times the permutation p-value.
- The analytic p-value takes the correlation of the coordinates from `numpy.corrcoef` instead of `scipy.stats.pearsonr`, which also built the beta distribution for a p-value of the correlation that the approximation does not use. `ks2d2s` with the analytic p-value takes a third of its former time at 1,000 points per sample and about four fifths at 100,000, where the statistic dominates. A sample of one point gives a p-value of `nan` now instead of raising `ValueError`.
- The y coordinates are ranked through one `numpy.argsort` and reach the kernel as 32-bit ranks, the type the kernel takes, instead of through `numpy.unique` and a conversion on the way in. The ranks are the same, and one evaluation of the statistic in one direction takes 4% to 18% less time at 1,000 to 100,000 points per sample.
- `ks2d2s` on two samples of 10,000 points takes about 3.5 ms on an Intel Xeon Gold 6248 with gfortran 8.5, and 45 ms at 100,000 points (5.5 ms and 80 ms in 0.4.0); the performance table of the README states the measurements of this build.
- The function `maxdist_wraper` of `ndtest.ksnd`, which sorts and ranks the points for the kernel, is named `maxdist_wrapper`.
- The Fortran kernel releases the GIL during its call, so the relabellings of the permutation p-value run in threads at the same time. The statistic is the same bit for bit, and the running time of one evaluation does not change.
- The README describes both tests, opens with a table of the entry points, compares the two tests in a section of its own, links the two documents under `docs/` and closes with its acknowledgements. The package description and the keywords of `pyproject.toml` name both tests.
- `LICENSE` carries the copyright line of the maintainer alone. The copyright line of syrte/ndtest, which stood in it, is in `THIRD_PARTY_NOTICES.md`.


## 0.4.0 -- 2026-11-27

### Added

- `pyproject.toml` declares the build requirements, the runtime dependencies (`numpy>=1.26`, `scipy>=1.10`, `joblib>=1.2`), the supported Python range (3.9 to 3.14) and a `test` extra. `pip install` now builds in an isolated environment without pre-installing numpy, meson, ninja or `charset_normalizer`.
- The Fortran source ships in the source distribution, so `python -m build` and `pip install` from an sdist work.
- A test suite under `tests/`: the Fortran kernel against a direct evaluation of the definition of the statistic, the analytic and the bootstrap p-value, and the documented usage. Install with `pip install .[test]` and run `pytest`.
- `ruff.toml` configures the linter; `ruff format --check .` and `ruff check .` report no findings.
- `tools/benchmark_ks2d2s.py` measures the running time of the Fortran kernel and of `ks2d2s`.
- `TODO.md` lists the open items: wheels for the three platforms, the package name on PyPI and the release of 0.4.0.
- A GitHub Actions workflow: `ruff format --check .` and `ruff check .`; the test suite against an isolated `pip install ".[test]"` on Linux, macOS and Windows for Python 3.9 to 3.14; and a check that builds the sdist, builds a wheel from it, installs the wheel and runs the tests.

### Changed

- The build uses the meson-python backend with a `meson.build` of its own; `setup.py` and its call into `f2py -c` are removed. One build path now serves every platform and Python version, and Windows no longer moves a `.libs` directory after the build.
- The Fortran compiler links the extension. On Windows the runtime libraries of the GNU toolchain (`libgfortran`, `libgcc`, `libquadmath`, `libwinpthread`) are linked statically, so the extension imports the C runtime of Windows and the interpreter DLL only, and the toolchain is needed to install only.
- `nboot` and `n_jobs` of `ks2d2s` are keyword-only arguments.
- `ks2d2s` draws its bootstrap resamples from a generator of its own. The keyword argument `rng` takes a seed or a `numpy.random.Generator`, as `numpy.random.default_rng` does; without it the resamples come from a new generator fed by the operating system. `numpy.random.seed` no longer makes the bootstrap repeatable.
- The Fortran kernel visits the points in the order of their x coordinate and keeps the quadrant counts in Fenwick trees over the y ranks, so its running time grows with (n1 + n2) log(n1 + n2) instead of n1 (n1 + n2). `ks2d2s` on two samples of 10,000 points takes about 5.5 ms on an Intel Xeon Gold 6248 with gfortran 8.5, and 80 ms at 100,000 points.
- The Fortran kernel computes the statistic in double precision, with no loss in running time. Coordinates that differ only below single precision are told apart now, and the statistic differs from the one of the single-precision kernel beyond the seventh digit.
- The README states the one requirement left for the installation (a Fortran compiler), shows the usage of `ks2d2s`, replaces the performance table with measurements of the current build, and describes the development setup.
- The package description names what the package provides: a two-dimensional two-sample Kolmogorov-Smirnov test with a Fortran kernel.
- The docstring of `ks2d2s` states that the coordinates are array-likes, that the analytic p-value is an approximation and the bootstrap p-value an estimate, and its typos are corrected.
- `maxdist.f90` declares `D_max` as a one-element array, which is the shape `ksnd.py` passes.

### Fixed

- The statistic of data with duplicate x coordinates in the first sample was wrong: a point saw only the points before it in the sorted order, not the points that share its x coordinate. The kernel now counts the whole group, so the result agrees with the definition of the statistic and is the same on every platform: before, it followed the order of the tied points, which the sort sets differently on x86-64 and arm64.
- Installing with pip >= 25.3 failed while preparing the metadata, because `setup.py` imported numpy in the isolated build environment.
- Building failed with `UnicodeDecodeError` when `charset_normalizer` was not installed; the Fortran source is ASCII now.
- Installing on Windows with Python >= 3.12 or setuptools >= 74 failed when moving a `.libs` directory that the meson build does not create.
- The extension built on Windows imported DLLs of the GNU toolchain (`libgfortran`, `libquadmath`, `libwinpthread`), so `import ndtest` failed with `DLL load failed` wherever the toolchain was not on `PATH`, as on the GitHub runner image of 2026-11-23. The extension imports the C runtime of Windows and the interpreter DLL only now.

## 0.3.0 -- 2024-10-29

### Added
- Performance in with different backend in README.
- Automatically choose `f2py` backend on linux and macOS. 
- Add the installing of `charset_normalizer` in README.
- Suggest to use `setuptools<=73` for better performance in README.
- Mention the requirement of `ninja` and `meson` for `setuptools>=74` or `python>=3.12` in README.

### Changed
- Do not require `numpy<2`

## 0.2.0 -- 2024-10-29

### Added

- Raise an error if the compiling of FORTRAN fails.
- Add Common Errors and Solutions in README:
  - non-UTF-8 encoding.
  - FORTRAN compiler can not be found.
- Support to use on Windows.

## 0.1.0 -- 2024-10-29

### Added

- Initial release.