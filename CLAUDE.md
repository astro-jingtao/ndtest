# CLAUDE.md

Guide for an agent working in this repository. What holds for humans as well is in `@README.md`: usage, installation, performance and the development setup. Machine-specific notes live in `CLAUDE.local.md`, which is not tracked.

## Layout

- `ndtest/maxdist.f90`: the Fortran kernel. `maxdist` returns the largest difference between the two empirical distribution functions with the points of the first sample as origins; `quadct` turns the counts of one origin into the four quadrant fractions.
- `ndtest/ksnd.py`: the Python API of the two-dimensional test, the test of any number of dimensions, and the parts that every Kolmogorov-Smirnov test shares. `ks2d2s` and `kstest` are the public functions; `avgmaxdist` averages the two directions; `maxdist_wrapper` sorts, ranks and calls the kernel; `_split_labels` draws the relabellings, whose entries name pooled points in the order of the input; `_product_numerators` walks the pooled points in blocks and `_Comparison.numerators` counts the orthants of a block with matrix products.
- `ndtest/ks_jax.py`: the Kolmogorov-Smirnov test of any number of dimensions on a jax device. `kstest_jax` is the public function; the ranks are computed on the host, the counts of a block of origins are matrix products of indicator matrices with the labels, and the numerators are int32.
- `ndtest/energy.py`: the energy test with numpy. `energy_test` is the public test and `energy_distance` its statistic; `energy_null` is the closed-form permutation null (`_null_moments_from_sums` gives its moments, `_qf_sf` the p-value of the quadratic law); `permutation_resolution` converts between a permutation count and a p-value floor. `_permuted_energy_stats` draws the relabellings and `_masked_energy_stats` evaluates them as `masks @ d` with the pooled distance matrix.
- `tests/test_ksnd.py`, `tests/test_ks_jax.py`, `tests/test_energy.py`: the test suites; the module of a jax backend is skipped when jax is not installed. `tests/conftest.py` provides `reference_maxdist`, the definition of the Kolmogorov-Smirnov statistic in any number of dimensions, to both Kolmogorov-Smirnov modules. `tests/data/energy_reference.json` holds the energy distance of the sample recipe of the energy suite, recorded once and held fixed.
- `tools/benchmark_ks2d2s.py`: the timing behind the tables of the Kolmogorov-Smirnov tests. `--dims` leaves two dimensions, `--jax` adds the jax backend, `--n-jobs` adds the permutation p-value with several jobs. `tools/benchmark_energy.py` times the energy test; `--chunk` times its chunked mode.
- `meson.build`: the f2py build; the version of the package is declared here.
- `TODO.md`, `CHANGELOG.md`: open items, and the changes since the last release under `## Unreleased` and those of each version under its heading.

## Build and verification

- The kernel is compiled when the package is installed. After a change to the kernel, to `ndtest/ksnd.py` or to the build files, run `pytest` from the repository root in an environment with an editable install of the package (see the development setup in the README). Run `pytest`, not `python -m pytest`: the latter puts the checkout first on `sys.path`, where the package has no compiled extension. An editable install rebuilds the kernel at the next import after a source change; `meson` and `ninja` must be on `PATH` then.
- The lint gate is `ruff format --check .` and `ruff check .` with ruff 0.17.4, the version CI pins; the rules are in `ruff.toml`.
- Before a push, run the tests on the oldest and the newest supported Python with the numpy versions available there; the CI matrix adds the platforms.

## Invariants of the kernel

- The statistic does not depend on the order of the points: a point of the first sample sees every point that shares its x coordinate. `test_tied_coordinates_do_not_depend_on_the_order_of_the_points` holds this; a kernel change keeps it green.
- `TestExactValues` pins the outputs of the kernel with `==`. The kernel counts in integers and divides in IEEE double precision with a fixed order of operations, so every platform gives the same bits. A change of the order of operations changes the pinned values: re-pin them from a measurement of the new kernel after it agrees with `reference_maxdist` to a relative 1e-12, never from a calculation.
- A new kernel algorithm is compared bit for bit with the previous one on tied and untied inputs in both directions, and timed with `tools/benchmark_ks2d2s.py`. The table of the README is then re-measured with the tool, which states its environment.
- The kernel receives each sample in the order of its x coordinate, with 1-based dense y ranks over both samples. `maxdist_wrapper` does the sorting and the ranking and takes numpy arrays only; `ks2d2s` converts its input with `numpy.asarray`.
- The f2py wrapper releases the GIL during the kernel call (`!f2py threadsafe` in `maxdist.f90`), so the threads of the permutation p-value overlap the kernel time as well. The kernel must stay reentrant: no saved state, work arrays allocated on every call. `TestGIL` holds this.

## Public API

- `ks2d2s(x1, y1, x2, y2, *, nboot=None, n_jobs=1, rng=None)` is the public entry point of the two-dimensional test on the CPU. raddest, a repository of the same owner, imports it, so the positional coordinates and the keyword-only options stay as they are.
- `kstest(x1, x2, *, permutations=None, n_jobs=1, rng=None, backend="threading")` is the public entry point of the test of any number of dimensions on the CPU: in two dimensions it is `ks2d2s`, in more its time grows with the square of the size of the pooled sample.
- `kstest_jax(x1, x2, *, permutations=None, rng=None)` is the public entry point of the test of any number of dimensions on a jax device; its module imports jax at its head, and jax is an optional dependency (`pip install ".[jax]"`).
- The tests share one convention of the statistic: it is a whole number over `2 n1 n2`, compared exactly across relabellings. A new backend agrees with `reference_maxdist` in the tests to a relative 1e-12, and in two dimensions with the Fortran kernel on the whole number. Outside two dimensions the counts are exact whole numbers as well: 0/1 matrices in float32 hold the indicator matrices and their products with the labels hold counts below 2^24. `kstest` and `kstest_jax` return the same statistic and p-value for the same `rng`.
- The matrix products of `kstest` take arrays that are contiguous by construction, a page of the C-contiguous buffers of `_Workspace`, never a strided view: numpy 2.0 does not copy a strided operand into a buffer, and runs a slow loop instead. Every block of a walk writes into the same buffers: fresh temporaries per block raised 1.4 million page faults per statistic at 10,000 points per sample in three dimensions.
- `energy_test(x, y, *, permutations=200, rng=None, scale=None, chunk_size=None, chunk_iter=None, two_tailed=False, alpha=0.05)` is the public entry point of the energy test; it returns `(statistic, p)` and, with `two_tailed=True`, `(statistic, p, overfit)`. `energy_distance`, `energy_null` and `permutation_resolution` are public next to it. Every option is keyword-only; the nine parameters of `energy_test` carry the one `noqa: PLR0913` of the package.
- The energy p-value is `(1 + number of relabellings whose statistic is at least the observed one) / (1 + permutations)` in float64; the two-tailed p-value is `(1 + min(2 min(count_ge, count_le), permutations)) / (1 + permutations)`, and `overfit` is a lower-tail p-value of at most `alpha`. The relabellings come from `numpy.random.default_rng(rng)`. The quadratic-form p-value of `energy_null` falls back to the three-moment law beyond `_QF_WORK` and reports it in `quadratic_exact`.
- The permutation p-value draws its relabellings from `numpy.random.default_rng(rng)`, never from the global `numpy.random` state. It compares whole-number numerators over `2 n1 n2`, so a tie with the observed statistic counts. The pooled sample is sorted and ranked once (`_sorted_pooled`); a relabelling only splits it.

## Conventions

- Conventional commits in English. The CHANGELOG describes the change from the last release for a user of the package. Changes in progress are gathered under `## Unreleased`. A release renames that heading to `## <version> -- <date>`, where the date is the day the work on the version was completed, and puts the tag `v<version>` on that commit; changes that land after a release go under a new `## Unreleased` heading. Publishing a version on GitHub or PyPI is a separate step that `TODO.md` tracks.
- numpy-style docstrings, pytest class-based tests, absolute imports.
- The numpy C-API target is pinned in `meson.build` (`NPY_TARGET_VERSION=NPY_1_25_API_VERSION`). It is the lowest numpy the compiled module accepts, so it stays at or below the `numpy>=` floor of `pyproject.toml`; it sets no upper bound.
