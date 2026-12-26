# original version from https://github.com/syrte/ndtest
"""Two-sample Kolmogorov-Smirnov tests with Fortran kernels, on the CPU.

- :func:`ksnd2s` is the test in any number of dimensions: it takes the points of the two
  samples, arrays of shape (n, d). Fortran kernels handle one, two, three and four dimensions,
  and in one and two dimensions `permutations=None` gives an analytic p-value.
- :func:`avgmaxdist` is the statistic of the two-dimensional kernel alone.

:func:`ndtest.ks_jax.ksnd2s_jax` runs the test of any number of dimensions on a jax device;
:func:`ndtest.permutation.permutation_resolution` states what a number of relabellings can
decide.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from joblib import Parallel, delayed, effective_n_jobs
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import kstwo, kstwobign

from ndtest.maxdist import ksnd1eval, ksnd3count, ksnd3eval, ksnd4count, ksnd4eval, maxdist
from ndtest.permutation import (
    _assemble_pvalue,
    _check_optional_nonnegative_int,
    _check_optional_positive_int,
    _relabellings,
)

__all__ = ["ksnd2s"]

# The origins are walked in blocks. The indicator matrices of a block together hold at most
# `_INDICATOR_ENTRIES` entries and every array of its orthant counts `_COUNT_ENTRIES`, so the
# memory of a block does not grow with the sample, the number of dimensions or the number of
# splits; all the jobs together hold at most four such blocks. A narrow block slows the matrix
# products of many splits: in three dimensions at 10,000 points per sample, 200 relabellings
# take about a third more time with a quarter of the entries.
_INDICATOR_ENTRIES = 15 * 2**20
_COUNT_ENTRIES = 2**19

# In three and four dimensions a pooled sample at or above these sizes goes to the Fortran
# kernels of `maxdist.f90` (`n log^2 n` in 3-D, `n log^3 n` in 4-D); below, the matrix
# products are faster when relabellings are asked. With `permutations=0`, 3-D takes the kernel
# at every size and 4-D from `_KERNEL4_STAT_POINTS` on (below that size the 4-D plan build
# outweighs the small matrix product). One dimension takes a linear kernel at every size.
# Matrix products are the only route outside 1-D, 2-D, 3-D and 4-D.
_KERNEL3_POINTS = 2**13
_KERNEL4_POINTS = 2**13
_KERNEL4_STAT_POINTS = 2**10

_METHODS = ("auto", "kernel", "matmul")


def _resolve_method(method: str, dims: int, n: int, permutations: int | None) -> str:
    """Resolve `method` to `"kernel"` or `"matmul"` for `dims` dimensions and `n` pooled points."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, not {method!r}")
    if method == "kernel":
        if dims not in (1, 2, 3, 4):
            raise ValueError(
                f"method='kernel' is available in one, two, three and four dimensions only, "
                f"not {dims}; use method='auto' or method='matmul'"
            )
        return "kernel"
    if method == "matmul":
        return "matmul"
    if dims in (1, 2):
        return "kernel"
    if dims == 3 and (n >= _KERNEL3_POINTS or permutations == 0):
        return "kernel"
    if dims == 4 and (n >= _KERNEL4_POINTS or (permutations == 0 and n >= _KERNEL4_STAT_POINTS)):
        return "kernel"
    return "matmul"


def _check_route_options(
    method: str, indicator_bytes: int | None, count_entries: int | None, max_block_rows: int | None
) -> tuple[str, int | None, int | None, int | None]:
    """`method` and the three block limits of the matrix-product route, checked: the limits
    are positive integers and are refused with `method='kernel'`."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, not {method!r}")
    indicator_bytes = _check_optional_positive_int("indicator_bytes", indicator_bytes)
    count_entries = _check_optional_positive_int("count_entries", count_entries)
    max_block_rows = _check_optional_positive_int("max_block_rows", max_block_rows)
    if method == "kernel" and (
        indicator_bytes is not None or count_entries is not None or max_block_rows is not None
    ):
        raise ValueError(
            "indicator_bytes, count_entries and max_block_rows apply to the matrix-product route "
            "only, not method='kernel'"
        )
    return method, indicator_bytes, count_entries, max_block_rows


def ksnd2s(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    permutations: int | None = 200,
    n_jobs: int = 1,
    rng: np.random.Generator | int | None = None,
    backend: str | None = "threading",
    method: str = "auto",
    indicator_bytes: int | None = None,
    count_entries: int | None = None,
    max_block_rows: int | None = None,
) -> tuple[np.floating, np.floating, np.floating | None]:
    """Kolmogorov-Smirnov test on two samples of any number of dimensions.

    At every point of each sample the space is cut into the 2^d orthants and the fractions of
    both samples in each orthant are compared: the statistic is the largest absolute difference
    between the two fractions, averaged over the two samples as origins, and a small `p_upper`
    means that the two samples are significantly different. A linear Fortran kernel handles one
    dimension and sub-quadratic kernels two (`n log n`), three (`n log^2 n`) and four
    (`n log^3 n`) dimensions; everywhere else, and in three or four dimensions below their
    crossover size when relabellings are asked, every pooled
    point is compared with every other once and the counts of every split are matrix products of
    the 0/1 comparison matrices with the labels.

    Parameters
    ----------
    x1, x2 : array_like, shape (n1, d) and (n2, d)
        Data of the two samples: points of d dimensions, one row per point; in two dimensions
        the columns are the x and y coordinates. The two samples may have different sizes.
    permutations : int or None, default=200
        Number of random relabellings of the pooled sample that estimate the two p-values:
        each is a multiple of `1 / (permutations + 1)` and never 0. 0 returns the statistic
        with both p-values of 1. None takes an analytic p-value instead, which exists in one
        and two dimensions only and has no lower tail: `p_lower` is then None. In two
        dimensions it is the approximation of Press et al. (2007), in one dimension the
        survival function of the classic statistic at the effective sample size.
    n_jobs : int, optional
        The number of jobs. With the kernels each job runs relabellings; with the matrix
        products each job walks a contiguous range of the pooled points, for the observed
        split and every relabelling together. -1 uses all CPUs and -2 all but one, as joblib
        reads a negative count.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator for the relabellings, as `numpy.random.default_rng`
        takes one: a seed or a generator.
    backend : str, optional
        The joblib backend that runs the jobs when `n_jobs` is not 1. The default `"threading"`
        runs them in threads of the calling process, which start no worker processes; the
        Fortran kernels release the GIL, so the threads run at the same time. None leaves the
        choice to joblib, so a `joblib.parallel_backend` context of the caller applies.
    method : {'auto', 'kernel', 'matmul'}, optional
        Route that computes the statistic. `"auto"` (the default) uses the Fortran kernel in
        one and two dimensions, in three dimensions when the pooled sample holds at least 8,192
        points or `permutations` is 0, in four dimensions when the pooled sample holds at least
        8,192 points (or at least 1,024 points with `permutations=0`), and matrix products
        everywhere else. `"kernel"` forces the Fortran kernel (available in one, two, three
        and four dimensions only). `"matmul"` forces the matrix products in any number of
        dimensions.
    indicator_bytes : int or None, optional
        Total byte budget across all jobs for the float32 indicator matrices of the
        matrix-product route, which count the orthants of a block of origins. None keeps the
        default (`60 MiB` per job up to 4 jobs, capped
        around `240 MiB` across more jobs). When given without `count_entries`, the count-array
        entry limit scales proportionally with the per-job indicator budget. Refused with
        `method='kernel'`.
    count_entries : int or None, optional
        Maximum number of entries in each int64 count buffer (`corner` and `terms`) of one
        block in the matrix-product route. None keeps the default (`2^19`, or scaled with
        `indicator_bytes` when `indicator_bytes` is given). Refused with `method='kernel'`.
    max_block_rows : int or None, optional
        Hard upper bound on the number of origins per block in the matrix-product route. None
        applies no row cap beyond `indicator_bytes` and `count_entries`. Refused with
        `method='kernel'`.

    Returns
    -------
    D : float
        KS statistic.
    p_upper : float
        The p-value of the upper tail: the probability, under the null hypothesis, of a
        statistic at least as large as `D`.
    p_lower : float or None
        The p-value of the lower tail: the probability, under the null hypothesis, of a
        statistic at most as large as `D`. None with `permutations=None`, whose analytic
        p-value has no lower tail.

    Notes
    -----
    All routes return the same statistic: the points are compared through their ranks, and
    the statistic is the whole number over `2 n1 n2` that :func:`ndtest.ks_jax.ksnd2s_jax`
    returns on a jax device. A linear Fortran kernel is implemented for one dimension, where
    both orthants of an origin give the same absolute difference and the statistic of a split
    is one pass over the pooled sample in the order of its coordinate, and sub-quadratic
    kernels for two dimensions (`n log n`), three dimensions (`n log^2 n`) and four
    dimensions (`n log^3 n`); other dimensions use the matrix-product route, whose time grows
    with the square of the size of the pooled sample. The origins are walked in blocks, so the
    memory of the matrix-product route is that of one block per job whatever the sample.

    The statistic is the largest absolute difference between the fractions of the two
    samples, so a deviation of either sign counts, the first sample above the second in an
    orthant or below it: the test detects that either sample lies above the other, and that
    is the sense in which the test is two-sided. The two p-values are those of the upper and
    of the lower tail of the permutation null. Their smaller one names the side of the null
    on which the observed statistic lies, `p_upper` when it lies toward the high end and
    `p_lower` when it lies toward the low end, the two samples closer together than random
    relabellings of the pooled sample make them, which is what a sample drawn from a model
    fitted to the other produces. The two-tailed p-value is `min(1, 2 min(p_upper, p_lower))`.

    With `permutations=N`, N random relabellings of the pooled sample split it again into two
    samples of the sizes n1 and n2. The p-values are `(1 + number of relabellings whose
    statistic is at least the observed one) / (1 + N)` and the same with at most. Under the
    null hypothesis the two samples come from one distribution, the pooled sample is
    exchangeable, and each is exact at every sample size (Phipson and Smyth 2010). The
    two-tailed p-value is exact in the same sense at the levels it can attain, `2 k / (1 + N)`,
    and its floor is `2 / (1 + N)`.

    With `permutations=None` the p-value is the approximation of Press et al. (2007) in two
    dimensions: the distribution of the statistic under the null hypothesis is unknown, and the
    approximation is accurate enough when N > ~20 and the p-value is below ~0.20; a larger
    p-value shows that the two samples are not significantly different and little more. In
    one dimension it is the survival function of the classic two-sided Kolmogorov-Smirnov
    statistic at the effective sample size `round(n1 n2 / (n1 + n2))`. Scaled by the square
    root of that size `D` has the Kolmogorov distribution as its null limit but lies below
    the classic statistic at finite sizes, and the finite-sample distribution of the classic
    statistic lies below its limit by a gap of the same order, so the two gaps partly
    cancel: against the exact null the p-value stays within 1.1 points of the level of the
    exact test at 0.05 from 50 + 50 points on and never rejects more than it
    (`docs/ks_theory.md` gives the measurements). It is not exact on tied data and draws
    no lower tail; the permutation p-value is exact at every size, ties included, and costs
    0.13 s with 200 relabellings at 10,000 points per sample.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of dimensions differ, a sample is
        empty or holds a value that is not finite, `permutations` is negative, not an integer
        or a boolean, `permutations` is None for a number of dimensions other than one and
        two, `n_jobs` is 0, `method` is not one of `'auto'`, `'kernel'`, `'matmul'`,
        `method='kernel'` is requested outside one, two, three and four dimensions, or any of
        `indicator_bytes`, `count_entries`, `max_block_rows` is not a positive integer (or is
        passed together with `method='kernel'`).

    References
    ----------
    Peacock, J.A. 1983, Two-Dimensional Goodness-of-Fit Testing in Astronomy, MNRAS, 202, 615-627
    Fasano, G. and Franceschini, A. 1987, A Multidimensional Version of the Kolmogorov-Smirnov Test, MNRAS, 225, 155-170
    Press, W.H. et al. 2007, Numerical Recipes, section 14.8
    Phipson, B. and Smyth, G.K. 2010, Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Drawn Randomly, Statistical Applications in Genetics and Molecular Biology, 9, Article 39

    """
    permutations = _check_optional_nonnegative_int("permutations", permutations)
    method, indicator_bytes, count_entries, max_block_rows = _check_route_options(
        method, indicator_bytes, count_entries, max_block_rows
    )
    x1, x2 = _as_samples(x1, x2)
    n1, n2 = len(x1), len(x2)
    dims = x1.shape[1]
    if permutations is None and dims not in (1, 2):
        raise ValueError(
            "the analytic p-value exists in one and two dimensions only; "
            "give a number of permutations"
        )
    route = _resolve_method(method, dims, n1 + n2, permutations)
    D, count_ge, count_le = _permutation_counts(
        x1,
        x2,
        route,
        0 if permutations is None else permutations,
        n_jobs=n_jobs,
        rng=rng,
        backend=backend,
        indicator_bytes=indicator_bytes,
        count_entries=count_entries,
        max_block_rows=max_block_rows,
    )
    if permutations is None:
        if dims == 1:
            return D, _kstwo_p_value(n1, n2, D), None
        return D, _analytic_p_value(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], D), None
    stat, p_upper, p_lower = _assemble_pvalue(D, count_ge, count_le, permutations=permutations)
    return np.float64(stat), np.float64(p_upper), np.float64(p_lower)


def _permutation_counts(  # noqa: PLR0913 - the options are those of the test
    x1: np.ndarray,
    x2: np.ndarray,
    route: str,
    permutations: int,
    *,
    n_jobs: int,
    rng: np.random.Generator | int | None,
    backend: str | None,
    indicator_bytes: int | None,
    count_entries: int | None,
    max_block_rows: int | None,
) -> tuple[np.floating, int, int]:
    """The statistic of the observed split and the numbers of relabellings whose statistic is
    at least and at most it, as whole numbers over n1 n2, over `permutations` relabellings
    (0 gives the statistic alone, with counts of 0). The two-dimensional kernel route draws its
    relabellings one at a time, and the kernels of three and four dimensions take the labels of their
    splits one row at a time; the one-dimensional kernel and the matrix-product route hold the
    labels of all the splits at once."""
    n1, n2 = len(x1), len(x2)
    dims = x1.shape[1]
    if dims == 2 and route == "kernel":
        D = avgmaxdist(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1])
        if not permutations:
            return D, 0, 0
        pooled = _sorted_pooled(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1])
        count_ge, count_le = _relabelling_counts(
            pooled, round(D * 2 * n1 * n2), permutations, n_jobs=n_jobs, rng=rng, backend=backend
        )
        return D, count_ge, count_le
    if dims == 1 and route == "kernel":
        pooled = _sorted1(x1, x2)
        labels = _sorted_labels(pooled.place, n1, permutations, rng)
        numerators = _kernel1_numerators(pooled.ranks, labels, n1, n_jobs=n_jobs, backend=backend)
    else:
        ranks = _ranks(x1, x2)
        if route == "kernel":
            rows = _label_rows(n1, n2, permutations, rng)
            if dims == 3:
                numerators = _kernel3_numerators(
                    _plan3(ranks), rows, n1, n_jobs=n_jobs, backend=backend
                )
            else:
                numerators = _kernel4_numerators(
                    _plan4(ranks), rows, n1, n_jobs=n_jobs, backend=backend
                )
        else:
            labels = _split_labels(n1, n2, permutations, rng)
            numerators = np.asarray(
                _product_numerators(
                    ranks,
                    labels.T,
                    n1,
                    n_jobs=n_jobs,
                    backend=backend,
                    indicator_bytes=indicator_bytes,
                    count_entries=count_entries,
                    max_block_rows=max_block_rows,
                ),
                dtype=np.int64,
            )
    total = numerators[0] + numerators[1]
    D = np.float64(total[0] / (2 * n1 * n2))
    return D, int(np.sum(total[1:] >= total[0])), int(np.sum(total[1:] <= total[0]))


def _relabelling_counts(
    pooled: _SortedPooled,
    observed: int,
    permutations: int,
    *,
    n_jobs: int,
    rng: np.random.Generator | int | None,
    backend: str | None,
) -> tuple[int, int]:
    """The numbers of relabellings whose numerator is at least and at most the observed one,
    for the permutation p-value of the two-dimensional kernel: every relabelling is one
    `_relabeled_numerator`, drawn from `rng` one at a time so that the jobs never hold the
    relabellings of the whole count."""
    rng = np.random.default_rng(rng)
    relabellings = (_relabellings(len(pooled.x), 1, rng)[0] for _ in range(permutations))
    with Parallel(n_jobs=n_jobs, backend=backend) as parallel:
        numerators = parallel(
            delayed(_relabeled_numerator)(pooled, relabelling) for relabelling in relabellings
        )
    numerators = np.asarray(numerators, dtype=np.int64)
    return int(np.sum(numerators >= observed)), int(np.sum(numerators <= observed))


class _SortedPooled(NamedTuple):
    """The pooled sample in the order of its x coordinate, ready for the kernel."""

    x: np.ndarray
    ranks: np.ndarray
    place: np.ndarray
    n1: int
    n2: int


def _sorted_pooled(x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray) -> _SortedPooled:
    """Sort and rank the pooled sample once for every relabelling.

    The sample is in the order of its x coordinate, `ranks` holds the dense rank of the y
    coordinate of every point and `place` maps a pooled point, counted from the first point
    of sample 1, to its position in that order. The rank is dense over the pooled sample; a
    relabelling keeps a subset of the ranks, and the kernel compares ranks only, so the gaps
    change nothing.
    """
    x = np.concatenate([x1, x2])
    rank = dense_rank(np.concatenate([y1, y2]))
    order = np.argsort(x)
    place = np.empty(len(x), dtype=np.int64)
    place[order] = np.arange(len(x))
    return _SortedPooled(x[order], rank[order], place, len(x1), len(x2))


def _relabeled_numerator(pooled: _SortedPooled, relabelling: np.ndarray) -> int:
    """The statistic of one relabelling as a whole number over n1 n2.

    The first n1 entries of the relabelling name pooled points, as in every other test of
    the package: they form the first sample, and each sample keeps the order of its x
    coordinate and the ranks of its y coordinates.
    """
    first = np.zeros(len(pooled.x), dtype=bool)
    first[pooled.place[relabelling[: pooled.n1]]] = True
    x1, x2 = pooled.x[first], pooled.x[~first]
    rank1, rank2 = pooled.ranks[first] + 1, pooled.ranks[~first] + 1
    forward = np.zeros(1, dtype=np.float64)
    backward = np.zeros(1, dtype=np.float64)
    maxdist(x1, rank1, x2, rank2, forward)
    maxdist(x2, rank2, x1, rank1, backward)
    return round((forward[0] + backward[0]) * pooled.n1 * pooled.n2)


class _SortedOne(NamedTuple):
    """The pooled sample of one dimension in the order of its coordinate: `ranks` holds the
    dense rank of every point, nondecreasing, so that a tie group is a run of equal ranks, and
    `place` maps a pooled point, counted from the first point of sample 1, to its position in
    that order."""

    ranks: np.ndarray
    place: np.ndarray


def _sorted1(x1: np.ndarray, x2: np.ndarray) -> _SortedOne:
    """Sort and rank the pooled sample of one dimension once for every relabelling."""
    x = np.concatenate([x1[:, 0], x2[:, 0]])
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    new_value = np.empty(len(x), dtype=bool)
    new_value[0] = True
    new_value[1:] = sorted_x[1:] != sorted_x[:-1]
    place = np.empty(len(x), dtype=np.intp)
    place[order] = np.arange(len(x))
    return _SortedOne(np.cumsum(new_value, dtype=np.int32) - 1, place)


def _sorted_labels(
    place: np.ndarray, n1: int, permutations: int, rng: np.random.Generator | int | None
) -> np.ndarray:
    """Row 0 is the observed split of the pooled sample of one dimension in the order of its
    coordinate, 1 for its first n1 points; the next `permutations` rows are the relabellings
    of `_split_labels`, in the same order from the same `rng`, each in that order through
    `place`: an int32 array of shape (1 + permutations, n), the layout the kernel of one
    dimension reads."""
    n = len(place)
    labels = np.zeros((1 + permutations, n), dtype=np.int32)
    labels[0, place[:n1]] = 1
    if permutations:
        relabellings = _relabellings(n, permutations, np.random.default_rng(rng))
        for row, relabelling in zip(labels[1:], relabellings):
            row[place[relabelling[:n1]]] = 1
    return labels


def _eval1(ranks: np.ndarray, labels: np.ndarray, first: int, last: int, n1: int) -> np.ndarray:
    """The statistic of the splits `labels[first:last]` as two whole numbers over n1 n2, an
    array of shape (2, last - first), from the kernel of one dimension, which reads the splits
    as the columns of `lab`: the transposed view of the block, without a copy."""
    return np.asarray(ksnd1eval(ranks, labels[first:last].T, n1), dtype=np.int64)


def _kernel1_numerators(
    ranks: np.ndarray, labels: np.ndarray, n1: int, *, n_jobs: int, backend: str | None
) -> np.ndarray:
    """The statistic of every split in `labels` as two whole numbers over n1 n2, an array of
    shape (2, splits): every split is one pass of the kernel of one dimension over its column,
    so the splits go to the kernel as one block, and with more than one job every job takes a
    contiguous range of them."""
    if n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    workers = min(effective_n_jobs(n_jobs), len(labels))
    if workers == 1:
        return _eval1(ranks, labels, 0, len(labels), n1)
    bounds = np.arange(workers + 1) * len(labels) // workers
    with Parallel(n_jobs=workers, backend=backend) as parallel:
        parts = parallel(
            delayed(_eval1)(ranks, labels, int(bounds[job]), int(bounds[job + 1]), n1)
            for job in range(workers)
        )
    return np.concatenate(parts, axis=1)


class _Comparison(NamedTuple):
    """The comparisons of a pooled sample that every split reuses.

    `ranks` holds the dense rank of every pooled point along every dimension and `labels`
    column c is 1 where the pooled point lies in the first sample of split c; `both` is the
    labels with a column of ones, which counts the points of both samples.
    """

    ranks: np.ndarray
    labels: np.ndarray
    both: np.ndarray
    n1: int

    def numerators(self, first: int, last: int, rows: int) -> np.ndarray:
        """For every split, the maxima over the origins `ranks[first:last]` of each sample
        of the terms of the statistic as whole numbers over n1 n2: an array of shape
        (2, columns). The origins are walked in blocks of `rows` that share one workspace."""
        n, dims = self.ranks.shape
        columns = self.labels.shape[1]
        rows = min(rows, last - first)
        work = _Workspace(rows, n, dims, columns)
        best = np.zeros((2, columns), dtype=np.int64)
        for start in range(first, last, rows):
            np.maximum(best, self._block(start, min(start + rows, last), work), out=best)
        return best

    def _block(self, first: int, last: int, work: _Workspace) -> np.ndarray:
        """The maxima of `numerators` over the origins `ranks[first:last]`, one block."""
        n, dims = self.ranks.shape
        columns = self.labels.shape[1]
        orthants = 2**dims
        n1 = self.n1
        rows = last - first
        own = self.labels[first:last]
        # every matrix that enters a product is a contiguous buffer of the workspace: numpy
        # 2.0 does not copy a strided view into a buffer before a matrix product, but leaves
        # it a slow loop instead
        flag = work.flag[:rows]
        for dim in range(dims):
            np.less_equal(self.ranks[:, dim], self.ranks[first:last, dim][:, None], out=flag)
            np.copyto(work.indicators[(1 << dim) - 1][:rows], flag, casting="unsafe")
        # corner[mask]: the points of each sample with a rank at most the origin's along every
        # dimension of the mask; the empty mask holds every point
        corner = work.corner[:rows]
        corner[:, 0, :] = [n1] * columns + [n]
        for mask in range(1, orthants):
            lowest = mask & -mask
            if mask != lowest:
                np.multiply(
                    work.indicators[(mask ^ lowest) - 1][:rows],
                    work.indicators[lowest - 1][:rows],
                    out=work.indicators[mask - 1][:rows],
                )
            corner[:, mask, :] = work.indicators[mask - 1][:rows] @ self.both
        # every mask without a bit loses the mask with the bit, one bit after the other, so that
        # corner[mask] becomes the count in the orthant whose low dimensions are the mask; the
        # full mask is the orthant that holds the origin itself
        folded = corner.reshape(rows, orthants, 1, columns + 1)
        for bit in range(dims):
            folded = folded.reshape(rows, -1, 2, 2**bit, columns + 1)
            folded[:, :, 0] -= folded[:, :, 1]

        # Over n1 n2, the term of an origin in an orthant is |first * n - second * n1|: the
        # absolute difference of the fractions of the two samples in that orthant. The origin
        # lies in the orthant of the full mask and is counted there, as every point on a low edge
        # of an orthant is.
        terms = work.terms[:rows]
        np.multiply(corner[:, :, :columns], n, out=terms)
        terms -= corner[:, :, columns:] * n1
        np.abs(terms, out=terms)
        best = terms.max(axis=1)
        return np.stack([(own * best).max(axis=0), ((1 - own) * best).max(axis=0)])


class _Workspace:
    """The buffers of a block of origins. Every block of a walk writes into the same ones, so
    the walk does not ask for new pages at every block: with fresh arrays instead, a statistic
    in three dimensions at 10,000 points per sample raised 1.4 million page faults."""

    def __init__(self, rows: int, n: int, dims: int, columns: int) -> None:
        orthants = 2**dims
        # indicators[mask - 1]: the points with a rank at most the origin's along every
        # dimension of `mask` (1 .. 2**dims - 1), as 0/1 float32, with no unused slots
        self.indicators = np.empty((orthants - 1, rows, n), dtype=np.float32)
        self.flag = np.empty((rows, n), dtype=bool)
        # the counts that the matrix products give as exact whole numbers, and the terms of
        # the statistic made from them, which outgrow float32
        self.corner = np.empty((rows, orthants, columns + 1), dtype=np.int64)
        self.terms = np.empty((rows, orthants, columns), dtype=np.int64)


def _block_rows(
    n: int,
    dims: int,
    columns: int,
    jobs: int,
    *,
    indicator_bytes: int | None = None,
    count_entries: int | None = None,
    max_block_rows: int | None = None,
) -> int:
    """The number of origins of a block of one of `jobs` jobs.

    By default the indicator matrices of all jobs together hold at most four times
    `_INDICATOR_ENTRIES` float32 entries and every array of orthant counts of a block at most
    `_COUNT_ENTRIES` entries. `indicator_bytes` overrides the total indicator byte budget across
    all jobs (and scales the count-entry limit proportionally unless `count_entries` is given);
    `max_block_rows` caps the rows per block directly.
    """
    orthants = 2**dims
    if indicator_bytes is None:
        entries = _INDICATOR_ENTRIES // max(1, -(-jobs // 4))
        counts = _COUNT_ENTRIES if count_entries is None else count_entries
    else:
        entries = max(1, (indicator_bytes // 4) // jobs)
        if count_entries is None:
            counts = max(1, round(_COUNT_ENTRIES * entries / _INDICATOR_ENTRIES))
        else:
            counts = count_entries
    rows = max(
        1,
        min(
            entries // (n * (orthants - 1)),
            counts // (orthants * (columns + 1)),
        ),
    )
    if max_block_rows is not None:
        rows = min(rows, max_block_rows)
    return rows


def _product_numerators(
    ranks: np.ndarray,
    labels: np.ndarray,
    n1: int,
    *,
    n_jobs: int,
    backend: str | None,
    indicator_bytes: int | None = None,
    count_entries: int | None = None,
    max_block_rows: int | None = None,
) -> np.ndarray:
    """The statistic of every split in `labels` as whole numbers over n1 n2, in the two maxima
    that `avgmaxdist` averages: an array of shape (2, columns). The origins are walked in
    blocks, every job over a contiguous range of origins."""
    n = len(ranks)
    # the counts are whole numbers below 2^24, exact in float32
    both = np.concatenate([labels, np.ones((n, 1), dtype=np.int64)], axis=1).astype(np.float32)
    comparison = _Comparison(ranks, labels, both, n1)
    if n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    # a negative count leaves CPUs idle as joblib reads it: -1 takes them all, -2 all but one
    workers = min(effective_n_jobs(n_jobs), n)
    rows = _block_rows(
        n,
        ranks.shape[1],
        labels.shape[1],
        workers,
        indicator_bytes=indicator_bytes,
        count_entries=count_entries,
        max_block_rows=max_block_rows,
    )
    if workers == 1:
        return comparison.numerators(0, n, rows)
    bounds = np.arange(workers + 1) * n // workers
    with Parallel(n_jobs=workers, backend=backend) as parallel:
        parts = parallel(
            delayed(comparison.numerators)(int(bounds[job]), int(bounds[job + 1]), rows)
            for job in range(workers)
        )
    return np.max(np.asarray(parts), axis=0)


def avgmaxdist(x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray) -> np.floating:
    D1 = maxdist_wrapper(x1, y1, x2, y2)
    D2 = maxdist_wrapper(x2, y2, x1, y1)
    return (D1 + D2) / 2


def maxdist_wrapper(x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray) -> np.floating:
    # The kernel counts a group of equal x coordinates as a whole, so the order of tied points,
    # which differs between sort algorithms and CPUs, does not reach the statistic.
    order1, order2 = np.argsort(x1), np.argsort(x2)
    # The dense ranks of the y coordinates over both samples: two coordinates are equal exactly
    # when they have the same rank.
    rank = dense_rank(np.concatenate([y1, y2]))
    rank1, rank2 = rank[: len(x1)], rank[len(x1) :]
    D_max = np.zeros(1, dtype=np.float64)
    maxdist(x1[order1], rank1[order1] + 1, x2[order2], rank2[order2] + 1, D_max)
    return D_max[0]


def dense_rank(values: np.ndarray) -> np.ndarray:
    """Dense rank of each value among the distinct values: 0 for the smallest, equal values share a rank."""
    order = np.argsort(values)
    sorted_values = values[order]
    # new_value[i] is True where the i-th smallest value differs from the one before it
    new_value = np.empty(len(values), dtype=bool)
    new_value[0] = True
    new_value[1:] = sorted_values[1:] != sorted_values[:-1]
    rank = np.empty(len(values), dtype=np.int32)
    rank[order] = np.cumsum(new_value, dtype=np.int32) - 1
    return rank


def _analytic_p_value(
    x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray, D: np.floating
) -> np.floating:
    """The analytic approximation of Press et al. (2007), section 14.8, of the p-value of the
    two-dimensional statistic `D`."""
    n1, n2 = len(x1), len(x2)
    sqen = np.sqrt(n1 * n2 / (n1 + n2))
    r1 = np.corrcoef(x1, y1)[0, 1]
    r2 = np.corrcoef(x2, y2)[0, 1]
    r = np.sqrt(1 - 0.5 * (r1**2 + r2**2))
    d = D * sqen / (1 + r * (0.25 - 0.75 / sqen))
    return kstwobign.sf(d)


def _kstwo_p_value(n1: int, n2: int, D: np.floating) -> np.floating:
    """The analytic p-value of the one-dimensional statistic `D`: the survival function of the
    classic two-sided Kolmogorov-Smirnov statistic of a sample of the effective size
    `round(n1 n2 / (n1 + n2))`, as `scipy.stats.kstwo` evaluates it.

    `D` has the Kolmogorov distribution as its null limit, scaled by `sqrt(n1 n2 / (n1 + n2))`,
    and lies below the classic statistic at finite sizes, by a gap that shrinks as
    `n^(-1/2)` in scaled units; the finite-sample distribution of the classic statistic lies
    below its own limit by a gap of the same order, so the two partly cancel. Measured on
    `10^6` null relabellings, the mean error of this p-value against the exact null is 1.9 to
    3.5 times smaller than the limit's on the upper tail at every size from 50 + 50 to
    1,000 + 1,000 points, and it never rejects more than the exact test (`docs/ks_theory.md`).
    """
    # 1 + 1 point gives an effective size of 0.5, which rounds to 0: kstwo needs one point
    n_eff = max(1, round(n1 * n2 / (n1 + n2)))
    return kstwo.sf(D, n_eff)


def _as_samples(x1: ArrayLike, x2: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The two samples as arrays of points, checked: two-dimensional with one column per
    dimension, the same number of dimensions, non-empty and finite."""
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError(
            f"samples must be two-dimensional arrays of shape (n, d), not {x1.shape} and {x2.shape}"
        )
    if x1.shape[1] != x2.shape[1]:
        raise ValueError(
            f"samples must have the same number of dimensions, not {x1.shape[1]} and {x2.shape[1]}"
        )
    if len(x1) == 0 or len(x2) == 0:
        raise ValueError("both samples must be non-empty")
    if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(x2))):
        raise ValueError("Input contains NaN or Inf")
    return x1, x2


def _ranks(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """The dense rank of every pooled point along every dimension, (n1 + n2, d): only the
    ranks along each axis enter the statistic, so the coordinates are compared as ranks."""
    pooled = np.concatenate([x1, x2], axis=0)
    return np.column_stack([dense_rank(pooled[:, dim]) for dim in range(pooled.shape[1])])


def _split_labels(
    n1: int, n2: int, permutations: int | None, rng: np.random.Generator | int | None
) -> np.ndarray:
    """Row 0 is the observed split of the pooled sample, 1 for its first n1 points; the
    next `permutations` rows are random relabellings with n1 ones each: shape
    (1 + permutations, n1 + n2), the layout the matrix-product route multiplies with.

    A relabelling is one row of `_relabellings`, whose first n1 entries name the pooled
    points of the first sample, counted from the first point of the first sample given;
    `_label_rows` yields the same rows one at a time for the kernels of three and four
    dimensions, and the two-dimensional kernel route draws its relabellings from the same
    function, in the same order.
    """
    observed = np.zeros((1, n1 + n2), dtype=np.int64)
    observed[0, :n1] = 1
    if not permutations:
        return observed
    relabellings = _relabellings(n1 + n2, permutations, np.random.default_rng(rng))
    masks = np.zeros((permutations, n1 + n2), dtype=np.int64)
    masks[np.arange(permutations)[:, None], relabellings[:, :n1]] = 1
    return np.concatenate([observed, masks])


def _label_rows(
    n1: int, n2: int, permutations: int | None, rng: np.random.Generator | int | None
) -> Iterator[np.ndarray]:
    """The rows of `_split_labels` one at a time, as int32 arrays, so that the jobs of the
    kernels of three and four dimensions never hold the labels of the whole count: the
    observed split first, then every relabelling drawn from `rng` as it is reached, in the
    order of the whole block."""
    n = n1 + n2
    observed = np.zeros(n, dtype=np.int32)
    observed[:n1] = 1
    yield observed
    rng = np.random.default_rng(rng)
    for _ in range(permutations or 0):
        row = np.zeros(n, dtype=np.int32)
        row[_relabellings(n, 1, rng)[0][:n1]] = 1
        yield row


def _int32_rows(labels: np.ndarray | Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """The rows of `labels` as int32 arrays: a 2-D array is converted once, an iterable of rows
    (`_label_rows`) yields them one at a time."""
    if isinstance(labels, np.ndarray):
        return iter(np.asarray(labels, dtype=np.int32))
    return (np.asarray(row, dtype=np.int32) for row in labels)


class _Plan3(NamedTuple):
    """The comparisons of a pooled sample of three dimensions, laid out for the kernel of
    `maxdist.ksnd3eval`. `op`, `ze` and `pe` are the levels of the divide and conquer: for
    every event of a level, whether the left half of its block inserts it (1) or its right
    half queries it (2), its z rank and its point. `x_order`, `y_order` and `z_order` hold
    the events in the order of the sweeps along x, y and z: the point of an event, its kind
    (0 an insertion, 1 a query) and the rank of the second dimension of the sweep.
    `totals` holds the corner counts of the whole pooled sample."""

    op: np.ndarray
    ze: np.ndarray
    pe: np.ndarray
    x_order: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    y_order: tuple[np.ndarray, np.ndarray, np.ndarray]
    z_order: tuple[np.ndarray, np.ndarray]
    my: int
    mz: int
    totals: np.ndarray


def _plan3(ranks: np.ndarray) -> _Plan3:
    """Sort the pooled sample once for every relabelling, in three dimensions.

    The dense ranks of the three dimensions are 1-based. Every point has two events, its
    insertion and its query, and an insertion comes before every query of the same rank.
    The sweep along x is cut in blocks at every level of the divide and conquer, and the
    events of a block are in the order of y: the insertions of its left half serve the
    queries of its right half, so every pair of an insertion and a later query meets at
    exactly one level.
    """
    n = len(ranks)
    x, y, z = (ranks[:, dim].astype(np.int64) + 1 for dim in range(3))
    point = np.concatenate([np.arange(n), np.arange(n)])
    kind = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])

    def events(order: np.ndarray, *second: np.ndarray) -> tuple[np.ndarray, ...]:
        """The events in the order `order` as the kernel reads them: their points, 1-based,
        their kinds and the ranks of the second dimensions `second`."""
        points = point[order]
        return (
            (points + 1).astype(np.int32),
            kind[order].astype(np.int32),
            *(value[points].astype(np.int32) for value in second),
        )

    sweep = np.argsort(2 * x[point] + kind, kind="stable")
    x_order = events(sweep, y, z)
    y_order = events(np.argsort(2 * y[point] + kind, kind="stable"), z)
    z_order = events(np.argsort(2 * z[point] + kind, kind="stable"))
    levels = (2 * n - 1).bit_length()
    position = np.arange(2 * n)
    point_sweep, kind_sweep = point[sweep], kind[sweep]
    z_sweep = z[point_sweep]
    # the key of a level is the block of an event, then its y rank and its kind, in one integer
    y_key = 2 * y[point_sweep] + kind_sweep
    stride = 2 * int(y.max()) + 2
    op = np.empty((levels, 2 * n), dtype=np.int32)
    ze = np.empty_like(op)
    pe = np.empty_like(op)
    for level in range(1, levels + 1):
        half = 2 ** (level - 1)
        merged = np.argsort((position >> level) * stride + y_key, kind="stable")
        left = merged % (2 * half) < half
        op[level - 1] = np.where(left & (kind_sweep[merged] == 0), 1, 0)
        op[level - 1, ~left & (kind_sweep[merged] == 1)] = 2
        ze[level - 1] = z_sweep[merged]
        pe[level - 1] = point_sweep[merged] + 1
    plan = _Plan3(
        op.T,
        ze.T,
        pe.T,
        x_order,
        y_order,
        z_order,
        int(y.max()),
        int(z.max()),
        np.empty((n, 7), dtype=np.int32),
    )
    corners = ksnd3count(
        plan.op,
        plan.ze,
        plan.pe,
        *x_order,
        *y_order,
        *z_order,
        np.ones(n, dtype=np.int32),
        plan.my,
        plan.mz,
    )
    totals = np.stack([corners[0], corners[1], corners[3], corners[2], *corners[4:]], axis=1)
    return plan._replace(totals=np.asfortranarray(totals))


def _eval3(plan: _Plan3, lab: np.ndarray, n1: int) -> tuple[int, int]:
    """The statistic of one split as two whole numbers over n1 n2: the maxima over the origins of
    the first and of the second sample. `lab` is 1 at the n1 points of the first sample."""
    numerators = ksnd3eval(
        plan.op,
        plan.ze,
        plan.pe,
        *plan.x_order,
        *plan.y_order,
        *plan.z_order,
        lab,
        n1,
        plan.my,
        plan.mz,
        plan.totals,
    )
    return int(numerators[0]), int(numerators[1])


def _kernel3_numerators(
    plan: _Plan3, labels: np.ndarray, n1: int, *, n_jobs: int, backend: str | None
) -> np.ndarray:
    """The statistic of every split in `labels` as two whole numbers over n1 n2, an array of
    shape (2, splits). `labels` is an array of the rows or an iterable that yields them one
    at a time (`_label_rows`). Every split is one evaluation of the plan; with more than one
    job the jobs share the plan, which they only read."""
    if n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    rows = _int32_rows(labels)
    if n_jobs == 1:
        return np.asarray([_eval3(plan, row, n1) for row in rows], dtype=np.int64).T
    with Parallel(n_jobs=n_jobs, backend=backend) as parallel:
        parts = parallel(delayed(_eval3)(plan, row, n1) for row in rows)
    return np.asarray(parts, dtype=np.int64).T


class _Plan4(NamedTuple):
    """The comparisons of a pooled sample of four dimensions, laid out for `maxdist.ksnd4eval`.

    `xy_stream`, `xz_stream`, `yz_stream` and `stream4` are packed divide-and-conquer event
    streams (`-p` insert, `+p` query, `0` clear tree) with their Fenwick rank arrays; the four
    `*_order` tuples hold the linear sweeps along x, y, z and w; `totals` holds the 15 corner
    counts of the whole pooled sample in Fortran column order."""

    xy_stream: tuple[np.ndarray, np.ndarray, np.ndarray]
    xz_stream: tuple[np.ndarray, np.ndarray]
    yz_stream: tuple[np.ndarray, np.ndarray]
    stream4: tuple[np.ndarray, np.ndarray]
    x_order: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    y_order: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    z_order: tuple[np.ndarray, np.ndarray, np.ndarray]
    w_order: tuple[np.ndarray, np.ndarray]
    my: int
    mz: int
    mw: int
    totals: np.ndarray


def _filter_active_blocks(
    block_id: np.ndarray, role: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Keep only blocks (given as a non-decreasing `block_id` array) that hold both at least
    one insert (`role == 0`) and at least one query (`role == 1`).

    Returns `(keep_mask, compact_block_id, block_counts)` for the surviving events, or None
    when no block survives."""
    if len(block_id) == 0:
        return None
    is_new = np.empty(len(block_id), dtype=bool)
    is_new[0] = True
    is_new[1:] = block_id[1:] != block_id[:-1]
    ib = np.cumsum(is_new) - 1
    n_ib = int(ib[-1]) + 1
    has_ins = np.bincount(ib, weights=(role == 0), minlength=n_ib) > 0
    has_qry = np.bincount(ib, weights=(role == 1), minlength=n_ib) > 0
    keep_blk = has_ins & has_qry
    if not np.any(keep_blk):
        return None
    keep = keep_blk[ib]
    counts = np.bincount(ib[keep], minlength=n_ib)[keep_blk]
    ib_k = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    return keep, ib_k, counts


def _pack_cdq_blocks(
    block_id: np.ndarray,
    sort_rank: np.ndarray,
    role: np.ndarray,
    point_1based: np.ndarray,
    *extra_ranks: np.ndarray,
) -> tuple[np.ndarray, ...] | None:
    """Pack active divide-and-conquer blocks into signed-point streams ending each block with 0."""
    filtered = _filter_active_blocks(block_id, role)
    if filtered is None:
        return None
    keep, ib_k, counts = filtered
    rk = sort_rank[keep]
    ro = role[keep]
    pt = point_1based[keep]
    stride = 2 * int(rk.max()) + 2
    order = np.argsort(ib_k * stride + 2 * rk + ro, kind="stable")
    total_len = len(order) + len(counts)
    slot = np.arange(len(order)) + ib_k
    p_out = np.zeros(total_len, dtype=np.int32)
    p_out[slot] = np.where(ro[order] == 0, -pt[order], pt[order])
    extras = []
    for arr in extra_ranks:
        ex = np.zeros(total_len, dtype=np.int32)
        ex[slot] = arr[keep][order]
        extras.append(ex)
    return (p_out, *extras)


def _concat_streams(chunks: list[tuple[np.ndarray, ...]], width: int) -> tuple[np.ndarray, ...]:
    """Concatenate packed stream chunks, or return 1-element zero sentinels when empty."""
    if not chunks:
        return tuple(np.zeros(1, dtype=np.int32) for _ in range(width))
    return tuple(np.concatenate([c[i] for c in chunks]) for i in range(width))


def _cdq3_stream(
    sweep_pt: np.ndarray,
    sweep_kind: np.ndarray,
    merge_rank: np.ndarray,
    *tree_ranks: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Build one packed 3-D divide-and-conquer stream from a coordinate sweep."""
    nn = len(sweep_pt)
    levels = (nn - 1).bit_length()
    pos = np.arange(nn, dtype=np.int64)
    pt1 = (sweep_pt + 1).astype(np.int32)
    m_sweep = merge_rank[sweep_pt]
    t_sweeps = [r[sweep_pt] for r in tree_ranks]
    chunks: list[tuple[np.ndarray, ...]] = []
    for level in range(1, levels + 1):
        left = ((pos >> (level - 1)) & 1) == 0
        active = (left & (sweep_kind == 0)) | (~left & (sweep_kind == 1))
        packed = _pack_cdq_blocks(
            (pos >> level)[active],
            m_sweep[active],
            sweep_kind[active],
            pt1[active],
            *(t[active] for t in t_sweeps),
        )
        if packed is not None:
            chunks.append(packed)
    return _concat_streams(chunks, 1 + len(tree_ranks))


def _cdq4_stream(
    sweep_pt: np.ndarray,
    sweep_kind: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the packed nested two-level divide-and-conquer stream for the 4-D corner."""
    nn = len(sweep_pt)
    levels = (nn - 1).bit_length()
    pos = np.arange(nn, dtype=np.int64)
    pt1 = (sweep_pt + 1).astype(np.int32)
    y_s, z_s, w_s = y[sweep_pt], z[sweep_pt], w[sweep_pt]
    stride_y = 2 * int(y.max()) + 2
    chunks: list[tuple[np.ndarray, ...]] = []
    for k1 in range(1, levels + 1):
        left1 = ((pos >> (k1 - 1)) & 1) == 0
        act1 = (left1 & (sweep_kind == 0)) | (~left1 & (sweep_kind == 1))
        ro1_raw = sweep_kind[act1]
        filtered = _filter_active_blocks((pos >> k1)[act1], ro1_raw)
        if filtered is None:
            continue
        keep1, ob_id, ob_counts = filtered
        y1 = y_s[act1][keep1]
        z1 = z_s[act1][keep1]
        w1 = w_s[act1][keep1]
        pt1_k = pt1[act1][keep1]
        ro1 = ro1_raw[keep1]
        order1 = np.argsort(ob_id * stride_y + 2 * y1 + ro1, kind="stable")
        z1, w1, pt1_k, ro1 = z1[order1], w1[order1], pt1_k[order1], ro1[order1]
        starts = np.empty(len(ob_counts), dtype=np.int64)
        starts[0] = 0
        starts[1:] = np.cumsum(ob_counts[:-1])
        inner_pos = np.arange(len(ob_id), dtype=np.int64) - np.repeat(starts, ob_counts)
        max_len = int(ob_counts.max())
        nlev2 = (max_len - 1).bit_length()
        for k2 in range(1, nlev2 + 1):
            left2 = ((inner_pos >> (k2 - 1)) & 1) == 0
            act2 = (left2 & (ro1 == 0)) | (~left2 & (ro1 == 1))
            if not np.any(act2):
                continue
            stride_ib = (max_len >> k2) + 1
            ib_key = ob_id[act2] * stride_ib + (inner_pos[act2] >> k2)
            packed = _pack_cdq_blocks(ib_key, z1[act2], ro1[act2], pt1_k[act2], w1[act2])
            if packed is not None:
                chunks.append(packed)
    p4, w4 = _concat_streams(chunks, 2)
    return p4, w4


def _plan4(ranks: np.ndarray) -> _Plan4:
    """Sort the pooled sample once for every relabelling, in four dimensions."""
    n = len(ranks)
    x, y, z, w = (ranks[:, dim].astype(np.int64) + 1 for dim in range(4))
    point = np.concatenate([np.arange(n), np.arange(n)])
    kind = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])

    def events(order: np.ndarray, *second: np.ndarray) -> tuple[np.ndarray, ...]:
        points = point[order]
        return (
            (points + 1).astype(np.int32),
            kind[order].astype(np.int32),
            *(value[points].astype(np.int32) for value in second),
        )

    sweep_x = np.argsort(2 * x[point] + kind, kind="stable")
    sweep_y = np.argsort(2 * y[point] + kind, kind="stable")
    sweep_z = np.argsort(2 * z[point] + kind, kind="stable")
    sweep_w = np.argsort(2 * w[point] + kind, kind="stable")
    x_order = events(sweep_x, y, z, w)
    y_order = events(sweep_y, z, w)
    z_order = events(sweep_z, w)
    w_order = events(sweep_w)

    pt_x, kind_x = point[sweep_x], kind[sweep_x]
    pt_y, kind_y = point[sweep_y], kind[sweep_y]
    xy_stream = _cdq3_stream(pt_x, kind_x, y, z, w)
    xz_stream = _cdq3_stream(pt_x, kind_x, z, w)
    yz_stream = _cdq3_stream(pt_y, kind_y, z, w)
    stream4 = _cdq4_stream(pt_x, kind_x, y, z, w)

    my, mz, mw = int(y.max()), int(z.max()), int(w.max())
    totals = ksnd4count(
        *xy_stream,
        *xz_stream,
        *yz_stream,
        *stream4,
        *x_order,
        *y_order,
        *z_order,
        *w_order,
        np.ones(n, dtype=np.int32),
        my,
        mz,
        mw,
    )
    return _Plan4(
        xy_stream,
        xz_stream,
        yz_stream,
        stream4,
        x_order,
        y_order,
        z_order,
        w_order,
        my,
        mz,
        mw,
        np.asfortranarray(totals),
    )


def _eval4(plan: _Plan4, lab: np.ndarray, n1: int) -> tuple[int, int]:
    """The statistic of one 4-D split as two whole numbers over n1 n2."""
    numerators = ksnd4eval(
        *plan.xy_stream,
        *plan.xz_stream,
        *plan.yz_stream,
        *plan.stream4,
        *plan.x_order,
        *plan.y_order,
        *plan.z_order,
        *plan.w_order,
        lab,
        n1,
        plan.my,
        plan.mz,
        plan.mw,
        plan.totals,
    )
    return int(numerators[0]), int(numerators[1])


def _kernel4_numerators(
    plan: _Plan4, labels: np.ndarray, n1: int, *, n_jobs: int, backend: str | None
) -> np.ndarray:
    """The statistic of every 4-D split in `labels` as two whole numbers over n1 n2, from an
    array of rows or an iterable that yields them one at a time (`_label_rows`)."""
    if n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    rows = _int32_rows(labels)
    if n_jobs == 1:
        return np.asarray([_eval4(plan, row, n1) for row in rows], dtype=np.int64).T
    with Parallel(n_jobs=n_jobs, backend=backend) as parallel:
        parts = parallel(delayed(_eval4)(plan, row, n1) for row in rows)
    return np.asarray(parts, dtype=np.int64).T
