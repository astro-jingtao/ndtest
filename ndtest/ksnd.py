# original version from https://github.com/syrte/ndtest
"""Two-dimensional two-sample Kolmogorov-Smirnov test with a Fortran kernel."""

from __future__ import annotations

from typing import NamedTuple

from joblib import Parallel, delayed
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import kstwobign

from ndtest.maxdist import maxdist

__all__ = ["ks2d2s"]


def ks2d2s(
    x1: ArrayLike,
    y1: ArrayLike,
    x2: ArrayLike,
    y2: ArrayLike,
    *,
    nboot: int | None = None,
    n_jobs: int = 1,
    rng: np.random.Generator | int | None = None,
    backend: str | None = "threading",
) -> tuple[np.floating, np.floating]:
    """Two-dimensional Kolmogorov-Smirnov test on two samples.
    Parameters
    ----------
    x1, y1 : array_like, shape (n1,)
        Data of sample 1.
    x2, y2 : array_like, shape (n2,)
        Data of sample 2. The two samples may have different sizes.
    nboot : None or int
        Number of random relabellings of the pooled sample that estimate the p-value; a large number is expected.
        The p-value is a multiple of 1 / (nboot + 1) and is never 0.
        If None, an analytic approximation of the p-value is used.
    n_jobs : int, optional
        The number of jobs used for the permutation p-value. If -1, all CPUs are used.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator for the relabellings. When `rng` is None, a new `numpy.random.Generator` is created using entropy from the operating system. Types other than `numpy.random.Generator` are passed to `numpy.random.default_rng` to instantiate a `Generator`.
    backend : str, optional
        The joblib backend that runs the relabellings when `n_jobs` is not 1. The default `"threading"` runs them in threads of the calling process, which start no worker processes; the Fortran kernel and the sorting release the GIL, so the threads run at the same time. None leaves the choice to joblib, so a `joblib.parallel_backend` context of the caller applies.

    Returns
    -------
    D : float
        KS statistic.
    p : float
        Two-tailed p-value.

    Notes
    -----
    This is the two-sided K-S test. Small p-values mean that the two samples are significantly different.
    With `nboot=None` the p-value is an approximation, as the analytic distribution of the statistic is unknown. The approximation
    is accurate enough when N > ~20 and p-value < ~0.20 or so. When p-value > 0.20, the value may not be accurate,
    but it certainly implies that the two samples are not significantly different. (cf. Press 2007)

    With `nboot=N`, N random relabellings of the pooled sample split it again into two samples of the sizes n1 and n2.
    The p-value is `(1 + number of relabellings whose statistic is at least the observed one) / (1 + nboot)`. Under the null
    hypothesis the two samples come from one distribution, the pooled sample is exchangeable, and the test is exact
    at every sample size (Phipson and Smyth 2010).

    References
    ----------
    Peacock, J.A. 1983, Two-Dimensional Goodness-of-Fit Testing in Astronomy, MNRAS, 202, 615-627
    Fasano, G. and Franceschini, A. 1987, A Multidimensional Version of the Kolmogorov-Smirnov Test, MNRAS, 225, 155-170
    Press, W.H. et al. 2007, Numerical Recipes, section 14.8
    Phipson, B. and Smyth, G.K. 2010, Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Drawn Randomly, Statistical Applications in Genetics and Molecular Biology, 9, Article 39

    """
    x1 = np.asarray(x1)
    y1 = np.asarray(y1)
    x2 = np.asarray(x2)
    y2 = np.asarray(y2)

    assert len(x1) == len(y1)
    assert len(x2) == len(y2)
    n1, n2 = len(x1), len(x2)
    D = avgmaxdist(x1, y1, x2, y2)

    if nboot is None:
        p = _analytic_p_value(x1, y1, x2, y2, D)
    else:
        rng = np.random.default_rng(rng)
        # the statistic is a whole number over 2 n1 n2; comparing those numerators keeps a tie with
        # the observed statistic a tie in float64
        observed = round(D * 2 * n1 * n2)
        pooled = _sorted_pooled(x1, y1, x2, y2)
        relabellings = (rng.permutation(n1 + n2) for _ in range(nboot))
        with Parallel(n_jobs=n_jobs, backend=backend) as parallel:
            numerators = parallel(
                delayed(_relabeled_numerator)(pooled, n1, n2, relabelling)
                for relabelling in relabellings
            )
        count = np.sum(np.asarray(numerators, dtype=np.int64) >= observed)
        p = (1 + count) / (1 + nboot)

    return D, p


class _SortedPooled(NamedTuple):
    """The pooled sample in the order of its x coordinate, ready for the kernel."""

    x: np.ndarray
    ranks: np.ndarray
    place: np.ndarray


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
    return _SortedPooled(x[order], rank[order], place)


def _relabeled_numerator(pooled: _SortedPooled, n1: int, n2: int, relabelling: np.ndarray) -> int:
    """The statistic of one relabelling as a whole number over n1 n2.

    The first n1 entries of the relabelling name pooled points, as in every other test of
    the package: they form the first sample, and each sample keeps the order of its x
    coordinate and the ranks of its y coordinates.
    """
    first = np.zeros(len(pooled.x), dtype=bool)
    first[pooled.place[relabelling[:n1]]] = True
    x1, x2 = pooled.x[first], pooled.x[~first]
    rank1, rank2 = pooled.ranks[first] + 1, pooled.ranks[~first] + 1
    forward = np.zeros(1, dtype=np.float64)
    backward = np.zeros(1, dtype=np.float64)
    maxdist(x1, rank1, x2, rank2, forward)
    maxdist(x2, rank2, x1, rank1, backward)
    return round((forward[0] + backward[0]) * n1 * n2)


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
    next `permutations` rows are random relabellings with n1 ones each: shape (1 + permutations, n1 + n2).

    A relabelling is one `rng.permutation(n1 + n2)` whose first n1 entries form the first
    sample, the relabelling `ks2d2s` draws from the same generator.
    """
    observed = np.zeros((1, n1 + n2), dtype=np.int64)
    observed[0, :n1] = 1
    if not permutations:
        return observed
    rng = np.random.default_rng(rng)
    relabellings = np.stack([rng.permutation(n1 + n2) for _ in range(permutations)])
    masks = np.zeros((permutations, n1 + n2), dtype=np.int64)
    masks[np.arange(permutations)[:, None], relabellings[:, :n1]] = 1
    return np.concatenate([observed, masks])
