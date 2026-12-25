"""Energy-distance comparison of two samples of any number of dimensions, with numpy.

- :func:`energynd2s` is the two-sample test on the energy distance: a permutation test
  by default, or the p-value of the closed-form null without relabellings;
  :func:`energy_distance` is the statistic alone.
- :func:`energy_null` is the closed-form permutation null of the statistic: its exact mean
  and standard deviation over the relabellings, and a p-value without a floor.
- :func:`is_unit_variance` tells the `"unit_variance"` preset of `scale` from a vector.

:func:`ndtest.energy_jax.energynd2s_jax` runs the test on a jax device;
:func:`ndtest.permutation.permutation_resolution` states what a number of relabellings can
decide.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from joblib import Parallel, delayed
import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist
from scipy.stats import chi2

from ndtest.permutation import (
    _assemble_pvalue,
    _check_optional_nonnegative_int,
    _check_optional_positive_int,
    _check_positive_int,
    _relabellings,
)

__all__ = [
    "EnergyNull",
    "energy_distance",
    "energy_null",
    "energynd2s",
    "is_unit_variance",
]

# One block of permutations materializes three (block, n) arrays (the
# permutation indices, the membership masks and the masks @ d product); the
# block size keeps them together within this budget.
_PERM_BLOCK_BYTES = 2**28

# The preset of `scale` that divides every feature by the standard deviation of the pooled
# sample.
UNIT_VARIANCE = "unit_variance"

NULL_LAWS = ("rank_one", "three_moment", "quadratic")
DEFAULT_NULL_LAW = "three_moment"

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)
# The product of the panels and the terms that one quadratic-form p-value may integrate
_QF_WORK = 20_000_000
# Byte budget for the (panels, nodes, terms) float64 tensor of one chunk of Imhof's inversion,
# whose grid of (panels, nodes) nodes is built per chunk as well: 16 MiB holds 2^21 float64
# entries, enough for a chunk of 2^21 / (16 * n_terms) panels
_INVERSION_BYTES = 2**24

# A relabelled statistic within this fraction of the mean of the pooled distance matrix of
# the observed statistic is a tie and counts in both tails: the two are sums of the same
# distances in different orders, so a tie differs from the observed statistic by a rounding
_R_TOL = 1e-8


def _as_energy_samples(x1: ArrayLike, x2: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert two energy-test samples to 2D float64 arrays."""
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError(f"x1 and x2 must be 2D (N, D), not {x1.shape} and {x2.shape}")
    if x1.shape[1:] != x2.shape[1:]:
        raise ValueError(
            f"x1 and x2 must have the same feature shape, not {x1.shape} and {x2.shape}"
        )
    if len(x1) == 0 or len(x2) == 0:
        raise ValueError("both samples must be non-empty")
    if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(x2))):
        raise ValueError("Input contains NaN or Inf")
    return x1, x2


def energy_distance(x1: ArrayLike, x2: ArrayLike) -> float:
    """V-statistic energy distance ``2 E||x - y|| - E||x - x'|| - E||y - y'||`` between two
    samples ``x1`` of shape ``(N, D)`` and ``x2`` of shape ``(M, D)``.

    The expectations are the means of the Euclidean distances over all pairs, the pairs of a
    point with itself included. The statistic is 0 for two identical samples and grows with
    the difference of the two distributions.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the two samples have different numbers of
        features, a sample is empty, or a sample holds a value that is not finite: a NaN
        or an Inf in a coordinate makes every distance that touches it meaningless.
    """
    x1, x2 = _as_energy_samples(x1, x2)
    z = np.concatenate((x1, x2), axis=0)
    d = cdist(z, z)
    nx = len(x1)
    ny = len(x2)
    e_xx = d[:nx, :nx].sum() / nx**2
    e_yy = d[nx:, nx:].sum() / ny**2
    e_xy = d[:nx, nx:].sum() / (nx * ny)
    return float(2 * e_xy - e_xx - e_yy)


def _energy_from_block_sums(
    s_xx: np.ndarray, s_yy: np.ndarray, s_xy: np.ndarray, nx: int, ny: int
) -> np.ndarray | np.float64:
    """Energy distance(s) from the within- and cross-block distance sums."""
    return 2 * s_xy / (nx * ny) - s_xx / nx**2 - s_yy / ny**2


def _masked_energy_stats(d: np.ndarray, nx: int, masks: np.ndarray) -> np.ndarray:
    """Energy distance of every membership mask row, via the mask quadratic form.

    ``masks`` has shape ``(P, n_all)``; row ``p`` is 1 where the pooled point
    joins the first sample (``nx`` ones). The three block sums of a row ``a``
    are ``a @ d @ a``, ``a @ d @ (1 - a)`` and the remainder of ``d.sum()``,
    so all rows cost one ``masks @ d`` matmul instead of a re-indexing of
    ``d`` per permutation. Returns shape ``(P,)``.
    """
    n_all = d.shape[0]
    left = masks @ d
    s_xx = np.einsum("ij,ij->i", left, masks)
    s_xy = np.einsum("ij,ij->i", left, 1.0 - masks)
    s_yy = d.sum() - s_xx - 2 * s_xy
    return _energy_from_block_sums(s_xx, s_yy, s_xy, nx, n_all - nx)


def _perm_block_size(n_all: int, block_bytes: int = _PERM_BLOCK_BYTES) -> int:
    """Number of relabellings per block in :func:`_permuted_energy_stats`."""
    return max(1, block_bytes // (3 * 8 * n_all))


def _permuted_energy_stats(
    d: np.ndarray,
    nx: int,
    permutations: int,
    rng: np.random.Generator,
    *,
    block_bytes: int = _PERM_BLOCK_BYTES,
) -> np.ndarray:
    """Energy distances of ``permutations`` random splits of the pooled sample.

    Each split is a random relabelling of the pooled sample into samples of
    the sizes ``nx`` and ``n_all - nx``; the relabellings are evaluated a
    block at a time so the ``(block, n_all)`` indices, masks and ``masks @ d``
    product stay within ``block_bytes``.
    """
    n_all = d.shape[0]
    block = _perm_block_size(n_all, block_bytes)
    stats = np.empty(permutations)
    for start in range(0, permutations, block):
        size = min(block, permutations - start)
        masks = np.zeros((size, n_all))
        masks[np.arange(size)[:, None], _relabellings(n_all, size, rng)[:, :nx]] = 1.0
        stats[start : start + size] = _masked_energy_stats(d, nx, masks)
    return stats


def _row_slabs(n: int, batch_size: int) -> list[tuple[int, int]]:
    """Return ``(first, last)`` row bounds partitioning ``n`` points into slabs of at most
    ``batch_size`` rows."""
    return [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]


def _slab_block_sums(
    d_ij: np.ndarray, first: int, last: int, nx: int
) -> tuple[float, float, float]:
    """Contributions of distance-matrix rows ``[first, last)`` to ``(s_xx, s_yy, s_xy)``."""
    s_xx = s_yy = s_xy = 0.0
    if first < nx:
        rows_x = min(last, nx) - first
        s_xx = float(d_ij[:rows_x, :nx].sum())
        s_xy = float(d_ij[:rows_x, nx:].sum())
    if last > nx:
        s_yy = float(d_ij[max(0, nx - first) :, nx:].sum())
    return s_xx, s_yy, s_xy


def _energy_test_full_blocked(
    z: np.ndarray,
    nx: int,
    permutations: int,
    rng: np.random.Generator,
    *,
    batch_size: int,
    block_bytes: int = _PERM_BLOCK_BYTES,
    r_tol: float = 0.0,
) -> tuple[np.float64, int, int]:
    """Full-sample permutation test walking row slabs of ``batch_size`` pooled points
    without materializing the ``(N, N)`` distance matrix. A relabelled statistic within
    ``r_tol`` times the mean of the distance matrix of the observed one counts in both tails."""
    n_all = z.shape[0]
    ny = n_all - nx
    slabs = _row_slabs(n_all, batch_size)
    obs_xx = obs_yy = obs_xy = total = 0.0
    if permutations == 0:
        for first, last in slabs:
            dx, dy, dxy = _slab_block_sums(cdist(z[first:last], z), first, last, nx)
            obs_xx += dx
            obs_yy += dy
            obs_xy += dxy
        return np.float64(_energy_from_block_sums(obs_xx, obs_yy, obs_xy, nx, ny)), 0, 0

    block = _perm_block_size(n_all, block_bytes)
    relabelled = np.empty(permutations)
    for start in range(0, permutations, block):
        size = min(block, permutations - start)
        masks = np.zeros((size, n_all))
        masks[np.arange(size)[:, None], _relabellings(n_all, size, rng)[:, :nx]] = 1.0
        left = np.zeros((size, n_all))
        for first, last in slabs:
            d_ij = cdist(z[first:last], z)
            if start == 0:
                total += float(d_ij.sum())
                dx, dy, dxy = _slab_block_sums(d_ij, first, last, nx)
                obs_xx += dx
                obs_yy += dy
                obs_xy += dxy
            left += masks[:, first:last] @ d_ij
        s_xx = np.einsum("ij,ij->i", left, masks)
        s_xy = np.einsum("ij,ij->i", left, 1.0 - masks)
        s_yy = total - s_xx - 2.0 * s_xy
        relabelled[start : start + size] = _energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny)
    test_stat = np.float64(_energy_from_block_sums(obs_xx, obs_yy, obs_xy, nx, ny))
    tol = r_tol * total / n_all**2
    return (
        test_stat,
        int(np.sum(relabelled >= test_stat - tol)),
        int(np.sum(relabelled <= test_stat + tol)),
    )


def _energy_test_full(
    x1: np.ndarray,
    x2: np.ndarray,
    z: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    *,
    block_bytes: int = _PERM_BLOCK_BYTES,
    batch_size: int | None = None,
    r_tol: float = 0.0,
) -> tuple[np.float64, int, int]:
    """Full-sample permutation test on the pooled distance matrix.

    Returns the observed statistic, the number of permuted statistics at least
    as large, and the number at most as large; a permuted statistic within
    ``r_tol`` times the mean of the matrix of the observed one is a tie and counts
    in both. With `batch_size` the matrix is walked in row slabs of that many
    pooled points, one slab alive at a time, instead of being held whole.
    """
    nx = len(x1)
    if batch_size is not None:
        return _energy_test_full_blocked(
            z, nx, permutations, rng, batch_size=batch_size, block_bytes=block_bytes, r_tol=r_tol
        )
    n_all = z.shape[0]
    ny = n_all - nx
    d = cdist(z, z)
    s_xx = d[:nx, :nx].sum()
    s_yy = d[nx:, nx:].sum()
    s_xy = d[:nx, nx:].sum()
    test_stat = _energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny)
    permuted = _permuted_energy_stats(d, nx, permutations, rng, block_bytes=block_bytes)
    tol = r_tol * (s_xx + s_yy + 2 * s_xy) / n_all**2
    return (
        test_stat,
        int(np.sum(permuted >= test_stat - tol)),
        int(np.sum(permuted <= test_stat + tol)),
    )


def _chunk_within_scales(
    nx: int, ny: int, chunk_size: int, chunk_unbiased: bool
) -> tuple[float, float]:
    """Multipliers on the sub-sample within-sample mean distances in chunked estimation.

    Without correction (`chunk_unbiased=False`), both multipliers are 1 (the V-statistic on
    each sub-sample, which carries a positive O(1 / chunk_size) bias from the sub-sample
    self-pairs). With `chunk_unbiased=True`, each within-sample mean drops its sub-sample
    self-pairs and restores the whole sample's self-pair share `(N - 1) / N`, making the
    chunked estimate unbiased for the whole-sample V-statistic energy distance.
    """
    if not chunk_unbiased:
        return 1.0, 1.0
    c_x = min(nx, chunk_size)
    c_y = min(ny, chunk_size)
    return (nx - 1) / nx * c_x / (c_x - 1), (ny - 1) / ny * c_y / (c_y - 1)


def _chunk_energy_distance(
    a: np.ndarray, b: np.ndarray, scale_xx: float, scale_yy: float
) -> tuple[float, float]:
    """Sub-sample energy distance with within-sample mean multipliers `scale_xx` and
    `scale_yy`, and the mean of the pooled distance matrix of the sub-sample pair, the
    scale of a tie in chunked estimation."""
    na, nb = len(a), len(b)
    z = np.concatenate((a, b), axis=0)
    d = cdist(z, z)
    s_xx, s_yy, s_xy = d[:na, :na].sum(), d[na:, na:].sum(), d[:na, na:].sum()
    e_xx, e_yy, e_xy = s_xx / na**2, s_yy / nb**2, s_xy / (na * nb)
    return float(2 * e_xy - scale_xx * e_xx - scale_yy * e_yy), (s_xx + s_yy + 2 * s_xy) / (
        na + nb
    ) ** 2


def _energy_test_chunked(  # noqa: PLR0913 - the options are those of the test
    x1: np.ndarray,
    x2: np.ndarray,
    z: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    *,
    chunk_size: int,
    chunk_iter: int,
    chunk_unbiased: bool = False,
    n_jobs: int = 1,
    backend: str | None = "threading",
    r_tol: float = 0.0,
) -> tuple[float, int, int]:
    """Chunked permutation loop: every statistic is estimated on sub-samples.

    Each estimate averages ``chunk_iter`` energy distances of random ``chunk_size``
    sub-samples drawn without replacement, and each permutation shuffles the pooled sample
    before re-estimating. When ``chunk_unbiased=True``, within-sample means exclude
    sub-sample self-pairs and scale by ``(N - 1) / N`` so the expectation equals the
    whole-sample V-statistic energy distance. A relabelled estimate within ``r_tol`` times
    the mean sub-sample distance of the observed estimate is a tie and counts in both tails.

    Every statistic, the observed one and that of every relabelling, draws its random
    numbers from a generator that ``rng`` spawns for it, so a statistic depends on its
    number alone: the relabellings run in ``n_jobs`` jobs of the joblib ``backend`` without
    the result depending on them.
    """
    nx = len(x1)
    n_all = z.shape[0]
    scale_xx, scale_yy = _chunk_within_scales(nx, n_all - nx, chunk_size, chunk_unbiased)

    def chunk_estimate(
        a: np.ndarray, b: np.ndarray, draws: np.random.Generator
    ) -> tuple[float, float]:
        est = mean = 0.0
        for _ in range(chunk_iter):
            idx_a = draws.choice(len(a), size=min(len(a), chunk_size), replace=False)
            idx_b = draws.choice(len(b), size=min(len(b), chunk_size), replace=False)
            distance, mean_distance = _chunk_energy_distance(a[idx_a], b[idx_b], scale_xx, scale_yy)
            est += distance
            mean += mean_distance
        return est / chunk_iter, mean / chunk_iter

    def relabelled(draws: np.random.Generator) -> float:
        zp = z[draws.permutation(n_all)]
        return chunk_estimate(zp[:nx], zp[nx:], draws)[0]

    children = rng.spawn(permutations + 1)
    test_stat, mean_distance = chunk_estimate(x1, x2, children[0])
    if permutations == 0:
        return test_stat, 0, 0
    stats = np.asarray(
        Parallel(n_jobs=n_jobs, backend=backend)(
            delayed(relabelled)(child) for child in children[1:]
        ),
        dtype=float,
    )
    tol = r_tol * mean_distance
    return (
        test_stat,
        int(np.sum(stats >= test_stat - tol)),
        int(np.sum(stats <= test_stat + tol)),
    )


def _check_chunk_jobs(n_jobs: int, backend: str | None, *, chunked: bool) -> tuple[int, str | None]:
    """`chunk_n_jobs`, a non-zero integer, and `chunk_backend`; a value other than the
    default of either is refused outside chunked mode."""
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs == 0:
        raise ValueError(f"chunk_n_jobs must be a non-zero int, not {n_jobs!r}")
    if not chunked and (n_jobs != 1 or backend != "threading"):
        raise ValueError("chunk_n_jobs and chunk_backend apply to chunked mode only in energynd2s")
    return int(n_jobs), backend


def _check_scale(scale: ArrayLike | None, n_features: int) -> np.ndarray | None:
    """Validate the per-feature multipliers of ``scale`` (None passes through)."""
    if scale is None:
        return None
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (n_features,):
        raise ValueError(
            f"scale needs one multiplier per feature, shape ({n_features},), not {scale.shape}"
        )
    if not (np.all(np.isfinite(scale)) and np.all(scale > 0)):
        raise ValueError("scale multipliers must be finite and positive")
    return scale


def is_unit_variance(scale: ArrayLike | None) -> bool:
    """True for the ``"unit_variance"`` preset of ``scale``, False for None or a numeric
    vector; any other string raises.

    The preset divides every feature by the standard deviation of the pooled sample before
    the distances are taken.

    Raises
    ------
    ValueError
        If ``scale`` is a string other than ``"unit_variance"``.
    """
    if not isinstance(scale, str):
        return False
    if scale != UNIT_VARIANCE:
        raise ValueError(
            f"scale must be None, a numeric vector, or '{UNIT_VARIANCE}', not {scale!r}"
        )
    return True


def _resolve_scale(scale: ArrayLike | None, x1: np.ndarray, x2: np.ndarray) -> np.ndarray | None:
    """``scale`` of the tests resolved to a numeric vector: the preset
    ``"unit_variance"`` is ``1 / std`` of every feature of the pooled sample
    (permutation-invariant, so the test stays exact), None and a numeric
    vector pass through :func:`_check_scale`."""
    if is_unit_variance(scale):
        pooled_std = np.std(np.concatenate([x1, x2], axis=0), axis=0)
        if np.any(pooled_std == 0):
            raise ValueError(
                "a feature of the pooled sample has zero variance: "
                f"'{UNIT_VARIANCE}' is undefined for it"
            )
        scale = 1.0 / pooled_std
    return _check_scale(scale, x1.shape[1])


def _subset_size_ratios(nx: int, n: int) -> list[float]:
    """``(nx)_r / (n)_r`` for ``r = 0 .. 4``: the ratios of falling factorials
    of a subset of size ``nx`` drawn from ``n`` points, the probabilities
    that ``r`` given distinct points all lie in a random subset."""
    return [math.prod((nx - i) / (n - i) for i in range(r)) for r in range(5)]


def _null_moments_from_sums(
    trace: float, sq_sum: float, diag_sq: float, nx: int, n: int
) -> tuple[float, float]:
    """Mean and standard deviation of the energy distance over the random
    splits of a pooled sample of ``n`` points with ``nx`` in the first sample,
    from three sums of the matrix ``A = -C d C`` (``d`` the pooled distance
    matrix, ``C`` the centering projection): its trace, the sum of its
    squared entries, and the sum of its squared diagonal. The statistic is
    ``a' A a / (rho^2 (1 - rho)^2 n^2)`` with ``a`` the indicator of the
    subset and ``rho = nx / n``; its first two moments follow from the
    probability that the distinct indices of a term of ``a' A a`` and its
    square all lie in the subset (:func:`energy_null` for the formulas)."""
    e = _subset_size_ratios(nx, n)
    rho = nx / n
    quad = trace**2 + 2 * sq_sum - 7 * diag_sq
    cubic = 12 * diag_sq - 2 * trace**2 - 4 * sq_sum
    mean_t = (e[1] - e[2]) * trace
    second_t = (e[3] - e[4]) * cubic + (e[2] - e[4]) * quad + (e[1] - e[4]) * diag_sq
    var_t = second_t - mean_t**2
    denom = rho**2 * (1 - rho) ** 2 * n**2
    return mean_t / denom, math.sqrt(max(var_t, 0.0)) / denom


def _centered_distances(d: np.ndarray) -> np.ndarray:
    """``A = -C d C``, the negated double-centred pooled distance matrix
    (positive semi-definite for a Euclidean distance matrix); the energy
    distance is ``a' A a`` up to the normalisation of
    :func:`_null_moments_from_sums`."""
    row = d.mean(axis=1)
    return -(d - row[:, None] - row[None, :] + d.mean())


def _spectrum_moments(a: np.ndarray) -> tuple[float, float]:
    """``(S2, S3)``, the second and third power sums of the eigenvalues of the
    symmetric matrix ``a``, from ``B = a a`` through one float32 matmul:
    ``S2 = sum a_ij^2``, ``S3 = sum B_ij a_ij = tr a^3``. The float32 product
    rounds at about ``n 2^-24`` relative (1e-6 at n = 10^4), far below what
    the skewness it feeds resolves; float64 would cost twice the time."""
    a32 = np.asarray(a, dtype=np.float32)
    b = a32 @ a32
    return float(np.sum(a * a)), float(np.einsum("ij,ij->", b, a32))


def _law_skew(trace_cube: float, sq_sum: float) -> float:
    """Skewness of the asymptotic null, ``sqrt(8) S3 / S2^1.5``."""
    return math.sqrt(8.0) * trace_cube / sq_sum**1.5


def _rank_one_sf(z: ArrayLike) -> ArrayLike:
    """Survival function of the rank-one law: ``1 + sqrt(2) z`` is ``chi2_1``."""
    return chi2.sf(1.0 + math.sqrt(2.0) * z, 1)


def _three_moment_sf(z: ArrayLike, skew: float) -> ArrayLike:
    """Survival function of the three-moment law: a scaled ``chi2_d`` of the
    null's skewness, ``d = 8 / skew^2``, matching mean, variance and skewness."""
    d = 8.0 / skew**2
    return chi2.sf(d + math.sqrt(2.0 * d) * z, d)


def _qf_mu(spectrum: ArrayLike, sq_sum: float) -> np.ndarray:
    """The positive eigenvalues of ``A`` as the coefficients of the
    standardized quadratic form, ``mu_j = lambda_j / sqrt(2 S2)``, largest
    first (the order :func:`_qf_sf` integrates them in)."""
    mu = np.asarray(spectrum, dtype=np.float64)
    return np.sort(mu[mu > 0] / math.sqrt(2.0 * sq_sum))[::-1]


def _inversion_chunk_panels(n_terms: int, inversion_bytes: int = _INVERSION_BYTES) -> int:
    """Number of quadrature panels per chunk in :func:`_qf_tail_probs`."""
    return max(1, inversion_bytes // (8 * _GL_NODES.size * n_terms))


def _qf_tail_probs(
    z: float,
    mu: np.ndarray,
    *,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
) -> tuple[float, float | None, bool]:
    """Upper and lower tail probabilities ``(P(Q > z), P(Q <= z), exact)`` for
    ``Q = sum_j mu_j (Z_j^2 - 1)`` (``sum mu_j^2 = 1/2``) via one Imhof
    characteristic-function inversion (16-node Gauss-Legendre per oscillation
    period). Falls back to the three-moment law with ``exact=False`` when
    ``work_cap`` is not None and ``n_panels * len(mu) > work_cap``: the stand-in
    has no mass below its lower support boundary, so it gives no lower tail
    there (None)."""
    mu = np.asarray(mu, dtype=np.float64)
    mu = np.sort(mu[mu > 0])[::-1]
    s = float(mu.sum())
    if z >= 0:
        omega = z + s
    else:
        omega = max(abs(z), abs(z + s), 1.0)
    panel = 2.0 * math.pi / omega
    # t_max: the smallest t with exp(-log rho(t)) / t < 1e-12, by bisection
    lo, hi = 1e-6, 1e7
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if math.exp(-0.25 * np.log1p(4.0 * mid**2 * mu**2).sum()) / mid < 1e-12:
            hi = mid
        else:
            lo = mid
    n_panels = math.ceil(hi * 1.2 / panel)
    if work_cap is not None and n_panels * mu.size > work_cap:
        s2, s3 = float(np.sum(mu**2)), float(np.sum(mu**3))
        skew = math.sqrt(8.0) * s3 / s2**1.5
        return float(_three_moment_sf(z, skew)), None, False
    total = 0.0
    per_chunk = _inversion_chunk_panels(mu.size, inversion_bytes)
    weights = 0.5 * panel * _GL_WEIGHTS
    for c in range(0, n_panels, per_chunk):
        # the edges and the GL nodes of the panels of one chunk, (panels, 16), are built
        # here: the budget bounds every array of the inversion, and a form of few terms
        # integrates millions of panels
        edges = (c + np.arange(min(per_chunk, n_panels - c) + 1)) * panel
        mid = 0.5 * (edges[1:] + edges[:-1])
        tt = mid[:, None] + 0.5 * panel * _GL_NODES[None, :]
        arg = 2.0 * tt[:, :, None] * mu[None, None, :]
        theta = 0.5 * np.arctan(arg).sum(axis=2) - tt * (z + s)
        log_rho = 0.25 * np.log1p(arg**2).sum(axis=2)
        integrand = np.sin(theta) * np.exp(-log_rho) / tt
        total += float(np.sum(integrand * weights[None, :]))
    integral = total / math.pi
    return min(max(0.5 + integral, 0.0), 1.0), min(max(0.5 - integral, 0.0), 1.0), True


def _qf_sf(
    z: float,
    mu: np.ndarray,
    *,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
) -> tuple[float, bool]:
    """Survival probability ``P(Q > z)`` via :func:`_qf_tail_probs`, returning ``(p, exact)``."""
    p_upper, _, exact = _qf_tail_probs(z, mu, work_cap=work_cap, inversion_bytes=inversion_bytes)
    return p_upper, exact


def _check_law(law: str) -> None:
    if law not in NULL_LAWS:
        raise ValueError(f"law must be one of {NULL_LAWS}, not {law!r}")


def _law_p_value(
    law: str,
    z: float,
    *,
    sq_sum: float | None = None,
    trace_cube: float | None = None,
    spectrum: np.ndarray | None = None,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
) -> float:
    """The p-value of one law at the standardized statistic `z`, in [0, 1]: `"rank_one"`
    needs `z` alone, `"three_moment"` the second and third power sums of the eigenvalues of
    the centered matrix (`sq_sum` and `trace_cube`), and `"quadratic"` its eigenvalues."""
    if law == "rank_one":
        p = float(_rank_one_sf(z))
    elif law == "three_moment":
        p = float(_three_moment_sf(z, _law_skew(trace_cube, sq_sum)))
    elif law == "quadratic":
        p = _qf_sf(z, _qf_mu(spectrum, sq_sum), work_cap=work_cap, inversion_bytes=inversion_bytes)[
            0
        ]
    else:
        raise ValueError(f"law must be one of {NULL_LAWS}, not {law!r}")
    return min(max(p, 0.0), 1.0)


def _check_chunk_options(
    chunk_size: int | None,
    chunk_iter: int | None,
    *,
    chunk_unbiased: bool = False,
    nx: int | None = None,
    ny: int | None = None,
) -> tuple[int | None, int | None]:
    """The chunk options of the tests as python ints: both None for the statistic on the
    whole samples, or both given and positive; `chunk_unbiased=True` requires chunked mode
    with `chunk_size >= 2` and both samples of size at least 2."""
    if not isinstance(chunk_unbiased, bool):
        raise TypeError(f"chunk_unbiased must be a bool, not {chunk_unbiased!r}")
    if chunk_size is None and chunk_iter is None:
        if chunk_unbiased:
            raise ValueError("chunk_unbiased=True requires chunk_size and chunk_iter")
        return None, None
    if chunk_size is None or chunk_iter is None:
        raise ValueError(
            "chunk_size and chunk_iter must be given together for chunked "
            "estimation, or both left as None"
        )
    for value in (chunk_size, chunk_iter):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(
                f"chunk_size and chunk_iter must be positive ints, "
                f"not {chunk_size!r} and {chunk_iter!r}"
            )
    size_i, iter_i = int(chunk_size), int(chunk_iter)
    if chunk_unbiased and (
        size_i < 2 or (nx is not None and nx < 2) or (ny is not None and ny < 2)
    ):
        raise ValueError(
            "chunk_unbiased=True requires chunk_size >= 2 and both samples to have at least 2 points"
        )
    return size_i, iter_i


def _check_mode_budget(
    name: str, value: int, *, default: int, active: bool, inactive_message: str
) -> int:
    """Validate the byte budget `name` and refuse a non-default value when its loop does not
    run."""
    value = _check_positive_int(name, value)
    if not active and value != default:
        raise ValueError(inactive_message)
    return value


def _check_relative_tolerance(name: str, value: object) -> float:
    """Validate a relative tolerance: a finite number of at least 0 (booleans refused)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number, not {value!r}")
    return float(value)


def _check_quadratic_budgets(
    work_cap: int | None,
    inversion_bytes: int,
    *,
    law: str | None,
) -> tuple[int | None, int]:
    """Validate `work_cap` and `inversion_bytes` and refuse non-default values outside
    `law='quadratic'`."""
    work_cap = _check_optional_positive_int("work_cap", work_cap)
    inversion_bytes = _check_positive_int("inversion_bytes", inversion_bytes)
    if law != "quadratic":
        if work_cap != _QF_WORK:
            raise ValueError("work_cap applies to law='quadratic' only")
        if inversion_bytes != _INVERSION_BYTES:
            raise ValueError("inversion_bytes applies to law='quadratic' only")
    return work_cap, inversion_bytes


def _check_layout(
    batch_size: int | None,
    chunk_size: int | None,
    chunk_iter: int | None,
    law: str | None,
    *,
    chunk_unbiased: bool = False,
    nx: int | None = None,
    ny: int | None = None,
) -> tuple[int | None, int | None, int | None]:
    """`batch_size` and the chunk options as python ints or None, checked against each
    other and against the law: the chunked test builds no pooled distance matrix, so it
    takes no `batch_size`, and the quadratic law needs the whole matrix, so it takes none
    either."""
    chunk_size, chunk_iter = _check_chunk_options(
        chunk_size, chunk_iter, chunk_unbiased=chunk_unbiased, nx=nx, ny=ny
    )
    batch_size = _check_optional_positive_int("batch_size", batch_size)
    if chunk_size is not None and batch_size is not None:
        raise ValueError(
            "batch_size walks the pooled distance matrix of the test on the whole samples, "
            "which the chunked test does not build: leave it None with the chunk options"
        )
    if law == "quadratic" and batch_size is not None:
        raise ValueError(
            "the quadratic law needs the whole centered distance matrix: leave batch_size None"
        )
    return batch_size, chunk_size, chunk_iter


def _law_of_test(permutations: int | None, law: str | None, *, chunked: bool) -> str | None:
    """The law that gives the closed-form p-value when `permutations` is None, the default
    law when `law` is None; None when relabellings give the p-value. With a number of
    relabellings `law` selects nothing and is refused. With `permutations=None`, the chunk
    options are refused."""
    if permutations is not None:
        if law is not None:
            raise ValueError(
                "law selects the closed-form p-value, which needs permutations=None; "
                f"got permutations={permutations}"
            )
        return None
    if chunked:
        raise ValueError(
            "the closed-form p-value is that of the statistic on the whole samples: "
            "give a number of permutations for the chunked test"
        )
    law = DEFAULT_NULL_LAW if law is None else law
    _check_law(law)
    return law


class EnergyNull(NamedTuple):
    """Closed-form permutation null returned by :func:`energy_null`:
    observed ``stat``, exact permutation ``mean`` and ``sd``, standardized
    ``z``, selected ``law`` and its ``p``, ``p_rank_one``, plus spectral
    fields populated as required by ``law`` (``p_three_moment``,
    ``p_quadratic``, ``quadratic_exact``, ``skew``, ``top_share``, ``d_eff``)."""

    stat: float
    mean: float
    sd: float
    z: float
    law: str
    p: float
    p_rank_one: float
    p_three_moment: float | None = None
    p_quadratic: float | None = None
    quadratic_exact: bool | None = None
    skew: float | None = None
    top_share: float | None = None
    d_eff: float | None = None


class _NullSums(NamedTuple):
    """The quantities that :func:`_assemble_energy_null` reads: the observed statistic, the
    trace, the sum of the squared entries and the sum of the squared diagonal of the
    centered matrix, and what the law adds (the trace of its cube for the three-moment law,
    the eigenvalues for the quadratic law)."""

    stat: float
    trace: float
    sq_sum: float
    diag_sq: float
    nx: int
    n: int
    trace_cube: float | None = None
    spectrum: np.ndarray | None = None


def _assemble_energy_null(
    sums: _NullSums, *, law: str, work_cap: int | None, inversion_bytes: int
) -> tuple[EnergyNull, float | None]:
    """Assemble :class:`EnergyNull` and the quadratic lower-tail probability from
    centered distance-matrix sums and spectral quantities in float64."""
    mean, sd = _null_moments_from_sums(sums.trace, sums.sq_sum, sums.diag_sq, sums.nx, sums.n)
    if sd == 0:
        raise ValueError("the pooled sample has no spread: the permutation null is a single point")
    z = (sums.stat - mean) / sd
    out = {
        "stat": float(sums.stat),
        "mean": mean,
        "sd": sd,
        "z": z,
        "law": law,
        "p_rank_one": _law_p_value("rank_one", z),
    }
    if law == "rank_one":
        return EnergyNull(p=out["p_rank_one"], **out), None
    # the skewness is filled under the quadratic law too, from the spectrum when the trace
    # of the cube was not computed on its own
    trace_cube = (
        float(np.sum(np.asarray(sums.spectrum, dtype=np.float64) ** 3))
        if sums.trace_cube is None and sums.spectrum is not None
        else sums.trace_cube
    )
    skew = _law_skew(trace_cube, sums.sq_sum)
    out.update(
        p_three_moment=_law_p_value("three_moment", z, sq_sum=sums.sq_sum, trace_cube=trace_cube),
        skew=skew,
        d_eff=8.0 / skew**2,
    )
    if law == "three_moment":
        return EnergyNull(p=out["p_three_moment"], **out), None
    p_quadratic, p_lower, quadratic_exact = _qf_tail_probs(
        z, _qf_mu(sums.spectrum, sums.sq_sum), work_cap=work_cap, inversion_bytes=inversion_bytes
    )
    out.update(
        p_quadratic=p_quadratic,
        quadratic_exact=quadratic_exact,
        top_share=float(sums.spectrum[0] ** 2 / sums.sq_sum),
    )
    return EnergyNull(p=out["p_quadratic"], **out), p_lower


def _energy_null_blocked_sums(
    z: np.ndarray, nx: int, law: str, batch_size: int
) -> tuple[float, float, float, float, float | None]:
    """Compute ``(stat, trace, sq_sum, diag_sq, trace_cube)`` by walking row slabs
    of ``batch_size`` pooled points without holding the ``(N, N)`` distance matrix."""
    n = z.shape[0]
    ny = n - nx
    slabs = _row_slabs(n, batch_size)
    row_mean = np.empty(n, dtype=np.float64)
    total = s_xx = s_yy = s_xy = 0.0
    for first, last in slabs:
        d_ij = cdist(z[first:last], z)
        row_sums = d_ij.sum(axis=1)
        row_mean[first:last] = row_sums / n
        total += float(row_sums.sum())
        dx, dy, dxy = _slab_block_sums(d_ij, first, last, nx)
        s_xx += dx
        s_yy += dy
        s_xy += dxy
    grand_mean = total / n**2
    stat = float(_energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny))

    def centered_slab(first: int, last: int) -> np.ndarray:
        d_ij = cdist(z[first:last], z)
        return -(d_ij - row_mean[first:last, None] - row_mean[None, :] + grand_mean)

    trace = sq_sum = diag_sq = trace_cube = 0.0
    for idx_i, (i0, i1) in enumerate(slabs):
        a_ij = centered_slab(i0, i1)
        diag = np.diag(a_ij[:, i0:i1])
        trace += float(diag.sum())
        sq_sum += float(np.sum(a_ij * a_ij))
        diag_sq += float(np.sum(diag * diag))
        if law == "three_moment":
            a_i32 = np.asarray(a_ij, dtype=np.float32)
            for idx_j in range(idx_i, len(slabs)):
                j0, j1 = slabs[idx_j]
                a_j32 = (
                    a_i32 if idx_j == idx_i else np.asarray(centered_slab(j0, j1), dtype=np.float32)
                )
                b_block = a_i32 @ a_j32.T
                weight = 1.0 if idx_j == idx_i else 2.0
                trace_cube += weight * float(np.einsum("ij,ij->", b_block, a_i32[:, j0:j1]))
    if law == "rank_one":
        return stat, trace, sq_sum, diag_sq, None
    return stat, trace, sq_sum, diag_sq, trace_cube


def _energy_null_core(
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    scale: ArrayLike | None = None,
    law: str = DEFAULT_NULL_LAW,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
    batch_size: int | None = None,
) -> tuple[EnergyNull, float | None]:
    """Compute :class:`EnergyNull` together with the lower-tail probability of the quadratic
    law when ``law == 'quadratic'`` and its inversion ran (None for the other laws and where
    it fell back to the three-moment law)."""
    _check_law(law)
    work_cap, inversion_bytes = _check_quadratic_budgets(work_cap, inversion_bytes, law=law)
    batch_size, _, _ = _check_layout(batch_size, None, None, law)
    x1, x2 = _as_energy_samples(x1, x2)
    nx, ny = len(x1), len(x2)
    n = nx + ny
    if n < 4:
        raise ValueError(f"the closed-form null needs at least 4 pooled points, not {n}")
    scale = _resolve_scale(scale, x1, x2)
    if scale is not None:
        x1 = x1 * scale
        x2 = x2 * scale
    z_pts = np.concatenate([x1, x2])
    if batch_size is not None:
        stat, trace, sq_sum, diag_sq, trace_cube = _energy_null_blocked_sums(
            z_pts, nx, law, batch_size
        )
        return _assemble_energy_null(
            _NullSums(stat, trace, sq_sum, diag_sq, nx, n, trace_cube, None),
            law=law,
            work_cap=work_cap,
            inversion_bytes=inversion_bytes,
        )
    d = cdist(z_pts, z_pts)
    centered = _centered_distances(d)
    stat = float(
        _energy_from_block_sums(d[:nx, :nx].sum(), d[nx:, nx:].sum(), d[:nx, nx:].sum(), nx, ny)
    )
    trace = float(np.trace(centered))
    sq_sum = float(np.sum(centered**2))
    diag_sq = float(np.sum(np.diag(centered) ** 2))
    if law == "rank_one":
        return _assemble_energy_null(
            _NullSums(stat, trace, sq_sum, diag_sq, nx, n),
            law=law,
            work_cap=work_cap,
            inversion_bytes=inversion_bytes,
        )
    s2, trace_cube = _spectrum_moments(centered)
    spectrum = (
        np.linalg.eigvalsh(np.asarray(centered, dtype=np.float32)).astype(np.float64)[::-1]
        if law == "quadratic"
        else None
    )
    return _assemble_energy_null(
        _NullSums(stat, trace, s2, diag_sq, nx, n, trace_cube, spectrum),
        law=law,
        work_cap=work_cap,
        inversion_bytes=inversion_bytes,
    )


def energy_null(
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    scale: ArrayLike | None = None,
    law: str = DEFAULT_NULL_LAW,
    batch_size: int | None = None,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
) -> EnergyNull:
    """Closed-form permutation null of the energy distance between ``x1`` and ``x2``.

    Computes the exact permutation mean and standard deviation from sums of the
    double-centred pooled distance matrix, plus a floor-free p-value under the
    chosen spectral ``law``: ``'rank_one'`` (O(n^2) ``chi2_1`` bound),
    ``'three_moment'`` (O(n^3) skewness-matched ``chi2_d``), or ``'quadratic'``
    (Imhof inversion over all eigenvalues; falls back to three-moment past
    ``work_cap`` with ``quadratic_exact=False``). ``docs/energy_theory.md``,
    section 3, gives the details.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``.
    scale : array_like, {'unit_variance'}, or None, optional
        Per-feature multipliers or ``'unit_variance'``, as in :func:`energynd2s`.
    law : {'three_moment', 'rank_one', 'quadratic'}, default='three_moment'
        Spectral law whose p-value is placed in ``p``.
    batch_size : int or None, optional
        Size of the row blocks in which the pooled distance matrix is walked
        instead of being held whole in memory. Refused with ``law='quadratic'``,
        which needs the whole centered matrix.
    work_cap : int or None, default=20_000_000
        Maximum ``n_panels * n_positive_eigenvalues`` product integrated by
        Imhof's inversion under ``law='quadratic'`` before falling back to the
        three-moment law (``quadratic_exact=False``). None removes the cap.
        Non-default values are refused outside ``law='quadratic'``.
    inversion_bytes : int, default=2**24
        Byte budget for one chunk's ``(panels, 16, n_terms)`` float64 tensor
        during Imhof's inversion under ``law='quadratic'`` (16 MiB, 2^21 float64
        entries, by default). Non-default values are refused outside
        ``law='quadratic'``.

    Returns
    -------
    EnergyNull
        Observed statistic, exact null moments, ``z``, ``p``, and law fields.

    Raises
    ------
    ValueError
        For invalid ``law``, ``batch_size``, ``work_cap``, or ``inversion_bytes``
        (including ``batch_size`` with ``law='quadratic'`` or non-default
        quadratic budgets outside ``law='quadratic'``), mismatched shapes,
        non-finite/empty input, fewer than 4 pooled points, or zero pooled
        spread.
    """
    return _energy_null_core(
        x1,
        x2,
        scale=scale,
        law=law,
        batch_size=batch_size,
        work_cap=work_cap,
        inversion_bytes=inversion_bytes,
    )[0]


def energynd2s(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    permutations: int | None = 200,
    rng: np.random.Generator | int | None = None,
    scale: ArrayLike | None = None,
    batch_size: int | None = None,
    chunk_size: int | None = None,
    chunk_iter: int | None = None,
    chunk_unbiased: bool = False,
    chunk_n_jobs: int = 1,
    chunk_backend: str | None = "threading",
    law: str | None = None,
    block_bytes: int = _PERM_BLOCK_BYTES,
    r_tol: float = _R_TOL,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
) -> tuple[float, float, float | None]:
    """Two-sample test on the energy distance.

    The pooled distance matrix is computed once; the energy distance of every
    relabelling of the pooled sample follows from one matrix product of its 0/1 membership
    mask with that matrix. Small p-values mean that the two samples are significantly
    different. The two p-values are those of the upper and of the lower tail of the
    permutation null; their smaller one names the side of the null on which the observed
    statistic lies, toward the high end when the two samples differ, toward the low end
    when they are closer together than random relabellings of the pooled sample make them,
    and the two-tailed p-value is ``min(1, 2 min(p_upper, p_lower))``. A relabelling whose
    statistic equals the observed one is a tie and counts in both tails (``r_tol``), in chunked mode too, where the scale of the tie is the mean distance of the sub-samples. With ``chunk_size`` and ``chunk_iter`` every statistic is a Monte Carlo
    estimate instead of the energy distance of the whole samples: each statistic, the
    observed one and that of every relabelling, is the average of ``chunk_iter`` energy
    distances, each between random sub-samples of ``chunk_size`` points of the two samples.
    One estimate costs ``O(chunk_size^2 * chunk_iter)`` instead of the square of the pooled
    size, and the test stays exact. With ``permutations=None`` no relabelling is
    drawn: the p-values are those of the closed-form null of the statistic, whose exact mean
    and standard deviation and whose law come from the spectrum of the centred pooled
    distance matrix (:func:`energy_null`); they have no floor and are not exact at any
    level. ``docs/energy_theory.md`` gives the details, the calibration of each law in its
    section 3.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``.
    permutations : int or None, default=200
        Number of random relabellings of the pooled sample that estimate the two p-values;
        each is a multiple of ``1 / (1 + permutations)`` and never 0 (see
        :func:`ndtest.permutation.permutation_resolution`). None returns instead the
        p-values of the closed-form null under ``law``; :func:`energy_null` states what each
        law costs.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator for the relabellings, as `numpy.random.default_rng`
        takes one: a seed or a generator. None creates a fresh default generator.
    scale : array_like, {'unit_variance'}, or None, optional
        Positive per-feature multipliers ``(D,)`` applied before the distances, or
        ``'unit_variance'`` (pooled inverse std; permutation-invariant).
    batch_size : int or None, optional
        Size of the row blocks in which the pooled distance matrix is accumulated instead
        of being held whole in memory. Refused in chunked mode (which builds no pooled
        distance matrix) and with ``law='quadratic'`` (which needs all of it).
    chunk_size, chunk_iter : int or None, optional
        The Monte Carlo estimation of every statistic, for samples too large for the
        pooled distance matrix (provide both or neither, both positive). Each statistic,
        the observed one and that of every relabelling, is the average of ``chunk_iter``
        energy distances, each between two random sub-samples of ``chunk_size`` points,
        drawn without replacement, one from each sample; a sub-sample is the whole sample
        when ``chunk_size`` exceeds its size. By default (``chunk_unbiased=False``) the
        estimate is biased upwards by about ``(E|x - x'| + E|y - y'|) / chunk_size``,
        which ``chunk_iter`` does not reduce; the test stays exact because every statistic
        is estimated the same way. None computes the statistics on the whole samples.
    chunk_unbiased : bool, default=False
        When True in chunked mode, exclude sub-sample self-pairs from the within-sample
        means and scale back by the whole samples' self-pair shares ``(N - 1) / N`` and
        ``(M - 1) / M``, so the chunked estimate is unbiased for the whole-sample
        V-statistic energy distance (individual draws can then be slightly negative).
        Requires ``chunk_size >= 2`` and both samples to have at least 2 points; refused
        outside chunked mode.
    chunk_n_jobs : int, default=1
        The number of jobs that evaluate the relabellings of the chunked test. Every
        statistic draws its random numbers from a generator that ``rng`` spawns for it, so
        the result does not depend on this option; -1 uses all CPUs. Any value but 1 is
        refused outside chunked mode.
    chunk_backend : str or None, default="threading"
        The joblib backend that runs the jobs when ``chunk_n_jobs`` is not 1: threads of the
        calling process by default, None the choice of joblib, so a
        ``joblib.parallel_backend`` context of the caller applies. Any value but the
        default is refused outside chunked mode.
    law : {'three_moment', 'rank_one', 'quadratic'} or None, optional
        Law of the closed-form null that gives the p-values when ``permutations`` is None;
        None is ``'three_moment'``. ``'rank_one'`` and ``'three_moment'`` have no
        probability mass below their lower support boundary, where the permutation null
        still carries mass, so they give no ``p_lower`` there (None); ``'quadratic'`` gives
        both, None again where its inversion fell back to the three-moment law past
        ``work_cap``. With a number of relabellings ``law`` must be left None.
    block_bytes : int, default=2**28
        Byte budget of one block of relabellings of the whole-sample permutation test (three
        ``(block, N + M)`` 8-byte arrays: indices, masks and ``masks @ d``; default 256 MiB).
        Non-default values are refused in chunked mode, which draws one relabelling at a
        time, and with ``permutations=None``.
    r_tol : float, default=1e-8
        Ties of the permutation comparison, relative to the mean of the pooled distance
        matrix. The observed statistic and those of the relabellings are sums of the same
        distances in different orders, so a relabelling whose statistic equals the observed
        one in exact arithmetic (a tie, as on discrete samples) differs from it by a rounding,
        and the sign of that rounding alone would decide the tail it counts in. A relabelling
        within ``r_tol`` times that mean of the observed statistic is a tie: it counts in both
        tails, so the two p-values only grow. 0 compares exactly. On continuous samples the
        default takes in about one relabelling in a hundred thousand as well
        (``docs/energy_usage.md`` gives the measurements). In chunked mode, which builds no
        pooled matrix, the scale is the mean distance of the sub-samples of the observed
        estimate, averaged over its ``chunk_iter`` draws: a tie of a chunked estimate lies
        within ``1e-15`` of it and the nearest estimate that is not a tie at ``1e-3``, so the
        default takes in the ties alone. Non-default values are refused with
        ``permutations=None``.
    work_cap : int or None, default=20_000_000
        Maximum ``n_panels * n_positive_eigenvalues`` product integrated by Imhof's
        inversion under ``permutations=None`` and ``law='quadratic'`` before falling back
        to the three-moment law. None removes the cap. Non-default values are refused
        outside ``law='quadratic'``.
    inversion_bytes : int, default=2**24
        Byte budget for one chunk's ``(panels, 16, n_terms)`` float64 tensor during
        Imhof's inversion under ``permutations=None`` and ``law='quadratic'`` (16 MiB by
        default). Non-default values are refused outside ``law='quadratic'``.

    Returns
    -------
    test_stat : float
        Energy distance between ``x1`` and ``x2``, or its Monte Carlo estimate with the
        chunk options.
    p_upper : float
        The p-value of the upper tail: with a number of relabellings the probability, under
        the null hypothesis, of a statistic at least as large as the observed one; with
        ``permutations=None`` the upper-tail p-value of the closed-form null.
    p_lower : float or None
        The p-value of the lower tail, the probability of a statistic at most as large as
        the observed one; None with ``permutations=None`` under ``'rank_one'`` and
        ``'three_moment'``, and under ``'quadratic'`` where the inversion fell back.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of features differ, a sample is
        empty or holds a value that is not finite, ``permutations`` is negative, not an
        integer or a boolean, ``scale``, ``batch_size``, the chunk options, or the
        budget options (``block_bytes``, ``work_cap``, ``inversion_bytes``) are invalid, or
        the options name no test: ``law`` with a number of relabellings, ``permutations=None``
        with the chunk options, ``batch_size`` with the chunk options or
        ``law='quadratic'``, a non-default ``block_bytes`` outside the whole-sample
        permutation test, a non-default ``r_tol`` with ``permutations=None``,
        ``chunk_n_jobs`` as 0 or not an integer, a non-default
        ``chunk_n_jobs`` or ``chunk_backend`` outside chunked mode, or a non-default
        ``work_cap`` / ``inversion_bytes`` outside ``law='quadratic'``.
    """
    permutations = _check_optional_nonnegative_int("permutations", permutations)
    chunked = chunk_size is not None or chunk_iter is not None or bool(chunk_unbiased)
    law = _law_of_test(permutations, law, chunked=chunked)
    block_bytes = _check_mode_budget(
        "block_bytes",
        block_bytes,
        default=_PERM_BLOCK_BYTES,
        active=law is None and not chunked,
        inactive_message=(
            "block_bytes applies to the whole-sample permutation test only in energynd2s"
        ),
    )
    r_tol = _check_relative_tolerance("r_tol", r_tol)
    if law is not None and r_tol != _R_TOL:
        raise ValueError("r_tol applies to the permutation test only in energynd2s")
    chunk_n_jobs, chunk_backend = _check_chunk_jobs(chunk_n_jobs, chunk_backend, chunked=chunked)
    work_cap, inversion_bytes = _check_quadratic_budgets(work_cap, inversion_bytes, law=law)
    x1, x2 = _as_energy_samples(x1, x2)
    batch_size, chunk_size, chunk_iter = _check_layout(
        batch_size,
        chunk_size,
        chunk_iter,
        law,
        chunk_unbiased=chunk_unbiased,
        nx=len(x1),
        ny=len(x2),
    )
    if law is not None:
        null, p_lower = _energy_null_core(
            x1,
            x2,
            scale=scale,
            law=law,
            batch_size=batch_size,
            work_cap=work_cap,
            inversion_bytes=inversion_bytes,
        )
        return null.stat, null.p, p_lower
    scale = _resolve_scale(scale, x1, x2)

    rng = np.random.default_rng(rng)

    if scale is not None:
        x1 = x1 * scale
        x2 = x2 * scale
    z = np.concatenate((x1, x2), axis=0)

    if chunk_size is None:
        test_stat, count_ge, count_le = _energy_test_full(
            x1,
            x2,
            z,
            permutations,
            rng,
            block_bytes=block_bytes,
            batch_size=batch_size,
            r_tol=r_tol,
        )
    else:
        test_stat, count_ge, count_le = _energy_test_chunked(
            x1,
            x2,
            z,
            permutations,
            rng,
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
            chunk_unbiased=chunk_unbiased,
            n_jobs=chunk_n_jobs,
            backend=chunk_backend,
            r_tol=r_tol,
        )

    return _assemble_pvalue(test_stat, count_ge, count_le, permutations=permutations)
