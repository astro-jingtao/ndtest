"""Energy-distance comparison of two samples of any number of dimensions, with numpy.

- :func:`energy_test` is a permutation test on the energy distance; :func:`energy_distance`
  is the statistic alone.
- :func:`energy_null` is the closed-form permutation null of the statistic: its exact mean
  and standard deviation over the relabellings, and a p-value without a floor.
- :func:`permutation_resolution` states what a number of permutations can decide.

:func:`ndtest.energy_jax.energy_test_jax` runs the test on a jax device.
"""

from __future__ import annotations

import math
from typing import NamedTuple
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist
from scipy.stats import chi2

__all__ = [
    "EnergyNull",
    "PermutationResolution",
    "energy_distance",
    "energy_null",
    "energy_test",
    "permutation_resolution",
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
_QF_WORK = 2e7


def energy_distance(x: ArrayLike, y: ArrayLike) -> float:
    """V-statistic energy distance ``2 E||x - y|| - E||x - x'|| - E||y - y'||`` between two
    samples ``x`` of shape ``(N, D)`` and ``y`` of shape ``(M, D)``.

    The expectations are the means of the Euclidean distances over all pairs, the pairs of a
    point with itself included. The statistic is 0 for two identical samples and grows with
    the difference of the two distributions.

    Raises
    ------
    ValueError
        If the two samples have different numbers of features.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    z = np.concatenate((x, y), axis=0)
    d = cdist(z, z)
    nx = len(x)
    ny = len(y)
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


def _permuted_energy_stats(
    d: np.ndarray, nx: int, permutations: int, rng: np.random.Generator
) -> np.ndarray:
    """Energy distances of ``permutations`` random splits of the pooled sample.

    Each split is a random shuffle of the membership pattern (``nx`` ones,
    rest zeros); the permutations are evaluated a block at a time so the
    ``(block, n_all)`` masks and their ``masks @ d`` product stay within
    ``_PERM_BLOCK_BYTES``.
    """
    n_all = d.shape[0]
    block = max(1, _PERM_BLOCK_BYTES // (3 * 8 * n_all))
    stats = np.empty(permutations)
    for start in range(0, permutations, block):
        size = min(block, permutations - start)
        masks = _relabelling_masks(n_all, nx, size, rng)
        stats[start : start + size] = _masked_energy_stats(d, nx, masks)
    return stats


def _relabelling_masks(n: int, nx: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Membership masks of `count` random relabellings of a pooled sample of `n` points:
    an array of shape `(count, n)` whose row is 1 where the relabelling puts the point into
    the first sample, which has `nx` points. A block of `count` masks drawn at a time gives
    the same rows as one mask at a time, in the same order."""
    split = np.zeros(n)
    split[:nx] = 1.0
    return rng.permuted(np.broadcast_to(split, (count, n)), axis=1)


def _energy_test_full(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[np.float64, int, int]:
    """Full-sample permutation test on the precomputed pooled distance matrix.

    Returns the observed statistic, the number of permuted statistics at least
    as large, and the number at most as large.
    """
    nx = len(x)
    n_all = z.shape[0]
    ny = n_all - nx
    d = cdist(z, z)

    s_xx = d[:nx, :nx].sum()
    s_yy = d[nx:, nx:].sum()
    s_xy = d[:nx, nx:].sum()
    test_stat = _energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny)

    permuted = _permuted_energy_stats(d, nx, permutations, rng)
    return test_stat, int(np.sum(permuted >= test_stat)), int(np.sum(permuted <= test_stat))


def _energy_test_chunked(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    *,
    chunk_size: int,
    chunk_iter: int,
) -> tuple[float, int, int]:
    """Chunked permutation loop: every statistic is estimated on sub-samples.

    Each estimate averages ``chunk_iter`` energy distances of random ``chunk_size``
    sub-samples of the two samples, and each permutation shuffles the pooled sample
    before estimating again.
    """
    nx = len(x)
    n_all = z.shape[0]

    def chunk_estimate(a: np.ndarray, b: np.ndarray) -> float:
        est = 0.0
        for _ in range(chunk_iter):
            idx_a = rng.choice(len(a), size=min(len(a), chunk_size), replace=False)
            idx_b = rng.choice(len(b), size=min(len(b), chunk_size), replace=False)
            est += energy_distance(a[idx_a], b[idx_b])
        return est / chunk_iter

    test_stat = chunk_estimate(x, y)
    count_ge = 0
    count_le = 0
    for _ in range(permutations):
        zp = z[rng.permutation(n_all)]
        stat = chunk_estimate(zp[:nx], zp[nx:])
        count_ge += stat >= test_stat
        count_le += stat <= test_stat
    return test_stat, count_ge, count_le


class PermutationResolution(NamedTuple):
    """What a permutation count can decide, from :func:`permutation_resolution`:
    the count, the smallest p-value it can return (``p_min``, also the
    smallest level at which the test can reject), and the spacing ``step`` of
    the attainable p-values near that floor."""

    permutations: int
    p_min: float
    step: float


def permutation_resolution(
    *,
    permutations: int | None = None,
    alpha: float | None = None,
    two_tailed: bool = False,
) -> PermutationResolution:
    """Map between permutation count and p-value floor/spacing of the energy test.

    Pass exactly one of ``permutations`` or ``alpha`` (keyword-only): returns
    ``PermutationResolution(permutations, p_min, step)`` with
    ``p_min = 1 / (1 + permutations)`` and ``step = p_min`` (one-tailed) or
    ``2 * p_min`` (two-tailed). When ``alpha`` is given, ``permutations`` is
    the smallest count that can reject at level ``alpha``.

    Parameters
    ----------
    permutations : int or None, optional
        Non-negative permutation count to describe.
    alpha : float or None, optional
        Target significance level strictly in ``(0, 1)``.
    two_tailed : bool, default=False
        Use the two-tailed spacing ``2 / (1 + permutations)``.

    Returns
    -------
    PermutationResolution
        ``(permutations, p_min, step)``.

    Raises
    ------
    ValueError
        If neither or both of ``permutations`` and ``alpha`` are given,
        ``permutations < 0``, or ``alpha`` is outside ``(0, 1)``.
    """
    if (permutations is None) == (alpha is None):
        raise ValueError("give exactly one of permutations and alpha")
    if alpha is not None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        permutations = max(0, math.ceil(1 / alpha) - 1)
        while 1 / (1 + permutations) > alpha:
            permutations += 1
        while permutations > 0 and 1 / permutations <= alpha:
            permutations -= 1
    elif permutations < 0:
        raise ValueError(f"permutations must be non-negative, not {permutations}")
    p_min = 1 / (1 + permutations)
    return PermutationResolution(int(permutations), p_min, (2 if two_tailed else 1) * p_min)


def _assemble_pvalue(
    test_stat: float,
    count_ge: int,
    count_le: int,
    *,
    permutations: int,
    two_tailed: bool,
    alpha: float,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Permutation p-value from the two tail counts.

    One-tailed: ``(1 + count_ge) / (1 + permutations)``. Two-tailed:
    ``(1 + min(2 min(count_ge, count_le), permutations)) / (1 + permutations)``,
    plus the overfit flag: the observed statistic lies in the lower tail of
    the permutation null at level ``alpha``, i.e. the lower-tail p-value
    ``(1 + count_le) / (1 + permutations)`` is at most ``alpha``. Below
    ``permutation_resolution(alpha=alpha).permutations`` the flag is always
    False; the public tests warn there (:func:`_warn_if_flag_cannot_fire`).
    """
    if not two_tailed:
        return float(test_stat), (1 + count_ge) / (1 + permutations)
    q = min(2 * min(count_ge, count_le), permutations)
    p_value = (1 + q) / (1 + permutations)
    overfit = (1 + count_le) / (1 + permutations) <= alpha
    return float(test_stat), float(p_value), bool(overfit)


def _warn_if_flag_cannot_fire(permutations: int, alpha: float) -> None:
    """UserWarning when the overfit flag cannot fire at ``alpha``: the
    lower-tail p-value is bounded below by ``1 / (1 + permutations)``, so
    fewer than ``permutation_resolution(alpha=alpha).permutations``
    permutations keep the flag False whatever the samples."""
    needed = permutation_resolution(alpha=alpha).permutations
    if permutations < needed:
        warnings.warn(
            f"permutations={permutations} cannot raise the overfit flag at "
            f"alpha={alpha}: the smallest lower-tail p-value is "
            f"1 / (1 + permutations) = {1 / (1 + permutations):.3g} > alpha. "
            f"Use permutations >= {needed} (permutation_resolution gives the count).",
            stacklevel=3,
        )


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


def _is_unit_variance(scale: ArrayLike | None) -> bool:
    """True for the ``"unit_variance"`` preset of `scale`, False for None or a numeric
    vector; any other string raises."""
    if not isinstance(scale, str):
        return False
    if scale != UNIT_VARIANCE:
        raise ValueError(
            f"scale must be None, a numeric vector, or '{UNIT_VARIANCE}', not {scale!r}"
        )
    return True


def _resolve_scale(scale: ArrayLike | None, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """``scale`` of the tests resolved to a numeric vector: the preset
    ``"unit_variance"`` is ``1 / std`` of every feature of the pooled sample
    (permutation-invariant, so the test stays exact), None and a numeric
    vector pass through :func:`_check_scale`."""
    if _is_unit_variance(scale):
        pooled_std = np.std(np.concatenate([x, y], axis=0), axis=0)
        if np.any(pooled_std == 0):
            raise ValueError(
                "a feature of the pooled sample has zero variance: "
                f"'{UNIT_VARIANCE}' is undefined for it"
            )
        scale = 1.0 / pooled_std
    return _check_scale(scale, x.shape[1])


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


def _spectrum_moments(a: np.ndarray) -> tuple[float, float, float]:
    """``(S2, S3, S4)``, the second, third and fourth power sums of the
    eigenvalues of the symmetric matrix ``a``, from ``B = a a`` through one
    float32 matmul: ``S2 = sum a_ij^2``, ``S3 = sum B_ij a_ij = tr a^3``,
    ``S4 = sum B_ij^2 = tr a^4``. The float32 product rounds at about
    ``n 2^-24`` relative (1e-6 at n = 10^4), far below what the skewness and
    kurtosis it feeds resolve; float64 would cost twice the time."""
    a32 = np.asarray(a, dtype=np.float32)
    b = a32 @ a32
    return float(np.sum(a * a)), float(np.einsum("ij,ij->", b, a32)), float(np.sum(b * b))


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


def _qf_sf(z: float, mu: np.ndarray) -> tuple[float, bool]:
    """Survival probability ``P(Q > z)`` for ``Q = sum_j mu_j (Z_j^2 - 1)``
    (``sum mu_j^2 = 1/2``) via Imhof's characteristic-function inversion
    (16-node Gauss-Legendre per oscillation period), returning ``(p, exact)``.
    Falls back to :func:`_three_moment_sf` with ``exact=False`` when
    ``n_panels * len(mu) > _QF_WORK``."""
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
    if n_panels * mu.size > _QF_WORK:
        s2, s3 = float(np.sum(mu**2)), float(np.sum(mu**3))
        return float(_three_moment_sf(z, math.sqrt(8.0) * s3 / s2**1.5)), False
    edges = np.arange(n_panels + 1) * panel
    mid = 0.5 * (edges[1:] + edges[:-1])
    # the GL nodes of every panel, (n_panels, 16); panels are evaluated in
    # chunks so that one chunk's (panels, nodes, terms) tensor stays bounded
    t = mid[:, None] + 0.5 * panel * _GL_NODES[None, :]
    total = 0.0
    per_chunk = max(1, int(2e7 // (_GL_NODES.size * mu.size)))
    weights = 0.5 * panel * _GL_WEIGHTS
    for c in range(0, n_panels, per_chunk):
        tt = t[c : c + per_chunk]
        arg = 2.0 * tt[:, :, None] * mu[None, None, :]
        theta = 0.5 * np.arctan(arg).sum(axis=2) - tt * (z + s)
        log_rho = 0.25 * np.log1p(arg**2).sum(axis=2)
        integrand = np.sin(theta) * np.exp(-log_rho) / tt
        total += float(np.sum(integrand * weights[None, :]))
    return min(max(0.5 + total / math.pi, 0.0), 1.0), True


def _check_law(law: str) -> None:
    if law not in NULL_LAWS:
        raise ValueError(f"law must be one of {NULL_LAWS}, not {law!r}")


class EnergyNull(NamedTuple):
    """Closed-form permutation null returned by :func:`energy_null`:
    observed ``stat``, exact permutation ``mean`` and ``sd``, standardized
    ``z``, selected ``law`` and its ``p``, ``p_rank_one``, plus spectral
    fields populated as required by ``law`` (``p_three_moment``,
    ``p_quadratic``, ``quadratic_exact``, ``skew``, ``kurtosis``,
    ``top_share``, ``d_eff``)."""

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
    kurtosis: float | None = None
    top_share: float | None = None
    d_eff: float | None = None


def energy_null(
    x: ArrayLike, y: ArrayLike, *, scale: ArrayLike | None = None, law: str = DEFAULT_NULL_LAW
) -> EnergyNull:
    """Closed-form permutation null of the energy distance between ``x`` and ``y``.

    Computes the exact permutation mean and standard deviation from sums of the
    double-centred pooled distance matrix, plus a floor-free p-value under the
    chosen spectral ``law``: ``'rank_one'`` (O(n^2) ``chi2_1`` bound),
    ``'three_moment'`` (O(n^3) skewness-matched ``chi2_d``), or ``'quadratic'``
    (Imhof inversion over all eigenvalues; falls back to three-moment past the
    work cap with ``quadratic_exact=False``). `docs/energy_theory.md`, section 5, gives the
    details.

    Parameters
    ----------
    x, y : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``.
    scale : array_like, {'unit_variance'}, or None, optional
        Per-feature multipliers or ``'unit_variance'``, as in :func:`energy_test`.
    law : {'three_moment', 'rank_one', 'quadratic'}, default='three_moment'
        Spectral law whose p-value is placed in ``p``.

    Returns
    -------
    EnergyNull
        Observed statistic, exact null moments, ``z``, ``p``, and law fields.

    Raises
    ------
    ValueError
        For invalid ``law``, mismatched shapes, non-finite/empty input, fewer
        than 4 pooled points, or zero pooled spread.
    """
    _check_law(law)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError(f"x and y must be at least 2D (N, D), not {x.shape} and {y.shape}")
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Input contains NaN or Inf")
    nx, ny = len(x), len(y)
    n = nx + ny
    if nx == 0 or ny == 0:
        raise ValueError("both samples must be non-empty")
    if n < 4:
        raise ValueError(f"the closed-form null needs at least 4 pooled points, not {n}")
    scale = _resolve_scale(scale, x, y)
    if scale is not None:
        x = x * scale
        y = y * scale
    d = cdist(np.concatenate([x, y]), np.concatenate([x, y]))
    centered = _centered_distances(d)
    mean, sd = _null_moments_from_sums(
        float(np.trace(centered)),
        float(np.sum(centered**2)),
        float(np.sum(np.diag(centered) ** 2)),
        nx,
        n,
    )
    if sd == 0:
        raise ValueError("the pooled sample has no spread: the permutation null is a single point")
    s_xx = d[:nx, :nx].sum()
    s_yy = d[nx:, nx:].sum()
    s_xy = d[:nx, nx:].sum()
    stat = float(_energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny))
    z = (stat - mean) / sd
    out = {
        "stat": stat,
        "mean": mean,
        "sd": sd,
        "z": z,
        "law": law,
        "p_rank_one": min(max(float(_rank_one_sf(z)), 0.0), 1.0),
    }
    if law == "rank_one":
        return EnergyNull(p=out["p_rank_one"], **out)
    s2, trace_cube, fourth = _spectrum_moments(centered)
    skew = _law_skew(trace_cube, s2)
    out.update(
        p_three_moment=min(max(float(_three_moment_sf(z, skew)), 0.0), 1.0),
        skew=skew,
        kurtosis=12.0 * fourth / s2**2,
        d_eff=8.0 / skew**2,
    )
    if law == "three_moment":
        return EnergyNull(p=out["p_three_moment"], **out)
    spectrum = np.linalg.eigvalsh(np.asarray(centered, dtype=np.float32)).astype(np.float64)[::-1]
    p_quadratic, quadratic_exact = _qf_sf(z, _qf_mu(spectrum, s2))
    out.update(
        p_quadratic=p_quadratic,
        quadratic_exact=quadratic_exact,
        top_share=float(spectrum[0] ** 2 / s2),
    )
    return EnergyNull(p=out["p_quadratic"], **out)


def energy_test(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    x: ArrayLike,
    y: ArrayLike,
    *,
    permutations: int = 200,
    rng: np.random.Generator | int | None = None,
    scale: ArrayLike | None = None,
    chunk_size: int | None = None,
    chunk_iter: int | None = None,
    two_tailed: bool = False,
    alpha: float = 0.05,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Two-sample permutation test on the energy distance.

    The pooled distance matrix is computed once; the energy distance of every
    relabelling of the pooled sample follows from one matrix product of its 0/1 membership
    mask with that matrix. Small p-values mean that the two samples are significantly
    different. The test is one-tailed by default; when ``two_tailed=True`` the p-value doubles
    the smaller tail and an ``overfit`` flag reports a statistic in the lower tail at level
    ``alpha``. With ``chunk_size`` and ``chunk_iter`` every distance is estimated on random
    sub-samples, at the cost ``O(chunk_size^2 * chunk_iter)`` instead of the square of the
    pooled size, and the test stays exact. `docs/energy_theory.md` (section 4) and
    `docs/energy_usage.md` give the details.

    Parameters
    ----------
    x, y : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``.
    permutations : int, default=200
        Number of random relabellings of the pooled sample that estimate the p-value; the
        p-value is a multiple of ``1 / (1 + permutations)`` and is never 0 (see
        :func:`permutation_resolution`).
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator for the relabellings, as `numpy.random.default_rng`
        takes one: a seed or a generator. None creates a fresh default generator.
    scale : array_like, {'unit_variance'}, or None, optional
        Positive per-feature multipliers ``(D,)`` applied before the distances, or
        ``'unit_variance'`` (pooled inverse std; permutation-invariant).
    chunk_size, chunk_iter : int or None, optional
        Sub-sample size and draw count for chunked estimation (provide both or
        neither).
    two_tailed : bool, default=False
        Return two-tailed p-value and lower-tail ``overfit`` flag.
    alpha : float, default=0.05
        Lower-tail level for ``overfit`` (two-tailed mode; warns if
        ``permutations < 1 / alpha - 1``).

    Returns
    -------
    test_stat : float
        Energy distance between ``x`` and ``y``.
    p_value : float
        One-tailed or two-tailed permutation p-value.
    overfit : bool, optional
        Returned only when ``two_tailed=True``.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of features differ, a sample is
        empty or holds a value that is not finite, ``scale`` or the chunk options are
        invalid, or ``two_tailed=True`` and ``alpha`` is outside ``(0, 1)``.
    """
    if two_tailed and not 0 < alpha < 1:
        raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
    if two_tailed:
        _warn_if_flag_cannot_fire(permutations, alpha)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError(f"x and y must be at least 2D (N, D), not {x.shape} and {y.shape}")
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Input contains NaN or Inf")
    scale = _resolve_scale(scale, x, y)
    if (chunk_size is None) != (chunk_iter is None):
        raise ValueError(
            "chunk_size and chunk_iter must be given together for chunked "
            "estimation, or both left as None"
        )

    rng = np.random.default_rng(rng)

    if scale is not None:
        x = x * scale
        y = y * scale
    z = np.concatenate((x, y), axis=0)

    if chunk_size is None:
        test_stat, count_ge, count_le = _energy_test_full(x, y, z, permutations, rng)
    else:
        test_stat, count_ge, count_le = _energy_test_chunked(
            x, y, z, permutations, rng, chunk_size=chunk_size, chunk_iter=chunk_iter
        )

    return _assemble_pvalue(
        test_stat, count_ge, count_le, permutations=permutations, two_tailed=two_tailed, alpha=alpha
    )
