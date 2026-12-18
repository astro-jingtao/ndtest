"""The infrastructure that the permutation tests of the package share.

A permutation test compares the observed statistic with the statistics of random relabellings of the pooled sample. Under the null hypothesis the two samples come from one distribution, the pooled sample is exchangeable, and the p-value of a tail, `(1 + number of relabellings whose statistic lies in the tail) / (1 + permutations)`, is exact at every sample size (Phipson & Smyth 2010): it is a multiple of `1 / (permutations + 1)` and it is never 0. The tests return the two one-sided p-values, `p_upper` and `p_lower`; the two-tailed p-value is `min(1, 2 min(p_upper, p_lower))`, exact in the same sense at the levels it can attain, with the floor `2 / (1 + permutations)`. :func:`permutation_resolution` converts between a number of relabellings and the smallest p-value it can return, in one or two tails.

The tests that use this module are :func:`ndtest.ks.ksnd2s` and :func:`ndtest.energy.energynd2s` on the CPU. The backends on a jax device draw their relabellings on the device.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

__all__ = ["PermutationResolution", "permutation_resolution"]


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
    """Map between permutation count and p-value floor/spacing of a permutation test.

    Pass exactly one of ``permutations`` or ``alpha`` (keyword-only): returns
    ``PermutationResolution(permutations, p_min, step)`` with
    ``p_min = 1 / (1 + permutations)`` and ``step = p_min``, or both
    ``2 / (1 + permutations)`` with ``two_tailed=True``, the two-tailed
    p-value being twice a one-sided one. When ``alpha`` is given,
    ``permutations`` is the smallest count whose p-value can reach ``alpha``.

    Parameters
    ----------
    permutations : int or None, optional
        Non-negative permutation count to describe.
    alpha : float or None, optional
        Target significance level strictly in ``(0, 1)``.
    two_tailed : bool, default=False
        Describe the two-tailed p-value, whose floor and step are both
        ``2 / (1 + permutations)``.

    Returns
    -------
    PermutationResolution
        ``(permutations, p_min, step)``.

    Raises
    ------
    ValueError
        If neither or both of ``permutations`` and ``alpha`` are given,
        ``permutations < 0``, or ``alpha`` is outside ``(0, 1)``.

    Examples
    --------
    The smallest count that can reject at level 0.05, and the floor of 200 relabellings:

    >>> permutation_resolution(alpha=0.05).permutations
    19
    >>> permutation_resolution(permutations=200).p_min
    0.004975124378109453
    >>> permutation_resolution(alpha=0.05, two_tailed=True).permutations
    39
    """
    if (permutations is None) == (alpha is None):
        raise ValueError("give exactly one of permutations and alpha")
    steps = 2 if two_tailed else 1
    if alpha is not None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        permutations = max(0, math.ceil(steps / alpha) - 1)
        while steps / (1 + permutations) > alpha:
            permutations += 1
        while permutations > 0 and steps / permutations <= alpha:
            permutations -= 1
    else:
        permutations = _check_nonnegative_int("permutations", permutations)
    p_min = min(1.0, steps / (1 + permutations))
    return PermutationResolution(int(permutations), p_min, p_min)


def _p_value(count: int, permutations: int) -> float:
    """The p-value of one tail of a permutation test: `(1 + count) / (1 + permutations)` in
    float64, with `count` the number of relabellings whose statistic is at least (the upper
    tail) or at most (the lower tail) the observed one. The relabellings are compared as
    whole numbers wherever the statistic is one, so a tie with the observed statistic counts
    in both tails."""
    if permutations < 0:
        raise ValueError(f"permutations must be non-negative, not {permutations}")
    return (1 + count) / (1 + permutations)


def _assemble_pvalue(
    test_stat: float, count_ge: int, count_le: int, *, permutations: int
) -> tuple[float, float, float]:
    """The two one-sided permutation p-values from the tail counts: `(statistic, p_upper,
    p_lower)`, with `p_upper = (1 + count_ge) / (1 + permutations)` the probability of a
    relabelling at least as extreme upward and `p_lower = (1 + count_le) / (1 + permutations)`
    the one of a relabelling at least as extreme downward. The side of the null on which the
    observed statistic lies is the smaller of the two, and the two-tailed p-value is
    `min(1, 2 min(p_upper, p_lower))`."""
    return float(test_stat), _p_value(count_ge, permutations), _p_value(count_le, permutations)


def _relabellings(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """`count` random relabellings of a pooled sample of `n` points as index permutations of
    shape `(count, n)`: the first n1 entries of a row name the pooled points that form the
    first sample of that relabelling, counted from the first point of the first sample given.
    A block of `count` relabellings gives the same rows as one at a time, in the same order."""
    return rng.permuted(np.broadcast_to(np.arange(n), (count, n)), axis=1)


def _fresh_seed() -> int:
    """A seed for a generator that takes an integer, drawn from a generator of its own so that
    the global random state of numpy is left untouched."""
    return int(np.random.default_rng().integers(2**31 - 1))


def _check_positive_int(name: str, value: object) -> int:
    """Validate a positive integer parameter (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive int, not {value!r}")
    return int(value)


def _check_optional_positive_int(name: str, value: int | None) -> int | None:
    """Validate an optional positive integer parameter: None passes, the rest is
    `_check_positive_int`."""
    return None if value is None else _check_positive_int(name, value)


def _check_nonnegative_int(name: str, value: object) -> int:
    """Validate a non-negative integer parameter (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, not {value!r}")
    return int(value)


def _check_optional_nonnegative_int(name: str, value: int | None) -> int | None:
    """Validate an optional non-negative integer parameter: None passes, the rest is
    `_check_nonnegative_int`."""
    return None if value is None else _check_nonnegative_int(name, value)
