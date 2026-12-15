"""The infrastructure that the permutation tests of the package share.

A permutation test compares the observed statistic with the statistics of random relabellings of the pooled sample. Under the null hypothesis the two samples come from one distribution, the pooled sample is exchangeable, and the p-value `(1 + number of relabellings whose statistic is at least the observed one) / (1 + permutations)` is exact at every sample size (Phipson & Smyth 2010): it is a multiple of `1 / (permutations + 1)` and it is never 0. :func:`permutation_resolution` converts between a number of relabellings and the smallest p-value it can return. The two-tailed mode doubles the smaller of the two tails and reports a statistic in the lower tail, the two samples closer together than random relabellings make them, as an `overfit` flag at a level `alpha`.

The tests that use this module are :func:`ndtest.ks.ksnd2s` and :func:`ndtest.energy.energynd2s` on the CPU. The backends on a jax device draw their relabellings on the device.
"""

from __future__ import annotations

import math
from typing import NamedTuple
import warnings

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

    Examples
    --------
    The smallest count that can reject at level 0.05, and the floor of 200 relabellings:

    >>> permutation_resolution(alpha=0.05).permutations
    19
    >>> permutation_resolution(permutations=200).p_min
    0.004975124378109453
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
    else:
        permutations = _check_nonnegative_int("permutations", permutations)
    p_min = 1 / (1 + permutations)
    return PermutationResolution(int(permutations), p_min, (2 if two_tailed else 1) * p_min)


def _p_value(count: int, permutations: int) -> float:
    """The p-value of a permutation test: `(1 + count) / (1 + permutations)` in float64, with
    `count` the number of relabellings whose statistic is at least the observed one. The
    relabellings are compared as whole numbers wherever the statistic is one, so a tie with
    the observed statistic counts."""
    if permutations < 0:
        raise ValueError(f"permutations must be non-negative, not {permutations}")
    return (1 + count) / (1 + permutations)


def _two_tailed_p_value(count_ge: int, count_le: int, permutations: int) -> float:
    """The two-tailed p-value of a permutation test: `(1 + min(2 min(count_ge, count_le),
    permutations)) / (1 + permutations)`, twice the smaller of the two tails, capped at the
    number of relabellings (the formula of ``pted`` 1.4.1)."""
    if permutations < 0:
        raise ValueError(f"permutations must be non-negative, not {permutations}")
    return (1 + min(2 * min(count_ge, count_le), permutations)) / (1 + permutations)


def _assemble_pvalue(
    test_stat: float,
    count_ge: int,
    count_le: int,
    *,
    permutations: int,
    two_tailed: bool,
    alpha: float,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Permutation p-value from the two tail counts, one- or two-tailed, with the ``overfit``
    flag of the two-tailed mode: the observed statistic lies in the lower tail of the
    permutation null at level ``alpha``. Below
    ``permutation_resolution(alpha=alpha).permutations`` the flag is always False; the public
    tests warn there (:func:`_warn_if_flag_cannot_fire`)."""
    if not two_tailed:
        return float(test_stat), _p_value(count_ge, permutations)
    return (
        float(test_stat),
        _two_tailed_p_value(count_ge, count_le, permutations),
        _p_value(count_le, permutations) <= alpha,
    )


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
