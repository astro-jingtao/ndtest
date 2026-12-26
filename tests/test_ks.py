"""Tests of the two-sample Kolmogorov-Smirnov test on the CPU: the two-dimensional kernel, the
test of any number of dimensions and its routes."""

import inspect
import itertools
import threading
import time
import warnings

from joblib import Parallel, effective_n_jobs
import numpy as np
import pytest
from scipy.stats import ks_2samp, kstwo, kstwobign, pearsonr

from ndtest.energy import energynd2s
import ndtest.ks
from ndtest.ks import (
    _COUNT_ENTRIES,
    _INDICATOR_ENTRIES,
    _block_rows,
    _eval1,
    _eval3,
    _eval4,
    _kernel1_numerators,
    _kernel3_numerators,
    _kernel4_numerators,
    _label_rows,
    _plan3,
    _plan4,
    _product_numerators,
    _ranks,
    _relabeled_numerator,
    _sorted1,
    _sorted_labels,
    _sorted_pooled,
    _split_labels,
    _Workspace,
    avgmaxdist,
    dense_rank,
    ksnd2s,
    maxdist_wrapper,
)
from ndtest.maxdist import maxdist
from ndtest.permutation import permutation_resolution


def sample(rng, n, center=(0.0, 0.0)):
    """Draw one sample whose x coordinates stay distinct."""
    x = center[0] + rng.permutation(n) + rng.uniform(0.05, 0.95, size=n)
    y = center[1] + rng.normal(size=n)
    return x, y


def tied_sample(rng, n, values=5):
    """Draw one sample from a small grid, so that many coordinates coincide."""
    x = rng.integers(0, values, size=n).astype(float)
    y = rng.integers(0, values, size=n).astype(float)
    return x, y


@pytest.fixture
def two_samples():
    rng = np.random.default_rng(0)
    return sample(rng, 300), sample(rng, 350)


class TestDocumentedUsage:
    def test_readme_example(self):
        rng = np.random.default_rng(0)
        x1 = rng.normal(size=(1000, 2))
        x2 = rng.normal(size=(1000, 2))
        D, p, _ = ksnd2s(x1, x2)
        assert 0 <= D <= 1
        assert 1 / 201 <= p <= 1
        # the analytic approximation is the explicit choice of two dimensions
        D, p, _ = ksnd2s(x1, x2, permutations=None)
        assert 0 <= D <= 1
        assert 0 <= p <= 1
        x1 = rng.normal(size=(1000, 3))
        x2 = rng.normal(size=(1000, 3)) + 0.1
        D, p, _ = ksnd2s(x1, x2, permutations=200, rng=0)
        assert 0 <= D <= 1
        assert 0 <= p <= 1

    def test_the_default_count_of_relabellings_is_200_on_every_test(self):
        for test in (ksnd2s, energynd2s):
            parameters = inspect.signature(test).parameters
            assert parameters["permutations"].default == 200, test.__name__


class TestStatistic:
    """The statistic of the two-dimensional kernel, through `maxdist_wrapper` and `avgmaxdist`."""

    def test_separated_samples_give_the_largest_possible_difference(self):
        rng = np.random.default_rng(2)
        x1, y1 = sample(rng, 200)
        x2, y2 = sample(rng, 300, center=(1000.0, 50.0))
        assert maxdist_wrapper(x1, y1, x2, y2) == 1.0

    def test_agrees_with_the_definition(self, two_samples, reference_maxdist):
        first, second = (np.column_stack(part) for part in two_samples)
        x1, y1, x2, y2 = (*first.T, *second.T)
        assert maxdist_wrapper(x1, y1, x2, y2) == pytest.approx(reference_maxdist(first, second))
        assert maxdist_wrapper(x2, y2, x1, y1) == pytest.approx(reference_maxdist(second, first))
        expected = (reference_maxdist(first, second) + reference_maxdist(second, first)) / 2
        assert avgmaxdist(x1, y1, x2, y2) == pytest.approx(expected, rel=1e-12)

    def test_agrees_with_the_definition_on_tied_coordinates(self, reference_maxdist):
        rng = np.random.default_rng(9)
        (x1, y1), (x2, y2) = tied_sample(rng, 60), tied_sample(rng, 80)
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        assert maxdist_wrapper(x1, y1, x2, y2) == pytest.approx(
            reference_maxdist(first, second), rel=1e-12
        )
        assert maxdist_wrapper(x2, y2, x1, y1) == pytest.approx(
            reference_maxdist(second, first), rel=1e-12
        )

    def test_agrees_with_the_definition_beyond_single_precision(self, reference_maxdist):
        """Coordinates 1e-3 apart around 1e6 collapse to one value in single precision only."""
        rng = np.random.default_rng(11)
        x1, y1 = 1e6 + rng.normal(size=(2, 120)) * 1e-3
        x2, y2 = 1e6 + rng.normal(size=(2, 90)) * 1e-3
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        assert maxdist_wrapper(x1, y1, x2, y2) == pytest.approx(
            reference_maxdist(first, second), rel=1e-12
        )
        assert maxdist_wrapper(x2, y2, x1, y1) == pytest.approx(
            reference_maxdist(second, first), rel=1e-12
        )

    def test_tied_coordinates_do_not_depend_on_the_order_of_the_points(self):
        rng = np.random.default_rng(8)
        x1, y1 = tied_sample(rng, 60)
        x2, y2 = tied_sample(rng, 80)
        statistic = maxdist_wrapper(x1, y1, x2, y2)
        for _ in range(20):
            order1, order2 = rng.permutation(60), rng.permutation(80)
            assert maxdist_wrapper(x1[order1], y1[order1], x2[order2], y2[order2]) == statistic

    def test_average_does_not_depend_on_sample_order(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        assert avgmaxdist(x1, y1, x2, y2) == avgmaxdist(x2, y2, x1, y1)

    def test_every_quadrant_takes_the_absolute_difference_of_the_fractions(self):
        # the first sample: (-1, -1) twice and (0, 0) twice; the second sample: (-1, -1) twice,
        # (-1, 1) and (1, -1). At the origin (-1, -1) of the first sample the quadrant above and
        # to the right holds two of the four points of the first sample and none of the second
        # sample: one half, the largest absolute difference over the origins and the quadrants.
        # The origin is counted in its own quadrant, where both samples hold two of four points
        x1, y1 = np.array([-1.0, -1.0, 0.0, 0.0]), np.array([-1.0, -1.0, 0.0, 0.0])
        x2, y2 = np.array([-1.0, -1.0, -1.0, 1.0]), np.array([-1.0, -1.0, 1.0, -1.0])
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.5
        assert maxdist_wrapper(x2, y2, x1, y1) == 0.5


class TestAnalyticPValue:
    """The analytic p-value, `permutations=None`: the approximation of Press et al. (2007) in
    two dimensions and the classic statistic's distribution at the effective sample size in
    one dimension."""

    def test_is_the_approximation_of_press_2007(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        n1, n2 = len(x1), len(x2)
        D, p, _ = ksnd2s(np.column_stack([x1, y1]), np.column_stack([x2, y2]), permutations=None)
        sqen = np.sqrt(n1 * n2 / (n1 + n2))
        r = np.sqrt(1 - 0.5 * (pearsonr(x1, y1)[0] ** 2 + pearsonr(x2, y2)[0] ** 2))
        expected = kstwobign.sf(D * sqen / (1 + r * (0.25 - 0.75 / sqen)))
        assert p == pytest.approx(expected, rel=1e-12)

    def test_is_finite_for_a_linear_coordinate(self):
        rng = np.random.default_rng(12)
        x1, x2 = rng.normal(size=(2, 300))
        _, p, _ = ksnd2s(
            np.column_stack([x1, 2 * x1]), np.column_stack([x2, -3 * x2]), permutations=None
        )
        assert np.isfinite(p)

    def test_rejects_at_about_its_level(self):
        # the approximation holds around the usual levels: at 0.05 it rejects about 7% of the
        # null pairs of 1,000 points; 300 datasets have a binomial standard error of 1.5 points
        rng = np.random.default_rng(16)
        small = 0
        for _ in range(300):
            first, second = rng.normal(size=(2, 1000, 2))
            _, p, _ = ksnd2s(first, second, permutations=None)
            small += p <= 0.05
        assert 0.02 <= small / 300 <= 0.12

    def test_one_dimension_is_kstwo_at_the_effective_sample_size(self):
        # the p-value is the survival function of the classic two-sided statistic of
        # round(n1 n2 / (n1 + n2)) points, on every route; D lies at most at the classic
        # statistic, so its p-value lies at least at that one under the same formula
        rng = np.random.default_rng(5)
        x1, x2 = rng.normal(size=(120, 1)), rng.normal(size=(150, 1)) + 0.1
        n_eff = round(120 * 150 / 270)
        for method in ("auto", "kernel", "matmul"):
            D, p, p_lower = ksnd2s(x1, x2, permutations=None, method=method)
            assert p == kstwo.sf(D, n_eff)
            assert p_lower is None
        classic = ks_2samp(x1[:, 0], x2[:, 0], method="asymp").statistic
        assert p >= kstwo.sf(classic, n_eff)
        # the two points of 1 + 1 round to an effective size of 0: the p-value stays defined
        # and is 1, the observed split being one of the two of the pooled sample
        assert ksnd2s([[0.0]], [[1.0]], permutations=None)[1] == 1.0

    def test_one_dimension_tracks_the_exact_test(self):
        # against the exact null, read from 200,000 relabellings of a pooled sample of 100 +
        # 100 points (standard error 0.04 points at 0.05), the p-value rejects at the level
        # of the exact test to within 0.4 points at 0.05 and never more than it at 0.01
        n = 100
        rng = np.random.default_rng(27)
        labels = rng.permuted(np.broadcast_to(np.arange(2 * n), (200_000, 2 * n)), axis=1)
        first = np.zeros((200_000, 2 * n), dtype=np.int32)
        first[np.arange(200_000)[:, None], labels[:, :n]] = 1
        ranks = np.arange(2 * n, dtype=np.int32)
        numerators = np.asarray(ndtest.ks.ksnd1eval(ranks, first.T, n))
        d = (numerators[0] + numerators[1]) / (2 * n * n)
        values, inverse, counts = np.unique(d, return_inverse=True, return_counts=True)
        p = kstwo.sf(values, round(n / 2))[inverse]
        exact = (np.cumsum(counts[::-1])[::-1] / len(d))[inverse]
        assert abs(np.mean(p <= 0.05) - np.mean(exact <= 0.05)) <= 0.004
        assert np.mean(p <= 0.01) <= np.mean(exact <= 0.01)


class TestTwoDimensionalKernelRoute:
    """`ksnd2s` in two dimensions with relabellings: the kernel draws its relabellings one at
    a time, through `_relabelling_counts`, unlike every other route."""

    def test_identical_tied_samples_give_zero_and_count_every_relabelling(self):
        # every relabelling of one sample gives the same statistic, so the ties with the
        # observed statistic are relabellings at or above it
        rng = np.random.default_rng(10)
        x, y = tied_sample(rng, 300)
        statistic, p, _ = ksnd2s(np.column_stack([x, y]), np.column_stack([x, y]), permutations=100)
        assert statistic == 0.0
        assert p == 1.0

    def test_runs_in_threads_by_default(self, two_samples, monkeypatch):
        (x1, y1), (x2, y2) = two_samples
        backends = []

        def spy(**kwargs):
            backends.append(kwargs["backend"])
            return Parallel(**kwargs)

        monkeypatch.setattr("ndtest.ks.Parallel", spy)
        ksnd2s(
            np.column_stack([x1, y1]),
            np.column_stack([x2, y2]),
            permutations=10,
            n_jobs=2,
            rng=0,
        )
        assert backends == ["threading"]

    def test_leaves_the_global_random_state_alone(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        np.random.seed(0)
        expected = np.random.random()
        np.random.seed(0)
        ksnd2s(np.column_stack([x1, y1]), np.column_stack([x2, y2]), permutations=20)
        assert np.random.random() == expected

    def test_p_value_is_calibrated_under_the_null(self):
        # under the null the pooled sample is exchangeable and the p-value is uniform, so 5% of
        # the datasets give p <= 0.05; 300 datasets have a binomial standard error of 1.3 points
        rng = np.random.default_rng(15)
        small = 0
        for _ in range(300):
            first, second = rng.normal(size=(2, 40, 2))
            _, p, _ = ksnd2s(first, second, permutations=99, rng=rng)
            small += p <= 0.05
        assert 0.01 <= small / 300 <= 0.10


class TestPermutationStatistic:
    def test_a_relabelling_equals_the_statistic_of_the_two_relabelled_samples(self):
        rng = np.random.default_rng(14)
        (x1, y1), (x2, y2) = tied_sample(rng, 60), tied_sample(rng, 80)
        pooled = _sorted_pooled(x1, y1, x2, y2)
        pooled_x, pooled_y = np.concatenate([x1, x2]), np.concatenate([y1, y2])
        for _ in range(20):
            # the entries of the relabelling name pooled points in the order of the input
            relabelling = rng.permutation(140)
            first, second = relabelling[:60], relabelling[60:]
            expected = round(
                avgmaxdist(pooled_x[first], pooled_y[first], pooled_x[second], pooled_y[second])
                * 2
                * 60
                * 80
            )
            assert _relabeled_numerator(pooled, relabelling) == expected


class TestOneSidedPValues:
    """The two p-values are those of the upper and of the lower tail of the permutation
    null, as in `energynd2s`; the two-tailed p-value, `min(1, 2 min(p_upper, p_lower))`, is
    formed from them."""

    @staticmethod
    def _relabelling_numerators(monkeypatch, numerators) -> None:
        """Make the relabellings of the two-dimensional kernel return the statistics
        `numerators` in turn, starting again at the first in every call."""
        following = itertools.cycle(numerators)
        monkeypatch.setattr(ndtest.ks, "_relabeled_numerator", lambda *args: next(following))

    @staticmethod
    def _two_tailed(p_upper: float, p_lower: float) -> float:
        return min(1.0, 2.0 * min(p_upper, p_lower))

    def test_counts_to_pvalues(self, monkeypatch, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        d, p_upper0, p_lower0 = ksnd2s(first, second, permutations=0)
        assert p_upper0 == p_lower0 == 1.0
        observed = round(d * 2 * 300 * 350)
        P = 99
        # observed above 79 of 99 relabelled statistics: it lies toward the high end
        self._relabelling_numerators(monkeypatch, [observed - 1] * 79 + [observed + 1] * 20)
        stat, p_upper, p_lower = ksnd2s(first, second, permutations=P, rng=0)
        assert stat == d
        assert p_upper == pytest.approx((1 + 20) / (1 + P))
        assert p_lower == pytest.approx((1 + 79) / (1 + P))
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 * 21 / (1 + P))
        assert p_upper.dtype == p_lower.dtype == np.float64
        # both tails sizable: 50 relabellings above and 49 below, the doubled smaller
        # tail is capped at 1
        self._relabelling_numerators(monkeypatch, [observed - 1] * 49 + [observed + 1] * 50)
        p_upper, p_lower = ksnd2s(first, second, permutations=P, rng=0)[1:]
        assert (p_upper, p_lower) == (pytest.approx(51 / 100), pytest.approx(50 / 100))
        assert self._two_tailed(p_upper, p_lower) == 1.0
        # observed at the bottom of the null: the lower side, the two-tailed floor
        self._relabelling_numerators(monkeypatch, [observed + 1] * P)
        p_upper, p_lower = ksnd2s(first, second, permutations=P, rng=0)[1:]
        assert p_upper == 1.0
        assert p_lower == pytest.approx(1 / (1 + P))
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(
            permutation_resolution(permutations=P, two_tailed=True).p_min
        )
        # ties count in both tails: the two sides count the same and the two-tailed p is 1
        self._relabelling_numerators(monkeypatch, [observed] * P)
        p_upper, p_lower = ksnd2s(first, second, permutations=P, rng=0)[1:]
        assert p_upper == p_lower == 1.0

    def test_matrix_products_route_counts_both_tails(self, monkeypatch):
        rng = np.random.default_rng(40)
        x1, x2 = rng.normal(size=(30, 5)), rng.normal(size=(40, 5)) + 0.5
        P = 99
        # the statistic of every split as two whole numbers over n1 n2 whose sum is the
        # numerator: the observed split, then 98 relabellings above it and one below it
        half = 50
        numerators = np.full((2, 1 + P), half, dtype=np.int64)
        numerators[:, 1:] = half + 1
        numerators[:, P] = half - 1
        monkeypatch.setattr(ndtest.ks, "_product_numerators", lambda *args, **kwargs: numerators)
        stat, p_upper, p_lower = ksnd2s(x1, x2, permutations=P, rng=0)
        assert stat == np.float64(2 * half / (2 * 30 * 40))
        assert p_upper == pytest.approx((1 + 98) / (1 + P))
        assert p_lower == pytest.approx(2 / (1 + P))

    def test_the_analytic_p_value_has_no_lower_tail(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        _, p_upper, p_lower = ksnd2s(first, second, permutations=None)
        assert 0 <= p_upper <= 1
        assert p_lower is None

    def test_any_count_is_accepted_without_a_warning(self, monkeypatch, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        d, _, _ = ksnd2s(first, second, permutations=0)
        observed = round(d * 2 * 300 * 350)
        self._relabelling_numerators(monkeypatch, [observed + 1] * 30)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, p_upper, p_lower = ksnd2s(first, second, permutations=18)
            assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 / 19)
            _, p_upper, p_lower = ksnd2s(first, second, permutations=1)
            assert self._two_tailed(p_upper, p_lower) == pytest.approx(1.0)

    def test_identical_samples_are_in_the_lower_tail(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(120, 2))
        stat, p_upper, p_lower = ksnd2s(x, x, permutations=200, rng=0)
        assert stat == 0.0
        assert p_upper == 1.0
        assert p_lower == pytest.approx(1 / 201)
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 / 201)
        # the same in the matrix-product route and in five dimensions
        assert ksnd2s(x, x, permutations=200, rng=0, method="matmul")[1:] == (p_upper, p_lower)
        x5 = rng.normal(size=(60, 5))
        assert ksnd2s(x5, x5, permutations=99, rng=0)[1:] == (1.0, pytest.approx(1 / 100))

    def test_shifted_samples_small_p_upper_tail(self):
        rng = np.random.default_rng(42)
        x1 = rng.normal(size=(200, 2))
        x2 = rng.normal(size=(200, 2)) + 2.0
        _, p_upper, p_lower = ksnd2s(x1, x2, permutations=200, rng=0)
        assert p_upper == pytest.approx(1 / 201)
        assert p_lower == 1.0
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 / 201)

    def test_routes_and_job_counts_agree(self):
        rng = np.random.default_rng(43)
        x1, x2 = rng.normal(size=(60, 2)), rng.normal(size=(80, 2)) + 0.3
        kernel = ksnd2s(x1, x2, permutations=40, rng=7, method="kernel")
        products = ksnd2s(x1, x2, permutations=40, rng=7, method="matmul")
        assert kernel[0] == pytest.approx(products[0], rel=1e-12)
        assert kernel[1:] == products[1:]
        parallel = ksnd2s(x1, x2, permutations=40, rng=7, n_jobs=2)
        assert parallel[1:] == kernel[1:]

    def test_size_and_sides_under_the_null(self):
        # under H0 the two-tailed p-value formed from the two rejects at the level 0.05 with
        # the probability 0.04 (4 of the 100 attainable p-values at most 0.05 with 99
        # relabellings); the observed statistic falls on either side of the null about half
        # of the time
        rng = np.random.default_rng(44)
        rejected = 0
        sides = {"lower": 0, "upper": 0}
        for _ in range(200):
            x1 = rng.normal(size=(100, 2))
            x2 = rng.normal(size=(100, 2))
            _, p_upper, p_lower = ksnd2s(x1, x2, permutations=99, rng=rng)
            rejected += self._two_tailed(p_upper, p_lower) <= 0.05
            if p_upper != p_lower:
                sides["upper" if p_upper < p_lower else "lower"] += 1
        assert rejected <= 22
        assert 65 <= sides["lower"] <= 135
        assert 65 <= sides["upper"] <= 135


class TestKsnd2s:
    """The test of any number of dimensions on the CPU."""

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize("dims", [1, 3, 4, 5])
    def test_agrees_with_the_definition(self, dims, tie, reference_avgmaxdist):
        rng = np.random.default_rng(21)
        n1, n2 = 50, 70
        if tie:
            x1 = rng.integers(0, 4, size=(n1, dims)).astype(float)
            x2 = rng.integers(0, 4, size=(n2, dims)).astype(float)
        else:
            x1 = rng.normal(size=(n1, dims))
            x2 = rng.normal(size=(n2, dims)) + 0.2
        statistic = ksnd2s(x1, x2, permutations=5, rng=0)[0]
        assert statistic == pytest.approx(reference_avgmaxdist(x1, x2), rel=1e-12)

    def test_the_size_of_a_block_does_not_change_the_result(self, monkeypatch):
        # the default block holds a few hundred origins; the smallest budget walks one at a time
        rng = np.random.default_rng(22)
        x1, x2 = rng.normal(size=(300, 3)), rng.normal(size=(400, 3))
        expected = ksnd2s(x1, x2, permutations=50, rng=1)
        assert expected[1] > 1 / 51
        monkeypatch.setattr("ndtest.ks._INDICATOR_ENTRIES", 7)
        monkeypatch.setattr("ndtest.ks._COUNT_ENTRIES", 8)
        assert ksnd2s(x1, x2, permutations=50, rng=1) == expected

    def test_p_value_is_on_the_grid_of_its_count(self):
        rng = np.random.default_rng(23)
        x1, x2 = rng.normal(size=(100, 3)), rng.normal(size=(150, 3))
        _, p, _ = ksnd2s(x1, x2, permutations=40, rng=0)
        assert 1 / 41 <= p <= 1
        assert p * 41 == pytest.approx(round(p * 41))

    def test_zero_permutations_give_the_statistic_with_p_one(self):
        rng = np.random.default_rng(23)
        x1, x2 = rng.normal(size=(100, 3)), rng.normal(size=(150, 3)) + 0.3
        statistic, p, _ = ksnd2s(x1, x2, permutations=0)
        assert statistic == ksnd2s(x1, x2, permutations=40, rng=0)[0]
        assert p == 1.0

    def test_n_jobs_does_not_change_the_result(self):
        rng = np.random.default_rng(24)
        x1, x2 = rng.normal(size=(400, 3)), rng.normal(size=(400, 3))
        expected = ksnd2s(x1, x2, permutations=30, rng=1)
        assert expected[1] > 1 / 31
        assert ksnd2s(x1, x2, permutations=30, rng=1, n_jobs=2) == expected
        assert ksnd2s(x1, x2, permutations=30, rng=1, n_jobs=-1) == expected

    def test_zero_jobs_are_refused(self):
        rng = np.random.default_rng(27)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        with pytest.raises(ValueError, match="non-zero"):
            ksnd2s(x1, x2, permutations=5, rng=0, n_jobs=0)

    def test_a_negative_job_count_reads_as_in_joblib(self, monkeypatch):
        # -2 is all CPUs but one on every route, as joblib reads a negative count, and not
        # two jobs: the matrix-product route, which splits the origins itself, asks joblib
        # for the count joblib would use; the kernel routes hand the count over as it is
        rng = np.random.default_rng(45)
        x1, x2 = rng.normal(size=(60, 2)), rng.normal(size=(80, 2)) + 0.3
        asked = []

        def spy(**kwargs):
            asked.append(kwargs["n_jobs"])
            return Parallel(**kwargs)

        monkeypatch.setattr("ndtest.ks.Parallel", spy)
        serial = ksnd2s(x1, x2, permutations=40, rng=7, method="matmul")
        assert ksnd2s(x1, x2, permutations=40, rng=7, n_jobs=-2, method="matmul") == serial
        # the matrix-product route asks joblib for the count joblib would use; with one job,
        # as on a machine of two cores where all CPUs but one is one, it runs the
        # relabellings itself and dispatches nothing
        jobs = effective_n_jobs(-2)
        assert asked == ([jobs] if jobs > 1 else [])
        asked.clear()
        assert ksnd2s(x1, x2, permutations=40, rng=7, n_jobs=-2, method="kernel")[1:] == serial[1:]
        assert asked == [-2]

    def test_identical_tied_samples_give_zero(self):
        rng = np.random.default_rng(25)
        x = rng.integers(0, 5, size=(400, 3)).astype(float)
        statistic, p, _ = ksnd2s(x, x, permutations=20, rng=0)
        assert statistic == 0.0
        assert p == 1.0

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize("dims", [1, 2, 3])
    def test_is_invariant_to_strictly_increasing_transformations_of_each_coordinate(
        self, dims, tie
    ):
        # only the ranks along each coordinate enter, and a strictly increasing transformation
        # keeps every rank, ties included
        rng = np.random.default_rng(28)
        x1, x2 = rng.normal(size=(60, dims)), rng.normal(size=(80, dims)) + 0.2
        if tie:
            x1, x2 = np.round(x1, 1), np.round(x2, 1)
        res = ksnd2s(x1, x2, permutations=0)
        moved = [np.column_stack([np.exp(x[:, dim]) for dim in range(dims)]) for x in (x1, x2)]
        assert ksnd2s(*moved, permutations=0) == res

    def test_a_decreasing_transformation_can_change_the_statistic(self):
        # an orthant is closed below the origin and open above it, so an origin lies in its own
        # orthant. The origin (1, 1) of the second sample lies below and left of its two partners
        # and of every point of the first sample: above and to the right of it the first sample
        # has all three of its points and the second two, 1 against 2/3. A decreasing
        # transformation of both coordinates moves the two partners into the orthant of the
        # origin, together with one point of the first sample: 1 against 1/3
        first = np.array([[0.0, 2.0], [4.0, 4.0], [3.0, 0.0]])
        second = np.array([[5.0, 5.0], [1.0, 1.0], [2.0, 3.0]])
        assert ksnd2s(first, second, permutations=0)[0] == pytest.approx(1 / 3)
        assert ksnd2s(-first, -second, permutations=0)[0] == pytest.approx(1 / 2)

    @pytest.mark.parametrize("dims", [2, 3])
    def test_a_decreasing_transformation_of_a_tied_coordinate_can_change_the_statistic(self, dims):
        # with a tie the points that share the coordinate of an origin lie on the side of the
        # origin, and a decreasing transformation moves them to the other side
        rng = np.random.default_rng(1)
        x1, x2 = rng.normal(size=(60, dims)), rng.normal(size=(80, dims))
        x1[:, 0], x2[:, 0] = np.round(x1[:, 0], 1), np.round(x2[:, 0], 1)
        statistic = ksnd2s(x1, x2, permutations=0)[0]
        x1[:, 0], x2[:, 0] = -x1[:, 0], -x2[:, 0]
        moved_statistic = ksnd2s(x1, x2, permutations=0)[0]
        assert round(moved_statistic * 2 * 60 * 80) != round(statistic * 2 * 60 * 80)

    @pytest.mark.parametrize("dims", [2, 3])
    def test_every_orthant_takes_the_absolute_difference_of_the_fractions(self, dims):
        # the sample of the test of the kernel: above and to the right of (-1, -1) the first
        # sample has two points of four and the second none, one half
        first = np.array([[-1.0, -1.0], [-1.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
        second = np.array([[-1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]])
        if dims == 3:
            first = np.column_stack([first, np.zeros(4)])
            second = np.column_stack([second, np.zeros(4)])
        assert ksnd2s(first, second, permutations=0)[0] == pytest.approx(1 / 2)

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize("dims", [1, 2, 3])
    def test_is_the_average_of_the_largest_absolute_differences_of_the_two_directions(
        self, dims, tie, reference_maxdist
    ):
        rng = np.random.default_rng(29)
        n1, n2 = 40, 60
        if tie:
            x1 = rng.integers(0, 4, size=(n1, dims)).astype(float)
            x2 = rng.integers(0, 4, size=(n2, dims)).astype(float)
        else:
            x1 = rng.normal(size=(n1, dims))
            x2 = rng.normal(size=(n2, dims)) + 0.2
        statistic = ksnd2s(x1, x2, permutations=0)[0]
        expected = (reference_maxdist(x1, x2) + reference_maxdist(x2, x1)) / 2
        assert statistic == pytest.approx(expected, rel=1e-12, abs=1e-12)

    @pytest.mark.parametrize("tie", [False, True])
    def test_in_one_dimension_the_larger_direction_is_the_statistic_of_scipy(self, tie):
        # in one dimension both orthants of an origin give the same absolute difference, so a
        # direction is the largest absolute difference of the two empirical distribution
        # functions over the points of one sample. Ranging over the points of both samples
        # gives the one-dimensional Kolmogorov-Smirnov statistic; the test returns the average
        # of the two directions, which is at most that statistic
        rng = np.random.default_rng(30)
        for _ in range(20):
            n1, n2 = rng.integers(20, 120, size=2)
            x1, x2 = rng.normal(size=n1), rng.normal(size=n2) + 0.3
            if tie:
                x1, x2 = np.round(x1, 1), np.round(x2, 1)
            first, second = x1[:, None], x2[:, None]
            labels = _split_labels(n1, n2, 0, None).T
            numerators = _product_numerators(
                _ranks(first, second), labels, n1, n_jobs=1, backend=None
            )
            expected = ks_2samp(x1, x2).statistic
            assert max(numerators[:, 0]) / (n1 * n2) == pytest.approx(expected, rel=1e-12)
            statistic = ksnd2s(first, second, permutations=0)[0]
            assert statistic <= expected + 1e-12

    def test_analytic_p_value_needs_one_or_two_dimensions(self):
        rng = np.random.default_rng(26)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        with pytest.raises(ValueError, match="one and two dimensions"):
            ksnd2s(x1, x2, permutations=None)
        # one dimension takes it too, on the host as in two dimensions
        _, p, p_lower = ksnd2s(x1[:, :1], x2[:, :1], permutations=None)
        assert 0 <= p <= 1
        assert p_lower is None
        # the default count of relabellings runs in any number of dimensions
        D, p, _ = ksnd2s(x1, x2)
        assert 0 <= D <= 1
        assert 1 / 201 <= p <= 1

    def test_a_one_dimensional_sample_is_refused(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            ksnd2s(np.zeros(10), np.zeros((10, 3)), permutations=5, rng=0)


class TestKernel1:
    """The kernel of one dimension against the matrix products, which the definition holds:
    the same whole numbers on every split."""

    @staticmethod
    def samples(rng, tie, n1=60, n2=80) -> tuple[np.ndarray, np.ndarray]:
        if tie:
            return (
                rng.integers(0, 4, size=(n1, 1)).astype(float),
                rng.integers(0, 4, size=(n2, 1)).astype(float) + 0.5,
            )
        return rng.normal(size=(n1, 1)), rng.normal(size=(n2, 1)) + 0.2

    @staticmethod
    def numerators(x1, x2, permutations, seed) -> tuple[np.ndarray, np.ndarray]:
        """The two whole numbers of every split from the kernel, on the labels in the order of
        the coordinate, and from the matrix products, on the same splits in the order of the
        input: both label the relabellings of `_relabellings` from `seed`."""
        n1 = len(x1)
        pooled = _sorted1(x1, x2)
        kernel = _kernel1_numerators(
            pooled.ranks,
            _sorted_labels(pooled.place, n1, permutations, seed),
            n1,
            n_jobs=1,
            backend=None,
        )
        expected = np.asarray(
            _product_numerators(
                _ranks(x1, x2),
                _split_labels(n1, len(x2), permutations, seed).T,
                n1,
                n_jobs=1,
                backend=None,
            )
        )
        return kernel, expected

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize(("n1", "n2"), [(30, 40), (200, 150)])
    def test_gives_the_numerators_of_the_matrix_products(self, tie, n1, n2):
        rng = np.random.default_rng(50)
        x1, x2 = self.samples(rng, tie, n1, n2)
        assert np.array_equal(*self.numerators(x1, x2, 30, 5))

    @pytest.mark.parametrize(
        "kind", ["identical tied", "two values", "every point equal", "one point"]
    )
    def test_agrees_on_samples_full_of_ties(self, kind):
        rng = np.random.default_rng(51)
        x1, x2 = self.samples(rng, False)
        if kind == "identical tied":
            x2 = x1[: len(x2)].copy()
            x1, x2 = np.round(x1), np.round(x2)
        elif kind == "two values":
            x1 = (x1 > 0).astype(float) * 0.1
            x2 = (x2 > 0).astype(float) * 0.1
        elif kind == "every point equal":
            x1, x2 = np.zeros_like(x1), np.zeros_like(x2)
        else:
            x1, x2 = x1[:1], x2[:1]
        assert np.array_equal(*self.numerators(x1, x2, 30, 6))

    def test_the_relabellings_are_those_of_the_other_routes(self):
        # the splits are those of `_split_labels` from the same seed, in the order of the
        # coordinate: the p-values of the kernel are those of the matrix products, and the
        # jobs change nothing
        rng = np.random.default_rng(52)
        x1, x2 = self.samples(rng, False)
        expected = ksnd2s(x1, x2, permutations=40, rng=7, method="matmul")
        assert expected[1] < 1.0
        assert ksnd2s(x1, x2, permutations=40, rng=7) == expected
        assert ksnd2s(x1, x2, permutations=40, rng=7, n_jobs=3) == expected
        assert ksnd2s(x1, x2, permutations=0, rng=7)[0] == expected[0]

    def test_tied_coordinates_do_not_depend_on_the_order_of_the_points(self):
        rng = np.random.default_rng(53)
        x1, x2 = self.samples(rng, True)
        statistic = ksnd2s(x1, x2, permutations=5, rng=0)[0]
        for _ in range(5):
            a = x1[rng.permutation(len(x1))], x2[rng.permutation(len(x2))]
            assert ksnd2s(*a, permutations=5, rng=0)[0] == statistic

    def test_identical_tied_samples_give_zero(self):
        rng = np.random.default_rng(54)
        x = rng.integers(0, 5, size=(70, 1)).astype(float)
        statistic, p, _ = ksnd2s(x, x, permutations=20, rng=0)
        assert statistic == 0.0
        assert p == 1.0

    def test_zero_jobs_are_refused(self):
        rng = np.random.default_rng(55)
        x1, x2 = self.samples(rng, False)
        with pytest.raises(ValueError, match="non-zero"):
            ksnd2s(x1, x2, permutations=5, rng=0, n_jobs=0)


class TestKernel3:
    """The kernel of three dimensions against the matrix products, which the definition
    holds: the same whole numbers on every split."""

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize(("n1", "n2"), [(30, 40), (200, 150)])
    def test_gives_the_numerators_of_the_matrix_products(self, tie, n1, n2):
        rng = np.random.default_rng(30)
        if tie:
            x1 = rng.integers(0, 4, size=(n1, 3)).astype(float)
            x2 = rng.integers(0, 4, size=(n2, 3)).astype(float) + 0.5
        else:
            x1, x2 = rng.normal(size=(n1, 3)), rng.normal(size=(n2, 3)) + 0.2
        labels = _split_labels(n1, n2, 30, 5)
        ranks = _ranks(x1, x2)
        expected = np.asarray(_product_numerators(ranks, labels.T, n1, n_jobs=1, backend=None))
        got = _kernel3_numerators(_plan3(ranks), labels, n1, n_jobs=1, backend=None)
        assert np.array_equal(got, expected)
        # the rows one at a time, from the same seed: the same numbers, in jobs or not
        plan = _plan3(ranks)
        rows = _label_rows(n1, n2, 30, 5)
        assert np.array_equal(_kernel3_numerators(plan, rows, n1, n_jobs=1, backend=None), expected)
        assert np.array_equal(
            _kernel3_numerators(
                plan, _label_rows(n1, n2, 30, 5), n1, n_jobs=3, backend="threading"
            ),
            expected,
        )

    @pytest.mark.parametrize(
        "kind", ["identical tied", "one coordinate tied", "two coordinates tied", "a line"]
    )
    def test_agrees_on_samples_full_of_ties(self, kind):
        rng = np.random.default_rng(31)
        n1, n2 = 60, 80
        x1, x2 = rng.normal(size=(n1, 3)), rng.normal(size=(n2, 3))
        if kind == "identical tied":
            x2 = x1[:n2].copy() if n1 >= n2 else np.concatenate([x1, x1[: n2 - n1]])
            x1, x2 = np.round(x1), np.round(x2)
        elif kind == "one coordinate tied":
            x1[:, 1], x2[:, 1] = rng.integers(0, 3, n1), rng.integers(0, 3, n2)
        elif kind == "two coordinates tied":
            x1[:, :2], x2[:, :2] = rng.integers(0, 3, (n1, 2)), rng.integers(0, 3, (n2, 2))
        else:
            t1, t2 = rng.normal(size=n1), rng.normal(size=n2) + 0.3
            x1, x2 = np.column_stack([t1, 2 * t1, t1 + 1]), np.column_stack([t2, 2 * t2, t2 + 1])
        labels = _split_labels(n1, n2, 30, 6)
        ranks = _ranks(x1, x2)
        expected = np.asarray(_product_numerators(ranks, labels.T, n1, n_jobs=1, backend=None))
        got = _kernel3_numerators(_plan3(ranks), labels, n1, n_jobs=1, backend=None)
        assert np.array_equal(got, expected)

    def test_identical_tied_samples_give_zero(self):
        rng = np.random.default_rng(32)
        x = rng.integers(0, 5, size=(70, 3)).astype(float)
        statistic, p, _ = ksnd2s(x, x, permutations=20, rng=0)
        assert statistic == 0.0
        assert p == 1.0


class TestKernel3Routing:
    """The test of three dimensions hands a large pooled sample to the kernel and returns
    what the matrix products return."""

    @staticmethod
    def samples(rng, tie) -> tuple[np.ndarray, np.ndarray]:
        if tie:
            x1 = rng.integers(0, 4, size=(60, 3)).astype(float)
            x2 = rng.integers(0, 4, size=(80, 3)).astype(float)
        else:
            x1, x2 = rng.normal(size=(60, 3)), rng.normal(size=(80, 3)) + 0.2
        return x1, x2

    @pytest.mark.parametrize("tie", [False, True])
    def test_returns_what_the_matrix_products_return(self, monkeypatch, tie):
        x1, x2 = self.samples(np.random.default_rng(33), tie)
        expected = ksnd2s(x1, x2, permutations=40, rng=3)
        assert expected[1] < 1.0
        monkeypatch.setattr(ndtest.ks, "_KERNEL3_POINTS", 2)
        assert ksnd2s(x1, x2, permutations=40, rng=3) == expected
        assert ksnd2s(x1, x2, permutations=40, rng=3, n_jobs=2) == expected
        assert ksnd2s(x1, x2, permutations=0, rng=3)[0] == expected[0]

    def test_tied_coordinates_do_not_depend_on_the_order_of_the_points(self, monkeypatch):
        monkeypatch.setattr(ndtest.ks, "_KERNEL3_POINTS", 2)
        rng = np.random.default_rng(34)
        x1 = rng.integers(0, 4, size=(60, 3)).astype(float)
        x2 = rng.integers(0, 4, size=(80, 3)).astype(float) + 0.5
        statistic = ksnd2s(x1, x2, permutations=5, rng=0)[0]
        for _ in range(5):
            a = x1[rng.permutation(60)], x2[rng.permutation(80)]
            assert ksnd2s(*a, permutations=5, rng=0)[0] == statistic

    def test_the_pooled_size_decides_the_route(self, monkeypatch):
        calls = []
        original = ndtest.ks._plan3

        def spy(ranks):
            calls.append(len(ranks))
            return original(ranks)

        monkeypatch.setattr(ndtest.ks, "_plan3", spy)
        rng = np.random.default_rng(35)
        small = rng.normal(size=(2, 3)), rng.normal(size=(2, 3))
        large = rng.normal(size=(5000, 3)), rng.normal(size=(5000, 3))
        ksnd2s(*small, permutations=3, rng=0)
        assert calls == []
        statistic, p, _ = ksnd2s(*large, permutations=3, rng=0)
        assert calls == [10_000]
        assert 0 <= statistic <= 1
        assert 1 / 4 <= p <= 1
        # two dimensions and four do not take the 3-D kernel
        ksnd2s(np.zeros((10_000, 2)), np.zeros((10_000, 2)) + 1.0, permutations=3, rng=0)
        ksnd2s(np.zeros((10_000, 4)), np.zeros((10_000, 4)) + 1.0, permutations=3, rng=0)
        assert calls == [10_000]

    def test_the_kernel_route_holds_no_labels_of_the_whole_count(self, monkeypatch):
        # the labels reach the kernel of three dimensions one row at a time, drawn as the
        # jobs reach them, as the two-dimensional kernel draws its relabellings
        monkeypatch.setattr(ndtest.ks, "_KERNEL3_POINTS", 2)
        monkeypatch.setattr(
            ndtest.ks,
            "_split_labels",
            lambda *args: pytest.fail("the kernel route built the labels of all the splits"),
        )
        rng = np.random.default_rng(37)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        expected = ksnd2s(x1, x2, permutations=5, rng=0)
        assert expected[0] == ksnd2s(x1, x2, permutations=0)[0]
        assert ksnd2s(x1, x2, permutations=5, rng=0) == expected
        assert ksnd2s(x1, x2, permutations=5, rng=0, n_jobs=2) == expected

    def test_zero_jobs_are_refused(self, monkeypatch):
        monkeypatch.setattr(ndtest.ks, "_KERNEL3_POINTS", 2)
        rng = np.random.default_rng(36)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        with pytest.raises(ValueError, match="non-zero"):
            ksnd2s(x1, x2, permutations=5, rng=0, n_jobs=0)

    def test_statistic_alone_takes_the_kernel_below_the_threshold(self, monkeypatch):
        calls = []
        original = ndtest.ks._plan3

        def spy(ranks):
            calls.append(len(ranks))
            return original(ranks)

        monkeypatch.setattr(ndtest.ks, "_plan3", spy)
        rng = np.random.default_rng(37)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(50, 3)) + 0.2
        got = ksnd2s(x1, x2, permutations=0)
        assert calls == [90]
        assert got == ksnd2s(x1, x2, permutations=0, method="matmul")


class TestKernel4:
    """The kernel of four dimensions against the matrix products: the same whole numbers on
    every split, tied and untied."""

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize(("n1", "n2"), [(30, 40), (200, 150)])
    def test_gives_the_numerators_of_the_matrix_products(self, tie, n1, n2):
        rng = np.random.default_rng(50)
        if tie:
            x1 = rng.integers(0, 4, size=(n1, 4)).astype(float)
            x2 = rng.integers(0, 4, size=(n2, 4)).astype(float) + 0.5
        else:
            x1, x2 = rng.normal(size=(n1, 4)), rng.normal(size=(n2, 4)) + 0.2
        labels = _split_labels(n1, n2, 25, 5)
        ranks = _ranks(x1, x2)
        expected = np.asarray(_product_numerators(ranks, labels.T, n1, n_jobs=1, backend=None))
        got = _kernel4_numerators(_plan4(ranks), labels, n1, n_jobs=1, backend=None)
        assert np.array_equal(got, expected)

    @pytest.mark.parametrize(
        "kind",
        ["identical tied", "all equal", "three coordinates tied", "a line", "single points"],
    )
    def test_agrees_on_degenerate_and_tied_samples(self, kind):
        rng = np.random.default_rng(51)
        n1, n2 = 50, 70
        if kind == "single points":
            x1 = np.array([[1.0, 2.0, 3.0, 4.0]])
            x2 = np.array([[1.0, 1.0, 3.0, 5.0]])
            n1, n2 = 1, 1
        elif kind == "all equal":
            x1, x2 = np.zeros((n1, 4)), np.zeros((n2, 4))
        elif kind == "identical tied":
            x1 = np.round(rng.normal(size=(n1, 4)))
            x2 = np.concatenate([x1, x1[: n2 - n1]])
        elif kind == "three coordinates tied":
            x1 = np.column_stack([rng.integers(0, 3, (n1, 3)).astype(float), rng.normal(size=n1)])
            x2 = np.column_stack([rng.integers(0, 3, (n2, 3)).astype(float), rng.normal(size=n2)])
        else:
            t1, t2 = rng.normal(size=n1), rng.normal(size=n2) + 0.3
            x1 = np.column_stack([t1, 2 * t1, -t1, t1 + 1])
            x2 = np.column_stack([t2, 2 * t2, -t2, t2 + 1])
        labels = _split_labels(n1, n2, 20, 6)
        ranks = _ranks(x1, x2)
        expected = np.asarray(_product_numerators(ranks, labels.T, n1, n_jobs=1, backend=None))
        got = _kernel4_numerators(_plan4(ranks), labels, n1, n_jobs=1, backend=None)
        assert np.array_equal(got, expected)

    def test_identical_tied_samples_give_zero(self):
        rng = np.random.default_rng(52)
        x = rng.integers(0, 5, size=(60, 4)).astype(float)
        statistic, p, _ = ksnd2s(x, x, permutations=20, rng=0, method="kernel")
        assert statistic == 0.0
        assert p == 1.0


class TestKernel4Routing:
    """Four-dimensional routing in `ksnd2s`: threshold, `permutations=0`, and thread safety."""

    @staticmethod
    def samples(rng, tie) -> tuple[np.ndarray, np.ndarray]:
        if tie:
            x1 = rng.integers(0, 4, size=(50, 4)).astype(float)
            x2 = rng.integers(0, 4, size=(70, 4)).astype(float)
        else:
            x1, x2 = rng.normal(size=(50, 4)), rng.normal(size=(70, 4)) + 0.2
        return x1, x2

    @pytest.mark.parametrize("tie", [False, True])
    def test_returns_what_the_matrix_products_return(self, monkeypatch, tie):
        x1, x2 = self.samples(np.random.default_rng(53), tie)
        expected = ksnd2s(x1, x2, permutations=30, rng=3, method="matmul")
        assert expected[1] < 1.0
        monkeypatch.setattr(ndtest.ks, "_KERNEL4_POINTS", 2)
        assert ksnd2s(x1, x2, permutations=30, rng=3) == expected
        assert ksnd2s(x1, x2, permutations=30, rng=3, n_jobs=2) == expected
        assert ksnd2s(x1, x2, permutations=0)[0] == expected[0]

    def test_tied_coordinates_do_not_depend_on_the_order_of_the_points(self):
        rng = np.random.default_rng(54)
        x1 = rng.integers(0, 4, size=(50, 4)).astype(float)
        x2 = rng.integers(0, 4, size=(70, 4)).astype(float) + 0.5
        statistic = ksnd2s(x1, x2, permutations=5, rng=0, method="kernel")[0]
        for _ in range(5):
            a = x1[rng.permutation(50)], x2[rng.permutation(70)]
            assert ksnd2s(*a, permutations=5, rng=0, method="kernel")[0] == statistic

    def test_thresholds_decide_the_route_for_permutations_and_statistic_alone(self, monkeypatch):
        calls = []
        original = ndtest.ks._plan4

        def spy(ranks):
            calls.append(len(ranks))
            return original(ranks)

        monkeypatch.setattr(ndtest.ks, "_plan4", spy)
        rng = np.random.default_rng(55)
        tiny = rng.normal(size=(40, 4)), rng.normal(size=(50, 4))
        medium = rng.normal(size=(600, 4)), rng.normal(size=(600, 4))
        # below _KERNEL4_STAT_POINTS: matmul for both permutations=0 and permutations>0
        ksnd2s(*tiny, permutations=0)
        ksnd2s(*tiny, permutations=3, rng=0)
        assert calls == []
        # between _KERNEL4_STAT_POINTS and _KERNEL4_POINTS: kernel for p=0, matmul for p>0
        got0 = ksnd2s(*medium, permutations=0)
        assert calls == [1200]
        assert got0 == ksnd2s(*medium, permutations=0, method="matmul")
        ksnd2s(*medium, permutations=3, rng=0)
        assert calls == [1200]
        # at or above _KERNEL4_POINTS: kernel for permutations>0 as well
        monkeypatch.setattr(ndtest.ks, "_KERNEL4_POINTS", 1000)
        ksnd2s(*medium, permutations=3, rng=0)
        assert calls == [1200, 1200]
        # 5-D never calls _plan4
        ksnd2s(np.zeros((20, 5)), np.ones((20, 5)), permutations=0)
        assert calls == [1200, 1200]

    def test_zero_jobs_are_refused(self):
        rng = np.random.default_rng(56)
        x1, x2 = rng.normal(size=(30, 4)), rng.normal(size=(30, 4))
        with pytest.raises(ValueError, match="non-zero"):
            ksnd2s(x1, x2, permutations=5, rng=0, n_jobs=0, method="kernel")


class TestMethod:
    """Explicit selection of the kernel or matrix-product route in `ksnd2s`."""

    @pytest.mark.parametrize("tie", [False, True])
    def test_two_dimensions_matmul_agrees_with_kernel(self, tie):
        rng = np.random.default_rng(38)
        if tie:
            x1, x2 = tied_sample(rng, 80), tied_sample(rng, 100)
        else:
            x1, x2 = sample(rng, 80), sample(rng, 100)
        x1, x2 = np.column_stack(x1), np.column_stack(x2)
        d_k, p_k, _ = ksnd2s(x1, x2, permutations=None, method="kernel")
        d_m, p_m, _ = ksnd2s(x1, x2, permutations=None, method="matmul")
        assert d_m == pytest.approx(d_k, rel=1e-12)
        assert p_m == pytest.approx(p_k, rel=1e-12)
        res_k = ksnd2s(x1, x2, permutations=40, rng=7, method="kernel")
        res_m = ksnd2s(x1, x2, permutations=40, rng=7, method="matmul")
        assert res_m[0] == pytest.approx(res_k[0], rel=1e-12)
        assert res_m[1] == res_k[1]

    def test_two_dimensions_matmul_bypasses_the_fortran_kernel(self, monkeypatch):
        rng = np.random.default_rng(39)
        x1, x2 = rng.normal(size=(40, 2)), rng.normal(size=(50, 2))
        monkeypatch.setattr(
            ndtest.ks,
            "avgmaxdist",
            lambda *args: pytest.fail("method='matmul' called avgmaxdist"),
        )
        d, p, _ = ksnd2s(x1, x2, permutations=10, rng=0, method="matmul")
        assert 0 <= d <= 1
        assert 1 / 11 <= p <= 1

    def test_three_dimensions_kernel_and_matmul_override_auto(self, monkeypatch):
        plan_calls = []
        matmul_calls = []
        orig_plan = ndtest.ks._plan3
        orig_matmul = ndtest.ks._product_numerators

        def spy_plan(ranks):
            plan_calls.append(len(ranks))
            return orig_plan(ranks)

        def spy_matmul(*args, **kwargs):
            matmul_calls.append(len(args[0]))
            return orig_matmul(*args, **kwargs)

        monkeypatch.setattr(ndtest.ks, "_plan3", spy_plan)
        monkeypatch.setattr(ndtest.ks, "_product_numerators", spy_matmul)
        rng = np.random.default_rng(40)
        small = rng.normal(size=(40, 3)), rng.normal(size=(50, 3)) + 0.2
        res_k = ksnd2s(*small, permutations=20, rng=3, method="kernel")
        assert plan_calls == [90]
        assert matmul_calls == []
        res_m = ksnd2s(*small, permutations=20, rng=3, method="matmul")
        assert matmul_calls == [90]
        assert res_k == res_m
        # method='matmul' also overrides the size threshold and permutations=0
        monkeypatch.setattr(ndtest.ks, "_KERNEL3_POINTS", 10)
        res_m0 = ksnd2s(*small, permutations=0, method="matmul")
        assert matmul_calls == [90, 90]
        assert res_m0[0] == res_k[0]
        assert plan_calls == [90]

    def test_four_dimensions_kernel_and_matmul_override_auto(self, monkeypatch):
        plan_calls = []
        matmul_calls = []
        orig_plan = ndtest.ks._plan4
        orig_matmul = ndtest.ks._product_numerators

        def spy_plan(ranks):
            plan_calls.append(len(ranks))
            return orig_plan(ranks)

        def spy_matmul(*args, **kwargs):
            matmul_calls.append(len(args[0]))
            return orig_matmul(*args, **kwargs)

        monkeypatch.setattr(ndtest.ks, "_plan4", spy_plan)
        monkeypatch.setattr(ndtest.ks, "_product_numerators", spy_matmul)
        rng = np.random.default_rng(45)
        small = rng.normal(size=(40, 4)), rng.normal(size=(50, 4)) + 0.2
        res_k = ksnd2s(*small, permutations=20, rng=3, method="kernel")
        assert plan_calls == [90]
        assert matmul_calls == []
        res_m = ksnd2s(*small, permutations=20, rng=3, method="matmul")
        assert matmul_calls == [90]
        assert res_k == res_m

    def test_one_dimension_kernel_and_matmul_override_auto(self, monkeypatch):
        sort_calls = []
        matmul_calls = []
        orig_sort = ndtest.ks._sorted1
        orig_matmul = ndtest.ks._product_numerators

        def spy_sort(x1, x2):
            sort_calls.append(len(x1) + len(x2))
            return orig_sort(x1, x2)

        def spy_matmul(*args, **kwargs):
            matmul_calls.append(len(args[0]))
            return orig_matmul(*args, **kwargs)

        monkeypatch.setattr(ndtest.ks, "_sorted1", spy_sort)
        monkeypatch.setattr(ndtest.ks, "_product_numerators", spy_matmul)
        rng = np.random.default_rng(46)
        small = rng.normal(size=(40, 1)), rng.normal(size=(50, 1)) + 0.2
        res_k = ksnd2s(*small, permutations=20, rng=3, method="kernel")
        assert sort_calls == [90]
        assert matmul_calls == []
        res_m = ksnd2s(*small, permutations=20, rng=3, method="matmul")
        assert matmul_calls == [90]
        assert res_m == res_k
        # the automatic route takes the kernel at every size in one dimension
        assert ksnd2s(*small, permutations=20, rng=3) == res_k
        assert sort_calls == [90, 90]

    @pytest.mark.parametrize("dims", [5])
    def test_kernel_is_refused_outside_one_to_four_dimensions(self, dims):
        rng = np.random.default_rng(41)
        x1, x2 = rng.normal(size=(20, dims)), rng.normal(size=(20, dims))
        with pytest.raises(ValueError, match="one, two, three and four dimensions only"):
            ksnd2s(x1, x2, permutations=5, rng=0, method="kernel")
        assert ksnd2s(x1, x2, permutations=5, rng=0, method="matmul") == ksnd2s(
            x1, x2, permutations=5, rng=0, method="auto"
        )

    def test_unknown_method_is_refused(self):
        rng = np.random.default_rng(42)
        x1, x2 = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
        with pytest.raises(ValueError, match="method must be one of"):
            ksnd2s(x1, x2, permutations=5, rng=0, method="sweep")


class TestBlockBudget:
    """Block sizing options (`indicator_bytes`, `count_entries`, `max_block_rows`) and workspace."""

    def test_workspace_allocates_exact_indicator_slots(self):
        for dims in (1, 2, 3, 4, 5):
            ws = _Workspace(rows=10, n=50, dims=dims, columns=20)
            assert ws.indicators.shape == (2**dims - 1, 10, 50)
            assert ws.indicators.dtype == np.float32
            assert ws.indicators.nbytes == (2**dims - 1) * 10 * 50 * 4
            assert not hasattr(ws, "below")
            assert not hasattr(ws, "products")

    def test_defaults_match_the_standing_constants(self):
        # 1..4 jobs get _INDICATOR_ENTRIES each; 5..8 get half
        assert _block_rows(6000, 3, 201, 1) == min(
            _INDICATOR_ENTRIES // (6000 * 7),
            _COUNT_ENTRIES // (8 * 202),
        )
        assert _block_rows(6000, 3, 201, 4) == _block_rows(6000, 3, 201, 1)
        assert _block_rows(20_000, 3, 201, 8) == min(
            (_INDICATOR_ENTRIES // 2) // (20_000 * 7),
            _COUNT_ENTRIES // (8 * 202),
        )
        # passing explicit 240 MiB total across 4 jobs matches the default exactly
        assert _block_rows(
            6000, 4, 201, 4, indicator_bytes=4 * 4 * _INDICATOR_ENTRIES
        ) == _block_rows(6000, 4, 201, 4)

    def test_indicator_bytes_scales_both_indicators_and_counts_and_overrides_work(self):
        # 4D n=6000 perms=200 (columns=201), 4 jobs: default is capped by _COUNT_ENTRIES at 162
        default_rows = _block_rows(6000, 4, 201, 4)
        assert default_rows == 162
        # raising indicator_bytes to 512 MiB scales count_entries proportionally too, lifting rows
        bigger = _block_rows(6000, 4, 201, 4, indicator_bytes=512 * 2**20)
        assert bigger > default_rows
        # explicit count_entries overrides the count limit independently
        override_cnt = _block_rows(6000, 4, 201, 4, count_entries=2**16)
        assert override_cnt == 2**16 // (16 * 202)
        assert override_cnt < default_rows
        # max_block_rows caps the block height directly
        assert _block_rows(6000, 4, 201, 4, max_block_rows=50) == 50
        # tiny budget never drops below 1 row
        assert _block_rows(6000, 4, 201, 4, indicator_bytes=1) == 1

    def test_options_preserve_exact_results_while_changing_block_rows(self, monkeypatch):
        seen_rows = []
        orig = ndtest.ks._Comparison.numerators

        def spy(self, first, last, rows):
            seen_rows.append(rows)
            return orig(self, first, last, rows)

        monkeypatch.setattr(ndtest.ks._Comparison, "numerators", spy)
        rng = np.random.default_rng(43)
        x1, x2 = rng.normal(size=(150, 3)), rng.normal(size=(150, 3)) + 0.1
        expected = ksnd2s(x1, x2, permutations=30, rng=0, method="matmul")
        assert (
            ksnd2s(x1, x2, permutations=30, rng=0, method="matmul", indicator_bytes=4096)
            == expected
        )
        assert (
            ksnd2s(x1, x2, permutations=30, rng=0, method="matmul", count_entries=2048) == expected
        )
        assert (
            ksnd2s(x1, x2, permutations=30, rng=0, method="matmul", max_block_rows=17) == expected
        )
        assert seen_rows[1] < seen_rows[0]
        assert seen_rows[2] < seen_rows[0]
        assert seen_rows[3] == 17

    def test_validation_and_kernel_refusal(self):
        rng = np.random.default_rng(44)
        x1, x2 = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
        for key in ("indicator_bytes", "count_entries", "max_block_rows"):
            for bad in (0, -4, True, 1.5, "64"):
                with pytest.raises(ValueError, match=key):
                    ksnd2s(x1, x2, permutations=5, rng=0, method="matmul", **{key: bad})
            with pytest.raises(ValueError, match="matrix-product route only"):
                ksnd2s(x1, x2, permutations=5, rng=0, method="kernel", **{key: 1024})
        # under method='auto' the options are accepted even when the call routes to the kernel
        assert ksnd2s(x1, x2, permutations=0, max_block_rows=16) == ksnd2s(x1, x2, permutations=0)


class TestSplitLabels:
    def test_the_rows_of_the_generator_are_those_of_the_array(self):
        # `_label_rows` yields the rows of `_split_labels` one at a time, as int32, in the
        # same order from the same seed, for the kernels of three and four dimensions
        array = _split_labels(30, 40, 25, 9)
        rows = list(_label_rows(30, 40, 25, 9))
        assert [row.dtype for row in rows] == [np.int32] * 26
        assert np.array_equal(np.asarray(rows), array.astype(np.int32))
        observed = list(_label_rows(30, 40, 0, None))
        assert len(observed) == 1
        assert np.array_equal(observed[0], array[0].astype(np.int32))

    def test_a_relabelling_is_the_first_n1_entries_of_one_permutation(self):
        labels = _split_labels(3, 5, 4, 7)
        rng = np.random.default_rng(7)
        assert labels.sum(axis=1).tolist() == [3] * 5
        for row in labels[1:]:
            relabelling = rng.permutation(8)
            expected = np.zeros(8, dtype=np.int64)
            expected[relabelling[:3]] = 1
            assert np.array_equal(row, expected)

    def test_without_permutations_only_the_observed_split_remains(self):
        assert np.array_equal(_split_labels(3, 5, None, 0), [[1, 1, 1, 0, 0, 0, 0, 0]])
        assert np.array_equal(_split_labels(3, 5, 0, 0), [[1, 1, 1, 0, 0, 0, 0, 0]])


class TestInputs:
    def test_lists_are_accepted(self):
        d = ksnd2s([[1, 1], [2, 2]], [[1, 1], [2, 2]], permutations=0)[0]
        assert d == 0.0

    def test_ksnd2s_rejects_empty_non_finite_and_bad_permutations(self):
        with pytest.raises(ValueError, match="non-empty"):
            ksnd2s(np.zeros((0, 2)), np.ones((4, 2)))
        with pytest.raises(ValueError, match="NaN or Inf"):
            ksnd2s([[0.0, np.nan], [1.0, 0.0]], [[0.0, 1.0], [1.0, 1.0]])
        for bad in (-1, True, False, 1.5, "5"):
            with pytest.raises(ValueError, match="permutations"):
                ksnd2s(np.zeros((4, 3)), np.ones((4, 3)), permutations=bad)


class TestExactValues:
    """Exact double-precision values of the statistic for fixed inputs.

    The kernel counts in integers and divides in double precision with a fixed
    order of operations, and a point of the first sample sees the whole group of
    the points that share its x coordinate, so its result is the same on every
    platform and for every order of the points, also where the coordinates of a
    sample have ties.
    """

    def test_continuous_samples(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.14476190476190476
        assert maxdist_wrapper(x2, y2, x1, y1) == 0.14761904761904765

    def test_tied_coordinates_in_both_samples(self):
        rng = np.random.default_rng(7)
        x1 = rng.integers(0, 5, size=30).astype(float)
        y1 = rng.integers(0, 5, size=30).astype(float)
        x2 = rng.integers(0, 5, size=40).astype(float) + rng.choice([0.0, 0.5])
        y2 = rng.integers(0, 5, size=40).astype(float)
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.32499999999999996
        assert maxdist_wrapper(x2, y2, x1, y1) == 0.30833333333333335

    def test_tied_y_and_tied_x_of_the_second_sample(self):
        rng = np.random.default_rng(7)
        x1 = rng.permutation(30) + rng.uniform(0.05, 0.95, size=30)
        y1 = rng.integers(0, 5, size=30).astype(float)
        x2 = rng.integers(0, 5, size=40).astype(float) + rng.choice([0.0, 0.5])
        y2 = rng.integers(0, 5, size=40).astype(float)
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.8


class TestDenseRank:
    def test_agrees_with_numpy_unique(self):
        rng = np.random.default_rng(13)
        samples = (
            rng.normal(size=500),
            rng.integers(0, 5, size=500).astype(float),
            np.ones(500),
            np.arange(500.0),
        )
        for values in samples:
            assert np.array_equal(dense_rank(values), np.unique(values, return_inverse=True)[1])


class TestGIL:
    def test_the_kernel_releases_the_gil_during_its_call(self):
        # A second thread waits for the call to start and notes when it next runs:
        # during the call only if the kernel lets go of the GIL, right after it otherwise.
        rng = np.random.default_rng(0)
        (x1, y1), (x2, y2) = sample(rng, 300_000), sample(rng, 300_000)
        order1, order2 = np.argsort(x1), np.argsort(x2)
        rank = dense_rank(np.concatenate([y1, y2]))
        arguments = (
            x1[order1],
            rank[: len(x1)][order1] + 1,
            x2[order2],
            rank[len(x1) :][order2] + 1,
            np.zeros(1),
        )
        maxdist(*arguments)
        start = [None]
        first_run = [None]

        def note_first_run():
            while first_run[0] is None:
                if start[0] is not None:
                    first_run[0] = time.perf_counter()

        watcher = threading.Thread(target=note_first_run)
        watcher.start()
        time.sleep(0.05)
        start[0] = time.perf_counter()
        maxdist(*arguments)
        end = time.perf_counter()
        watcher.join()
        assert first_run[0] - start[0] < (end - start[0]) / 4

    def test_the_kernel_of_three_dimensions_releases_the_gil_during_its_call(self):
        rng = np.random.default_rng(0)
        n = 50_000
        plan = _plan3(_ranks(rng.normal(size=(n, 3)), rng.normal(size=(n, 3))))
        lab = _split_labels(n, n, 0, None)[0].astype(np.int32)
        _eval3(plan, lab, n)
        start = [None]
        first_run = [None]

        def note_first_run():
            while first_run[0] is None:
                if start[0] is not None:
                    first_run[0] = time.perf_counter()

        watcher = threading.Thread(target=note_first_run)
        watcher.start()
        time.sleep(0.05)
        start[0] = time.perf_counter()
        _eval3(plan, lab, n)
        end = time.perf_counter()
        watcher.join()
        assert first_run[0] - start[0] < (end - start[0]) / 4

    def test_the_kernel_of_four_dimensions_releases_the_gil_during_its_call(self):
        rng = np.random.default_rng(0)
        n = 15_000
        plan = _plan4(_ranks(rng.normal(size=(n, 4)), rng.normal(size=(n, 4))))
        lab = _split_labels(n, n, 0, None)[0].astype(np.int32)
        _eval4(plan, lab, n)
        start = [None]
        first_run = [None]

        def note_first_run():
            while first_run[0] is None:
                if start[0] is not None:
                    first_run[0] = time.perf_counter()

        watcher = threading.Thread(target=note_first_run)
        watcher.start()
        time.sleep(0.05)
        start[0] = time.perf_counter()
        _eval4(plan, lab, n)
        end = time.perf_counter()
        watcher.join()
        assert first_run[0] - start[0] < (end - start[0]) / 4

    def test_the_kernel_of_one_dimension_releases_the_gil_during_its_call(self):
        # the labels need no relabellings here: the kernel counts whatever column it is given
        rng = np.random.default_rng(0)
        n = 400_000
        pooled = _sorted1(rng.normal(size=(n, 1)), rng.normal(size=(n, 1)))
        labels = (rng.random((200, 2 * n)) < 0.5).astype(np.int32)
        _eval1(pooled.ranks, labels, 0, 200, n)
        start = [None]
        first_run = [None]

        def note_first_run():
            while first_run[0] is None:
                if start[0] is not None:
                    first_run[0] = time.perf_counter()

        watcher = threading.Thread(target=note_first_run)
        watcher.start()
        time.sleep(0.05)
        start[0] = time.perf_counter()
        _eval1(pooled.ranks, labels, 0, 200, n)
        end = time.perf_counter()
        watcher.join()
        assert first_run[0] - start[0] < (end - start[0]) / 4
