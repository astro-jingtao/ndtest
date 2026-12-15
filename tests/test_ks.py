"""Tests of the two-sample Kolmogorov-Smirnov test on the CPU: the two-dimensional kernel, the
test of any number of dimensions and its routes."""

import itertools
import threading
import time
import warnings

from joblib import Parallel
import numpy as np
import pytest
from scipy.stats import ks_2samp, kstwobign, pearsonr

import ndtest.ks
from ndtest.ks import (
    _COUNT_ENTRIES,
    _INDICATOR_ENTRIES,
    _block_rows,
    _eval3,
    _eval4,
    _kernel3_numerators,
    _kernel4_numerators,
    _plan3,
    _plan4,
    _product_numerators,
    _ranks,
    _relabeled_numerator,
    _sorted_pooled,
    _split_labels,
    _Workspace,
    avgmaxdist,
    dense_rank,
    ksnd2s,
    maxdist_wrapper,
)
from ndtest.maxdist import maxdist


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


def ks2d(x1, y1, x2, y2, **options):
    """The test in two dimensions from the x and y coordinates of the samples."""
    return ksnd2s(np.column_stack([x1, y1]), np.column_stack([x2, y2]), **options)


@pytest.fixture
def two_samples():
    rng = np.random.default_rng(0)
    return sample(rng, 300), sample(rng, 350)


class TestDocumentedUsage:
    def test_readme_example(self):
        rng = np.random.default_rng(0)
        x1 = rng.normal(size=(1000, 2))
        x2 = rng.normal(size=(1000, 2))
        d, p = ksnd2s(x1, x2)
        assert 0 <= d <= 1
        assert 0 <= p <= 1
        d_boot, p_boot = ksnd2s(x1, x2, permutations=200, n_jobs=2)
        assert 0 <= d_boot <= 1
        assert 0 <= p_boot <= 1


class TestStatistic:
    def test_identical_samples_give_zero(self):
        rng = np.random.default_rng(1)
        x, y = sample(rng, 400)
        assert ks2d(x, y, x, y)[0] == 0.0

    def test_identical_tied_samples_give_zero(self):
        rng = np.random.default_rng(6)
        x, y = tied_sample(rng, 400)
        assert ks2d(x, y, x, y)[0] == 0.0

    def test_separated_samples_give_the_largest_possible_difference(self):
        rng = np.random.default_rng(2)
        x1, y1 = sample(rng, 200)
        x2, y2 = sample(rng, 300, center=(1000.0, 50.0))
        assert maxdist_wrapper(x1, y1, x2, y2) == 1.0
        d, _ = ks2d(x1, y1, x2, y2)
        assert d > 0.9

    def test_shift_increases_statistic(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        d_same, _ = ks2d(x1, y1, x1, y1)
        d_independent, _ = ks2d(x1, y1, x2, y2)
        d_shifted, _ = ks2d(x1, y1, x2, y2 + 0.5)
        assert d_same < d_independent < d_shifted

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


class TestPValue:
    def test_identical_samples_are_not_rejected(self):
        rng = np.random.default_rng(3)
        x, y = sample(rng, 400)
        _, p = ks2d(x, y, x, y)
        assert p > 0.99

    def test_separated_samples_are_rejected(self):
        rng = np.random.default_rng(4)
        x1, y1 = sample(rng, 200)
        x2, y2 = sample(rng, 300, center=(1000.0, 50.0))
        _, p = ks2d(x1, y1, x2, y2)
        assert p < 1e-10

    def test_shift_lowers_p_value(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_independent = ks2d(x1, y1, x2, y2)
        _, p_shifted = ks2d(x1, y1, x2, y2 + 0.5)
        assert p_shifted < p_independent

    def test_analytic_p_value_is_the_approximation_of_press_2007(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        n1, n2 = len(x1), len(x2)
        D, p = ks2d(x1, y1, x2, y2)
        sqen = np.sqrt(n1 * n2 / (n1 + n2))
        r = np.sqrt(1 - 0.5 * (pearsonr(x1, y1)[0] ** 2 + pearsonr(x2, y2)[0] ** 2))
        expected = kstwobign.sf(D * sqen / (1 + r * (0.25 - 0.75 / sqen)))
        assert p == pytest.approx(expected, rel=1e-12)

    def test_analytic_p_value_is_finite_for_a_linear_coordinate(self):
        rng = np.random.default_rng(12)
        x1, x2 = rng.normal(size=(2, 300))
        _, p = ks2d(x1, 2 * x1, x2, -3 * x2)
        assert np.isfinite(p)

    def test_permutation_p_value_is_on_the_grid_of_its_count(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        permutations = 100
        _, p = ks2d(x1, y1, x2, y2, permutations=permutations)
        assert 1 / (permutations + 1) <= p <= 1
        assert p * (permutations + 1) == pytest.approx(round(p * (permutations + 1)))

    def test_permutation_p_value_is_double_precision(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p = ks2d(x1, y1, x2, y2, permutations=100)
        assert p.dtype == np.float64

    def test_permutation_identical_samples_are_not_rejected(self):
        rng = np.random.default_rng(5)
        x, y = sample(rng, 300)
        _, p = ks2d(x, y, x, y, permutations=100)
        assert p == 1.0

    def test_permutation_identical_tied_samples_count_every_relabelling(self):
        # every relabelling of one sample gives the same statistic: the ties with the observed
        # statistic are relabellings at or above it
        rng = np.random.default_rng(10)
        x, y = tied_sample(rng, 300)
        _, p = ks2d(x, y, x, y, permutations=100)
        assert p == 1.0

    def test_permutation_shift_is_rejected(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p = ks2d(x1, y1, x2, y2 + 1.0, permutations=100)
        assert p < 0.5

    def test_permutation_counts_the_relabellings_at_or_above_the_observed_statistic(
        self, two_samples, monkeypatch
    ):
        (x1, y1), (x2, y2) = two_samples
        d, _ = ks2d(x1, y1, x2, y2)
        observed = round(d * 2 * len(x1) * len(x2))
        # one relabelling ties the observed statistic, two lie above it, three below it
        numerators = iter([observed, observed + 1, observed + 2, 0, 0, 0])
        monkeypatch.setattr("ndtest.ks._relabeled_numerator", lambda *args: next(numerators))
        _, p = ks2d(x1, y1, x2, y2, permutations=6, rng=0)
        assert p == (1 + 3) / 7

    def test_permutation_p_value_does_not_depend_on_n_jobs(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_serial = ks2d(x1, y1, x2, y2, permutations=50, n_jobs=1, rng=0)
        _, p_parallel = ks2d(x1, y1, x2, y2, permutations=50, n_jobs=2, rng=0)
        assert p_serial == p_parallel

    def test_permutation_runs_in_the_requested_backend(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_threads = ks2d(x1, y1, x2, y2, permutations=20, n_jobs=2, backend="threading", rng=0)
        _, p_serial = ks2d(x1, y1, x2, y2, permutations=20, n_jobs=1, rng=0)
        assert p_threads == p_serial

    def test_permutation_runs_in_threads_by_default(self, two_samples, monkeypatch):
        (x1, y1), (x2, y2) = two_samples
        backends = []

        def spy(**kwargs):
            backends.append(kwargs["backend"])
            return Parallel(**kwargs)

        monkeypatch.setattr("ndtest.ks.Parallel", spy)
        ks2d(x1, y1, x2, y2, permutations=10, n_jobs=2, rng=0)
        assert backends == ["threading"]

    def test_permutation_is_repeatable_for_a_seed(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_first = ks2d(x1, y1, x2, y2, permutations=100, rng=3)
        _, p_second = ks2d(x1, y1, x2, y2, permutations=100, rng=3)
        assert p_first == p_second

    def test_permutation_accepts_a_generator(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_from_generator = ks2d(x1, y1, x2, y2, permutations=100, rng=np.random.default_rng(3))
        _, p_from_seed = ks2d(x1, y1, x2, y2, permutations=100, rng=3)
        assert p_from_generator == p_from_seed

    def test_permutation_leaves_the_global_random_state_alone(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        np.random.seed(0)
        expected = np.random.random()
        np.random.seed(0)
        ks2d(x1, y1, x2, y2, permutations=20)
        assert np.random.random() == expected

    def test_permutation_p_value_is_calibrated_under_the_null(self):
        # under the null the pooled sample is exchangeable and the p-value is uniform, so 5% of
        # the datasets give p <= 0.05; 300 datasets have a binomial standard error of 1.3 points
        rng = np.random.default_rng(15)
        small = 0
        for _ in range(300):
            points = rng.normal(size=(2, 2, 40))
            (x1, y1), (x2, y2) = points
            _, p = ks2d(x1, y1, x2, y2, permutations=99, rng=rng)
            small += p <= 0.05
        assert 0.01 <= small / 300 <= 0.10

    def test_analytic_p_value_rejects_at_about_its_level(self):
        # the approximation holds around the usual levels: at 0.05 it rejects about 7% of the
        # null pairs of 1,000 points; 300 datasets have a binomial standard error of 1.5 points
        rng = np.random.default_rng(16)
        small = 0
        for _ in range(300):
            points = rng.normal(size=(2, 2, 1000))
            (x1, y1), (x2, y2) = points
            _, p = ks2d(x1, y1, x2, y2)
            small += p <= 0.05
        assert 0.02 <= small / 300 <= 0.12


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


class TestTwoTailed:
    """Two-tailed mode of the permutation p-value: the smaller tail doubles and the lower
    tail raises the `overfit` flag at level alpha, as in `energynd2s`."""

    @staticmethod
    def _relabelling_numerators(monkeypatch, numerators) -> None:
        """Make the relabellings of the two-dimensional kernel return the statistics
        `numerators` in turn, starting again at the first in every call."""
        following = itertools.cycle(numerators)
        monkeypatch.setattr(ndtest.ks, "_relabeled_numerator", lambda *args: next(following))

    def test_counts_to_pvalue_and_flag(self, monkeypatch, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        d, _ = ksnd2s(first, second, permutations=0)
        observed = round(d * 2 * 300 * 350)
        P = 99
        # observed above 79 of 99 relabelled statistics
        self._relabelling_numerators(monkeypatch, [observed - 1] * 79 + [observed + 1] * 20)
        stat, p, overfit = ksnd2s(first, second, permutations=P, rng=0, two_tailed=True)
        assert stat == d
        assert p == pytest.approx((1 + 2 * 20) / (1 + P))
        assert overfit is False
        assert p.dtype == np.float64
        assert ksnd2s(first, second, permutations=P, rng=0) == (
            stat,
            pytest.approx((1 + 20) / (1 + P)),
        )
        # both tails sizable
        self._relabelling_numerators(monkeypatch, [observed - 1] * 49 + [observed + 1] * 50)
        _, p, overfit = ksnd2s(first, second, permutations=P, rng=0, two_tailed=True)
        assert p == pytest.approx((1 + 2 * 49) / (1 + P))
        assert overfit is False
        # observed at the bottom of the null: the overfit flag
        self._relabelling_numerators(monkeypatch, [observed + 1] * P)
        _, p, overfit = ksnd2s(first, second, permutations=P, rng=0, two_tailed=True)
        assert p == pytest.approx(1 / (1 + P))
        assert overfit is True
        # ties count in both tails: the doubled tail is capped at P
        self._relabelling_numerators(monkeypatch, [observed] * P)
        _, p, overfit = ksnd2s(first, second, permutations=P, rng=0, two_tailed=True)
        assert p == pytest.approx(1.0)
        assert overfit is False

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
        stat, p, overfit = ksnd2s(x1, x2, permutations=P, rng=0, two_tailed=True)
        assert stat == np.float64(2 * half / (2 * 30 * 40))
        assert p == pytest.approx((1 + 2 * 1) / (1 + P))
        assert overfit is True

    def test_flag_follows_alpha(self, monkeypatch, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        d, _ = ksnd2s(first, second, permutations=0)
        observed = round(d * 2 * 300 * 350)
        # lower-tail p-value (1 + 9) / (1 + 99) = 0.1
        self._relabelling_numerators(monkeypatch, [observed - 1] * 9 + [observed + 1] * 90)
        assert ksnd2s(first, second, permutations=99, two_tailed=True, alpha=0.05)[2] is False
        assert ksnd2s(first, second, permutations=99, two_tailed=True, alpha=0.1)[2] is True

    def test_alpha_validated_in_two_tailed_mode(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        with pytest.raises(ValueError, match="alpha"):
            ksnd2s(first, second, two_tailed=True, permutations=10, alpha=1.0)
        ksnd2s(first, second, alpha=1.0)  # unused one-tailed: accepted

    def test_analytic_p_value_takes_no_two_tailed_mode(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        with pytest.raises(ValueError, match="two_tailed=True needs the permutation p-value"):
            ksnd2s(first, second, two_tailed=True)

    def test_too_few_permutations_for_alpha_warns(self, monkeypatch, two_samples):
        (x1, y1), (x2, y2) = two_samples
        first, second = np.column_stack([x1, y1]), np.column_stack([x2, y2])
        d, _ = ksnd2s(first, second, permutations=0)
        observed = round(d * 2 * 300 * 350)
        # the smallest lower-tail p-value is 1 / (1 + P): at alpha = 0.05 the flag can fire
        # from P = 19 on; below that it cannot, and a warning says so
        self._relabelling_numerators(monkeypatch, [observed + 1] * 30)
        with pytest.warns(UserWarning, match=r"permutations=18 .*>= 19"):
            _, _, overfit = ksnd2s(first, second, permutations=18, two_tailed=True)
        assert overfit is False
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, _, overfit = ksnd2s(first, second, permutations=19, two_tailed=True)
            assert overfit is True
            # one-tailed mode computes no flag: no requirement on P
            ksnd2s(first, second, permutations=1)
        with pytest.warns(UserWarning, match=r"permutations=8 .*>= 9"):
            ksnd2s(first, second, permutations=8, two_tailed=True, alpha=0.1)

    def test_identical_samples_flag_overfit(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(120, 2))
        stat, p, overfit = ksnd2s(x, x, permutations=200, rng=0, two_tailed=True)
        assert stat == 0.0
        assert p == pytest.approx(1 / 201)
        assert overfit is True
        # the same in the matrix-product route and in five dimensions
        assert ksnd2s(x, x, permutations=200, rng=0, two_tailed=True, method="matmul")[2] is True
        x5 = rng.normal(size=(60, 5))
        assert ksnd2s(x5, x5, permutations=99, rng=0, two_tailed=True)[2] is True

    def test_shifted_samples_small_p_no_overfit(self):
        rng = np.random.default_rng(42)
        x1 = rng.normal(size=(200, 2))
        x2 = rng.normal(size=(200, 2)) + 2.0
        _, p, overfit = ksnd2s(x1, x2, permutations=200, rng=0, two_tailed=True)
        assert p == pytest.approx(1 / 201)
        assert overfit is False

    def test_routes_and_job_counts_agree(self):
        rng = np.random.default_rng(43)
        x1, x2 = rng.normal(size=(60, 2)), rng.normal(size=(80, 2)) + 0.3
        kernel = ksnd2s(x1, x2, permutations=40, rng=7, two_tailed=True, method="kernel")
        products = ksnd2s(x1, x2, permutations=40, rng=7, two_tailed=True, method="matmul")
        assert kernel[0] == pytest.approx(products[0], rel=1e-12)
        assert kernel[1:] == products[1:]
        parallel = ksnd2s(x1, x2, permutations=40, rng=7, two_tailed=True, n_jobs=2)
        assert parallel[1:] == kernel[1:]

    def test_overfit_flag_false_positive_rate_under_null(self):
        # under H0 the lower tail rejects at level alpha; 100 replicates give a binomial sd
        # of about 2 percentage points
        rng = np.random.default_rng(44)
        flagged = 0
        for _ in range(100):
            x1 = rng.normal(size=(100, 2))
            x2 = rng.normal(size=(100, 2))
            flagged += ksnd2s(x1, x2, permutations=99, rng=rng, two_tailed=True)[2]
        assert 0 <= flagged <= 12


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
        statistic, _ = ksnd2s(x1, x2, permutations=5, rng=0)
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
        _, p = ksnd2s(x1, x2, permutations=40, rng=0)
        assert 1 / 41 <= p <= 1
        assert p * 41 == pytest.approx(round(p * 41))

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

    def test_identical_tied_samples_give_zero(self):
        rng = np.random.default_rng(25)
        x = rng.integers(0, 5, size=(400, 3)).astype(float)
        statistic, p = ksnd2s(x, x, permutations=20, rng=0)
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
        statistic, p = ksnd2s(x1, x2, permutations=0)
        moved = [np.column_stack([np.exp(x[:, dim]) for dim in range(dims)]) for x in (x1, x2)]
        assert ksnd2s(*moved, permutations=0) == (statistic, p)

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
        statistic, _ = ksnd2s(x1, x2, permutations=0)
        x1[:, 0], x2[:, 0] = -x1[:, 0], -x2[:, 0]
        moved_statistic, _ = ksnd2s(x1, x2, permutations=0)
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
        statistic, _ = ksnd2s(x1, x2, permutations=0)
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
            statistic, _ = ksnd2s(first, second, permutations=0)
            assert statistic <= expected + 1e-12

    def test_analytic_p_value_needs_two_dimensions(self):
        rng = np.random.default_rng(26)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        with pytest.raises(ValueError, match="two dimensions"):
            ksnd2s(x1, x2)

    def test_a_one_dimensional_sample_is_refused(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            ksnd2s(np.zeros(10), np.zeros((10, 3)), permutations=5, rng=0)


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
        statistic, p = ksnd2s(x, x, permutations=20, rng=0)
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
        statistic, _ = ksnd2s(x1, x2, permutations=5, rng=0)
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
        statistic, p = ksnd2s(*large, permutations=3, rng=0)
        assert calls == [10_000]
        assert 0 <= statistic <= 1
        assert 1 / 4 <= p <= 1
        # two dimensions and four do not take the 3-D kernel
        ksnd2s(np.zeros((10_000, 2)), np.zeros((10_000, 2)) + 1.0, permutations=3, rng=0)
        ksnd2s(np.zeros((10_000, 4)), np.zeros((10_000, 4)) + 1.0, permutations=3, rng=0)
        assert calls == [10_000]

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
        statistic, p = ksnd2s(x, x, permutations=20, rng=0, method="kernel")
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
        statistic, _ = ksnd2s(x1, x2, permutations=5, rng=0, method="kernel")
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
        d_k, p_k = ksnd2s(x1, x2, method="kernel")
        d_m, p_m = ksnd2s(x1, x2, method="matmul")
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
        d, p = ksnd2s(x1, x2, permutations=10, rng=0, method="matmul")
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

    @pytest.mark.parametrize("dims", [1, 5])
    def test_kernel_is_refused_outside_two_three_and_four_dimensions(self, dims):
        rng = np.random.default_rng(41)
        x1, x2 = rng.normal(size=(20, dims)), rng.normal(size=(20, dims))
        with pytest.raises(ValueError, match="two, three and four dimensions only"):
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
        d, _ = ksnd2s([[1, 1], [2, 2]], [[1, 1], [2, 2]])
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
