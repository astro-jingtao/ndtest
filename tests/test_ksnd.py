"""Tests of the two-dimensional two-sample Kolmogorov-Smirnov test."""

import threading
import time

from joblib import Parallel
import numpy as np
import pytest
from scipy.stats import ks_2samp, kstwobign, pearsonr

from ndtest.ksnd import (
    _relabeled_numerator,
    _sorted_pooled,
    _split_labels,
    avgmaxdist,
    dense_rank,
    ks2d2s,
    kstest,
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


def reference_maxdist(x1, y1, x2, y2):
    """Largest difference between the two empirical distribution functions.

    At every point of the first sample, the plane is cut into the four
    quadrants and the fractions of both samples in each quadrant are compared.
    A quadrant holds every point on its edge, so a point of the first sample
    sees the points that share its x coordinate. This is the definition of the
    statistic, evaluated in double precision and without any sorting, so it is
    slow and independent of the Fortran kernel.
    """
    n1 = len(x1)
    largest = 0.0
    for i in range(n1):
        left, below = x1 <= x1[i], y1 <= y1[i]
        far_left, far_below = x2 <= x1[i], y2 <= y1[i]
        first = (left & below, left & ~below, ~left & below, ~left & ~below)
        second = (
            far_left & far_below,
            far_left & ~far_below,
            ~far_left & far_below,
            ~far_left & ~far_below,
        )
        a1, b1, c1, d1 = (np.mean(part) for part in first)
        a2, b2, c2, d2 = (np.mean(part) for part in second)
        difference = np.array((a1 - a2 - 1 / n1, b1 - b2, c1 - c2, d1 - d2))
        largest = max(largest, difference.max() + 1 / n1, -difference.min())
    return largest


def largest_absolute_difference(x1, x2):
    """Largest absolute difference between the fractions of the two samples in an orthant.

    At every point of the first sample the space is cut into the 2^d orthants and the
    fractions of both samples in each orthant are compared, with no term for the origin.
    """
    n1, dims = x1.shape
    largest = 0.0
    for i in range(n1):
        for mask in range(2**dims):
            inside = [(x1[:, m] <= x1[i, m]) == bool(mask >> m & 1) for m in range(dims)]
            other = [(x2[:, m] <= x1[i, m]) == bool(mask >> m & 1) for m in range(dims)]
            largest = max(
                largest,
                abs(np.mean(np.all(inside, axis=0)) - np.mean(np.all(other, axis=0))),
            )
    return largest


@pytest.fixture
def two_samples():
    rng = np.random.default_rng(0)
    return sample(rng, 300), sample(rng, 350)


class TestDocumentedUsage:
    def test_readme_example(self):
        rng = np.random.default_rng(0)
        x1, y1 = rng.normal(size=(2, 1000))
        x2, y2 = rng.normal(size=(2, 1000))
        d, p = ks2d2s(x1, y1, x2, y2)
        assert 0 <= d <= 1
        assert 0 <= p <= 1
        d_boot, p_boot = ks2d2s(x1, y1, x2, y2, nboot=200, n_jobs=2)
        assert 0 <= d_boot <= 1
        assert 0 <= p_boot <= 1


class TestStatistic:
    def test_identical_samples_give_one_over_n(self):
        rng = np.random.default_rng(1)
        x, y = sample(rng, 400)
        d, _ = ks2d2s(x, y, x, y)
        assert d == pytest.approx(1 / 400, rel=1e-5)

    def test_identical_tied_samples_give_one_over_n(self):
        rng = np.random.default_rng(6)
        x, y = tied_sample(rng, 400)
        d, _ = ks2d2s(x, y, x, y)
        assert d == pytest.approx(1 / 400, rel=1e-5)

    def test_separated_samples_give_the_largest_possible_difference(self):
        rng = np.random.default_rng(2)
        x1, y1 = sample(rng, 200)
        x2, y2 = sample(rng, 300, center=(1000.0, 50.0))
        assert maxdist_wrapper(x1, y1, x2, y2) == 1.0
        d, _ = ks2d2s(x1, y1, x2, y2)
        assert d > 0.9

    def test_shift_increases_statistic(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        d_same, _ = ks2d2s(x1, y1, x1, y1)
        d_independent, _ = ks2d2s(x1, y1, x2, y2)
        d_shifted, _ = ks2d2s(x1, y1, x2, y2 + 0.5)
        assert d_same < d_independent < d_shifted

    def test_agrees_with_reference(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        assert maxdist_wrapper(x1, y1, x2, y2) == pytest.approx(
            reference_maxdist(x1, y1, x2, y2), rel=1e-12
        )
        assert maxdist_wrapper(x2, y2, x1, y1) == pytest.approx(
            reference_maxdist(x2, y2, x1, y1), rel=1e-12
        )
        expected = (reference_maxdist(x1, y1, x2, y2) + reference_maxdist(x2, y2, x1, y1)) / 2
        assert avgmaxdist(x1, y1, x2, y2) == pytest.approx(expected, rel=1e-12)

    def test_agrees_with_reference_on_tied_coordinates(self):
        rng = np.random.default_rng(9)
        (x1, y1), (x2, y2) = tied_sample(rng, 60), tied_sample(rng, 80)
        assert maxdist_wrapper(x1, y1, x2, y2) == pytest.approx(
            reference_maxdist(x1, y1, x2, y2), rel=1e-12
        )
        assert maxdist_wrapper(x2, y2, x1, y1) == pytest.approx(
            reference_maxdist(x2, y2, x1, y1), rel=1e-12
        )

    def test_agrees_with_reference_beyond_single_precision(self):
        """Coordinates 1e-3 apart around 1e6 collapse to one value in single precision only."""
        rng = np.random.default_rng(11)
        x1, y1 = 1e6 + rng.normal(size=(2, 120)) * 1e-3
        x2, y2 = 1e6 + rng.normal(size=(2, 90)) * 1e-3
        assert maxdist_wrapper(x1, y1, x2, y2) == pytest.approx(
            reference_maxdist(x1, y1, x2, y2), rel=1e-12
        )
        assert maxdist_wrapper(x2, y2, x1, y1) == pytest.approx(
            reference_maxdist(x2, y2, x1, y1), rel=1e-12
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

    def test_the_positive_term_of_a_quadrant_without_the_origin_counts_one_point_more(self):
        # above and to the right of (-1, -1) lie both points of the first sample at (0, 0)
        # and no point of the second: two of four against zero. The positive term of that
        # quadrant counts one point of the first sample more, three of four, where the largest
        # absolute difference between the fractions is one half in either direction
        x1, y1 = np.array([-1.0, -1.0, 0.0, 0.0]), np.array([-1.0, -1.0, 0.0, 0.0])
        x2, y2 = np.array([-1.0, -1.0, -1.0, 1.0]), np.array([-1.0, -1.0, 1.0, -1.0])
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.75
        assert maxdist_wrapper(x2, y2, x1, y1) == 0.5
        assert (
            largest_absolute_difference(np.column_stack([x1, y1]), np.column_stack([x2, y2])) == 0.5
        )
        assert (
            largest_absolute_difference(np.column_stack([x2, y2]), np.column_stack([x1, y1])) == 0.5
        )


class TestPValue:
    def test_identical_samples_are_not_rejected(self):
        rng = np.random.default_rng(3)
        x, y = sample(rng, 400)
        _, p = ks2d2s(x, y, x, y)
        assert p > 0.99

    def test_separated_samples_are_rejected(self):
        rng = np.random.default_rng(4)
        x1, y1 = sample(rng, 200)
        x2, y2 = sample(rng, 300, center=(1000.0, 50.0))
        _, p = ks2d2s(x1, y1, x2, y2)
        assert p < 1e-10

    def test_shift_lowers_p_value(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_independent = ks2d2s(x1, y1, x2, y2)
        _, p_shifted = ks2d2s(x1, y1, x2, y2 + 0.5)
        assert p_shifted < p_independent

    def test_analytic_p_value_is_the_approximation_of_press_2007(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        n1, n2 = len(x1), len(x2)
        D, p = ks2d2s(x1, y1, x2, y2)
        sqen = np.sqrt(n1 * n2 / (n1 + n2))
        r = np.sqrt(1 - 0.5 * (pearsonr(x1, y1)[0] ** 2 + pearsonr(x2, y2)[0] ** 2))
        expected = kstwobign.sf(D * sqen / (1 + r * (0.25 - 0.75 / sqen)))
        assert p == pytest.approx(expected, rel=1e-12)

    def test_analytic_p_value_is_finite_for_a_linear_coordinate(self):
        rng = np.random.default_rng(12)
        x1, x2 = rng.normal(size=(2, 300))
        _, p = ks2d2s(x1, 2 * x1, x2, -3 * x2)
        assert np.isfinite(p)

    def test_permutation_p_value_is_on_the_grid_of_its_count(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        nboot = 100
        _, p = ks2d2s(x1, y1, x2, y2, nboot=nboot)
        assert 1 / (nboot + 1) <= p <= 1
        assert p * (nboot + 1) == pytest.approx(round(p * (nboot + 1)))

    def test_permutation_p_value_is_double_precision(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p = ks2d2s(x1, y1, x2, y2, nboot=100)
        assert p.dtype == np.float64

    def test_permutation_identical_samples_are_not_rejected(self):
        rng = np.random.default_rng(5)
        x, y = sample(rng, 300)
        _, p = ks2d2s(x, y, x, y, nboot=100)
        assert p == 1.0

    def test_permutation_identical_tied_samples_count_every_relabelling(self):
        # every relabelling of one sample gives the same statistic: the ties with the observed
        # statistic are relabellings at or above it
        rng = np.random.default_rng(10)
        x, y = tied_sample(rng, 300)
        _, p = ks2d2s(x, y, x, y, nboot=100)
        assert p == 1.0

    def test_permutation_shift_is_rejected(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p = ks2d2s(x1, y1, x2, y2 + 1.0, nboot=100)
        assert p < 0.5

    def test_permutation_counts_the_relabellings_at_or_above_the_observed_statistic(
        self, two_samples, monkeypatch
    ):
        (x1, y1), (x2, y2) = two_samples
        d, _ = ks2d2s(x1, y1, x2, y2)
        observed = round(d * 2 * len(x1) * len(x2))
        # one relabelling ties the observed statistic, two lie above it, three below it
        numerators = iter([observed, observed + 1, observed + 2, 0, 0, 0])
        monkeypatch.setattr("ndtest.ksnd._relabeled_numerator", lambda *args: next(numerators))
        _, p = ks2d2s(x1, y1, x2, y2, nboot=6, rng=0)
        assert p == (1 + 3) / 7

    def test_permutation_p_value_does_not_depend_on_n_jobs(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_serial = ks2d2s(x1, y1, x2, y2, nboot=50, n_jobs=1, rng=0)
        _, p_parallel = ks2d2s(x1, y1, x2, y2, nboot=50, n_jobs=2, rng=0)
        assert p_serial == p_parallel

    def test_permutation_runs_in_the_requested_backend(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_threads = ks2d2s(x1, y1, x2, y2, nboot=20, n_jobs=2, backend="threading", rng=0)
        _, p_serial = ks2d2s(x1, y1, x2, y2, nboot=20, n_jobs=1, rng=0)
        assert p_threads == p_serial

    def test_permutation_runs_in_threads_by_default(self, two_samples, monkeypatch):
        (x1, y1), (x2, y2) = two_samples
        backends = []

        def spy(**kwargs):
            backends.append(kwargs["backend"])
            return Parallel(**kwargs)

        monkeypatch.setattr("ndtest.ksnd.Parallel", spy)
        ks2d2s(x1, y1, x2, y2, nboot=10, n_jobs=2, rng=0)
        assert backends == ["threading"]

    def test_permutation_is_repeatable_for_a_seed(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_first = ks2d2s(x1, y1, x2, y2, nboot=100, rng=3)
        _, p_second = ks2d2s(x1, y1, x2, y2, nboot=100, rng=3)
        assert p_first == p_second

    def test_permutation_accepts_a_generator(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        _, p_from_generator = ks2d2s(x1, y1, x2, y2, nboot=100, rng=np.random.default_rng(3))
        _, p_from_seed = ks2d2s(x1, y1, x2, y2, nboot=100, rng=3)
        assert p_from_generator == p_from_seed

    def test_permutation_leaves_the_global_random_state_alone(self, two_samples):
        (x1, y1), (x2, y2) = two_samples
        np.random.seed(0)
        expected = np.random.random()
        np.random.seed(0)
        ks2d2s(x1, y1, x2, y2, nboot=20)
        assert np.random.random() == expected

    def test_permutation_p_value_is_calibrated_under_the_null(self):
        # under the null the pooled sample is exchangeable and the p-value is uniform, so 5% of
        # the datasets give p <= 0.05; 300 datasets have a binomial standard error of 1.3 points
        rng = np.random.default_rng(15)
        small = 0
        for _ in range(300):
            points = rng.normal(size=(2, 2, 40))
            (x1, y1), (x2, y2) = points
            _, p = ks2d2s(x1, y1, x2, y2, nboot=99, rng=rng)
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
            _, p = ks2d2s(x1, y1, x2, y2)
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


class TestKstest:
    """The test of any number of dimensions on the CPU."""

    @pytest.mark.parametrize("tie", [False, True])
    def test_two_dimensions_are_ks2d2s(self, tie):
        rng = np.random.default_rng(20)
        if tie:
            x1, x2 = tied_sample(rng, 300), tied_sample(rng, 500)
        else:
            x1, x2 = sample(rng, 300), sample(rng, 500)
        x1, x2 = np.column_stack(x1), np.column_stack(x2)
        assert kstest(x1, x2) == ks2d2s(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1])
        assert kstest(x1, x2, permutations=100, rng=7, n_jobs=2) == ks2d2s(
            x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], nboot=100, rng=7, n_jobs=2
        )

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
        statistic, _ = kstest(x1, x2, permutations=5, rng=0)
        assert statistic == pytest.approx(reference_avgmaxdist(x1, x2), rel=1e-12)

    def test_the_size_of_a_block_does_not_change_the_result(self, monkeypatch):
        # the default block holds a few hundred origins; the smallest budget walks one at a time
        rng = np.random.default_rng(22)
        x1, x2 = rng.normal(size=(300, 3)), rng.normal(size=(400, 3))
        expected = kstest(x1, x2, permutations=50, rng=1)
        assert expected[1] > 1 / 51
        monkeypatch.setattr("ndtest.ksnd._INDICATOR_ENTRIES", 7)
        monkeypatch.setattr("ndtest.ksnd._COUNT_ENTRIES", 8)
        assert kstest(x1, x2, permutations=50, rng=1) == expected

    def test_p_value_is_on_the_grid_of_its_count(self):
        rng = np.random.default_rng(23)
        x1, x2 = rng.normal(size=(100, 3)), rng.normal(size=(150, 3))
        _, p = kstest(x1, x2, permutations=40, rng=0)
        assert 1 / 41 <= p <= 1
        assert p * 41 == pytest.approx(round(p * 41))

    def test_n_jobs_does_not_change_the_result(self):
        rng = np.random.default_rng(24)
        x1, x2 = rng.normal(size=(400, 3)), rng.normal(size=(400, 3))
        expected = kstest(x1, x2, permutations=30, rng=1)
        assert expected[1] > 1 / 31
        assert kstest(x1, x2, permutations=30, rng=1, n_jobs=2) == expected
        assert kstest(x1, x2, permutations=30, rng=1, n_jobs=-1) == expected

    def test_zero_jobs_are_refused(self):
        rng = np.random.default_rng(27)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        with pytest.raises(ValueError, match="non-zero"):
            kstest(x1, x2, permutations=5, rng=0, n_jobs=0)

    def test_identical_tied_samples_give_one_over_n(self):
        rng = np.random.default_rng(25)
        x = rng.integers(0, 5, size=(400, 3)).astype(float)
        statistic, p = kstest(x, x, permutations=20, rng=0)
        assert statistic == pytest.approx(1 / 400, rel=1e-5)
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
        statistic, p = kstest(x1, x2, permutations=0)
        moved = [np.column_stack([np.exp(x[:, dim]) for dim in range(dims)]) for x in (x1, x2)]
        assert kstest(*moved, permutations=0) == (statistic, p)

    @pytest.mark.parametrize("dims", [1, 2, 3])
    def test_is_invariant_to_strictly_decreasing_transformations_without_ties(self, dims):
        # an orthant is closed below the origin and open above it. Without a tie no point lies
        # on the boundary, so a decreasing transformation moves the whole orthant and nothing
        # changes. In two dimensions the kernel forms the fractions in floating point, so the
        # statistic is held to its whole number over 2 n1 n2, the quantity the p-value compares
        rng = np.random.default_rng(28)
        x1, x2 = rng.normal(size=(60, dims)), rng.normal(size=(80, dims)) + 0.2
        statistic, p = kstest(x1, x2, permutations=0)
        moved = [np.column_stack([-x[:, dim] for dim in range(dims)]) for x in (x1, x2)]
        moved_statistic, moved_p = kstest(*moved, permutations=0)
        assert round(moved_statistic * 2 * 60 * 80) == round(statistic * 2 * 60 * 80)
        assert moved_p == p == 1.0
        if dims != 2:
            assert moved_statistic == statistic

    @pytest.mark.parametrize("dims", [2, 3])
    def test_a_decreasing_transformation_of_a_tied_coordinate_can_change_the_statistic(self, dims):
        # with a tie the points that share the coordinate of an origin lie on the side of the
        # origin, and a decreasing transformation moves them to the other side
        rng = np.random.default_rng(1)
        x1, x2 = rng.normal(size=(60, dims)), rng.normal(size=(80, dims))
        x1[:, 0], x2[:, 0] = np.round(x1[:, 0], 1), np.round(x2[:, 0], 1)
        statistic, _ = kstest(x1, x2, permutations=0)
        x1[:, 0], x2[:, 0] = -x1[:, 0], -x2[:, 0]
        moved_statistic, _ = kstest(x1, x2, permutations=0)
        assert round(moved_statistic * 2 * 60 * 80) != round(statistic * 2 * 60 * 80)

    @pytest.mark.parametrize("dims", [2, 3])
    def test_the_positive_term_of_an_orthant_without_the_origin_counts_one_point_more(self, dims):
        # the sample of the test of the kernel: above and to the right of (-1, -1) the first
        # sample has two points of four and the second none, one half, whose positive term
        # counts three points of four
        first = np.array([[-1.0, -1.0], [-1.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
        second = np.array([[-1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]])
        if dims == 3:
            first = np.column_stack([first, np.zeros(4)])
            second = np.column_stack([second, np.zeros(4)])
        statistic, _ = kstest(first, second, permutations=0)
        assert statistic == pytest.approx(5 / 8)
        assert largest_absolute_difference(first, second) == pytest.approx(1 / 2)
        assert largest_absolute_difference(second, first) == pytest.approx(1 / 2)

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize("dims", [1, 2, 3])
    def test_is_at_the_largest_absolute_difference_and_at_most_one_point_above(self, dims, tie):
        # the larger term of an orthant is the difference of the fractions or that difference
        # with one point of the sample of the origin added
        rng = np.random.default_rng(29)
        n1, n2 = 40, 60
        if tie:
            x1 = rng.integers(0, 4, size=(n1, dims)).astype(float)
            x2 = rng.integers(0, 4, size=(n2, dims)).astype(float)
        else:
            x1 = rng.normal(size=(n1, dims))
            x2 = rng.normal(size=(n2, dims)) + 0.2
        statistic, _ = kstest(x1, x2, permutations=0)
        plain = (largest_absolute_difference(x1, x2) + largest_absolute_difference(x2, x1)) / 2
        assert plain - 1e-12 <= statistic <= plain + (1 / n1 + 1 / n2) / 2 + 1e-12

    def test_in_one_dimension_without_ties_it_is_the_statistic_of_scipy(self):
        rng = np.random.default_rng(30)
        for _ in range(20):
            n1, n2 = rng.integers(20, 120, size=2)
            x1, x2 = rng.normal(size=n1), rng.normal(size=n2) + 0.3
            statistic, _ = kstest(x1[:, None], x2[:, None], permutations=0)
            assert statistic == pytest.approx(ks_2samp(x1, x2).statistic, rel=1e-12)

    def test_analytic_p_value_needs_two_dimensions(self):
        rng = np.random.default_rng(26)
        x1, x2 = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
        with pytest.raises(ValueError, match="two dimensions"):
            kstest(x1, x2)

    def test_a_one_dimensional_sample_is_refused(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            kstest(np.zeros(10), np.zeros((10, 3)), permutations=5, rng=0)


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
        d, _ = ks2d2s([1, 2], [1, 2], [1, 2], [1, 2])
        assert d == pytest.approx(0.5)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(AssertionError):
            ks2d2s([1, 2], [1, 2, 3], [1, 2], [1, 2])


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
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.14809523809523809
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
        assert maxdist_wrapper(x1, y1, x2, y2) == 0.8333333333333334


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
