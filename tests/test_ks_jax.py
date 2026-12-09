"""Tests of the Kolmogorov-Smirnov test on a jax device."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ndtest.ks_jax import kstest_jax
from ndtest.ksnd import ks2d2s


def sample(rng, n, dims, center=0.0, tie=False):
    """Draw one sample of n points in dims dimensions."""
    if tie:
        return rng.integers(0, 4, size=(n, dims)).astype(float)
    return center + rng.normal(size=(n, dims))


def reference_maxdist(x1, x2):
    """Largest difference between the two empirical distribution functions with the points
    of the first sample as origins, by the definition of the statistic in d dimensions.

    At every point of the first sample the space is cut into the 2^d orthants and the
    fractions of both samples in each orthant are compared. An orthant holds every point on
    its low edges, so a point sees the points that share a coordinate. This is slow and
    independent of the device implementation.
    """
    n1, dims = x1.shape
    largest = 0.0
    for i in range(n1):
        best = 0.0
        for mask in range(2**dims):
            # the dimensions of the mask hold the points at most the origin's coordinate
            sides1 = [(x1[:, m] <= x1[i, m]) == bool(mask >> m & 1) for m in range(dims)]
            sides2 = [(x2[:, m] <= x1[i, m]) == bool(mask >> m & 1) for m in range(dims)]
            f1 = np.mean(np.all(sides1, axis=0))
            f2 = np.mean(np.all(sides2, axis=0))
            difference = f1 - f2 - (1 / n1 if mask == 2**dims - 1 else 0.0)
            best = max(best, difference + 1 / n1, -difference)
        largest = max(largest, best)
    return largest


def reference_avgmaxdist(x1, x2):
    return (reference_maxdist(x1, x2) + reference_maxdist(x2, x1)) / 2


def two_dimensions(rng, n1, n2, tie):
    x1 = sample(rng, n1, 2, tie=tie)
    x2 = sample(rng, n2, 2, tie=tie)
    if tie:
        x2 += rng.choice([0.0, 0.5], size=x2.shape)
    return x1, x2


class TestDocumentedUsage:
    def test_readme_example(self):
        rng = np.random.default_rng(0)
        x1 = rng.normal(size=(1000, 3))
        x2 = rng.normal(size=(1000, 3)) + 0.1
        statistic, p = kstest_jax(x1, x2, permutations=200, rng=0)
        assert 0 <= statistic <= 1
        assert 0 <= p <= 1


class TestStatistic:
    def test_two_dimensions_are_the_fortran_kernel(self):
        rng = np.random.default_rng(0)
        x1, x2 = two_dimensions(rng, 120, 200, tie=False)
        D_kernel, p_kernel = ks2d2s(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1])
        statistic, p = kstest_jax(x1, x2)
        assert statistic == D_kernel
        assert p == p_kernel

    def test_two_dimensions_with_ties_are_the_same_whole_number_as_the_kernel(self):
        # the kernel divides in a chain of floating-point operations and the device divides
        # the whole numerator once, so the last digit of the two can differ
        rng = np.random.default_rng(1)
        x1, x2 = two_dimensions(rng, 60, 80, tie=True)
        D_kernel, _ = ks2d2s(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1])
        statistic, _ = kstest_jax(x1, x2)
        assert round(statistic * 2 * 60 * 80) == round(D_kernel * 2 * 60 * 80)
        assert statistic == pytest.approx(D_kernel, rel=1e-12)

    def test_coordinates_beyond_single_precision_are_told_apart(self):
        # coordinates 1e-3 apart around 1e6 collapse to one value in single precision only
        rng = np.random.default_rng(2)
        x1 = 1e6 + rng.normal(size=(120, 2)) * 1e-3
        x2 = 1e6 + rng.normal(size=(90, 2)) * 1e-3
        D_kernel, _ = ks2d2s(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1])
        statistic, _ = kstest_jax(x1, x2)
        assert statistic == D_kernel

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize("dims", [1, 2, 3, 4])
    def test_agrees_with_the_definition(self, dims, tie):
        rng = np.random.default_rng(3)
        x1 = sample(rng, 50, dims, tie=tie)
        x2 = sample(rng, 70, dims, center=0.2, tie=tie)
        statistic, _ = kstest_jax(x1, x2, permutations=5, rng=0)
        assert statistic == pytest.approx(reference_avgmaxdist(x1, x2), rel=1e-12)

    def test_identical_samples_give_one_over_n(self):
        rng = np.random.default_rng(4)
        x = sample(rng, 400, 3)
        statistic, _ = kstest_jax(x, x, permutations=5, rng=0)
        assert statistic == pytest.approx(1 / 400, rel=1e-5)

    def test_separated_samples_give_the_largest_difference(self):
        rng = np.random.default_rng(5)
        x1 = sample(rng, 100, 3)
        x2 = sample(rng, 100, 3, center=1000.0)
        statistic, _ = kstest_jax(x1, x2, permutations=5, rng=0)
        assert statistic == 1.0

    def test_tied_coordinates_do_not_depend_on_the_order_of_the_points(self):
        rng = np.random.default_rng(6)
        x1, x2 = sample(rng, 60, 3, tie=True), sample(rng, 80, 3, tie=True)
        statistic, _ = kstest_jax(x1, x2, permutations=5, rng=0)
        for _ in range(5):
            a = x1[rng.permutation(60)], x2[rng.permutation(80)]
            assert kstest_jax(*a, permutations=5, rng=0)[0] == statistic


class TestPValue:
    def test_p_value_is_on_the_grid_of_its_count(self):
        rng = np.random.default_rng(7)
        x1, x2 = sample(rng, 100, 3), sample(rng, 150, 3)
        _, p = kstest_jax(x1, x2, permutations=40, rng=0)
        assert 1 / 41 <= p <= 1
        assert p * 41 == pytest.approx(round(p * 41))

    def test_identical_samples_give_p_one_and_a_far_shift_the_floor(self):
        rng = np.random.default_rng(8)
        x1, x2 = sample(rng, 100, 3), sample(rng, 150, 3)
        _, p = kstest_jax(x1, x1, permutations=20, rng=0)
        assert p == 1.0
        _, p = kstest_jax(x1, x2 + 50, permutations=20, rng=0)
        assert p == pytest.approx(1 / 21)

    def test_zero_permutations_give_p_one(self):
        rng = np.random.default_rng(9)
        x1, x2 = sample(rng, 40, 3), sample(rng, 40, 3)
        _, p = kstest_jax(x1, x2, permutations=0, rng=0)
        assert p == 1.0

    def test_is_repeatable_for_a_seed(self):
        rng = np.random.default_rng(10)
        x1, x2 = sample(rng, 100, 3), sample(rng, 150, 3)
        first = kstest_jax(x1, x2, permutations=30, rng=7)
        second = kstest_jax(x1, x2, permutations=30, rng=7)
        assert first == second
        other = kstest_jax(x1, x2, permutations=30, rng=8)
        assert other[0] == first[0]

    def test_two_dimensions_relabel_as_the_fortran_kernel_does(self):
        # the same rng gives the same relabellings, so both backends count the same; the
        # samples come from one distribution, so about half of the relabellings reach the
        # observed statistic and a different relabelling would change the count
        rng = np.random.default_rng(11)
        x1, x2 = sample(rng, 120, 2, tie=True), sample(rng, 200, 2, tie=True)
        _, p_kernel = ks2d2s(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], nboot=60, rng=5)
        assert 1 / 61 < p_kernel < 1
        _, p_device = kstest_jax(x1, x2, permutations=60, rng=5)
        _, p_kernel = ks2d2s(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], nboot=60, rng=5)
        assert p_device == p_kernel

    def test_analytic_p_value_needs_two_dimensions(self):
        rng = np.random.default_rng(12)
        x1, x2 = sample(rng, 40, 3), sample(rng, 40, 3)
        with pytest.raises(ValueError, match="two dimensions"):
            kstest_jax(x1, x2)


class TestInputs:
    def test_a_one_dimensional_sample_is_refused(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            kstest_jax(np.zeros(10), np.zeros((10, 2)), permutations=5, rng=0)

    def test_the_numbers_of_dimensions_must_agree(self):
        with pytest.raises(ValueError, match="same number of dimensions"):
            kstest_jax(np.zeros((10, 2)), np.zeros((10, 3)), permutations=5, rng=0)

    def test_an_empty_sample_is_refused(self):
        with pytest.raises(ValueError, match="non-empty"):
            kstest_jax(np.zeros((0, 2)), np.zeros((10, 2)), permutations=5, rng=0)

    def test_a_value_that_is_not_finite_is_refused(self):
        x = np.zeros((10, 2))
        x[3, 1] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            kstest_jax(x, np.zeros((10, 2)), permutations=5, rng=0)

    def test_lists_are_accepted(self):
        statistic, _ = kstest_jax(
            [[0.0, 0.0], [1.0, 1.0]], [[0.5, 0.5], [2.0, 2.0]], permutations=5, rng=0
        )
        assert 0 <= statistic <= 1
