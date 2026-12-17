"""Tests of the infrastructure shared by the permutation tests."""

import numpy as np
import pytest

from ndtest.permutation import (
    PermutationResolution,
    _assemble_pvalue,
    _check_nonnegative_int,
    _check_optional_nonnegative_int,
    _check_optional_positive_int,
    _check_positive_int,
    _fresh_seed,
    _p_value,
    _relabellings,
    _tail,
    _two_tailed_p_value,
    permutation_resolution,
)


class TestPermutationResolution:
    """`permutation_resolution`: the p-value floor and step of a permutation
    count, and the smallest count that reaches a level."""

    def test_given_permutations(self):
        one = permutation_resolution(permutations=200)
        assert isinstance(one, PermutationResolution)
        assert one.permutations == 200
        assert one.p_min == pytest.approx(1 / 201)
        assert one.step == pytest.approx(1 / 201)
        two = permutation_resolution(permutations=200, two_tailed=True)
        assert two.p_min == pytest.approx(2 / 201)
        assert two.step == pytest.approx(2 / 201)
        assert permutation_resolution(permutations=0).p_min == 1.0
        assert permutation_resolution(permutations=0, two_tailed=True).p_min == 1.0

    @pytest.mark.parametrize(
        ("alpha", "count"),
        [
            (0.05, 19),
            (0.1, 9),
            (0.02, 49),
            (1 / 49, 48),
            # one ulp below 0.2: 1 / alpha rounds to 5, and 1 / 5 is above alpha
            (np.nextafter(0.2, 0), 5),
            (0.5, 1),
            (0.999, 1),
            (1e-3, 999),
        ],
    )
    def test_given_alpha(self, alpha, count):
        res = permutation_resolution(alpha=alpha)
        assert res.permutations == count
        assert res.p_min <= alpha
        if count > 0:
            # one permutation fewer cannot reach alpha
            assert 1 / count > alpha

    @pytest.mark.parametrize(
        ("alpha", "count"),
        [(0.05, 39), (0.1, 19), (0.02, 99), (0.049, 40), (0.5, 3), (0.999, 2), (1e-3, 1999)],
    )
    def test_given_alpha_two_tailed(self, alpha, count):
        # the two-tailed p-value is twice a one-sided one, so its floor is 2 / (1 + P)
        res = permutation_resolution(alpha=alpha, two_tailed=True)
        assert res.permutations == count
        assert res.p_min <= alpha
        if count > 0:
            assert 2 / count > alpha

    def test_input_validation(self):
        with pytest.raises(ValueError, match="exactly one"):
            permutation_resolution()
        with pytest.raises(ValueError, match="exactly one"):
            permutation_resolution(permutations=10, alpha=0.05)
        with pytest.raises(ValueError, match="alpha"):
            permutation_resolution(alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            permutation_resolution(alpha=0.0)
        for bad in (-1, True, False, 1.5, "10"):
            with pytest.raises(ValueError, match="non-negative"):
                permutation_resolution(permutations=bad)

    def test_keyword_only(self):
        with pytest.raises(TypeError, match="positional"):
            permutation_resolution(10)


class TestPValue:
    def test_one_tailed_counts_the_relabellings_at_or_above_the_observed_statistic(self):
        assert _p_value(0, 0) == 1.0
        assert _p_value(0, 19) == pytest.approx(1 / 20)
        assert _p_value(5, 19) == pytest.approx(6 / 20)
        assert _p_value(19, 19) == 1.0

    def test_two_tailed_is_twice_the_smaller_one_sided_p_value_capped_at_one(self):
        assert _two_tailed_p_value(20, 79, 99) == pytest.approx(2 * 21 / 100)
        assert _two_tailed_p_value(79, 20, 99) == pytest.approx(2 * 21 / 100)
        assert _two_tailed_p_value(48, 51, 99) == pytest.approx(2 * 49 / 100)
        assert _two_tailed_p_value(49, 50, 99) == 1.0
        # ties count in both tails and the cap keeps the p-value at most 1
        assert _two_tailed_p_value(60, 60, 99) == 1.0
        assert _two_tailed_p_value(0, 99, 99) == pytest.approx(2 / 100)
        assert _two_tailed_p_value(0, 0, 0) == 1.0

    @pytest.mark.parametrize("permutations", [1, 2, 19, 99, 199, 200])
    def test_two_tailed_is_exact_at_its_attainable_levels(self, permutations):
        # under the null, with no tie, the observed statistic takes each rank r of the
        # 1 + P sorted statistics with the same probability; the p-value of rank r rejects
        # at the level 2 k / (1 + P) for exactly 2 k ranks, so the size equals the level
        p_values = [
            _two_tailed_p_value(permutations + 1 - r, r - 1, permutations)
            for r in range(1, permutations + 2)
        ]
        for k in range(1, (permutations + 1) // 2 + 1):
            level = 2 * k / (permutations + 1)
            assert sum(p <= level + 1e-12 for p in p_values) == 2 * k
        assert min(p_values) == pytest.approx(2 / (permutations + 1))

    def test_negative_count_is_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            _p_value(0, -1)
        with pytest.raises(ValueError, match="non-negative"):
            _two_tailed_p_value(0, 0, -1)


class TestTail:
    def test_names_the_side_with_fewer_relabellings(self):
        # 20 relabellings at or above the observed statistic and 79 at or below it: the
        # observed statistic lies toward the high end of the null, and the other way round
        assert _tail(20, 79) == "upper"
        assert _tail(79, 20) == "lower"
        assert _tail(0, 99) == "upper"
        assert _tail(99, 0) == "lower"

    def test_is_none_when_the_two_tails_count_the_same(self):
        assert _tail(50, 50) is None
        assert _tail(0, 0) is None
        assert _tail(99, 99) is None


class TestAssemblePValue:
    def test_one_tailed_returns_the_statistic_and_the_upper_p_value(self):
        assert _assemble_pvalue(0.5, 20, 79, permutations=99, two_tailed=False) == (
            0.5,
            pytest.approx(21 / 100),
        )

    def test_two_tailed_returns_the_statistic_the_doubled_p_value_and_the_tail(self):
        assert _assemble_pvalue(0.5, 20, 79, permutations=99, two_tailed=True) == (
            0.5,
            pytest.approx(2 * 21 / 100),
            "upper",
        )
        assert _assemble_pvalue(0.5, 99, 0, permutations=99, two_tailed=True) == (
            0.5,
            pytest.approx(2 / 100),
            "lower",
        )
        assert _assemble_pvalue(0.5, 99, 99, permutations=99, two_tailed=True) == (
            0.5,
            1.0,
            None,
        )


class TestRelabellings:
    def test_rows_are_permutations_of_the_pooled_indices(self):
        rows = _relabellings(9, 25, np.random.default_rng(0))
        assert rows.shape == (25, 9)
        np.testing.assert_array_equal(np.sort(rows, axis=1), np.broadcast_to(np.arange(9), (25, 9)))

    def test_a_block_gives_the_rows_drawn_one_at_a_time(self):
        rng_block, rng_one = np.random.default_rng(5), np.random.default_rng(5)
        for row in _relabellings(9, 4, rng_block):
            np.testing.assert_array_equal(row, _relabellings(9, 1, rng_one)[0])


class TestFreshSeed:
    def test_is_an_integer_below_the_limit_of_a_key(self):
        seed = _fresh_seed()
        assert isinstance(seed, int)
        assert 0 <= seed < 2**31 - 1

    def test_leaves_the_global_state_of_numpy_alone(self):
        np.random.seed(1)
        expected = np.random.random()
        np.random.seed(1)
        _fresh_seed()
        assert np.random.random() == expected


class TestPositiveIntValidation:
    def test_accepts_positive_python_and_numpy_ints(self):
        assert _check_positive_int("limit", 1) == 1
        assert type(_check_positive_int("limit", np.int64(8))) is int
        assert _check_optional_positive_int("limit", None) is None
        assert _check_optional_positive_int("limit", np.int32(4)) == 4
        assert _check_nonnegative_int("count", 0) == 0
        assert type(_check_nonnegative_int("count", np.int64(5))) is int
        assert _check_optional_nonnegative_int("count", None) is None
        assert _check_optional_nonnegative_int("count", np.int32(0)) == 0

    def test_refuses_non_positive_booleans_and_non_ints(self):
        for bad in (None, 0, -3, True, False, 1.5, "8"):
            with pytest.raises(ValueError, match="limit"):
                _check_positive_int("limit", bad)
        for bad in (0, -3, True, False, 1.5, "8"):
            with pytest.raises(ValueError, match="limit"):
                _check_optional_positive_int("limit", bad)
        for bad in (None, -1, True, False, 1.5, "8"):
            with pytest.raises(ValueError, match="count"):
                _check_nonnegative_int("count", bad)
        for bad in (-1, True, False, 1.5, "8"):
            with pytest.raises(ValueError, match="count"):
                _check_optional_nonnegative_int("count", bad)
