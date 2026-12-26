"""Tests of the energy test with numpy."""

import inspect
import itertools
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import chi2, spearmanr

import ndtest.energy
from ndtest.energy import (
    _INVERSION_BYTES,
    _PERM_BLOCK_BYTES,
    _QF_WORK,
    _R_TOL,
    _chunk_energy_distance,
    _chunk_within_scales,
    _inversion_chunk_panels,
    _masked_energy_stats,
    _perm_block_size,
    _qf_sf,
    _qf_tail_probs,
    _spectrum_moments,
    _three_moment_sf,
    energy_distance,
    energy_null,
    energynd2s,
)
from ndtest.permutation import _relabellings, permutation_resolution


class TestDocumentedUsage:
    def test_readme_example(self):
        rng = np.random.default_rng(0)
        x1 = rng.normal(size=(1000, 3))
        x2 = rng.normal(size=(800, 3)) + 0.1
        statistic, p_upper, p_lower = energynd2s(x1, x2, permutations=200, rng=0)
        assert statistic > 0
        assert 1 / 201 <= p_upper <= 1
        assert 1 / 201 <= p_lower <= 1


class TestEnergyDistance:
    def test_matches_the_recorded_value(self, energy_samples, energy_reference):
        x1, x2 = energy_samples(shift=0.3)
        assert energy_distance(x1, x2) == pytest.approx(
            energy_reference["statistic_shift_0.3"], rel=1e-12
        )
        x1, x2 = energy_samples()
        assert energy_distance(x1, x2) == pytest.approx(
            energy_reference["statistic_shift_0.0"], rel=1e-12
        )

    def test_is_zero_for_identical_samples_and_grows_with_the_shift(self):
        rng = np.random.default_rng(1)
        x1 = rng.normal(size=(50, 2))
        assert energy_distance(x1, x1) == 0.0
        x2 = rng.normal(size=(60, 2))
        distances = [energy_distance(x1, x2 + shift) for shift in (0.0, 0.5, 1.0, 2.0)]
        assert distances == sorted(distances)

    def test_lists_are_accepted(self):
        assert energy_distance([[0.0, 0.0], [1.0, 1.0]], [[0.5, 0.5], [2.0, 2.0]]) > 0

    def test_nan_and_inf_are_refused(self):
        for bad in (np.nan, np.inf, -np.inf):
            x1 = np.ones((10, 2))
            x1[3, 1] = bad
            with pytest.raises(ValueError, match="NaN or Inf"):
                energy_distance(x1, np.zeros((10, 2)))
            with pytest.raises(ValueError, match="NaN or Inf"):
                energy_distance(np.zeros((10, 2)), x1)

    def test_feature_shape_mismatch(self):
        with pytest.raises(ValueError, match="feature shape"):
            energy_distance(np.zeros((10, 2)), np.zeros((10, 3)))
        with pytest.raises(ValueError, match="2D"):
            energy_distance(np.zeros(10), np.zeros(10))
        with pytest.raises(ValueError, match="2D"):
            energy_distance(np.zeros((4, 2, 2)), np.zeros((4, 2, 2)))
        with pytest.raises(ValueError, match="non-empty"):
            energy_distance(np.zeros((0, 2)), np.zeros((4, 2)))


class TestEnergyTest:
    def test_same_distribution_gives_large_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        statistic, p_upper, p_lower = energynd2s(
            x1, x2, permutations=200, rng=np.random.default_rng(0)
        )
        assert statistic == pytest.approx(energy_distance(x1, x2), rel=1e-12)
        assert p_upper > 0.05
        assert p_lower > 0.05

    def test_shifted_distribution_gives_small_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_upper, p_lower = energynd2s(x1, x2, permutations=200, rng=np.random.default_rng(0))
        assert p_upper < 0.05
        assert p_lower == 1.0

    def test_statistic_increases_with_shift(self):
        rng = np.random.default_rng(7)
        x2 = rng.normal(size=(200, 2))
        e_small = energynd2s(x2 + 0.1, x2 + 0.5, permutations=10, rng=rng)[0]
        e_large = energynd2s(x2 + 0.1, x2 + 2.0, permutations=10, rng=rng)[0]
        assert e_large > e_small

    def test_p_value_resolution(self, energy_samples):
        x1, x2 = energy_samples(shift=5.0, n_x=100, n_y=100)
        _, p_upper, _ = energynd2s(x1, x2, permutations=99, rng=np.random.default_rng(0))
        assert p_upper == pytest.approx(1.0 / 100)

    def test_a_seed_and_a_generator_give_the_same_relabellings(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        assert energynd2s(x1, x2, permutations=100, rng=0) == energynd2s(
            x1, x2, permutations=100, rng=np.random.default_rng(0)
        )

    def test_p_value_is_calibrated_under_the_null(self):
        # exact at every sample size: the rate of the p-values at or below 0.05 is near 0.05
        rng = np.random.default_rng(3)
        p_values = []
        for _ in range(300):
            x1, x2 = rng.normal(size=(50, 2)), rng.normal(size=(60, 2))
            p_values.append(energynd2s(x1, x2, permutations=99, rng=rng)[1])
        rate = np.mean(np.asarray(p_values) <= 0.05)
        assert 0.01 <= rate <= 0.10

    def test_input_validation(self):
        with pytest.raises(ValueError, match="2D"):
            energynd2s(np.zeros(10), np.zeros((10, 2)))
        with pytest.raises(ValueError, match="2D"):
            energynd2s(np.zeros((4, 2, 2)), np.zeros((4, 2, 2)))
        with pytest.raises(ValueError, match="feature shape"):
            energynd2s(np.zeros((10, 2)), np.zeros((10, 3)))
        with pytest.raises(ValueError, match="non-empty"):
            energynd2s(np.zeros((0, 2)), np.zeros((10, 2)), permutations=5)
        with pytest.raises(ValueError, match="NaN or Inf"):
            energynd2s(np.full((10, 2), np.nan), np.zeros((10, 2)))
        for bad in (-1, True, False, 1.5, "10"):
            with pytest.raises(ValueError, match="permutations"):
                energynd2s(np.zeros((10, 2)), np.ones((10, 2)), permutations=bad)

    def test_zero_permutations_returns_statistic_and_unit_p_values(self, energy_samples):
        x1, x2 = energy_samples(n_x=40, n_y=40, shift=0.3)
        stat, p_upper, p_lower = energynd2s(x1, x2, permutations=0, rng=0)
        assert stat == pytest.approx(energy_distance(x1, x2), rel=1e-12)
        assert p_upper == p_lower == 1.0
        _, p_upper, p_lower = energynd2s(x1, x2, permutations=0, rng=0, chunk_size=20, chunk_iter=2)
        assert p_upper == p_lower == 1.0

    def test_masked_stats_match_reindexed_block_sums(self, energy_samples):
        # the mask quadratic form and the block sums of the re-indexed matrix
        # are the same statistic for the same split
        x1, x2 = energy_samples(n_x=37, n_y=53, shift=0.3)
        z = np.concatenate([x1, x2])
        d = cdist(z, z)
        split = np.zeros(len(z))
        split[:37] = 1.0
        masks = np.random.default_rng(1).permuted(np.broadcast_to(split, (20, len(z))), axis=1)
        expected = []
        for mask in masks:
            sel = mask.astype(bool)
            expected.append(
                2 * d[np.ix_(sel, ~sel)].sum() / (37 * 53)
                - d[np.ix_(sel, sel)].sum() / 37**2
                - d[np.ix_(~sel, ~sel)].sum() / 53**2
            )
        np.testing.assert_allclose(
            _masked_energy_stats(d, 37, masks), expected, rtol=1e-12, atol=1e-14
        )

    def test_masked_stat_of_observed_split_is_the_statistic(self, energy_samples):
        x1, x2 = energy_samples(n_x=37, n_y=53, shift=0.3)
        z = np.concatenate([x1, x2])
        d = cdist(z, z)
        m0 = np.zeros((1, len(z)))
        m0[0, :37] = 1.0
        assert _masked_energy_stats(d, 37, m0)[0] == pytest.approx(
            energy_distance(x1, x2), rel=1e-12
        )

    def test_permutation_block_size_does_not_change_the_result(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=400, shift=0.3)
        res_one_block = energynd2s(x1, x2, permutations=500, rng=np.random.default_rng(5))
        res_many_blocks = energynd2s(
            x1, x2, permutations=500, rng=np.random.default_rng(5), block_bytes=2**16
        )
        assert res_many_blocks[0] == pytest.approx(res_one_block[0], rel=1e-12)
        assert res_many_blocks[1] == res_one_block[1]


class TestOneSidedPValues:
    """The two p-values are those of the upper and of the lower tail of the permutation
    null; the two-tailed p-value, `min(1, 2 min(p_upper, p_lower))`, is formed from them."""

    @staticmethod
    def _force_permuted(monkeypatch, permuted) -> None:
        monkeypatch.setattr(
            ndtest.energy,
            "_permuted_energy_stats",
            lambda d, nx, permutations, rng, **_kwargs: np.asarray(permuted, dtype=float),
        )

    @staticmethod
    def _two_tailed(p_upper: float, p_lower: float) -> float:
        return min(1.0, 2.0 * min(p_upper, p_lower))

    def test_counts_to_pvalues(self, monkeypatch, energy_samples):
        x1, x2 = energy_samples(n_x=50, n_y=50)
        P = 99
        kwargs = {"permutations": P, "rng": np.random.default_rng(0)}
        # observed above 79 of 99 permuted statistics: it lies toward the high end
        self._force_permuted(monkeypatch, [-1.0] * 79 + [5.0] * 20)
        stat, p_upper, p_lower = energynd2s(x1, x2, **kwargs)
        assert stat == pytest.approx(energy_distance(x1, x2))
        assert p_upper == pytest.approx((1 + 20) / (1 + P))
        assert p_lower == pytest.approx((1 + 79) / (1 + P))
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 * 21 / (1 + P))
        # 50 permuted statistics above and 49 below: the doubled smaller tail is capped at 1
        self._force_permuted(monkeypatch, [-1.0] * 49 + [5.0] * 50)
        p_upper, p_lower = energynd2s(x1, x2, **kwargs)[1:]
        assert (p_upper, p_lower) == (pytest.approx(51 / 100), pytest.approx(50 / 100))
        assert self._two_tailed(p_upper, p_lower) == 1.0
        # observed at the bottom of the null: the lower side, the two-tailed floor
        self._force_permuted(monkeypatch, [5.0] * P)
        p_upper, p_lower = energynd2s(x1, x2, **kwargs)[1:]
        assert p_upper == 1.0
        assert p_lower == pytest.approx(1 / (1 + P))
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(
            permutation_resolution(permutations=P, two_tailed=True).p_min
        )
        # ties count in both tails: the two sides count the same and the two-tailed p is 1
        self._force_permuted(monkeypatch, [energy_distance(x1, x2)] * P)
        p_upper, p_lower = energynd2s(x1, x2, **kwargs)[1:]
        assert p_upper == p_lower == 1.0

    def test_any_count_is_accepted_without_a_warning(self, monkeypatch, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        self._force_permuted(monkeypatch, [5.0] * 30)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, p_upper, p_lower = energynd2s(x1, x2, permutations=18, rng=np.random.default_rng(0))
            assert p_lower == pytest.approx(1 / 19)
            assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 / 19)
            _, p_upper, p_lower = energynd2s(x1, x2, permutations=1)
            assert self._two_tailed(p_upper, p_lower) == pytest.approx(1.0)

    def test_identical_samples_are_in_the_lower_tail(self, energy_samples):
        x1, _ = energy_samples(n_x=120, n_y=120)
        stat, p_upper, p_lower = energynd2s(x1, x1, permutations=200, rng=np.random.default_rng(0))
        assert stat == pytest.approx(0.0, abs=1e-12)
        assert p_upper == 1.0
        assert p_lower == pytest.approx(1 / 201)
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 / 201)
        # chunked mode compares random sub-samples, so even an identical pair
        # has a non-zero statistic and the side is not fixed: assert the plumbing
        stat, p_upper, p_lower = energynd2s(
            x1, x1, permutations=200, rng=np.random.default_rng(0), chunk_size=50, chunk_iter=5
        )
        assert stat >= 0
        assert 0 < p_upper <= 1
        assert 0 < p_lower <= 1

    def test_shifted_samples_small_p_upper_tail(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_upper, p_lower = energynd2s(x1, x2, permutations=200, rng=np.random.default_rng(0))
        assert p_upper == pytest.approx(1 / 201)
        assert p_lower == 1.0
        assert self._two_tailed(p_upper, p_lower) == pytest.approx(2 / 201)

    def test_size_and_sides_under_the_null(self):
        # under H0 the two-tailed p-value formed from the two rejects at the level 0.05 with
        # the probability 0.04 (4 of the 100 attainable p-values at most 0.05 with 99
        # relabellings); the observed statistic falls on either side of the null about half
        # of the time
        rng = np.random.default_rng(3)
        rejected = 0
        sides = {"lower": 0, "upper": 0}
        for _ in range(200):
            x1 = rng.normal(size=(100, 2))
            x2 = rng.normal(size=(100, 2))
            _, p_upper, p_lower = energynd2s(x1, x2, permutations=99, rng=rng)
            rejected += self._two_tailed(p_upper, p_lower) <= 0.05
            if p_upper != p_lower:
                sides["upper" if p_upper < p_lower else "lower"] += 1
        assert rejected <= 22
        assert 70 <= sides["lower"] <= 130
        assert 70 <= sides["upper"] <= 130


class TestAttainablePValues:
    """The p-values the test returns against the floor and the step that
    `permutation_resolution` states for its number of relabellings."""

    def test_matches_the_attainable_p_values(self, monkeypatch, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        P = 9
        res_one = permutation_resolution(permutations=P)
        res_two = permutation_resolution(permutations=P, two_tailed=True)
        # observed above every permuted statistic: the smallest p-value
        monkeypatch.setattr(
            ndtest.energy, "_permuted_energy_stats", lambda *args, **_kwargs: np.full(P, -1.0)
        )
        _, p_upper, p_lower = energynd2s(x1, x2, permutations=P)
        assert p_upper == pytest.approx(res_one.p_min)
        assert min(2.0 * p_upper, 1.0) == pytest.approx(res_two.p_min)
        assert p_lower == 1.0
        # one permuted statistic at or above the observed: the upper p-value moves by its
        # step, the two-tailed one by twice the count = its step
        monkeypatch.setattr(
            ndtest.energy, "_permuted_energy_stats", lambda *args, **_kwargs: np.r_[-1.0, 5.0]
        )
        assert energynd2s(x1, x2, permutations=2)[1] == pytest.approx(
            permutation_resolution(permutations=2).p_min
            + permutation_resolution(permutations=2).step
        )
        monkeypatch.setattr(
            ndtest.energy,
            "_permuted_energy_stats",
            lambda *args, **_kwargs: np.r_[[-1.0] * 8, 5.0],
        )
        p_upper, p_lower = energynd2s(x1, x2, permutations=P)[1:]
        assert min(2.0 * p_upper, 1.0) == pytest.approx(res_two.p_min + res_two.step)
        assert p_lower == pytest.approx(res_one.p_min + 8 * res_one.step)
        # two relabellings, one on each side: the doubled tail is capped at 1
        monkeypatch.setattr(
            ndtest.energy, "_permuted_energy_stats", lambda *args, **_kwargs: np.r_[-1.0, 5.0]
        )
        p_upper, p_lower = energynd2s(x1, x2, permutations=2)[1:]
        assert min(2.0 * min(p_upper, p_lower), 1.0) == 1.0

    def test_input_validation(self):
        with pytest.raises(ValueError, match="exactly one"):
            permutation_resolution()
        with pytest.raises(ValueError, match="exactly one"):
            permutation_resolution(permutations=10, alpha=0.05)
        with pytest.raises(ValueError, match="alpha"):
            permutation_resolution(alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            permutation_resolution(alpha=0.0)
        with pytest.raises(ValueError, match="non-negative"):
            permutation_resolution(permutations=-1)

    def test_keyword_only(self):
        with pytest.raises(TypeError, match="positional"):
            permutation_resolution(10)


class TestEnergyTestScale:
    """`scale`: per-feature multipliers applied to both samples before the
    distances; only the relative weights matter."""

    def test_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in [
            np.ones(3),
            1.0,
            np.array([1.0, 0.0]),
            np.array([1.0, -1.0]),
            np.array([1.0, np.nan]),
        ]:
            with pytest.raises(ValueError, match="scale"):
                energynd2s(x1, x2, permutations=20, scale=bad)

    def test_unit_scale_is_identity_and_a_uniform_scale_keeps_the_p_value(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=0.3)
        stat, p_upper, p_lower = energynd2s(x1, x2, permutations=200, rng=np.random.default_rng(0))
        stat_unit, p_upper_unit, p_lower_unit = energynd2s(
            x1, x2, permutations=200, rng=np.random.default_rng(0), scale=[1.0, 1.0]
        )
        assert stat_unit == pytest.approx(stat, rel=1e-12)
        assert (p_upper_unit, p_lower_unit) == (p_upper, p_lower)
        # every distance scales by the common factor, so the statistic scales
        # with it and the permuted statistics scale with the observed one
        stat_c, p_upper_c, p_lower_c = energynd2s(
            x1, x2, permutations=200, rng=np.random.default_rng(0), scale=[2.0, 2.0]
        )
        assert stat_c == pytest.approx(2 * stat, rel=1e-12)
        assert (p_upper_c, p_lower_c) == (p_upper, p_lower)

    def test_scale_decides_which_feature_is_tested(self):
        # feature 0 carries 100 units of noise, feature 1 a shift of 0.5:
        # unscaled, the distance is noise on feature 0 and the shift is missed
        # in most draws; weighting feature 1 up against feature 0 (feature 0
        # down to unit noise) makes it visible in every draw
        p_raw, p_scaled = [], []
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            x1 = rng.normal(size=(400, 2)) * [100.0, 1.0]
            x2 = rng.normal(size=(400, 2)) * [100.0, 1.0] + [0.0, 0.5]
            _, p, _ = energynd2s(x1, x2, permutations=200, rng=np.random.default_rng(0))
            p_raw.append(p)
            _, p, _ = energynd2s(
                x1, x2, permutations=200, rng=np.random.default_rng(0), scale=[0.01, 1.0]
            )
            p_scaled.append(p)
        assert np.median(p_raw) > 0.05
        assert p_scaled == pytest.approx([1 / 201] * 3)

    def test_unit_variance_preset_is_the_pooled_std(self, energy_samples):
        # the preset is 1 / std of the pooled sample, computed inside the
        # test in float64: identical to passing that vector
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=0.3)
        pooled_std = np.std(np.concatenate([x1, x2], axis=0), axis=0)
        res = energynd2s(
            x1, x2, permutations=200, rng=np.random.default_rng(0), scale="unit_variance"
        )
        res_e = energynd2s(
            x1, x2, permutations=200, rng=np.random.default_rng(0), scale=1 / pooled_std
        )
        assert res == res_e
        np.testing.assert_allclose((np.concatenate([x1, x2]) / pooled_std).std(axis=0), 1.0)

    def test_preset_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in ("standardize", "unit-variance"):
            with pytest.raises(ValueError, match="unit_variance"):
                energynd2s(x1, x2, permutations=20, scale=bad)
        x1_c, x2_c = x1.copy(), x2.copy()
        x1_c[:, 0] = x2_c[:, 0] = 1.0
        with pytest.raises(ValueError, match="zero variance"):
            energynd2s(x1_c, x2_c, permutations=20, scale="unit_variance")


class TestEnergyNull:
    """The closed-form permutation null: exact first two moments on every
    split, the laws tracking the permutation p-value on a ridge, the spectral
    diagnostics, and the exact quadratic form against its one-term special
    case and Monte Carlo."""

    @staticmethod
    def _ridge(n, b, rng) -> np.ndarray:
        x = rng.uniform(0.1, 10, n)
        y = 10 ** (1.3 * np.log10(x) + b + rng.normal(0, 0.2, n))
        return np.stack([x, y], 1)

    def test_moments_are_exact_over_every_split(self):
        # 8 pooled points, 4 in the first sample: all 70 splits enumerated
        rng = np.random.default_rng(3)
        x1, x2 = rng.normal(size=(4, 2)), rng.normal(size=(4, 2)) + 0.5
        null = energy_null(x1, x2, law="rank_one")
        z = np.concatenate([x1, x2])
        d = cdist(z, z)
        stats = []
        for first in itertools.combinations(range(8), 4):
            a = np.isin(np.arange(8), first)
            s_xx = d[np.ix_(a, a)].sum()
            s_yy = d[np.ix_(~a, ~a)].sum()
            s_xy = d[np.ix_(a, ~a)].sum()
            stats.append(2 * s_xy / 16 - s_xx / 16 - s_yy / 16)
        stats = np.array(stats)
        np.testing.assert_allclose(null.mean, stats.mean(), rtol=1e-12)
        np.testing.assert_allclose(null.sd, stats.std(), rtol=1e-12)
        assert null.z == pytest.approx((null.stat - null.mean) / null.sd)
        assert null.p == null.p_rank_one
        assert null.p == pytest.approx(float(chi2.sf(1 + np.sqrt(2) * null.z, 1)))
        assert null.law == "rank_one"
        assert null.skew is None
        assert null.p_three_moment is None

    def test_moments_match_the_permutation_null_and_the_law_tracks_its_p_value(self):
        # regression plane (a ridge): the closed-form mean and sd of the
        # statistic match 2000 permutations to the Monte Carlo error, and the
        # rank-one law's p-value ranks the grid exactly as the permutation
        # p-value does within the permutation floor while resolving below it
        rng = np.random.default_rng(1)
        data = self._ridge(1000, 0.1, rng)
        rows = []
        for shift in np.concatenate([[0.0, 0.0, 0.0], np.linspace(0.02, 0.2, 12)]):
            gen = self._ridge(1000, 0.1 + shift, rng)
            null = energy_null(data, gen, law="rank_one")
            stat, p_perm, _ = energynd2s(data, gen, permutations=2000, rng=np.random.default_rng(0))
            assert stat == pytest.approx(null.stat, rel=1e-12)
            rows.append((shift, null.mean, null.sd, null.z, null.p, p_perm))
        rows = np.array(rows)
        resolvable = (rows[:, 5] < 0.5) & (rows[:, 5] > 1 / 2001)
        assert resolvable.sum() >= 3
        assert spearmanr(rows[resolvable, 4], rows[resolvable, 5])[0] == pytest.approx(1.0)
        floored = rows[:, 5] <= 1 / 2001
        assert floored.sum() >= 5
        assert np.all(rows[floored, 4] < 1 / 2001)  # the law resolves below the floor
        assert np.all(np.diff(rows[floored, 4][np.argsort(rows[floored, 0])]) < 0)

    def test_moments_match_the_permutation_null(self):
        rng = np.random.default_rng(5)
        data = self._ridge(400, 0.1, rng)
        gen = self._ridge(600, 0.1, rng)
        null = energy_null(data, gen, law="rank_one")
        z = np.concatenate([data, gen])
        d = cdist(z, z)
        n, nx = len(z), len(data)
        masks = np.zeros((20000, n))
        for j in range(len(masks)):
            masks[j, rng.choice(n, nx, replace=False)] = 1.0
        left = masks @ d
        s_xx = (left * masks).sum(axis=1)
        s_xy = (left * (1 - masks)).sum(axis=1)
        s_yy = d.sum() - s_xx - 2 * s_xy
        stats = 2 * s_xy / (nx * (n - nx)) - s_xx / nx**2 - s_yy / (n - nx) ** 2
        np.testing.assert_allclose(
            null.mean, stats.mean(), rtol=3 * stats.std() / stats.mean() / np.sqrt(2 * len(stats))
        )
        np.testing.assert_allclose(null.sd, stats.std(ddof=1), rtol=0.02)

    def test_three_moment_law_is_the_chi2_of_the_null_skewness(self):
        rng = np.random.default_rng(11)
        x1, x2 = rng.normal(size=(200, 2)), rng.normal(size=(200, 2)) + 0.4
        null = energy_null(x1, x2, law="three_moment")
        d_eff = null.d_eff
        assert null.law == "three_moment"
        assert null.d_eff == pytest.approx(8 / null.skew**2, rel=1e-12)
        assert null.p == null.p_three_moment
        assert null.p == pytest.approx(float(chi2.sf(d_eff + np.sqrt(2 * d_eff) * null.z, d_eff)))
        # the spectral moments: S2 is the sum of squared entries of the
        # centered matrix; S3 matches the float64 eigenvalues of it
        d = cdist(np.concatenate([x1, x2]), np.concatenate([x1, x2]))
        row = d.mean(axis=1)
        a = -(d - row[:, None] - row[None, :] + d.mean())
        lam = np.linalg.eigvalsh(a)
        s2, s3 = _spectrum_moments(a)
        np.testing.assert_allclose(s2, np.sum(lam**2), rtol=1e-5)
        np.testing.assert_allclose(s3, np.sum(lam**3), rtol=1e-4)
        # no spectrum yet: the quadratic-form fields stay empty
        assert null.p_quadratic is None
        assert null.quadratic_exact is None
        assert null.top_share is None

    def test_quadratic_form_is_exact_for_one_term_and_tracks_monte_carlo(self, monkeypatch):
        # a form of one or two terms decays slowly, so the inversion integrates millions of
        # periods and takes seconds per call
        # one term: Q = (Z^2 - 1) / sqrt(2) is a shifted, scaled chi2_1
        one = np.array([1 / np.sqrt(2)])
        for z in (-1.0, 0.5, 3.0, 6.0, 9.0):
            expected = float(chi2.sf(1 + np.sqrt(2) * z, 1))
            p, exact = _qf_sf(z, one)
            assert p == pytest.approx(expected, rel=1e-6, abs=1e-12)
            assert exact is True
        # two terms against 4e6 Monte-Carlo draws
        mu = np.array([0.6, 0.1]) / np.sqrt(2 * (0.6**2 + 0.1**2))
        rng = np.random.default_rng(13)
        draws = (rng.standard_normal((4_000_000, 2)) ** 2 - 1) @ mu
        for z in (1.0, 3.0, 4.5):
            mc = (draws > z).mean()
            assert _qf_sf(z, mu)[0] == pytest.approx(mc, rel=4 * 1 / np.sqrt(4e6 * mc))
        # beyond the work budget the three-moment law stands in, and says so
        skew = np.sqrt(8) * np.sum(mu**3) / np.sum(mu**2) ** 1.5
        p, exact = _qf_sf(2.0, mu, work_cap=1)
        assert p == pytest.approx(float(_three_moment_sf(2.0, skew)))
        assert exact is False
        # the stand-in has no mass below its support boundary: it gives no lower tail
        assert _qf_tail_probs(2.0, mu, work_cap=1) == (p, None, False)

    def test_quadratic_lower_tail_matches_the_survival_and_monte_carlo(self):
        # the lower tail of the inversion is 1 - sf and tracks Monte Carlo in the lower tail
        mu = np.array([0.4, 0.3, 0.2, 0.15, 0.1])
        mu = mu / np.sqrt(2.0 * np.sum(mu**2))
        rng = np.random.default_rng(14)
        draws = (rng.standard_normal((500_000, len(mu))) ** 2 - 1) @ mu
        for z in (-1.2, -0.8, 0.0, 1.5):
            p_up, p_lo, exact = _qf_tail_probs(z, mu)
            assert exact is True
            assert p_up + p_lo == pytest.approx(1.0, abs=1e-12)
            mc = (draws <= z).mean()
            assert p_lo == pytest.approx(mc, abs=4 * np.sqrt(mc * (1 - mc) / len(draws)) + 1e-4)

    def test_quadratic_law_reports_the_stand_in(self):
        # within the work cap the quadratic p is the inversion itself: it
        # differs from the three-moment law in the far tail
        rng = np.random.default_rng(17)
        near = energy_null(self._ridge(400, 0.1, rng), self._ridge(400, 0.5, rng), law="quadratic")
        assert near.quadratic_exact is True
        assert near.p == near.p_quadratic
        assert near.p_quadratic != near.p_three_moment

    def test_two_samples_far_apart_beyond_the_work_cap(self):
        # the cap binding: p_quadratic is the three-moment p and the result marks it
        rng = np.random.default_rng(17)
        far = energy_null(
            self._ridge(400, 0.1, rng), self._ridge(400, 0.5, rng), law="quadratic", work_cap=1
        )
        assert far.quadratic_exact is False
        # the stand-in is the three-moment p to the two float32 routes'
        # agreement (the spectrum's skew against the matmul's)
        assert far.p_quadratic == pytest.approx(far.p_three_moment, rel=1e-4)
        assert far.p == far.p_quadratic
        # two samples far apart: a real exceedance, p at the floor of float64
        rng = np.random.default_rng(19)
        huge = energy_null(
            rng.normal(size=(200, 2)), rng.normal(size=(200, 2)) + 50, law="quadratic"
        )
        assert huge.quadratic_exact is False
        assert huge.z > 100

    def test_spectrum_diagnostics(self):
        rng = np.random.default_rng(7)
        ridge = energy_null(
            self._ridge(1000, 0.1, rng), self._ridge(1000, 0.1, rng), law="quadratic"
        )
        # a ridge: one eigenvalue carries the spectrum, the laws' shapes
        # agree with each other in the body of the null
        assert ridge.law == "quadratic"
        assert ridge.top_share > 0.85
        assert 2.3 < ridge.skew <= np.sqrt(8) + 1e-6
        assert ridge.d_eff == pytest.approx(8 / ridge.skew**2, rel=1e-6)
        assert ridge.d_eff < 1.5
        assert ridge.p == ridge.p_quadratic
        assert 0.5 < ridge.p_quadratic / ridge.p_three_moment < 2
        assert 0.5 < ridge.p_quadratic / ridge.p_rank_one < 2
        flat = energy_null(rng.normal(size=(500, 2)), rng.normal(size=(500, 2)), law="quadratic")
        # isotropic in 2D: far from rank one, nearer a scaled chi2_2
        assert flat.top_share < 0.7
        assert 1.6 < flat.skew < 2.0
        assert 2.2 < flat.d_eff < 2.8
        assert 0.5 < flat.p_quadratic / flat.p_three_moment < 2
        # the null is a right-skewed positive variable
        assert flat.sd < flat.mean
        # the rank-one law is conservative on the isotropic sample: a larger
        # p at the same z than the exact quadratic form (the chi2_1 tail is
        # the heaviest member of the family)
        iso = energy_null(
            rng.normal(size=(500, 2)) + 0.3, rng.normal(size=(500, 2)), law="quadratic"
        )
        assert iso.z > 3
        assert iso.p_rank_one > iso.p_quadratic
        assert iso.p_quadratic > 0

    def test_scale_and_validation(self):
        rng = np.random.default_rng(9)
        x1, x2 = rng.normal(size=(60, 2)), rng.normal(size=(60, 2)) + 0.4
        null = energy_null(x1, x2, law="quadratic")
        unit = energy_null(x1, x2, scale=[1.0, 1.0], law="quadratic")
        assert (unit.stat, unit.mean, unit.sd, unit.p) == (null.stat, null.mean, null.sd, null.p)
        scaled = energy_null(x1, x2, scale=[2.0, 2.0], law="quadratic")
        assert scaled.stat == pytest.approx(2 * null.stat)
        assert scaled.mean == pytest.approx(2 * null.mean)
        assert scaled.sd == pytest.approx(2 * null.sd)
        assert scaled.z == pytest.approx(null.z)
        assert scaled.p == pytest.approx(null.p)
        uv = energy_null(x1 * [10.0, 0.1], x2 * [10.0, 0.1], scale="unit_variance")
        assert uv.z != pytest.approx(null.z, rel=1e-3)
        for bad in ("standardize",):
            with pytest.raises(ValueError, match="unit_variance"):
                energy_null(x1, x2, scale=bad)
        with pytest.raises(ValueError, match="law must be one of"):
            energy_null(x1, x2, law="chi2")
        with pytest.raises(ValueError, match="non-empty"):
            energy_null(x1, x2[:0])
        with pytest.raises(ValueError, match="4 pooled"):
            energy_null(x1[:2], x2[:1])
        with pytest.raises(ValueError, match="no spread"):
            energy_null(np.zeros((5, 2)), np.zeros((5, 2)))
        with pytest.raises(ValueError, match="2D"):
            energy_null(x1.ravel(), x2.ravel())
        with pytest.raises(ValueError, match="2D"):
            energy_null(np.zeros((4, 2, 2)), np.zeros((4, 2, 2)))
        with pytest.raises(ValueError, match="same feature shape"):
            energy_null(x1, np.c_[x2, x2[:, 0]])
        x1_nan = x1.copy()
        x1_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energy_null(x1_nan, x2)
        assert ndtest.energy.DEFAULT_NULL_LAW in ndtest.energy.NULL_LAWS


class TestEnergyTestChunked:
    """Chunked estimation mode (chunk_size/chunk_iter)."""

    # Tolerances calibrated above the measured Monte-Carlo noise floor of the
    # chunk estimator (c=100, I=10 on n=200/150: bias ~+0.02, std ~0.016,
    # max observed |chunk - full| = 0.046).
    ABS_CHUNK_VS_FULL = 0.09
    ABS_CHUNK_VS_REFERENCE = 0.1

    def test_chunk_covering_sample_reproduces_full_statistic(self, energy_samples):
        # With chunk_size >= max(N, M) and chunk_iter=1 every draw uses the
        # whole sample, so the estimate is exactly the full-sample statistic.
        x1, x2 = energy_samples(shift=0.3)
        stat_full = energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(3))[0]
        stat_cover = energynd2s(
            x1, x2, permutations=5, rng=np.random.default_rng(3), chunk_size=500, chunk_iter=1
        )[0]
        # not bitwise: the pooled-matrix sum and the per-chunk sums add the
        # same distances in a different order
        assert stat_cover == pytest.approx(stat_full, rel=1e-12)

    def test_chunk_stat_close_to_full_statistic(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        stat_full = energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(3))[0]
        stat_chunk = energynd2s(
            x1, x2, permutations=5, rng=np.random.default_rng(3), chunk_size=100, chunk_iter=10
        )[0]
        assert stat_chunk == pytest.approx(stat_full, abs=self.ABS_CHUNK_VS_FULL)

    def test_chunk_estimate_matches_recorded_reference(self, energy_samples, energy_reference):
        x1, x2 = energy_samples(shift=0.3)
        stat_ours = energynd2s(
            x1, x2, permutations=5, rng=np.random.default_rng(3), chunk_size=100, chunk_iter=10
        )[0]
        # the estimate of this test and the recorded estimate are two
        # Monte-Carlo draws of the same expected chunk statistic (bias
        # included); the tolerance covers the two independent noise
        assert stat_ours == pytest.approx(
            energy_reference["chunk_estimate_shift_0.3"], abs=self.ABS_CHUNK_VS_REFERENCE
        )

    def test_chunk_retains_discriminating_power(self, energy_samples):
        x1_same, x2_same = energy_samples(n_x=300, n_y=300)
        _, p_same, _ = energynd2s(
            x1_same,
            x2_same,
            permutations=100,
            rng=np.random.default_rng(0),
            chunk_size=100,
            chunk_iter=10,
        )
        assert p_same > 0.05
        x1_shift, x2_shift = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_shift, _ = energynd2s(
            x1_shift,
            x2_shift,
            permutations=100,
            rng=np.random.default_rng(0),
            chunk_size=100,
            chunk_iter=10,
        )
        assert p_shift < 0.05

    def test_chunk_estimate_expectation_carries_the_self_pairs(self, energy_samples):
        # A sub-sample of c points counts the zero distance of a point to itself among its
        # c^2 pairs, while the distance between two sub-samples does not: the expectation of
        # an estimate over every pair of sub-samples is the whole-sample energy distance
        # plus a share of the two mean distances within the samples, the bias of the mode
        x1, x2 = energy_samples(n_x=6, n_y=5, shift=0.3)
        c = 3
        d = cdist(np.concatenate([x1, x2]), np.concatenate([x1, x2]))
        e_xx = d[:6, :6].mean()
        e_yy = d[6:, 6:].mean()
        estimates = [
            energy_distance(x1[list(a)], x2[list(b)])
            for a in itertools.combinations(range(6), c)
            for b in itertools.combinations(range(5), c)
        ]
        share_xx = 1 - (c - 1) / c * 6 / (6 - 1)
        share_yy = 1 - (c - 1) / c * 5 / (5 - 1)
        expected = energy_distance(x1, x2) + e_xx * share_xx + e_yy * share_yy
        assert share_xx > 0
        assert share_yy > 0
        assert np.mean(estimates) == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_chunk_deterministic_given_rng(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        res1 = energynd2s(
            x1, x2, permutations=10, rng=np.random.default_rng(11), chunk_size=50, chunk_iter=5
        )
        res2 = energynd2s(
            x1, x2, permutations=10, rng=np.random.default_rng(11), chunk_size=50, chunk_iter=5
        )
        assert res1 == res2

    def test_chunk_args_must_be_given_together(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        with pytest.raises(ValueError, match="together"):
            energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(0), chunk_size=50)
        with pytest.raises(ValueError, match="together"):
            energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(0), chunk_iter=5)

    def test_chunk_options_must_be_positive_ints(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        for size, count in ((0, 2), (20, 0), (-1, 2), (2.5, 2), (20, "3"), (True, 2)):
            with pytest.raises(ValueError, match="positive ints"):
                energynd2s(x1, x2, permutations=5, chunk_size=size, chunk_iter=count)

    @pytest.mark.parametrize(("nx", "ny", "c"), [(6, 5, 3), (4, 6, 5)])
    def test_chunk_unbiased_expectation_equals_whole_sample_v_statistic(
        self, energy_samples, nx, ny, c
    ):
        # Enumerating every without-replacement sub-sample pair confirms exact unbiasedness
        # for the whole-sample V-statistic, including when chunk_size clamps one sample only
        x1, x2 = energy_samples(n_x=nx, n_y=ny, shift=0.3)
        scale_xx, scale_yy = _chunk_within_scales(nx, ny, c, True)
        cx, cy = min(nx, c), min(ny, c)
        estimates = [
            _chunk_energy_distance(x1[list(a)], x2[list(b)], scale_xx, scale_yy)[0]
            for a in itertools.combinations(range(nx), cx)
            for b in itertools.combinations(range(ny), cy)
        ]
        assert np.mean(estimates) == pytest.approx(energy_distance(x1, x2), rel=1e-12, abs=1e-12)

    def test_chunk_unbiased_removes_bias_and_keeps_power(self, energy_samples):
        # Identical samples have whole-sample V-statistic 0: biased chunks stay strictly
        # positive whereas unbiased chunks average around 0
        x1, _ = energy_samples(n_x=60, n_y=60)
        rng_b = np.random.default_rng(12)
        rng_u = np.random.default_rng(12)
        biased = energynd2s(
            x1, x1, permutations=0, rng=rng_b, chunk_size=15, chunk_iter=400, chunk_unbiased=False
        )[0]
        unbiased = energynd2s(
            x1, x1, permutations=0, rng=rng_u, chunk_size=15, chunk_iter=400, chunk_unbiased=True
        )[0]
        assert biased > 0.08
        assert abs(unbiased) < 0.03
        # chunk_size covering both samples reproduces the exact whole-sample V-statistic
        x_a, x_b = energy_samples(shift=0.3)
        stat_cover = energynd2s(
            x_a, x_b, permutations=0, rng=0, chunk_size=500, chunk_iter=1, chunk_unbiased=True
        )[0]
        assert stat_cover == pytest.approx(energy_distance(x_a, x_b), rel=1e-12)
        # retains discriminating power under a shift
        xs1, xs2 = energy_samples(n_x=250, n_y=250, shift=1.0)
        _, p_shift, _ = energynd2s(
            xs1, xs2, permutations=100, rng=0, chunk_size=80, chunk_iter=10, chunk_unbiased=True
        )
        assert p_shift < 0.05

    def test_chunk_unbiased_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="requires chunk_size and chunk_iter"):
            energynd2s(x1, x2, permutations=5, chunk_unbiased=True)
        with pytest.raises(ValueError, match="whole samples"):
            energynd2s(x1, x2, permutations=None, chunk_unbiased=True)
        with pytest.raises(ValueError, match="chunk_size >= 2"):
            energynd2s(x1, x2, permutations=5, chunk_size=1, chunk_iter=2, chunk_unbiased=True)
        with pytest.raises(ValueError, match="at least 2 points"):
            energynd2s(x1[:1], x2, permutations=5, chunk_size=5, chunk_iter=2, chunk_unbiased=True)
        with pytest.raises(ValueError, match="at least 2 points"):
            energynd2s(x1, x2[:1], permutations=5, chunk_size=5, chunk_iter=2, chunk_unbiased=True)
        with pytest.raises(TypeError, match="bool"):
            energynd2s(x1, x2, permutations=5, chunk_size=5, chunk_iter=2, chunk_unbiased=1)

    def test_chunk_n_jobs_does_not_change_the_result(self, energy_samples):
        x1, x2 = energy_samples(n_x=60, n_y=50, shift=0.3)
        options = {"permutations": 40, "chunk_size": 20, "chunk_iter": 3}
        serial = energynd2s(x1, x2, rng=0, **options)
        assert energynd2s(x1, x2, rng=0, chunk_n_jobs=2, **options) == serial
        assert energynd2s(x1, x2, rng=0, chunk_n_jobs=-1, **options) == serial
        # the relabellings draw from generators spawned for them, so the jobs of another
        # backend evaluate the same statistics
        assert energynd2s(x1, x2, rng=0, chunk_n_jobs=2, chunk_backend="loky", **options) == serial
        assert energynd2s(x1, x2, rng=0, chunk_n_jobs=2, chunk_backend=None, **options) == serial
        # a generator and its seed give the same spawned generators
        from_generator = energynd2s(x1, x2, rng=np.random.default_rng(0), chunk_n_jobs=2, **options)
        assert from_generator == serial

    def test_chunk_n_jobs_and_backend_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        chunked = {"permutations": 5, "chunk_size": 10, "chunk_iter": 2}
        for bad in (0, True, 1.5, "2"):
            with pytest.raises(ValueError, match="chunk_n_jobs must be a non-zero int"):
                energynd2s(x1, x2, chunk_n_jobs=bad, **chunked)
        # the defaults pass everywhere; another value needs chunked mode
        energynd2s(x1, x2, permutations=5, chunk_n_jobs=1, chunk_backend="threading")
        with pytest.raises(ValueError, match="apply to chunked mode only"):
            energynd2s(x1, x2, permutations=5, chunk_n_jobs=2)
        with pytest.raises(ValueError, match="apply to chunked mode only"):
            energynd2s(x1, x2, permutations=5, chunk_backend=None)
        with pytest.raises(ValueError, match="apply to chunked mode only"):
            energynd2s(x1, x2, permutations=5, chunk_n_jobs=2, chunk_backend="loky")


class TestEnergyTestClosedForm:
    """`permutations=None`: the p-values of the closed-form null, with no relabelling."""

    @pytest.mark.parametrize("law", ["rank_one", "three_moment", "quadratic"])
    def test_is_the_p_value_of_energy_null(self, energy_samples, law):
        x1, x2 = energy_samples(n_x=200, n_y=150, shift=0.3)
        null = energy_null(x1, x2, law=law)
        stat, p_upper, p_lower = energynd2s(x1, x2, permutations=None, law=law)
        assert stat == null.stat
        assert p_upper == null.p
        assert isinstance(stat, float)
        assert isinstance(p_upper, float)
        if law == "quadratic":
            # the lower tail of the law is the other half of the inversion
            assert p_upper + p_lower == pytest.approx(1.0, abs=1e-12)
        else:
            # rank_one and three_moment have no mass below their lower support boundary
            assert p_lower is None

    def test_the_default_law_is_the_three_moment_law(self, energy_samples):
        x1, x2 = energy_samples(n_x=200, n_y=150, shift=0.3)
        assert energynd2s(x1, x2, permutations=None) == energynd2s(
            x1, x2, permutations=None, law="three_moment"
        )

    def test_the_statistic_is_the_one_of_the_permutation_test(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        full = energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(3))[0]
        assert energynd2s(x1, x2, permutations=None)[0] == pytest.approx(full, rel=1e-12)

    def test_the_laws_give_the_p_values_of_the_shift(self, energy_samples):
        # a shift of 0.3 is visible at the floor of 200 relabellings and the three laws rank
        # it alike; the rank-one law is the conservative one
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=0.3)
        p = {
            law: energynd2s(x1, x2, permutations=None, law=law)[1]
            for law in ("rank_one", "three_moment", "quadratic")
        }
        assert all(value < 0.01 for value in p.values())
        assert p["rank_one"] > p["three_moment"]

    def test_a_far_shift_gives_a_p_below_the_permutation_floor(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_upper, _ = energynd2s(x1, x2, permutations=None)
        assert p_upper < 1e-10

    def test_scale_is_applied(self, energy_samples):
        x1, x2 = energy_samples(n_x=200, n_y=150, shift=0.3)
        unscaled = energynd2s(x1, x2, permutations=None, law="rank_one")
        uniform = energynd2s(x1, x2, permutations=None, law="rank_one", scale=[2.0, 2.0])
        assert uniform[0] == pytest.approx(2 * unscaled[0])
        assert uniform[1] == pytest.approx(unscaled[1])
        weighed = energynd2s(x1, x2, permutations=None, law="rank_one", scale=[0.01, 1.0])
        assert weighed[1] != pytest.approx(unscaled[1])

    def test_draws_no_relabelling(self, energy_samples, monkeypatch):
        x1, x2 = energy_samples(n_x=50, n_y=50)
        monkeypatch.setattr(
            ndtest.energy,
            "_permuted_energy_stats",
            lambda *args, **_kwargs: pytest.fail("the closed-form p-value drew a relabelling"),
        )
        _, p_upper, _ = energynd2s(x1, x2, permutations=None)
        assert 0 <= p_upper <= 1

    def test_the_options_name_no_test(self, energy_samples):
        x1, x2 = energy_samples(n_x=50, n_y=50)
        with pytest.raises(ValueError, match="whole samples"):
            energynd2s(x1, x2, permutations=None, chunk_size=20, chunk_iter=2)
        with pytest.raises(ValueError, match="needs permutations=None"):
            energynd2s(x1, x2, permutations=20, law="rank_one")
        with pytest.raises(ValueError, match="law must be one of"):
            energynd2s(x1, x2, permutations=None, law="chi2")

    def test_the_lower_tail_of_the_quadratic_law(self, energy_samples):
        x1, x2 = energy_samples(n_x=120, n_y=120)
        # identical samples: the observed statistic is 0, in the deep lower tail
        stat, p_upper, p_lower = energynd2s(x1, x1, permutations=None, law="quadratic")
        assert stat == pytest.approx(0.0, abs=1e-12)
        assert p_lower < 1e-4
        assert min(2.0 * min(p_upper, p_lower), 1.0) == pytest.approx(2 * p_lower)
        # shifted samples: the upper tail dominates
        x1_s, x2_s = energy_samples(n_x=150, n_y=150, shift=1.0)
        _, p_upper_s, p_lower_s = energynd2s(x1_s, x2_s, permutations=None, law="quadratic")
        assert p_upper_s < 1e-6
        assert p_lower_s == pytest.approx(1.0)
        assert min(2.0 * min(p_upper_s, p_lower_s), 1.0) == pytest.approx(2 * p_upper_s)
        # null samples: the two p-values are the two tails of the law and sum to 1
        null = energy_null(x1, x2, law="quadratic")
        stat_n, p_upper_n, p_lower_n = energynd2s(x1, x2, permutations=None, law="quadratic")
        assert stat_n == null.stat
        assert p_upper_n == null.p
        assert p_upper_n + p_lower_n == pytest.approx(1.0, abs=1e-12)

    def test_the_lower_tail_is_none_where_the_inversion_fell_back(self, energy_samples):
        # past the work cap the three-moment law stands in for the upper tail; it has no
        # mass below its boundary, so it gives no lower tail
        x1, x2 = energy_samples(n_x=100, n_y=100, shift=5.0)
        stat, p_upper, p_lower = energynd2s(x1, x2, permutations=None, law="quadratic", work_cap=1)
        null = energy_null(x1, x2, law="quadratic", work_cap=1)
        assert null.quadratic_exact is False
        assert stat == null.stat
        assert p_upper == null.p
        assert p_lower is None

    def test_identical_samples_give_the_statistic_zero_and_a_large_p(self, energy_samples):
        # the statistic 0 is the smallest value that a split of the pooled sample gives
        x1, _ = energy_samples(n_x=60, n_y=60)
        stat, p_upper, _ = energynd2s(x1, x1, permutations=None)
        assert stat == pytest.approx(0.0, abs=1e-12)
        assert p_upper > 0.99

    def test_a_pooled_sample_without_spread_is_refused(self):
        # every split of such a sample gives the same statistic: the null is a single point
        with pytest.raises(ValueError, match="no spread"):
            energynd2s(np.zeros((5, 2)), np.zeros((5, 2)), permutations=None)

    def test_needs_four_pooled_points(self, energy_samples):
        x1, x2 = energy_samples(n_x=2, n_y=1)
        with pytest.raises(ValueError, match="4 pooled"):
            energynd2s(x1, x2, permutations=None)


class TestBudgets:
    """Budget options (`block_bytes`, `work_cap`, `inversion_bytes`, `batch_size`) of the
    CPU energy API."""

    def test_defaults_are_declared_in_signatures(self):
        null_params = inspect.signature(energy_null).parameters
        assert null_params["work_cap"].default == _QF_WORK == 20_000_000
        assert null_params["inversion_bytes"].default == _INVERSION_BYTES == 2**24
        assert null_params["batch_size"].default is None
        test_params = inspect.signature(energynd2s).parameters
        assert test_params["block_bytes"].default == _PERM_BLOCK_BYTES == 2**28
        assert test_params["work_cap"].default == _QF_WORK == 20_000_000
        assert test_params["inversion_bytes"].default == _INVERSION_BYTES == 2**24
        assert test_params["batch_size"].default is None

    def test_batch_size_agrees_with_the_whole_matrix(self, energy_samples):
        x1, x2 = energy_samples(n_x=150, n_y=230, shift=0.3)
        whole = energynd2s(x1, x2, permutations=100, rng=0)
        for batch_size in (1, 37, 128, 5000):
            blocked = energynd2s(x1, x2, permutations=100, rng=0, batch_size=batch_size)
            assert blocked[0] == pytest.approx(whole[0], rel=1e-12)
            assert blocked[1:] == whole[1:]
        stat0, p_upper0, p_lower0 = energynd2s(x1, x2, permutations=0, rng=0, batch_size=17)
        assert stat0 == pytest.approx(whole[0], rel=1e-12)
        assert p_upper0 == p_lower0 == 1.0

    def test_batch_size_agrees_with_the_whole_matrix_in_the_closed_form(self, energy_samples):
        # the power sums of the three-moment law come from float32 products on both paths,
        # at their own rounding, so the p-values agree to about 3e-8 relative on Linux and
        # 2.3e-7 on Windows (the tail of the law amplifies the last bits of the sums): held
        # to 1e-6
        x1, x2 = energy_samples(n_x=150, n_y=230, shift=0.3)
        for law in ("rank_one", "three_moment"):
            whole = energynd2s(x1, x2, permutations=None, law=law)
            null_whole = energy_null(x1, x2, law=law)
            for batch_size in (1, 37, 128, 5000):
                blocked = energynd2s(x1, x2, permutations=None, law=law, batch_size=batch_size)
                assert blocked[0] == pytest.approx(whole[0], rel=1e-12)
                assert blocked[1] == pytest.approx(whole[1], rel=1e-6)
                null_blocked = energy_null(x1, x2, law=law, batch_size=batch_size)
                assert null_blocked.stat == pytest.approx(null_whole.stat, rel=1e-12)
                assert null_blocked.mean == pytest.approx(null_whole.mean, rel=1e-12)
                assert null_blocked.sd == pytest.approx(null_whole.sd, rel=1e-7)
                assert null_blocked.p == pytest.approx(null_whole.p, rel=1e-6)

    def test_batch_size_refusals(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (0, -4, True, False, 1.5, "64"):
            with pytest.raises(ValueError, match="batch_size"):
                energynd2s(x1, x2, permutations=5, rng=0, batch_size=bad)
            with pytest.raises(ValueError, match="batch_size"):
                energy_null(x1, x2, batch_size=bad)
        with pytest.raises(ValueError, match="leave it None with the chunk options"):
            energynd2s(x1, x2, permutations=5, rng=0, chunk_size=10, chunk_iter=2, batch_size=16)
        with pytest.raises(ValueError, match="whole centered distance matrix"):
            energynd2s(x1, x2, permutations=None, law="quadratic", batch_size=16)
        with pytest.raises(ValueError, match="whole centered distance matrix"):
            energy_null(x1, x2, law="quadratic", batch_size=16)

    def test_block_sizing_helpers(self):
        assert _perm_block_size(1000) == _PERM_BLOCK_BYTES // (3 * 8 * 1000)
        assert _perm_block_size(1000, block_bytes=1) == 1
        assert _inversion_chunk_panels(500) == _INVERSION_BYTES // (8 * 16 * 500)
        assert _inversion_chunk_panels(500, inversion_bytes=1) == 1

    def test_block_bytes_changes_relabelling_blocks_without_changing_results(
        self, monkeypatch, energy_samples
    ):
        block_sizes = []
        orig = ndtest.energy._masked_energy_stats

        def spy(d, nx, masks):
            block_sizes.append(masks.shape[0])
            return orig(d, nx, masks)

        monkeypatch.setattr(ndtest.energy, "_masked_energy_stats", spy)
        x1, x2 = energy_samples(n_x=100, n_y=100, shift=0.3)
        expected = energynd2s(x1, x2, permutations=50, rng=7)
        # 3 * 8 * 200 = 4800 bytes per relabelling -> 24_000 bytes gives blocks of 5
        got = energynd2s(x1, x2, permutations=50, rng=7, block_bytes=24_000)
        assert got[0] == pytest.approx(expected[0], rel=1e-12)
        assert got[1] == expected[1]
        assert block_sizes[0] == 50
        assert block_sizes[1:] == [5] * 10

    def test_inversion_bytes_and_work_cap_control_quadratic_inversion(
        self, monkeypatch, energy_samples
    ):
        seen_chunks = []
        orig = ndtest.energy._inversion_chunk_panels

        def spy(n_terms, inversion_bytes=_INVERSION_BYTES):
            panels = orig(n_terms, inversion_bytes)
            seen_chunks.append(panels)
            return panels

        monkeypatch.setattr(ndtest.energy, "_inversion_chunk_panels", spy)
        x1, x2 = energy_samples(n_x=80, n_y=80, shift=0.3)
        default_null = energy_null(x1, x2, law="quadratic")
        small_chunk_null = energy_null(x1, x2, law="quadratic", inversion_bytes=4096)
        assert default_null.quadratic_exact is True
        assert small_chunk_null.quadratic_exact is True
        assert small_chunk_null.p == pytest.approx(default_null.p, rel=1e-12)
        assert seen_chunks[0] > seen_chunks[1] == 1

        # energynd2s passes both budgets through in the closed-form quadratic mode
        default = energynd2s(x1, x2, permutations=None, law="quadratic")
        small = energynd2s(x1, x2, permutations=None, law="quadratic", inversion_bytes=4096)
        assert small == pytest.approx(default)
        fallback = energynd2s(x1, x2, permutations=None, law="quadratic", work_cap=1)
        three_moment = energynd2s(x1, x2, permutations=None, law="three_moment")
        assert fallback[1] == pytest.approx(three_moment[1], rel=1e-4)
        assert fallback[2] is None
        assert three_moment[2] is None
        # work_cap=None removes the cap even when a finite cap would have fallen back
        uncapped = energy_null(x1, x2, law="quadratic", work_cap=None)
        assert uncapped.quadratic_exact is True
        assert uncapped.p == pytest.approx(default_null.p, rel=1e-12)
        uncapped = energynd2s(x1, x2, permutations=None, law="quadratic", work_cap=None)
        assert uncapped == pytest.approx(default)

    def test_validation_and_mode_refusals(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (None, 0, -4, True, False, 1.5, "64"):
            with pytest.raises(ValueError, match="block_bytes"):
                energynd2s(x1, x2, permutations=5, rng=0, block_bytes=bad)
            with pytest.raises(ValueError, match="inversion_bytes"):
                energy_null(x1, x2, law="quadratic", inversion_bytes=bad)
            with pytest.raises(ValueError, match="inversion_bytes"):
                energynd2s(x1, x2, permutations=None, law="quadratic", inversion_bytes=bad)
        for bad in (0, -4, True, False, 1.5, "64"):
            with pytest.raises(ValueError, match="work_cap"):
                energy_null(x1, x2, law="quadratic", work_cap=bad)
            with pytest.raises(ValueError, match="work_cap"):
                energynd2s(x1, x2, permutations=None, law="quadratic", work_cap=bad)
        # block_bytes refused outside whole-sample permutation mode
        with pytest.raises(ValueError, match="whole-sample permutation test only"):
            energynd2s(x1, x2, permutations=5, rng=0, chunk_size=10, chunk_iter=2, block_bytes=4096)
        for law in ("rank_one", "three_moment", "quadratic"):
            with pytest.raises(ValueError, match="whole-sample permutation test only"):
                energynd2s(x1, x2, permutations=None, law=law, block_bytes=4096)
        # work_cap (including None) and inversion_bytes refused outside law='quadratic'
        for bad_cap in (100, None):
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energynd2s(x1, x2, permutations=5, rng=0, work_cap=bad_cap)
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energynd2s(
                    x1, x2, permutations=5, rng=0, chunk_size=10, chunk_iter=2, work_cap=bad_cap
                )
            for law in ("rank_one", "three_moment"):
                with pytest.raises(ValueError, match="law='quadratic' only"):
                    energy_null(x1, x2, law=law, work_cap=bad_cap)
                with pytest.raises(ValueError, match="law='quadratic' only"):
                    energynd2s(x1, x2, permutations=None, law=law, work_cap=bad_cap)
        with pytest.raises(ValueError, match="law='quadratic' only"):
            energynd2s(x1, x2, permutations=5, rng=0, inversion_bytes=4096)
        for law in ("rank_one", "three_moment"):
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energy_null(x1, x2, law=law, inversion_bytes=4096)
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energynd2s(x1, x2, permutations=None, law=law, inversion_bytes=4096)


class TestTieTolerance:
    """`r_tol`, the ties of the permutation comparison of `energynd2s`."""

    @staticmethod
    def _binary(n: int, p0: float, delta: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Two samples of one binary feature: ``delta`` with probability ``p0``, else 0."""
        rng = np.random.default_rng(seed)
        return (
            np.where(rng.random((n, 1)) < p0, delta, 0.0),
            np.where(rng.random((n, 1)) < p0, delta, 0.0),
        )

    @staticmethod
    def _exact_pvalues(
        x1: np.ndarray, x2: np.ndarray, permutations: int, seed: int
    ) -> tuple[float, float]:
        """The p-values of exact arithmetic: the statistic of a binary feature is
        ``2 delta (k1 - k2)^2 / n^2``, so every relabelling that the entry point draws from
        `seed` compares on its count of nonzero values in the first sample alone."""
        pooled = np.concatenate((x1[:, 0] != 0, x2[:, 0] != 0)).astype(float)
        n1 = len(x1)
        k_obs, k_total = pooled[:n1].sum(), pooled.sum()
        relabellings = _relabellings(len(pooled), permutations, np.random.default_rng(seed))
        k1 = pooled[relabellings[:, :n1]].sum(axis=1)
        level = (2 * k1 - k_total) ** 2
        observed = (2 * k_obs - k_total) ** 2
        return (
            (1 + np.sum(level >= observed)) / (1 + permutations),
            (1 + np.sum(level <= observed)) / (1 + permutations),
        )

    def test_default_is_declared_in_the_signature(self):
        assert inspect.signature(energynd2s).parameters["r_tol"].default == _R_TOL == 1e-8

    def test_ties_of_a_discrete_sample_count_in_both_tails(self):
        # The statistic of a binary feature is 2 delta (k1 - k2)^2 / n^2, so every relabelling
        # with the observed |k1 - k2| is a tie. At delta = 0.1 the sums of the relabelled
        # statistics round differently from the three slices of the observed one, so the
        # default gives the p-values of exact arithmetic on both routes, where r_tol=0 leaves
        # the ties to one side (seed 7: all below, p_upper too small). The sample at delta = 1
        # sums exactly and needs no tolerance: at r_tol=0 it counts the ties on both routes
        x1, x2 = self._binary(1000, 0.05, 0.1, 7)
        exact = self._exact_pvalues(x1, x2, 200, 11)
        assert energynd2s(x1, x2, permutations=200, rng=11)[1:] == exact
        assert energynd2s(x1, x2, permutations=200, rng=11, batch_size=333)[1:] == exact
        strict = energynd2s(x1, x2, permutations=200, rng=11, r_tol=0)[1:]
        assert strict[0] < exact[0]
        assert strict[1] == exact[1]
        y1, y2 = self._binary(1000, 0.05, 1.0, 7)
        for kw in ({}, {"batch_size": 333}):
            assert energynd2s(y1, y2, permutations=200, rng=11, r_tol=0, **kw)[1:] == exact

    def test_continuous_samples_are_unchanged(self, energy_samples):
        # the nearest relabelled statistic of continuous samples lies far above 1e-8 times
        # the mean of the distance matrix, on both routes
        x1, x2 = energy_samples(n_x=300, n_y=300)
        whole = energynd2s(x1, x2, permutations=500, rng=3)
        for batch_size in (None, 97):
            kw = {} if batch_size is None else {"batch_size": batch_size}
            default = energynd2s(x1, x2, permutations=500, rng=3, **kw)
            assert default == energynd2s(x1, x2, permutations=500, rng=3, r_tol=0, **kw)
        # a tolerance wide enough to reach statistics that are not ties counts them in both
        # tails of a null sample: each p-value only grows
        wide = energynd2s(x1, x2, permutations=500, rng=3, r_tol=1e-4)
        assert wide[0] == whole[0]
        assert 0 < whole[1] < 1
        assert 0 < whole[2] < 1
        assert wide[1] > whole[1]
        assert wide[2] > whole[2]

    def test_identical_samples_keep_the_unit_upper_p(self, energy_samples):
        x1, _ = energy_samples(n_x=60, n_y=60)
        for seed in range(10):
            stat, p_upper, p_lower = energynd2s(x1, x1, permutations=100, rng=seed)
            assert stat == 0.0
            assert p_upper == 1.0
            assert p_lower == pytest.approx(1 / 101)

    def test_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (-1, -1e-12, True, "1e-8", None, np.nan, np.inf):
            with pytest.raises(ValueError, match="r_tol"):
                energynd2s(x1, x2, permutations=5, rng=0, r_tol=bad)
        for good in (0, 1e-8, 1, np.float32(1e-6), np.float64(0.5)):
            energynd2s(x1, x2, permutations=5, rng=0, r_tol=good)

    def test_refused_with_the_closed_form_law(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for law in ("rank_one", "three_moment", "quadratic"):
            with pytest.raises(ValueError, match="permutation test only"):
                energynd2s(x1, x2, permutations=None, law=law, r_tol=1e-6)
        # the default and other values pass in chunked mode
        energynd2s(x1, x2, permutations=5, rng=0, chunk_size=10, chunk_iter=2)
        energynd2s(x1, x2, permutations=5, rng=0, chunk_size=10, chunk_iter=2, r_tol=1e-4)

    def test_chunked_mode_counts_the_ties_at_the_default(self):
        # With chunk_size covering the whole sample a chunked estimate is the energy
        # distance of the whole split, so every relabelling with the observed |k1 - k2| is
        # a tie and the exact p-values follow from the counts of nonzero values alone, as
        # the relabellings do from the generators that rng spawns: the ties of the chunked
        # estimates differ from the observed one by at most 4e-16 of the mean sub-sample
        # distance, so the default takes them all in and the exact comparison leaves them
        # to one side
        x1, x2 = self._binary(100, 0.05, 0.1, 7)
        pooled = np.concatenate((x1[:, 0] != 0, x2[:, 0] != 0))
        k_obs, k_total = pooled[:100].sum(), pooled.sum()
        for permutations, seed in ((100, 0), (200, 11)):
            children = np.random.default_rng(seed).spawn(permutations + 1)
            k1 = np.array([pooled[c.permutation(200)[:100]].sum() for c in children[1:]])
            level = (2 * k1 - k_total) ** 2
            observed = (2 * k_obs - k_total) ** 2
            exact = (
                (1 + np.sum(level >= observed)) / (1 + permutations),
                (1 + np.sum(level <= observed)) / (1 + permutations),
            )
            options = {
                "permutations": permutations,
                "rng": seed,
                "chunk_size": 100,
                "chunk_iter": 2,
            }
            assert energynd2s(x1, x2, **options)[1:] == exact
            _, p_upper, p_lower = energynd2s(x1, x2, r_tol=0, **options)
            assert p_upper <= exact[0]
            assert p_lower <= exact[1]
            assert p_upper + p_lower < sum(exact)

    def test_chunked_mode_leaves_continuous_samples_unchanged(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        options = {"permutations": 200, "rng": 3, "chunk_size": 100, "chunk_iter": 5}
        whole = energynd2s(x1, x2, **options)
        assert whole == energynd2s(x1, x2, r_tol=0, **options)
        # a tolerance that reaches estimates which are not ties counts them in both tails
        wide = energynd2s(x1, x2, r_tol=1e-3, **options)
        assert wide[0] == whole[0]
        assert 0 < whole[1] < 1
        assert 0 < whole[2] < 1
        assert wide[1] > whole[1]
        assert wide[2] > whole[2]
