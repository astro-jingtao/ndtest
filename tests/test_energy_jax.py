"""Tests of the energy test on a jax device."""

import os
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import cdist

jax = pytest.importorskip("jax")

import jax.numpy as jnp

from ndtest.energy import _masked_energy_stats, energy_distance, energynd2s
import ndtest.energy_jax
from ndtest.energy_jax import _as_jax_float, _jax_cdist_sq, energy_distance_jax, energynd2s_jax

# float32 roundoff of the device: the energy distance is a small difference of large sums
RTOL_JAX = 1e-3


class TestDocumentedUsage:
    def test_readme_example(self, energy_samples):
        x1, x2 = energy_samples(n_x=1000, n_y=800, shift=0.1)
        statistic, p = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert statistic > 0
        assert 1 / 201 <= p <= 1


class TestEnergyDistance:
    def test_matches_numpy(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        e_jax = float(
            energy_distance_jax(
                jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
            )
        )
        assert e_jax == pytest.approx(energy_distance(x1, x2), rel=RTOL_JAX, abs=1e-4)

    def test_matches_the_recorded_value(self, energy_samples, energy_reference):
        x1, x2 = energy_samples()
        e_jax = float(
            energy_distance_jax(
                jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
            )
        )
        assert e_jax == pytest.approx(
            energy_reference["statistic_shift_0.0"], rel=RTOL_JAX, abs=1e-4
        )

    def test_zero_for_identical_samples(self, energy_samples):
        x1, _ = energy_samples(n_x=50, n_y=50)
        e = float(
            energy_distance_jax(
                jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x1, dtype=jnp.float32)
            )
        )
        assert e == pytest.approx(0.0, abs=1e-4)

    def test_feature_shape_mismatch(self):
        with pytest.raises(ValueError, match="feature shape"):
            energy_distance_jax(jnp.zeros((10, 2)), jnp.zeros((10, 3)))


class TestFloat64Route:
    """The device computes in float32 by default and follows the inputs' dtype under
    jax's 64-bit mode."""

    def test_float32_by_default(self):
        # the suite runs with jax's 64-bit mode off: float64 input is computed in float32,
        # which is right for the near-coincident pair (30, 30) / (30.01, 30.01) only because
        # the squared distance takes the coordinate differences directly
        assert not jax.config.jax_enable_x64
        assert _as_jax_float(np.zeros(3)).dtype == jnp.float32
        assert _as_jax_float(np.zeros(3, dtype=np.int64)).dtype == jnp.float32
        sq = _jax_cdist_sq(jnp.asarray([[30.0, 30.0]]), jnp.asarray([[30.01, 30.01]]))
        assert sq.dtype == jnp.float32
        assert float(sq[0, 0]) == pytest.approx(2e-4, rel=1e-3)

    def test_x64_mode_computes_in_float64(self, energy_samples):
        # jax's 64-bit mode must be on before jax is imported, so the check runs in a
        # fresh interpreter
        script = textwrap.dedent(
            """
            import numpy as np
            from scipy.spatial.distance import cdist
            from ndtest.energy_jax import _jax_cdist_sq, energynd2s_jax
            import jax.numpy as jnp
            sq = _jax_cdist_sq(jnp.asarray([[30.0, 30.0]]), jnp.asarray([[30.01, 30.01]]))
            assert sq.dtype == np.float64 and abs(float(sq[0, 0]) / 2e-4 - 1) < 1e-9
            rng = np.random.default_rng(0)
            x1, x2 = rng.normal(size=(50, 2)), rng.normal(size=(60, 2)) + 0.5
            stat, p = energynd2s_jax(x1, x2, permutations=50, seed=0)
            z = np.concatenate([x1, x2]); d = cdist(z, z); nx = 50
            ref = 2 * d[:nx, nx:].mean() - d[:nx, :nx].mean() - d[nx:, nx:].mean()
            assert abs(stat / ref - 1) < 1e-10
            print("ok")
            """
        )
        env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
        run = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        assert "ok" in run.stdout


class TestEnergyTestJax:
    def test_statistic_matches_numpy(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        stat_np, _ = energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(0))
        stat_jax, _ = energynd2s_jax(x1, x2, permutations=5, seed=0)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)
        assert stat_jax == pytest.approx(energy_distance(x1, x2), rel=RTOL_JAX, abs=1e-4)

    def test_the_relabellings_are_those_of_jax_random(self, energy_samples):
        # the relabellings of the test are the `jax.random` permutations of the pooled sample
        # under the seed: the count is the same when those relabellings are evaluated with
        # numpy. The samples come from one distribution, so about half of the relabellings
        # reach the observed statistic and other relabellings would change the count
        x1, x2 = energy_samples(n_x=300, n_y=300)
        nx = 300
        _, p_jax = energynd2s_jax(x1, x2, permutations=200, seed=3)
        assert 1 / 201 < p_jax < 1
        keys = jax.random.split(jax.random.PRNGKey(3), 200)
        relabellings = np.asarray(
            jax.vmap(lambda key: jax.random.permutation(key, nx + len(x2)))(keys)
        )
        d = cdist(np.concatenate([x1, x2]), np.concatenate([x1, x2]))
        stats = _masked_energy_stats(d, nx, (relabellings < nx).astype(float))
        assert p_jax == pytest.approx((1 + np.sum(stats >= energy_distance(x1, x2))) / 201)

    def test_same_distribution_gives_large_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p > 0.05

    def test_shifted_distribution_gives_smallest_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p == pytest.approx(1.0 / 201)

    def test_seed_is_reproducible_and_the_statistic_does_not_depend_on_it(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        res_0 = energynd2s_jax(x1, x2, permutations=50, seed=0)
        res_0_again = energynd2s_jax(x1, x2, permutations=50, seed=0)
        res_1 = energynd2s_jax(x1, x2, permutations=50, seed=1)
        assert res_0 == res_0_again
        assert res_0[0] == pytest.approx(res_1[0], rel=RTOL_JAX, abs=1e-4)

    def test_an_unseeded_call_draws_fresh_relabellings(self, energy_samples, monkeypatch):
        # with 50 permutations the p-value takes 51 values and two independent draws can
        # collide on one of them, so freshness is checked through the seeds that None
        # resolves to, one per call
        x1, x2 = energy_samples(n_x=60, n_y=60)
        seeds = iter([11, 12])
        monkeypatch.setattr(ndtest.energy_jax, "_fresh_seed", lambda: next(seeds))
        unseeded = [energynd2s_jax(x1, x2, permutations=50) for _ in range(2)]
        seeded = [energynd2s_jax(x1, x2, permutations=50, seed=s) for s in (11, 12)]
        assert unseeded == seeded

    def test_batch_size_leaves_the_result_unchanged(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=700, shift=0.2)
        whole = energynd2s_jax(x1, x2, permutations=100, seed=0)
        blocked = energynd2s_jax(x1, x2, permutations=100, seed=0, batch_size=300)
        assert blocked[0] == pytest.approx(whole[0], rel=1e-4)
        assert blocked[1] == whole[1]
        larger = energynd2s_jax(x1, x2, permutations=100, seed=0, batch_size=5000)
        assert larger[0] == pytest.approx(whole[0], rel=1e-4)
        assert larger[1] == whole[1]

    def test_two_tailed_identical_samples_flag_overfit(self, energy_samples):
        x1, _ = energy_samples(n_x=120, n_y=120)
        stat, p, overfit = energynd2s_jax(x1, x1, permutations=200, two_tailed=True, seed=0)
        assert stat == pytest.approx(0.0, abs=1e-4)
        assert p == pytest.approx(1 / 201)
        assert overfit is True

    def test_two_tailed_shifted_and_null(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p, overfit = energynd2s_jax(x1, x2, permutations=200, two_tailed=True, seed=0)
        assert p == pytest.approx(1 / 201)
        assert overfit is False
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p_np, overfit_np = energynd2s(
            x1, x2, permutations=200, rng=np.random.default_rng(0), two_tailed=True
        )
        _, p_jax, overfit_jax = energynd2s_jax(x1, x2, permutations=200, seed=1, two_tailed=True)
        # two draws of 200 relabellings of the same null: the two p-values differ by
        # their Monte-Carlo error only
        assert abs(p_np - p_jax) < 0.25
        assert overfit_np is overfit_jax is False

    def test_two_tailed_alpha_validated(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="alpha"):
            energynd2s_jax(x1, x2, two_tailed=True, alpha=0.0, seed=0)

    def test_two_tailed_too_few_permutations_warns(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with pytest.warns(UserWarning, match="permutations=18"):
            energynd2s_jax(x1, x2, permutations=18, two_tailed=True, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            energynd2s_jax(x1, x2, permutations=19, two_tailed=True, seed=0)

    def test_input_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="at least 2D"):
            energynd2s_jax(np.zeros(10), np.zeros((10, 2)), seed=0)
        with pytest.raises(ValueError, match="feature shape"):
            energynd2s_jax(np.zeros((10, 2)), np.zeros((10, 3)), seed=0)
        x1_nan = x1.copy()
        x1_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energynd2s_jax(x1_nan, x2, seed=0)

    def test_batch_size_must_be_a_positive_int(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (0, -5, 2.5, "300"):
            with pytest.raises(ValueError, match="batch_size"):
                energynd2s_jax(x1, x2, seed=0, batch_size=bad)


class TestNumpyBackendAgreement:
    """The same data through the numpy and the jax test: the observed statistic is
    deterministic and matches to float32 accuracy, and the extremes of the p-value are the
    same, the relabellings of the two backends being different draws."""

    def test_identical_samples_zero_statistic_and_unit_p(self, energy_samples):
        x1, _ = energy_samples(n_x=120, n_y=120)
        stat_np, p_np = energynd2s(x1, x1, permutations=50, rng=0)
        stat_jax, p_jax = energynd2s_jax(x1, x1, permutations=50, seed=0)
        assert stat_np == pytest.approx(0.0, abs=1e-12)
        assert stat_jax == pytest.approx(0.0, abs=1e-4)
        assert p_np == pytest.approx(1.0)
        assert p_jax == pytest.approx(1.0)

    def test_shifted_samples_minimal_p_on_both(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        stat_np, p_np = energynd2s(x1, x2, permutations=200, rng=0)
        stat_jax, p_jax = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p_np == pytest.approx(1.0 / 201)
        assert p_jax == pytest.approx(1.0 / 201)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)

    def test_same_distribution_gives_a_p_value_in_the_body_of_the_null(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p_np = energynd2s(x1, x2, permutations=200, rng=7)
        _, p_jax = energynd2s_jax(x1, x2, permutations=200, seed=7)
        assert 0.05 < p_np < 0.95
        assert 0.05 < p_jax < 0.95

    @pytest.mark.parametrize(("n_x", "n_y"), [(37, 53), (53, 37)])
    def test_statistic_matches_numpy_unequal_sizes(self, energy_samples, n_x, n_y):
        # asymmetric splits exercise the mask quadratic form at nx != n / 2
        x1, x2 = energy_samples(n_x=n_x, n_y=n_y, shift=0.3)
        stat_np, _ = energynd2s(x1, x2, permutations=20, rng=0)
        stat_jax, _ = energynd2s_jax(x1, x2, permutations=20, seed=0)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)


class TestEnergyTestScale:
    """`scale` of the device test: the same multipliers as in the numpy test."""

    def test_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in [np.ones(3), 1.0, np.array([1.0, 0.0]), np.array([1.0, -1.0])]:
            with pytest.raises(ValueError, match="scale"):
                energynd2s_jax(x1, x2, permutations=20, scale=bad, seed=0)

    def test_unit_scale_is_identity_and_a_uniform_scale_keeps_the_p_value(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=0.3)
        stat_j, p_j = energynd2s_jax(x1, x2, permutations=200, seed=3)
        stat_ju, p_ju = energynd2s_jax(x1, x2, permutations=200, seed=3, scale=[1.0, 1.0])
        assert stat_ju == pytest.approx(stat_j, rel=RTOL_JAX, abs=2e-4)
        assert p_ju == p_j
        stat_jc, p_jc = energynd2s_jax(x1, x2, permutations=200, seed=3, scale=[2.0, 2.0])
        assert stat_jc == pytest.approx(2 * stat_j, rel=RTOL_JAX, abs=2e-4)
        assert p_jc == p_j

    def test_unit_variance_preset_is_the_pooled_std(self, energy_samples):
        # the preset is 1 / std of the pooled sample, computed on the host in float64:
        # identical to passing that vector
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=0.3)
        pooled_std = np.std(np.concatenate([x1, x2], axis=0), axis=0)
        stat_j, p_j = energynd2s_jax(x1, x2, permutations=200, seed=3, scale="unit_variance")
        stat_je, p_je = energynd2s_jax(x1, x2, permutations=200, seed=3, scale=1 / pooled_std)
        # float32 rounding of the statistic: the energy distance is a small difference
        # of means of O(1) distances, which amplifies the rounding of the two scale
        # vectors
        assert stat_j == pytest.approx(stat_je, rel=5e-5)
        assert p_j == p_je

    def test_preset_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in ("standardize", "unit-variance"):
            with pytest.raises(ValueError, match="unit_variance"):
                energynd2s_jax(x1, x2, permutations=20, scale=bad, seed=0)
        x1_c, x2_c = x1.copy(), x2.copy()
        x1_c[:, 0] = x2_c[:, 0] = 1.0
        with pytest.raises(ValueError, match="zero variance"):
            energynd2s_jax(x1_c, x2_c, permutations=20, scale="unit_variance", seed=0)
