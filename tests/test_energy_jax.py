"""Tests of the energy test on a jax device."""

import inspect
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import cdist

jax = pytest.importorskip("jax")

import jax.numpy as jnp

import ndtest.energy
from ndtest.energy import (
    _INVERSION_BYTES,
    _QF_WORK,
    EnergyNull,
    _masked_energy_stats,
    energy_distance,
    energy_null,
    energynd2s,
)
import ndtest.energy_jax
from ndtest.energy_jax import (
    _CHUNK_BLOCK_BYTES,
    _as_jax_float,
    _chunk_block_size,
    _energy_test_chunked_jax_kernel_drawn,
    _energy_test_jax_kernel,
    _energy_test_jax_kernel_drawn,
    _jax_cdist_sq,
    _relabelling_masks,
    energy_distance_jax,
    energy_null_jax,
    energynd2s_jax,
    normalize,
)
from ndtest.permutation_jax import _key_argument, _permutation_rows

# float32 roundoff of the device: the energy distance is a small difference of large sums
RTOL_JAX = 1e-3


class TestDocumentedUsage:
    def test_readme_example(self, energy_samples):
        x1, x2 = energy_samples(n_x=1000, n_y=800, shift=0.1)
        statistic, p, _ = energynd2s_jax(x1, x2, permutations=200, seed=0)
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

    def test_lists_are_accepted(self):
        dist = float(energy_distance_jax([[0.0, 0.0], [1.0, 1.0]], [[0.5, 0.5], [2.0, 2.0]]))
        assert dist == pytest.approx(
            energy_distance([[0.0, 0.0], [1.0, 1.0]], [[0.5, 0.5], [2.0, 2.0]]), rel=RTOL_JAX
        )

    def test_nan_and_inf_are_refused(self):
        for bad in (np.nan, np.inf, -np.inf):
            x1 = np.ones((10, 2))
            x1[3, 1] = bad
            with pytest.raises(ValueError, match="NaN or Inf"):
                energy_distance_jax(jnp.asarray(x1), jnp.zeros((10, 2)))
            with pytest.raises(ValueError, match="NaN or Inf"):
                energy_distance_jax(np.zeros((10, 2)), x1)

    def test_feature_shape_mismatch(self):
        with pytest.raises(ValueError, match="feature shape"):
            energy_distance_jax(jnp.zeros((10, 2)), jnp.zeros((10, 3)))
        with pytest.raises(ValueError, match="2D"):
            energy_distance_jax(jnp.zeros(10), jnp.zeros(10))
        with pytest.raises(ValueError, match="2D"):
            energy_distance_jax(jnp.zeros((4, 2, 2)), jnp.zeros((4, 2, 2)))
        with pytest.raises(ValueError, match="non-empty"):
            energy_distance_jax(jnp.zeros((0, 2)), jnp.zeros((4, 2)))

    def test_the_statistic_is_computed_in_one_jitted_call(self, energy_samples, monkeypatch):
        # the host check runs first, then the jitted kernel receives the samples once
        x1, x2 = energy_samples(shift=0.3)
        calls = []
        kernel = ndtest.energy_jax._energy_distance_kernel

        def spy(a, b):
            calls.append((a.shape, b.shape))
            return kernel(a, b)

        monkeypatch.setattr(ndtest.energy_jax, "_energy_distance_kernel", spy)
        assert energy_distance_jax(x1, x2) == pytest.approx(energy_distance(x1, x2), rel=RTOL_JAX)
        assert calls == [(x1.shape, x2.shape)]
        assert hasattr(kernel, "lower")

    def test_skip_check_skips_the_validator_and_gives_the_same_statistic(
        self, energy_samples, monkeypatch
    ):
        x1, x2 = energy_samples(shift=0.3)
        expected = energy_distance_jax(x1, x2)
        calls = []
        monkeypatch.setattr(
            ndtest.energy_jax,
            "_as_jax_energy_samples",
            lambda *args, **kwargs: calls.append(kwargs) or (_as_jax_float(x1), _as_jax_float(x2)),
        )
        j1, j2 = jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
        got = energy_distance_jax(j1, j2, skip_check=True)
        assert float(got) == pytest.approx(float(expected), rel=1e-6)
        assert calls == [{"skip_check": True}]
        assert energy_distance_jax(j1, j2) is not None
        assert calls == [{"skip_check": True}, {"skip_check": False}]

    def test_skip_check_leaves_the_checks_to_the_caller(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        clean = float(energy_distance_jax(x1, x2, skip_check=True))
        bad = x1.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energy_distance_jax(bad, x2)
        # unchecked, the NaNs reach the kernel: whether the statistic comes out NaN or as a
        # wrong number is XLA's (a fused maximum(NaN, 0) gives 0 on jax 0.10.2), never the
        # clean value; a wrong shape fails inside jax
        bad[:, 0] = np.nan
        got = energy_distance_jax(bad, x2, skip_check=True)
        assert got.dtype == jnp.float32
        assert np.isnan(float(got)) or not np.isclose(float(got), clean, rtol=1e-3)
        with pytest.raises(IndexError):
            energy_distance_jax(jnp.zeros(10), jnp.zeros(10), skip_check=True)

    def test_skip_check_must_be_a_bool(self, energy_samples):
        x1, x2 = energy_samples()
        for bad in (1, 0, None, "yes"):
            with pytest.raises(TypeError, match="skip_check"):
                energy_distance_jax(x1, x2, skip_check=bad)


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
            from ndtest.energy import energynd2s
            from ndtest.energy_jax import _jax_cdist_sq, energynd2s_jax
            import jax.numpy as jnp
            sq = _jax_cdist_sq(jnp.asarray([[30.0, 30.0]]), jnp.asarray([[30.01, 30.01]]))
            assert sq.dtype == np.float64 and abs(float(sq[0, 0]) / 2e-4 - 1) < 1e-9
            rng = np.random.default_rng(0)
            x1, x2 = rng.normal(size=(50, 2)), rng.normal(size=(60, 2)) + 0.5
            stat, p, _ = energynd2s_jax(x1, x2, permutations=50, seed=0)
            z = np.concatenate([x1, x2]); d = cdist(z, z); nx = 50
            ref = 2 * d[:nx, nx:].mean() - d[:nx, :nx].mean() - d[nx:, nx:].mean()
            assert abs(stat / ref - 1) < 1e-10
            # the closed-form null on the device in float64 agrees with the numpy one; numpy
            # takes the power sums of the centered matrix and its eigenvalues from float32
            # products, so it is the less precise of the two in the last two laws
            for law, tol in (("rank_one", 1e-10), ("three_moment", 1e-6), ("quadratic", 1e-6)):
                got = energynd2s_jax(x1, x2, permutations=None, law=law)
                expected = energynd2s(x1, x2, permutations=None, law=law)
                assert all(abs(g / e - 1) < tol for g, e in zip(got[:2], expected[:2])), law
                assert got[2] is None if law != "quadratic" else abs(got[2] - expected[2]) < 1e-6
            print("ok")
            """
        )
        env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
        # the interpreter starts in an empty directory: from the checkout it would import
        # the source tree first, where the package has no compiled extension
        with tempfile.TemporaryDirectory() as empty:
            run = subprocess.run(
                [sys.executable, "-c", script],
                cwd=empty,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        assert run.returncode == 0, run.stderr
        assert "ok" in run.stdout


class TestNormalize:
    """`normalize`: two samples centred and scaled into float32 for the device, and the scale
    that undoes it."""

    def test_centres_and_scales_by_a_power_of_two(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        a, b, scale = normalize(x1, x2)
        assert a.dtype == b.dtype == np.float32
        assert a.shape == x1.shape
        assert b.shape == x2.shape
        assert scale > 0
        assert scale == 2.0 ** round(math.log2(scale))
        pooled = np.concatenate([a, b]).astype(np.float64)
        assert np.abs(pooled.mean(axis=0)).max() < 1e-6
        assert 0.5 < np.abs(pooled).max() <= 1

    def test_the_statistic_of_the_device_times_the_scale_is_the_statistic(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        a, b, scale = normalize(x1, x2)
        assert float(energy_distance_jax(a, b)) * scale == pytest.approx(
            energy_distance(x1, x2), rel=RTOL_JAX
        )
        # the samples of float32 that normalize returns reach the kernels unchanged
        assert energynd2s_jax(a, b, permutations=0, skip_check=True)[0] * scale == pytest.approx(
            energy_distance(x1, x2), rel=RTOL_JAX
        )

    def test_brings_samples_float32_cannot_hold_into_its_range(self):
        # 3.1e21 cm in one coordinate overflow the squared distances of float32, a spread of
        # 40 minutes at a Julian day of 2.46 million lies below the float32 spacing of the
        # offset, and int64 milliseconds wrap in the int32 of the cast: the device gives NaN
        # and 0 for the first two as they are, and the statistic of the normalized samples
        # times the scale is the numpy one
        rng = np.random.default_rng(0)
        centimetres = (rng.normal(size=(200, 3)), rng.normal(size=(200, 3)) * 3.086e21)
        days = (
            2.46e6 + rng.normal(0, 40 / 1440, size=(30, 1)),
            2.46e6 + 30 / 1440 + rng.normal(0, 40 / 1440, size=(30, 1)),
        )
        milliseconds = (
            (1.7e12 + rng.normal(0, 1e5, size=(200, 1))).astype(np.int64),
            (1.7e12 + 5e4 + rng.normal(0, 1e5, size=(200, 1))).astype(np.int64),
        )
        assert not np.isfinite(float(energy_distance_jax(*centimetres)))
        assert float(energy_distance_jax(*days)) == 0.0
        for x1, x2 in (centimetres, days, milliseconds):
            a, b, scale = normalize(x1, x2)
            assert float(energy_distance_jax(a, b)) * scale == pytest.approx(
                energy_distance(x1, x2), rel=1e-5
            )

    def test_validation(self):
        for bad in (
            (np.zeros(3), np.zeros((3, 2))),
            (np.zeros((3, 2)), np.zeros((3, 3))),
            (np.zeros((0, 2)), np.zeros((3, 2))),
            (np.array([[np.nan, 0.0]]), np.zeros((3, 2))),
        ):
            with pytest.raises(ValueError, match=r"2D|feature shape|non-empty|NaN|no spread"):
                normalize(*bad)
        assert normalize(np.zeros((3, 2)), np.ones((3, 2)) * 2.0)[2] == 1.0


class TestEnergyTestJax:
    def test_statistic_matches_numpy(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        stat_np = energynd2s(x1, x2, permutations=5, rng=np.random.default_rng(0))[0]
        stat_jax = energynd2s_jax(x1, x2, permutations=5, seed=0)[0]
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)
        assert stat_jax == pytest.approx(energy_distance(x1, x2), rel=RTOL_JAX, abs=1e-4)

    def test_the_relabellings_are_those_of_jax_random(self, energy_samples):
        # the relabellings of the test are those of `jax.random` under the seed: the count is
        # the same when those relabellings are evaluated with numpy. The device compares its
        # statistics in float32, so a relabelling within the roundoff of the observed one can
        # fall on either side; the other relabellings decide the count. The samples come from
        # one distribution, so about half of the relabellings reach the observed statistic
        x1, x2 = energy_samples(n_x=300, n_y=300)
        nx = 300
        _, p_jax, _ = energynd2s_jax(x1, x2, permutations=200, seed=3)
        assert 1 / 201 < p_jax < 1
        relabellings = np.asarray(_permutation_rows(jax.random.PRNGKey(3), 200, nx + len(x2)))
        d = cdist(np.concatenate([x1, x2]), np.concatenate([x1, x2]))
        stats = _masked_energy_stats(d, nx, (relabellings < nx).astype(float))
        observed = energy_distance(x1, x2)
        count = np.sum(stats >= observed)
        undecided = np.sum(np.abs(stats - observed) <= RTOL_JAX * observed)
        assert count <= round(p_jax * 201) - 1 <= count + undecided

    def test_same_distribution_gives_large_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p, _ = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p > 0.05

    def test_the_fused_kernel_gives_the_counts_of_the_host_drawn_masks(self, energy_samples):
        # the CPU device draws the masks eagerly and hands them to the kernel; the kernel of
        # the other devices draws them inside itself from the same key: the same three numbers
        x1, x2 = energy_samples(n_x=40, n_y=50, shift=0.3)
        a, b = jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
        key = jax.random.PRNGKey(7)
        masks = _relabelling_masks(90, 40, 25, key)
        host = np.asarray(_energy_test_jax_kernel(a, b, masks, None, 0.0))
        fused = np.asarray(_energy_test_jax_kernel_drawn(a, b, 7, 25, None, r_tol=0.0))
        assert np.array_equal(fused, host)

    def test_the_drawn_kernels_take_a_seed_from_2_31_on(self, energy_samples, monkeypatch):
        # the kernels that draw inside their jitted call build the key there, where a Python
        # int is traced as int32 and overflows from 2^31 on, below the `2^32 - 1` the tests
        # accept: the entry points hand the seed over as a uint32 array or an eager key
        x1, x2 = energy_samples(n_x=40, n_y=50, shift=0.3)
        a, b = jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
        monkeypatch.setattr(ndtest.energy_jax, "_is_cpu", lambda array: False)
        for seed in (2**31, 2**32 - 2):
            masks = _relabelling_masks(90, 40, 25, jax.random.PRNGKey(seed))
            host = np.asarray(_energy_test_jax_kernel(a, b, masks, None, 0.0))
            fused = np.asarray(
                _energy_test_jax_kernel_drawn(a, b, _key_argument(seed), 25, None, r_tol=0.0)
            )
            assert np.array_equal(fused, host)
            expected = (float(host[0]), (1 + host[1]) / 26, (1 + host[2]) / 26)
            assert energynd2s_jax(x1, x2, permutations=25, seed=seed) == expected
            # the chunked mode builds its keys eagerly from the seed, block by block
            first = energynd2s_jax(x1, x2, permutations=6, seed=seed, chunk_size=20, chunk_iter=2)
            again = energynd2s_jax(x1, x2, permutations=6, seed=seed, chunk_size=20, chunk_iter=2)
            other = energynd2s_jax(
                x1, x2, permutations=6, seed=seed ^ 1, chunk_size=20, chunk_iter=2
            )
            assert first == again
            assert first[0] != other[0]

    def test_the_device_decides_where_the_relabelings_are_drawn(self, energy_samples, monkeypatch):
        x1, x2 = energy_samples(n_x=40, n_y=50, shift=0.3)
        expected = energynd2s_jax(x1, x2, permutations=20, seed=0)
        blocked_expected = energynd2s_jax(x1, x2, permutations=20, seed=0, batch_size=33)
        calls = []
        kernel = ndtest.energy_jax._energy_test_jax_kernel_drawn

        def spy(a, b, seed, permutations, batch_size, *, r_tol):
            calls.append((permutations, batch_size))
            return kernel(a, b, seed, permutations, batch_size, r_tol=r_tol)

        monkeypatch.setattr(ndtest.energy_jax, "_energy_test_jax_kernel_drawn", spy)
        monkeypatch.setattr(ndtest.energy_jax, "_is_cpu", lambda array: False)
        assert energynd2s_jax(x1, x2, permutations=20, seed=0) == expected
        assert calls == [(20, None)]
        # the blocked walk draws inside the kernel too
        calls.clear()
        assert energynd2s_jax(x1, x2, permutations=20, seed=0, batch_size=33) == blocked_expected
        assert calls == [(20, 33)]
        # without relabellings, and in the closed-form mode, nothing is drawn
        calls.clear()
        assert energynd2s_jax(x1, x2, permutations=0, seed=0)[1:] == (1.0, 1.0)
        assert energynd2s_jax(x1, x2, permutations=None)[1] < 1.0
        assert calls == []

    def test_shifted_distribution_gives_smallest_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_upper, p_lower = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p_upper == pytest.approx(1.0 / 201)
        assert p_lower == 1.0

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
        assert blocked[1:] == whole[1:]
        larger = energynd2s_jax(x1, x2, permutations=100, seed=0, batch_size=5000)
        assert larger[0] == pytest.approx(whole[0], rel=1e-4)
        assert larger[1:] == whole[1:]

    def test_identical_samples_are_in_the_lower_tail(self, energy_samples):
        x1, _ = energy_samples(n_x=120, n_y=120)
        stat, p_upper, p_lower = energynd2s_jax(x1, x1, permutations=200, seed=0)
        assert stat == pytest.approx(0.0, abs=1e-4)
        assert p_upper == 1.0
        assert p_lower == pytest.approx(1 / 201)
        assert min(2.0 * min(p_upper, p_lower), 1.0) == pytest.approx(2 / 201)

    def test_shifted_and_null_against_numpy(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_upper, p_lower = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p_upper == pytest.approx(1 / 201)
        assert p_lower == 1.0
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p_np, _ = energynd2s(x1, x2, permutations=200, rng=np.random.default_rng(0))
        _, p_jax, _ = energynd2s_jax(x1, x2, permutations=200, seed=1)
        # two draws of 200 relabellings of the same null: the two p-values differ by
        # their Monte-Carlo error only
        assert abs(p_np - p_jax) < 0.25

    def test_any_count_is_accepted_without_a_warning(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, p_upper, p_lower = energynd2s_jax(x1, x2, permutations=18, seed=0)
        assert 1 / 19 <= p_upper <= 1
        assert 1 / 19 <= p_lower <= 1

    def test_input_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="2D"):
            energynd2s_jax(np.zeros(10), np.zeros((10, 2)), seed=0)
        with pytest.raises(ValueError, match="2D"):
            energynd2s_jax(np.zeros((4, 2, 2)), np.zeros((4, 2, 2)), seed=0)
        with pytest.raises(ValueError, match="feature shape"):
            energynd2s_jax(np.zeros((10, 2)), np.zeros((10, 3)), seed=0)
        with pytest.raises(ValueError, match="non-empty"):
            energynd2s_jax(np.zeros((0, 2)), x2, permutations=5, seed=0)
        x1_nan = x1.copy()
        x1_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energynd2s_jax(x1_nan, x2, seed=0)
        for bad in (-1, True, False, 1.5, "10"):
            with pytest.raises(ValueError, match="permutations"):
                energynd2s_jax(x1, x2, permutations=bad, seed=0)

    def test_zero_permutations_returns_statistic_and_unit_p(self, energy_samples):
        x1, x2 = energy_samples(n_x=40, n_y=40, shift=0.3)
        stat, p, _ = energynd2s_jax(x1, x2, permutations=0, seed=0)
        assert stat == pytest.approx(energy_distance(x1, x2), rel=RTOL_JAX, abs=1e-4)
        assert p == 1.0
        _, p_batch, _ = energynd2s_jax(x1, x2, permutations=0, seed=0, batch_size=15)
        assert p_batch == 1.0
        _, p_chunk, _ = energynd2s_jax(x1, x2, permutations=0, seed=0, chunk_size=20, chunk_iter=2)
        assert p_chunk == 1.0

    def test_batch_size_must_be_a_positive_int(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (0, -5, True, False, 2.5, "300"):
            with pytest.raises(ValueError, match="batch_size"):
                energynd2s_jax(x1, x2, seed=0, batch_size=bad)


class TestNumpyBackendAgreement:
    """The same data through the numpy and the jax test: the observed statistic is
    deterministic and matches to float32 accuracy, and the extremes of the p-value are the
    same, the relabellings of the two backends being different draws."""

    def test_identical_samples_zero_statistic_and_unit_p(self, energy_samples):
        x1, _ = energy_samples(n_x=120, n_y=120)
        stat_np, p_np, _ = energynd2s(x1, x1, permutations=50, rng=0)
        stat_jax, p_jax, _ = energynd2s_jax(x1, x1, permutations=50, seed=0)
        assert stat_np == pytest.approx(0.0, abs=1e-12)
        assert stat_jax == pytest.approx(0.0, abs=1e-4)
        assert p_np == pytest.approx(1.0)
        assert p_jax == pytest.approx(1.0)

    def test_shifted_samples_minimal_p_on_both(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        stat_np, p_np, _ = energynd2s(x1, x2, permutations=200, rng=0)
        stat_jax, p_jax, _ = energynd2s_jax(x1, x2, permutations=200, seed=0)
        assert p_np == pytest.approx(1.0 / 201)
        assert p_jax == pytest.approx(1.0 / 201)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)

    def test_same_distribution_gives_a_p_value_in_the_body_of_the_null(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p_np, _ = energynd2s(x1, x2, permutations=200, rng=7)
        _, p_jax, _ = energynd2s_jax(x1, x2, permutations=200, seed=7)
        assert 0.05 < p_np < 0.95
        assert 0.05 < p_jax < 0.95

    @pytest.mark.parametrize(("n_x", "n_y"), [(37, 53), (53, 37)])
    def test_statistic_matches_numpy_unequal_sizes(self, energy_samples, n_x, n_y):
        # asymmetric splits exercise the mask quadratic form at nx != n / 2
        x1, x2 = energy_samples(n_x=n_x, n_y=n_y, shift=0.3)
        stat_np = energynd2s(x1, x2, permutations=20, rng=0)[0]
        stat_jax = energynd2s_jax(x1, x2, permutations=20, seed=0)[0]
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
        stat_j, p_j, _ = energynd2s_jax(x1, x2, permutations=200, seed=3)
        stat_ju, p_ju, _ = energynd2s_jax(x1, x2, permutations=200, seed=3, scale=[1.0, 1.0])
        assert stat_ju == pytest.approx(stat_j, rel=RTOL_JAX, abs=2e-4)
        assert p_ju == p_j
        stat_jc, p_jc, _ = energynd2s_jax(x1, x2, permutations=200, seed=3, scale=[2.0, 2.0])
        assert stat_jc == pytest.approx(2 * stat_j, rel=RTOL_JAX, abs=2e-4)
        assert p_jc == p_j

    def test_unit_variance_preset_is_the_pooled_std(self, energy_samples):
        # the preset is 1 / std of the pooled sample, computed on the host in float64:
        # identical to passing that vector
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=0.3)
        pooled_std = np.std(np.concatenate([x1, x2], axis=0), axis=0)
        stat_j, p_j, _ = energynd2s_jax(x1, x2, permutations=200, seed=3, scale="unit_variance")
        stat_je, p_je, _ = energynd2s_jax(x1, x2, permutations=200, seed=3, scale=1 / pooled_std)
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


class TestClosedFormPValue:
    """`permutations=None`: the closed-form p-value on the device, in float32."""

    @pytest.mark.parametrize("law", ["rank_one", "three_moment", "quadratic"])
    def test_agrees_with_numpy(self, energy_samples, law):
        x1, x2 = energy_samples(n_x=300, n_y=200, shift=0.3)
        stat, p, p_lower = energynd2s_jax(x1, x2, permutations=None, law=law)
        stat_np, p_np, p_lower_np = energynd2s(x1, x2, permutations=None, law=law)
        assert stat == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)
        assert p == pytest.approx(p_np, rel=1e-3, abs=1e-4)
        # the lower tail exists under the quadratic law only
        assert (p_lower is None) == (p_lower_np is None)
        if p_lower is not None:
            assert p_lower == pytest.approx(p_lower_np, rel=1e-3, abs=1e-4)

    @pytest.mark.parametrize("law", ["rank_one", "three_moment"])
    def test_batch_size_agrees_with_the_whole_matrix(self, energy_samples, law):
        x1, x2 = energy_samples(n_x=300, n_y=200, shift=0.3)
        whole = energynd2s_jax(x1, x2, permutations=None, law=law)
        stat_np, p_np, _ = energynd2s(x1, x2, permutations=None, law=law)
        for batch_size in (64, 333, 5000):
            blocked = energynd2s_jax(x1, x2, permutations=None, law=law, batch_size=batch_size)
            assert blocked[0] == pytest.approx(whole[0], rel=1e-4)
            assert blocked[1] == pytest.approx(whole[1], rel=1e-3, abs=1e-4)
            assert blocked[0] == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)
            assert blocked[1] == pytest.approx(p_np, rel=1e-3, abs=1e-4)

    def test_the_statistic_is_the_one_of_the_permutation_test(self, energy_samples):
        # the two modes take the statistic from kernels of different shapes, and a version
        # of XLA may sum them in another order: the float32 roundoff differs, at 1e-5
        x1, x2 = energy_samples(shift=0.3)
        closed_form = energynd2s_jax(x1, x2, permutations=None)
        permutation = energynd2s_jax(x1, x2, permutations=5, seed=0)
        assert closed_form[0] == pytest.approx(permutation[0], rel=1e-4)

    def test_a_far_shift_gives_a_p_below_the_permutation_floor(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p, _ = energynd2s_jax(x1, x2, permutations=None)
        assert p < 1e-10

    def test_scale_is_applied(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=200, shift=0.3)
        unscaled = energynd2s_jax(x1, x2, permutations=None, law="rank_one")
        uniform = energynd2s_jax(x1, x2, permutations=None, law="rank_one", scale=[2.0, 2.0])
        assert uniform[0] == pytest.approx(2 * unscaled[0], rel=RTOL_JAX)
        assert uniform[1] == pytest.approx(unscaled[1], rel=1e-3, abs=1e-4)

    def test_identical_samples_give_the_statistic_zero_and_a_large_p(self, energy_samples):
        x1, _ = energy_samples(n_x=60, n_y=60)
        stat, p, _ = energynd2s_jax(x1, x1, permutations=None)
        assert stat == pytest.approx(0.0, abs=1e-4)
        assert p > 0.99

    def test_a_pooled_sample_without_spread_is_refused(self):
        with pytest.raises(ValueError, match="no spread"):
            energynd2s_jax(np.zeros((5, 2)), np.zeros((5, 2)), permutations=None)

    def test_fewer_than_four_pooled_points_are_refused(self, energy_samples):
        x1, x2 = energy_samples(n_x=2, n_y=1)
        with pytest.raises(ValueError, match="4 pooled"):
            energynd2s_jax(x1, x2, permutations=None)


class TestEnergyNullJax:
    """`energy_null_jax` is `energy_null` on the device: the same `EnergyNull` fields."""

    @pytest.mark.parametrize("law", ["rank_one", "three_moment", "quadratic"])
    def test_agrees_with_numpy(self, energy_samples, law):
        x1, x2 = energy_samples(n_x=300, n_y=200, shift=0.3)
        got, expected = energy_null_jax(x1, x2, law=law), energy_null(x1, x2, law=law)
        assert isinstance(got, EnergyNull)
        assert got.law == expected.law == law
        assert got.stat == pytest.approx(expected.stat, rel=RTOL_JAX, abs=1e-4)
        assert got.mean == pytest.approx(expected.mean, rel=1e-3, abs=1e-6)
        assert got.sd == pytest.approx(expected.sd, rel=1e-3, abs=1e-6)
        assert got.z == pytest.approx(expected.z, rel=1e-2, abs=1e-3)
        assert got.p == pytest.approx(expected.p, rel=1e-3, abs=1e-4)
        assert got.p_rank_one == pytest.approx(expected.p_rank_one, rel=1e-3, abs=1e-4)
        # the fields of the other laws are filled as the law needs them, on both backends
        assert (got.p_three_moment is None) == (expected.p_three_moment is None)
        assert (got.skew is None) == (expected.skew is None)
        if law == "rank_one":
            assert got.p_three_moment is expected.p_three_moment is None
            return
        assert got.p_three_moment == pytest.approx(expected.p_three_moment, rel=1e-3, abs=1e-4)
        assert got.skew == pytest.approx(expected.skew, rel=1e-2)
        if law == "quadratic":
            assert got.p_quadratic == pytest.approx(expected.p_quadratic, rel=1e-3, abs=1e-4)
            assert got.quadratic_exact is expected.quadratic_exact is True
            assert got.top_share == pytest.approx(expected.top_share, rel=1e-3)

    @pytest.mark.parametrize("law", ["rank_one", "three_moment"])
    def test_batch_size_agrees_with_the_whole_matrix(self, energy_samples, law):
        x1, x2 = energy_samples(n_x=300, n_y=200, shift=0.3)
        whole = energy_null_jax(x1, x2, law=law)
        for batch_size in (1, 64, 333, 5000):
            blocked = energy_null_jax(x1, x2, law=law, batch_size=batch_size)
            assert blocked.stat == pytest.approx(whole.stat, rel=1e-4)
            assert blocked.mean == pytest.approx(whole.mean, rel=1e-4)
            assert blocked.sd == pytest.approx(whole.sd, rel=1e-4)
            assert blocked.p == pytest.approx(whole.p, rel=1e-3, abs=1e-4)

    def test_scale_is_applied(self, energy_samples):
        x1, x2 = energy_samples(n_x=200, n_y=150, shift=0.3)
        unscaled = energy_null_jax(x1, x2, law="rank_one")
        uniform = energy_null_jax(x1, x2, law="rank_one", scale=[2.0, 2.0])
        assert uniform.stat == pytest.approx(2 * unscaled.stat, rel=RTOL_JAX)
        assert uniform.z == pytest.approx(unscaled.z, rel=1e-3)
        assert uniform.p == pytest.approx(unscaled.p, rel=1e-3, abs=1e-4)

    @pytest.mark.parametrize("law", ["rank_one", "three_moment"])
    def test_skip_check_skips_the_validator_and_gives_the_same_null(
        self, energy_samples, monkeypatch, law
    ):
        x1, x2 = energy_samples(n_x=60, n_y=50, shift=0.3)
        expected = energy_null_jax(x1, x2, law=law)
        calls = []
        monkeypatch.setattr(
            ndtest.energy_jax,
            "_as_jax_energy_samples",
            lambda *args, **kwargs: calls.append(kwargs) or (_as_jax_float(x1), _as_jax_float(x2)),
        )
        j1, j2 = jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
        assert energy_null_jax(j1, j2, law=law, skip_check=True) == expected
        assert calls == [{"skip_check": True}]

    def test_skip_check_leaves_the_sample_checks_to_the_caller(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        bad = x1.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energy_null_jax(bad, x2)
        got = energy_null_jax(bad, x2, skip_check=True)
        assert np.isnan(got.stat)
        # the check of the pooled size stays
        with pytest.raises(ValueError, match="4 pooled"):
            energy_null_jax(x1[:2], x2[:1], skip_check=True)

    def test_skip_check_must_be_a_bool(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (1, 0, None, "yes"):
            with pytest.raises(TypeError, match="skip_check"):
                energy_null_jax(x1, x2, skip_check=bad)

    def test_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="law must be one of"):
            energy_null_jax(x1, x2, law="chi2")
        with pytest.raises(ValueError, match="whole centered distance matrix"):
            energy_null_jax(x1, x2, law="quadratic", batch_size=64)
        with pytest.raises(ValueError, match="4 pooled"):
            energy_null_jax(x1[:2], x2[:1])
        with pytest.raises(ValueError, match="no spread"):
            energy_null_jax(np.zeros((5, 2)), np.zeros((5, 2)))
        for bad in (0, -4, True, 1.5, "64"):
            with pytest.raises(ValueError, match="batch_size"):
                energy_null_jax(x1, x2, batch_size=bad)

    def test_the_options_name_no_test(self, energy_samples):
        x1, x2 = energy_samples(n_x=50, n_y=50)
        with pytest.raises(ValueError, match="whole samples"):
            energynd2s_jax(x1, x2, permutations=None, chunk_size=20, chunk_iter=2, seed=0)
        with pytest.raises(ValueError, match="needs permutations=None"):
            energynd2s_jax(x1, x2, permutations=20, law="rank_one", seed=0)
        with pytest.raises(ValueError, match="law must be one of"):
            energynd2s_jax(x1, x2, permutations=None, law="chi2")
        with pytest.raises(ValueError, match="whole centered distance matrix"):
            energynd2s_jax(x1, x2, permutations=None, law="quadratic", batch_size=64)

    def test_the_lower_tail_of_the_quadratic_law(self, energy_samples):
        x1, x2 = energy_samples(n_x=120, n_y=120, shift=0.3)
        got = energynd2s_jax(x1, x2, permutations=None, law="quadratic")
        expected = energynd2s(x1, x2, permutations=None, law="quadratic")
        assert got[0] == pytest.approx(expected[0], rel=RTOL_JAX, abs=1e-4)
        assert got[1] == pytest.approx(expected[1], rel=1e-3, abs=1e-4)
        assert got[2] == pytest.approx(expected[2], rel=1e-3, abs=1e-4)
        assert got[1] + got[2] == pytest.approx(1.0, abs=1e-4)
        # identical samples lie in the deep lower tail of the law
        stat, _, p_lower = energynd2s_jax(x1, x1, permutations=None, law="quadratic")
        assert stat == pytest.approx(0.0, abs=1e-4)
        assert p_lower < 1e-4


class TestEnergyTestChunkedJax:
    """The chunked estimation on the device: every statistic is estimated on random
    sub-samples, as in :class:`TestEnergyTestChunked` of the numpy suite."""

    # the tolerance of the numpy suite: above the Monte-Carlo noise of two estimates
    ABS_CHUNK_VS_REFERENCE = 0.1

    def test_chunk_covering_sample_reproduces_the_test_on_the_whole_samples(self, energy_samples):
        # with chunk_size >= max(N, M) and chunk_iter = 1 every sub-sample is the whole
        # sample in another order, so the estimates are the whole-sample statistics; their
        # sums are taken in another order, which moves the last digits in float32
        x1, x2 = energy_samples(shift=0.3)
        whole = energynd2s_jax(x1, x2, permutations=20, seed=0)
        cover = energynd2s_jax(x1, x2, permutations=20, seed=0, chunk_size=500, chunk_iter=1)
        assert cover[0] == pytest.approx(whole[0], rel=RTOL_JAX, abs=1e-4)
        assert cover[1] == whole[1]

    def test_chunk_estimate_matches_recorded_reference(self, energy_samples, energy_reference):
        # the estimate of this test and the recorded estimate are two Monte-Carlo draws
        # of the same expected chunk statistic, the bias of the estimator included
        x1, x2 = energy_samples(shift=0.3)
        stat = energynd2s_jax(x1, x2, permutations=5, seed=3, chunk_size=100, chunk_iter=10)[0]
        assert stat == pytest.approx(
            energy_reference["chunk_estimate_shift_0.3"], abs=self.ABS_CHUNK_VS_REFERENCE
        )

    def test_chunk_retains_discriminating_power(self, energy_samples):
        x1, x2 = energy_samples(n_x=300, n_y=300)
        _, p_same, _ = energynd2s_jax(
            x1, x2, permutations=100, seed=0, chunk_size=100, chunk_iter=10
        )
        assert p_same > 0.05
        x1, x2 = energy_samples(n_x=300, n_y=300, shift=1.0)
        _, p_shift, _ = energynd2s_jax(
            x1, x2, permutations=100, seed=0, chunk_size=100, chunk_iter=10
        )
        assert p_shift < 0.05

    def test_is_repeatable_for_a_seed_and_draws_nothing_of_numpy(self, energy_samples, monkeypatch):
        x1, x2 = energy_samples(shift=0.3)
        monkeypatch.setattr(
            np.random, "default_rng", lambda *args: pytest.fail("the device drew from numpy")
        )
        first = energynd2s_jax(x1, x2, permutations=10, seed=11, chunk_size=50, chunk_iter=5)
        second = energynd2s_jax(x1, x2, permutations=10, seed=11, chunk_size=50, chunk_iter=5)
        assert first == second

    def test_a_chunk_as_large_as_the_sample_draws_without_replacement(self):
        # two samples of two points: a sub-sample of two points is the whole sample in
        # another order, so every estimate is the energy distance of the whole samples; a
        # sub-sample drawn with replacement could hold one point twice
        x1 = np.array([[0.0], [2.0]])
        x2 = np.array([[0.5], [2.5]])
        expected = energy_distance(x1, x2)
        for seed in (0, 1, 2):
            stat = energynd2s_jax(x1, x2, permutations=0, seed=seed, chunk_size=2, chunk_iter=10)[0]
            assert stat == pytest.approx(expected, rel=1e-6)

    def test_sub_samples_change_with_the_seed(self):
        # sub-samples of one point: twice the distance of two points, so the statistic takes
        # one of the values of the four pairs of a point of each sample
        x1 = np.array([[0.0], [2.0]])
        x2 = np.array([[0.5], [2.5]])
        values = [2 * abs(a - b) for a in (0.0, 2.0) for b in (0.5, 2.5)]
        stats = [
            energynd2s_jax(x1, x2, permutations=0, seed=seed, chunk_size=1, chunk_iter=1)[0]
            for seed in range(8)
        ]
        assert all(any(stat == pytest.approx(v, rel=1e-6) for v in values) for stat in stats)
        assert len(set(np.round(stats, 5))) > 1

    def test_the_blocks_of_the_relabellings_change_nothing(self, energy_samples):
        # the orders of the relabellings are drawn in blocks that bound the memory; two
        # relabellings per block gives the result of one block for all
        x1, x2 = energy_samples(shift=0.3)
        whole = energynd2s_jax(x1, x2, permutations=20, seed=0, chunk_size=50, chunk_iter=5)
        blocked = energynd2s_jax(
            x1,
            x2,
            permutations=20,
            seed=0,
            chunk_size=50,
            chunk_iter=5,
            chunk_block_bytes=4 * 2 * (len(x1) + len(x2)),
        )
        assert blocked == whole

    def test_both_p_values_in_chunked_mode(self, energy_samples):
        # the chunked statistic of two identical samples is not 0, so the side is not
        # fixed there: this holds the plumbing
        x1, _ = energy_samples(n_x=120, n_y=120)
        stat, p_upper, p_lower = energynd2s_jax(
            x1, x1, permutations=200, seed=0, chunk_size=50, chunk_iter=5
        )
        assert stat > 0
        assert 0 < p_upper <= 1
        assert 0 < p_lower <= 1

    def test_skip_check_skips_the_validator_and_gives_the_same_result(
        self, energy_samples, monkeypatch
    ):
        x1, x2 = energy_samples(n_x=60, n_y=50, shift=0.3)
        expected = energynd2s_jax(x1, x2, permutations=20, seed=0)
        calls = []
        monkeypatch.setattr(
            ndtest.energy_jax,
            "_as_jax_energy_samples",
            lambda *args, **kwargs: calls.append(kwargs) or (_as_jax_float(x1), _as_jax_float(x2)),
        )
        j1, j2 = jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)
        assert energynd2s_jax(j1, j2, permutations=20, seed=0, skip_check=True) == expected
        assert calls == [{"skip_check": True}]
        assert energynd2s_jax(j1, j2, permutations=20, seed=0) == expected
        assert calls == [{"skip_check": True}, {"skip_check": False}]

    def test_skip_check_leaves_the_checks_to_the_caller(self, energy_samples):
        x1, x2 = energy_samples(n_x=30, n_y=30)
        bad = x1.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energynd2s_jax(bad, x2, permutations=5, seed=0)
        # unchecked, the NaN reaches the statistic and a wrong shape fails after the call
        stat, _, _ = energynd2s_jax(bad, x2, permutations=5, seed=0, skip_check=True)
        assert np.isnan(stat)
        with pytest.raises(IndexError):
            energynd2s_jax(jnp.zeros(10), jnp.zeros(10), permutations=5, seed=0, skip_check=True)

    def test_skip_check_must_be_a_bool(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (1, 0, None, "yes"):
            with pytest.raises(TypeError, match="skip_check"):
                energynd2s_jax(x1, x2, permutations=5, seed=0, skip_check=bad)

    def test_zero_permutations_give_p_one(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        stat, p, _ = energynd2s_jax(x1, x2, permutations=0, seed=0, chunk_size=100, chunk_iter=10)
        assert stat > 0
        assert p == 1.0

    def test_the_options_name_no_test(self, energy_samples):
        x1, x2 = energy_samples(n_x=50, n_y=50)
        with pytest.raises(ValueError, match="leave it None with the chunk options"):
            energynd2s_jax(
                x1, x2, permutations=20, seed=0, chunk_size=20, chunk_iter=2, batch_size=16
            )
        with pytest.raises(ValueError, match="together"):
            energynd2s_jax(x1, x2, permutations=20, seed=0, chunk_size=20)
        for size, count in ((0, 2), (20, 0), (2.5, 2), (True, 2)):
            with pytest.raises(ValueError, match="positive ints"):
                energynd2s_jax(x1, x2, permutations=20, seed=0, chunk_size=size, chunk_iter=count)
        with pytest.raises(ValueError, match="requires chunk_size and chunk_iter"):
            energynd2s_jax(x1, x2, permutations=5, seed=0, chunk_unbiased=True)
        with pytest.raises(ValueError, match="whole samples"):
            energynd2s_jax(x1, x2, permutations=None, chunk_unbiased=True)
        with pytest.raises(ValueError, match="chunk_size >= 2"):
            energynd2s_jax(
                x1, x2, permutations=5, seed=0, chunk_size=1, chunk_iter=2, chunk_unbiased=True
            )
        with pytest.raises(ValueError, match="at least 2 points"):
            energynd2s_jax(
                x1[:1], x2, permutations=5, seed=0, chunk_size=5, chunk_iter=2, chunk_unbiased=True
            )
        with pytest.raises(TypeError, match="bool"):
            energynd2s_jax(
                x1, x2, permutations=5, seed=0, chunk_size=5, chunk_iter=2, chunk_unbiased=1
            )

    def test_chunk_unbiased_removes_bias_and_covers_whole_sample(self, energy_samples):
        x1, x2 = energy_samples(shift=0.3)
        whole = energynd2s_jax(x1, x2, permutations=20, seed=0)
        cover = energynd2s_jax(
            x1, x2, permutations=20, seed=0, chunk_size=500, chunk_iter=1, chunk_unbiased=True
        )
        assert cover[0] == pytest.approx(whole[0], rel=RTOL_JAX, abs=1e-4)
        assert cover[1] == whole[1]
        # On identical samples, biased chunks stay positive while unbiased chunks center near 0
        x_id, _ = energy_samples(n_x=60, n_y=60)
        biased = [
            energynd2s_jax(
                x_id,
                x_id,
                permutations=0,
                seed=s,
                chunk_size=15,
                chunk_iter=40,
                chunk_unbiased=False,
            )[0]
            for s in range(15)
        ]
        unbiased = [
            energynd2s_jax(
                x_id,
                x_id,
                permutations=0,
                seed=s,
                chunk_size=15,
                chunk_iter=40,
                chunk_unbiased=True,
            )[0]
            for s in range(15)
        ]
        assert np.mean(biased) > 0.08
        assert abs(np.mean(unbiased)) < 0.03
        # retains power under shift
        xs1, xs2 = energy_samples(n_x=250, n_y=250, shift=1.0)
        _, p_shift, _ = energynd2s_jax(
            xs1, xs2, permutations=100, seed=0, chunk_size=80, chunk_iter=10, chunk_unbiased=True
        )
        assert p_shift < 0.05

    def test_the_fused_kernel_gives_the_host_drawn_statistics(self, energy_samples):
        # the kernel of the devices other than the CPU draws the orders and the start keys of
        # a block inside itself, from the first row of the block on: the statistics of the
        # host-drawn block, the same for every first row
        x1, x2 = energy_samples(n_x=60, n_y=60, shift=0.3)
        z = jnp.concatenate(
            [jnp.asarray(x1, dtype=jnp.float32), jnp.asarray(x2, dtype=jnp.float32)]
        )
        key, key_starts = jax.random.split(jax.random.PRNGKey(0), 2)
        for first, draws in ((0, 12), (7, 5), (10, 2)):
            orders = _permutation_rows(key, draws, 120, first=first)
            keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
                key_starts, jnp.arange(first, first + draws)
            )
            host = np.asarray(
                ndtest.energy_jax._energy_test_chunked_jax_kernel(
                    z, orders, keys, nx=60, chunk_size=30, chunk_iter=3
                )
            )
            fused = np.asarray(
                _energy_test_chunked_jax_kernel_drawn(
                    z,
                    key,
                    key_starts,
                    jnp.asarray(first),
                    nx=60,
                    chunk_size=30,
                    chunk_iter=3,
                    draws=draws,
                )
            )
            assert np.array_equal(fused, host)

    def test_the_device_decides_where_the_orders_are_drawn(self, energy_samples, monkeypatch):
        x1, x2 = energy_samples(n_x=60, n_y=60, shift=0.3)
        options = {"permutations": 12, "seed": 0, "chunk_size": 30, "chunk_iter": 3}
        expected = energynd2s_jax(x1, x2, **options, chunk_block_bytes=1440)
        expected_whole = energynd2s_jax(x1, x2, **options)
        draws_seen = []
        kernel = ndtest.energy_jax._energy_test_chunked_jax_kernel_drawn

        def spy(z, key, key_starts, first, **kwargs):
            draws_seen.append((int(first), kwargs["draws"]))
            return kernel(z, key, key_starts, first, **kwargs)

        monkeypatch.setattr(ndtest.energy_jax, "_energy_test_chunked_jax_kernel_drawn", spy)
        monkeypatch.setattr(ndtest.energy_jax, "_is_cpu", lambda key: False)
        assert energynd2s_jax(x1, x2, **options, chunk_block_bytes=1440) == expected
        # blocks of 3 orders from 1,440 bytes: the rows 0-2, 3-5, 6-8 and 9-11
        assert draws_seen == [(0, 3), (3, 3), (6, 3), (9, 3)]
        draws_seen.clear()
        assert energynd2s_jax(x1, x2, **options) == expected_whole
        assert draws_seen == [(0, 12)]


class TestBudgets:
    """Budget options (`chunk_block_bytes`, `work_cap`, `inversion_bytes`) of `energynd2s_jax`."""

    def test_defaults_are_declared_in_signature(self):
        params = inspect.signature(energynd2s_jax).parameters
        assert params["batch_size"].default is None
        assert params["chunk_block_bytes"].default == _CHUNK_BLOCK_BYTES == 2**26
        assert params["work_cap"].default == _QF_WORK == 20_000_000
        assert params["inversion_bytes"].default == _INVERSION_BYTES == 2**24

    def test_takes_the_options_of_energynd2s_but_rng_block_bytes_and_the_chunk_jobs(self):
        cpu = set(inspect.signature(energynd2s).parameters)
        device = set(inspect.signature(energynd2s_jax).parameters)
        assert device == (cpu - {"rng", "block_bytes", "chunk_n_jobs", "chunk_backend"}) | {
            "seed",
            "chunk_block_bytes",
            "skip_check",
        }

    def test_chunk_block_size_helper(self):
        assert _chunk_block_size(1000) == _CHUNK_BLOCK_BYTES // (4 * 1000)
        assert _chunk_block_size(1000, chunk_block_bytes=1) == 1

    def test_chunk_block_bytes_changes_chunked_order_blocks_without_changing_results(
        self, monkeypatch, energy_samples
    ):
        batch_sizes = []
        orig = ndtest.energy_jax._energy_test_chunked_jax_kernel

        def spy(z, orders, keys, **kwargs):
            batch_sizes.append(orders.shape[0])
            return orig(z, orders, keys, **kwargs)

        monkeypatch.setattr(ndtest.energy_jax, "_energy_test_chunked_jax_kernel", spy)
        x1, x2 = energy_samples(n_x=60, n_y=60, shift=0.3)
        expected = energynd2s_jax(x1, x2, permutations=12, seed=0, chunk_size=30, chunk_iter=3)
        # 4 * 120 = 480 bytes per relabelling -> 1440 bytes gives blocks of 3 relabellings
        got = energynd2s_jax(
            x1, x2, permutations=12, seed=0, chunk_size=30, chunk_iter=3, chunk_block_bytes=1440
        )
        assert got == expected
        # first call per run is observed split (1), followed by relabelling blocks
        assert batch_sizes[:2] == [1, 12]
        assert batch_sizes[2:] == [1, 3, 3, 3, 3]

    def test_work_cap_and_inversion_bytes_control_quadratic_inversion(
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
        default_res = energynd2s_jax(x1, x2, permutations=None, law="quadratic")
        small_chunk = energynd2s_jax(
            x1, x2, permutations=None, law="quadratic", inversion_bytes=4096
        )
        assert small_chunk[0] == default_res[0]
        assert small_chunk[1] == pytest.approx(default_res[1], rel=1e-12)
        assert seen_chunks[0] > seen_chunks[1] == 1
        # work_cap=1 falls back to the three-moment law for the upper tail and gives no
        # lower tail
        fallback = energynd2s_jax(x1, x2, permutations=None, law="quadratic", work_cap=1)
        tm = energynd2s_jax(x1, x2, permutations=None, law="three_moment")
        assert fallback[1] == pytest.approx(tm[1], rel=1e-3, abs=1e-4)
        assert fallback[2] is None
        assert tm[2] is None
        # work_cap=None removes the cap
        uncapped = energynd2s_jax(x1, x2, permutations=None, law="quadratic", work_cap=None)
        assert uncapped[1] == pytest.approx(default_res[1], rel=1e-12)
        assert uncapped[2] == pytest.approx(default_res[2], rel=1e-12)

    def test_validation_and_mode_refusals(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (None, 0, -4, True, False, 1.5, "64"):
            with pytest.raises(ValueError, match="chunk_block_bytes"):
                energynd2s_jax(
                    x1,
                    x2,
                    permutations=5,
                    seed=0,
                    chunk_size=10,
                    chunk_iter=2,
                    chunk_block_bytes=bad,
                )
            with pytest.raises(ValueError, match="inversion_bytes"):
                energynd2s_jax(x1, x2, permutations=None, law="quadratic", inversion_bytes=bad)
        for bad in (0, -4, True, False, 1.5, "64"):
            with pytest.raises(ValueError, match="work_cap"):
                energynd2s_jax(x1, x2, permutations=None, law="quadratic", work_cap=bad)
        # chunk_block_bytes refused outside chunked mode
        with pytest.raises(ValueError, match="chunked mode only"):
            energynd2s_jax(x1, x2, permutations=5, seed=0, chunk_block_bytes=4096)
        for law in ("rank_one", "three_moment", "quadratic"):
            with pytest.raises(ValueError, match="chunked mode only"):
                energynd2s_jax(x1, x2, permutations=None, law=law, chunk_block_bytes=4096)
        # work_cap (including None) and inversion_bytes refused outside law='quadratic'
        for bad_cap in (100, None):
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energynd2s_jax(x1, x2, permutations=5, seed=0, work_cap=bad_cap)
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energynd2s_jax(
                    x1, x2, permutations=5, seed=0, chunk_size=10, chunk_iter=2, work_cap=bad_cap
                )
            for law in ("rank_one", "three_moment"):
                with pytest.raises(ValueError, match="law='quadratic' only"):
                    energynd2s_jax(x1, x2, permutations=None, law=law, work_cap=bad_cap)
        with pytest.raises(ValueError, match="law='quadratic' only"):
            energynd2s_jax(x1, x2, permutations=5, seed=0, inversion_bytes=4096)
        for law in ("rank_one", "three_moment"):
            with pytest.raises(ValueError, match="law='quadratic' only"):
                energynd2s_jax(x1, x2, permutations=None, law=law, inversion_bytes=4096)


class TestTieTolerance:
    """`r_tol`, the ties of the permutation comparison of `energynd2s_jax`, in float32."""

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
        k_obs, k_total = pooled[: len(x1)].sum(), pooled.sum()
        masks = np.asarray(
            _relabelling_masks(len(pooled), len(x1), permutations, jax.random.PRNGKey(seed))
        )
        level = (2 * np.rint(masks @ pooled) - k_total) ** 2
        observed = (2 * k_obs - k_total) ** 2
        return (
            (1 + np.sum(level >= observed)) / (1 + permutations),
            (1 + np.sum(level <= observed)) / (1 + permutations),
        )

    def test_default_is_declared_in_the_signature(self):
        assert inspect.signature(energynd2s_jax).parameters["r_tol"].default == 0.0

    def test_a_tolerance_takes_the_ties_of_a_discrete_sample_into_both_tails(self):
        # Every relabelling with the observed |k1 - k2| has the statistic of the observed
        # split; in float32 the ties round to 1.4e-5 d_bar at most on this feature (jax
        # 0.12.1 and 0.4.30), so the exact comparison leaves them to one side on each route
        # (here the whole matrix and the blocked walk put them on opposite sides), 3e-5
        # takes them all in, below the nearest other statistic at 1.6e-4 d_bar, and a
        # tolerance below the rounding takes none. The sample scaled by ten is no reference
        # here: the three divisions of its exact sums still round a swapped tie from the
        # observed one
        x1, x2 = self._binary(1000, 0.05, 0.1, 7)
        exact = self._exact_pvalues(x1, x2, 200, 11)
        for kw in ({}, {"batch_size": 333}):
            tied = energynd2s_jax(x1, x2, permutations=200, seed=11, r_tol=3e-5, **kw)
            assert tied[1:] == exact
            for r_tol in (0.0, 1e-6):
                _, p_upper, p_lower = energynd2s_jax(
                    x1, x2, permutations=200, seed=11, r_tol=r_tol, **kw
                )
                assert p_upper <= exact[0]
                assert p_lower <= exact[1]
                assert p_upper + p_lower < sum(exact)

    def test_x64_mode_takes_the_ties_at_the_cpu_tolerance(self):
        # under jax's 64-bit mode the ties round as on the CPU, within 1e-14 d_bar, where
        # 1e-8 separates them from the nearest other statistic; the mode must be on before
        # jax is imported, so the check runs in a fresh interpreter
        script = textwrap.dedent(
            """
            import numpy as np
            import jax
            from ndtest.energy_jax import _relabelling_masks, energynd2s_jax
            assert jax.config.jax_enable_x64
            rng = np.random.default_rng(7)
            x1 = np.where(rng.random((1000, 1)) < 0.05, 0.1, 0.0)
            x2 = np.where(rng.random((1000, 1)) < 0.05, 0.1, 0.0)
            pooled = np.concatenate((x1[:, 0] != 0, x2[:, 0] != 0)).astype(float)
            k_obs, k_total = pooled[:1000].sum(), pooled.sum()
            masks = np.asarray(_relabelling_masks(2000, 1000, 200, jax.random.PRNGKey(11)))
            level = (2 * np.rint(masks @ pooled) - k_total) ** 2
            observed = (2 * k_obs - k_total) ** 2
            exact = ((1 + np.sum(level >= observed)) / 201, (1 + np.sum(level <= observed)) / 201)
            tied = energynd2s_jax(x1, x2, permutations=200, seed=11, r_tol=1e-8)
            assert tied[1:] == exact, (tied, exact)
            strict = energynd2s_jax(x1, x2, permutations=200, seed=11)
            assert strict[0] == tied[0]
            assert strict[1] < exact[0] or strict[2] < exact[1], (strict, exact)
            print("ok")
            """
        )
        env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
        with tempfile.TemporaryDirectory() as empty:
            run = subprocess.run(
                [sys.executable, "-c", script],
                cwd=empty,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        assert run.returncode == 0, run.stderr
        assert "ok" in run.stdout

    def test_continuous_samples_take_in_statistics_that_are_not_ties(self, energy_samples):
        # the nearest relabelled statistic of a continuous sample lies at 1e-7 d_bar, below
        # the rounding of a tie, so a tolerance wide enough for the ties takes in statistics
        # that are not ties too: 3e-5 takes in 3 to 4 of 200 relabellings here, and each
        # p-value only grows
        x1, x2 = energy_samples(n_x=1000, n_y=1000)
        exact = energynd2s_jax(x1, x2, permutations=200, seed=3)
        assert 0 < exact[1] < 1
        assert 0 < exact[2] < 1
        near = energynd2s_jax(x1, x2, permutations=200, seed=3, r_tol=1e-7)
        wide = energynd2s_jax(x1, x2, permutations=200, seed=3, r_tol=3e-5)
        assert near[0] == wide[0] == exact[0]
        assert near[1] >= exact[1]
        assert near[2] >= exact[2]
        assert wide[1] >= exact[1]
        assert wide[2] >= exact[2]
        assert wide[1] > exact[1] or wide[2] > exact[2]

    def test_validation(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for bad in (-1, -1e-12, True, "1e-5", None, np.nan, np.inf):
            with pytest.raises(ValueError, match="r_tol"):
                energynd2s_jax(x1, x2, permutations=5, seed=0, r_tol=bad)
        for good in (0, 1e-5, 3e-5, 1, np.float32(1e-6), np.float64(0.5)):
            energynd2s_jax(x1, x2, permutations=5, seed=0, r_tol=good)

    def test_refused_with_the_closed_form_law(self, energy_samples):
        x1, x2 = energy_samples(n_x=20, n_y=20)
        for law in ("rank_one", "three_moment", "quadratic"):
            with pytest.raises(ValueError, match="permutation p-values only"):
                energynd2s_jax(x1, x2, permutations=None, law=law, r_tol=3e-5)
        # the default and other values pass in chunked mode
        energynd2s_jax(x1, x2, permutations=5, seed=0, chunk_size=10, chunk_iter=2)
        energynd2s_jax(x1, x2, permutations=5, seed=0, chunk_size=10, chunk_iter=2, r_tol=1e-5)

    def test_chunked_mode_takes_the_ties_at_a_tolerance(self):
        # With chunk_size covering the whole sample a chunked estimate is the energy
        # distance of the whole split, so every relabelling with the observed |k1 - k2| is
        # a tie and the exact p-values follow from the counts of nonzero values alone, as
        # the orders do from the second key that the test splits its seed into: the ties
        # of the float32 estimates lie within 1e-6 of the mean sub-sample distance, less
        # than the whole-sample rounding, so 1e-5 takes them all in where the default
        # leaves them to one side
        x1, x2 = self._binary(100, 0.05, 0.1, 7)
        pooled = np.concatenate((x1[:, 0] != 0, x2[:, 0] != 0)).astype(float)
        k_obs, k_total = pooled[:100].sum(), pooled.sum()
        for permutations, seed in ((100, 0), (200, 11)):
            key_relabelled = jax.random.split(jax.random.PRNGKey(seed), 4)[1]
            orders = np.asarray(_permutation_rows(key_relabelled, permutations, 200))
            level = (2 * np.array([pooled[o[:100]].sum() for o in orders]) - k_total) ** 2
            observed = (2 * k_obs - k_total) ** 2
            exact = (
                (1 + np.sum(level >= observed)) / (1 + permutations),
                (1 + np.sum(level <= observed)) / (1 + permutations),
            )
            options = {
                "permutations": permutations,
                "seed": seed,
                "chunk_size": 100,
                "chunk_iter": 2,
            }
            assert energynd2s_jax(x1, x2, r_tol=1e-5, **options)[1:] == exact
            _, p_upper, p_lower = energynd2s_jax(x1, x2, **options)
            assert p_upper <= exact[0]
            assert p_lower <= exact[1]
            assert p_upper + p_lower < sum(exact)
