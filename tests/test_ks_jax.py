"""Tests of the Kolmogorov-Smirnov test on a jax device."""

import inspect
import os
import subprocess
import sys
import tempfile
import textwrap
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from ndtest.energy_jax import energynd2s_jax
from ndtest.ks import _product_numerators, _ranks, ksnd2s
import ndtest.ks_jax
from ndtest.ks_jax import (
    _INDICATOR_BYTES,
    _MAX_BLOCK_ROWS,
    _jax_block_rows,
    _reduced_sizes,
    ksnd2s_jax,
)
from ndtest.permutation_jax import _key_argument, _permutation_rows


def sample(rng, n, dims, center=0.0, tie=False):
    """Draw one sample of n points in dims dimensions."""
    if tie:
        return rng.integers(0, 4, size=(n, dims)).astype(float)
    return center + rng.normal(size=(n, dims))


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
        statistic, p, _ = ksnd2s_jax(x1, x2, permutations=200, seed=0)
        assert 0 <= statistic <= 1
        assert 0 <= p <= 1
        statistic, p, _ = ksnd2s_jax(x1, x2, seed=0)
        assert 0 <= statistic <= 1
        assert 0 <= p <= 1

    def test_the_default_count_of_relabellings_is_200_on_every_test(self):
        for test in (ksnd2s_jax, energynd2s_jax):
            parameters = inspect.signature(test).parameters
            assert parameters["permutations"].default == 200, test.__name__

    def test_takes_the_options_of_ksnd2s_but_rng_method_n_jobs_and_backend(self):
        cpu = set(inspect.signature(ksnd2s).parameters)
        device = set(inspect.signature(ksnd2s_jax).parameters)
        assert device == (cpu - {"rng", "method", "n_jobs", "backend"}) | {"seed"}


class TestStatistic:
    def test_two_dimensions_are_the_fortran_kernel(self):
        rng = np.random.default_rng(0)
        x1, x2 = two_dimensions(rng, 120, 200, tie=False)
        D_kernel, p_kernel, _ = ksnd2s(x1, x2, permutations=None)
        statistic, p, _ = ksnd2s_jax(x1, x2, permutations=None)
        assert statistic == D_kernel
        assert p == p_kernel

    def test_one_dimension_is_the_kolmogorov_limit(self):
        # the analytic p-value of one dimension is computed on the host as in `ksnd2s`, from
        # the whole number of the device
        rng = np.random.default_rng(3)
        x1, x2 = sample(rng, 120, 1), sample(rng, 150, 1)
        expected = ksnd2s(x1, x2, permutations=None)
        statistic, p, p_lower = ksnd2s_jax(x1, x2, permutations=None)
        assert (statistic, p, p_lower) == expected

    def test_two_dimensions_with_ties_are_the_same_whole_number_as_the_kernel(self):
        # the kernel divides in a chain of floating-point operations and the device divides
        # the whole numerator once, so the last digit of the two can differ
        rng = np.random.default_rng(1)
        x1, x2 = two_dimensions(rng, 60, 80, tie=True)
        D_kernel = ksnd2s(x1, x2, permutations=0)[0]
        statistic = ksnd2s_jax(x1, x2, permutations=0)[0]
        assert round(statistic * 2 * 60 * 80) == round(D_kernel * 2 * 60 * 80)
        assert statistic == pytest.approx(D_kernel, rel=1e-12)

    def test_coordinates_beyond_single_precision_are_told_apart(self):
        # coordinates 1e-3 apart around 1e6 collapse to one value in single precision only; the
        # whole number over n1 n2 is compared, as the p-value compares it
        rng = np.random.default_rng(2)
        x1 = 1e6 + rng.normal(size=(120, 2)) * 1e-3
        x2 = 1e6 + rng.normal(size=(90, 2)) * 1e-3
        D_kernel = ksnd2s(x1, x2, permutations=0)[0]
        statistic = ksnd2s_jax(x1, x2, permutations=0)[0]
        assert round(statistic * 2 * 120 * 90) == round(D_kernel * 2 * 120 * 90)
        assert statistic == pytest.approx(D_kernel, rel=1e-12)

    @pytest.mark.parametrize("tie", [False, True])
    @pytest.mark.parametrize("dims", [1, 2, 3, 4])
    def test_agrees_with_the_definition(self, dims, tie, reference_avgmaxdist):
        rng = np.random.default_rng(3)
        x1 = sample(rng, 50, dims, tie=tie)
        x2 = sample(rng, 70, dims, center=0.2, tie=tie)
        statistic = ksnd2s_jax(x1, x2, permutations=5, seed=0)[0]
        assert statistic == pytest.approx(reference_avgmaxdist(x1, x2), rel=1e-12)

    def test_identical_samples_give_zero(self):
        rng = np.random.default_rng(4)
        x1 = sample(rng, 400, 3)
        statistic = ksnd2s_jax(x1, x1, permutations=5, seed=0)[0]
        assert statistic == 0.0

    def test_every_orthant_takes_the_absolute_difference_of_the_fractions(self):
        first = np.array([[-1.0, -1.0], [-1.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
        second = np.array([[-1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]])
        statistic = ksnd2s_jax(first, second, permutations=0, seed=0)[0]
        assert statistic == pytest.approx(1 / 2)

    def test_separated_samples_give_almost_the_largest_difference(self):
        # no point of the second sample is the nearest one to the first in every coordinate, so
        # no origin sees the whole of the other sample in one orthant
        rng = np.random.default_rng(5)
        x1 = sample(rng, 100, 3)
        x2 = sample(rng, 100, 3, center=1000.0)
        statistic = ksnd2s_jax(x1, x2, permutations=5, seed=0)[0]
        assert statistic > 0.9

    def test_tied_coordinates_do_not_depend_on_the_order_of_the_points(self):
        rng = np.random.default_rng(6)
        x1, x2 = sample(rng, 60, 3, tie=True), sample(rng, 80, 3, tie=True)
        statistic = ksnd2s_jax(x1, x2, permutations=5, seed=0)[0]
        for _ in range(5):
            a = x1[rng.permutation(60)], x2[rng.permutation(80)]
            assert ksnd2s_jax(*a, permutations=5, seed=0)[0] == statistic


class TestPValue:
    def test_p_value_is_on_the_grid_of_its_count(self):
        rng = np.random.default_rng(7)
        x1, x2 = sample(rng, 100, 3), sample(rng, 150, 3)
        _, p, _ = ksnd2s_jax(x1, x2, permutations=40, seed=0)
        assert 1 / 41 <= p <= 1
        assert p * 41 == pytest.approx(round(p * 41))

    def test_identical_samples_give_p_one_and_a_far_shift_the_floor(self):
        rng = np.random.default_rng(8)
        x1, x2 = sample(rng, 100, 3), sample(rng, 150, 3)
        _, p, _ = ksnd2s_jax(x1, x1, permutations=20, seed=0)
        assert p == 1.0
        _, p, _ = ksnd2s_jax(x1, x2 + 50, permutations=20, seed=0)
        assert p == pytest.approx(1 / 21)

    def test_zero_permutations_give_p_one(self):
        rng = np.random.default_rng(9)
        x1, x2 = sample(rng, 40, 3), sample(rng, 40, 3)
        _, p, _ = ksnd2s_jax(x1, x2, permutations=0, seed=0)
        assert p == 1.0

    def test_is_repeatable_for_a_seed(self):
        rng = np.random.default_rng(10)
        x1, x2 = sample(rng, 100, 3), sample(rng, 150, 3)
        first = ksnd2s_jax(x1, x2, permutations=30, seed=7)
        second = ksnd2s_jax(x1, x2, permutations=30, seed=7)
        assert first == second
        other = ksnd2s_jax(x1, x2, permutations=30, seed=8)
        assert other[0] == first[0]

    def test_the_relabellings_are_those_of_jax_random(self):
        # the relabellings of the test are the `jax.random` permutations of the pooled sample
        # under the seed: the numpy backend counts the same when it is given those relabellings.
        # The samples come from one distribution, so about half of the relabellings reach the
        # observed statistic and other relabellings would change the count
        rng = np.random.default_rng(11)
        n1, n2 = 120, 200
        x1, x2 = sample(rng, n1, 3, tie=True), sample(rng, n2, 3, tie=True)
        _, p_device, _ = ksnd2s_jax(x1, x2, permutations=60, seed=5)
        assert 1 / 61 < p_device < 1
        relabellings = np.asarray(_permutation_rows(jax.random.PRNGKey(5), 60, n1 + n2))
        # one column per split, the observed split first
        labels = np.concatenate([(np.arange(n1 + n2) < n1)[None], relabellings < n1])
        labels = labels.T.astype(np.int64)
        numerators = np.asarray(
            _product_numerators(_ranks(x1, x2), labels, n1, n_jobs=1, backend=None)
        )
        total = numerators[0] + numerators[1]
        assert p_device == pytest.approx((1 + np.sum(total[1:] >= total[0])) / 61)

    def test_the_fused_kernel_gives_the_numerators_of_the_host_drawn_labels(self):
        # the CPU device draws the labels eagerly and hands them to the kernel; the kernel of
        # the other devices draws them inside itself from the key of the same seed: the same
        # numerators
        rng = np.random.default_rng(24)
        x1, x2 = sample(rng, 60, 3), sample(rng, 80, 3, center=0.2)
        n1, n2 = len(x1), len(x2)
        key = jax.random.PRNGKey(5)
        ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
        block = _jax_block_rows(n1 + n2, 3, 31)
        labels = jnp.asarray(ndtest.ks_jax._split_labels(n1, n1 + n2, 30, key).T, dtype=jnp.float32)
        host = np.asarray(ndtest.ks_jax._numerators(ranks, labels, n1, block))
        fused = np.asarray(ndtest.ks_jax._drawn_numerators(ranks, 5, n1, 30, block))
        assert np.array_equal(fused, host)

    def test_the_drawn_kernel_takes_a_seed_from_2_31_on(self, monkeypatch):
        # the kernel builds its key inside the jitted call, where a Python int is traced as
        # int32 and overflows from 2^31 on, below the `2^32 - 1` the tests accept: the entry
        # point hands the seed over as a uint32 array, and the numerators are those of the
        # host-drawn labels of the same key
        rng = np.random.default_rng(26)
        x1, x2 = sample(rng, 60, 3), sample(rng, 80, 3, center=0.2)
        n1, n2 = len(x1), len(x2)
        ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
        block = _jax_block_rows(n1 + n2, 3, 21)
        monkeypatch.setattr(ndtest.ks_jax, "_is_cpu", lambda key: False)
        for seed in (2**31, 2**32 - 2):
            key = jax.random.PRNGKey(seed)
            labels = jnp.asarray(
                ndtest.ks_jax._split_labels(n1, n1 + n2, 20, key).T, dtype=jnp.float32
            )
            host = np.asarray(ndtest.ks_jax._numerators(ranks, labels, n1, block))
            total = host[0] + host[1]
            p_upper = (1 + np.sum(total[1:] >= total[0])) / 21
            p_lower = (1 + np.sum(total[1:] <= total[0])) / 21
            assert ksnd2s_jax(x1, x2, permutations=20, seed=seed)[1:] == (p_upper, p_lower)
            fused = np.asarray(
                ndtest.ks_jax._drawn_numerators(ranks, _key_argument(seed), n1, 20, block)
            )
            assert np.array_equal(fused, host)

    def test_the_device_decides_where_the_relabelings_are_drawn(self, monkeypatch):
        rng = np.random.default_rng(25)
        x1, x2 = sample(rng, 40, 2), sample(rng, 50, 2, center=0.3)
        expected = ksnd2s_jax(x1, x2, permutations=20, seed=0)
        calls = []
        kernel = ndtest.ks_jax._drawn_numerators

        def spy(ranks, seed, n1, permutations, block):
            calls.append((n1, permutations, block))
            return kernel(ranks, seed, n1, permutations, block)

        monkeypatch.setattr(ndtest.ks_jax, "_drawn_numerators", spy)
        monkeypatch.setattr(ndtest.ks_jax, "_is_cpu", lambda key: False)
        assert ksnd2s_jax(x1, x2, permutations=20, seed=0) == expected
        assert calls == [(40, 20, _jax_block_rows(90, 2, 21))]
        # without relabellings, and in the analytic mode, nothing is drawn
        calls.clear()
        assert ksnd2s_jax(x1, x2, permutations=0, seed=0)[1:] == (1.0, 1.0)
        assert ksnd2s_jax(x1, x2, permutations=None)[1] == ksnd2s_jax(x1, x2, permutations=None)[1]
        assert calls == []

    def test_an_unseeded_call_draws_fresh_relabellings(self, monkeypatch):
        # with 30 permutations the p-value takes 31 values and two independent draws can
        # collide on one of them, so freshness is checked through the seeds that None
        # resolves to, one per call
        rng = np.random.default_rng(14)
        x1, x2 = sample(rng, 60, 3), sample(rng, 80, 3)
        seeds = iter([11, 12])
        monkeypatch.setattr(ndtest.ks_jax, "_fresh_seed", lambda: next(seeds))
        unseeded = [ksnd2s_jax(x1, x2, permutations=30) for _ in range(2)]
        seeded = [ksnd2s_jax(x1, x2, permutations=30, seed=s) for s in (11, 12)]
        assert unseeded == seeded

    @pytest.mark.parametrize("tie", [False, True])
    def test_the_statistic_is_the_one_of_the_numpy_backend(self, tie):
        rng = np.random.default_rng(13)
        x1, x2 = sample(rng, 120, 3, tie=tie), sample(rng, 200, 3, tie=tie)
        statistic, p, _ = ksnd2s_jax(x1, x2, permutations=60, seed=5)
        assert 1 / 61 < p < 1
        assert statistic == ksnd2s(x1, x2, permutations=60, rng=5)[0]

    def test_analytic_p_value_needs_one_or_two_dimensions(self):
        rng = np.random.default_rng(12)
        x1, x2 = sample(rng, 40, 3), sample(rng, 40, 3)
        with pytest.raises(ValueError, match="one and two dimensions"):
            ksnd2s_jax(x1, x2, permutations=None)


class TestInt32Limit:
    """The numerators of the device: the sizes over their common factor, int32 below 2^31 and
    int64 beyond, which needs jax's 64-bit mode."""

    def test_the_sizes_come_back_reduced_from_the_limit_on(self):
        # below 2^31 the product of the sizes is itself the bound of the numerators, so the
        # sizes come back as given: 46,340 x 46,341 stays below the limit
        assert _reduced_sizes(30, 45) == (30, 45, False)
        assert _reduced_sizes(46_340, 46_341) == (46_340, 46_341, False)
        # from the limit on they come back divided by their common factor, which keeps int32
        # for two samples of one size at every size and for two sizes that share a factor
        assert _reduced_sizes(50_000, 50_000) == (1, 1, False)
        assert _reduced_sizes(60_000, 40_000) == (3, 2, False)
        # and two sizes without a common factor lose int32 where their product reaches it
        assert _reduced_sizes(46_341, 46_342) == (46_341, 46_342, True)
        assert _reduced_sizes(49_999, 50_000) == (49_999, 50_000, True)

    def test_two_samples_of_one_size_keep_the_statistic_where_int32_overflowed(self):
        # n1 n2 = 2.5e9: the terms of the unreduced sizes overflowed int32 and wrapped, and
        # the statistic came out at 0.72 instead of about 1; with the sizes reduced to 1 and 1
        # every term is a count. In one dimension the whole number of a direction is the
        # largest difference of the two empirical distribution functions over the points of
        # one sample, ties included through the end of the tie group
        n = 50_000
        rng = np.random.default_rng(27)
        x1, x2 = rng.normal(size=(n, 1)), rng.normal(size=(n, 1)) + 4.0
        pooled = np.concatenate([x1[:, 0], x2[:, 0]])
        first = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])
        order = np.argsort(pooled, kind="stable")
        value, label = pooled[order], first[order]
        through = np.cumsum(label)
        end = np.searchsorted(value, value, side="right")
        term = np.abs(through[end - 1] * 2 * n - end * n)
        numerators = term[label == 1].max(), term[label == 0].max()
        statistic = ksnd2s_jax(x1, x2, permutations=0)[0]
        assert round(statistic * 2 * n * n) == sum(numerators)
        assert statistic > 0.9

    def test_the_int64_variant_is_refused_without_the_64_bit_mode(self, monkeypatch):
        # the suite runs with jax's 64-bit mode off, where jax truncates int64 to int32: with
        # the bound lowered so that small samples outgrow it, the call refuses instead of
        # returning the truncated numerators, and says what would make them fit
        rng = np.random.default_rng(28)
        x1, x2 = sample(rng, 60, 3), sample(rng, 80, 3, center=0.2)
        ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
        labels = jnp.asarray(np.ones((140, 1)), dtype=jnp.float32)
        monkeypatch.setattr(ndtest.ks_jax, "_INT32_LIMIT", 100)
        with pytest.raises(ValueError, match="64-bit mode"):
            ndtest.ks_jax._numerators_of_labels(ranks, labels, 60, 140)
        jax.clear_caches()
        with pytest.raises(ValueError, match="64-bit mode"):
            ksnd2s_jax(x1, x2, permutations=0)
        monkeypatch.undo()
        jax.clear_caches()
        assert 0 <= ksnd2s_jax(x1, x2, permutations=0)[0] <= 1

    def test_the_int64_variant_gives_the_numerators_of_int32(self):
        # jax's 64-bit mode must be on before jax is imported, so the check runs in a fresh
        # interpreter: with the bound lowered, small samples take the int64 variant, and the
        # whole numbers and the p-values are those of int32. The sizes are coprime, so both
        # variants form the terms over the same product; a pair with a common factor is
        # checked through the public call, where the int64 variant forms the terms over the
        # reduced product and the host divides by it
        script = textwrap.dedent(
            """
            import numpy as np
            import jax
            import jax.numpy as jnp
            import ndtest.ks_jax
            from ndtest.ks import _ranks, ksnd2s
            from ndtest.ks_jax import _jax_block_rows, ksnd2s_jax
            from ndtest.permutation_jax import _key_argument
            assert jax.config.jax_enable_x64
            rng = np.random.default_rng(28)
            x1, x2 = rng.normal(size=(61, 3)), rng.normal(size=(80, 3)) + 0.2
            n1, n2 = len(x1), len(x2)
            ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
            block = _jax_block_rows(n1 + n2, 3, 21)
            key = jax.random.PRNGKey(5)
            labels = jnp.asarray(ndtest.ks_jax._split_labels(n1, n1 + n2, 20, key).T, dtype=jnp.float32)
            narrow = np.asarray(ndtest.ks_jax._numerators(ranks, labels, n1, block))
            expected = ksnd2s_jax(x1, x2, permutations=20, seed=5)
            assert expected[0] == ksnd2s(x1, x2, permutations=20, rng=5)[0]
            x3, x4 = rng.normal(size=(60, 3)), rng.normal(size=(80, 3)) + 0.2
            expected_reduced = ksnd2s_jax(x3, x4, permutations=20, seed=5)
            ndtest.ks_jax._INT32_LIMIT = 100
            wide = ndtest.ks_jax._numerators_of_labels(ranks, labels, n1, block)
            assert wide.dtype == jnp.int64, wide.dtype
            assert np.array_equal(np.asarray(wide), narrow)
            jax.clear_caches()
            drawn = ndtest.ks_jax._drawn_numerators(ranks, _key_argument(5), n1, 20, block)
            assert drawn.dtype == jnp.int64, drawn.dtype
            assert np.array_equal(np.asarray(drawn), narrow)
            assert ksnd2s_jax(x1, x2, permutations=20, seed=5) == expected
            assert ksnd2s_jax(x3, x4, permutations=20, seed=5) == expected_reduced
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


class TestInputs:
    def test_a_one_dimensional_sample_is_refused(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            ksnd2s_jax(np.zeros(10), np.zeros((10, 2)), permutations=5, seed=0)

    def test_the_numbers_of_dimensions_must_agree(self):
        with pytest.raises(ValueError, match="same number of dimensions"):
            ksnd2s_jax(np.zeros((10, 2)), np.zeros((10, 3)), permutations=5, seed=0)

    def test_an_empty_sample_is_refused(self):
        with pytest.raises(ValueError, match="non-empty"):
            ksnd2s_jax(np.zeros((0, 2)), np.zeros((10, 2)), permutations=5, seed=0)

    def test_a_value_that_is_not_finite_is_refused(self):
        x1 = np.zeros((10, 2))
        x1[3, 1] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            ksnd2s_jax(x1, np.zeros((10, 2)), permutations=5, seed=0)

    def test_lists_are_accepted(self):
        statistic = ksnd2s_jax(
            [[0.0, 0.0], [1.0, 1.0]], [[0.5, 0.5], [2.0, 2.0]], permutations=5, seed=0
        )[0]
        assert 0 <= statistic <= 1

    def test_invalid_permutations_is_refused(self):
        x1, x2 = np.zeros((10, 2)), np.ones((10, 2))
        for bad in (-1, True, False, 1.5, "5"):
            with pytest.raises(ValueError, match="permutations"):
                ksnd2s_jax(x1, x2, permutations=bad, seed=0)


class TestBlockBudget:
    """Block sizing options (`indicator_bytes`, `count_entries`, `max_block_rows`) on a jax device."""

    def test_defaults_match_standing_constants_and_overrides_change_block_size(self):
        assert _jax_block_rows(20_000, 3, 201) == min(
            _MAX_BLOCK_ROWS, _INDICATOR_BYTES // 4 // (20_000 * 7)
        )
        # in 2D n=20_000 the default hits the 1024 row cap; max_block_rows=None removes it
        assert _jax_block_rows(20_000, 2, 201) == 1024
        uncapped = _jax_block_rows(20_000, 2, 201, max_block_rows=None)
        assert uncapped == _INDICATOR_BYTES // 4 // (20_000 * 3)
        assert uncapped > 1024
        # raising indicator_bytes raises block height in 4D n=20_000
        assert _jax_block_rows(
            20_000, 4, 201, indicator_bytes=2 * _INDICATOR_BYTES
        ) == 2 * _jax_block_rows(20_000, 4, 201)
        # count_entries limits the count tensor directly
        assert _jax_block_rows(20_000, 3, 201, count_entries=2**16) == 2**16 // (8 * 202)
        assert _jax_block_rows(20_000, 3, 201, indicator_bytes=1) == 1

    def test_options_preserve_exact_results_while_changing_block_rows(self, monkeypatch):
        seen_blocks = []
        orig = ndtest.ks_jax._numerators

        def spy(ranks, labels, n1, block):
            seen_blocks.append(block)
            return orig(ranks, labels, n1, block)

        monkeypatch.setattr(ndtest.ks_jax, "_numerators", spy)
        rng = np.random.default_rng(15)
        x1, x2 = sample(rng, 80, 3), sample(rng, 100, 3, center=0.2)
        expected = ksnd2s_jax(x1, x2, permutations=30, seed=0)
        assert ksnd2s_jax(x1, x2, permutations=30, seed=0, indicator_bytes=4096) == expected
        assert ksnd2s_jax(x1, x2, permutations=30, seed=0, count_entries=2048) == expected
        assert ksnd2s_jax(x1, x2, permutations=30, seed=0, max_block_rows=19) == expected
        assert ksnd2s_jax(x1, x2, permutations=30, seed=0, max_block_rows=None) == expected
        assert seen_blocks[1] < seen_blocks[0]
        assert seen_blocks[2] < seen_blocks[0]
        assert seen_blocks[3] == 19
        assert seen_blocks[4] == 180

    def test_the_byte_budget_is_declared_in_the_signature(self):
        # 512 MiB of float32 entries: an omitted indicator_bytes is the constant itself
        parameters = inspect.signature(ksnd2s_jax).parameters
        assert parameters["indicator_bytes"].default == _INDICATOR_BYTES == 2**29
        assert parameters["max_block_rows"].default == _MAX_BLOCK_ROWS == 1024
        # None means no cap for the count entries and the rows, and nothing for indicator_bytes
        assert parameters["count_entries"].default is None
        rng = np.random.default_rng(17)
        x1, x2 = sample(rng, 20, 3), sample(rng, 20, 3)
        with pytest.raises(ValueError, match="indicator_bytes"):
            ksnd2s_jax(x1, x2, permutations=5, seed=0, indicator_bytes=None)

    def test_validation(self):
        rng = np.random.default_rng(16)
        x1, x2 = sample(rng, 20, 3), sample(rng, 20, 3)
        for key in ("indicator_bytes", "count_entries", "max_block_rows"):
            for bad in (0, -4, True, 1.5, "64"):
                with pytest.raises(ValueError, match=key):
                    ksnd2s_jax(x1, x2, permutations=5, seed=0, **{key: bad})


class TestOneSidedPValues:
    """The two p-values on the device are those of the upper and of the lower tail of the
    permutation null, as in `ksnd2s`; the two-tailed p-value, `min(1, 2 min(p_upper, p_lower))`,
    is formed from them."""

    def test_identical_samples_are_in_the_lower_tail(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(80, 3))
        statistic, p_upper, p_lower = ksnd2s_jax(x, x, permutations=200, seed=0)
        assert statistic == 0.0
        assert p_upper == 1.0
        assert p_lower == pytest.approx(1 / 201)
        assert min(2.0 * min(p_upper, p_lower), 1.0) == pytest.approx(2 / 201)
        # the analytic approximation has no lower tail
        _, p_upper, p_lower = ksnd2s_jax(x[:, :2], x[:, :2], permutations=None)
        assert 0 <= p_upper <= 1
        assert p_lower is None

    def test_shifted_and_null_samples(self):
        rng = np.random.default_rng(19)
        x1 = rng.normal(size=(100, 2))
        x2 = rng.normal(size=(100, 2)) + 0.5
        _, p_upper, p_lower = ksnd2s_jax(x1, x2, permutations=99, seed=1)
        assert p_upper == pytest.approx(1 / 100)
        assert p_lower == 1.0
        assert min(2.0 * min(p_upper, p_lower), 1.0) == pytest.approx(2 / 100)
        _, p_upper, p_lower = ksnd2s_jax(x1, x1 + 1e-3, permutations=99, seed=1)
        assert 0 < p_upper <= 1
        assert 0 < p_lower <= 1

    def test_p_values_agree_with_the_cpu_test_on_the_same_relabellings(self):
        # the device returns the two p-values of the counts the CPU assembly gives
        rng = np.random.default_rng(23)
        x1, x2 = sample(rng, 60, 2), sample(rng, 80, 2, center=0.3)
        n1, n2 = len(x1), len(x2)
        _, p_upper_device, p_lower_device = ksnd2s_jax(x1, x2, permutations=60, seed=5)
        relabellings = np.asarray(_permutation_rows(jax.random.PRNGKey(5), 60, n1 + n2))
        labels = np.concatenate([(np.arange(n1 + n2) < n1)[None], relabellings < n1])
        numerators = np.asarray(
            _product_numerators(
                _ranks(x1, x2), labels.T.astype(np.int64), n1, n_jobs=1, backend=None
            )
        )
        total = numerators[0] + numerators[1]
        count_ge, count_le = int(np.sum(total[1:] >= total[0])), int(np.sum(total[1:] <= total[0]))
        assert p_upper_device == pytest.approx((1 + count_ge) / 61)
        assert p_lower_device == pytest.approx((1 + count_le) / 61)

    def test_any_count_is_accepted_without_a_warning(self):
        rng = np.random.default_rng(21)
        x1, x2 = sample(rng, 20, 3), sample(rng, 20, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, p_upper, p_lower = ksnd2s_jax(x1, x2, permutations=18, seed=0)
        assert 1 / 19 <= p_upper <= 1
        assert 1 / 19 <= p_lower <= 1
