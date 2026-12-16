"""Tests of the relabellings that the tests on a jax device share."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

import ndtest.permutation_jax
from ndtest.permutation_jax import _permutation_rows, _xla_permutation_rows


class TestPermutationRows:
    """The relabellings of the device backends: the ranks of random keys of `jax.random`."""

    def test_rows_are_independent_permutations(self):
        rows = np.asarray(_permutation_rows(jax.random.PRNGKey(0), 200, 500))
        assert rows.shape == (200, 500)
        assert np.all(np.sort(rows, axis=1) == np.arange(500))
        assert len({tuple(row) for row in rows}) == 200

    def test_a_row_orders_the_positions_by_their_keys(self):
        # `jax.random` draws two 16-bit halves for every position of a row, and the row
        # sorts the positions by them, the first half first
        key = jax.random.PRNGKey(0)
        row_key = jax.random.fold_in(key, 3)
        halves = np.asarray(jax.random.bits(row_key, (2, 200), dtype=jnp.uint16))
        order = sorted(range(200), key=lambda i: (int(halves[0, i]), int(halves[1, i])))
        assert np.array_equal(np.asarray(_permutation_rows(key, 1, 200, first=3))[0], order)

    def test_the_rows_form_a_stream(self):
        # a row depends on the key and on its number only
        key = jax.random.PRNGKey(0)
        whole = np.asarray(_permutation_rows(key, 60, 300))
        assert np.array_equal(whole[:20], np.asarray(_permutation_rows(key, 20, 300)))
        assert np.array_equal(whole[25:40], np.asarray(_permutation_rows(key, 15, 300, first=25)))

    def test_the_sort_of_xla_gives_the_same_rows(self):
        # on a CPU device numpy takes the ranks; on an accelerator the sort of XLA does, by
        # the two halves of every key, on the same keys
        key = jax.random.PRNGKey(0)
        rows = np.asarray(_permutation_rows(key, 20, 300))
        for p in range(20):
            halves = jax.random.bits(jax.random.fold_in(key, p), (2, 300), dtype=jnp.uint16)
            on_device = jnp.lexsort(halves[::-1].astype(jnp.int32), axis=-1)
            assert np.array_equal(rows[p], np.asarray(on_device))

    def test_the_jitted_draw_gives_the_rows_of_the_cpu_device(self):
        # the one jitted call of the other devices draws and sorts on the device: the same
        # rows as the eager draw and the numpy sort of a CPU device, from any first row
        key = jax.random.PRNGKey(0)
        whole = np.asarray(_xla_permutation_rows(key, draws=60, size=300))
        assert np.array_equal(whole, np.asarray(_permutation_rows(key, 60, 300)))
        assert np.array_equal(
            whole[25:40], np.asarray(_xla_permutation_rows(key, draws=15, size=300, first=25))
        )
        # a traced `first` changes no shape: the same compiled call serves every block
        later = _xla_permutation_rows(key, draws=15, size=300, first=jnp.asarray(25))
        assert np.array_equal(whole[25:40], np.asarray(later))

    def test_the_device_decides_between_the_two_draws(self, monkeypatch):
        # a CPU device takes the eager draw and the numpy sort; any other device the jitted
        # call, which gives the same rows
        key = jax.random.PRNGKey(0)
        rows = np.asarray(_permutation_rows(key, 20, 300))
        calls = []
        original = ndtest.permutation_jax._xla_permutation_rows

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(ndtest.permutation_jax, "_xla_permutation_rows", spy)
        monkeypatch.setattr(ndtest.permutation_jax, "_is_cpu", lambda key: False)
        assert np.array_equal(np.asarray(_permutation_rows(key, 20, 300)), rows)
        assert len(calls) == 1
        monkeypatch.setattr(ndtest.permutation_jax, "_is_cpu", lambda key: True)
        assert np.array_equal(np.asarray(_permutation_rows(key, 20, 300)), rows)
        assert len(calls) == 1
