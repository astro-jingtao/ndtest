"""Tests of the relabellings that the tests on a jax device share."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from ndtest.permutation_jax import _permutation_rows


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
