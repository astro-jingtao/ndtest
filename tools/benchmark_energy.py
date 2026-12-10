"""Measure the running time of the energy test.

Two samples of `--n` standard normal points in `--dims` dimensions are drawn; the second one
is shifted by 0.1 along every coordinate. The script times `energy_distance`, one call of
`energynd2s` with `--permutations` relabellings and one of `energy_null` with the default
law; with `--chunk` the chunked test on sub-samples of `--chunk` points instead of the
two. With `--jax` it also times the jax backend: the same calls, and with the test on the
whole samples its closed-form p-value, each also with `--batch-size` when it is given.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import statistics
import time

import numpy as np

from ndtest.energy import energy_distance, energy_null, energynd2s


def samples(n: int, dims: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two samples, arrays of shape (n, dims)."""
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (n, dims)), rng.normal(0, 1, (n, dims)) + 0.1


def per_call_ms(
    func: Callable[[], object], repeats: int, min_batch: float = 0.1
) -> tuple[float, float]:
    """Return the smallest and the median time of one call, in milliseconds.

    A batch holds as many calls as take about `min_batch` seconds.
    """
    func()
    start = time.perf_counter()
    func()
    number = max(1, int(min_batch / (time.perf_counter() - start)))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(number):
            func()
        times.append((time.perf_counter() - start) / number * 1000)
    return min(times), statistics.median(times)


def measurements(
    args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and the call of every measurement of the run.

    The test on the whole samples holds the pooled distance matrix, 8 bytes per pair of
    points; `--chunk` measures the chunked test alone, which does not.
    """
    rows = [("energy_distance", lambda: energy_distance(x1, x2))]
    if args.chunk > 0:
        rows.append(
            (
                f"energynd2s chunk={args.chunk}",
                lambda: energynd2s(
                    x1, x2, permutations=args.permutations, chunk_size=args.chunk, chunk_iter=10
                ),
            )
        )
    else:
        rows.append(
            (
                f"energynd2s permutations={args.permutations}",
                lambda: energynd2s(x1, x2, permutations=args.permutations),
            )
        )
        rows.append(("energy_null", lambda: energy_null(x1, x2)))
    if not args.jax:
        return rows
    from ndtest.energy_jax import energynd2s_jax  # noqa: PLC0415 - optional dependency

    if args.chunk > 0:
        rows.append(
            (
                f"energynd2s_jax chunk={args.chunk}",
                lambda: energynd2s_jax(
                    x1,
                    x2,
                    permutations=args.permutations,
                    seed=0,
                    chunk_size=args.chunk,
                    chunk_iter=10,
                ),
            )
        )
        return rows
    blocked = [None] if args.batch_size == 0 else [None, args.batch_size]
    for batch_size in blocked:
        suffix = "" if batch_size is None else f" batch_size={batch_size}"
        rows.append(
            (
                f"energynd2s_jax permutations={args.permutations}{suffix}",
                lambda size=batch_size: energynd2s_jax(
                    x1, x2, permutations=args.permutations, seed=0, batch_size=size
                ),
            )
        )
        rows.append(
            (
                f"energynd2s_jax closed-form p-value{suffix}",
                lambda size=batch_size: energynd2s_jax(x1, x2, permutations=None, batch_size=size),
            )
        )
    return rows


def main() -> None:
    """Run the timing for the requested sample size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1_000, help="points per sample")
    parser.add_argument("--dims", type=int, default=3, help="number of dimensions")
    parser.add_argument("--repeats", type=int, default=7, help="timed batches per measurement")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sample generation")
    parser.add_argument("--permutations", type=int, default=200, help="relabellings of the test")
    parser.add_argument("--chunk", type=int, default=0, help="sub-sample size of the chunked test")
    parser.add_argument(
        "--batch-size", type=int, default=0, help="with --jax, also the row blocks of the device"
    )
    parser.add_argument("--jax", action="store_true", help="also time the jax backend")
    args = parser.parse_args()

    x1, x2 = samples(args.n, args.dims, args.seed)
    for label, func in measurements(args, x1, x2):
        smallest, median = per_call_ms(func, args.repeats)
        print(f"{label:48s} n={args.n}: min {smallest:.2f} ms, median {median:.2f} ms")


if __name__ == "__main__":
    main()
