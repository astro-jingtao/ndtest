"""Measure the running time of the Kolmogorov-Smirnov tests of the package.

Two samples of `--n` points in `--dims` dimensions are drawn. Sample 1 has independent
standard normal coordinates and in sample 2 the last coordinate is the sum of the first
and standard normal noise. In two dimensions the script times one evaluation of the
statistic in one direction and one call of `ks2d2s` with its analytic p-value; in another
number of dimensions one call of `ksnd2s` that returns the statistic alone. With
`--permutations N` also one call with the permutation p-value of N relabellings, with
`--n-jobs J` the same call with J jobs, and with `--jax` the same calls on a jax device.
With `--generic` in two dimensions also the matrix products that `ksnd2s` uses in another
number of dimensions, on the same samples.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import statistics
import time

import numpy as np

from ndtest.ksnd import _product_numerators, _ranks, _split_labels, ks2d2s, ksnd2s, maxdist_wrapper


def samples(n: int, dims: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two samples, arrays of shape (n, dims)."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, (n, dims))
    x2 = rng.normal(0, 1, (n, dims))
    x2[:, -1] += x2[:, 0]
    return x1, x2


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


def relabelling_rows(
    args: argparse.Namespace, name: str, call: Callable[[int, int], object]
) -> list[tuple[str, Callable[[], object]]]:
    """Return the rows of the permutation p-value: with one job, and with `--n-jobs` jobs."""
    rows = [(f"{name} permutations={args.permutations}", lambda: call(args.permutations, 1))]
    if args.n_jobs != 1:
        label = f"{name} permutations={args.permutations} n_jobs={args.n_jobs}"
        rows.append((label, lambda: call(args.permutations, args.n_jobs)))
    return rows


def measurements(
    args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and the call of every measurement of the run."""
    if args.dims == 2:
        coordinates = x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1]
        rows = [
            ("one direction", lambda: maxdist_wrapper(*coordinates)),
            ("ks2d2s", lambda: ks2d2s(*coordinates)),
        ]
        if args.permutations > 0:
            rows += relabelling_rows(
                args,
                "ks2d2s",
                lambda permutations, n_jobs: ks2d2s(
                    *coordinates, permutations=permutations, n_jobs=n_jobs
                ),
            )
        if args.generic:
            n = len(x1)
            labels = _split_labels(n, n, args.permutations, None)
            rows.append(
                (
                    "ksnd2s, matrix products",
                    lambda: _product_numerators(
                        _ranks(x1, x2), labels.T, n, n_jobs=1, backend=None
                    ),
                )
            )
    else:
        rows = [("ksnd2s", lambda: ksnd2s(x1, x2, permutations=0))]
        if args.permutations > 0:
            rows += relabelling_rows(
                args,
                "ksnd2s",
                lambda permutations, n_jobs: ksnd2s(
                    x1, x2, permutations=permutations, n_jobs=n_jobs
                ),
            )
    if args.jax:
        from ndtest.ks_jax import ksnd2s_jax  # noqa: PLC0415 - jax is an optional dependency

        # the analytic p-value exists for two dimensions only
        alone = None if args.dims == 2 else 0
        rows.append(("ksnd2s_jax", lambda: ksnd2s_jax(x1, x2, permutations=alone)))
        if args.permutations > 0:
            rows.append(
                (
                    f"ksnd2s_jax permutations={args.permutations}",
                    lambda: ksnd2s_jax(x1, x2, permutations=args.permutations),
                )
            )
    return rows


def main() -> None:
    """Run the timing for the requested sample size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10_000, help="points per sample")
    parser.add_argument("--dims", type=int, default=2, help="number of dimensions")
    parser.add_argument("--repeats", type=int, default=7, help="timed batches per measurement")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sample generation")
    parser.add_argument(
        "--permutations", type=int, default=0, help="relabellings of the permutation p-value"
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="jobs of the permutation p-value")
    parser.add_argument("--jax", action="store_true", help="also time the jax backend")
    parser.add_argument(
        "--generic",
        action="store_true",
        help="in two dimensions, also the matrix products of ksnd2s without its special case",
    )
    args = parser.parse_args()

    x1, x2 = samples(args.n, args.dims, args.seed)
    if args.generic and args.dims != 2:
        parser.error("--generic needs --dims 2")
    for label, func in measurements(args, x1, x2):
        smallest, median = per_call_ms(func, args.repeats)
        print(f"{label:36s} n={args.n}: min {smallest:.2f} ms, median {median:.2f} ms")


if __name__ == "__main__":
    main()
