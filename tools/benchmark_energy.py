"""Measure the running time of the energy test.

For each size in `--n`, two samples of that many standard normal points in `--dims` dimensions
are drawn; the second one is shifted by 0.1 along every coordinate. The script times
`energy_distance`, one call of `energynd2s` with `--permutations` relabellings and one of
`energy_null` with `--law`; with `--chunk` the chunked test on sub-samples of `--chunk` points
(`--chunk-iter` draws) instead of the three. With `--jax` (or `--jax-only`) it also times the
jax backend on `--device`: the same calls, and with the test on the whole samples its
closed-form p-value, each also with `--batch-size` when it is given.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
import statistics
import sys
import time

import numpy as np

from ndtest.energy import NULL_LAWS, energy_distance, energy_null, energynd2s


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


def cpu_measurements(
    args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and call of every CPU (numpy) measurement."""
    if args.chunk > 0:
        return [
            (
                f"energynd2s chunk={args.chunk}",
                lambda: energynd2s(
                    x1,
                    x2,
                    permutations=args.permutations,
                    chunk_size=args.chunk,
                    chunk_iter=args.chunk_iter,
                ),
            )
        ]
    return [
        ("energy_distance", lambda: energy_distance(x1, x2)),
        (
            f"energynd2s permutations={args.permutations}",
            lambda: energynd2s(x1, x2, permutations=args.permutations),
        ),
        (
            f"energy_null law={args.law}",
            lambda: energy_null(x1, x2, law=args.law),
        ),
    ]


def jax_measurements(
    args: argparse.Namespace,
    x1: np.ndarray,
    x2: np.ndarray,
    energynd2s_jax: Callable[..., object],
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and call of every jax-device measurement."""
    if args.chunk > 0:
        return [
            (
                f"energynd2s_jax chunk={args.chunk}",
                lambda: energynd2s_jax(
                    x1,
                    x2,
                    permutations=args.permutations,
                    seed=0,
                    chunk_size=args.chunk,
                    chunk_iter=args.chunk_iter,
                ),
            )
        ]
    rows: list[tuple[str, Callable[[], object]]] = []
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
        if batch_size is None or args.law != "quadratic":
            rows.append(
                (
                    f"energynd2s_jax closed-form ({args.law}){suffix}",
                    lambda size=batch_size: energynd2s_jax(
                        x1, x2, permutations=None, law=args.law, batch_size=size
                    ),
                )
            )
    return rows


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the energy-test benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[1_000], help="points per sample")
    parser.add_argument("--dims", type=int, default=3, help="number of dimensions")
    parser.add_argument("--repeats", type=int, default=7, help="timed batches per measurement")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sample generation")
    parser.add_argument("--permutations", type=int, default=200, help="relabellings of the test")
    parser.add_argument("--chunk", type=int, default=0, help="sub-sample size of the chunked test")
    parser.add_argument(
        "--chunk-iter", type=int, default=10, help="sub-sample draws per chunked estimate"
    )
    parser.add_argument(
        "--law",
        choices=NULL_LAWS,
        default="three_moment",
        help="closed-form null law to time",
    )
    parser.add_argument(
        "--batch-size", type=int, default=0, help="with --jax, also the row blocks of the device"
    )
    parser.add_argument("--jax", action="store_true", help="also time the jax backend")
    parser.add_argument("--jax-only", action="store_true", help="time the jax backend only")
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default=None,
        help="jax platform to select when timing the jax backend",
    )
    args = parser.parse_args()
    if args.jax_only:
        args.jax = True
    return args


def main() -> None:
    """Run the timing for every requested sample size."""
    args = parse_args()
    energynd2s_jax = None
    if args.jax:
        if args.device is not None:
            # "gpu" leaves the choice of the GPU backend to jax: a named list of platforms
            # must all initialize, and a CUDA-only install has no ROCm plugin
            os.environ["JAX_PLATFORMS"] = "" if args.device == "gpu" else args.device
        from ndtest import energy_jax  # noqa: PLC0415 - optional dependency

        devices = energy_jax.jax.devices()
        if args.device == "gpu" and devices[0].platform == "cpu":
            sys.exit(f"--device gpu needs a GPU device; the devices of jax are {devices}")
        print(f"jax devices: {devices}", flush=True)
        energynd2s_jax = energy_jax.energynd2s_jax

    for n in args.n:
        x1, x2 = samples(n, args.dims, args.seed)
        rows = [] if args.jax_only else cpu_measurements(args, x1, x2)
        if energynd2s_jax is not None:
            rows += jax_measurements(args, x1, x2, energynd2s_jax)
        for label, func in rows:
            smallest, median = per_call_ms(func, args.repeats)
            print(
                f"{label:48s} d={args.dims} n={n}: min {smallest:.2f} ms, median {median:.2f} ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
