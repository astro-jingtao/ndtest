"""Measure the running time of the Kolmogorov-Smirnov tests of the package.

For each size in `--n`, two samples of that many points in `--dims` dimensions are drawn.
Sample 1 has independent standard normal coordinates and in sample 2 the last coordinate is
the sum of the first and standard normal noise. In two dimensions the script times one
evaluation of the statistic in one direction and one call of `ks2d2s` with its analytic
p-value; in another number of dimensions one call of `ksnd2s` that returns the statistic
alone. With `--permutations N` also one call with the permutation p-value of N relabellings,
with `--n-jobs J ...` each requested job count, and with `--jax` (or `--jax-only`) the same
calls on a jax device (`--device cpu` or `--device gpu`). With `--method M ...` every named
route of `ksnd2s` (`auto`, `kernel`, `matmul`) is timed in any number of dimensions, alone
and with the relabellings; `--generic` in two dimensions is `--method matmul`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
import statistics
import sys
import time

import numpy as np

from ndtest.ks import ks2d2s, ksnd2s, maxdist_wrapper

_ROUTES = {"kernel": "Fortran kernel", "matmul": "matrix products"}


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
    """Return the rows of the permutation p-value for every job count in `--n-jobs`."""
    counts = [1] + [j for j in args.n_jobs if j != 1]
    rows: list[tuple[str, Callable[[], object]]] = []
    for jobs in counts:
        suffix = "" if jobs == 1 else f" n_jobs={jobs}"
        rows.append(
            (
                f"{name} permutations={args.permutations}{suffix}",
                lambda j=jobs: call(args.permutations, j),
            )
        )
    return rows


def route_rows(
    args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray, method: str
) -> list[tuple[str, Callable[[], object]]]:
    """Return the rows of one route of `ksnd2s`: the statistic alone and, with
    `--permutations`, every job count."""
    label = "ksnd2s" if method == "auto" else f"ksnd2s, {_ROUTES[method]}"
    rows = [(label, lambda: ksnd2s(x1, x2, permutations=0, method=method))]
    if args.permutations > 0:
        rows += relabelling_rows(
            args,
            label,
            lambda permutations, n_jobs: ksnd2s(
                x1,
                x2,
                permutations=permutations,
                n_jobs=n_jobs,
                backend=args.backend,
                method=method,
            ),
        )
    return rows


def cpu_measurements(
    args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and call of every CPU (numpy/Fortran) measurement."""
    rows: list[tuple[str, Callable[[], object]]] = []
    if args.dims == 2 and "auto" in args.method:
        coordinates = x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1]
        rows += [
            ("one direction", lambda: maxdist_wrapper(*coordinates)),
            ("ks2d2s", lambda: ks2d2s(*coordinates)),
        ]
        if args.permutations > 0:
            rows += relabelling_rows(
                args,
                "ks2d2s",
                lambda permutations, n_jobs: ks2d2s(
                    *coordinates,
                    permutations=permutations,
                    n_jobs=n_jobs,
                    backend=args.backend,
                ),
            )
    for method in args.method:
        # in two dimensions ks2d2s is the route that `auto` takes, timed above
        if method != "auto" or args.dims != 2:
            rows += route_rows(args, x1, x2, method)
    return rows


def jax_measurements(
    args: argparse.Namespace,
    x1: np.ndarray,
    x2: np.ndarray,
    ksnd2s_jax: Callable[..., object],
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and call of every jax-device measurement."""
    # the analytic p-value exists for two dimensions only
    alone = None if args.dims == 2 else 0
    rows: list[tuple[str, Callable[[], object]]] = [
        ("ksnd2s_jax", lambda: ksnd2s_jax(x1, x2, permutations=alone))
    ]
    if args.permutations > 0:
        rows.append(
            (
                f"ksnd2s_jax permutations={args.permutations}",
                lambda: ksnd2s_jax(x1, x2, permutations=args.permutations, seed=0),
            )
        )
    return rows


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the Kolmogorov-Smirnov benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[10_000], help="points per sample")
    parser.add_argument("--dims", type=int, default=2, help="number of dimensions")
    parser.add_argument("--repeats", type=int, default=7, help="timed batches per measurement")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sample generation")
    parser.add_argument(
        "--permutations", type=int, default=0, help="relabellings of the permutation p-value"
    )
    parser.add_argument(
        "--n-jobs", type=int, nargs="+", default=[1], help="job counts of the permutation p-value"
    )
    parser.add_argument(
        "--backend", default="threading", help="joblib backend for CPU relabellings"
    )
    parser.add_argument("--jax", action="store_true", help="also time the jax backend")
    parser.add_argument("--jax-only", action="store_true", help="time the jax backend only")
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default=None,
        help="jax platform to select when timing the jax backend",
    )
    parser.add_argument(
        "--method",
        nargs="+",
        choices=("auto", "kernel", "matmul"),
        default=["auto"],
        help="routes of ksnd2s to time, in any number of dimensions: the statistic alone and, "
        "with --permutations, every job count",
    )
    parser.add_argument(
        "--generic",
        action="store_true",
        help="in two dimensions, also the matrix products of ksnd2s without its special case",
    )
    args = parser.parse_args()
    args.method = list(dict.fromkeys(args.method))
    if args.generic:
        if args.dims != 2:
            parser.error("--generic needs --dims 2")
        if "matmul" not in args.method:
            args.method.append("matmul")
    if "kernel" in args.method and args.dims not in (2, 3, 4):
        parser.error("--method kernel needs two, three or four dimensions")
    if args.jax_only:
        args.jax = True
    return args


def main() -> None:
    """Run the timing for every requested sample size."""
    args = parse_args()
    ksnd2s_jax = None
    if args.jax:
        if args.device is not None:
            # "gpu" leaves the choice of the GPU backend to jax: a named list of platforms
            # must all initialize, and a CUDA-only install has no ROCm plugin
            os.environ["JAX_PLATFORMS"] = "" if args.device == "gpu" else args.device
        from ndtest import ks_jax  # noqa: PLC0415 - jax is an optional dependency

        devices = ks_jax.jax.devices()
        if args.device == "gpu" and devices[0].platform == "cpu":
            sys.exit(f"--device gpu needs a GPU device; the devices of jax are {devices}")
        print(f"jax devices: {devices}", flush=True)
        ksnd2s_jax = ks_jax.ksnd2s_jax

    for n in args.n:
        x1, x2 = samples(n, args.dims, args.seed)
        rows = [] if args.jax_only else cpu_measurements(args, x1, x2)
        if ksnd2s_jax is not None:
            rows += jax_measurements(args, x1, x2, ksnd2s_jax)
        width = max((len(label) for label, _ in rows), default=36)
        width = max(36, width)
        for label, func in rows:
            smallest, median = per_call_ms(func, args.repeats)
            print(
                f"{label:{width}s} d={args.dims} n={n}: min {smallest:.2f} ms, median {median:.2f} ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
