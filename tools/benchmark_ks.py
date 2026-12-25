"""Measure the running time of the Kolmogorov-Smirnov tests of the package.

For each size in `--n`, two samples of that many points in `--dims` dimensions are drawn,
the second of `--n2` points when it is given.
Sample 1 has independent standard normal coordinates and in sample 2 the last coordinate is
the sum of the first and standard normal noise. In two dimensions the script times one
evaluation of the statistic in one direction and one call of `ksnd2s` with its analytic
p-value (`permutations=None`); in every number of dimensions one call of `ksnd2s` that returns the statistic
alone. With `--permutations N` also one call with the permutation p-value of N relabellings,
with `--n-jobs J ...` each requested job count, and with `--jax` (or `--jax-only`) the same
calls on a jax device (`--device cpu` or `--device gpu`). With `--method M ...` every named
route of `ksnd2s` (`auto`, `kernel`, `matmul`) is timed in any number of dimensions, alone
and with the relabellings; `--generic` in two dimensions is `--method matmul`. With
`--indicator-bytes B ...` every indicator budget of B MiB is a row of its own, on the jax device and
on the matrix products of `ksnd2s`, next to `--count-entries` and `--max-block-rows`, the
other two limits of a block. With `--memory` every jax row also reports the rows of its
block, the temporaries of its compiled executable and the peak device memory of its calls,
and runs in a process of its own because the peak of a process never falls.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import os
import statistics
import subprocess
import sys
import time
from types import ModuleType
from typing import Any

import numpy as np

from ndtest.ks import ksnd2s, maxdist_wrapper

_ROUTES = {"kernel": "Fortran kernel", "matmul": "matrix products"}
_JAX_ROWS = ("statistic", "permutations")
_UNGIVEN = object()


@dataclass
class Row:
    """One timed call, with the function that reports its device memory where there is one."""

    label: str
    call: Callable[[], object]
    memory: Callable[[], str] | None = None


def samples(n: int, n2: int, dims: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two samples, arrays of shape (n, dims) and (n2, dims)."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, (n, dims))
    x2 = rng.normal(0, 1, (n2, dims))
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
    args: argparse.Namespace, name: str, call: Callable[[int, int], object], suffix: str = ""
) -> list[Row]:
    """Return the rows of the permutation p-value for every job count in `--n-jobs`."""
    counts = [1] + [j for j in args.n_jobs if j != 1]
    rows: list[Row] = []
    for jobs in counts:
        label = f"{name} permutations={args.permutations}{suffix}"
        label += "" if jobs == 1 else f" n_jobs={jobs}"
        rows.append(Row(label, lambda j=jobs: call(args.permutations, j)))
    return rows


def route_rows(
    args: argparse.Namespace,
    x1: np.ndarray,
    x2: np.ndarray,
    method: str,
    limits: dict[str, int | None],
) -> list[Row]:
    """Return the rows of one route of `ksnd2s` under one block setting: the statistic alone
    and, with `--permutations`, every job count."""
    name = "ksnd2s" if method == "auto" else f"ksnd2s, {_ROUTES[method]}"
    rows = [
        Row(
            f"{name}{block_label(limits)}",
            lambda: ksnd2s(x1, x2, permutations=0, method=method, **limits),
        )
    ]
    if args.permutations > 0:
        rows += relabelling_rows(
            args,
            name,
            lambda permutations, n_jobs: ksnd2s(
                x1,
                x2,
                permutations=permutations,
                n_jobs=n_jobs,
                backend=args.backend,
                method=method,
                **limits,
            ),
            block_label(limits),
        )
    return rows


def cpu_measurements(
    args: argparse.Namespace,
    x1: np.ndarray,
    x2: np.ndarray,
    settings: list[dict[str, int | None]],
) -> list[Row]:
    """Return every CPU (numpy/Fortran) measurement."""
    rows: list[Row] = []
    if args.dims == 2 and "auto" in args.method:
        coordinates = x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1]
        rows += [
            Row("one direction", lambda: maxdist_wrapper(*coordinates)),
            Row("ksnd2s, analytic p-value", lambda: ksnd2s(x1, x2, permutations=None)),
        ]
    for method in args.method:
        for limits in settings:
            rows += route_rows(args, x1, x2, method, limits)
    return rows


def jax_measurements(
    args: argparse.Namespace,
    x1: np.ndarray,
    x2: np.ndarray,
    ksnd2s_jax: Callable[..., object],
    *,
    limits: dict[str, int | None],
    memory: Callable[[], str] | None,
    row: str,
) -> list[Row]:
    """Return one row of `ksnd2s_jax` under one block setting: the statistic alone for `row`
    "statistic", the permutation p-value for `row` "permutations"."""
    if row == "statistic":
        # two dimensions time the statistic with its analytic p-value; elsewhere the
        # statistic alone, which the row names
        permutations = None if args.dims == 2 else 0
        return [
            Row(
                f"ksnd2s_jax{block_label(limits)}",
                lambda: ksnd2s_jax(x1, x2, permutations=permutations, **limits),
                memory,
            )
        ]
    if args.permutations <= 0:
        return []
    return [
        Row(
            f"ksnd2s_jax permutations={args.permutations}{block_label(limits)}",
            lambda: ksnd2s_jax(x1, x2, permutations=args.permutations, seed=0, **limits),
            memory,
        )
    ]


def block_label(limits: dict[str, int | None]) -> str:
    """Return the block limits of a row as the end of its label, with a leading space; an
    empty string when every limit is the default of the test function."""
    parts = []
    if "indicator_bytes" in limits:
        parts.append(f"indicator_bytes={limits['indicator_bytes'] // 2**20} MiB")
    if "count_entries" in limits:
        parts.append(f"count_entries={limits['count_entries']}")
    if "max_block_rows" in limits:
        cap = "none" if limits["max_block_rows"] is None else limits["max_block_rows"]
        parts.append(f"max_block_rows={cap}")
    return f" {' '.join(parts)}" if parts else ""


def block_settings(args: argparse.Namespace) -> list[dict[str, int | None]]:
    """Return the block limits of every setting of `--indicator-bytes`: one per budget, and the
    default setting alone without it."""
    settings = []
    for mib in args.indicator_bytes or [None]:
        limits: dict[str, int | None] = {}
        if mib is not None:
            limits["indicator_bytes"] = mib * 2**20
        if args.count_entries is not None:
            limits["count_entries"] = args.count_entries
        if args.max_block_rows is not _UNGIVEN:
            limits["max_block_rows"] = args.max_block_rows
        settings.append(limits)
    return settings


def device_memory(ks_jax: ModuleType) -> Callable[[], str]:
    """Wrap the block kernels of `ks_jax` and return the function that reports, in MiB, the
    rows of the block of the first call, the temporaries of its compiled executable and the
    peak device memory of the process. Two kernels count the orthants: `_numerators`, with
    the labels drawn on the host, runs on a CPU device and for the statistic alone, and
    `_drawn_numerators`, which draws its relabellings inside itself, on every other device;
    the executable analysed is the one that ran."""
    calls: list[tuple] = []
    kernels = {
        name: getattr(ks_jax, name)
        for name in ("_numerators", "_drawn_numerators")
        if hasattr(ks_jax, name)
    }

    def recording(name: str) -> Callable[..., object]:
        kernel = kernels[name]

        def record(*args: Any) -> object:
            arrays = tuple((a.shape, a.dtype) for a in args if hasattr(a, "shape"))
            statics = tuple(a for a in args if not hasattr(a, "shape"))
            # the shapes only: an array kept here would count in the peak of every later call
            if not calls:
                calls.append((name, arrays, statics))
            return kernel(*args)

        return record

    def report() -> str:
        name, arrays, statics = calls[0]
        block = statics[-1]
        # the peak is read before the arrays of the analysis exist
        stats = ks_jax.jax.devices()[0].memory_stats()
        peak = (
            "not reported by the device"
            if stats is None
            else f"{stats['peak_bytes_in_use'] / 2**20:.0f} MiB"
        )
        zeros = ks_jax.jnp.zeros
        executable = (
            kernels[name]
            .lower(*(zeros(shape, dtype) for shape, dtype in arrays), *statics)
            .compile()
        )
        temporaries = executable.memory_analysis().temp_size_in_bytes / 2**20
        return (
            f"block of {block} rows, XLA temporaries {temporaries:.0f} MiB, "
            f"peak device memory {peak}"
        )

    for name in kernels:
        setattr(ks_jax, name, recording(name))
    return report


def jax_row_names(args: argparse.Namespace) -> list[str]:
    """Return the names of the jax rows that the options ask for."""
    return [name for name in _JAX_ROWS if name == "statistic" or args.permutations > 0]


def run_isolated(
    args: argparse.Namespace, n: int, settings: list[dict[str, int | None]], width: int
) -> None:
    """Run every jax row of the size `n` in a process of its own."""
    for limits in settings:
        for name in jax_row_names(args):
            command = [
                sys.executable,
                __file__,
                *sys.argv[1:],
                "--n",
                str(n),
                "--jax-only",
                "--row",
                name,
                "--isolated",
                "--width",
                str(width),
            ]
            if "indicator_bytes" in limits:
                command += ["--indicator-bytes", str(limits["indicator_bytes"] // 2**20)]
            subprocess.run(command, check=True)


def load_jax(args: argparse.Namespace) -> ModuleType | None:
    """Import the jax backend when it is asked for, select its platform and return its
    module."""
    if not args.jax:
        return None
    if args.device is not None:
        # "gpu" leaves the choice of the GPU backend to jax: a named list of platforms
        # must all initialize, and a CUDA-only install has no ROCm plugin
        os.environ["JAX_PLATFORMS"] = "" if args.device == "gpu" else args.device
    from ndtest import ks_jax  # noqa: PLC0415 - jax is an optional dependency

    devices = ks_jax.jax.devices()
    if args.device == "gpu" and devices[0].platform == "cpu":
        sys.exit(f"--device gpu needs a GPU device; the devices of jax are {devices}")
    if not args.isolated:
        print(f"jax devices: {devices}", flush=True)
    return ks_jax


def measure(args: argparse.Namespace, n: int, rows: list[Row], width: int) -> None:
    """Time every row of the size `n` and print it in a label column `width` wide."""
    width = max(36, width, max((len(row.label) for row in rows), default=0))
    for row in rows:
        smallest, median = per_call_ms(row.call, args.repeats)
        sizes = f"n={n}" if args.n2 in (None, n) else f"n={n}+{args.n2}"
        text = (
            f"{row.label:{width}s} d={args.dims} {sizes}: "
            f"min {smallest:.2f} ms, median {median:.2f} ms"
        )
        if row.memory is not None:
            text += f"; {row.memory()}"
        print(text, flush=True)


def positive_int(text: str) -> int:
    """Return the positive integer in `text`."""
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def int_or_none(text: str) -> int | None:
    """Return the positive integer in `text`, or None for `none`."""
    return None if text.lower() == "none" else positive_int(text)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the Kolmogorov-Smirnov benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[10_000], help="points per sample")
    parser.add_argument("--n2", type=int, default=None, help="points of the second sample")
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
        help="in two dimensions, also the matrix products of ksnd2s",
    )
    parser.add_argument(
        "--indicator-bytes",
        type=positive_int,
        nargs="+",
        default=None,
        metavar="MIB",
        help="block budgets in MiB, each a row of its own on the jax device and on the matrix "
        "products of ksnd2s; without it each function keeps its default budget",
    )
    parser.add_argument(
        "--count-entries",
        type=positive_int,
        default=None,
        metavar="N",
        help="entries allowed in the count tensor of one block, for every timed budget",
    )
    parser.add_argument(
        "--max-block-rows",
        type=int_or_none,
        default=_UNGIVEN,
        metavar="N|none",
        help="rows allowed in one block, for every timed budget; none removes the cap",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="with --jax, report the block, the XLA temporaries and the peak device memory of "
        "every jax row, each in a process of its own",
    )
    parser.add_argument("--row", choices=_JAX_ROWS, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--width", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.method = list(dict.fromkeys(args.method))
    if args.generic:
        if args.dims != 2:
            parser.error("--generic needs --dims 2")
        if "matmul" not in args.method:
            args.method.append("matmul")
    if "kernel" in args.method and args.dims not in (1, 2, 3, 4):
        parser.error("--method kernel needs one to four dimensions")
    if args.jax_only:
        args.jax = True
    limited = (
        args.indicator_bytes is not None
        or args.count_entries is not None
        or args.max_block_rows is not _UNGIVEN
    )
    takes_kernel = not args.jax_only and ("auto" in args.method or "kernel" in args.method)
    if limited and takes_kernel:
        parser.error(
            "--indicator-bytes, --count-entries and --max-block-rows apply to the jax backend and "
            "to the matrix products of ksnd2s: give --method matmul or --jax-only"
        )
    if args.memory and not args.jax:
        parser.error("--memory reports the jax backend: add --jax or --jax-only")
    return args


def main() -> None:
    """Run the timing for every requested sample size."""
    args = parse_args()
    settings = block_settings(args)
    ks_jax = load_jax(args)
    # the peak of a process never falls: with --memory a process times one jax row
    memory = device_memory(ks_jax) if ks_jax is not None and args.memory else None

    for n in args.n:
        x1, x2 = samples(n, args.n2 or n, args.dims, args.seed)
        rows = [] if args.jax_only else cpu_measurements(args, x1, x2, settings)
        if ks_jax is not None:
            names = jax_row_names(args) if args.row is None else [args.row]
            for limits in settings:
                for name in names:
                    rows += jax_measurements(
                        args, x1, x2, ks_jax.ksnd2s_jax, limits=limits, memory=memory, row=name
                    )
        width = max(args.width, max((len(row.label) for row in rows), default=0))
        # with --memory a process times one jax row: the other ones run in a process each
        timed = rows if args.isolated or not args.memory else [r for r in rows if r.memory is None]
        measure(args, n, timed, width)
        if ks_jax is not None and args.memory and not args.isolated:
            run_isolated(args, n, settings, width)


if __name__ == "__main__":
    main()
