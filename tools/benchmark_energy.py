"""Measure the running time of the energy test.

For each size in `--n`, two samples of that many standard normal points in `--dims` dimensions
are drawn; the second one is shifted by 0.1 along every coordinate. The script times
`energy_distance`, one call of `energynd2s` with `--permutations` relabellings and one of
`energy_null` with `--law`; with `--chunk` the chunked test on sub-samples of `--chunk` points
(`--chunk-iter` draws) instead of the three. With `--batch-size N ...` every size is a row of
its own next to the default, for `energynd2s` and `energy_null` (the latter under every law but
the quadratic one, which needs the whole matrix). With `--jax` (or `--jax-only`) it also times
the jax backend on `--device`: `energy_distance_jax`, then the same calls with `energynd2s_jax`
and `energy_null_jax`; with
`--chunk-n-jobs J ...` every job count is a row of its own for the CPU chunked test, run by the
joblib backend `--chunk-backend`. With `--block-bytes B ...` every budget of B MiB is a row of its own for `energynd2s` in
whole-sample mode (its `block_bytes`) and for `energynd2s_jax` in chunked mode (its
`chunk_block_bytes`); `--work-cap` and
`--inversion-bytes MIB ...` adjust the quadratic-law Imhof inversion when `--law quadratic` is
timed, every inversion budget a row of its own. With `--memory` every CPU row also reports the
peak resident memory of its calls and runs in a process of its own, because the peak of a
process never falls.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
import resource
import statistics
import subprocess
import sys
import time

import numpy as np

from ndtest.energy import NULL_LAWS, energy_distance, energy_null, energynd2s

_UNGIVEN = object()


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


def quadratic_budgets(args: argparse.Namespace) -> list[tuple[dict[str, int | None], str]]:
    """Return the quadratic-law budget kwargs and label suffix of every setting of the CLI:
    one per `--inversion-bytes` value when it is given, the default setting alone without
    it; each carries `--work-cap` when it is given."""
    cap = "none" if args.work_cap is None else str(args.work_cap)
    settings = []
    for mib in args.inversion_bytes or [None]:
        kwargs: dict[str, int | None] = {}
        if args.work_cap is not _UNGIVEN:
            kwargs["work_cap"] = args.work_cap
        if mib is not None:
            kwargs["inversion_bytes"] = mib * 2**20
        parts = []
        if args.work_cap is not _UNGIVEN:
            parts.append(f"work_cap={cap}")
        if mib is not None:
            parts.append(f"inversion_bytes={mib} MiB")
        settings.append((kwargs, f" {' '.join(parts)}" if parts else ""))
    return settings


def cpu_measurements(
    args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and call of every CPU (numpy) measurement."""
    if args.chunk > 0:
        rows = []
        for jobs in [1] + [j for j in args.chunk_n_jobs if j != 1]:
            suffix = "" if jobs == 1 else f" chunk_n_jobs={jobs}"
            jobs_kwargs = {} if jobs == 1 else {"chunk_backend": args.chunk_backend}
            rows.append(
                (
                    f"energynd2s chunk={args.chunk}{suffix}",
                    lambda j=jobs, kw=jobs_kwargs: energynd2s(
                        x1,
                        x2,
                        permutations=args.permutations,
                        chunk_size=args.chunk,
                        chunk_iter=args.chunk_iter,
                        chunk_n_jobs=j,
                        **kw,
                    ),
                )
            )
        return rows
    rows: list[tuple[str, Callable[[], object]]] = [
        ("energy_distance", lambda: energy_distance(x1, x2))
    ]
    for batch_size in [None] if not args.batch_size else [None, *args.batch_size]:
        suffix = "" if batch_size is None else f" batch_size={batch_size}"
        for mib in args.block_bytes or [None]:
            kwargs = {} if mib is None else {"block_bytes": mib * 2**20}
            block_suffix = "" if mib is None else f" block_bytes={mib} MiB"
            rows.append(
                (
                    f"energynd2s permutations={args.permutations}{suffix}{block_suffix}",
                    lambda size=batch_size, kw=kwargs: energynd2s(
                        x1, x2, permutations=args.permutations, batch_size=size, **kw
                    ),
                )
            )
    for qf_kwargs, qf_suffix in quadratic_budgets(args):
        for batch_size in [None] if not args.batch_size else [None, *args.batch_size]:
            if batch_size is not None and args.law == "quadratic":
                # the quadratic law needs the whole centered matrix: it takes no batch_size
                continue
            suffix = "" if batch_size is None else f" batch_size={batch_size}"
            rows.append(
                (
                    f"energy_null law={args.law}{qf_suffix}{suffix}",
                    lambda kw=qf_kwargs, size=batch_size: energy_null(
                        x1, x2, law=args.law, batch_size=size, **kw
                    ),
                )
            )
    return rows


def jax_measurements(
    args: argparse.Namespace,
    x1: np.ndarray,
    x2: np.ndarray,
    *,
    energy_distance_jax: Callable[..., object],
    energy_null_jax: Callable[..., object],
    energynd2s_jax: Callable[..., object],
) -> list[tuple[str, Callable[[], object]]]:
    """Return the label and call of every jax-device measurement."""
    if args.chunk > 0:
        rows: list[tuple[str, Callable[[], object]]] = []
        for mib in args.block_bytes or [None]:
            kwargs = {} if mib is None else {"chunk_block_bytes": mib * 2**20}
            suffix = "" if mib is None else f" chunk_block_bytes={mib} MiB"
            rows.append(
                (
                    f"energynd2s_jax chunk={args.chunk}{suffix}",
                    lambda kw=kwargs: energynd2s_jax(
                        x1,
                        x2,
                        permutations=args.permutations,
                        seed=0,
                        chunk_size=args.chunk,
                        chunk_iter=args.chunk_iter,
                        **kw,
                    ),
                )
            )
        return rows
    rows = [
        # float() reads the statistic back: the call is timed to its completion
        ("energy_distance_jax", lambda: float(energy_distance_jax(x1, x2)))
    ]
    for qf_kwargs, qf_suffix in quadratic_budgets(args):
        blocked = [None] if not args.batch_size else [None, *args.batch_size]
        for batch_size in blocked:
            suffix = "" if batch_size is None else f" batch_size={batch_size}"
            if batch_size is None:
                rows.append(
                    (
                        f"energynd2s_jax permutations={args.permutations}{suffix}",
                        lambda: energynd2s_jax(x1, x2, permutations=args.permutations, seed=0),
                    )
                )
            else:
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
                        f"energynd2s_jax closed-form ({args.law}){suffix}{qf_suffix}",
                        lambda size=batch_size, kw=qf_kwargs: energynd2s_jax(
                            x1, x2, permutations=None, law=args.law, batch_size=size, **kw
                        ),
                    )
                )
                rows.append(
                    (
                        f"energy_null_jax law={args.law}{suffix}{qf_suffix}",
                        lambda size=batch_size, kw=qf_kwargs: energy_null_jax(
                            x1, x2, law=args.law, batch_size=size, **kw
                        ),
                    )
                )
    return rows


def positive_int(text: str) -> int:
    """Return the positive integer in `text`."""
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def int_or_none(text: str) -> int | None:
    """Return the positive integer in `text`, or None for `none`."""
    return None if text.lower() == "none" else positive_int(text)


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject incompatible CLI budget and mode combinations."""
    if args.batch_size is not None and args.chunk > 0:
        parser.error("--batch-size walks the pooled distance matrix: leave it out with --chunk")
    if args.memory and args.jax_only:
        parser.error("--memory reports the CPU rows: leave out --jax-only")
    if args.chunk == 0 and (
        any(j != 1 for j in args.chunk_n_jobs) or args.chunk_backend != "threading"
    ):
        parser.error("--chunk-n-jobs and --chunk-backend need --chunk")
    if args.block_bytes is not None:
        if args.chunk > 0 and not args.jax:
            parser.error(
                "--block-bytes in chunked mode applies to energynd2s_jax only: add --jax or "
                "--jax-only"
            )
        if args.chunk == 0 and args.jax_only:
            parser.error(
                "--block-bytes in whole-sample mode applies to energynd2s (CPU) only; use "
                "--batch-size for the pooled distance matrix"
            )
    if (args.work_cap is not _UNGIVEN or args.inversion_bytes is not None) and (
        args.chunk > 0 or args.law != "quadratic"
    ):
        parser.error(
            "--work-cap and --inversion-bytes apply to closed-form --law quadratic without --chunk"
        )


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
        "--chunk-n-jobs",
        type=int,
        nargs="+",
        default=[1],
        help="job counts of the CPU chunked test, each a row of its own (the jax chunked test "
        "takes none)",
    )
    parser.add_argument(
        "--chunk-backend",
        default="threading",
        help="joblib backend of the CPU chunked rows with more than one job",
    )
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
        "--batch-size",
        type=positive_int,
        nargs="+",
        default=None,
        metavar="N",
        help="row-block sizes of the pooled distance matrix, each a row of its own on the CPU "
        "whole-sample test and energy_null, and on the jax backend",
    )
    parser.add_argument(
        "--block-bytes",
        type=positive_int,
        nargs="+",
        default=None,
        metavar="MIB",
        help="relabelling block budgets in MiB, each a row of its own (block_bytes of the CPU "
        "whole-sample test or chunk_block_bytes of the jax chunked test)",
    )
    parser.add_argument(
        "--work-cap",
        type=int_or_none,
        default=_UNGIVEN,
        metavar="N|none",
        help="work cap for Imhof inversion under --law quadratic; none removes the cap",
    )
    parser.add_argument(
        "--inversion-bytes",
        type=positive_int,
        nargs="+",
        default=None,
        metavar="MIB",
        help="chunk byte budgets in MiB for Imhof inversion under --law quadratic, each a row "
        "of its own",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="report the peak resident memory of every CPU row, each in a process of its own",
    )
    parser.add_argument("--row", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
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
    _validate_args(parser, args)
    return args


def run_row(args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray, index: int) -> None:
    """Time one CPU row of the size at hand in this process and print its line with the peak
    resident memory of the process, in MiB."""
    label, func = cpu_measurements(args, x1, x2)[index]
    smallest, median = per_call_ms(func, args.repeats)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kibibytes everywhere else
    peak = peak / 2**20 if sys.platform == "darwin" else peak / 2**10
    print(
        f"{label:{48}s} d={args.dims} n={len(x1)}: min {smallest:.2f} ms, "
        f"median {median:.2f} ms; peak RSS {peak:.0f} MiB",
        flush=True,
    )


def run_isolated(args: argparse.Namespace, x1: np.ndarray, x2: np.ndarray) -> None:
    """Run every CPU row of the size at hand in a process of its own."""
    for index in range(len(cpu_measurements(args, x1, x2))):
        subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--row", str(index), "--isolated"],
            check=True,
        )


def main() -> None:
    """Run the timing for every requested sample size."""
    args = parse_args()
    jax_tests: dict[str, Callable[..., object]] | None = None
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
        jax_tests = {
            "energy_distance_jax": energy_jax.energy_distance_jax,
            "energy_null_jax": energy_jax.energy_null_jax,
            "energynd2s_jax": energy_jax.energynd2s_jax,
        }

    for n in args.n:
        x1, x2 = samples(n, args.dims, args.seed)
        if args.row is not None:
            run_row(args, x1, x2, args.row)
            continue
        rows = [] if args.jax_only else cpu_measurements(args, x1, x2)
        if args.memory and rows and not args.isolated:
            run_isolated(args, x1, x2)
            rows = []
        if jax_tests is not None:
            rows += jax_measurements(args, x1, x2, **jax_tests)
        width = max(48, max((len(label) for label, _ in rows), default=0))
        for label, func in rows:
            smallest, median = per_call_ms(func, args.repeats)
            print(
                f"{label:{width}s} d={args.dims} n={n}: min {smallest:.2f} ms, median {median:.2f} ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
