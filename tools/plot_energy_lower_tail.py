"""Plot lower-tail PDFs of the closed-form energy null laws against permutations.

Generates the figure embedded in ``docs/energy_theory.md`` showing why the
``rank_one`` and ``three_moment`` laws cannot serve the lower tail (so ``p_lower``
is None under them): both have hard left support boundaries strictly to the
right of the quadratic form's lower endpoint, leaving 1%--11% of the
permutation null in a zero-density region regardless of whether ``d_eff < 2``
(density diverges at the boundary) or ``d_eff > 2`` (density vanishes at the
boundary).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chi2

from ndtest.energy import (
    _GL_NODES,
    _GL_WEIGHTS,
    _centered_distances,
    _null_moments_from_sums,
    _permuted_energy_stats,
    _qf_mu,
    energy_null,
)

# Fixed label -> color binding (WCAG >= 4.7 against white, pairwise CIEDE2000 >= 21).
SERIES_COLORS: dict[str, str] = {
    "Permutation null": "#6B7280",
    "Quadratic law": "#004488",
    "Three-moment law": "#C84B00",
    "Rank-one law": "#882255",
}


class PanelData(NamedTuple):
    """Computed permutation draws and spectral parameters for one design."""

    label: str
    z_perm: np.ndarray
    mu: np.ndarray
    skew: float
    d_eff: float
    z_lim: tuple[float, float]


def _color(name: str) -> str:
    """Return the bound hex color for `name`; raises KeyError on unknown names."""
    return SERIES_COLORS[name]


def _ridge_samples(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw two 2-D ridge samples matching the calibration table in docs/energy_theory.md."""

    def draw() -> np.ndarray:
        x = rng.uniform(0.1, 10.0, n)
        y = 10.0 ** (1.3 * np.log10(x) + 0.1 + rng.normal(0.0, 0.2, n))
        return np.column_stack([x, y])

    return draw(), draw()


def _gaussian_samples(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw two 2-D isotropic standard normal samples."""
    return rng.normal(size=(n, 2)), rng.normal(size=(n, 2))


def _qf_pdf(z_grid: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Probability density of ``Q = sum_j mu_j (Z_j^2 - 1)`` via Fourier inversion.

    Differentiating Imhof's CDF gives ``f_Q(z) = (1/pi) int_0^inf cos(theta(t, z)) / rho(t) dt``
    with ``theta(t, z) = 0.5 sum_j arctan(2 t mu_j) - t (z + sum_j mu_j)`` and
    ``log rho(t) = 0.25 sum_j log(1 + 4 t^2 mu_j^2)``.
    """
    mu = np.asarray(mu, dtype=np.float64)
    mu = mu[mu > 0]
    s = float(mu.sum())
    lo, hi = 1e-6, 1e6
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if math.exp(-0.25 * float(np.log1p(4.0 * mid**2 * mu**2).sum())) < 1e-13:
            hi = mid
        else:
            lo = mid
    max_omega = max(float(np.max(np.abs(z_grid + s))), 1.0)
    panel = math.pi / max_omega
    n_panels = max(16, math.ceil(hi * 1.2 / panel))
    edges = np.arange(n_panels + 1) * panel
    mids = 0.5 * (edges[1:] + edges[:-1])
    t = (mids[:, None] + 0.5 * panel * _GL_NODES[None, :]).ravel()
    w = np.tile(0.5 * panel * _GL_WEIGHTS, n_panels)

    # Evaluate the z-independent characteristic-function magnitude and phase in chunks.
    n_t = t.size
    chunk = max(1, int(2e7 // max(1, mu.size)))
    half_atan = np.empty(n_t, dtype=np.float64)
    inv_rho = np.empty(n_t, dtype=np.float64)
    for start in range(0, n_t, chunk):
        end = min(start + chunk, n_t)
        arg = 2.0 * t[start:end, None] * mu[None, :]
        half_atan[start:end] = 0.5 * np.arctan(arg).sum(axis=1)
        inv_rho[start:end] = np.exp(-0.25 * np.log1p(arg**2).sum(axis=1))

    pdf = np.zeros_like(z_grid, dtype=np.float64)
    inside = z_grid > -s
    z_in = z_grid[inside]
    z_chunk = 128
    w_rho = w * inv_rho
    for start in range(0, z_in.size, z_chunk):
        end = min(start + z_chunk, z_in.size)
        phase = half_atan[:, None] - t[:, None] * (z_in[None, start:end] + s)
        vals = (w_rho @ np.cos(phase)) / math.pi
        idx = np.flatnonzero(inside)[start:end]
        pdf[idx] = np.maximum(vals, 0.0)
    return pdf


def _rank_one_pdf(z_grid: np.ndarray) -> np.ndarray:
    """Density of the rank-one law: ``1 + sqrt(2) z ~ chi2_1`` (NaN outside support)."""
    x = 1.0 + math.sqrt(2.0) * z_grid
    out = np.full_like(z_grid, np.nan, dtype=np.float64)
    mask = x > 0.0
    out[mask] = math.sqrt(2.0) * chi2.pdf(x[mask], 1.0)
    return out


def _three_moment_pdf(z_grid: np.ndarray, d_eff: float) -> np.ndarray:
    """Density of the three-moment law: ``d + sqrt(2 d) z ~ chi2_d`` (NaN outside support)."""
    scale = math.sqrt(2.0 * d_eff)
    x = d_eff + scale * z_grid
    out = np.full_like(z_grid, np.nan, dtype=np.float64)
    mask = x > 0.0
    out[mask] = scale * chi2.pdf(x[mask], d_eff)
    return out


def _compute_panel(
    label: str,
    x1: np.ndarray,
    x2: np.ndarray,
    *,
    permutations: int,
    rng: np.random.Generator,
    z_lim: tuple[float, float],
) -> PanelData:
    """Compute standardized permutation null draws and exact spectral parameters."""
    z = np.concatenate([x1, x2], axis=0)
    d = cdist(z, z)
    centered = _centered_distances(d)
    mean, sd = _null_moments_from_sums(
        float(np.trace(centered)),
        float(np.sum(centered**2)),
        float(np.sum(np.diag(centered) ** 2)),
        len(x1),
        len(z),
    )
    stats = _permuted_energy_stats(d, len(x1), permutations, rng)
    z_perm = (stats - mean) / sd
    null = energy_null(x1, x2, law="quadratic")
    s2 = float(np.sum(centered**2))
    spectrum = np.linalg.eigvalsh(centered)[::-1]
    mu = _qf_mu(spectrum, s2)
    return PanelData(
        label=label,
        z_perm=z_perm,
        mu=mu,
        skew=float(null.skew),
        d_eff=float(null.d_eff),
        z_lim=z_lim,
    )


def _plot_column(
    ax_lin: plt.Axes,
    ax_log: plt.Axes,
    panel: PanelData,
    *,
    n_bins: int = 80,
) -> dict[str, np.ndarray]:
    """Plot linear (top) and log-y (bottom) PDF comparison for one design."""
    z_lo, z_hi = panel.z_lim
    # Range-corrected histogram: bins tile the visible lower-tail/bulk window while the
    # normalization keeps all permutation draws (including off-extent upper-tail draws).
    edges = np.linspace(z_lo, z_hi, n_bins + 1)
    counts, _ = np.histogram(panel.z_perm, bins=edges)
    hist_density = counts / (panel.z_perm.size * (edges[1] - edges[0]))

    z_grid = np.linspace(z_lo, z_hi, 1200)
    z_r1_edge = -1.0 / math.sqrt(2.0)
    z_tm_edge = -math.sqrt(panel.d_eff / 2.0)
    # Cluster extra points right next to each chi-square left support boundary so the curve
    # resolves both the d < 2 blow-up and the d > 2 drop to zero cleanly.
    z_tm_grid = np.sort(np.concatenate([z_grid, z_tm_edge + np.geomspace(1e-8, 2e-2, 80)]))
    z_tm_grid = z_tm_grid[(z_tm_grid >= z_lo) & (z_tm_grid <= z_hi)]
    z_r1_grid = np.sort(np.concatenate([z_grid, z_r1_edge + np.geomspace(1e-8, 2e-2, 60)]))
    z_r1_grid = z_r1_grid[(z_r1_grid >= z_lo) & (z_r1_grid <= z_hi)]

    pdf_qf = _qf_pdf(z_grid, panel.mu)
    pdf_tm = _three_moment_pdf(z_tm_grid, panel.d_eff)
    pdf_r1 = _rank_one_pdf(z_r1_grid)

    c_perm = _color("Permutation null")
    c_qf = _color("Quadratic law")
    c_tm = _color("Three-moment law")
    c_r1 = _color("Rank-one law")
    perm_fill = (*mpl.colors.to_rgb(c_perm), 0.22)

    for ax, is_log in ((ax_lin, False), (ax_log, True)):
        ax.stairs(
            hist_density,
            edges,
            fill=True,
            facecolor=perm_fill,
            edgecolor=c_perm,
            linewidth=1.1,
            label="Permutation null",
            zorder=2,
        )
        qf_plot = np.where(pdf_qf > 0.0, pdf_qf, np.nan) if is_log else pdf_qf
        ax.plot(
            z_grid,
            qf_plot,
            color=c_qf,
            linewidth=2.2,
            linestyle="-",
            label="Quadratic law",
            zorder=5,
        )
        ax.plot(
            z_tm_grid,
            pdf_tm,
            color=c_tm,
            linewidth=1.9,
            linestyle="--",
            label="Three-moment law",
            zorder=4,
        )
        ax.plot(
            z_r1_grid,
            pdf_r1,
            color=c_r1,
            linewidth=1.9,
            linestyle=":",
            label="Rank-one law",
            zorder=3,
        )
        # Thin vertical markers at the hard left support boundaries of the two chi-square laws.
        ax.axvline(z_tm_edge, color=c_tm, linewidth=0.9, linestyle="--", alpha=0.55, zorder=2)
        ax.axvline(z_r1_edge, color=c_r1, linewidth=0.9, linestyle=":", alpha=0.55, zorder=2)
        ax.set_xlim(z_lo, z_hi)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="major", alpha=0.2, linewidth=0.6)

    # Top row: linear scale clipped at 1.35 so the d < 2 singularity at the chi-square left edge
    # does not compress the bulk and lower tail.
    ax_lin.set_ylim(0.0, 1.35)
    regime = "< 2" if panel.d_eff < 2.0 else "> 2"
    ax_lin.set_title(f"{panel.label} ($d_{{\\mathrm{{eff}}}} = {panel.d_eff:.2f} {regime}$)", pad=8)

    # Bottom row: log scale spans ~4 decades (3e-4 to 3) to resolve the lower tail down to 1e-4.
    ax_log.set_yscale("log")
    ax_log.set_ylim(3e-4, 3.0)
    ax_log.set_xlabel("Standardized statistic $z$")

    return {
        "z_grid": z_grid,
        "pdf_qf": pdf_qf,
        "pdf_tm": pdf_tm,
        "pdf_r1": pdf_r1,
        "edges": edges,
        "hist_density": hist_density,
    }


def build_figure(
    panels: list[PanelData],
) -> tuple[plt.Figure, list[dict[str, np.ndarray]]]:
    """Build the 2x2 lower-tail PDF comparison figure and return ``(fig, plotted_data)``."""
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11.5,
            "svg.fonttype": "path",
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.0, 6.8),
        sharex="col",
        sharey="row",
        gridspec_kw={"hspace": 0.14, "wspace": 0.10},
    )
    plotted = [_plot_column(axes[0, col], axes[1, col], panel) for col, panel in enumerate(panels)]
    axes[0, 0].set_ylabel("Probability density $f(z)$")
    axes[1, 0].set_ylabel("Probability density $f(z)$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.875, bottom=0.10)
    return fig, plotted


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/figures/energy_lower_tail_pdf.svg"),
        help="output path for the vector figure",
    )
    parser.add_argument("--n", type=int, default=400, help="points per sample")
    parser.add_argument(
        "--permutations",
        type=int,
        default=500_000,
        help="random relabellings for the empirical permutation histogram",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for samples and permutations")
    return parser.parse_args()


def main() -> None:
    """Compute the two calibration panels and save the lower-tail PDF comparison figure."""
    args = parse_args()
    rng_samples = np.random.default_rng(args.seed)
    ridge_x1, ridge_x2 = _ridge_samples(args.n, rng_samples)
    gauss_x1, gauss_x2 = _gaussian_samples(args.n, rng_samples)

    rng_perm = np.random.default_rng(args.seed + 1)
    panels = [
        _compute_panel(
            "2-D ridge",
            ridge_x1,
            ridge_x2,
            permutations=args.permutations,
            rng=rng_perm,
            z_lim=(-1.30, 2.0),
        ),
        _compute_panel(
            "2-D isotropic Gaussian",
            gauss_x1,
            gauss_x2,
            permutations=args.permutations,
            rng=rng_perm,
            z_lim=(-1.65, 2.0),
        ),
    ]
    for p in panels:
        z_tm = -math.sqrt(p.d_eff / 2.0)
        z_r1 = -1.0 / math.sqrt(2.0)
        print(
            f"{p.label:24s}: d_eff={p.d_eff:.2f}, skew={p.skew:.2f}, "
            f"-sum(mu)={-p.mu.sum():.2f}, z_tm={z_tm:.2f} "
            f"(perm mass below={np.mean(p.z_perm < z_tm):.4f}), "
            f"z_r1={z_r1:.2f} (perm mass below={np.mean(p.z_perm < z_r1):.4f})"
        )

    fig, _ = build_figure(panels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Vector SVG renders natively inline in GitHub Markdown (docs/energy_theory.md).
    fig.savefig(args.output, dpi=400)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
