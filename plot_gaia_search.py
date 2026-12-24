"""Show the Gaia periodogram and its search-wide noise calibration."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f


def score(power):
    # Six residual degrees of freedom after the baseline circular fit.
    return -f.logsf(1.5 * power / (1 - power), 4, 6) / np.log(10)


def plot(folder):
    with np.load(folder / "baseline.npz") as data:
        period = 1 / data["freq"]
        values = score(data["power"])
        noise = score(data["null_maxima"].max(0))
    k = values.argmax()
    best = values[k]
    threshold = np.sort(noise)[-((len(noise) + 1) // 100)]
    fap = (1 + np.count_nonzero(noise >= best)) / (len(noise) + 1)
    # Preserve narrow peaks when plotting dense short-period sampling.
    bins = np.geomspace(period.min(), period.max(), 701)
    idx = np.searchsorted(bins[1:-1], period)
    envelope = np.full(len(bins) - 1, np.nan)
    np.fmax.at(envelope, idx, values)
    centers = np.sqrt(bins[1:] * bins[:-1])

    ink, grey, sea, orange = "#142f46", "#536979", "#00766d", "#b0481a"
    fig, (ax, dist) = plt.subplots(
        1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [1.5, 1]}
    )
    fig.subplots_adjust(left=0.073, right=0.965, top=0.747, bottom=0.21, wspace=0.25)
    fig.text(
        0.035,
        0.912,
        "CD−35 2722 B    /    Gaia-only orbit search",
        color=ink,
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.035,
        0.85,
        f"Noise produced a peak at least this strong in {100*fap:.0f}% of searches.",
        color=grey,
        fontsize=11.5,
    )
    for panel in (ax, dist):
        panel.tick_params(length=0, pad=6, labelcolor=grey, labelsize=9)
        for spine in panel.spines.values():
            spine.set_visible(False)
        panel.grid(axis="y", color="#e4eaee", lw=0.9)
        panel.set_axisbelow(True)
    ax.set_title(
        "Strongest score by period",
        loc="left",
        color=ink,
        fontsize=11,
        weight="bold",
        pad=9,
    )
    ax.vlines(centers, 0, envelope, color=sea, lw=0.95)
    ax.axhline(threshold, ls="--", color=grey, lw=1.15)
    ax.set(xscale="log", xlim=(0.21, 2100), ylim=(0, 7.9))
    ax.set_xticks([0.25, 1, 10, 100, 1000], ["0.25", "1", "10", "100", "1,000"])
    ax.text(
        0.28,
        threshold + 0.26,
        "1% threshold across the full search",
        color=grey,
        fontsize=9,
    )
    ax.plot(period[k], best, "o", color=orange, ms=6)
    ax.text(
        period[k] * 1.25,
        best + 0.18,
        f"{period[k]:.3f} days",
        color=orange,
        fontsize=10,
        weight="bold",
    )
    ax.set_xlabel("Trial period (days)", color=ink, labelpad=7)
    ax.set_ylabel("Score  (−log₁₀ local p)", color=ink, labelpad=7)
    dist.set_title(
        "Maximum score in noise alone",
        loc="left",
        color=ink,
        fontsize=11,
        weight="bold",
        pad=9,
    )
    left = np.floor((noise.min() - best) / 0.12)
    right = np.ceil((noise.max() - best) / 0.12)
    edges = best + np.arange(left, right + 1) * 0.12
    hist, edges = np.histogram(noise, bins=edges)
    dist.bar(
        edges[:-1],
        hist,
        width=0.114,
        align="edge",
        color=np.where(edges[:-1] >= best, sea, "#c3d2dc"),
    )
    dist.axvline(best, lw=1.6, color=orange)
    dist.text(
        best + 0.15,
        hist.max() * 1.05,
        "Observed",
        color=orange,
        fontsize=9,
        weight="bold",
    )
    dist.set_xlim(2.55, max(9, noise.max() + 0.2))
    dist.set_ylim(0, hist.max() * 1.2)
    dist.set_xlabel("Maximum score", color=ink, labelpad=7)
    dist.set_ylabel("Simulations", color=ink, labelpad=7)
    fig.text(
        0.035,
        0.038,
        "16 transits   /   Circular orbits   /   700 logarithmic period bins shown   /   "
        f"{len(noise):,} noise simulations with the same observing times and scan angles",
        color=grey,
        fontsize=9,
    )
    fig.savefig(folder / "search.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("gaia_only"))
    plot(parser.parse_args().folder)
