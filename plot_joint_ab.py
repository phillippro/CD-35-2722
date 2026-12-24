"""Plot the edge-on predictions from joint_ab.py."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


def main():
    folder = Path("ab_fit")
    with (folder / "geometry.csv").open() as fp:
        data = {
            (d["signal"], d["model"]): float(d["snr_median"])
            for d in csv.DictReader(fp)
        }
    ink = "#182f42"
    fig, ax = plt.subplots(figsize=(9, 5.35))
    fig.subplots_adjust(left=0.237, right=0.951, bottom=0.16, top=0.736)
    fig.text(
        0.033,
        0.92,
        "How much does A improve the search around B?",
        size=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.033,
        0.858,
        "CD−35 2722    /    16 Gaia transits of B    /    Edge-on orbits    /    Transit noise of 2.59 mas",
        size=10.8,
        color="#4f6778",
    )
    names = ["one", "two", "inner", "difference"]
    y = np.arange(4)[::-1]
    for j, (key, label, c) in enumerate(
        [
            ("B_only", "B alone", "#6585a0"),
            ("AB", "Joint A + B", "#007b72"),
            ("known_motion", "Perfectly known background motion", "#d6a65b"),
        ]
    ):
        snr = [data[k, key] for k in names]
        yy = y + (1 - j) * 0.221
        ax.barh(yy, snr, height=0.179, color=c, label=label)
        for x, v in zip(snr, yy):
            ax.text(x + 0.003, v, f"{x:.3f}", va="center", size=9.75, color=ink)
    ax.set(
        yticks=y,
        yticklabels=[
            "One-signal model",
            "Two-signal model",
            "87-day signal alone",
            "Difference between\nthe two models",
        ],
        xlim=(0, 0.25),
        ylim=(-0.49, 3.49),
    )
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel(
        "Expected signal-to-noise ratio, median over sky orientation",
        labelpad=9,
        color=ink,
        size=11,
    )
    ax.tick_params(length=0, pad=9, colors=ink, labelsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce4e9", lw=0.85)
    ax.spines[:].set_visible(False)
    fig.legend(
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.023, 0.817),
        loc="upper left",
        labelcolor=ink,
        fontsize=10.5,
        handlelength=1.35,
        handleheight=0.9,
    )
    fig.savefig(folder / "sensitivity.png", dpi=182)
    plt.close(fig)


if __name__ == "__main__":
    main()
