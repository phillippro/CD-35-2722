"""Compare the conditional mass limits from robustness.py, in Jupiter masses."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


LABELS = {
    "baseline": "Independent transits",
    "pair_uniform": "Pair correlation averaged",
    "pair_50": "Pair correlation 0.5",
    "pair_90": "Pair correlation 0.9",
    "quadratic": "Quadratic sky motion",
    "scan_2": "2nd scan harmonic",
    "scan_3": "3rd scan harmonic",
    "toward_A": "Harmonic aligned with A",
    "scan_3_pair_50": "3rd harmonic + 0.5 correlation",
}
INK, GRAY, TEAL, RUST = "#172f45", "#586b78", "#00756a", "#b45220"


def plot(folder, seed):
    with (folder / "sensitivity.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["seed"]) == seed]
    models = {r["model"]: r for r in rows if r["model"] != "omit_visit"}
    visits = {r["omitted_rows"]: r for r in rows if r["model"] == "omit_visit"}
    rv = float(models["rv"]["m95"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8))
    fig.subplots_adjust(left=0.23, right=0.965, top=0.738, bottom=0.15, wspace=0.30)
    fig.text(
        0.035,
        0.925,
        "CD−35 2722 B   /   Sensitivity of the 95% mass upper bound",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    handles = [
        Line2D(
            [], [], marker="o", ls="none", color=TEAL, label="Noise scale marginalized"
        ),
        Line2D(
            [],
            [],
            marker="D",
            ls="none",
            mfc="white",
            mec=RUST,
            mew=1.4,
            label="Noise fixed at 2.59 mas",
        ),
        Line2D([], [], ls="--", color=GRAY, lw=1.3, label=f"RV alone ({rv:.2f})"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.025, 0.898),
        frameon=False,
        ncol=3,
        fontsize=10,
        labelcolor=GRAY,
    )
    for ax, title, series in [
        (
            axes[0],
            "All 16 transits",
            [(label, models[k]) for k, label in LABELS.items()],
        ),
        (axes[1], "One visit omitted, by Gaia row", list(visits.items())),
    ]:
        ax.set_title(title, loc="left", pad=11, color=INK, fontsize=12, weight="bold")
        ax.set_yticks(np.arange(len(series)), [label for label, _ in series])
        ax.set_ylim(len(series) - 0.45, -0.55)
        ax.set_xlim(2.7, 4.9)
        ax.set_xticks(np.arange(2.8, 4.9, 0.4))
        ax.tick_params(length=0, pad=6, labelcolor=GRAY, labelsize=9.5)
        ax.grid(axis="x", color="#e0e6e9", lw=0.9)
        ax.axvline(rv, color=GRAY, lw=1.15, ls="--", zorder=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, (_, row) in enumerate(series):
            x, fixed = float(row["m95"]), float(row["fixed_m95"])
            if x > 4.9:
                ax.axhspan(i - 0.46, i + 0.46, color="#e5f4f2", zorder=0)
                ax.annotate(
                    "",
                    (4.58, i),
                    (fixed, i),
                    arrowprops=dict(arrowstyle="->", color=TEAL),
                )
                ax.text(
                    4.6,
                    i,
                    f"{x:.2f}",
                    color=TEAL,
                    va="center",
                    weight="bold",
                    fontsize=9,
                )
            else:
                ax.plot([x, fixed], [i, i], color="#a7b7bf", lw=1.7)
                ax.plot(x, i, "o", color=TEAL, ms=7, zorder=3)
            ax.plot(fixed, i, "D", mfc="white", mec=RUST, mew=1.4, ms=5, zorder=4)
        ax.set_xlabel(
            "Upper bound (Jupiter masses)", color=INK, fontsize=10, labelpad=7
        )
    fig.text(
        0.035,
        0.023,
        f"Isotropic orientations   /   37 Jupiter-mass host   /   Seed {seed}   /   "
        "Rows start at zero. The arrow marks a value beyond the axis.",
        fontsize=9,
        color=GRAY,
    )
    fig.savefig(folder / f"sensitivity_{seed}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", default=Path("robustness"), type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    plot(args.folder, args.seed)
