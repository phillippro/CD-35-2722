"""Reproduce the original fit and posterior-tail figure."""

import numpy as np

from inference import draw_orbits, quant, read_transits


def main():
    data = read_transits()
    draws = draw_orbits(data, verbose=True)
    H, d, y = data.design, data.days, data.al
    inc, o = draws.inclination, draws.signal
    n, si = len(inc), np.sin(inc)
    m, m30 = draws.mass(), draws.mass(30)

    def like(H, keep, sigma=None):
        B = H[keep]
        R = np.eye(len(B)) - B @ np.linalg.pinv(B)
        ss = np.sum(((y[keep] - o[:, keep]) @ R) ** 2, axis=1)
        base = np.sum((y[keep] @ R) ** 2)
        if sigma:
            return np.exp((base - ss) / (2 * sigma ** 2))
        return (ss / base) ** (-0.5 * (len(B) - B.shape[1]))

    def report(label, L):
        w = L * si
        print(
            label,
            "i05,m50,m95,m99,M30_95,flat_i05,flat_m95,Pr>13",
            np.round(
                [
                    *quant(np.degrees(inc), w, [0.05]),
                    *quant(m, w, [0.5, 0.95, 0.99]),
                    *quant(m30, w, [0.95]),
                    *quant(np.degrees(inc), L, [0.05]),
                    *quant(m, L, [0.95]),
                    w[m > 13].sum() / w.sum(),
                ],
                5,
            ),
        )

    allrows = np.ones(len(y), bool)
    L = like(H, allrows)
    L2 = like(data.quadratic(), allrows)
    for name, l in [
        ("RV", np.ones(n)),
        ("joint", L),
        ("curve", L2),
        ("fixed", like(H, allrows, 2.59)),
        ("drop2015", like(H, d > 2000)),
    ]:
        report(name, l)
    for lo, hi in zip(
        [0.5, 1, 2, 3, 5, 10, 15, 20, 30, 60], [1, 2, 3, 5, 10, 15, 20, 30, 60, 90]
    ):
        i = (np.degrees(inc) > lo) & (np.degrees(inc) < hi)
        print(lo, hi, L[i].mean(), L2[i].mean())
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, val, grid, title in [
        (axs[0], np.degrees(inc), np.linspace(0, 32, 161), "Folded inclination (deg)"),
        (axs[1], m, np.geomspace(0.6, 25, 180), "Companion mass (Jupiter masses)"),
    ]:
        for label, weight, color in [
            ("RV + isotropic", si, "#536475"),
            ("Joint + isotropic", si * L, "#007668"),
            ("Joint + uniform angle", L, "#ba501f"),
        ]:
            idx = np.argsort(val)
            cdf = np.cumsum(weight[idx]) / weight.sum()
            yy = np.interp(grid, val[idx], cdf)
            ax.plot(
                grid,
                100 * (yy if ax == axs[0] else 1 - yy),
                label=label,
                color=color,
                lw=2,
            )
        ax.axhline(5, color="k", ls=":", lw=1)
        ax.set_xlabel(title)
        ax.set_ylim(0, 25)
        ax.grid(alpha=0.18)
    axs[1].set_xscale("log")
    axs[1].set_xticks([1, 2, 4, 8, 16], [1, 2, 4, 8, 16])
    axs[0].set_ylabel("Probability below (%)")
    axs[1].set_ylabel("Probability above (%)")
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.savefig("limits.pdf")


if __name__ == "__main__":
    main()
