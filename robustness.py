"""Sensitivity of the RV-conditioned mass bound to Gaia systematics."""

import argparse
import csv
from pathlib import Path

import numpy as np

from inference import draw_orbits, quant, read_transits

# Gaia DR4 catalogue direction B -> A at the reference epoch. See ROBUSTNESS.md.
PA_A = np.deg2rad(61.31678286)


def visit_ids(days):
    """Group time-ordered transits separated by gaps of less than one day."""
    order = np.argsort(days)
    groups = np.empty(len(days), dtype=int)
    groups[order] = np.cumsum(np.r_[0, np.diff(days[order]) >= 1])
    return groups


def residual_map(design, groups, rho=0):
    """Project whitened data into orthonormal residual coordinates."""
    n, rank = design.shape
    if not 0 <= rho < 1 or n <= rank or np.linalg.matrix_rank(design) < rank:
        raise ValueError(
            "Need 0 <= rho < 1, full column rank and residual degrees of freedom"
        )
    cov = (1 - rho) * np.eye(n) + rho * (groups[:, None] == groups)
    whitening = np.linalg.solve(np.linalg.cholesky(cov), np.eye(n))
    q, _ = np.linalg.qr(whitening @ design, mode="complete")
    return q[:, rank:].T @ whitening


def scenarios(data):
    """Return maps acting on all transits, with zeros for omitted visits."""
    g = visit_ids(data.days)
    H, a = data.design, data.angle
    scan2 = np.column_stack([H, np.cos(2 * a), np.sin(2 * a)])
    scan3 = np.column_stack([H, np.cos(3 * a), np.sin(3 * a)])
    aligned = np.column_stack([H, np.cos(3 * (a - PA_A))])
    for label, design, rho in [
        ("baseline", H, 0),
        ("quadratic", data.quadratic(), 0),
        ("pair_50", H, 0.5),
        ("pair_90", H, 0.9),
        ("scan_2", scan2, 0),
        ("scan_3", scan3, 0),
        ("toward_A", aligned, 0),
        ("scan_3_pair_50", scan3, 0.5),
    ]:
        yield label, "", residual_map(design, g, rho)
    for visit in np.unique(g):
        keep = g != visit
        rows = "+".join(map(str, data.rows[~keep]))
        yield "omit_visit", rows, residual_map(H[keep], g[keep]) @ np.eye(len(g))[keep]


def likelihood(y, signal, sigma=None):
    """Likelihood relative to zero reflex, log-flat scale or fixed sigma."""
    diff = y - signal
    rss = np.einsum("ij,ij->i", diff, diff)
    if sigma is not None:
        return np.exp(((y @ y) - rss) / (2 * sigma ** 2))
    return (rss / (y @ y)) ** (-len(y) / 2)


def integrate_pairs(y, signal, project, groups, nodes=48):
    """Marginal likelihood ratios for a uniform intra-visit correlation.

    Use the *same* orthonormal contrasts for every rho. Their covariance
    I + rho * P (G - I) P.T has a fixed eigenbasis. Retain its determinant
    inside each integral, then divide by the integrated no-reflex model.
    """
    same = groups[:, None] == groups
    slope = project @ (same - np.eye(len(groups))) @ project.T
    eigenvalues, basis = np.linalg.eigh(slope)
    # The last entry is the zero-signal reference for both noise models.
    squared = np.vstack([y - signal, y]) @ basis
    squared **= 2
    total = np.zeros((2, len(squared)))
    roots, weights = np.polynomial.legendre.leggauss(nodes)
    for rho, weight in zip((roots + 1) / 2, weights / 2):
        variance = 1 + rho * eigenvalues
        rss = squared @ (1 / variance)
        factor = weight / np.sqrt(variance.prod())
        total[0] += factor * rss ** (-len(y) / 2)
        total[1] += factor * np.exp(-rss / (2 * 2.59 ** 2))
    return total[:, :-1] / total[:, -1:]


def tail_coefficients(mass, limit):
    """Dot with normalized weights to get 1 - interpolated CDF at limit."""
    order = np.argsort(mass)
    lo, hi = mass.min(), mass.max()
    if not lo < limit < hi:
        raise ValueError("Mass threshold outside the sampled range")
    k = np.searchsorted(mass[order], limit, side="right")
    left, right = mass[order[k - 1]], mass[order[k]]
    coeff = (mass > limit).astype(float)
    coeff[order[k]] = (right - limit) / (right - left)
    return coeff


def null_tail(y, signal, sin_i, coeff, n_null, seed):
    """Tail fractions for Gaussian nulls conditioned on the residual norm.

    Under no reflex and spherical residual noise, the direction is uniform.
    Compute all squared distances in blocks so each replicate uses every orbit.
    """
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((n_null, len(y)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    u = signal / np.linalg.norm(y)
    norm = 1 + np.einsum("ij,ij->i", u, u)
    totals = np.zeros((n_null, 2))
    weights = np.column_stack([sin_i, sin_i * coeff])
    for start in range(0, len(u), 8192):
        sl = slice(start, start + 8192)
        for j in range(0, n_null, 128):
            block = slice(j, j + 128)
            distances = directions[block] @ u[sl].T
            distances *= -2
            distances += norm[sl]
            np.power(distances, -len(y) / 2, out=distances)
            totals[block] += distances @ weights[sl]
    return totals[:, 1] / totals[:, 0]


def run(data, seed, output, n_null):
    draws = draw_orbits(data, seed=seed)
    mass = draws.mass()
    deg = np.rad2deg(draws.inclination)
    sin_i = np.sin(draws.inclination)
    im, ia = np.argsort(mass), np.argsort(deg)
    low = (deg > 3) & (deg < 5)
    results = []

    def record(case, omitted, df, ratios, fixed=None):
        w = ratios * sin_i
        median, upper = quant(mass, w, [0.5, 0.95], im)
        row = dict(
            seed=seed,
            model=case,
            omitted_rows=omitted,
            df=df,
            rv_ess=draws.rv_ess,
            weight_ess=w.sum() ** 2 / (w @ w),
            max_weight=w.max() / w.sum(),
            m50=median,
            m95=upper,
            fixed_m95=quant(mass, sin_i * fixed, 0.95, im) if fixed is not None else "",
            i05_deg=quant(deg, w, 0.05, ia),
            p_gt_13=w[mass > 13].sum() / w.sum(),
            mean_lr_3_5=ratios[low].mean(),
            flat_m95=quant(mass, ratios, 0.95, im),
        )
        results.append(row)
        print(seed, case, omitted, f"m95={upper:.3f}", flush=True)
        return upper

    record("rv", "", "", np.ones(len(mass)))
    for case, omitted, project in scenarios(data):
        y = project @ data.al
        signal = draws.signal @ project.T
        upper = record(
            case,
            omitted,
            len(y),
            likelihood(y, signal),
            likelihood(y, signal, sigma=2.59),
        )
        if case == "baseline":
            marginal, fixed = integrate_pairs(y, signal, project, visit_ids(data.days))
            record("pair_uniform", "", len(y), marginal, fixed)
        if case == "baseline" and n_null:
            coeff = tail_coefficients(mass, upper)
            tail = null_tail(y, signal, sin_i, coeff, n_null, seed + 10000)
            np.savetxt(
                output / f"null_{seed}.csv",
                tail,
                fmt="%.10g",
                header="p_above_observed_m95",
                comments="",
            )
            hits = np.count_nonzero(tail >= 0.05)
            print(
                f"Conditional null: {hits}/{n_null}, rank p={(1+hits)/(1+n_null):.4f}",
                flush=True,
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("robustness"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2718])
    parser.add_argument(
        "--null", type=int, default=1999, help="noise directions per seed, 0 to skip"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    data = read_transits()
    results = []
    for seed in args.seeds:
        results.extend(run(data, seed, args.output, args.null))
    with (args.output / "sensitivity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=results[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        for record in results:
            writer.writerow(
                {
                    k: f"{v:.9g}" if isinstance(v, float) else v
                    for k, v in record.items()
                }
            )


if __name__ == "__main__":
    main()
