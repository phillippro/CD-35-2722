"""Joint Gaia epoch fit to CD-35 2722 A and B and B-only orbit tests."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io.votable import parse
from scipy.special import logsumexp, ndtr
from scipy.stats import f

from bound_ab import bound_check
from compare_hoy import orientations, read_orbits, template
from fetch import A_ID, B_ID
from gaia_search import grid, orbit_columns, save_csv, scan
from inference import read_transits
from robustness import likelihood, visit_ids

MA, MB = (
    0.40,
    37 / 1047.35,
)  # solar masses, only the ratio enters the free-curvature fit


def load_pair():
    data = []
    points = []
    for label, sid in zip("AB", (A_ID, B_ID)):
        path = Path(label + "_epoch.xml")
        p = {
            item.name: str(item.value)
            for item in parse(str(path)).get_first_table().params
        }
        if p["source_id"] != sid or p["release"] != "Gaia DR4":
            raise ValueError(f"Wrong Gaia source or release in {path}")
        points.append([float(p["ra0"]), float(p["dec0"])])
        data.append(read_transits(path))
    east, north = np.diff(points, axis=0)[0] * 3.6e6
    east *= np.cos(np.deg2rad(np.mean(points, axis=0)[1]))
    return data[0], data[1], np.array([east, north])


def matches(a, b):
    """Unique pairs by weighted TCB time, with nearly parallel scans."""
    gap = (b.days[:, None] - a.days) * 86400
    j = np.argmin(abs(gap), axis=1)
    dt = gap[np.arange(len(j)), j]
    angle = np.rad2deg(np.angle(np.exp(1j * (b.angle - a.angle[j]))))
    if max(abs(dt)) > 10 or max(abs(angle)) > 0.01 or len(np.unique(j)) != len(j):
        raise ValueError("Missing or ambiguous scan matches")
    return j, dt, angle


def time(data):
    return (data.days - 2739.875) / 365.25


def radial(data, direction):
    return 0.5 * time(data) ** 2 * (data.design[:, :2] @ direction)


def design(a, b, sep, ma=MA, mb=MB, curvature="radial", scan3=False):
    """Barycentre and relative state, shared parallax, two independent colours.

    Relative position means B minus A. Both local positions are corrections
    about the catalogue tangent points. The radial coefficient is the signed
    magnitude of A's acceleration towards B, in mas/year^2.
    """
    blocks = []
    for data, is_b in [(a, False), (b, True)]:
        f = ma / (ma + mb) if is_b else -mb / (ma + mb)
        H = data.design
        cols = [H[:, :4], f * H[:, :4], H[:, 4], (not is_b) * H[:, 5], is_b * H[:, 5]]
        factor = -ma / mb if is_b else 1.0
        if curvature == "radial":
            cols.append(factor * radial(data, sep / np.linalg.norm(sep)))
        elif curvature == "free":
            cols.append(factor * 0.5 * time(data)[:, None] ** 2 * H[:, :2])
        elif curvature != "linear":
            raise ValueError("Unknown curvature mode")
        if scan3:
            cols.extend([is_b * np.sin(3 * data.angle), is_b * np.cos(3 * data.angle)])
        blocks.append(np.column_stack(cols))
    return np.vstack(blocks)


def rms_fit(H, y):
    beta, res, rank, _ = np.linalg.lstsq(H, y, rcond=None)
    if rank < H.shape[1]:
        raise ValueError("Singular astrometric design")
    return np.sqrt(res[0] / (len(y) - rank))


@dataclass
class Fit:
    y: np.ndarray
    project: np.ndarray
    beta: np.ndarray
    cov: np.ndarray
    residuals: np.ndarray
    sigma: float


def reduce_fit(H, y, C, n_b):
    """Whiten both stars. Keep only contrasts that a signal in B can change."""
    W = np.linalg.solve(np.linalg.cholesky(C), np.eye(len(C)))
    A = W @ H
    beta, _, rank, _ = np.linalg.lstsq(A, W @ y, rcond=None)
    if rank != H.shape[1]:
        raise ValueError("Singular nuisance model")
    P = np.linalg.qr(A, mode="complete")[0][:, rank:].T @ W
    U, s, _ = np.linalg.svd(P[:, -n_b:], full_matrices=False)
    R = U[:, s > s.max() * 1.0e-10].T @ P
    projected = R @ y
    return Fit(
        projected,
        R[:, -n_b:],
        beta,
        np.linalg.inv(A.T @ A),
        y - H @ beta,
        np.linalg.norm(projected) / np.sqrt(len(R)),
    )


def fit_pair(a, b, sep, sa, sb, shared=0.0, rho=0.0, **kwargs):
    H = design(a, b, sep, **kwargs)
    n, m = len(a.al), len(b.al)
    # Work in B noise units. A matched attitude error of equal angular
    # amplitude in each star contributes at most s_A^2 to cross covariance.
    C = np.eye(n + m)
    C[:n, :n] *= (sa / sb) ** 2
    g = visit_ids(b.days)
    C[n:, n:] = (1 - rho) * np.eye(m) + rho * (g[:, None] == g)
    j, _, _ = matches(a, b)
    C[j, n + np.arange(m)] = C[n + np.arange(m), j] = shared * (sa / sb) ** 2
    fit = reduce_fit(H, np.r_[a.al, b.al], C, m)
    fit.cov *= sb ** 2
    return fit


def evaluate(fit, one, two, edge, ref_noise):
    """Hold injected amplitude, node grid and reference noise fixed across fits."""
    y, P = fit.y, fit.project
    w, s1 = one
    s2 = two
    z1, z2 = [w @ likelihood(y, s @ P.T) for s in [s1, s2]]
    fixed1, fixed2 = [w @ likelihood(y, s @ P.T, ref_noise) for s in (s1, s2)]

    def median_norm(signal):
        return np.median(np.linalg.norm(signal @ P.T, axis=1))

    x, outer, inner = edge
    return dict(
        df=len(y),
        scale_mas=fit.sigma,
        one_zero=z1,
        two_zero=z2,
        two_one=z2 / z1,
        fixed_two_one=fixed2 / fixed1,
        one_snr=median_norm(x) / ref_noise,
        inner_snr=median_norm(inner) / ref_noise,
        two_snr=median_norm(outer + inner) / ref_noise,
        difference_snr=median_norm(x - outer - inner) / ref_noise,
        difference_rms_mas=median_norm(x - outer - inner) / np.sqrt(len(x[0])),
    )


def search(b, fit, folder, n=9999):
    t = b.jd - b.jd.min()
    freq = grid(t.max())
    noise = np.random.default_rng(352722).normal(size=(n, len(fit.y)))
    power, bands, peaks, _ = scan(t, b.angle, fit.project, freq, fit.y, noise)
    maximum = peaks.max(0)
    out = []
    for label, ix, null in [
        ("full", np.arange(len(freq)), maximum),
        *zip(["100-span", "10-100", "1-10", "0.25-1"], bands, peaks),
    ]:
        k = ix[np.argmax(power[ix])]
        hits = np.count_nonzero(null >= power[k])
        out.append(
            dict(
                band_days=label,
                peak_days=1 / freq[k],
                rss_fraction=power[k],
                noise_hits=hits,
                trials=n,
                band_fap=(1 + hits) / (1 + n),
                global_fap=(1 + sum(maximum >= power[k])) / (1 + n),
            )
        )
    save_csv(folder / "search.csv", out)
    np.savez_compressed(
        folder / "periodogram.npz", freq=freq, power=power, null_maxima=peaks
    )
    print(out[0], flush=True)


def geometry(edge, single, joint, sb):
    """Known projected signals in common noise units, including an ideal ceiling."""
    x, outer, inner = edge
    rows = []
    for label, sig in [
        ("one", x),
        ("inner", inner),
        ("two", outer + inner),
        ("difference", x - outer - inner),
    ]:
        for model, P in [
            ("B_only", single.project),
            ("AB", joint.project),
            ("known_motion", np.eye(len(x[0]))),
        ]:
            snr = np.linalg.norm(sig @ P.T, axis=1) / sb
            rows.append(
                dict(
                    signal=label,
                    model=model,
                    snr_min=snr.min(),
                    snr_median=np.median(snr),
                    snr_max=snr.max(),
                    ideal_correct_fraction=ndtr(snr / 2).mean(),
                )
            )
    return rows


def integrate_scales(a, b, sep, sa, sb, w, s1, s2, nodes=96):
    """Independent log-flat scales, retaining the full 100-row likelihood.

    Integrate the common scale analytically at each log(sigma_A/sigma_B).
    The relative scale has a flat prior over +/-3 about log(sa/sb). Keep
    both determinants and the A-only residuals when changing that ratio.
    """
    H = design(a, b, sep)
    dof = H.shape[0] - H.shape[1]
    x, wx = np.polynomial.legendre.leggauss(nodes)
    log_weights = []
    ratios = []
    for z, p in zip(x, wx):
        r = sa / sb * np.exp(z * 3)
        sd = np.repeat([r, 1], [len(a.al), len(b.al)])
        fit = reduce_fit(H, np.r_[a.al, b.al], np.diag(sd ** 2), len(b.al))
        rss = np.sum((fit.residuals / sd) ** 2)
        log_weights.append(
            np.log(p)
            - len(a.al) * np.log(r)
            + 0.5 * np.linalg.slogdet(fit.cov)[1]
            - dof / 2 * np.log(rss)
        )
        y = fit.y

        def ratio(s):
            delta = y - s @ fit.project.T
            drss = np.einsum("ij,ij->i", delta, delta) - y @ y
            return w @ (1 + drss / rss) ** (-dof / 2)

        ratios.append([ratio(s) for s in (s1, s2)])
    a1, a2 = np.exp(log_weights - logsumexp(log_weights)) @ ratios
    return dict(
        nodes=nodes, sa_mas=sa, sb_mas=sb, one_zero=a1, two_zero=a2, two_one=a2 / a1
    )


def at_periods(b, fits, model):
    """Local partial F tests for free circular ellipses at specified periods."""
    periods = [p[0] for p in model["one"] + model["two"]]
    X = orbit_columns(b.jd - b.jd.min(), b.angle, 1 / np.array(periods))
    trials = []
    for label in ("B_only", "AB"):
        fit = fits[label]
        y = fit.y

        def rss(indices):
            if not indices:
                return y @ y
            H = fit.project @ np.hstack([X[i] for i in indices])
            return np.linalg.lstsq(H, y, rcond=None)[1][0]

        for test, base, added in [
            ("one", [], [0]),
            ("inner", [], [2]),
            ("outer", [], [1]),
            ("two", [], [1, 2]),
            ("inner_given_outer", [1], [2]),
        ]:
            rss0, rss1 = rss(base), rss(base + added)
            p = 4 * len(added)
            q = len(y) - 4 * (len(base) + len(added))
            statistic = ((rss0 - rss1) / p) / (rss1 / q)
            trials.append(
                dict(
                    model=label,
                    test=test,
                    df1=p,
                    df2=q,
                    F=statistic,
                    local_p=f.sf(statistic, p, q),
                )
            )
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-search",
        action="store_true",
        help="Skip the blind frequency scan and null simulations",
    )
    args = parser.parse_args()
    folder = Path("ab_fit")
    folder.mkdir(exist_ok=True)
    a, b, sep = load_pair()
    j, dt, angle = matches(a, b)
    sa = rms_fit(
        np.column_stack([a.design, radial(a, sep / np.linalg.norm(sep))]), a.al
    )
    sb = rms_fit(b.design, b.al)
    single = reduce_fit(b.design, b.al, np.eye(len(b.al)), len(b.al))
    fits = {"B_only": single}
    for label, options in [
        ("AB", {}),
        ("linear", dict(curvature="linear")),
        ("free_xy", dict(curvature="free")),
        ("common_error", dict(shared=1.0)),
        ("scan3", dict(scan3=True)),
        ("paired_B", dict(rho=0.5)),
        ("mass_ratio_8", dict(ma=8 * MB)),
        ("mass_ratio_14", dict(ma=14 * MB)),
    ]:
        fits[label] = fit_pair(a, b, sep, sa, sb, **options)
    model = read_orbits()
    ci, node, w = orientations(96)
    s1, s2 = [template(b, model[k], ci, node) for k in ("one", "two")]
    ci, node, _ = orientations(512, edge=True)
    edge = [template(b, [p], ci, node) for p in model["one"] + model["two"]]
    rows = []
    for label, fit in fits.items():
        rows.append(dict(model=label, **evaluate(fit, (w, s1), s2, edge, sb)))
    save_csv(folder / "sensitivity.csv", rows)
    result = fits["AB"]
    save_csv(folder / "periods.csv", at_periods(b, fits, model))
    save_csv(
        folder / "parameters.csv",
        [
            dict(parameter=k, value=x, formal_error=se)
            for k, x, se in zip(
                [
                    "cm_e",
                    "cm_n",
                    "cm_pm_e",
                    "cm_pm_n",
                    "rel_e",
                    "rel_n",
                    "rel_pm_e",
                    "rel_pm_n",
                    "parallax",
                    "colour_a",
                    "colour_b",
                    "acc_a",
                ],
                result.beta,
                np.sqrt(result.cov.diagonal()),
            )
        ],
    )
    save_csv(
        folder / "matches.csv",
        [
            dict(
                A_row=a.rows[m],
                B_row=b.rows[i],
                dt_seconds=dt[i],
                delta_deg=angle[i],
                A_resid_mas=result.residuals[m],
                B_resid_mas=result.residuals[len(a.al) + i],
            )
            for i, m in enumerate(j)
        ],
    )
    print(
        "scales",
        sa,
        sb,
        sep,
        "corr",
        np.corrcoef(result.residuals[j], result.residuals[-len(j) :])[0, 1],
        flush=True,
    )
    print(rows[:2], flush=True)
    save_csv(folder / "geometry.csv", geometry(edge, single, result, sb))
    save_csv(folder / "scales.csv", [integrate_scales(a, b, sep, sa, sb, w, s1, s2)])
    bound = []
    for ma in (MA, 0.45):
        H = design(a, b, sep, ma=ma, curvature="linear")
        for seed in (42, 2718):
            bound.append(bound_check(a, b, sep, sa, sb, H, ma, MB, seed, power=19))
            print(bound[-1], flush=True)
    save_csv(folder / "bound.csv", bound)
    if not args.skip_search:
        search(b, result, folder)


if __name__ == "__main__":
    main()
