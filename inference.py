"""Shared draws for the original fit and Gaia sensitivity tests."""

from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from astropy.time import Time
from scipy.optimize import least_squares
from scipy.special import logsumexp
from scipy.stats import multivariate_t


@dataclass
class Transits:
    rows: np.ndarray  # original zero-based VOTable rows
    days: np.ndarray  # TCB days since JD 2455197.5
    jd: np.ndarray  # barycentric TDB JD for the RV ephemeris
    angle: np.ndarray  # east of north, radians
    al: np.ndarray  # along-scan centroids, mas
    design: np.ndarray  # position, proper motion, parallax and colour

    def quadratic(self):
        t = (self.days - 2739.875) / 365.25
        x, z = self.design[:, :2].T
        return np.column_stack([self.design, x * t * t, z * t * t])


def read_transits(path="B_epoch.xml"):
    rows = []
    means = []
    for row, transit in enumerate(Table.read(path, format="votable")):
        used = np.where(transit["used_by_agis_al"].filled(False))[0]
        if not len(used):
            continue
        weights = transit["centroid_pos_error_al"][used].astype(float) ** -2

        def mean(key):
            return np.average(transit[key][used], weights=weights)

        rows.append(row)
        means.append(
            [
                mean("obs_time_tcb") / 864e11,
                mean("scan_pos_angle"),
                transit["parallax_factor_al"],
                mean("colour_factor_al"),
                mean("centroid_pos_al"),
                transit["obs_time_bary_corr"] / 864e11,
            ]
        )
    d, a, f, c, y, bc = np.array(means).T
    t = (d - 2739.875) / 365.25
    jd = Time(d + 2455197.5 + bc, format="jd", scale="tcb").tdb.jd
    angle = np.deg2rad(a)
    x, z = np.sin(angle), np.cos(angle)
    design = np.column_stack([x, z, t * x, t * z, f, c])
    return Transits(np.asarray(rows), d, jd, angle, y, design)


def orbit(t, p):
    period, _, e, omega, phase, _, _ = p
    anomaly = phase + (t - 2460400) * (2 * np.pi / period)
    E = anomaly.copy()
    for _ in range(9):
        E -= (E - e * np.sin(E) - anomaly) / (1 - e * np.cos(E))
    X = np.cos(E) - e
    Y = np.sqrt(1 - e ** 2) * np.sin(E)
    return (
        X * np.cos(omega) - Y * np.sin(omega),
        X * np.sin(omega) + Y * np.cos(omega),
        1 - e * np.cos(E),
    )


def sample_rv(rng, n, path="rv.dat", verbose=False):
    """Importance-resample the original local one-companion RV mode."""
    times, rv, err = np.loadtxt(path).T

    def residual(p):
        _, K, e, omega, _, offset, jitter = p
        X, _, D = orbit(times, p)
        return (rv - offset - K * (X / D + e * np.cos(omega))) / np.hypot(err, jitter)

    best = None
    for phase in np.arange(0, 6, 0.5):
        fit = least_squares(
            lambda q: residual([*q, 35]),
            [171, 310, 0.3, 3.5, phase, 0],
            bounds=([155, 0, 0, -10, -10, -500], [185, 900, 0.85, 12, 15, 500]),
        )
        if best is None or fit.cost < best.cost:
            best = fit

    cov = np.linalg.inv(best.jac.T @ best.jac)
    proposal = multivariate_t(best.x, cov, df=5)
    q = proposal.rvs(size=120000, random_state=rng)
    q = q[
        (q[:, 0] > 155)
        & (q[:, 0] < 185)
        & (q[:, 1] > 0)
        & (q[:, 1] < 900)
        & (q[:, 2] > 0)
        & (q[:, 2] < 0.85)
    ]
    jitter = rng.uniform(0, 150, len(q))
    p = np.column_stack([q, jitter])
    terms = residual(p.T[:, :, None]) ** 2 + np.log(err ** 2 + jitter[:, None] ** 2)
    logw = -0.5 * terms.sum(1) - proposal.logpdf(q)
    weights = np.exp(logw - logsumexp(logw))
    ess = 1 / (weights @ weights)
    p = p[rng.choice(len(p), n, p=weights)]
    if verbose:
        print(best.x, 2 * best.cost)
        print("ESS", ess)
        print("rv posterior", np.percentile(p, [16, 50, 84], axis=0))
    return p, ess


@dataclass
class Draws:
    rv_ess: float
    inclination: np.ndarray  # folded, radians
    mf: np.ndarray  # spectroscopic mass function, Jupiter masses
    signal: np.ndarray  # predicted along-scan displacement, mas

    def mass(self, host=37):
        si = np.sin(self.inclination)
        m = (self.mf * host ** 2) ** (1 / 3) / si
        for _ in range(22):
            m = (self.mf * (host + m) ** 2) ** (1 / 3) / si
        return m


def draw_orbits(data, seed=42, n=400000, verbose=False):
    rng = np.random.default_rng(seed)
    p, ess = sample_rv(rng, n, verbose=verbose)
    inc = rng.uniform(0.0001, np.pi / 2, n)
    ci = np.cos(inc) * rng.choice([-1, 1], n)
    node = rng.uniform(0, 2 * np.pi, n)
    P, K, e = p.T[:3]
    alpha = (
        K
        * P
        * 86400
        * np.sqrt(1 - e ** 2)
        / (2 * np.pi * 149597870700)
        * 44.654
        / np.sin(inc)
    )
    mf = P * 86400 * K ** 3 * (1 - e ** 2) ** 1.5 / (2 * np.pi * 1.26686534e17)
    signal = np.empty((n, len(data.al)))
    for start in range(0, n, 10000):
        i = slice(start, start + 10000)
        U, V, _ = orbit(data.jd, p[i].T[:, :, None])
        angle = data.angle - node[i, None]
        signal[i] = alpha[i, None] * (
            U * np.cos(angle) + V * ci[i, None] * np.sin(angle)
        )
    return Draws(ess, inc, mf, signal)


def quant(v, w, probs, order=None):
    if order is None:
        order = np.argsort(v)
    s = np.cumsum(w[order])
    return np.interp(probs, s / s[-1], v[order])
