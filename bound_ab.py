"""Bound two-body sensitivity check on the Gaia A+B template comparison."""

import math

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from compare_hoy import PARALLAX, read_orbits, template


def derivatives(r, v, gm):
    """B minus A acceleration, jerk, snap in angular units and Julian years."""

    def dot(x, y):
        return (x * y).sum(axis=-1, keepdims=True)

    rr = dot(r, r)
    k = gm / rr ** 1.5
    d = dot(r, v) / rr
    acc = -k * r
    jerk = -k * (v - 3 * d * r)
    snap = -k * (acc - 6 * d * v + (15 * d ** 2 - 3 * (dot(v, v) / rr - k)) * r)
    return acc, jerk, snap


def bound_check(a, b, sep, sa, sb, H, ma, mb, seed, power=18):
    """Integrate over depth, bound relative velocity and moon pole.

    H is the 11-column linear design for these masses. Propose sky velocities
    from the linear fit including Newtonian acceleration. Integrate the other
    nine linear parameters exactly at each draw, including the jerk and snap
    when evaluating the likelihood. Hold the separation vector and distance
    fixed only for the wide-orbit derivatives and escape speed.
    """
    gm = 4 * np.pi ** 2 * (ma + mb) * PARALLAX ** 3
    projected = np.linalg.norm(sep)
    models = read_orbits()
    sd = np.repeat([sa, sb], [len(a.al), len(b.al)])
    W = H / sd[:, None]
    y = np.r_[a.al, b.al] / sd
    # Relative-motion response, already scaled by the correct mass fractions.
    t = (np.r_[a.days, b.days] - 2739.875) / 365.25
    D = np.hstack(
        [W[:, 4:6] * (t[:, None] ** n / math.factorial(n)) for n in (2, 3, 4)]
    )
    solve_v = np.linalg.pinv(W)[6:8]
    L = np.linalg.cholesky(solve_v @ solve_v.T)
    offset = solve_v @ y
    # QR removes all but the two velocity components from the linear fit.
    U = np.delete(W, [6, 7], axis=1)
    Q = np.linalg.qr(U, mode="complete")[0][:, U.shape[1] :].T
    # Cache quadratic forms in (1, along-scan signal, velocity, derivatives).
    inputs = np.column_stack([y, -np.eye(len(y))[:, -len(b.al) :] / sb, -W[:, 6:8], -D])
    F = Q @ inputs
    G = F.T @ F
    chi_ref = np.linalg.norm(y - W @ (np.linalg.pinv(W) @ y)) ** 2
    draws = qmc.Sobol(6, scramble=True, seed=seed).random_base2(power)
    total = np.zeros(3)
    squared = 0.0
    for u in np.array_split(draws, 2 ** max(power - 12, 0)):
        r = np.column_stack(
            [np.broadcast_to(sep, (len(u), 2)), projected * (2 * u[:, 0] - 1)]
        )
        radius = np.linalg.norm(r, axis=1)
        esc2 = 2 * gm / radius
        acc = -gm * r[:, :2] / radius[:, None] ** 3
        z = ndtri(u[:, 1:3])
        delta = (z * z).sum(1)
        v0 = offset + z @ L.T - acc @ (solve_v @ D[:, :2]).T
        ci, node = 2 * u[:, 4] - 1, 2 * np.pi * u[:, 5]
        for k, label in enumerate(("zero", "one", "two")):
            s = (
                template(b, models[label], ci, node)
                if k
                else np.zeros((len(u), len(b.al)))
            )
            vxy = v0 - s @ solve_v[:, -len(b.al) :].T / sb
            # Uniform inside the local 3-D escape sphere. Integrate by drawing
            # vz over its admissible interval and including the interval length.
            limit = np.sqrt(np.maximum(0, esc2 - (vxy * vxy).sum(1)))
            keep = limit > 0
            vel = np.column_stack([vxy, limit * (2 * u[:, 3] - 1)])[keep]
            deriv = derivatives(r[keep], vel, gm)
            X = np.column_stack(
                [np.ones(len(vel)), s[keep], vel[:, :2], *(d[:, :2] for d in deriv)]
            )
            chi = ((X @ G) * X).sum(1)
            w = (limit[keep] / esc2[keep] ** 1.5) * np.exp(
                -0.5 * (chi - delta[keep] - chi_ref)
            )
            total[k] += w.sum()
            if k == 0:
                squared += w @ w
    return dict(
        ma_solar=ma,
        mb_solar=mb,
        seed=seed,
        draws=len(draws),
        ess_zero=total[0] ** 2 / squared,
        escape_max_masyr=np.sqrt(2 * gm / projected),
        one_zero=total[1] / total[0],
        two_zero=total[2] / total[0],
        two_one=total[2] / total[1],
    )
