"""Optional bound wide orbit check for a short Gaia arc of a resolved binary."""

import numpy as np
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


def lagrange_offsets(r, v, gm, dt):
    """Return f−1 and g−dt, the nonlinear part of Keplerian motion.

    Rows are bound states (angular coordinates in mas, time in Julian years).
    Columns are scan epochs. Use universal variables to handle e close to one.
    """
    r0 = np.linalg.norm(r, axis=1)[:, None]
    alpha = 2 / r0 - (v * v).sum(1)[:, None] / gm
    if np.any(alpha < 0):
        raise ValueError("A wide orbit sample has positive energy")
    rv = (r * v).sum(1)[:, None] / np.sqrt(gm)
    rhs = np.sqrt(gm) * np.asarray(dt)[None, :]
    chi = rhs / r0
    for _ in range(24):
        z = alpha * chi ** 2
        # The short-arc series avoids cancellation near the parabolic limit.
        if z.max() < 0.01:
            C = 0.5 + z * (-1 / 24 + z * (1 / 720 + z * (-1 / 40320 + z / 3628800)))
            S = 1 / 6 + z * (
                -1 / 120 + z * (1 / 5040 + z * (-1 / 362880 + z / 39916800))
            )
        else:
            x = np.sqrt(z) / np.pi
            C = 0.5 * np.sinc(x / 2) ** 2
            S = np.divide(
                1 - np.sinc(x), z, out=1 / 6 - z / 120 + z ** 2 / 5040, where=z > 1e-5
            )
        x2c = chi ** 2 * C
        x3s = chi ** 3 * S
        error = rv * x2c + (1 - alpha * r0) * x3s + r0 * chi - rhs
        slope = rv * chi * (1 - z * S) + (1 - alpha * r0) * x2c + r0
        correction = error / slope
        if np.all(abs(correction) < 2e-13 * (1 + abs(chi))):
            return -x2c / r0, -x3s / np.sqrt(gm)
        chi -= correction
    raise ValueError(
        "Kepler solve did not converge. Inspect the wide-orbit assumptions."
    )


def check(a, b, report, predictions, parallax, total_mass, power, seed):
    """Importance-sample a bound orbit at fixed scale, position and transit noise."""
    if not np.isfinite(total_mass) or total_mass <= 0:
        raise ValueError("Positive total wide-binary mass in solar units required")
    ratio = report["mass_ratio"]
    if ratio is None or power < 1:
        raise ValueError("Bound fit needs a mass ratio and positive draw power")
    sep = np.array(report["separation_east_north_mas"])
    radius = np.linalg.norm(sep)
    gm = 4 * np.pi ** 2 * total_mass * parallax ** 3
    sa, sb = [report[k]["noise_mas"] for k in ("reference", "target")]
    dt = np.r_[a.years, b.years]
    m, n = len(a.al), len(b.al)
    sd = np.repeat([sa, sb], [m, n])
    s = np.vstack([a.private[:, :4], b.private[:, :4]])
    frac = np.repeat([-1, ratio], [m, n]) / (1 + ratio)
    H = (
        np.column_stack(
            [
                s,
                s * frac[:, None],
                np.r_[a.parallax, b.parallax],
                np.r_[a.private[:, 4], np.zeros(n)],
                np.r_[np.zeros(m), b.private[:, 4]],
            ]
        )
        / sd[:, None]
    )
    y = np.r_[a.al, b.al] / sd
    # Integrate out all linear terms except the relative transverse velocity.
    Q = np.linalg.qr(np.delete(H, [6, 7], axis=1), mode="reduced")[0]
    solve_v = np.linalg.pinv(H)[6:8]
    L = np.linalg.cholesky(solve_v @ solve_v.T)
    D = H[:, 4:6]
    acc_response = solve_v @ (0.5 * dt[:, None] ** 2 * D)
    offset = solve_v @ y
    samples = qmc.Sobol(6, scramble=True, seed=seed).random_base2(power)
    logs = [[], [], []]
    for u in np.array_split(samples, 2 ** max(0, power - 10)):
        r = np.column_stack(
            [np.broadcast_to(sep, (len(u), 2)), radius * (2 * u[:, 0] - 1)]
        )
        length = np.linalg.norm(r, axis=1)
        esc2 = 2 * gm / length
        acc = -gm * r[:, :2] / length[:, None] ** 3
        # Avoid singular normal quantiles or exactly face-on RV orbits.
        eps = np.finfo(float).eps
        u[:, 1:5] = np.clip(u[:, 1:5], eps, 1 - eps)
        z = ndtri(u[:, 1:3])
        v0 = offset + z @ L.T - acc @ acc_response.T
        ci, omega = 2 * u[:, 4] - 1, 2 * np.pi * u[:, 5]
        co, si = np.cos(omega), np.sin(omega)
        coeff = np.column_stack([co, si, ci * co, ci * si]) / np.sqrt(
            1 - ci[:, None] ** 2
        )
        for i, X in enumerate([None, *predictions]):
            signal = np.zeros((len(u), n)) if X is None else coeff @ X.T / sb
            vxy = v0 - signal @ solve_v[:, -n:].T
            cap = esc2 - (vxy * vxy).sum(1)
            keep = cap > 0
            if not keep.any():
                continue
            limit = np.sqrt(cap[keep])
            vel = np.column_stack([vxy[keep], limit * (2 * u[keep, 3] - 1)])
            # Condition the line-of-sight speed on the two sky components.
            # Include its admissible interval and the density in the escape sphere.
            df, dg = lagrange_offsets(r[keep], vel, gm, dt)
            pred = df * (D @ sep) + (dt + dg) * (vel[:, :2] @ D.T)
            pred[:, -n:] += signal[keep]
            e = y - pred
            e -= (e @ Q) @ Q.T
            delta = (z[keep] ** 2).sum(1) - (e * e).sum(1)
            logs[i].append(np.log(limit) - 1.5 * np.log(esc2[keep]) + 0.5 * delta)
    if not all(logs):
        raise ValueError(
            "No bound support sampled for a model. Revisit the wide-orbit prior and proposal."
        )
    weights = [np.concatenate(part) for part in logs]
    norm = [logsumexp(w) for w in weights]
    ess = [float(np.exp(2 * l - logsumexp(2 * w))) for l, w in zip(norm, weights)]
    return dict(
        seed=seed,
        draws=len(samples),
        total_mass_msun=total_mass,
        escape_ceiling_masyr=np.sqrt(2 * gm / radius),
        projected_separation_au=radius / parallax,
        effective_samples=dict(zip(("zero", "first", "second"), ess)),
        log_first_over_zero=norm[1] - norm[0],
        log_second_over_zero=norm[2] - norm[0],
    )
