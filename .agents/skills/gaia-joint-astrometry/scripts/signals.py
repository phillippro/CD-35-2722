"""Candidate-period tests, a calibrated circular search, and RV-template scores."""

import csv

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import f


def circles(b, freq):
    t = b.jd - b.jd.min()
    phase = 2 * np.pi * freq[:, None] * t
    xy = np.column_stack([np.sin(b.angle), np.cos(b.angle)])
    return np.concatenate([g(phase)[:, :, None] * xy for g in (np.cos, np.sin)], axis=2)


def period_tests(b, maps, periods):
    """A free projected circle has four parameters. Test extra periods conditionally."""
    periods = np.asarray(periods)
    if (
        not np.isfinite(periods).all()
        or np.any(periods <= 0)
        or len(np.unique(periods)) != len(periods)
    ):
        raise ValueError("Specify distinct, positive periods")
    X = circles(b, 1 / periods)

    def test(y, P, i, start):
        H = P @ np.hstack(X[start : i + 1])
        df = len(y) - H.shape[1]
        row = dict(period_days=periods[i], given_days=periods[start:i].tolist())
        if df <= 0 or np.linalg.matrix_rank(H) < H.shape[1]:
            return dict(**row, unavailable="Insufficient residual dimensions or rank")

        def rss(matrix):
            return np.linalg.lstsq(matrix, y, rcond=None)[1][0]

        before = rss(H[:, :-4]) if i > start else y @ y
        after = rss(H)
        p = (
            0.0
            if after == 0
            else f.sf(max(0, before - after) * df / (4 * after), 4, df)
        )
        return dict(**row, local_p=p, df=[4, df])

    return {
        key: [
            test(y, P, i, start)
            for i in range(len(X))
            for start in ([i, 0] if i else [0])
        ]
        for key, (y, P) in maps.items()
    }


def search(b, maps, low, high, trials, seed):
    """Repeat the complete grid on independent Gaussian residual directions."""
    if not np.isfinite([low, high]).all() or not 0 < low < high or trials < 1:
        raise ValueError(
            "Require positive increasing scan bounds and at least one trial"
        )
    if min(len(y) for y, _ in maps.values()) <= 4:
        raise ValueError("Need more than four residual dimensions for a blind search")
    spacing = 1 / (32 * np.ptp(b.jd))
    first, last = 1 / high, 1 / low
    grid = np.arange(np.floor(first / spacing) + 1, np.ceil(last / spacing)) * spacing
    freq = np.unique(np.r_[first, grid[(grid > first) & (grid < last)], last])
    result = dict(
        period_range_days=[low, high], frequencies=len(freq), trials=trials, seed=seed
    )
    for label, (y, P) in maps.items():
        # Normalize to the residual length, eliminating the unknown overall scale.
        noise = np.random.default_rng(seed).normal(size=(trials, len(y)))
        noise /= np.linalg.norm(noise, axis=1)[:, None]
        peaks = np.zeros(trials)
        unit = y / np.linalg.norm(y)
        best, period = -1, None
        for i in range(0, len(freq), 512):
            block = freq[i : i + 512]
            q, r = np.linalg.qr(P @ circles(b, block))
            if np.any(abs(np.diagonal(r, axis1=1, axis2=2)) < 1e-10):
                raise ValueError("Rank-deficient trial orbit in frequency scan")
            basis = q.transpose(0, 2, 1).reshape(-1, len(y))
            power = ((basis @ unit).reshape(-1, 4) ** 2).sum(1)
            k = power.argmax()
            if power[k] > best:
                best, period = power[k], 1 / block[k]
            for j in range(0, trials, 1024):
                sl = slice(j, j + 1024)
                dot = (basis @ noise[sl].T).reshape(len(block), 4, -1)
                maxima = np.einsum("ijk,ijk->ik", dot, dot).max(0)
                peaks[sl] = np.maximum(peaks[sl], maxima)
        hits = int(np.count_nonzero(peaks >= best))
        result[label] = dict(
            peak_days=period,
            rss_fraction=best,
            exceedances=hits,
            global_fap=(hits + 1) / (trials + 1),
        )
    return result


def basis(b, row, epoch, parallax):
    """Sky basis for one dark-companion reflex orbit at the target scans."""
    period, K, M0, s, c = [
        float(row[key])
        for key in ("P_days", "K_ms", "M0_rad", "sqrt_e_sin_w", "sqrt_e_cos_w")
    ]
    e = s * s + c * c
    if not np.isfinite([period, K, M0, e]).all() or period <= 0 or K <= 0 or e >= 1:
        raise ValueError("Each component requires P > 0, K > 0 and 0 <= e < 1")
    omega = np.arctan2(s, c)
    mean = (M0 + 2 * np.pi * (b.jd - epoch) / period + np.pi) % (2 * np.pi) - np.pi
    E = np.array(
        [brentq(lambda z: z - e * np.sin(z) - m, -2 * np.pi, 2 * np.pi) for m in mean]
    )
    scale = (
        parallax
        * K
        * period
        * 86400
        * np.sqrt(1 - e * e)
        / (2 * np.pi * 149597870700.0)
    )
    x, z = scale * (np.cos(E) - e), scale * np.sqrt(1 - e * e) * np.sin(E)
    u = x * np.cos(omega) - z * np.sin(omega)
    v = z * np.cos(omega) + x * np.sin(omega)
    co, si = np.cos(b.angle), np.sin(b.angle)
    return np.column_stack([u * co, u * si, v * si, -v * co])


def poles(n):
    # Gauss-Legendre in inclination with isotropic sin(i) measure, both senses.
    roots, w = np.polynomial.legendre.leggauss(n)
    inc = (roots + 1) * np.pi / 4
    ci = np.repeat(np.r_[np.cos(inc), -np.cos(inc)], 2 * n)
    node = np.tile(np.arange(2 * n) * np.pi / n, 2 * n)
    weights = np.repeat(np.tile(w * np.sin(inc), 2), 2 * n)
    co, si = np.cos(node), np.sin(node)
    coeff = np.column_stack([co, si, ci * co, ci * si]) / np.sqrt(1 - ci[:, None] ** 2)
    return coeff, np.log(weights / weights.sum())


def log_support(y, M, coeff, logw, dof):
    # Preserve the orthogonal residual when the predicted orbit is rank deficient.
    Q = np.linalg.qr(M, mode="reduced")[0]
    projected = Q.T @ y
    fixed = np.linalg.norm(y - Q @ projected) ** 2
    residual = projected - coeff @ (Q.T @ M).T
    rss = fixed + np.einsum("ij,ij->i", residual, residual)
    return logsumexp(logw - 0.5 * dof * np.log(rss / (y @ y)))


def ratios(u, v):
    out = dict(
        log_first_over_zero=u, log_second_over_zero=v, log_second_over_first=v - u
    )
    for key, val in list(out.items()):
        if abs(val) < 700:
            out[key[4:]] = np.exp(val)
    return out


def integrate_scales(a, b, report, predictions, coeff, logw, order):
    """Full two-scale likelihood via triangular factors of the augmented data.

    Profile private columns once per star. R preserves norms for every linear
    combination of the shared columns, data and the two four-column sky bases.
    Keep both scale-dependent determinants and all residual degrees of freedom.
    """
    direction = np.array(report["separation_east_north_mas"])
    direction /= np.linalg.norm(direction)
    ratio = report["mass_ratio"]
    ha = a.shared(direction, 1.0 if ratio is not None else None)
    hb = b.shared(direction, -ratio if ratio is not None else None)
    k = ha.shape[1]

    def compress(star, H, X):
        d = star.private.shape[1]
        return np.linalg.qr(np.column_stack([star.private, H, star.al, X]), mode="r")[
            d:, d:
        ]

    A = compress(a, ha, np.zeros((len(a.al), 8)))
    B = compress(b, hb, np.hstack(predictions))
    na = len(a.al) - a.private.shape[1]
    dof = na + len(b.al) - b.private.shape[1] - k
    ratio0 = report["reference"]["noise_mas"] / report["target"]["noise_mas"]
    roots, weights = np.polynomial.legendre.leggauss(order)
    terms = []
    for x, w in zip(roots, weights):
        r = ratio0 * np.exp(3 * x)
        R = np.linalg.qr(np.vstack([A / r, B]), mode="r")
        y = R[k:, k]
        log_base = (
            np.log(w)
            - na * np.log(r)
            - np.log(abs(np.diag(R)[:k])).sum()
            - 0.5 * dof * np.log(y @ y)
        )
        values = [
            log_support(y, X, coeff, logw, dof) for X in np.hsplit(R[k:, k + 1 :], 2)
        ]
        terms.append(log_base + np.array([0.0, *values]))
    zero, first, second = logsumexp(terms, axis=0)
    return dict(
        noise_ratio_order=order,
        log_ratio_half_width=3.0,
        **ratios(first - zero, second - zero),
    )


def compare_templates(
    a,
    b,
    maps,
    report,
    path,
    labels,
    epoch,
    parallax,
    order=96,
    bound_mass=None,
    power=17,
    seed=42,
):
    """Score both predictions with the same orientation and scale priors."""
    if (
        not np.isfinite([epoch, parallax]).all()
        or parallax <= 0
        or len(set(labels)) != 2
        or order < 2
    ):
        raise ValueError(
            "Need an epoch, positive angular scale, two distinct model names and order >= 2"
        )
    parts = {key: [] for key in labels}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["model"] in parts:
                parts[row["model"]].append(basis(b, row, epoch, parallax))
    if not all(parts.values()):
        raise ValueError("Both model names must occur in the orbit CSV")
    predictions = [sum(parts[key]) for key in labels]
    coeff, logw = poles(order)
    nodes = np.arange(1024) * 2 * np.pi / 1024
    edge = np.column_stack([np.cos(nodes), np.sin(nodes)])
    result = dict(
        first=labels[0],
        second=labels[1],
        epoch_bjd_tdb=epoch,
        parallax_mas=parallax,
        orientation_order=order,
    )
    sb = report["target"]["noise_mas"]
    for label, (y, P) in maps.items():

        def snr(X):
            return np.median(np.linalg.norm(edge @ (P @ X[:, :2]).T, axis=1)) / sb

        one, two = predictions
        u, v = [log_support(y, P @ X, coeff, logw, len(y)) for X in predictions]
        result[label] = dict(
            **ratios(u, v),
            edge_on_snr_first=snr(one),
            edge_on_snr_second=snr(two),
            edge_on_separation=snr(two - one),
            edge_on_snr_components={
                key: [snr(X) for X in xs] for key, xs in parts.items()
            },
        )
    result["joint_integrated_scales"] = integrate_scales(
        a, b, report, predictions, coeff, logw, order
    )
    if bound_mass is not None:
        from wide_orbit import check

        result["bound_fixed_scales"] = []
        for index in (seed, seed + 1):
            run = check(a, b, report, predictions, parallax, bound_mass, power, index)
            run.update(ratios(run["log_first_over_zero"], run["log_second_over_zero"]))
            result["bound_fixed_scales"].append(run)
    return result
    return result
