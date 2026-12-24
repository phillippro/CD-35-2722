"""How strongly do the Gaia measurements distinguish Hoy et al.'s RV templates?"""

import csv
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc

from inference import orbit, read_transits
from robustness import integrate_pairs, likelihood, scenarios, visit_ids

EPOCH = 2460230.86896421  # first BJD, origin of EMPEROR's relative times
PARALLAX = 44.654  # mas, Gaia A, used only for angular scaling


def read_orbits():
    models = {}
    with Path(__file__).with_name("hoy_orbits.csv").open() as stream:
        for row in csv.DictReader(stream):
            P, K, M, s, c = [
                float(row[k])
                for k in ("P_days", "K_ms", "M0_rad", "sqrt_e_sin_w", "sqrt_e_cos_w")
            ]
            models.setdefault(row["model"], []).append(
                (P, K, M, s * s + c * c, np.arctan2(s, c))
            )
    return models


def scale(params, parallax=PARALLAX):
    """Angular semimajor axis times sin(i), in mas."""
    P, K, _, e, _ = params
    return parallax * K * P * 86400 * np.sqrt(1 - e ** 2) / (2 * np.pi * 149597870700)


def coordinates(jd, params, phase=None):
    P, K, M, e, w = params
    if phase is not None:
        M = phase
    # Convert EMPEROR's phase to the reference epoch in inference.orbit.
    Mref = M + 2 * np.pi * (2460400 - EPOCH) / P
    return orbit(jd, (P, K, e, w, Mref, 0.0, 0.0))


def signal(data, params, cos_i, node, phase=None, parallax=PARALLAX):
    """Predict B's dark-companion reflex along each scan, for multiple orientations."""
    u, v, _ = coordinates(data.jd, params, phase)
    theta = data.angle - node[:, None]
    amplitude = scale(params, parallax) / np.sqrt(1 - cos_i ** 2)
    return amplitude[:, None] * (u * np.cos(theta) + v * cos_i[:, None] * np.sin(theta))


def orientations(n, edge=False, uniform_angle=False):
    """Quadrature over both orbital senses, folded inclination and node."""
    nodes = 2 * np.pi * np.arange(2 * n) / (2 * n)
    if edge:
        return np.zeros_like(nodes), nodes, np.full(len(nodes), 1 / len(nodes))
    x, w = np.polynomial.legendre.leggauss(n)
    inc = (x + 1) * np.pi / 4
    if not uniform_angle:
        w *= np.sin(inc)
    ci = np.r_[np.cos(inc), -np.cos(inc)]
    weights = np.repeat(np.tile(w, 2), len(nodes))
    return np.repeat(ci, len(nodes)), np.tile(nodes, len(ci)), weights / weights.sum()


def template(data, params, ci, node):
    return sum(signal(data, p, ci, node) for p in params)


def compare(project, data, first, second, weights, fixed=False):
    """Integrate each template separately with the same nuisance/scale priors."""
    y = project @ data.al
    sigma = 2.59 if fixed else None
    L1 = likelihood(y, first @ project.T, sigma)
    L2 = likelihood(y, second @ project.T, sigma)
    z1, z2 = weights @ L1, weights @ L2
    return z1, z2, z2 / z1


def extra_checks(data, models, project, power, seed):
    """Independent orbital poles and loss of phase coherence, tested separately."""
    points = qmc.Sobol(5, scramble=True, seed=seed).random_base2(power)
    total = np.zeros((2, 2))
    for batch in np.array_split(points, 2 ** max(0, power - 13)):
        a, b, c, d, e = batch.T
        ci, node = 2 * a - 1, 2 * np.pi * b

        def sky(params, phase=None):
            return signal(data, params, ci, node, phase)

        first = sky(models["one"][0])
        outer, inner = models["two"]
        second = sky(outer) + signal(data, inner, 2 * c - 1, 2 * np.pi * d)
        weights = np.full(len(batch), 1 / len(points))
        total[0] += compare(project, data, first, second, weights)[:2]
        first = sky(models["one"][0], 2 * np.pi * c[:, None])
        second = sky(outer, 2 * np.pi * d[:, None]) + sky(inner, 2 * np.pi * e[:, None])
        total[1] += compare(project, data, first, second, weights)[:2]
    return [(a, b, b / a) for a, b in total]


def separation(data, models, project, inc):
    """Idealized discrimination for fixed, shared orientation and equal noise."""
    _, node, _ = orientations(256, edge=True)
    ci = np.full_like(node, np.cos(np.deg2rad(inc)))

    diff = template(data, models["two"], ci, node) - template(
        data, models["one"], ci, node
    )
    diffs = diff @ project.T
    lengths = np.linalg.norm(diffs, axis=1)
    sigma = np.linalg.norm(project @ data.al) / np.sqrt(len(project))
    # With two known signals and equal prior odds, optimal correct-choice
    # probability is Phi(distance / (2 sigma)).
    return [
        inc,
        np.median(lengths) / np.sqrt(len(data.al)),
        np.median(lengths) / sigma,
        lengths.max() / sigma,
        ndtr(lengths / (2 * sigma)).mean(),
        np.median(lengths) / 3,
    ]


def write(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split(","))
        for row in rows:
            writer.writerow([f"{v:.10g}" if isinstance(v, float) else v for v in row])


def main():
    data, models = read_transits(), read_orbits()
    folder = Path("hoy_comparison")
    folder.mkdir(exist_ok=True)
    maps = {(case, omit): p for case, omit, p in scenarios(data)}
    base = maps["baseline", ""]
    results = []
    for n in (48, 96):
        ci, node, w = orientations(n)

        one, two = (
            template(data, models["one"], ci, node),
            template(data, models["two"], ci, node),
        )
        results.append([f"baseline_{n}", "", *compare(base, data, one, two, w)])
    z1, z2 = (
        w @ integrate_pairs(base @ data.al, sky @ base.T, base, visit_ids(data.days))[0]
        for sky in (one, two)
    )
    results.append(["pair_uniform", "", z1, z2, z2 / z1])
    for (case, omit), project in maps.items():
        if case != "baseline":
            results.append([case, omit, *compare(project, data, one, two, w)])
    results.append(["fixed_noise", "", *compare(base, data, one, two, w, True)])
    results.append(
        [
            "B_parallax",
            "",
            *compare(base, data, one * 46.215 / PARALLAX, two * 46.215 / PARALLAX, w),
        ]
    )
    outer, inner = models["two"]
    reverse = signal(data, outer, ci, node) + signal(data, inner, -ci, node + np.pi)
    results.append(["counterrotating", "", *compare(base, data, one, reverse, w)])
    for name in ["open", "alias70", "alias115"]:
        results.append(
            [
                name,
                "",
                *compare(base, data, one, template(data, models[name], ci, node), w),
            ]
        )
    results.append(
        [
            "max_log_likelihood",
            "",
            *compare(
                base,
                data,
                template(data, models["one_ml"], ci, node),
                template(data, models["two_ml"], ci, node),
                w,
            ),
        ]
    )
    for label in ["edge_on", "uniform_angle"]:
        ci, node, w = orientations(
            96, edge=label == "edge_on", uniform_angle=label == "uniform_angle"
        )
        results.append(
            [
                label,
                "",
                *compare(
                    base,
                    data,
                    template(data, models["one"], ci, node),
                    template(data, models["two"], ci, node),
                    w,
                ),
            ]
        )
    for seed in [42, 2718]:
        independent, random_phase = extra_checks(data, models, base, 17, seed)
        results.append([f"independent_{seed}", "", *independent])
        results.append([f"random_phase_{seed}", "", *random_phase])
    write(
        folder / "support.csv",
        "case,omitted_rows,one_over_zero,two_over_zero,two_over_one",
        results,
    )
    write(
        folder / "separation.csv",
        "inclination_deg,median_rms_mas,median_snr,max_snr,mean_correct,sigma_for_median_snr3_mas",
        [
            separation(data, models, base, i)
            for i in [90, 75, 60, 45, 30, 15, 10, 5, 2, 1]
        ],
    )
    write(
        folder / "amplitude.csv",
        "model,component,period_days,e,alpha_sin_i_mas",
        [
            [name, i + 1, p[0], p[3], scale(p)]
            for name in models
            for i, p in enumerate(models[name])
        ],
    )


if __name__ == "__main__":
    main()
