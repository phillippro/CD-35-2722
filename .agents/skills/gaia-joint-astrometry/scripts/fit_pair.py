"""Fit DR4 epoch astrometry of a resolved pair and search the second source."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io.votable import parse
from astropy.time import Time
from scipy.linalg import solve_triangular

from signals import compare_templates, period_tests, search

ORIGIN = 2455197.5
PIVOT = Time(2017.5, format="jyear", scale="tcb").jd - ORIGIN


@dataclass
class Epochs:
    source: str
    position: np.ndarray
    row: np.ndarray
    n_ccd: int
    day: np.ndarray
    jd: np.ndarray
    angle: np.ndarray
    al: np.ndarray
    private: np.ndarray
    parallax: np.ndarray

    @property
    def years(self):
        return (self.day - PIVOT) / 365.25

    def shared(self, axis, factor):
        cols = [self.parallax]
        if factor is not None:
            cols.append(0.5 * self.years ** 2 * factor * (self.private[:, :2] @ axis))
        return np.column_stack(cols)


def read_epochs(path, expected_id=None):
    """Collapse only the accepted CCDs, retaining the original transit indices."""
    archive = parse(str(path))
    table = archive.get_first_table()
    meta = {p.name: str(p.value) for p in table.params}
    sid = meta.get("source_id", "")
    if meta.get("release") != "Gaia DR4" or not sid.isdigit():
        raise ValueError(f"{path} needs Gaia DR4 epoch astrometry and a source ID")
    if expected_id is not None and sid != expected_id:
        raise ValueError(
            f"Source ID mismatch in {path}, expected {expected_id}, got {sid}"
        )
    pos = np.array([meta["ra0"], meta["dec0"]], float)
    fields = {f.name: str(f.unit) for f in table.fields}
    for name, unit in [
        ("obs_time_tcb", "ns"),
        ("obs_time_bary_corr", "ns"),
        ("centroid_pos_al", "mas"),
        ("centroid_pos_error_al", "mas"),
        ("scan_pos_angle", "deg"),
    ]:
        if fields.get(name) != unit:
            raise ValueError(f"Expected {name} in {unit} in {path}")
    ref = next(f.ref for f in table.fields if f.name == "obs_time_tcb")
    frame = archive.get_timesys_by_id(ref) if ref else None
    if frame is None or frame.timescale != "TCB" or frame.timeorigin != ORIGIN:
        raise ValueError(f"Expected TCB times since JD 2455197.5 in {path}")
    if not np.isfinite(pos).all() or abs(pos[1]) > 90:
        raise ValueError(f"Bad reference position in {path}")
    rows, count = [], 0
    seen = set()
    for j, r in enumerate(table.to_table(use_names_over_ids=True)):
        good = np.flatnonzero(np.ma.filled(r["used_by_agis_al"], False))
        if not len(good):
            continue
        transit = int(r["transit_id"])
        if transit in seen:
            raise ValueError(f"Duplicate accepted transit {transit} in {path}")
        seen.add(transit)
        count += len(good)

        def values(key):
            x = np.ma.asarray(r[key], dtype=float)[good]
            if np.ma.getmaskarray(x).any() or not np.isfinite(x).all():
                raise ValueError(f"Bad {key} in accepted row {j} of {path}")
            return np.asarray(x)

        err = values("centroid_pos_error_al")
        if np.any(err <= 0):
            raise ValueError(f"Nonpositive CCD error in row {j} of {path}")
        w = err ** -2

        def mean(x):
            return np.average(x, weights=w)

        theta = np.deg2rad(values("scan_pos_angle"))
        angle = np.arctan2(mean(np.sin(theta)), mean(np.cos(theta)))
        if any(
            np.ma.is_masked(r[k]) for k in ("obs_time_bary_corr", "parallax_factor_al")
        ):
            raise ValueError(f"Missing transit metadata in row {j} of {path}")
        rows.append(
            [
                j,
                mean(values("obs_time_tcb")) / 8.64e13,
                r["obs_time_bary_corr"] / 8.64e13,
                angle,
                mean(values("centroid_pos_al")),
                mean(values("colour_factor_al")),
                r["parallax_factor_al"],
            ]
        )
    if not rows or not np.isfinite(rows).all():
        raise ValueError(f"No usable data or non-finite transit in {path}")
    index, day, correction, angle, y, colour, plx = np.array(rows).T
    jd = Time(day + ORIGIN + correction, format="jd", scale="tcb").tdb.jd
    t = (day - PIVOT) / 365.25
    x, z = np.sin(angle), np.cos(angle)
    H = np.column_stack([x, z, t * x, t * z, colour])
    return Epochs(sid, pos, index.astype(int), count, day, jd, angle, y, H, plx)


def separation(a, b):
    if a.source == b.source:
        raise ValueError("The reference and target IDs are identical")
    ra, dec = b.position - a.position
    east = ((ra + 180) % 360 - 180) * np.cos(
        np.deg2rad((a.position[1] + b.position[1]) / 2)
    )
    delta = np.array([east, dec]) * 3.6e6
    if np.linalg.norm(delta) == 0:
        raise ValueError("Coincident tangent points")
    return delta


def overlap(a, b, ra, rb):
    """Diagnostic only. Keep unique near-simultaneous scans in the same direction."""
    dt = 86400 * (b.day[:, None] - a.day)
    da = np.rad2deg(np.angle(np.exp(1j * (b.angle[:, None] - a.angle))))
    near = (abs(dt) <= 10) & (abs(da) <= 0.01)
    unique = near & (near.sum(0) == 1) & (near.sum(1)[:, None] == 1)
    i, j = np.where(unique)
    corr = None
    if len(i) >= 3 and np.ptp(ra[j]) > 0 and np.ptp(rb[i]) > 0:
        corr = np.corrcoef(ra[j], rb[i])[0, 1]
    return dict(
        unique_pairs=len(i),
        time_tolerance_s=10,
        angle_tolerance_deg=0.01,
        largest_gap_s=abs(dt[i, j]).max() if len(i) else None,
        residual_correlation=corr,
    )


def solve(H, y):
    """Return the fit, unit-scale coefficient covariance and orthogonal residual map."""
    n, p = H.shape
    if n <= p or np.linalg.matrix_rank(H) != p:
        raise ValueError(
            f"Insufficient independent scans or degenerate design ({n} rows, {p} terms)"
        )
    Q, R = np.linalg.qr(H, mode="complete")
    inv = solve_triangular(R[:p], np.eye(p))
    return inv @ (Q[:, :p].T @ y), inv @ inv.T, Q[:, p:].T


def noise(y, P):
    sigma = np.linalg.norm(P @ y) / np.sqrt(len(P))
    if (
        not np.isfinite(sigma)
        or sigma <= np.finfo(float).eps * max(1, np.linalg.norm(y)) * 100
    ):
        raise ValueError("Cannot estimate a positive transit noise scale")
    return sigma


def fit(a, b, ratio=None):
    """Profile A's private terms and pass its shared constraints to B exactly."""
    delta = separation(a, b)
    axis = delta / np.linalg.norm(delta)
    if ratio is not None and (not np.isfinite(ratio) or ratio <= 0):
        raise ValueError("Mass ratio must be positive")
    ha = a.shared(axis, 1.0 if ratio is not None else None)
    hb = b.shared(axis, -ratio if ratio is not None else None)
    k = ha.shape[1]
    ba, ca, pa = solve(np.hstack([a.private, ha]), a.al)
    bb, cb, pb = solve(np.column_stack([b.private, b.parallax]), b.al)
    sa, sb = noise(a.al, pa), noise(b.al, pb)

    # Keep the full covariance of parallax and possible acceleration.
    # Scale pseudo-observations to B's transit noise, leaving all B data in mas.
    L = np.linalg.cholesky(ca[-k:, -k:])
    precision = solve_triangular(L, np.eye(k), lower=True) * (sb / sa)
    H = np.vstack(
        [
            np.hstack([b.private, hb]),
            np.pad(precision, ((0, 0), (b.private.shape[1], 0))),
        ]
    )
    y = np.r_[b.al, precision @ ba[-k:]]
    beta, cov, P = solve(H, y)
    shared = beta[-k:]
    a_private = ba[:-k] + ca[:-k, -k:] @ np.linalg.solve(ca[-k:, -k:], shared - ba[-k:])
    rel = beta[2:4] - a_private[2:4]
    cov_shared = cov[-k:, -k:] * sb ** 2

    def info(star, sigma, plx, var):
        return dict(
            id=star.source,
            transits=len(star.al),
            accepted_ccds=star.n_ccd,
            span_days=np.ptp(star.jd),
            noise_mas=sigma,
            parallax_mas=plx,
            formal_parallax_error_mas=sigma * np.sqrt(var),
        )

    report = dict(
        reference_epoch_jd_tcb=ORIGIN + PIVOT,
        reference=info(a, sa, ba[-k], ca[-k, -k]),
        target=info(b, sb, bb[-1], cb[-1, -1]),
        separation_east_north_mas=delta.tolist(),
        relative_pm_east_north_masyr=rel.tolist(),
        shared_parallax_mas=shared[0],
        formal_parallax_error_mas=np.sqrt(cov_shared[0, 0]),
        matched_scans=overlap(
            a,
            b,
            a.al - a.private @ a_private - ha @ shared,
            b.al - H[: len(b.al)] @ beta,
        ),
        mass_ratio=ratio,
        reference_acceleration_masyr2=shared[1] if k == 2 else None,
        shared_covariance=cov_shared.tolist(),
        residual_dimensions=dict(target=len(pb), joint=len(P)),
        joint_residual_scale_mas=noise(y, P),
    )
    if ratio is not None:
        report["barycentre_pm_east_north_masyr"] = (
            (ratio * a_private[2:4] + beta[2:4]) / (ratio + 1)
        ).tolist()
    # A target signal only changes the first len(b.al) rows.
    maps = {"target": (pb @ b.al, pb), "joint": (P @ y, P[:, : len(b.al)])}
    return report, maps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="Reference DR4 epoch VOTable (A)")
    p.add_argument("target", type=Path, help="Searched DR4 epoch VOTable (B)")
    p.add_argument(
        "--ids", nargs=2, metavar=("A", "B"), help="Check both Gaia source IDs"
    )
    p.add_argument(
        "--mass-ratio",
        type=float,
        help="M_A / M_B. Include coupled radial curvature if supplied",
    )
    p.add_argument(
        "--periods",
        nargs="+",
        type=float,
        help="Fixed trial periods in days, tested alone and cumulatively in order",
    )
    p.add_argument(
        "--scan",
        nargs=2,
        type=float,
        metavar=("MIN_D", "MAX_D"),
        help="Blind circular search bounds in days",
    )
    p.add_argument(
        "--trials", type=int, default=9999, help="Noise realizations per blind search"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--templates", type=Path, help="CSV of RV orbit predictions")
    p.add_argument(
        "--models",
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Two labels in the template table",
    )
    p.add_argument(
        "--epoch-bjd-tdb",
        type=float,
        help="Mean-anomaly reference epoch for the RV templates",
    )
    p.add_argument(
        "--parallax-mas",
        type=float,
        help="Use this distance scale for template conversion and wide-orbit dynamics",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for summary.json and projections.npz",
    )
    p.add_argument(
        "--order",
        type=int,
        help="Template and noise scale quadrature order (default 96)",
    )
    p.add_argument(
        "--bound-total-msun",
        type=float,
        help="Optional bound wide orbit check with total system mass in solar units",
    )
    p.add_argument(
        "--draw-power",
        type=int,
        help="Samples per bound check are 2**power (default 17), two seeds",
    )
    args = p.parse_args()
    if args.draw_power is not None and args.bound_total_msun is None:
        p.error("--draw-power requires --bound-total-msun")
    if args.bound_total_msun is not None and (
        args.templates is None or args.mass_ratio is None
    ):
        p.error("The bound check needs --mass-ratio and the template options")
    if args.out.exists():
        p.error("Choose a new --out directory to avoid mixing runs")
    required = [args.templates, args.models, args.epoch_bjd_tdb]
    if (
        any(x is not None for x in required + [args.parallax_mas, args.order])
        and None in required
    ):
        p.error("Template comparison needs --templates, --models and --epoch-bjd-tdb")
    try:
        ida, idb = args.ids or [None, None]
        a, b = read_epochs(args.reference, ida), read_epochs(args.target, idb)
        result, maps = fit(a, b, args.mass_ratio)
        if args.periods:
            result["period_tests"] = period_tests(b, maps, args.periods)
        if args.templates:
            scale = (
                args.parallax_mas
                if args.parallax_mas is not None
                else result["shared_parallax_mas"]
            )
            result["templates"] = compare_templates(
                a,
                b,
                maps,
                result,
                args.templates,
                args.models,
                args.epoch_bjd_tdb,
                scale,
                order=args.order if args.order is not None else 96,
                bound_mass=args.bound_total_msun,
                power=args.draw_power if args.draw_power is not None else 17,
                seed=args.seed,
            )
        if args.scan:
            result["blind_search"] = search(b, maps, *args.scan, args.trials, args.seed)
        output = json.dumps(result, indent=2, allow_nan=False)
    except (ValueError, KeyError, OSError, np.linalg.LinAlgError) as exc:
        p.error(str(exc))
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(output + "\n")
    np.savez_compressed(
        args.out / "projections.npz",
        target_rows=b.row,
        jd_tdb=b.jd,
        angle_rad=b.angle,
        y_target=maps["target"][0],
        P_target=maps["target"][1],
        y_joint=maps["joint"][0],
        P_joint=maps["joint"][1],
    )
    print(output)


if __name__ == "__main__":
    main()
