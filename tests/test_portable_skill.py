"""Exercise the portable skill independently of this target's inputs."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.special import logsumexp

SCRIPTS = (
    Path(__file__).resolve().parents[1] / ".agents/skills/gaia-joint-astrometry/scripts"
)
sys.path.insert(0, str(SCRIPTS))
try:
    import fit_pair
    import signals
    import wide_orbit
finally:
    sys.path.pop(0)


def star(seed, n, ra, scatter):
    rng = np.random.default_rng(seed)
    days = np.sort(rng.uniform(1890, 3450, n))
    year = (days - 2739.375) / 365.25
    angle = rng.uniform(-np.pi, np.pi, n)
    east, north = np.sin(angle), np.cos(angle)
    H = np.column_stack([east, north, east * year, north * year, rng.normal(size=n)])
    plx = rng.uniform(-1, 1, n)
    al = H @ rng.normal(size=5) + 17 * plx + rng.normal(size=n) * scatter
    return fit_pair.Epochs(
        str(seed),
        np.array([ra, 19.0]),
        np.arange(n),
        n,
        days,
        days + 2455197.5,
        angle,
        al,
        H,
        plx,
    )


def example_table(data):
    """Three CCDs per scan, with a rejected outlier and a wrapped angle."""
    fields = ""
    for key, dtype, unit, array in [
        ("transit_id", "long", "", False),
        ("obs_time_tcb", "long", "ns", True),
        ("obs_time_bary_corr", "float", "ns", False),
        ("scan_pos_angle", "double", "deg", True),
        ("centroid_pos_al", "double", "mas", True),
        ("centroid_pos_error_al", "double", "mas", True),
        ("colour_factor_al", "double", "", True),
        ("parallax_factor_al", "double", "", False),
        ("used_by_agis_al", "boolean", "", True),
    ]:
        extra = ' arraysize="*"' if array else ""
        extra += f' unit="{unit}"' if unit else ""
        extra += ' ref="time_frame"' if key == "obs_time_tcb" else ""
        fields += f'<FIELD name="{key}" datatype="{dtype}"{extra}/>'
    rows = ""
    for i, y in enumerate(data.al):
        t = int(8.64e13 * data.day[i])
        a = np.rad2deg(data.angle[i])
        colour = data.private[i, -1]
        values = [
            i,
            f"{t} {t} {t}",
            0,
            f"{a} 0 {a+360}",
            f"{y} 99999 {y}",
            "1 0 1",
            f"{colour} 0 {colour}",
            data.parallax[i],
            "1 0 1",
        ]
        rows += "<TR>" + "".join(f"<TD>{v}</TD>" for v in values) + "</TR>"
    return f"""<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
    <RESOURCE><TIMESYS ID="time_frame" refposition="BARYCENTER" timeorigin="2455197.5" timescale="TCB"/>
    <TABLE><PARAM name="source_id" datatype="long" value="{data.source}"/>
    <PARAM name="release" datatype="char" arraysize="*" value="Gaia DR4"/>
    <PARAM name="ra0" datatype="double" unit="deg" value="{data.position[0]}"/>
    <PARAM name="dec0" datatype="double" unit="deg" value="{data.position[1]}"/>
    {fields}<DATA><TABLEDATA>{rows}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"""


class PortablePair(unittest.TestCase):
    def setUp(self):
        self.a = star(90, 37, 359.9999, 0.11)
        self.b = star(91, 24, 0.0001, 0.52)

    def full_design(self, ratio):
        a, b = self.a, self.b
        H = np.zeros((len(a.al) + len(b.al), 11 + int(ratio is not None)))
        H[: len(a.al), :5] = a.private
        H[len(a.al) :, 5:10] = b.private
        H[:, 10] = np.r_[a.parallax, b.parallax]
        if ratio is not None:
            for s, sl, m in [
                (a, slice(0, len(a.al)), 1.0),
                (b, slice(len(a.al), None), -ratio),
            ]:
                H[sl, 11] = (
                    m * 0.5 * ((s.day - 2739.375) / 365.25) ** 2 * np.sin(s.angle)
                )
        return H

    def test_noncontemporaneous_scans_match_stacked_fit(self):
        a, b = self.a, self.b
        self.assertGreater(np.min(abs(a.day[:, None] - b.day)), 10 / 86400)
        for ratio in (None, 0.16, 8.3):
            info, maps = fit_pair.fit(a, b, ratio)
            self.assertEqual(info["matched_scans"]["unique_pairs"], 0)
            self.assertEqual(info["reference_epoch_jd_tcb"], 2457936.875)
            scale = info["reference"]["noise_mas"] / info["target"]["noise_mas"]
            sd = np.repeat([scale, 1.0], [len(a.al), len(b.al)])
            H = self.full_design(ratio) / sd[:, None]

            def direct(x):
                return np.linalg.lstsq(H, np.r_[a.al, b.al - x] / sd, rcond=None)[:2]

            beta, rss = direct(0.0)
            self.assertAlmostEqual(info["shared_parallax_mas"], beta[10])
            assert_allclose(
                info["relative_pm_east_north_masyr"], beta[7:9] - beta[2:4], atol=1e-12
            )
            if ratio is not None:
                self.assertAlmostEqual(info["reference_acceleration_masyr2"], beta[11])
            y, P = maps["joint"]
            sig = np.sin(3 * b.angle)
            assert_allclose(P @ b.private, 0, atol=1e-11)
            assert_allclose(
                np.linalg.norm(y - P @ sig) ** 2 - y @ y,
                direct(sig)[1] - rss,
                atol=1e-10,
            )

    def test_two_scale_integral_against_direct_refits(self):
        a, b = self.a, self.b
        ratio = 0.3
        info, _ = fit_pair.fit(a, b, ratio)
        rng = np.random.default_rng(0)
        models = rng.normal(size=(2, len(b.al), 4)) * 0.025
        coeff, logw = signals.poles(3)
        out = signals.integrate_scales(a, b, info, models, coeff, logw, 12)
        series = []
        H = self.full_design(ratio)
        data = np.r_[a.al, b.al]
        dof = len(data) - H.shape[1]
        for x, w in zip(*np.polynomial.legendre.leggauss(12)):
            r = (
                info["reference"]["noise_mas"]
                / info["target"]["noise_mas"]
                * np.exp(3 * x)
            )
            sd = np.repeat([r, 1.0], [len(a.al), len(b.al)])
            W = H / sd[:, None]

            def loglike(shift):
                obs = data.copy()
                obs[len(a.al) :] -= shift
                rss = np.linalg.lstsq(W, obs / sd, rcond=None)[1][0]
                return -0.5 * dof * np.log(rss)

            terms = [loglike(0.0)] + [
                logsumexp(logw + [loglike(M @ p) for p in coeff]) for M in models
            ]
            series.append(
                np.log(w)
                - len(a.al) * np.log(r)
                - 0.5 * np.linalg.slogdet(W.T @ W)[1]
                + np.array(terms)
            )
        zero, first, second = logsumexp(series, axis=0)
        assert_allclose(
            [out["log_first_over_zero"], out["log_second_over_first"]],
            [first - zero, second - first],
            atol=1e-10,
        )

    def test_frequency_recovery_and_rank(self):
        b = self.b
        _, maps = fit_pair.fit(self.a, b, 4)
        freq = 22 / np.ptp(b.jd)
        x = signals.circles(b, np.array([freq]))[0, :, 0]
        injected = {k: (P @ x, P) for k, (_, P) in maps.items()}
        found = signals.search(b, injected, 1 / (freq * 1.2), 1 / (freq * 0.9), 79, 101)
        for key in maps:
            self.assertAlmostEqual(found[key]["peak_days"], 1 / freq)
            self.assertEqual(found[key]["exceedances"], 0)
        invalid = signals.period_tests(b, maps, [22.0, 25.0, 33.0, 38.0, 45.0])
        self.assertIn("unavailable", invalid["joint"][-1])
        with self.assertRaises(ValueError):
            fit_pair.fit(self.a, self.a, 2)
        with self.assertRaises(ValueError):
            fit_pair.fit(self.a, self.b, 0)

    def test_kepler_solver_matches_ode(self):
        r = np.array([[35.0, 18.0, 0.0], [42.0, -8.0, 9.0], [0.0, 45.0, 14.0]])
        gm = 4 * np.pi ** 2 * 0.83
        esc = np.sqrt(2 * gm / np.linalg.norm(r, axis=1))
        v = (
            np.array(
                [[0.15, -0.67, 0.1], [0.0, 0.0, 0.999999999999], [0.3, 0.05, -0.2]]
            )
            * esc[:, None]
        )
        dt = np.array([-2.9, 0.0, 1.4, 2.4, 41.0])

        def motion(t, x):
            return np.r_[x[3:], -gm * x[:3] / np.linalg.norm(x[:3]) ** 3]

        for t in (dt[:-1], dt):
            df, dg = wide_orbit.lagrange_offsets(r, v, gm, t)
            for i, state in enumerate(np.column_stack([r, v])):
                for j, day in enumerate(t):
                    truth = solve_ivp(
                        motion, [0, day], state, rtol=1e-12, atol=1e-13
                    ).y[:3, -1]
                    actual = (1 + df[i, j]) * r[i] + (day + dg[i, j]) * v[i]
                    assert_allclose(actual, truth, rtol=0, atol=1e-9)

    def test_bound_identical_predictions(self):
        a, b = self.a, self.b
        report, _ = fit_pair.fit(a, b, 1.7)
        orbit = signals.circles(b, np.array([1 / 60.0]))[0] * 0.02
        out = wide_orbit.check(a, b, report, [orbit, orbit], 17.0, 0.85, 10, 99)
        self.assertEqual(out["log_first_over_zero"], out["log_second_over_zero"])
        self.assertGreater(out["effective_samples"]["zero"], 1)
        with self.assertRaises(ValueError):
            wide_orbit.check(a, b, report, [orbit, orbit], 17.0, -1.0, 10, 99)

    def test_votable_quality_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = self.a, self.b
            first, second = Path(d) / "first.xml", Path(d) / "second.xml"
            first.write_text(example_table(a))
            second.write_text(example_table(b))
            loaded = fit_pair.read_epochs(second)
            self.assertEqual(loaded.n_ccd, 2 * len(b.al))
            assert_allclose(loaded.private, b.private, atol=1e-12)
            assert_allclose(loaded.al, b.al)
            cmd = [
                sys.executable,
                str(SCRIPTS / "fit_pair.py"),
                first.name,
                second.name,
                "--ids",
                a.source,
                b.source,
                "--mass-ratio",
                "2.4",
                "--periods",
                "49",
                "66",
                "--out",
                "new fit",
            ]
            subprocess.run(cmd, check=True, cwd=d, capture_output=True, text=True)
            out = Path(d) / "new fit"
            info = json.loads((out / "summary.json").read_text())
            self.assertAlmostEqual(
                info["shared_parallax_mas"],
                fit_pair.fit(a, b, 2.4)[0]["shared_parallax_mas"],
            )
            with np.load(out / "projections.npz") as z:
                self.assertEqual(z["P_joint"].shape, (len(b.al) - 5, len(b.al)))
            with self.assertRaisesRegex(ValueError, "Source ID"):
                fit_pair.read_epochs(second, a.source)
            second.write_text(
                example_table(b).replace('timescale="TCB"', 'timescale="TT"')
            )
            with self.assertRaisesRegex(ValueError, "TCB"):
                fit_pair.read_epochs(second)


@unittest.skipUnless(
    all(Path(name + "_epoch.xml").exists() for name in "AB"),
    "Local Gaia tables unavailable",
)
class PortableBenchmark(unittest.TestCase):
    def test_cd35_against_archived_results(self):
        a, b = [fit_pair.read_epochs(k + "_epoch.xml") for k in "AB"]
        info, maps = fit_pair.fit(a, b, 0.40 * 1047.35 / 37)
        self.assertEqual(info["matched_scans"]["unique_pairs"], 16)
        self.assertAlmostEqual(
            info["matched_scans"]["residual_correlation"], -0.04959050, places=6
        )
        score = signals.compare_templates(
            a,
            b,
            maps,
            info,
            Path("hoy_orbits.csv"),
            ["one", "two"],
            2460230.86896421,
            44.654,
        )
        assert_allclose(
            [
                info["shared_parallax_mas"],
                score["target"]["second_over_first"],
                score["joint"]["edge_on_snr_first"],
                score["joint"]["edge_on_separation"],
                score["joint_integrated_scales"]["second_over_first"],
            ],
            [44.653146895, 0.975905956, 0.164762331, 0.047626740, 0.978007977],
            atol=1e-8,
            rtol=1e-9,
        )
