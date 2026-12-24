"""Checks of the joint Gaia likelihood, the geometry and wide-orbit expansion."""

import math
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from bound_ab import derivatives
from compare_hoy import orientations, read_orbits, template
from joint_ab import (
    MA,
    MB,
    design,
    fit_pair,
    load_pair,
    matches,
    radial,
    reduce_fit,
    rms_fit,
)


class JointMath(unittest.TestCase):
    def test_whitened_injection(self):
        rng = np.random.default_rng(29)
        n, m = 25, 8
        H = rng.normal(size=(n, 5))
        H[-m:, 3:] = 0.0
        H[:-m, :2] = 0.0
        L = np.eye(n) + 0.03 * rng.normal(size=(n, n))
        C = L @ L.T
        s = rng.normal(size=m)
        y = H @ rng.normal(size=5) + np.r_[np.zeros(n - m), s]
        fit = reduce_fit(H, y, C, m)
        self.assertEqual(fit.project.shape, (m - 2, m))
        assert_allclose(fit.y, fit.project @ s, atol=2e-13)
        # Propagate the full noise covariance into the reduced space.
        R = np.array([reduce_fit(H, v, C, m).y for v in np.eye(n)]).T
        assert_allclose(R @ C @ R.T, np.eye(m - 2), atol=1e-12)

    def test_newtonian_short_arc(self):
        gm = 4 * np.pi ** 2 * (MA + MB) * 44.654 ** 3
        r = np.array([-2583.0, -1413.0, 0.0])
        for v in (np.array([31.0, -5.0, 3.0]), np.array([27.0, 15.0, -8.0])):
            deriv = derivatives(r, v, gm)

            def motion(t, x):
                return np.r_[x[3:], -gm * x[:3] / np.linalg.norm(x[:3]) ** 3]

            for dt in (-2.68, 2.52):
                ode = solve_ivp(motion, [0, dt], np.r_[r, v], rtol=1e-12, atol=1e-13)
                est = (
                    r
                    + v * dt
                    + sum(
                        d * dt ** n / math.factorial(n) for n, d in enumerate(deriv, 2)
                    )
                )
                assert_allclose(est, ode.y[:3, -1], rtol=0, atol=2e-5)


@unittest.skipUnless(
    all(Path(f"{label}_epoch.xml").is_file() for label in "AB"),
    "Run fetch.py --gaia-only --both first",
)
class JointEpochs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, b, sep = load_pair()
        cls.a, cls.b, cls.sep = a, b, sep
        cls.sa = rms_fit(
            np.column_stack([a.design, radial(a, sep / np.linalg.norm(sep))]), a.al
        )
        cls.sb = rms_fit(b.design, b.al)
        cls.fit = fit_pair(a, b, sep, cls.sa, cls.sb)

    def test_pairs_and_barycentre(self):
        a, b = self.a, self.b
        j, dt, angle = matches(a, b)
        self.assertEqual((len(a.al), len(b.al), len(set(j))), (84, 16, 16))
        self.assertLess(max(abs(dt)), 3.52)
        self.assertLess(max(abs(angle)), 0.00057)
        H = design(a, b, self.sep)
        assert_allclose(H[: len(a.al), 4:8], -MB / (MA + MB) * a.design[:, :4])
        assert_allclose(H[len(a.al) :, 4:8], MA / (MA + MB) * b.design[:, :4])
        u = self.sep / np.linalg.norm(self.sep)
        assert_allclose(H[: len(a.al), -1], radial(a, u))
        assert_allclose(H[len(a.al) :, -1], -MA / MB * radial(b, u))

    def test_full_refit(self):
        a, b = self.a, self.b
        fit = self.fit
        self.assertEqual(fit.project.shape, (11, 16))
        assert_allclose(fit.project @ b.design[:, [0, 1, 2, 3, 5]], 0, atol=1e-12)
        assert_allclose(
            [self.sa, self.sb, fit.beta[8]],
            [0.038811744, 2.592506098, 44.653146895],
            atol=1e-8,
        )
        H = design(a, b, self.sep)
        sd = np.repeat([self.sa / self.sb, 1], [len(a.al), len(b.al)])

        def rss(s):
            y = np.r_[a.al, b.al - s]
            return np.linalg.lstsq(H / sd[:, None], y / sd, rcond=None)[1][0]

        ci, node, _ = orientations(3)
        for key in ("one", "two"):
            signals = template(b, read_orbits()[key], ci, node)
            full = [rss(s) - rss(0.0) for s in signals]
            reduced = ((fit.y - signals @ fit.project.T) ** 2).sum(1) - fit.y @ fit.y
            assert_allclose(full, reduced, atol=2e-9, rtol=1e-9)

    def test_linear_limit_is_shared_parallax(self):
        # A mass-ratio change is just a reparametrization without curvature.
        args = (self.a, self.b, self.sep, self.sa, self.sb)
        f = fit_pair(*args, curvature="linear")
        g = fit_pair(*args, curvature="linear", ma=2 * MA)
        assert_allclose(f.project.T @ f.project, g.project.T @ g.project, atol=1e-12)
        assert_allclose(f.project.T @ f.y, g.project.T @ g.y, atol=1e-10)
