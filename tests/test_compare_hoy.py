import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from compare_hoy import (
    EPOCH,
    compare,
    coordinates,
    orientations,
    read_orbits,
    scale,
    signal,
    template,
)
from inference import read_transits
from robustness import scenarios


class HoyTemplates(unittest.TestCase):
    def test_published_phase_convention(self):
        # First point in each authors' temp_dataAllKep.csv, using the common
        # centered velocity from temp_data.csv and fitted instrumental offsets.
        models = read_orbits()
        for key, offset, expected in [
            ("one", -86.77770520159984, 51.487510620299446),
            ("two", -87.86037800680049, 65.68185409240337),
        ]:
            model = offset
            for params in models[key]:
                _, K, _, e, w = params
                u, _, den = coordinates(np.array([EPOCH]), params)
                model += K * (u[0] / den[0] + e * np.cos(w))
            self.assertAlmostEqual(-63.19606019391304 - model, expected, places=8)

    def test_projected_semimajor_axes(self):
        m = read_orbits()
        assert_allclose(
            [scale(p) for p in m["one"] + m["two"]],
            [0.2154658487, 0.215317933, 0.03404886901],
            rtol=1e-8,
        )

    def test_isotropic_measure(self):
        ci, node, w = orientations(48)
        assert_allclose(
            [w.sum(), w @ ci, w @ (ci ** 2), w @ np.cos(node)],
            [1, 0, 1 / 3, 0],
            atol=1e-12,
        )


@unittest.skipUnless(Path("B_epoch.xml").is_file(), "Run fetch.py --gaia-only first")
class HoyComparison(unittest.TestCase):
    def test_direct_sky_fit(self):
        data, m = read_transits(), read_orbits()
        P = next(scenarios(data))[2]
        ci, node, w = orientations(4)
        a, b = [template(data, m[label], ci, node) for label in ("one", "two")]

        def rss(arr):
            return np.linalg.lstsq(data.design, arr.T, rcond=None)[1]

        def integral(s):
            return w @ (rss(data.al - s) / rss(data.al)) ** (-5)

        r1, r2 = integral(a), integral(b)
        assert_allclose(compare(P, data, a, b, w), [r1, r2, r2 / r1], rtol=1e-11)
        assert_allclose(compare(P, data, a, a, w)[2], 1)
        assert_allclose(signal(data, m["one"][0], ci, node + np.pi), -a, atol=1e-12)
