"""Tests for the Gaia-only period search. No RV table is needed."""

import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from gaia_search import fit_peak, grid, orbit_columns, scan
from inference import read_transits
from robustness import residual_map, visit_ids


class SyntheticSearch(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.times = np.sort(rng.uniform(0, 1500, 16))
        self.angle = rng.uniform(-np.pi, np.pi, 16)
        x, z = np.sin(self.angle), np.cos(self.angle)
        self.H = np.column_stack(
            [
                x,
                z,
                x * self.times / 365.25,
                z * self.times / 365.25,
                rng.normal(size=(16, 2)),
            ]
        )
        self.P = residual_map(self.H, np.arange(16))
        self.freq = np.array([0.002, 0.01, 0.05, 0.1, 0.3, 1.0, 2.0, 4.0])

    def test_exact_signal_and_nuisance_removal(self):
        p = 0.3
        phase = 2 * np.pi * p * self.times + 0.7
        signal = 1.8 * (
            np.cos(phase) * np.cos(self.angle - 1.4)
            - 0.25 * np.sin(phase) * np.sin(self.angle - 1.4)
        )
        y = self.P @ (signal + self.H @ np.arange(6))
        power, _, peaks, best = scan(
            self.times, self.angle, self.P, self.freq, y, y[None, :]
        )
        self.assertAlmostEqual(power.max(), 1)
        self.assertAlmostEqual(peaks.max(), 1, places=5)
        self.assertEqual(best[0], p)
        self.assertAlmostEqual(fit_peak(self.times, self.angle, self.P, y, p), 1.8)

    def test_blocked_trials_against_direct_multivariate_fit(self):
        rng = np.random.default_rng(123)
        # Exercise both frequency and trial block boundaries.
        freq = np.r_[self.freq, np.linspace(1.01, 3.98, 1035)]
        freq.sort()
        raw = rng.normal(size=(16, 1026))
        y = (self.P @ raw).T
        power, bands, peaks, which = scan(self.times, self.angle, self.P, freq, y[0], y)
        assert_array_equal(np.concatenate(bands), np.arange(len(freq)))
        ids = [0, 1023, 1024, 1025]
        base = raw[:, ids]
        ss0 = np.linalg.lstsq(self.H, base, rcond=None)[1]
        ref = []
        for Z in orbit_columns(self.times, self.angle, freq):
            ss = np.linalg.lstsq(np.column_stack([self.H, Z]), base, rcond=None)[1]
            ref.append(1 - ss / ss0)
        ref = np.array(ref)
        assert_allclose(power, ref[:, 0], atol=1e-11)
        for row, b in enumerate(bands):
            assert_allclose(peaks[row, ids], ref[b].max(0), atol=5e-7)
        assert_array_equal(which[ids], freq[ref.argmax(0)])

    def test_frequency_grid(self):
        a = grid(1719.472)
        self.assertAlmostEqual(a[0], 1 / 1719.472)
        self.assertEqual(a[-1], 4.0)
        self.assertTrue(np.all(np.diff(a) > 0))
        self.assertLessEqual(np.diff(a).max(), 1 / (32 * 1719.472) + 1e-13)


@unittest.skipUnless(
    Path("B_epoch.xml").is_file(), "Run fetch.py --gaia-only for this check"
)
class GaiaRegression(unittest.TestCase):
    def test_short_period_fit(self):
        d = read_transits()
        times = d.jd - d.jd.min()
        p = residual_map(d.design, visit_ids(d.days))
        frequency = 1 / 0.38515134010599
        col = orbit_columns(times, d.angle, np.array([frequency]))[0]
        b = np.linalg.lstsq(np.column_stack([d.design, col]), d.al, rcond=None)[0]
        self.assertAlmostEqual(b[4], 42.0331, places=3)
        self.assertAlmostEqual(
            fit_peak(times, d.angle, p, p @ d.al, frequency), 5.8710, places=3
        )


if __name__ == "__main__":
    unittest.main()
