"""Regression checks using the locally validated VOTable, when available."""

import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from inference import read_transits
from robustness import scenarios


@unittest.skipUnless(Path("B_epoch.xml").exists(), "Run fetch.py for the data checks")
class TransitRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_transits()
        cls.models = {(model, rows): P for model, rows, P in scenarios(cls.data)}

    def test_baseline_scale_and_design(self):
        base = self.models["baseline", ""]
        self.assertEqual(base.shape, (10, 16))
        self.assertAlmostEqual(
            np.linalg.norm(base @ self.data.al) / np.sqrt(10), 2.5925061
        )
        for P in self.models.values():
            assert_allclose(P @ self.data.design, 0, atol=1e-12)

    def test_leave_one_visit_out(self):
        skipped = []
        for (name, label), project in self.models.items():
            if name == "omit_visit":
                rows = list(map(int, label.split("+")))
                skipped.extend(rows)
                self.assertEqual(project.shape, (10 - len(rows), 16))
                self.assertTrue((project[:, np.isin(self.data.rows, rows)] == 0).all())
        self.assertCountEqual(skipped, self.data.rows)
        pairs = {
            key for name, key in self.models if name == "omit_visit" and "+" in key
        }
        self.assertEqual(pairs, {"3+6", "11+15", "12+17", "13+14"})
