"""Numerical checks independent of the public archives."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from inference import Draws, quant
from robustness import (
    integrate_pairs,
    likelihood,
    null_tail,
    residual_map,
    tail_coefficients,
    visit_ids,
)


class ProjectedLikelihood(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.groups = np.repeat(np.arange(6), 2)
        self.design = rng.normal(size=(12, 4))
        self.y = rng.normal(size=12)
        self.signal = rng.normal(size=(17, 12))

    def test_unsorted_visits(self):
        assert_array_equal(
            visit_ids(np.array([5.1, 1.0, 2.25, 5.0, 1.25])), [2, 0, 1, 2, 0]
        )

    def test_original_equal_weight_model(self):
        H = self.design
        R = np.eye(len(H)) - H @ np.linalg.pinv(H)
        rss = np.sum(((self.y - self.signal) @ R) ** 2, axis=1)
        expected = (rss / np.sum((self.y @ R) ** 2)) ** (-4)
        P = residual_map(H, self.groups)
        assert_allclose(likelihood(P @ self.y, self.signal @ P.T), expected)

    def test_fixed_noise_likelihood(self):
        P = residual_map(self.design, self.groups)
        y, signal = P @ self.y, self.signal @ P.T
        chi0 = np.linalg.norm(y / 2.59) ** 2
        chi = np.linalg.norm((y - signal) / 2.59, axis=1) ** 2
        assert_allclose(likelihood(y, signal, 2.59), np.exp(0.5 * (chi0 - chi)))

    def test_correlated_gls_against_normal_equations(self):
        H, g = self.design, self.groups
        cov = 0.4 * np.eye(len(g)) + 0.6 * (g[:, None] == g)
        W = np.linalg.inv(cov)
        precision = W - W @ H @ np.linalg.solve(H.T @ W @ H, H.T @ W)
        P = residual_map(H, g, 0.6)
        assert_allclose(P @ H, 0, atol=1e-13)
        assert_allclose(P @ cov @ P.T, np.eye(8), atol=1e-13)
        assert_allclose(P.T @ P, precision, atol=1e-13)

    def test_pair_integral_against_direct_gls(self):
        # Full GLS at each quadrature node, including the volume for the
        # nuisance coefficients. This uses a separate 128-point integration.
        H, g = self.design, self.groups
        P = residual_map(H, g)
        ratios = integrate_pairs(P @ self.y, self.signal @ P.T, P, g)
        vectors = np.vstack([self.y - self.signal, self.y])
        reference = np.zeros((2, len(vectors)))
        x, weights = np.polynomial.legendre.leggauss(128)
        for rho, w in zip((1 + x) / 2, weights / 2):
            C = (1 - rho) * np.eye(len(g)) + rho * (g[:, None] == g)
            W = np.linalg.inv(C)
            normal = H.T @ W @ H
            beta = np.linalg.solve(normal, H.T @ W @ vectors.T)
            r = vectors.T - H @ beta
            rss = np.sum(r * (W @ r), axis=0)
            factor = w / np.sqrt(np.linalg.det(C) * np.linalg.det(normal))
            reference[0] += factor * rss ** (-len(P) / 2)
            reference[1] += factor * np.exp(-rss / (2 * 2.59 ** 2))
        assert_allclose(ratios, reference[:, :-1] / reference[:, -1:], rtol=1e-6)

    def test_invalid_models(self):
        with self.assertRaises(ValueError):
            residual_map(self.design, self.groups, 1)
        with self.assertRaises(ValueError):
            residual_map(np.ones((12, 2)), self.groups)
        with self.assertRaises(ValueError):
            residual_map(np.eye(12), self.groups)


class OrbitAndCalibration(unittest.TestCase):
    def test_mass_function(self):
        inc = np.deg2rad([3.5, 10, 45, 90])
        mass = np.array([23.0, 6.0, 1.5, 1.0])
        mf = (mass * np.sin(inc)) ** 3 / (37 + mass) ** 2
        draws = Draws(1, inc, mf, np.empty((4, 0)))
        assert_allclose(draws.mass(), mass, rtol=1e-10)

    def test_tail_interpolation(self):
        m = np.array([5.0, 2.0, 4.0, 6.0, 1.0])
        w = np.array([2.0, 3.0, 1.0, 1.0, 2.0])
        for q in [0.45, 0.6, 0.95]:
            limit = quant(m, w, q)
            self.assertAlmostEqual(tail_coefficients(m, limit) @ w / w.sum(), 1 - q)

    def test_blocked_null_against_direct_likelihood(self):
        rng = np.random.default_rng(100)
        n, count, seed = 8200, 131, 31
        y = rng.normal(size=4)
        signal = rng.normal(size=(n, len(y)))
        m, si = rng.uniform(size=(2, n))
        limit = quant(m, si * likelihood(y, signal), 0.95)
        coeff = tail_coefficients(m, limit)
        fractions = null_tail(y, signal, si, coeff, count, seed)
        directions = np.random.default_rng(seed).normal(size=(count, len(y)))
        for j in [0, 1, 127, 128, 130]:
            fake = directions[j] * np.linalg.norm(y) / np.linalg.norm(directions[j])
            w = si * likelihood(fake, signal)
            self.assertAlmostEqual(fractions[j], coeff @ w / w.sum(), places=10)
            self.assertEqual(fractions[j] >= 0.05, quant(m, w, 0.95) >= limit)


if __name__ == "__main__":
    unittest.main()
