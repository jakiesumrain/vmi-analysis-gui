"""Identifiability, signed areas and paired uncertainties for PES peak fits."""

import csv
import io
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import voigt_profile

from vmi_analysis import pes_joint as joint
from vmi_analysis.gui.panels.pes_joint_results import component_csv, component_figure, joint_csv


class JointTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(.1, 1.1, 41)
        self.orders = np.array([0, 2, 4])
        self.peaks = [dict(center=.41, window=[.31, .51], name="A"),
                      dict(center=.62, window=[.49, .75], name="B", profile="Voigt",
                           gaussian_fwhm=.16, lorentzian_fwhm=.07)]
        self.model = joint.joint_model(self.peaks, [.1, 1.1], max_order=4, order_limits="2,4")
        self.settings = dict(confidence=.9, replicates=12)
        self.areas = np.array([[1300, 780, 0], [2000, -100, 600]])
        self.bg = np.array([[400, 205], [-12, 16], [22, -10]]) @ np.array([np.ones_like(self.x), self.x])
        profiles = np.array([voigt_profile(self.x-.425, .08, 0), voigt_profile(self.x-.65, .07, .03)])
        y = self.areas.T @ profiles + self.bg
        self.data = np.stack([y] + [y + row for row in np.random.default_rng(1).normal(0, 12, (12, *y.shape))])
        self.reference = joint.window_curves(np.tile(self.areas, (13, 1, 1)), self.orders)

    def run_fit(self):
        return joint.fit_components(self.x, self.orders, self.data, self.reference, self.model, self.settings)

    def test_full_peak_parameters_and_uncertainties(self):
        diag, out = self.run_fit()
        self.assertEqual(diag["valid"], 12)
        np.testing.assert_allclose(out["areas"][0], self.areas, atol=1e-6)
        np.testing.assert_allclose(out["stats"][0, :, 0], [.425, .65], atol=1e-7)
        np.testing.assert_allclose(out["stats"][0, :, 3:], [[.6, 0], [-.05, .3]], atol=1e-8)
        np.testing.assert_allclose(out["background"], self.bg, atol=1e-6)
        np.testing.assert_allclose(out["residual"], 0, atol=1e-6)
        self.assertTrue((out["stats"][1, :, :3] > 0).all())
        draws = out["area_draws"][1:]
        np.testing.assert_allclose(out["stats"][1, :, 3], (draws[:, :, 1]/draws[:, :, 0]).std(axis=0, ddof=1))
        at_zero = draws.sum(axis=2)
        np.testing.assert_allclose(out["angular"][1, :, 0], at_zero.std(axis=0, ddof=1)/(4*np.pi))
        normalized = at_zero / draws[:, :, 0]
        np.testing.assert_allclose(out["angular_normalized"][2, :, 0], np.quantile(normalized, .05, axis=0))
        np.testing.assert_allclose(out["angular"][0], out["window"][0], atol=1e-6)
        meta = dict(joint=self.model, bootstrap=self.settings, alpha=.5)
        rows = list(csv.DictReader(io.StringIO(joint_csv(meta, out))))
        self.assertFalse(any(row["name"] == "A" and row["quantity"] == "β4" for row in rows))
        self.assertEqual(len(list(csv.DictReader(io.StringIO(component_csv(out))))), 3*len(self.x))
        for j in range(len(self.orders)):
            fig = component_figure(out, j, ["A", "B"], "eV")
            np.testing.assert_allclose(np.interp(self.x, fig.data[1].x, fig.data[1].y), out["total"][j])
            np.testing.assert_array_equal(fig.data[-1].y, out["residual"][j])

    def test_ambiguous_and_failed_replicates_do_not_supply_error_bars(self):
        original = joint.ComponentFit.solve
        calls = iter([None, joint.AmbiguousFit("overlap"), ValueError("failed")])

        def fail_two(*args):
            if exc := next(calls, None):
                raise exc
            return original(*args)

        with patch.object(joint.ComponentFit, "solve", fail_two):
            diag, out = self.run_fit()
        self.assertEqual((diag["failed"], diag["ambiguous"], diag["valid"]), (1, 1, 10))
        self.assertTrue(np.isnan(out["stats"][1:4]).all())
        self.assertTrue(np.isnan(out["angular"][1:4]).all())
        self.assertTrue(np.isfinite(out["window"][1:4]).all())

    def test_invalid_inputs_and_negative_density_warning(self):
        for limits in ["1,4", "2", "2,12"]:
            with self.assertRaises(ValueError):
                joint.joint_model(self.peaks, [.1, 1.1], order_limits=limits)
        self.model["weighting"] = "diagonal"
        self.data[:, 1] *= 5
        diag, _ = self.run_fit()
        self.assertTrue(diag["negative"][0])
        self.data[:] = self.data[0]
        with self.assertRaisesRegex(ValueError, "variation"):
            self.run_fit()
