"""Identifiability, signed areas and paired uncertainties for PES peak fits."""

import csv
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
from nicegui import Client, ui
from scipy.special import voigt_profile

from vmi_analysis import pes_joint as joint
from vmi_analysis.gui import shared
from vmi_analysis.gui.panels.pes_joint_results import component_csv, component_figure, joint_csv, joint_fields, show_joint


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

    def test_constraint_checkbox_is_saved_separately_for_each_tab(self):
        client = Client(ui.page("/_test_pes_joint_options"))
        self.addCleanup(client.delete)
        store = {"pes_julia.method": "joint", "pes_julia.nonnegative": True}
        with client, patch.object(shared, "settings_store", return_value=store):
            pyabel = joint_fields("pes.shots")
            pbasex = joint_fields("pes_julia")
            self.assertFalse(pyabel["nonnegative"].value)
            self.assertTrue(pbasex["nonnegative"].value)
            pyabel["method"].value = "joint"
            pyabel["nonnegative"].value = True
            pbasex["nonnegative"].value = False
            self.assertTrue(store["pes.shots.nonnegative"])
            self.assertFalse(store["pes_julia.nonnegative"])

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

    def test_nonnegative_fit_preserves_feasible_signed_components(self):
        self.assertFalse(self.model["nonnegative"])
        self.model = joint.joint_model(**dict(self.model, nonnegative=True))
        diag, out = self.run_fit()
        self.assertEqual(diag["angular_boundary"], [False, False])
        self.assertEqual(diag["angular_boundary_draws"], [0, 0])
        np.testing.assert_allclose(out["areas"][0], self.areas, atol=1e-6)
        np.testing.assert_allclose(out["background"], self.bg, atol=1e-6)
        self.assertLess(out["stats"][0, 1, 3], 0)
        with self.assertRaisesRegex(ValueError, "true or false"):
            joint.joint_model(**dict(self.model, nonnegative="false"))

    def test_nonnegative_fit_refits_areas_in_every_draw_and_leaves_window_alone(self):
        self.data[:, 1] *= 5
        self.model.update(weighting="diagonal", nonnegative=True)
        self.reference[:, 0, 91] = -10
        diag, out = self.run_fit()
        self.assertEqual(diag["valid"], 12)
        self.assertTrue(diag["angular_boundary"][0])
        self.assertEqual(diag["angular_boundary_draws"][0], 12)
        self.assertFalse(any(diag["negative"]))
        self.assertEqual(out["angular"][0, 0, 90], 0)
        self.assertEqual(out["angular_normalized"][0, 0, 90], 0)
        self.assertLess(out["window"][0, 0, 90], 0)
        # An L=2 peak can reach zero at 90° only at β2 = 2.
        np.testing.assert_allclose(out["parameter_draws"][:, 0, 3], 2., atol=1e-9)
        np.testing.assert_allclose(out["area_draws"][:, 0, 1], 2 * out["area_draws"][:, 0, 0])
        np.testing.assert_array_equal(out["area_draws"][:, 0, 2], 0)
        np.testing.assert_allclose(out["total"], out["components"].sum(axis=0) + out["background"])
        meta = dict(joint=self.model, bootstrap=self.settings, alpha=.5)
        rows = csv.DictReader(io.StringIO(joint_csv(meta, out)))
        self.assertEqual(next(rows)["nonnegative_fit"], "True")

    def test_angular_constraint_handles_multiple_peaks_and_interior_minima(self):
        # Independent components, with a free signed background in the last column.
        target = np.array([[1., 1., -2.], [3., -.6, -1.], [0., 3.5, -3.]])
        active = target != 0
        constraint = joint.AngularConstraint(self.orders, active, 2)
        result = np.zeros_like(target)
        result[active] = constraint.solve(np.eye(active.sum()), target[active])
        np.testing.assert_allclose(result[:, 2], target[:, 2])
        np.testing.assert_allclose(result[:, 0], [1.4, 2.8, 0.], atol=1e-10)
        density = constraint.basis @ result[:, :2]
        self.assertGreaterEqual(density.min(), -1e-10)
        self.assertAlmostEqual(density[:, 1].min(), 0.)
        self.assertGreater(min(density[0, 1], density[-1, 1]), 0.)

    def test_constrained_display_defaults_to_intervals_and_older_fits_keep_standard_errors(self):
        for constrained in (True, False):
            if constrained:
                self.model["nonnegative"] = True
            else:
                del self.model["nonnegative"]
            diag, out = self.run_fit()
            meta = dict(joint=self.model, diagnostics=diag, alpha=.5, shots=40, engine="PyAbel",
                        abel_method="three_point", quadrants=["ul", "ll"], symmetry_axis="both",
                        bootstrap=dict(self.settings, seed=42, block_length=1))
            client = Client(ui.page(f"/_test_pes_joint_results_{constrained}"))
            self.addCleanup(client.delete)
            chart = Mock()
            with client:
                show_joint(meta, out, chart, lambda fig: fig)
                selector = next(field for field in client.elements.values()
                                if isinstance(field, ui.select) and field.value in ("percentile", "se"))
                self.assertEqual(selector.value, "percentile" if constrained else "se")
                polar = chart.return_value.update_figure.call_args.args[0]
                curve = next(trace for trace in polar.data if trace.name == "Legendre")
                self.assertIn("percentile" if constrained else "±1 SE", curve.hovertemplate)

    def test_zero_projection_is_allowed_during_search_but_has_no_final_beta(self):
        constraint = joint.AngularConstraint(self.orders[:2], np.ones((2, 1), dtype=bool), 1)
        target = np.array([-1., .25])
        np.testing.assert_allclose(constraint.solve(np.eye(2), target), 0., atol=1e-12)
        with self.assertRaisesRegex(ValueError, "unresolved peak yield"):
            constraint.solve(np.eye(2), target, final=True)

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
