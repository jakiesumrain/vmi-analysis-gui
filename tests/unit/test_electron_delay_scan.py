import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vmi_analysis.gui.panels.electron_delay_scan import (
    electron_window_yields, electron_yield_figure, fit_asls_baseline, match_ion_gmd2, spectrum_figure,
)


class ElectronDelayScanTests(unittest.TestCase):
    def test_integrates_nonuniform_samples_and_subtracts_endpoint_line(self):
        energy = [0.1, 5, 16, 21, 22, 24, 28, 31]
        intensity = [2, 2, 2, 2, 2, 8, 5, 5]
        low, high, ratio = electron_window_yields(energy, intensity)["endpoint"]
        self.assertAlmostEqual(low, 29.8)
        self.assertAlmostEqual(high, 15)
        self.assertAlmostEqual(ratio, 15 / 29.8)

    def test_missing_window_endpoint_leaves_a_gap_and_negative_peak_is_retained(self):
        self.assertEqual(electron_window_yields([1, 15, 22, 27], [2, 2, 2, 2])["endpoint"], (28., None, None))
        self.assertEqual(electron_window_yields([0, 15, 22, 25, 28], [0, 0, 2, 1, 2])["endpoint"], (0., -3., None))

    def test_four_scenarios_share_the_asls_residual_and_have_distinct_denominators(self):
        energy = [0, 15, 22, 25, 28]
        intensity = [3, 3, 2, 6, 2]
        scenario = electron_window_yields(energy, intensity, asls=[1, 1, 1, 1, 1])
        self.assertEqual(scenario["raw"], (45., 24., 24/45))
        self.assertEqual(scenario["endpoint"], (45., 12., 12/45))
        self.assertEqual(scenario["asls_upper"], (45., 18., 18/45))
        self.assertEqual(scenario["asls_both"], (30., 18., 18/30))

    def test_calibrated_spectrum_initially_hides_baselines_and_energy_windows(self):
        energy, intensity = [0, 15, 22, 25, 28], [3, 3, 2, 6, 2]
        baseline = fit_asls_baseline(intensity)
        fig = spectrum_figure((energy, intensity), True, {"x": {}, "y": {}}, asls=baseline)
        self.assertEqual(tuple(trace.name for trace in fig.data[1:]), ("AsLS baseline", "Endpoint baseline"))
        self.assertEqual(tuple(trace.visible for trace in fig.data[1:]), (False, False))
        self.assertEqual([(shape.x0, shape.x1, shape.visible) for shape in fig.layout.shapes],
                         [(0, 15, False), (22, 28, False)])

    def test_delay_figures_use_matching_axes_and_preserve_failed_delays(self):
        points = [(184, "second", None, None, None), (183, "first", 12, 3, 0.25)]
        yields = electron_yield_figure(points)
        ratio = electron_yield_figure(points, ratio=True)
        self.assertEqual(tuple(yields.data[0].y), (12, None))
        self.assertEqual(tuple(yields.data[1].y), (3, None))
        self.assertEqual(yields.layout.yaxis2.side, "right")
        self.assertEqual(tuple(ratio.data[0].y), (0.25, None))
        self.assertFalse(ratio.data[0].connectgaps)
        self.assertEqual(ratio.layout.xaxis2, yields.layout.xaxis2)
        self.assertEqual(ratio.layout.xaxis2.title.text, "Delay time (ps)")
        self.assertEqual(ratio.layout.xaxis.title.text, "Delay position (mm)")

    def test_ion_gmd2_matches_by_position_and_normalizes_both_curves(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ion-delay-energy.csv"
            path.write_text(
                "delay_mm,mean_gmd2_na\n"
                "183.399994,12\n184.6,0\n185.835,4\n185.835010,5\n186.1053,10\n",
                encoding="utf-8")
            matches = match_ion_gmd2(path, [183.4, 184.6, 185.835, 186.105])
            self.assertEqual(matches, {183.4: 12})
            path.write_text("delay_mm,mean_energy_ev\n183.4,4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mean_gmd2_na"):
                match_ion_gmd2(path, [183.4])
        points = [(183.4, "first", 120, 30, 0.25), (184.6, "second", 60, 60, 1)]
        yields = electron_yield_figure(points, gmd2_by_delay=matches)
        ratio = electron_yield_figure(points, ratio=True, gmd2_by_delay=matches)
        self.assertEqual(tuple(yields.data[0].y), (10, None))
        self.assertEqual(tuple(yields.data[1].y), (2.5, None))
        self.assertIn("arb. units/nA", yields.layout.yaxis2.title.text)
        self.assertEqual(tuple(ratio.data[0].y), (0.25, 1))
