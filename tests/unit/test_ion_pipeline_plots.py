import unittest

from vmi_analysis.gui.panels.ion_delay_scan import scan_figure, yield_gmd2_by_folder
from vmi_analysis.gui.panels.ion_pipeline import ratio_figure, yield_figure


def measurement(folder, peak, delay, value, status="OK"):
    return dict(folder=folder, peak=peak, delay_mm=str(delay), hits_per_frame=str(value),
                status=status, counts="10", selected_frames="5", poisson_error="0.6")


class IonPipelinePlotTests(unittest.TestCase):
    def test_ratio_pairs_by_folder_and_keeps_undefined_gaps(self):
        rows = [measurement("run-b", "A", 10, 8), measurement("run-a", "B", 10, 2),
                measurement("run-a", "A", 10, 6), measurement("run-b", "B", 10, 4),
                measurement("zero", "A", 20, 1), measurement("zero", "B", 20, 0),
                measurement("missing", "A", 30, 1),
                measurement("failed", "A", 40, 1), measurement("failed", "B", 40, 2, "Fit failed"),
                measurement("zero-numerator", "A", 50, 0), measurement("zero-numerator", "B", 50, 2)]
        trace = ratio_figure(rows, "A", "B").data[0]
        self.assertEqual(dict(zip(trace.customdata, trace.y)),
                         {"run-a": 3, "run-b": 2, "zero": None, "missing": None,
                          "failed": None, "zero-numerator": 0})
        self.assertFalse(trace.connectgaps)
        reverse = ratio_figure(rows[:4], "B", "A").data[0]
        self.assertEqual(dict(zip(reverse.customdata, reverse.y)), {"run-a": 1/3, "run-b": 0.5})

    def test_comparison_has_independent_scales_and_converted_delay_ticks(self):
        rows = [measurement("a", "A", 10, 2), measurement("a", "B", 10, 0),
                measurement("b", "B", 20, "", "Fit failed")]
        options = {"peaks": [{"name": "A"}, {"name": "B"}], "source": "pixels"}
        combined = yield_figure(rows, options, ["A", "B"])
        single = yield_figure(rows, options, ["B"])
        self.assertEqual(tuple(single.data[0].y), (0, None))
        self.assertEqual(tuple(single.data[0].error_y.array), (0.6, 0.6))
        self.assertEqual((combined.data[0].yaxis, combined.data[1].yaxis), ("y", "y2"))
        self.assertEqual(combined.layout.yaxis2.side, "right")
        self.assertEqual(combined.layout.xaxis.side, "top")
        self.assertEqual(combined.layout.xaxis2.side, "bottom")
        for mm, ps in zip(combined.layout.xaxis2.tickvals, combined.layout.xaxis2.ticktext, strict=True):
            self.assertAlmostEqual(mm, float(ps) * 0.15)
        logarithmic = yield_figure(rows, options, ["A", "B"], ["linear", "log"])
        self.assertEqual((logarithmic.layout.yaxis.type, logarithmic.layout.yaxis2.type), ("linear", "log"))
        self.assertEqual(tuple(logarithmic.data[1].y), (None, None))

    def test_normalization_uses_folder_and_yield_shot_population(self):
        rows = [dict(measurement("a", "Xe+", 10, 12), mean_selected_gmd2_na="3"),
                dict(measurement("a", "Xe2+", 10, 6), mean_selected_gmd2_na="3"),
                measurement("b", "Xe+", 10, 8), measurement("c", "Xe+", 20, 6),
                measurement("d", "Xe+", 30, 8)]
        scan_rows = [dict(folder="a", mean_gmd2_na="4"), dict(folder="b", mean_gmd2_na="8"),
                     dict(folder="c", mean_gmd2_na="0"), dict(folder="d", mean_gmd2_na="nan")]
        self.assertEqual(yield_gmd2_by_folder(scan_rows, rows, gated=False), {"a": 4, "b": 8})
        self.assertEqual(yield_gmd2_by_folder(scan_rows, rows[2:], gated=True), {})
        means = yield_gmd2_by_folder(scan_rows, rows, gated=True)
        self.assertEqual(means, {"a": 3})
        fig = yield_figure(rows, {"source": "pixels"}, ["Xe+", "Xe2+"], gmd2_by_folder=means)
        self.assertEqual(tuple(fig.data[0].y), (4, None, None, None))
        self.assertEqual(tuple(fig.data[1].y), (2,))
        self.assertAlmostEqual(fig.data[0].error_y.array[0], 0.2)
        self.assertEqual(tuple(fig.data[0].error_y.array[1:]), (None, None, None))
        self.assertEqual(fig.data[1].customdata[0][3], 3)
        self.assertTrue(fig.layout.yaxis.title.text.endswith("per nA"))
        self.assertTrue(fig.layout.yaxis2.title.text.endswith("per nA"))


    def test_yield_and_energy_use_matching_delay_axes_with_dense_ticks(self):
        delays = (182.2, 184.05, 188.2)
        zero = 182
        yields = [measurement(str(delay), "Xe+", delay, 2) for delay in delays]
        energies = [dict(folder=str(delay), delay_mm=delay, delay_ps=(delay - zero) / 0.15, count=10,
                         mean_energy_ev=0.39) for delay in delays]
        comparison = yield_figure(yields, {"source": "pixels"}, ["Xe+"], zero_mm=zero, delay_scan=True)
        energy = scan_figure(energies, zero)
        self.assertEqual(comparison.layout.xaxis, energy.layout.xaxis)
        self.assertEqual(comparison.layout.xaxis2, energy.layout.xaxis2)
        self.assertEqual(energy.layout.xaxis.title.text, "Delay position (mm)")
        self.assertEqual(energy.layout.xaxis2.title.text, "Delay time (ps)")
        self.assertFalse(energy.layout.xaxis.showgrid)
        self.assertTrue(energy.layout.xaxis2.showgrid)
        self.assertEqual(energy.layout.xaxis2.title.font.size, 22)
        self.assertEqual(energy.layout.xaxis2.tickfont.size, 19)
        self.assertGreaterEqual(energy.layout.xaxis.nticks, 14)
        self.assertGreater(len(energy.layout.xaxis2.tickvals), 8)


if __name__ == "__main__":
    unittest.main()
