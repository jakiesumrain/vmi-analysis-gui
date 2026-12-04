import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vmi_analysis import delay_feature_covariance as analysis
from vmi_analysis.gui.panels.delay_feature_covariance import correlation_figure, delay_feature_job, reference_figure
from vmi_analysis.gui.resources import job_access
from vmi_analysis.ion_pipeline import MM_PER_PS
from vmi_analysis.tof_energy_covariance import ARCHIVE, write_archive


class DelayFeatureTests(unittest.TestCase):
    def test_lag_uses_the_same_ion_rows_on_both_sides_of_frame_gaps(self):
        rng = np.random.default_rng(20)
        residuals = rng.normal(size=(12, 2))
        ids = np.array([1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15])
        segments = np.repeat([0, 1], [8, 4])
        center = np.array([1, 2, 5, 6, 9, 10])
        actual_centers = analysis.shifted_centers(ids, segments, 1)
        np.testing.assert_array_equal(actual_centers, center)
        result = analysis.shifted_check(residuals, actual_centers, 1)
        for value, lag in zip(result, (0, -1, 1), strict=True):
            self.assertAlmostEqual(value, np.corrcoef(residuals[center, 0], residuals[center + lag, 1])[0, 1])

    def test_bootstrap_refits_gmd2_and_keeps_original_neighbors(self):
        rng = np.random.default_rng(24)
        ids = np.r_[0:9, 12:24]
        segments = np.zeros(len(ids), dtype=int)
        centers = np.r_[1:8, 10:20]
        gmd2 = rng.normal(size=len(ids))
        ion = 2 * gmd2 + rng.normal(size=len(ids))
        electron = -gmd2 + .3 * ion + rng.normal(size=len(ids))
        options = dict(lag=1, replicates=40, block=2, seed=7)
        result = analysis.acquisition_statistics(ion, electron, gmd2, ids, segments, **options)

        design = np.column_stack((np.ones(len(ids)), gmd2))
        signals = np.column_stack((ion, electron))
        draws = []
        for sample in analysis.bootstrap_shots(ids, segments, 40, 2, 7):
            sample = np.asarray(sample)
            fit, *_ = np.linalg.lstsq(design[sample], signals[sample], rcond=None)
            residuals = signals - design @ fit
            common = sample[np.isin(sample, centers)]
            matched = np.corrcoef(*residuals[sample].T)[0, 1]
            shifted = [np.corrcoef(residuals[common, 0], residuals[common + lag, 1])[0, 1] for lag in (0, -1, 1)]
            draws.append([matched, *shifted])
        disabled = analysis.acquisition_statistics(ion, electron, gmd2, ids, segments,
                                                   **dict(options, replicates=0))
        for key, draw in zip(("correlation", *analysis.SHIFT_KEYS), np.array(draws).T, strict=True):
            prefix = "" if key == "correlation" else f"{key}_"
            lo, hi = np.percentile(draw, [2.5, 97.5])
            self.assertAlmostEqual(result[prefix + "se"], draw.std(ddof=1))
            self.assertAlmostEqual(result[prefix + "lo95"], lo)
            self.assertAlmostEqual(result[prefix + "hi95"], hi)
            self.assertEqual(result[key], disabled[key])
            for statistic in ("se", "lo95", "hi95"):
                self.assertIsNone(disabled[prefix + statistic])

    def test_repeat_reference_differences_use_one_value_per_scan(self):
        runs = [{"acquisitions": [{"delay_mm": 0, "correlation": .2}, {"delay_mm": 1, "correlation": .3},
                                  {"delay_mm": 1, "correlation": .5}]},
                {"acquisitions": [{"delay_mm": 0, "correlation": .4}, {"delay_mm": 1, "correlation": .8}]},
                {"acquisitions": [{"delay_mm": 1, "correlation": -.8}]}]
        reference, target = analysis.reference_differences(runs, 0, replicates=100, seed=0)
        self.assertEqual(reference["mean_delta_r"], 0)
        self.assertEqual(target["repeats"], 2)
        self.assertAlmostEqual(target["mean_delta_r"], .3)
        self.assertAlmostEqual(target["lo95"], .2)
        self.assertAlmostEqual(target["hi95"], .4)
        self.assertNotIn("delta_r", runs[-1]["acquisitions"][0])

    def test_job_tracks_matched_features_from_saved_acquisitions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runs = [root / "repeat-a", root / "repeat-b"]
            rng = np.random.default_rng(21)
            n = 80
            for run in runs:
                for position, scale in ((185.95, 0.), (186.05, 3.)):
                    folder = run / str(position)
                    folder.mkdir(parents=True)
                    ion = rng.poisson(8, size=n)
                    gmd2 = rng.normal(5, 1, size=n)
                    electron = scale * ion + 3 * gmd2 + rng.normal(0, 2, size=n)
                    axes = dict(tof_edges_ns=np.array([9800., 10100.]), electron_edges_ev=np.array([0., 15.]))
                    shots = dict(tof_counts=ion[:, None], electron_yields=electron[:, None], gmd2_na=gmd2,
                                 ion_frame=np.arange(n), electron_shot=np.arange(n), segment=np.zeros(n),
                                 **{"4d_yield": rng.normal(size=n)})
                    write_archive(folder / ARCHIVE, dict(replicates=0, block=1, seed=0, delay_mm=position), axes, shots)
            with patch("vmi_analysis.gui.shared.generated_dir", return_value=root / "cache"):
                job = delay_feature_job("\n".join(map(str, runs)), (9800, 10100), (0, 15), 1, 185.95, 186.05, 40, 10)
            self.assertEqual(job_access(job).reads, set(runs))
            completed = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(Path(job.extra["result"]).read_text(encoding="utf-8"))
            for scan in report["runs"]:
                reference, feature = scan["acquisitions"]
                self.assertGreater(feature["correlation"], .9)
                self.assertAlmostEqual(feature["delta_r"], feature["correlation"] - reference["correlation"])
                self.assertEqual(feature["lag_shots"], n - 2)
                self.assertLess(abs(feature["lag_plus"]), .3)
                self.assertIsNotNone(feature["lo95"])
            self.assertEqual(report["differences"][1]["repeats"], 2)
            matched = correlation_figure(report)
            shifted = correlation_figure(report, shifted=True, show_interval=False)
            difference = reference_figure(report)
            self.assertEqual(list(matched.data[-2].x), [185.95, 186.05])
            shift_traces = [trace for trace in shifted.data if trace.xaxis != "x2"]
            self.assertEqual(len(shift_traces), 6)
            matched_colors = [trace.line.color for trace in matched.data if trace.name and trace.name.startswith("Scan ")]
            for i, group in enumerate((shift_traces[:3], shift_traces[3:])):
                self.assertEqual(len({trace.line.color for trace in group}), 3)
                self.assertEqual(group[0].line.color, matched_colors[i])
            for shifted_mode, count in ((False, 2), (True, 6)):
                figure = correlation_figure(report, shifted=shifted_mode, show_sigma=True, show_interval=True)
                self.assertEqual(sum(trace.fill == "tonexty" for trace in figure.data), count)
                self.assertEqual(sum(trace.error_y.array is not None for trace in figure.data), count)
            self.assertEqual(difference.data[-2].y[0], 0)
            self.assertEqual(difference.layout.shapes[0].x0, 185.95)
            for figure in (matched, shifted, difference):
                self.assertEqual(figure.layout.xaxis.side, "top")
                self.assertEqual(figure.layout.xaxis.title.text, "Delay position (mm)")
                self.assertEqual(figure.layout.xaxis2.side, "bottom")
                self.assertEqual(figure.layout.xaxis2.title.text, "Delay time (ps)")
                self.assertEqual(figure.layout.xaxis2.matches, "x")
                ticks = figure.layout.xaxis2
                self.assertIn("0", ticks.ticktext)
                for position, delay in zip(ticks.tickvals, ticks.ticktext, strict=True):
                    self.assertAlmostEqual(position, 186.05 + float(delay) * MM_PER_PS)
