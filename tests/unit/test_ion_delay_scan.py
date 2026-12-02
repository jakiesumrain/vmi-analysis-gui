from contextlib import contextmanager
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis.gui.panels.ion_delay_scan import latest_saved_scan, radial_profile, read_scan, scan_figure, scan_job
from vmi_analysis.ion_delay_scan import CSV_NAME, DEFAULT_MOMENTUM_SLOPE, measure, momentum_blocks, run, run_or_reuse
from vmi_analysis.gui.resources import job_access
from vmi_analysis.ion_pipeline import PositionData


class IonDelayScanTests(unittest.TestCase):
    def test_repeat_run_reuses_only_complete_matching_source_results(self):
        def create_result(_, output, __):
            output.mkdir(parents=True)
            (output / CSV_NAME).write_text(
                "folder,delay_mm,delay_ps,count,mean_energy_ev,image,status\n"
                "186_ion,186,1240,1,2,momentum.png,OK\n", encoding="utf-8")
            (output / "momentum.png").write_bytes(b"map")
            return [{"image": "momentum.png"}]

        with TemporaryDirectory() as folder:
            parent = Path(folder)
            source = parent / "dataset"
            delay = source / "186_ion"
            delay.mkdir(parents=True)
            frame = delay / "frame_0001.tpx3"
            frame.write_bytes(b"original")
            values = dict(tof_low=9400, tof_high=10500, mass_u=131.293, center_x=128, center_y=128)
            destination = parent / "results"
            first = scan_job(source, destination, values)
            repeat = scan_job(source, destination, values | {"workers": 2})
            original = Path(first.extra["output"])
            target = Path(repeat.extra["output"])
            self.assertEqual(original.parent, target.parent)
            self.assertIn(source.name, original.parent.name)
            self.assertIn(original.parent, job_access(first).writes)
            settings = json.loads(first.cmd[first.cmd.index("--settings") + 1])
            with patch("vmi_analysis.ion_delay_scan.run", side_effect=create_result) as execute:
                self.assertEqual(run_or_reuse(source, original, settings), original)
                with patch("builtins.print") as log:
                    self.assertEqual(run_or_reuse(source, target, settings | {"workers": 2}), original)
                repeat.consume_output(repeat, log.call_args.args[0])
                self.assertEqual(Path(repeat.extra["output"]), original)
                self.assertEqual(latest_saved_scan(destination, source)[0], original)
                self.assertEqual(execute.call_count, 1)
                self.assertFalse(target.exists())

                self.assertEqual(run_or_reuse(source, target, settings | {"tof_low": 9500}), target)
                (original / "momentum.png").unlink()
                third = original.with_name("run-01234567")
                self.assertEqual(run_or_reuse(source, third, settings), third)
                frame.write_bytes(b"new frame contents")
                fourth = original.with_name("run-89abcdef")
                self.assertEqual(run_or_reuse(source, fourth, settings), fourth)
                self.assertEqual(execute.call_count, 4)

    def test_calibrated_magnitude_uses_signed_offsets_and_tof_only_gates(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dump.h5"
            with h5py.File(path, "w"):
                pass
            hits = (np.array([12, 12, 20], dtype=np.uint16),
                    np.array([5, 5, 10], dtype=np.uint16),
                    np.array([9400., 10500., 11000.]))
            options = dict(tof_low=9400, tof_high=10500, source="pixels", center_x=10, center_y=7,
                           mm_per_pixel=0.5, momentum_slope=DEFAULT_MOMENTUM_SLOPE)
            with patch("vmi_analysis.ion_delay_scan.position_blocks", return_value=iter([hits])):
                (px, py), = momentum_blocks([(path, None, None, None)], options)
        np.testing.assert_allclose(px, [47.72, 47.72])
        np.testing.assert_allclose(py, [-47.72, -47.72])

    def test_unbinned_energy_and_histogram_cover_the_same_hits(self):
        blocks = [(np.array([3., 0.]), np.array([4., 0.])),
                  (np.array([-4.]), np.array([1.]))]
        with patch("vmi_analysis.ion_delay_scan.momentum_blocks", side_effect=lambda *_: iter(blocks)):
            count, energy, edges, image = measure([], {"mass_u": 131.293})
        self.assertEqual(count, 3)
        self.assertAlmostEqual(energy, 0.0011938185, places=10)
        self.assertEqual(image.sum(), count)
        self.assertEqual((edges[0], edges[-1]), (-4, 4))

    def test_empty_gate_has_no_energy_estimate(self):
        with patch("vmi_analysis.ion_delay_scan.momentum_blocks", return_value=iter(())):
            count, energy, _, image = measure([], {})
        self.assertEqual(count, 0)
        self.assertIsNone(energy)
        self.assertEqual(image.sum(), 0)

    def test_radial_profile_groups_map_bins_by_transverse_radius(self):
        edges = np.arange(-2.5, 3.5)
        image = np.zeros((5, 5), dtype=np.int64)
        image[2, 2] = 2
        image[2, 3] = 3
        image[1, 1] = 5
        image[0, 0] = 7
        centers, totals = radial_profile(edges, image)
        np.testing.assert_array_equal(centers, [0.5, 1.5, 2.5])
        np.testing.assert_array_equal(totals, [2, 8, 7])

    def test_energy_normalization_uses_positive_mean_gmd2_at_each_delay(self):
        rows = [dict(folder=str(index), delay_mm=180 + index, delay_ps=1200 + index, count=10,
                     mean_energy_ev=energy, mean_gmd2_na=gmd2)
                for index, (energy, gmd2) in enumerate([(16, "4"), (17, ""), (18, "0"), (None, "1")])]
        raw = scan_figure(rows, 0)
        normalized = scan_figure(rows, 0, normalize_by_gmd2=True)
        self.assertEqual(tuple(raw.data[0].y), (16, 17, 18, None))
        self.assertEqual(tuple(normalized.data[0].y), (4, None, None, None))
        self.assertEqual(normalized.data[0].customdata[0][3], 4)
        self.assertFalse(normalized.data[0].connectgaps)
        self.assertTrue(normalized.layout.yaxis.title.text.endswith("(eV/nA)"))
        self.assertEqual(normalized.layout.xaxis2, raw.layout.xaxis2)


    def test_peak_yields_share_the_momentum_dump_and_apply_the_gmd_gate(self):
        rng = np.random.default_rng(7)
        peak_tofs = np.concatenate([rng.normal(9900, 55, 500), rng.normal(8720, 40, 500)])
        segments = [(None, None, np.array([20., 1.]), 0),
                    (None, None, np.array([30., np.nan, np.inf]), 2)]
        position = PositionData(186.025, np.concatenate([peak_tofs, [9900, 8720]]),
                                np.repeat([0, 1], [len(peak_tofs), 2]),
                                np.concatenate([segment[2] for segment in segments]), [2, 3])
        calls = []

        @contextmanager
        def decode(*args):
            calls.append(args[0])
            yield position.delay_mm, iter(segments)

        peak_options = dict(peaks=[dict(name="Xe+", low=9400, high=10500, center=9900),
                                   dict(name="Xe2+", low=8450, high=9100, center=8720)],
                            gate_gmd=True, gmd_min=0.01, gmd_max=12, gmd_shift=-1,
                            fit_tof="gated", fit_bins=60, window_sigma=3)
        options = dict(tof_low=9400, tof_high=10500, mass_u=131.293, center_x=128, center_y=128,
                       mm_per_pixel=0.4, peak_yields=peak_options)
        with TemporaryDirectory() as folder:
            source = Path(folder)
            sample = source / "Tr186p025_ion"
            sample.mkdir()
            output = source / "results"
            with patch("vmi_analysis.ion_delay_scan.decoded_position", decode), \
                    patch("vmi_analysis.ion_delay_scan.arrivals_at_position", return_value=position) as arrivals, \
                    patch("vmi_analysis.ion_delay_scan.measure",
                          return_value=(1, 0.1, np.array([-1, 1]), np.ones((1, 1)))) as momentum, \
                    patch("vmi_analysis.ion_delay_scan.save_map"), patch("vmi_analysis.ion_delay_scan.save_scan"):
                run(source, output, options)
            _, scan_rows = read_scan(output)
            self.assertEqual(float(scan_rows[0]["mean_gmd2_na"]), 17)
            figure = scan_figure(scan_rows, 0, gmd2=True)
            self.assertEqual(tuple(figure.data[0].y), (17,))
            self.assertEqual(figure.layout.yaxis.title.text, "Mean GMD2 (nA)")
            self.assertEqual(figure.layout.xaxis.title.text, "Delay position (mm)")
            self.assertEqual(figure.layout.xaxis2.title.text, "Delay time (ps)")
            settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["dataset_name"], source.name)
            with (output / "ion-yields.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(calls, [sample])
        self.assertEqual(arrivals.call_args.args[1], segments)
        self.assertEqual(momentum.call_args.args[0], segments)
        self.assertEqual([row["status"] for row in rows], ["OK", "OK"])
        self.assertEqual([row["selected_frames"] for row in rows], ["1", "1"])
        self.assertEqual([float(row["mean_selected_gmd2_na"]) for row in rows], [1., 1.])
        self.assertTrue(all(480 <= int(row["counts"]) <= 500 for row in rows))
