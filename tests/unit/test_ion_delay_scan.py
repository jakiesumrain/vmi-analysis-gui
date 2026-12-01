from contextlib import contextmanager
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis.gui.panels.ion_delay_scan import radial_profile
from vmi_analysis.ion_delay_scan import DEFAULT_MOMENTUM_SLOPE, measure, momentum_blocks, run
from vmi_analysis.ion_pipeline import PositionData


class IonDelayScanTests(unittest.TestCase):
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


    def test_peak_yields_share_the_momentum_dump_and_apply_the_gmd_gate(self):
        rng = np.random.default_rng(7)
        peak_tofs = np.concatenate([rng.normal(9900, 55, 500), rng.normal(8720, 40, 500)])
        position = PositionData(186.025, np.concatenate([peak_tofs, [9900, 8720]]),
                                np.repeat([0, 1], [len(peak_tofs), 2]), np.array([1., 20.]), [2])
        segment = object()
        calls = []

        @contextmanager
        def decode(*args):
            calls.append(args[0])
            yield position.delay_mm, iter([segment])

        peak_options = dict(peaks=[dict(name="Xe+", low=9400, high=10500, center=9900),
                                   dict(name="Xe2+", low=8450, high=9100, center=8720)],
                            gate_gmd=True, gmd_min=0.01, gmd_max=12, gmd_shift=0,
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
            settings = json.loads((output / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["dataset_name"], source.name)
            with (output / "ion-yields.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(calls, [sample])
        self.assertEqual(arrivals.call_args.args[1], [segment])
        self.assertEqual(momentum.call_args.args[0], [segment])
        self.assertEqual([row["status"] for row in rows], ["OK", "OK"])
        self.assertEqual([row["selected_frames"] for row in rows], ["1", "1"])
        self.assertTrue(all(480 <= int(row["counts"]) <= 500 for row in rows))
