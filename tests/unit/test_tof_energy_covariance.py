from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis import tof_energy_covariance as scan
from vmi_analysis.gui.panels.tof_energy_covariance import archives, find_saved_maps, map_figure
from vmi_analysis.ion_pipeline import PositionData
from vmi_analysis.shot_covariance import partial_covariance
from vmi_analysis.shot_pairing import CameraFrame, ShotPairs


class TofEnergyCovarianceTests(unittest.TestCase):
    def test_maps_match_independent_residual_fits_and_preserve_the_integrated_trace(self):
        rng = np.random.default_rng(42)
        gmd = rng.normal(size=500)
        ion = rng.poisson(2, size=(500, 4))
        electron = 2 * gmd[:, None] + ion @ rng.normal(size=(4, 6)) + rng.normal(size=(500, 6))
        band = electron[:, 4:].sum(axis=1)
        maps = scan.partial_maps(ion, electron, gmd, band)
        for matrix, controls in zip(maps, [gmd[:, None], np.column_stack((gmd, band))], strict=True):
            expected = np.stack([partial_covariance(column, electron, controls) for column in ion.T])
            np.testing.assert_allclose(matrix, expected)
            np.testing.assert_allclose(matrix[:2].sum(axis=0), partial_covariance(ion[:, :2].sum(axis=1),
                                                                                  electron, controls))
        np.testing.assert_allclose(maps[1, :, 4:].sum(axis=1), 0, atol=1e-14)
        degenerate = scan.partial_maps(ion, electron, gmd, 3 * gmd + 2)
        np.testing.assert_allclose(degenerate[0], maps[0])
        self.assertTrue(np.isnan(degenerate[1]).all())

    def test_paired_run_saves_both_maps_and_can_recalculate_from_shot_arrays(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "tof-energy-covariance-ions-abc"
            destination = output / "camera185"
            destination.mkdir(parents=True)
            basis = root / "basis.h5"
            with h5py.File(basis, "w") as file:
                file["x"] = np.arange(9.)
            settings = dict(map_tof_min=8000, map_tof_max=8200, map_tof_bin_width=100,
                            map_energy_min=0, map_energy_max=30, map_bin_width=10,
                            alpha=1, resolution=1, basis=str(basis), band_min=22, band_max=28,
                            subtract_background=True, left_min=20, left_max=22, right_min=28, right_max=30,
                            ion_root=str(root / "ions"), electron_root=str(root / "camera"),
                            source="clusters", zero_mm=5, replicates=40, block=1, seed=8)
            tof = np.array([7999., 8000., 8100., 8200., 8201., 8060.])
            position = PositionData(185., tof, np.array([0, 0, 0, 1, 1, 5], dtype=np.uint64), np.ones(6), [6])
            ids = np.arange(6)
            rng = np.random.default_rng(55)
            yields = rng.random((6, 6))
            gmd = np.array([1., 4., 2., 1., np.nan, 3.])
            kept = np.isfinite(gmd)
            indices = ids[kept]
            frames = tuple(CameraFrame(root / "raw.h5", i, i + 10) for i in ids)
            pairs = ShotPairs(ids + 9, np.zeros(6), frames, indices, indices, indices,
                              gmd[kept], np.zeros(len(indices)), 6)
            with patch.object(scan, "matched_camera_yields",
                              return_value=(pairs, np.arange(len(indices)), indices, yields[kept])) as camera, \
                    patch.object(scan, "decode_ion_shots", return_value=position) as ion:
                scan.run_position(root / "ion185", destination, 185, settings)
            self.assertEqual(ion.call_count, 1)
            self.assertEqual(camera.call_args.args[-1], [(22, 28), (20, 22), (28, 30),
                                                         (0, 10), (10, 20), (20, 30)])
            path = destination / scan.ARCHIVE
            with h5py.File(path, "r") as file:
                shots = file["shots"]
                np.testing.assert_array_equal(shots["ion_frame"], [9, 10, 11, 12, 14])
                np.testing.assert_array_equal(shots["gmd2_frame"], shots["ion_frame"][:])
                np.testing.assert_array_equal(shots["camera_counter"], [10, 11, 12, 13, 15])
                np.testing.assert_array_equal(shots["tof_counts"], [[1, 1], [0, 1], [0, 0], [0, 0], [1, 0]])
                np.testing.assert_allclose(shots["electron_yields"], yields[kept, 3:])
                np.testing.assert_allclose(shots["4d_yield"], yields[kept, 0] - 1.5 * (yields[kept, 1] + yields[kept, 2]))
                self.assertEqual(file.attrs["matched"], 5)
                self.assertEqual(file.attrs["delay_ps"], 1200.)
                matrix = file["maps/gmd/covariance"][:]
                interval = file["maps/gmd/hi"][:]
                self.assertEqual(matrix.shape, (2, 3))
                self.assertTrue(np.isfinite(interval).all())
            found, entries = find_saved_maps(root, {"ion_root": root / "ions", "electron_root": root / "camera"})
            self.assertEqual(found, output)
            self.assertEqual(entries, archives(output))
            figure = map_figure(path, "gmd", 3., highlight=True)
            np.testing.assert_allclose(figure.data[0].z, matrix.T)
            self.assertEqual(list(figure.data[0].x), [8000, 8100, 8200])
            self.assertEqual(figure.data[0].zmin, -3.)
            recalculated = root / "recalculated.h5"
            scan.recalculate(path, recalculated)
            with h5py.File(recalculated, "r") as file:
                np.testing.assert_allclose(file["maps/gmd/covariance"], matrix)
                np.testing.assert_allclose(file["maps/gmd/hi"], interval)
