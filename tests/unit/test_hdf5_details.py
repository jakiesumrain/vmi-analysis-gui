from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis.gui.panels.hdf5_details import timewalk_cutoff_figure, timewalk_figure, timewalk_lut_figure
from vmi_analysis.hdf5_details import (TimewalkGrid, TimewalkLut, inspect_hdf5, read_timewalk_data, read_timewalk_grid,
                                      timewalk_lut_from_matrix)


class Hdf5DetailsTests(unittest.TestCase):
    def test_summary_and_structure(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.h5"
            with h5py.File(path, "w") as file:
                file.attrs["label"] = "example"
                file.create_dataset("nested/data", data=np.zeros((2, 3), dtype="u2"))
                file.create_dataset("Clusters", data=np.array([(10, 100), (20, 300)],
                                                              dtype=[("cx", "u2"), ("ctoa", "u8")]))
                file.create_dataset("frames", data=np.array([(1_794_488_306_444_736_228, 2.0),
                                                             (1_794_488_306_444_736_229, 4.0)],
                                                            dtype=[("timestamp_ns", "i8"), ("gmd1", "f8")]))
                matrix = file.create_dataset("TimewalkMatrix", data=[[10000, 110], [20000, 0]])
                matrix.attrs["col_names"] = np.array([(b"AverageDToA",), (b"Count",)], dtype=[("inner", "S12")])

            with patch("vmi_analysis.hdf5_details.ROWS_PER_BLOCK", 1):
                rows, structure = inspect_hdf5(path, lambda: False)
            values = {(row["dataset"], row["metric"]): row["value"] for row in rows}
            self.assertEqual(values["/Clusters", "Centroid X"], "Mean 15 px · range 10 to 20 px")
            self.assertEqual(values["/frames", "Time span"], "1e-09 s")
            self.assertEqual(values["/TimewalkMatrix", "Average ΔToA"], "Mean 1 ns · range 1 to 1 ns")
            self.assertIn("/nested/data  dataset  shape=(2, 3)", structure)
            self.assertIn("@label = 'example'", structure)
            self.assertIn("timestamp_ns: int64", structure)

    def test_timewalk_grid_and_sample_filter(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.h5"
            with h5py.File(path, "w") as file:
                matrix = file.create_dataset("TimewalkMatrix", data=[
                    [100, 500, 125_000, 25],
                    [5, 550, -15_000, 50],
                    [0, 525, 100_000, 50],
                ])
                matrix.attrs["col_names"] = np.array(
                    [(b"Count",), (b"CToT",), (b"AverageDToA",), (b"ToT",)], dtype=[("inner", "S12")]
                )
            grid = read_timewalk_grid(path, lambda: False)
            np.testing.assert_array_equal(grid.cluster_tot_ns, [500, 525, 550])
            np.testing.assert_array_equal(grid.pixel_tot_ns, [25, 50])
            np.testing.assert_array_equal(grid.samples, [[100, 0, 0], [0, 0, 5]])
            np.testing.assert_allclose(grid.mean_dtoa_ns, [[12.5, np.nan, np.nan], [np.nan, np.nan, -1.5]])

            figure = timewalk_figure(grid)
            self.assertEqual(figure.data[0].z[0, 0], 12.5)
            self.assertTrue(np.isnan(figure.data[0].z[1, 2]))
            self.assertEqual(figure.data[1].customdata[1, 2], 5)
            self.assertAlmostEqual(figure.data[1].z[1, 2], np.log10(5))
            self.assertEqual(timewalk_figure(grid, minimum=5).data[0].z[1, 2], -1.5)
            self.assertEqual(figure.layout.xaxis.matches, "x2")
            self.assertEqual(figure.layout.yaxis2.matches, "y")

    def test_files_without_populated_timewalk_data(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dump.h5"
            with h5py.File(path, "w"):
                pass
            self.assertIsNone(read_timewalk_grid(path, lambda: False))
            self.assertEqual(read_timewalk_data(path, lambda: False), (None, None))
            with h5py.File(path, "a") as file:
                matrix = file.create_dataset("TimewalkMatrix", data=[[500, 25, 10000, 0]])
                matrix.attrs["col_names"] = [b"CToT", b"ToT", b"AverageDToA", b"Count"]
            self.assertIsNone(read_timewalk_grid(path, lambda: False))

    def test_saved_lookup_preserves_supported_zero_and_missing_bins(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.h5"
            with h5py.File(path, "w") as file:
                lut = file.create_dataset("TimewalkLookupTable", data=[
                    [40, 100, 25_000], [0, 125, 100_000], [7, 150, -40_000], [12, 175, 0],
                ])
                lut.attrs["col_names"] = np.array(
                    [(b"Count",), (b"ToT",), (b"AverageDToA",)], dtype=[("inner", "S12")]
                )
            matrix, lut = read_timewalk_data(path, lambda: False)
            self.assertIsNone(matrix)
            trace, = timewalk_lut_figure(lut).data
            np.testing.assert_array_equal(trace.x, [100, 125, 150, 175])
            np.testing.assert_allclose(trace.y, [2.5, np.nan, -4, 0])
            self.assertEqual([row[0] for row in trace.customdata], [40, 0, 7, 12])
            self.assertIsNone(trace.error_y.array)

    def test_lookup_error_bars_use_standard_error_across_matrix_bins(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.h5"
            with h5py.File(path, "w") as file:
                lut = file.create_dataset("TimewalkLookupTable", data=[
                    [60_000, 100, 25_000, 9],
                    [0, 125, -40_000, 1],
                    [np.nan, 150, 35_000, 5],
                    [0, 175, 0, 4],
                ])
                lut.attrs["col_names"] = [b"Std", b"ToT", b"AverageDToA", b"Count"]
            _, lut = read_timewalk_data(path, lambda: False)
            np.testing.assert_allclose(lut.standard_error_ns, [2, np.nan, np.nan, 0])
            trace, bars = timewalk_lut_figure(lut).data
            np.testing.assert_allclose(trace.y, [2.5, -4, 3.5, 0])
            np.testing.assert_array_equal(bars.x, [100])
            np.testing.assert_allclose(bars.y, [2.5])
            np.testing.assert_allclose(bars.error_y.array, [2])
            self.assertEqual([row[1] for row in trace.customdata], ["2.00 ns", "Unavailable", "Unavailable", "0.00 ns"])

    def test_cutoff_profiles_weight_by_sample_count_and_show_preview_cutoff(self):
        matrix = TimewalkGrid(
            cluster_tot_ns=np.array([750, 775, 800]), pixel_tot_ns=np.array([500, 525, 550]),
            mean_dtoa_ns=np.array([[1, np.nan, 4], [3, np.nan, 7], [np.nan, np.nan, np.nan]]),
            samples=np.array([[10, 0, 5], [30, 0, 0], [100, 0, 100]]),
        )
        figure = timewalk_cutoff_figure(matrix, cutoff=775)
        trace, = figure.data
        np.testing.assert_array_equal(trace.x, [750, 775, 800])
        np.testing.assert_allclose(trace.y, [2.5, np.nan, 4])
        np.testing.assert_array_equal(trace.customdata, [40, 0, 5])
        self.assertEqual(figure.layout.shapes[0].x0, 775)

    def test_lut_overlays_average_retained_bins_and_keep_the_saved_curve(self):
        matrix = TimewalkGrid(
            cluster_tot_ns=np.array([500, 1000, 1500, 2000, 2500]),
            pixel_tot_ns=np.array([100, 125, 150]),
            mean_dtoa_ns=np.array([[900, 2, 4, 6, 8], [50, np.nan, np.nan, np.nan, np.nan], [7, 9, 11, 13, 15]]),
            samples=np.array([[100, 1, 1, 100, 1], [1, 0, 0, 0, 0], [1, 0, 1, 0, 1]]),
        )
        saved = TimewalkLut(np.array([100]), np.array([77]), np.array([5]), np.array([0]))
        figure = timewalk_lut_figure(saved, matrix=matrix, cutoff=500)
        baseline, plus_500, bars_500, plus_1000, bars_1000 = figure.data
        self.assertEqual([curve.name for curve in (baseline, plus_500, plus_1000)],
                         ["Saved LUT", "1,000 ns (+500)", "1,500 ns (+1,000)"])
        np.testing.assert_array_equal(baseline.y, [77])
        np.testing.assert_array_equal(plus_500.x, [100, 125, 150])
        np.testing.assert_allclose(plus_500.y, [5, np.nan, 13])
        np.testing.assert_allclose(plus_1000.y, [6, np.nan, 13])
        np.testing.assert_allclose(bars_500.error_y.array, [np.sqrt(5 / 3), 2])
        np.testing.assert_allclose(bars_1000.error_y.array, [np.sqrt(4 / 3), 2])
        self.assertEqual(bars_500.legendgroup, plus_500.legendgroup)

        self.assertIsNone(timewalk_lut_from_matrix(matrix, 499))
        self.assertIsNone(timewalk_lut_from_matrix(matrix, 2501))
        sparse = timewalk_lut_from_matrix(matrix, 2500)
        np.testing.assert_allclose(sparse.correction_ns, [8, np.nan, 15])
        self.assertTrue(np.isnan(sparse.standard_error_ns).all())
