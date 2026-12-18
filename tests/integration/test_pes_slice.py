"""Opt in with PBASEX_JULIA_REPO pointing at an instantiated PBASEX-Julia checkout."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from vmi_analysis import pes_julia
from vmi_analysis.pes_slice import slice_sectors, summarize_sectors


@unittest.skipUnless(os.environ.get("PBASEX_JULIA_REPO"), "Requires a local Julia project")
class SliceIntegrationTests(unittest.TestCase):
    def test_pixel_means_and_errors_match_full_inversions(self):
        # Each shot has a single event. Its full inverse image is also the
        # unit detector response for an independent Poisson count.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with h5py.File(root / "shots.h5", "w") as file:
                file.attrs["schema_version"] = 1
                grid = file.create_group("geometry")
                grid.attrs.update(resolution_factor=1, x_direction="right", y_direction="down",
                                  coordinate_units="detector_pixel", center_xy=[6.5, 6.5])
                grid["x_edges"] = grid["y_edges"] = np.arange(14.)
                file["shots/id"] = file["events/shot_id"] = np.arange(4)
                file["events/x_corrected"] = [2.5, 8.5, 7.5, 6.5]
                file["events/y_corrected"] = [7.5, 9.5, 2.5, 5.5]
            with h5py.File(root / "grid.h5", "w") as file:
                file["x"] = np.arange(7)
                file["params"] = [1.]
            windows = [(1., 18.)]
            pes_julia._write_slice_plan(root / "plan.h5", root / "grid.h5", root / "shots.h5",
                                        dict(windows=windows, alpha=1.))
            script = Path(__file__).with_name("pes_slice.jl").resolve()
            adapter = Path(pes_julia.__file__).with_name("pes_julia_slice.jl").resolve()
            project = Path(os.environ["PBASEX_JULIA_REPO"]).resolve()
            subprocess.run(["julia", "--startup-file=no", f"--project={project}", script, adapter],
                           cwd=root, check=True)
            draws = np.fromfile(root / "draws.bin").reshape(-1, 4)
            for name in ("quadrant", "half_plane"):
                with self.subTest(geometry=name):
                    images = np.fromfile(root / f"{name}.bin").reshape(4, 13, 13).transpose(0, 2, 1)
                    responses = np.array([slice_sectors(image, windows, 1., 1.)[0] for image in images])
                    sectors = np.vstack([responses.sum(axis=0), draws @ responses])
                    expected = summarize_sectors(sectors[:, None, :], .9)
                    actual = np.fromfile(root / f"{name}-summary.bin").reshape(6, -1)
                    for i, key in enumerate(("estimate", "se", "ci_lower", "ci_upper")):
                        np.testing.assert_allclose(actual[i], expected["direct_" + key][0], atol=1e-12)
                    np.testing.assert_allclose(actual[4], actual[0], atol=1e-12)
                    per_pixel = [summarize_sectors(np.tile(row, (3, 1, 1)), .9)["direct_estimate"][0]
                                 for row in responses]
                    np.testing.assert_allclose(actual[5], np.linalg.norm(per_pixel, axis=0), atol=1e-12)
