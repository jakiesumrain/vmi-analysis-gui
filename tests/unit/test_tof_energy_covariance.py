import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis import tof_energy_covariance as scan
from vmi_analysis.centroiding.frame_roster import write_frame_roster
from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import JobManager
from vmi_analysis.gui.panel_operations import build_registry
from vmi_analysis.gui.panels.ion_gated_electron_spectra import archive_sources, load_results, spectra_figure, spectra_job
from vmi_analysis.gui.panels.shot_covariance import scan_job
from vmi_analysis.gui.panels.tof_energy_covariance import archives, find_saved_maps, map_figure
from vmi_analysis.gui.resources import job_access
from vmi_analysis.ion_gated_electron_spectra import extract, parse_gates
from vmi_analysis.ion_pipeline import PositionData
from vmi_analysis.shot_covariance import bootstrap_shots, partial_covariance
from vmi_analysis.shot_pairing import CameraFrame, ShotPairs


class TofEnergyCovarianceTests(unittest.TestCase):
    def test_agent_scan_uses_the_manual_job_and_exposes_completed_map_cells(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            ion, electron = root / "ion" / "185_ion", root / "camera" / "185_ele"
            ion.mkdir(parents=True)
            electron.mkdir(parents=True)
            (electron / "frames.h5").touch()
            params = dict(ion=str(ion.parent), electron=str(electron.parent), output=str(root / "output"),
                          electron_backend="pyabel", replicates=0, limit=1, map_tof_min=8100)
            registry = build_registry()
            jobs = JobManager()
            specs = registry.describe("tof_energy_covariance")["parameters"]
            values = {key: spec["default"] for key, spec in specs.items() if "default" in spec} | params
            with patch.object(shared, "settings_store", return_value={}), \
                    patch("vmi_analysis.gui.settings.settings_store", return_value={}):
                job, summary = registry.prepare(jobs, "tof_energy_covariance", params)
                manual = scan_job(values, tof_map=True)
            self.assertIsNone(jobs.get(job.id))
            self.assertEqual(job.extra["settings"], manual.extra["settings"])
            for proposed, direct in zip(job.stages, manual.stages, strict=True):
                self.assertEqual([arg.replace(job.id, manual.id) for arg in proposed.cmd], direct.cmd)
            self.assertEqual(summary["Delay maps"], 1)
            self.assertEqual(summary["TOF grid (min, max, width in ns)"], [8100, 11000, 100])
            self.assertEqual(job.extra["panel_form"]["output"], params["output"])
            access = job_access(job)
            self.assertTrue({ion.parent, electron.parent} <= access.reads)
            self.assertIn(Path(job.extra["output"]), access.writes)
            self.assertIn(root / "output/electron-delay-checkpoints/camera/185_ele", access.writes)

            jobs._jobs[job.id] = job
            with self.assertRaisesRegex(ValueError, "completed run"):
                registry.measure(jobs, job.id, {})
            ids = np.arange(5)
            rng = np.random.default_rng(40)
            counts, yields = rng.poisson(3, (2, 5, 2))
            gmd, band = rng.normal(size=(2, 5))
            axes = dict(tof_edges_ns=np.array([8100., 8200., 8300.]), electron_edges_ev=np.array([0., 1., 2.]))
            shots = dict(electron_shot=ids, ion_frame=ids, segment=np.zeros(5), tof_counts=counts,
                         electron_yields=yields, gmd2_na=gmd, **{"4d_yield": band})
            path = Path(job.extra["covariance_map_1"])
            path.parent.mkdir(parents=True)
            scan.write_archive(path, dict(delay_mm=185., delay_ps=185. / .15, total=7, replicates=0, block=1, seed=42),
                               axes, shots)
            job.status = "done"
            self.assertEqual(registry.status(jobs, job.id)["files"], {"covariance_map_1": str(path)})
            delays = registry.measure(jobs, job.id, {})["delays"]
            self.assertEqual([(row["delay_mm"], row["matched_shots"], row["ion_frames"]) for row in delays], [(185, 5, 7)])
            cell = {"delay_mm": 185, "controls": "gmd_4d", "tof_ns": 8200, "energy_ev": 2}
            value = registry.measure(jobs, job.id, cell)
            self.assertEqual(value["tof_bin_ns"], [8200., 8300.])
            self.assertEqual(value["energy_bin_ev"], [1., 2.])
            self.assertAlmostEqual(value["partial_covariance"], scan.partial_maps(counts, yields, gmd, band)[1, 1, 1])
            self.assertIsNone(value["bootstrap_se"])
            with self.assertRaisesRegex(ValueError, "within the saved map grid"):
                registry.measure(jobs, job.id, {**cell, "energy_ev": 3})
            with (patch.object(shared, "SERVER", object()),
                  patch.object(shared, "current_account", side_effect=shared.WorkspaceDenied("Sign in")),
                  self.assertRaisesRegex(ValueError, "Sign in")):
                registry.prepare(jobs, "tof_energy_covariance", params)

    def test_gated_spectra_accept_a_file_delay_folder_or_run_folder(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            earlier = root / "z-earlier" / scan.ARCHIVE
            later = root / "a-later" / scan.ARCHIVE
            shots = dict(electron_shot=np.arange(5), ion_frame=np.arange(5), segment=np.zeros(5),
                         tof_counts=np.array([[2], [0], [1], [4], [3]]), electron_yields=np.arange(5.)[:, None],
                         gmd2_na=np.array([1., 3., 2., 2., 4.]), **{"4d_yield": np.arange(5.)})
            axes = dict(tof_edges_ns=np.array([8000., 8100.]), electron_edges_ev=np.array([0., 1.]))
            for path, delay in ((later, 186.05), (earlier, 185.95)):
                path.parent.mkdir()
                scan.write_archive(path, dict(replicates=0, block=1, seed=0, delay_mm=delay), axes, shots)
            self.assertEqual(archive_sources(earlier), (earlier,))
            self.assertEqual(archive_sources(earlier.parent), (earlier,))
            self.assertEqual(archive_sources(root), (earlier, later))
            with patch("vmi_analysis.gui.shared.generated_dir", return_value=root / "cache"):
                job = spectra_job(archive_sources(root), "Ion peak, 8000, 8100", 0, 1)
            self.assertEqual(job_access(job).reads, {earlier, later})
            completed = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            results = load_results(job)
            self.assertEqual([path for path, _ in results], [earlier, later])
            self.assertEqual([float(result["delay_mm"]) for _, result in results], [185.95, 186.05])

    def test_gated_spectra_match_map_sums_and_bootstrap_integrated_counts(self):
        rng = np.random.default_rng(12)
        ids = np.r_[np.arange(30), np.arange(40, 70)]
        n = len(ids)
        ions = rng.poisson(4, size=(n, 3))
        gmd = rng.normal(size=n)
        electrons = np.column_stack((ions[:, :2].sum(axis=1) + gmd, rng.normal(size=n)))
        band = electrons[:, 1] + rng.normal(size=n)
        segments = np.repeat([0, 1], 30)
        shots = dict(ion_frame=ids, electron_shot=ids[::-1], segment=segments, tof_counts=ions,
                     electron_yields=electrons, gmd2_na=gmd, **{"4d_yield": band})
        axes = dict(tof_edges_ns=np.array([8000, 8100, 8200, 8300]), electron_edges_ev=np.array([0, 1, 2]))
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / scan.ARCHIVE
            scan.write_archive(source, dict(replicates=0, block=1, seed=0, delay_mm=185.95), axes, shots)
            with patch("vmi_analysis.gui.shared.generated_dir", return_value=root / "cache"):
                job = spectra_job((source,), "Ion peak, 8000, 8200\nOff-peak, 8200, 8300", 40, 10)
            result = Path(job.extra["result"])
            self.assertEqual(job_access(job).reads, {source})
            self.assertEqual(job_access(job).writes, {result.parent})
            run = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            with np.load(result, allow_pickle=False) as output, h5py.File(source, "r") as archive:
                self.assertEqual(output["gate_names"].tolist(), ["Ion peak", "Off-peak"])
                self.assertEqual(int(output["matched"]), n)
                np.testing.assert_array_equal(output["tof_counts"], ions.sum(axis=0))
                for mode, key in enumerate(("gmd", "gmd_4d")):
                    matrix = archive[f"maps/{key}/covariance"][:]
                    np.testing.assert_allclose(output["covariance"][mode], [matrix[:2].sum(axis=0), matrix[2]])
                draws = np.array([partial_covariance(ions[draw, :2].sum(axis=1), electrons[draw], gmd[draw, None])
                                  for draw in bootstrap_shots(ids, segments, 40, 10, 0)])
                np.testing.assert_allclose(output["se"][0, 0], draws.std(axis=0, ddof=1))
                np.testing.assert_allclose(output["hi"][0, 0], np.percentile(draws, 97.5, axis=0))
                figure = spectra_figure(output, 0, False, show_sigma=True)
                line, bars, *_ = figure.data
                self.assertEqual(line.legendgroup, bars.legendgroup)
                np.testing.assert_allclose(bars.x, [0.5, 1.5])
                np.testing.assert_allclose(bars.y, output["covariance"][0, 0])
                np.testing.assert_allclose(bars.error_y.array, output["se"][0, 0])
            with self.assertRaisesRegex(ValueError, "8010 ns is between 8000 and 8100 ns"):
                extract(source, parse_gates("Partial, 8010, 8200"), replicates=0, block=1, seed=0)
            gates = parse_gates("Ion peak, 8000, 8200")
            wider = extract(source, gates, replicates=40, block=10, seed=0, energy_bin_width=2)
            np.testing.assert_array_equal(wider["electron_edges_ev"], [0, 2])
            np.testing.assert_allclose(wider["se"][0, 0, 0], draws.sum(axis=1).std(ddof=1))
            with self.assertRaisesRegex(ValueError, "original inversion settings"):
                extract(source, gates, replicates=0, block=1, seed=0, energy_bin_width=0.5)

    def test_finer_energy_bins_keep_exact_archive_pairs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / scan.ARCHIVE
            checkpoint = root / "centroided.h5"
            manifest = root / "checkpoint.json"
            manifest.write_text(json.dumps(dict(path=str(checkpoint), camera_shape=[32, 32])), encoding="utf-8")
            with h5py.File(checkpoint, "w") as file:
                write_frame_roster(file, [(root / "raw.h5", i) for i in range(6)], np.ones(6, dtype=int))
            ids = np.array([5, 1, 4, 0])
            counts = np.array([[2], [5], [1], [4]])
            gmd = np.array([1., 3., 4., 2.])
            band = np.array([1., 4., 3., 2.])
            new_yields = np.array([[2., -1.], [0., 10.], [1., 4.], [3., 0.]])
            shots = dict(electron_shot=ids, ion_frame=np.arange(4), segment=np.zeros(4), tof_counts=counts,
                         electron_yields=new_yields.sum(axis=1, keepdims=True), gmd2_na=gmd,
                         camera_row=ids, camera_file=np.array(["raw.h5"] * len(ids), dtype=h5py.string_dtype()),
                         **{"4d_yield": band})
            axes = dict(tof_edges_ns=np.array([8000., 8100.]), electron_edges_ev=np.array([0., 1.]))
            cfg = json.dumps(dict(electron_backend="pyabel", quadrants=[1, 1, 1, 1]))
            scan.write_archive(source, dict(replicates=0, block=1, seed=0, settings_json=cfg), axes, shots)
            job = spectra_job((source,), "Ion peak, 8000, 8100", 0, 1, 0.5)
            self.assertEqual(job_access(job).reads, {source, checkpoint, manifest})
            gates = parse_gates("Ion peak, 8000, 8100")
            with patch("vmi_analysis.ion_gated_electron_spectra.electron_yields", return_value=(ids, new_yields)) as rebuild:
                finer = extract(source, gates, replicates=0, block=1, seed=0, energy_bin_width=0.5)
                self.assertEqual(rebuild.call_args.args[3], [(0, .5), (.5, 1.)])
                np.testing.assert_array_equal(rebuild.call_args.kwargs["selected_shots"], ids)
                np.testing.assert_allclose(finer["covariance"], scan.partial_maps(counts, new_yields, gmd, band))
                np.testing.assert_array_equal(finer["electron_edges_ev"], [0, .5, 1.])
                with h5py.File(source, "r+") as archive:
                    archive["shots/camera_row"][0] = 2
                with self.assertRaisesRegex(ValueError, "does not match the camera frames"):
                    extract(source, gates, replicates=0, block=1, seed=0, energy_bin_width=0.5)
                rebuild.assert_called_once()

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
                            source="clusters", zero_mm=5, replicates=40, block=1, seed=8,
                            centroid_backend="hgcm", hgcm_central_recovery=True)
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
                self.assertEqual(file.attrs["centroid_backend"], "hgcm")
                self.assertTrue(file.attrs["hgcm_central_recovery"])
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
