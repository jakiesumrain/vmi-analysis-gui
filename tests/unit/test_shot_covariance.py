import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import h5py

from vmi_analysis import shot_covariance as scan
from vmi_analysis.gui.panels.shot_covariance import (
    NUMBERS, TOF_NUMBERS, control_histogram_figure, covariance_figure, energy_cut_figure, energy_map_figures,
    find_saved_scan, pair_positions, scan_job, yield_figure,
)
from vmi_analysis.gui.panels import shot_covariance as panel, shot_pairing
from vmi_analysis.gui.jobs import Job, JobManager
from vmi_analysis.gui.panels.ion_tof import FILTER_JOB_NAME
from vmi_analysis.gui.resources import canonical_path, job_access
from vmi_analysis.centroiding.frame_roster import FAILED, PROCESSED, write_frame_roster
from vmi_analysis.ion_acquisition import PREFIX
from vmi_analysis.ion_pipeline import PositionData
from vmi_analysis.ion_tof import gmd2_by_frame
from vmi_analysis.shot_pairing import CameraFrame, ShotPairs, alignment_rows, pair_shots


class ShotCovarianceTests(unittest.TestCase):
    def test_backend_selector_switches_options_in_both_panels(self):
        from nicegui import Client, ui

        manager = Mock()
        manager.jobs.return_value = []
        for tof_map in (False, True):
            with self.subTest(tof_map=tof_map):
                client = Client(ui.page("/_test_covariance_backend"))
                self.addCleanup(client.delete)
                store = {}
                with client, patch("vmi_analysis.gui.shared.settings_store", return_value=store):
                    if tof_map:
                        store["shot_covariance.centroid_backend"] = "hgcm"
                    panel.build(manager, tof_map=tof_map)
                    fields = {getattr(element, "label", None): element for element in client.elements.values()}
                    centroid_backend = fields["Centroiding backend"]
                    self.assertEqual(centroid_backend.value, "picasso")
                    centroid_controls = fields[NUMBERS["box"][0]].parent_slot.parent.parent_slot.parent
                    self.assertTrue(centroid_controls.visible)
                    centroid_backend.value = "hgcm"
                    self.assertFalse(centroid_controls.visible)
                    backend = fields["Inversion backend"]
                    basis = fields["pBASEX basis (.h5)"].parent_slot.parent
                    method = fields["PyAbel method"].parent_slot.parent
                    self.assertEqual(backend.value, "pbasex")
                    self.assertTrue(basis.visible)
                    self.assertFalse(method.visible)
                    backend.value = "pyabel"
                    self.assertFalse(basis.visible)
                    self.assertTrue(method.visible)
                    key = "tof_energy_covariance" if tof_map else "shot_covariance"
                    self.assertEqual(store[f"{key}.electron_backend"], "pyabel")

    def test_both_pyabel_jobs_skip_julia_and_basis_requirements(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ion, electron = root / "ion", root / "electron"
            (ion / "Tr185p5_ion").mkdir(parents=True)
            camera = electron / "185p5_ele"
            camera.mkdir(parents=True)
            (camera / "RAW-fixture.h5").touch()
            values = {key: default for key, (_, default) in (NUMBERS | TOF_NUMBERS).items()}
            values.update(ion=str(ion), electron=str(electron), output=str(root / "out"),
                          electron_backend="pyabel", rotation=90, pattern="*.h5", dataset="raw/data",
                          subtract_background=False, abel_method="three_point", symmetry_axis="both",
                          q0=False, q1=True, q2=False, q3=False)
            with patch("vmi_analysis.gui.panels.shot_covariance.julia_executable",
                       side_effect=AssertionError("PyAbel requested Julia")):
                for tof_map in (False, True):
                    with self.subTest(tof_map=tof_map):
                        job = scan_job(values, tof_map=tof_map)
                        settings = json.loads(job.stages[1].cmd[-1])
                        self.assertEqual(settings["electron_backend"], "pyabel")
                        self.assertEqual(settings["abel_method"], "three_point")
                        self.assertEqual(settings["quadrants"], [0, 1, 0, 0])
                        self.assertNotIn("basis", settings)
                        self.assertNotIn("repo", settings)

    def test_electron_yield_backend_dispatch_preserves_successful_shot_ids(self):
        import pandas as pd

        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "camera.h5"
            pd.DataFrame({"x": [12., 13., 10.], "y": [7., 5., 10.], "frame": [2, 0, 2]}).to_hdf(
                raw, key="localizations", format="table")
            with h5py.File(raw, "a") as file:
                write_frame_roster(file, [(raw, i) for i in range(4)], [PROCESSED, FAILED, PROCESSED, PROCESSED])
            settings = dict(resolution=1, center_x=10, center_y=10, alpha=.4, rotation=90,
                            quadrants=[0, 1, 0, 0], symmetry_axis="both", electron_backend="pyabel")
            camera = {"path": str(raw), "camera_shape": [21, 21]}
            with patch.object(scan, "julia_runtime", side_effect=AssertionError("PyAbel requested Julia")):
                ids, yields = scan.electron_yields(camera, root, settings, [(0, 14), (15, 22)])
                matched_ids, matched_yields = scan.electron_yields(
                    camera, root, settings, [(0, 14), (15, 22)], selected_shots=[3, 0])
            np.testing.assert_array_equal(ids, [0, 2, 3])
            self.assertTrue(np.any(yields[:2]))
            np.testing.assert_array_equal(yields[-1], [0, 0])
            np.testing.assert_array_equal(matched_ids, [3, 0])
            np.testing.assert_array_equal(matched_yields, yields[[2, 0]])

            def julia(command, **kwargs):
                self.assertEqual(command[8:11], ["90", "12", "0,1,0,0"])
                np.savetxt(command[6], [[0, 5], [2, 7], [3, 0]], delimiter=",")

            legacy = dict(settings, basis="basis.h5", repo="PBASEX-Julia", reg=12)
            del legacy["electron_backend"]
            with patch.object(scan, "julia_runtime", return_value=("julia", "project")), \
                    patch.object(scan.subprocess, "run", side_effect=julia):
                ids, yields = scan.electron_yields(camera, root, legacy, [(0, 14)])
            np.testing.assert_array_equal(ids, [0, 2, 3])
            np.testing.assert_array_equal(yields[:, 0], [5, 7, 0])

    def test_pairing_panel_restores_edited_inputs(self):
        from nicegui import Client, ui

        page = ui.page("/_test_shot_pairing_inputs")
        store = {}
        jobs = JobManager()
        self.addCleanup(jobs.shutdown)
        gate = Job(FILTER_JOB_NAME, status="done", extra={"gmd_shift": 0})
        jobs._jobs[gate.id] = gate
        edits = {"Ion data subfolder": "data/ions", "Electron data subfolder": "data/electrons",
                 "GMD2 shift": 0, "Count GMD2 shift by": "saved_row",
                 "Shot pairing report output (.json)": "reports/matched-shots.json"}

        def build_form():
            client = Client(page)
            self.addCleanup(client.delete)
            with client:
                shot_pairing.build(jobs)
            return client, {element.label: element for element in client.elements.values()
                            if getattr(element, "label", None) in edits}

        callbacks = {}
        def capture(button, callback):
            callbacks[button.text] = callback

        with (patch("vmi_analysis.gui.shared.settings_store", return_value=store),
              patch.object(ui.button, "on_click", capture)):
            client, fields = build_form()
            self.assertEqual([fields[label].value for label in edits], ["", "", -1, "frame_number", ""])
            with client:
                for label, value in edits.items():
                    if label in ("Ion data subfolder", "Electron data subfolder", "Shot pairing report output (.json)"):
                        fields[label].value = value
                callbacks["Use latest Ion TOF shift"]()
            _, reloaded = build_form()
            self.assertEqual({label: field.value for label, field in reloaded.items()}, edits)

    def test_saved_scan_uses_latest_matching_run_or_the_exact_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sources = {"ion_root": root / "ion", "electron_root": root / "electron"}
            settings = dict(source="clusters", zero_mm=0, replicates=100, subtract_background=False,
                            low_min=1, low_max=15, band_min=22, band_max=28)
            settings.update({key: str(path) for key, path in sources.items()})

            def save_run(name, timestamp, cfg):
                output = root / f"covariance-{name}"
                delay = output / "185p9_ele"
                delay.mkdir(parents=True)
                if cfg is not None:
                    (delay / "settings.json").write_text(json.dumps(cfg), encoding="utf-8")
                table = output / "covariance.csv"
                scan.write_rows(table, [dict(electron_folder=delay.name, delay_mm=185.9)])
                os.utime(table, (timestamp, timestamp))
                return output

            older = save_run("first", 1_700_000_000, settings)
            latest = save_run("latest", 1_700_000_001, dict(settings, low_min=2))
            save_run("other-scan", 1_700_000_002, dict(settings, electron_root=str(root / "other")))
            save_run("missing-settings", 1_700_000_003, None)

            output, rows, cfg = find_saved_scan(root, sources)
            self.assertEqual(output, latest)
            self.assertEqual(rows[0]["electron_folder"], "185p9_ele")
            self.assertEqual(cfg["low_min"], 2)
            self.assertEqual(find_saved_scan(older, {"ion_root": root / "different"})[2], settings)
            with self.assertRaisesRegex(ValueError, "No saved electron–ion covariance scan"):
                find_saved_scan(root, {"ion_root": root / "different"})

    def test_yield_views_use_matched_shots_and_evaluate_both_controls_at_the_same_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "matched"
            folder.mkdir()
            gmd = np.array([8., 9., 8., 9., 10., 11.])
            band = np.array([142., 142., 145., 144., 147., 143.])
            xe = 20 + 2 * (gmd - 7) + (band - 140)
            electrons = 80 - (gmd - 7) + 3 * (band - 140)
            with (folder / "shots.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["electron_shot", "segment", *scan.SHOT_VALUES, "included"])
                for i, shot in enumerate(zip(xe, electrons, band, gmd, strict=True)):
                    writer.writerow([i, 0, *shot, 1])
                writer.writerow([6, 0, 9000, 4000, 1000, 25, 0])

            row = dict(electron_folder=folder.name, matched=6, delay_mm=180, delay_ps=1200)
            missing = dict(row, electron_folder="missing", delay_mm=180.15, delay_ps=1201)
            data, histograms = scan.saved_yields(root, [row, missing], replicates=100, block=1, seed=42)
            for name, values in (("gmd2", gmd), ("4d", band)):
                counts, edges = histograms[name]
                self.assertEqual(counts.sum(), len(values))
                self.assertEqual([edges[0], edges[-1]], [values.min(), values.max()])
            histogram = control_histogram_figure(histograms["gmd2"], "GMD2 (nA)", 9., "blue")
            self.assertEqual(sum(histogram.data[0].y), len(gmd))
            self.assertEqual(histogram.layout.shapes[0].x0, 9.)
            self.assertAlmostEqual(data[0]["xe_measured"], xe.mean())
            self.assertAlmostEqual(data[0]["electron_measured"], electrons.mean())
            self.assertAlmostEqual(data[0]["xe_adjusted"], 20.)
            self.assertAlmostEqual(data[0]["electron_adjusted"], 80.)
            self.assertGreater(data[0]["xe_measured_se"], 0.)
            draws = [xe[sample].mean() for sample in scan.bootstrap_shots(
                np.arange(6), np.zeros(6), 100, 1, 42,
            )]
            np.testing.assert_allclose([data[0]["xe_measured_lo"], data[0]["xe_measured_hi"]],
                                       np.percentile(draws, [2.5, 97.5]))
            self.assertAlmostEqual(data[0]["electron_adjusted_se"], 0.)
            self.assertNotIn("xe_measured", data[1])
            shifted, unavailable = scan.yields_at_reference(data, gmd2=9.5, band=146.)
            self.assertAlmostEqual(shifted["xe_adjusted"], 31.)
            self.assertAlmostEqual(shifted["electron_adjusted"], 95.5)
            self.assertAlmostEqual(shifted["electron_adjusted_se"], 0.)
            self.assertAlmostEqual(shifted["electron_adjusted_lo"], 95.5)
            self.assertAlmostEqual(shifted["electron_adjusted_hi"], 95.5)
            self.assertEqual(shifted["xe_measured"], data[0]["xe_measured"])
            self.assertNotIn("xe_adjusted", unavailable)
            self.assertAlmostEqual(data[0]["xe_adjusted"], 20.)
            with self.assertRaises(ValueError):
                scan.yields_at_reference(data, gmd2=np.inf)
            figure = yield_figure(data, {"zero_mm": 0}, "adjusted", (0, 15), "clustered arrivals")
            self.assertEqual(figure.data[0].name, "Gated ions")
            self.assertEqual(figure.layout.yaxis.title.text, "Gated ions (clustered arrivals/shot)")
            self.assertAlmostEqual(figure.data[0].y[0], 20.)
            self.assertIsNone(figure.data[0].y[1])
            self.assertEqual(figure.data[1].yaxis, "y2")
            self.assertEqual(figure.layout.yaxis2.side, "right")
            self.assertEqual(figure.layout.xaxis2.title.text, "Delay time (ps)")
            interval_only = yield_figure([shifted, unavailable], {"zero_mm": 0}, "adjusted", (0, 15),
                                         "clustered arrivals", show_sigma=False, show_interval=True)
            self.assertEqual([trace.yaxis for trace in interval_only.data if trace.fill == "tonexty"], ["y", "y2"])
            self.assertTrue(all(not trace.error_y.visible for trace in interval_only.data if trace.showlegend))

        measured, adjusted = scan.yield_fit(np.column_stack((xe, electrons, band, 2 * band)))
        np.testing.assert_allclose(measured, [xe.mean(), electrons.mean()])
        self.assertTrue(np.isnan(adjusted).all())

    def test_energy_grid_uses_configured_bounds_and_width(self):
        cfg = dict(map_energy_min=2., map_energy_max=3.5, map_bin_width=.5, alpha=.5, resolution=2)
        windows = scan.energy_windows(cfg)
        self.assertEqual(windows, [(2., 2.5), (2.5, 3.), (3., 3.5)])
        with self.assertRaisesRegex(ValueError, "whole multiple"):
            scan.energy_windows(dict(cfg, map_bin_width=.8))
        with TemporaryDirectory() as directory:
            cfg["basis"] = Path(directory) / "basis.h5"
            with h5py.File(cfg["basis"], "w") as file:
                file["x"] = np.arange(6.)
            with self.assertRaisesRegex(ValueError, "basis range"):
                scan.validate_energy_coverage(cfg, windows)

    def test_partial_covariance_matches_covariance_matrix(self):
        rows = np.random.default_rng(14).normal(size=(200, 4))
        rows[:, 2] += 4 * rows[:, 3]
        rows[:, 0] -= 2 * rows[:, 2]
        rows[:, 1] += rows[:, 0] + rows[:, 3]
        cov = np.cov(rows.T)
        for result, indices in zip(scan.estimates(rows), ([3], [2, 3])):
            correction = cov[0, indices] @ np.linalg.solve(cov[np.ix_(indices, indices)], cov[indices, 1])
            self.assertAlmostEqual(result, cov[0, 1] - correction)
        rows[:, 2] = rows[:, 3]
        self.assertTrue(np.isnan(scan.estimates(rows)[1]))
        rows[:, 3] = 0.1
        self.assertTrue(np.isnan(scan.estimates(rows)[0]))

    def test_bootstrap_standard_error_uses_sample_standard_deviation(self):
        draws = [[1., 2.], [3., 4.], [5., 6.]]
        with patch.object(scan, "estimates", side_effect=[[3., 4.], *draws]):
            result = scan.summarize(np.zeros((5, 4)), np.arange(5), np.zeros(5), 3, 1, 42)
        self.assertEqual(result["gmd_se"], 2.)
        self.assertEqual(result["gmd_4d_se"], 2.)
        self.assertTrue(np.isnan(scan.summarize(np.zeros((5, 4)), np.arange(5), np.zeros(5),
                                               0, 1, 42)["gmd_se"]))

    def test_matched_shots_and_signed_sideband_subtraction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ion = root/"Tr185p5_ion"
            out = root/"185p5_ele"
            ion.mkdir()
            out.mkdir()
            (root/"185p5_gmd").mkdir()
            self.assertEqual(pair_positions(root, root), [(185.5, ion, out)])
            position = PositionData(185.5, np.array([8399., 8400., 9100., 9101.]),
                                    np.array([0, 0, 0, 1]), np.arange(10.), [5, 5])
            ids = np.array([0, 1, 3, 5, 6, 7, 8])
            frames = tuple(CameraFrame(root / "camera.h5", i, i) for i in range(10))
            pairs = ShotPairs(np.arange(10, 20), np.repeat([0, 1], 5), frames,
                              ids, ids, ids + 1, position.gmd2_na[ids + 1], np.zeros(len(ids)), 10)
            bands = np.column_stack((ids**2, ids**3, ids+1, ids+1, ids**2/4, 3*ids**2/4))
            cfg = {k: v for k, (_, v) in NUMBERS.items()}
            cfg.update(tof_min=8400, tof_max=9100, subtract_background=True, source="clusters",
                       replicates=50, map_energy_max=2)
            with patch.object(scan, "matched_camera_yields",
                              return_value=(pairs, np.arange(len(ids)), ids, bands)) as projection, patch.object(
                    scan, "decode", return_value=position):
                scan.run_position(ion, out, 185.5, cfg)
            self.assertEqual(projection.call_args.args[-1][-2:], [(0., 1.), (1., 2.)])
            with (out/"shots.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["ion_frame"]) for r in rows], (ids+10).tolist())
            self.assertTrue(all(r["included"] == "1" for r in rows))
            self.assertEqual(int(rows[0]["xe_gate_count"]), 2)
            self.assertEqual(int(rows[1]["xe_gate_count"]), 0)
            self.assertEqual(float(rows[0]["4d_control"]), -3.)
            self.assertEqual(float(rows[2]["gmd2_na"]), 4.)
            with (out/"covariance.csv").open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(int(summary[0]["matched"]), 7)
            self.assertEqual(summary[0]["electron_folder"], out.name)
            figure = covariance_figure(summary, cfg)
            self.assertEqual(figure.layout.xaxis2.title.text, "Delay time (ps)")
            self.assertTrue(figure.layout.showlegend)
            self.assertEqual([trace.name for trace in figure.data if trace.showlegend],
                             ["GMD2 only", "GMD2 + 4d yield"])
            self.assertEqual(figure.layout.legend.groupclick, "togglegroup")
            original = summary[0]
            keys = [key + "_se" for key in scan.COVARIANCE_KEYS]
            self.assertTrue(any(np.isfinite(float(original[key])) for key in keys))
            legacy = {key: value for key, value in original.items() if key not in keys}
            restored, = scan.restore_standard_errors(root, [legacy], replicates=50, block=1, seed=42)
            for key in keys:
                if np.isfinite(expected := float(original[key])):
                    self.assertAlmostEqual(restored[key], expected)
            self.assertNotIn("gmd_se", legacy)
            with (out/scan.ENERGY_CSV).open() as stream:
                bins = list(csv.DictReader(stream))
            self.assertEqual([float(row["energy_min_ev"]) for row in bins], [0., 1.])
            for key in scan.COVARIANCE_KEYS:
                self.assertAlmostEqual(sum(float(row[key]) for row in bins), float(original[key]))
                self.assertAlmostEqual(sum(float(row[key+"_se"]) for row in bins), float(original[key+"_se"]))
            maps = energy_map_figures([bins])
            self.assertEqual(len(maps), 2)
            for figure in maps:
                heatmap, = [trace for trace in figure.data if trace.type == "heatmap"]
                self.assertEqual(list(heatmap.y), [0., 1., 2.])
                self.assertEqual(heatmap.coloraxis, "coloraxis")
                self.assertEqual(figure.layout.xaxis.title.text, "Delay time (ps)")
            self.assertEqual(maps[0].layout.coloraxis, maps[1].layout.coloraxis)
            self.assertEqual(list(energy_cut_figure(bins).data[0].x), [.5, 1.5])

    def test_hardware_pairing_survives_gaps_reordered_files_and_camera_restarts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            ion = root / "ion"
            ion.mkdir()
            slots = np.arange(24, dtype=np.int64)
            jitter = np.random.default_rng(8).integers(-2000, 2000, size=len(slots)) * 25
            frame_ns = slots * 100_000_000 + jitter + 100_000
            wall_seconds = 200
            for slot in slots[slots != 12]:
                reading = np.nan if slot == 8 else (slot + 1) * 1e-9
                sec, ns = divmod(wall_seconds * 10**9 + frame_ns[slot], 10**9)
                tdc = (0x6F << 56) | ((int(frame_ns[slot]) // 25) << 12) | (1 << 5)
                (ion / f"test_frame_{120 + slot}.tpx3").write_bytes(
                    PREFIX.pack(sec, ns, 0, reading) + tdc.to_bytes(8, "little")
                )

            def camera_file(name, start, indices):
                path = root / name
                times = start * 10**9 + frame_ns[indices] + 19_000_000
                with h5py.File(path, "w") as file:
                    file["raw/meta"] = np.column_stack((indices,
                        frame_ns[indices] // 25 + 50_000_000, np.zeros(len(times), dtype=np.int64),
                        times // 10**9, times % 10**9))
                    file.create_dataset("raw/data", shape=(len(times), 1, 1), dtype="u1")
                return path, len(indices)

            files = [
                camera_file("a-late.h5", 200, slots[14:]),
                camera_file("b-unrelated.h5", 100, slots),
                camera_file("z-early.h5", 200, np.array([i for i in range(2, 14) if i != 5])),
            ]
            export = root / "reports" / "matched shots.json"
            with patch("vmi_analysis.gui.shared.generated_dir", return_value=root / "cache"):
                job = shot_pairing.pairing_job(ion, root, -1, report_output=export)
                tof_shift_job = shot_pairing.pairing_job(ion, root, -1, "saved_row")
                with self.assertRaisesRegex(ValueError, "outside the workbench"):
                    shot_pairing.pairing_job(ion, root, -1, report_output=Path(job.extra["pairing_report"]))
            cached = Path(job.extra["pairing_report"])
            self.assertEqual(job_access(job).writes, {canonical_path(cached.parent), canonical_path(export)})
            completed = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(cached.read_bytes(), export.read_bytes())
            report = json.loads(cached.read_text(encoding="utf-8"))
            completed = subprocess.run(tof_shift_job.cmd, cwd=tof_shift_job.cwd,
                                       capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            tof_shift_report = json.loads(Path(tof_shift_job.extra["pairing_report"]).read_text(encoding="utf-8"))
            roster = root / "checkpoint.h5"
            sources = [(file, row) for file, length in files for row in range(length)]
            outcomes = np.full(len(sources), PROCESSED)
            failed = sources.index((files[2][0], 1))  # camera counter 3
            outcomes[failed] = FAILED
            with h5py.File(roster, "w") as file:
                write_frame_roster(file, sources, outcomes)
            (root / "checkpoint.json").write_text(
                json.dumps({"path": str(roster), "acquisition_frames": len(sources)}), encoding="utf-8"
            )
            pairs = pair_shots(ion, [file for file, _ in files], shift=-1)
            expected = [i for i in range(2, 23) if i not in (5, 7, 11, 12)]
            self.assertEqual(pairs.ion_numbers[pairs.ion_index].tolist(), [120 + i for i in expected])
            self.assertEqual([pairs.camera_frames[c].counter for c in pairs.camera_index], expected)
            self.assertEqual(pairs.ion_numbers[pairs.gmd_index].tolist(), [121 + i for i in expected])
            np.testing.assert_allclose(pairs.gmd2_na, np.array(expected) + 2)
            timeline, = pairs.timelines
            rows = alignment_rows(pairs, timeline)
            self.assertEqual(report["summary"]["complete_triples"], len(expected))
            self.assertEqual(report["summary"]["timestamp_pairs"], pairs.timing_count)
            self.assertEqual(report["summary"]["gmd_shift"], -1)
            self.assertEqual(report["summary"]["gmd_shift_by"], "frame_number")
            self.assertEqual(report["timelines"][0]["rows"], rows)
            by_slot = {row["slot"]: row for row in rows}
            self.assertEqual((by_slot[2]["ion"], by_slot[2]["counter"], by_slot[2]["source"]), (122, 2, 123))
            self.assertTrue(by_slot[2]["first_match"])
            self.assertEqual(by_slot[5]["ion"], 125)
            self.assertNotIn("counter", by_slot[5])
            self.assertNotIn("gmd", by_slot[5])
            self.assertEqual(by_slot[12]["counter"], 12)
            self.assertNotIn("ion", by_slot[12])
            self.assertAlmostEqual(by_slot[13]["ion_gap"], (frame_ns[13] - frame_ns[11]) / 1e6)
            self.assertIn("residual", by_slot[7])
            self.assertNotIn("gmd", by_slot[7])
            self.assertNotIn("gmd", by_slot[11])  # Ion frame 132 is missing.

            self.assertEqual(tof_shift_report["summary"]["gmd_shift_by"], "saved_row")
            tof_rows = {row["slot"]: row for row in tof_shift_report["timelines"][0]["rows"]}
            self.assertEqual(tof_rows[11]["source"], 133)
            saved_numbers = slots[slots != 12] + 120
            readings = (saved_numbers - 119).astype(float)
            readings[saved_numbers == 128] = np.nan
            aligned = gmd2_by_frame(readings, [0, len(readings)], -1)
            for number, reading in zip(saved_numbers, aligned, strict=True):
                row = tof_rows[int(number - 120)]
                if "counter" in row:
                    np.testing.assert_equal(row.get("gmd", np.nan), reading)

            ids = np.flatnonzero(outcomes == PROCESSED)
            with patch.object(scan, "electron_yields", return_value=(ids, ids[:, None] * 2)):
                result, selected, paired_ids, yields = scan.matched_camera_yields(
                    ion, root, {"gmd_shift": -1}, [(0, 15)]
                )
            expected.remove(3)
            self.assertEqual(result.ion_numbers[result.ion_index[selected]].tolist(), [120 + i for i in expected])
            self.assertTrue(paired_ids[0] > paired_ids[-1])
            np.testing.assert_array_equal(yields[:, 0], paired_ids * 2)

            with patch.object(scan, "electron_yields", return_value=(paired_ids, yields)) as project:
                _, pyabel_selected, pyabel_ids, pyabel_yields = scan.matched_camera_yields(
                    ion, root, {"gmd_shift": -1, "electron_backend": "pyabel"}, [(0, 15)]
                )
            self.assertLess(len(paired_ids), len(ids))
            np.testing.assert_array_equal(project.call_args.kwargs["selected_shots"], paired_ids)
            np.testing.assert_array_equal(pyabel_selected, selected)
            np.testing.assert_array_equal(pyabel_ids, paired_ids)
            np.testing.assert_array_equal(pyabel_yields, yields)

    def test_uniform_timestamps_cannot_disambiguate_a_frame_shift(self):
        from vmi_analysis.shot_pairing import _match_clocks

        time = np.arange(40) / 10
        wall = np.rint(time * 1e9).astype(np.int64)
        with self.assertRaisesRegex(ValueError, "multiple equally plausible"):
            _match_clocks(wall, time, wall + 19_000_000, time)
