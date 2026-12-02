import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import h5py

from vmi_analysis import shot_covariance as scan
from vmi_analysis.gui.panels.shot_covariance import (
    NUMBERS, control_histogram_figure, covariance_figure, energy_cut_figure, energy_map_figures,
    find_saved_scan, pair_positions, yield_figure,
)
from vmi_analysis.ion_pipeline import PositionData


class ShotCovarianceTests(unittest.TestCase):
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
            (out/"checkpoint.json").write_text('{"acquisition_frames": 10}', encoding="utf-8")
            (root/"185p5_gmd").mkdir()
            self.assertEqual(pair_positions(root, root), [(185.5, ion, out)])
            for i in range(10, 20):
                (ion/f"test_frame_{i}.tpx3").touch()
            position = PositionData(185.5, np.array([9399., 9400., 10500., 10501.]),
                                    np.array([0, 0, 0, 1]), np.arange(10.), [5, 5])
            ids = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9])
            bands = np.column_stack((ids**2, ids**3, ids+1, ids+1, ids**2/4, 3*ids**2/4))
            cfg = {k: v for k, (_, v) in NUMBERS.items()}
            cfg.update(subtract_background=True, source="clusters", replicates=50, map_energy_max=2)
            with patch.object(scan, "electron_yields", return_value=(ids, bands)) as projection, patch.object(
                    scan, "decode", return_value=position):
                scan.run_position(ion, out, 185.5, cfg)
            self.assertEqual(projection.call_args.args[-1][-2:], [(0., 1.), (1., 2.)])
            with (out/"shots.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["ion_frame"]) for r in rows], (ids+10).tolist())
            self.assertEqual([r["ion_frame"] for r in rows if r["included"] == "0"], ["14", "19"])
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
            (ion/"test_frame_12.tpx3").unlink()
            with self.assertRaisesRegex(ValueError, "pairing requires"):
                scan.ion_frames(ion)

    def test_repeated_camera_runs_use_the_unique_coincident_run_and_original_ids(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            roster = root/"roster.h5"
            manifest = root/"checkpoint.json"
            camera = {"path": str(roster), "acquisition_frames": 8}
            manifest.write_text(json.dumps(camera), encoding="utf-8")
            sources = []
            for name, start in (("early", 100), ("coincident", 200)):
                raw = root/(name + ".h5")
                sources.extend([str(raw)] * 4)
                with h5py.File(raw, "w") as f:
                    f["raw/meta"] = [[i, 0, 0, start+i, 0] for i in range(4)]
            with h5py.File(roster, "w") as f:
                f["frame_roster/id"] = np.arange(8)
                f["frame_roster/source_file"] = np.array(sources, dtype=h5py.string_dtype())
                f["frame_roster/frame_in_file"] = [0, 1, 2, 3] * 2
            paths = [root/f"test_frame_{i}.tpx3" for i in range(120, 124)]
            for path in paths:
                path.touch()
            yields = np.arange(14.).reshape(7, 2)
            ids = np.array([0, 1, 2, 3, 4, 6, 7])  # failed electron shot 5 retains its slot
            counts = np.array([21, 22, 23, 24])
            cfg = {k: v for k, (_, v) in NUMBERS.items()}
            for key in scan.ENERGY_FIELDS:
                del cfg[key]
            cfg.update(subtract_background=False, replicates=0)
            with (patch.object(scan, "read_timing", side_effect=[(200e9, 0), (203e9, 0)]),
                  patch.object(scan, "electron_yields", return_value=(ids, yields)),
                  patch.object(scan, "ion_shots", return_value=(counts, counts, np.zeros(4, dtype=int)))):
                scan.run_position(root, root, 1.0, cfg)
            with (root/"shots.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(int(r["electron_shot"]), int(r["ion_frame"]), int(r["xe_gate_count"]))
                              for r in rows], [(4, 120, 21), (6, 122, 23), (7, 123, 24)])
            with patch.object(scan, "read_timing", side_effect=[(99e9, 0), (202e9, 0)]):
                with self.assertRaisesRegex(ValueError, "unique complete camera run"):
                    scan.camera_run(manifest, camera, paths, "raw/meta")
