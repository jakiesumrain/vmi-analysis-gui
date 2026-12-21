import asyncio
import csv
import io
import json
import subprocess
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import h5py
import numpy as np
from nicegui import Client, ui

from vmi_analysis.centroiding.plot_data import load_plot_data, save_plot_data
from vmi_analysis.gui.jobs import JobManager
from vmi_analysis.gui.panels import pes as panel
from vmi_analysis.gui.panels.pes_shot_results import (
    SINGLE_FIT_SCHEMA, checkpoint_archive_peaks, load_checkpoint_fits, read_checkpoint_fit,
    save_checkpoint_fit, show_shot_results,
)
from vmi_analysis.pes import Geometry, PeakGuess, _analyze_image, fit_peaks, integrate_spectral_bins, main as image_main
from vmi_analysis.pes_slice import BIN_WIDTHS, slice_sectors, summarize_sectors
from vmi_analysis.pes_shots import (
    bootstrap_settings, index_checkpoint, main, observables, peak_windows, shot_multiplicities, shot_window_yields,
)


class SliceTests(unittest.TestCase):
    def test_sector_volume_and_vertical_direction(self):
        y, x = np.indices((51, 61))
        # Exact bilinear field. Left/right asymmetry cancels, top/bottom survives.
        image = 30. + (25 - y) + (x - 30)
        sectors = slice_sectors(image, [[1., 4.]], .25, 2)
        data = summarize_sectors(np.stack([sectors, sectors * .5, sectors * 1.5]), .80)
        for width in BIN_WIDTHS:
            mask = data["direct_width_deg"] == width
            mu = np.cos(np.deg2rad(np.arange(0, 181, width)))
            expected = 30 * (8**3 - 4**3) / 3 + (8**4 - 4**4) / 4 * (mu[1:] + mu[:-1]) / 2
            np.testing.assert_allclose(data["direct_estimate"][0, mask], expected, rtol=.001)
            np.testing.assert_allclose(data["direct_se"][0, mask], expected / np.sqrt(2), rtol=.001)
            np.testing.assert_allclose(data["direct_ci_lower"][0, mask], expected * .6, rtol=.001)
            np.testing.assert_allclose(data["direct_ci_upper"][0, mask], expected * 1.4, rtol=.001)

    def test_anticorrelated_subbins_cancel_before_uncertainty(self):
        base = slice_sectors(np.ones((31, 31)), [[4, 9]], None, 1)
        noise = np.tile([1., -1.], (1, 90))
        result = summarize_sectors(np.stack([base, base + noise, base - noise]), .95)
        mask = result["direct_width_deg"] == 10
        np.testing.assert_allclose(result["direct_estimate"][0, mask], 19 / 3)
        np.testing.assert_allclose(result["direct_se"][0, mask], 0, atol=1e-10)


class PyAbelBootstrapTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.checkpoint = self.root / "corrected.h5"
        self.pooled = self.root / "pooled.npz"
        self.x_edges = np.arange(38) / 2
        self.y_edges = np.arange(34) / 2
        self.geometry = Geometry((18, 15), 90, 2)
        self.roster = [10, 0, 400, 13, 93]  # Shot 0 has no hits and IDs are not sorted.
        rng = np.random.default_rng(314)
        events = [(13, 0, 0), (93, self.x_edges[-1], self.y_edges[-1]), (400, 1.5, 2)]
        for index, shot in enumerate((10, 400, 13, 93)):
            angle = rng.uniform(0, 2 * np.pi, 300 + 72 * index)
            r = rng.normal(6 + index * 0.2, 1.6, len(angle))
            x = (18.5 + r * np.cos(angle)) / 2
            y = (15.5 + r * np.sin(angle)) / 2
            events.extend(zip(np.full(x.size, shot), x, y))
        rng.shuffle(events)
        self.ids, self.x, self.y = map(np.array, zip(*events, strict=True))
        with h5py.File(self.checkpoint, "w") as source:
            source.attrs["schema_version"] = 1
            for path, data in (("shots/id", self.roster), ("events/shot_id", self.ids.astype("i8")),
                               ("events/x_corrected", self.x), ("events/y_corrected", self.y),
                               ("geometry/x_edges", self.x_edges), ("geometry/y_edges", self.y_edges)):
                source.create_dataset(path, data=data, chunks=True)
            source["geometry"].attrs.update(center_xy=(9.25, 7.75), resolution_factor=2,
                                            x_direction="right", y_direction="down", coordinate_units="detector_pixel")
        self.inversion = ["--alpha", "0.4", "--abel-method", "three_point", "--beta-order", "2",
                          "--quadrants", "ur,ll", "--symmetry-axis", "both"]
        main([str(self.checkpoint), "--rotation", "90", "--output", str(self.pooled), *self.inversion])
        self.peaks = [{"name": "Xe", "center": 4, "window": [1.4, 5.6]}]

    def histogram(self, indices):
        x = np.concatenate([self.x[self.ids == self.roster[index]] for index in indices])
        y = np.concatenate([self.y[self.ids == self.roster[index]] for index in indices])
        return np.histogram2d(y, x, bins=(self.y_edges, self.x_edges))[0].astype(np.int64)

    def test_pooled_matches_image_cli_including_checkpoint_bin_edges(self):
        expected = self.histogram(range(len(self.roster)))
        geometry, shots, image, _ = index_checkpoint(self.checkpoint, None, 90)
        self.assertEqual(geometry, self.geometry)
        self.assertEqual(shots, len(self.roster))
        self.assertEqual(image.dtype, np.int64)
        np.testing.assert_array_equal(image, expected)
        self.assertEqual(image[-1, -1], 1)
        self.assertEqual(image[4, 3], 1)
        native = self.root / "counts.npy"
        result = self.root / "image.npz"
        np.save(native, expected)
        image_main(["--image", str(native), "18", "15", "90", "2", "--output", str(result), *self.inversion])
        _, arrays = load_plot_data(result)
        _, actual = load_plot_data(self.pooled)
        for name, expected_array in arrays.items():
            np.testing.assert_array_equal(actual[name], expected_array)

    def test_joint_legendre_refits_the_checkpoint(self):
        from vmi_analysis.pes_joint import joint_model
        model = joint_model(self.peaks, [.1, 20], "Constant", max_order=2, nonnegative=True)
        target = self.root / "joint.npz"
        main([str(self.checkpoint), "--pooled", str(self.pooled), "--peaks", json.dumps(self.peaks),
              "--joint", json.dumps(model), "--replicates", "12", "--output", str(target)])
        meta, data = load_plot_data(target)
        self.assertEqual(meta["engine"], "PyAbel")
        self.assertTrue(meta["joint"]["nonnegative"])
        self.assertFalse(any(meta["diagnostics"]["negative"]))
        self.assertEqual(data["area_draws"].shape, (13, 1, 2))
        self.assertEqual(data["observed"].shape[0], 2)
        self.assertEqual(data["angular"].shape, (5, 1, 181))

    def test_shot_yields_keep_empty_shots_and_add_up_to_the_pooled_spectrum(self):
        windows = [(0., 2.), (1.5, 4.), (4., 8.)]
        options = dict(rotation=90, alpha=.4, method="three_point", quadrants=("ur", "ll"), symmetry_axis="both")
        ids, yields = shot_window_yields(self.checkpoint, windows, **options)

        def integrated(image):
            _, energy, signal, _, _ = _analyze_image(image, self.geometry, .4, "three_point", 0,
                                                      use_quadrants=(True, False, True, False), symmetry_axis=(0, 1))
            return [integrate_spectral_bins(np.r_[0., energy], np.r_[0., signal], window)[0] for window in windows]

        np.testing.assert_array_equal(ids, self.roster)
        np.testing.assert_array_equal(yields[1], 0)
        np.testing.assert_allclose(yields, [integrated(self.histogram([i])) for i in range(len(ids))], atol=1e-10)
        np.testing.assert_allclose(yields.sum(axis=0), integrated(self.histogram(range(len(ids)))), atol=1e-10)
        positions = [4, 1, 0]
        with patch("vmi_analysis.pes_shots._analyze_image", wraps=_analyze_image) as invert:
            selected_ids, selected_yields = shot_window_yields(self.checkpoint, windows, **options,
                                                               selected_shots=ids[positions])
        # One analysis determines the energy grid, and only the two selected shots with hits are inverted.
        self.assertEqual(invert.call_count, 3)
        np.testing.assert_array_equal(selected_ids, ids[positions])
        np.testing.assert_array_equal(selected_yields, yields[positions])

    def run_bootstrap(self, block_length, output):
        main([str(self.checkpoint), "--pooled", str(self.pooled), "--peaks", json.dumps(self.peaks),
              "--replicates", "12", "--seed", "3", "--confidence", "0.8", "--block-length", str(block_length),
              "--output", str(output)])
        return load_plot_data(output)

    def test_independent_and_moving_blocks_match_hand_built_histograms_and_repeat(self):
        for length in (1, 2):
            with self.subTest(length=length):
                meta, result = self.run_bootstrap(length, self.root / "bootstrap.npz")
                self.assertEqual(meta["bootstrap"], bootstrap_settings(12, 3, .8, length))
                self.assertEqual(meta["peaks"][0]["name"], "Xe")
                _, repeated = self.run_bootstrap(length, self.root / "repeated.npz")
                for key, values in result.items():
                    np.testing.assert_array_equal(values, repeated[key])
                rng = np.random.default_rng(3)
                actual_draws = np.random.default_rng(3)
                samples = []
                for _ in range(12):
                    starts = rng.integers(6 - length, size=(5 + length - 1) // length)
                    draws = [start + offset for start in starts for offset in range(length)][:5]
                    np.testing.assert_array_equal(shot_multiplicities(actual_draws, 5, length),
                                                  np.bincount(draws, minlength=5))
                    sample = _analyze_image(self.histogram(draws), self.geometry, 0.4, "three_point", 2,
                                            use_quadrants=(True, False, True, False), symmetry_axis=(0, 1))
                    samples.append(self.measure(*sample[1:3], sample[4]))
                central = _analyze_image(self.histogram(range(5)), self.geometry, 0.4, "three_point", 2,
                                         use_quadrants=(True, False, True, False), symmetry_axis=(0, 1))
                np.testing.assert_allclose(result["estimate"], self.measure(*central[1:3], central[4]), atol=1e-13)
                # Evaluate each draw's own window yield and beta together at 0, 90 and 180 degrees.
                def density(row):
                    return row[len(result["energy"])] * (1 + row[-1] * np.array([1, -.5, 1])) / (4 * np.pi)

                polar = np.array([density(row) for row in samples])
                np.testing.assert_allclose(result["angular_estimate"][0, ::90], density(result["estimate"]))
                np.testing.assert_allclose(result["angular_se"][0, ::90], np.nanstd(polar, axis=0, ddof=1))
                np.testing.assert_allclose(result["angular_ci_lower"][0, ::90], np.nanquantile(polar, .1, axis=0))
                np.testing.assert_allclose(result["angular_ci_upper"][0, ::90], np.nanquantile(polar, .9, axis=0))
                for index, column in enumerate(np.asarray(samples).T):
                    valid = column[np.isfinite(column)]
                    self.assertEqual(result["valid_replicates"][index], len(valid))
                    if len(valid) >= (2 if index <= len(result["energy"]) else 11):
                        np.testing.assert_allclose(result["se"][index], valid.std(ddof=1), atol=1e-13)
                        np.testing.assert_allclose([result["ci_lower"][index], result["ci_upper"][index]],
                                                   np.quantile(valid, [0.1, 0.9]), atol=1e-13)
                    else:
                        self.assertTrue(np.isnan(result["ci_lower"][index]))

    def measure(self, x, y, angular):
        low, high = self.peaks[0]["window"]

        def area(grid, values):
            nodes = np.r_[low, grid[(grid > low) & (grid < high)], high]
            return np.trapezoid(np.interp(nodes, grid, values), nodes)

        grid, (isotropic, angular2) = angular
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = np.where(isotropic > 0, angular2 / isotropic, np.nan)
        denominator = area(grid, isotropic)
        window_beta = area(grid, angular2) / denominator if denominator > 0 else np.nan
        return np.r_[y, area(x, y), beta, window_beta]

    def test_weak_or_unsampled_beta_window_has_no_interval(self):
        self.peaks = [{"center": .6, "window": [.5, .7], "name": "Narrow"}]
        _, result = self.run_bootstrap(1, self.root / "narrow.npz")
        self.assertTrue(np.isfinite(result["estimate"][len(result["energy"])]))
        self.assertEqual(result["valid_replicates"][-1], 0)
        for key in ("estimate", "se", "ci_lower", "ci_upper"):
            self.assertTrue(np.isnan(result[key][-1]))
            self.assertTrue(np.isnan(result["angular_" + key]).all())
        angular = (np.arange(1., 5.), np.array([[0., 0., 0., 0.], [1., 1., 1., 1.]]))
        result = observables(angular[0], np.ones(4), angular, [{"window": [1., 3.]}])
        self.assertTrue(np.isnan(result[-1]))

    def test_bootstrap_energy_density_rescales_with_alpha_and_peak_yield_is_invariant(self):
        meta, original = self.run_bootstrap(1, self.root / "bootstrap.npz")
        self.assertEqual(meta["density_version"], 1)
        pooled = self.root / "double-alpha.npz"
        output = self.root / "double-alpha-shots.npz"
        main([str(self.checkpoint), "--rotation", "90", "--output", str(pooled), *self.inversion, "--alpha", ".8"])
        peaks = [dict(center=peak["center"] * 2, window=[bound * 2 for bound in peak["window"]])
                 for peak in self.peaks]
        main([str(self.checkpoint), "--pooled", str(pooled), "--peaks", json.dumps(peaks),
              "--replicates", "12", "--seed", "3", "--confidence", "0.8", "--output", str(output)])
        _, scaled = load_plot_data(output)
        np.testing.assert_array_equal(scaled["energy"], original["energy"] * 2)
        np.testing.assert_array_equal(scaled["beta_energy"], original["beta_energy"] * 2)
        n = len(original["energy"])
        for key in ("estimate", "se", "ci_lower", "ci_upper"):
            np.testing.assert_allclose(scaled[key][:n], original[key][:n] / 2)
            np.testing.assert_allclose(scaled[key][n:], original[key][n:])
            np.testing.assert_allclose(scaled["direct_" + key], original["direct_" + key])
        np.testing.assert_array_equal(scaled["valid_replicates"], original["valid_replicates"])

    def test_agent_builders_use_the_same_reserved_subprocesses(self):
        manager = Mock(spec=JobManager)
        manager.preview_read_access.return_value = nullcontext()
        parent, _ = panel._prepare_spectra(manager, {"checkpoint": str(self.checkpoint), "rotation": 90})
        self.assertEqual(parent.reads, [str(self.checkpoint)])
        self.assertEqual(parent.extra["panel_form"]["input_mode"], "checkpoint")
        self.assertEqual(parent.cmd[2], "vmi_analysis.pes_shots")
        parent.status = "done"
        parent.extra["pes_spectra"] = str(self.pooled)
        manager.get.return_value = parent
        with patch.object(panel, "generated_dir", return_value=self.root):
            job, _ = panel._prepare_shot_bootstrap(
                manager, {"spectrum_job_id": parent.id, "peaks": self.peaks, "replicates": 3})
        self.assertEqual(job.reads, [str(self.checkpoint), str(self.pooled)])
        self.assertEqual(job.writes, [job.extra[panel.SHOTS_RESULT]])
        with patch.object(panel, "generated_dir", return_value=self.root):
            fit, _ = panel._prepare_shot_bootstrap(manager, {
                "spectrum_job_id": parent.id, "peaks": self.peaks, "replicates": 12, "method": "joint",
                "region": [.1, 20], "baseline": "Constant", "max_order": 2, "nonnegative": True})
        self.assertEqual(fit.extra["panel_form"]["method"], "joint")
        self.assertTrue(fit.extra["panel_form"]["nonnegative"])
        self.assertTrue(json.loads(fit.cmd[fit.cmd.index("--joint") + 1])["nonnegative"])
        self.assertEqual(json.loads(fit.cmd[fit.cmd.index("--joint") + 1])["max_order"], 2)
        subprocess.run(job.cmd, cwd=self.root, check=True, capture_output=True, timeout=30)
        self.assertTrue(Path(job.extra[panel.SHOTS_RESULT]).is_file())
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            panel.shot_bootstrap_job(manager, parent, self.peaks, block_length=6)
        old_meta, arrays = load_plot_data(self.pooled)
        old_meta.pop("density_version")
        save_plot_data(self.pooled, old_meta, **arrays)
        with self.assertRaisesRegex(ValueError, "Generate a new pooled spectrum"):
            panel.shot_bootstrap_job(manager, parent, self.peaks)
        windows = peak_windows([dict(self.peaks[0], peak=3), dict(center=2, window=[1, 3], peak=4)])
        self.assertEqual([peak["peak"] for peak in windows], [4, 3])
        self.assertEqual(peak_windows(windows), windows)

    def test_result_display_and_checkpoint_fit_roundtrip(self):
        output = self.root / "bootstrap.npz"
        self.run_bootstrap(1, output)
        meta, _ = load_plot_data(self.pooled)
        x = np.linspace(0, 10, 201)
        y = 4 * np.exp(-((x - 4.2) / .35) ** 2)
        result = fit_peaks(x, y, [2, 7], [PeakGuess("Gaussian", 4.2, .8)], "None")
        peak = result[-1][0]
        center, half = peak["center"], peak["fwhm"] / 2
        peak.update(name="Xe", window=[center - half, center + half])
        saved = self.root / "fit.json"
        save_checkpoint_fit(saved, meta, "None", result)
        [(model, reopened)] = load_checkpoint_fits(saved, meta, x, y)
        self.assertEqual(model, "None")
        self.assertEqual(reopened[-1], [peak])
        np.testing.assert_allclose(reopened[4], result[4], atol=1e-12)
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            load_checkpoint_fits(saved, dict(meta, alpha=2), x, y)
        old_context = dict(meta)
        old_context.pop("density_version")
        with self.assertRaisesRegex(ValueError, "different intensity scale"):
            load_checkpoint_fits(saved, old_context, x, y)
        client = Client(ui.page("/_test_pyabel_shot_result"))
        self.addCleanup(client.delete)
        job = panel.Job(panel.SHOTS_JOB_NAME, status="done", extra={panel.SHOTS_RESULT: str(output)})
        charts = [Mock() for _ in range(5)]
        create_chart = Mock(side_effect=charts)
        with client:
            show_shot_results(JobManager(), job, panel.SHOTS_RESULT, create_chart)
            selector = next(element for element in client.elements.values() if isinstance(element, ui.select))
            table = next(element for element in client.elements.values() if isinstance(element, ui.table))
            self.assertEqual(selector.value, "percentile")
            self.assertIn("80% bootstrap percentile interval", selector.options.values())
            self.assertEqual([(row["name"], row["quantity"]) for row in table.rows], [("Xe", "Yield"), ("Xe", "β2")])
            section = next(element for element in client.elements.values()
                           if isinstance(element, ui.expansion) and element.text == "Pointwise uncertainties")
            self.assertFalse(section.value)
            self.assertEqual(create_chart.call_count, 3)
            polar = charts[2].update_figure.call_args.args[0]
            self.assertEqual(polar["layout"]["polar"]["angularaxis"]["rotation"], 90)
            curve = next(t for t in polar["data"] if "hovertemplate" in t)
            self.assertEqual(curve["type"], "scatterpolar")
            self.assertEqual(list(curve["theta"]), list(range(361)))
            self.assertIn("80% bootstrap percentile interval", curve["hovertemplate"])
            width = next(element for element in client.elements.values()
                         if isinstance(element, ui.select) and 10 in element.options)
            self.assertEqual(width.value, 10)
            direct = polar["data"][-1]
            self.assertEqual(direct["name"], "Direct slice")
            self.assertEqual(list(direct["theta"]), list(range(5, 360, 10)))
            self.assertIn("80% bootstrap percentile interval", direct["hovertemplate"])
            width.value = 5
            self.assertEqual(len(charts[2].update_figure.call_args.args[0]["data"][-1]["theta"]), 72)
            width.value = 0
            self.assertFalse(any(t.get("name") == "Direct slice"
                                 for t in charts[2].update_figure.call_args.args[0]["data"]))
            section.open()
            self.assertIn("80% pointwise percentile interval",
                          charts[3].update_figure.call_args.args[0]["data"][-1]["hovertemplate"])
            self.assertEqual(charts[3].update_figure.call_args.args[0]["layout"]["yaxis"]["title"]["text"],
                             "dN/dE (electrons/eV)")
            self.assertEqual(charts[0].update_figure.call_args.args[0]["layout"]["yaxis"]["title"]["text"],
                             "Integrated yield (electrons)")
            self.assertEqual(charts[4].update_figure.call_args.args[0]["layout"]["title"]["text"],
                             "Angular anisotropy uncertainty")
            section.close()
            section.open()
            self.assertEqual(create_chart.call_count, 5)
            selector.value = "se"
            self.assertIn("error_y", charts[0].update_figure.call_args.args[0]["data"][0])

    def test_fit_archive_appends_windows_renames_and_upgrades_single_fit_files(self):
        meta, _ = load_plot_data(self.pooled)
        x = np.linspace(0, 10, 201)
        y = 3 * np.exp(-((x - 3) / .3) ** 2) + 4 * np.exp(-((x - 7) / .4) ** 2)
        together = fit_peaks(x, y, [1, 9], [PeakGuess("Gaussian", 3, .6), PeakGuess("Gaussian", 7, .7)], "None")
        first, second = together[-1]
        for peak in first, second:
            center, half = peak["center"], peak["fwhm"] / 2
            peak["window"] = [center - half, center + half]
        saved = self.root / "archive.json"
        saved.write_text(json.dumps(dict(schema=SINGLE_FIT_SCHEMA, context=meta, baseline="None",
                                         fit_x=together[0].tolist(), background=together[2].tolist(),
                                         peaks=[dict(first, name="First")])), encoding="utf-8")
        self.assertEqual(len(load_checkpoint_fits(saved, meta, x, y)), 1)
        self.assertEqual(save_checkpoint_fit(saved, meta, "None", together), (1, 0))
        archive = read_checkpoint_fit(saved, context=meta)
        self.assertEqual([peak.get("name", "") for peak in checkpoint_archive_peaks(archive)], ["First", ""])
        self.assertEqual([peak["peak"] for peak in checkpoint_archive_peaks(archive)], [1, 2])
        self.assertEqual(len(archive["fits"]), 2)
        _, restored = load_checkpoint_fits(saved, meta, x, y)[1]
        np.testing.assert_allclose(restored[4], together[4], atol=1e-12)
        before = saved.read_bytes()
        self.assertEqual(save_checkpoint_fit(saved, meta, "None", together), (0, 0))
        self.assertEqual(saved.read_bytes(), before)
        first["name"] = "Renamed"
        self.assertEqual(save_checkpoint_fit(saved, meta, "None", together), (0, 1))
        archive = read_checkpoint_fit(saved, context=meta)
        self.assertEqual([fit["peaks"][0]["name"] for fit in archive["fits"]], ["Renamed", "Renamed"])
        self.assertEqual(len(checkpoint_archive_peaks(archive)), 2)

    def test_panel_builds_with_both_input_modes(self):
        client = Client(ui.page("/_test_pyabel_shot_panel"))
        self.addCleanup(client.delete)
        with client, patch("vmi_analysis.gui.panels.common.shared.settings_store", return_value={}):
            panel.build(JobManager())
            mode = next(element for element in client.elements.values()
                        if isinstance(element, ui.select) and element.options == {
                            "images": "VMI images", "checkpoint": "Corrected shot checkpoint"})
            checkpoint = next(element for element in client.elements.values()
                              if getattr(element, "label", "") == "Corrected Circularize checkpoint (.h5)")
            self.assertFalse(checkpoint.visible)
            mode.value = "checkpoint"
            self.assertTrue(checkpoint.visible)

    def test_manual_fit_and_uncertainty_buttons_use_the_pooled_checkpoint(self):
        client = Client(ui.page("/_test_pyabel_manual_workflow"))
        self.addCleanup(client.delete)
        jobs = []
        callbacks = {}
        store = {
            "pes.input_mode": "checkpoint", "pes.checkpoint": str(self.checkpoint), "pes.rotation": 90,
            "pes.alpha": .4, "pes.abel_method": "three_point", "pes.beta_order": 2,
            "pes.fit_xmin": .5, "pes.fit_xmax": 9,
            "pes.ymin": -3, "pes.ymax": 3,
            "pes.peak_guesses": json.dumps([dict(profile="Gaussian", center=4, gaussian_fwhm=2)]),
            "pes.checkpoint_fit_file": str(self.root / "named.json"), "pes.shots.replicates": 3,
        }

        def submit(job):
            subprocess.run(job.cmd, cwd=self.root, check=True, capture_output=True, timeout=30)
            job.status = "done"
            jobs.append(job)
            return job

        manager = Mock(spec=JobManager)
        manager.jobs.side_effect = lambda: jobs
        manager.submit.side_effect = submit
        manager.preview_read_access.return_value = nullcontext()
        manager.write_access.return_value = nullcontext()
        bind_input_event = ui.input.on

        def track_input_event(element, event_type, handler=None, *args, **kwargs):
            if event_type == "keydown.enter":
                callbacks[event_type] = handler
            return bind_input_event(element, event_type, handler, *args, **kwargs)

        with client, patch.object(panel, "generated_dir", return_value=self.root), \
                patch("vmi_analysis.gui.panels.common.shared.settings_store", return_value=store), \
                patch.object(ui.button, "on_click", lambda button, handler: callbacks.__setitem__(button.text, handler)), \
                patch.object(ui.input, "on", track_input_event), \
                patch.object(panel, "plot_options", wraps=panel.plot_options) as plot_options, \
                patch.object(ui, "notify") as notify:
            def native_spectrum():
                return next(call.args[0] for call in reversed(plot_options.call_args_list)
                            if call.args[0].layout.yaxis.title.text == "dN/dE (electrons/eV)"
                            and call.args[0].layout.height == 402)

            panel.build(manager)
            callbacks["Generate spectra"]()
            original = native_spectrum()
            self.assertEqual(len(original.data), 1)
            self.assertTrue(original.layout.yaxis.autorange)
            with patch.object(ui.download, "content") as download:
                callbacks["Download spectra CSV"]()
            spectrum_row = next(csv.DictReader(io.StringIO(download.call_args.args[0])))
            self.assertEqual(spectrum_row["intensity_unit"], "electrons/eV")
            asyncio.run(callbacks["Fit peaks"]())
            overlay = native_spectrum()
            spectrum, curve = overlay.data
            np.testing.assert_array_equal(spectrum.x, original.data[0].x)
            np.testing.assert_array_equal(spectrum.y, original.data[0].y)
            self.assertEqual(overlay.layout.uirevision, original.layout.uirevision)
            self.assertEqual(curve.name, "Peak fit")
            self.assertEqual(curve.line.color, panel.SERIES_COLORS[1])
            self.assertEqual(len(overlay.layout.shapes), 2)
            window = overlay.layout.shapes[1]
            self.assertEqual(window.fillcolor, curve.line.color)
            self.assertTrue(.5 <= curve.x[0] < curve.x[-1] <= 9)
            callbacks["Save fit results"]()
            self.assertTrue(Path(store["pes.checkpoint_fit_file"]).is_file())
            archive = read_checkpoint_fit(Path(store["pes.checkpoint_fit_file"]))
            peak = archive["fits"][0]["peaks"][0]
            self.assertEqual([window.x0, window.x1], peak["window"])
            notify.assert_called_once_with("Saved fit results · added 1 · renamed 0", type="positive")
            upper = next(element for element in client.elements.values()
                         if getattr(element, "label", None) == "Fit X max (eV)")
            upper.value = 7
            asyncio.run(callbacks["Fit peaks"]())
            callbacks["Save fit results"]()
            self.assertNotIn("Open fit results", callbacks)
            callbacks["keydown.enter"]()
            saved_fits = next(element for element in client.elements.values()
                              if isinstance(element, ui.select) and element.label == "Inspect saved fit")
            self.assertEqual(len(saved_fits.options), 2)
            self.assertLess(native_spectrum().data[1].x[-1], curve.x[-1])
            saved_fits.value = 0
            np.testing.assert_array_equal(native_spectrum().data[1].x, curve.x)
            np.testing.assert_allclose(native_spectrum().data[1].y, curve.y)
            callbacks["Calculate uncertainties"]()
            self.assertEqual([job.name for job in jobs], [panel.JOB_NAME, panel.SHOTS_JOB_NAME])
            meta, _ = load_plot_data(jobs[-1].extra[panel.SHOTS_RESULT])
            self.assertEqual(len(meta["peaks"]), 2)
            self.assertEqual(meta["bootstrap"]["replicates"], 3)
            self.assertTrue(any(element.text == "Download uncertainty CSV" for element in client.elements.values()
                                if isinstance(element, ui.button)))
            with patch.object(ui.download, "content") as download:
                callbacks["Download uncertainty CSV"]()
            rows = list(csv.DictReader(io.StringIO(download.call_args.args[0])))
            direct = [row for row in rows if row["kind"] == "direct"]
            self.assertEqual({int(row["bin_width_deg"]) for row in direct}, set(BIN_WIDTHS))
            self.assertEqual(sum(row["bin_width_deg"] == "10" for row in direct), 2 * 18)
            self.assertTrue(all(row["x_unit"] == "degrees" and row["se"] for row in direct))
            csv_units = {row["quantity"]: row["value_unit"] for row in rows}
            self.assertEqual(csv_units, {"beta": "dimensionless", "yield": "electrons", "spectrum": "electrons/eV",
                                         "dN_dOmega": "electrons/sr"})
            saved = Path(store["pes.checkpoint_fit_file"])
            path_field = next(element for element in client.elements.values()
                              if getattr(element, "label", None) == "Fit results file (.json)")
            unrelated = self.root / "unrelated.json"
            unrelated.write_text("{}", encoding="utf-8")
            path_field.value = str(unrelated)
            callbacks["Delete fit results file"]()
            self.assertNotIn("Delete", callbacks)
            self.assertTrue(unrelated.is_file())
            path_field.value = str(saved)
            callbacks["Delete fit results file"]()
            self.assertTrue(saved.is_file())
            callbacks["Cancel"]()
            self.assertTrue(saved.is_file())
            callbacks["Delete fit results file"]()
            callbacks["Delete"]()
            self.assertFalse(saved.exists())
            self.assertTrue(Path(jobs[-1].extra[panel.SHOTS_RESULT]).is_file())
            self.assertTrue(unrelated.is_file())
            callbacks["View latest spectra"]()
            self.assertEqual(len(native_spectrum().data), 1)
