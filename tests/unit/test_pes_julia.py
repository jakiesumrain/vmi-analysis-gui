"""Check the subprocess contract for the two Julia PES estimators."""

import json
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from nicegui import Client, ui

from vmi_analysis import pes_julia
from vmi_analysis import pes_julia_fit
from vmi_analysis.pes_block_length import recommend
from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import Job, JobManager
from vmi_analysis.gui.panel_operations import build_registry
from vmi_analysis.gui.panels import pes_julia as panel


class JuliaPESBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.basis = self.root / "basis.h5"
        with h5py.File(self.basis, "w") as file:
            file["geometry"] = "half_plane"
        self.output = self.root / "spectra.csv"
        runtime = patch.object(pes_julia, "julia_runtime", return_value=("julia", self.root))
        runtime.start()
        self.addCleanup(runtime.stop)

    def test_shots_and_counts_share_the_pyabel_slice_quadrature(self):
        from vmi_analysis.pes_slice import SliceWeights, slice_sectors, bin_grid

        source = self.root / "shots.h5"
        with h5py.File(self.basis, "a") as file:
            file["x"] = np.arange(19)
            file["params"] = [.6]
        with h5py.File(source, "w") as file:
            file.create_group("geometry").attrs["resolution_factor"] = np.int64(2)
        image = np.random.default_rng(42).normal(size=(37, 37))
        windows = [(.8, 2.3), (3.1, 4.)]
        expected = slice_sectors(image, windows, .2, 2)
        for mode in ("counts", "shots"):
            options = pes_julia.analysis_options(mode, alpha=.2, resolution=2, windows=windows)
            path = self.root / "windows.h5"
            pes_julia._write_slice_plan(path, self.basis, source, options)
            with h5py.File(path) as plan:
                for key, values in zip(("widths", "centers", "areas"), bin_grid()):
                    np.testing.assert_array_equal(plan[key], values)
                for i, target in enumerate(expected, 1):
                    weights = SliceWeights(*(plan[str(i)][key][()] for key in SliceWeights._fields))
                    np.testing.assert_array_equal(weights.sample(image), target)

    def test_count_image_preserves_detector_rows_and_columns(self):
        counts = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint64)
        source = self.root / "counts.npy"
        np.save(source, counts)

        def julia(command, *, check, env):
            self.assertTrue(check)
            mode, data, basis, output, *options = command[4:]
            self.assertEqual((mode, basis), ("counts", str(self.basis)))
            self.assertEqual(options[:9], ["0.5", "0.0", "90", "", "", "2.0", "2", "3", "half_plane"])
            self.assertEqual(Path(options[9]).read_text(encoding="ascii"), "0.1\t0.2\n0.2\t0.3\n")
            self.assertEqual(options[10], "uniform")
            self.assertEqual(len(options), 11)
            actual = np.fromfile(data, dtype=np.float64).reshape((2, 3), order="F")
            np.testing.assert_array_equal(actual, counts)
            Path(output).write_text("completed", encoding="utf-8")

        with patch.object(pes_julia.subprocess, "run", side_effect=julia):
            pes_julia.run("counts", source, self.basis, self.output, alpha=.5, resolution=2, rotation=90,
                          e_min=.1, e_max=.3, delta_e=.1)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "completed")
        np.testing.assert_array_equal(np.load(source), counts)

    def test_shot_checkpoint_passes_through_and_a_failed_run_preserves_results(self):
        source = self.root / "checkpoint.h5"
        source.touch()
        self.output.write_text("previous", encoding="utf-8")

        def julia(command, *, check, env):
            self.assertTrue(check)
            mode, data, basis, output, *options = command[4:]
            self.assertEqual((mode, data, basis), ("shots", str(source), str(self.basis)))
            self.assertEqual(options[:9], ["1", "0.0", "0", "", "", "20", "0.95", "2", "42"])
            self.assertEqual(Path(options[9]).read_text(encoding="ascii"), "1.0\t3.0\n")
            self.assertEqual(options[10], "legacy")
            self.assertEqual(options[11], "8")
            Path(output).write_text("partial", encoding="utf-8")
            raise CalledProcessError(1, command)

        with patch.object(pes_julia.subprocess, "run", side_effect=julia):
            with self.assertRaises(CalledProcessError):
                pes_julia.run("shots", source, self.basis, self.output,
                              windows=[(1, 3)], replicates=20, block_length=2, window_batch=8)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous")

    def test_rejects_interpolated_images_and_missing_bootstrap_windows(self):
        source = self.root / "interpolated.npy"
        np.save(source, np.ones((2, 3), dtype=float))
        with patch.object(pes_julia.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "nonnegative integers"):
                pes_julia.run("counts", source, self.basis, self.output)
            with self.assertRaisesRegex(ValueError, "at least one energy window"):
                pes_julia.run("shots", source, self.basis, self.output)
        launch.assert_not_called()

    def test_spectrum_only_accepts_weighted_histogram_and_selected_quadrants(self):
        counts = np.array([[.5, 1., 8.25], [3., 4., 5.]])
        source = self.root / "weighted.npy"
        np.save(source, counts)

        def julia(command, *, check, env):
            mode, data, _, output, *options = command[4:]
            self.assertEqual(mode, "counts")
            self.assertEqual(options[2:5], ["90", "3", "1"])  # rotation and brightest (column, row)
            self.assertEqual(options[10:], ["spectrum", "0,1,1,0"])
            np.testing.assert_array_equal(np.fromfile(data, dtype=np.float64).reshape(counts.shape, order="F"), counts)
            Path(output).write_text("completed", encoding="utf-8")

        with patch.object(pes_julia.subprocess, "run", side_effect=julia):
            pes_julia.run("counts", source, self.basis, self.output, spectrum_only=True,
                          quadrants="ul,ll", brightest_center=True, rotation=90)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "completed")

    def test_uniform_grid_validates_exact_coverage_and_migrates_adjacent_windows(self):
        self.assertEqual(pes_julia.uniform_windows(30000, 40000, 1000)[-1], (39000, 40000))
        with self.assertRaisesRegex(ValueError, "whole multiple"):
            pes_julia.uniform_windows(30000, 40000, 3000)
        self.assertEqual(pes_julia.legacy_energy_grid("1, 2\n2, 3"),
                         {"e_min": 1, "e_max": 3, "delta_e": 1})
        self.assertEqual(pes_julia.legacy_energy_grid("1, 2\n3, 4"), {})

    def test_bootstrap_batch_requires_a_positive_integer(self):
        for batch in (None, 0, -2, 1.5, True):
            with self.subTest(batch=batch), self.assertRaisesRegex(ValueError, "Windows per batch"):
                pes_julia.analysis_options("shots", windows=[(1, 3)], window_batch=batch)

    def test_fitted_fwhm_windows_drive_both_error_estimators(self):
        spectrum = self.root / "native.csv"
        fit = self.root / "peak-fit.json"
        energy = np.linspace(0, 40, 161)
        intensity = 3 + 10 * np.exp(-((energy - 10) / 2)**2) + 7 * np.exp(-((energy - 26) / 3)**2)
        spectrum.write_text("kind,quantity,coordinate,order,value\n" + "".join(
            f"native,spectrum,{x},0,{y}\n" for x, y in zip(energy, intensity)), encoding="utf-8")
        pes_julia_fit.run(spectrum, fit, region=(4, 34), peaks=[], baseline="Linear")
        record = pes_julia_fit.load_fit(fit)
        self.assertEqual(record["guesses"], [])
        self.assertEqual(record["auto_profile"], "Gaussian")
        np.testing.assert_allclose([p["center"] for p in record["peaks"]], [10, 26], atol=1e-6)
        for peak in record["peaks"]:
            self.assertEqual(peak["window"], [peak["center"] - peak["fwhm"] / 2,
                                               peak["center"] + peak["fwhm"] / 2])
        counts, shots = self.root / "counts.npy", self.root / "shots.h5"
        np.save(counts, np.ones((2, 3), dtype=int))
        shots.touch()

        def julia(command, *, check, env):
            window_file, kind = command[17:19]
            self.assertEqual(kind, "peaks")
            self.assertEqual([[float(bound) for bound in line.split()] for line in
                              Path(window_file).read_text().splitlines()],
                             [p["window"] for p in record["peaks"]])
            Path(command[7]).write_text("complete")

        with patch.object(pes_julia.subprocess, "run", side_effect=julia):
            for mode, source in (("counts", counts), ("shots", shots)):
                pes_julia.run(mode, source, self.basis, self.output, fit_record=fit)

    def test_fit_archive_appends_and_runs_uncertainties_after_restart(self):
        root = self.root.resolve()
        counts = root / "counts.npy"
        np.save(counts, np.ones((2, 3), dtype=np.uint32))
        repo = root / "PBASEX-Julia"
        archive = root / "saved-fits.json"
        spectrum = root / "native.csv"
        energy = np.linspace(0, 40, 161)
        intensity = 3 + 10 * np.exp(-((energy - 10) / 2)**2) + 7 * np.exp(-((energy - 26) / 3)**2)
        spectrum.write_text("kind,order,coordinate,value\n" + "".join(
            f"native,0,{x},{y}\n" for x, y in zip(energy, intensity)), encoding="utf-8")
        form = dict(counts=str(counts), basis=str(self.basis.resolve()), pbasex_repo=str(repo),
                    alpha=.25, resolution=2, rotation=90, regularization=.5, center_x=2, center_y=2,
                    quadrants="ll, ul")
        context = dict(inversion=form, image_shape=[2, 3])
        parent = Job(panel.JOB_NAME)
        parent.extra.update({panel.SPECTRUM: str(spectrum)}, panel_form=form, image_shape=[2, 3])
        with patch.object(shared, "generated_dir", return_value=root):
            first = panel.peak_fit_job(parent, [4, 17])
            second = panel.peak_fit_job(parent, [18, 34])
            self.assertNotIn(str(archive), first.writes)
            for fit in (first, second):
                pes_julia_fit.run(spectrum, fit.extra[panel.FIT], region=fit.extra["panel_form"]["region"])
            self.assertFalse(archive.exists())
            first_record, second_record = [pes_julia_fit.load_fit(fit.extra[panel.FIT]) for fit in (first, second)]
            self.assertEqual(pes_julia_fit.append_fit_archive(
                archive, first_record, context, fit_output=first.extra[panel.FIT]), (1, 0))
            first_save = archive.read_bytes()
            self.assertEqual(pes_julia_fit.append_fit_archive(
                archive, first_record, context, fit_output=first.extra[panel.FIT]), (0, 0))
            self.assertEqual(archive.read_bytes(), first_save)
            # A fit with both an already-saved peak and a new one adds only the new window.
            combined = dict(second_record, peaks=[dict(first_record["peaks"][0], name="First line"),
                                                  *second_record["peaks"]])
            self.assertEqual(pes_julia_fit.append_fit_archive(
                archive, combined, context, fit_output=second.extra[panel.FIT]), (1, 1))
        before = archive.read_bytes()
        stored, digest = pes_julia_fit.load_fit_archive(archive)
        self.assertEqual(len(stored["fits"]), 2)
        self.assertEqual(stored["context"]["inversion"]["quadrants"], "ul,ll")
        legacy_path = root / "legacy-fits.json"
        legacy = json.loads(before)
        del legacy["context"]["inversion"]["quadrants"]
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        _, legacy_form = pes_julia_fit.load_uncertainty_fit(legacy_path)
        self.assertEqual(legacy_form["quadrants"], pes_julia.ALL_QUADRANTS)
        self.assertEqual(pes_julia_fit.append_fit_archive(
            legacy_path, first_record, legacy["context"], fit_output=first.extra[panel.FIT]), (0, 0))
        with self.assertRaisesRegex(ValueError, "different fit results file"):
            pes_julia_fit.run(spectrum, root / "rejected.json", region=[4, 17], fit_archive=archive,
                              archive_context=dict(context, inversion=dict(form, rotation=180)))
        with self.assertRaisesRegex(ValueError, "different fit results file"):
            pes_julia_fit.append_fit_archive(archive, first_record, dict(context, inversion=dict(form, quadrants="ur")),
                                             fit_output=first.extra[panel.FIT])
        with self.assertRaises(ValueError):
            pes_julia_fit.run(spectrum, root / "rejected.json", region=[4, 4],
                              fit_archive=archive, archive_context=context)
        self.assertEqual(archive.read_bytes(), before)
        spectrum.unlink()
        fits = pes_julia_fit.archive_peaks(stored)
        self.assertEqual([peak.get("name") for peak in fits], ["First line", None])
        legacy_archive = dict(stored, fits=[*stored["fits"], first_record])
        self.assertEqual(pes_julia_fit.archive_peaks(legacy_archive), fits)
        self.assertEqual([p["peak"] for p in fits], [1, 2])
        np.testing.assert_allclose([p["center"] for p in fits], [10, 26], atol=.01)
        shots = root / "shots.h5"
        with h5py.File(shots, "w") as checkpoint:
            geometry = checkpoint.create_group("geometry")
            geometry["x_edges"] = np.arange(4)
            geometry["y_edges"] = np.arange(3)
            geometry.attrs["resolution_factor"] = 2
        jobs = JobManager()
        registry = build_registry()
        alternate_basis = root / "alternate-basis.h5"
        alternate_basis.touch()
        with (patch.object(panel, "julia_executable", return_value="julia"),
              patch.object(h5py, "File", side_effect=AssertionError("Checkpoint opened during job preparation")),
              patch.object(shared, "generated_dir", return_value=root)):
            job, review = registry.prepare(jobs, panel.ERROR_OPERATION, {"fit_archive": str(archive)})
            shot_job, _ = registry.prepare(jobs, panel.ERROR_OPERATION, {
                "fit_archive": str(archive), "mode": "shots", "shots": str(shots), "basis": str(alternate_basis)})
        self.assertEqual(job.extra["peak_windows"], fits)
        self.assertEqual(review["FWHM windows"], [p["window"] for p in fits])
        self.assertEqual(review["Detector quadrants after rotation"], "Q1 upper left, Q2 lower left")
        self.assertIn(str(archive), job.reads)
        self.assertIn(digest, job.cmd)
        self.assertEqual(shot_job.extra["peak_windows"], fits)
        self.assertEqual(shot_job.reads[0], str(shots))
        self.assertEqual(shot_job.cmd[5], str(alternate_basis))
        self.assertEqual(shot_job.reads[1], str(alternate_basis))
        self.assertEqual(shot_job.extra["quadrants"], "ul,ll")
        shape_flag = shot_job.cmd.index("--expected-image-shape")
        self.assertEqual(shot_job.cmd[shape_flag + 1:shape_flag + 5], ["2", "3", "--resolution", "2"])
        self.assertEqual(jobs.jobs(), [])

        client = Client(ui.page("/_test_pbasex_fit_quadrants"))
        self.addCleanup(client.delete)
        store = {f"{panel.OPERATION}.{panel.ARCHIVE}": str(archive)}
        with client, patch.object(shared, "settings_store", return_value=store):
            panel.build(jobs, status_slot=ui.column())
            fields = [field for field in client.elements.values() if isinstance(field, ui.checkbox)
                      and " (Q" in field.text]
            self.assertEqual([field.value for field in fields], [True] * 4)
            captions = [label for label in client.elements.values() if isinstance(label, ui.label)]
            self.assertTrue(any(label.visible and label.text == "Fit quadrants after rotation · Q1 upper left, Q2 lower left"
                                for label in captions))

        def julia(command, *, check, env):
            self.assertEqual(command[8:13], ["0.25", "0.5", "90", "2", "2"])
            if command[4] == "counts":
                self.assertEqual(command[13], "2.0")
            self.assertEqual(Path(command[17]).read_text().splitlines(),
                             [f"{low!r}\t{high!r}" for low, high in review["FWHM windows"]])
            self.assertEqual(command[18], "peaks")
            self.assertEqual(command[19:] if command[4] == "counts" else command[20:], ["0,1,1,0"])
            Path(command[7]).write_text("success")

        with patch.object(pes_julia.subprocess, "run", side_effect=julia):
            argv = ["pes_julia", "counts", str(counts), str(self.basis), "--output", str(self.output),
                    "--fit-record", str(archive)]
            with patch("sys.argv", argv):
                pes_julia.main()
            pes_julia.run("counts", counts, self.basis, self.output, fit_record=archive, alpha=.25)
            pes_julia.run("shots", shots, self.basis, self.output, fit_record=archive, fit_record_digest=digest,
                          expected_image_shape=(2, 3))
            with self.assertRaisesRegex(ValueError, "checkpoint must match.*histogram shape"):
                pes_julia.run("shots", shots, self.basis, self.output, fit_record=archive, expected_image_shape=(3, 2))
            with self.assertRaisesRegex(ValueError, "--quadrants conflicts"):
                pes_julia.run("counts", counts, self.basis, self.output, fit_record=archive, quadrants="ur")
            with self.assertRaisesRegex(ValueError, "--alpha conflicts"):
                pes_julia.run("counts", counts, self.basis, self.output, fit_record=archive, alpha=1)
            with self.assertRaisesRegex(ValueError, "--resolution conflicts"):
                pes_julia.run("counts", counts, self.basis, self.output, fit_record=archive, resolution=1)
            with h5py.File(shots, "r+") as checkpoint:
                checkpoint["geometry"].attrs["resolution_factor"] = 1
            with self.assertRaisesRegex(ValueError, "checkpoint resolution"):
                pes_julia.run("shots", shots, self.basis, self.output, fit_record=archive)
            archive.write_bytes(before + b"\n")
            with self.assertRaisesRegex(ValueError, "changed after preparation"):
                pes_julia.run("counts", counts, self.basis, self.output, fit_record=archive, fit_record_digest=digest)


class JuliaCheckoutTests(unittest.TestCase):
    def test_cached_environments_follow_the_selected_checkout_and_its_dependencies(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            legacy_repo, selected = root / "old", root / "selected"
            checkout_project = f'name = "PBASEX"\nuuid = "{pes_julia.PBASEX_UUID}"\n'
            for repo in (legacy_repo, selected):
                (repo / "src").mkdir(parents=True)
                (repo / "src" / "PBASEX.jl").touch()
                (repo / "Project.toml").write_text(checkout_project, encoding="utf-8")
            cache = root / "cache"
            legacy = cache / "pbasex-julia"
            legacy.mkdir(parents=True)

            def link(environment, directory):
                (environment / "Project.toml").write_text(
                    f'[deps]\nPBASEX = "{pes_julia.PBASEX_UUID}"\n', encoding="utf-8")
                (environment / "Manifest.toml").write_text(
                    f'[[deps.PBASEX]]\nuuid = "{pes_julia.PBASEX_UUID}"\npath = "{directory.as_posix()}"\n',
                    encoding="utf-8")

            link(legacy, legacy_repo)

            def setup(command, *, check, env):
                self.assertTrue(check)
                staged = Path(command[2].removeprefix("--project="))
                self.assertTrue(staged.is_relative_to(cache))
                link(staged, Path(command[-1]))

            with (patch.object(pes_julia, "GENERATED_DIR", cache),
                  patch.object(pes_julia, "julia_executable", return_value="julia"),
                  patch.object(pes_julia.subprocess, "run", side_effect=setup) as launch):
                _, migrated = pes_julia.julia_runtime()
                self.assertNotEqual(migrated, legacy)
                self.assertEqual(pes_julia.julia_runtime(legacy_repo), ("julia", migrated))
                binary, environment = pes_julia.julia_runtime(selected)
                self.assertEqual(pes_julia.julia_runtime(selected), (binary, environment))
                self.assertEqual(launch.call_count, 2)
                (selected / "Project.toml").write_text(
                    checkout_project + '\n[deps]\nSparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"\n',
                    encoding="utf-8")
                _, refreshed = pes_julia.julia_runtime(selected)
                self.assertNotEqual(refreshed, environment)
                self.assertEqual(pes_julia.julia_runtime(selected), (binary, refreshed))
                self.assertEqual(launch.call_count, 3)
            self.assertEqual(pes_julia._linked_repo(legacy), legacy_repo)
            self.assertEqual(pes_julia._linked_repo(migrated), legacy_repo)
            self.assertEqual(pes_julia._linked_repo(environment), selected)
            self.assertEqual(pes_julia._linked_repo(refreshed), selected)
            self.assertFalse((selected / "Manifest.toml").exists())


class JuliaBlockLengthTests(unittest.TestCase):
    def test_section_411_working_length_and_sensitivity_range(self):
        errors = dict(zip((1, 24, 32, 48, 64, 96, 128), (2178, 4596, 4955, 5516, 5759, 5908, 5660)))
        self.assertEqual(recommend(2763, {1: {1: .183}}, {(1, 0): errors}), (64, 48, 128))

    def test_flat_unstable_and_short_sweeps(self):
        flat = {1: 9.9, 2: 10.1, 4: 10.2, 8: 9.8}
        rising = {1: 1, 2: 2, 4: 3, 8: 4}
        self.assertEqual(recommend(100, {1: {1: .01}}, {(1, 0): flat, (1, 2): rising}), (1, 1, 8))
        self.assertIsNone(recommend(100, {}, {(1, 0): flat, (2, 0): rising}))
        self.assertIsNone(recommend(20, {}, {(1, 0): flat}))
        self.assertIsNone(recommend(100, {}, {(1, 0): {1: 0, 2: None, 4: 0}}))

    def test_early_plateau_is_rejected_when_longer_blocks_raise_the_error(self):
        lengths = (1, 24, 32, 48, 64, 96, 128)
        acf = {1: {1: .005, 48: .28}}
        rising = dict(zip(lengths, (1.0, 1.01, 1.02, 1.03, 1.21, 1.45, 1.65)))
        self.assertIsNone(recommend(2763, acf, {(1, 0): rising}))
        stabilized = dict(rising)
        stabilized.update({64: 1.60, 96: 1.62, 128: 1.65})
        self.assertEqual(recommend(2763, acf, {(1, 0): stabilized}), (96, 64, 128))

    def test_later_lag_can_rule_out_independent_shots_on_a_flat_sweep(self):
        flat = {1: 1.0, 24: 1.01, 32: 1.02, 48: 1.03}
        self.assertEqual(recommend(2763, {1: {1: .005, 24: .01}}, {(1, 0): flat}), (1, 1, 48))
        self.assertEqual(recommend(2763, {1: {1: .005, 24: .28}}, {(1, 0): flat}), (24, 1, 48))


class JuliaAgentOperationsTests(unittest.TestCase):
    def test_uncertainty_plot_orders_peaks_by_center_and_table_shows_names(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "uncertainties.csv"
            output.write_text(
                "kind,quantity,lower,upper,x,order,value,se,ci_lower,ci_upper,valid_replicates\n"
                "window,yield,39,41,40,0,300,3,,,\n"
                "window,beta,39,41,40,2,0.4,0.04,,,\n"
                "window,yield,9,11,10,0,200,2,,,\n"
                "window,beta,9,11,10,2,0.1,0.01,,,\n",
                encoding="utf-8",
            )
            job = Job(panel.ERROR_JOB_NAME, status="done", extra={
                panel.RESULT: str(output), "panel_form": {"mode": "counts"}, "alpha": None,
                "peak_windows": [{"peak": 1, "name": "Outer", "center": 40},
                                 {"peak": 2, "name": "Inner", "center": 10}],
            })
            client = Client(ui.page("/_test_pbasex_uncertainty_display"))
            self.addCleanup(client.delete)
            chart = Mock()
            with client, patch.object(panel, "_chart", return_value=chart):
                panel._show_uncertainties(JobManager(), job)
            beta = chart.update_figure.call_args.args[0]["data"]
            self.assertEqual([trace["name"] for trace in beta], ["Inner", "Outer"])
            self.assertEqual([trace["y"][0] for trace in beta], [.1, .4])
            self.assertEqual([trace["error_y"]["array"][0] for trace in beta], [.01, .04])
            self.assertNotIn(False, [trace["error_y"].get("symmetric") for trace in beta])
            self.assertFalse(any(isinstance(element, ui.select) for element in client.elements.values()))
            table = next(element for element in client.elements.values() if isinstance(element, ui.table))
            self.assertEqual([(row["peak"], row["peak_name"]) for row in table.rows],
                             [(1, "Outer"), (1, "Outer"), (2, "Inner"), (2, "Inner")])

    def test_saved_shots_intervals_default_and_shared_standard_error_selector(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "uncertainties.csv"
            output.write_text(
                "kind,quantity,lower,upper,coordinate,order,value,se,ci_lower,ci_upper,valid_replicates,bin_width_deg\n"
                "window,yield,9,11,10,0,20,2,19,25,100\n"
                "window,beta,9,11,10,2,0.8,0.1,0.2,0.4,100\n"
                "window,beta,9,11,10,4,0.1,0.02,,0.4,100\n"
                "angular,dN_dOmega,9,11,0,,3,0.5,1,2,\n"
                "angular,dN_dOmega,9,11,90,,1,0.3,0.8,1.5,\n"
                "angular,dN_dOmega,9,11,180,,2,0.2,1.6,2.4,\n"
                "direct,dN_dOmega,9,11,5,,4,0.5,2,6,,10\n"
                "direct,dN_dOmega,9,11,175,,3,0.3,1,5,,10\n",
                encoding="utf-8",
            )
            job = Job(panel.ERROR_JOB_NAME, status="done", extra={
                panel.RESULT: str(output), "panel_form": {"mode": "shots", "confidence": .925}, "alpha": None,
                "peak_windows": [{"peak": 1, "name": "Xe", "center": 10}],
            })
            client = Client(ui.page("/_test_pbasex_percentile_display"))
            self.addCleanup(client.delete)
            yield_chart, beta_chart, polar_chart = Mock(), Mock(), Mock()
            with client, patch.object(panel, "_chart", side_effect=[yield_chart, beta_chart, polar_chart]):
                panel._show_uncertainties(JobManager(), job)
                angular = polar_chart.update_figure.call_args.args[0]["data"]
                curve = next(trace for trace in angular if "hovertemplate" in trace)
                self.assertEqual(list(curve["r"]), [3, 1, 2, 1, 3])
                self.assertEqual(list(curve["theta"]), [0, 90, 180, 270, 360])
                bars = next(trace for trace in angular if None in trace["r"])
                self.assertEqual(list(bars["r"][:2]), [1, 2])
                self.assertEqual(list(angular[-1]["theta"]), [5, 175, 185, 355])
                self.assertEqual(list(angular[-2]["r"][:2]), [2, 6])
                selector = next(element for element in client.elements.values() if isinstance(element, ui.select))
                self.assertEqual(selector.value, "percentile")
                self.assertIn("92.5% bootstrap percentile interval", selector.options.values())
                for chart, values, bounds in ((yield_chart, [20], (19, 25)), (beta_chart, [.8, .1], (.2, .4))):
                    marker, interval = chart.update_figure.call_args.args[0]["data"]
                    self.assertEqual(list(marker["y"]), values)
                    self.assertNotIn("error_y", marker)
                    self.assertIn("92.5% bootstrap percentile interval", marker["hovertemplate"])
                    self.assertEqual(marker["customdata"][0][1], f"{bounds[0]} to {bounds[1]}")
                    self.assertEqual(len(interval["x"]), 1)
                    self.assertAlmostEqual(interval["y"][0] - interval["error_y"]["arrayminus"][0], bounds[0])
                    self.assertAlmostEqual(interval["y"][0] + interval["error_y"]["array"][0], bounds[1])
                    self.assertEqual(interval["offsetgroup"], marker["offsetgroup"])
                self.assertEqual(marker["customdata"][1][1], "unavailable")
                selector.value = "se"
                angular = polar_chart.update_figure.call_args.args[0]["data"]
                bars = next(trace for trace in angular if None in trace["r"])
                self.assertEqual(list(bars["r"][:2]), [2.5, 3.5])
                self.assertEqual(list(angular[-2]["r"][:2]), [3.5, 4.5])
                for chart, values, errors in ((yield_chart, [20], [2]), (beta_chart, [.8, .1], [.1, .02])):
                    marker, = chart.update_figure.call_args.args[0]["data"]
                    self.assertEqual(list(marker["y"]), values)
                    self.assertEqual(list(marker["error_y"]["array"]), errors)

    def test_missing_nonfinite_reversed_and_malformed_interval_endpoints(self):
        for row in ({}, {"ci_lower": "nan", "ci_upper": "1"}, {"ci_lower": "0", "ci_upper": "inf"},
                    {"ci_lower": "2", "ci_upper": "1"}, {"ci_lower": "unknown", "ci_upper": "1"}):
            with self.subTest(row=row):
                self.assertIsNone(panel._percentile_interval(row))

    def test_reattaching_agent_fit_preserves_saved_form_edits(self):
        job = Job(panel.FIT_JOB_NAME)
        job.extra.update(agent_panel=True, panel_form=dict(
            region=[4, 16], peaks=[], baseline="Linear", auto_profile="Voigt"))
        store = {}
        with patch.object(shared, "settings_store", return_value=store):
            initial = panel._fit_panel_settings(job)
            self.assertEqual(json.loads(initial["peak_guesses"]), [{"profile": "Voigt"}])
            edits = dict(fit_xmin=None, fit_xmax=15, baseline="Constant",
                         peak_guesses=json.dumps([{"profile": "Gaussian", "center": 10, "gaussian_fwhm": 2}]))
            store.update({f"{panel.FIT_OPERATION}.{key}": value for key, value in edits.items()})
            self.assertEqual(panel._fit_panel_settings(job), edits)

    def test_agent_prepares_and_links_pbasex_operations(self):
        temporary = self.enterContext(TemporaryDirectory())
        root = Path(temporary).resolve()
        self.enterContext(patch.object(shared, "SERVER", None))
        self.enterContext(patch.object(shared, "workspace_root", return_value=root))
        self.enterContext(patch.object(shared, "generated_dir", return_value=root))
        self.enterContext(patch.object(panel, "julia_executable", return_value="julia"))
        repo = root / "PBASEX-Julia"
        (repo / "src").mkdir(parents=True)
        (repo / "src" / "PBASEX.jl").touch()
        (repo / "Project.toml").write_text(f'name = "PBASEX"\nuuid = "{pes_julia.PBASEX_UUID}"\n', encoding="utf-8")
        basis, counts, shots = root / "basis.h5", root / "counts.npy", root / "shots.h5"
        basis.touch()
        np.save(counts, np.zeros((2, 3), dtype=np.uint32))
        with h5py.File(shots, "w") as checkpoint:
            geometry = checkpoint.create_group("geometry")
            geometry["x_edges"] = np.arange(4)
            geometry["y_edges"] = np.arange(3)
            geometry.attrs["resolution_factor"] = 1
        jobs = JobManager()
        registry = build_registry()
        for operation in (panel.OPERATION, panel.FIT_OPERATION, panel.ERROR_OPERATION, panel.BLOCK_OPERATION):
            self.assertEqual(registry.describe(operation)["panel"], "PES (PBASEX)")

        source = Job("Circularize")
        source.status = "done"
        source.extra["counts_output"] = str(counts)
        jobs._jobs[source.id] = source
        spectrum, _ = registry.prepare(jobs, panel.OPERATION, dict(
            source_job_id=source.id, basis=str(basis), pbasex_repo=str(repo), quadrants="lr,ur"))
        self.assertIsNone(jobs.get(spectrum.id))
        self.assertTrue(spectrum.extra["agent_panel"])
        self.assertEqual(spectrum.extra["panel_form"]["quadrants"], "ur,lr")
        request = dict(spectrum_job_id=spectrum.id, region=[4, 16])
        with self.assertRaisesRegex(ValueError, "supported job ID"):
            registry.prepare(jobs, panel.FIT_OPERATION, request)
        energy = np.linspace(0, 20, 81)
        intensity = 3 + 10 * np.exp(-((energy - 10) / 2)**2)
        Path(spectrum.extra[panel.SPECTRUM]).write_text("kind,order,coordinate,value\n" + "".join(
            f"native,0,{x},{y}\n" for x, y in zip(energy, intensity)), encoding="utf-8")
        spectrum.status = "done"
        jobs._jobs[spectrum.id] = spectrum
        fit, review = registry.prepare(jobs, panel.FIT_OPERATION, request)
        self.assertEqual(review["baseline"], "Linear")
        self.assertEqual(review["peaks"], [])
        self.assertIn("--auto-profile", fit.cmd)
        pes_julia_fit.run(spectrum.extra[panel.SPECTRUM], fit.extra[panel.FIT],
                          region=request["region"], baseline=review["baseline"])
        fit.status = "done"
        jobs._jobs[fit.id] = fit
        alternate_basis = root / "alternate-basis.h5"
        alternate_basis.touch()
        for mode, source_path in (("counts", counts), ("shots", shots)):
            params = {"fit_job_id": fit.id, "mode": mode, "basis": str(alternate_basis)}
            if mode == "shots":
                params["shots"] = str(shots)
            errors, review = registry.prepare(jobs, panel.ERROR_OPERATION, params)
            self.assertIsNone(jobs.get(errors.id))
            self.assertTrue(errors.extra["agent_panel"])
            self.assertEqual(errors.extra["spectrum_job_id"], spectrum.id)
            self.assertEqual(errors.reads[0], str(source_path))
            self.assertEqual(errors.reads[1], str(alternate_basis))
            self.assertEqual(errors.cmd[5], str(alternate_basis))
            self.assertEqual(review["Basis"], str(alternate_basis))
            self.assertEqual(review["FWHM windows"], [peak["window"] for peak in pes_julia_fit.load_fit(fit.extra[panel.FIT])["peaks"]])
            self.assertIn("--fit-record", errors.cmd)
            self.assertEqual(errors.cmd[errors.cmd.index("--quadrants") + 1], "ur,lr")
        joint, review = registry.prepare(jobs, panel.ERROR_OPERATION,
                                         dict(params, method="joint", order_limits="4", nonnegative=True))
        self.assertIn(panel.JOINT_RESULT, joint.extra)
        self.assertEqual(review["method"], "joint")
        self.assertTrue(review["nonnegative"])
        self.assertTrue(joint.extra["panel_form"]["nonnegative"])
        self.assertTrue(json.loads(joint.cmd[joint.cmd.index("--joint") + 1])["nonnegative"])
        self.assertEqual(json.loads(joint.cmd[joint.cmd.index("--joint") + 1])["region"], [4, 16])
        self.assertEqual(joint.extra["panel_form"]["order_limits"], "4")
        diagnostic, summary = registry.prepare(jobs, panel.BLOCK_OPERATION,
                                               {"fit_job_id": fit.id, "shots": str(shots), "confidence": .99,
                                                "basis": str(alternate_basis)})
        self.assertEqual(summary["Replicates per block length"], 5000)
        self.assertEqual(summary["Confidence level"], .99)
        self.assertEqual(diagnostic.extra["panel_form"]["confidence"], .99)
        self.assertEqual(diagnostic.cmd[diagnostic.cmd.index("--confidence") + 1], "0.99")
        self.assertEqual(diagnostic.reads, errors.reads)
        self.assertIn("--block-diagnostics", diagnostic.cmd)
        self.assertEqual(diagnostic.cmd[diagnostic.cmd.index("--quadrants") + 1], "ur,lr")
        self.assertIsNone(jobs.get(diagnostic.id))
        Path(diagnostic.extra[panel.BLOCK_RESULT]).write_text(
            "kind,peak,order,step,value,shots\nacf,1,0,1,0.01,100\n"
            "se,1,0,1,1.0,100\nse,1,0,2,0.99,100\nse,1,0,4,1.01,100\n", encoding="utf-8")
        diagnostic.status = "done"
        jobs._jobs[diagnostic.id] = diagnostic
        result = registry.measure(jobs, diagnostic.id, {})
        self.assertEqual(result["suggested_block_length"], 1)
        self.assertEqual(result["sensitivity_range"], (1, 4))
