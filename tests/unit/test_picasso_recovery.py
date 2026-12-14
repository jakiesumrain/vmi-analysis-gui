from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from vmi_analysis.centroiding.checkpoint_cache import cached_checkpoint
from vmi_analysis.centroiding.options import (RECOVERY_OUTPUT_SUBDIR, centroid_cli_args, configured_output,
                                               load_settings, parse_centroid_args)
from vmi_analysis.centroiding.picasso_recovery import CentralRecovery, DEFAULT_PROFILE, load_profile
from vmi_analysis.centroiding.plot_data import RAW_IMAGE
from vmi_analysis.gui.resources import command_access
from vmi_analysis.gui.panels import centroid, electron_delay_scan, shot_covariance


class PicassoRecoveryTests(unittest.TestCase):
    def test_commands_keep_recovery_settings_and_reserve_the_profile(self):
        with TemporaryDirectory() as directory:
            settings = load_settings()
            vmi = settings["vmi_picasso"]
            vmi.update(h5_dir=directory, picasso_mode="central_recovery")
            with self.assertRaisesRegex(ValueError, "detector center"):
                centroid_cli_args(settings)
            profile = Path(directory) / "flash.h5"
            vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=79.5,
                                           recovery_profile=str(profile))
            args = centroid_cli_args(settings)
            self.assertEqual(parse_centroid_args(args).settings, settings)
            cmd = ["python", "-m", "vmi_analysis.centroiding.process_andor_vmi_PICASSO_v5_h5_batch", *args]
            self.assertIn(profile.resolve(), command_access(cmd, directory).reads)

    def test_standard_and_recovery_checkpoints_have_different_identities(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "raw.h5"
            source.touch()
            vmi = load_settings()["vmi_picasso"]

            def checkpoint():
                return cached_checkpoint(directory, "centroids.h5", [source], vmi, background="none")

            standard = checkpoint()
            vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=80)
            self.assertEqual(checkpoint(), standard)
            vmi["picasso_mode"] = "central_recovery"
            recovery = checkpoint()
            self.assertNotEqual(recovery, standard)
            with patch("vmi_analysis.centroiding.picasso_recovery.RECOVERY_VERSION", 999):
                self.assertNotEqual(checkpoint(), recovery)
            vmi["picasso_recovery"]["recovery_min_amplitude"] += 1
            self.assertNotEqual(checkpoint(), recovery)

    def test_recovery_does_not_reserve_the_standard_output_files(self):
        with TemporaryDirectory() as directory:
            settings = load_settings()
            root = Path(directory).resolve()
            output = root / "out"
            vmi = settings["vmi_picasso"]
            vmi.update(h5_dir=str(root), output_dir=str(output))
            standard_job = centroid.centroid_job(settings)
            standard = command_access(standard_job.cmd, standard_job.cwd)
            vmi.update(picasso_mode="central_recovery")
            vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=80)
            recovery_job = centroid.centroid_job(settings)
            recovery = command_access(recovery_job.cmd, recovery_job.cwd)
            self.assertEqual(Path(configured_output(settings)), output / RECOVERY_OUTPUT_SUBDIR)
            self.assertEqual(Path(configured_output(settings, checkpoint_only=True)), output)
            self.assertEqual(Path(recovery_job.extra["output_dir"]), output / RECOVERY_OUTPUT_SUBDIR)
            self.assertIn(output / RAW_IMAGE, standard.writes)
            self.assertIn(output / RECOVERY_OUTPUT_SUBDIR / RAW_IMAGE, recovery.writes)
            self.assertTrue(standard.writes.isdisjoint(recovery.writes))

    def test_recovery_rejects_checkpoint_paths_outside_its_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            settings = load_settings()
            vmi = settings["vmi_picasso"]
            standard = root / "vmi_results_raw.h5"
            vmi.update(h5_dir=str(root), output_dir=str(root), checkpoint_file=str(standard))
            self.assertEqual(Path(centroid.centroid_job(settings).extra["checkpoint"]), standard)

            vmi["picasso_mode"] = "central_recovery"
            vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=80)
            for filename in (str(standard), "../vmi_results_raw.h5", r"..\vmi_results_raw.h5"):
                with self.subTest(filename=filename):
                    vmi["checkpoint_file"] = filename
                    with self.assertRaisesRegex(ValueError, "checkpoint filename inside the output directory"):
                        centroid.centroid_job(settings)
                    errors = io.StringIO()
                    with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_error:
                        parse_centroid_args(["--h5-dir", str(root), "--output-dir", str(root),
                                             "--picasso-mode", "central_recovery", "--recovery-center-x", "80",
                                             "--recovery-center-y", "80", "--checkpoint-file", filename])
                    self.assertEqual(exit_error.exception.code, 2)
                    self.assertIn("checkpoint filename inside the output directory", errors.getvalue())
            self.assertFalse(standard.exists())

    def test_clear_outputs_protects_the_selected_recovery_profile(self):
        with TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            recovery_output = output / RECOVERY_OUTPUT_SUBDIR
            recovery_output.mkdir()
            profile = recovery_output / "measured.h5"
            measured = Path(str(DEFAULT_PROFILE)).read_bytes()
            profile.write_bytes(measured)
            settings = load_settings()
            vmi = settings["vmi_picasso"]
            vmi.update(output_dir=str(output), checkpoint_file=profile.name, picasso_mode="central_recovery")
            vmi["picasso_recovery"].update(recovery_profile=str(profile), recovery_center_x=80, recovery_center_y=80)

            with (patch.object(centroid, "centroid_settings", return_value=settings),
                  patch.object(centroid, "ui") as ui, patch.object(centroid, "delete_outputs") as delete):
                centroid._clear_outputs(None)
                ui.notify.assert_called_once_with(
                    "The checkpoint points to the flash profile. Choose a different output file.", type="warning")
                ui.dialog.assert_not_called()
                delete.assert_not_called()
            self.assertEqual(profile.read_bytes(), measured)

    def test_all_scan_builders_inherit_the_same_mode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ion, electron = root / "ion", root / "electron"
            (ion / "Tr185p5_ion").mkdir(parents=True)
            camera = electron / "185p5_ele"
            camera.mkdir(parents=True)
            (camera / "RAW-fixture.h5").touch()
            settings = load_settings()
            vmi = settings["vmi_picasso"]
            vmi.update(picasso_mode="central_recovery")
            vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=80)
            with patch.object(electron_delay_scan, "centroid_settings", return_value=settings):
                scan = electron_delay_scan.electron_scan_job(electron, root / "out", 5, 300, .001)
            spectrum = Path(scan.extra["results"][0][2])
            self.assertEqual(spectrum.parent.name, RECOVERY_OUTPUT_SUBDIR)
            spectrum.parent.mkdir(parents=True)
            spectrum.touch()
            electron_delay_scan.save_scan_settings(scan)
            saved = electron_delay_scan.read_saved_scan(Path(scan.extra["output"]))
            self.assertEqual(saved["results"], scan.extra["results"])
            values = {key: default for key, (_, default) in
                      (shot_covariance.NUMBERS | shot_covariance.TOF_NUMBERS).items()}
            values.update(ion=str(ion), electron=str(electron), output=str(root / "out"),
                          electron_backend="pyabel", pattern="*.h5", dataset="raw/data", rotation=90,
                          subtract_background=False, abel_method="three_point", symmetry_axis="both",
                          q0=False, q1=True, q2=False, q3=False)
            with patch.object(shot_covariance, "centroid_settings", return_value=settings):
                covariance = [shot_covariance.scan_job(values, tof_map=tof_map) for tof_map in (False, True)]
            for job in covariance:
                args = parse_centroid_args(job.stages[0].cmd[3:])
                self.assertTrue(args.checkpoint_only)
                self.assertEqual(Path(configured_output(args.settings, checkpoint_only=True)),
                                 Path(job.extra["output"]) / camera.name)
            for job in (scan, *covariance):
                options = parse_centroid_args(job.stages[0].cmd[3:]).settings["vmi_picasso"]
                self.assertEqual(options["picasso_mode"], "central_recovery")
                self.assertEqual(options["picasso_recovery"], vmi["picasso_recovery"])

    def test_known_flash_and_blank_frame(self):
        settings = load_settings()["vmi_picasso"]["picasso_recovery"]
        settings.update(recovery_center_x=80, recovery_center_y=80)
        recovery = CentralRecovery(settings, (161, 161))
        camera = {"Baseline": 0, "Gain": 1, "Sensitivity": 1}
        frame = np.full((161, 161), 120.0)
        self.assertIsNone(recovery.detect(frame, 0, camera, .1, 50))
        y, x = 80, 89
        flash = load_profile(settings)
        half_y, half_x = np.array(flash.shape) // 2
        frame[y-half_y:y+half_y+1, x-half_x:x+half_x+1] += 100 * flash
        recovered = recovery.detect(frame, 3, camera, .1, 50)
        self.assertIsNotNone(recovered)
        np.testing.assert_array_equal(recovered["frame"], [3])
        np.testing.assert_allclose(recovered[["x", "y"]], [[x, y]], atol=1.25)
        self.assertTrue(recovered["net_gradient"].isna().all())

        settings.update(recovery_center_x=80.5, recovery_center_y=80.5)
        recovered = CentralRecovery(settings, frame.shape).detect(frame, 4, camera, .1, 50)
        np.testing.assert_allclose(recovered[["x", "y"]], [[x, y]], atol=1.25)

        settings["recovery_center_x"] = 10
        with self.assertRaisesRegex(ValueError, "margin"):
            CentralRecovery(settings, frame.shape)

    def test_boundary_merges_matches_and_retains_unmatched_standard_spots(self):
        settings = load_settings()["vmi_picasso"]["picasso_recovery"]
        settings.update(recovery_center_x=80, recovery_center_y=80)
        recovery = CentralRecovery(settings, (161, 161))
        standard = pd.DataFrame({"x": [106.03, 54.03, 105.5, 110., 98.],
                                 "y": [80., 80., 80.5, 80., 80.],
                                 "id": ["exterior match", "boundary fallback", "boundary match",
                                        "exterior", "interior"]})
        matched = pd.DataFrame({"x": [105.98, 105.45, 98.01], "y": [80., 80.55, 80.],
                                "id": ["exterior duplicate", "recovered boundary", "recovered interior"]})
        result = recovery.merge_frame(standard, matched)
        self.assertEqual(list(result["id"]), ["exterior match", "boundary fallback", "exterior",
                                              "recovered boundary", "recovered interior"])
        np.testing.assert_array_equal(result.loc[result["id"] == "exterior match", ["x", "y"]], [[106.03, 80]])
        fallback = recovery.merge_frame(standard, None)
        self.assertIn("boundary fallback", fallback["id"].values)
        self.assertNotIn("interior", fallback["id"].values)

        rounded = pd.DataFrame({"x": np.array([105.9999999, 110.01], dtype=np.float32),
                                "y": [80., 80.], "id": ["rounded to cutoff", "outside"]})
        external = standard.loc[standard["id"].isin(["exterior match", "exterior"])]
        pd.testing.assert_frame_equal(recovery.merge_frame(external, rounded).reset_index(drop=True),
                                      external.reset_index(drop=True))
        self.assertTrue(recovery.merge_frame(None, rounded).empty)

    def test_large_recovery_region_finds_more_than_120_candidates(self):
        settings = load_settings()["vmi_picasso"]["picasso_recovery"]
        settings.update(recovery_center_x=110, recovery_center_y=110, recovery_radius=85)
        frame = np.full((221, 221), 183.)
        profile = load_profile(settings)
        py, px = np.array(profile.shape)//2
        spots = [(x, y) for y in range(26, 195, 11) for x in range(26, 195, 11)
                 if np.hypot(x-110, y-110) < 81]
        for x, y in spots:
            frame[y-py:y+py+1, x-px:x+px+1] += 170*profile
        recovery = CentralRecovery(settings, frame.shape)
        camera = {"Baseline": 0, "Gain": 1, "Sensitivity": 1}
        result = recovery.detect(np.rint(frame), 0, camera, .1, 50)
        self.assertEqual(len(result), len(spots))
        np.testing.assert_array_less(cdist(spots, result[["x", "y"]]).min(axis=1), 1)
