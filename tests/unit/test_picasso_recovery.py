from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vmi_analysis.centroiding.checkpoint_cache import cached_checkpoint
from vmi_analysis.centroiding.options import centroid_cli_args, load_settings, parse_centroid_args
from vmi_analysis.centroiding.picasso_recovery import CentralRecovery, DEFAULT_PROFILE, load_profile
from vmi_analysis.gui.resources import command_access
from vmi_analysis.gui.panels import electron_delay_scan, shot_covariance


class PicassoRecoveryTests(unittest.TestCase):
    def test_commands_keep_recovery_settings_and_reserve_the_profile(self):
        with TemporaryDirectory() as directory:
            settings = load_settings()
            vmi = settings["vmi_picasso"]
            vmi.update(h5_dir=directory, picasso_mode="central_recovery")
            with self.assertRaisesRegex(ValueError, "detector center"):
                centroid_cli_args(settings)
            vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=79.5)
            args = centroid_cli_args(settings)
            self.assertEqual(parse_centroid_args(args).settings, settings)
            cmd = ["python", "-m", "vmi_analysis.centroiding.process_andor_vmi_PICASSO_v5_h5_batch", *args]
            self.assertIn(Path(str(DEFAULT_PROFILE)).resolve(), command_access(cmd, directory).reads)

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
            vmi["picasso_recovery"]["recovery_min_amplitude"] += 1
            self.assertNotEqual(checkpoint(), recovery)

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
            values = {key: default for key, (_, default) in
                      (shot_covariance.NUMBERS | shot_covariance.TOF_NUMBERS).items()}
            values.update(ion=str(ion), electron=str(electron), output=str(root / "out"),
                          electron_backend="pyabel", pattern="*.h5", dataset="raw/data", rotation=90,
                          subtract_background=False, abel_method="three_point", symmetry_axis="both",
                          q0=False, q1=True, q2=False, q3=False)
            with patch.object(shot_covariance, "centroid_settings", return_value=settings):
                covariance = [shot_covariance.scan_job(values, tof_map=tof_map) for tof_map in (False, True)]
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
