"""Protect the HGCM job, binary spot records and shared checkpoint contract."""

from io import BytesIO
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from vmi_analysis.centroiding.frame_roster import PROCESSED, write_frame_roster
from vmi_analysis.centroiding.hgcm_backend import HGCMWorker, checkpoint_digests, detect_file
from vmi_analysis.centroiding.options import centroid_cli_args, configured_output, load_settings, parse_centroid_args
from vmi_analysis.circularization.checkpoint import correct_checkpoint
from vmi_analysis.gmd2_shot_counts import _electron_frames
from vmi_analysis.gui.panels import electron_delay_scan, shot_covariance, tof_energy_covariance
from vmi_analysis.gui.panels.centroid import _prepare_agent, agent_operations, centroid_job, centroid_result_label
from vmi_analysis.gui.resources import command_access, job_access
from vmi_analysis.gui.settings import centroid_settings, storage_key


class HGCMCentroidingTests(unittest.TestCase):
    def test_saved_gui_settings_ignore_retired_hgcm_recovery(self):
        with TemporaryDirectory() as directory:
            legacy = Path(directory) / "config.toml"
            legacy.write_text("[vmi_picasso.hgcm]\nhgcm_central_recovery = true\n"
                              "hgcm_recovery_radius = 18.0\nhgcm_threshold = 33.0\n", encoding="utf-8")
            saved = {storage_key("hgcm", "hgcm_central_recovery"): True,
                     storage_key("hgcm", "hgcm_recovery_center_x"): 60.0,
                     storage_key("hgcm", "hgcm_recovery_center_y"): 59.0,
                     storage_key("hgcm", "hgcm_recovery_radius"): 24.0}
            for store, radius in (({}, 18.0), (dict(saved), 24.0)):
                hgcm = centroid_settings(store, legacy)["vmi_picasso"]["hgcm"]
                self.assertFalse(hgcm["hgcm_central_recovery"])
                self.assertEqual(hgcm["hgcm_threshold"], 33.0)
                self.assertEqual(hgcm["hgcm_recovery_radius"], radius)

    def test_scan_backend_is_explicit_and_hgcm_reuses_centroid_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            repo = root / "HGCM"
            (repo / "src").mkdir(parents=True)
            (repo / "Project.toml").write_text('uuid = "7c8bf0e2-20ea-42a6-ba16-beaf77af1399"\n', encoding="utf-8")
            (repo / "src" / "HGCM.jl").touch()
            profile = root / "flash.h5"
            profile.touch()
            ion, camera = root / "ion" / "185_ion", root / "camera" / "185_ele"
            ion.mkdir(parents=True)
            camera.mkdir(parents=True)
            (camera / "RAW-fixture.h5").touch()

            def saved_settings():
                settings = load_settings()
                vmi = settings["vmi_picasso"]
                vmi["backend"] = "hgcm"
                vmi["hgcm"].update(hgcm_repo=str(repo), hgcm_output_dir=str(root / "standalone"),
                                   hgcm_profile=str(profile), hgcm_threshold=36., hgcm_central_recovery=True,
                                   hgcm_recovery_center_x=75., hgcm_recovery_center_y=74., hgcm_recovery_radius=20.)
                return settings

            values = {key: default for key, (_, default) in
                      (shot_covariance.NUMBERS | shot_covariance.TOF_NUMBERS).items()}
            values.update(ion=str(ion.parent), electron=str(camera.parent), output=str(root / "runs"),
                          electron_backend="pyabel", pattern="*.h5", dataset="raw/data", rotation=90,
                          subtract_background=False)
            with (patch.object(electron_delay_scan, "centroid_settings", side_effect=saved_settings),
                  patch.object(shot_covariance, "centroid_settings", side_effect=saved_settings)):
                default = electron_delay_scan.electron_scan_job(camera.parent, root / "runs", 5, 300, .001)
                self.assertEqual(default.extra["centroid_backend"], "picasso")
                for tof_map in (False, True):
                    self.assertEqual(shot_covariance.scan_job(values, tof_map=tof_map)
                                     .extra["settings"]["centroid_backend"], "picasso")
                scan = electron_delay_scan.electron_scan_job(camera.parent, root / "runs", None, None, .001,
                                                            centroid_backend="hgcm")
                values["centroid_backend"] = "hgcm"
                covariance = shot_covariance.scan_job({**values, "box": None, "gradient": None})
                tof, review = tof_energy_covariance._prepare_agent(None, values)

            self.assertEqual(review["Electron centroiding"], "HGCM (Julia)")
            self.assertEqual(tof.extra["panel_form"]["centroid_backend"], "hgcm")
            for job in (scan, covariance, tof):
                args = parse_centroid_args(job.stages[0].cmd[3:])
                vmi = args.settings["vmi_picasso"]
                self.assertEqual(vmi["backend"], "hgcm")
                self.assertEqual(vmi["hgcm"]["hgcm_threshold"], 36.)
                self.assertFalse(vmi["hgcm"]["hgcm_central_recovery"])
                self.assertEqual(vmi["hgcm"]["hgcm_recovery_center_x"], 75.0)
                self.assertNotIn("--hgcm-central-recovery", job.stages[0].cmd)
                self.assertNotIn("hgcm_central_recovery", job.extra.get("settings", job.extra))
                destination = Path(job.extra["output"]) / camera.name
                self.assertEqual(Path(configured_output(args.settings)), destination)
                self.assertTrue({repo, profile} <= job_access(job).reads)
                if job is not scan:
                    self.assertTrue(args.checkpoint_only)
                    self.assertEqual(Path(job.stages[1].cmd[5]), destination)
                    self.assertEqual(json.loads(job.stages[1].cmd[-1])["centroid_backend"], "hgcm")

            spectrum = Path(scan.extra["results"][0][2])
            spectrum.parent.mkdir(parents=True)
            spectrum.touch()
            electron_delay_scan.save_scan_settings(scan)
            reopened = electron_delay_scan.read_saved_scan(Path(scan.extra["output"]))
            self.assertEqual(reopened["results"], scan.extra["results"])
            self.assertEqual(centroid_result_label(reopened), review["Electron centroiding"])

    def test_picasso_keeps_its_existing_command_and_hgcm_reserves_its_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "HGCM"
            (repo / "src").mkdir(parents=True)
            (repo / "Project.toml").write_text('uuid = "7c8bf0e2-20ea-42a6-ba16-beaf77af1399"\n', encoding="utf-8")
            (repo / "src" / "HGCM.jl").touch()
            profile = root / "flash.h5"
            profile.touch()
            settings = load_settings()
            vmi = settings["vmi_picasso"]
            (root / "raw").mkdir()
            vmi["h5_dir"] = str(root / "raw")
            vmi["output_dir"] = str(root / "picasso")
            vmi["hgcm"].update(hgcm_repo=str(repo), hgcm_output_dir=str(root / "hgcm-output"),
                               hgcm_profile=str(profile))
            old_args = centroid_cli_args(settings)
            self.assertFalse(any(arg.startswith(("--backend", "--hgcm")) for arg in old_args))
            self.assertEqual(configured_output(parse_centroid_args(old_args).settings), str(root / "picasso"))

            vmi["backend"] = "hgcm"
            self.assertNotIn("--hgcm-split-min-rms-gain", centroid_cli_args(settings))
            for invalid_gain in (0, -1, float("inf")):
                with self.subTest(split_min_rms_gain=invalid_gain):
                    vmi["hgcm"]["hgcm_split_min_rms_gain"] = invalid_gain
                    with self.assertRaisesRegex(ValueError, "RMS gain|hgcm_split_min_rms_gain"):
                        centroid_cli_args(settings)
            vmi["hgcm"]["hgcm_split_min_rms_gain"] = 4.0
            job = centroid_job(settings)
            self.assertEqual(job.extra["panel_form"]["vmi_picasso.backend"], "hgcm")
            parsed = parse_centroid_args(job.cmd[3:]).settings
            self.assertEqual(configured_output(parsed), str(root / "hgcm-output"))
            self.assertEqual(parsed["vmi_picasso"]["hgcm"]["hgcm_split_min_rms_gain"], 4.0)
            access = command_access(job.cmd, job.cwd)
            self.assertIn(repo.resolve(), access.reads)
            self.assertIn(profile.resolve(), access.reads)
            self.assertIn(Path(job.extra["checkpoint"]), access.writes)
            operation, = agent_operations()
            self.assertIn("hgcm", operation.description["parameters"]["backend"]["choices"])
            agent_inputs = {
                "backend": "hgcm", "h5_dir": vmi["h5_dir"], "hgcm_repo": str(repo),
                "hgcm_output_dir": vmi["hgcm"]["hgcm_output_dir"], "hgcm_profile": str(profile),
                "hgcm_split_min_rms_gain": 4.0, "reuse_checkpoint": True,
            }
            approved, summary = _prepare_agent(None, agent_inputs)
            self.assertEqual(approved.cmd, job.cmd)
            self.assertEqual(summary["Centroiding backend"], "HGCM (Julia)")

            hgcm = vmi["hgcm"]
            self.assertNotIn("hgcm_adaptive_profile", operation.description["parameters"])
            recovery = dict(hgcm_central_recovery=True, hgcm_recovery_center_x=80.5,
                            hgcm_recovery_center_y=79, hgcm_recovery_radius=21.5)
            self.assertTrue(recovery.keys().isdisjoint(operation.description["parameters"]))
            hgcm.update(recovery)
            manual = centroid_job(settings)
            standard = parse_centroid_args(manual.cmd[3:]).settings["vmi_picasso"]
            self.assertFalse(standard["hgcm"]["hgcm_central_recovery"])
            self.assertEqual(standard["hgcm"]["hgcm_recovery_radius"], 21.5)
            self.assertTrue(hgcm["hgcm_central_recovery"])
            self.assertFalse(any(f"hgcm.{key}" in manual.extra["panel_form"] for key in recovery))
            with patch("vmi_analysis.gui.panels.centroid.centroid_settings", return_value=settings):
                agent, _ = _prepare_agent(None, {**agent_inputs, **recovery})
            self.assertEqual(agent.cmd, manual.cmd)

            direct = parse_centroid_args(centroid_cli_args(settings)).settings["vmi_picasso"]
            self.assertEqual({key: direct["hgcm"][key] for key in recovery}, recovery)
            preferred, legacy = checkpoint_digests(standard, [], "none", None)
            self.assertEqual(checkpoint_digests(parsed["vmi_picasso"], [], "none", None), (preferred,))
            self.assertNotEqual(legacy, preferred)
            self.assertTrue(set(checkpoint_digests(direct, [], "none", None)).isdisjoint((preferred, legacy)))
            hgcm["hgcm_recovery_center_x"] = None
            with self.assertRaisesRegex(ValueError, "HGCM recovery center"):
                centroid_cli_args(settings)

    def test_hgcm_events_keep_zero_based_coordinates_and_empty_successful_shots(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frame = np.arange(48, dtype=np.uint16).reshape(6, 8)
            raw_file = root / "RAW-test.h5"
            with h5py.File(raw_file, "w") as output:
                output["raw/data"] = [frame, frame]
            reply = pack("<dI5ddI", 100, 1, 4.25, 3.5, 60, 7, 2, 100, 0)
            process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(reply))
            worker = HGCMWorker(process, BytesIO(), frame.shape)
            with h5py.File(raw_file) as source:
                events = detect_file(worker, source, "raw/data", 0, 2)
            np.testing.assert_array_equal(events[["x", "y", "frame"]], [[3.25, 2.5, 0]])
            self.assertEqual(process.stdin.getvalue(), frame.astype("<u2").tobytes() * 2)
            checkpoint = root / "hgcm.h5"
            events.to_hdf(checkpoint, key="localizations", format="table")
            with h5py.File(checkpoint, "r+") as output:
                write_frame_roster(output, [(raw_file, 0), (raw_file, 1)], [PROCESSED, PROCESSED])
            keys = {(raw_file.name, 0), (raw_file.name, 1)}
            self.assertEqual(_electron_frames(checkpoint, keys), {(raw_file.name, 0): 1, (raw_file.name, 1): 0})
            corrected, counts = root / "corrected.h5", root / "counts.npy"
            correct_checkpoint(checkpoint, corrected, counts, shape=frame.shape,
                               center=(4, 3), resolution=1, warp=None, metadata={})
            with h5py.File(corrected) as output:
                np.testing.assert_array_equal(output["shots/id"], [0, 1])
                np.testing.assert_array_equal(output["events/shot_id"], [0])
            self.assertEqual(np.load(counts).sum(), 1)
