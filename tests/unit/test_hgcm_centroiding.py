"""Protect the HGCM job, binary spot records and shared checkpoint contract."""

from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
import pandas as pd

from vmi_analysis.centroiding.frame_roster import PROCESSED, write_frame_roster
from vmi_analysis.centroiding.hgcm_backend import HGCMWorker, checkpoint_signature, detect_file
from vmi_analysis.centroiding.options import centroid_cli_args, configured_output, load_settings, parse_centroid_args
from vmi_analysis.circularization.checkpoint import correct_checkpoint
from vmi_analysis.gmd2_shot_counts import _electron_frames
from vmi_analysis.gui.panels.centroid import _prepare_agent, agent_operations, centroid_job
from vmi_analysis.gui.resources import command_access


class HGCMCentroidingTests(unittest.TestCase):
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
            approved, summary = _prepare_agent(None, {
                "backend": "hgcm", "h5_dir": vmi["h5_dir"], "hgcm_repo": str(repo),
                "hgcm_output_dir": vmi["hgcm"]["hgcm_output_dir"], "hgcm_profile": str(profile),
                "hgcm_split_min_rms_gain": 4.0, "reuse_checkpoint": True,
            })
            self.assertEqual(approved.cmd, job.cmd)
            self.assertEqual(summary["Centroiding backend"], "HGCM (Julia)")

            hgcm = vmi["hgcm"]
            self.assertFalse(hgcm["hgcm_central_recovery"])
            self.assertNotIn("hgcm_adaptive_profile", operation.description["parameters"])
            signatures = set()
            for recovery in (False, True):
                with self.subTest(recovery=recovery):
                    new_options = dict(hgcm_central_recovery=recovery, hgcm_recovery_center_x=80.5,
                                       hgcm_recovery_center_y=79, hgcm_recovery_radius=21.5)
                    hgcm.update(new_options)
                    manual = centroid_job(settings)
                    parsed = parse_centroid_args(manual.cmd[3:]).settings["vmi_picasso"]
                    self.assertEqual({key: parsed["hgcm"][key] for key in new_options}, new_options)
                    signatures.add(checkpoint_signature(parsed, [], "none", None))
                    agent, _ = _prepare_agent(None, {
                        "backend": "hgcm", "h5_dir": vmi["h5_dir"], "hgcm_repo": str(repo),
                        "hgcm_output_dir": hgcm["hgcm_output_dir"], "hgcm_profile": str(profile),
                        "hgcm_split_min_rms_gain": 4.0, "reuse_checkpoint": True, **new_options,
                    })
                    self.assertEqual(agent.cmd, manual.cmd)
            self.assertEqual(len(signatures), 2)
            hgcm["hgcm_recovery_center_x"] = None
            with self.assertRaisesRegex(ValueError, "HGCM recovery center"):
                centroid_job(settings)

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
