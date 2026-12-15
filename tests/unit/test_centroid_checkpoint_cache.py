from os import utime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py

from vmi_analysis.centroiding.checkpoint_cache import cached_checkpoint, camera_input_signature
from vmi_analysis.centroiding.frame_roster import PROCESSED, ROSTER, matches_source_frames, write_frame_roster
from vmi_analysis.centroiding.options import load_settings
from vmi_analysis.gui.resources import command_access


class CentroidCheckpointCacheTests(unittest.TestCase):
    def test_camera_signature_depends_on_file_identity_and_image_dataset(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "RAW-1.h5"
            source.write_bytes(b"first")
            signature = camera_input_signature([source], "raw/data")
            self.assertEqual(camera_input_signature([source], "/raw/data"), signature)
            self.assertNotEqual(camera_input_signature([source], "other/data"), signature)
            source.write_bytes(b"changed camera data")
            self.assertNotEqual(camera_input_signature([source], "raw/data"), signature)

    def test_legacy_camera_check_requires_absolute_ordered_frame_roster(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "RAW-1.h5"
            with h5py.File(source, "w") as camera:
                camera.create_dataset("raw/data", (2, 32, 32), dtype="u2")
                camera.create_dataset("raw/meta", (2, 3), dtype="i8")
            original_mtime = source.stat().st_mtime_ns
            frames = [(source, 0), (source, 1)]
            with h5py.File(root / "checkpoint.h5", "w") as saved:
                self.assertFalse(matches_source_frames(saved, frames, "raw/data"))
                write_frame_roster(saved, frames, [PROCESSED, PROCESSED])
                saved.flush()
                self.assertTrue(matches_source_frames(saved, frames, "raw/data"))
                self.assertFalse(matches_source_frames(saved, frames[::-1], "raw/data"))
                self.assertFalse(matches_source_frames(saved, frames[:1], "raw/data"))
                updated = Path(saved.filename).stat().st_mtime_ns + 1_000_000_000
                utime(source, ns=(updated, updated))
                self.assertFalse(matches_source_frames(saved, frames, "raw/data"))
                saved[f"{ROSTER}/source_file"][:] = [source.name, source.name]
                saved.flush()
                utime(source, ns=(original_mtime, original_mtime))
                self.assertFalse(matches_source_frames(saved, frames, "raw/data"))

    def test_reuse_depends_on_localizations_and_input_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "RAW-1.h5"
            source.write_bytes(b"first")
            options = load_settings()["vmi_picasso"]
            filename = "vmi_results_raw-186p025e.h5"

            def checkpoint():
                return cached_checkpoint(root / "cache", filename, [source], options, background="per-frame median")

            initial = checkpoint()
            self.assertEqual(initial.name, filename)
            options["histogram"].update(abel_rotation_deg=90, resolution_factor=2)
            options["energy_calibration"]["alpha"] = 0.0008
            options["gmd"]["enable_gmd_weighting"] = True
            self.assertEqual(checkpoint(), initial)
            options["min_net_gradient"] += 1
            self.assertNotEqual(checkpoint(), initial)
            options["min_net_gradient"] -= 1
            source.write_bytes(b"changed data")
            self.assertNotEqual(checkpoint(), initial)

    def test_centroid_job_reserves_the_hashed_checkpoint_directory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            access = command_access([
                "python", "-m", "vmi_analysis.centroiding.process_andor_vmi_PICASSO_v5_h5_batch",
                "--h5-dir", "input", "--output-dir", "results",
                "--checkpoint-file", "vmi_results_raw-186p025e.h5", "--checkpoint-cache", "cache",
            ], root)
            self.assertIn(root / "cache", access.writes)
            self.assertIn(root / "input", access.reads)
