from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vmi_analysis.centroiding.checkpoint_cache import cached_checkpoint
from vmi_analysis.centroiding.options import load_settings
from vmi_analysis.gui.resources import command_access


class CentroidCheckpointCacheTests(unittest.TestCase):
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
