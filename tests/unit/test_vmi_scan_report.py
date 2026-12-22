"""Synthetic checks of the resources installed into a fresh Agent session."""

from contextlib import chdir
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pptx import Presentation

from vmi_analysis.agent_backend import install_bundled_skills
from vmi_analysis.analysis_worker import run


class VmiScanReportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        install_bundled_skills(self.root)
        self.skill = self.root / "skills" / "vmi-scan-report"
        self.stats = runpy.run_path(str(self.skill / "scripts/statistics_core.py"))

    def test_installed_resources_and_reviewed_assembly(self):
        entry = (self.skill / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("name: vmi-scan-report", entry)
        for topic in ("acquisition", "analysis", "peak-fitting", "controls-and-ati", "presentation"):
            self.assertIn(f"(references/{topic}.md)", entry)
            self.assertTrue((self.skill / "references" / (topic + ".md")).is_file())

        png = BytesIO()
        Image.new("RGB", (240, 100), "navy").save(png, format="PNG")
        bundle = self.root / "figures.zip"
        with ZipFile(bundle, "w") as archive:
            archive.writestr("sample.png", png.getvalue())
        outline = self.root / "outline.json"
        outline.write_text(json.dumps({
            "scan": "Synthetic", "title": "Test", "coverage": "One position", "conditions": "Test only",
            "pages": [
                {"title": "Conditions", "subtitle": "Simulation", "rows": [["Current", "Unknown", "No monitor"]]},
                {"title": "Projection", "subtitle": "Example", "figure": ["plots", "sample.png"],
                 "finding": "Test picture", "detail": "Synthetic"},
            ],
        }), encoding="utf-8")
        source = (self.skill / "scripts/build_report.py").read_bytes()
        (self.root / "script.py").write_bytes(source)
        manifest = self.root / "run.json"
        manifest.write_text(json.dumps({
            "schema": "vmi.analysis-run/v1", "id": self.root.name, "title": "Synthetic report",
            "script_sha256": sha256(source).hexdigest(),
            "inputs": {name: {"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                       for name, path in (("outline", outline), ("plots", bundle))},
        }), encoding="utf-8")
        out = self.root / "outputs"
        out.mkdir()
        with chdir(self.root), patch.object(sys, "argv", []):
            run(manifest)
        deck = Presentation(str(out / "report.pptx"))
        self.assertEqual(len(deck.slides), 3)
        self.assertTrue(any(s.text.startswith("Name") for s in deck.slides[0].shapes))
        audit = json.loads((out / "slide_index.json").read_text(encoding="utf-8"))
        self.assertEqual(audit[2]["sha256"], sha256(png.getvalue()).hexdigest())
        with ZipFile(out / "report.pptx") as archive:
            self.assertIn(png.getvalue(), [archive.read(n) for n in archive.namelist() if n.startswith("ppt/media/")])

    def test_matching_keeps_gaps_restarts_and_invalid_draws(self):
        counts = self.stats["block_counts"](["a"]*3 + ["b"]*4, [2, 3, 6, 0, 1, 2, 3], 2, 50, 19)
        np.testing.assert_equal(counts[0], 1)
        np.testing.assert_equal(counts[:, 0], counts[:, 1])
        np.testing.assert_equal(counts[:, 3] + counts[:, 5], 2)
        self.assertTrue(np.any(counts[:, 0] + counts[:, 2] < 3))
        weights, valid = self.stats["equal_bins"]([1, 1, 2, 3], [1, 2, 3], [[1, 1, 1, 1], [1, 2, 0, 1]])
        np.testing.assert_allclose(weights[0], [.25, .25, .5, 0])
        np.testing.assert_equal(valid, [True, False])
        self.assertTrue(np.isnan(weights[1]).all())
        with self.assertRaises(ValueError):
            self.stats["equal_bins"]([1], [1, 2, 3], [[1]])

    def test_signed_band_and_directional_yields(self):
        energy = np.array([0., 1., 2., 2.5, 3., 4., 6.])
        baseline = 3 + 2 * energy
        peaks = np.array([[0, 0, 0, 4, 0, 0, 0], [0, 0, 0, -2, 0, 0, 0]])
        gross, background, net = self.stats["band_areas"](
            energy, baseline + peaks, (2, 3), ((0, 1), (4, 6))
        )
        np.testing.assert_allclose(gross, [10, 7])
        np.testing.assert_allclose(background, [8, 8])
        np.testing.assert_allclose(net, [2, -1])
        angles = self.stats["angular_density"](net, [0, 2], [0, 90, 180])
        np.testing.assert_allclose(angles * 4 * np.pi, [1, 2.5, 1])
        with self.assertRaises(ValueError):
            self.stats["band_areas"](energy, baseline, (2, 3), ((0, 1), (4, 7)))

    def test_controlled_signals_and_modulation(self):
        g = np.arange(1., 9.)
        wave = np.tile([1., -1., -1., 1.], 2)
        cov, corr = self.stats["residual_stats"](g + wave, np.c_[3*g - wave, g], g)
        self.assertAlmostEqual(cov[0, 0], -8 / 7)
        self.assertAlmostEqual(corr[0, 0], -1.)
        self.assertTrue(np.isnan(corr[0, 1]))
        x = np.linspace(1, 5, 101)
        data = 2 + x*x + 3*np.cos(2*np.pi*x) - np.sin(2*np.pi*x)
        draws = data + np.random.default_rng(16).normal(0, .2, (100, len(x)))
        vectors, distance, radius = self.stats["modulation_test"](x, np.vstack([data, draws]), 1., (1., 5.))
        np.testing.assert_allclose(vectors[0], [3, -1])
        self.assertGreater(distance, radius)
