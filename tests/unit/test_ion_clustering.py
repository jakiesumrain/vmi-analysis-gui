import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis.agent_backend import install_bundled_skills
from vmi_analysis.gui.panel_operations import build_registry
from vmi_analysis.gui.resources import canonical_path, job_access
from vmi_analysis.ion_acquisition import SCHEMA
from vmi_analysis.ion_clustering import HIT_DTYPE, _flash_plot, pyplot, run


class IonClusteringTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        self.root = Path(self.folder).resolve()

    def dump(self, name, labels):
        data = self.root / f"{name}.h5"
        with h5py.File(data, "w") as file:
            file["TDCEvents"] = np.array([(1_000_000, 1), (2_000_000, 1), (3_000_000, 1)],
                                         dtype=[("timestamp", "u8"), ("tdc_type", "u1")])
            file["PixelHits"] = np.array([(1_300_000, 40, 40, 100, labels[0]),
                                          (1_350_000, 41, 41, 50, labels[1]),
                                          (2_300_000, 60, 60, 100, labels[2]),
                                          (2_350_000, 62, 60, 50, labels[3]),
                                          (2_550_000, 63, 61, 25, labels[4])],
                                         dtype=[("toa", "u8"), ("x", "u2"), ("y", "u2"), ("tot", "u2"), ("cid", "i8")])
            file["Clusters"] = np.array([(1_320_000,), (2_320_000,)], dtype=[("ctoa", "u8")])
        metadata = self.root / f"{name}-metadata.h5"
        with h5py.File(metadata, "w") as file:
            file["frames"] = np.array([(b"run_frame_101.tpx3", 1, 2e-9), (b"run_frame_102.tpx3", 2, 4e-9),
                                       (b"run_frame_103.tpx3", 3, 6e-9)],
                                      dtype=[("filename", "S32"), ("timestamp_ns", "u8"), ("gmd2", "f8")])
        collection = self.root / f"{name}.segments.json"
        collection.write_text(json.dumps({"schema": SCHEMA, "segments": [
            {"data": data.name, "metadata": metadata.name}]}), encoding="utf-8")
        return collection, data, metadata

    def test_selection_and_split_reuse_the_same_raw_hits_at_a_new_gate(self):
        early, _, _ = self.dump("early", [0, 1, 2, 3, 4])
        late, late_data, _ = self.dump("late", [0, 0, 1, 1, 2])
        selection = self.root / "selection"
        settings = dict(dump=str(early), reference="TDC1Rising", gate_ns=[25, 45],
                        radius_px=4, guard_px=3, guard_ns=15)
        summary = run("select", settings, selection)
        self.assertEqual((summary["eligible_shots"], summary["with_hits_in_gate"], summary["isolated"], summary["connected"]),
                         (3, 2, 1, 1))
        with np.load(selection / "sample.npz", allow_pickle=False) as sample:
            self.assertEqual(sample["frames"].tolist(), [101])
        self.assertTrue((selection / "peak.png").is_file())
        comparison = dict(sample=str(selection / "sample.npz"), arms=[dict(dump=str(early), time_ns=20, space_px=1),
                                                                      dict(dump=str(late), time_ns=80, space_px=1)])
        splits = run("split", comparison, self.root / "split")
        self.assertEqual([arm["connected_split"] for arm in splits["arms"]], [1, 0])
        with h5py.File(late_data, "r+") as file:
            hits = file["PixelHits"][:]
            hits["x"][0] += 1
            file["PixelHits"][:] = hits
        with self.assertRaisesRegex(ValueError, "Raw hit identities or timing changed"):
            run("split", comparison, self.root / "mismatched")

    def test_flash_examples_share_a_square_grid_around_their_reference_hits(self):
        hits = np.zeros(4, dtype=HIT_DTYPE)
        hits["x"] = [40, 36, 60, 61]
        hits["y"] = [40, 40, 60, 63]
        rows = [dict(ion_frame=101, seed_x=40, seed_y=40, span_ns=0),
                dict(ion_frame=102, seed_x=60, seed_y=60, span_ns=0)]
        plt = pyplot()
        output = self.root / "grid.png"
        with patch.object(plt, "close", wraps=plt.close) as close:
            _flash_plot(hits, [0, 2, 4], rows, output, radius=4)
        figure, = close.call_args.args
        self.assertTrue(output.is_file())
        for axis in figure.axes[:2]:
            self.assertEqual(axis.get_xlim(), (-4.5, 4.5))
            self.assertEqual(axis.get_ylim(), (-4.5, 4.5))
            np.testing.assert_array_equal(axis.get_xticks(), [-4, -2, 0, 2, 4])
            np.testing.assert_array_equal(axis.get_yticks(), [-4, -2, 0, 2, 4])
            np.testing.assert_array_equal(axis.collections[1].get_offsets(), [[0, 0]])

    def test_review_job_reserves_collection_sidecars(self):
        collection, data, metadata = self.dump("baseline", [0, 1, 2, 3, 4])
        registry = build_registry()
        with patch("vmi_analysis.gui.shared.generated_dir", return_value=self.root / "cache"):
            job, _ = registry.prepare(None, "ion_clustering_diagnostics", {
                "phase": "select", "dump": str(collection), "gate_ns": [25, 45], "guard_ns": 15})
        access = job_access(job)
        self.assertEqual(access.reads, {canonical_path(path) for path in (collection, data, metadata)})
        self.assertEqual(access.writes, {canonical_path(Path(job.extra["summary.json"]).parent)})

    def test_session_installs_bundled_skills_and_linked_resources(self):
        install_bundled_skills(self.root)
        skill = self.root / "skills" / "tune-ion-clustering"
        instructions = (skill / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("name: tune-ion-clustering", instructions)
        self.assertTrue((skill / "references" / "review.md").is_file())
        self.assertTrue((skill / "scripts" / "review.py").is_file())
        self.assertTrue((self.root / "skills" / "calibrate-tpx3-timewalk" / "SKILL.md").is_file())

    def test_density_band_means_keep_zero_ion_shots(self):
        one, _, _ = self.dump("one", [0, 0, 1, 1, 2])
        two, _, _ = self.dump("two", [0, 0, 1, 1, 1])
        pairing = self.root / "pairing.json"
        rows = [dict(ion=frame, file="camera.h5", row=i, counter=i, source=frame, gmd=2 * (i + 1))
                for i, frame in enumerate((101, 102, 103))]
        pairing.write_text(json.dumps(dict(summary=dict(complete_triples=3), timelines=[dict(rows=rows)])), encoding="utf-8")
        settings = dict(pairing=str(pairing), gate_ns=[25, 45], reference="TDC1Rising", gmd2_range_na=[3.5, 6.5],
                        arms=[dict(dump=str(one), time_ns=80, space_px=1), dict(dump=str(two), time_ns=80, space_px=2)])
        result = run("yield", settings, self.root / "yield")
        self.assertEqual((result["available_paired_shots"], result["paired_shots"], result["common_fit_shots"]), (3, 2, 1))
        self.assertEqual([arm["mean"] for arm in result["arms"]], [0.5, 0.5])
        self.assertEqual([arm["zero_ion_shots"] for arm in result["arms"]], [1, 1])

    def test_yield_saves_log_amplitudes_for_a_narrow_gmd2_range(self):
        gmd2 = (6.0, 6.001, 8.0)
        rows = [dict(ion=101 + i, file="camera.h5", row=i, counter=i, source=101 + i, gmd=value)
                for i, value in enumerate(gmd2)]
        pairing = self.root / "pairing.json"
        pairing.write_text(json.dumps(dict(summary=dict(complete_triples=3), timelines=[dict(rows=rows)])),
                           encoding="utf-8")
        arms = []
        for space, timestamps in enumerate(((1_300_000, 1_320_000, 2_300_000),
                                           (1_300_000, 2_300_000, 2_320_000)), 1):
            collection, data, metadata = self.dump(f"narrow-{space}", [0, 0, 1, 1, 2])
            with h5py.File(data, "r+") as file:
                del file["Clusters"]
                file["Clusters"] = np.array([(stamp,) for stamp in timestamps], dtype=[("ctoa", "u8")])
            with h5py.File(metadata, "r+") as file:
                frames = file["frames"][:]
                frames["gmd2"] = np.asarray(gmd2) * 1e-9
                file["frames"][:] = frames
            arms.append(dict(dump=str(collection), time_ns=200, space_px=space))

        output = self.root / "narrow-yield"
        result = run("yield", dict(pairing=str(pairing), reference="TDC1Rising", gate_ns=[25, 45],
                                   gmd2_range_na=[5.9999, 6.0011], arms=arms), output)

        self.assertEqual(result["common_fit_shots"], 2)
        self.assertTrue((output / "yield.png").is_file())
        saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["arms"], result["arms"])
        for arm, counts in zip(saved["arms"], ([2, 1], [1, 2]), strict=True):
            self.assertIsNone(arm["a"])
            np.testing.assert_allclose(np.exp(arm["log_a"] + arm["b"] * np.log(gmd2[:2])), counts)
