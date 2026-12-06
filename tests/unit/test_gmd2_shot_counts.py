import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from vmi_analysis.centroiding.frame_roster import FAILED, PROCESSED, write_frame_roster
from vmi_analysis.gui.panels.gmd2_shot_counts import count_figure, counts_job
from vmi_analysis.gui.resources import canonical_path, job_access
from vmi_analysis.ion_acquisition import SCHEMA


class Gmd2ShotCountsTests(unittest.TestCase):
    def test_both_axis_modes_show_the_same_power_law_fit(self):
        rows = [dict(gmd2_na=x, pixels=raw, clusters=clusters, electrons=electrons,
                     ion_frame=i, camera_file="camera.h5", camera_row=i)
                for i, (x, raw, clusters, electrons) in enumerate(
                    [(1, 3, 2, 1), (2, 6, 8, 8), (4, 12, 0, 64), (0, 3, 4, 5)])]
        figure = count_figure(rows, "both", log_log=True)
        self.assertTrue(all(axis.type == "log" for axis in (*figure.select_xaxes(), *figure.select_yaxes())))
        self.assertEqual([list(trace.x) for trace in figure.data[::2]], [[1, 2, 4], [1, 2], [1, 2, 4]])
        self.assertEqual([list(trace.y) for trace in figure.data[::2]], [[3, 6, 12], [2, 8], [1, 8, 64]])
        for trace, expected in zip(figure.data[1::2], ([3, 12], [2, 8], [1, 64]), strict=True):
            self.assertEqual((trace.line.color, trace.line.dash), ("black", "solid"))
            np.testing.assert_allclose(trace.y, expected)
        normal = count_figure(rows, "both")
        for i, (amplitude, exponent) in enumerate(((3, 1), (2, 2), (1, 3))):
            log_fit = figure.data[2 * i + 1]
            normal_fit = normal.data[2 * i + 1]
            self.assertEqual(list(normal.data[2 * i].x), [1, 2, 4, 0])
            self.assertGreater(len(normal_fit.x), 2)
            self.assertEqual([normal_fit.x[0], normal_fit.x[-1]], list(log_fit.x))
            np.testing.assert_allclose(normal_fit.y, amplitude * np.asarray(normal_fit.x) ** exponent)
            self.assertEqual((normal_fit.line.color, normal_fit.line.dash), ("black", "solid"))
            coefficients = f"a = {amplitude} · b = {exponent}"
            self.assertIn(coefficients, figure.layout.annotations[i].text)
            self.assertIn(coefficients, normal.layout.annotations[i].text)
        same_x = count_figure([rows[0], rows[0], rows[3]], "both", log_log=True)
        self.assertEqual([trace.mode for trace in same_x.data], ["markers"] * 3)

    def test_power_law_curves_remain_finite_over_a_narrow_gmd2_range(self):
        rows = [dict(gmd2_na=gmd2, pixels=i + 1, electrons=2 - i,
                     ion_frame=i, camera_file="camera.h5", camera_row=i)
                for i, gmd2 in enumerate((6.0, 6.001))]

        for log_log in (False, True):
            with self.subTest(log_log=log_log):
                figure = count_figure(rows, "pixels", log_log=log_log)
                for trace, endpoints in zip(figure.data[1::2], ([1, 2], [2, 1]), strict=True):
                    self.assertTrue(np.isfinite(trace.y).all())
                    np.testing.assert_allclose(np.asarray(trace.y)[[0, -1]], endpoints)
                for annotation in figure.layout.annotations:
                    self.assertIn("log(a) =", annotation.text)

    def test_saved_pairing_joins_shifted_gmd2_and_preserves_zero_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dump, metadata = root / "ion.h5", root / "ion-metadata.h5"
            collection, pairing = root / "ion.segments.json", root / "shot-pairing.json"
            checkpoint = root / "centroids.h5"
            collection.write_text(json.dumps({"schema": SCHEMA, "segments": [
                {"data": dump.name, "metadata": metadata.name}]}), encoding="utf-8")
            with h5py.File(dump, "w") as file:
                file["TDCEvents"] = np.array([(100, 1), (200, 1), (300, 1)],
                                             dtype=[("timestamp", "u8"), ("tdc_type", "u1")])
                file["PixelHits"] = np.array([(110,), (112,), (320,)], dtype=[("toa", "u8")])
                file["Clusters"] = np.array([(115,), (215,)], dtype=[("ctoa", "u8")])
            with h5py.File(metadata, "w") as file:
                file["frames"] = np.array([(b"run_frame_11.tpx3", 1, 2e-9), (b"run_frame_12.tpx3", 2, 4e-9),
                                           (b"run_frame_14.tpx3", 3, 6e-9)],
                                          dtype=[("filename", "S32"), ("timestamp_ns", "i8"), ("gmd2", "f8")])
            rows = [dict(ion=11, file="early.h5", row=0, counter=30, source=12, gmd=4),
                    dict(ion=12, file="late.h5", row=0, counter=31, source=14, gmd=6),
                    dict(ion=14, file="late.h5", row=1, counter=32, source=14, gmd=6)]
            pairing.write_text(json.dumps({"summary": {"complete_triples": 3}, "timelines": [{"rows": rows}]}),
                               encoding="utf-8")
            pd.DataFrame({"frame": [1, 1]}).to_hdf(checkpoint, key="localizations", format="table")
            with h5py.File(checkpoint, "a") as file:
                write_frame_roster(file, [(root / "late.h5", 0), (root / "early.h5", 0), (root / "late.h5", 1)],
                                   [PROCESSED, PROCESSED, FAILED])

            with patch("vmi_analysis.gui.shared.generated_dir", return_value=root / "cache"):
                job = counts_job(pairing, collection, "", checkpoint, "both")
            result = Path(job.extra["counts_csv"])
            access = job_access(job)
            self.assertEqual(access.reads, {canonical_path(path) for path in (pairing, collection, checkpoint, dump, metadata)})
            self.assertEqual(access.writes, {canonical_path(result.parent)})
            run = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            with result.open(newline="", encoding="utf-8") as stream:
                counts = list(csv.DictReader(stream))
            self.assertEqual([round(float(row["gmd2_na"])) for row in counts], [4, 6, 6])
            self.assertEqual([row["pixels"] for row in counts], ["2", "0", "1"])
            self.assertEqual([row["clusters"] for row in counts], ["1", "1", "0"])
            self.assertEqual([row["electrons"] for row in counts], ["2", "0", ""])
            figure = count_figure(counts[:2], "both")
            self.assertEqual([list(trace.y) for trace in figure.data if trace.mode == "markers"],
                             [[2, 0], [1, 1], [2, 0]])
            cluster_fit, = [trace for trace in figure.data if trace.mode == "lines"]
            np.testing.assert_allclose(cluster_fit.y, 1)
            zero_gmd2 = [dict(row, gmd2_na="0") for row in counts[:2]]
            self.assertEqual([trace.mode for trace in count_figure(zero_gmd2, "both").data], ["markers"] * 3)

            with patch("vmi_analysis.gui.shared.generated_dir", return_value=root / "cache"):
                gated_job = counts_job(pairing, collection, "", checkpoint, "both", 0.0012, 0.0015)
            self.assertEqual(gated_job.cmd[-4:], ["--tof-min", "0.0012", "--tof-max", "0.0015"])
            run = subprocess.run(gated_job.cmd, cwd=gated_job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            with Path(gated_job.extra["counts_csv"]).open(newline="", encoding="utf-8") as stream:
                gated = list(csv.DictReader(stream))
            self.assertEqual([row["pixels"] for row in gated], ["1", "0", "0"])
            self.assertEqual([row["clusters"] for row in gated], ["1", "1", "0"])
            self.assertEqual([row["electrons"] for row in gated], ["2", "0", ""])
            with self.assertRaisesRegex(ValueError, "maximum must be at least"):
                counts_job(pairing, collection, "", checkpoint, "both", 2, 1)

            rows[0]["gmd"] = 2
            pairing.write_text(json.dumps({"summary": {"complete_triples": 3}, "timelines": [{"rows": rows}]}),
                               encoding="utf-8")
            run = subprocess.run(job.cmd, cwd=job.cwd, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(run.returncode, 1)
            self.assertIn("no matching frame and GMD2 reading", run.stderr)
