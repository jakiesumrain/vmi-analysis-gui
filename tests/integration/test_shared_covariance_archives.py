"""Run the archive panels through both Linux shared job launchers."""

import json
import os
from pathlib import Path
from shutil import copyfile, which
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from vmi_analysis.centroiding.frame_roster import PROCESSED, write_frame_roster
from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import JobManager
from vmi_analysis.gui.panels.delay_feature_covariance import delay_feature_job
from vmi_analysis.gui.panels.ion_gated_electron_spectra import source_details, spectra_job
from vmi_analysis.tof_energy_covariance import ARCHIVE, write_archive


@unittest.skipUnless(sys.platform == "linux" and which("bwrap"), "Requires Linux and Bubblewrap")
class SharedCovarianceArchiveTests(unittest.TestCase):
    def test_archive_panels_use_authorized_inputs_in_both_modes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            datasets = root / "datasets"
            scan = datasets / "scan"
            saved = scan / "first"
            fine = scan / "second"
            saved.mkdir(parents=True)
            fine.mkdir()
            rng = np.random.default_rng(5)
            ids = np.arange(16)
            ions, electrons = rng.poisson(8, (len(ids), 2)), rng.normal(4, 1, (len(ids), 2))
            shots = dict(ion_frame=ids, electron_shot=ids, segment=np.zeros(len(ids)), tof_counts=ions,
                         electron_yields=electrons, gmd2_na=rng.uniform(1, 6, len(ids)),
                         camera_row=ids, camera_file=np.array(["raw.h5"] * len(ids), dtype=h5py.string_dtype()),
                         **{"4d_yield": rng.normal(3, 1, len(ids))})
            axes = dict(tof_edges_ns=np.array([8000., 8100., 8200.]), electron_edges_ev=np.array([0., .5, 1.]))
            metadata = dict(replicates=0, block=1, seed=0)
            write_archive(saved / ARCHIVE, dict(metadata, delay_mm=185.0), axes, shots)
            checkpoint = fine / "centroids.h5"
            frames = np.repeat(ids, 8)
            pd.DataFrame(dict(frame=frames, x=rng.uniform(12, 28, len(frames)),
                              y=rng.uniform(12, 28, len(frames)))).to_hdf(
                                  checkpoint, key="localizations", format="table")
            with h5py.File(checkpoint, "a") as file:
                write_frame_roster(file, [(datasets / "raw.h5", i) for i in ids], np.full(len(ids), PROCESSED))
            sidecar = fine / "checkpoint.json"
            camera = dict(path=str(checkpoint), camera_shape=[41, 41])
            sidecar.write_text(json.dumps(camera), encoding="utf-8")
            settings = dict(electron_backend="pyabel", alpha=.01, center_x=20, center_y=20,
                            resolution=1, rotation=0, quadrants=[True] * 4, reg=1)
            write_archive(fine / ARCHIVE, dict(metadata, delay_mm=186.0, settings_json=json.dumps(settings)), axes, shots)
            config = dict(datasets=str(datasets), workspaces=str(root / "users"),
                          accounts={name: {"password_hash": shared.password_hash("fixture")}
                                    for name in ("alice", "bob")})
            if fixture_file := os.environ.get("VMI_TEST_MANAGED_JULIA"):
                fixture = json.loads(Path(fixture_file).read_text(encoding="utf-8"))
                config["julia"] = fixture["julia"]
                basis = datasets / "basis.h5"
                copyfile(fixture["basis"], basis)
                julia_scan = datasets / "julia"
                julia_scan.mkdir()
                (julia_scan / sidecar.name).write_text(json.dumps(camera), encoding="utf-8")
                julia_settings = dict(settings, electron_backend="pbasex", basis=str(basis), repo="old-local-checkout")
                write_archive(julia_scan / ARCHIVE, dict(metadata, delay_mm=187.0,
                              settings_json=json.dumps(julia_settings)), axes, shots)

            previous = None
            for mode in ("manual-only", "sandboxed"):
                with self.subTest(mode=mode):
                    server = shared.SharedServer(dict(config, mode=mode))
                    account = server.accounts["alice"]
                    server.sessions["fixture"] = (account, shared.monotonic() + 300)
                    manager = JobManager()
                    with patch.object(shared, "SERVER", server), patch.object(manager, "_schedule_locked"):
                        token = shared.SESSION_TOKEN.set("fixture")
                        try:
                            with patch.object(h5py, "File", side_effect=AssertionError("Archive opened in GUI process")):
                                sources, detail = source_details(scan)
                                self.assertEqual(sources, (saved / ARCHIVE, fine / ARCHIVE))
                                self.assertIn("2 saved delays", detail)
                                spectra = spectra_job(sources, "Ion peak, 8000, 8100", 20, 2)
                                rebin = spectra_job((fine / ARCHIVE,), "Ion peak, 8000, 8100", 0, 1, .25)
                                feature = delay_feature_job(str(scan), (8000, 8100), (0, .5), 1, 185, 0, 20, 2)
                                jobs = [spectra, rebin, feature]
                                if server.julia:
                                    jobs.append(spectra_job((julia_scan / ARCHIVE,), "Ion peak, 8000, 8100", 0, 1, .25))
                            self.assertEqual(set(rebin.reads), {str(sidecar), str(checkpoint)})
                            results = []
                            for job in jobs:
                                manager.submit(job)
                                self.assertEqual(manager._run_cmd(job, job.cmd, job.cwd), 0, "\n".join(job.log))
                                path = Path(job.extra["result"])
                                if path.suffix == ".json":
                                    results.append(json.loads(path.read_text(encoding="utf-8")))
                                else:
                                    with np.load(path, allow_pickle=False) as data:
                                        results.append(dict(data))
                            self.assertEqual(results[0]["0/matched"], len(ids))
                            np.testing.assert_array_equal(results[1]["electron_edges_ev"], np.linspace(0, 1, 5))
                            self.assertEqual(len(results[2]["runs"][0]["acquisitions"]), 2)
                            if previous is not None:
                                for left, right in zip(previous, results, strict=True):
                                    np.testing.assert_equal(left, right)
                            previous = results
                            foreign = server.accounts["bob"].root / "foreign.h5"
                            foreign.touch()
                            sidecar.write_text(json.dumps(dict(camera, path=str(foreign))), encoding="utf-8")
                            try:
                                with self.assertRaisesRegex(ValueError, "outside the authorized files"):
                                    spectra_job((fine / ARCHIVE,), "Ion peak, 8000, 8100", 0, 1, .25)
                            finally:
                                sidecar.write_text(json.dumps(camera), encoding="utf-8")
                        finally:
                            shared.SESSION_TOKEN.reset(token)
