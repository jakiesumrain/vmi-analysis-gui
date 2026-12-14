"""Run against an administrator-style Linux Julia installation when supplied."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import copyfile, which
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis.centroiding.options import load_settings
from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import JobManager
from vmi_analysis.gui.panels import centroid, electron_delay_scan, pes_julia
from vmi_analysis.pes_julia import julia_project_files
from vmi_analysis.pes_julia_fit import ARCHIVE_SCHEMA, FIT_SCHEMA


@unittest.skipUnless(sys.platform == "linux" and os.environ.get("VMI_TEST_MANAGED_JULIA"),
                     "Requires a Linux managed Julia fixture")
class ManagedJuliaIntegrationTests(unittest.TestCase):
    def test_managed_centroiding_and_pbasex_match_local_execution(self):
        self.assertIsNotNone(which("bwrap"), "Install Bubblewrap to exercise both shared modes.")
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            datasets = root / "datasets"
            camera = datasets / "camera" / "185_ele"
            camera.mkdir(parents=True)
            fixture = json.loads(Path(os.environ["VMI_TEST_MANAGED_JULIA"]).read_text())
            basis = datasets / "basis.h5"
            copyfile(fixture["basis"], basis)
            y, x = np.mgrid[:41, :41]
            image = 90 + 320 * np.exp(-((x - 13)**2 + (y - 20)**2) / 4)
            image += 350 * np.exp(-((x - 34)**2 + (y - 31)**2) / 4)
            raw_file = camera / "RAW-camera.h5"
            with h5py.File(raw_file, "w") as raw:
                raw["raw/data"] = np.rint(image[None]).astype(np.uint16)
            counts_path = datasets / "counts.npy"
            np.save(counts_path, np.rint(image).astype(np.int32))
            shared_config = dict(datasets=str(datasets), workspaces=str(root / "users"),
                                 accounts={"alice": {"password_hash": shared.password_hash("fixture")}},
                                 julia=fixture["julia"])
            server = shared.SharedServer(shared_config)
            runtime = server.julia
            if expected_manifest := fixture.get("pbasex_manifest"):
                _, manifest = julia_project_files(runtime.executable, runtime.pbasex_project)
                self.assertEqual(manifest.name, expected_manifest)
            shots = datasets / "shots.h5"
            with h5py.File(shots, "w") as checkpoint:
                checkpoint.attrs["schema_version"] = 1
                geometry = checkpoint.create_group("geometry")
                geometry.attrs.update(x_direction="right", y_direction="down", coordinate_units="detector_pixel",
                                      resolution_factor=2)
                geometry["x_edges"] = geometry["y_edges"] = np.arange(42) / 2
                checkpoint["shots/id"] = [1, 2, 3]
                checkpoint["events/shot_id"] = [1, 2, 2, 3]
                checkpoint["events/x_corrected"] = [7.0, 8.0, 9.0, 8.0]
                checkpoint["events/y_corrected"] = [9.0, 10.0, 11.0, 12.0]
            wrong_shape = datasets / "wrong-shape.h5"
            with h5py.File(wrong_shape, "w") as checkpoint:
                geometry = checkpoint.create_group("geometry")
                geometry.attrs["resolution_factor"] = 2
                geometry["x_edges"] = geometry["y_edges"] = np.arange(40) / 2
            config = load_settings()
            vmi = config["vmi_picasso"]
            vmi.update(h5_dir=str(camera), backend="hgcm")
            vmi["hgcm"].update(hgcm_repo=str(runtime.hgcm), hgcm_central_recovery=True,
                               hgcm_recovery_center_x=20, hgcm_recovery_center_y=20, hgcm_recovery_radius=12)
            vmi["processing"].update(enable_parallel=False)
            vmi["histogram"]["enable_abel"] = False
            vmi["gmd"]["enable_gmd_weighting"] = False
            # Run local Julia with the prepared project so only the job launch differs.
            local_env = runtime.environment({runtime.hgcm, runtime.pbasex})
            vmi["hgcm"]["hgcm_output_dir"] = str(root / "local-centroids")
            local_hgcm = centroid.centroid_job(config)
            self.assertNotIn("--hgcm-central-recovery", local_hgcm.cmd)
            with patch.dict(os.environ, local_env):
                local_pes = pes_julia.spectrum_job(counts_path, basis, runtime.pbasex, center_x=21, center_y=21,
                                                    resolution=2)
            for job in (local_hgcm, local_pes):
                result = subprocess.run(job.cmd, cwd=job.cwd,
                                        env={**os.environ, **local_env, "MPLBACKEND": "Agg"},
                                        capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            @contextmanager
            def account_mode(mode):
                server.manual_only = mode == "manual-only"
                account = server.accounts["alice"]
                server.sessions["fixture"] = (account, shared.monotonic() + 300)
                with patch.object(shared, "SERVER", server):
                    token = shared.SESSION_TOKEN.set("fixture")
                    try:
                        yield account
                    finally:
                        shared.SESSION_TOKEN.reset(token)

            for mode in ("manual-only", "sandboxed"):
                with self.subTest(mode=mode), account_mode(mode) as account:
                    vmi["hgcm"].update(hgcm_repo="stale local preference", hgcm_output_dir=str(account.root / mode))
                    hgcm = centroid.centroid_job(config)
                    self.assertNotIn("--hgcm-central-recovery", hgcm.cmd)
                    pes = pes_julia.spectrum_job(counts_path, basis, None, center_x=21, center_y=21, resolution=2)
                    archive = account.root / "fit.json"
                    archive.write_text(json.dumps(dict(schema=ARCHIVE_SCHEMA,
                        context=dict(image_shape=[41, 41], inversion=pes.extra["panel_form"]),
                        fits=[dict(schema=FIT_SCHEMA, spectrum=pes.extra[pes_julia.SPECTRUM],
                                   peaks=[dict(center=20, fwhm=12, window=[14, 26])])])), encoding="utf-8")
                    with patch.object(electron_delay_scan, "centroid_settings", return_value=config):
                        scan = electron_delay_scan.electron_scan_job(camera.parent, account.root / f"scan-{mode}",
                                                                    5, 300, .01, center=(20, 20),
                                                                    centroid_backend="hgcm", backend="pbasex",
                                                                    basis=basis)
                    electron_delay_scan.save_scan_settings(scan)
                    manager = JobManager()
                    with patch.object(h5py, "File", side_effect=AssertionError("Checkpoint opened in the server")):
                        bootstrap = pes_julia.uncertainty_job(manager, mode="shots", shots=shots,
                                                               fit_archive=archive, replicates=8)
                        invalid = pes_julia.uncertainty_job(manager, mode="shots", shots=wrong_shape,
                                                             fit_archive=archive, replicates=8)
                    with patch.object(manager, "_schedule_locked"):
                        manager.submit(invalid)
                        self.assertNotEqual(manager._run_cmd(invalid, invalid.cmd, invalid.cwd), 0)
                        self.assertIn("histogram shape", "\n".join(invalid.log))
                        self.assertFalse(Path(invalid.extra[pes_julia.RESULT]).exists())
                        for job in (hgcm, pes, scan, bootstrap):
                            manager.submit(job)
                            for cmd, cwd in [(s.cmd, s.cwd) for s in job.stages] if job.stages else [(job.cmd, job.cwd)]:
                                self.assertEqual(manager._run_cmd(job, cmd, cwd), 0, "\n".join(job.log))
                    a = np.load(Path(local_hgcm.extra["output_dir"]) / "vmi_2d_raw.npy")
                    b = np.load(Path(hgcm.extra["output_dir"]) / "vmi_2d_raw.npy")
                    self.assertGreater(a.sum(), 0)
                    np.testing.assert_array_equal(a, b)
                    with h5py.File(hgcm.extra["checkpoint"]) as checkpoint:
                        runtime_id = checkpoint.attrs["hgcm_runtime_id"]
                        if isinstance(runtime_id, bytes):
                            runtime_id = runtime_id.decode("ascii")
                        self.assertEqual(runtime_id, runtime.hgcm_id)
                    self.assertEqual(Path(local_pes.extra[pes_julia.SPECTRUM]).read_bytes(),
                                     Path(pes.extra[pes_julia.SPECTRUM]).read_bytes())
                    self.assertTrue(Path(bootstrap.extra[pes_julia.RESULT]).is_file())
                    results = electron_delay_scan.read_saved_scan(Path(scan.extra["output"]))
                    self.assertEqual(results["hgcm_runtime_id"], runtime.hgcm_id)
                    self.assertEqual(results["pbasex_runtime_id"], runtime.pbasex_id)
                    self.assertTrue(Path(results["results"][0][2]).is_file())
