from contextlib import contextmanager
import json
from pathlib import Path
from shutil import which
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import Job, JobManager
from vmi_analysis.gui.managed_julia import CENTROID_MODULE, PBASEX_MODULE
from vmi_analysis.gui.panels import centroid, electron_delay_scan, electron_live, pes_julia, shot_covariance, tof_energy_covariance
from vmi_analysis.gui.workflow import collect_fields


class SharedServerTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.datasets = self.root / "datasets"
        self.datasets.mkdir()
        self.config = {
            "datasets": str(self.datasets),
            "workspaces": str(self.root / "workspaces"),
            "accounts": {
                name: {"password_hash": shared.password_hash(f"password-for-{name}")}
                for name in ("alice", "bob")
            },
        }
        self.server = shared.SharedServer(self.config)
        self.alice = self.server.accounts["alice"]
        self.bob = self.server.accounts["bob"]
        self.enterContext(patch.object(shared, "SERVER", self.server))

    @contextmanager
    def account(self, account):
        self.server.sessions[account.name] = (account, shared.monotonic() + 60)
        binding = shared.SESSION_TOKEN.set(account.name)
        try:
            yield
        finally:
            shared.SESSION_TOKEN.reset(binding)

    def test_settings_are_independent_and_survive_restart(self):
        with self.account(self.alice):
            shared.settings_store()["movie.interval"] = 31
        with self.account(self.bob):
            self.assertNotIn("movie.interval", shared.settings_store())
            shared.settings_store()["movie.interval"] = 27
        restored = shared.SharedServer(self.config)
        self.assertEqual(restored.accounts["alice"].settings["movie.interval"], 31)
        self.assertEqual(restored.accounts["bob"].settings["movie.interval"], 27)

    def test_shared_forms_and_agent_use_only_available_centroiding_backends(self):
        from nicegui import Client, ui

        manager = Mock()
        manager.jobs.return_value = []
        for manual_only in (False, True):
            with (self.subTest(manual_only=manual_only), self.account(self.alice),
                  patch.dict("os.environ", {electron_live.ENDPOINT_SETTING: "tcp://127.0.0.1:5557"})):
                self.server.manual_only = manual_only
                shared.settings_store().update({
                    "centroid.vmi_picasso.backend": "hgcm",
                    "electron_delay_scan.centroid_backend": "hgcm",
                    "electron_delay_scan.backend": "pbasex",
                })
                client = Client(ui.page(f"/_test_shared_centroiding_{manual_only}"))
                try:
                    fields = {}
                    with client, collect_fields(fields):
                        centroid.build(manager)
                        electron_delay_scan.build(manager)
                        shot_covariance.build(manager)
                        tof_energy_covariance.build(manager)
                        electron_live.build(manager)
                    selects = [element for element in client.elements.values() if isinstance(element, ui.select)]
                    backends = [element for element in selects if element.label == "Centroiding backend"]
                    self.assertEqual([element.value for element in backends], ["picasso"] * 4)
                    self.assertTrue(all(list(element.options) == ["picasso"] for element in backends))
                    inversions = [element for element in selects if element.label == "Inversion backend"]
                    self.assertEqual([element.value for element in inversions], ["pyabel"] * 3)
                    self.assertNotIn("electron_delay_scan.centroid_backend", fields)
                    self.assertNotIn("electron_delay_scan.backend", fields)
                    self.assertNotIn("electron_delay_scan.pbasex_repo", fields)
                    self.assertFalse(any(key.startswith("centroid.hgcm.") for key in fields))
                    labels = [element.text for element in client.elements.values() if isinstance(element, ui.label)]
                    self.assertIn("Ask the server administrator to configure managed HGCM and Julia pBASEX.", labels)
                    operation, = centroid.agent_operations()
                    self.assertEqual(operation.description["parameters"]["backend"]["choices"], ["picasso"])
                    self.assertNotIn("hgcm_central_recovery", operation.description["parameters"])
                    if manual_only:
                        self.assertEqual(tof_energy_covariance.agent_operations(), ())
                    else:
                        tof_operation, = tof_energy_covariance.agent_operations()
                        parameters = tof_operation.description["parameters"]
                        self.assertEqual(parameters["centroid_backend"]["choices"], ["picasso"])
                        self.assertEqual(parameters["electron_backend"]["choices"], ["pyabel"])
                        self.assertNotIn("repo", parameters)
                        self.assertNotIn("wsl_executable", parameters)
                finally:
                    client.delete()

    def test_shared_live_electron_uses_the_server_endpoint_and_omits_checkout_fields(self):
        from nicegui import Client, ui

        self.server.julia = SimpleNamespace(hgcm=self.root / "HGCM.jl", pbasex=self.root / "PBASEX-Julia")
        endpoint = "tcp://acquisition.local:5557"
        fields = {}
        client = Client(ui.page("/_test_shared_live_electron"))
        self.addCleanup(client.delete)
        with (self.account(self.alice), client, collect_fields(fields),
              patch.dict("os.environ", {electron_live.ENDPOINT_SETTING: endpoint})):
            shared.settings_store()["electron_live.endpoint"] = "tcp://old-endpoint:1000"
            electron_live.build(JobManager())
            publisher, = [element for element in client.elements.values()
                          if isinstance(element, ui.input) and element._props.get("label") == "Acquisition publisher"]
            self.assertFalse(publisher.enabled)
            self.assertEqual(publisher.value, endpoint)
            self.assertNotIn("electron_live.endpoint", fields)
            self.assertNotIn("electron_live.hgcm_repo", fields)
            self.assertNotIn("electron_live.pbasex_repo", fields)
            self.assertIn("electron_live.profile", fields)
            self.assertIn("electron_live.basis", fields)
            with self.assertRaises(shared.WorkspaceDenied):
                electron_live.calibration_path(self.bob.root / "profile.h5")
            self.assertEqual(electron_live.calibration_path("", bundled=electron_live.DEFAULT_FLASH_PROFILE),
                             electron_live.DEFAULT_FLASH_PROFILE)

    def test_shared_scan_and_agent_guard_backend_and_recovery_paths(self):
        from vmi_analysis.centroiding.options import load_settings, parse_centroid_args
        from vmi_analysis.centroiding.picasso_recovery import DEFAULT_PROFILE

        camera = self.datasets / "scan" / "185_ele"
        camera.mkdir(parents=True)
        (camera / "RAW-camera.h5").touch()
        profile = self.datasets / "template.h5"
        profile.write_bytes(DEFAULT_PROFILE.read_bytes())
        foreign = self.bob.root / "template.h5"
        foreign.write_bytes(DEFAULT_PROFILE.read_bytes())
        manager = JobManager()
        with self.account(self.alice), patch.object(manager, "_schedule_locked"):
            output = self.alice.root / "runs"
            shared.settings_store().update({
                "centroid.vmi_picasso.picasso_mode": "central_recovery",
                "centroid.picasso_recovery.recovery_center_x": 50,
                "centroid.picasso_recovery.recovery_center_y": 50,
                "centroid.picasso_recovery.recovery_profile": str(profile),
            })
            job = electron_delay_scan.electron_scan_job(camera.parent, output, 5, 300, .001)
            manager.submit(job)
            args = parse_centroid_args(job.stages[0].cmd[3:])
            self.assertEqual(args.settings["vmi_picasso"]["picasso_mode"], "central_recovery")
            self.assertEqual(job.extra["centroid_backend"], "picasso")
            self.assertIn(profile, job._access.reads)
            self.assertIn(camera, job._access.reads)
            self.assertTrue(all(path.is_relative_to(output) for path in job._access.writes))

            prepared, _ = centroid._prepare_agent(None, {"h5_dir": str(camera), "recovery_profile": ""})
            manager.submit(prepared)
            self.assertNotIn(Path(str(DEFAULT_PROFILE)).resolve(), prepared._access.reads)
            self.assertTrue(prepared.extra["output_dir"].endswith("picasso-central-recovery"))
            with self.assertRaises(shared.WorkspaceDenied):
                centroid._prepare_agent(None, {"h5_dir": str(camera), "recovery_profile": str(foreign)})
            with self.assertRaisesRegex(ValueError, "centroiding backend"):
                electron_delay_scan.electron_scan_job(camera.parent, output, 5, 300, .001, centroid_backend="hgcm")
            with self.assertRaisesRegex(ValueError, "server-managed checkout"):
                electron_delay_scan.electron_scan_job(camera.parent, output, 5, 300, .001, backend="pbasex")
            with self.assertRaisesRegex(ValueError, "server-managed checkout"):
                settings = load_settings()
                settings["vmi_picasso"]["backend"] = "hgcm"
                centroid.centroid_job(settings)

    def test_managed_julia_mount_and_checkout_paths_come_from_server_config(self):
        from vmi_analysis import pes_julia as bridge
        from vmi_analysis.live_electron import HGCM_UUID

        root = self.root / "julia-runtime"
        root.mkdir()
        binary = root / "julia"
        binary.write_text("fixture", encoding="utf-8")
        binary.chmod(0o755)
        (root / "depot").mkdir()
        for name, uuid in (("HGCM", HGCM_UUID), ("PBASEX", bridge.PBASEX_UUID)):
            repo = root / name
            (repo / "src").mkdir(parents=True)
            (repo / "src" / f"{name}.jl").touch()
            (repo / "Project.toml").write_text(f'name = "{name}"\nuuid = "{uuid}"\n', encoding="utf-8")
        project = root / "project"
        project.mkdir()
        (project / "JuliaProject.toml").write_text(f'[deps]\nPBASEX = "{bridge.PBASEX_UUID}"\n', encoding="utf-8")
        (project / "Manifest.toml").write_text("# Inactive manifest\n", encoding="utf-8")
        manifest = project / "JuliaManifest-v1.12.toml"
        manifest_contents = f'[[deps.PBASEX]]\npath = "../PBASEX"\nuuid = "{bridge.PBASEX_UUID}"\n'
        manifest.write_text(manifest_contents, encoding="utf-8")
        config = {
            "root": str(root), "executable": "julia", "depot": "depot", "hgcm_checkout": "HGCM",
            "pbasex_checkout": "PBASEX", "pbasex_project": "project",
        }
        def active_files(_binary, environment, *, env):
            if environment == project:
                return project / "JuliaProject.toml", manifest
            return environment / "Project.toml", None

        with patch.object(bridge, "julia_project_files", side_effect=active_files):
            self.server.julia = shared.ManagedJulia.load(config, protected=(self.datasets, self.alice.root))
            (project / "Manifest.toml").write_text("# Edited inactive manifest\n", encoding="utf-8")
            self.assertEqual(shared.ManagedJulia.load(config, protected=()).pbasex_id, self.server.julia.pbasex_id)
            manifest.write_text(manifest_contents + "# Edited active manifest\n", encoding="utf-8")
            self.assertNotEqual(shared.ManagedJulia.load(config, protected=()).pbasex_id, self.server.julia.pbasex_id)
            manifest.write_text(manifest_contents.replace("../PBASEX", "../HGCM"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "active managed pBASEX manifest"):
                shared.ManagedJulia.load(config, protected=())
        with self.assertRaisesRegex(ValueError, "outside datasets"):
            shared.ManagedJulia.load({**config, "root": str(self.datasets)}, protected=(self.datasets,))
        with self.account(self.alice):
            self.assertEqual(list(centroid.centroid_backend_choices()), ["picasso", "hgcm"])
            self.assertNotIn("hgcm_repo", centroid.agent_operations()[0].description["parameters"])
            self.assertNotIn("pbasex_repo", pes_julia.agent_operations()[0].description["parameters"])
            self.assertEqual(pes_julia.resolve_pbasex_checkout(self.alice.root / "PBASEX", cwd=self.alice.root),
                             root / "PBASEX")
            for manual_only in (False, True):
                self.server.manual_only = manual_only
                manager = JobManager()
                with patch.object(manager, "_schedule_locked"):
                    cmd = [sys.executable, "-m", CENTROID_MODULE, "--backend=hgcm", f"--hgcm-repo={root / 'HGCM'}"]
                    job = manager.submit(Job("managed HGCM", cmd))
                    self.assertEqual(job.env["VMI_MANAGED_JULIA_EXE"], str(binary))
                    self.assertEqual(job._managed_julia_root, root)
                    self.assertEqual(job._shared_roots is None, manual_only)
                    with self.assertRaisesRegex(shared.WorkspaceDenied, "server-managed"):
                        manager.submit(Job("unexpected checkout", cmd[:-1] + [f"--hgcm-repo={self.alice.root}"]))
                    with self.assertRaisesRegex(ValueError, "one --hgcm-repo"):
                        manager.submit(Job("duplicate checkout", cmd + [cmd[-1]]))
                    with self.assertRaises(shared.WorkspaceDenied):
                        manager.submit(Job("runtime write", cmd, writes=[str(root / "HGCM" / "Project.toml")]))
                    pbasex_cmd = [sys.executable, "-m", PBASEX_MODULE, "--pbasex-repo", str(root / "PBASEX")]
                    pbasex_job = manager.submit(Job("managed pBASEX", pbasex_cmd))
                    self.assertEqual(pbasex_job.env["VMI_MANAGED_PBASEX_PROJECT"], str(project))
                    ordinary = manager.submit(Job("ordinary", [sys.executable, "-c", "pass"]))
                    self.assertIsNone(ordinary._managed_julia_root)
                    self.assertFalse(ordinary.env["VMI_MANAGED_JULIA_EXE"])

    def _run_shared_recovery_scan(self, *, manual_only):
        import h5py
        import numpy as np

        self.server.manual_only = manual_only
        camera = self.datasets / "scan" / "185_ele"
        camera.mkdir(parents=True)
        y, x = np.mgrid[:109, :109]
        image = 125 + 900 * np.exp(-((x - 33)**2 + (y - 54)**2) / 3)
        image += 900 * np.exp(-((x - 64)**2 + (y - 54)**2) / 3)
        with h5py.File(camera / "RAW-camera.h5", "w") as raw:
            raw["raw/data"] = np.rint(image[None]).astype(np.uint16)
        manager = JobManager()
        with self.account(self.alice), patch.object(manager, "_schedule_locked"):
            shared.settings_store().update({
                "centroid.vmi_picasso.picasso_mode": "central_recovery",
                "centroid.picasso_recovery.recovery_center_x": 54,
                "centroid.picasso_recovery.recovery_center_y": 54,
                "centroid.processing.enable_parallel": False,
            })
            job = electron_delay_scan.electron_scan_job(
                camera.parent, self.alice.root / "runs", 5, 300, .001, center=(54, 54))
            electron_delay_scan.save_scan_settings(job)
            manager.submit(job)
        stage, = job.stages
        self.assertEqual(manager._run_cmd(job, stage.cmd, stage.cwd), 0, "\n".join(job.log))
        self.assertFalse(any("Kept Standard PicassoSR results" in line for line in job.log), "\n".join(job.log))
        with self.account(self.alice):
            saved = electron_delay_scan.read_saved_scan(Path(job.extra["output"]))
            self.assertEqual(saved["centroid_backend"], "picasso")
            self.assertEqual(saved["picasso_mode"], "central_recovery")
            spectrum = Path(saved["results"][0][2])
            self.assertTrue(spectrum.is_file())
            self.assertTrue((spectrum.parent / "vmi_2d_raw.npy").is_file())
        with self.account(self.bob), self.assertRaises(shared.WorkspaceDenied):
            shared.checked_path(spectrum)

    def test_manual_only_shared_scan_runs_with_bundled_recovery_profile(self):
        self._run_shared_recovery_scan(manual_only=True)

    @unittest.skipUnless(sys.platform == "linux" and which("bwrap"), "Requires Linux and Bubblewrap")
    def test_sandboxed_shared_scan_runs_with_bundled_recovery_profile(self):
        self._run_shared_recovery_scan(manual_only=False)

    def test_traversal_other_user_and_shared_writes_are_rejected(self):
        with self.account(self.alice):
            self.assertEqual(shared.checked_path("result.txt", write=True), self.alice.root / "result.txt")
            self.assertEqual(shared.checked_path(self.datasets / "input.h5"), self.datasets / "input.h5")
            with self.assertRaises(shared.WorkspaceDenied):
                shared.checked_path(self.datasets / "input.h5", write=True)
            for forbidden in ("../../bob/files/result.txt", self.bob.root / "result.txt", "../settings.json"):
                with self.subTest(path=forbidden), self.assertRaises(shared.WorkspaceDenied):
                    shared.checked_path(forbidden)
            with self.assertRaises(shared.WorkspaceDenied):
                shared.check_command(["python", "-m", "module", "--pattern", "../*.h5"])

    def test_job_visibility_cancel_and_file_permissions_follow_owner(self):
        manager = JobManager()
        with patch.object(manager, "_schedule_locked"):
            with self.account(self.alice):
                alice_job = manager.submit(Job("Movie", ["python"], cwd=str(self.alice.root),
                                               reads=[self.datasets / "input.h5"]))
            with self.account(self.bob):
                bob_job = manager.submit(Job("Movie", ["python"], cwd=str(self.bob.root),
                                             reads=[self.datasets / "input.h5"]))
                self.assertEqual(manager.jobs(), [bob_job])
                self.assertIsNone(manager.get(alice_job.id))
                manager.cancel(alice_job.id)
                with self.assertRaises(shared.WorkspaceDenied):
                    manager.submit(Job("Write", ["python"], writes=[self.alice.root / "result.txt"]))
        self.assertFalse(alice_job.cancel_requested)
        self.assertIsNone(alice_job._access.conflict(bob_job._access))

    def test_standard_job_launch_passes_owner_roots_to_sandbox(self):
        manager = JobManager()
        with self.account(self.alice), patch.object(manager, "_schedule_locked"):
            job = manager.submit(Job("Ion TOF", [sys.executable, "-c", "print('sandboxed')"]))
        with patch("vmi_analysis.gui.jobs.panel_command", return_value=job.cmd) as command:
            self.assertEqual(manager._run_cmd(job, job.cmd, job.cwd), 0)
        command.assert_called_once_with(job.cmd, str(self.alice.root), self.alice.root,
                                        self.datasets, shared.analysis_root(self.alice))
        self.assertIn("sandboxed", job.log)

    def test_manual_only_jobs_use_host_tools_and_keep_account_checks(self):
        self.server.manual_only = True
        manager = JobManager()
        output = self.alice.root / "result.txt"
        source = self.datasets / "input.txt"
        source.write_text("shared input", encoding="utf-8")
        script = "from pathlib import Path; import sys; Path(sys.argv[2]).write_bytes(Path(sys.argv[1]).read_bytes())"
        with self.account(self.alice), patch.object(manager, "_schedule_locked"):
            job = manager.submit(Job("Ion TOF", [sys.executable, "-c", script, str(source), str(output)],
                                     reads=[source], writes=[output]))
            with self.assertRaises(shared.WorkspaceDenied):
                manager.submit(Job("Write", [sys.executable], writes=[source]))
            with self.assertRaisesRegex(shared.WorkspaceDenied, "Agent jobs are disabled"):
                manager.submit(Job("Python analysis", [sys.executable], _launches_isolated_worker=True))
            with self.assertRaisesRegex(shared.WorkspaceDenied, "Agent jobs are disabled"):
                manager.submit(Job("Ion TOF", [sys.executable], extra={"agent_panel": True}))
        with self.account(self.bob):
            self.assertIsNone(manager.get(job.id))
        with patch("vmi_analysis.gui.jobs.panel_command") as sandbox:
            self.assertEqual(manager._run_cmd(job, job.cmd, job.cwd), 0, "\n".join(job.log))
        sandbox.assert_not_called()
        self.assertEqual(output.read_text(encoding="utf-8"), "shared input")

    def test_manual_only_mode_requires_explicit_configuration(self):
        self.assertTrue(shared.agent_enabled())
        with patch.object(shared, "SERVER", shared.SharedServer({**self.config, "mode": "manual-only"})):
            self.assertFalse(shared.agent_enabled())
        with self.assertRaisesRegex(ValueError, "sandboxed or manual-only"):
            shared.SharedServer({**self.config, "mode": "manual"})

    def test_shared_job_does_not_start_if_sandbox_is_unavailable(self):
        manager = JobManager()
        with self.account(self.alice), patch.object(manager, "_schedule_locked"):
            job = manager.submit(Job("Ion TOF", [sys.executable, "-c", "pass"]))
        with patch("vmi_analysis.gui.jobs.panel_command", side_effect=OSError("sandbox unavailable")), \
                patch("vmi_analysis.gui.jobs.subprocess.Popen") as launch:
            with self.assertRaisesRegex(OSError, "sandbox unavailable"):
                manager._run_cmd(job, job.cmd, job.cwd)
        launch.assert_not_called()

    def test_symlink_cannot_expose_another_workspace_or_write_shared_data(self):
        other_file = self.bob.root / "secret.h5"
        other_file.touch()
        hidden_file = self.datasets / "hidden.h5"
        try:
            hidden_file.symlink_to(other_file)
        except OSError as exc:
            self.skipTest(f"Cannot create test symlinks: {exc}")
        with self.account(self.alice):
            with self.assertRaises(shared.WorkspaceDenied):
                shared.checked_path(hidden_file)
            with self.assertRaises(shared.WorkspaceDenied):
                self.server.check_directory_entries(self.alice, self.datasets)
            raw_file = self.datasets / "raw.h5"
            raw_file.touch()
            link = self.alice.root / "raw.h5"
            link.symlink_to(raw_file)
            self.assertEqual(shared.checked_path(link), raw_file)
            with self.assertRaises(shared.WorkspaceDenied):
                shared.checked_path(link, write=True)

    @unittest.skipUnless(sys.platform == "linux", "Shared servers run on Linux")
    def test_http_authentication_downloads_and_logout(self):
        config = self.root / "shared.json"
        config.write_text(json.dumps(self.config), encoding="utf-8")
        web = FastAPI()
        with patch.object(shared, "app", web), patch.object(shared, "protect_socket_events"):
            server = shared.install(config)
        self.addCleanup(setattr, shared, "SERVER", self.server)
        (server.accounts["alice"].root / "preview.txt").write_text("alice", encoding="utf-8")
        (self.datasets / "raw.txt").write_text("shared", encoding="utf-8")
        protected = shared.analysis_root(server.accounts["alice"]) / "run.log"
        protected.write_text("alice analysis", encoding="utf-8")
        alice = TestClient(web, base_url="http://127.0.0.1:13517")
        bob = TestClient(web, base_url="http://127.0.0.1:13517")
        private = "/workspace-file/private/preview.txt"
        self.assertEqual(alice.get(private).status_code, 401)
        download = private + "?download=true"
        self.assertEqual(alice.get(download).status_code, 401)
        for name, client in (("alice", alice), ("bob", bob)):
            login = client.post("/login", data={"username": name, "password": f"password-for-{name}"},
                                follow_redirects=False)
            self.assertEqual(login.status_code, 303)
            self.assertIn("HttpOnly", login.headers["set-cookie"])
            self.assertEqual(client.get("/workspace-file/datasets/raw.txt").text, "shared")
        self.assertEqual(alice.get(private).text, "alice")
        self.assertEqual(bob.get(private).status_code, 404)
        result = alice.get(download)
        self.assertEqual(result.text, "alice")
        self.assertTrue(result.headers["content-type"].startswith("text/plain"))
        self.assertEqual(result.headers["content-disposition"], 'attachment; filename="preview.txt"')
        partial = alice.get(download, headers={"Range": "bytes=1-3"})
        self.assertEqual(partial.status_code, 206)
        self.assertEqual(partial.content, b"lic")
        self.assertEqual(partial.headers["content-range"], "bytes 1-3/5")
        self.assertEqual(bob.get(download).status_code, 404)
        analysis = "/workspace-file/analysis/run.log?download=true"
        self.assertEqual(alice.get(analysis).text, "alice analysis")
        self.assertEqual(bob.get(analysis).status_code, 404)
        other_analysis = "/workspace-file/analysis/%2E%2E/%2E%2E/alice/analysis/run.log"
        self.assertEqual(bob.get(other_analysis).status_code, 404)
        self.assertEqual(alice.get("/workspace-file/datasets/raw.txt?download=true").status_code, 404)
        self.assertEqual(bob.get("/workspace-file/private/%2E%2E/%2E%2E/alice/files/preview.txt?download=true").status_code,
                         404)
        self.assertEqual(bob.get("/workspace-file/private/%2E%2E/%2E%2E/alice/files/preview.txt").status_code,
                         404)
        self.assertEqual(alice.post("/logout", headers={"Origin": "http://external.invalid"}).status_code, 403)
        self.assertEqual(alice.post("/logout", follow_redirects=False).status_code, 303)
        self.assertEqual(alice.get(private).status_code, 401)
