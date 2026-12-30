"""Agent proposals use the panel builders and the signed-in account's job scope."""

import asyncio
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import h5py
import numpy as np
import pandas as pd
from nicegui import Client, ui

from vmi_analysis.agent_backend import AgentRequest, AgentSession, ContainerLauncher, PANEL_REQUEST_TITLE
from vmi_analysis.centroiding.frame_roster import FAILED, PROCESSED, write_frame_roster
from vmi_analysis.centroiding.options import load_settings
from vmi_analysis.centroiding.plot_data import save_plot_data
from vmi_analysis.gui import shared
from vmi_analysis.gui.agent_completion import path_completions
from vmi_analysis.gui.panel_operations import build_registry
from vmi_analysis.gui.jobs import Job, JobManager, ResourceBusyError
from vmi_analysis.ion_acquisition import SCHEMA
from vmi_analysis.gui.resources import job_access
from vmi_analysis.gui.panels import (accumulate, agent, binning, calibration, centroid, circularize, dark, gmd_map,
                                    ion_live, ion_luna, ion_momenta, ion_pipeline, ion_tof, movie, pes, shot_pairing)
from vmi_analysis.gui.panels import agent_markdown
from vmi_analysis.gui.panels.common import adopt_agent_form
from vmi_analysis.gui.panels.agent_timewalk import TimewalkAuthorization


def _write_prefixed_frame(path, frame=1, clock=100):
    trigger = (0x6F << 56) | (clock << 12) | (1 << 5)
    path.write_bytes(struct.pack("<qqddQ", frame, 0, 1, 2, trigger))


class AgentPanelTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "files"
        self.workspace.mkdir()
        self.datasets = self.root / "data"
        self.datasets.mkdir()
        self.account = SimpleNamespace(name="analyst", root=self.workspace, settings={})
        server = shared.SharedServer.__new__(shared.SharedServer)
        server.datasets = self.datasets
        self.enterContext(patch.object(shared, "SERVER", server))
        self.enterContext(patch.object(shared, "current_account", return_value=self.account))
        # These tests exercise panel workflows on Windows and Linux. The real
        # Linux filesystem boundary is covered by test_shared_job_sandbox.
        self.enterContext(patch("vmi_analysis.gui.jobs.panel_command",
                                side_effect=lambda command, *_: command))
        self.jobs = JobManager()
        self.registry = build_registry()

    def test_shot_pairing_reviews_the_tof_shift_and_exposes_completed_report(self):
        ion, electron = self.datasets / "ion", self.datasets / "electron"
        ion.mkdir()
        electron.mkdir()
        gate = Job(ion_tof.FILTER_JOB_NAME, status="done", owner=self.account.name, extra={"gmd_shift": -1})
        self.jobs._jobs[gate.id] = gate
        params = {"ion": "/datasets/ion", "electron": "/datasets/electron", "tof_gate_job_id": gate.id}

        job, review = self.registry.prepare(self.jobs, "shot_pairing", params)
        manual = shot_pairing.pairing_job(ion, electron, -1, "saved_row")
        self.assertEqual(job.cmd[:-1], manual.cmd[:-1])
        self.assertEqual(job.extra["panel_form"], manual.extra["panel_form"])
        self.assertEqual(review["GMD2 shift"], -1)
        self.assertEqual(review["Count GMD2 shift by"], "Saved ion row (Ion TOF)")
        self.assertEqual(review["Ion TOF gate job ID"], gate.id)
        self.assertIsNone(self.jobs.get(job.id))
        self.assertTrue(job.extra["agent_panel"])
        report = Path(job.extra["pairing_report"])
        self.assertEqual(job_access(job).reads, {ion, electron})
        self.assertEqual(job_access(job).writes, {report.parent})

        with self.assertRaises(ValueError):
            self.registry.prepare(self.jobs, "shot_pairing", {**params, "gmd_shift": -1})
        with self.assertRaises(ValueError):
            self.registry.prepare(self.jobs, "shot_pairing", {**params, "gmd_shift_by": "frame_number"})
        direct, _ = self.registry.prepare(self.jobs, "shot_pairing", {"ion": str(ion), "electron": str(electron)})
        self.assertEqual(direct.extra["panel_form"]["gmd_shift_by"], "frame_number")
        gate.owner = "other-account"
        with self.assertRaises(ValueError):
            self.registry.prepare(self.jobs, "shot_pairing", params)

        job.owner = self.account.name
        self.jobs._jobs[job.id] = job
        with self.assertRaises(ValueError):
            self.registry.measure(self.jobs, job.id, {})
        data = {"gmd_shift": -1, "gmd_shift_by": "saved_row", "complete_triples": 8, "timestamp_pairs": 10}
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"summary": data, "timelines": []}), encoding="utf-8")
        job.status = "done"
        evidence = self.registry.measure(self.jobs, job.id, {})
        self.assertEqual(evidence, {"job_id": job.id, "panel": shot_pairing.PANEL_NAME, **data})
        self.assertIn("pairing_report", self.registry.status(self.jobs, job.id)["files"])

    def test_movie_proposal_streams_without_writes_and_reserves_both_export_formats(self):
        raw = self.datasets / "camera"
        raw.mkdir()
        params = {"h5_dir": "/datasets/camera", "n_frames": 3}
        preview, _ = self.registry.prepare(self.jobs, "movie", {**params, "save_movie": False})
        self.assertIn("--preview-stream", preview.cmd)
        self.assertIn(raw.resolve(), job_access(preview).reads)
        self.assertFalse(job_access(preview).writes)
        self.assertTrue(movie._consume_preview_frame(preview, "[preview-png] 3 3 12 8 data"))
        self.assertEqual(preview.extra["preview_frame"]["index"], 3)

        exported, _ = self.registry.prepare(self.jobs, "movie", {**params, "movie_dir": "review"})
        folder = self.workspace / "review"
        self.assertTrue({folder / "camera.mp4", folder / "camera.gif"} <= job_access(exported).writes)
        self.assertIn(Path(exported.extra["frames_dir"]), job_access(exported).writes)
        movie._consume_preview_frame(exported, f"Movie written: {raw / 'camera.gif'}")
        self.assertNotIn("movie_file", exported.extra)
        movie._consume_preview_frame(exported, f"Movie written: {folder / 'camera.gif'}")
        self.assertEqual(Path(exported.extra["movie_file"]), folder / "camera.gif")
        with self.assertRaises(shared.WorkspaceDenied):
            self.registry.prepare(self.jobs, "movie", {**params, "movie_dir": "/datasets/camera"})

    def test_live_preview_inspection_and_reviewed_control_registration(self):
        from vmi_analysis.ion_live import LiveFrame, LivePreview

        self.assertEqual(self.registry.describe("live_tpx3")["action"], "inspect")
        with self.assertRaises(ValueError):
            self.registry.prepare(self.jobs, "live_tpx3", {})
        receiver = LivePreview("tcp://127.0.0.1:5556", np.array([0, 10, 20]))
        self.assertEqual(ion_live._preview_summary(receiver)["status"], "waiting for frames")
        receiver.add(LiveFrame(0, 999, 999, np.array([258, 258]), np.array([12]), 1))
        now = (ion_live.GMD_TIMELINE_SECONDS + 1) * 10**9
        receiver.add(LiveFrame(now, np.nan, 5, np.array([512]), np.array([]), 0))
        snapshot = ion_live._preview_summary(receiver)
        self.assertEqual(snapshot["detector"]["busiest_pixel"], {"x_px": 2, "y_px": 1, "hits": 2})
        self.assertEqual(snapshot["frames_without_exactly_one_trigger"], 1)
        self.assertEqual(snapshot["tof"]["busiest_bins"], [{"minimum_ns": 10, "maximum_ns": 20, "hits": 1}])
        self.assertIsNone(snapshot["gmd"]["GMD1"]["latest_na"])
        self.assertEqual(snapshot["gmd"]["GMD2"]["mean_na"], 5)
        with self.assertRaisesRegex(ValueError, "Ask Agent"):
            self.registry.prepare(self.jobs, ion_live.CONTROL_OPERATION, {})
        settings = {
            "endpoint": "tcp://127.0.0.1:5556", "minimum_ns": 0, "maximum_ns": 20, "bin_size_ns": 10,
            "gmd": {"GMD1": [None, None, None], "GMD2": [1, 3, 1]},
        }
        address, edges, limits = ion_live._preview_configuration(settings)
        self.assertEqual(address, settings["endpoint"])
        np.testing.assert_array_equal(edges, [0, 10, 20])
        self.assertEqual(limits["GMD2"], (1, 3, 1))
        for change in ({"endpoint": "http://127.0.0.1:5556"}, {"endpoint": None}, {"endpoint": []},
                       {"maximum_ns": 0}, {"bin_size_ns": 0},
                       {"gmd": {"GMD1": [None, None, None]}},
                       {"gmd": settings["gmd"] | {"GMD1": [float("nan"), None, None]}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ion_live._preview_configuration(settings | change)

    def test_live_agent_controls_run_start_reset_and_stop_in_the_originating_tab(self):
        views, buttons = [], {}
        real_button = ui.button

        def button(text="", **kwargs):
            if callback := kwargs.get("on_click"):
                buttons[text] = callback
            return real_button(text, **kwargs)

        client = Client(ui.page("/_test_live_agent_controls"))
        self.addCleanup(client.delete)
        with (client, patch.object(ui, "button", button), patch.object(shared, "workspace_timer"),
              patch.dict(ion_live.os.environ, {"VMI_TPX3_LIVE_ENDPOINT": "tcp://127.0.0.1:5556"}),
              patch.object(ion_live, "find_spec", return_value=object()),
              patch.object(ion_live.LivePreview, "start") as start,
              patch.object(ion_live.LivePreview, "reset", autospec=True,
                           side_effect=ion_live.LivePreview.reset) as reset,
              patch.object(ion_live.LivePreview, "stop") as stop):
            ion_live.build(self.jobs, ask_agent=views.append)
            buttons["Ask Agent to control preview"]()
            start_view = views[-1]
            self.assertEqual(start_view.operation, ion_live.CONTROL_OPERATION)
            with self.assertRaisesRegex(ValueError, "administrator fixes"):
                start_view.bind({"endpoint": "tcp://another-host:5556"})
            draft = start_view.bind({"maximum_ns": 50, "bin_size_ns": 5,
                                     "gmd": {"GMD1": [None, None, None], "GMD2": [1, 3, 1]}})
            self.assertEqual(draft["action"], "start")
            approve = AsyncMock()
            start_view.render_review(None, draft, approve, Mock())
            asyncio.run(buttons["Approve preview control"]())
            approve.assert_awaited_once()
            draft = start_view.bind(draft | approve.call_args.args[0])
            outcome = asyncio.run(start_view.run_interactive(draft))
            self.assertEqual(outcome["preview"]["status"], "waiting for frames")
            self.assertEqual(outcome["preview"]["tof"]["bins"], 10)
            self.assertEqual(self.account.settings["ion_live.tof_max"], 50)
            self.assertEqual(self.account.settings["ion_live.tof_bin_width"], 5)
            self.assertEqual(self.account.settings["ion_live.gmd2_bin_width"], 1)
            start.assert_called_once_with()

            buttons["Ask Agent to control preview"]()
            reset_view = views[-1]
            with self.assertRaisesRegex(ValueError, "settings shown"):
                reset_view.bind({"action": "reset", "gmd": None})
            reset_draft = reset_view.bind({"action": "reset"})
            approve = AsyncMock()
            reset_view.render_review(None, reset_draft, approve, Mock())
            asyncio.run(buttons["Approve preview control"]())
            approve.assert_awaited_once_with({"action": "reset"})
            self.assertEqual(asyncio.run(reset_view.run_interactive(reset_draft))["action"], "reset")
            self.assertEqual(reset.call_count, 2)

            buttons["Ask Agent to control preview"]()
            stop_view = views[-1]
            stop_draft = stop_view.bind({"action": "stop"})
            self.assertEqual(asyncio.run(stop_view.run_interactive(stop_draft))["preview"]["status"], "stopped")
            stop.assert_called_once_with()
            buttons["Ask Agent to control preview"]()
            self.assertEqual(views[-1].bind({}), draft)
            with self.assertRaisesRegex(ValueError, "preview changed"):
                reset_view.bind({})

    def test_run_measurement_reads_owned_histogram_and_saved_gaussian_fit(self):
        histogram = self.workspace / "histogram.npz"
        np.savez(histogram, edges=np.array([10490, 10495, 10500, 10505, 10510]),
                 pixels=np.array([1, 3, 8, 2]), clusters=np.array([0, 2, 3, 0]), selected_triggers=12)
        fit_data = self.workspace / "fit.npz"
        row = {"center": 10501.25, "fwhm": 12.3, "bound": False, "counts": 28, "yield_per_trigger": 28 / 12}
        np.savez(fit_data, pixels_peaks=json.dumps([row]))
        spectrum = Job(ion_tof.FILTER_JOB_NAME, status="done", owner=self.account.name,
                       extra={"histogram": str(histogram)})
        fit = Job(ion_tof.FIT_JOB_NAME, status="done", owner=self.account.name, extra={"peak_result": str(fit_data)})
        params = {"region_ns": [10498, 10506]}
        with self.jobs._lock:
            self.jobs._jobs.update({spectrum.id: spectrum, fit.id: fit})
        with self.assertRaisesRegex(ValueError, "available TOF trace"):
            self.registry.measure(self.jobs, spectrum.id, params)
        result = self.registry.measure(self.jobs, spectrum.id, params | {"source": "pixels"})
        self.assertEqual(result["strongest_bin"], {
            "center_ns": 10502.5, "edges_ns": [10500, 10505], "counts": 8, "bins_tied_for_maximum": 1,
        })
        self.assertEqual(result["selected_triggers"], 12)
        self.assertEqual(self.registry.measure(self.jobs, fit.id, params)["peaks"], [row])
        np.savez(histogram, edges=np.array([10490, 10495, 10500, 10505, 10510]),
                 pixels=np.array([0., .2, .75, .4]), selected_triggers=12, gmd2_reference_na=3.)
        weighted = self.registry.measure(self.jobs, spectrum.id, params)
        self.assertEqual(weighted["strongest_bin"]["counts"], .75)
        self.assertEqual(weighted["gmd2_reference_na"], 3.)
        with patch.object(shared, "current_account", return_value=SimpleNamespace(name="other")):
            with self.assertRaisesRegex(ValueError, "in your workspace"):
                self.registry.measure(self.jobs, spectrum.id, params)

    def test_pes_measurement_reads_owned_uniform_bins_and_reports_coverage(self):
        path = self.workspace / "pes.npz"
        x = np.array([1., 4., 9.])
        save_plot_data(path, {"alpha": 0.5, "beta_order": 4,
                              "images": [{"path": "first.npy"}, {"path": "second.npy"}]},
                       x_0=x, y_0=[2., 4., 9.], beta_x_0=x,
                       moments_0=[[1., 2., 7.], [0., 0., 10.], [1., 1., np.nan]],
                       x_1=x[1:], y_1=[8., 8.], beta_x_1=x[1:],
                       moments_1=[[0., 0.], [1., 1.], [1., 1.]])
        job = Job(pes.JOB_NAME, status="done", owner=self.account.name, extra={"pes_spectra": str(path)})
        with self.jobs._lock:
            self.jobs._jobs[job.id] = job
        self.assertEqual(self.registry.measurement_context(job)["operation"], "pes")
        self.assertIn("bin_width", self.registry.describe("pes")["measurements"])
        params = {"coordinate": 4, "bin_width": 3, "unit": "eV"}
        with self.assertRaisesRegex(ValueError, "2. second.npy"):
            self.registry.measure(self.jobs, job.id, params)
        params["spectrum"] = 1
        measured = self.registry.measure(self.jobs, job.id, params)
        self.assertEqual(measured["spectrum"], "1. first.npy")
        self.assertEqual(measured["unit"], "eV")
        self.assertEqual(measured["bin_edges"], [4., 7.])
        self.assertEqual(measured["bin_center"], 5.5)
        self.assertEqual(measured["integrated_yield"], 16.5)
        self.assertEqual(measured["bin_average_intensity"], 5.5)
        self.assertAlmostEqual(measured["beta"]["beta_2"], 6 / 7)
        self.assertIsNone(measured["beta"]["beta_4"])

        partial = self.registry.measure(self.jobs, job.id, params | {"coordinate": 10})
        self.assertEqual(partial["bin_edges"], [7., 10.])
        self.assertEqual(partial["measured_interval"], [7., 9.])
        self.assertAlmostEqual(partial["bin_average_intensity"], 16 / 3)
        uncovered = self.registry.measure(self.jobs, job.id, params | {"coordinate": 2, "spectrum": 2})
        self.assertIsNone(uncovered["measured_interval"])
        self.assertIsNone(uncovered["bin_average_intensity"])
        second = self.registry.measure(self.jobs, job.id, params | {"spectrum": 2})
        self.assertIsNone(second["beta"]["beta_2"])
        for invalid in ({"coordinate": 11}, {"bin_width": 0}, {"bin_width": 0.0001}, {"unit": "pixel²"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.registry.measure(self.jobs, job.id, params | invalid)
        with patch.object(shared, "current_account", return_value=SimpleNamespace(name="other")):
            with self.assertRaisesRegex(ValueError, "in your workspace"):
                self.registry.measure(self.jobs, job.id, params)

    def test_pes_measurement_defaults_to_the_panel_grid_and_uses_saved_units(self):
        path = self.workspace / "uncalibrated.npz"
        save_plot_data(path, {"alpha": None, "images": [{"path": "only.npy"}]}, x_0=[1., 9.], y_0=[2., 2.])
        job = Job(pes.JOB_NAME, status="done", owner=self.account.name, extra={"pes_spectra": str(path)})
        with self.jobs._lock:
            self.jobs._jobs[job.id] = job
        measured = self.registry.measure(self.jobs, job.id, {"coordinate": 1})
        self.assertEqual(measured["unit"], "pixel²")
        self.assertEqual(measured["bin_width"], 0.04)
        self.assertEqual(measured["bin_edges"], [1., 1.04])
        self.assertAlmostEqual(measured["bin_average_intensity"], 2.)
        self.assertEqual(measured["beta"], {})

    def test_dark_frame_registration_validates_and_reserves_paths(self):
        raw = self.datasets / "dark"
        raw.mkdir()
        (raw / "RAW-dark.h5").touch()
        description = self.registry.describe()["dark_frame"]
        self.assertEqual(description["panel"], "Dark Frame")
        self.assertEqual(description["parameters"]["method"]["choices"], ["median", "mean"])
        job, summary = self.registry.prepare(self.jobs, "dark_frame", {
            "dark_dir": "/datasets/dark", "frames": 0,
        })
        output = self.workspace / "centroiding"
        self.assertEqual(summary["Dark frame count"], "All frames")
        access = job_access(job)
        self.assertIn(raw.resolve(), access.reads)
        self.assertEqual(access.writes, {(output / name).resolve()
                                        for name in ("dark_median.npy", "dark_median_info.txt")})
        self.assertEqual(self.jobs.jobs(), [])
        for invalid in ({"out_dir": "/datasets/dark"}, {"pattern": "../RAW-*.h5"}):
            with self.assertRaises(shared.WorkspaceDenied):
                self.registry.prepare(self.jobs, "dark_frame", {"dark_dir": "/datasets/dark", **invalid})
        for invalid in ({"frames": 1.5}, {"method": "unknown"}, {"pattern": "missing-*.h5"}):
            with self.assertRaises(ValueError):
                self.registry.prepare(self.jobs, "dark_frame", {"dark_dir": "/datasets/dark", **invalid})

    def test_manual_and_agent_dark_frame_outputs_and_panel_handoff(self):
        raw = self.datasets / "dark"
        raw.mkdir()
        data = np.arange(6 * 8 * 8, dtype=np.uint16).reshape(6, 8, 8)
        for index, frames in enumerate(np.split(data, 2)):
            with h5py.File(raw / f"RAW-{index}.h5", "w") as handle:
                handle["raw/data"] = frames
        target = self.workspace / "centroiding"
        self.addCleanup(self.jobs.shutdown)

        def run_and_read(job):
            self.jobs.submit(job)
            deadline = time.monotonic() + 20
            while job.status in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.04)
            self.assertEqual(job.status, "done", "\n".join(job.log))
            self.assertTrue(any("% |" in line for line in job.log))
            stats = Path(job.extra["info"]).read_text().splitlines()
            return np.load(job.extra["dark_npy"]), [line for line in stats if not line.startswith("computed_seconds=")]

        for method, calculate in (("mean", np.mean), ("median", np.median)):
            with self.subTest(method=method):
                manual = dark.dark_frame_job(raw, method=method, frames=4, out_dir=target)
                prepared, _ = self.registry.prepare(self.jobs, "dark_frame", {
                    "dark_dir": "/datasets/dark", "method": method, "frames": 4,
                    "out_dir": "/workspace/centroiding",
                })
                self.assertEqual(manual.cmd, prepared.cmd)
                manual_frame, manual_info = run_and_read(manual)
                agent_frame, agent_info = run_and_read(prepared)
                np.testing.assert_array_equal(agent_frame, manual_frame)
                np.testing.assert_array_equal(agent_frame, calculate(data[:4], axis=0))
                self.assertEqual(agent_info, manual_info)
                outcome = self.registry.status(self.jobs, prepared.id)
                self.assertEqual(outcome["progress"], 1.0)
                self.assertEqual(outcome["files"], {
                    "dark_npy": f"/workspace/centroiding/dark_{method}.npy",
                    "info": f"/workspace/centroiding/dark_{method}_info.txt",
                })

        views = []
        real_view = dark.JobView

        def track_view(*args, **kwargs):
            view = real_view(*args, **kwargs)
            views.append(view)
            return view

        client = Client(ui.page("/_test_dark_frame_agent_result"))
        self.addCleanup(client.delete)
        with (client, patch.object(dark, "JobView", side_effect=track_view),
              patch.object(shared, "workspace_timer")):
            dark.build(self.jobs)
            views[-1].refresh()
            self.assertIs(views[-1].job, prepared)
            count = next(element for element in client.elements.values()
                         if element._props.get("label") == "Dark frame count (0 = all)")
            self.assertEqual(count.value, 4)
            self.assertTrue(any(str(getattr(element, "text", "")).startswith("Dark frame: ")
                                for element in client.elements.values()))

    def test_agent_dark_frame_can_be_cancelled_while_queued_in_its_panel(self):
        (self.datasets / "RAW-dark.h5").touch()
        manual = dark.dark_frame_job(self.datasets)
        proposal, _ = self.registry.prepare(self.jobs, "dark_frame", {"dark_dir": "/datasets"})
        running, release = Event(), Event()
        self.addCleanup(self.jobs.shutdown)

        def hold_job(*_args, **_kwargs):
            running.set()
            release.wait(5)
            return 0

        with patch.object(self.jobs, "_run_cmd", side_effect=hold_job) as run:
            self.jobs.submit(manual)
            try:
                self.assertTrue(running.wait(5))
                self.jobs.submit(proposal)
                self.assertEqual(self.registry.status(self.jobs, proposal.id)["status"], "queued")
                self.jobs.cancel(proposal.id)
                self.assertEqual(self.registry.status(self.jobs, proposal.id)["status"], "cancelled")
            finally:
                release.set()
        run.assert_called_once()

    def test_dump_proposal_uses_normal_defaults_and_does_not_submit(self):
        (self.datasets / "sample.tpx3").touch()
        job, summary = self.registry.prepare(self.jobs, "tpx3_dump", {
            "input": "/datasets/sample.tpx3", "output": "/workspace/ions.h5",
        })
        self.assertEqual(job.name, ion_luna.JOB_NAME)
        self.assertEqual(job.consume_output, ion_luna.capture_command)
        self.assertIn("--split-acquisitions", job.cmd)
        self.assertIn("--calculate-timewalk-statistics", job.cmd)
        self.assertFalse(any(arg.startswith("--wsl-") for arg in job.cmd))
        self.assertEqual(summary["Collection output"], str(self.workspace / "ions.segments.json"))
        self.assertEqual(self.jobs.jobs(), [])
        with self.assertRaises(shared.WorkspaceDenied):
            self.registry.prepare(self.jobs, "tpx3_dump", {
                "input": "/datasets/sample.tpx3", "output": "/datasets/ions.h5",
            })

    def test_local_windows_dump_uses_the_panel_wsl_settings(self):
        source = self.datasets / "sample.tpx3"
        source.touch()
        executable = "/opt/my luna/bin/tpx3dump"
        settings = {"ion_luna.distribution": " Ubuntu-20.04 ", "ion_luna.executable": executable}
        with (patch.object(shared, "SERVER", None),
              patch.object(shared, "current_account", return_value=None),
              patch.object(shared, "workspace_root", return_value=self.workspace),
              patch.object(shared, "settings_store", return_value=settings),
              patch.object(ion_luna.sys, "platform", "win32")):
            job, summary = self.registry.prepare(self.jobs, "tpx3_dump", {
                "input": str(source), "output": str(self.workspace / "ions.h5"),
            })
        self.assertIn("--wsl-distribution=Ubuntu-20.04", job.cmd)
        self.assertIn(f"--wsl-executable={executable}", job.cmd)
        self.assertEqual(summary["Linux LUNA executable"], executable)

    def test_dump_proposal_records_the_panel_form(self):
        (self.datasets / "sample.tpx3").touch()
        job, _ = self.registry.prepare(self.jobs, "tpx3_dump", {
            "input": "/datasets/sample.tpx3", "output": "/workspace/ions.h5", "prefixed": False,
            "options": {"layout": "quad", "raw-only": True, "ctot-cut": 250},
        })
        form = job.extra["panel_form"]
        self.assertEqual(form["input_mode"], "File")
        self.assertEqual(form["input"], str(self.datasets / "sample.tpx3"))
        self.assertEqual(form["output"], str(self.workspace / "ions.h5"))
        self.assertIs(form["acquisition_prefix"], False)
        self.assertEqual(form["layout"], "quad")
        self.assertIs(form["raw-only"], True)
        self.assertEqual(form["timewalk_file"], "")
        self.assertNotIn("tof-tdc-reference", form)  # absent from a raw-only run

    def test_timewalk_agent_uses_manual_builder_and_reserves_collection_members(self):
        source = self.workspace / "stats.h5"
        source.touch()
        proposed, summary = self.registry.prepare(self.jobs, "tpx3_timewalk", {
            "input": "/workspace/stats.h5", "ctot_cut": 250.0,
        })
        manual = ion_luna.correction_job(source, ctot_cut=250)
        self.assertEqual(proposed.cmd, manual.cmd)
        self.assertEqual(proposed.extra["panel_form"], manual.extra["panel_form"])
        self.assertIn("--apply-timewalk-correction", proposed.cmd)
        self.assertEqual(summary["CTOT cut"], 250)
        self.assertEqual(job_access(proposed).reads, {source})
        self.assertIn(self.workspace / "stats_corrected.h5", job_access(proposed).writes)
        for change in ({"ctot_cut": -1}, {"ctot_cut": 1.5}, {"output": "/datasets/corrected.h5"},
                       {"output": "/workspace/stats.h5"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.registry.prepare(self.jobs, "tpx3_timewalk", {"input": "/workspace/stats.h5"} | change)

        collection = self.workspace / "dump.segments.json"
        data = self.workspace / "hits.h5"
        metadata = self.workspace / "metadata.h5"
        for path in (data, metadata):
            path.touch()
        collection.write_text(json.dumps({"schema": SCHEMA, "segments": [
            {"data": data.name, "metadata": metadata.name},
        ]}), encoding="utf-8")
        corrected, summary = self.registry.prepare(self.jobs, "tpx3_timewalk", {
            "input": "/workspace/dump.segments.json",
        })
        manual = ion_luna.correction_job(collection)
        corrected_collection = self.workspace / "dump.segments_corrected.segments.json"
        self.assertEqual(corrected.cmd, manual.cmd)
        self.assertEqual(corrected.extra["collection"], str(corrected_collection))
        self.assertEqual(summary["Corrected collection"], str(corrected_collection))
        access = job_access(corrected)
        self.assertEqual(access.reads, {collection, data, metadata})
        self.assertTrue({corrected_collection, self.workspace / "dump.segments_corrected_segments"} <= access.writes)
        corrected_collection.touch()
        corrected.status = "done"
        corrected.owner = self.account.name
        self.jobs._jobs[corrected.id] = corrected
        self.assertEqual(self.registry.status(self.jobs, corrected.id)["files"], {
            "collection": "/workspace/dump.segments_corrected.segments.json",
        })
        with self.assertRaises(ValueError):
            self.registry.prepare(self.jobs, "tpx3_timewalk", {
                "input": "/workspace/dump.segments.json", "output": "/workspace/dump.h5",
            })

    def test_timewalk_agent_job_opens_the_correction_form(self):
        source = self.workspace / "stats.h5"
        source.touch()
        job, _ = self.registry.prepare(self.jobs, "tpx3_timewalk", {"input": "/workspace/stats.h5"})
        job.owner = self.account.name
        job.status = "queued"
        self.jobs._jobs[job.id] = job
        client = Client(ui.page("/_test_timewalk_agent_form"))
        self.addCleanup(client.delete)
        with client, patch.object(shared, "workspace_timer"):
            ion_luna.build(self.jobs)
            stage = next(element for element in client.elements.values()
                         if isinstance(element, ui.toggle) and ion_luna.CORRECT in element.options)
            self.assertEqual(stage.value, ion_luna.CORRECT)
            self.assertEqual(self.account.settings["ion_luna.correction_input"], str(source))

    def test_calibration_stage_opens_in_dump_and_stays_out_of_science_handoffs(self):
        raw = self.datasets / "calibration.tpx3"
        _write_prefixed_frame(raw)
        workflow, _ = self.registry.prepare(self.jobs, "tpx3_timewalk_calibration", {
            "recordings": ["/datasets/calibration.tpx3"], "output": "/workspace/master.h5",
        })
        calibration = workflow.stages[0].result
        science_path = self.workspace / "science.h5"
        science_path.touch()
        science = Job(ion_luna.JOB_NAME, status="done", created=0, finished=1, owner=self.account.name,
                      extra={"output": str(science_path)})
        calibration.owner, calibration.status, calibration.finished = self.account.name, "done", 2
        self.jobs._jobs.update({science.id: science, calibration.id: calibration})
        self.assertIs(ion_luna.latest_science_dump(self.jobs), science)
        for operation in ("ion_tof", "ion_momenta"):
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "Choose a science dump"):
                self.registry.prepare(self.jobs, operation, {"dump_job_id": calibration.id})

        buttons = {}
        real_button = ui.button

        def button(label="", **kwargs):
            if callback := kwargs.get("on_click"):
                buttons[label] = callback
            return real_button(label, **kwargs)

        for module, path in ((ion_tof, "/_test_calibration_tof"), (ion_momenta, "/_test_calibration_momenta")):
            client = Client(ui.page(path))
            self.addCleanup(client.delete)
            with client, patch.object(ui, "button", button), patch.object(shared, "workspace_timer"):
                module.build(self.jobs)
                buttons["Use latest dump from TPX3 Dump"]()
                selected = next(element for element in client.elements.values()
                                if element._props.get("label") == "LUNA HDF5 file or acquisition collection")
                self.assertEqual(selected.value, str(science_path))

        client = Client(ui.page("/_test_calibration_dump_form"))
        self.addCleanup(client.delete)
        with (client, patch.object(ui, "button", button), patch.object(shared, "workspace_timer"),
              patch.object(self.jobs, "submit", side_effect=lambda job: job) as submit):
            ion_luna.build(self.jobs)
            stage = next(element for element in client.elements.values()
                         if isinstance(element, ui.toggle) and ion_luna.DUMP in element.options)
            self.assertEqual(list(stage.options), [ion_luna.DUMP, ion_luna.CORRECT])
            self.assertEqual(stage.value, ion_luna.DUMP)
            self.assertEqual(self.account.settings["ion_luna.input"], str(raw))
            self.assertEqual(self.account.settings["ion_luna.output"], str(self.workspace / "master.h5"))
            buttons["Run"]()
            rerun = submit.call_args.args[0]
            self.assertIn("--split-acquisitions", rerun.cmd)
            self.assertIn("--calculate-timewalk-statistics", rerun.cmd)
            self.assertNotIn("--timewalk-calibration", rerun.cmd)

    def test_discovery_exposes_typed_inputs_and_rejects_internal_builder_options(self):
        spectrum = self.registry.describe("ion_tof")
        self.assertEqual(spectrum["parameters"]["bin_size_ns"]["unit"], "ns")
        self.assertEqual(spectrum["outputs"], ["histogram"])
        with self.assertRaisesRegex(ValueError, "listed by describe"):
            self.registry.prepare(self.jobs, "ion_tof", {"input": "missing.h5", "pending_input": True})
        with self.assertRaisesRegex(ValueError, "does not exist"):
            self.registry.prepare(self.jobs, "ion_tof", {"input": "missing.h5"})

    def test_gmd_map_proposal_uses_the_manual_builder_and_preserves_reservations(self):
        camera = self.datasets / "camera"
        camera.mkdir()
        gmd = self.datasets / "current-time-both.txt"
        gmd.touch()
        settings = {"h5_dir": "/datasets/camera", "gmd_path": "/datasets/current-time-both.txt",
                    "h5_pattern": "*RAW-*.h5", "n_files": 2}
        proposed, summary = self.registry.prepare(self.jobs, "gmd_map", settings)
        manual = gmd_map.gmd_map_job(camera, gmd, h5_pattern="*RAW-*.h5", n_files=2)
        output = self.workspace / "gmd_map_all.txt"
        self.assertEqual(proposed.cmd, manual.cmd)
        self.assertEqual(summary["Output path output"], str(output))
        access = job_access(proposed)
        self.assertEqual(access.reads, {camera, gmd})
        self.assertEqual(access.writes, {output})
        self.assertEqual(self.jobs.jobs(), [])
        for invalid, message in (
            ({"h5_pattern": "../*.h5"}, "filename pattern"),
            ({"n_files": 2.5}, "whole file count"),
            ({"output_path": "/datasets/map.txt"}, "read-only"),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, message):
                self.registry.prepare(self.jobs, "gmd_map", settings | invalid)

    def test_accumulate_proposal_uses_the_manual_builder_and_reserves_artifacts(self):
        camera = self.datasets / "camera"
        camera.mkdir()
        dark_frame = self.workspace / "dark.npy"
        dark_frame.touch()
        gmd = self.workspace / "gmd.txt"
        gmd.touch()
        settings = {
            "h5_dir": "/datasets/camera", "output_path": "/workspace/sum.txt",
            "dark_path": "/workspace/dark.npy", "enable_gmd": True, "gmd_map_path": "/workspace/gmd.txt",
            "frame_limit": 3, "simple_sum": True, "max_workers": 2,
        }
        proposed, _ = self.registry.prepare(self.jobs, "accumulate", settings)
        output = self.workspace / "sum.txt"
        manual = accumulate.accumulate_job(camera, output, dark_path=dark_frame, enable_gmd=True,
                                           gmd_map_path=gmd, frame_limit=3, simple_sum=True, max_workers=2)
        self.assertEqual(proposed.extra["panel_form"], manual.extra["panel_form"])
        self.assertEqual(proposed.extra["plot_png"], str(output.with_suffix(".png")))
        self.assertIn("--require-new-output", proposed.cmd)
        self.assertIn("--simple-sum", proposed.cmd)
        self.assertNotIn("--im-threshold", proposed.cmd)
        access = job_access(proposed)
        self.assertEqual(access.reads, {camera, dark_frame, gmd})
        self.assertEqual(access.writes, {output, output.with_suffix(".png"), Path(proposed.extra["live_path"])})
        self.assertEqual(self.jobs.jobs(), [])
        for change, message in (
            ({"enable_gmd": False, "output_path": "/workspace/gmd.png"}, "text file"),
            ({"frame_limit": 1.5}, "whole number"),
            ({"dark_path": "/workspace/missing.npy"}, "existing dark frame"),
            ({"gmd_w_min": 8, "gmd_w_max": 2}, "in increasing order"),
            ({"output_path": "/datasets/other.txt"}, "read-only"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                self.registry.prepare(self.jobs, "accumulate", settings | change)
        output.with_suffix(".png").touch()
        with self.assertRaisesRegex(ValueError, "PNG already exists"):
            self.registry.prepare(self.jobs, "accumulate", settings)
        reused, _ = self.registry.prepare(self.jobs, "accumulate", settings | {"reuse_existing": True})
        self.assertNotIn("--require-new-output", reused.cmd)

    def test_centroiding_approval_uses_manual_snapshot_and_mode_specific_artifacts(self):
        camera = self.datasets / "camera"
        camera.mkdir()
        output = self.workspace / "run"
        output.mkdir()
        params = {"h5_dir": "/datasets/camera", "output_dir": "/workspace/run",
                  "frame_limit": 3, "enable_parallel": False, "enable_abel": False,
                  "min_net_gradient": 30, "fitting_method": "lq"}
        proposed, summary = self.registry.prepare(self.jobs, "centroiding", params)
        self.assertEqual(summary["Mode"], "Batch")
        self.assertEqual(proposed.extra["panel_form"]["processing.frame_limit"], 3)
        self.assertIn("--require-new-checkpoint", proposed.cmd)
        self.assertEqual(job_access(proposed).writes, {Path(proposed.extra[key])
                         for key in ("checkpoint", "raw_image", "summary_plot", "summary_data")})
        self.assertEqual(self.jobs.jobs(), [])
        inverted, review = self.registry.prepare(self.jobs, "centroiding", params | {
            "enable_abel": True, "quadrant_ur": False, "quadrant_ll": False, "quadrant_lr": False,
            "symmetry_axis": "both",
        })
        self.assertIn("--quadrants=ul", inverted.cmd)
        self.assertIn("--symmetry-axis=both", inverted.cmd)
        self.assertEqual(inverted.extra["panel_form"]["histogram.quadrant_ul"], True)
        self.assertEqual(review["Abel quadrants"], "ul")
        self.assertEqual(review["Symmetry axis"], "both")
        for invalid, message in (
            ({"checkpoint_file": "../escape.h5"}, "inside the output"),
            ({"enable_dark_subtraction": True}, "precomputed dark"),
            ({"enable_gmd_weighting": True}, "GMD map"),
            ({"frame_limit": 2.5}, "valid numeric value"),
            ({"output_dir": "/datasets/results"}, "read-only"),
            ({"enable_abel": True, "quadrant_ur": False}, "Select a symmetry axis"),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, message):
                self.registry.prepare(self.jobs, "centroiding", params | invalid)

        for name in ("checkpoint", "raw_image", "summary_plot", "summary_data", "abel_image", "spectrum_csv"):
            Path(proposed.extra[name]).touch()
        proposed.owner = self.account.name
        proposed.status = "done"
        self.jobs._jobs[proposed.id] = proposed
        self.assertEqual(tuple(self.registry.status(self.jobs, proposed.id)["files"]),
                         ("checkpoint", "raw_image", "summary_plot", "summary_data"))
        with self.assertRaisesRegex(ValueError, "checkpoint already exists"):
            self.registry.prepare(self.jobs, "centroiding", params)
        reused, _ = self.registry.prepare(self.jobs, "centroiding", params | {"reuse_checkpoint": True})
        self.assertEqual(reused.cmd, proposed.cmd[:-1])

        tuning, summary = self.registry.prepare(self.jobs, "centroiding", params | {"tuning_only": True})
        for name in ("tuning_plot", "tuning_data"):
            Path(tuning.extra[name]).touch()
        tuning.owner = self.account.name
        tuning.status = "done"
        self.jobs._jobs[tuning.id] = tuning
        self.assertEqual(summary["Mode"], "Single-frame tuning")
        self.assertEqual(tuple(self.registry.status(self.jobs, tuning.id)["files"]), ("tuning_plot", "tuning_data"))
        self.assertNotIn("--require-new-checkpoint", tuning.cmd)

    def test_shared_centroiding_admits_standard_jobs_from_stale_snapshots(self):
        camera = self.datasets / "camera"
        camera.mkdir()
        settings = load_settings()
        vmi = settings["vmi_picasso"]
        vmi.update(h5_dir=str(camera), output_dir=str(self.workspace / "run"), picasso_mode="central_recovery")
        vmi["picasso_recovery"].update(recovery_center_x=80, recovery_center_y=80)

        for manual_only in (False, True):
            with (self.subTest(manual_only=manual_only),
                  patch.object(shared.SERVER, "manual_only", manual_only),
                  patch.object(self.jobs, "_schedule_locked") as start):
                job = centroid.centroid_job(settings)
                self.assertIs(self.jobs.submit(job), job)
                start.assert_called_once_with()
                self.assertEqual(job_access(job).reads, {camera})
                self.assertIn("--picasso-mode=standard", job.cmd)

    def test_centroiding_agent_rejects_retired_picasso_recovery_options(self):
        camera = self.datasets / "camera"
        camera.mkdir()
        params = {"h5_dir": "/datasets/camera", "output_dir": "/workspace/run"}
        for field, value in (("picasso_mode", "central_recovery"), ("recovery_profile", "/datasets/flash.h5")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "parameters listed by describe"):
                self.registry.prepare(self.jobs, "centroiding", params | {field: value})
        job, _ = self.registry.prepare(self.jobs, "centroiding", params)
        self.assertIn("--picasso-mode=standard", job.cmd)
        self.assertNotIn("vmi_picasso.picasso_mode", job.extra["panel_form"])
        self.assertEqual(job_access(job).reads, {camera})

    def test_binning_resolves_same_owner_handoffs_and_lists_only_current_bin_files(self):
        checkpoint = self.workspace / "detections.h5"
        gmd = self.datasets / "gmd.txt"
        for path in (checkpoint, gmd):
            path.touch()
        parent = Job("Centroiding", status="done", owner=self.account.name,
                     extra={"checkpoint": str(checkpoint)})
        mapping = Job("GMD map", status="done", owner=self.account.name, extra={"output_path": str(gmd)})
        self.jobs._jobs.update({parent.id: parent, mapping.id: mapping})
        params = {"centroid_job_id": parent.id, "gmd_map_job_id": mapping.id,
                  "output_dir": "/workspace/bins", "thresholds": [1e-8, 2e-8, 3e-8, 4e-8],
                  "weight_mode": "gmd", "gmd_col": 5}
        proposed, _ = self.registry.prepare(self.jobs, "binning", params)
        target = self.workspace / "bins"
        self.assertFalse(target.exists())
        manual = binning.binning_job(checkpoint, gmd, target, thresholds="1e-08,2e-08,3e-08,4e-08",
                                     weight_mode="gmd", gmd_col=5)
        self.assertEqual(proposed.cmd, manual.cmd)
        self.assertEqual(job_access(proposed).reads, {checkpoint, gmd})
        self.assertEqual(job_access(proposed).writes, {Path(proposed.extra[key])
                         for key in proposed.extra["binning_artifacts"]})
        for overrides in ({"thresholds": [2, 1]}, {"thresholds": [1, 1]}, {"thresholds": "1,nan"}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "strictly increasing"):
                self.registry.prepare(self.jobs, "binning", params | overrides)

        target.mkdir()
        for artifact in proposed.extra["binning_artifacts"]:
            Path(proposed.extra[artifact]).touch()
        (target / "vmi_2d_gmd_bin0_minusinf_9.99e-09_w-gmd.npy").touch()
        proposed.owner = self.account.name
        proposed.status = "done"
        self.jobs._jobs[proposed.id] = proposed
        files = self.registry.status(self.jobs, proposed.id)["files"]
        self.assertEqual(len(files), 7)
        self.assertEqual(files["bin_0"], "/workspace/bins/vmi_2d_gmd_bin0_minusinf_1.00e-08_w-gmd.npy")
        mapping.owner = "another-user"
        with self.assertRaisesRegex(ValueError, "your workspace"):
            self.registry.prepare(self.jobs, "binning", params)

    def test_trig_fit_requires_a_panel_view_and_finite_band_limits(self):
        operation = calibration.FIT_OPERATION
        params = {"band": [4, 10, 0, 360], "n_terms": 3, "use_beta": True, "iterative": False}
        self.assertEqual(self.registry.describe(operation)["panel"], "Trig Calibration")
        with self.assertRaisesRegex(ValueError, "Ask Agent"):
            self.registry.prepare(self.jobs, operation, params)
        self.assertEqual(calibration._fit_parameters(params, max_radius=15), params)
        for automatic_save in ({"accept": True}, {"output": "/workspace/extracted.txt"}):
            with self.subTest(automatic_save=automatic_save), self.assertRaisesRegex(ValueError, "fit options"):
                calibration._fit_parameters(params | automatic_save, max_radius=15)
        with self.assertRaisesRegex(ValueError, "inside the loaded"):
            calibration._fit_parameters(params | {"band": [4, 16, 0, 360]}, max_radius=15)
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            calibration._fit_parameters(params | {"band": [4, float("nan"), 0, 360]}, max_radius=15)

    def test_circularize_resolves_handoff_and_reserves_outputs_by_mode(self):
        image = self.workspace / "raw.npy"
        calibration = self.workspace / "extracted.txt"
        reassign = self.datasets / "radial.txt"
        for path in (image, calibration, reassign):
            path.touch()
        source = Job("GMD binning", status="done", owner=self.account.name,
                     extra={"bin_2": str(image)})
        self.jobs._jobs[source.id] = source
        params = {"source_job_id": source.id, "bin_index": 2, "output": "/workspace/corrected.txt",
                  "no_plots": True, "reassign_file": "/datasets/radial.txt"}
        proposed, summary = self.registry.prepare(self.jobs, "circularize", params)
        manual = circularize.circularize_job(calibration, inp=image, out=self.workspace / "corrected.txt",
                                             reassign=reassign, no_plots=True)
        self.assertEqual(proposed.extra["panel_form"], manual.extra["panel_form"])
        self.assertEqual(summary["Center"], "Brightest pixel")
        access = job_access(proposed)
        self.assertEqual(access.reads, {image, calibration, reassign})
        self.assertIn(self.workspace / "circularization/trig_fit_plots/reassignment_map.png", access.writes)
        self.assertNotIn(self.workspace / "circularization/trig_fit_plots", access.writes)
        self.assertNotIn("--center", proposed.cmd)
        self.assertNotIn("--shape", proposed.cmd)
        with self.assertRaisesRegex(ValueError, "points to the input image"):
            self.registry.prepare(self.jobs, "circularize", params | {"output": "/workspace/raw.npy"})
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.registry.prepare(self.jobs, "circularize", params | {"output": "/datasets/corrected.txt"})

        preview, _ = self.registry.prepare(self.jobs, "circularize", {
            "extracted": "/workspace/extracted.txt", "summary_only": True,
        })
        self.assertEqual(job_access(preview).reads, {calibration})
        self.assertFalse(job_access(preview).writes)
        self.assertNotIn("output", preview.extra)
        source.owner = "other"
        with self.assertRaisesRegex(ValueError, "your workspace"):
            self.registry.prepare(self.jobs, "circularize", params)

    def test_circularize_checkpoint_is_discoverable_and_returns_both_artifacts(self):
        checkpoint = self.datasets / "localizations.h5"
        pd.DataFrame({"x": [1.5, 1.5], "y": [2.5, 2.5], "frame": [0, 3]}).to_hdf(
            checkpoint, key="localizations", format="table")
        with h5py.File(checkpoint, "r+") as store:
            write_frame_roster(store, [("camera.h5", i) for i in range(4)],
                               [PROCESSED, FAILED, PROCESSED, PROCESSED])
        source = Job("Centroiding", status="done", owner=self.account.name,
                     extra={"checkpoint": str(checkpoint)})
        self.jobs._jobs[source.id] = source
        operation = "circularize_checkpoint"
        description = self.registry.describe()[operation]
        self.assertEqual(description["panel"], "Circularize")
        self.assertEqual(description["outputs"], ["corrected_checkpoint", "counts_output"])
        self.assertNotIn("interp_order", description["parameters"])
        params = {
            "source_job_id": source.id, "shape_y": 6, "shape_x": 6, "center_x": 2, "center_y": 2,
            "coordinate_correction": "none",
            "corrected_checkpoint": "/workspace/corrected.h5", "counts_output": "/workspace/counts.npy",
        }
        with self.assertRaisesRegex(ValueError, "Missing center_x"):
            self.registry.prepare(self.jobs, operation, {key: value for key, value in params.items()
                                                         if key != "center_x"})
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.registry.prepare(self.jobs, operation, params | {"counts_output": "/datasets/counts.npy"})
        job, summary = self.registry.prepare(self.jobs, operation, params)
        self.assertIsNone(self.jobs.get(job.id))
        self.assertEqual(summary["Center (X, Y)"], [2, 2])
        self.assertEqual(summary["Mode"], "Keep measured coordinates")
        self.assertEqual(job_access(job).reads, {checkpoint})
        preview = Path(job.extra["polar_preview"])
        self.assertEqual(job_access(job).writes,
                         {self.workspace / "corrected.h5", self.workspace / "counts.npy", preview})
        explicit, _ = self.registry.prepare(self.jobs, operation, {
            **{key: value for key, value in params.items() if key != "source_job_id"},
            "input": "/datasets/localizations.h5",
        })
        self.assertEqual(explicit.cmd[:-2], job.cmd[:-2])
        with patch.object(shared, "current_account", return_value=SimpleNamespace(name="other")):
            with self.assertRaisesRegex(ValueError, "your workspace"):
                self.registry.prepare(self.jobs, operation, params)

        self.addCleanup(self.jobs.shutdown)
        self.jobs.submit(job)
        deadline = time.monotonic() + 20
        while job.status in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.04)
        self.assertEqual(job.status, "done", "\n".join(job.log))
        self.assertEqual(self.registry.status(self.jobs, job.id)["files"], {
            "corrected_checkpoint": "/workspace/corrected.h5", "counts_output": "/workspace/counts.npy",
        })
        self.assertEqual(adopt_agent_form(job, "circularize")["inp"], str(checkpoint))
        with h5py.File(self.workspace / "corrected.h5") as store:
            np.testing.assert_array_equal(store["events/shot_id"][:], [0, 3])
            np.testing.assert_array_equal(store["shots/id"][:], [0, 2, 3])
        counts = np.load(self.workspace / "counts.npy")
        self.assertEqual(counts.dtype, np.int64)
        self.assertEqual(counts[2, 1], 2)
        self.assertEqual(counts.sum(), 2)
        with np.load(preview) as polar:
            self.assertEqual(set(polar.files), {"raw", "dr"})

        client = Client(ui.page("/_test_circularize_checkpoint_polar"))
        self.addCleanup(client.delete)
        with (client, patch.object(shared, "workspace_timer"),
              patch.object(circularize, "set_polar_view", wraps=circularize.set_polar_view) as displayed,
              patch.object(circularize, "set_polar_source", wraps=circularize.set_polar_source) as rendered):
            circularize.build(self.jobs)
            displayed.assert_called_once()
            self.assertTrue(displayed.call_args.args[0].visible)
            rendered.assert_called_once()

    def test_pes_agent_generation_and_contextual_fit_use_resolved_spectra(self):
        first = self.workspace / "vmi.npy"
        second = self.datasets / "other.txt"
        first.touch()
        second.touch()
        source = Job("Circularize", status="done", owner=self.account.name, extra={"output": str(second)})
        self.jobs._jobs[source.id] = source
        params = {"images": ["/workspace/vmi.npy"], "source_job_id": source.id,
                  "geometry": {"center": [4, 5], "angle": 90},
                  "image_geometry": {"/datasets/other.txt": {"center": None, "resolution": 2}},
                  "alpha": .002, "beta_order": 4}
        proposed, _ = self.registry.prepare(self.jobs, "pes", params)
        override = {"center": None, "angle": 90, "resolution": 2}
        key = str(pes.canonical_path(second))
        manual = pes.spectra_job([first, second], pes.Geometry((4, 5), 90), {key: override},
                                 alpha=.002, beta_order=4)
        self.assertEqual(proposed.cmd[:-1], manual.cmd[:-1])
        self.assertEqual(job_access(proposed).reads, {first, second})
        self.assertEqual(json.loads(proposed.extra["panel_form"]["image_geometry"]), {key: override})
        with self.assertRaisesRegex(ValueError, "symmetry axis"):
            self.registry.prepare(self.jobs, "pes", params | {"quadrants": ["ur"]})
        source.owner = "other"
        with self.assertRaisesRegex(ValueError, "your workspace"):
            self.registry.prepare(self.jobs, "pes", params)

        settings = {"targets": ["first"], "region": [1, 3], "baseline": "None", "peaks": [],
                    "auto_profile": "Gaussian"}
        with self.assertRaisesRegex(ValueError, "Ask Agent"):
            self.registry.prepare(self.jobs, pes.FIT_OPERATION, settings)
        self.assertEqual(pes._fit_settings(settings, {"first": None}), settings)
        with self.assertRaisesRegex(ValueError, "displayed spectra"):
            pes._fit_settings(settings | {"targets": ["missing"]}, {"first": None})

    def test_ion_pipeline_proposal_uses_manual_builder_and_workspace_paths(self):
        scan = self.datasets / "scan"
        point = scan / "Tr200p8_ion"
        point.mkdir(parents=True)
        params = {
            "input": "/datasets/scan", "output": "/workspace/ion-results",
            "source": "clusters", "fit_tof": "ungated", "gmd_shift": -2, "weight_by_gmd2": True,
            "peaks": [{"name": " A ", "low": 10150, "high": 11050, "center": 10545},
                      {"name": "B", "low": 8800, "high": 9600, "center": 9155}],
        }
        description = self.registry.describe("ion_pipeline")
        self.assertEqual(description["parameters"]["gmd_shift"]["default"], -1)
        self.assertNotIn("wsl_executable", description["parameters"])
        self.assertNotIn("ion_pipeline_fallback", self.registry.describe())
        self.account.settings["ion_pipeline.wsl_executable"] = "tpx3dump-custom"
        proposed, summary = self.registry.prepare(self.jobs, "ion_pipeline", params)
        manual = ion_pipeline.pipeline_job(scan, self.workspace / "ion-results", params)
        self.assertEqual(proposed.extra["settings"], manual.extra["settings"])
        self.assertEqual(proposed.extra["settings"]["wsl_executable"], "")
        self.assertEqual(proposed.extra["panel_form"]["gate"], True)
        self.assertTrue(proposed.extra["panel_form"]["weight_by_gmd2"])
        self.assertEqual(summary["Ratio CSV peak pair"], ["A", "B"])
        self.assertEqual(proposed.reads, [str(point)])
        self.assertEqual(self.jobs.jobs(), [])
        access = job_access(proposed)
        self.assertIn(point, access.reads)
        self.assertIn(Path(proposed.extra["output"]), access.writes)
        for change, message in (
            ({"output": "/datasets/output"}, "read-only"),
            ({"fit_bins": True}, "finite numeric"),
            ({"gate_gmd": False}, "enabled GMD2 gate"),
            ({"disable_clustering": True}, "Enable clustering"),
            ({"wsl_executable": "custom"}, "listed by describe"),
            ({"peaks": [params["peaks"][0]] * 2}, "distinct name"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                self.registry.prepare(self.jobs, "ion_pipeline", {**params, **change})

    def test_ion_momenta_reuses_dump_input_and_manual_builder(self):
        collection = self.workspace / "dump.segments.json"
        source = self.workspace / "hits.h5"
        metadata = self.workspace / "metadata.h5"
        for path in (source, metadata):
            path.touch()
        collection.write_text(json.dumps({"schema": SCHEMA, "segments": [
            {"data": source.name, "metadata": metadata.name},
        ]}), encoding="utf-8")
        dump = Job(ion_luna.JOB_NAME, status="done", owner=self.account.name,
                   extra={"collection": str(collection), "output": str(self.workspace / "dump.h5")})
        self.jobs._jobs[dump.id] = dump
        params = {"dump_job_id": dump.id, "source": "both", "bin_size_ns": 5,
                  "minimum_ns": 8900, "maximum_ns": 11000}
        agent_job, summary = self.registry.prepare(self.jobs, "ion_momenta", params)
        manual = ion_momenta.positions_job(collection, source="both", width=5, low=8900, high=11000)
        self.assertEqual(agent_job.cmd[:6] + agent_job.cmd[7:], manual.cmd[:6] + manual.cmd[7:])
        self.assertEqual(agent_job.extra["panel_form"], manual.extra["panel_form"])
        self.assertEqual(summary["Count"], "Both")
        self.assertIn(collection, job_access(agent_job).reads)
        self.assertIn(source, job_access(agent_job).reads)
        self.assertIn(Path(agent_job.extra["histogram"]), job_access(agent_job).writes)
        for invalid in ({"input": "/workspace/dump.segments.json"}, {"bin_size_ns": 0},
                        {"maximum_ns": 8900}, {"source": "unknown"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.registry.prepare(self.jobs, "ion_momenta", params | invalid)
        with patch.object(shared, "current_account", return_value=SimpleNamespace(name="other")):
            with self.assertRaisesRegex(ValueError, "from your workspace"):
                self.registry.prepare(self.jobs, "ion_momenta", params)

    def test_ion_momenta_context_operations_validate_calibration_and_require_panel_views(self):
        for operation in (ion_momenta.GATE_OPERATION, ion_momenta.FIT_OPERATION,
                          ion_momenta.SPECIES_OPERATION, ion_momenta.MOMENTUM_OPERATION):
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "Ask Agent"):
                self.registry.prepare(self.jobs, operation, {})

        def parameters(**changes):
            assignment = {"formula": "Xe", "charge": 2, "source": "pixels",
                          "window_ns": [9000, 9100], "t0_ns": 9050,
                          "coefficients": dict.fromkeys(ion_momenta.MOMENTUM_TERMS, 0) | {"b0": 2, "c0": 3}}
            return {"center_px": [10, 12], "mm_per_pixel": .4,
                    "assignments": [assignment]} | changes

        settings, species = ion_momenta._momentum_parameters(parameters(), ("pixels",), "TDC1Rising")
        self.assertEqual(settings["assignments"][0]["t0_ns"], 9050)
        self.assertEqual(species[0].t0_ns, 9050)
        self.assertEqual(species[0].coefficients, parameters()["assignments"][0]["coefficients"])
        partial = parameters()
        partial["assignments"][0]["coefficients"].pop("c0")
        draft, _ = ion_momenta._momentum_parameters(partial, ("pixels",), "TDC1Rising", draft=True)
        self.assertIsNone(draft["assignments"][0]["coefficients"]["c0"])
        with self.assertRaisesRegex(ValueError, "Enter c0"):
            ion_momenta._momentum_parameters(partial, ("pixels",), "TDC1Rising")
        for change in ({"model": "unknown"}, {"center_px": [0, float("nan")]}, {"mm_per_pixel": 0},
                       {"assignments": []}, {"assignments": [{"source": "pixels"}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ion_momenta._momentum_parameters(parameters(**change), ("pixels",), "TDC1Rising")
        for field, value in (("mass_u", 0), ("source", "clusters"), ("charge", 0), ("pz_scale", 1),
                             ("t0_ns", None), ("coefficients", {"b0": float("nan")}),
                             ("coefficients", {"z_constant": 2})):
            changed = parameters()
            changed["assignments"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                ion_momenta._momentum_parameters(changed, ("pixels",), "TDC1Rising")

    def test_ion_momenta_restores_calibration_after_refitting_and_switching_source(self):
        client = Client(ui.page("/_test_ion_momenta_calibration_settings"))
        self.addCleanup(client.delete)
        assignment = {"formula": "Ar", "charge": 1, "source": "pixels", "trigger_reference": "TDC1Rising",
                      "window_ns": [400, 600]}
        result = {"pixels": np.zeros(1), "clusters": np.zeros(1)}
        buttons = {}
        real_button = ui.button

        def button(text="", **kwargs):
            if callback := kwargs.get("on_click"):
                buttons[text] = callback
            return real_button(text, **kwargs)

        def field(label):
            return [element for element in client.elements.values() if element._props.get("label") == label][-1]

        def open_result():
            job = Job(ion_momenta.JOB_NAME, extra={"reference": assignment["trigger_reference"]})
            ion_momenta._momentum_controls(job, self.jobs, result, SimpleNamespace(value=""), lambda: [assignment])
            buttons["Use current assignments"]()

        with client, patch.object(ui, "button", button):
            open_result()
            x_label = "Detector center X (px, required)"
            scale_label = "Detector scale (mm/px, required)"
            t0_label = "Zero-momentum TOF t₀ (ns, required)"
            coefficient_label = "b0 · Δt"
            field(x_label).value = 80
            field(scale_label).value = .25
            field(coefficient_label).value = -2.5
            field("c5 · Δt³").value = 0
            field(t0_label).value = 501

            assignment["window_ns"] = [450, 640]
            buttons["Use current assignments"]()
            self.assertEqual(field(coefficient_label).value, -2.5)
            self.assertEqual(field("c5 · Δt³").value, 0)
            self.assertEqual(field(t0_label).value, 501)

            assignment["source"] = "clusters"
            open_result()
            self.assertEqual(field(x_label).value, 80)
            self.assertEqual(field(scale_label).value, .25)
            self.assertEqual(field(coefficient_label).value, -2.5)
            self.assertIsNone(field(t0_label).value)
            field(t0_label).value = 506

            assignment["source"] = "pixels"
            buttons["Use current assignments"]()
            self.assertEqual(field(t0_label).value, 501)
            assignment["t0_ns"] = 503
            buttons["Use current assignments"]()
            self.assertEqual(field(t0_label).value, 503)
            del assignment["t0_ns"]
            open_result()
            self.assertEqual(field(t0_label).value, 503)

            assignment["trigger_reference"] = "TDC2Rising"
            open_result()
            self.assertIsNone(field(t0_label).value)
            self.assertEqual(field(coefficient_label).value, -2.5)
            assignment["charge"] = 2
            buttons["Use current assignments"]()
            self.assertIsNone(field(coefficient_label).value)

    def test_ion_momenta_agent_runs_gate_fit_species_and_reconstruction_in_one_view(self):
        source = self.workspace / "hits.h5"
        source.touch()
        histogram = self.workspace / "positions.npz"
        np.savez(histogram, triggers=np.array(2), edges=np.array([0., 10., 20.]),
                 pixels=np.array([1, 2]), pixels_image=np.array([[1, 0], [0, 1]]),
                 pixels_unmatched=np.array(0), pixels_outside=np.array(0), pixels_invalid_positions=np.array(0),
                 trigger_times=np.array([0, 100], dtype=np.uint64), segment_offsets=np.array([0, 2]))
        job = Job(ion_momenta.JOB_NAME, status="done", owner=self.account.name,
                  extra={"histogram": str(histogram), "source_file": str(source),
                         "reference": ion_momenta.DEFAULT_REFERENCE, "input_name": source.name, "bin_size_ns": 10})
        species_file = SimpleNamespace(value=str(self.workspace / "agent-species.json"))
        views, buttons = [], {}
        real_button = ui.button

        def button(text="", **kwargs):
            if callback := kwargs.get("on_click"):
                buttons[text] = callback
            return real_button(text, **kwargs)

        client = Client(ui.page("/_test_ion_momenta_agent_workflow"))
        self.addCleanup(client.delete)
        model = (np.array([5., 15.]), np.array([2., 1.]), np.zeros(2), None, np.array([.1, -.1]),
                 [{"center": 10., "fwhm": 4., "gaussian_fwhm": 4., "lorentzian_fwhm": 0.,
                   "area": 10., "bound": False}])
        momentum_result = ([np.array([-1., 0., 1.])], np.ones((1, 3, 2, 2), dtype=np.int64), np.array([4]))
        with (client, patch.object(ui, "button", button), patch.object(ui, "notify"),
              patch.object(ion_momenta, "gated_preview", return_value=np.array([2, 1])),
              patch.object(ion_momenta, "fit_peaks", return_value=model),
              patch.object(ion_momenta, "momentum_projections", return_value=momentum_result)):
            ion_momenta._results(job, self.jobs, species_file, ask_agent=views.append)
            buttons["Ask Agent about X/Y gate"]()
            gate = views[-1]
            self.assertEqual(gate.operation, ion_momenta.GATE_OPERATION)
            x_min = next(element for element in client.elements.values() if element._props.get("label") == "X min (px)")
            gate_draft = gate.bind({"bounds": [0, 1, 0, 1]})
            gate.render_review(None, gate_draft, Mock(), Mock())
            self.assertEqual(asyncio.run(gate.run_interactive(gate_draft))["arrivals"], 3)
            self.assertEqual(x_min.value, 0)
            with self.assertRaisesRegex(ValueError, "gate changed"):
                gate.bind({})

            buttons["Ask Agent about fit"]()
            fit = views[-1]
            fit_draft = fit.bind({"region": [0, 20]})
            fit.render_review(None, fit_draft, Mock(), Mock())
            fitted = asyncio.run(fit.run_interactive(fit_draft))
            self.assertEqual(fitted["peaks"][0]["center_ns"], 10)
            formula = next(element for element in client.elements.values()
                           if element._props.get("label") == "Chemical formula")
            formula.value = "Xe"

            buttons["Ask Agent about species"]()
            assignment = views[-1]
            assignment_draft = assignment.bind({"output": "/workspace/agent-species.json"})
            approve = AsyncMock()
            assignment.render_review(None, assignment_draft, approve, Mock())
            charge = [element for element in client.elements.values() if element._props.get("label") == "Charge (e)"][-1]
            charge.value = 2.5
            asyncio.run(buttons["Approve and append assignment"]())
            approve.assert_not_awaited()
            charge.value = -2.0
            asyncio.run(buttons["Approve and append assignment"]())
            approve.assert_awaited_once()
            assignment_draft = assignment.bind(assignment_draft | approve.call_args.args[0])
            saved = asyncio.run(assignment.run_interactive(assignment_draft))
            self.assertEqual(saved["status"], "done")
            document = json.loads((self.workspace / "agent-species.json").read_text(encoding="utf-8"))
            self.assertEqual(document["schema"], ion_momenta.SPECIES_SCHEMA)
            self.assertEqual(document["species"][0]["formula"], "Xe")
            self.assertEqual(document["species"][0]["charge"], -2)
            self.assertIs(type(document["species"][0]["charge"]), int)
            self.assertIsNone(document["species"][0]["t0_ns"])

            self.assertEqual(asyncio.run(buttons["Plot momenta"]())["status"], "failed")
            buttons["Ask Agent about reconstruction"]()
            reconstruction = views[-1]
            reconstruction_draft = reconstruction.bind({})
            self.assertEqual(reconstruction_draft["center_px"], [None, None])
            self.assertIsNone(reconstruction_draft["assignments"][0]["t0_ns"])
            approve = AsyncMock()
            reconstruction.render_review(None, reconstruction_draft, approve, Mock())
            asyncio.run(buttons["Approve momentum reconstruction"]())
            approve.assert_not_awaited()
            for label, value in (("Detector center X (px, required)", 0), ("Detector center Y (px, required)", 1),
                                 ("Detector scale (mm/px, required)", .4),
                                 ("Zero-momentum TOF t₀ (ns, required)", 11.0)):
                field = [element for element in client.elements.values() if element._props.get("label") == label][-1]
                field.value = value
            asyncio.run(buttons["Approve momentum reconstruction"]())
            approve.assert_not_awaited()
            for key in ion_momenta.MOMENTUM_TERMS:
                field = [element for element in client.elements.values()
                         if element._props.get("label", "").startswith(f"{key} · ")][-1]
                field.value = {"b7": .25, "c0": 2}.get(key, 0)
            asyncio.run(buttons["Approve momentum reconstruction"]())
            approve.assert_awaited_once()
            accepted = reconstruction.bind(reconstruction_draft | approve.call_args.args[0])
            result = asyncio.run(reconstruction.run_interactive(accepted))
            self.assertEqual(result["status"], "done")
            self.assertEqual(result["results"][0]["formula"], "Xe")
            self.assertEqual(result["results"][0]["t0_ns"], 11.0)
            self.assertEqual(result["settings"]["assignments"][0]["coefficients"]["b7"], .25)
            self.assertEqual(result["settings"]["assignments"][0]["coefficients"]["c0"], 2)
            self.assertEqual(asyncio.run(buttons["Plot momenta"]())["settings"], result["settings"])

            buttons["Ask Agent about X/Y gate"]()
            clear_gate = views[-1]
            self.assertIsNone(asyncio.run(clear_gate.run_interactive(clear_gate.bind({"bounds": None})))["bounds"])
            self.assertIsNone(x_min.value)

    def test_folder_dump_proposal_marks_the_folder_input_mode(self):
        self.datasets.joinpath("frames").mkdir()
        job, _ = self.registry.prepare(self.jobs, "tpx3_dump", {
            "input": "/datasets/frames", "output": "/workspace/ions.h5",
        })
        self.assertEqual(job.extra["panel_form"]["input_mode"], "Folder")

    def test_spectrum_proposal_records_the_panel_form(self):
        output = self.workspace / "ions.h5"
        output.touch()
        dump = Job(ion_luna.JOB_NAME, status="done", owner=self.account.name, extra={"output": str(output)})
        self.jobs._jobs[dump.id] = dump
        job, _ = self.registry.prepare(self.jobs, "ion_tof", {
            "dump_job_id": dump.id, "source": "both", "reference": "TDC2Falling",
            "bin_size_ns": 10, "minimum_ns": 5, "maximum_ns": 20000,
        })
        self.assertEqual(job.extra["panel_form"], {
            "input": str(output), "source": "both", "reference": "TDC2Falling",
            "bin_size_ns": 10.0, "minimum": 5.0, "maximum": 20000, "metadata": "",
        })

    def test_adoption_replaces_old_inputs_once_and_respects_later_edits(self):
        saved = {"ion_tof.metadata": "old-metadata.h5", "ion_tof.bin_size_ns": 5}
        job = Job(ion_tof.JOB_NAME, extra={"agent_panel": True,
                                          "panel_form": {"metadata": "", "bin_size_ns": 10}})
        with patch.object(shared, "settings_store", return_value=saved):
            self.assertEqual(adopt_agent_form(job, "ion_tof"), {"metadata": "", "bin_size_ns": 10})
            self.assertEqual(saved["ion_tof.metadata"], "")
            saved["ion_tof.metadata"] = "new-metadata.h5"
            saved["ion_tof.bin_size_ns"] = 20
            self.assertEqual(adopt_agent_form(job, "ion_tof"),
                             {"metadata": "new-metadata.h5", "bin_size_ns": 20})
            self.assertEqual(job.extra["panel_form"], {"metadata": "", "bin_size_ns": 10})

    def test_handoff_keeps_acquisition_metadata_and_owner_scope(self):
        output, metadata = self.workspace / "ions.h5", self.workspace / "meta.h5"
        for path in (output, metadata):
            path.touch()
        dump = Job(ion_luna.JOB_NAME, status="done", owner=self.account.name,
                   extra={"output": str(output), "metadata": str(metadata)})
        self.jobs._jobs[dump.id] = dump
        spectrum, options = self.registry.prepare(self.jobs, "ion_tof", {"dump_job_id": dump.id})
        self.assertEqual(options["LUNA input"], str(output))
        self.assertEqual(spectrum.extra["metadata"], str(metadata))
        self.assertEqual(self.registry.status(self.jobs, dump.id)["files"]["output"], "/workspace/ions.h5")
        spectrum.status = "done"
        spectrum.owner = self.account.name
        self.jobs._jobs[spectrum.id] = spectrum
        gate, options = self.registry.prepare(self.jobs, "ion_tof_gate", {
            "tof_job_id": spectrum.id, "gmd_min_na": 2, "gmd_max_na": 8, "shift": -1,
        })
        self.assertEqual(options["Alignment shift d (frames)"], -1)
        self.assertEqual(gate.extra["metadata"], str(metadata))
        self.assertNotIn("--weight-by-gmd2", gate.cmd)
        weighted_gate, weighted_options = self.registry.prepare(self.jobs, "ion_tof_gate", {
            "tof_job_id": spectrum.id, "gmd_min_na": 2, "gmd_max_na": 8, "shift": -1, "weight_by_gmd2": True,
        })
        self.assertIn("--weight-by-gmd2", weighted_gate.cmd)
        self.assertEqual(weighted_options["Weight by GMD2"], "Yes")
        gate.status = "done"
        gate.owner = self.account.name
        self.jobs._jobs[gate.id] = gate
        fit, options = self.registry.prepare(self.jobs, "ion_tof_fit", {
            "gate_job_id": gate.id, "region_ns": [9000, 9800], "peaks_ns": [[9400, 30]],
            "unfiltered": True,
        })
        self.assertEqual(fit.name, ion_tof.UNFILTERED_FIT_JOB_NAME)
        self.assertEqual(fit.extra["filtered_id"], gate.id)
        self.assertEqual(options["Counting and normalization"], "GMD2-gated")
        dump.owner = "another_user"
        with self.assertRaisesRegex(ValueError, "your workspace"):
            self.registry.status(self.jobs, dump.id)

    def test_timewalk_workflow_chains_calibration_seeds_and_reserves_target_collections(self):
        for name in ("first", "second", "target"):
            _write_prefixed_frame(self.datasets / f"{name}.tpx3")
        params = {
            "recordings": ["/datasets/first.tpx3", "/datasets/second.tpx3"],
            "output": "/workspace/master.h5",
            "target": {"input": "/datasets/target.tpx3", "dump_output": "/workspace/target.h5"},
            "options": {"ctot-cut": 300},
        }
        workflow, summary = self.registry.prepare(self.jobs, "tpx3_timewalk_calibration", params)
        first, final, target, corrected = workflow.stages
        self.assertNotIn("--timewalk-file", first.cmd)
        self.assertIn("--timewalk-calibration", first.cmd)
        self.assertNotIn("--split-acquisitions", first.cmd)
        self.assertEqual(final.cmd[final.cmd.index("--timewalk-file") + 1], first.result.extra["output"])
        self.assertEqual(target.cmd[target.cmd.index("--timewalk-file") + 1], final.result.extra["output"])
        self.assertEqual(corrected.cmd[corrected.cmd.index("--input") + 1],
                         str(self.workspace / "target.segments.json"))
        self.assertEqual(corrected.cmd[corrected.cmd.index("--ctot-cut") + 1], "300")
        self.assertEqual(summary["Calibration 1"]["output"], str(self.workspace / "master_step_001.h5"))
        access = job_access(workflow)
        self.assertTrue({self.workspace / name for name in (
            "master.h5", "master_step_001.h5", "master_metadata.h5", "target.segments.json", "target_segments",
            "target_corrected.segments.json", "target_corrected_segments",
        )} <= access.writes)
        self.assertEqual(self.jobs.jobs(), [])
        for change, error in (
            ({"recordings": ["/datasets", "/datasets/first.tpx3"]}, "more than once"),
            ({"target": params["target"] | {"input": "/datasets/first.tpx3"}}, "more than once"),
            ({"options": {"disable-clustering": True}}, "requires clustering"),
            ({"target": params["target"] | {"dump_output": "/workspace/master.h5"}}, "different output"),
            ({"target": params["target"] | {"output": "/workspace/master_step_001.h5"}}, "distinct output"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                self.registry.prepare(self.jobs, "tpx3_timewalk_calibration", params | change)

        def finish_stage(_job, _cmd, _cwd, *, prefix, stage_result):
            path = stage_result.extra.get("collection", stage_result.extra["output"])
            if stage_result is target.result:
                path = str(self.workspace / "target.segments.json")
                stage_result.extra["collection"] = path
            Path(path).touch()
            return 0

        self.addCleanup(self.jobs.shutdown)
        with patch.object(self.jobs, "_run_cmd", side_effect=finish_stage):
            self.jobs.submit(workflow)
            deadline = time.monotonic() + 5
            while workflow.status in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.01)
        outcome = self.registry.status(self.jobs, workflow.id)
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(outcome["files"], {"master_calibration": "/workspace/master.h5"})
        self.assertEqual(outcome["steps"][-1]["files"],
                         {"collection": "/workspace/target_corrected.segments.json"})

        failed, _ = self.registry.prepare(self.jobs, "tpx3_timewalk_calibration",
                                          params | {"output": "/workspace/retry.h5", "prefixed": False})
        with patch.object(self.jobs, "_run_cmd", side_effect=[0, 1]) as run:
            self.jobs.submit(failed)
            deadline = time.monotonic() + 5
            while failed.status in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.01)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(failed.status, "failed")
        self.assertEqual([stage.status for stage in failed.stages], ["done", "failed", "cancelled", "cancelled"])

    @patch("vmi_analysis.gui.panel_probe.panel_command", new=lambda command, *_: command)
    def test_timewalk_workflow_can_extend_a_master_without_overwriting_it(self):
        for name in ("first", "second"):
            _write_prefixed_frame(self.datasets / f"{name}.tpx3")
        seed = self.workspace / "existing.h5"
        with h5py.File(seed, "w") as file:
            file["TimewalkMatrix"] = np.ones((1, 7))
        params = {
            "recordings": ["/datasets/first.tpx3", "/datasets/second.tpx3"],
            "seed": "/workspace/existing.h5",
            "output": "/workspace/extended.h5",
        }
        operation = "tpx3_timewalk_calibration"
        job, summary = self.registry.prepare(self.jobs, operation, params)
        first, final = job.stages
        self.assertEqual(first.cmd[first.cmd.index("--timewalk-file") + 1], str(seed))
        self.assertEqual(summary["Calibration 1"]["seed"], str(seed))
        self.assertEqual(first.result.extra["panel_form"]["timewalk_file"], str(seed))
        self.assertEqual(final.cmd[final.cmd.index("--timewalk-file") + 1], first.result.extra["output"])
        self.assertIn(seed, job_access(job).reads)
        self.assertNotIn(seed, job_access(job).writes)
        self.assertEqual(self.jobs.jobs(), [])

        invalid = self.workspace / "invalid.h5"
        invalid.touch()
        empty = self.workspace / "empty.h5"
        with h5py.File(empty, "w") as file:
            file["TimewalkMatrix"] = np.empty((0, 7))
        sidecar = self.workspace / "extended_step_001_metadata.h5"
        with h5py.File(sidecar, "w") as file:
            file["TimewalkMatrix"] = np.ones((1, 7))
        for change, error in (
            ({"seed": "/workspace/missing.h5"}, "existing timewalk seed"),
            ({"seed": "/workspace/invalid.h5"}, "Could not read"),
            ({"seed": "/workspace/empty.h5"}, "nonempty /TimewalkMatrix"),
            ({"output": "/workspace/existing.h5"}, "preserve the initial timewalk seed"),
            ({"seed": "/workspace/extended_step_001_metadata.h5"}, "preserve the initial timewalk seed"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                self.registry.prepare(self.jobs, operation, params | change)

    def test_timewalk_skill_skips_recordings_with_restarts_and_keeps_the_seed_chain(self):
        for name, clocks in (("first", (100, 200)), ("middle_restart", (100, 50)),
                             ("last_valid", (200, 300)), ("last_restart", (300, 200, 100)),
                             ("target_restart", (100, 50))):
            recording = self.datasets / name
            recording.mkdir()
            for frame, clock in enumerate(clocks, 1):
                _write_prefixed_frame(recording / f"frame_{frame}.tpx3", frame, clock)

        params = {
            "recordings": [f"/datasets/{name}" for name in ("first", "middle_restart", "last_valid", "last_restart")],
            "output": "/workspace/master.h5",
            "skip_segmented": True,
            "target": {"input": "/datasets/target_restart", "dump_output": "/workspace/target.h5"},
        }
        operation = "tpx3_timewalk_calibration"
        workflow, summary = asyncio.run(self.registry.prepare_proposal(self.jobs, operation, params))
        first, final, target, correction = workflow.stages
        skipped = [{"input": "/datasets/middle_restart", "segments": 2},
                   {"input": "/datasets/last_restart", "segments": 3}]
        self.assertEqual(summary["Skipped recordings"], skipped)
        self.assertEqual(first.result.extra["panel_form"]["input"], str(self.datasets / "first"))
        self.assertEqual(final.result.extra["panel_form"]["input"], str(self.datasets / "last_valid"))
        self.assertEqual(final.result.extra["panel_form"]["timewalk_file"], first.result.extra["output"])
        self.assertEqual(target.result.extra["panel_form"]["timewalk_file"], str(self.workspace / "master.h5"))
        self.assertIn("--split-acquisitions", target.cmd)
        self.assertEqual(correction.result.extra["panel_form"]["correction_input"],
                         str(self.workspace / "target.segments.json"))
        reads = job_access(workflow).reads
        self.assertTrue({self.datasets / name for name in ("first", "last_valid", "target_restart")} <= reads)
        self.assertTrue(reads.isdisjoint(self.datasets / name for name in ("middle_restart", "last_restart")))
        self.assertEqual(self.jobs.jobs(), [])
        with self.assertRaisesRegex(ValueError, r"middle_restart has an acquisition restart \(2 segments\)"):
            self.registry.prepare(self.jobs, operation, params | {"skip_segmented": False})
        self.assertEqual(self.jobs.jobs(), [])
        self.assertFalse((self.workspace / "master_step_001.h5").exists())
        workflow.owner = self.account.name
        self.jobs._jobs[workflow.id] = workflow
        self.assertEqual(self.registry.status(self.jobs, workflow.id)["skipped_recordings"], skipped)

        with self.assertRaisesRegex(ValueError, r"Skipped all.+last_restart \(3 segments\)"):
            self.registry.prepare(self.jobs, operation, params | {"recordings": [item["input"] for item in skipped]})

    @patch("vmi_analysis.gui.panel_probe.panel_command", new=lambda command, *_: command)
    def test_agent_authorizes_one_timewalk_batch_before_preflight(self):
        for name, clocks in (("scan11/first", (100, 200)), ("scan11/nested/second", (200, 300)),
                             ("scan12", (200, 100))):
            recording = self.datasets / name
            recording.mkdir(parents=True)
            for frame, clock in enumerate(clocks, 1):
                _write_prefixed_frame(recording / f"frame_{frame}.tpx3", frame, clock)
        with h5py.File(self.workspace / "seed.h5", "w") as file:
            file["TimewalkMatrix"] = np.ones((1, 7))
        params = {"recordings": ["/datasets/scan11/first", "/datasets/scan11/nested/second", "/datasets/scan12"],
                  "skip_segmented": True,
                  "seed": "/workspace/seed.h5", "output": "/workspace/master.h5", "options": {"ctot-cut": 50}}
        request = AgentRequest(self.account.name, self.workspace, self.root / "config", "https://example.org",
                               "model", "unused")
        session = AgentSession(request, None)
        session.status = "ready"
        session.send = Mock()
        session.answer_panel_request = Mock()
        client = Client(ui.page("/_test_agent_timewalk_authorization"))
        self.addCleanup(client.delete)

        def proposal(key, proposed=params):
            session.handle_record({"type": "extension_ui_request", "id": key, "method": "input",
                                   "title": PANEL_REQUEST_TITLE, "placeholder": json.dumps({
                                       "action": "propose", "operation": ion_luna.TIMEWALK_OPERATION,
                                       "parameters": proposed,
                                   })})

        real_button = ui.button
        clicks = {}

        def button(text="", **kwargs):
            if callback := kwargs.get("on_click"):
                clicks[text] = callback
            return real_button(text, **kwargs)

        with client, patch.object(agent.AGENTS, "current", return_value=session), patch.object(ui, "button", button), \
                patch.object(shared, "workspace_timer") as timers, \
                patch.object(self.jobs, "submit", side_effect=lambda job: job) as submit:
            agent.build(self.jobs, registry=self.registry, navigate=Mock(), settings_dialog=ui.dialog(),
                        connection_settings=ui.column(), history_navigation=ui.column())
            clicks["Run after preflight"]()
            values = {"Recording folders or files, one per line": "/datasets/scan11\n/datasets/scan12",
                      "Seed HDF5": params["seed"], "Master HDF5 output": params["output"], "Cluster ToT cut (ns)": 50}
            for label, value in values.items():
                element = next(e for e in client.elements.values() if e._props.get("label") == label)
                element.value = value
            asyncio.run(clicks["Authorize and send"]())
            self.assertIsInstance(session.run_authorization, TimewalkAuthorization)
            self.assertIn("/datasets/scan12", session.send.call_args.args[0]["message"])
            self.assertIn('"ctot-cut": 50', session.send.call_args.args[0]["message"])

            refresh_panel = timers.call_args_list[1].args[1]
            proposal("incomplete", params | {"recordings": params["recordings"][::2]})
            asyncio.run(refresh_panel())
            submit.assert_not_called()
            self.assertEqual(session.answer_panel_request.call_args.args, (
                "incomplete", {"error": "Include every authorized recording. Missing: /datasets/scan11/nested/second"},
            ))
            self.assertNotIn("Approve and run", clicks)
            self.assertIsInstance(session.run_authorization, TimewalkAuthorization)

            proposal("authorized")
            asyncio.run(refresh_panel())
            submit.assert_called_once()
            job = submit.call_args.args[0]
            self.assertEqual(len(job.stages), 2)
            self.assertEqual(session.answer_panel_request.call_args.args[1]["skipped_recordings"],
                             [{"input": "/datasets/scan12", "segments": 2}])
            self.assertNotIn("Approve and run", clicks)
            self.assertIsNone(session.run_authorization)

            proposal("second")
            asyncio.run(refresh_panel())
            submit.assert_called_once()
            self.assertIn("Approve and run", clicks)

    @patch("vmi_analysis.gui.panel_probe.panel_command", new=lambda command, *_: command)
    def test_timewalk_authorization_checks_settings_paths_and_replacement(self):
        for name in ("inside", "outside"):
            _write_prefixed_frame(self.datasets / f"{name}.tpx3")
        seed = self.workspace / "seed.h5"
        with h5py.File(seed, "w") as file:
            file["TimewalkMatrix"] = np.ones((1, 7))
        output = self.workspace / "master.h5"
        scope = TimewalkAuthorization((self.datasets / "inside.tpx3",), seed, output, True, False,
                                      (("ctot-cut", 50),), False)
        params = {"recordings": ["/datasets/inside.tpx3"], "seed": str(seed), "output": str(output),
                  "options": {"ctot-cut": 50}}
        operation = ion_luna.TIMEWALK_OPERATION
        for changes, reason in (({"recordings": ["/datasets/outside.tpx3"]}, "outside the authorized"),
                                ({"options": {"ctot-cut": 100}}, "settings differ")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                proposal = params | changes
                job, _ = self.registry.prepare(self.jobs, operation, proposal)
                scope.prepare_submission(operation, proposal, job)

        job, _ = self.registry.prepare(self.jobs, operation, params)
        scope.prepare_submission(operation, params, job)
        sidecar = output.with_name("master_metadata.h5")
        sidecar.touch()
        with self.assertRaisesRegex(ValueError, "does not cover replacing"):
            scope.prepare_submission(operation, params, job)
        with self.assertRaisesRegex(ValueError, "does not cover replacing"):
            job.stages[0].checkpoint()

    def test_workflow_reserves_the_future_collection_and_stops_after_dump_failure(self):
        (self.datasets / "sample.tpx3").touch()
        workflow, summary = self.registry.prepare(self.jobs, "ion_dump_to_tof", {
            "dump": {"input": "/datasets/sample.tpx3", "output": "/workspace/ions.h5"},
            "tof": {"bin_size_ns": 10},
        })
        collection = self.workspace / "ions.segments.json"
        self.assertFalse(collection.exists())
        self.assertEqual(summary["2. LUNA input"], str(collection))
        self.assertIn(collection.resolve(), job_access(workflow).writes)
        self.assertEqual(self.jobs.jobs(), [])
        self.addCleanup(self.jobs.shutdown)
        with patch.object(self.jobs, "_run_cmd", return_value=1) as run:
            self.jobs.submit(workflow)
            deadline = time.monotonic() + 5
            while workflow.status in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.01)
        run.assert_called_once()
        outcome = self.registry.status(self.jobs, workflow.id)
        self.assertEqual(outcome["status"], "failed")
        self.assertEqual([step["status"] for step in outcome["steps"]], ["failed", "cancelled"])
        self.assertEqual(self.jobs.get(outcome["steps"][0]["job_id"]).owner, self.account.name)
        with patch.object(shared, "current_account", return_value=SimpleNamespace(name="other")):
            with self.assertRaisesRegex(ValueError, "your workspace"):
                self.registry.status(self.jobs, workflow.id)

    def test_stopping_workflow_cancels_the_waiting_tof_stage(self):
        (self.datasets / "sample.tpx3").touch()
        workflow, _ = self.registry.prepare(self.jobs, "ion_dump_to_tof", {
            "dump": {"input": "/datasets/sample.tpx3", "output": "/workspace/ions.h5"},
        })
        running, release = Event(), Event()

        def run_step(*args, **kwargs):
            running.set()
            release.wait(5)
            return 0

        self.addCleanup(self.jobs.shutdown)
        with patch.object(self.jobs, "_run_cmd", side_effect=run_step) as run:
            self.jobs.submit(workflow)
            try:
                self.assertTrue(running.wait(5))
                self.jobs.cancel(workflow.id)
            finally:
                release.set()
            deadline = time.monotonic() + 5
            while workflow.status in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.01)
        run.assert_called_once()
        self.assertEqual(workflow.status, "cancelled")
        self.assertEqual([stage.status for stage in workflow.stages], ["cancelled", "cancelled"])

    def test_gmd_checkpoint_releases_worker_and_preserves_exact_inputs(self):
        (self.datasets / "sample.tpx3").touch()
        self.jobs.set_max_concurrent(1)
        self.addCleanup(self.jobs.shutdown)
        workflow, _ = self.registry.prepare(self.jobs, "ion_dump_to_tof", {
            "dump": {"input": "/datasets/sample.tpx3", "output": "/workspace/ions.h5"},
            "tof": {"bin_size_ns": 1, "maximum_ns": 10},
            "gate": {"gmd_min_na": 2, "gmd_max_na": 4},
        })
        dump, spectrum, gate = workflow.stages
        collection = Path(spectrum.result.extra["source_file"])
        data = self.workspace / "ions_segments" / "hits.h5"
        metadata = data.with_name("metadata.h5")
        run_command = self.jobs._run_cmd
        other, _ = self.registry.prepare(self.jobs, "tpx3_dump", {
            "input": "/datasets/sample.tpx3", "output": "/workspace/other.h5",
        })

        def simulate_luna(job, command, cwd, **kwargs):
            if job is other:
                return 0
            if command != dump.cmd:
                return run_command(job, command, cwd, **kwargs)
            data.parent.mkdir()
            with h5py.File(data, "w") as handle:
                handle["TDCEvents"] = np.array([(1, 100_000), (1, 300_000)],
                                               dtype=[("tdc_type", "u1"), ("timestamp", "u8")])
                handle["PixelHits"] = np.array([(150_000,), (350_000,)], dtype=[("toa", "u8")])
            with h5py.File(metadata, "w") as handle:
                handle["frames"] = np.array([(1, 9e-9, 9e-9), (2, 3e-9, 3e-9)],
                                           dtype=[("timestamp_ns", "i8"), ("gmd1", "f8"), ("gmd2", "f8")])
            collection.write_text(json.dumps({
                "schema": SCHEMA, "segments": [{"data": "ions_segments/hits.h5",
                                                 "metadata": "ions_segments/metadata.h5"}],
            }), encoding="utf-8")
            return 0

        def wait(job, status):
            deadline = time.monotonic() + 15
            while job.status not in (status, "failed", "cancelled") and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertEqual(job.status, status, "\n".join(job.log))

        with patch.object(self.jobs, "_run_cmd", side_effect=simulate_luna) as run:
            self.jobs.submit(workflow)
            wait(workflow, "waiting")
            checkpoint = workflow.checkpoint
            self.assertEqual(self.registry.status(self.jobs, workflow.id)["checkpoint"]["tof_job_id"],
                             spectrum.result.id)
            self.assertEqual([step.status for step in workflow.stages], ["done", "done", "waiting"])
            with self.assertRaises(ResourceBusyError), self.jobs.write_access([metadata]):
                pass
            with patch.object(shared, "current_account", return_value=SimpleNamespace(name="other")):
                with self.assertRaisesRegex(ValueError, "no longer pending"):
                    self.jobs.resolve_checkpoint(workflow.id, checkpoint, -1)
            with self.assertRaisesRegex(ValueError, "available option"):
                self.jobs.resolve_checkpoint(workflow.id, checkpoint, True)
            self.jobs.submit(other)
            wait(other, "done")
            self.jobs.resolve_checkpoint(workflow.id, checkpoint, -1)
            with self.assertRaisesRegex(ValueError, "no longer pending"):
                self.jobs.resolve_checkpoint(workflow.id, checkpoint, 0)
            wait(workflow, "done")
            self.assertEqual(sum(call.args[1] == dump.cmd for call in run.call_args_list), 1)
            self.assertEqual(sum(call.args[1] == spectrum.cmd for call in run.call_args_list), 1)
        filtered = self.jobs.get(gate.result.id)
        self.assertEqual(filtered.extra["parent_id"], spectrum.result.id)
        self.assertEqual(filtered.extra["metadata"], str(collection))
        self.assertEqual(self.registry.status(self.jobs, filtered.id)["alignment"],
                         {"shift": -1, "source": "confirmed"})
        with np.load(filtered.extra["histogram"], allow_pickle=False) as result:
            self.assertEqual(int(result["selected_triggers"]), 1)
            self.assertEqual(int(result["pixels"].sum()), 1)

    def test_gmd_automatic_shift_requires_agreement_and_clear_peaks(self):
        coefficients = np.tile([.1, .1], (len(ion_tof.GMD_SHIFTS), 1))
        result = {"gmd_shifts": np.array(ion_tof.GMD_SHIFTS),
                  "pixels_gmd_correlation": coefficients,
                  "clusters_gmd_correlation": coefficients.copy()}
        index = ion_tof.GMD_SHIFTS.index(-1)
        coefficients[index] = [.8, .75]
        result["clusters_gmd_correlation"][index] = [.7, .65]
        self.assertEqual(ion_tof._automatic_shift(result, ("pixels", "clusters")), -1)
        coefficients[index + 1, 0] = .77
        self.assertIsNone(ion_tof._automatic_shift(result, ("pixels", "clusters")))
        coefficients[index + 1, 0] = .92
        self.assertIsNone(ion_tof._automatic_shift(result, ("pixels", "clusters")))

    def test_stale_and_duplicate_approvals_cannot_be_claimed(self):
        clock = [0.0]
        request = AgentRequest(self.account.name, self.workspace, self.root / ".agent",
                               "https://provider.example", "test", "test-key")
        session = AgentSession(request, None, clock=lambda: clock[0])
        session.status = "running"
        record = {"type": "extension_ui_request", "method": "input", "title": PANEL_REQUEST_TITLE,
                  "id": "test-id", "placeholder": json.dumps({"action": "describe"})}
        session.handle_record(record)
        self.assertEqual(session.panel_request(), ("test-id", {"action": "describe"}))
        self.assertTrue(session.take_panel_request("test-id"))
        self.assertFalse(session.take_panel_request("test-id"))
        session.handle_record(record)
        clock[0] = 301
        self.assertFalse(session.take_panel_request("test-id"))

    def test_agent_markdown_serves_shared_images_through_authorized_routes(self):
        client = Client(ui.page("/_test_agent_markdown_shared"))
        self.addCleanup(client.delete)
        (self.workspace / "cutoff review.png").touch()
        (self.datasets / "public.png").touch()
        outside = self.root / "private.png"
        outside.touch()
        with client, patch.object(agent_markdown.app, "add_static_file") as static_file:
            element = agent_markdown.AgentMarkdown(
                f"![plot](</workspace/cutoff review.png>)\n\n![data](/datasets/public.png)\n\n"
                f"![outside]({outside.as_posix()})\n\n![remote](https://example.org/plot.png)"
            )
            html = element._props["innerHTML"]
            self.assertTrue(element._props["sanitize"])
            self.assertIn('src="/workspace-file/private/cutoff%20review.png?t=', html)
            self.assertIn('src="/workspace-file/datasets/public.png?t=', html)
            self.assertEqual(html.count("/workspace-file/"), 2)
            self.assertIn('src="https://example.org/plot.png"', html)
            static_file.assert_not_called()

    def test_agent_markdown_updates_local_images_without_rewriting_code(self):
        client = Client(ui.page("/_test_agent_markdown_local"))
        self.addCleanup(client.delete)
        image = self.workspace / "cutoff review.png"
        image.touch()
        self.addCleanup(agent_markdown._local_image_url.cache_clear)
        with client, patch.object(shared, "SERVER", None), patch.object(shared, "current_account", return_value=None), \
                patch.object(shared, "workspace_root", return_value=self.workspace), \
                patch.object(agent_markdown.app, "add_static_file", return_value="/agent-image/test") as static_file:
            element = agent_markdown.AgentMarkdown("Thinking…")
            element.content = (f"![cutoff](<{image.as_posix()}>)\n\n"
                               "![relative](cutoff%20review.png)\n\n"
                               f"```markdown\n![example](<{image.as_posix()}>)\n```")
            html = element._props["innerHTML"]
            self.assertEqual(html.count('src="/agent-image/test"'), 2)
            self.assertIn("codehilite", html)
            self.assertNotIn('alt="example"', html)
            self.assertTrue(element._props["sanitize"])
            self.assertEqual(static_file.call_count, 1)
            self.assertEqual(static_file.call_args.kwargs["local_file"], image.resolve())

    def test_agent_panel_uses_the_rendered_chats_project_for_relative_images(self):
        history = shared.agent_history(self.account)
        live_folder = self.workspace / "live"
        saved_folder = self.workspace / "saved"
        for folder in (self.workspace, live_folder, saved_folder):
            (folder / "output").mkdir(parents=True)
            (folder / "output" / "plot.png").touch()
        live_project = history.create_project("Live project", live_folder)
        saved_project = history.create_project("Saved project", saved_folder)
        live_chat = history.create_chat(live_project.id)
        saved_chat = history.save_entries(history.create_chat(saved_project.id), [
            {"kind": "user", "text": "Saved analysis"},
            {"kind": "assistant", "text": "![plot](output/plot.png)"},
        ])
        request = AgentRequest(self.account.name, self.workspace, self.root / "config", "https://example.org",
                               "model", "unused", working_directory=live_folder)
        session = AgentSession(request, None, history=history, chat=live_chat)
        session._append_assistant("Working…")
        client = Client(ui.page("/_test_agent_panel_project_images"))
        self.addCleanup(client.delete)

        with client, patch.object(agent.AGENTS, "current", return_value=session), \
                patch.object(shared, "workspace_timer") as timers:
            agent.build(self.jobs, registry=self.registry, navigate=Mock(), settings_dialog=ui.dialog(),
                        connection_settings=ui.column(), history_navigation=ui.column())
            live_message = next(e for e in client.elements.values() if isinstance(e, agent_markdown.AgentMarkdown))
            session._append_assistant("\n\n![plot](output/plot.png)\n\n![root](/workspace/output/plot.png)")
            timers.call_args_list[0].args[1]()
            self.assertIn('src="/workspace-file/private/live/output/plot.png?t=', live_message._props["innerHTML"])
            self.assertIn('src="/workspace-file/private/output/plot.png?t=', live_message._props["innerHTML"])

            saved_button = next(e for e in client.elements.values() if isinstance(e, ui.button)
                                and e.text == saved_chat.title)
            listener = next(iter(saved_button._event_listeners))
            client.handle_event({"id": saved_button.id, "listener_id": listener})
            saved_message = next(e for e in client.elements.values() if isinstance(e, agent_markdown.AgentMarkdown))
            self.assertIn('src="/workspace-file/private/saved/output/plot.png?t=', saved_message._props["innerHTML"])

    def test_approval_details_render_paths_and_nested_settings_as_plain_text(self):
        client = Client(ui.page("/_test_agent_approval_details"))
        self.addCleanup(client.delete)
        image = r"E:\data\scientist's <sample>.txt"
        with client:
            agent._render_review_details({"VMI images": [image, "second.txt"],
                                          "Shared geometry": {"center": (476, 473), "rotation (degrees)": 90},
                                          "Quadrants": ["ur", "ul", "ll", "lr"]})
        labels = [element.text for element in client.elements.values() if isinstance(element, ui.label)]
        self.assertEqual(labels, ["VMI images", image, "second.txt", "Shared geometry", "center",
                                  "476, 473", "rotation (degrees)", "90", "Quadrants", "ur, ul, ll, lr"])

    def test_at_completion_matches_nested_paths_and_stays_within_the_workspace(self):
        folder = self.workspace / "Results"
        folder.mkdir()
        expected = folder / "ion spectrum.h5"
        expected.touch()
        hidden = self.workspace / ".ion-secret"
        hidden.touch()
        outside = self.root / "ion-external.h5"
        outside.touch()
        roots = (("workspace", self.workspace), ("datasets", self.datasets))
        self.assertEqual(path_completions("iospc", roots)[0]["value"], "/workspace/Results/ion spectrum.h5")
        self.assertEqual(path_completions("iospc", roots[:1])[0]["value"], "Results/ion spectrum.h5")
        self.assertEqual(path_completions("/workspace/Results/ion sp", roots)[0]["label"],
                         "/workspace/Results/ion spectrum.h5")
        self.assertEqual(path_completions("../ion", roots), [])

    def test_agent_attachment_paths_respect_workspace_and_dataset_mounts(self):
        path = self.workspace / "data file.h5"
        path.touch()
        self.assertEqual(agent._attachment_reference(path, container=True), "/workspace/data file.h5")
        self.assertEqual(agent._attachment_reference(self.datasets, container=True), "/datasets")
        outside = self.root / "outside.h5"
        outside.touch()
        with self.assertRaises(shared.WorkspaceDenied):
            agent._attachment_reference(outside, container=True)
        with self.assertRaisesRegex(ValueError, "no longer available"):
            agent._attachment_reference(self.workspace / "deleted.h5", container=True)

    def test_tpx3_dump_starts_the_clustering_skill_as_the_first_agent_message(self):
        raw = self.datasets / "ion recording"
        raw.mkdir()
        request = AgentRequest(self.account.name, self.workspace, self.root / "agent",
                               "https://example.test/v1", "test-model", "test-key")
        client = Client(ui.page("/_test_tpx3_agent_skill"))
        self.addCleanup(client.delete)
        navigate = Mock()
        clicks = {}
        real_button = ui.button

        def button(text="", **kwargs):
            if text == "Ask Agent to tune clustering":
                clicks[text] = kwargs["on_click"]
            return real_button(text, **kwargs)

        with (client, patch.object(agent.AGENTS, "current", return_value=None),
              patch.object(agent.AGENTS, "connection", return_value=request),
              patch.object(agent.AGENTS, "prompt_chat", return_value=SimpleNamespace(chat=None)) as submit,
              patch.object(ui, "button", side_effect=button)):
            with ui.dialog() as settings_dialog:
                connection_settings = ui.expansion("Agent connection")
            ask_agent = agent.build(self.jobs, registry=self.registry, navigate=navigate,
                                    settings_dialog=settings_dialog, connection_settings=connection_settings,
                                    history_navigation=ui.column())
            ion_luna.build(self.jobs, ask_agent=ask_agent)
            source = next(element for element in client.elements.values() if element._props.get("label") == "TPX3 input")
            source.value = str(raw)
            asyncio.run(clicks["Ask Agent to tune clustering"]())

        navigate.assert_called_once_with("Agent")
        submit.assert_called_once()
        self.assertEqual(submit.call_args.args[0], self.account.name)
        self.assertTrue(submit.call_args.args[1].startswith("/skill:tune-ion-clustering "))
        self.assertEqual(submit.call_args.kwargs["attachments"], ("/datasets/ion recording",))
        self.assertEqual(json.loads(submit.call_args.kwargs["model_context"].splitlines()[-1]),
                         {"layout": "single", "tof-tdc-reference": "TDC1Rising", "prefixed": True})
        self.assertFalse(self.jobs.jobs())

    def test_contextual_fit_stays_in_its_tab_and_submits_the_edited_bounds(self):
        data = self.datasets / "sample.h5"
        data.touch()
        gated = Job(ion_tof.FILTER_JOB_NAME, status="done", owner=self.account.name,
                    extra={"source_file": str(data), "histogram": str(self.workspace / "gate.npz"),
                           "reference": ion_tof.DEFAULT_REFERENCE})
        jobs = Mock()
        jobs.get.side_effect = lambda job_id: gated if job_id == gated.id else None
        jobs.jobs.return_value = []
        jobs.submit.side_effect = lambda job: job

        request = AgentRequest(self.account.name, self.workspace, self.root / "agent",
                               "https://example.test/v1", "test-model", "test-key")
        session = AgentSession(request, None)
        session.status = "ready"
        session.prompt = Mock()
        session.answer_panel_request = Mock()
        session.take_panel_request = Mock(wraps=session.take_panel_request)
        page = ui.page("/_test_agent_view")
        origin, other = Client(page), Client(page)
        self.addCleanup(origin.delete)
        self.addCleanup(other.delete)

        def build_tab(client):
            timers, buttons = {}, {}
            navigate = Mock()

            def button(text="", **kwargs):
                element = real_button(text, **kwargs)
                if callback := kwargs.get("on_click"):
                    buttons[text] = callback
                if text == "Send" or kwargs.get("icon") == "arrow_upward":
                    on_click = element.on_click

                    def connect(callback):
                        buttons["Send"] = callback
                        return on_click(callback)

                    element.on_click = connect
                return element

            def timer(_interval, callback):
                timers.setdefault(callback.__name__, callback)

            with client, patch.object(shared, "workspace_timer", timer), patch.object(ui, "button", button):
                with ui.dialog() as settings_dialog:
                    connection_settings = ui.expansion("Agent connection")
                ask_agent = agent.build(jobs, registry=self.registry, navigate=navigate,
                                        settings_dialog=settings_dialog, connection_settings=connection_settings,
                                        history_navigation=ui.column())
                ion_tof._peak_fitting(jobs, gated, np.arange(11), {"pixels": np.ones(10)}, ask_agent=ask_agent)
            return timers, buttons, navigate

        def field(label):
            return next(element for element in origin.elements.values() if element._props.get("label") == label)

        real_button = ui.button
        with patch.object(agent.AGENTS, "current", return_value=session):
            timers, buttons, navigate = build_tab(origin)
            other_timers, _, other_navigate = build_tab(other)
            with origin:
                field("Fit TOF min (ns)").value = 2
                field("Fit TOF max (ns)").value = 8
                buttons["Ask Agent"]()
                field("Instruction").value = "Fit this peak"
                asyncio.run(buttons["Send"]())
            context = session.prompt.call_args.kwargs["model_context"]
            view_id = json.loads(context.splitlines()[-1])["view_id"]
            session.status = "running"
            session.handle_record({"type": "extension_ui_request", "id": "draft", "method": "input",
                                   "title": PANEL_REQUEST_TITLE, "placeholder": json.dumps({
                                       "action": "propose", "operation": "ion_tof_fit", "view_id": view_id,
                                       "parameters": {"gate_job_id": "different-run", "region_ns": [3, 7]},
                                   })})

            with other:
                asyncio.run(other_timers["refresh_panel"]())
            other_navigate.assert_not_called()
            session.take_panel_request.assert_not_called()

            with origin, patch.object(ui, "button", wraps=real_button) as added:
                asyncio.run(timers["refresh_panel"]())
                navigate.assert_called_with("Ion TOF")
                self.assertEqual(field("Fit TOF min (ns)").value, 3)
                self.assertEqual(field("Fit TOF max (ns)").value, 7)
                field("Fit TOF min (ns)").value = 4
                approve = next(call.kwargs["on_click"] for call in added.call_args_list
                               if call.args == ("Approve Agent fit",))
                asyncio.run(approve())
        jobs.submit.assert_called_once()
        submitted = jobs.submit.call_args.args[0]
        self.assertEqual(submitted.extra["filtered_id"], gated.id)
        self.assertEqual(submitted.extra["fit_range"], [4, 7])
        session.take_panel_request.assert_called_once_with("draft")

    def test_approved_tof_gate_and_fit_use_real_scheduler_and_artifacts(self):
        data = self.datasets / "luna.h5"
        metadata = self.datasets / "metadata.h5"
        ticks = np.array([100_000, 300_000], dtype=np.uint64)
        hits = np.random.default_rng(5).normal(50_000, 5_000, (2, 300)).astype(np.uint64)
        with h5py.File(data, "w") as handle:
            handle["TDCEvents"] = np.array([(1, tick) for tick in ticks],
                                           dtype=[("tdc_type", "u1"), ("timestamp", "u8")])
            handle["PixelHits"] = np.array([(tick,) for tick in (hits + ticks[:, None]).flat],
                                            dtype=[("toa", "u8")])
        with h5py.File(metadata, "w") as handle:
            handle["frames"] = np.array([(1, 3e-9, 3e-9), (2, 9e-9, 9e-9)],
                                        dtype=[("timestamp_ns", "i8"), ("gmd1", "f8"), ("gmd2", "f8")])

        def run(job):
            self.jobs.submit(job)
            deadline = time.monotonic() + 30
            while job.status in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertEqual(job.status, "done", "\n".join(job.log))
            return job

        def approve(operation, params):
            job, _ = self.registry.prepare(self.jobs, operation, params)
            return run(job)

        self.addCleanup(self.jobs.shutdown)
        (self.datasets / "sample.tpx3").touch()
        workflow, _ = self.registry.prepare(self.jobs, "ion_dump_to_tof", {
            "dump": {"input": "/datasets/sample.tpx3", "output": "/workspace/dump.h5", "prefixed": False},
            "tof": {"bin_size_ns": .2, "maximum_ns": 10},
        })
        dump, spectrum = workflow.stages
        run_command = self.jobs._run_cmd

        def simulate_luna(job, command, cwd, **kwargs):
            if command == dump.cmd:
                Path(dump.result.extra["output"]).write_bytes(data.read_bytes())
                return 0
            return run_command(job, command, cwd, **kwargs)

        with patch.object(self.jobs, "_run_cmd", side_effect=simulate_luna):
            run(workflow)
        original = self.jobs.get(spectrum.result.id)
        outcome = self.registry.status(self.jobs, workflow.id)
        self.assertEqual([step["status"] for step in outcome["steps"]], ["done", "done"])
        self.assertEqual(original.extra["source_file"], dump.result.extra["output"])
        self.assertTrue(original.extra["agent_panel"])
        self.assertTrue(dump.result.extra["agent_panel"])
        gated = approve("ion_tof_gate", {"tof_job_id": original.id, "metadata": "/datasets/metadata.h5",
                                       "gmd_min_na": 2, "gmd_max_na": 4, "shift": 0})
        fitted = approve("ion_tof_fit", {"gate_job_id": gated.id, "region_ns": [3, 7], "peaks_ns": [[5, 1]]})
        with np.load(fitted.extra["peak_result"]) as result:
            self.assertEqual(int(result["selected_triggers"]), 1)
            self.assertIn("pixels_peaks", result)
        self.assertIn("peak_result", self.registry.status(self.jobs, fitted.id)["files"])
        manual = run(ion_tof.peak_fit_job(gated, ["pixels"], [3, 7], [[5, 1]], "Constant"))
        with np.load(fitted.extra["peak_result"]) as agent_result, np.load(manual.extra["peak_result"]) as manual_result:
            for key in agent_result.files:
                np.testing.assert_array_equal(agent_result[key], manual_result[key])

    def test_rootless_launch_arguments_keep_the_private_mounts_accessible(self):
        request = AgentRequest(self.account.name, self.workspace, self.root / ".agent",
                               "https://provider.example", "test", "test-key")
        config = self.root / ".agent" / "test"
        self.assertIn("--userns=keep-id", ContainerLauncher("podman").command(request, config, "test", rootless=True))
        self.assertNotIn("--user", ContainerLauncher("docker").command(request, config, "test", rootless=True))
