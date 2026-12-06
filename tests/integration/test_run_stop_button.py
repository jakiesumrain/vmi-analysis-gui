"""Run/Stop button states, reload recovery, and real subprocess cancellation."""

import sys
import time
import unittest
from unittest.mock import Mock, patch

from nicegui import Client, ui

from vmi_analysis.gui import theme
from vmi_analysis.gui.jobs import Job, JobManager
from vmi_analysis.gui.panels.common import JobView


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Timed out waiting for subprocess state")


class ButtonFixture(unittest.TestCase):
    def make_view(self, manager, on_run, job_name="Centroiding", label="Run", results_builder=None, *, console_auto_open=True):
        callbacks = []
        def button(text="Run", **kwargs):
            callbacks.append(kwargs["on_click"])
            return ui.button(text, **kwargs)
        client = Client(ui.page("/_test_run_stop"))
        self.addCleanup(client.delete)
        with client, patch.object(theme, "run_button", button):
            view = JobView(manager, job_name=job_name, results_builder=results_builder)
            view.run_button(label, on_click=on_run)
            view.place_console(auto_open=console_auto_open)
        return view, callbacks[0]


class RunStopButtonTests(ButtonFixture):
    def setUp(self):
        self.manager = Mock()
        self.manager.jobs.return_value = []
        def cancel(job_id):
            self.job._cancel_requested = True
            if self.job.status == "queued":
                self.job.status = "cancelled"
        self.manager.cancel.side_effect = cancel

    def test_console_auto_opens_once_per_job(self):
        view, _ = self.make_view(self.manager, Mock())
        job = Job(name="Centroiding", status="queued")
        view.attach(job)
        self.assertFalse(view.log.visible)
        job.status = "running"
        view.refresh()
        self.assertTrue(view.log.visible)
        view.toggle_console()
        view.refresh()
        self.assertFalse(view.log.visible)
        job.status = "done"
        view.refresh()
        self.assertFalse(view.log.visible)
        view.attach(Job(name="Centroiding", status="running"))
        self.assertTrue(view.log.visible)

    def test_console_with_auto_open_disabled_stays_collapsed_until_expanded(self):
        view, _ = self.make_view(self.manager, Mock(), console_auto_open=False)
        job = Job(name="Centroiding", status="running")
        view.attach(job)
        self.assertFalse(view.log.visible)
        job.status = "done"
        view.refresh()
        self.assertFalse(view.log.visible)

        view.toggle_console()
        view.refresh()
        self.assertTrue(view.log.visible)
        view.toggle_console()
        view.refresh()
        self.assertFalse(view.log.visible)

    def test_run_stop_stopping_and_restart_use_one_button(self):
        run = Mock()
        def start():
            run()
            self.job = Job(name="Centroiding", status="running")
            view.attach(self.job)
        view, click = self.make_view(self.manager, start)
        button = view.action_button
        self.assertEqual(button.text, "Run")
        click()
        self.assertIs(view.action_button, button)
        self.assertEqual(button.text, "Stop")
        self.assertEqual(button._props["color"], "negative")
        click()
        self.manager.cancel.assert_called_once_with(self.job.id)
        self.assertEqual(button.text, "Stopping…")
        self.assertFalse(button.enabled)
        click()  # even duplicate queued events cannot submit/cancel again
        self.manager.cancel.assert_called_once()
        self.assertEqual(run.call_count, 1)
        self.job.status = "cancelled"
        view.refresh()
        self.assertEqual(button.text, "Run")
        self.assertTrue(button.enabled)
        click()
        self.assertEqual(run.call_count, 2)

    def test_queued_button_cancels_queued_job(self):
        view, click = self.make_view(self.manager, Mock())
        self.job = Job(name="Centroiding", status="queued")
        view.attach(self.job)
        self.assertEqual(view.action_button.text, "Cancel queued")
        click()
        self.assertEqual(self.job.status, "cancelled")
        self.assertEqual(view.action_button.text, "Run")

    def test_success_and_failure_restore_original_pipeline_label(self):
        for status in ("done", "failed", "cancelled"):
            with self.subTest(status=status):
                view, _ = self.make_view(self.manager, Mock(), "Pipeline", "Run pipeline")
                job = Job(name="Pipeline", status="running")
                view.attach(job)
                job.status = status
                view.refresh()
                self.assertEqual(view.action_button.text, "Run pipeline")
                self.assertTrue(view.action_button.enabled)

    def test_stale_stop_click_does_not_start_new_job(self):
        run = Mock()
        view, click = self.make_view(self.manager, run)
        self.job = Job(name="Centroiding", status="running")
        view.attach(self.job)
        self.job.status = "done"  # finishes just before Stop is clicked
        click()
        run.assert_not_called()
        self.assertEqual(view.action_button.text, "Run")

    def test_reload_restores_only_this_panels_running_job(self):
        self.job = Job(name="Centroiding", status="running")
        self.job.log.append("still processing")
        self.manager.jobs.return_value = [Job(name="Other", status="running"), self.job]
        view, click = self.make_view(self.manager, Mock())
        self.assertIs(view.job, self.job)
        self.assertEqual(view.action_button.text, "Stop")
        self.assertEqual(view._log_cursor, 1)
        click()
        self.manager.cancel.assert_called_once_with(self.job.id)
        other_view, _ = self.make_view(self.manager, Mock(), "Dark frame")
        self.assertIsNone(other_view.job)
        self.assertEqual(other_view.action_button.text, "Run")

    def test_reload_restores_latest_finished_result_without_submitting(self):
        previous = Job(name="Centroiding", status="done")
        finished = Job(name="Centroiding", status="done")
        self.manager.jobs.return_value = [previous, finished, Job(name="Other", status="done")]
        finished.log.append("saved result")
        build_results = Mock()
        view, _ = self.make_view(self.manager, Mock(), results_builder=build_results)

        self.assertIs(view.job, finished)
        self.assertTrue(view.results.visible)
        self.assertEqual(view.action_button.text, "Run")
        self.assertEqual(view._log_cursor, 1)
        view.refresh()
        build_results.assert_called_once_with(finished)
        self.manager.submit.assert_not_called()

        view.attach(None)
        view.refresh()
        self.assertIsNone(view.job)


class AttachHookTests(unittest.TestCase):
    """A panel takes over an Agent job's inputs when the view adopts the job."""

    def make_view(self, manager, hook):
        client = Client(ui.page("/_test_attach_hook"))
        self.addCleanup(client.delete)
        with client:
            view = JobView(manager, job_name="Ion TOF", attach_builder=hook)
            view.run_button("Plot TOF", on_click=lambda: None)
            view.place_console()
        return view

    def test_attach_and_reload_adoption_call_the_hook(self):
        manager = Mock()
        manager.jobs.return_value = []
        seen = []
        view = self.make_view(manager, seen.append)
        job = Job(name="Ion TOF", status="running")
        job.extra["agent_panel"] = True
        view.attach(job)
        self.assertEqual(seen, [job])
        job.status = "done"
        manager.jobs.return_value = [job]
        reloaded = self.make_view(manager, seen.append)
        self.assertIs(reloaded.job, job)
        self.assertEqual(seen, [job, job])

    def test_a_failing_hook_still_shows_status(self):
        manager = Mock()
        manager.jobs.return_value = []

        def hook(job):
            raise ValueError("stale saved value")

        view = self.make_view(manager, hook)
        job = Job(name="Ion TOF", status="running")
        view.attach(job)
        self.assertIs(view.job, job)
        self.assertEqual(view.action_button.text, "Stop")


class RealStopButtonTests(ButtonFixture):
    def setUp(self):
        self.manager = JobManager(max_concurrent=1)
        self.addCleanup(self.manager.shutdown)

    def sleeping_job(self, name):
        return Job(name=name, cmd=[sys.executable, "-c", "import time; time.sleep(60)"])

    def test_stop_button_terminates_real_subprocess(self):
        def start():
            view.attach(self.manager.submit(self.sleeping_job("Centroiding")))
        view, click = self.make_view(self.manager, start)
        click()
        wait_for(lambda: view.job._proc is not None)
        proc = view.job._proc
        self.assertEqual(view.action_button.text, "Stop")
        click()
        wait_for(lambda: view.job.status == "cancelled")
        view.refresh()
        self.assertIsNotNone(proc.poll())
        self.assertEqual(view.action_button.text, "Run")

    def test_cancel_queued_leaves_other_panels_running_process_alone(self):
        running = self.manager.submit(self.sleeping_job("Other panel"))
        wait_for(lambda: running._proc is not None)
        queued = self.manager.submit(self.sleeping_job("Centroiding"))
        view, click = self.make_view(self.manager, Mock())
        self.assertIs(view.job, queued)
        self.assertEqual(view.action_button.text, "Cancel queued")
        click()
        self.assertEqual(queued.status, "cancelled")
        self.assertIsNone(queued.started)
        self.assertIsNone(running._proc.poll())

    def test_stopping_one_concurrent_panel_leaves_the_other_running(self):
        self.manager.set_max_concurrent(2)
        first = self.manager.submit(self.sleeping_job("Centroiding"))
        second = self.manager.submit(self.sleeping_job("Dark frame"))
        wait_for(lambda: first._proc is not None and second._proc is not None)
        view, click = self.make_view(self.manager, Mock(), "Centroiding")
        other, _ = self.make_view(self.manager, Mock(), "Dark frame")
        self.assertEqual(view.action_button.text, "Stop")
        self.assertEqual(other.action_button.text, "Stop")
        click()
        wait_for(lambda: first.status == "cancelled")
        self.assertEqual(second.status, "running")
        self.assertIsNone(second._proc.poll())
        other.refresh()
        self.assertEqual(other.action_button.text, "Stop")


if __name__ == "__main__":
    unittest.main()
