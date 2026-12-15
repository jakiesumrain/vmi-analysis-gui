"""Check the live electron frame boundary and the binary frame orientation."""

import asyncio
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import h5py
from nicegui import Client, ui
import numpy as np
import plotly.graph_objects as go
from starlette.requests import Request

from vmi_analysis import live_electron
from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import JobManager
from vmi_analysis.gui.panels import electron_live
from vmi_analysis.live_electron import DEFAULT_FLASH_PROFILE, FlashSettings, FrameResult, FrameSettings, LiveFrameWorker


def settings(side=3):
    return FrameSettings.validated(side, None, None, 90, 0.4, 10, 28, 2, 200, 1.5)


class FrameWorkerTests(unittest.TestCase):
    def test_shared_frame_signals_once_per_reply_and_discards_warmup(self):
        worker = LiveFrameWorker.__new__(LiveFrameWorker)
        worker.settings = settings()
        worker._startup_payloads = ()
        worker._slot = bytearray(worker.settings.frame_bytes)
        reply = pack("<Id", 1, 0.) + bytes(36) + pack("<d", 42.) + bytes(36) + pack("<d", 3.)
        worker.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(reply))
        worker.wait_ready()
        data = bytes(range(worker.settings.frame_bytes))
        result = worker.process_frame(memoryview(data))
        self.assertEqual(worker._slot, data)
        self.assertEqual(worker.process.stdin.getvalue(), b"\x01\x01")
        np.testing.assert_array_equal(result.density, [3.])

    @unittest.skipUnless(hasattr(live_electron.os, "memfd_create"), "Requires Linux memfd")
    def test_receiver_slots_are_independent_and_reader_is_read_only(self):
        first, reader = live_electron._frame_slot(32, [])
        with first, reader:
            second, other = live_electron._frame_slot(32, [])
            with second, other:
                first[:] = b"a" * 32
                self.assertEqual(reader.read(), b"a" * 32)
                self.assertEqual(other.read(), bytes(32))
                with self.assertRaises(OSError):
                    live_electron.os.ftruncate(reader.fileno(), 0)

    def test_quadrant_mask_is_validated_and_sent_in_pbasex_order(self):
        self.assertEqual(settings().bridge_args()[-2:], ["1,1,1,1", "gradient"])
        parameters = (17, None, None, 90, None, 10, 28, 2, 9, 1.5)
        config = FrameSettings.validated(*parameters, quadrants="lr,ul")
        self.assertEqual(config.bridge_args()[-2:], ["0,1,0,1", "gradient"])
        with self.assertRaisesRegex(ValueError, "Select at least one detector quadrant"):
            FrameSettings.validated(*parameters, quadrants="")

    def test_bundled_default_profile_is_valid(self):
        flash = FlashSettings.validated(str(DEFAULT_FLASH_PROFILE), "profile", 60, 2, 3, None, 4)
        self.assertEqual(flash.payload()[:8], pack("<II", 11, 11))

    def test_includes_gradient_warm_start_in_profile_arguments(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                flash = FlashSettings.validated(str(DEFAULT_FLASH_PROFILE), "profile", 60, 2, 3, None, 4,
                                                gradient_warm_start=enabled)
                config = FrameSettings.validated(17, None, None, 0, None, 10, 28, 2, 9, 1.5, flash=flash)
                self.assertEqual(config.bridge_args()[-1], str(enabled).lower())

    def test_binary_result_keeps_detector_x_on_the_horizontal_axis(self):
        worker = LiveFrameWorker.__new__(LiveFrameWorker)
        worker.settings = settings()
        worker.energy = None
        worker._startup_payloads = ()
        histogram = np.array([[0, 0, 0], [0, 0, 2], [1, 0, 0]], dtype="<u4")
        reply = pack("<Idddd", 2, 0, 0.4, 1.5, -0.25)
        worker.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(reply[:20] + bytes(52) + histogram.tobytes() + reply[20:]))

        worker.wait_ready()
        raw_frame = np.arange(9, dtype="<u2").tobytes()
        result = worker.process_frame(raw_frame)

        self.assertEqual(worker.process.stdin.getvalue(), bytes(len(raw_frame)) + raw_frame)
        np.testing.assert_array_equal(worker.energy, [0, 0.4])
        np.testing.assert_array_equal(result.histogram, histogram)
        np.testing.assert_array_equal(result.density, [1.5, -0.25])
        self.assertIsNone(result.quadrant_histogram)

    def test_binary_result_reads_optional_quadrant_counts_after_the_spectrum(self):
        worker = LiveFrameWorker.__new__(LiveFrameWorker)
        worker.settings = FrameSettings.validated(3, 2, 2, 90, None, 10, 28, 2, 200, 1.5, quadrants="ur")
        worker.energy = np.array([0., 1.])
        all_counts = np.arange(9, dtype="<u4").reshape(3, 3)
        quadrant_counts = np.zeros_like(all_counts)
        quadrant_counts[1:, 1:] = all_counts[1:, 1:]
        density = np.array([0., 4.], dtype="<f8")
        reply = all_counts.tobytes() + density.tobytes() + quadrant_counts.tobytes()
        worker.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(reply * 2))

        for _ in range(2):
            result = worker.process_frame(bytes(worker.settings.frame_bytes))
            np.testing.assert_array_equal(result.histogram, all_counts)
            np.testing.assert_array_equal(result.quadrant_histogram, quadrant_counts)
            np.testing.assert_array_equal(result.density, density)

    def test_preview_bins_keep_the_last_partial_bin(self):
        config = settings(513)
        self.assertEqual(config.bin_width, 3)
        self.assertEqual(config.histogram_edges[-1], 513.5)
        config = settings(514)
        np.testing.assert_array_equal(config.histogram_edges[-2:], [513.5, 514.5])

    def test_measured_profile_is_sent_once_in_detector_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "template.h5"
            pixels = np.arange(15, dtype="<f8").reshape(3, 5)
            with h5py.File(path, "w") as output:
                output["flash/profile"] = pixels
            flash = FlashSettings.validated(path, "flash/profile", 60, 2, 3, None, 4)
            worker = LiveFrameWorker.__new__(LiveFrameWorker)
            worker._startup_payloads = (flash.payload(),)
            worker.settings = settings()
            worker.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(pack("<Id", 1, 0.) + bytes(44)))
            worker.wait_ready()
            self.assertEqual(worker.process.stdin.getvalue(), pack("<II", 5, 3) + pixels.tobytes() + bytes(18))
            self.assertEqual(worker._startup_payloads, ())

    def test_fixed_dark_frame_is_sent_once_after_the_profile(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "dark.npy"
            pixels = np.asfortranarray(np.arange(9).reshape(3, 3) + 0.25)
            np.save(path, pixels)
            profile = FlashSettings.validated(DEFAULT_FLASH_PROFILE, "profile", 60, 2, 3, None, 4)
            config = FrameSettings.validated(3, None, None, 0, None, 10, 28, 2, 8, 1.5,
                                             flash=profile, dark_frame=path)
            process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(pack("<Id", 1, 0.) + bytes(44)))
            with (patch.object(live_electron, "pbasex_repo_path", return_value=folder),
                  patch.object(live_electron, "hgcm_repo_path", return_value=folder),
                  patch.object(live_electron, "GENERATED_DIR", folder),
                  patch.object(live_electron, "_frame_slot", return_value=(None, None)),
                  patch.object(live_electron.subprocess, "Popen", return_value=process) as launch):
                worker = LiveFrameWorker(folder, folder, DEFAULT_FLASH_PROFILE, config)
            with worker._log:
                worker.wait_ready()
            expected = profile.payload() + pixels.astype("<f8").tobytes(order="C") + bytes(config.frame_bytes)
            self.assertEqual(worker.process.stdin.getvalue(), expected)
            self.assertEqual(worker._startup_payloads, ())
            self.assertEqual(launch.call_args.args[0][-2:], ["--dark-frame", "--quadrant-histograms"])

    def test_dark_frame_must_match_the_detector_and_contain_finite_real_values(self):
        parameters = (3, None, None, 0, None, 10, 28, 2, 8, 1.5)
        self.assertEqual(FrameSettings.validated(*parameters, dark_frame="  ").dark_frame_payload(), b"")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dark.npy"
            for pixels, message in ((np.zeros((3, 4)), "must match the live frame"),
                                    (np.full((3, 3), np.nan), "finite pixel values"),
                                    (np.ones((3, 3), dtype=complex), "numeric .npy array")):
                with self.subTest(message=message):
                    np.save(path, pixels)
                    config = FrameSettings.validated(*parameters, dark_frame=path)
                    with self.assertRaisesRegex(ValueError, message):
                        config.dark_frame_payload()


class FramePlotTests(unittest.TestCase):
    def test_selected_histogram_keeps_empty_bins_blank_on_linear_scale(self):
        counts = np.array([[0, 2], [0, 5]], dtype="<u4")
        trace = electron_live._centroid_heatmap(counts, [0.5, 1.5, 2.5], False, "Viridis", selected_only=True)
        np.testing.assert_array_equal(trace.z, [[np.nan, 2], [np.nan, 5]])

    def test_shared_display_minimums_and_log_colors_keep_original_counts(self):
        counts = np.array([[0, 1, 10], [0, 0, 0], [0, 0, 0]], dtype="<u4")
        energy = np.array([0, 2.5, 10])
        density = np.array([-2., 1., 3.])
        display = electron_live.PlotDisplay((1.5, 3.0), (2.0, None), (2.0, 9.0), (-1.0, None), True,
                                            live_colormap="Plasma", accumulated_colormap="Cividis")

        for accumulated in (False, True):
            with self.subTest(accumulated=accumulated):
                histogram, spectrum = electron_live._figures(settings(), energy, (counts, density),
                                                               display=display, accumulated=accumulated)
                self.assertEqual(histogram.layout.xaxis.range, (1.5, 3.0))
                self.assertEqual(histogram.layout.yaxis.range, (2., 3.5))
                self.assertEqual(spectrum.layout.xaxis.range, (2., 9.))
                self.assertEqual(spectrum.layout.yaxis.autorangeoptions.minallowed, -1.)
                np.testing.assert_array_equal(histogram.data[0].z[0], [np.nan, 0., 1.])
                np.testing.assert_array_equal(histogram.data[0].customdata, counts)
                np.testing.assert_array_equal(spectrum.data[0].y, density)
                expected = go.Heatmap(colorscale="Cividis" if accumulated else "Plasma").colorscale
                self.assertEqual(histogram.data[0].colorscale, expected)

    def test_spectrum_upper_limit_can_be_entered_on_its_own(self):
        samples = np.array([1., 2., 3.])
        options = electron_live._spectrum_axis((None, 2.5), samples)
        self.assertEqual(options["autorangeoptions"]["maxallowed"], 2.5)
        self.assertEqual(electron_live._spectrum_axis((None, 0.), samples)["range"], [-1., 0.])

    def test_live_spectrum_updates_the_one_sided_axis_in_the_cached_figure(self):
        plot = SimpleNamespace(figure={"data": [{"x": [1., 2.], "y": [0., 1.]}], "layout": {"yaxis": {}}})
        plot.update_figure = lambda options: setattr(plot, "figure", options)
        samples = np.array([-3., -2.])
        fallback = electron_live._spectrum_axis((0., None), samples)
        electron_live._update_plot(plot, {"y": samples}, spectrum_axis=fallback)
        self.assertEqual(plot.figure["layout"]["yaxis"]["range"], [0., 1.])

        samples = np.array([1., 2.])
        automatic = electron_live._spectrum_axis((0., None), samples)
        electron_live._update_plot(plot, {"y": samples}, spectrum_axis=automatic)
        axis = plot.figure["layout"]["yaxis"]
        self.assertNotIn("range", axis)
        self.assertEqual(axis["autorangeoptions"], {"minallowed": 0.})
        self.assertEqual(plot.figure["data"][0]["x"], [1., 2.])

    def test_feed_snapshot_keeps_the_totals_and_frame_number_together(self):
        feed = electron_live.FrameFeed(Mock())
        self.assertIsNone(feed.snapshot(show_quadrants=False))
        counts = np.array([[2**32 - 1, 5]], dtype=np.uint32)
        quadrant = np.array([[2**32 - 1, 0]], dtype=np.uint32)
        result = FrameResult(counts, np.array([2., -3.]), 1., quadrant)
        feed.add_frame(result)
        first = feed.snapshot(show_quadrants=True)
        feed.add_frame(result)
        selected = feed.snapshot(show_quadrants=True)
        all_pixels = feed.snapshot(show_quadrants=False)

        self.assertEqual(first.frames, 1)
        self.assertIs(first.latest, result)
        self.assertTrue(first.selected_only)
        np.testing.assert_array_equal(first.totals[0], quadrant)
        np.testing.assert_array_equal(first.totals[1], result.density)
        self.assertEqual(selected.frames, 2)
        self.assertEqual(selected.totals[0][0, 0], 2 * (2**32 - 1))
        self.assertFalse(all_pixels.selected_only)
        np.testing.assert_array_equal(all_pixels.totals[0], counts.astype(np.uint64) * 2)
        np.testing.assert_array_equal(all_pixels.totals[1], [4., -6.])


class FrameIngressTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(find_spec("zmq"), "Requires the live ZeroMQ extra")
    async def test_shared_preview_uses_fixed_endpoint_and_stops_when_session_ends(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            datasets = root / "datasets"
            datasets.mkdir()
            basis = datasets / "basis.h5"
            basis.touch()
            server = shared.SharedServer(dict(mode="manual-only", datasets=str(datasets),
                                              workspaces=str(root / "users"),
                                              accounts={"alice": {"password_hash": shared.password_hash("fixture")}}))
            server.julia = SimpleNamespace(hgcm=root / "hgcm", pbasex=root / "pbasex")
            account = server.accounts["alice"]
            account.settings["electron_live.basis"] = str(basis)
            server.sessions["preview"] = (account, shared.monotonic() + 300)
            request = Request({"type": "http", "path": "/_test_live_session", "headers": [],
                               "query_string": b"", "vmi_session": "preview"})
            client = Client(ui.page("/_test_live_session"), request=request)
            self.addCleanup(client.delete)
            worker = Mock(energy=None, settings=settings())
            manager = JobManager()
            self.addCleanup(manager.shutdown)
            endpoint = "tcp://camera.local:5557"
            with (client, patch.object(shared, "SERVER", server),
                  patch.dict("os.environ", {electron_live.ENDPOINT_SETTING: endpoint}),
                  patch.object(electron_live.theme, "run_button") as button,
                  patch.object(electron_live.ui, "timer") as timer,
                  patch.object(electron_live, "launch_worker", return_value=worker),
                  patch.object(electron_live, "_start_receiver", new_callable=AsyncMock) as start_receiver):
                electron_live.build(manager)
                start = button.return_value.on_click.call_args.args[0]
                refresh = timer.call_args.args[1]
                await start()
                active = start_receiver.call_args.args[0]
                self.addAsyncCleanup(electron_live._close_feed, active)
                start_receiver.assert_awaited_once_with(active, endpoint)
                server.sessions.pop("preview")
                await refresh()
                worker.close.assert_called_once_with()
                self.assertNotIn(id(active), electron_live._feeds)

    def test_discarding_a_buffer_reports_the_frames_left_in_it(self):
        buffer = electron_live.FrameBuffer(2)
        self.assertTrue(buffer.offer(memoryview(b"first")))
        self.assertTrue(buffer.offer(memoryview(b"second")))
        buffer.close(discard=True)
        self.assertIsNone(buffer.take())
        self.assertFalse(buffer.offer(memoryview(b"third")))
        self.assertEqual(buffer.status(), electron_live.BufferStatus(0, 2, 0, 2))

    async def test_worker_failure_reports_error_and_discards_pending_frames(self):
        worker = Mock()
        worker.process_frame.side_effect = RuntimeError("Worker failed")
        feed = electron_live.FrameFeed(worker, buffer=electron_live.FrameBuffer(2))
        feed.buffer.offer(memoryview(b"first"))
        feed.buffer.offer(memoryview(b"second"))
        await asyncio.to_thread(electron_live._process_frames, feed)
        self.assertEqual(feed.error, "Worker failed")
        self.assertEqual(feed.frames, 0)
        self.assertEqual(feed.buffer.status(), electron_live.BufferStatus(0, 2, 0, 1))

    async def test_overlapping_stops_share_one_cleanup(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = Event()

        def close():
            loop.call_soon_threadsafe(started.set)
            if not release.wait(3):
                raise TimeoutError("The test did not release worker cleanup")

        worker = Mock()
        worker.close.side_effect = close
        feed = electron_live.FrameFeed(worker)
        first = asyncio.create_task(electron_live._close_feed(feed))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            second = asyncio.create_task(electron_live._close_feed(feed))
            await asyncio.sleep(0)
            self.assertTrue(feed.stopping)
            self.assertFalse(second.done())
        finally:
            release.set()
        await asyncio.gather(first, second)
        worker.close.assert_called_once_with()

    @unittest.skipUnless(find_spec("zmq"), "Requires the live ZeroMQ extra")
    async def test_queues_valid_frames_and_rejects_invalid_messages(self):
        import zmq

        config = settings()
        raw = np.arange(9, dtype="<u2").tobytes()
        worker = Mock(settings=config)
        counts = np.array([[2**32 - 1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype="<u4")
        first = FrameResult(counts, np.array([-2., 3.]), 1., np.triu(counts))
        last = FrameResult(np.ones((3, 3), dtype="<u4"), np.array([1., 2.]), 1., np.eye(3, dtype="<u4"))
        worker.process_frame.side_effect = [first, last, last]
        feed = electron_live.FrameFeed(worker)
        processed = Event()
        add_frame = feed.add_frame

        def accumulate(result):
            add_frame(result)
            if feed.frames == 3:
                processed.set()

        feed.add_frame = accumulate
        self.addAsyncCleanup(electron_live._close_feed, feed)
        with zmq.Context.instance().socket(zmq.XPUB) as publisher:
            publisher.linger = 0
            publisher.rcvtimeo = 2000
            port = publisher.bind_to_random_port("tcp://127.0.0.1")
            await electron_live._start_receiver(feed, f"tcp://127.0.0.1:{port}")
            self.assertEqual(publisher.recv(), b"\x01")
            publisher.send(raw[:-1])
            publisher.send(bytes(2048))
            publisher.send_multipart([raw, b"second part"])
            for _ in range(3):
                publisher.send(raw)
            # Simulate a busy GUI by blocking its event loop until the receiver finishes.
            self.assertTrue(processed.wait(3), "Frame accumulation depends on the GUI event loop")
        self.assertEqual(feed.error, "")
        self.assertEqual(feed.frames, 3)
        self.assertEqual(feed.rejections, electron_live.FrameRejections(3, len(raw) + len(b"second part"), 2))
        self.assertEqual(worker.process_frame.call_count, 3)
        worker.process_frame.assert_called_with(raw)
        histogram, spectrum = feed.totals
        np.testing.assert_array_equal(histogram, counts.astype(np.uint64) + 2)
        np.testing.assert_array_equal(feed.quadrant_total, np.triu(counts).astype(np.uint64) + 2 * np.eye(3, dtype="<u4"))
        np.testing.assert_array_equal(spectrum, [0., 7.])
        self.assertIs(feed.latest, last)
        self.assertEqual(counts[0, 0], 2**32 - 1)
        np.testing.assert_array_equal(first.density, [-2., 3.])

    @unittest.skipUnless(find_spec("zmq"), "Requires the live ZeroMQ extra")
    async def test_busy_worker_does_not_block_reception_and_stop_drains_in_order(self):
        import zmq

        config = settings()
        worker = Mock(settings=config)
        entered = Event()
        release = Event()
        processed = []

        def process(data):
            if not processed:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("The test did not release the worker")
            number = int.from_bytes(data[:2], "little")
            processed.append(number)
            return FrameResult(np.array([[number]], dtype=np.uint32), np.array([1.]), 1.)

        worker.process_frame.side_effect = process
        feed = electron_live.FrameFeed(worker)
        self.addAsyncCleanup(electron_live._close_feed, feed)
        try:
            with zmq.Context.instance().socket(zmq.XPUB) as publisher:
                publisher.linger = 0
                publisher.rcvtimeo = 2000
                port = publisher.bind_to_random_port("tcp://127.0.0.1")
                with patch.object(electron_live, "MAX_BUFFER_FRAMES", 2):
                    await electron_live._start_receiver(feed, f"tcp://127.0.0.1:{port}")
                self.assertEqual(publisher.recv(), b"\x01")
                publisher.send(bytes([1, 0]) + bytes(config.frame_bytes - 2))
                self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                for number in range(2, 6):
                    publisher.send(bytes([number, 0]) + bytes(config.frame_bytes - 2))
                async with asyncio.timeout(3):
                    while feed.buffer.status().overruns != 2:
                        await asyncio.sleep(0.01)
                self.assertEqual(feed.buffer.status(), electron_live.BufferStatus(2, 2, 2, 0))
                closing = asyncio.create_task(electron_live._close_feed(feed, drain=True))
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
                worker.close.assert_not_called()
                release.set()
                await asyncio.wait_for(closing, timeout=3)
        finally:
            release.set()
        self.assertEqual(processed, [1, 2, 3])
        self.assertEqual(feed.frames, 3)
        self.assertEqual(feed.buffer.status(), electron_live.BufferStatus(0, 2, 2, 0))
        np.testing.assert_array_equal(feed.snapshot(show_quadrants=False).totals[0], [[6]])
        worker.close.assert_called_once_with()
