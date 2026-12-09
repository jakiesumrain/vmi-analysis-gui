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
from unittest.mock import Mock

import h5py
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.gui.panels import electron_live
from vmi_analysis.live_electron import DEFAULT_FLASH_PROFILE, FlashSettings, FrameResult, FrameSettings, LiveFrameWorker


def settings(side=3):
    return FrameSettings.validated(side, None, None, 90, 0.4, 10, 28, 2, 200, 1.5)


class FrameWorkerTests(unittest.TestCase):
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
        worker._profile = b""
        histogram = np.array([[0, 0, 0], [0, 0, 2], [1, 0, 0]], dtype="<u4")
        reply = pack("<Idddd", 2, 0, 0.4, 1.5, -0.25)
        worker.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(reply[:20] + histogram.tobytes() + reply[20:]))

        worker.wait_ready()
        raw_frame = np.arange(9, dtype="<u2").tobytes()
        result = worker.process_frame(raw_frame)

        self.assertEqual(worker.process.stdin.getvalue(), raw_frame)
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
            worker._profile = flash.payload()
            worker.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(pack("<Id", 1, 0.)))
            worker.wait_ready()
            self.assertEqual(worker.process.stdin.getvalue(), pack("<II", 5, 3) + pixels.tobytes())
            self.assertEqual(worker._profile, b"")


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


class FrameIngressTests(unittest.IsolatedAsyncioTestCase):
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
            async with asyncio.timeout(5):
                while feed.frames < 3 and not feed.error:
                    await asyncio.sleep(0.01)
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
