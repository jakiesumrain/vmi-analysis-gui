"""Check the live electron frame boundary and the binary frame orientation."""

from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException, Request
import h5py
import numpy as np

from vmi_analysis.gui.panels import electron_live
from vmi_analysis.live_electron import DEFAULT_FLASH_PROFILE, FlashSettings, FrameResult, FrameSettings, LiveFrameWorker


def settings(side=3):
    return FrameSettings.validated(side, None, None, 90, 0.4, 10, 28, 2, 200, 1.5)


class FrameWorkerTests(unittest.TestCase):
    def test_bundled_default_profile_is_valid(self):
        flash = FlashSettings.validated(str(DEFAULT_FLASH_PROFILE), "profile", 60, 2, 3, None, 4)
        self.assertEqual(flash.payload()[:8], pack("<II", 11, 11))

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
    def test_shared_display_minimums_and_log_colors_keep_original_counts(self):
        counts = np.array([[0, 1, 10], [0, 0, 0], [0, 0, 0]], dtype="<u4")
        energy = np.array([0, 2.5, 10])
        density = np.array([-2., 1., 3.])
        display = electron_live.PlotDisplay((1.5, 3.0), (2.0, None), (2.0, 9.0), (-1.0, None), True)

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

    def test_spectrum_upper_limit_can_be_entered_on_its_own(self):
        samples = np.array([1., 2., 3.])
        options = electron_live._spectrum_axis((None, 2.5), samples)
        self.assertEqual(options["autorangeoptions"]["maxallowed"], 2.5)
        self.assertEqual(electron_live._spectrum_axis((None, 0.), samples)["range"], [-1., 0.])


class FrameIngressTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = settings()
        self.raw = np.arange(9, dtype="<u2").tobytes()
        self.worker = Mock(settings=self.config)
        self.worker.process_frame.return_value = FrameResult(np.ones((3, 3), dtype="<u4"), np.zeros(2), 1.0)
        self.feed = electron_live.FrameFeed(self.worker, ready=True)
        self.enterContext(patch.dict(electron_live._feeds, {"test-token": self.feed}, clear=True))
        self.enterContext(patch.object(electron_live.shared, "SERVER", None))

    def request(self, body=None, *, token="test-token", host="127.0.0.1"):
        async def receive():
            return {"type": "http.request", "body": self.raw if body is None else body, "more_body": False}

        return Request({"type": "http", "client": (host, 1234), "headers": [
            (b"content-type", b"application/octet-stream"), (b"authorization", f"Bearer {token}".encode()),
        ]}, receive)

    async def test_dispatches_one_frame_and_publishes_its_result(self):
        self.assertEqual(await electron_live.receive_frame(self.request()), {"frame": 1, "detections": 9})
        self.worker.process_frame.assert_called_once_with(self.raw)
        self.assertIs(self.feed.latest, self.worker.process_frame.return_value)
        self.assertFalse(self.feed.busy)

    async def test_accumulates_every_received_frame_without_mutating_individual_results(self):
        counts = np.array([[2**32 - 1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype="<u4")
        first = FrameResult(counts, np.array([-2., 3.]), 1.)
        last = FrameResult(np.ones((3, 3), dtype="<u4"), np.array([1., 2.]), 1.)
        self.worker.process_frame.side_effect = [first, last, last]

        for number in range(1, 4):
            self.assertEqual((await electron_live.receive_frame(self.request()))["frame"], number)

        histogram, spectrum = self.feed.totals
        np.testing.assert_array_equal(histogram, counts.astype(np.uint64) + 2)
        np.testing.assert_array_equal(spectrum, [0., 7.])
        self.assertIs(self.feed.latest, last)
        self.assertEqual(counts[0, 0], 2**32 - 1)
        np.testing.assert_array_equal(first.density, [-2., 3.])
        np.testing.assert_array_equal(last.histogram, np.ones((3, 3)))

    async def test_invalid_and_excess_frames_do_not_enter_the_worker(self):
        for request, status in ((self.request(token="wrong"), 404), (self.request(host="192.0.2.1"), 404),
                                (self.request(self.raw[:-1]), 400), (self.request(self.raw + b"x"), 413)):
            with self.subTest(status=status), self.assertRaises(HTTPException) as error:
                await electron_live.receive_frame(request)
            self.assertEqual(error.exception.status_code, status)
        self.feed.busy = True
        with self.assertRaises(HTTPException) as error:
            await electron_live.receive_frame(self.request())
        self.assertEqual(error.exception.status_code, 429)
        self.worker.process_frame.assert_not_called()
        self.assertEqual(self.feed.frames, 0)
        self.assertIsNone(self.feed.totals)
