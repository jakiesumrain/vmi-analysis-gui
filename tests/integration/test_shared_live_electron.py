"""Run a native Julia worker and a TCP publisher through both Linux shared modes."""

import asyncio
from importlib.util import find_spec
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

from vmi_analysis.gui import shared
from vmi_analysis.gui.panels import electron_live as panel
from vmi_analysis.live_electron import DEFAULT_FLASH_PROFILE, FlashSettings, FrameSettings


@unittest.skipUnless(sys.platform == "linux" and which("bwrap") and find_spec("zmq")
                     and os.environ.get("VMI_TEST_MANAGED_JULIA"),
                     "Requires Bubblewrap, managed Julia, and the live ZeroMQ extra on Linux")
class SharedLiveElectronTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_launchers_accumulate_frames_and_stop(self):
        fixture = json.loads(Path(os.environ["VMI_TEST_MANAGED_JULIA"]).read_text())
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            datasets = root / "datasets"
            datasets.mkdir()
            basis = datasets / "basis.h5"
            copyfile(fixture["basis"], basis)
            server = shared.SharedServer(dict(datasets=str(datasets), workspaces=str(root / "users"),
                                              accounts={"alice": {"password_hash": shared.password_hash("fixture")}},
                                              julia=fixture["julia"]))
            account = server.accounts["alice"]
            server.sessions["fixture"] = (account, shared.monotonic() + 300)
            template, dark = account.root / "profile.h5", account.root / "dark.npy"
            copyfile(DEFAULT_FLASH_PROFILE, template)
            np.save(dark, np.full((41, 41), 90, dtype=np.float64))
            y, x = np.mgrid[:41, :41]
            frames = [np.rint(90 + 740 * np.exp(-((x - 17)**2 + (y - 16 - i)**2) / 4)
                              + 510 * np.exp(-((x - 26)**2 + (y - 22)**2) / 5)).astype("<u2").tobytes()
                      for i in range(3)]
            results = {}
            with patch.object(shared, "SERVER", server):
                token = shared.SESSION_TOKEN.set("fixture")
                try:
                    for mode in ("manual-only", "sandboxed"):
                        with self.subTest(mode=mode):
                            server.manual_only = mode == "manual-only"
                            flash = FlashSettings.validated(panel.calibration_path(template), "profile", 60, 2,
                                                            3, None, 4, gradient_warm_start=True)
                            settings = FrameSettings.validated(41, 21, 21, 0, .01, 10, 28, 2, 40, 1.5, flash=flash,
                                                               workers=2, tiles=2, dark_frame=panel.calibration_path(dark),
                                                               quadrants="ur,ul")
                            # Check that the web process opens neither the profile nor the dark frame.
                            with (patch.object(h5py, "File", side_effect=AssertionError("Profile opened in the server")),
                                  patch.object(np.lib.format, "open_memmap",
                                               side_effect=AssertionError("Dark frame opened in the server"))):
                                worker = panel.launch_worker(panel.calibration_path(basis), settings)
                            results[mode] = await self._publish(worker, frames)
                finally:
                    shared.SESSION_TOKEN.reset(token)
            for manual, sandboxed in zip(results["manual-only"], results["sandboxed"], strict=True):
                np.testing.assert_array_equal(manual, sandboxed)

    async def _publish(self, worker, frames):
        import zmq
        import zmq.asyncio

        feed = panel.FrameFeed(worker)
        panel._feeds[id(feed)] = feed
        try:
            await asyncio.wait_for(asyncio.to_thread(worker.wait_ready), timeout=90)
            self.assertIsNotNone(worker._slot)
            self.assertEqual(feed.frames, 0)
            self.assertIsNone(feed.totals)
            with zmq.asyncio.Context.instance().socket(zmq.XPUB) as publisher:
                publisher.linger = 0
                port = publisher.bind_to_random_port("tcp://127.0.0.1")
                await panel._start_receiver(feed, f"tcp://127.0.0.1:{port}")
                self.assertEqual(await asyncio.wait_for(publisher.recv(), timeout=5), b"\x01")
                await publisher.send(frames[0][:-1])
                for frame in frames:
                    await publisher.send(frame)
                async with asyncio.timeout(15):
                    while feed.frames < len(frames) and not feed.error:
                        await asyncio.sleep(.02)
            self.assertFalse(feed.error)
            self.assertEqual(feed.frames, len(frames))
            self.assertEqual(feed.rejections.count, 1)
            self.assertEqual(feed.buffer.status().overruns, 0)
            snapshot = feed.snapshot(show_quadrants=True)
            self.assertTrue(snapshot.selected_only)
            self.assertGreater(snapshot.totals[0].sum(), 0)
            return worker.energy, *feed.totals, *snapshot.totals
        finally:
            await panel._close_feed(feed)
            if worker._slot is not None:
                self.assertTrue(worker._slot.closed)
            self.assertIsNotNone(worker.process.poll())
            self.assertNotIn(id(feed), panel._feeds)
