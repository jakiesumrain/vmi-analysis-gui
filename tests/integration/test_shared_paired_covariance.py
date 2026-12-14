"""Exercise paired-scan jobs with native LUNA in both Linux shared modes."""

import csv
import json
import os
from pathlib import Path
from shutil import copyfile, which
from struct import pack
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from vmi_analysis.gui import shared
from vmi_analysis.gui.jobs import JobManager
from vmi_analysis.gui.panel_probe import run_panel_probe
from vmi_analysis.gui.panels.shot_covariance import NUMBERS, SCAN_DEFAULTS, TOF_NUMBERS, scan_job
from vmi_analysis.gui.panels.tof_energy_covariance import _archive_entries, _map_arrays, agent_operations
from vmi_analysis.ion_acquisition import PREFIX
from vmi_analysis.tof_energy_covariance import ARCHIVE


@unittest.skipUnless(sys.platform == "linux" and which("bwrap") and os.environ.get("VMI_TEST_NATIVE_LUNA"),
                     "Requires native LUNA and Bubblewrap on Linux")
class SharedPairedCovarianceTests(unittest.TestCase):
    def test_paired_scans_match_between_launchers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            datasets = root / "datasets"
            ion = datasets / "ions" / "Tr185p5_ion"
            camera = datasets / "electrons" / "185p5_ele"
            ion.mkdir(parents=True)
            camera.mkdir(parents=True)
            slots = np.arange(24)
            jitter = np.random.default_rng(8).integers(-2000, 2000, size=len(slots)) * 25
            ns = slots * 100_000_000 + jitter + 100_000
            for index in slots[slots != 12]:
                sec, wall = divmod(200 * 10**9 + int(ns[index]), 10**9)
                coarse = int(ns[index]) // 25
                trigger = (0x6F << 56) | (coarse << 12) | (1 << 5)
                # Relative ToF is 10 us. Vary the count between shots.
                hits = [(0xB << 60) | ((8 + j) << 52) | (8 << 45)
                        | (((coarse + 400) & 0x3FFF) << 30) | (10 << 20) | (15 << 16)
                        for j in range(1 + index % 5)]
                payload = PREFIX.pack(sec, wall, 0, (1 + index) * 1e-9) + pack(f"<{1 + len(hits)}Q", trigger, *hits)
                (ion / f"fixture_frame_{120 + index}.tpx3").write_bytes(payload)
            camera_slots = slots[(slots != 5) & (slots != 12)]
            wall = 200 * 10**9 + ns[camera_slots] + 19_000_000
            y, x = np.mgrid[:41, :41]
            frames = [100 + 950 * np.exp(-((x - 16 - (i % 5))**2 + (y - 22)**2) / 3)
                      + 700 * np.exp(-((x - 25)**2 + (y - 20 - (i % 4))**2) / 3) for i in camera_slots]
            with h5py.File(camera / "RAW-paired.h5", "w") as file:
                file["raw/data"] = np.rint(frames).astype(np.uint16)
                file["raw/meta"] = np.column_stack((camera_slots, ns[camera_slots] // 25 + 50_000_000,
                                                     np.zeros(len(wall), dtype=int), wall // 10**9, wall % 10**9))
            defaults = SCAN_DEFAULTS | {key: value for key, (_, value) in (NUMBERS | TOF_NUMBERS).items()}
            values = dict(defaults, ion=str(ion.parent), electron=str(camera.parent), center_x=20, center_y=20,
                          rotation=0, alpha=.01, gmd_shift=0, replicates=0, source="pixels", timewalk=False,
                          low_min=0, low_max=.5, band_min=1, band_max=2, map_energy_min=0, map_energy_max=2,
                          map_bin_width=.5, map_tof_min=9500, map_tof_max=10500, map_tof_bin_width=250)
            config = dict(datasets=str(datasets), workspaces=str(root / "users"),
                          accounts={"alice": {"password_hash": shared.password_hash("fixture")}})
            seed = datasets / "seed.h5"
            empty_seed = datasets / "empty-seed.h5"
            with h5py.File(seed, "w") as file:
                file["TimewalkMatrix"] = np.ones((1, 7))
            with h5py.File(empty_seed, "w") as file:
                file["TimewalkMatrix"] = np.empty((0, 7))
            backends = ["pyabel"]
            if fixture_file := os.environ.get("VMI_TEST_MANAGED_JULIA"):
                fixture = json.loads(Path(fixture_file).read_text(encoding="utf-8"))
                config["julia"] = fixture["julia"]
                basis = datasets / "basis.h5"
                copyfile(fixture["basis"], basis)
                values.update(basis=str(basis), repo="old-local-preference")
                backends.append("pbasex")

            expected_pairs = sorted(set(camera_slots))
            previous = {}
            for mode in ("manual-only", "sandboxed"):
                with self.subTest(mode=mode):
                    server = shared.SharedServer(dict(config, mode=mode))
                    account = server.accounts["alice"]
                    server.sessions["fixture"] = (account, shared.monotonic() + 300)
                    manager = JobManager()
                    with patch.object(shared, "SERVER", server), patch.object(manager, "_schedule_locked"):
                        token = shared.SESSION_TOKEN.set("fixture")
                        try:
                            self.assertEqual(bool(agent_operations()), mode == "sandboxed")
                            probe = [sys.executable, "-m", "vmi_analysis.ion_luna", "--validate-timewalk-seed"]
                            run_panel_probe([*probe, str(shared.checked_path(seed))])
                            with self.assertRaisesRegex(ValueError, "nonempty /TimewalkMatrix"):
                                run_panel_probe([*probe, str(shared.checked_path(empty_seed))])
                            shared.settings_store()["centroid.processing.enable_parallel"] = False
                            for backend in backends:
                                for tof_map in (False, True):
                                    self._run_scan(manager, account, values, mode, backend, tof_map,
                                                   expected_pairs, previous)
                        finally:
                            shared.SESSION_TOKEN.reset(token)

    def _run_scan(self, manager, account, values, mode, backend, tof_map, expected_pairs, previous):
        job = scan_job(dict(values, output=str(account.root / mode), electron_backend=backend), tof_map=tof_map)
        manager.submit(job)
        output = Path(job.extra["output"])
        for stage in job.stages:
            code = manager._run_cmd(job, stage.cmd, stage.cwd)
            logs = "\n".join(path.read_text(encoding="utf-8") for path in output.glob("*/logs/*.log"))
            self.assertEqual(code, 0, "\n".join(job.log) + "\n" + logs)
        destination = output / "185p5_ele"
        if tof_map:
            entries = _archive_entries(output)
            self.assertEqual([path for path, _ in entries], [destination / ARCHIVE])
            arrays = _map_arrays(entries[0][0], "gmd")
            with h5py.File(destination / ARCHIVE) as file:
                counters = file["shots/camera_counter"][:]
                self.assertTrue(np.ptp(file["shots/tof_counts"][:].sum(axis=1)))
                result = arrays["covariance"]
        else:
            with (destination / "shots.csv").open(newline="", encoding="utf-8") as stream:
                shots = list(csv.DictReader(stream))
            counters = [int(row["camera_counter"]) for row in shots]
            self.assertTrue(np.ptp([int(row["xe_gate_count"]) for row in shots]))
            result = (output / "covariance.csv").read_text(encoding="utf-8")
        np.testing.assert_array_equal(counters, expected_pairs)
        key = (backend, tof_map)
        if key in previous:
            np.testing.assert_equal(result, previous[key])
        previous[key] = result
