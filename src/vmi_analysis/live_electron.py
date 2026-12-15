"""Persistent Julia worker for raw electron frames sent through memory."""

from dataclasses import dataclass
from importlib.resources import files
import json
import mmap
import os
from pathlib import Path
from struct import pack, unpack
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Lock
from time import perf_counter
import tomllib
from uuid import uuid4

import h5py
import numpy as np

from .agent_backend import process_options, terminate_process_tree
from .imaging.abel_methods import parse_quadrants
from .paths import GENERATED_DIR
from .pes_julia import (
    ALL_QUADRANTS, HDF5_SUFFIXES, ROTATIONS, _julia_environment, _number, input_file, julia_flags, julia_runtime,
    pbasex_repo_path,
)


MAX_SIDE = 2048
PREVIEW_BINS = 256
DEFAULT_TILES = 4
HGCM_UUID = "7c8bf0e2-20ea-42a6-ba16-beaf77af1399"
DEFAULT_FLASH_PROFILE = files("vmi_analysis").joinpath("data", "hgcm-flash-profile-187p75_ele.h5")


def flash_profile_payload(template, name):
    with h5py.File(template, "r") as source:
        dataset = source.get(name)
        if (not isinstance(dataset, h5py.Dataset) or dataset.ndim != 2 or dataset.dtype.kind not in "iuf"
                or any(size < 3 or size % 2 == 0 for size in dataset.shape)):
            raise ValueError("The flash profile must be a numeric 2D HDF5 dataset with odd dimensions of at least three.")
        pixels = np.asarray(dataset, dtype="<f8", order="C")
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() <= 0:
        raise ValueError("The flash profile must contain finite, nonnegative values and a positive peak.")
    rows, columns = pixels.shape
    return pack("<II", columns, rows) + pixels.tobytes()


def dark_frame_payload(path, side):
    try:
        dark = np.lib.format.open_memmap(path, mode="r")
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError("The dark frame must be a readable numeric .npy array.") from exc
    if dark.dtype.kind not in "iuf":
        raise ValueError("The dark frame must be a numeric .npy array.")
    if dark.shape != (side, side):
        raise ValueError(f"Dark frame shape {dark.shape} must match the live frame ({side} × {side}).")
    pixels = np.asarray(dark, dtype="<f8")
    if not np.isfinite(pixels).all():
        raise ValueError("The dark frame must contain only finite pixel values.")
    # Send rows in order so Julia reads the same (x, y) positions as the raw frame.
    return pixels.tobytes(order="C")


def hgcm_repo_path(value):
    repo = Path(value).expanduser().resolve()
    try:
        project = tomllib.loads((repo / "Project.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        project = {}
    if project.get("uuid") != HGCM_UUID or not (repo / "src" / "HGCM.jl").is_file():
        raise ValueError("Choose an HGCM.jl checkout with Project.toml and src/HGCM.jl.")
    return repo


@dataclass(frozen=True)
class FlashSettings:
    template: Path
    dataset: str
    min_amplitude: float
    min_separation: float
    passes: int
    saturation: float | None
    subpixels: int
    gradient_warm_start: bool = False

    @classmethod
    def validated(cls, template, dataset, min_amplitude, min_separation, passes, saturation, subpixels,
                  *, gradient_warm_start=False):
        dataset = (dataset or "").strip()
        if not dataset:
            raise ValueError("Enter the flash profile dataset in the HDF5 template.")
        return cls(input_file(template, HDF5_SUFFIXES, "flash profile template"), dataset,
                   _number(min_amplitude, "Minimum fitted amplitude", strict=True),
                   _number(min_separation, "Minimum fitted separation", strict=True),
                   _number(passes, "Fit passes", minimum=1, integer=True),
                   None if saturation is None else _number(saturation, "Saturation level", strict=True),
                   _number(subpixels, "Subpixel subdivisions", minimum=1, integer=True), gradient_warm_start)

    def payload(self):
        return flash_profile_payload(self.template, self.dataset)


@dataclass(frozen=True)
class FrameSettings:
    side: int
    center: tuple[int, int]
    rotation: int
    alpha: float | None
    regularization: float
    threshold: float
    min_area: int
    overlap_area: int
    merge_radius: float
    flash: FlashSettings | None
    workers: int | None
    tiles: int
    quadrant_filter: tuple[bool, bool, bool, bool]
    dark_frame: Path | None = None

    @classmethod
    def validated(cls, side, center_x, center_y, rotation, alpha, regularization,
                  threshold, min_area, overlap_area, merge_radius, *, flash=None, workers=None, tiles=DEFAULT_TILES,
                  quadrants=ALL_QUADRANTS, dark_frame=None):
        side = _number(side, "Frame side", minimum=2, integer=True)
        if side > MAX_SIDE:
            raise ValueError(f"Frame side must be at most {MAX_SIDE} pixels.")
        center = tuple(side // 2 + 1 if value is None else _number(value, label, minimum=1, integer=True)
                       for value, label in ((center_x, "Center X"), (center_y, "Center Y")))
        if max(center) > side:
            raise ValueError("Enter a one-based detector center inside the frame.")
        if rotation not in ROTATIONS:
            raise ValueError("Choose a rotation in multiples of 90 degrees.")
        min_area = _number(min_area, "Minimum spot area", minimum=1, integer=True)
        dark_path = str(dark_frame).strip() if dark_frame is not None else ""
        dark = input_file(dark_path, (".npy",), "dark frame") if dark_path else None
        return cls(side, center, int(rotation), None if alpha is None else _number(alpha, "Energy calibration", strict=True),
                   _number(regularization, "Regularization"), _number(threshold, "HGCM threshold", strict=True),
                   min_area, _number(overlap_area, "Overlap area", minimum=min_area, integer=True),
                   _number(merge_radius, "Merge radius"), flash,
                   None if workers is None else _number(workers, "Workers", minimum=1, integer=True),
                   _number(tiles, "Labeling strips", minimum=1, integer=True), parse_quadrants(quadrants), dark)

    def dark_frame_payload(self):
        return dark_frame_payload(self.dark_frame, self.side) if self.dark_frame is not None else b""

    @property
    def frame_bytes(self):
        return self.side ** 2 * 2

    @property
    def bin_width(self):
        return (self.side + PREVIEW_BINS - 1) // PREVIEW_BINS

    @property
    def histogram_edges(self):
        return np.r_[np.arange(0, self.side, self.bin_width), self.side] + 0.5

    def bridge_args(self):
        quadrants = ",".join(str(int(selected)) for selected in self.quadrant_filter)
        args = (self.workers or "auto", self.side, self.bin_width, *self.center, self.rotation, self.alpha or 1.0,
                self.regularization, self.threshold, self.min_area, self.overlap_area, self.merge_radius, self.tiles,
                quadrants)
        if self.flash is None:
            return list(map(str, (*args, "gradient")))
        flash = self.flash
        return list(map(str, (*args, "profile", flash.min_amplitude, flash.min_separation, flash.passes,
                              flash.saturation if flash.saturation is not None else "Inf", flash.subpixels,
                              str(flash.gradient_warm_start).lower())))


@dataclass(frozen=True)
class FrameResult:
    histogram: np.ndarray
    density: np.ndarray
    elapsed_ms: float
    quadrant_histogram: np.ndarray | None = None


def _frame_slot(size, command):
    """Attach a private frame mapping to the worker. Fall back to pipes if unavailable."""
    if sys.platform == "win32":
        name = f"Local\\vmi-frame-{uuid4().hex}"
        try:
            mapping = mmap.mmap(-1, size, tagname=name)
        except OSError:
            return None, None
        command.append(f"--frame-name={name}")
        return mapping, None
    if not hasattr(os, "memfd_create"):
        return None, None
    import fcntl

    try:
        with os.fdopen(os.memfd_create("vmi-frame", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING), "rb+") as slot:
            slot.truncate(size)
            # A child must never be able to truncate a live mapping in the server.
            # Some Linux Python builds omit these Linux UAPI constants.
            seals = getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4)
            fcntl.fcntl(slot, getattr(fcntl, "F_ADD_SEALS", 1033), seals | getattr(fcntl, "F_SEAL_SEAL", 1))
            reader = open(f"/proc/self/fd/{slot.fileno()}", "rb")
            try:
                mapping = mmap.mmap(slot.fileno(), size)
            except Exception:
                reader.close()
                raise
            command.append(f"--frame-fd={reader.fileno()}")
            return mapping, reader
    except OSError:
        return None, None


class LiveFrameWorker:
    """Own the worker process and its binary pipes. Submit frames serially."""

    _slot = None

    def __init__(self, pbasex, hgcm, basis, settings, *, shared_env=None, wrap_command=None, workspace=None):
        self.settings = settings
        self.energy = None
        setup_args = []
        self._startup_payloads = ()
        if shared_env is not None:
            paths = {}
            if settings.flash is not None:
                paths["profile"] = [str(settings.flash.template), settings.flash.dataset]
            if settings.dark_frame is not None:
                paths["dark_frame"] = str(settings.dark_frame)
            if paths:
                setup_args = ["--prepare-calibration", json.dumps(paths)]
        else:
            profile = settings.flash.payload() if settings.flash is not None else b""
            self._startup_payloads = tuple(payload for payload in (profile, settings.dark_frame_payload()) if payload)
        flags = ["--quadrant-histograms"]
        if settings.dark_frame is not None:
            flags.insert(0, "--dark-frame")
        workers, *frame_args = settings.bridge_args()
        command = [sys.executable, "-m", "vmi_analysis.live_electron", str(pbasex_repo_path(pbasex)),
                   str(hgcm_repo_path(hgcm)), str(input_file(basis, HDF5_SUFFIXES, "pBASEX basis")),
                   workers, *setup_args, *frame_args, *flags]
        self._close_lock = Lock()
        cache = Path(shared_env["VMI_CACHE_DIR"]) if shared_env is not None else GENERATED_DIR
        cache.mkdir(parents=True, exist_ok=True)
        self._log = TemporaryFile(dir=cache)
        reader = None
        try:
            self._slot, reader = _frame_slot(settings.frame_bytes, command)
            if wrap_command is not None:
                command = wrap_command(command)
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                            pass_fds=(reader.fileno(),) if reader else (),
                                            cwd=workspace if wrap_command is None else None,
                                            env=shared_env, **process_options())
        except Exception:
            if self._slot is not None:
                self._slot.close()
            self._log.close()
            raise
        finally:
            if reader is not None:
                reader.close()

    def _failure(self):
        try:
            self._log.seek(max(0, self._log.seek(0, 2) - 16_384))
            lines = self._log.read().decode("utf-8", errors="replace").strip().splitlines()
        except (ValueError, OSError):
            lines = []
        message = next((line for line in reversed(lines) if line.startswith(("ERROR:", "Live electron:"))),
                       lines[-1] if lines else "Julia stopped before returning a frame.")
        return RuntimeError(message)

    def _read(self, count):
        data = self.process.stdout.read(count)
        if len(data) != count:
            raise self._failure()
        return data

    def wait_ready(self):
        if self._startup_payloads:
            try:
                for payload in self._startup_payloads:
                    self.process.stdin.write(payload)
                self.process.stdin.flush()
            except OSError as exc:
                raise self._failure() from exc
            finally:
                self._startup_payloads = ()
        size, = unpack("<I", self._read(4))
        if not 0 < size <= 65_536:
            raise RuntimeError("Julia returned an invalid spectrum size.")
        self.energy = np.frombuffer(self._read(size * 8), dtype="<f8")
        # Exercise the complete request/reply path before subscribing. Discard this reply.
        self.process_frame(bytes(self.settings.frame_bytes))

    def process_frame(self, data):
        if self.energy is None:
            raise RuntimeError("Julia is still preparing the live fit.")
        if len(data) != self.settings.frame_bytes:
            raise ValueError("The frame does not match the configured UInt16 detector size.")
        start = perf_counter()
        try:
            if self._slot is None:
                self.process.stdin.write(data)
            else:
                # The previous reply guarantees Julia has finished reading this slot.
                self._slot[:] = data
                self.process.stdin.write(b"\x01")
            self.process.stdin.flush()
        except OSError as exc:
            raise self._failure() from exc
        bins = (self.settings.side + self.settings.bin_width - 1) // self.settings.bin_width
        histogram_bytes = bins ** 2 * 4
        histogram = np.frombuffer(self._read(histogram_bytes), dtype="<u4").reshape(bins, bins)
        density = np.frombuffer(self._read(len(self.energy) * 8), dtype="<f8")
        quadrant_histogram = None
        if not all(self.settings.quadrant_filter):
            quadrant_histogram = np.frombuffer(self._read(histogram_bytes), dtype="<u4").reshape(bins, bins)
        return FrameResult(histogram, density, (perf_counter() - start) * 1000, quadrant_histogram)

    def close(self):
        with self._close_lock:
            if self._log.closed:
                return
            try:
                terminate_process_tree(self.process)
                self.process.wait(timeout=5)
            finally:
                self.process.stdin.close()
                self.process.stdout.close()
                if self._slot is not None:
                    self._slot.close()
                self._log.close()


def main():
    """Prepare the Julia environment, then pass the inherited pipes to Julia."""
    repo, hgcm, basis, threads, *args = sys.argv[1:]
    try:
        calibration = {}
        frame_fds = (int(args[-1].split("=")[1]),) if args[-1].startswith("--frame-fd=") else ()
        if args and args[0] == "--prepare-calibration":
            _, paths, *args = args
            calibration = json.loads(paths)
        binary, environment = julia_runtime(repo, setup_output=sys.stderr)
        bridge = files("vmi_analysis") / "live_electron_bridge.jl"
        command = [binary, *julia_flags(), f"--project={environment}", f"--threads={threads}",
                   str(bridge), hgcm, basis, *args]
        env = _julia_environment()
        if calibration:
            # The worker opens calibration inputs inside its own filesystem boundary.
            # Julia reads them once from an anonymous file. stdin stays available for frames.
            with TemporaryFile() as setup:
                if profile := calibration.get("profile"):
                    setup.write(flash_profile_payload(*profile))
                if dark := calibration.get("dark_frame"):
                    setup.write(dark_frame_payload(dark, int(args[0])))
                setup.seek(0)
                fd = setup.fileno()
                completed = subprocess.run([*command, f"--calibration-fd={fd}"], env=env, pass_fds=(fd, *frame_fds))
        else:
            completed = subprocess.run(command, env=env, pass_fds=frame_fds)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Live electron: {exc}") from exc
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
