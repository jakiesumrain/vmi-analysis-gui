"""Persistent Julia worker for raw electron frames sent through memory."""

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from struct import unpack
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Lock
from time import perf_counter
import tomllib

import numpy as np

from .agent_backend import process_options, terminate_process_tree
from .paths import GENERATED_DIR
from .pes_julia import HDF5_SUFFIXES, ROTATIONS, _julia_environment, _number, input_file, julia_runtime, pbasex_repo_path


MAX_SIDE = 2048
PREVIEW_BINS = 256
HGCM_UUID = "7c8bf0e2-20ea-42a6-ba16-beaf77af1399"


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

    @classmethod
    def validated(cls, side, center_x, center_y, rotation, alpha, regularization,
                  threshold, min_area, overlap_area, merge_radius):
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
        return cls(side, center, int(rotation), None if alpha is None else _number(alpha, "Energy calibration", strict=True),
                   _number(regularization, "Regularization"), _number(threshold, "HGCM threshold", strict=True),
                   min_area, _number(overlap_area, "Overlap area", minimum=min_area, integer=True),
                   _number(merge_radius, "Merge radius"))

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
        return list(map(str, (self.side, self.bin_width, *self.center, self.rotation, self.alpha or 1.0,
                              self.regularization, self.threshold, self.min_area, self.overlap_area, self.merge_radius)))


@dataclass(frozen=True)
class FrameResult:
    histogram: np.ndarray
    density: np.ndarray
    elapsed_ms: float


class LiveFrameWorker:
    """Own the worker process and its binary pipes. Submit frames serially."""

    def __init__(self, pbasex, hgcm, basis, settings):
        self.settings = settings
        self.energy = None
        self._close_lock = Lock()
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        self._log = TemporaryFile(dir=GENERATED_DIR)
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "vmi_analysis.live_electron", str(pbasex_repo_path(pbasex)),
                 str(hgcm_repo_path(hgcm)), str(input_file(basis, HDF5_SUFFIXES, "pBASEX basis")),
                 *settings.bridge_args()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                **process_options(),
            )
        except (OSError, ValueError):
            self._log.close()
            raise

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
        size, = unpack("<I", self._read(4))
        if not 0 < size <= 65_536:
            raise RuntimeError("Julia returned an invalid spectrum size.")
        self.energy = np.frombuffer(self._read(size * 8), dtype="<f8")

    def process_frame(self, data):
        if self.energy is None:
            raise RuntimeError("Julia is still preparing the live fit.")
        if len(data) != self.settings.frame_bytes:
            raise ValueError("The frame does not match the configured UInt16 detector size.")
        start = perf_counter()
        try:
            self.process.stdin.write(data)
            self.process.stdin.flush()
        except OSError as exc:
            raise self._failure() from exc
        bins = (self.settings.side + self.settings.bin_width - 1) // self.settings.bin_width
        histogram = np.frombuffer(self._read(bins ** 2 * 4), dtype="<u4").reshape(bins, bins)
        density = np.frombuffer(self._read(len(self.energy) * 8), dtype="<f8")
        return FrameResult(histogram, density, (perf_counter() - start) * 1000)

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
                self._log.close()


def main():
    """Prepare the Julia environment, then pass the inherited pipes to Julia."""
    repo, hgcm, *args = sys.argv[1:]
    try:
        binary, environment = julia_runtime(repo, setup_output=sys.stderr)
        bridge = files("vmi_analysis") / "live_electron_bridge.jl"
        completed = subprocess.run([binary, "--startup-file=no", f"--project={environment}", "--threads=auto",
                                    str(bridge), hgcm, *args], env=_julia_environment())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Live electron: {exc}") from exc
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
