"""Batch HGCM worker and detector-specific checkpoint identity."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
from struct import unpack
import subprocess
from tempfile import TemporaryFile

import numpy as np

from vmi_analysis.live_electron import DEFAULT_FLASH_PROFILE, FlashSettings, hgcm_repo_path
from vmi_analysis.pes_julia import _julia_environment, julia_executable, julia_flags

from .checkpoint_cache import input_identity
from .options import DEFAULT_CONFIG, HGCM_RECOVERY_CENTER_KEYS, HGCM_RECOVERY_GEOMETRY_KEYS


HGCM_COLUMNS = {"x": "float64", "y": "float64", "hgcm_weight_adu": "float64",
                "hgcm_group_area": "int32", "hgcm_method": "uint8", "frame": "int64"}
METHODS = ("Moment", "Gradient", "Profile")


def profile_path(settings):
    return settings["hgcm_profile"].strip() or str(DEFAULT_FLASH_PROFILE)


def checkpoint_digests(vmi, h5_files, background, dark_file):
    """Return the preferred checkpoint digest followed by a compatible older digest, if any."""
    settings = vmi["hgcm"]
    repo = hgcm_repo_path(settings["hgcm_repo"])
    bridge = files("vmi_analysis").joinpath("centroiding", "hgcm_worker.jl")
    source = sha256(bridge.read_bytes())
    for path in (repo / "Project.toml", *sorted((repo / "src").rglob("*.jl"))):
        source.update(path.relative_to(repo).as_posix().encode())
        source.update(sha256(path.read_bytes()).digest())
    identity = {
        "backend": "hgcm",
        "implementation": source.hexdigest(),
        "files": [input_identity(path) for path in h5_files],
        "detector": {key: value for key, value in settings.items()
                     if key not in ("hgcm_repo", "hgcm_output_dir", "hgcm_profile")},
        "profile": (input_identity(profile_path(settings))
                    if settings["hgcm_overlap_method"] == "profile" else None),
        "dataset": vmi["h5_dataset"],
        "frame_limit": vmi["processing"]["frame_limit"],
        "background": background,
        "dark": input_identity(dark_file) if dark_file else None,
    }
    if managed_id := os.environ.get("VMI_MANAGED_JULIA_ID"):
        identity["managed_julia"] = managed_id
    legacy = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if settings["hgcm_central_recovery"]:
        return (legacy,)

    # Older standard checkpoints included the recovery geometry even when recovery was off.
    # Use the default geometry for new keys to preserve the common case and keep the old key as a fallback.
    defaults = DEFAULT_CONFIG["vmi_picasso"]["hgcm"]
    identity["detector"].update({key: defaults[key] for key in HGCM_RECOVERY_GEOMETRY_KEYS})
    standard = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return (standard,) if standard == legacy else (standard, legacy)


class HGCMWorker:
    def __init__(self, process, log, shape):
        self.process, self.log, self.shape = process, log, shape

    def _error(self):
        self.log.seek(max(0, self.log.seek(0, 2) - 8192))
        lines = self.log.read().decode("utf-8", errors="replace").strip().splitlines()
        detail = next((line for line in lines if line.startswith("ERROR:")),
                      lines[-1] if lines else "Julia stopped before returning a response.")
        return RuntimeError(f"HGCM worker: {detail}")

    def _read(self, size):
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise self._error()
        return data

    def initialize(self, profile, dark):
        try:
            if profile:
                self.process.stdin.write(profile)
            if dark is not None:
                self.process.stdin.write(np.asarray(dark, dtype="<f8", order="C").tobytes())
            self.process.stdin.flush()
        except OSError as exc:
            raise self._error() from exc
        if self._read(1) != b"\x01":
            raise RuntimeError("HGCM worker returned an invalid startup response.")

    def detect(self, frame):
        if frame.shape != self.shape or frame.dtype.kind != "u" or frame.dtype.itemsize != 2:
            raise ValueError(f"HGCM requires UInt16 frames with the acquisition shape {self.shape}.")
        try:
            self.process.stdin.write(memoryview(np.ascontiguousarray(frame, dtype="<u2")).cast("B"))
            self.process.stdin.flush()
        except OSError as exc:
            raise self._error() from exc
        background, n_hits = unpack("<dI", self._read(12))
        if n_hits > frame.size:
            raise RuntimeError(f"HGCM worker returned an invalid spot count of {n_hits}.")
        hits = np.frombuffer(self._read(n_hits * 40), dtype="<f8").reshape(n_hits, 5).copy()
        hits[:, :2] -= 1  # Julia (column, row) centers are one-based.
        return background, hits


@contextmanager
def open_worker(vmi, shape, dark_frame, automatic_background, log_dir):
    settings = vmi["hgcm"]
    repo = hgcm_repo_path(settings["hgcm_repo"])
    method = settings["hgcm_overlap_method"]
    profile = None
    if method == "profile":
        profile = FlashSettings.validated(
            profile_path(settings), settings["hgcm_profile_dataset"], settings["hgcm_min_amplitude"],
            settings["hgcm_min_separation"], settings["hgcm_fit_passes"], settings["hgcm_saturation"],
            settings["hgcm_subpixels"], gradient_warm_start=settings["hgcm_gradient_warm_start"],
        )
    background = "dark" if dark_frame is not None else "median" if automatic_background else "none"
    threads = int(vmi["processing"]["num_cores"]) if vmi["processing"]["enable_parallel"] else 1
    rows, columns = shape
    recovery_args = []
    if settings["hgcm_central_recovery"]:
        x, y = (settings[key] for key in HGCM_RECOVERY_CENTER_KEYS)
        if not (0 <= x <= columns - 1 and 0 <= y <= rows - 1):
            raise ValueError(f"HGCM recovery center must be inside the {columns} × {rows} camera frame.")
        recovery_args = [str(x + 1), str(y + 1), str(settings["hgcm_recovery_radius"])]
    cmd = [julia_executable(), *julia_flags(), f"--project={repo}", f"--threads={threads}",
           str(files("vmi_analysis").joinpath("centroiding", "hgcm_worker.jl")),
           *map(str, (columns, rows, settings["hgcm_threshold"], int(settings["hgcm_min_area"]),
                      int(settings["hgcm_overlap_area"]), settings["hgcm_merge_radius"],
                      int(settings["hgcm_tiles"]), method, background))]
    if profile is not None:
        split_gain = settings["hgcm_split_min_rms_gain"]
        cmd.extend(map(str, (profile.min_amplitude, profile.min_separation, profile.passes,
                             profile.saturation if profile.saturation is not None else "Inf",
                             profile.subpixels, str(profile.gradient_warm_start).lower(),
                             split_gain if split_gain is not None else "Inf")))
    cmd.extend(recovery_args)
    with TemporaryFile(dir=log_dir) as log, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=_julia_environment(),
    ) as process:
        worker = HGCMWorker(process, log, shape)
        try:
            worker.initialize(profile.payload() if profile is not None else b"", dark_frame)
            yield worker
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def detect_file(worker, source, dataset, first, count):
    """Read one frame at a time and collect only the current file's spot records."""
    hits, frames = [], []
    movie = source[dataset]
    for index in range(count):
        _, events = worker.detect(movie[index])
        if len(events):
            hits.append(events)
            frames.append(np.full(len(events), first + index, dtype=np.int64))
    if not hits:
        return None
    import pandas as pd

    events = np.concatenate(hits)
    return pd.DataFrame({
        **{key: events[:, i].astype(HGCM_COLUMNS[key], copy=False)
           for i, key in enumerate(HGCM_COLUMNS) if key != "frame"},
        "frame": np.concatenate(frames),
    })
