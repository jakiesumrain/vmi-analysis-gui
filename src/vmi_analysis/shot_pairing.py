"""Triples of ion, camera, and GMD2 records from synchronized acquisitions."""

import argparse
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .ion_acquisition import TDC_PERIOD_TICKS, acquisition_splits, read_frame_timing
from .ion_luna import FRAME_SUFFIX, frame_order, input_files


CAMERA_TICKS_PER_SECOND = 40_000_000
ION_TICKS_PER_SECOND = 10**13
MIN_PAIRS = 5
MAX_CLOCK_RMS_US = 10.0
MAX_WALL_OFFSET_NS = 500_000_000
REPORT_NAME = "shot-pairing.json"
MAX_GAP_ROWS = 40
FRAME_NUMBER = "frame_number"
SAVED_ROW = "saved_row"
SHIFT_METHODS = (FRAME_NUMBER, SAVED_ROW)


@dataclass(frozen=True)
class CameraFrame:
    file: Path
    row: int
    counter: int


@dataclass(frozen=True)
class SlotTimeline:
    ion_indices: np.ndarray
    camera_indices: np.ndarray
    ion_slots: np.ndarray
    camera_slots: np.ndarray
    ion_gap_ms: np.ndarray
    camera_gap_ms: np.ndarray
    ion_residual_us: np.ndarray


@dataclass(frozen=True)
class ShotPairs:
    ion_numbers: np.ndarray
    ion_segment: np.ndarray
    camera_frames: tuple[CameraFrame, ...]
    ion_index: np.ndarray
    camera_index: np.ndarray
    gmd_index: np.ndarray
    gmd2_na: np.ndarray
    residual_us: np.ndarray
    timing_count: int
    timelines: tuple[SlotTimeline, ...] = ()


def ion_frames(folder, *, inputs=None):
    paths = frame_order(input_files(folder) if inputs is None else inputs)
    if paths is None:
        raise ValueError("Ion files need acquisition frame numbers.")
    numbers = np.array([int(FRAME_SUFFIX.search(path.stem)[1]) for path in paths], dtype=np.int64)
    if np.any(np.diff(numbers) == 0):
        raise ValueError(f"{folder.name} contains duplicate ion frame numbers.")
    return paths, numbers


def camera_timing(paths, meta_key, data_key):
    blocks = []
    for path in sorted({Path(path).resolve() for path in paths}):
        with h5py.File(path) as file:
            meta, images = file.get(meta_key), file.get(data_key)
            if (not isinstance(meta, h5py.Dataset) or meta.ndim != 2 or meta.shape[1] < 5
                    or meta.dtype.kind not in "iuf"
                    or not isinstance(images, h5py.Dataset) or not images.ndim or len(meta) != len(images)):
                raise ValueError(f"{path.name} needs one camera timestamp row per frame in {meta_key}.")
            values = meta[:, [0, 1, 3, 4]]
            if (not np.isfinite(values).all() or not np.equal(values, np.trunc(values)).all()
                    or np.any(values < 0) or np.any(values[:, 3] >= 10**9)):
                raise ValueError(f"Invalid camera counters or timestamps in {path.name}.")
        if len(values):
            blocks.append((path, values.astype(np.int64)))
    if not blocks:
        raise ValueError("No camera frames were found in the selected HDF5 files.")

    blocks.sort(key=lambda block: (block[1][0, 2], block[1][0, 3]))
    frames = tuple(CameraFrame(path, row, int(counter)) for path, values in blocks
                   for row, counter in enumerate(values[:, 0]))
    counter, ticks, sec, ns = np.concatenate([values for _, values in blocks]).T
    wall = sec * 10**9 + ns
    restart = np.flatnonzero((np.diff(counter) <= 0) | (np.diff(ticks) <= 0)) + 1
    return frames, wall, ticks, np.split(np.arange(len(frames)), restart)


def _match_clocks(ion_wall, ion_time, camera_wall, camera_time):
    """Find the common shot slots, then distinguish offsets by clock residuals."""
    if min(len(ion_time), len(camera_time)) < MIN_PAIRS:
        return None
    if max(ion_wall[0] - camera_wall[-1], camera_wall[0] - ion_wall[-1]) > MAX_WALL_OFFSET_NS:
        return None
    ion_steps = np.diff(ion_time)
    camera_steps = np.diff(camera_time)
    # Use the short steps to estimate the trigger period. Longer steps can span dropped frames.
    period = min(np.percentile(ion_steps, 20), np.percentile(camera_steps, 20))
    if period <= 0:
        return None
    ion_slots = np.r_[0, np.rint(ion_steps / period).astype(np.int64).cumsum()]
    camera_slots = np.r_[0, np.rint(camera_steps / period).astype(np.int64).cumsum()]
    if np.any(np.diff(ion_slots) <= 0) or np.any(np.diff(camera_slots) <= 0):
        return None
    origin = ion_wall[0]
    wall_offset = (np.median((camera_wall - origin) * 1e-9 - camera_time)
                   - np.median((ion_wall - origin) * 1e-9 - ion_time))
    guess = round(wall_offset / period)
    search = min(35, int(np.ceil(MAX_WALL_OFFSET_NS * 1e-9 / period)) + 1)
    overlaps = []
    for shift in range(guess - search, guess + search + 1):
        _, i, c = np.intersect1d(ion_slots, camera_slots + shift, assume_unique=True, return_indices=True)
        if len(i) >= MIN_PAIRS and abs(np.median(camera_wall[c] - ion_wall[i])) <= MAX_WALL_OFFSET_NS:
            overlaps.append((shift, i, c))
    if not overlaps:
        return None

    candidates = []
    minimum_overlap = .9 * max(len(i) for _, i, _ in overlaps)
    for shift, i, c in overlaps:
        if len(i) < minimum_overlap:
            continue
        x, y = ion_time[i], camera_time[c]
        slope, intercept = np.polyfit(x, y, 1)
        if abs(slope - 1) > .001:
            continue
        residual = (y - (slope * x + intercept)) * 1e6
        rms = np.sqrt(np.mean(residual**2))
        candidates.append((rms, shift, i, c, residual))
    candidates.sort(key=lambda result: result[0])
    if not candidates or candidates[0][0] > MAX_CLOCK_RMS_US:
        return None
    rms, shift, i, c, residual = candidates[0]
    if len(candidates) > 1 and candidates[1][0] <= max(.1, 4 * rms):
        raise ValueError("Camera and ion timestamps allow multiple equally plausible shot alignments.")
    return i, c, residual, ion_slots, camera_slots + shift


def pair_shots(ion_folder, camera_paths, *, shift, shift_by=FRAME_NUMBER, meta_key="raw/meta", data_key="raw/data",
               ion_inputs=None):
    """Align acquisition timelines and identify the complete ion, camera, and GMD2 triples."""
    if shift_by not in SHIFT_METHODS:
        raise ValueError("Count the GMD2 shift by ion frame number or saved ion row.")
    paths, numbers = ion_frames(ion_folder, inputs=ion_inputs)
    timing = [read_frame_timing(path) for path in paths]
    wall = np.array([row[0] for row in timing], dtype=np.int64)
    ticks = np.array([row[1] for row in timing])
    raw_gmd = np.array([row[2] for row in timing])
    ion_runs = np.split(np.arange(len(paths)), acquisition_splits(wall, ticks))
    segments = np.repeat(np.arange(len(ion_runs)), [len(run) for run in ion_runs])
    frames, camera_wall, camera_ticks, camera_runs = camera_timing(camera_paths, meta_key, data_key)

    matches, timelines = [], []
    for ion in ion_runs:
        ion_time = np.r_[0., ((np.diff(ticks[ion]) % TDC_PERIOD_TICKS) / ION_TICKS_PER_SECOND).cumsum()]
        for camera in camera_runs:
            camera_time = (camera_ticks[camera] - camera_ticks[camera[0]]) / CAMERA_TICKS_PER_SECOND
            if match := _match_clocks(wall[ion], ion_time, camera_wall[camera], camera_time):
                i, c, residual, ion_slots, camera_slots = match
                matches.append((ion[i], camera[c], residual))
                ion_residual = np.full(len(ion), np.nan)
                ion_residual[i] = residual
                timelines.append(SlotTimeline(ion, camera, ion_slots, camera_slots,
                                              np.r_[np.nan, np.diff(ion_time) * 1000],
                                              np.r_[np.nan, np.diff(camera_time) * 1000], ion_residual))
    if not matches:
        raise ValueError("Could not establish a reliable ion–camera timestamp match in these folders.")
    i, c, residual = (np.concatenate(parts) for parts in zip(*matches, strict=True))
    if len(np.unique(i)) != len(i) or len(np.unique(c)) != len(c):
        raise ValueError("Multiple acquisition segments match the same ion or camera frames.")
    order = np.argsort(i)
    i, c, residual = i[order], c[order], residual[order]

    # Ion TOF shifts by position in the saved rows. Frame-number shifts also count missing frames.
    if shift_by == SAVED_ROW:
        wanted = i - shift
        gmd = np.clip(wanted, 0, len(numbers) - 1)
        valid = gmd == wanted
    else:
        wanted = numbers[i] - shift
        gmd = np.minimum(np.searchsorted(numbers, wanted), len(numbers) - 1)
        valid = numbers[gmd] == wanted
    valid &= (segments[gmd] == segments[i]) & np.isfinite(raw_gmd[gmd])
    return ShotPairs(numbers, segments, frames, i[valid], c[valid], gmd[valid], raw_gmd[gmd[valid]],
                     residual[valid], len(i), tuple(timelines))


def alignment_rows(pairs, timeline):
    ion_by_slot = {int(slot): index for index, slot in enumerate(timeline.ion_slots)}
    camera_by_slot = {int(slot): index for index, slot in enumerate(timeline.camera_slots)}
    triples = {(int(i), int(c)): (int(g), float(reading)) for i, c, g, reading in zip(
        pairs.ion_index, pairs.camera_index, pairs.gmd_index, pairs.gmd2_na, strict=True)}
    observed = sorted(ion_by_slot.keys() | camera_by_slot.keys())
    first_match = min(ion_by_slot.keys() & camera_by_slot.keys())
    rows = []
    previous = observed[0] - 1
    for slot in observed:
        if slot - previous - 1 > MAX_GAP_ROWS:
            rows.append(dict(slot=f"{previous + 1}–{slot - 1}"))
        else:
            rows.extend(dict(slot=s) for s in range(previous + 1, slot))
        previous = slot
        row = dict(slot=slot, first_match=slot == first_match)
        ion_row, camera_row = ion_by_slot.get(slot), camera_by_slot.get(slot)
        if ion_row is not None:
            ion_index = timeline.ion_indices[ion_row]
            row["ion"] = int(pairs.ion_numbers[ion_index])
            if isfinite(gap := timeline.ion_gap_ms[ion_row]):
                row["ion_gap"] = float(gap)
            if isfinite(residual := timeline.ion_residual_us[ion_row]):
                row["residual"] = round(float(residual), 4)
        if camera_row is not None:
            camera_index = timeline.camera_indices[camera_row]
            frame = pairs.camera_frames[camera_index]
            row.update(counter=frame.counter, row=frame.row, file=frame.file.name)
            if isfinite(gap := timeline.camera_gap_ms[camera_row]):
                row["camera_gap"] = float(gap)
        if ion_row is not None and camera_row is not None and (triple := triples.get((ion_index, camera_index))):
            source, reading = triple
            row.update(gmd=round(reading, 6), source=int(pairs.ion_numbers[source]))
        rows.append(row)
    return rows


def pairing_report(pairs, shift, shift_by=FRAME_NUMBER):
    return {
        "summary": {
            "gmd_shift": shift,
            "gmd_shift_by": shift_by,
            "complete_triples": len(pairs.ion_index),
            "timestamp_pairs": pairs.timing_count,
            "ion_frames": len(pairs.ion_numbers),
            "electron_frames": len(pairs.camera_frames),
            "unaligned_ion_frames": len(pairs.ion_numbers) - len({i for t in pairs.timelines for i in t.ion_indices}),
            "unaligned_electron_frames": len(pairs.camera_frames) - len({c for t in pairs.timelines for c in t.camera_indices}),
        },
        "timelines": [
            {"first_ion_frame": int(pairs.ion_numbers[timeline.ion_indices[0]]),
             "first_camera_file": pairs.camera_frames[timeline.camera_indices[0]].file.name,
             "rows": alignment_rows(pairs, timeline)}
            for timeline in pairs.timelines
        ],
    }


def report_destination(path):
    path = Path(path).resolve()
    if path.suffix.lower() != ".json" or path.is_dir():
        raise ValueError("Choose a JSON file for the shot pairing report.")
    return path


def main():
    parser = argparse.ArgumentParser(description="Pair ion, electron, and GMD2 shots for one delay.")
    parser.add_argument("--ion-dir", type=Path, required=True)
    parser.add_argument("--electron-dir", type=Path, required=True)
    parser.add_argument("--gmd-shift", type=int, required=True, help="GMD2 at position j selects ion position j + shift.")
    parser.add_argument("--gmd-shift-by", choices=SHIFT_METHODS, default=FRAME_NUMBER,
                        help="Count by ion frame number or by saved ion row, as Ion TOF does (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, help="Save a copy of the report to this JSON file.")
    args = parser.parse_args()
    if not args.ion_dir.is_dir() or not args.electron_dir.is_dir():
        parser.error("Choose two existing data subfolders.")
    try:
        export = report_destination(args.report_output) if args.report_output is not None else None
        cached = args.output_dir / REPORT_NAME
        camera_files = [path for path in args.electron_dir.glob("*.h5") if path.is_file()]
        pairs = pair_shots(args.ion_dir, camera_files, shift=args.gmd_shift, shift_by=args.gmd_shift_by)
        report = pairing_report(pairs, args.gmd_shift, args.gmd_shift_by)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir, prefix=".pairing-") as scratch:
            staged = Path(scratch) / REPORT_NAME
            with staged.open("w", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, allow_nan=False)
            if export is not None and export != cached.resolve():
                export.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=export.parent, prefix=".pairing-export-") as export_scratch:
                    copy = Path(export_scratch) / REPORT_NAME
                    copyfile(staged, copy)
                    copy.replace(export)
            staged.replace(cached)
        if export is not None:
            print(f"Shot pairing report saved to {export}.")
        print(f"{len(pairs.ion_index):,} complete triples from {pairs.timing_count:,} timestamp pairs.")
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
