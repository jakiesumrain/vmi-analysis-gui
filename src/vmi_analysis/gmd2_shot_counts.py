"""Count ion arrivals and electron localizations for saved shot triples."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd

from .centroiding.frame_roster import successful_shots
from .ion_acquisition import segment_files
from .ion_luna import FRAME_SUFFIX
from .ion_tof import ARRIVALS, DEFAULT_REFERENCE, _table, _tof_blocks, _trigger_times
from .paths import validate_distinct_output


LABELS = {"pixels": "Raw ion hits", "clusters": "Ion clusters", "electrons": "Electron counts"}
SOURCES = {"both": ("pixels", "clusters"), "pixels": ("pixels",), "clusters": ("clusters",)}
CSV_NAME = "gmd2-shot-counts.csv"
FIELDS = ("ion_frame", "camera_file", "camera_row", "camera_counter", "gmd2_source_frame", "gmd2_na",
          "pixels", "clusters", "electrons")
REPORT_KEYS = ("ion", "file", "row", "counter", "source", "gmd")


def _paired_rows(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    try:
        rows = [{field: row[key] for field, key in zip(FIELDS[:6], REPORT_KEYS, strict=True)}
                for timeline in report["timelines"] for row in timeline["rows"] if "gmd" in row]
        expected = report["summary"]["complete_triples"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Choose a saved Ion–Electron Shot Pairing report.") from exc
    if (not rows or len(rows) != expected or any(
            any(type(row[key]) is not int or row[key] < 0 for key in
                ("ion_frame", "camera_row", "camera_counter", "gmd2_source_frame"))
            or not isinstance(row["camera_file"], str) or not row["camera_file"]
            or type(row["gmd2_na"]) not in (int, float) or not isfinite(row["gmd2_na"]) for row in rows)):
        raise ValueError("The pairing report needs valid complete shot triples.")
    if len({row["ion_frame"] for row in rows}) != len(rows) or len({_camera_key(row) for row in rows}) != len(rows):
        raise ValueError("The pairing report repeats an ion or camera frame.")
    return rows


def _camera_key(row):
    return row["camera_file"], row["camera_row"]


def validate_tof_range(tof_min, tof_max):
    if any(value is not None and (not isfinite(value) or value < 0) for value in (tof_min, tof_max)):
        raise ValueError("Ion TOF limits must be finite and at least zero.")
    if tof_min is not None and tof_max is not None and tof_min > tof_max:
        raise ValueError("Ion TOF maximum must be at least the minimum.")


def _ion_frames(dump, metadata, sources, *, tof_min=None, tof_max=None, reference=DEFAULT_REFERENCE):
    frames = {}
    gated = tof_min is not None or tof_max is not None
    # Leave room for floating-point rounding when converting detector ticks to ns.
    low = np.nextafter(tof_min, -np.inf) if tof_min is not None else -np.inf
    high = np.nextafter(tof_max, np.inf) if tof_max is not None else np.inf
    for ion_path, segment_metadata in segment_files(dump):
        with h5py.File(segment_metadata or metadata, "r") as meta:
            table = _table(meta, "frames", "timestamp_ns", "gmd2", numeric="iuf")
            if "filename" not in (table.dtype.names or ()) or h5py.check_string_dtype(table.dtype["filename"]) is None:
                raise ValueError("Ion acquisition metadata must contain the original frame filenames.")
            entries = table[:]
        names = [PureWindowsPath(name.decode("utf-8")).stem for name in entries["filename"]]
        numbers = [FRAME_SUFFIX.search(name) for name in names]
        if not all(numbers) or np.any(entries["timestamp_ns"][1:] <= entries["timestamp_ns"][:-1]):
            raise ValueError("Ion metadata needs frame-numbered files in acquisition order.")
        with h5py.File(ion_path, "r") as file:
            triggers = _trigger_times(file, reference)
            if len(entries) != len(triggers):
                raise ValueError(f"{ion_path.name} has a different number of {reference} triggers and metadata frames.")
            counts = {source: np.zeros(len(triggers), dtype=np.int64) for source in sources}
            for source, totals in counts.items():
                dataset, field = ARRIVALS[source]
                for tof_ns, indices, _ in _tof_blocks(_table(file, dataset, field), field, triggers):
                    if gated:
                        indices = indices[(tof_ns >= low) & (tof_ns <= high)]
                    totals += np.bincount(indices, minlength=len(triggers))
        for index, match in enumerate(numbers):
            number = int(match[1])
            if number in frames:
                raise ValueError(f"Ion frame number {number} appears more than once in the dump metadata.")
            frames[number] = (ion_path, float(entries["gmd2"][index]) * 1e9,
                              {source: int(values[index]) for source, values in counts.items()})
    return frames


def _electron_frames(checkpoint, keys):
    with h5py.File(checkpoint, "r") as file:
        processed = successful_shots(file)
        roster = file["frame_roster"]
        names = roster["source_file"].asstr()[:]
        rows = roster["frame_in_file"][:]
        ids = roster["id"][:]
    matched = {}
    for filename, row, shot in zip(names, rows, ids, strict=True):
        key = PureWindowsPath(filename).name, int(row)
        if key in keys:
            if key in matched:
                raise ValueError(f"Camera frame {key[0]} row {key[1]} is ambiguous in the checkpoint.")
            matched[key] = int(shot)
    if len(matched) != len(keys):
        raise ValueError(f"The checkpoint is missing {len(keys) - len(matched):,} paired camera frames. "
                         "Use a raw Centroiding checkpoint from the same acquisition.")

    counts = np.zeros(len(processed), dtype=np.int64)
    with pd.HDFStore(checkpoint, mode="r") as store:
        if "/localizations" not in store or not store.get_storer("localizations").is_table:
            raise ValueError("The raw Centroiding checkpoint needs a localizations table.")
        for chunk in store.select("localizations", columns=["frame"], chunksize=262_144):
            if "frame" not in chunk or chunk["frame"].dtype.kind not in "iu":
                raise ValueError("Electron localizations need integer shot IDs.")
            shots = chunk["frame"].to_numpy()
            indices = np.searchsorted(processed, shots)
            if np.any(indices == len(processed)) or not np.array_equal(processed[indices], shots):
                raise ValueError("Electron localizations reference invalid or unsuccessful shots.")
            counts += np.bincount(indices, minlength=len(processed))
    count_by_shot = dict(zip(map(int, processed), map(int, counts), strict=True))
    return {key: count_by_shot.get(shot) for key, shot in matched.items()}


def count_paired_ions(pairing, dump, metadata, source, *, tof_min=None, tof_max=None, reference=DEFAULT_REFERENCE):
    validate_tof_range(tof_min, tof_max)
    if dump.suffix.lower() != ".json" and metadata is None:
        raise ValueError("Choose the matching acquisition metadata for a standalone LUNA HDF5 dump.")
    rows = _paired_rows(pairing)
    ions = _ion_frames(dump, metadata, SOURCES[source], tof_min=tof_min, tof_max=tof_max, reference=reference)
    for row in rows:
        ion, gmd_source = ions.get(row["ion_frame"]), ions.get(row["gmd2_source_frame"])
        if (ion is None or gmd_source is None or ion[0] != gmd_source[0]
                or not np.isclose(row["gmd2_na"], gmd_source[1], rtol=0, atol=5.01e-7)):
            raise ValueError(f"Ion frame {row['ion_frame']} has no matching frame and GMD2 reading in the dump metadata.")
        row.update(ion[2])
        row["gmd2_na"] = gmd_source[1]
    return rows


def count_triples(pairing, dump, metadata, checkpoint, source, *, tof_min=None, tof_max=None):
    rows = count_paired_ions(pairing, dump, metadata, source, tof_min=tof_min, tof_max=tof_max)
    electrons = _electron_frames(checkpoint, {_camera_key(row) for row in rows})
    for row in rows:
        row["electrons"] = electrons[_camera_key(row)]
    if all(row["electrons"] is None for row in rows):
        raise ValueError("None of the paired camera frames was successfully centroided.")
    return rows


def log_power_fit(gmd2, count):
    """Fit positive populations and return the log amplitude and exponent."""
    log_x = np.log(gmd2)
    if log_x.size < 2 or log_x.min() == log_x.max():
        raise ValueError("Fit needs two distinct positive GMD2 readings with positive counts.")
    exponent, log_amplitude = np.polyfit(log_x, np.log(count), 1)
    return float(log_amplitude), float(exponent)


def power_amplitude(log_amplitude):
    """Return the amplitude when it can be represented as a positive finite float."""
    with np.errstate(over="ignore", under="ignore"):
        amplitude = float(np.exp(log_amplitude))
    return amplitude if 0 < amplitude < np.inf else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairing", type=Path, required=True)
    parser.add_argument("--ion-dump", type=Path, required=True)
    parser.add_argument("--ion-metadata", type=Path)
    parser.add_argument("--electron-checkpoint", type=Path, required=True)
    parser.add_argument("--ion-source", choices=SOURCES, default="both")
    parser.add_argument("--tof-min", type=float, help="Inclusive ion TOF minimum in ns")
    parser.add_argument("--tof-max", type=float, help="Inclusive ion TOF maximum in ns")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir / CSV_NAME
    try:
        ion_files = [path for pair in segment_files(args.ion_dump) for path in pair if path is not None]
        inputs = [("pairing report", args.pairing), ("ion dump", args.ion_dump),
                  ("electron checkpoint", args.electron_checkpoint)]
        inputs.extend(("ion collection file", path) for path in ion_files)
        if args.ion_metadata is not None:
            inputs.append(("ion acquisition metadata", args.ion_metadata))
        validate_distinct_output(output, inputs, output_label="shot-count CSV")
        rows = count_triples(args.pairing, args.ion_dump, args.ion_metadata, args.electron_checkpoint, args.ion_source,
                             tof_min=args.tof_min, tof_max=args.tof_max)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir, prefix=".counts-") as scratch:
            staged = Path(scratch) / CSV_NAME
            with staged.open("w", newline="", encoding="utf-8") as stream:
                table = csv.DictWriter(stream, fieldnames=FIELDS)
                table.writeheader()
                table.writerows(rows)
            staged.replace(output)
        plotted = sum(row["electrons"] is not None for row in rows)
        print(f"Counted {plotted:,} of {len(rows):,} paired shots with successfully centroided electrons.")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
