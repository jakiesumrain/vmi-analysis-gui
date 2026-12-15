"""Acquisition-order processing outcomes in a raw Centroiding checkpoint."""

from functools import cache
from pathlib import Path

import h5py
import numpy as np


ROSTER = "frame_roster"
SKIPPED, PROCESSED, FAILED = 0, 1, 2


def write_frame_roster(checkpoint, frames, outcomes):
    roster = checkpoint.create_group(ROSTER)
    roster.attrs.update(skipped=SKIPPED, processed=PROCESSED, failed=FAILED)
    roster.create_dataset("id", data=np.arange(len(frames), dtype=np.int64))
    roster.create_dataset("source_file", data=[str(path) for path, _ in frames],
                          dtype=h5py.string_dtype("utf-8"))
    roster.create_dataset("frame_in_file", data=[index for _, index in frames], dtype="i8")
    roster.create_dataset("status", data=outcomes, dtype="u1")


def matches_source_frames(checkpoint, frames, dataset):
    """Verify a legacy roster where the selected dataset is the only possible source of frames."""
    roster = checkpoint.get(ROSTER)
    if not isinstance(roster, h5py.Group):
        return False
    files, indices = (roster.get(name) for name in ("source_file", "frame_in_file"))
    if (not isinstance(files, h5py.Dataset) or not isinstance(indices, h5py.Dataset)
            or files.shape != (len(frames),) or indices.shape != files.shape
            or h5py.check_string_dtype(files.dtype) is None or indices.dtype.kind not in "iu"):
        return False

    @cache
    def same_source(saved_file, file):
        saved = Path(saved_file)
        source_path = Path(file).resolve()
        if not saved.is_absolute() or saved.resolve() != source_path:
            return False
        if source_path.stat().st_mtime_ns > checkpoint_mtime_ns:
            return False
        with h5py.File(source_path, "r") as source:
            selected = source.get(dataset)
            if not isinstance(selected, h5py.Dataset) or selected.ndim != 3:
                return False

            def ambiguous(name, link):
                if not isinstance(link, h5py.HardLink):
                    return True
                candidate = source[name]
                if isinstance(candidate, h5py.Dataset) and candidate.ndim == 3 and candidate != selected:
                    return True
                return None

            return source.visititems_links(ambiguous) is None

    try:
        checkpoint_mtime_ns = Path(checkpoint.filename).stat().st_mtime_ns
        return all(saved_index == index and same_source(saved_file, file)
                   for saved_file, saved_index, (file, index) in zip(files.asstr()[:], indices[:], frames, strict=True))
    except (OSError, RuntimeError, ValueError):
        return False


def successful_shots(checkpoint):
    message = "The raw checkpoint needs a valid shot roster. Rerun Centroiding with a new checkpoint filename."
    roster = checkpoint.get(ROSTER)
    if not isinstance(roster, h5py.Group):
        raise ValueError(message)
    ids, files, indices, status = (roster.get(name) for name in ("id", "source_file", "frame_in_file", "status"))
    if not all(isinstance(column, h5py.Dataset) for column in (ids, files, indices, status)):
        raise ValueError(message)
    if (ids.ndim != 1 or ids.dtype.kind != "i" or ids.dtype.itemsize != 8
            or any(column.shape != ids.shape for column in (files, indices, status))
            or h5py.check_string_dtype(files.dtype) is None or indices.dtype.kind not in "iu"
            or status.dtype.kind not in "iu"):
        raise ValueError(message)
    shot_ids, outcomes = ids[:], status[:]
    if (not len(shot_ids) or shot_ids[0] < 0 or np.any(shot_ids[1:] <= shot_ids[:-1])
            or np.any(indices[:] < 0) or not np.isin(outcomes, (SKIPPED, PROCESSED, FAILED)).all()):
        raise ValueError(message)
    return shot_ids[outcomes == PROCESSED]
