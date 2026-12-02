"""Per-delay partial covariance of coincident Xe+ and electron band yields."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .circularization.checkpoint import correct_checkpoint
from .ion_acquisition import read_timing
from .ion_luna import FRAME_SUFFIX, frame_order, input_files
from .ion_pipeline import MM_PER_PS
from .ion_pipeline_backend import decode
from .ion_tof import gmd2_by_frame
from .pes_julia import julia_runtime, _julia_environment, uniform_windows


COVARIANCE_KEYS = ("gmd", "gmd_4d")
SHOT_VALUES = ("xe_gate_count", "low_yield", "4d_control", "gmd2_na")
YIELD_SERIES = ("xe", "electron")
YIELD_REFERENCE_4D = 140.0
YIELD_REFERENCE_GMD2 = 7.0
ENERGY_CSV = "covariance-by-energy-and-delay.csv"
ENERGY_FIELDS = ("map_energy_min", "map_energy_max", "map_bin_width")


def energy_windows(settings):
    if not any(key in settings for key in ENERGY_FIELDS):
        return []
    return uniform_windows(*(settings.get(key) for key in ENERGY_FIELDS))


def validate_energy_coverage(settings, windows):
    with h5py.File(settings["basis"], "r") as basis:
        if "x" not in basis or basis["x"].size < 2:
            raise ValueError("Choose a pBASEX basis with a radial grid.")
        radius = basis["x"][:].ravel().astype(float)
    energy = settings["alpha"] / settings["resolution"]**2 * radius**2
    if any(not energy[0] <= low < high <= energy[-1] for low, high in windows):
        raise ValueError(f"Electron energy windows must lie within the basis range of "
                         f"{energy[0]:.8g} to {energy[-1]:.8g} eV.")


def four_d_windows(settings):
    names = ["band"]
    if settings["subtract_background"]:
        names.extend(["left", "right"])
    windows = [(float(settings[name + "_min"]), float(settings[name + "_max"])) for name in names]
    if any(not 0 <= lo < hi or not np.isfinite(hi) for lo, hi in windows):
        raise ValueError("Each electron window needs finite, increasing bounds in eV.")
    band = windows[0]
    if len(windows) == 3 and not windows[1][1] <= band[0] < band[1] <= windows[2][0]:
        raise ValueError("Place the two continuum sidebands on either side of the 4d window.")
    return windows


def windows_for(settings):
    low = float(settings["low_min"]), float(settings["low_max"])
    if not 0 <= low[0] < low[1] or not np.isfinite(low[1]):
        raise ValueError("Each electron window needs finite, increasing bounds in eV.")
    windows = four_d_windows(settings)
    if low[1] > windows[0][0]:
        raise ValueError("The low-energy window must end at or below the 4d window.")
    return [low, *windows]


def band_signal(yields, windows, *, band_index=1):
    band = yields[:, band_index]
    windows = windows[band_index:]
    if len(windows) == 1:
        return band
    # Integrate the line between the two sideband mean spectral densities.
    centers = np.mean(windows, axis=1)
    widths = np.diff(windows, axis=1).ravel()
    t = (centers[0] - centers[1]) / (centers[2] - centers[1])
    background = widths[0] * ((1 - t) * yields[:, band_index + 1] / widths[1]
                              + t * yields[:, band_index + 2] / widths[2])
    return band - background


def partial_covariance(x, y, controls):
    """Sample covariance of the two linear residuals at one delay (N−1 convention)."""
    undefined = np.full(y.shape[1:], np.nan)[()]
    if len(x) <= controls.shape[1] + 1 or np.any(np.ptp(controls, axis=0) == 0):
        return undefined
    z = controls - controls.mean(axis=0)
    scale = np.linalg.norm(z, axis=0)
    if np.any(scale == 0):
        return undefined
    z /= scale
    signals = np.column_stack((x - x.mean(), y - y.mean(axis=0)))
    coefficients, _, rank, _ = np.linalg.lstsq(z, signals, rcond=None)
    if rank != z.shape[1]:
        return undefined
    residuals = signals - z @ coefficients
    covariances = residuals[:, 0] @ residuals[:, 1:] / (len(x) - 1)
    return covariances[0] if y.ndim == 1 else covariances


def estimates(rows):
    x, y, d, g = rows[:, :4].T
    if rows.shape[1] > 4:
        y = np.column_stack((y, rows[:, 4:]))
    return [partial_covariance(x, y, g[:, None]), partial_covariance(x, y, np.column_stack((d, g)))]


def summarize(rows, ids, segments, replicates, block, seed):
    return summarize_windows(rows, ids, segments, replicates, block, seed)[0]


def bootstrap_shots(ids, segments, replicates, block, seed):
    # Resample intact shot rows within runs. Never bridge a missing shot or acquisition boundary.
    breaks = np.flatnonzero((np.diff(ids) != 1) | (np.diff(segments) != 0)) + 1
    runs = np.split(np.arange(len(ids)), breaks)
    if not replicates or any(len(run) < block for run in runs) or all(len(run) == block for run in runs):
        return
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    for _ in range(replicates):
        sample = []
        for run in runs:
            starts = rng.integers(0, len(run) - block + 1, size=(len(run) + block - 1) // block)
            sample.extend(run[(starts[:, None] + offsets).ravel()[:len(run)]])
        yield sample


def summarize_windows(rows, ids, segments, replicates, block, seed):
    """Summarize the integrated band and each map bin using the same shot draws."""
    point = np.asarray(estimates(rows)).reshape(len(COVARIANCE_KEYS), -1)
    draws = [estimates(rows[sample]) for sample in bootstrap_shots(ids, segments, replicates, block, seed)]
    draws = np.asarray(draws).reshape(len(draws), *point.shape)
    results = [{} for _ in range(point.shape[1])]
    for j, result in enumerate(results):
        for i, key in enumerate(COVARIANCE_KEYS):
            values = draws[:, i, j]
            finite = values[np.isfinite(values)]
            result[key] = point[i, j]
            result[key + "_draws"] = len(finite)
            sufficient = len(finite) >= max(2, .9 * replicates)
            result[key + "_se"] = np.std(finite, ddof=1) if sufficient else np.nan
            result[key + "_lo"], result[key + "_hi"] = (
                np.percentile(finite, [2.5, 97.5]) if sufficient else (np.nan, np.nan)
            )
    return results


def matched_shots(output, row):
    path = output / row["electron_folder"] / "shots.csv"
    try:
        with path.open(encoding="utf-8", newline="") as file:
            shots = [shot for shot in csv.DictReader(file) if shot["included"] == "1"]
    except FileNotFoundError:
        return None
    if not shots or len(shots) != int(row["matched"]):
        return None
    values = np.array([[float(shot[key]) for key in SHOT_VALUES] for shot in shots])
    if not np.isfinite(values).all():
        return None
    ids, segments = np.array([(int(shot["electron_shot"]), int(shot["segment"])) for shot in shots]).T
    return values, ids, segments


def yield_fit(rows):
    """Return measured means and coefficients for [1, 4d − 140, GMD2 − 7]."""
    signals, controls = rows[:, :2], rows[:, 2:]
    means = signals.mean(axis=0)
    coefficients = np.full((3, len(YIELD_SERIES)), np.nan)
    if len(rows) >= 4 and np.all(np.ptp(controls, axis=0) > 0):
        control_means = controls.mean(axis=0)
        centered = controls - control_means
        scale = np.linalg.norm(centered, axis=0)
        slopes, _, rank, _ = np.linalg.lstsq(centered / scale, signals - means, rcond=None)
        if rank == controls.shape[1]:
            reference = np.array([YIELD_REFERENCE_4D, YIELD_REFERENCE_GMD2])
            coefficients[0] = means + ((reference - control_means) / scale) @ slopes
            coefficients[1:] = slopes / scale[:, None]
    return means, coefficients


def yield_statistics(row, mode, point, draws=None):
    errors = np.std(draws, axis=0, ddof=1) if draws is not None else np.full(len(YIELD_SERIES), np.nan)
    low, high = (np.percentile(draws, [2.5, 97.5], axis=0) if draws is not None
                 else np.full((2, len(YIELD_SERIES)), np.nan))
    for series, value, error, lower, upper in zip(YIELD_SERIES, point, errors, low, high, strict=True):
        key = f"{series}_{mode}"
        row.update({key: value, key + "_se": error, key + "_lo": lower, key + "_hi": upper})


def yields_at_reference(rows, *, gmd2=YIELD_REFERENCE_GMD2, band=YIELD_REFERENCE_4D):
    """Evaluate the existing fits and their bootstrap errors at a shared reference."""
    if not np.isfinite((gmd2, band)).all():
        raise ValueError("Yield references must be finite.")
    predictors = np.array([1., band - YIELD_REFERENCE_4D, gmd2 - YIELD_REFERENCE_GMD2])
    results = [dict(row) for row in rows]
    for row in results:
        if "yield_coefficients" not in row:
            continue
        values = predictors @ row["yield_coefficients"]
        fitted_draws = row.get("yield_coefficient_draws")
        yield_statistics(row, "adjusted", values, predictors @ fitted_draws if fitted_draws is not None else None)
    return results


def saved_yields(output, rows, *, replicates, block, seed):
    """Return yield fits and pooled control histograms for the saved covariance shot set."""
    results = []
    controls = []
    required_draws = max(2, .9 * replicates)
    for row in rows:
        result = dict(row)
        results.append(result)
        try:
            shots = matched_shots(output, row)
        except (OSError, ValueError, KeyError):
            continue
        if shots is None:
            continue
        values, ids, segments = shots
        controls.append(values[:, 2:])
        means, coefficients = yield_fit(values)
        result["yield_coefficients"] = coefficients
        draws = [yield_fit(values[sample]) for sample in bootstrap_shots(ids, segments, replicates, block, seed)]
        measured = np.array([draw[0] for draw in draws]).reshape(len(draws), len(YIELD_SERIES))
        yield_statistics(result, "measured", means, measured if len(measured) >= required_draws else None)
        fitted = np.array([draw[1] for draw in draws]).reshape(len(draws), *coefficients.shape)
        finite = fitted[np.isfinite(fitted).all(axis=(1, 2))]
        if len(finite) >= required_draws:
            result["yield_coefficient_draws"] = finite
    histograms = {}
    if controls:
        pooled = np.concatenate(controls)
        histograms = {"gmd2": np.histogram(pooled[:, 1], bins=50), "4d": np.histogram(pooled[:, 0], bins=50)}
    return yields_at_reference(results), histograms


def restore_standard_errors(output, rows, *, replicates, block, seed):
    """Reconstruct errors for legacy summaries from their saved matched shots."""
    restored = [dict(row) for row in rows]
    for row in restored:
        missing = [key for key in COVARIANCE_KEYS if row.get(key + "_se") in (None, "")
                   and np.isfinite(float(row[key + "_lo"]))]
        if not missing:
            continue
        shots = matched_shots(output, row)
        if shots is None:
            continue
        result = summarize(*shots, replicates, block, seed)
        for key in missing:
            if np.isclose(result[key], float(row[key])):
                row[key + "_se"] = result[key + "_se"]
    return restored


def electron_yields(camera, scratch, settings, windows):
    resolution = settings["resolution"]
    shape = tuple(n * resolution for n in camera["camera_shape"])
    center = (settings["center_x"], settings["center_y"])
    if not all(0 <= c < n for c, n in zip(center, reversed(shape))):
        raise ValueError("Electron center lies outside the histogram.")
    checkpoint = scratch / "events.h5"
    correct_checkpoint(Path(camera["path"]), checkpoint, scratch / "counts.npy",
                       shape=shape, resolution=resolution, center=center, warp=None, metadata={})
    table = scratch / "electron.csv"
    window_file = scratch / "windows.tsv"
    window_file.write_text("".join(f"{low}\t{high}\n" for low, high in windows), encoding="ascii")
    julia, project = julia_runtime(settings["repo"])
    command = [julia, "--startup-file=no", f"--project={project}", Path(__file__).with_name("shot_yields.jl"),
               checkpoint, settings["basis"], table, settings["alpha"], settings["rotation"], settings["reg"],
               ",".join(map(str, settings["quadrants"])), window_file]
    subprocess.run(list(map(str, command)), env=_julia_environment(), check=True)
    with h5py.File(checkpoint) as file:
        roster = file["shots/id"][:]
    data = np.loadtxt(table, delimiter=",", ndmin=2)
    if data.shape != (len(roster), len(windows) + 1) or not np.array_equal(data[:, 0], roster):
        raise ValueError("pBASEX shot IDs differ from the processed electron roster.")
    return roster, data[:, 1:]


def ion_frames(folder):
    paths = frame_order(input_files(folder))
    if paths is None:
        raise ValueError("Ion files need acquisition frame numbers.")
    numbers = np.array([int(FRAME_SUFFIX.search(p.stem)[1]) for p in paths], dtype=np.int64)
    slots = numbers - numbers[0]
    if not np.array_equal(slots, np.arange(len(paths))):
        raise ValueError(f"{folder.name}: acquisition-order pairing requires consecutive ion frame numbers.")
    return paths, numbers


def camera_run(manifest, camera, ion_paths, meta_key):
    """Locate a complete overlapping camera run when a folder contains extra frames."""
    n = camera["acquisition_frames"]
    count = len(ion_paths)
    if count == n:
        return range(n)
    error = f"{count} ion frames for {n} camera frames in {manifest.parent.name}."
    with h5py.File(camera["path"]) as checkpoint:
        roster = checkpoint["frame_roster"]
        sources = roster["source_file"].asstr()[:]
        if not np.array_equal(roster["id"][:], np.arange(n)):
            raise ValueError(f"{error} The camera checkpoint needs a complete acquisition roster.")
        local_indices = roster["frame_in_file"][:]
    counters, times = [], []
    for name, group in groupby(enumerate(sources), key=lambda item: item[1]):
        indices = [i for i, _ in group]
        with h5py.File(name) as raw:
            meta = raw.get(meta_key)
            if meta is None or meta.ndim != 2 or meta.shape[1] < 5 or len(meta) != len(indices):
                raise ValueError(f"{error} Missing complete camera frame metadata in {name}.")
            if not np.array_equal(local_indices[indices], np.arange(len(meta))):
                raise ValueError(f"{error} Inconsistent camera frame order in {name}.")
            counters.extend(meta[:, 0])
            times.extend(meta[:, 3].astype(float) + meta[:, 4] * 1e-9)
    restarts = np.flatnonzero(np.asarray(counters[1:]) == 0) + 1
    bounds = [0, *restarts, n]
    ion_start, ion_end = (read_timing(p)[0] * 1e-9 for p in (ion_paths[0], ion_paths[-1]))
    overlapping = []
    for start, stop in zip(bounds, bounds[1:]):
        if (not np.array_equal(counters[start:stop], np.arange(stop-start))
                or not np.all(np.diff(times[start:stop]) > 0)):
            raise ValueError(f"{error} Camera counters or timestamps do not describe complete runs.")
        left, right = times[start], times[stop-1]
        overlap = min(right, ion_end) - max(left, ion_start)
        if overlap > 0:
            coverage = overlap / max(right - left, ion_end - ion_start)
            overlapping.append((range(start, stop), coverage))
    if len(overlapping) != 1 or len(overlapping[0][0]) != count or overlapping[0][1] < 0.9:
        raise ValueError(f"{error} Cannot identify a unique complete camera run with matching shot count "
                         "and at least 90% clock overlap. Check acquisition metadata.")
    selected, coverage = overlapping[0]
    print(f"Paired camera shots {selected.start}–{selected.stop-1} from {Path(sources[selected.start]).name} "
          f"through {Path(sources[selected.stop-1]).name} ({coverage:.1%} acquisition overlap).", flush=True)
    return selected


def decode_ion_shots(folder, delay, output, settings, total_frames):
    position = decode(folder, delay, output, dict(settings, keep_dumps=False))
    if len(position.gmd2_na) != total_frames:
        raise ValueError("Ion frame count changed during decoding.")
    lengths = position.segment_lengths
    gmd = gmd2_by_frame(position.gmd2_na, np.cumsum([0, *lengths]), settings["gmd_shift"])
    return position, gmd, np.repeat(np.arange(len(lengths)), lengths)


def ion_shots(folder, delay, output, settings, total_frames):
    position, gmd, segments = decode_ion_shots(folder, delay, output, settings, total_frames)
    gate = (position.tof_ns >= settings["tof_min"]) & (position.tof_ns <= settings["tof_max"])
    counts = np.bincount(position.frame_index[gate], minlength=total_frames)
    return counts, gmd, segments


def matched_camera_yields(folder, output, settings, windows):
    manifest = output / "checkpoint.json"
    camera = json.loads(manifest.read_text(encoding="utf-8"))
    paths, numbers = ion_frames(folder)
    run = camera_run(manifest, camera, paths, settings.get("camera_meta", "raw/meta"))
    with TemporaryDirectory(dir=output) as scratch:
        ids, yields = electron_yields(camera, Path(scratch), settings, windows)
    if np.any((ids < 0) | (ids >= camera["acquisition_frames"])):
        raise ValueError("Electron shot IDs fall outside the acquisition.")
    inside = (ids >= run.start) & (ids < run.stop)
    return ids[inside], yields[inside], numbers, run


def run_position(folder, output, delay, settings):
    windows = windows_for(settings)
    map_windows = energy_windows(settings)
    ids, yields, numbers, run = matched_camera_yields(folder, output, settings, windows + map_windows)
    slots = ids - run.start
    counts, gmd, segments = ion_shots(folder, delay, output, settings, len(run))
    rows = np.column_stack((counts[slots], yields[:, 0], band_signal(yields, windows), gmd[slots]))
    selected = np.isfinite(rows).all(axis=1)
    with (output / "shots.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["electron_shot", "ion_frame", "segment", *SHOT_VALUES, "included", "raw_4d_yield"])
        writer.writerows((s, numbers[k], segments[k], counts[k], *r[1:], int(keep), raw)
                         for s, k, r, keep, raw in zip(ids, slots, rows, selected, yields[:, 1], strict=True))
    spectral_yields = yields[selected, len(windows):]
    if not np.isfinite(spectral_yields).all():
        raise ValueError("pBASEX returned nonfinite electron yields in the map bins.")
    result, *bins = summarize_windows(np.column_stack((rows[selected], spectral_yields)), ids[selected],
                                     segments[slots[selected]], settings["replicates"],
                                     settings["block"], settings["seed"])
    coordinates = dict(electron_folder=output.name, ion_folder=folder.name, delay_mm=delay,
                       delay_ps=(delay-settings["zero_mm"])/MM_PER_PS, matched=int(selected.sum()))
    write_rows(output / "covariance.csv", [dict(**coordinates, total=len(run), processed=len(ids), **result)])
    if map_windows:
        write_rows(output / ENERGY_CSV, [
            dict(**coordinates, energy_min_ev=low, energy_max_ev=high, **stats)
            for (low, high), stats in zip(map_windows, bins, strict=True)
        ])
    print(f"{delay:g} mm: {selected.sum()}/{len(run)} matched shots. "
          f"Partial covariances: {result['gmd']:.6g}, {result['gmd_4d']:.6g}", flush=True)
    if not all(np.isfinite(result[k]) for k in ("gmd", "gmd_4d")):
        print("Undefined covariance: too few matched shots or linearly dependent controls.", flush=True)


def write_rows(path, rows):
    if not rows:
        raise ValueError("No covariance results to save.")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    position = commands.add_parser("position")
    position.add_argument("ion", type=Path)
    position.add_argument("output", type=Path)
    position.add_argument("delay", type=float)
    position.add_argument("settings", type=json.loads)
    collect = commands.add_parser("collect")
    collect.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "position":
        (args.output / "settings.json").write_text(json.dumps(args.settings, indent=2), encoding="utf-8")
        run_position(args.ion, args.output, args.delay, args.settings)
    else:
        for name in ("covariance.csv", ENERGY_CSV):
            rows = []
            for path in sorted(args.output.glob(f"*/{name}")):
                with path.open(encoding="utf-8") as stream:
                    rows.extend(csv.DictReader(stream))
            if rows or name == "covariance.csv":
                write_rows(args.output / name, sorted(rows, key=lambda row: float(row["delay_mm"])))


if __name__ == "__main__":
    main()
