"""Map ion TOF and electron energy partial covariance at each matched delay."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from .ion_pipeline import MM_PER_PS
from .pes_julia import uniform_windows
from .shot_covariance import (
    COVARIANCE_KEYS, band_signal, bootstrap_shots, decode_ion_shots, energy_windows, four_d_windows,
    matched_camera_yields, position_inputs, shared_position_arguments, validate_energy_coverage,
)


ARCHIVE = "tof-energy-covariance.h5"
FORMAT = "vmi-tof-energy-covariance-v1"
TOF_FIELDS = ("map_tof_min", "map_tof_max", "map_tof_bin_width")
MAX_MAP_CELLS = 50_000


def archives(output, *, candidates=None):
    entries = []
    for path in output.glob(f"*/{ARCHIVE}") if candidates is None else candidates:
        with h5py.File(path, "r") as file:
            if file.attrs.get("format") == FORMAT:
                entries.append((path, dict(file.attrs)))
    return sorted(entries, key=lambda entry: (entry[1]["delay_mm"], entry[0].parent.name))


def read_map(path, mode):
    if mode not in COVARIANCE_KEYS:
        raise ValueError("Choose gmd or gmd_4d for covariance controls.")
    with h5py.File(path, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError("Choose a TOF–electron covariance archive.")
        return {"tof_edges_ns": file["axes/tof_edges_ns"][:], "electron_edges_ev": file["axes/electron_edges_ev"][:],
                **{key: file[f"maps/{mode}/{key}"][:] for key in ("covariance", "se", "lo", "hi")}}


def map_grids(settings):
    try:
        tof = uniform_windows(*(settings[key] for key in TOF_FIELDS))
    except ValueError as exc:
        raise ValueError("Enter increasing nonnegative TOF bounds whose span divides evenly into bins.") from exc
    energy = energy_windows(settings)
    if not energy:
        raise ValueError("Choose the electron energy grid.")
    if len(tof) * len(energy) > MAX_MAP_CELLS:
        raise ValueError(f"Use wider TOF or energy bins for at most {MAX_MAP_CELLS:,} map cells.")
    return np.array([tof[0][0], *(hi for _, hi in tof)]), energy


def ion_tof_histograms(position, edges):
    """Count ion events per shot, including empty shots and the last bin's upper edge."""
    tof = position.tof_ns
    n_bins = len(edges) - 1
    valid = (tof >= edges[0]) & (tof <= edges[-1])
    bins = np.searchsorted(edges, tof[valid], side="right") - 1
    indices = position.frame_index[valid].astype(np.intp) * n_bins + np.minimum(bins, n_bins - 1)
    return np.bincount(indices, minlength=len(position.gmd2_na) * n_bins).reshape(-1, n_bins)


def partial_maps(ion_counts, electron_yields, gmd2, band):
    """Compute the two-control map by removing 4d from the GMD2 residuals."""
    n = len(gmd2)
    maps = np.full((2, ion_counts.shape[1], electron_yields.shape[1]), np.nan)
    if n <= 2 or not np.ptp(gmd2):
        return maps
    g = gmd2 - gmd2.mean()
    g /= np.linalg.norm(g)
    x = ion_counts - ion_counts.mean(axis=0)
    y = electron_yields - electron_yields.mean(axis=0)
    x -= np.outer(g, g @ x)
    y -= np.outer(g, g @ y)
    maps[0] = x.T @ y / (n - 1)

    if n > 3 and np.ptp(band):
        d = band - band.mean()
        residual = d - g * (g @ d)
        norm = np.linalg.norm(residual)
        if norm > np.linalg.norm(d) * n * np.finfo(float).eps:
            residual /= norm
            maps[1] = maps[0] - np.outer(x.T @ residual, residual @ y) / (n - 1)
    return maps


def summarize_maps(shots, *, replicates, block, seed, shot_ids=None):
    counts = shots["tof_counts"]
    electrons = shots["electron_yields"]
    gmd, band = shots["gmd2_na"], shots["4d_yield"]
    point = partial_maps(counts, electrons, gmd, band)
    results = {"covariance": point, **{key: np.full_like(point, np.nan) for key in ("se", "lo", "hi")}}
    if not replicates:
        return results

    # Bound memory while reusing the same seeded shot resamples for every TOF slice and both maps.
    rows_per_chunk = max(1, (48 << 20) // (replicates * 16 * electrons.shape[1]))
    if shot_ids is None:
        shot_ids = shots["ion_frame"] if "gmd2_frame" in shots else shots["electron_shot"]
    for start in range(0, counts.shape[1], rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        draw_indices = bootstrap_shots(shot_ids, shots["segment"], replicates, block, seed)
        draws = np.empty((replicates, *point[:, rows].shape))
        count = 0
        for sample in draw_indices:
            draws[count] = partial_maps(counts[sample, rows], electrons[sample], gmd[sample], band[sample])
            count += 1
        for mode in range(len(COVARIANCE_KEYS)):
            valid = draws[:count, mode][np.isfinite(draws[:count, mode, 0, 0])]
            if len(valid) >= max(2, .9 * replicates):
                results["se"][mode, rows] = np.std(valid, axis=0, ddof=1)
                results["lo"][mode, rows], results["hi"][mode, rows] = np.percentile(valid, [2.5, 97.5], axis=0)
    return results


def write_archive(path, metadata, axes, shots):
    options = {key: int(metadata[key]) for key in ("replicates", "block", "seed")}
    if options["replicates"] < 0 or options["replicates"] == 1 or options["block"] < 1 or options["seed"] < 0:
        raise ValueError("Use zero or at least two bootstrap draws, a positive block length, and a nonnegative seed.")
    results = summarize_maps(shots, **options)
    finite = results["covariance"][np.isfinite(results["covariance"])]
    with NamedTemporaryFile(dir=path.parent, suffix=".h5.tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with h5py.File(temporary, "w") as file:
            file.attrs.update(metadata)
            file.attrs["format"] = FORMAT
            file.attrs["matched"] = len(shots["electron_shot"])
            file.attrs["max_abs_covariance"] = float(np.max(np.abs(finite), initial=0))
            for name, datasets in (("axes", axes), ("shots", shots)):
                group = file.create_group(name)
                for key, data in datasets.items():
                    group.create_dataset(key, data=data, compression="gzip" if data.ndim > 1 else None)
            for index, mode in enumerate(COVARIANCE_KEYS):
                group = file.create_group(f"maps/{mode}")
                for key, data in results.items():
                    group.create_dataset(key, data=data[index], compression="gzip")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_position(folder, output, delay, settings, *, inputs=None):
    tof_edges, electron_windows = map_grids(settings)
    control_windows = four_d_windows(settings)
    windows = control_windows + electron_windows
    validate_energy_coverage(settings, windows)
    scope = {"inputs": inputs} if inputs else {}
    pairs, matched, ids, yields = matched_camera_yields(folder, output, settings, windows, **scope)
    position = decode_ion_shots(folder, delay, output, settings, pairs, **scope)
    counts = ion_tof_histograms(position, tof_edges)
    electron = yields[:, len(control_windows):]
    band = band_signal(yields, control_windows, band_index=0)
    selected = np.isfinite(band) & np.isfinite(yields).all(axis=1)
    matched = matched[selected]
    ion = pairs.ion_index[matched]
    camera = [pairs.camera_frames[c] for c in pairs.camera_index[matched]]
    shots = dict(electron_shot=ids[selected], ion_frame=pairs.ion_numbers[ion], segment=pairs.ion_segment[ion],
                 tof_counts=counts[ion], electron_yields=electron[selected], gmd2_na=pairs.gmd2_na[matched],
                 raw_4d_yield=yields[selected, 0], gmd2_frame=pairs.ion_numbers[pairs.gmd_index[matched]],
                 camera_file=np.array([frame.file.name for frame in camera], dtype=h5py.string_dtype()),
                 camera_row=np.array([frame.row for frame in camera], dtype=np.int64),
                 camera_counter=np.array([frame.counter for frame in camera], dtype=np.int64),
                 clock_residual_us=pairs.residual_us[matched])
    shots["4d_yield"] = band[selected]
    axes = dict(tof_edges_ns=tof_edges,
                electron_edges_ev=np.array([electron_windows[0][0], *(hi for _, hi in electron_windows)]))
    metadata = {key: settings[key] for key in ("ion_root", "electron_root", "source", "band_min", "band_max",
                                               "subtract_background", "replicates", "block", "seed")}
    total = len(pairs.ion_numbers)
    metadata.update(ion_folder=folder.name, electron_folder=output.name, delay_mm=delay,
                    delay_ps=(delay - settings["zero_mm"]) / MM_PER_PS, total=total, processed=len(ids),
                    timing_pairs=pairs.timing_count, electron_backend=settings.get("electron_backend", "pbasex"),
                    settings_json=json.dumps(settings))
    if metadata["electron_backend"] == "pyabel":
        metadata["abel_method"] = settings.get("abel_method", "hansenlaw")
    for key in ("centroid_backend", "picasso_mode", "hgcm_central_recovery"):
        if key in settings:
            metadata[key] = settings[key]
    print(f"{delay:g} mm: {len(matched)}/{total} complete, usable shots "
          f"from {pairs.timing_count} ion–camera timestamp pairs. "
          f"Calculating {counts.shape[1]} × {electron.shape[1]} covariance cells.", flush=True)
    write_archive(output / ARCHIVE, metadata, axes, shots)


def recalculate(source, destination, **options):
    if destination.exists():
        raise FileExistsError(f"Choose a new output path. {destination} already exists.")
    with h5py.File(source, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError("Choose a TOF–electron covariance archive.")
        metadata = dict(file.attrs)
        axes = {key: value[:] for key, value in file["axes"].items()}
        shots = {key: value[:] for key, value in file["shots"].items()}
    metadata.update({key: value for key, value in options.items() if value is not None})
    write_archive(destination, metadata, axes, shots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    position = commands.add_parser("position")
    position.add_argument("ion", type=Path)
    position.add_argument("output", type=Path)
    position.add_argument("delay", type=float)
    position.add_argument("settings", type=json.loads)
    shared_position_arguments(position)
    reuse = commands.add_parser("recalculate", help="Use matched shot arrays from an existing archive.")
    reuse.add_argument("source", type=Path)
    reuse.add_argument("destination", type=Path)
    reuse.add_argument("--replicates", type=int)
    reuse.add_argument("--block", type=int)
    reuse.add_argument("--seed", type=int)
    catalog = commands.add_parser("catalog", help="List metadata for the selected covariance archives.")
    catalog.add_argument("archives", nargs="+", type=Path)
    view = commands.add_parser("view", help="Read axes and values for one covariance map.")
    view.add_argument("archive", type=Path)
    view.add_argument("controls", choices=COVARIANCE_KEYS)
    args = parser.parse_args()
    if args.command == "position":
        run_position(args.ion, args.output, args.delay, args.settings, inputs=position_inputs(args))
    elif args.command == "recalculate":
        recalculate(args.source, args.destination, replicates=args.replicates, block=args.block, seed=args.seed)
    else:
        try:
            if args.command == "catalog":
                entries = archives(None, candidates=args.archives)
                data = [(str(path), meta) for path, meta in entries]
            else:
                data = read_map(args.archive, args.controls)
            print(json.dumps(data, default=lambda value: value.decode("utf-8") if isinstance(value, bytes)
                             else value.tolist()))
        except (OSError, KeyError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
