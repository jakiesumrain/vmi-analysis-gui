"""Generate PyAbel spectra and shot-bootstrap uncertainty from corrected checkpoints."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryFile

import h5py
import numpy as np
from tqdm import tqdm

from .centroiding.plot_data import load_plot_data, save_plot_data
from .circularization.checkpoint import event_pixels
from .imaging.abel_methods import quadrant_transform_options
from .pes import (ABEL_METHODS, BETA_ORDERS, QUADRANT_ORDER, SPECTRUM_DENSITY_VERSION, SYMMETRY_AXES, Geometry,
                  _analyze_image, anisotropy_values, integrate_spectral_bins, parse_quadrants)
from .pes_slice import slice_weights, summarize_sectors

DEFAULT_REPLICATES = 1000
DEFAULT_SEED = 42
DEFAULT_CONFIDENCE = 0.95
MIN_VALID_BETA = 0.90
CHUNK_SIZE = 250_000


def source_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def _chunks(size, step=CHUNK_SIZE):
    for start in range(0, size, step):
        yield slice(start, min(start + step, size))


def _checkpoint_geometry(source, rotation):
    if source.attrs.get("schema_version") != 1:
        raise ValueError("Choose a schema-1 corrected checkpoint from Circularize.")
    geometry = source["geometry"]
    attrs = geometry.attrs
    if (attrs.get("coordinate_units"), attrs.get("x_direction"), attrs.get("y_direction")) != (
            "detector_pixel", "right", "down"):
        raise ValueError("The corrected checkpoint has unsupported detector coordinates.")
    resolution = float(attrs["resolution_factor"])
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("The checkpoint resolution factor must be finite and positive.")
    edges = [np.asarray(geometry[key], dtype=float) for key in ("x_edges", "y_edges")]
    for axis in edges:
        if (axis.ndim != 1 or axis.size < 6 or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0) or not np.allclose(np.diff(axis) * resolution, 1)):
            raise ValueError("The checkpoint edges must describe a uniform image grid at its stored resolution.")
    center = np.asarray(attrs["center_xy"], dtype=float)
    if center.shape != (2,):
        raise ValueError("The checkpoint center must contain X and Y.")
    center = (center - [axis[0] for axis in edges]) * resolution - 0.5
    return Geometry(tuple(center), rotation, resolution), edges


def index_checkpoint(path, cache, rotation):
    """Read event columns in chunks and store compact (roster position, flat pixel) pairs."""
    with h5py.File(path, "r") as source:
        geometry, (x_edges, y_edges) = _checkpoint_geometry(source, rotation)
        shot_ids = source["shots/id"][:]
        if shot_ids.ndim != 1 or not shot_ids.size or shot_ids.dtype.kind != "i":
            raise ValueError("The checkpoint needs a nonempty roster of unique integer shot IDs.")
        sorter = np.argsort(shot_ids)
        ordered = shot_ids[sorter]
        if np.any(ordered[1:] == ordered[:-1]):
            raise ValueError("Shot IDs must be unique in the checkpoint roster.")
        frame, x, y = (source[f"events/{key}"] for key in ("shot_id", "x_corrected", "y_corrected"))
        if (frame.ndim != 1 or frame.shape != x.shape or frame.shape != y.shape
                or frame.dtype.kind != "i" or x.dtype.kind != "f" or y.dtype.kind != "f"):
            raise ValueError("The checkpoint needs matching numeric corrected event columns.")
        shape = len(y_edges) - 1, len(x_edges) - 1
        pooled = np.zeros(shape, dtype=np.int64)
        pairs = None
        if cache is not None:
            pairs = cache.create_dataset("events", shape=(len(frame), 2), dtype="i8")
        for part in _chunks(len(frame)):
            ids = frame[part]
            index = np.searchsorted(ordered, ids)
            if np.any(index == len(ordered)) or not np.array_equal(ordered[index], ids):
                raise ValueError("A corrected event refers to a shot outside the checkpoint roster.")
            inside, rows, cols = event_pixels(x[part], y[part], x_edges, y_edges)
            if not inside.all():
                raise ValueError("A corrected event is outside the checkpoint histogram.")
            np.add.at(pooled, (rows, cols), 1)
            if pairs is not None:
                pairs[part, 0] = sorter[index]
                pairs[part, 1] = rows * shape[1] + cols
    return geometry, len(shot_ids), pooled, pairs


def shot_multiplicities(rng, shots, block_length):
    """Draw moving blocks of roster positions, with replacement and without wraparound."""
    if block_length == 1:
        return np.bincount(rng.integers(shots, size=shots), minlength=shots)
    count = (shots + block_length - 1) // block_length
    starts = rng.integers(shots - block_length + 1, size=count)
    selected = (starts[:, None] + np.arange(block_length)).ravel()[:shots]
    return np.bincount(selected, minlength=shots)


def resampled_image(image, pairs, multiplicities):
    image.fill(0)
    flat = image.ravel()
    for part in _chunks(len(pairs)):
        shot, pixel = pairs[part].T
        np.add.at(flat, pixel, multiplicities[shot])
    return image


def bootstrap_settings(replicates, seed, confidence, block_length):
    for value, label, minimum in ((replicates, "Replicates", 2), (seed, "Random seed", 0),
                                  (block_length, "Block length", 1)):
        if (type(value) not in (int, float) or not np.isfinite(value) or value != int(value)
                or not minimum <= value <= np.iinfo(np.int64).max):
            raise ValueError(f"{label} must be an integer of at least {minimum}.")
    if type(confidence) not in (int, float) or not 0 < confidence < 1:
        raise ValueError("Confidence level must be between 0 and 1.")
    return dict(replicates=int(replicates), seed=int(seed), confidence=float(confidence),
                block_length=int(block_length))


def peak_windows(peaks):
    if not isinstance(peaks, (list, tuple)):
        raise ValueError("Supply a list of peak windows.")
    result = []
    for index, peak in enumerate(peaks, 1):
        try:
            center = float(peak["center"])
            low, high = map(float, peak["window"])
            name = peak.get("name") or ""
            number = peak.get("peak", index)
            if not (np.isfinite([low, center, high]).all() and low < center < high and isinstance(name, str)
                    and type(number) is int and number > 0):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Each peak needs finite lower, center, and upper coordinates and an optional name.") from exc
        result.append(dict(peak=number, center=center, window=[low, high], name=name.strip()))
    return sorted(result, key=lambda peak: peak["center"])


def _window_integral(x, values, bounds):
    low, high = bounds
    if low < x[0] or high > x[-1]:
        return np.full(values.shape[:-1], np.nan)
    return integrate_spectral_bins(x, values, bounds)[..., 0]


def observables(energy, intensity, angular, peaks):
    yields = [_window_integral(energy, intensity, peak["window"]) for peak in peaks]
    blocks = [intensity, np.asarray(yields)]
    if angular is not None:
        x, moments = angular
        beta = anisotropy_values(moments)
        window_beta = []
        for peak in peaks:
            low, high = peak["window"]
            if np.count_nonzero((x >= low) & (x <= high)) < 2:
                window_beta.append(np.full(len(moments) - 1, np.nan))
            else:
                window_beta.append(anisotropy_values(_window_integral(x, moments, (low, high))))
        blocks.extend((beta.ravel(), np.asarray(window_beta).ravel()))
    return np.concatenate(blocks)


def _summarize(samples, settings, beta_start):
    count = settings["replicates"]
    tail = (1 - settings["confidence"]) / 2
    result = np.full((4, samples.shape[1]), np.nan)
    for part in _chunks(samples.shape[1], 16):
        for index, column in enumerate(samples[:, part].T, part.start):
            valid = column[np.isfinite(column)]
            result[3, index] = len(valid)
            minimum = max(2, int(np.ceil(MIN_VALID_BETA * count))) if index >= beta_start else 2
            if len(valid) >= minimum:
                result[0, index] = valid.std(ddof=1)
                result[1:3, index] = np.quantile(valid, [tail, 1 - tail])
    return result


def _angular_distributions(central, draws, settings, spectrum_size, peak_count, beta_order):
    """Project paired window yields and β values before discarding the bootstrap draws."""
    angles = np.arange(181)
    basis = np.polynomial.legendre.legvander(np.cos(np.deg2rad(angles)), beta_order)[:, 2::2]
    order_count = beta_order // 2
    # observables() stores yields just after the spectrum and window β values last, by peak.
    beta_start = len(central) - peak_count * order_count
    estimate = np.empty((peak_count, len(angles)))
    summary = np.empty((4, peak_count, len(angles)))
    for peak in range(peak_count):
        start = beta_start + peak * order_count
        orders = slice(start, start + order_count)
        yield_index = spectrum_size + peak
        estimate[peak] = central[yield_index] * (1 + basis @ central[orders]) / (4 * np.pi)
        yields = draws[:, yield_index][:, None]
        betas = draws[:, orders]
        # Bound memory independently of the number of windows and angular samples.
        for part in _chunks(len(angles), 16):
            density = yields * (1 + betas @ basis[part].T) / (4 * np.pi)
            summary[:, peak, part] = _summarize(density, settings, beta_start=0)
    return dict(angles_deg=angles, angular_estimate=estimate, angular_se=summary[0],
                angular_ci_lower=summary[1], angular_ci_upper=summary[2],
                angular_valid_replicates=summary[3].astype(np.int64))


def _analyze(image, geometry, settings, *, return_slice=False):
    return _analyze_image(image, geometry, settings["alpha"], settings["abel_method"], settings["beta_order"],
                          use_quadrants=parse_quadrants(",".join(settings["quadrants"])),
                          symmetry_axis=SYMMETRY_AXES[settings["symmetry_axis"]], return_slice=return_slice)


def pooled_spectrum(path, output, rotation, settings):
    print("[PES] Binning corrected events for the pooled spectrum", flush=True)
    stamp = source_stamp(path)
    geometry, nshots, image, _ = index_checkpoint(path, None, rotation)
    if stamp != source_stamp(path):
        raise ValueError("The checkpoint changed while it was being read. Generate spectra again.")
    radius, energy, intensity, center, angular = _analyze(image, geometry, settings)
    record = dict(path=str(path), center=center, rotation=geometry.angle, resolution=geometry.resolution)
    arrays = dict(r2_0=radius, x_0=energy, y_0=intensity)
    if angular is not None:
        arrays.update(beta_x_0=angular[0], moments_0=angular[1])
    save_plot_data(output, {**settings, "images": [record], "shots": nshots, "checkpoint_stamp": stamp,
                            "density_version": SPECTRUM_DENSITY_VERSION}, **arrays)
    print(f"[PES] {nshots:,} shots · {image.sum():,} electrons · {len(energy)} spectrum samples", flush=True)


def shot_window_yields(path, windows, *, rotation, alpha, method, quadrants, symmetry_axis, selected_shots=None):
    """Integrate PyAbel spectra in the requested shot order, or in roster order by default."""
    options = quadrant_transform_options(",".join(quadrants), symmetry_axis)
    bounds = np.asarray(windows, dtype=float)
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or not bounds.size
            or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Choose finite, increasing electron energy windows.")
    edges = np.unique(bounds)
    indices = np.searchsorted(edges, bounds)
    with TemporaryFile() as scratch, h5py.File(scratch, "w") as cache:
        geometry, nshots, image, events = index_checkpoint(path, cache, rotation)
        with h5py.File(path, "r") as checkpoint:
            shot_ids = checkpoint["shots/id"][:]
        pairs = events[:]
    shot_positions = np.arange(nshots)
    if selected_shots is not None:
        requested = np.asarray(selected_shots)
        if requested.ndim != 1 or requested.dtype.kind not in "iu" or np.unique(requested).size != requested.size:
            raise ValueError("Supply unique integer shot IDs for PyAbel.")
        sorter = np.argsort(shot_ids)
        indices_in_roster = np.searchsorted(shot_ids, requested, sorter=sorter)
        if np.any(indices_in_roster == nshots) or not np.array_equal(shot_ids[sorter[indices_in_roster]], requested):
            raise ValueError("A requested PyAbel shot is missing from the checkpoint roster.")
        shot_positions = sorter[indices_in_roster]
        pairs = pairs[np.isin(pairs[:, 0], shot_positions)]
    # Use a single working image and keep zero-event shots in their roster positions.
    ordered = pairs[np.argsort(pairs[:, 0], kind="stable")]
    offsets = np.r_[0, np.cumsum(np.bincount(ordered[:, 0], minlength=nshots))]

    def spectrum():
        _, energy, intensity, _, _ = _analyze_image(image, geometry, alpha, method, 0, **options)
        # The energy density approaches zero at the origin for a finite 3D density.
        # PyAbel starts the returned spectrum at the first positive radius.
        return np.r_[0., energy], np.r_[0., intensity]

    image.fill(0)
    energy, _ = spectrum()
    if edges[0] < energy[0] or edges[-1] > energy[-1]:
        raise ValueError(f"Electron energy windows must lie within the PyAbel range of "
                         f"{energy[0]:.8g} to {energy[-1]:.8g} eV for this detector and center.")
    yields = np.zeros((len(shot_positions), len(bounds)))
    for row, shot in enumerate(tqdm(shot_positions, desc="PyAbel shot yields")):
        pixels = ordered[offsets[shot]:offsets[shot + 1], 1]
        if not pixels.size:
            continue
        image.fill(0)
        np.add.at(image.ravel(), pixels, 1)
        _, intensity = spectrum()
        areas = integrate_spectral_bins(energy, intensity, edges)
        cumulative = np.r_[0., np.cumsum(areas)]
        yields[row] = cumulative[indices[:, 1]] - cumulative[indices[:, 0]]
    return shot_ids[shot_positions], yields


def _joint_bootstrap(output, meta, arrays, image, pairs, geometry, model, settings):
    from .pes_joint import joint_model, save_joint, window_curves

    model = joint_model(**model)
    if not meta["beta_order"]:
        raise ValueError("Enable β extraction before simultaneous fitting.")
    peaks = model["peaks"]
    x = arrays["beta_x_0"]
    low, high = model["region"]
    keep = (x >= low) & (x <= high)
    all_orders = np.arange(0, meta["beta_order"]+1, 2)
    orders = all_orders[all_orders <= model["max_order"]]
    count = settings["replicates"]
    data = np.empty((count+1, len(orders), int(keep.sum())))
    reference = np.empty((count+1, len(peaks), len(all_orders)))
    rng = np.random.default_rng(settings["seed"])
    for i in tqdm(range(count+1), desc="PyAbel component spectra"):
        if i == 0:
            energy, intensity, moments = arrays["x_0"], arrays["y_0"], arrays["moments_0"]
        else:
            weights = shot_multiplicities(rng, meta["shots"], settings["block_length"])
            _, energy, intensity, _, (grid, moments) = _analyze(
                resampled_image(image, pairs, weights), geometry, meta)
            if not np.array_equal(grid, x):
                raise ValueError("The PyAbel grid changed during the bootstrap.")
        data[i] = moments[:len(orders), keep]
        # The existing window estimator integrates the speed spectrum for yield
        # and takes ratios of integrated harmonics for the angular terms.
        values = observables(energy, intensity, (x, moments), peaks)
        reference[i, :, 0] = values[len(energy):len(energy)+len(peaks)]
        beta = values[-len(peaks)*(len(all_orders)-1):].reshape(len(peaks), -1)
        reference[i, :, 1:] = beta * reference[i, :, :1]
    save_joint(output, dict(meta, engine="PyAbel"), model, settings, x[keep], orders, data,
               window_curves(reference, all_orders))


def bootstrap(path, output, pooled, peaks, settings, *, joint=None):
    meta, arrays = load_plot_data(pooled)
    if meta.get("density_version") != SPECTRUM_DENSITY_VERSION:
        raise ValueError("Generate a new pooled spectrum before running a density-based bootstrap.")
    if (not meta.get("checkpoint_stamp") or Path(meta["images"][0]["path"]).resolve() != path.resolve()
            or meta["checkpoint_stamp"] != source_stamp(path)):
        raise ValueError("The corrected checkpoint changed. Generate its pooled spectrum and fit again.")
    with TemporaryFile() as scratch, h5py.File(scratch, "w") as cache:
        print("[PES] Indexing corrected events for shot resampling", flush=True)
        geometry, nshots, image, pairs = index_checkpoint(path, cache, meta["images"][0]["rotation"])
        if meta["checkpoint_stamp"] != source_stamp(path):
            raise ValueError("The checkpoint changed while it was being read. Generate spectra again.")
        if settings["block_length"] > nshots:
            raise ValueError("Block length cannot exceed the number of shots.")
        energy, intensity = arrays["x_0"], arrays["y_0"]
        if any(low < energy[0] or high > energy[-1] for low, high in (peak["window"] for peak in peaks)):
            raise ValueError("Every peak window must lie inside the native spectrum.")
        if joint:
            if settings["block_length"] >= nshots:
                raise ValueError("Choose a bootstrap block shorter than the shot sequence.")
            if peak_windows(joint["peaks"]) != peaks:
                raise ValueError("Component seeds do not match the peak windows.")
            return _joint_bootstrap(output, meta, arrays, image, pairs, geometry, joint, settings)
        angular = (arrays["beta_x_0"], arrays["moments_0"]) if meta["beta_order"] else None
        central = observables(energy, intensity, angular, peaks)
        sectors = None
        if angular is not None and peaks:
            weights = [slice_weights(peak["window"], meta["alpha"], geometry.resolution) for peak in peaks]
            sectors = cache.create_dataset("sectors", shape=(settings["replicates"] + 1, len(peaks), 180),
                                           dtype="f8", chunks=(min(32, settings["replicates"]), 1, 180))
            pooled_slice = _analyze(image, geometry, meta, return_slice=True)[-1]
            sectors[0] = np.array([w.sample(pooled_slice) for w in weights])
            del pooled_slice
        draws = cache.create_dataset("observables", shape=(settings["replicates"], len(central)), dtype="f8",
                                     chunks=(min(settings["replicates"], 32), min(len(central), 128)))
        rng = np.random.default_rng(settings["seed"])
        for draw in tqdm(range(settings["replicates"]), desc="PyAbel shot bootstrap"):
            multiplicities = shot_multiplicities(rng, nshots, settings["block_length"])
            sample = _analyze(resampled_image(image, pairs, multiplicities), geometry, meta,
                              return_slice=sectors is not None)
            _, grid, values, _, moments = sample[:5]
            if sectors is not None:
                sectors[draw + 1] = np.array([w.sample(sample[5]) for w in weights])
            del sample
            if not np.array_equal(grid, energy) or (angular is not None and not np.array_equal(moments[0], angular[0])):
                raise ValueError("The PyAbel grid changed during the bootstrap.")
            draws[draw] = observables(grid, values, moments, peaks)
        summary = _summarize(draws, settings, len(energy) + len(peaks))
        distributions = {}
        if sectors is not None:
            distributions = _angular_distributions(central, draws, settings, len(energy), len(peaks), meta["beta_order"])
            distributions.update(summarize_sectors(sectors, settings["confidence"]))
    data = dict(energy=energy, estimate=central, se=summary[0], ci_lower=summary[1], ci_upper=summary[2],
                valid_replicates=summary[3].astype(np.int64), **distributions)
    if angular is not None:
        data["beta_energy"] = angular[0]
    save_plot_data(output, dict(meta, bootstrap=settings, peaks=peaks, minimum_valid_beta_fraction=MIN_VALID_BETA), **data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pooled", type=Path, help="Run bootstrap using this pooled spectrum bundle")
    parser.add_argument("--peaks", type=json.loads, default=[])
    parser.add_argument("--joint", type=json.loads, help="Shared Legendre fit model as JSON")
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--block-length", type=int, default=1)
    parser.add_argument("--rotation", type=float, default=0)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--abel-method", choices=ABEL_METHODS, default="hansenlaw")
    parser.add_argument("--beta-order", type=int, choices=BETA_ORDERS, default=0)
    parser.add_argument("--quadrants", default=",".join(QUADRANT_ORDER))
    parser.add_argument("--symmetry-axis", choices=SYMMETRY_AXES, default="none")
    args = parser.parse_args(argv)
    try:
        if args.output.suffix.lower() != ".npz" or args.output.resolve() in (
                args.checkpoint.resolve(), args.pooled.resolve() if args.pooled else None):
            raise ValueError("Choose a distinct .npz output file.")
        if args.pooled:
            settings = bootstrap_settings(args.replicates, args.seed, args.confidence, args.block_length)
            bootstrap(args.checkpoint, args.output, args.pooled, peak_windows(args.peaks), settings, joint=args.joint)
        elif args.joint:
            raise ValueError("Simultaneous fitting requires a pooled checkpoint spectrum.")
        else:
            if args.alpha is not None and (not np.isfinite(args.alpha) or args.alpha <= 0):
                raise ValueError("Alpha must be finite and positive.")
            selected = parse_quadrants(args.quadrants)
            quadrants = [name for name, keep in zip(QUADRANT_ORDER, selected) if keep]
            settings = dict(alpha=args.alpha, abel_method=args.abel_method, beta_order=args.beta_order,
                            quadrants=quadrants, symmetry_axis=args.symmetry_axis)
            pooled_spectrum(args.checkpoint, args.output, args.rotation, settings)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"PyAbel checkpoint: {exc}\n")


if __name__ == "__main__":
    main()
