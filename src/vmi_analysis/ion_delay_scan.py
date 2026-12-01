"""Measure gated transverse ion momenta across a TPX3 delay scan."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from math import isfinite
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import atomic_mass, electron_mass, physical_constants

from .ion_momenta import COORDINATES, MOMENTUM_BINS, position_blocks, valid_positions
from . import ion_pipeline
from .ion_pipeline import MM_PER_PS, positions
from .ion_pipeline_backend import LUNA_DEFAULTS, arrivals_at_position, decoded_position, fit_peak, select_frames


CSV_NAME = "ion-delay-energy.csv"
FIGURE_NAME = "ion-delay-energy.png"
ENERGY_LABEL = "Estimated mean kinetic energy (eV)"
DEFAULT_MOMENTUM_SLOPE = 47.72
COLUMNS = ("folder", "delay_mm", "delay_ps", "count", "mean_energy_ev", "image", "status")


def validate(options):
    fields = ("tof_low", "tof_high", "mass_u", "center_x", "center_y", "mm_per_pixel", "momentum_slope", "zero_mm")
    if any(options.get(key) is None or not isfinite(options[key]) for key in fields):
        raise ValueError("Enter finite TOF limits, ion mass, detector calibration, and delay zero.")
    if not 0 < options["tof_low"] < options["tof_high"]:
        raise ValueError("Enter an increasing positive TOF range.")
    if min(options[key] for key in ("mass_u", "mm_per_pixel", "momentum_slope")) <= 0:
        raise ValueError("Ion mass, detector scale, and momentum slope must be positive.")
    if options["source"] not in COORDINATES:
        raise ValueError("Choose raw pixel hits or clustered events.")
    if type(options["workers"]) is not int or not 1 <= options["workers"] <= 8:
        raise ValueError("Choose between 1 and 8 parallel delay positions.")


def momentum_blocks(segments, options):
    low, high = options["tof_low"], options["tof_high"]
    center_x, center_y = options["center_x"], options["center_y"]
    momentum_per_pixel = options["momentum_slope"] * options["mm_per_pixel"]
    for path, triggers, _, _ in segments:
        with h5py.File(path, "r") as dump:
            for x, y, tof in position_blocks(dump, options["source"], triggers):
                keep = valid_positions(x, y) & (tof >= low) & (tof <= high)
                if keep.any():
                    yield ((x[keep].astype(float) - center_x) * momentum_per_pixel,
                           (y[keep].astype(float) - center_y) * momentum_per_pixel)


def energy_ev_from_proxy(proxy, mass_u):
    """Convert 3/4 of mean squared transverse momentum in a.u. to eV."""
    mass_in_electron_masses = mass_u * (atomic_mass / electron_mass)
    return (proxy / mass_in_electron_masses) * physical_constants["Hartree energy in eV"][0]


def measure(segments, options):
    count, sum_squared, extent = 0, 0.0, 1.0
    for px, py in momentum_blocks(segments, options):
        count += len(px)
        sum_squared += np.dot(px, px) + np.dot(py, py)
        extent = max(extent, np.abs(px).max(), np.abs(py).max())
    if not isfinite(sum_squared):
        raise ValueError("Momentum values overflowed. Check the detector calibration and ion mass.")
    edges = np.linspace(-extent, extent, MOMENTUM_BINS + 1)
    image = np.zeros((MOMENTUM_BINS, MOMENTUM_BINS), dtype=np.int64)
    if count:
        for px, py in momentum_blocks(segments, options):
            image += np.histogram2d(py, px, bins=edges)[0].astype(np.int64)
    energy_ev = energy_ev_from_proxy(0.75 * (sum_squared / count), options["mass_u"]) if count else None
    return count, energy_ev, edges, image


def new_figure(size):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.add_subplot()


def save_map(path, row, edges, image, options):
    figure, ax = new_figure((6.5, 5.8))
    mapped = ax.pcolormesh(edges, edges, image, cmap="viridis")
    figure.colorbar(mapped, ax=ax, label="Counts per bin")
    ax.set(xlabel="pₓ (a.u.)", ylabel="pᵧ (a.u.)", aspect="equal")
    energy = row["mean_energy_ev"]
    value = f"{energy:.6g} eV" if energy is not None else "unavailable"
    ax.set_title(f"{row['folder']} · {row['delay_mm']:.6g} mm · {row['delay_ps']:.6g} ps\n"
                 f"N = {row['count']:,} · Estimated mean kinetic energy = {value}\n"
                 f"TOF gate {options['tof_low']:.6g}–{options['tof_high']:.6g} ns · "
                 f"Momentum slope {options['momentum_slope']:.6g} a.u./mm")
    if not row["count"]:
        ax.text(0.5, 0.5, "No hits in the TOF gate", transform=ax.transAxes,
                ha="center", va="center", color="white")
    figure.savefig(path, dpi=150)


def save_scan(path, rows, zero_mm):
    figure, ax = new_figure((9, 4.8))
    ax.plot([row["delay_ps"] for row in rows],
            [row.get("mean_energy_ev") for row in rows], marker="o", markersize=4)
    if not any(row.get("mean_energy_ev") is not None for row in rows):
        ax.set_xlim(rows[0]["delay_ps"] - 1, rows[-1]["delay_ps"] + 1)
        ax.text(0.5, 0.5, "No gated momentum measurements", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Delay time (ps)", ylabel=ENERGY_LABEL)
    top = ax.secondary_xaxis("top", functions=(lambda ps: ps * MM_PER_PS + zero_mm,
                                                lambda mm: (mm - zero_mm) / MM_PER_PS))
    top.set_xlabel("Delay position (mm)")
    ax.grid(alpha=0.25)
    figure.savefig(path, dpi=150)


def measure_peak_yields(delay, segments, source, options):
    position = arrivals_at_position(delay, segments, source)
    selected = (select_frames(position, options) if options["gate_gmd"]
                else np.ones(len(position.gmd2_na), dtype=bool))
    return list(ion_pipeline.measure(position, options, selected, fit_peak))


def run(root, output, options):
    options = dict(LUNA_DEFAULTS, workers=1, keep_dumps=False, zero_mm=0,
                   momentum_slope=DEFAULT_MOMENTUM_SLOPE,
                   wsl_distribution="", wsl_executable="") | options
    validate(options)
    yield_options = options.get("peak_yields")
    if yield_options is not None:
        ion_pipeline.validate_settings(yield_options)
        if yield_options.get("weight_by_gmd2"):
            raise ValueError("Use Ion Pipeline for scan-wide GMD2 weighting.")
    points = positions(root)
    if not points:
        raise ValueError("No delay-position folders were found.")
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(options, dataset_name=root.resolve().name)
    (output / "settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False), encoding="utf-8")

    def process(task):
        index, (delay, folder) = task
        print(f"[{index}/{len(points)}] {folder.name}", flush=True)
        row = {"folder": folder.name}
        distribution = None
        yield_rows = []
        try:
            with decoded_position(folder, delay, output, options) as (delay, segments):
                segments = list(segments)
                if yield_options is not None:
                    try:
                        yield_rows = measure_peak_yields(delay, segments, options["source"], yield_options)
                    except (OSError, ValueError, RuntimeError) as exc:
                        yield_rows = [dict(peak=peak["name"], delay_mm=delay, status=str(exc))
                                      for peak in yield_options["peaks"]]
                count, energy, edges, image = measure(segments, options)
            row.update(count=count, mean_energy_ev=energy, image=f"momentum-{index:04d}.png",
                       status="OK" if count else "No hits in the TOF gate.")
            distribution = edges, image
        except (OSError, ValueError, RuntimeError) as exc:
            row["status"] = str(exc)
            if yield_options is not None and not yield_rows:
                yield_rows = [dict(peak=peak["name"], delay_mm=delay, status=str(exc))
                              for peak in yield_options["peaks"]]
        row.update(delay_mm=delay, delay_ps=(delay - options["zero_mm"]) / MM_PER_PS)
        return row, distribution, [dict(peak_row, folder=folder.name) for peak_row in yield_rows]

    rows, yields = [], []
    with ThreadPoolExecutor(max_workers=options["workers"]) as executor:
        for completed, (row, distribution, peak_rows) in enumerate(executor.map(process, enumerate(points, 1)), 1):
            yields.extend(peak_rows)
            if distribution is not None:
                image_path = output / row["image"]
                edges, counts = distribution
                np.savez_compressed(image_path.with_suffix(".npz"), edges=edges, counts=counts)
                save_map(image_path, row, edges, counts, options)
            rows.append(row)
            print(f"  {row['folder']}: {row['status']}", flush=True)
            print(f"Delay positions processed: {completed}/{len(points)}", flush=True)
    rows.sort(key=lambda row: (row["delay_mm"], row["folder"]))
    with (output / CSV_NAME).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if yield_options is not None:
        with (output / ion_pipeline.CSV_NAME).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, ion_pipeline.COLUMNS)
            writer.writeheader()
            writer.writerows(sorted(yields, key=lambda row: (row["delay_mm"], row["folder"])))
    save_scan(output / FIGURE_NAME, rows, options["zero_mm"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for run outputs")
    parser.add_argument("--settings", type=json.loads, required=True, help="JSON run settings")
    args = parser.parse_args()
    run(args.input, args.output_dir, args.settings)


if __name__ == "__main__":
    main()
