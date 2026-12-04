"""Track a paired ion–electron feature across delays and independent scans."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .ion_gated_electron_spectra import (DEFAULT_BLOCK, DEFAULT_REPLICATES, DEFAULT_SEED,
                                        archive_sources, gate_bins, read_axis, validate_bootstrap)
from .shot_covariance import bootstrap_shots, contiguous_shot_runs
from .tof_energy_covariance import FORMAT


RESULT_NAME = "delay-feature-covariance.json"
DEFAULT_ION_GATE = (9800., 10100.)
DEFAULT_ELECTRON_BAND = (0., 15.)
DEFAULT_LAG = 1


def validate_options(ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block, seed):
    for (lo, hi), name in ((ion_gate, "ion TOF gate"), (electron_band, "electron energy band")):
        if not isfinite(lo) or not isfinite(hi) or not 0 <= lo < hi:
            raise ValueError(f"Enter finite, increasing bounds for the {name}.")
    if lag < 1:
        raise ValueError("Enter a positive shifted-shot lag.")
    if any(value is not None and not isfinite(value) for value in (reference_mm, zero_mm)):
        raise ValueError("Reference and zero-delay stage positions must be finite.")
    validate_bootstrap(replicates, block, seed)


def gmd2_residuals(ion, electron, gmd2):
    """Remove the fitted linear GMD2 trend from each signal."""
    centered = gmd2 - gmd2.mean()
    length = np.linalg.norm(centered)
    if length == 0:
        return np.full((len(gmd2), 2), np.nan)
    centered /= length
    signals = np.column_stack((ion - ion.mean(), electron - electron.mean()))
    residuals = signals - np.outer(centered, centered @ signals)
    tolerance = np.finfo(float).eps * len(gmd2) * np.linalg.norm(signals, axis=0)
    residuals[:, np.linalg.norm(residuals, axis=0) <= tolerance] = 0
    return residuals


def correlation(ion, electron):
    if len(ion) < 3:
        return None
    ion = ion - ion.mean()
    electron = electron - electron.mean()
    denominator = np.linalg.norm(ion) * np.linalg.norm(electron)
    if not isfinite(denominator) or denominator == 0:
        return None
    return float(np.clip((ion @ electron) / denominator, -1., 1.))


def shifted_check(residuals, ids, segments, lag):
    """Compare all three offsets on the same rows, with no wrap or gap crossing."""
    centers = np.concatenate([run[lag:-lag] for run in contiguous_shot_runs(ids, segments)])
    ion, electron = residuals.T
    return {"lag_shots": len(centers), "lag_matched": correlation(ion[centers], electron[centers]),
            "lag_minus": correlation(ion[centers], electron[centers - lag]),
            "lag_plus": correlation(ion[centers], electron[centers + lag])}


def analyze_archive(path, ion_gate, electron_band, *, lag, replicates, block, seed):
    with h5py.File(path, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError("Choose a saved TOF–electron covariance archive.")
        tof = read_axis(file, "tof_edges_ns")
        energy = read_axis(file, "electron_edges_ev")
        (ion_start,), (ion_stop,) = gate_bins(tof, [("Ion TOF", *ion_gate)])
        (electron_start,), (electron_stop,) = gate_bins(energy, [("Electron band", *electron_band)],
                                                        axis="electron energy", unit="eV")
        shots = file["shots"]
        ion = shots["tof_counts"][:, ion_start:ion_stop].sum(axis=1, dtype=float)
        electron = shots["electron_yields"][:, electron_start:electron_stop].sum(axis=1, dtype=float)
        gmd2, ids, segments = (shots[key][:] for key in ("gmd2_na", "ion_frame", "segment"))
        delay_mm = float(file.attrs["delay_mm"])
    n = len(gmd2)
    if not isfinite(delay_mm) or any(values.shape != (n,) or not np.isfinite(values).all()
                                    for values in (ion, electron, gmd2, ids, segments)):
        raise ValueError("The archive has invalid shot rows or a missing stage position.")

    residuals = gmd2_residuals(ion, electron, gmd2) if n >= 3 else np.empty((0, 2))
    r = correlation(*residuals.T)
    draws = []
    if r is not None:
        for sample in bootstrap_shots(ids, segments, replicates, block, seed):
            draw = correlation(*gmd2_residuals(ion[sample], electron[sample], gmd2[sample]).T)
            if draw is not None:
                draws.append(draw)
    lo, hi = (map(float, np.percentile(draws, [2.5, 97.5]))
              if len(draws) >= max(2, .9 * replicates) else (None, None))
    diagnostic = shifted_check(residuals, ids, segments, lag) if n >= 3 else dict(
        lag_shots=0, lag_matched=None, lag_minus=None, lag_plus=None)
    return dict(archive=str(path), delay_mm=delay_mm, paired_shots=n, correlation=r, lo95=lo, hi95=hi, **diagnostic)


def reference_differences(scans, reference_mm, *, replicates, seed):
    """Pair each scan with its own reference and weight scans equally at each stage."""
    if reference_mm is None:
        return []
    by_delay = defaultdict(list)
    for scan in scans:
        rows = scan["acquisitions"]
        reference = [row["correlation"] for row in rows
                     if row["delay_mm"] == reference_mm and row["correlation"] is not None]
        if not reference:
            continue
        scan["reference_correlation"] = float(np.mean(reference))
        scan_delays = defaultdict(list)
        for row in rows:
            if row["correlation"] is not None:
                row["delta_r"] = row["correlation"] - scan["reference_correlation"]
                scan_delays[row["delay_mm"]].append(row["delta_r"])
        for delay, values in scan_delays.items():
            by_delay[delay].append(float(np.mean(values)))
    if not by_delay:
        raise ValueError(f"No scan has a usable correlation at the reference stage position {reference_mm:g} mm.")

    rng = np.random.default_rng(seed)
    summary = []
    for delay, paired in sorted(by_delay.items()):
        lo = hi = None
        if len(paired) >= 2 and replicates:
            draws = rng.choice(paired, size=(replicates, len(paired)), replace=True).mean(axis=1)
            lo, hi = map(float, np.percentile(draws, [2.5, 97.5]))
        summary.append(dict(delay_mm=delay, mean_delta_r=float(np.mean(paired)), repeats=len(paired),
                            lo95=lo, hi95=hi))
    return summary


def analyze(scans, ion_gate, electron_band, *, lag, reference_mm, zero_mm, replicates, block, seed):
    validate_options(ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block, seed)
    # Resolve each source once. The same archive cannot supply two independent repeats.
    sources = []
    seen = set()
    for path in scans:
        try:
            archives = archive_sources(path)
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        sources.append((path, archives))
        for archive in archives:
            resolved = archive.resolve()
            if resolved in seen:
                raise ValueError(f"The same archive appears in more than one scan: {archive}")
            seen.add(resolved)

    runs = []
    processed = 0
    for path, archives in sources:
        acquisitions = []
        for archive in archives:
            try:
                result = analyze_archive(archive, ion_gate, electron_band, lag=lag, replicates=replicates,
                                         block=block, seed=seed)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{archive.parent.name}/{archive.name}: {exc}") from exc
            acquisitions.append(result)
            processed += 1
            print(f"{processed * 100 // len(seen)}% | {archive.parent.name}: {result['paired_shots']:,} paired shots.",
                  flush=True)
        runs.append(dict(path=str(path), acquisitions=acquisitions))
    differences = reference_differences(runs, reference_mm, replicates=replicates, seed=seed)
    return dict(runs=runs, differences=differences, reference_mm=reference_mm, zero_mm=zero_mm, lag=lag,
                ion_gate=ion_gate, electron_band=electron_band, replicates=replicates, block=block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="Saved covariance scan. Repeat for independent scans.")
    parser.add_argument("--ion-gate", nargs=2, type=float, default=DEFAULT_ION_GATE, metavar=("LOW_NS", "HIGH_NS"))
    parser.add_argument("--electron-band", nargs=2, type=float, default=DEFAULT_ELECTRON_BAND,
                        metavar=("LOW_EV", "HIGH_EV"))
    parser.add_argument("--lag", type=int, default=DEFAULT_LAG)
    parser.add_argument("--reference-mm", type=float)
    parser.add_argument("--zero-mm", type=float)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = analyze(args.run, args.ion_gate, args.electron_band, lag=args.lag,
                         reference_mm=args.reference_mm, zero_mm=args.zero_mm, replicates=args.replicates,
                         block=args.block, seed=args.seed)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir, prefix=".delay-feature-") as temporary:
            staged = Path(temporary) / RESULT_NAME
            staged.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
            staged.replace(args.output_dir / RESULT_NAME)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
