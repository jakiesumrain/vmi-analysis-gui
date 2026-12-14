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
SHIFT_KEYS = ("lag_matched", "lag_minus", "lag_plus")


def validate_options(ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block, seed):
    for (lo, hi), name in ((ion_gate, "ion TOF gate"), (electron_band, "electron energy band")):
        if not isfinite(lo) or not isfinite(hi) or not 0 <= lo < hi:
            raise ValueError(f"Enter finite, increasing bounds for the {name}.")
    if lag < 1:
        raise ValueError("Enter a positive shifted-shot lag.")
    if any(value is not None and not isfinite(value) for value in (reference_mm, zero_mm)):
        raise ValueError("Reference and zero-delay stage positions must be finite.")
    validate_bootstrap(replicates, block, seed)


def gmd2_residuals(ion, electron, gmd2, *, sample=slice(None)):
    """Fit the GMD2 trends on the sample and evaluate them on the original rows."""
    centered = gmd2 - gmd2[sample].mean()
    length = np.linalg.norm(centered[sample])
    if length == 0:
        return np.full((len(gmd2), 2), np.nan)
    centered /= length
    signals = np.column_stack((ion - ion[sample].mean(), electron - electron[sample].mean()))
    sampled_signals = signals[sample]
    residuals = signals - np.outer(centered, centered[sample] @ sampled_signals)
    tolerance = np.finfo(float).eps * len(sampled_signals) * np.linalg.norm(sampled_signals, axis=0)
    residuals[:, np.linalg.norm(residuals[sample], axis=0) <= tolerance] = 0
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


def shifted_centers(ids, segments, lag):
    """Find the common ion rows with both electron neighbors in the same shot run."""
    return np.concatenate([run[lag:-lag] for run in contiguous_shot_runs(ids, segments)])


def shifted_check(residuals, centers, lag):
    ion, electron = residuals.T
    return [correlation(ion[centers], electron[centers + offset]) for offset in (0, -lag, lag)]


def bootstrap_uncertainty(estimate, draws, replicates):
    if estimate is None:
        return None, None, None
    values = np.asarray(draws, dtype=float)
    valid = values[np.isfinite(values)]
    if len(valid) < max(2, .9 * replicates):
        return None, None, None
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return float(valid.std(ddof=1)), float(lo), float(hi)


def acquisition_statistics(ion, electron, gmd2, ids, segments, *, lag, replicates, block, seed):
    centers = shifted_centers(ids, segments, lag)
    residuals = gmd2_residuals(ion, electron, gmd2) if len(gmd2) >= 3 else np.empty((0, 2))
    r = correlation(*residuals.T)
    shifted = shifted_check(residuals, centers, lag)
    draws = []
    offset_draws = []
    if r is not None:
        eligible = np.zeros(len(ids), dtype=bool)
        eligible[centers] = True
        for sample in bootstrap_shots(ids, segments, replicates, block, seed):
            sample = np.asarray(sample)
            draw_residuals = gmd2_residuals(ion, electron, gmd2, sample=sample)
            draws.append(correlation(*draw_residuals[sample].T))
            # Apply offsets in the original shot order, never across a resampled block boundary.
            offset_draws.append(shifted_check(draw_residuals, sample[eligible[sample]], lag))
    se, lo, hi = bootstrap_uncertainty(r, draws, replicates)
    result = dict(correlation=r, se=se, lo95=lo, hi95=hi, lag_shots=len(centers))
    for i, (key, estimate) in enumerate(zip(SHIFT_KEYS, shifted, strict=True)):
        se, lo, hi = bootstrap_uncertainty(estimate, [draw[i] for draw in offset_draws], replicates)
        result.update({key: estimate, f"{key}_se": se, f"{key}_lo95": lo, f"{key}_hi95": hi})
    return result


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

    statistics = acquisition_statistics(ion, electron, gmd2, ids, segments, lag=lag,
                                        replicates=replicates, block=block, seed=seed)
    return dict(archive=str(path), delay_mm=delay_mm, paired_shots=n, **statistics)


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


def analyze(scans, ion_gate, electron_band, *, lag, reference_mm, zero_mm, replicates, block, seed,
            archive_groups=None):
    validate_options(ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block, seed)
    if archive_groups is not None and len(archive_groups) != len(scans):
        raise ValueError("Supply one archive group per covariance run.")
    # Resolve each source once. The same archive cannot supply two independent repeats.
    sources = []
    seen = set()
    for index, path in enumerate(scans):
        try:
            if archive_groups is None:
                archives = archive_sources(path)
            else:
                candidates = [Path(archive) for archive in archive_groups[index]]
                if any(candidate.resolve() != candidate for candidate in candidates):
                    raise ValueError("A selected archive changed paths. Select the run folder again.")
                archives = archive_sources(path, candidates=candidates)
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
    parser.add_argument("--archive-groups", type=json.loads, help=argparse.SUPPRESS)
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
                         block=args.block, seed=args.seed, archive_groups=args.archive_groups)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir, prefix=".delay-feature-") as temporary:
            staged = Path(temporary) / RESULT_NAME
            staged.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
            staged.replace(args.output_dir / RESULT_NAME)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
