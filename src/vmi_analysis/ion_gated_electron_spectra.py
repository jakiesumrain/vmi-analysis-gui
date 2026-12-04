"""Extract electron partial covariance spectra from saved TOF covariance archives."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .tof_energy_covariance import ARCHIVE, FORMAT, MAX_MAP_CELLS, archives, summarize_maps


RESULT_NAME = "ion-gated-electron-spectra.npz"
DEFAULT_REPLICATES = 1000
DEFAULT_BLOCK = 10
DEFAULT_SEED = 0


def archive_sources(path):
    if path.is_file():
        return (path,)
    if not path.is_dir():
        raise ValueError("The selected archive or run folder does not exist.")
    if (direct := path / ARCHIVE).is_file():
        return (direct,)
    entries = archives(path)
    if not entries:
        raise ValueError("No saved TOF–electron covariance archives were found in this run folder.")
    return tuple(source for source, _ in entries)


def parse_gates(text):
    """Read one named TOF interval per line, with bounds in nanoseconds."""
    gates = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            name, lo, hi = (value.strip() for value in next(csv.reader([line], strict=True)))
            lo, hi = float(lo), float(hi)
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"Gate line {line_number} needs a name, lower TOF, and upper TOF.") from exc
        if not name or not isfinite(lo) or not isfinite(hi) or not 0 <= lo < hi:
            raise ValueError(f"Gate line {line_number} needs a name and finite, increasing TOF bounds in ns.")
        if any(name == gate[0] for gate in gates):
            raise ValueError(f"Give each TOF gate a unique name. {name!r} appears more than once.")
        gates.append((name, lo, hi))
    if not gates:
        raise ValueError("Enter at least one TOF gate.")
    return gates


def validate_bootstrap(replicates, block, seed):
    if replicates < 0 or replicates == 1 or block < 1 or seed < 0:
        raise ValueError("Use zero or at least two bootstrap draws, a positive block length, and a nonnegative seed.")


def gate_bins(edges, gates, *, axis="TOF", unit="ns"):
    starts, stops = [], []
    for name, lo, hi in gates:
        bounds = np.array([lo, hi])
        indices = np.abs(bounds[:, None] - edges).argmin(axis=1)
        nearest = edges[indices]
        for bound in bounds[~np.isclose(nearest, bounds, rtol=1e-12, atol=1e-9)]:
            right = np.searchsorted(edges, bound)
            if 0 < right < len(edges):
                detail = f"{bound:.10g} {unit} is between {edges[right - 1]:.10g} and {edges[right]:.10g} {unit}."
            else:
                detail = f"{bound:.10g} {unit} is outside {edges[0]:.10g}–{edges[-1]:.10g} {unit}."
            raise ValueError(f"Gate {name!r} must span whole saved {axis} bins. {detail}")
        if indices[0] == indices[1]:
            raise ValueError(f"Gate {name!r} must span at least one whole saved {axis} bin.")
        starts.append(indices[0])
        stops.append(indices[1])
    return np.array(starts), np.array(stops)


def read_axis(file, key):
    edges = file[f"axes/{key}"][:]
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
        raise ValueError(f"The archive has invalid bin edges for {key}.")
    return edges


def extract(archive, gates, *, replicates, block, seed):
    validate_bootstrap(replicates, block, seed)
    with h5py.File(archive, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError("Choose a saved TOF–electron covariance archive.")
        tof_edges = read_axis(file, "tof_edges_ns")
        energy_edges = read_axis(file, "electron_edges_ev")
        starts, stops = gate_bins(tof_edges, gates)
        if len(gates) * (len(energy_edges) - 1) > MAX_MAP_CELLS:
            raise ValueError(f"Choose fewer gates for at most {MAX_MAP_CELLS:,} spectrum bins.")
        counts = file["shots/tof_counts"][:]
        shots = {key: file[f"shots/{key}"][:] for key in ("electron_yields", "gmd2_na", "4d_yield", "segment")}
        # Use the ion frame order so the bootstrap breaks at missing ion shots in older archives too.
        ids = file["shots/ion_frame"][:]
        delay_mm = float(file.attrs.get("delay_mm", np.nan))
        source = str(file.attrs.get("source", ""))

    n = len(shots["gmd2_na"])
    if (counts.shape != (n, len(tof_edges) - 1)
            or shots["electron_yields"].shape != (n, len(energy_edges) - 1)
            or ids.shape != (n,) or any(shots[key].shape != (n,) for key in ("gmd2_na", "4d_yield", "segment"))):
        raise ValueError("The saved shot arrays and bin edges have different lengths.")
    if not all(np.isfinite(values).all() for values in (counts, *shots.values(), ids)):
        raise ValueError("The archive contains invalid shot values.")
    if n <= 2 or not np.ptp(shots["gmd2_na"]):
        raise ValueError("The archive needs at least three paired shots and varying GMD2.")

    shots["tof_counts"] = np.column_stack([counts[:, start:stop].sum(axis=1)
                                           for start, stop in zip(starts, stops, strict=True)])
    results = summarize_maps(shots, replicates=replicates, block=block, seed=seed, shot_ids=ids)
    return dict(results, tof_edges_ns=tof_edges, electron_edges_ev=energy_edges, tof_counts=counts.sum(axis=0),
                gate_names=np.array([gate[0] for gate in gates]), gate_lo_ns=tof_edges[starts],
                gate_hi_ns=tof_edges[stops], matched=n, delay_mm=delay_mm, source=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True,
                        help="Archive to extract. Repeat in the order to report the results.")
    parser.add_argument("--gates", required=True, help="One name, lower ns, upper ns row per line.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        gates = parse_gates(args.gates)
        results = {}
        total = len(args.archive)
        for index, archive in enumerate(args.archive):
            try:
                result = extract(archive, gates, replicates=args.replicates, block=args.block, seed=args.seed)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{archive.parent.name}/{archive.name}: {exc}") from exc
            prefix = f"{index}/" if total > 1 else ""
            results.update((prefix + key, value) for key, value in result.items())
            print(f"{(index + 1) * 100 // total}% | {archive.parent.name}: {len(gates):,} spectra "
                  f"from {result['matched']:,} paired shots.", flush=True)
            if args.replicates and not np.isfinite(result["lo"][0]).any():
                print("  Bootstrap intervals unavailable. Check the block length against the contiguous shot runs.",
                      flush=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir, prefix=".spectra-") as temporary:
            staged = Path(temporary) / RESULT_NAME
            np.savez_compressed(staged, **results)
            staged.replace(args.output_dir / RESULT_NAME)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
