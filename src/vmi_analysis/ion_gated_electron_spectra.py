"""Extract electron partial covariance spectra from saved TOF covariance archives."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .centroiding.frame_roster import PROCESSED, successful_shots
from .pes_julia import pbasex_repo_path, uniform_windows
from .shot_covariance import electron_yields, validate_energy_coverage
from .tof_energy_covariance import ARCHIVE, FORMAT, MAX_MAP_CELLS, archives, summarize_maps


RESULT_NAME = "ion-gated-electron-spectra.npz"
DEFAULT_REPLICATES = 1000
DEFAULT_BLOCK = 10
DEFAULT_SEED = 0


def archive_sources(path, *, candidates=None):
    if candidates is not None:
        entries = archives(path, candidates=candidates)
        if not entries:
            raise ValueError("No saved TOF–electron covariance archives were found in this run folder.")
        return tuple(source for source, _ in entries)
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


def archive_candidates(path):
    """List candidate archives without reading HDF5 in the web process."""
    if path.is_file():
        return (path,)
    if not path.is_dir():
        raise ValueError("The selected archive or run folder does not exist.")
    if (direct := path / ARCHIVE).is_file():
        return (direct,)
    candidates = tuple(sorted(path.glob(f"*/{ARCHIVE}")))
    if not candidates:
        raise ValueError("No saved TOF–electron covariance archives were found in this run folder.")
    return candidates


def read_scope(*, roots=(), paths=()):
    """Resolve referenced files within the roots or exact inputs supplied by the launcher."""
    roots = tuple(map(Path, roots))
    paths = frozenset(map(Path, paths))

    def resolve(path):
        path = Path(path).resolve()
        if path not in paths and not any(path.is_relative_to(root) for root in roots):
            raise ValueError(f"The covariance input is outside the authorized files: {path}")
        return path

    return resolve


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


def energy_binning(saved_edges, width, gate_count):
    """Return the new grid and saved bin starts, or None if it requires a new integration."""
    if width is None:
        edges = saved_edges
        starts = np.arange(len(edges) - 1)
    else:
        windows = uniform_windows(float(saved_edges[0]), float(saved_edges[-1]), width)
        edges = np.array([windows[0][0], *(hi for _, hi in windows)])
        right = np.clip(np.searchsorted(saved_edges, edges), 1, len(saved_edges) - 1)
        indices = np.where(edges - saved_edges[right - 1] < saved_edges[right] - edges, right - 1, right)
        aligned = np.all(np.diff(indices) > 0) and np.allclose(saved_edges[indices], edges, rtol=1e-12, atol=1e-9)
        starts = indices[:-1] if aligned else None
        if aligned:
            edges = saved_edges[indices]
    if gate_count * (len(edges) - 1) > MAX_MAP_CELLS:
        raise ValueError(f"Use wider energy bins or fewer gates for at most {MAX_MAP_CELLS:,} spectrum bins.")
    return edges, starts


def checkpoint_inputs(archive, file, *, check_path=Path.resolve, shared_inputs=False, managed_pbasex=None):
    """Find the original electron checkpoint and the saved inversion settings."""
    manifest = check_path(archive.with_name("checkpoint.json"))
    if not manifest.is_file() or "settings_json" not in file.attrs:
        raise ValueError("This energy grid needs checkpoint.json and the original inversion settings. "
                         "Open the original TOF–electron covariance run or use whole saved bins.")
    if any(key not in file["shots"] for key in ("electron_shot", "camera_file", "camera_row")):
        raise ValueError("The archive needs saved camera frame IDs to rebuild the electron bins.")
    camera = json.loads(manifest.read_text(encoding="utf-8"))
    settings = json.loads(file.attrs["settings_json"])
    checkpoint = check_path(Path(camera["path"]))
    if not checkpoint.is_file():
        raise ValueError(f"The original electron checkpoint is missing. {checkpoint}")
    camera["path"] = str(checkpoint)
    paths = [manifest, checkpoint]
    if settings.get("electron_backend", "pbasex") == "pbasex":
        if shared_inputs and managed_pbasex is None:
            raise ValueError("Finer bins for this archive require server-managed Julia pBASEX.")
        basis = check_path(Path(settings["basis"]))
        if not basis.is_file():
            raise ValueError(f"The saved pBASEX basis is missing. {basis}")
        paths.append(basis)
        if shared_inputs:
            settings.update(repo=str(managed_pbasex), basis=str(basis))
        else:
            paths.append(pbasex_repo_path(settings.get("repo")))
    return camera, settings, paths


def reintegrate_electrons(camera, settings, edges, selected, files, frames, scratch):
    with h5py.File(camera["path"], "r") as checkpoint:
        processed = successful_shots(checkpoint)
        roster = checkpoint["frame_roster"]
        ids = roster["id"][:]
        indices = np.searchsorted(ids, selected)
        if (selected.ndim != 1 or selected.dtype.kind not in "iu" or len(selected) != len(files)
                or frames.shape != selected.shape or np.unique(selected).size != len(selected)
                or np.any(indices >= len(ids)) or not np.array_equal(ids[indices], selected)
                or not np.all(roster["status"][:][indices] == PROCESSED)
                or not np.array_equal(roster["frame_in_file"][:][indices], frames)
                or [Path(name).name for name in roster["source_file"].asstr()[:][indices]] != files.tolist()):
            raise ValueError("The electron checkpoint does not match the camera frames saved in this archive.")
    windows = list(zip(edges[:-1], edges[1:], strict=True))
    validate_energy_coverage(settings, windows)
    pyabel = settings.get("electron_backend") == "pyabel"
    ids, yields = electron_yields(camera, scratch, settings, windows, selected_shots=selected if pyabel else None)
    if not np.array_equal(ids, selected if pyabel else processed):
        raise ValueError("The recomputed electron yields do not match the expected shot IDs.")
    return yields if pyabel else yields[np.searchsorted(ids, selected)]


def extract(archive, gates, *, replicates, block, seed, energy_bin_width=None, scratch_dir=None,
            check_path=None, managed_pbasex=None):
    validate_bootstrap(replicates, block, seed)
    with h5py.File(archive, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError("Choose a saved TOF–electron covariance archive.")
        tof_edges = read_axis(file, "tof_edges_ns")
        saved_edges = read_axis(file, "electron_edges_ev")
        energy_edges, energy_starts = energy_binning(saved_edges, energy_bin_width, len(gates))
        starts, stops = gate_bins(tof_edges, gates)
        counts = file["shots/tof_counts"][:]
        shots = {key: file[f"shots/{key}"][:] for key in ("electron_yields", "gmd2_na", "4d_yield", "segment")}
        # Use the ion frame order so the bootstrap breaks at missing ion shots in older archives too.
        ids = file["shots/ion_frame"][:]
        delay_mm = float(file.attrs.get("delay_mm", np.nan))
        source = str(file.attrs.get("source", ""))
        if energy_starts is None:
            camera, settings, _ = checkpoint_inputs(archive, file, check_path=check_path or Path.resolve,
                                                       shared_inputs=check_path is not None,
                                                       managed_pbasex=managed_pbasex)
            selected = file["shots/electron_shot"][:]
            camera_files = file["shots/camera_file"].asstr()[:]
            camera_rows = file["shots/camera_row"][:]

    n = len(shots["gmd2_na"])
    if (counts.shape != (n, len(tof_edges) - 1)
            or shots["electron_yields"].shape != (n, len(saved_edges) - 1)
            or ids.shape != (n,) or any(shots[key].shape != (n,) for key in ("gmd2_na", "4d_yield", "segment"))):
        raise ValueError("The saved shot arrays and bin edges have different lengths.")
    if not all(np.isfinite(values).all() for values in (counts, *shots.values(), ids)):
        raise ValueError("The archive contains invalid shot values.")
    if n <= 2 or not np.ptp(shots["gmd2_na"]):
        raise ValueError("The archive needs at least three paired shots and varying GMD2.")

    if energy_starts is None:
        if selected.shape != (n,):
            raise ValueError("The saved electron shot IDs do not match the paired shot count.")
        print(f"{archive.parent.name}: Rebuilding {len(energy_edges) - 1:,} electron bins from the saved checkpoint.",
              flush=True)
        with TemporaryDirectory(dir=scratch_dir, prefix=".electron-bins-") as scratch:
            yields = reintegrate_electrons(camera, settings, energy_edges, selected, camera_files, camera_rows,
                                          Path(scratch))
        if yields.shape != (n, len(energy_edges) - 1) or not np.isfinite(yields).all():
            raise ValueError("Rebuilding the electron bins returned invalid shot yields.")
        shots["electron_yields"] = yields
    elif energy_bin_width is not None:
        shots["electron_yields"] = np.add.reduceat(shots["electron_yields"], energy_starts, axis=1)

    shots["tof_counts"] = np.column_stack([counts[:, start:stop].sum(axis=1)
                                           for start, stop in zip(starts, stops, strict=True)])
    results = summarize_maps(shots, replicates=replicates, block=block, seed=seed, shot_ids=ids)
    return dict(results, tof_edges_ns=tof_edges, electron_edges_ev=energy_edges, tof_counts=counts.sum(axis=0),
                gate_names=np.array([gate[0] for gate in gates]), gate_lo_ns=tof_edges[starts],
                gate_hi_ns=tof_edges[stops], matched=n, delay_mm=delay_mm, source=source)


def inspect_sources(sources, *, check_path=None, managed_pbasex=None, gates=None, energy_bin_width=None):
    entries = []
    for source in sources:
        with h5py.File(source, "r") as file:
            if file.attrs.get("format") != FORMAT:
                if len(sources) == 1 or gates is not None:
                    raise ValueError(f"{source.name}: Choose a saved TOF–electron covariance archive.")
                continue
            tof = read_axis(file, "tof_edges_ns")
            energy = read_axis(file, "electron_edges_ev")
            dependencies = []
            pbasex = False
            if gates is not None:
                try:
                    gate_bins(tof, gates)
                    _, starts = energy_binning(energy, energy_bin_width, len(gates))
                    if starts is None:
                        _, settings, dependencies = checkpoint_inputs(
                            source, file, check_path=check_path or Path.resolve, shared_inputs=check_path is not None,
                            managed_pbasex=managed_pbasex)
                        pbasex = settings.get("electron_backend", "pbasex") == "pbasex"
                except (OSError, TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"{source.parent.name}: {exc}") from exc
            entries.append(dict(path=str(source), delay=float(file.attrs.get("delay_mm", 0)), tof=tof.tolist(),
                                energy=energy.tolist(), reads=list(map(str, dependencies)), pbasex=pbasex))
    if not entries:
        raise ValueError("No saved TOF–electron covariance archives were found in this run folder.")
    return sorted(entries, key=lambda entry: (entry["delay"], entry["path"])) if gates is None else entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True,
                        help="Archive to extract. Repeat in the order to report the results.")
    parser.add_argument("--gates", help="One name, lower ns, upper ns row per line.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inspect", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--read-root", type=Path, action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--read-file", type=Path, action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--managed-pbasex", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--energy-bin-width", type=float,
                        help="Electron bin width in eV. By default use the saved grid.")
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    try:
        if not args.inspect and (args.gates is None or args.output_dir is None):
            parser.error("--gates and --output-dir are required for extraction.")
        gates = parse_gates(args.gates) if args.gates is not None else None
        check_path = read_scope(roots=args.read_root, paths=args.read_file) if args.read_root or args.read_file else None
        sources = [check_path(path) for path in args.archive] if check_path else args.archive
        if args.inspect:
            print(json.dumps(inspect_sources(sources, check_path=check_path, managed_pbasex=args.managed_pbasex,
                                              gates=gates, energy_bin_width=args.energy_bin_width)))
            return
        results = {}
        total = len(sources)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for index, archive in enumerate(sources):
            try:
                result = extract(archive, gates, replicates=args.replicates, block=args.block, seed=args.seed,
                                 energy_bin_width=args.energy_bin_width, scratch_dir=args.output_dir,
                                 check_path=check_path, managed_pbasex=args.managed_pbasex)
            except (CalledProcessError, KeyError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"{archive.parent.name}/{archive.name}: {exc}") from exc
            prefix = f"{index}/" if total > 1 else ""
            results.update((prefix + key, value) for key, value in result.items())
            print(f"{(index + 1) * 100 // total}% | {archive.parent.name}: {len(gates):,} spectra "
                  f"from {result['matched']:,} paired shots.", flush=True)
            if args.replicates and not np.isfinite(result["lo"][0]).any():
                print("  Bootstrap intervals unavailable. Check the block length against the contiguous shot runs.",
                      flush=True)
        with TemporaryDirectory(dir=args.output_dir, prefix=".spectra-") as temporary:
            staged = Path(temporary) / RESULT_NAME
            np.savez_compressed(staged, **results)
            staged.replace(args.output_dir / RESULT_NAME)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
