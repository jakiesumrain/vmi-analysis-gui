"""Reproducible TOF, flash selection, split and yield diagnostics for LUNA dumps."""

import argparse
import csv
import json
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np

from .gmd2_shot_counts import count_paired_ions, log_power_fit, power_amplitude, validate_tof_range
from .ion_acquisition import segment_files
from .ion_luna import FRAME_SUFFIX
from .ion_tof import DEFAULT_REFERENCE, _table, _trigger_times, assigned_arrival_blocks


HIT_KEYS = ("toa", "x", "y", "tot")
HIT_DTYPE = [(key, "<u8") for key in HIT_KEYS] + [("tof", "<f8"), ("frame", "<i8"), ("cid", "<i8")]
PHASES = {
    "select": ("peak.png", "flashes.png", "flashes.csv", "sample.npz"),
    "split": ("splits.png", "splits.csv"),
    "prepare_replay": ("replay.tpx3", "expected.npz"),
    "score_replay": ("merges.png", "merges.csv"),
    "yield": ("yield.png", "yield.csv"),
}


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_pixels(dump, metadata, reference, *, clusters=False, only_frames=None, tof_window=None):
    """Map retained raw hits to original ion frames, including clock-reset collections."""
    blocks = []
    roster = []
    for segment, sidecar in segment_files(Path(dump)):
        sidecar = sidecar or metadata
        if sidecar is None:
            raise ValueError("Choose the acquisition metadata for the standalone dump.")
        with h5py.File(sidecar, "r") as file:
            table = _table(file, "frames", "timestamp_ns")
            if "filename" not in (table.dtype.names or ()) or h5py.check_string_dtype(table.dtype["filename"]) is None:
                raise ValueError("The metadata needs the original frame filenames.")
            entries = table.fields(("filename", "timestamp_ns"))[:]
        matches = [FRAME_SUFFIX.search(PureWindowsPath(name.decode()).stem) for name in entries["filename"]]
        if not all(matches) or np.any(entries["timestamp_ns"][1:] <= entries["timestamp_ns"][:-1]):
            raise ValueError("The metadata needs frame-numbered files in acquisition order.")
        frames = np.array([int(match[1]) for match in matches], dtype=np.int64)
        roster.extend(frames.tolist())
        with h5py.File(segment, "r") as file:
            triggers = _trigger_times(file, reference)
            if len(frames) != len(triggers):
                raise ValueError(f"{segment.name} has {len(triggers)} {reference} triggers for {len(frames)} frames.")
            fields = (*HIT_KEYS[1:], "cid") if clusters else HIT_KEYS[1:]
            table = _table(file, "PixelHits", "toa", *fields)
            for hits, tof, trigger_indices, _ in assigned_arrival_blocks(table, "toa", triggers, coordinates=fields):
                shot_ids = frames[trigger_indices]
                keep = np.ones(len(hits), dtype=bool)
                if only_frames is not None:
                    keep &= np.isin(shot_ids, only_frames)
                if tof_window is not None:
                    keep &= _inside(tof, tof_window)
                hits, tof, shot_ids = hits[keep], tof[keep], shot_ids[keep]
                if not len(hits):
                    continue
                block = np.empty(len(hits), dtype=HIT_DTYPE)
                for key in HIT_KEYS:
                    block[key] = hits[key]
                block["frame"] = shot_ids
                block["tof"] = tof
                block["cid"] = hits["cid"] if clusters else -1
                blocks.append(block)
    if len(set(roster)) != len(roster):
        raise ValueError("The dump repeats an ion frame number across acquisitions.")
    pixels = np.concatenate(blocks) if blocks else np.empty(0, dtype=HIT_DTYPE)
    order = np.lexsort(tuple(pixels[key] for key in ("tot", "y", "x", "toa", "frame")))
    return pixels[order], np.asarray(roster)


def _connected(xy):
    remaining = set(map(tuple, xy))
    pending = [remaining.pop()]
    while pending:
        x, y = pending.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                point = x + dx, y + dy
                if point in remaining:
                    remaining.remove(point)
                    pending.append(point)
    return not remaining


def _gate(settings):
    low, high = settings["gate_ns"]
    validate_tof_range(low, high)
    if low >= high:
        raise ValueError("Use a TOF gate with a positive width.")
    return low, high


def _inside(values, gate):
    return (values >= np.nextafter(gate[0], -np.inf)) & (values <= np.nextafter(gate[1], np.inf))


def _flash_plot(hits, starts, rows, path, *, radius):
    plt = pyplot()
    fig, axes = plt.subplots(3, 4, figsize=(10, 7), layout="constrained", squeeze=False)
    count = len(rows)
    examples = np.linspace(0, count - 1, min(count, axes.size), dtype=int) if count else []
    for ax in axes.flat:
        ax.set_axis_off()
    artist = None
    max_span = max((row["span_ns"] for row in rows), default=0)
    bounds = (-radius - 0.5, radius + 0.5)
    grid_step = max(1, (radius + 8) // 9)
    label_step = ((radius + 2 * grid_step - 1) // (2 * grid_step)) * grid_step
    label_ticks = np.arange(-(radius // label_step), radius // label_step + 1) * label_step
    grid_ticks = np.arange(-(radius // grid_step), radius // grid_step + 1) * grid_step
    for ax, index in zip(axes.flat, examples):
        row = rows[index]
        spot = hits[starts[index]:starts[index + 1]]
        xy = np.column_stack((spot["x"], spot["y"])).astype(int) - (row["seed_x"], row["seed_y"])
        ax.set_axis_on()
        artist = ax.scatter(*xy.T, c=spot["tof"] - spot["tof"].min(), cmap="viridis", vmin=0, vmax=max(1, max_span), s=24)
        ax.scatter([0], [0], facecolors="none", edgecolors="black", s=62)
        ax.set(title=f"Frame {row['ion_frame']}", aspect="equal", xlim=bounds, ylim=bounds,
               xticks=label_ticks, yticks=label_ticks, axisbelow=True)
        ax.set_xticks(grid_ticks, minor=True)
        ax.set_yticks(grid_ticks, minor=True)
        ax.grid(which="both", linewidth=0.5, alpha=0.42)
        ax.tick_params(which="minor", length=0)
    if artist is not None:
        fig.supxlabel("x offset from the reference hit (pixels)")
        fig.supylabel("y offset from the reference hit (pixels)")
        fig.colorbar(artist, ax=axes, label="Time after first hit in each spot (ns)", shrink=0.62)
    else:
        fig.text(0.5, 0.5, "No spots passed the selection rules", ha="center")
    fig.suptitle(f"Isolated flash candidates · {count:,} selected")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def select_flashes(settings, output):
    dump, metadata, reference = settings["dump"], settings.get("metadata"), settings["reference"]
    gate = _gate(settings)
    radius, guard_px, guard_ns = (settings[key] for key in ("radius_px", "guard_px", "guard_ns"))
    fraction = settings.get("gmd_fraction")
    plot_padding = (gate[1] - gate[0]) * 1.5
    padding = max(plot_padding, guard_ns)
    pixels, roster = load_pixels(dump, metadata, reference, tof_window=(gate[0] - padding, gate[1] + padding))
    if pairing := settings.get("pairing"):
        paired = count_paired_ions(Path(pairing), Path(dump), metadata, "pixels", reference=reference)
        eligible = {row["ion_frame"]: row["gmd2_na"] for row in paired}
    else:
        eligible = dict.fromkeys(roster.tolist())
    if fraction is not None and not pairing:
        raise ValueError("Select a pairing report for a low-GMD2 sample, or explicitly use a sparse recording.")
    cutoff = float(np.quantile(list(eligible.values()), fraction)) if fraction is not None else None
    allowed = {frame for frame, gmd in eligible.items() if cutoff is None or gmd <= cutoff}
    rows, samples = [], []
    counts = dict(eligible_shots=len(eligible), after_gmd_cut=len(allowed), with_hits_in_gate=0,
                  multiple_pixels=0, compact=0, isolated=0, connected=0)
    starts = np.r_[0, np.flatnonzero(np.diff(pixels["frame"])) + 1, len(pixels)] if len(pixels) else [0]
    for start, end in zip(starts[:-1], starts[1:]):
        spot = pixels[start:end]
        frame = int(spot["frame"][0])
        if frame not in allowed:
            continue
        in_gate = _inside(spot["tof"], gate)
        hits = spot[in_gate]
        if not len(hits):
            continue
        counts["with_hits_in_gate"] += 1
        xy = np.column_stack((spot["x"], spot["y"])).astype(int)
        distinct = np.unique(xy[in_gate], axis=0)
        if len(distinct) < 2:
            continue
        counts["multiple_pixels"] += 1
        seed = hits[np.argmax(hits["tot"])]
        distance = np.max(np.abs(xy - (int(seed["x"]), int(seed["y"]))), axis=1)
        if distance[in_gate].max() > radius:
            continue
        counts["compact"] += 1
        guard = (distance <= radius + guard_px) & _inside(spot["tof"], (gate[0] - guard_ns, gate[1] + guard_ns))
        if np.any(guard & ~in_gate):
            continue
        connected = _connected(distinct)
        counts["isolated"] += 1
        counts["connected"] += connected
        rows.append(dict(ion_frame=frame, gmd2_na=eligible[frame], raw_hits=len(hits), distinct_pixels=len(distinct),
                         seed_x=int(seed["x"]), seed_y=int(seed["y"]), seed_tof_ns=float(seed["tof"]),
                         span_ns=float(np.ptp(hits["tof"])), connected_at_1px=connected))
        samples.append(hits)
    hits = np.concatenate(samples) if samples else np.empty(0, dtype=HIT_DTYPE)
    starts = np.r_[0, np.cumsum([len(sample) for sample in samples], dtype=int)]
    np.savez_compressed(output / "sample.npz", hits=hits, starts=starts, gate=gate, reference=reference,
                        frames=[row["ion_frame"] for row in rows], connected=[row["connected_at_1px"] for row in rows],
                        roster=roster)
    write_csv(output / "flashes.csv", rows, ("ion_frame", "gmd2_na", "raw_hits", "distinct_pixels", "seed_x", "seed_y",
                                               "seed_tof_ns", "span_ns", "connected_at_1px"))
    relevant = pixels["tof"][np.isin(pixels["frame"], list(eligible))]
    lo, hi = max(0, gate[0] - plot_padding), gate[1] + plot_padding
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.hist(relevant, bins=250, range=(lo, hi), histtype="step", color="#1e40af")
    ax.axvspan(*gate, alpha=0.2, color="#0f766e", label="Flash selection gate")
    ax.set(xlabel=f"TOF from {reference} (ns)", ylabel="Raw hits per bin", title="Raw ion TOF near the selected gate")
    ax.legend()
    fig.savefig(output / "peak.png", dpi=145)
    plt.close(fig)
    _flash_plot(hits, starts, rows, output / "flashes.png", radius=radius)
    return {**counts, "tof_gate_ns": gate, "reference": reference, "gmd_cutoff_na": cutoff,
            "gmd_fraction": fraction, "radius_px": radius, "guard_px": guard_px, "guard_ns": guard_ns}


def sample_memberships(sample, arm, reference):
    frames = sample["frames"]
    pixels, roster = load_pixels(arm["dump"], arm.get("metadata"), reference, clusters=True, only_frames=frames)
    if not np.array_equal(roster, sample["roster"]):
        raise ValueError("The clustering dump does not have the same ion frame roster as the selected flashes.")
    candidates = sample["hits"]
    starts = sample["starts"]
    labels, outside = [], []
    for index, frame in enumerate(frames):
        lo, hi = np.searchsorted(pixels["frame"], [frame, frame + 1])
        spot = pixels[lo:hi]
        selection = _inside(spot["tof"], sample["gate"])
        hits = spot[selection]
        expected = candidates[starts[index]:starts[index + 1]]
        if not np.array_equal(hits[list(HIT_KEYS) + ["tof"]], expected[list(HIT_KEYS) + ["tof"]]):
            raise ValueError(f"Raw hit identities or timing changed for selected frame {frame}.")
        if np.any(hits["cid"] < 0):
            raise ValueError("Use a LUNA dump with cluster membership retained for the selected hits.")
        labels.append(hits["cid"])
        outside.append(int(np.count_nonzero(np.isin(spot["cid"][~selection], hits["cid"]))))
    return labels, outside


def split_rates(settings, output):
    rows, summary = [], []
    with np.load(settings["sample"], allow_pickle=False) as sample:
        frames, connected = sample["frames"], sample["connected"].astype(bool)
        if not len(frames):
            raise ValueError("No isolated flash candidates to compare. Review the selection plot and gate first.")
        reference = str(sample["reference"])
        for arm in settings["arms"]:
            labels, outside = sample_memberships(sample, arm, reference)
            parts = np.array([len(np.unique(ids)) for ids in labels])
            tags = dict(time_ns=arm["time_ns"], space_px=arm["space_px"])
            rows.extend(dict(ion_frame=int(frame), **tags, connected_at_1px=bool(touching), clusters=int(n),
                             outside_sample_hits=extra)
                        for frame, touching, n, extra in zip(frames, connected, parts, outside, strict=True))
            summary.append({**tags, "flashes": len(frames), "split": int((parts > 1).sum()),
                            "connected_flashes": int(connected.sum()), "connected_split": int((parts[connected] > 1).sum()),
                            "flashes_with_outside_hits": int(np.count_nonzero(outside))})
        gate = sample["gate"].tolist()
    write_csv(output / "splits.csv", rows, list(rows[0]))
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, title, numerator, denominator in zip(axes, ("All candidates", "Candidates touching at 1 pixel"),
                                                ("split", "connected_split"), ("flashes", "connected_flashes"), strict=True):
        for space in sorted({row["space_px"] for row in summary}):
            series = sorted((row for row in summary if row["space_px"] == space), key=lambda row: row["time_ns"])
            ax.plot([row["time_ns"] for row in series],
                    [100 * row[numerator] / row[denominator] if row[denominator] else np.nan for row in series],
                    "o-", label=f"{space} px")
        ax.set(title=title, xlabel="Time gap (ns)", ylim=(-2, 102))
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Candidates split (%)")
    axes[0].legend()
    fig.savefig(output / "splits.png", dpi=145)
    plt.close(fig)
    return {"tof_gate_ns": gate, "reference": reference, "arms": summary}


def yield_comparison(settings, output):
    gate = _gate(settings)
    reference = settings["reference"]
    arm_rows = [count_paired_ions(Path(settings["pairing"]), Path(arm["dump"]), arm.get("metadata"), "both",
                                  tof_min=gate[0], tof_max=gate[1], reference=reference) for arm in settings["arms"]]
    baseline = [{key: val for key, val in row.items() if key != "clusters"} for row in arm_rows[0]]
    if any([{key: val for key, val in row.items() if key != "clusters"} for row in arm] != baseline for arm in arm_rows[1:]):
        raise ValueError("The paired shot list, GMD2 values, or raw hit counts in the TOF gate changed between settings.")
    x = np.array([row["gmd2_na"] for row in baseline])
    y = np.array([[row["clusters"] for row in arm] for arm in arm_rows])
    available_shots = len(x)
    band = settings.get("gmd2_range_na")
    if band is not None:
        use = (x >= band[0]) & (x <= band[1])
        if not np.any(use):
            raise ValueError("The selected GMD2 range contains no matched shots.")
        baseline = [row for row, keep in zip(baseline, use, strict=True) if keep]
        x, y = x[use], y[:, use]
    common = (x > 0) & np.all(y > 0, axis=0)
    fit_allowed = len(np.unique(x[common])) >= 2
    fields = [f"clusters_{arm['time_ns']}ns_{arm['space_px']}px" for arm in settings["arms"]]
    table = [dict(ion_frame=item["ion_frame"], gmd2_na=item["gmd2_na"], raw_hits=item["pixels"],
                  common_log_fit=bool(common[index]), **dict(zip(fields, map(int, y[:, index]), strict=True)))
             for index, item in enumerate(baseline)]
    write_csv(output / "yield.csv", table, list(table[0]))
    plt = pyplot()
    fig, (means, fits) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    bins = np.array_split(np.argsort(x), min(16, len(x)))
    centers = [x[indices].mean() for indices in bins]
    results = []
    for arm, counts in zip(settings["arms"], y, strict=True):
        label = f"{arm['time_ns']} ns, {arm['space_px']} px"
        color = means.plot(centers, [counts[indices].mean() for indices in bins], "o-", label=label)[0].get_color()
        if fit_allowed:
            log_a, b = log_power_fit(x[common], counts[common])
            a = power_amplitude(log_a)
            grid = np.geomspace(x[common].min(), x[common].max(), 100)
            fits.scatter(x[common], counts[common], s=5, alpha=0.15, color=color)
            fits.plot(grid, np.exp(log_a + b * np.log(grid)), color=color, label=f"{label}, b = {b:.3f}")
        else:
            a = log_a = b = None
        results.append(dict(time_ns=arm["time_ns"], space_px=arm["space_px"], total=int(counts.sum()),
                             zero_ion_shots=int((counts == 0).sum()), mean=float(counts.mean()), a=a, log_a=log_a, b=b))
    means.set(title="Mean yield includes zero-ion shots", xlabel="GMD2 (nA)", ylabel="Ion clusters per shot")
    means.legend()
    fits.set(title=f"Common per-shot log fit · {common.sum():,} shots", xlabel="GMD2 (nA)", ylabel="Ion clusters per shot")
    if fit_allowed:
        fits.set(xscale="log", yscale="log")
        fits.legend()
    else:
        fits.text(0.5, 0.5, "Too few distinct GMD2 readings for a common fit", ha="center", transform=fits.transAxes)
    fig.savefig(output / "yield.png", dpi=145)
    plt.close(fig)
    delta = results[-1]["b"] - results[0]["b"] if fit_allowed and len(results) == 2 else None
    return {"tof_gate_ns": gate, "reference": reference, "paired_shots": len(x), "available_paired_shots": available_shots,
            "gmd2_range_na": band, "common_fit_shots": int(common.sum()),
            "arms": results, "delta_b_last_minus_first": delta}


def run(phase, settings, output):
    from .ion_clustering_replay import prepare_replay, score_replay

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    actions = {"select": select_flashes, "split": split_rates, "prepare_replay": prepare_replay,
               "score_replay": score_replay, "yield": yield_comparison}
    summary = actions[phase](settings, output)
    (output / "summary.json").write_text(json.dumps({"phase": phase, "settings": settings, **summary}, indent=2,
                                                    allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--settings-json", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(args.phase, json.loads(args.settings_json), args.output_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
