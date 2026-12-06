"""Replay pairs of selected Timepix3 flashes through LUNA and verify the result."""

import h5py
import numpy as np

from .ion_clustering import HIT_KEYS, pyplot, sample_memberships, write_csv
from .ion_luna import MAX_CHUNK_BYTES, SERVAL_HEADER
from .ion_tof import _table, _trigger_times


DISTANCES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)
DELAYS = (0, 50, 100, 150, 200, 250, 300, 400, 500, 600, 800)
REPLAY_SEED = 248200
TICKS_PER_NS = 10_000
FINE_TICKS = 15_625
HIT_DTYPE = [("toa", "<u8"), ("x", "<u2"), ("y", "<u2"), ("tot", "<u8"), ("source", "u1"), ("case", "<i4")]


def _raw_order(records):
    return np.lexsort(tuple(records[field] for field in reversed(HIT_KEYS)))


def _encode_pixels(pixels):
    if np.any(pixels["toa"] % FINE_TICKS != 0):
        raise ValueError("The selected timestamps are not on the raw Timepix3 clock grid. Use uncorrected hits for replay.")
    fine_bins = pixels["toa"] // FINE_TICKS
    coarse = (fine_bins + 15) >> 4
    fine_counter = (coarse << 4) - fine_bins
    x, y = pixels["x"].astype(np.uint64), pixels["y"].astype(np.uint64)
    tot = pixels["tot"] // 25
    if np.any((pixels["tot"] % 25 != 0) | (tot >= 1024)):
        raise ValueError("The selected ToT values cannot be encoded as raw Timepix3 packets.")
    if np.any((x > 255) | (y > 255) | ((coarse >> 14) >= 65536)):
        raise ValueError("The requested replay exceeds the Timepix3 coordinate or clock range.")
    address = ((x >> 1) << 9) | ((y >> 2) << 3) | ((x & 1) << 2) | (y & 3)
    return (np.uint64(0xB) << np.uint64(60)) | (address << 44) | ((coarse & 0x3fff) << 30) | (
        tot << 20
    ) | (fine_counter << 16) | (coarse >> 14)


def _pairs(n, limit, rng):
    order = rng.permutation(n)
    shift = 73 if n > 146 else max(1, n // 3)
    pairs = {}
    for step in (1, shift):
        for a, b in zip(order, np.roll(order, step), strict=True):
            pairs.setdefault(tuple(sorted((a, b))), (a, b))
    return list(pairs.values())[:limit]


def prepare_replay(settings, output):
    arms = sorted(settings["arms"], key=lambda arm: arm["space_px"])
    time = arms[0]["time_ns"]
    distances, delays = settings["distances_px"], settings["delays_ns"]
    with np.load(settings["sample"], allow_pickle=False) as sample:
        frames, starts, hits = sample["frames"], sample["starts"], sample["hits"]
        reference = str(sample["reference"])
        gate = sample["gate"].tolist()
        if len(frames) < 2:
            raise ValueError("Pair replay needs at least two selected raw flashes.")
        controls = [np.concatenate(sample_memberships(sample, arm, reference)[0]) for arm in arms]
    templates = []
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        spot = hits[start:end]
        seed = spot[np.argmax(spot["tot"])]
        templates.append((spot, seed))
    rng = np.random.default_rng(settings["seed"])
    pairs = _pairs(len(frames), settings["pair_limit"], rng)
    directions = np.tile(((1, 0), (0, 1), (-1, 0), (0, -1)), ((len(pairs) + 3) // 4, 1))[:len(pairs)]
    rng.shuffle(directions)
    cases = [(i, -1, -1, -1, 0, 0) for i in range(len(frames))]
    for distance in distances:
        for delay in delays:
            cases.extend((a, b, distance, delay, distance * int(dx), distance * int(dy))
                         for (a, b), (dx, dy) in zip(pairs, directions, strict=True))
    lengths = np.diff(starts)
    case_sizes = [lengths[a] + (lengths[b] if b >= 0 else 0) for a, b, *_ in cases]
    ends = np.r_[0, np.cumsum(case_sizes)]
    trial_hits = np.empty(ends[-1], dtype=HIT_DTYPE)
    span_ns = float(max(np.ptp(spot["toa"].astype(np.int64)) for spot, _ in templates)) / TICKS_PER_NS
    # Keep all shifted hits, with enough space between trials to prevent linking across them.
    seed_ns = max(9000, int(span_ns // 25 + 1) * 25)
    spacing_ns = max(20_000, int((seed_ns + max(delays) + span_ns + time + 100) // 25 + 1) * 25)
    for index, (a, b, _, delay, dx, dy) in enumerate(cases):
        for source, flash, x, y, dt in ((0, a, 128, 128, 0), (1, b, 128 + dx, 128 + dy, delay)):
            if flash < 0:
                continue
            spot, seed = templates[flash]
            start = ends[index] + (len(templates[a][0]) if source else 0)
            dest = trial_hits[start:start + len(spot)]
            dest["toa"] = spot["toa"].astype(np.int64) - int(seed["toa"]) + (
                (index + 1) * spacing_ns + seed_ns + dt) * TICKS_PER_NS
            dest["x"] = spot["x"].astype(int) + x - int(seed["x"])
            dest["y"] = spot["y"].astype(int) + y - int(seed["y"])
            dest["tot"], dest["source"], dest["case"] = spot["tot"], source, index
    ordered = trial_hits[_raw_order(trial_hits)]
    words = _encode_pixels(ordered)
    packets = ends + np.arange(len(ends))
    word_stream = np.empty(packets[-1], dtype="<u8")
    trigger_mask = np.zeros(len(word_stream), dtype=bool)
    trigger_mask[packets[:-1]] = True
    trial_numbers = np.arange(1, len(cases) + 1, dtype=np.uint64)
    trigger_ns = trial_numbers * spacing_ns
    word_stream[trigger_mask] = (np.uint64(0x6F) << np.uint64(56)) | ((trial_numbers & 4095) << 44) | (
        (trigger_ns // 25) << 12) | 32
    word_stream[~trigger_mask] = words
    with (output / "replay.tpx3").open("wb") as stream:
        step = MAX_CHUNK_BYTES // word_stream.itemsize
        for start in range(0, len(word_stream), step):
            chunk = word_stream[start:start + step].tobytes()
            stream.write(SERVAL_HEADER.pack(b"TPX3", 0, 0, len(chunk)))
            stream.write(chunk)
    np.savez_compressed(output / "expected.npz", hits=ordered, cases=np.asarray(cases), ends=ends, frames=frames,
                        trigger_ns=trigger_ns, control1=controls[0], control2=controls[1], time_ns=time, gate=gate)
    return {"time_ns": time, "tof_gate_ns": gate, "single_controls": len(frames), "pairs_per_cell": len(pairs),
            "pair_trials": len(cases) - len(frames), "replayed_hits": len(words), "seed": settings["seed"]}


def _score_arm(dump, expected, space):
    with h5py.File(dump, "r") as file:
        raw = _table(file, "PixelHits", *HIT_KEYS, "cid").fields((*HIT_KEYS, "cid"))[:]
        clusters = _table(file, "Clusters", "id", "size").fields(("id", "size"))[:]
        triggers = _trigger_times(file, "TDC1Rising")
    hits, cases, ends, frames = (expected[key] for key in ("hits", "cases", "ends", "frames"))
    if not np.array_equal(triggers, expected["trigger_ns"] * TICKS_PER_NS):
        raise ValueError(f"The {space}-pixel replay has a different trigger sequence.")
    raw = raw[_raw_order(raw)]
    if any(not np.array_equal(raw[key], hits[key]) for key in HIT_KEYS):
        raise ValueError(f"The {space}-pixel replay did not preserve the expected raw hits.")
    labels = raw["cid"].astype(np.int64)
    clusters.sort(order="id")
    if (np.any(labels < 0) or np.any(labels >= len(clusters))
            or not np.array_equal(clusters["id"], np.arange(len(clusters)))
            or not np.array_equal(np.bincount(labels, minlength=len(clusters)), clusters["size"])):
        raise ValueError(f"The {space}-pixel replay cluster sizes and hit memberships disagree.")
    identical = np.logical_and.reduce([hits[key][1:] == hits[key][:-1] for key in HIT_KEYS])
    if np.any(labels[1:][identical] != labels[:-1][identical]):
        raise ValueError("Exactly coincident hits were assigned to different clusters. These trials cannot be scored.")
    mapped_case = np.empty(len(clusters), dtype=int)
    mapped_case[labels] = hits["case"]
    if not np.array_equal(mapped_case[labels], hits["case"]):
        raise ValueError("A cluster spans two replay trials. Increase the separation between trials.")
    original = expected[f"control{space}"]
    for i in range(len(frames)):
        start, stop = ends[i:i + 2]
        a, b = labels[start:stop], original[start:stop]
        if not np.array_equal(a[:, None] == a, b[:, None] == b):
            raise ValueError(f"The {space}-pixel replay changed the grouping of single-flash control frame {frames[i]}.")
    sources = np.zeros(len(clusters), dtype=np.uint8)
    np.bitwise_or.at(sources, labels, (1 << hits["source"]).astype(np.uint8))
    mixed = np.bincount(mapped_case[sources == 3], minlength=len(cases)) > 0
    totals = np.bincount(mapped_case, minlength=len(cases))
    return mixed, totals


def score_replay(settings, output):
    arms = sorted(settings["arms"], key=lambda arm: arm["space_px"])
    with np.load(settings["expected"], allow_pickle=False) as expected:
        time = int(expected["time_ns"])
        if any(arm["time_ns"] != time for arm in arms):
            raise ValueError(f"Replay controls require both LUNA dumps at {time} ns.")
        one, two = [_score_arm(arm["dump"], expected, arm["space_px"]) for arm in arms]
        cases, frames = expected["cases"], expected["frames"]
        gate = expected["gate"].tolist()
    distances, delays = np.unique(cases[len(frames):, 2]), np.unique(cases[len(frames):, 3])
    rows = []
    for distance in distances:
        for delay in delays:
            here = (cases[:, 2] == distance) & (cases[:, 3] == delay) & (cases[:, 1] >= 0)
            rows.append(dict(distance_px=int(distance), delay_ns=int(delay), trials=int(here.sum()),
                             mixed_1px=int(one[0][here].sum()), mixed_2px=int(two[0][here].sum()),
                             full_merge_1px=int((one[1][here] == 1).sum()), full_merge_2px=int((two[1][here] == 1).sum())))
    write_csv(output / "merges.csv", rows, list(rows[0]))
    plt = pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True, sharey=True)
    for ax, key, title in zip(axes.flat,
                              ("mixed_1px", "mixed_2px", "full_merge_1px", "full_merge_2px"),
                              ("Any mixed cluster · 1 px", "Any mixed cluster · 2 px", "Full merge · 1 px", "Full merge · 2 px"),
                              strict=True):
        grid = np.array([100 * row[key] / row["trials"] for row in rows]).reshape(len(distances), len(delays))
        image = ax.imshow(grid, origin="lower", aspect="auto", vmin=0, vmax=100, cmap="viridis")
        ax.set(title=title, xticks=np.arange(len(delays)), yticks=np.arange(len(distances)),
               xticklabels=delays, yticklabels=distances)
    axes[1, 0].set_xlabel("Time offset (ns)")
    axes[1, 1].set_xlabel("Time offset (ns)")
    axes[0, 0].set_ylabel("Seed separation (pixels)")
    axes[1, 0].set_ylabel("Seed separation (pixels)")
    fig.colorbar(image, ax=axes, label="Share of replay pairs (%)")
    fig.suptitle(f"LUNA pair replay at {time} ns · {len(frames):,} verified single-flash controls per gap")
    fig.savefig(output / "merges.png", dpi=145)
    plt.close(fig)
    return {"time_ns": time, "tof_gate_ns": gate, "single_controls_per_space_gap": len(frames),
            "pair_trials": len(cases) - len(frames), "cells": rows}
