"""Agent job builders and plot reviews for the bundled clustering skill."""

from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import sys

from vmi_analysis.gmd2_shot_counts import validate_tof_range
from vmi_analysis.ion_acquisition import collection_reads
from vmi_analysis.ion_clustering import PHASES
from vmi_analysis.ion_clustering_replay import DELAYS, DISTANCES, REPLAY_SEED
from vmi_analysis.ion_tof import DEFAULT_REFERENCE, REFERENCES

from .. import shared
from ..agent_panels import PanelOperation, boolean, number, resolve_path, _container_path
from ..jobs import Job, Stage
from . import ion_luna, ion_tof


SWEEP = "Ion Clustering Sweep"
REVIEW = "Ion Clustering Diagnostics"
TARGETS = (ion_luna.JOB_NAME, ion_tof.JOB_NAME)
LABELS = {
    "select": "TOF gate and isolated flash review",
    "split": "Split rates on the same flashes",
    "prepare_replay": "Prepare recorded flash pairs for replay",
    "score_replay": "Replay merge rates and control checks",
    "yield": "Compare the paired-shot yield fits",
}
PLOT_LABELS = {"peak.png": "Raw TOF near the selected peak", "flashes.png": "Examples of isolated flash candidates",
               "splits.png": "Split rates for the same candidate flashes", "merges.png": "Replay merge rates",
               "yield.png": "Paired-shot yield comparison and power-law fits"}


def _array(value, label):
    if not isinstance(value, list) or not value:
        raise ValueError(f"Provide a nonempty list of {label}.")
    return value


def _positive(value, label):
    if number(value) <= 0:
        raise ValueError(f"{label} must be positive.")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}.")
    return value


def _distinct(values, label):
    if len(set(values)) != len(values):
        raise ValueError(f"Use distinct {label}.")
    return values


def _sweep(registry, jobs, params):
    gaps = _distinct([_positive(value, "Time gap (ns)") for value in _array(params["gaps_ns"], "time gaps")], "time gaps")
    spaces = _distinct([_integer(value, "Space gap (pixels)", 1)
                        for value in _array(params["space_gaps_px"], "space gaps")], "space gaps")
    if len(gaps) * len(spaces) > 20:
        raise ValueError("Use at most 20 settings per sweep.")
    options = params.get("options", {})
    if not isinstance(options, dict) or options.keys() - {"layout", "tof-tdc-reference"}:
        raise ValueError("Supply only shared layout and TOF trigger options. The sweep uses DFSCluster and retains raw hits.")
    prefixed = boolean(params.get("prefixed", True))
    job = Job(SWEEP, cwd=str(shared.workspace_root()), stages=[])
    output = shared.generated_dir() / f"ion-clustering-sweep-{job.id}"
    job.writes.append(str(output))
    arms = []
    for time in gaps:
        for space in spaces:
            tag = f"{time} ns, {space} px"
            target = output / f"{len(arms) + 1:02d}" / "ions.h5"
            dump, summary = registry.prepare(jobs, "tpx3_dump", {
                "input": params["input"], "output": _container_path(str(target)), "prefixed": prefixed,
                "options": {**options, "clustering-algorithm": "DFSCluster",
                            "eps-t": f"{Decimal(str(time)):f}ns",
                            "eps-s": space, "raw-only": False, "disable-clustering": False,
                            "calculate-timewalk-statistics": False},
            })
            artifact = ion_luna.planned_dump_input(dump)
            job.extra[tag] = str(artifact)
            arms.append(dict(time_ns=time, space_px=space, dump=str(artifact)))
            job.stages.append(Stage(tag, dump.cmd, dump.cwd, result=dump))
    job.extra["arms"] = arms
    return job, {"TPX3 input": summary["TPX3 input"], "Trigger edge": options.get("tof-tdc-reference", DEFAULT_REFERENCE),
                 "Settings (ns, pixels)": [[arm["time_ns"], arm["space_px"]] for arm in arms],
                 "Acquisition prefix": prefixed, "Output folder": str(output), "Algorithm": "DFSCluster"}


def _file(value, reads, *, suffixes):
    path = resolve_path(value)
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"Choose an existing input with one of these extensions: {', '.join(suffixes)}.")
    reads.append(str(path))
    return str(path)


def _dump(params, reads, *, needs_metadata=True):
    suffixes = (".h5", ".hdf5", ".json") if needs_metadata else (".h5", ".hdf5")
    path = _file(params["dump"], reads, suffixes=suffixes)
    if path.lower().endswith(".json"):
        for member in collection_reads(path)[1:]:
            reads.append(str(shared.checked_path(member)))
        return {"dump": path}
    if needs_metadata:
        return {"dump": path, "metadata": _file(params["metadata"], reads, suffixes=(".h5", ".hdf5"))}
    return {"dump": path}


def _arms(params, reads, phase):
    arms = []
    for arm in _array(params["arms"], "LUNA settings and dumps"):
        if not isinstance(arm, dict) or arm.keys() - {"dump", "metadata", "time_ns", "space_px"}:
            raise ValueError("Each arm needs dump, time_ns, space_px and metadata for standalone acquisition dumps.")
        arms.append({**_dump(arm, reads, needs_metadata=phase != "score_replay"),
                     "time_ns": _positive(arm["time_ns"], "Time gap (ns)"),
                     "space_px": _integer(arm["space_px"], "Space gap (pixels)", 1)})
    _distinct([(arm["time_ns"], arm["space_px"]) for arm in arms], "settings")
    _distinct([arm["dump"] for arm in arms], "LUNA dumps")
    if phase in ("prepare_replay", "score_replay") and (
            sorted(arm["space_px"] for arm in arms) != [1, 2] or len({arm["time_ns"] for arm in arms}) != 1):
        raise ValueError("Pair replay requires 1-pixel and 2-pixel dumps at the same time gap.")
    if phase == "yield" and len(arms) < 2:
        raise ValueError("Provide at least two clustering settings for a yield comparison.")
    return arms


def _gate(params):
    gate = _array(params["gate_ns"], "two TOF limits (ns)")
    if len(gate) != 2:
        raise ValueError("Provide both TOF limits in ns.")
    low, high = map(number, gate)
    validate_tof_range(low, high)
    if low >= high:
        raise ValueError("Use a TOF gate with a positive width.")
    return [low, high]


def _review(_jobs, params):
    phase = params["phase"]
    if phase not in LABELS:
        raise ValueError("Choose a phase listed by describe.")
    fields = {"select": {"dump", "metadata", "pairing", "gate_ns", "reference", "gmd_fraction", "radius_px", "guard_px", "guard_ns"},
              "split": {"sample", "arms"}, "prepare_replay": {"sample", "arms", "distances_px", "delays_ns", "seed", "pair_limit"},
              "score_replay": {"expected", "arms"}, "yield": {"pairing", "gate_ns", "reference", "arms", "gmd2_range_na"}}
    if params.keys() - {"phase"} - fields[phase]:
        raise ValueError(f"These parameters do not apply to {phase}.")
    reads, settings = [], {}
    if phase in ("select", "yield"):
        reference = params.get("reference", DEFAULT_REFERENCE)
        if reference not in REFERENCES:
            raise ValueError("Choose a supported TDC trigger edge.")
        settings.update(gate_ns=_gate(params), reference=reference)
        if phase == "yield" or "pairing" in params:
            settings["pairing"] = _file(params["pairing"], reads, suffixes=(".json",))
    if phase == "select":
        settings.update(_dump(params, reads))
        fraction = params.get("gmd_fraction", 0.25 if "pairing" in settings else None)
        if fraction is not None and ("pairing" not in settings or not 0 < number(fraction) <= 1):
            raise ValueError("A low-GMD2 cut needs a pairing report and a fraction above 0 and at most 1.")
        guard_ns = number(params.get("guard_ns", 200))
        if guard_ns < 0:
            raise ValueError("The extra time guard must be at least zero.")
        settings.update(gmd_fraction=fraction, radius_px=_integer(params.get("radius_px", 4), "Spot radius", 1),
                        guard_px=_integer(params.get("guard_px", 3), "Extra guard pixels"),
                        guard_ns=guard_ns)
    else:
        settings["arms"] = _arms(params, reads, phase)
    if phase == "yield" and "gmd2_range_na" in params:
        band = _array(params["gmd2_range_na"], "two GMD2 limits in nA")
        if len(band) != 2 or number(band[0]) > number(band[1]):
            raise ValueError("Provide the lower and upper GMD2 limits in nA, in order.")
        settings["gmd2_range_na"] = band
    if phase in ("split", "prepare_replay"):
        settings["sample"] = _file(params["sample"], reads, suffixes=(".npz",))
    if phase == "score_replay":
        settings["expected"] = _file(params["expected"], reads, suffixes=(".npz",))
    if phase == "prepare_replay":
        distances = _distinct([_integer(item, "Distance (pixels)") for item in
                               _array(params.get("distances_px", list(DISTANCES)), "distances")], "distances")
        delays = _distinct([_integer(item, "Time offset (ns)") for item in
                            _array(params.get("delays_ns", list(DELAYS)), "time offsets")], "time offsets")
        if max(distances) >= 128 or any(item % 25 for item in delays):
            raise ValueError("Use replay separations below 128 pixels and time offsets in multiples of 25 ns.")
        pair_limit = _integer(params.get("pair_limit", 512), "Pair limit per cell", 1)
        if pair_limit * len(distances) * len(delays) > 250_000:
            raise ValueError("Reduce the replay grid or the pair limit to at most 250,000 possible trials per run.")
        settings.update(distances_px=distances, delays_ns=delays, pair_limit=pair_limit,
                        seed=_integer(params.get("seed", REPLAY_SEED), "Replay seed"))
    job = Job(REVIEW, cwd=str(shared.workspace_root()), reads=list(dict.fromkeys(reads)))
    output = shared.generated_dir() / f"ion-clustering-review-{job.id}"
    cmd = [sys.executable, "-m", "vmi_analysis.ion_clustering", phase,
           "--settings-json", json.dumps(settings, allow_nan=False), "--output-dir", str(output)]
    job.stages = [Stage(LABELS[phase], cmd, job.cwd)]
    job.writes.append(str(output))
    job.extra.update({name: str(output / name) for name in (*PHASES[phase], "summary.json")})
    return job, {"Diagnostic": LABELS[phase], "Settings": settings, "Output folder": str(output)}


def _measure(_jobs, job, params):
    if params:
        raise ValueError("Use empty measurement parameters for the diagnostic summary.")
    document = json.loads(shared.checked_path(job.extra["summary.json"]).read_text(encoding="utf-8"))
    document.pop("settings", None)
    if document["phase"] == "score_replay":
        cells = document.pop("cells")
        document["number_of_cells"] = len(cells)
        document["example_cells"] = [cell for cell in cells if (cell["distance_px"], cell["delay_ns"]) in
                                     ((2, 250), (4, 0), (4, 200), (8, 200))] or cells[:4]
    return document


def operations(registry):
    sweep_fields = {"input": {"type": "path", "description": "Raw TPX3 recording or generated replay stream"},
                    "gaps_ns": {"type": "array", "description": "Distinct tested time gaps in ns"},
                    "space_gaps_px": {"type": "array", "description": "Distinct tested space gaps in pixels"},
                    "prefixed": {"type": "boolean", "description": "True for acquisition files, false for replay streams"},
                    "options": {"type": "object", "description": "Optional common layout and tof-tdc-reference"}}
    review_fields = {
        "phase": ("string", "select, split, prepare_replay, score_replay, or yield"),
        "dump": ("path", "Select phase only. LUNA dump or .segments.json"),
        "metadata": ("path", "Select phase only. Metadata for a standalone acquisition dump"),
        "pairing": ("path", "Select low-GMD2 sample and yield. Saved Ion–Electron Shot Pairing report"),
        "gate_ns": ("array", "Select and yield. Inclusive minimum and maximum in ns"),
        "reference": ("string", "Select and yield. Trigger edge, default TDC1Rising"),
        "gmd2_range_na": ("array", "Yield only. Optional inclusive GMD2 band in nA for a density comparison"),
        "gmd_fraction": ("number", "Select. Fraction of lowest paired GMD2 readings, default 0.25 with pairing"),
        "radius_px": ("integer", "Select. Maximum distance from brightest pixel along x or y, default 4"),
        "guard_px": ("integer", "Select. Extra space guard beyond radius, default 3 pixels"),
        "guard_ns": ("number", "Select. Extra time guard outside the gate, default 200 ns"),
        "arms": ("array", "All phases except select. Each arm contains dump, time_ns, space_px and optional metadata"),
        "sample": ("path", "Split and prepare_replay. sample.npz from the reviewed flash selection"),
        "expected": ("path", "Score_replay. expected.npz from the exact replay preparation"),
        "distances_px": ("array", "Prepare_replay. Seed separations in pixels"),
        "delays_ns": ("array", "Prepare_replay. Time offsets in ns, in multiples of 25 ns"),
        "seed": ("integer", "Prepare_replay. Reproducible random seed"),
        "pair_limit": ("integer", "Prepare_replay. Maximum distinct pairs per distance and time cell, default 512"),
    }
    yield PanelOperation("ion_clustering_sweep", {
        "panel": SWEEP, "summary": "Run several existing TPX3 Dump jobs with the same recording and DFSCluster options. "
        "Each setting gets a separate LUNA output.", "parameters": sweep_fields,
    }, partial(_sweep, registry), (SWEEP,), artifacts=lambda job: tuple(
        f"{arm['time_ns']} ns, {arm['space_px']} px" for arm in job.extra["arms"]), workflow_panels=TARGETS)
    yield PanelOperation("ion_clustering_diagnostics", {
        "panel": REVIEW, "summary": "Select flash candidates, measure splits, prepare or score pair replays, "
        "or compare gated cluster yield on the same paired shots. Run one phase at a time and review its plots.",
        "parameters": {name: {"type": kind, "description": description} for name, (kind, description) in review_fields.items()},
        "measurements": {},
    }, _review, (REVIEW,), artifacts=lambda job: tuple(key for key in job.extra if Path(key).suffix),
        workflow_panels=TARGETS, measure_result=_measure, result_images=tuple(PLOT_LABELS.items()))
