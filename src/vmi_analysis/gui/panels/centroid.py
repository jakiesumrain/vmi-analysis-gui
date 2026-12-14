"""Panel: Picasso centroiding with saved fields and explicit CLI inputs."""

from importlib.resources import files
from copy import deepcopy
import json
from math import isfinite
import os
import sys
from operator import not_
from pathlib import Path

from nicegui import ui
from plotly.colors import get_colorscale
from vmi_analysis.paths import validate_distinct_output
from vmi_analysis.centroiding.options import (
    ABEL_CENTER_KEYS, HGCM_RECOVERY_CENTER_KEYS, PICASSO_MODES, RECOVERY_CENTER_KEYS, RECOVERY_OUTPUT_SUBDIR, central_recovery,
    centroid_cli_args, load_settings, options, section as _section, selected_quadrants,
    validate_checkpoint_filename, validate_settings,
)
from vmi_analysis.gmd.build_gmd_map import validate_h5_pattern
from vmi_analysis.centroiding.plot_data import (ABEL_IMAGE, RAW_IMAGE, SPECTRUM_CSV,
                                                SUMMARY_DATA, SUMMARY_PNG, TUNING_DATA, TUNING_PNG)
from vmi_analysis.imaging.abel_methods import QUADRANT_LABELS, SYMMETRY_AXES

from ..agent_panels import PanelOperation, boolean, resolve_path
from ..shared import centroid_dir, checked_path, settings_store
from ..jobs import Job, JobManager
from .. import shared, theme
from ..centroid_plots import (COLORMAPS, PLOT_HEIGHT, RESULT_COLORMAP_DEFAULTS,
                              linear_axis_limits, log_count_limits, tuning_figure, summary_figure, plot_options)
from ..settings import centroid_settings, storage_key, output_dir as _output_dir
from .abel_quadrants import abel_quadrant_fields
from .common import (JobView, REPO_ROOT, action_bar, adopt_agent_form, field_grid, file_url,
                     num_input, open_folder_button, path_input, persist, zoomable_image,
                     delete_outputs)

CENTROID_DIR = REPO_ROOT / "centroiding"
JOB_NAME = "Centroiding"
_APPLY_SPECTRUM_AXES = (files("vmi_analysis.gui.assets") / "centroid_spectrum_axes.js").read_text(encoding="utf-8")
TUNING_FILES = {"tuning_plot": TUNING_PNG, "tuning_data": TUNING_DATA}
BATCH_FILES = {"raw_image": RAW_IMAGE, "summary_plot": SUMMARY_PNG, "summary_data": SUMMARY_DATA}
ABEL_FILES = {"abel_image": ABEL_IMAGE, "spectrum_csv": SPECTRUM_CSV}
ABEL_LOGS = {"[Save] Abel inverted: ": "abel_image", "[Spectrum] Saved: ": "spectrum_csv"}
OUTPUT_NAMES = (TUNING_PNG, SUMMARY_PNG, TUNING_DATA, SUMMARY_DATA, RAW_IMAGE, ABEL_IMAGE, SPECTRUM_CSV)

# (section path, key, kind, label) — kind: str/int/float/bool/select:opts
FIELDS = [
    ("vmi_picasso", "backend", "select:picasso,hgcm", "Centroiding backend"),
    ("vmi_picasso", "picasso_mode", "select:standard,central_recovery", "PicassoSR detection"),
    ("vmi_picasso", "h5_dir", "dir", "HDF5 directory"),
    ("vmi_picasso", "h5_pattern", "str", "HDF5 pattern"),
    ("vmi_picasso", "h5_dataset", "str", "Frame dataset"),
    ("vmi_picasso", "h5_meta", "str", "Metadata dataset"),
    ("vmi_picasso", "gmd_map_path", "file:.txt", "GMD map file (empty = raw/meta)"),
    ("vmi_picasso", "dark_file", "file:.npy", "Pre-computed dark .npy"),
    ("vmi_picasso", "output_dir", "dir", "Output directory"),
    ("vmi_picasso", "checkpoint_file", "str", "Checkpoint filename"),
    ("vmi_picasso", "box_size", "int", "Box size (odd)"),
    ("vmi_picasso", "min_net_gradient", "float", "Min net gradient"),
    ("vmi_picasso", "camera_baseline", "float", "Camera baseline"),
    ("vmi_picasso", "camera_sensitivity", "float", "Camera sensitivity"),
    ("vmi_picasso", "camera_gain", "float", "Camera gain"),
    ("vmi_picasso", "camera_qe", "float", "Camera QE"),
    ("vmi_picasso", "mle_convergence", "float", "MLE convergence"),
    ("vmi_picasso", "mle_max_iterations", "int", "MLE max iterations"),
    ("vmi_picasso", "mle_method", "select:sigma,sigmaxy", "MLE method"),
    ("vmi_picasso", "fitting_method", "select:mle,lq", "Fitting method"),
    ("vmi_picasso", "tuning_frame_index", "int", "Tuning frame index (blank = random)"),
    ("picasso_recovery", "recovery_center_x", "float", "Detector center X (zero-based column)"),
    ("picasso_recovery", "recovery_center_y", "float", "Detector center Y (zero-based row)"),
    ("picasso_recovery", "recovery_radius", "float", "Recovery radius (pixels)"),
    ("picasso_recovery", "recovery_profile", "file:.h5,.hdf5", "Measured flash profile (blank = bundled)"),
    ("picasso_recovery", "recovery_profile_dataset", "str", "HDF5 profile dataset"),
    ("picasso_recovery", "recovery_min_amplitude", "float", "Minimum matched amplitude (ADU)"),
    ("picasso_recovery", "recovery_min_separation", "float", "Minimum seed separation (pixels)"),
    ("hgcm", "hgcm_repo", "dir", "HGCM.jl checkout"),
    ("hgcm", "hgcm_output_dir", "dir", "HGCM output directory"),
    ("hgcm", "hgcm_threshold", "float", "Threshold above background (ADU)"),
    ("hgcm", "hgcm_min_area", "int", "Minimum area (pixels)"),
    ("hgcm", "hgcm_overlap_area", "int", "Overlap area (pixels)"),
    ("hgcm", "hgcm_overlap_method", "select:profile,gradient", "Overlap method"),
    ("hgcm", "hgcm_merge_radius", "float", "Merge radius (pixels)"),
    ("hgcm", "hgcm_tiles", "int", "Julia labeling strips"),
    ("hgcm", "hgcm_profile", "file:.h5,.hdf5", "Measured flash profile (blank = bundled)"),
    ("hgcm", "hgcm_profile_dataset", "str", "HDF5 profile dataset"),
    ("hgcm", "hgcm_min_amplitude", "float", "Minimum fitted amplitude (ADU)"),
    ("hgcm", "hgcm_min_separation", "float", "Minimum fitted separation (pixels)"),
    ("hgcm", "hgcm_fit_passes", "int", "Fit passes"),
    ("hgcm", "hgcm_subpixels", "int", "Subpixel subdivisions"),
    ("hgcm", "hgcm_saturation", "float", "Saturation level (ADU, blank = off)"),
    ("hgcm", "hgcm_gradient_warm_start", "bool", "Gradient warm start"),
    ("hgcm", "hgcm_split_min_rms_gain", "float", "Split minimum RMS gain (ADU, blank = off)"),
    ("hgcm", "hgcm_central_recovery", "bool", "Central flash recovery (experimental)"),
    ("hgcm", "hgcm_recovery_center_x", "float", "Recovery center X (zero-based column)"),
    ("hgcm", "hgcm_recovery_center_y", "float", "Recovery center Y (zero-based row)"),
    ("hgcm", "hgcm_recovery_radius", "float", "Recovery radius (pixels)"),
    ("processing", "enable_parallel", "bool", "Parallel processing"),
    ("processing", "num_cores", "int", "CPU cores"),
    ("processing", "enable_dark_subtraction", "bool", "Dark subtraction"),
    ("processing", "enable_median_subtraction", "bool", "Per-frame median subtraction"),
    ("processing", "enable_flat_field", "bool", "Flat field"),
    ("processing", "flat_field_file", "file:.txt,.npy", "Flat field file"),
    ("processing", "enable_circular_mask", "bool", "Circular mask"),
    ("processing", "mask_center_x", "float", "Mask center X (empty = image center)"),
    ("processing", "mask_center_y", "float", "Mask center Y (empty = image center)"),
    ("processing", "mask_radius", "float", "Mask radius (empty = automatic)"),
    ("processing", "tuning_only", "bool", "Tuning mode only"),
    ("processing", "frame_limit", "int", "Frame limit (0 = all)"),
    ("histogram", "enable_abel", "bool", "Abel inversion"),
    ("histogram", "abel_rotation_deg", "float", "Image rotation before Abel inversion (°)"),
    ("histogram", "resolution_factor", "int", "Histogram resolution factor"),
    ("histogram", "abel_brightest", "bool", "Use brightest pixel as center"),
    ("histogram", "abel_center_x", "float", "Center X (histogram px)"),
    ("histogram", "abel_center_y", "float", "Center Y (histogram px)"),
    ("energy_calibration", "alpha", "float", "α (eV/pixel²; empty = uncalibrated)"),
    ("energy_calibration", "fit_xe_4d", "bool", "Fit Xe 4d doublet → hν and α in console"),
    ("energy_calibration", "fit_min_px2", "float", "Xe fit min (pixel²; empty = auto)"),
    ("energy_calibration", "fit_max_px2", "float", "Xe fit max (pixel²; empty = auto)"),
    ("gmd", "enable_gmd_weighting", "bool", "GMD weighting"),
    ("gmd", "gmd_weight_min", "float", "GMD weight min"),
    ("gmd", "gmd_weight_max", "float", "GMD weight max"),
]

ADVANCED_KEYS = {
    "camera_baseline", "camera_sensitivity", "camera_gain", "camera_qe",
    "mle_convergence", "mle_max_iterations", "mle_method", "fitting_method",
}
PICASSO_KEYS = ADVANCED_KEYS | {"box_size", "min_net_gradient", "picasso_mode"}
PROFILE_KEYS = {"hgcm_profile", "hgcm_profile_dataset", "hgcm_min_amplitude", "hgcm_min_separation",
                "hgcm_fit_passes", "hgcm_subpixels", "hgcm_saturation", "hgcm_gradient_warm_start",
                "hgcm_split_min_rms_gain"}


def _capture_outputs(job, line):
    for prefix, artifact in ABEL_LOGS.items():
        if line.startswith(prefix):
            job.extra["generated_abel"].add(artifact)
    return False


def _artifacts(job):
    if job.extra.get("tuning_only"):
        return tuple(TUNING_FILES)
    return ("checkpoint", *BATCH_FILES, *(key for key in ABEL_FILES if key in job.extra.get("generated_abel", ())))


def centroid_backend_choices():
    choices = {"picasso": "PicassoSR"}
    if shared.julia_backend_available("hgcm"):
        choices["hgcm"] = "HGCM (Julia)"
    return choices


def scan_centroid_backend_field(save):
    backend = ui.select(centroid_backend_choices(), label="Centroiding backend", value="picasso") \
        .classes("w-full").props("outlined dense")
    if not shared.julia_backend_available("hgcm"):
        backend.disable()
    else:
        save(backend, "centroid_backend")
    store = shared.settings_store()
    key = storage_key("vmi_picasso", "picasso_mode")
    store.setdefault(key, "standard")
    ui.label().classes("vmi-caption").bind_text_from(store, key, lambda mode: PICASSO_MODES[mode]) \
        .bind_visibility_from(backend, "value", lambda value: value == "picasso")
    if shared.julia_backend_available("hgcm"):
        recovery_key = storage_key("hgcm", "hgcm_central_recovery")
        store.setdefault(recovery_key, False)
        ui.label().classes("vmi-caption").bind_text_from(
            store, recovery_key,
            lambda enabled: f"Uses saved HGCM settings from Centroiding. Central flash recovery is "
                            f"{'on' if enabled else 'off'}.",
        ).bind_visibility_from(backend, "value", lambda value: value == "hgcm")
    return backend


def scan_centroid_metadata(vmi, backend):
    if not isinstance(backend, str) or backend not in centroid_backend_choices():
        raise ValueError("Choose a supported centroiding backend for this workbench.")
    vmi["backend"] = backend
    if backend == "hgcm":
        metadata = {"centroid_backend": backend, "hgcm_central_recovery": vmi["hgcm"]["hgcm_central_recovery"]}
        if shared.managed_checkout("hgcm"):
            metadata["hgcm_runtime_id"] = shared.SERVER.julia.hgcm_id
        return metadata
    metadata = {"centroid_backend": backend, "picasso_mode": vmi["picasso_mode"]}
    if central_recovery(vmi):
        metadata["picasso_recovery"] = vmi["picasso_recovery"]
    return metadata


def centroid_result_label(metadata):
    backend = metadata.get("centroid_backend")
    if backend == "hgcm":
        return "HGCM (Julia) · Central flash recovery on" if metadata.get("hgcm_central_recovery") else "HGCM (Julia)"
    return PICASSO_MODES.get(metadata.get("picasso_mode"), "PicassoSR" if backend == "picasso" else "")


def set_scan_centroid_destination(vmi, source, destination, checkpoint_stem):
    vmi.update(h5_dir=str(source), output_dir=str(destination),
               checkpoint_file=f"{checkpoint_stem}-{source.name}.h5")
    if vmi["backend"] == "hgcm":
        vmi["hgcm"]["hgcm_output_dir"] = str(destination)


def centroid_job(snapshot, *, reuse_checkpoint=True, checkpoint_only=False):
    cwd = centroid_dir(CENTROID_DIR)
    vmi = snapshot["vmi_picasso"]
    processing = vmi["processing"]
    managed = shared.managed_checkout("hgcm") if vmi["backend"] == "hgcm" else None
    if vmi["backend"] == "hgcm" and shared.SERVER:
        if managed is None:
            raise ValueError("HGCM requires a server-managed checkout in shared mode.")
        snapshot = deepcopy(snapshot)
        vmi = snapshot["vmi_picasso"]
        vmi["hgcm"]["hgcm_repo"] = str(managed)
    validate_settings(snapshot, require_input=True)
    destination = checked_path(_output_dir(snapshot, checkpoint_only=checkpoint_only), write=True)
    if destination.exists() and not destination.is_dir():
        raise ValueError("Choose an output directory.")
    inputs = [("HDF5 directory", vmi["h5_dir"]),
              ("GMD map", vmi["gmd_map_path"] if vmi["gmd"]["enable_gmd_weighting"] else ""),
              ("dark frame", vmi["dark_file"] if processing["enable_dark_subtraction"] else ""),
              ("flat field", processing["flat_field_file"] if processing["enable_flat_field"] else "")]
    if vmi["backend"] == "hgcm":
        from vmi_analysis.centroiding.hgcm_backend import hgcm_repo_path, profile_path
        from vmi_analysis.pes_julia import HDF5_SUFFIXES, input_file

        hgcm = vmi["hgcm"]
        if hgcm["hgcm_repo"].strip():
            inputs.append(("HGCM checkout", hgcm_repo_path(cwd / Path(hgcm["hgcm_repo"]).expanduser())))
        if hgcm["hgcm_overlap_method"] == "profile":
            profile = cwd / profile_path(hgcm)
            if managed and hgcm["hgcm_profile"].strip():
                profile = checked_path(profile)
                hgcm["hgcm_profile"] = str(profile)
            inputs.append(("flash profile", input_file(profile, HDF5_SUFFIXES, "flash profile")))
    elif central_recovery(vmi):
        from vmi_analysis.centroiding.picasso_recovery import profile_path
        from vmi_analysis.pes_julia import HDF5_SUFFIXES, input_file

        recovery = vmi["picasso_recovery"]
        profile = profile_path(recovery)
        if recovery["recovery_profile"].strip():
            profile = checked_path(profile, cwd=cwd)
            snapshot = deepcopy(snapshot)
            vmi = snapshot["vmi_picasso"]
            vmi["picasso_recovery"]["recovery_profile"] = str(profile)
        inputs.append(("flash profile", input_file(profile, HDF5_SUFFIXES, "flash profile")))
    args = centroid_cli_args(snapshot)
    if checkpoint_only:
        args.append("--checkpoint-only")
    tuning = processing["tuning_only"]
    paths = TUNING_FILES if tuning else BATCH_FILES | ABEL_FILES
    extra = {key: str(validate_distinct_output(
        checked_path(destination / filename, write=True), inputs, cwd=cwd))
        for key, filename in paths.items()}
    if not tuning:
        checkpoint = checked_path(destination / vmi["checkpoint_file"], write=True)
        checkpoint = validate_distinct_output(
            checkpoint, [*inputs, *((key.replace("_", " "), path) for key, path in extra.items())],
            cwd=cwd, output_label="checkpoint",
        )
        if not reuse_checkpoint:
            if os.path.lexists(checkpoint):
                raise ValueError("The checkpoint already exists. Choose a new filename or explicitly request reuse.")
            args.append("--require-new-checkpoint")
        extra["checkpoint"] = str(checkpoint)
    form = {f"{group}.{key}": _section(snapshot, group)[key] for group, key, _ in options()}
    extra.update(output_dir=str(destination), tuning_only=tuning, panel_form=form, generated_abel=set())
    if managed:
        extra["hgcm_runtime_id"] = shared.SERVER.julia.hgcm_id
    return Job(JOB_NAME, cwd=str(cwd), extra=extra, consume_output=_capture_outputs,
               cmd=[sys.executable, "-m",
                    "vmi_analysis.centroiding.process_andor_vmi_PICASSO_v5_h5_batch", *args])


def agent_operations():
    fields = {key: (kind, label) for _, key, kind, label in FIELDS}
    parameters = {}
    for group, key, default in options():
        if (key == "meta_column_gmd" or (group == "hgcm" and not shared.julia_backend_available("hgcm"))
                or (shared.SERVER and key == "hgcm_repo")):
            continue  # Deprecated by the CLI.
        kind, label = fields.get(key, ("", key.replace("_", " ").capitalize()))
        choices = kind.removeprefix("select:").split(",") if kind.startswith("select:") else None
        if kind == "dir" or kind.startswith("file:"):
            value_type = "path"
        elif type(default) is bool:
            value_type = "boolean"
        elif type(default) is int or key == "tuning_frame_index":
            value_type = "integer"
        elif type(default) is str:
            value_type = "string"
        else:
            value_type = "number"
        if default is None:
            value_type += " or null"
        parameters[key] = {"type": value_type, "description": label, "default": default}
        if choices:
            parameters[key]["choices"] = choices
    parameters["backend"]["choices"] = list(centroid_backend_choices())
    if shared.julia_backend_available("hgcm"):
        parameters["hgcm_central_recovery"]["description"] += (
            ". Suppress unresolved low-energy structure in the central image. Supply both recovery center coordinates."
        )
    parameters["h5_pattern"]["description"] = "Filename-only glob in the HDF5 directory"
    parameters["h5_dir"]["description"] = "Required directory containing camera HDF5 files"
    parameters["output_dir"]["description"] = "Output directory. Defaults to centroiding/vmi_output in the workspace."
    parameters["gmd_map_path"]["description"] = "Existing timestamp map required for Agent batch GMD weighting"
    for key, coordinate in zip(ABEL_CENTER_KEYS, ("column", "row"), strict=True):
        parameters[key]["description"] = (f"Zero-based histogram {coordinate} before rotation. "
                                          "Set abel_brightest to false and supply both coordinates.")
    for name, label in QUADRANT_LABELS.items():
        parameters[f"quadrant_{name}"]["description"] = f"Use the {label.lower()} quadrant after rotation"
    parameters["symmetry_axis"].update(choices=list(SYMMETRY_AXES),
                                       description="Symmetry averaging for the selected detector quadrants")
    parameters["reuse_checkpoint"] = {
        "type": "boolean", "default": False,
        "description": "Allow a compatible saved checkpoint to skip detection. Applies only to batch runs.",
    }
    description = {
        "panel": JOB_NAME,
        "summary": "Locate electron spots with PicassoSR or HGCM where configured. Use tuning_only for a single-frame check or run "
                   "a batch to produce a localization checkpoint, VMI image and optional Abel spectrum.",
        "parameters": parameters,
        "manual": JOB_NAME,
        "outputs": [*TUNING_FILES, "checkpoint", *BATCH_FILES, *ABEL_FILES],
    }
    return (PanelOperation("centroiding", description, _prepare_agent, (JOB_NAME,), artifacts=_artifacts),)


def _prepare_agent(_jobs, params):
    snapshot = load_settings()
    saved = centroid_settings()["vmi_picasso"]
    snapshot["vmi_picasso"].update(picasso_mode=saved["picasso_mode"], picasso_recovery=saved["picasso_recovery"])
    if shared.managed_checkout("hgcm"):
        snapshot["vmi_picasso"]["hgcm"].update(saved["hgcm"])
    for group, key, default in options():
        if key not in params:
            continue
        value = params[key]
        if type(default) is bool:
            boolean(value)
        elif type(default) is str:
            if not isinstance(value, str) or "\x00" in value:
                raise ValueError(f"Enter text for {key}.")
        elif value is not None or default is not None:
            integer = type(default) is int or key == "tuning_frame_index"
            if ((integer and type(value) is not int) or (not integer and type(value) not in (float, int))
                    or (type(value) is float and not isfinite(value))):
                raise ValueError(f"Enter a valid numeric value for {key}.")
        _section(snapshot, group)[key] = value

    vmi = snapshot["vmi_picasso"]
    proc = vmi["processing"]
    vmi["h5_dir"] = str(resolve_path(vmi["h5_dir"]))
    if not Path(vmi["h5_dir"]).is_dir():
        raise ValueError("Choose an existing HDF5 directory.")
    validate_h5_pattern(vmi["h5_pattern"])
    if vmi["backend"] == "hgcm":
        hgcm = vmi["hgcm"]
        if shared.SERVER:
            managed = shared.managed_checkout("hgcm")
            if managed is None:
                raise ValueError("HGCM requires a server-managed checkout in shared mode.")
            hgcm["hgcm_repo"] = str(managed)
        else:
            hgcm["hgcm_repo"] = str(resolve_path(hgcm["hgcm_repo"]))
        if "hgcm_output_dir" in params or "output_dir" in params:
            path = hgcm["hgcm_output_dir"] if "hgcm_output_dir" in params else vmi["output_dir"]
            hgcm["hgcm_output_dir"] = str(resolve_path(path, write=True))
        if hgcm["hgcm_overlap_method"] == "profile" and hgcm["hgcm_profile"].strip():
            hgcm["hgcm_profile"] = str(resolve_path(hgcm["hgcm_profile"]))
    elif "output_dir" in params:
        vmi["output_dir"] = str(resolve_path(vmi["output_dir"], write=True))
    if central_recovery(vmi) and "recovery_profile" in params:
        recovery = vmi["picasso_recovery"]
        if recovery["recovery_profile"].strip():
            recovery["recovery_profile"] = str(resolve_path(recovery["recovery_profile"]))
    validate_checkpoint_filename(vmi["checkpoint_file"])
    for key, choices in (("fitting_method", ("mle", "lq")), ("mle_method", ("sigma", "sigmaxy"))):
        if vmi[key] not in choices:
            raise ValueError(f"Choose a valid {key.replace('_', ' ')}.")
    for key, group, needed, label in (
        ("dark_file", vmi, proc["enable_dark_subtraction"], "precomputed dark .npy file"),
        ("flat_field_file", proc, proc["enable_flat_field"], "flat field file"),
        ("gmd_map_path", vmi, not proc["tuning_only"] and vmi["gmd"]["enable_gmd_weighting"], "GMD map"),
    ):
        path = resolve_path(group[key]) if group[key].strip() else None
        if needed and (path is None or not path.is_file() or (key == "dark_file" and path.suffix.lower() != ".npy")):
            raise ValueError(f"Choose an existing {label}.")
        group[key] = str(path) if path is not None else ""

    reuse = boolean(params.get("reuse_checkpoint", False))
    try:
        job = centroid_job(snapshot, reuse_checkpoint=reuse)
    except OverflowError as exc:
        raise ValueError("Enter finite Centroiding settings.") from exc
    summary = {"Centroiding backend": "HGCM (Julia)" if vmi["backend"] == "hgcm" else
               PICASSO_MODES[vmi["picasso_mode"]],
               "Mode": "Single-frame tuning" if proc["tuning_only"] else "Batch",
               "Output directory": job.extra["output_dir"]}
    if not proc["tuning_only"]:
        summary["Checkpoint"] = job.extra["checkpoint"]
        summary["Checkpoint policy"] = ("Reuse a compatible checkpoint if present and skip localization"
                                        if reuse else "Calculate new localizations")
        if vmi["histogram"]["enable_abel"]:
            summary["Abel quadrants"] = selected_quadrants(vmi["histogram"])
            summary["Symmetry axis"] = vmi["histogram"]["symmetry_axis"]
    labels = {key: label for _, key, _, label in FIELDS}
    for group, key, _ in options():
        if (group == "hgcm" and vmi["backend"] != "hgcm") or (key in PICASSO_KEYS and vmi["backend"] == "hgcm"):
            continue
        if group == "picasso_recovery" and not central_recovery(vmi):
            continue
        if key in ("backend", "output_dir", "hgcm_output_dir", "tuning_only", "checkpoint_file", "meta_column_gmd", "symmetry_axis") \
                or key.startswith("quadrant_"):
            continue
        value = _section(snapshot, group)[key]
        if (key in labels and value not in (None, "")) or key in params:
            summary[labels.get(key, key.replace("_", " ").capitalize())] = value
    return job, summary


def build(jobs: JobManager) -> None:
    def restore_form(job):
        form = adopt_agent_form(job, "centroid")
        for (group, key, _), widget in widgets.items():
            if f"{group}.{key}" in form:
                widget.value = form[f"{group}.{key}"]

    view = JobView(jobs, job_name=JOB_NAME, results_builder=_results, attach_builder=restore_form)
    theme.panel_header(
        "Centroiding",
        "Locate electron spots and build a VMI image. Use a single frame to tune detection.",
        view=view)

    doc = centroid_settings()
    widgets = {}

    def render_fields(group, caption=None, *, advanced=False):
        if caption:
            theme.form_section(caption)
        with field_grid():
            for section, key, kind, label in FIELDS:
                if section != group or key == "backend" or (key in ADVANCED_KEYS) != advanced:
                    continue
                if shared.SERVER and key == "hgcm_repo":
                    continue
                value = _section(doc, section).get(key, "")
                widget = (ui.select(PICASSO_MODES, value=value, label=label).props("outlined dense")
                          if key == "picasso_mode" else _make_widget(kind, label, value))
                wid = persist(widget, storage_key(section, key))
                widgets[(section, key, kind)] = wid
                if key in PICASSO_KEYS or key == "output_dir":
                    wid.bind_visibility_from(backend, "value", lambda value: value == "picasso")
                if key in PROFILE_KEYS or key == "hgcm_merge_radius":
                    method = widgets["hgcm", "hgcm_overlap_method", "select:profile,gradient"]
                    target = "gradient" if key == "hgcm_merge_radius" else "profile"
                    wid.bind_visibility_from(method, "value", lambda value, target=target: value == target)
                if key == "hgcm_repo" and not wid.value:
                    wid.value = settings_store().get("electron_live.hgcm_repo") or str(REPO_ROOT.parent / "HGCM.jl")
                if key == "hgcm_split_min_rms_gain":
                    wid.tooltip("Compare one profile with two for each fitted candidate. "
                                "Accept two profiles only when the fit improves by at least this amount.")
                if key == "hgcm_central_recovery":
                    wid.tooltip("Suppress unresolved low-energy structure by subtracting a smooth background "
                                "and refitting near the center. Check the 2D image for a central hollow.")
                if key in (*HGCM_RECOVERY_CENTER_KEYS, "hgcm_recovery_radius"):
                    wid.min = 0
                    wid.bind_visibility_from(widgets["hgcm", "hgcm_central_recovery", "bool"], "value")
                if key in (*RECOVERY_CENTER_KEYS, "recovery_radius", "recovery_min_amplitude", "recovery_min_separation"):
                    wid.min = 0
                if key == "enable_median_subtraction":
                    wid.bind_enabled_from(widgets[(section, "enable_dark_subtraction", "bool")], "value", not_)
                    wid.tooltip("Subtract the 3σ-clipped median of each frame.")
                if key == "frame_limit":
                    wid.min = 0
                    wid.props("step=1")
                    wid.bind_enabled_from(widgets[(section, "tuning_only", "bool")], "value", not_)
                if key == "abel_rotation_deg":
                    wid.bind_enabled_from(widgets[(section, "enable_abel", "bool")], "value")
                    wid.props('hint="Align the polarization vertically. Use 0° if it is already vertical. '
                              'Positive angles rotate counterclockwise."')

    def save_abel_field(widget, key):
        widget.bind_enabled_from(widgets[("histogram", "enable_abel", "bool")], "value")
        kind = "str" if key == "symmetry_axis" else "bool"
        widgets[("histogram", key, kind)] = persist(widget, storage_key("histogram", key))
        return widget

    def bind_abel_center_fields():
        enabled = widgets[("histogram", "enable_abel", "bool")]
        brightest = widgets[("histogram", "abel_brightest", "bool")]
        brightest.bind_enabled_from(enabled, "value")
        coordinates = [widgets[("histogram", key, "float")] for key in ABEL_CENTER_KEYS]

        def update_coordinates(_=None):
            for field in coordinates:
                field.set_enabled(enabled.value and not brightest.value)

        for field, axis in zip(coordinates, ("column", "row"), strict=True):
            field.min = 0
            field.props(f'hint="Zero-based {axis} before rotation"')
        enabled.on_value_change(update_coordinates)
        brightest.on_value_change(update_coordinates)
        update_coordinates()

    section_toggle_props = 'header-class="vmi-section-toggle text-primary" expand-icon-class="text-primary"'
    with theme.panel_card():
        choices = centroid_backend_choices()
        backend = ui.select(choices, value=doc["vmi_picasso"]["backend"] if doc["vmi_picasso"]["backend"] in choices else "picasso",
                            label="Centroiding backend").classes("w-56").props("outlined dense")
        if "hgcm" in choices:
            persist(backend, storage_key("vmi_picasso", "backend"))
        widgets["vmi_picasso", "backend", "select:picasso,hgcm"] = backend
        backend.set_visibility("hgcm" in choices)
        render_fields("vmi_picasso", "Paths and detection")
        mode = widgets["vmi_picasso", "picasso_mode", "select:standard,central_recovery"]
        with ui.column().classes("w-full").bind_visibility_from(backend, "value", lambda value: value == "picasso"):
            with ui.column().classes("w-full").bind_visibility_from(mode, "value",
                                                                  lambda value: value == "central_recovery"):
                render_fields("picasso_recovery", "Central flash recovery")
                ui.label(
                    "Use the center in the raw camera frame. Central spots use a 7 × 7 Gaussian MLE fit. "
                    f"Results go in the {RECOVERY_OUTPUT_SUBDIR} subfolder. "
                    "Electron Delay Scan and both electron covariance panels inherit this mode."
                ).classes("vmi-caption")
        with ui.expansion("Advanced Options", icon="tune").classes("w-full").props(section_toggle_props) \
                .bind_visibility_from(backend, "value", lambda value: value == "picasso"):
            render_fields("vmi_picasso", advanced=True)
        if "hgcm" in choices:
            with ui.column().classes("w-full").bind_visibility_from(backend, "value", lambda value: value == "hgcm"):
                if shared.SERVER:
                    ui.label("Uses the server-managed HGCM checkout.").classes("vmi-caption")
                render_fields("hgcm", "HGCM detection")
        render_fields("processing", "Processing")
        render_fields("histogram", "Histogram")
        bind_abel_center_fields()
        abel_quadrant_fields(save_abel_field)
        with ui.expansion("Energy Calibration", icon="show_chart") \
                .classes("w-full").props(section_toggle_props):
            ui.label("E = α × r². Intensity is unchanged. Leave α empty for pixel². Xe fitting reports "
                     "a suggested α without changing your input. Fit limits "
                     "always use pixel².") \
                .classes("vmi-subtitle")
            render_fields("energy_calibration", "Energy calibration / Xe 4d fit")
        render_fields("gmd", "GMD normalization")

        def run():
            if not _save(widgets):
                return
            snapshot = centroid_settings()
            try:
                view.attach(jobs.submit(centroid_job(snapshot)))
            except (OSError, ValueError) as exc:
                ui.notify(str(exc), type="negative")

        def show_saved():
            if view.job is not None and view.job.status in ("running", "queued"):
                ui.notify("Wait for the current job to finish before loading saved results.", type="info")
                return
            view.results.clear()
            with view.results:
                try:
                    _result_files(_output_dir(centroid_settings()))
                except (OSError, ValueError) as exc:
                    ui.notify(str(exc), type="warning")
            view.open_console()
        with action_bar(view, on_click=run):
            ui.button("View saved results", icon="insights",
                      on_click=show_saved).props("flat color=secondary")
            ui.button("Clear outputs", icon="delete",
                      on_click=lambda: _clear_outputs(view)) \
                .props("flat color=negative").classes("vmi-action-danger")

    view.place_console()
    with ui.expansion("Checkpoint contents", icon="description", value=False).classes("w-full"):
        ui.label("The batch checkpoint stores one row per detected event in the HDF5 table /localizations. "
                 "Centroiding can resume from this table, and Binning uses it as input.")
        ui.label(
            "x, y          Spot coordinates in zero-based detector pixels\n"
            "frame         Zero-based frame index across the input files\n"
            "\nPicassoSR\n"
            "mass          Fitted photon count\n"
            "size          Mean fitted spot width (σx and σy) in pixels\n"
            "ecc           Eccentricity, 1 − smaller width / larger width\n"
            "signal        Photon count divided by π × size²\n"
            "net_gradient  Picasso’s spot-detection score\n"
            "\nHGCM\n"
            "hgcm_weight_adu  Spot signal or fitted amplitude in ADU\n"
            "hgcm_group_area  Number of above-threshold pixels in the group\n"
            "hgcm_method      0 = moment, 1 = gradient, 2 = profile"
        ).classes("font-mono text-xs whitespace-pre-wrap select-text")
        ui.label("File attributes record the background subtraction mode. With a frame limit, "
                 "they also record the requested limit and the number of frames processed.")


def _make_widget(kind: str, label: str, value):
    if kind == "bool":
        return ui.checkbox(label, value=bool(value))
    if kind.startswith("select:"):
        options = kind.split(":", 1)[1].split(",")
        return ui.select(options, value=str(value) if value != "" else options[0],
                         label=label).props("outlined dense")
    if kind in ("int", "float"):
        return ui.number(label, value=value if value != "" else None) \
            .props("outlined dense")
    if kind == "dir":
        return path_input(label, str(value), browse="dir")
    if kind.startswith("file:"):
        filters = kind.split(":", 1)[1].split(",")
        return path_input(label, str(value), browse="file", filters=filters)
    return ui.input(label, value=str(value)).props("outlined dense")


def _save(widgets) -> bool:
    """Validate and snapshot the form before submitting; never write TOML."""
    doc = centroid_settings()
    for (section, key, kind), wid in widgets.items():
        sec = _section(doc, section)
        v = wid.value
        if kind == "bool":
            sec[key] = bool(v)
        elif kind in ("int", "float"):
            if key == "frame_limit":
                sec[key] = v or 0
            elif (v is None or v == "") and section == "energy_calibration":
                sec[key] = None
            elif (v is None or v == "") and key in ("tuning_frame_index", "hgcm_saturation",
                                                   "hgcm_split_min_rms_gain", "mask_center_x",
                                                   "mask_center_y", "mask_radius", *ABEL_CENTER_KEYS,
                                                   *RECOVERY_CENTER_KEYS, *HGCM_RECOVERY_CENTER_KEYS):
                sec[key] = None
            else:
                sec[key] = (int(v or 0) if kind == "int"
                            else float(v or 0.0))
        else:
            sec[key] = str(v)
    try:
        if managed := shared.managed_checkout("hgcm"):
            doc["vmi_picasso"]["hgcm"]["hgcm_repo"] = str(managed)
        validate_settings(doc)
    except ValueError as exc:
        ui.notify(str(exc), type="negative")
        return False
    for section, key, _ in widgets:
        settings_store()[storage_key(section, key)] = _section(doc, section)[key]
    return True


def _clear_outputs(view: JobView) -> None:
    """Delete centroiding outputs so the next Run starts fresh.

    The script skips the whole batch when the checkpoint exists
    ("[Resume] Found checkpoint"), so a stale checkpoint must be removed
    explicitly to force re-localization.
    """
    doc = centroid_settings()
    out_dir = _output_dir(doc)
    vmi = doc["vmi_picasso"]
    inputs = (("HDF5 directory", vmi["h5_dir"]), ("GMD map", vmi["gmd_map_path"]),
              ("dark frame", vmi["dark_file"]), ("flat field", vmi["processing"]["flat_field_file"]))
    if vmi["backend"] == "hgcm" and vmi["hgcm"]["hgcm_overlap_method"] == "profile":
        from vmi_analysis.centroiding.hgcm_backend import profile_path
        inputs += (("flash profile", profile_path(vmi["hgcm"])),)
    elif central_recovery(vmi):
        from vmi_analysis.centroiding.picasso_recovery import profile_path

        inputs += (("flash profile", profile_path(vmi["picasso_recovery"])),)
    try:
        if central_recovery(vmi):
            validate_checkpoint_filename(vmi["checkpoint_file"])
        out_dir = checked_path(out_dir, write=True)
        checkpoint = validate_distinct_output(out_dir / vmi["checkpoint_file"], inputs,
                                              cwd=centroid_dir(CENTROID_DIR), output_label="checkpoint")
        checkpoint = checked_path(checkpoint, write=True)
        for name in OUTPUT_NAMES:
            validate_distinct_output(out_dir / name, inputs, cwd=centroid_dir(CENTROID_DIR))
    except (OSError, ValueError) as exc:
        ui.notify(str(exc), type="warning")
        return
    existing = [out_dir / name for name in OUTPUT_NAMES if (out_dir / name).is_file()]
    has_checkpoint = checkpoint.is_file()
    if not existing and not has_checkpoint:
        ui.notify(f"Nothing to delete in {out_dir}", type="info")
        return
    expected = {path: path.lstat() for path in existing}
    if has_checkpoint:
        expected[checkpoint] = checkpoint.lstat()

    def _size(p: Path) -> str:
        n = p.stat().st_size
        return (f"{n / 2**30:.2f} GiB" if n >= 2**30 else
                f"{n / 2**20:.1f} MiB" if n >= 2**20 else f"{n / 2**10:.1f} KiB")

    with ui.dialog() as dlg, ui.card():
        ui.label("Delete centroiding outputs?").classes("vmi-caption")
        for p in existing:
            ui.label(f"{p.name}  ({_size(p)})").style("font-family: monospace")
        with ui.row().classes("items-center gap-2"):
            chk = ui.checkbox(value=has_checkpoint)
            warn = (" — regenerating it takes a full batch run"
                    if has_checkpoint else "")
            ui.label(f"Also delete checkpoint {checkpoint.name} "
                     f"({_size(checkpoint) if has_checkpoint else 'missing'})"
                     f"{warn}").style("font-family: monospace")
        with ui.row().classes("gap-2"):
            ui.button("Delete", color="negative",
                      on_click=lambda: do_delete(chk.value))
            ui.button("Cancel", on_click=dlg.close).props("flat")
    dlg.open()

    def do_delete(with_checkpoint: bool) -> None:
        doomed = list(existing)
        if with_checkpoint and has_checkpoint:
            doomed.append(checkpoint)
        failed = delete_outputs(doomed, expected=expected)
        if failed is None:
            return
        dlg.close()
        view.clear_results()
        if failed:
            ui.notify("Could not delete: " + "; ".join(failed),
                      type="negative")
        else:
            ui.notify(f"Deleted {len(doomed)} file(s) from {out_dir}",
                      type="positive")


def _results(job: Job):
    if job.status != "done":
        return
    out_dir = Path(job.extra["output_dir"])
    _result_files(out_dir, tuning_only=job.extra.get("tuning_only") if job.extra.get("agent_panel") else None)


def _interactive_plot(figure, *, tuning=False):
    controls = []
    color_limits = []
    with ui.row().classes("gap-4 flex-wrap"):
        for index, trace in enumerate(figure.data):
            if trace.type != "heatmap":
                continue
            name = "Tuning" if tuning else "Raw VMI" if index == 0 else "Abel VMI"
            kind = "tuning" if tuning else "raw" if index == 0 else "abel"
            key = f"centroid.{kind}_colormap"
            with ui.row().classes("gap-3 flex-wrap items-start"):
                colors = persist(ui.select(list(COLORMAPS), value=RESULT_COLORMAP_DEFAULTS[key],
                                           label=f"{name} colormap").classes("w-52").props("outlined dense"),
                                 key)
                if not tuning:
                    defaults = (trace.zmin, trace.zmax)
                    fields = tuple(num_input(f"{name} {bound} (counts)", None, step="any")
                                   .classes("w-44").props(f'placeholder="Auto ({10 ** default:.4g})"')
                                   .without_auto_validation()
                                   for bound, default in zip(("Vmin", "Vmax"), defaults, strict=True))
                    color_limits.append((index, fields, defaults))
            trace.colorscale = get_colorscale(colors.value)
            controls.append((index, colors))

    if not tuning and any(trace.xaxis == "x3" for trace in figure.data):
        axes = _section(centroid_settings(), "spectrum_plot")
        with ui.expansion("Summary spectrum plot axes", icon="show_chart").classes("w-full"):
            with field_grid():
                limits = {
                    (axis, bound): persist(
                        num_input(f"Spectrum {axis} {bound} (-1 = auto)", axes[f"{axis}_{bound}"], step="any"),
                        storage_key("spectrum_plot", f"{axis}_{bound}"),
                    )
                    for axis in ("x", "y") for bound in ("min", "max")
                }
            ui.button("Apply spectrum axes", on_click=lambda: apply_limits()).props("flat")

        def axis_layout():
            return {
                f"{axis}axis3": linear_axis_limits(*(
                    None if limits[axis, bound].value == -1 else limits[axis, bound].value
                    for bound in ("min", "max")
                ))
                for axis in ("x", "y")
            }

        def apply_limits():
            try:
                settings = axis_layout()
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                return
            for axis, options in settings.items():
                plot.figure["layout"][axis].update(options)
            ui.run_javascript(f"({_APPLY_SPECTRUM_AXES})(getElement({plot.id}), {json.dumps(settings)})")

        try:
            for axis, options in axis_layout().items():
                figure.layout[axis].update(options)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")

    plot = ui.plotly(plot_options(figure)).classes("w-full").style(f"height: {PLOT_HEIGHT}px")

    def recolor(index, event):
        scale = get_colorscale(event.value)
        plot.figure["data"][index]["colorscale"] = scale
        plot.run_plot_method("restyle", {"colorscale": [scale]}, [index])

    def rescale(index, fields, defaults):
        minimum, maximum = fields
        try:
            low, high, ticks, labels = log_count_limits(minimum.value, maximum.value, defaults)
        except ValueError as exc:
            minimum.error = maximum.error = str(exc)
            return
        minimum.error = maximum.error = None
        limits = {"zmin": low, "zmax": high}
        data = plot.figure["data"][index]
        data.update(limits)
        data["colorbar"].update(tickvals=ticks, ticktext=labels)
        plot.run_plot_method("restyle", {**limits, "colorbar.tickvals": [ticks], "colorbar.ticktext": [labels]}, [index])

    for index, colors in controls:
        colors.on_value_change(lambda event, index=index: recolor(index, event))
    for index, fields, defaults in color_limits:
        for field in fields:
            field.on_value_change(lambda event, index=index, fields=fields, defaults=defaults:
                                  rescale(index, fields, defaults))
    return plot


def _result_files(out_dir: Path, *, tuning_only=None):
    out_dir = checked_path(out_dir)
    open_folder_button(out_dir, "open output folder")
    found = False
    for title, data_file, png_name, builder in (
        ("Tuning check", TUNING_DATA, "01_tuning_check_picasso.png", tuning_figure),
        ("Final summary", SUMMARY_DATA, "04_final_summary.png", summary_figure),
    ):
        if tuning_only is not None and (data_file == TUNING_DATA) != tuning_only:
            continue
        data, png = checked_path(out_dir / data_file), checked_path(out_dir / png_name)
        if not data.exists() and not png.exists():
            continue
        found = True
        ui.label(title).classes("vmi-caption")
        interactive = False
        if data.exists():
            try:
                figure = builder(data)
                ui.label("Drag inside a plot to zoom; wheel to zoom, Shift-drag to pan, double-click to reset. Hover for values.") \
                    .classes("vmi-subtitle")
                _interactive_plot(figure, tuning=data_file == TUNING_DATA)
                interactive = True
            except (ValueError, OSError, KeyError) as exc:
                ui.label(f"Interactive data could not be loaded: {exc}").classes("text-negative")
        elif png.exists():
            ui.label("Saved PNG only. Re-run this stage once to generate interactive data.").classes("vmi-subtitle")
        if png.exists():
            if interactive:
                with ui.expansion("Saved PNG", icon="image").classes("w-full"):
                    zoomable_image(file_url(png)).classes("w-full max-w-4xl")
            else:
                zoomable_image(file_url(png)).classes("w-full max-w-4xl")
    if not found:
        ui.label("No saved Centroiding plots found in this output directory.").classes("vmi-subtitle")
