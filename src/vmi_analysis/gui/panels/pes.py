"""Workbench panel for photoelectron spectra extracted from 2D VMI images."""

import asyncio
import csv
from html import escape
import io
import json
import re
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from nicegui import ui
from plotly.subplots import make_subplots

from vmi_analysis.centroiding.plot_data import load_plot_data
from vmi_analysis.pes import (ABEL_METHODS, BASELINE_PARAMETERS, BETA_ORDERS, QUADRANT_LABELS,
                              QUADRANT_ORDER, SPECTRUM_DENSITY_VERSION, SYMMETRY_AXES, Geometry, PeakGuess, anisotropy_values,
                              average_anisotropy, default_uniform_bin_width, evaluate_fit_for_plot,
                              fit_peaks, integrate_spectral_bins, uniform_bin_edges, uniform_grid_bounds)
from vmi_analysis.pes_shots import DEFAULT_CONFIDENCE, DEFAULT_REPLICATES, DEFAULT_SEED, bootstrap_settings, peak_windows

from ..agent_panels import PanelOperation, PanelView, number as finite_number, require_completed_job, resolve_path
from ..shared import checked_path, generated_dir, settings_store, workspace_root
from .. import theme
from ..centroid_plots import SERIES_COLORS, _style, linear_axis_limits, plot_options
from ..jobs import Job, JobManager, ResourceBusyError
from ..resources import canonical_path
from ..workflow import PES_DENSITY_AXIS_PREFIXES, PES_UNIFORM_PREFIXES
from .common import (GENERATED, REPO_ROOT, JobView, action_bar, adopt_agent_form, check_grid,
                     confirm_clear_outputs, field_grid, num_input, path_input, persist)
from .pes_result_display import add_fit_overlay, display_number, result_table, spectrum_density_title, spectrum_density_units
from .pes_shot_results import (checkpoint_archive_peaks, load_checkpoint_fits, read_checkpoint_fit,
                               save_checkpoint_fit, show_shot_results)
from .picker import LocalFilePicker

JOB_NAME = "PES"
SHOTS_JOB_NAME = "PES (PyAbel shot bootstrap)"
JOB_NAMES = (JOB_NAME, SHOTS_JOB_NAME)
SHOTS_OPERATION = "pes_shot_bootstrap"
SHOTS_RESULT = "pes_shot_uncertainties"
CHECKPOINT_SUFFIXES = (".h5", ".hdf5", ".hdf")
PANEL_SUBTITLE = "Generate photoelectron spectra, fit peaks, and estimate uncertainties from corrected shots."
FIT_OPERATION = "pes_fit"
PROFILES = ("Gaussian", "Voigt")
PES_SAMPLE_MARKER = {"size": 4}
BETA_AXIS_SPACING = 64
_AXIS_SCRIPT = (files("vmi_analysis.gui.assets") / "pes_axes.js").read_text(encoding="utf-8")

MEASUREMENT_PARAMETERS = {
    "coordinate": {"type": "number", "description": "Required. Find the bin containing this coordinate in the saved run's units."},
    "bin_width": {"type": "number", "description": "Width in the same units as coordinate. Optional, defaults to the initial uniform-grid plot width. "
                  "Supply the width explicitly to match a plot with edited settings."},
    "unit": {"type": "string", "choices": ["eV", "pixel²"], "description": "Optional check against the saved run's units. "
             "Supply it when the user names a unit."},
    "spectrum": {"type": "integer", "description": "One-based spectrum number from the PES results. Required when the run has multiple spectra."},
}


def _csv_download(rows, header, name):
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(header)
    writer.writerows(rows)
    ui.download.content(data.getvalue(), name, "text/csv")


def init_axes() -> None:
    ui.add_body_html(f"<script>{_AXIS_SCRIPT}</script>", shared=True)


def _scientific_plot():
    chart = ui.plotly(go.Figure()).classes("w-full")
    chart.on("plotly_afterplot", js_handler=f"() => requestAnimationFrame(() => vmiUpdatePesAxes(getElement({chart.id})))")
    return chart


def _style_comparison_plot(fig, height, *, beta_orders=()):
    _style(fig, "")
    left = 82 + BETA_AXIS_SPACING * max(0, len(beta_orders) - 1)
    fig.update_layout(
        height=height, showlegend=True,
        margin={"l": left, "r": 24, "t": 48, "b": 57, "autoexpand": False},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.01, "yanchor": "bottom"},
    )
    fig.update_xaxes(automargin=False)
    fig.update_yaxes(automargin=False)


def _aligned_beta_ranges(beta_values, limits):
    """Expand each requested range so zero has the same relative height."""
    bounds = []
    for values, (low, high) in zip(beta_values, limits):
        finite = values[np.isfinite(values)]
        start, end = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
        padding = max(end - start, abs(start), abs(end)) * 0.05
        if low is None and high is not None and start - padding >= high:
            low = high - (end - start or abs(high) * 0.05 or 1)
        if high is None and low is not None and end + padding <= low:
            high = low + (end - start or abs(low) * 0.05 or 1)
        if low is None:
            low = start - padding
        if high is None:
            high = end + padding
        bounds.append((min(low, 0.0), max(high, 0.0)))

    # Prefer complete manual ranges that can place zero inside the plot.
    # Normalize their extents so larger-magnitude orders carry equal weight.
    anchors = [(low, high) for low, high in limits if low is not None and high is not None and low < 0 < high]
    negative = positive = 0.0
    for low, high in anchors or bounds:
        scale = max(-low, high)
        if scale:
            negative = max(negative, -low / scale)
            positive = max(positive, high / scale)
    total = negative + positive
    below_zero, above_zero = (negative / total, positive / total) if total else (0.5, 0.5)
    ranges = []
    for low, high in bounds:
        below = -low / below_zero if below_zero else 0.0
        above = high / above_zero if above_zero else 0.0
        span = max(below, above) or 1.0
        ranges.append((-below_zero * span, above_zero * span))
    return ranges


def _add_beta_traces(fig, x, orders, beta_values, *, subplot=1, y_limits):
    """Overlay each order on its own left axis within the β subplot."""
    suffix = str(subplot) if subplot > 1 else ""
    base_y = f"y{suffix}"
    ranges = _aligned_beta_ranges(beta_values, y_limits)
    for index, (order, values, axis_range) in enumerate(zip(orders, beta_values, ranges)):
        axis_suffix = str(subplot + index) if index else suffix
        color = SERIES_COLORS[index + 1]
        label = f"β{order}"
        fig.add_scatter(x=x, y=values, xaxis=f"x{suffix}", yaxis=f"y{axis_suffix}",
                        name=label, mode="lines+markers", marker=PES_SAMPLE_MARKER, line_color=color)
        axis = dict(title_text=f"{label} (dimensionless)", title_font_color=color,
                    tickfont_color=color, linecolor=color, showline=True,
                    showgrid=index == 0, zeroline=index == 0, range=axis_range,
                    autorange=False, fixedrange=True)
        if index:
            axis.update(overlaying=base_y, anchor="free", side="left", position=0,
                        shift=-BETA_AXIS_SPACING * index, automargin=False)
        fig.update_layout({f"yaxis{axis_suffix}": axis})


def _inversion_args(alpha=None, abel_method="hansenlaw", beta_order=0,
                    quadrants=QUADRANT_ORDER, symmetry_axis="none"):
    if alpha is not None and finite_number(alpha) <= 0:
        raise ValueError("Alpha must be positive.")
    if (abel_method not in tuple(ABEL_METHODS) or type(beta_order) is not int or beta_order not in BETA_ORDERS
            or symmetry_axis not in tuple(SYMMETRY_AXES)):
        raise ValueError("Choose a valid Abel method, maximum β order, and symmetry axis.")
    if not quadrants or any(name not in QUADRANT_ORDER for name in quadrants):
        raise ValueError("Choose detector quadrants from ur, ul, ll, and lr.")
    chosen = [name for name in QUADRANT_ORDER if name in quadrants]
    if len(chosen) < len(QUADRANT_ORDER) and symmetry_axis == "none":
        raise ValueError("Select a symmetry axis when using only some quadrants.")
    args = ["--abel-method", abel_method, "--beta-order", str(beta_order),
            "--quadrants", ",".join(chosen), "--symmetry-axis", symmetry_axis]
    if alpha is not None:
        args.extend(("--alpha", str(alpha)))
    return args


def _spectrum_output(job):
    result = generated_dir(GENERATED) / f"pes-spectra-{job.id}.npz"
    job.cmd.extend(("--output", str(result)))
    job.writes.append(str(result))
    job.extra["pes_spectra"] = str(result)
    return job


def spectra_job(paths, geometry, overrides, **settings):
    cwd = workspace_root(REPO_ROOT)
    paths = list(dict.fromkeys(str(canonical_path(checked_path(path, cwd=cwd))) for path in paths))
    if not paths:
        raise ValueError("Add one or more VMI images.")
    cmd = [sys.executable, "-m", "vmi_analysis.pes", *_inversion_args(**settings)]
    for path in paths:
        spec = Geometry(**overrides[path]) if path in overrides else geometry
        if spec is None:
            raise ValueError("Enter shared geometry or an override for every image.")
        x, y = spec.center or ("auto", "auto")
        cmd += ["--image", path, str(x), str(y), str(spec.angle), str(spec.resolution)]
    return _spectrum_output(Job(JOB_NAME, cmd=cmd, cwd=str(cwd), reads=paths))


def checkpoint_spectrum_job(checkpoint, rotation, **settings):
    cwd = workspace_root(REPO_ROOT)
    if not checkpoint:
        raise ValueError("Choose a corrected HDF5 checkpoint from Circularize.")
    path = checked_path(checkpoint, cwd=cwd)
    if path.suffix.lower() not in CHECKPOINT_SUFFIXES or not path.is_file():
        raise ValueError("Choose an existing corrected HDF5 checkpoint from Circularize.")
    cmd = [sys.executable, "-m", "vmi_analysis.pes_shots", str(path), "--rotation", str(finite_number(rotation)),
           *_inversion_args(**settings)]
    job = Job(JOB_NAME, cmd=cmd, cwd=str(cwd), reads=[str(path)])
    job.extra["checkpoint"] = str(path)
    return _spectrum_output(job)


def shot_bootstrap_job(jobs, parent, peaks, *, replicates=DEFAULT_REPLICATES, seed=DEFAULT_SEED,
                       confidence=DEFAULT_CONFIDENCE, block_length=1):
    settings = bootstrap_settings(replicates, seed, confidence, block_length)
    peaks = peak_windows(peaks)
    if parent.status != "done" or not parent.extra.get("checkpoint"):
        raise ValueError("Generate the pooled spectrum from a corrected checkpoint first.")
    pooled = checked_path(parent.extra["pes_spectra"])
    checkpoint = checked_path(parent.extra["checkpoint"])
    with jobs.preview_read_access([pooled]):
        meta, arrays = load_plot_data(pooled)
    if meta.get("density_version") != SPECTRUM_DENSITY_VERSION:
        raise ValueError("Generate a new pooled spectrum before running a density-based bootstrap.")
    if settings["block_length"] > meta["shots"]:
        raise ValueError("Block length cannot exceed the number of shots.")
    energy = arrays["x_0"]
    if any(low < energy[0] or high > energy[-1] for low, high in (peak["window"] for peak in peaks)):
        raise ValueError("Every peak window must lie inside the native spectrum.")
    cmd = [sys.executable, "-m", "vmi_analysis.pes_shots", str(checkpoint), "--pooled", str(pooled),
           "--peaks", json.dumps(peaks, ensure_ascii=True)]
    for key, value in settings.items():
        cmd.extend(("--" + key.replace("_", "-"), str(value)))
    job = Job(SHOTS_JOB_NAME, cmd=cmd, cwd=parent.cwd, reads=[str(checkpoint), str(pooled)])
    output = generated_dir(GENERATED) / f"pes-pyabel-shots-{job.id}.npz"
    job.cmd.extend(("--output", str(output)))
    job.writes.append(str(output))
    job.extra.update({SHOTS_RESULT: str(output), "spectrum_job_id": parent.id, "checkpoint": str(checkpoint),
                      "panel_form": settings, "peak_windows": peaks})
    return job


def _geometry(values, defaults=Geometry()):
    if not isinstance(values, dict) or values.keys() - {"center", "angle", "resolution"}:
        raise ValueError("Use center, angle, and resolution for image geometry.")
    center = values.get("center", defaults.center)
    if center is not None:
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise ValueError("Enter a center as [X, Y] or null for the brightest pixel.")
        center = tuple(map(finite_number, center))
    return Geometry(center, finite_number(values.get("angle", defaults.angle)),
                    finite_number(values.get("resolution", defaults.resolution)))


def _prepare_spectra(jobs, params):
    if checkpoint := params.get("checkpoint"):
        if any(key in params for key in ("images", "source_job_id", "image_artifact", "geometry", "image_geometry")):
            raise ValueError("Supply either a corrected checkpoint or VMI images and their geometry.")
        path = resolve_path(checkpoint)
        settings = {key: params[key] for key in ("alpha", "abel_method", "beta_order", "quadrants", "symmetry_axis")
                    if key in params}
        rotation = finite_number(params.get("rotation", 0))
        job = checkpoint_spectrum_job(path, rotation, **settings)
        form = dict(input_mode="checkpoint", checkpoint=str(path), rotation=rotation,
                    alpha=settings.get("alpha"), abel_method=settings.get("abel_method", "hansenlaw"),
                    beta_order=settings.get("beta_order", 0), symmetry_axis=settings.get("symmetry_axis", "none"))
        form.update({f"quadrant_{name}": name in settings.get("quadrants", QUADRANT_ORDER) for name in QUADRANT_ORDER})
        job.extra["panel_form"] = form
        return job, {"Corrected checkpoint": str(path), "Center and resolution": "Read from checkpoint",
                     "Rotation (degrees)": rotation, "Energy calibration": form["alpha"],
                     "Abel method": ABEL_METHODS[form["abel_method"]], "Maximum β order": form["beta_order"],
                     "Quadrants": [name for name in QUADRANT_ORDER if form[f"quadrant_{name}"]],
                     "Symmetry axis": form["symmetry_axis"]}
    requested = params.get("images", [])
    if not isinstance(requested, list):
        raise ValueError("Provide a list of VMI image paths.")
    paths = [resolve_path(path) for path in requested]
    if "source_job_id" in params:
        job_id = params["source_job_id"]
        parent = jobs.get(job_id) if isinstance(job_id, str) else None
        defaults = {"Centroiding": "raw_image", "GMD binning": "all_bins_image", "Circularize": "output"}
        if parent is None or parent.name not in defaults:
            raise ValueError("Choose a completed Centroiding, Binning, or Circularize job from your workspace.")
        parent = require_completed_job(jobs, job_id, name=parent.name)
        key = params.get("image_artifact", defaults[parent.name])
        allowed_bin = parent.name == "GMD binning" and isinstance(key, str) and re.fullmatch(r"bin_\d+", key)
        if key != defaults[parent.name] and not allowed_bin:
            raise ValueError("Choose a VMI image artifact from the completed job.")
        if key not in parent.extra:
            raise ValueError("The completed job has no image for the requested artifact.")
        paths.append(resolve_path(parent.extra[key]))
    elif "image_artifact" in params:
        raise ValueError("An image artifact requires a source job ID.")
    if any(not path.is_file() or path.suffix.lower() not in (".npy", ".txt") for path in paths):
        raise ValueError("Choose existing VMI images (.npy or .txt).")
    geometry = _geometry(params.get("geometry", {}))
    requested_overrides = params.get("image_geometry", {})
    if not isinstance(requested_overrides, dict):
        raise ValueError("Use an object mapping image paths to their geometry overrides.")
    overrides = {}
    for image, values in requested_overrides.items():
        path = resolve_path(image)
        if path not in paths:
            raise ValueError("An image geometry override must refer to a selected image.")
        spec = _geometry(values, geometry)
        overrides[str(canonical_path(path))] = {"center": spec.center, "angle": spec.angle, "resolution": spec.resolution}
    quadrants = params.get("quadrants", list(QUADRANT_ORDER))
    if not isinstance(quadrants, list):
        raise ValueError("Provide the selected quadrants as a list.")
    options = {key: params[key] for key in ("alpha", "abel_method", "beta_order", "symmetry_axis") if key in params}
    try:
        job = spectra_job(paths, geometry, overrides, quadrants=quadrants, **options)
    except OverflowError as exc:
        raise ValueError("Enter finite PES settings.") from exc
    form = dict(input_mode="images", images="\n".join(job.reads), image_geometry=json.dumps(overrides),
                brightest_center=geometry.center is None, center_x=geometry.center[0] if geometry.center else None,
                center_y=geometry.center[1] if geometry.center else None, rotation=geometry.angle,
                resolution=geometry.resolution, alpha=options.get("alpha"),
                abel_method=options.get("abel_method", "hansenlaw"), beta_order=options.get("beta_order", 0),
                symmetry_axis=options.get("symmetry_axis", "none"))
    form.update({f"quadrant_{name}": name in quadrants for name in QUADRANT_ORDER})
    job.extra["panel_form"] = form
    return job, {
        "VMI images": job.reads,
        "Shared geometry": {"center": geometry.center or "Brightest pixel",
                            "rotation (degrees)": geometry.angle, "resolution": geometry.resolution},
        "Image geometry overrides": overrides or None,
        "Energy calibration": form["alpha"] if form["alpha"] is not None else "Uncalibrated (pixel²)",
        "Abel method": ABEL_METHODS[form["abel_method"]], "Maximum β order": form["beta_order"],
        "Quadrants": quadrants, "Symmetry axis": form["symmetry_axis"],
    }


def _prepare_shot_bootstrap(jobs, params):
    parent = require_completed_job(jobs, params.get("spectrum_job_id"), name=JOB_NAME)
    settings = {key: params[key] for key in ("replicates", "confidence", "block_length", "seed") if key in params}
    job = shot_bootstrap_job(jobs, parent, params.get("peaks", []), **settings)
    return job, {"Corrected checkpoint": job.extra["checkpoint"], "Pooled spectrum job": parent.id,
                 "Fixed peak windows": job.extra["peak_windows"], **job.extra["panel_form"]}


def _measure_uniform_bin(jobs, job, parameters):
    if parameters.keys() - MEASUREMENT_PARAMETERS.keys():
        raise ValueError("Use only parameters listed by describe for PES measurements.")
    coordinate = finite_number(parameters.get("coordinate"))
    path = checked_path(job.extra["pes_spectra"])
    with jobs.preview_read_access([path]):
        meta, arrays = load_plot_data(path)

    unit = "eV" if meta.get("alpha") is not None else "pixel²"
    if "unit" in parameters and parameters["unit"] != unit:
        raise ValueError(f"This PES run uses {unit}. Supply the coordinate and bin width in those units.")
    names = [f"{i}. {Path(image['path']).name}" for i, image in enumerate(meta["images"], 1)]
    spectrum = parameters.get("spectrum", 1 if len(names) == 1 else None)
    if type(spectrum) is not int or not 1 <= spectrum <= len(names):
        raise ValueError("Choose a PES spectrum number. " + ", ".join(names))
    grids = [arrays[f"x_{i}"] for i in range(len(names))]
    low, high = uniform_grid_bounds(grids)
    width = finite_number(parameters.get("bin_width", default_uniform_bin_width(low, high)))
    edges = uniform_bin_edges(low, high, width)
    if not edges[0] <= coordinate <= edges[-1]:
        raise ValueError(f"The coordinate is outside this run's uniform grid ({edges[0]:g} to {edges[-1]:g} {unit}).")
    index = min(int(np.searchsorted(edges, coordinate, side="right")) - 1, edges.size - 2)
    bin_edges = edges[index:index + 2]
    i = spectrum - 1
    x = grids[i]
    integrated = integrate_spectral_bins(x, arrays[f"y_{i}"], bin_edges)[0]
    density = integrated / width
    coverage = [max(bin_edges[0], x[0]), min(bin_edges[1], x[-1])] if x.size >= 2 else None
    beta = {}
    if orders := range(2, meta.get("beta_order", 0) + 1, 2):
        moments = integrate_spectral_bins(arrays[f"beta_x_{i}"], arrays[f"moments_{i}"], bin_edges)
        beta = {f"beta_{order}": float(value) if np.isfinite(value) else None
                for order, value in zip(orders, anisotropy_values(moments)[:, 0])}
    density_unit, yield_unit = spectrum_density_units(meta)
    return {
        "method": "Piecewise-linear integration on the PES uniform grid. β is the ratio of the integrated Legendre moments.",
        "spectrum": names[i], "coordinate": coordinate, "unit": unit,
        "grid_origin": float(low), "bin_width": width,
        "bin_edges": bin_edges.tolist(), "bin_center": float(bin_edges[0] + width / 2),
        "measured_interval": list(map(float, coverage)) if coverage and coverage[0] < coverage[1] else None,
        "integrated_yield": float(integrated) if np.isfinite(integrated) else None,
        "yield_unit": yield_unit,
        "bin_average_intensity": float(density) if np.isfinite(density) else None,
        "intensity_unit": density_unit,
        "beta": beta,
    }


def agent_operations():
    spectra = {
        "panel": JOB_NAME, "manual": JOB_NAME,
        "summary": "Generate spectra and optional angular anisotropy from VMI images or a corrected checkpoint. "
                   "Measure intensity, yield, and β in a uniform-grid bin of a completed run.",
        "measurements": MEASUREMENT_PARAMETERS,
        "parameters": {
            "images": {"type": "list of paths", "description": "VMI images (.npy or .txt)"},
            "checkpoint": {"type": "path", "description": "Corrected HDF5 checkpoint, in place of images."},
            "rotation": {"type": "number", "unit": "degrees", "description": "Checkpoint rotation before inversion."},
            "source_job_id": {"type": "job ID", "description": "Optional completed Centroiding, Binning, or Circularize job"},
            "image_artifact": {"type": "string", "description": "Optional Binning artifact such as bin_0. "
                               "Defaults to the combined image."},
            "geometry": {"type": "object", "description": "Shared center [X, Y] or null for brightest pixel, "
                         "angle in degrees, and resolution factor. Defaults to auto center, 0°, and factor 1."},
            "image_geometry": {"type": "object", "description": "Optional geometry overrides keyed by image path"},
            "alpha": {"type": "number or null", "unit": "eV/detector pixel²", "default": None},
            "abel_method": {"type": "string", "choices": list(ABEL_METHODS), "default": "hansenlaw"},
            "beta_order": {"type": "integer", "choices": list(BETA_ORDERS), "default": 0},
            "quadrants": {"type": "list of strings", "default": list(QUADRANT_ORDER)},
            "symmetry_axis": {"type": "string", "choices": list(SYMMETRY_AXES), "default": "none"},
        },
    }
    fit = {
        "panel": JOB_NAME, "manual": JOB_NAME,
        "summary": "Fit Gaussian or Voigt peaks in the current spectrum selection. Open Ask Agent in PES first.",
        "parameters": {
            "region": {"type": "pair of numbers", "description": "Fit range in the displayed axis units"},
            "targets": {"type": "list of strings", "description": "Spectrum names from the current selection"},
            "baseline": {"type": "string", "choices": list(BASELINE_PARAMETERS)},
            "peaks": {"type": "list of objects", "description": "Each peak uses profile, center, gaussian_fwhm, "
                      "and optional lorentzian_fwhm. Empty means automatic."},
            "auto_profile": {"type": "string", "choices": list(PROFILES)},
        },
    }
    shots = {
        "panel": JOB_NAME, "manual": "PyAbel shot bootstrap",
        "summary": "Resample corrected shots and estimate PyAbel spectrum and fixed-window uncertainties.",
        "parameters": {
            "spectrum_job_id": {"type": "job ID", "description": "Completed PyAbel spectrum job from a corrected checkpoint."},
            "peaks": {"type": "list of objects", "description": "Optional peaks with center, window [lower, upper], "
                      "and name in the completed spectrum's units."},
            "replicates": {"type": "integer", "default": DEFAULT_REPLICATES},
            "confidence": {"type": "number", "default": DEFAULT_CONFIDENCE},
            "block_length": {"type": "integer", "unit": "shots", "default": 1},
            "seed": {"type": "integer", "default": DEFAULT_SEED},
        },
    }
    return (PanelOperation("pes", spectra, _prepare_spectra, (JOB_NAME,), outputs=("pes_spectra",),
                           measure_result=_measure_uniform_bin),
            PanelOperation(SHOTS_OPERATION, shots, _prepare_shot_bootstrap, (SHOTS_JOB_NAME,), outputs=(SHOTS_RESULT,)),
            PanelOperation(FIT_OPERATION, fit, None, ()))


def _fit_settings(params, spectra):
    if params.keys() - {"region", "targets", "baseline", "peaks", "auto_profile"}:
        raise ValueError("Use the peak fit settings listed for PES.")
    region = params["region"]
    if not isinstance(region, (list, tuple)) or len(region) != 2 or None in region:
        raise ValueError("Select a fit range or enter both endpoints.")
    low, high = map(finite_number, region)
    if not low < high or not np.isfinite(high - low):
        raise ValueError("Enter an increasing, finite fit range.")
    targets = params["targets"]
    if not isinstance(targets, list) or not targets or any(type(name) is not str or name not in spectra for name in targets):
        raise ValueError("Select at least one of the displayed spectra to fit.")
    if params["baseline"] not in tuple(BASELINE_PARAMETERS) or params["auto_profile"] not in PROFILES:
        raise ValueError("Choose a valid baseline and peak profile.")
    peaks = params["peaks"]
    if not isinstance(peaks, list):
        raise ValueError("Provide one object per peak estimate.")
    guesses = []
    for item in peaks:
        if not isinstance(item, dict) or item.keys() - {"profile", "center", "gaussian_fwhm", "lorentzian_fwhm"}:
            raise ValueError("Enter a peak profile, center, and full widths at half maximum.")
        profile = item.get("profile", "Gaussian")
        if profile not in PROFILES or item.get("center") is None or item.get("gaussian_fwhm") is None:
            raise ValueError("Enter a center and Gaussian FWHM for each peak.")
        center = finite_number(item["center"])
        width = finite_number(item["gaussian_fwhm"])
        wing = finite_number(item.get("lorentzian_fwhm") or 0) if profile == "Voigt" else 0
        if not low <= center <= high or not 0 < width <= high - low or not 0 <= wing <= high - low:
            raise ValueError("Keep peak centers inside the fit range and widths within its span.")
        guesses.append(dict(profile=profile, center=center, gaussian_fwhm=width, lorentzian_fwhm=wing))
    return dict(region=[low, high], targets=list(dict.fromkeys(targets)), baseline=params["baseline"],
                auto_profile=params["auto_profile"], peaks=guesses)


def build(jobs: JobManager, *, ask_agent=None, status_slot=None) -> None:
    state = {"spectra": {}, "angular": {}, "beta_orders": (), "plot": None, "units": "pixel²",
             "revision": 0, "selecting": False, "fit_busy": False}

    def restore_form(job):
        reset()
        for key, value in adopt_agent_form(job, "pes").items():
            if key in fields:
                fields[key].value = value

    view = JobView(jobs, job_name=JOB_NAME, results_builder=lambda job: show_job(job), attach_builder=restore_form)
    if status_slot is None:
        theme.panel_header(JOB_NAME, PANEL_SUBTITLE, view=view)
    else:
        with status_slot:
            view.place_status()

    def number(label, key, value=None):
        return persist(num_input(label, value, step="any"), f"pes.{key}")

    def paths():
        return list(dict.fromkeys(str(canonical_path(line.strip(), workspace_root(REPO_ROOT)))
                                  for line in (images.value or "").splitlines() if line.strip()))

    def geometry_fields(auto, center_x, center_y, rotation, resolution):
        if rotation.value is None or resolution.value is None:
            raise ValueError("Enter a rotation and resolution factor.")
        if not auto.value and (center_x.value is None or center_y.value is None):
            raise ValueError("Enter both center coordinates or use the brightest pixel.")
        center = None if auto.value else (float(center_x.value), float(center_y.value))
        return Geometry(center, float(rotation.value), float(resolution.value))

    def shared_geometry():
        return geometry_fields(automatic, cx, cy, angle, scale)

    def overrides():
        data = json.loads(override_store.value)
        if not isinstance(data, dict):
            raise ValueError("Invalid image overrides in the saved workflow.")
        return data

    async def add_image():
        existing = paths()
        chosen = await LocalFilePicker(start=existing[-1] if existing else workspace_root(REPO_ROOT), filters=[".npy", ".txt"])
        if chosen:
            images.value = "\n".join(dict.fromkeys([*paths(), str(canonical_path(chosen))]))

    async def edit_geometry():
        files = paths()
        if not files:
            ui.notify("Add an image first.", type="warning")
            return
        try:
            saved = overrides()
        except (TypeError, ValueError) as exc:
            ui.notify(str(exc), type="warning")
            return
        with ui.dialog() as dialog, ui.card().classes("w-full max-w-xl"):
            ui.label("Image geometry overrides").classes("text-lg font-semibold")
            selected = ui.select(files, value=files[0], label="Image").classes("w-full").props("outlined dense")
            per_auto = ui.checkbox("Use brightest pixel as center")
            with field_grid():
                per_x = num_input("Center X", None, step="any").bind_enabled_from(per_auto, "value", lambda v: not v)
                per_y = num_input("Center Y", None, step="any").bind_enabled_from(per_auto, "value", lambda v: not v)
                per_rotation = num_input("Rotation (°)", None, step="any")
                per_scale = num_input("Resolution factor", None, step="any")
            details = ui.label().classes("vmi-subtitle")

            def reload_geometry():
                data = saved.get(selected.value)
                if data:
                    per_auto.value = data["center"] is None
                    per_x.value, per_y.value = data["center"] or (None, None)
                    per_rotation.value, per_scale.value = data["angle"], data["resolution"]
                else:
                    per_auto.value = automatic.value
                    per_x.value, per_y.value = cx.value, cy.value
                    per_rotation.value, per_scale.value = angle.value, scale.value
                details.text = "Using an image override." if data else "Using shared geometry."

            def save_geometry():
                try:
                    geometry = geometry_fields(per_auto, per_x, per_y, per_rotation, per_scale)
                except ValueError as exc:
                    ui.notify(str(exc), type="warning")
                    return
                saved[selected.value] = dict(center=geometry.center, angle=geometry.angle, resolution=geometry.resolution)
                override_store.value = json.dumps(saved)
                reload_geometry()

            def reset_geometry():
                saved.pop(selected.value, None)
                override_store.value = json.dumps(saved)
                reload_geometry()

            selected.on_value_change(lambda _: reload_geometry())
            reload_geometry()
            with ui.row().classes("gap-2"):
                ui.button("Save override", on_click=save_geometry)
                ui.button("Use shared geometry", on_click=reset_geometry).props("flat")
                ui.button("Close", on_click=dialog.close).props("flat")
        await dialog

    def run():
        try:
            settings = dict(alpha=alpha.value, abel_method=abel_method.value,
                            beta_order=beta_order.value, symmetry_axis=symmetry_axis.value,
                            quadrants=[name for name, field in quadrant_fields.items() if field.value])
            if input_mode.value == "checkpoint":
                job = checkpoint_spectrum_job((checkpoint.value or "").strip(), angle.value, **settings)
            else:
                files = paths()
                saved = overrides()
                geometry = shared_geometry() if any(path not in saved for path in files) else None
                job = spectra_job(files, geometry, saved, **settings)
            view.attach(jobs.submit(job))
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")

    def latest():
        return next((job for job in reversed(jobs.jobs()) if job.name == JOB_NAME and job.status == "done"
                     and (path := job.extra.get("pes_spectra")) and Path(path).is_file()), None)

    def show_latest():
        if view.job and view.job.status in ("running", "queued"):
            ui.notify("Wait for the current job to finish.", type="warning")
            return
        if (job := latest()) is None:
            ui.notify("No saved spectra in this server session.", type="info")
            return
        view.results.clear()
        with view.results:
            show_job(job)
        view.open_console()

    def clear():
        results = [job.extra[key] for job in jobs.jobs()
                   if job.name in JOB_NAMES
                   for key in ("pes_spectra", SHOTS_RESULT) if key in job.extra]
        confirm_clear_outputs(results, "Delete generated PyAbel spectra and shot-bootstrap results from this session?",
                              on_cleared=clear_display)

    def clear_display():
        reset()
        view.clear_results()
        shots_view.clear_results()

    def reset():
        state.update(spectra={}, angular={}, beta_orders=(), plot=None, spectrum_axes=(), selecting=False)
        state.update(native_x_axis=None, native_y_axis=None, native_x_range=None, redraw_beta=None)
        state.update(job=None, fit_context=None, checkpoint_fit=None, fit_overlays={})
        fit_card.set_visibility(False)
        fit_display.clear()
        fit_file_row.set_visibility(False)
        save_fit_button.disable()
        refresh_shot_controls()

    def axis_controls(title, label, apply_label, apply, build_fields, *, selector=None, note=None):
        def toggle():
            panel.set_visibility(not panel.visible)
            button.props(f'aria-expanded="{str(panel.visible).lower()}"')

        with ui.row().classes("w-full items-center gap-x-3 gap-y-1"):
            ui.label(title).classes("font-mono text-lg text-primary")
            selected = selector() if selector else None
            button = ui.button(f"{label} axes", icon="show_chart", on_click=toggle).props('flat aria-expanded="false"')
        with ui.column().classes("w-full gap-2") as panel:
            panel.set_visibility(False)
            if note:
                ui.label(note).classes("vmi-subtitle")
            fields = build_fields()
            ui.button(apply_label, on_click=apply).props("flat")
        return fields, selected

    def refresh_plot(reset_axes=False):
        if state["plot"] is None:
            return
        if reset_axes:
            xmin, xmax, ymin, ymax = (field.value for field in state["spectrum_axes"])
            try:
                x_axis, y_axis = linear_axis_limits(xmin, xmax), linear_axis_limits(ymin, ymax)
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                if state["native_x_axis"] is not None:
                    return
                xmin = xmax = None
                x_axis = y_axis = linear_axis_limits(None, None)
            if state["native_x_range"]:
                start, end = state["native_x_range"]
                width = end - start
                if xmin is None:
                    xmin = start if xmax is None or xmax > start else xmax - width
                if xmax is None:
                    xmax = end if xmin < end else xmin + width
                x_axis = linear_axis_limits(xmin, xmax)
            state.update(native_x_axis=x_axis, native_y_axis=y_axis, revision=state["revision"] + 1)
        selecting = state["selecting"]
        low, high = fit_low.value, fit_high.value
        fig = go.Figure()
        for name, (_, x, y) in state["spectra"].items():
            fig.add_scatter(x=x, y=y, name=name, mode="lines+markers", marker=PES_SAMPLE_MARKER,
                            hovertemplate="%{x:.6g}, %{y:.6g}<extra>%{fullData.name}</extra>")
        if low is not None and high is not None and low < high:
            fig.add_vrect(x0=low, x1=high, fillcolor=SERIES_COLORS[0],
                          opacity=0.14, line_width=0, layer="below")
        for index, name in enumerate(state["spectra"]):
            if overlay := state["fit_overlays"].get(name):
                if len(state["spectra"]) == 1:
                    add_fit_overlay(fig, *overlay)
                else:
                    add_fit_overlay(fig, *overlay, name=f"Peak fit · {name}",
                                    color=SERIES_COLORS[index % len(SERIES_COLORS)], dash="dash")
        _style_comparison_plot(fig, 402, beta_orders=state["beta_orders"])
        fig.update_layout(uirevision=state["revision"], selectdirection="h",
                          selections=[], selectionrevision=f"{low}:{high}",
                          dragmode="select" if selecting else "zoom")
        fig.update_xaxes(title_text=f"{state['x_label']} ({state['units']})", **state["native_x_axis"])
        fig.update_yaxes(title_text=state["density_title"], **state["native_y_axis"])
        state["plot"].update_figure(plot_options(fig))
        if reset_axes and state["redraw_beta"]:
            state["redraw_beta"]()

    def spectrum_axis_fields():
        y_prefix = PES_DENSITY_AXIS_PREFIXES[state["units"]] if state["density_scaled"] else "pes."
        with field_grid():
            return [persist(num_input(f"Spectrum {axis} {bound} (blank = auto)", None, step="any"),
                            f"{prefix}{axis.lower()}{bound}")
                    for axis, prefix in (("X", "pes."), ("Y", y_prefix)) for bound in ("min", "max")]

    def range_fields(label, *, key=None, values=(None, None)):
        with field_grid():
            if key is not None:
                return tuple(number(f"{label} {bound} (blank = auto)", f"{key}_{bound}")
                             for bound in ("min", "max"))
            return tuple(num_input(f"{label} {bound}", value, step="any").props('placeholder="Auto"')
                         for bound, value in zip(("min", "max"), values))

    def read_range(label, fields):
        low, high = (field.value for field in fields)
        try:
            linear_axis_limits(low, high)
        except ValueError as exc:
            raise ValueError(f"{label}. {exc}") from exc
        return low, high

    def select_range(event):
        if not state["selecting"] or not event.args:
            return
        limits = event.args.get("x")
        if limits and len(limits) == 2:
            fit_low.value, fit_high.value = sorted(limits)

    def clear_fit_range():
        fit_low.value = fit_high.value = None

    def set_drag_mode(event):
        state["selecting"] = event.value == "Select fit range"
        refresh_plot()

    def show_job(job):
        if job.status != "done" or not (path := job.extra.get("pes_spectra")):
            return
        try:
            if job.extra.get("checkpoint"):
                with jobs.preview_read_access([path]):
                    meta, arrays = load_plot_data(path)
            else:
                meta, arrays = load_plot_data(path)
        except (OSError, ValueError, KeyError, ResourceBusyError) as exc:
            ui.label(f"Could not open the generated spectra. {exc}").classes("text-negative")
            return
        reset()
        state["job"] = job
        if meta.get("checkpoint_stamp"):
            state["fit_context"] = meta
            image = meta["images"][0]
            x, y = image["center"]
            ui.label(f"{meta['shots']:,} shots · center X={x:g}, Y={y:g} · resolution factor {image['resolution']:g}") \
                .classes("vmi-caption")
            fit_file_row.set_visibility(True)
            refresh_shot_controls()
        state["beta_orders"] = tuple(range(2, meta.get("beta_order", 0) + 1, 2))
        for i, image in enumerate(meta["images"]):
            name = f"{i + 1}. {Path(image['path']).name}"
            state["spectra"][name] = arrays[f"r2_{i}"], arrays[f"x_{i}"], arrays[f"y_{i}"]
            if state["beta_orders"]:
                state["angular"][name] = arrays[f"beta_x_{i}"], arrays[f"moments_{i}"]
            ui.label(f"{name} · {image['path']}").classes("vmi-subtitle break-all")
        state["units"] = "eV" if meta["alpha"] is not None else "pixel²"
        state["x_label"] = "Kinetic energy" if meta["alpha"] is not None else "Squared detector radius"
        state["density_scaled"] = meta.get("density_version") == SPECTRUM_DENSITY_VERSION
        state["density_title"] = spectrum_density_title(meta)
        state["density_unit"], state["yield_unit"] = spectrum_density_units(meta)
        ui.label(f"α = {meta['alpha']:g} eV/pixel²" if meta["alpha"] is not None else "Uncalibrated") \
            .classes("vmi-caption")
        ui.label(f"Abel inversion: {ABEL_METHODS[meta.get('abel_method', 'hansenlaw')]}").classes("vmi-caption")
        quadrants = meta.get("quadrants", list(QUADRANT_ORDER))
        ui.label(f"Quadrants: {', '.join(quadrants)} · symmetry: {meta.get('symmetry_axis', 'none')}") \
            .classes("vmi-caption")
        with ui.row().classes("items-center gap-2"):
            ui.toggle(["Zoom", "Select fit range"], value="Zoom", on_change=set_drag_mode)
            ui.button("Clear fit range", on_click=clear_fit_range).props("flat")
        with ui.column().classes("w-full gap-0"):
            if state["angular"]:
                grids = [x for _, x, _ in state["spectra"].values()] + [x for x, _ in state["angular"].values()]
                start = min(x[0] for x in grids if x.size)
                end = max(x[-1] for x in grids if x.size)
                padding = (end - start) / 16 if end > start else max(abs(start) / 16, 0.5)
                state["native_x_range"] = (start - padding, end + padding)
            state["spectrum_axes"], _ = axis_controls(
                "Photoelectron spectra", "Spectrum", "Apply axes", lambda: refresh_plot(reset_axes=True),
                spectrum_axis_fields,
                note="The spectrum and β plots share the X limits." if state["angular"] else None,
            )
            state["plot"] = _scientific_plot()
            state["plot"].on("plotly_selected", select_range,
                               js_handler="event => emit(event?.range ?? null)")
            refresh_plot(reset_axes=True)
            beta_spectrum = show_anisotropy() if state["angular"] else None
            show_resampled(beta_spectrum)
        with ui.row().classes("gap-2"):
            ui.button("Download spectra CSV", icon="download", on_click=download_spectra).props("flat")
            if state["angular"]:
                ui.button("Download β CSV", icon="download", on_click=download_anisotropy).props("flat")
        fit_targets.set_options(list(state["spectra"]), value=list(state["spectra"]))
        fit_low.label = f"Fit X min ({state['units']})"
        fit_high.label = f"Fit X max ({state['units']})"
        fit_card.set_visibility(True)

    def download_spectra():
        _csv_download(((name, q, x, y, state["density_unit"]) for name, arrays in state["spectra"].items()
                       for q, x, y in zip(*arrays)),
                      ("spectrum", "r2_detector_px2", f"x ({state['units']})", "intensity", "intensity_unit"),
                      "pes-spectra.csv")

    def download_anisotropy():
        _csv_download(
            ((name, point, *(value if np.isfinite(value) else "" for value in column))
             for name, (x, moments) in state["angular"].items()
             for point, column in zip(x, anisotropy_values(moments).T)),
            ("spectrum", f"x ({state['units']})", *(f"beta_{order}" for order in state["beta_orders"])),
            "pes-anisotropy.csv",
        )

    def show_anisotropy():
        names = list(state["angular"])
        orders = state["beta_orders"]
        fields, spectrum = axis_controls(
            "Angular anisotropy (β)", "β plot", "Apply β axes", lambda: redraw(update_axes=True),
            lambda: [range_fields(f"β{order} Y", key=f"beta_{order}_y") for order in orders],
            selector=lambda: ui.select(names, value=names[0], label="β spectrum").props("outlined dense").classes("max-w-full"),
            note="Leave limits blank to use the data range. β ranges can extend to align zero. "
                 "β can be unreliable where the signal is weak; bins with nonpositive isotropic intensity are omitted.",
        )
        chart = _scientific_plot()
        revision = 0
        y_limits = [(None, None)] * len(orders)

        def redraw(update_axes=False):
            nonlocal y_limits, revision
            if update_axes:
                try:
                    y_limits = [read_range(f"β{order} Y limits", pair) for order, pair in zip(orders, fields)]
                except ValueError as exc:
                    ui.notify(str(exc), type="warning")
                else:
                    revision += 1
            x, moments = state["angular"][spectrum.value]
            beta_values = anisotropy_values(moments)
            fig = go.Figure()
            _style_comparison_plot(fig, 402, beta_orders=orders)
            _add_beta_traces(fig, x, orders, beta_values, y_limits=y_limits)
            fig.update_layout(uirevision=f"{spectrum.value}:{revision}")
            fig.update_xaxes(title_text=f"{state['x_label']} ({state['units']})",
                             uirevision=state["revision"], **state["native_x_axis"])
            chart.update_figure(plot_options(fig))

        spectrum.on_value_change(lambda _: redraw())
        state["redraw_beta"] = redraw
        native_plot = state["plot"]
        for source, target in ((native_plot, chart), (chart, native_plot)):
            source.on("plotly_relayout", js_handler=(
                f"event => vmiSyncPesX(event, getElement({source.id}), getElement({target.id}))"
            ))
        redraw(update_axes=True)
        return spectrum

    def show_resampled(beta_spectrum):
        spectra, angular = state["spectra"], state["angular"]
        units, x_label = state["units"], state["x_label"]
        density_title = state["density_title"]
        intensity_key = "density_y" if state["density_scaled"] else "intensity_y"
        orders = state["beta_orders"]
        store = settings_store()
        prefix = PES_UNIFORM_PREFIXES[units]

        def saved_range(axis):
            return tuple(store.get(f"{prefix}{axis}_{bound}") for bound in ("min", "max"))

        with ui.expansion("Uniform-grid spectra", icon="show_chart", value=False).classes("w-full").props(
                'header-class="vmi-section-toggle text-primary" hide-expand-icon') as section:
            try:
                low, high = uniform_grid_bounds(x for _, x, _ in spectra.values())
                applied_width = default_uniform_bin_width(low, high)
                applied_edges = uniform_bin_edges(low, high, applied_width)
            except ValueError as exc:
                ui.label(str(exc)).classes("vmi-subtitle")
                return
            x_axis = linear_axis_limits(None, None)
            intensity_axis = linear_axis_limits(None, None)
            beta_limits = [(None, None)] * len(orders)
            with ui.expansion("Plot settings", icon="tune", value=False).classes("w-full").props(
                    'header-class="vmi-section-toggle text-primary" hide-expand-icon'):
                with ui.column().classes("w-full"):
                    with ui.row().classes("items-center gap-2"):
                        stored_width = store.get(prefix + "bin_width")
                        width = num_input(f"Bin width ({units})",
                                          applied_width if stored_width is None else stored_width, step="any")
                        x_low, x_high = saved_range("x")
                        x_min = num_input(f"{x_label} min ({units})", x_low, step="any").props('placeholder="Auto"')
                        x_max = num_input(f"{x_label} max ({units})", x_high, step="any").props('placeholder="Auto"')
                    intensity_fields = range_fields("Bin-average intensity Y", values=saved_range(intensity_key))
                    beta_fields = [range_fields(f"Resampled β{order} Y", values=saved_range(f"beta_{order}_y"))
                                   for order in orders]
                    ui.button("Apply plot settings", on_click=lambda: apply_settings()).props("flat")
                    ui.label("Intensity is averaged over each bin. Edge bins include only the measured yield."
                             + (" β follows the β spectrum selected above. β ranges can extend to align zero."
                                if beta_spectrum else "")).classes("vmi-subtitle")
            plots = ui.column().classes("w-full gap-0")

        chart = None
        plotted_beta = None

        def apply_settings(*, save=True):
            nonlocal applied_width, applied_edges, x_axis, intensity_axis, beta_limits
            step = width.value
            try:
                new_edges = uniform_bin_edges(low, high, step)
                new_x = linear_axis_limits(x_min.value, x_max.value)
                new_intensity = linear_axis_limits(*read_range("Bin-average intensity Y limits", intensity_fields))
                new_beta = [read_range(f"Resampled β{order} Y limits", pair)
                            for order, pair in zip(orders, beta_fields)]
                if save:
                    fields = {"x": (x_min, x_max), intensity_key: intensity_fields}
                    fields.update((f"beta_{order}_y", pair) for order, pair in zip(orders, beta_fields))
                    values = {f"{prefix}{axis}_{bound}": field.value for axis, pair in fields.items()
                              for bound, field in zip(("min", "max"), pair)}
                    store.update({prefix + "bin_width": step, **values})
            except (OSError, ValueError) as exc:
                ui.notify(str(exc), type="warning")
                return
            applied_width, applied_edges = step, new_edges
            x_axis, intensity_axis, beta_limits = new_x, new_intensity, new_beta
            if save:
                redraw()

        def redraw():
            nonlocal chart, plotted_beta
            selected_beta = beta_spectrum.value if beta_spectrum is not None else None
            step = applied_width
            edges = applied_edges
            centers = edges[:-1] + step / 2
            rows = 2 if beta_spectrum else 1
            fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.04)
            for name, (_, x, y) in spectra.items():
                density = integrate_spectral_bins(x, y, edges) / step
                fig.add_scatter(x=centers, y=density, name=name, mode="lines+markers", marker=PES_SAMPLE_MARKER,
                                row=1, col=1)
            fig.update_yaxes(title_text=f"Bin-averaged {density_title}", row=1, col=1, **intensity_axis)
            _style_comparison_plot(fig, 610 if beta_spectrum else 347, beta_orders=orders)
            if selected_beta is not None:
                x, moments = angular[selected_beta]
                beta = anisotropy_values(integrate_spectral_bins(x, moments, edges))
                _add_beta_traces(fig, centers, orders, beta, subplot=2, y_limits=beta_limits)
            fig.update_xaxes(**x_axis)
            fig.update_xaxes(title_text=f"{x_label} ({units})", row=rows, col=1)
            if chart is None:
                with plots:
                    chart = _scientific_plot()
            chart.update_figure(plot_options(fig))
            plotted_beta = selected_beta

        def refresh_if_needed(_event):
            selected_beta = beta_spectrum.value if beta_spectrum is not None else None
            if section.value and (chart is None or plotted_beta != selected_beta):
                redraw()

        apply_settings(save=False)
        section.on_value_change(refresh_if_needed)
        if beta_spectrum:
            beta_spectrum.on_value_change(refresh_if_needed)

    with theme.panel_card():
        theme.form_section("PES input")
        input_mode = persist(ui.select({"images": "VMI images", "checkpoint": "Corrected shot checkpoint"},
                                       value="images", label="Input").props("outlined dense"), "pes.input_mode")
        with ui.column().classes("w-full gap-2").bind_visibility_from(input_mode, "value", lambda value: value == "images"):
            images = persist(ui.textarea("Image paths, one per line").classes("w-full").props("outlined dense"), "pes.images")
            override_store = persist(ui.input(value="{}"), "pes.image_geometry")
            override_store.set_visibility(False)
            ui.button("Add image", icon="folder_open", on_click=add_image).props("flat")
        checkpoint = persist(path_input("Corrected Circularize checkpoint (.h5)", browse="file",
                                        filters=list(CHECKPOINT_SUFFIXES)), "pes.checkpoint")
        checkpoint.bind_visibility_from(input_mode, "value", lambda value: value == "checkpoint")
        theme.form_section("Shared geometry and energy calibration")
        automatic = persist(ui.checkbox("Use brightest pixel as center", value=True), "pes.brightest_center")
        automatic.bind_visibility_from(input_mode, "value", lambda value: value == "images")
        with field_grid():
            cx = number("Center X", "center_x").bind_enabled_from(automatic, "value", lambda v: not v)
            cy = number("Center Y", "center_y").bind_enabled_from(automatic, "value", lambda v: not v)
            angle = number("Rotation before Abel inversion (°)", "rotation", 0)
            angle.tooltip("Align the polarization vertically. Positive angles rotate counterclockwise.")
            scale = number("Image resolution factor", "resolution", 1)
            scale.tooltip("Image pixels per detector pixel. Enter the resolution factor used to make the image.")
            alpha = number("α (eV/detector pixel², blank = uncalibrated)", "alpha")
        for field in (cx, cy, scale):
            field.bind_visibility_from(input_mode, "value", lambda value: value == "images")
        ui.label("Center X and Y are zero-based column and row. Geometry applies to every image unless overridden. "
                 "α applies to all images.") \
            .classes("vmi-subtitle").bind_visibility_from(input_mode, "value", lambda value: value == "images")
        ui.label("Uses the center, bin edges, and resolution stored in the checkpoint.").classes("vmi-subtitle") \
            .bind_visibility_from(input_mode, "value", lambda value: value == "checkpoint")
        ui.button("Image geometry overrides", icon="tune", on_click=edit_geometry).props("flat") \
            .bind_visibility_from(input_mode, "value", lambda value: value == "images")
        theme.form_section("Abel inversion and anisotropy")
        with field_grid():
            abel_method = persist(ui.select(ABEL_METHODS, value="hansenlaw", label="Abel method")
                                  .props("outlined dense"), "pes.abel_method")
            beta_order = persist(ui.select({order: str(order) if order else "Off" for order in BETA_ORDERS},
                                           value=0, label="Maximum β order")
                                 .props("outlined dense"), "pes.beta_order")
        with ui.expansion("Abel inversion options", icon="tune", value=False).classes(
                "w-full vmi-abel-options").props(
                'header-class="vmi-section-toggle text-primary" expand-icon-class="text-primary"'):
            ui.label("Choose the detector quadrants used by the inversion and optional symmetry averaging. "
                     "All four quadrants with no symmetry is the default full-image inversion.") \
                .classes("vmi-subtitle")
            with ui.row().classes("w-full items-start gap-x-8 gap-y-4"):
                with ui.column().classes("flex-1 min-w-64"):
                    with check_grid():
                        quadrant_fields = {
                            name: persist(ui.checkbox(f"{QUADRANT_LABELS[name]} (Q{index})", value=True),
                                          f"pes.quadrant_{name}")
                            for index, name in enumerate(QUADRANT_ORDER)
                        }
                    with field_grid():
                        symmetry_axis = persist(ui.select(
                            {"none": "None (independent quadrants)", "vertical": "Vertical axis",
                             "horizontal": "Horizontal axis", "both": "Both axes"},
                            value="none", label="Symmetry axis").props("outlined dense"), "pes.symmetry_axis")
                    ui.label("Selecting a subset of quadrants requires a symmetry axis. "
                             "Symmetry averaging combines the selected quadrants before inversion.") \
                        .classes("vmi-subtitle")
                with ui.column().classes("shrink-0 max-w-full gap-1"):
                    ui.label("Unrotated image (0°)").classes("vmi-caption")
                    ui.label(
                        "     Column increases →\n"
                        "┌────────────┬────────────┐\n"
                        "│ Q1         │ Q0         │\n"
                        "│ Upper left │ Upper right│\n"
                        "├────────────┼────────────┤ ← Center\n"
                        "│ Q2         │ Q3         │\n"
                        "│ Lower left │ Lower right│\n"
                        "└────────────┴────────────┘\n"
                        "Row increases ↓"
                    ).classes("font-mono text-xs whitespace-pre max-w-full overflow-x-auto")
            ui.label("Quadrant selection applies after the rotation specified above.").classes("vmi-subtitle")
        ui.label("Align the symmetry axis vertically before inversion. β includes even orders up to the selected maximum.") \
            .classes("vmi-subtitle")
        fields = {"input_mode": input_mode, "checkpoint": checkpoint, "images": images,
                  "image_geometry": override_store, "brightest_center": automatic,
                  "center_x": cx, "center_y": cy, "rotation": angle, "resolution": scale,
                  "alpha": alpha, "abel_method": abel_method, "beta_order": beta_order,
                  "symmetry_axis": symmetry_axis,
                  **{f"quadrant_{key}": field for key, field in quadrant_fields.items()}}
        with action_bar(view, "Generate spectra", on_click=run):
            ui.button("View latest spectra", icon="insights", on_click=show_latest).props("flat")
            ui.button("Clear outputs", icon="delete", on_click=clear).props("flat color=negative").classes("vmi-action-danger")
    console_area = ui.column().classes("w-full")

    def peak_values():
        return [dict(profile=profile.value, center=center.value, gaussian_fwhm=width.value,
                     lorentzian_fwhm=wing.value) for _, profile, center, width, wing in peak_rows]

    def save_peaks():
        peak_store.value = json.dumps(peak_values())

    def add_peak(guess=None):
        guess = guess or {}
        with peak_list, ui.row().classes("w-full gap-3 items-center") as row:
            profile = ui.select(["Gaussian", "Voigt"], value=guess.get("profile", "Gaussian"), label="Profile") \
                .props("outlined dense").classes("w-28")
            center = num_input("Peak center", guess.get("center"), step="any")
            width = num_input("Gaussian FWHM", guess.get("gaussian_fwhm"), step="any")
            wing = num_input("Lorentzian FWHM", guess.get("lorentzian_fwhm", 0), step="any")
            wing.bind_visibility_from(profile, "value", lambda value: value == "Voigt")

            def remove():
                peak_rows.remove(entry)
                row.delete()
                save_peaks()

            ui.button(icon="remove_circle_outline", on_click=remove).props('flat round aria-label="Remove peak"')
        entry = (row, profile, center, width, wing)
        peak_rows.append(entry)
        for field in entry[1:]:
            field.on_value_change(save_peaks)

    def fit_form():
        values = peak_values()
        entered = [item for item in values if item["center"] is not None or item["gaussian_fwhm"] is not None
                   or (item["profile"] == "Voigt" and item["lorentzian_fwhm"])]
        return {"region": [fit_low.value, fit_high.value], "targets": list(fit_targets.value or []),
                "baseline": baseline.value, "peaks": entered,
                "auto_profile": values[0]["profile"] if values else "Gaussian"}

    async def fit():
        try:
            await run_fit(_fit_settings(fit_form(), state["spectra"]))
        except (TypeError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")

    async def run_fit(settings):
        if state["fit_busy"]:
            raise ValueError("Wait for the current PES fit to finish.")
        spectra = state["spectra"]
        guesses = [PeakGuess(**item) for item in settings["peaks"]]
        region, model = settings["region"], settings["baseline"]
        auto_profile = settings["auto_profile"]

        def fit_selected():
            fitted, errors = {}, []
            for name in settings["targets"]:
                _, x, y = spectra[name]
                try:
                    fitted[name] = fit_peaks(x, y, region, guesses, model, auto_profile=auto_profile)
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    errors.append(f"{name}: {exc}")
            return fitted, errors

        state["fit_busy"] = True
        fit_button.disable()
        try:
            results, errors = await asyncio.to_thread(fit_selected)
        finally:
            state["fit_busy"] = False
            fit_button.enable()
        if state["spectra"] is not spectra:
            return {"status": "cancelled", "note": "The displayed spectra changed while the fit was running."}
        fit_display.clear()
        state["checkpoint_fit"] = None
        save_fit_button.disable()
        rows = []
        with fit_display:
            for error in errors:
                ui.label(error).classes("text-negative")
            if results:
                if not guesses:
                    ui.label(f"Peak estimates detected automatically for each spectrum ({auto_profile}).") \
                        .classes("vmi-caption")
                rows = present_fits(results, model)
            else:
                state["fit_overlays"] = {}
                refresh_plot()
        return {"status": "done" if results else "failed", "panel": JOB_NAME, "units": state["units"],
                "peak_table": rows, "errors": errors}

    def open_fit_agent():
        spectra = state["spectra"]
        try:
            initial = _fit_settings(fit_form(), spectra)
            if state["fit_busy"]:
                raise ValueError("Wait for the current PES fit to finish.")
        except (TypeError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")
            return

        def bind(parameters):
            if (state["spectra"] is not spectra or state["fit_busy"]
                    or fit_form()["region"] != initial["region"] or fit_form()["targets"] != initial["targets"]):
                raise ValueError("The displayed spectra or fit selection changed. Ask the Agent again from PES.")
            try:
                return _fit_settings(initial | parameters, spectra)
            except OverflowError as exc:
                raise ValueError("Enter finite peak fit settings.") from exc

        def review(_job, draft, approve, decline):
            with fit_review, theme.panel_card():
                theme.form_section("Agent peak fit")
                with field_grid():
                    low = num_input(f"Draft minimum ({state['units']})", draft["region"][0], step="any")
                    high = num_input(f"Draft maximum ({state['units']})", draft["region"][1], step="any")
                    base = ui.select(list(BASELINE_PARAMETERS), value=draft["baseline"],
                                     label="Draft baseline").props("outlined dense")
                    targets = ui.select(list(spectra), value=draft["targets"], multiple=True,
                                        label="Draft spectra").props("outlined dense use-chips")
                if draft["peaks"]:
                    for peak in draft["peaks"]:
                        width = f"{peak['gaussian_fwhm']:g} Gaussian FWHM"
                        if peak["profile"] == "Voigt":
                            width += f", {peak['lorentzian_fwhm']:g} Lorentzian FWHM"
                        ui.label(f"{peak['profile']} at {peak['center']:g} · {width}").classes("vmi-caption")
                else:
                    ui.label(f"Detect peaks automatically with a {draft['auto_profile']} profile.").classes("vmi-caption")

                async def confirm():
                    edits = {"region": [low.value, high.value], "baseline": base.value, "targets": targets.value}
                    try:
                        bind(draft | edits)
                    except (ValueError, TypeError) as exc:
                        ui.notify(str(exc), type="warning")
                        return
                    await approve(edits)

                with ui.row().classes("items-center gap-2"):
                    ui.button("Approve Agent peak fit", on_click=confirm)
                    ui.button("Decline", on_click=decline).props("flat")

        async def run(draft):
            fit_low.value, fit_high.value = draft["region"]
            baseline.value = draft["baseline"]
            fit_targets.value = draft["targets"]
            peak_rows.clear()
            peak_list.clear()
            for guess in draft["peaks"] or [{"profile": draft["auto_profile"]}]:
                add_peak(guess)
            save_peaks()
            return await run_fit(draft)

        sample = {}
        low, high = initial["region"]
        for name in initial["targets"][:4]:
            _, x, y = spectra[name]
            indices = np.flatnonzero(np.isfinite(x) & np.isfinite(y) & (low <= x) & (x <= high))
            if indices.size > 32:
                indices = indices[np.linspace(0, len(indices) - 1, 32, dtype=int)]
            sample[name] = np.column_stack((x[indices], y[indices])).tolist()
        context = {"units": state["units"], "selected_region_samples_xy": sample,
                   "spectra": {name: {"minimum": float(x[0]), "maximum": float(x[-1]), "samples": len(x)}
                               for name, (_, x, _) in spectra.items() if len(x)},
                   "beta_orders": state["beta_orders"]}
        ask_agent(PanelView(panel=JOB_NAME, operation=FIT_OPERATION, label="PES peak fit selection",
                            instruction="Use the displayed axis units and selected spectra and fit range unless the user changes them.",
                            settings=initial, bind=bind, render_review=review, review_container=fit_review,
                            run_interactive=run, context=context))

    def present_fits(results, model):
        overlays = {}
        for name, (x, _, background, _, _, peaks) in results.items():
            for peak in peaks:
                center, half = peak["center"], peak["fwhm"] / 2
                peak.setdefault("window", [center - half, center + half])
            grid, total, _, _ = evaluate_fit_for_plot(x, background, peaks)
            overlays[name] = grid, total, peaks
        state["fit_overlays"] = overlays
        refresh_plot()
        if state.get("fit_context"):
            state["checkpoint_fit"] = next(iter(results.values())), model
            save_fit_button.enable()
        return show_fits(results, model)

    def fit_file_path(write=False):
        value = (fit_file.value or "").strip()
        if not value:
            raise ValueError("Choose a fit results JSON file.")
        path = checked_path(value, cwd=workspace_root(REPO_ROOT), write=write)
        if path.suffix.lower() != ".json":
            raise ValueError("Choose a .json fit results file.")
        return path

    def save_fit():
        try:
            path = fit_file_path(write=True)
            result, model = state["checkpoint_fit"]
            with jobs.write_access([path]):
                added, renamed = save_checkpoint_fit(path, state["fit_context"], model, result)
            if added or renamed:
                ui.notify(f"Saved fit results · added {added} · renamed {renamed}", type="positive")
            else:
                ui.notify("All fitted peaks are already saved in this file.", type="info")
        except (OSError, TypeError, ValueError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def open_fit():
        try:
            path = fit_file_path()
            name, (_, energy, intensity) = next(iter(state["spectra"].items()))
            with jobs.preview_read_access([path]):
                fits = load_checkpoint_fits(path, state["fit_context"], energy, intensity)
            fit_display.clear()
            with fit_display:
                if len(fits) == 1:
                    model, result = fits[0]
                    present_fits({name: result}, model)
                else:
                    labels = {index: f"{index + 1}. {result[0][0]:.6g} to {result[0][-1]:.6g} {state['units']}"
                              for index, (_, result) in enumerate(fits)}
                    selected = ui.select(labels, value=len(fits) - 1, label="Inspect saved fit").props("outlined dense")
                    inspection = ui.column().classes("w-full")

                    def show_selected():
                        model, result = fits[selected.value]
                        inspection.clear()
                        with inspection:
                            present_fits({name: result}, model)

                    selected.on_value_change(show_selected)
                    show_selected()
        except (OSError, ValueError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def delete_fit():
        try:
            path = fit_file_path(write=True)
            with jobs.preview_read_access([path]):
                read_checkpoint_fit(path)
                confirm_clear_outputs([path], "Delete this PyAbel fit results file?")
        except (OSError, ValueError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def show_fits(results, model):
        ui.label(f"Fit coordinates in {state['units']} · unweighted least squares").classes("vmi-caption")
        peaks = [peak for result in results.values() for peak in result[-1]]
        rows = [dict(spectrum=name, **row, peak_name=row.get("name", ""))
                for name, result in results.items() for row in result[-1]]
        unit = state["units"]
        fields = [("spectrum", "Spectrum"), ("peak", "Peak"), ("peak_name", "Peak name"),
                  ("profile", "Profile"), ("center", f"Center ({unit})"), ("fwhm", f"FWHM ({unit})"),
                  ("window", f"Integration window ({unit})"), ("area", f"Fit area ({state['yield_unit']})"),
                  ("gaussian_fwhm", "Gaussian FWHM"),
                  ("lorentzian_fwhm", "Lorentzian FWHM"), ("bound", "At bound")]
        if state["beta_orders"]:
            ui.label("β values summarize the measured signal within each fitted FWHM, including any overlapping peaks "
                     "and background. Blank values indicate insufficient data or nonpositive integrated intensity.") \
                .classes("vmi-subtitle")
            beta_fields = [(f"beta_{order}", f"β{order} (FWHM)") for order in state["beta_orders"]]
            fields.extend(beta_fields)
            for row in rows:
                x, moments = state["angular"][row["spectrum"]]
                for (key, _), value in zip(beta_fields, average_anisotropy(x, moments, row["center"], row["fwhm"])):
                    row[key] = "" if value is None else value
        table_rows = [{key: display_number(value) if isinstance(value, float) else value for key, value in row.items()}
                      for row in rows]
        for row in table_rows:
            row["window"] = " to ".join(map(display_number, row["window"]))
            row["peak_name"] = row["peak_name"] or str(row["peak"])
        table = result_table(dict(fields), table_rows, compact_columns=("peak_name", "profile"))

        def name_changed(event):
            index, value = event.args
            if type(index) is not int or not 0 <= index < len(peaks) or not isinstance(value, str):
                return
            value = value.strip()
            name = "" if value == str(peaks[index]["peak"]) else value
            peaks[index]["name"] = rows[index]["name"] = rows[index]["peak_name"] = name
            redraw()

        table.add_slot("body-cell-peak_name", '''
            <q-td :props="props">
              <q-input v-model="props.row.peak_name" dense outlined
                       :aria-label="'Name for peak ' + props.row.peak"
                       @update:model-value="value => $parent.$emit('peak_name_changed', [props.row.id, value])" />
            </q-td>
        ''')
        table.on("peak_name_changed", name_changed)
        ui.button("Download peak table CSV", icon="download", on_click=lambda: _csv_download(
            ([" to ".join(str(bound) for bound in row[key]) if key == "window" else row[key]
              for key, _ in fields] for row in rows), [label for _, label in fields], "pes-peaks.csv")).props("flat")
        display = ui.select(list(results), value=next(iter(results)), label="Inspect fit").props("outlined dense")
        chart = _scientific_plot()

        def redraw():
            x, fitted, background, _, residual, peaks = results[display.value]
            grid, total, baseline_curve, components = evaluate_fit_for_plot(x, background, peaks)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.09)
            fig.add_scatter(x=x, y=fitted + residual, mode="markers", name="Spectrum", marker={"size": 8}, row=1, col=1)
            fig.add_scatter(x=grid, y=total, mode="lines", name="Total fit", row=1, col=1)
            if model != "None":
                fig.add_scatter(x=grid, y=baseline_curve, mode="lines", name="Baseline",
                                line={"dash": "dot"}, row=1, col=1)
            suffix = " + baseline" if model != "None" else ""
            for i, peak in enumerate(components, 1):
                label = escape(peaks[i - 1].get("name") or f"Peak {i}")
                fig.add_scatter(x=grid, y=baseline_curve + peak, mode="lines", name=f"{label}{suffix}",
                                line={"dash": "dash"}, row=1, col=1)
            fig.add_scatter(x=x, y=residual, name="Residual", showlegend=False, row=2, col=1)
            _style(fig, "Peak fit and residuals")
            fig.update_layout(height=620, showlegend=True)
            fig.update_xaxes(automargin=True)
            fig.update_yaxes(automargin=True)
            fig.update_xaxes(title_text=f"{state['x_label']} ({state['units']})", row=2, col=1)
            fig.update_yaxes(title_text=state["density_title"], row=1, col=1)
            fig.update_yaxes(title_text=f"Residual ({state['density_unit']})", row=2, col=1)
            chart.update_figure(plot_options(fig))

        display.on_value_change(lambda _: redraw())
        redraw()
        return rows

    with theme.panel_card() as fit_card:
        fit_card.set_visibility(False)
        theme.form_section("Peak fitting")
        ui.label("Drag an interval on the spectrum in Select fit range mode, or enter the limits below.") \
            .classes("vmi-subtitle")
        with field_grid():
            fit_low = number("Fit X min", "fit_xmin")
            fit_high = number("Fit X max", "fit_xmax")
            baseline = persist(ui.select(list(BASELINE_PARAMETERS), value="Linear", label="Baseline")
                               .props("outlined dense"), "pes.baseline")
            fit_targets = ui.select([], multiple=True, label="Spectra to fit").props("outlined dense use-chips")
        for field in (fit_low, fit_high):
            field.on_value_change(lambda _: refresh_plot())
        peak_rows = []
        peak_store = persist(ui.input(value="[{}]"), "pes.peak_guesses")
        peak_store.set_visibility(False)
        ui.label("Leave peak estimates blank to detect peaks automatically. Use the first row to choose the profile.") \
            .classes("vmi-subtitle")
        peak_list = ui.column().classes("w-full")
        try:
            guesses = json.loads(peak_store.value)
            for guess in guesses:
                add_peak(guess)
        except (AttributeError, TypeError, ValueError):
            ui.notify("Could not restore saved peak guesses.", type="warning")
            add_peak()
        with ui.row().classes("gap-2"):
            ui.button("Add peak", icon="add", on_click=lambda: (add_peak(), save_peaks())).props("flat")
            fit_button = ui.button("Fit peaks", icon="show_chart", on_click=fit)
            if ask_agent:
                ui.button("Ask Agent about fit range", icon="smart_toy", on_click=open_fit_agent).props("flat")
        fit_review = ui.column().classes("w-full")
        with ui.row().classes("w-full items-center gap-2") as fit_file_row:
            fit_file = persist(path_input("Fit results file (.json)", browse="save", filters=[".json"],
                                          default_name="pyabel_peak_fit.json")
                               .classes(remove="w-full", add="grow min-w-0"), "pes.checkpoint_fit_file")
            fit_file.on("keydown.enter", open_fit)
            fit_file.props('aria-keyshortcuts="Enter"').tooltip("Press Enter to reopen a saved fit.")
            save_fit_button = ui.button("Save fit results", icon="save", on_click=save_fit)
            save_fit_button.disable()
            ui.button("Delete fit results file", icon="delete", on_click=delete_fit) \
                .props("flat color=negative").classes("vmi-action-danger") \
                .bind_enabled_from(fit_file, "value", lambda value: bool((value or "").strip()))
        fit_file_row.set_visibility(False)
        fit_display = ui.column().classes("w-full")

    def run_shots():
        try:
            parent = state.get("job")
            if parent is None or not state.get("fit_context"):
                raise ValueError("Generate the pooled spectrum from a corrected checkpoint first.")
            fitted = state.get("checkpoint_fit")
            if state["fit_busy"]:
                raise ValueError("Wait for the current fit to finish.")
            peaks = fitted[0][-1] if fitted else []
            if (fit_file.value or "").strip() and (path := fit_file_path()).exists():
                with jobs.preview_read_access([path]):
                    peaks = checkpoint_archive_peaks(read_checkpoint_fit(path, context=state["fit_context"]))
            settings = {key: field.value for key, field in shot_fields.items()}
            shots_view.attach(jobs.submit(shot_bootstrap_job(jobs, parent, peaks, **settings)))
        except (OSError, ValueError, KeyError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def show_latest_shots():
        if shots_view.job and shots_view.job.status in ("running", "queued"):
            shots_view.open_console()
            return
        job = next((job for job in reversed(jobs.jobs()) if job.name == SHOTS_JOB_NAME and job.status == "done"
                    and Path(job.extra[SHOTS_RESULT]).is_file()), None)
        if job is None:
            ui.notify("No completed shot-bootstrap results in this server session.", type="info")
        else:
            shots_view.attach(job)
            shots_view.open_console()

    def refresh_shot_controls():
        active = shots_view.job and shots_view.job.status in ("running", "queued")
        shots_card.set_visibility(bool(active or state.get("fit_context") or input_mode.value == "checkpoint"))

    def restore_shots(job):
        for key, value in adopt_agent_form(job, "pes.shots").items():
            if key in shot_fields:
                shot_fields[key].value = value
        shots_card.set_visibility(True)

    shots_view = JobView(jobs, job_name=SHOTS_JOB_NAME, attach_builder=restore_shots,
                         results_builder=lambda job: show_shot_results(jobs, job, SHOTS_RESULT, _scientific_plot))
    with theme.panel_card() as shots_card:
        theme.form_section("Shot-bootstrap uncertainties")
        ui.label("Uses all FWHM windows in the selected fit results file. Without a saved file, it uses the current fit. "
                 "Each draw reruns the current spectrum’s PyAbel inversion.").classes("vmi-subtitle")
        with field_grid():
            shot_fields = {
                "replicates": persist(num_input("Replicates", DEFAULT_REPLICATES, step=1), "pes.shots.replicates"),
                "confidence": persist(num_input("Confidence level", DEFAULT_CONFIDENCE, step="any"), "pes.shots.confidence"),
                "block_length": persist(num_input("Block length (shots)", 1, step=1), "pes.shots.block_length"),
                "seed": persist(num_input("Random seed", DEFAULT_SEED, step=1), "pes.shots.seed"),
            }
        with action_bar(shots_view, "Calculate uncertainties", on_click=run_shots):
            shots_view.place_status()
            ui.button("View latest uncertainties", icon="insights", on_click=show_latest_shots).props("flat")
        shots_view.place_console("Shot-bootstrap console")
    refresh_shot_controls()
    input_mode.on_value_change(lambda _: refresh_shot_controls())

    with console_area:
        view.place_console()
