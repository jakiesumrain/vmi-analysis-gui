"""Generate spectra, fit peaks, and estimate FWHM-window uncertainties."""

import csv
from html import escape
from importlib.resources import files
import io
import json
from pathlib import Path
import sys

from nicegui import ui
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vmi_analysis.paths import WORKSPACE_ROOT
from vmi_analysis import pes_joint
from vmi_analysis.centroiding.plot_data import load_plot_data
from vmi_analysis.imaging.abel_methods import QUADRANT_LABELS, QUADRANT_ORDER
from vmi_analysis.pes_block_length import read_diagnostics, recommend
from vmi_analysis.pes import (BASELINE_PARAMETERS, anisotropy_values, default_uniform_bin_width,
                              evaluate_fit_for_plot, integrate_spectral_bins, uniform_bin_edges)
from vmi_analysis.pes_julia import (
    ALL_QUADRANTS, DEFAULT_CONFIDENCE, DEFAULT_REPLICATES, DEFAULT_SEED, HDF5_SUFFIXES, MODES, ROTATIONS,
    INVERSION_SETTINGS as _INVERSION,
    analysis_options, input_file, julia_executable, legacy_energy_grid, normalize_quadrants, pbasex_repo_path,
)
from vmi_analysis.pes_julia_fit import (PROFILES, append_fit_archive, archive_peaks, fit_settings, load_fit,
                                        load_fit_archive, load_spectrum)

from .. import shared, theme
from ..agent_panels import PanelOperation, PanelView, require_completed_job
from ..centroid_plots import SERIES_COLORS, _style, linear_axis_limits, plot_options
from ..jobs import Job, ResourceBusyError
from .abel_quadrants import detector_quadrant_fields
from .pes_joint_results import joint_fields, fit_domain, show_joint
from .common import (JobView, action_bar, adopt_agent_form, confirm_clear_outputs, field_grid, num_input, path_input,
                     persist)
from .pes import BETA_AXIS_SPACING, PES_SAMPLE_MARKER, _aligned_beta_ranges, _csv_download, _style_comparison_plot

from .pes_result_display import (UncertaintyPoint as _UncertaintyPoint, add_fit_overlay, display_number as _display,
                                 percentile_interval as _percentile_interval, result_table as _table, show_peak_plots)

JOB_NAME = "PES (Julia)"
FIT_JOB_NAME = "PES (Julia fit)"
ERROR_JOB_NAME = "PES (Julia uncertainty)"
BLOCK_JOB_NAME = "PES (PBASEX block length)"
JOB_NAMES = (JOB_NAME, FIT_JOB_NAME, ERROR_JOB_NAME, BLOCK_JOB_NAME)
OPERATION = "pes_julia"
FIT_OPERATION = "pes_julia_fit"
ERROR_OPERATION = "pes_julia_uncertainties"
BLOCK_OPERATION = "pes_julia_block_length"
SPECTRUM = "pes_julia_spectrum"
FIT = "pes_julia_peak_fit"
ARCHIVE = "fit_archive"
RESULT = "pes_julia_csv"
JOINT_RESULT = "pes_julia_components"
BLOCK_RESULT = "pes_julia_block_diagnostics"
BLOCK_REPLICATES = 5000
BLOCK_DIAGNOSTIC_PLOT_HEIGHT = 400
DEFAULT_WINDOW_BATCH = 8
LOCAL_MESSAGE = "Ask the server administrator to configure a managed Julia pBASEX checkout."
_PLOT_SCRIPT = (files("vmi_analysis.gui.assets") / "pes_julia.js").read_text(encoding="utf-8")
_BOOTSTRAP = ("replicates", "confidence", "block_length", "seed", "window_batch")
DEFAULT_FIT_BASELINE = "Linear"


def init_plots():
    ui.add_body_html(f"<script>{_PLOT_SCRIPT}</script>", shared=True)


def resolve_pbasex_checkout(value, *, cwd):
    if not shared.julia_backend_available("pbasex"):
        raise ValueError(LOCAL_MESSAGE)
    if managed := shared.managed_checkout("pbasex"):
        return managed
    return pbasex_repo_path(_path(value, cwd=cwd, label="PBASEX-Julia checkout"))


def _quadrant_description(quadrants):
    selected = normalize_quadrants(quadrants)
    if selected == ALL_QUADRANTS:
        return "All four"
    names = selected.split(",")
    return ", ".join(f"Q{index} {QUADRANT_LABELS[name].lower()}"
                     for index, name in enumerate(QUADRANT_ORDER) if name in names)


def _path(value, *, cwd, label):
    if not isinstance(value, (str, Path)) or not value:
        raise ValueError(f"Choose the {label}.")
    return shared.checked_path(value, cwd=cwd)


def _job(name, module, arguments, reads, artifact, suffix, *, cwd):
    job = Job(name, cmd=[sys.executable, "-m", module, *map(str, arguments)], cwd=str(cwd),
              reads=list(map(str, reads)))
    path = shared.generated_dir() / f"{artifact.replace('_', '-')}-{job.id}{suffix}"
    job.cmd.extend(("--output", str(path)))
    job.writes.append(str(path))
    job.extra[artifact] = str(path)
    return job


def _julia_job(name, mode, source, basis, repo, options, arguments, artifact, *, cwd, reads=()):
    if managed := shared.managed_checkout("pbasex"):
        repo = managed
    else:
        julia_executable()
    args = [mode, source, basis, "--pbasex-repo", repo, *arguments]
    for key, value in options.items():
        if value is not None and key != "windows":
            args.extend(("--" + key.replace("_", "-"), value))
    suffix = ".npz" if artifact == JOINT_RESULT else ".csv"
    return _job(name, "vmi_analysis.pes_julia", args, (source, basis, repo, *reads), artifact, suffix, cwd=cwd)


def spectrum_job(source, basis, pbasex_repo, **settings):
    cwd = shared.workspace_root()
    repo = resolve_pbasex_checkout(pbasex_repo, cwd=cwd)
    options = analysis_options("counts", **settings)
    source = input_file(_path(source, cwd=cwd, label="integer count image"), (".npy",), "integer count image")
    basis = input_file(_path(basis, cwd=cwd, label="pBASEX basis"), HDF5_SUFFIXES, "pBASEX basis")
    counts = np.load(source, mmap_mode="r", allow_pickle=False)
    if not isinstance(counts, np.ndarray) or counts.ndim != 2 or not counts.size or counts.dtype.kind not in "iu":
        raise ValueError("Choose a nonempty 2D integer count image.")
    rows, columns = counts.shape
    if options["center_x"] is None:
        options.update(center_x=columns // 2 + 1, center_y=rows // 2 + 1)
    if not (1 <= options["center_x"] <= columns and 1 <= options["center_y"] <= rows):
        raise ValueError("The center is outside the count image.")
    job = _julia_job(JOB_NAME, "counts", source, basis, repo, options, ("--spectrum-only",), SPECTRUM, cwd=cwd)
    job.extra["image_shape"] = [rows, columns]
    job.extra["panel_form"] = {**{key: options[key] for key in _INVERSION}, "quadrants": options["quadrants"],
                               "counts": str(source),
                               "basis": str(basis), "pbasex_repo": str(repo)}
    if shared.managed_checkout("pbasex"):
        job.extra["panel_form"]["pbasex_runtime_id"] = shared.SERVER.julia.pbasex_id
    return job


def peak_fit_job(parent, region, peaks=(), baseline="Constant", *, auto_profile="Gaussian", fit_archive=""):
    if not shared.julia_backend_available("pbasex"):
        raise ValueError(LOCAL_MESSAGE)
    spectrum = input_file(shared.checked_path(parent.extra[SPECTRUM]), (".csv",), "native spectrum")
    region, peaks, baseline = fit_settings(region, peaks, baseline, auto_profile=auto_profile)
    job = _job(FIT_JOB_NAME, "vmi_analysis.pes_julia_fit",
               (spectrum, "--region", *region, "--peaks", json.dumps(peaks), "--baseline", baseline,
                "--auto-profile", auto_profile),
               (spectrum,), FIT, ".json", cwd=shared.workspace_root())
    job.extra.update(spectrum_job_id=parent.id,
                     panel_form=dict(region=region, peaks=peaks, baseline=baseline, auto_profile=auto_profile))
    if fit_archive:
        archive = _path(fit_archive, cwd=job.cwd, label="fit results file")
        form = parent.extra["panel_form"]
        context = dict(inversion=form, image_shape=parent.extra["image_shape"])
        if archive.suffix.lower() != ".json" or archive.is_relative_to(Path(form["pbasex_repo"])):
            raise ValueError("Choose a .json fit results file outside the PBASEX-Julia checkout.")
        job.cmd.extend(("--fit-archive", str(archive), "--archive-context", json.dumps(context)))
        job.writes.append(str(archive))
        job.extra[ARCHIVE] = str(archive)
        job.extra["panel_form"][ARCHIVE] = str(archive)
    return job


def _fit_panel_settings(job):
    form = job.extra["panel_form"]
    low, high = form["region"]
    guesses = form["peaks"] or [{"profile": form.get("auto_profile", "Gaussian")}]
    settings = dict(fit_xmin=low, fit_xmax=high, baseline=form["baseline"], peak_guesses=json.dumps(guesses))
    if ARCHIVE in form:
        settings[ARCHIVE] = form[ARCHIVE]
    return adopt_agent_form(job, FIT_OPERATION, settings=settings) if job.extra.get("agent_panel") else settings


def uncertainty_job(jobs, fit_job=None, mode="counts", shots="", *, fit_archive="",
                    basis=None, window_batch=DEFAULT_WINDOW_BATCH, block_diagnostics=False,
                    method="window", max_order=10, order_limits="", weighting="covariance",
                    nonnegative=False, **settings):
    if method not in pes_joint.METHODS or (method == "joint" and (mode != "shots" or block_diagnostics)):
        raise ValueError("Simultaneous Legendre fitting requires a shot-resolved checkpoint.")
    if not shared.julia_backend_available("pbasex"):
        raise ValueError(LOCAL_MESSAGE)
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Choose an integer count image or shot-resolved checkpoint.")
    cwd = shared.workspace_root()
    if bool(fit_job) == bool(fit_archive):
        raise ValueError("Complete a peak fit or choose a saved fit results file.")
    if fit_archive:
        record_path = input_file(_path(fit_archive, cwd=cwd, label="fit results file"), (".json",), "fit results file")
        with jobs.preview_read_access([record_path]):
            archive, digest = load_fit_archive(record_path)
        form = archive["context"]["inversion"]
        if any(key not in form for key in _INVERSION):
            raise ValueError("The fit results file is missing inversion settings.")
        image_shape = archive["context"]["image_shape"]
        peaks = archive_peaks(archive)
        arguments = ("--fit-record", record_path, "--fit-record-digest", digest)
        links = {ARCHIVE: str(record_path), "archive_digest": digest}
    else:
        parent = require_completed_job(jobs, fit_job.extra["spectrum_job_id"], name=JOB_NAME)
        record_path = input_file(shared.checked_path(fit_job.extra[FIT]), (".json",), "peak fit record")
        with jobs.preview_read_access([record_path]):
            record = load_fit(record_path)
        if Path(record["spectrum"]) != Path(parent.extra[SPECTRUM]):
            raise ValueError("The peak fit record belongs to a different spectrum.")
        form, image_shape = parent.extra["panel_form"], parent.extra["image_shape"]
        peaks = record["peaks"]
        names = fit_job.extra.get("peak_names", {})
        for peak in peaks:
            if peak["peak"] in names:
                peak["name"] = names[peak["peak"]]
        arguments = ("--fit-record", record_path)
        links = dict(spectrum_job_id=parent.id, fit_job_id=fit_job.id)
    if shared.managed_checkout("pbasex") and form.get("pbasex_runtime_id") != shared.SERVER.julia.pbasex_id:
        raise ValueError("Regenerate the spectrum and peak fit with this server's pBASEX runtime before bootstrapping.")
    basis = input_file(_path(form["basis"] if basis is None else basis, cwd=cwd, label="pBASEX basis"),
                       HDF5_SUFFIXES, "pBASEX basis")
    source = form["counts"]
    if mode == "shots":
        source = input_file(_path(shots, cwd=cwd, label="matching shot-resolved checkpoint"),
                            HDF5_SUFFIXES, "shot-resolved checkpoint")
        arguments += ("--expected-image-shape", *image_shape, "--resolution", form["resolution"])
    options = analysis_options(mode, **{key: form[key] for key in _INVERSION}, quadrants=form.get("quadrants"),
                               windows=[peak["window"] for peak in peaks],
                               window_batch=window_batch, **settings)
    if block_diagnostics:
        job = _julia_job(BLOCK_JOB_NAME, mode, source, basis, form["pbasex_repo"], options,
                         (*arguments, "--block-diagnostics"), BLOCK_RESULT, cwd=cwd, reads=(record_path,))
    elif method == "joint":
        domain = fit_domain(archive["fits"] if fit_archive else [record])
        model = pes_joint.joint_model(peaks, **domain, max_order=max_order,
                                      order_limits=order_limits, weighting=weighting, nonnegative=nonnegative)
        job = _julia_job(ERROR_JOB_NAME, mode, source, basis, form["pbasex_repo"], options,
                         (*arguments, "--joint", json.dumps(model, allow_nan=False)), JOINT_RESULT,
                         cwd=cwd, reads=(record_path,))
    else:
        job = _julia_job(ERROR_JOB_NAME, mode, source, basis, form["pbasex_repo"], options,
                         arguments, RESULT, cwd=cwd, reads=(record_path,))
    panel_form = dict(mode=mode, fit_archive=str(record_path) if fit_archive else "")
    if not block_diagnostics:
        panel_form["method"] = method
    if method == "joint":
        panel_form.update(max_order=max_order, order_limits=order_limits, weighting=weighting, nonnegative=nonnegative)
    if mode == "shots":
        panel_form.update(shots=str(source), **{key: options[key] for key in _BOOTSTRAP})
    job.extra.update(links, peak_windows=peaks, alpha=form["alpha"], panel_form=panel_form,
                     fit_record=str(record_path), basis=str(basis), quadrants=options["quadrants"])
    return job


def _prepare_spectrum(jobs, params):
    settings = dict(params)
    source = settings.pop("input", "")
    if "source_job_id" in settings:
        if source:
            raise ValueError("Supply a count image or a completed Circularize checkpoint job.")
        parent = require_completed_job(jobs, settings.pop("source_job_id"), name="Circularize")
        source = parent.extra.get("counts_output", "")
    job = spectrum_job(source, settings.pop("basis", ""), settings.pop("pbasex_repo", ""), **settings)
    form = job.extra["panel_form"]
    return job, {"Count image": form["counts"], "Basis": form["basis"], "PBASEX-Julia checkout": form["pbasex_repo"],
                 "Inversion": {key: form[key] for key in _INVERSION},
                 "Detector quadrants after rotation": _quadrant_description(form["quadrants"])}


def _prepare_fit(jobs, params):
    parent = require_completed_job(jobs, params.get("spectrum_job_id"), name=JOB_NAME)
    job = peak_fit_job(parent, params.get("region"), params.get("peaks", []), params.get("baseline", DEFAULT_FIT_BASELINE),
                       auto_profile=params.get("auto_profile", "Gaussian"), fit_archive=params.get(ARCHIVE, ""))
    return job, {"Spectrum": parent.extra[SPECTRUM], **job.extra["panel_form"]}


def _prepare_uncertainty(jobs, params):
    settings = dict(params)
    fit_id = settings.pop("fit_job_id", None)
    fit_job = require_completed_job(jobs, fit_id, name=FIT_JOB_NAME) if fit_id is not None else None
    job = uncertainty_job(jobs, fit_job, **settings)
    form = job.extra["panel_form"]
    return job, {"Estimator": MODES[form["mode"]], "Input": job.reads[0], "Fit": job.extra["fit_record"],
                 "Peak analysis": pes_joint.METHODS[form["method"]],
                 **{key: form[key] for key in pes_joint.PARAMETERS if key in form},
                 "Basis": job.extra["basis"],
                 "Detector quadrants after rotation": _quadrant_description(job.extra["quadrants"]),
                 "FWHM windows": [peak["window"] for peak in job.extra["peak_windows"]],
                 **{key: form[key] for key in _BOOTSTRAP if key in form}}


def _prepare_block_length(jobs, params):
    settings = {"replicates": BLOCK_REPLICATES, **params}
    fit_id = settings.pop("fit_job_id", None)
    fit_job = require_completed_job(jobs, fit_id, name=FIT_JOB_NAME) if fit_id is not None else None
    job = uncertainty_job(jobs, fit_job, mode="shots", block_diagnostics=True, **settings)
    form = job.extra["panel_form"]
    return job, {"Checkpoint": form["shots"], "Fit": job.extra["fit_record"], "Basis": job.extra["basis"],
                 "Detector quadrants after rotation": _quadrant_description(job.extra["quadrants"]),
                 "FWHM windows": [peak["window"] for peak in job.extra["peak_windows"]],
                 "Replicates per block length": form["replicates"], "Random seed": form["seed"],
                 "Confidence level": form["confidence"], "Windows per batch": form["window_batch"]}


def _read_block_result(jobs, job):
    path = shared.checked_path(job.extra[BLOCK_RESULT])
    with jobs.preview_read_access([path]):
        return read_diagnostics(path)


def _measure_block_length(jobs, job, params):
    if params:
        raise ValueError("Block-length results do not take measurement parameters.")
    shots, acf, errors = _read_block_result(jobs, job)
    suggestion = recommend(shots, acf, errors)
    return {"shots": shots, "lag_one_by_peak": {peak: series.get(1) for peak, series in acf.items()},
            "tested_lengths": sorted({length for series in errors.values() for length in series}),
            "suggested_block_length": suggestion[0] if suggestion else None,
            "sensitivity_range": suggestion[1:] if suggestion else None,
            "method": "The sweep must stay within 5% of the suggested length's SE for each usable yield "
                      "through the longest tested block. A length of one also screens all usable autocorrelations."}


def agent_operations():
    if not shared.julia_backend_available("pbasex"):
        return ()
    def operation(key, name, summary, parameters, prepare, *outputs, measure=None):
        return PanelOperation(key, dict(panel="PES (PBASEX)", manual="PES → PBASEX", summary=summary,
                                        parameters=parameters, **({"measurements": {}} if measure else {})),
                              prepare, (name,), outputs=outputs, measure_result=measure)

    return (
        operation(OPERATION, JOB_NAME, "Generate a native-grid pBASEX spectrum and β from integer counts.", {
            "input": {"type": "path", "description": "Integer count image (.npy)."},
            "source_job_id": {"type": "job ID", "description": "Completed Circularize checkpoint job, alternative to input."},
            "basis": {"type": "path", "required": True},
            **({} if shared.SERVER else {
                "pbasex_repo": {"type": "path", "description": "Local PBASEX-Julia checkout.", "required": True}
            }),
            "alpha": {"type": "number or null", "unit": "eV/detector pixel²"},
            "resolution": {"type": "number", "unit": "bins/detector pixel", "default": 1},
            "rotation": {"type": "integer", "choices": list(ROTATIONS), "unit": "degrees counterclockwise"},
            "regularization": {"type": "number", "default": 0},
            "center_x": {"type": "integer or null", "description": "One-based column before rotation."},
            "center_y": {"type": "integer or null", "description": "One-based row before rotation."},
            "quadrants": {"type": "string", "default": ALL_QUADRANTS,
                          "description": "Comma-separated detector quadrants after rotation: ur, ul, ll, lr."},
        }, _prepare_spectrum, SPECTRUM),
        operation(FIT_OPERATION, FIT_JOB_NAME, "Fit selected peaks to a completed native pBASEX spectrum.", {
            "spectrum_job_id": {"type": "job ID", "required": True},
            "region": {"type": "pair of numbers", "required": True,
                       "description": "Fit limits in eV with alpha, or in detector pixel² without alpha."},
            "peaks": {"type": "list of objects", "description": "Omit for automatic estimates. Each manual peak uses profile, center, gaussian_fwhm, and optional lorentzian_fwhm."},
            "auto_profile": {"type": "string", "choices": list(PROFILES), "default": "Gaussian"},
            "baseline": {"type": "string", "choices": list(BASELINE_PARAMETERS), "default": DEFAULT_FIT_BASELINE},
            ARCHIVE: {"type": "path", "description": "Optional .json file to append this fit to."},
        }, _prepare_fit, FIT, ARCHIVE),
        operation(ERROR_OPERATION, ERROR_JOB_NAME, "Estimate FWHM errors or refit Legendre components in each shot draw.", {
            **pes_joint.PARAMETERS,
            "fit_job_id": {"type": "job ID", "description": "Completed pBASEX fit job. Supply this or fit_archive."},
            ARCHIVE: {"type": "path", "description": "Saved .json fit results file. Supply this or fit_job_id."},
            "basis": {"type": "path", "description": "Optional pBASEX basis. Defaults to the basis used for the fit."},
            "mode": {"type": "string", "choices": list(MODES), "default": "counts",
                     "description": "Use counts for Poisson errors or shots for shot bootstrap."},
            "shots": {"type": "path", "description": "Required in shot mode. Remind the user to choose the HDF5 "
                      "checkpoint exported with the count image used for the fit. The user is responsible for "
                      "confirming the pair."},
            "replicates": {"type": "integer", "default": DEFAULT_REPLICATES},
            "confidence": {"type": "number", "default": DEFAULT_CONFIDENCE},
            "block_length": {"type": "integer", "default": 1},
            "seed": {"type": "integer", "default": DEFAULT_SEED},
            "window_batch": {"type": "integer", "default": DEFAULT_WINDOW_BATCH},
        }, _prepare_uncertainty, RESULT, JOINT_RESULT),
        operation(BLOCK_OPERATION, BLOCK_JOB_NAME,
                  "Diagnose shot-yield autocorrelation and moving-block bootstrap sensitivity for fitted peaks.", {
            "fit_job_id": {"type": "job ID", "description": "Completed pBASEX fit. Supply this or fit_archive."},
            ARCHIVE: {"type": "path", "description": "Saved pBASEX fit archive. Supply this or fit_job_id."},
            "basis": {"type": "path", "description": "Optional pBASEX basis. Defaults to the basis used for the fit."},
            "shots": {"type": "path", "required": True, "description": "Matching shot-resolved HDF5 checkpoint."},
            "replicates": {"type": "integer", "default": BLOCK_REPLICATES},
            "confidence": {"type": "number", "default": DEFAULT_CONFIDENCE},
            "seed": {"type": "integer", "default": DEFAULT_SEED},
            "window_batch": {"type": "integer", "default": DEFAULT_WINDOW_BATCH},
        }, _prepare_block_length, BLOCK_RESULT, measure=_measure_block_length),
    )


def _spectrum_trace(x, y, name):
    return dict(x=x.tolist(), y=y.tolist(), name=name, mode="lines+markers", marker=PES_SAMPLE_MARKER,
                hovertemplate="%{x:.6g}, %{y:.6g}<extra>%{fullData.name}</extra>")


def _add_beta_axes(fig, x, beta, limits, *, subplot=1):
    ranges = _aligned_beta_ranges(beta.values(), limits)
    suffix = str(subplot) if subplot > 1 else ""
    for index, ((order, values), axis_range) in enumerate(zip(beta.items(), ranges)):
        axis_suffix = str(subplot + index) if index else suffix
        color = SERIES_COLORS[1 + index % (len(SERIES_COLORS) - 1)]
        label = f"β{order}"
        fig.add_scatter(x=x.tolist(), y=np.where(np.isfinite(values), values, None).tolist(),
                        xaxis=f"x{suffix}", yaxis=f"y{axis_suffix}", name=label,
                        mode="lines+markers", marker=PES_SAMPLE_MARKER, line_color=color)
        axis = dict(title_text=f"{label} (dimensionless)", title_font_color=color, tickfont_color=color,
                    linecolor=color, showline=True, showgrid=index == 0, zeroline=index == 0,
                    range=axis_range, autorange=False, fixedrange=True)
        if index:
            axis.update(overlaying=f"y{suffix}", anchor="free", side="left", position=0,
                        shift=-BETA_AXIS_SPACING * index, automargin=False)
        fig.update_layout({f"yaxis{axis_suffix}": axis})


def _plot_data(fig):
    options = plot_options(fig)
    options["config"]["responsive"] = False
    return options


def _chart():
    chart = ui.plotly(_plot_data(go.Figure())).classes("w-full")
    chart.on("plotly_afterplot", js_handler=f"""() => requestAnimationFrame(() => {{
        const chart = getElement({chart.id});
        if (!chart?.$el?.isConnected) return;
        vmiObserveJuliaPesPlot(chart);
        vmiUpdatePesAxes(chart);
    }})""")
    return chart


def _density_axis_title(unit):
    quantity = "dN/dE" if unit == "eV" else "dN/d(r²)"
    return f"{quantity} (electrons/{unit})"


def _fit_figure(record, energy, intensity, axis_title, unit):
    x = np.asarray(record["fit_x"])
    grid, total, baseline, components = evaluate_fit_for_plot(x, np.asarray(record["background"]), record["peaks"])
    # The saved fit coordinates are native samples and are also included in the model grid.
    measured = intensity[np.searchsorted(energy, x)]
    residual = measured - total[np.searchsorted(grid, x)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.09)
    fig.add_scatter(x=x.tolist(), y=measured.tolist(), mode="markers", name="Spectrum",
                    marker={"size": 8}, row=1, col=1)
    fig.add_scatter(x=grid.tolist(), y=total.tolist(), mode="lines", name="Total fit", row=1, col=1)
    has_baseline = record["baseline"] != "None"
    if has_baseline:
        fig.add_scatter(x=grid.tolist(), y=baseline.tolist(), mode="lines", name="Baseline",
                        line={"dash": "dot"}, row=1, col=1)
    suffix = " + baseline" if has_baseline else ""
    for index, peak in enumerate(components, 1):
        fig.add_scatter(x=grid.tolist(), y=(baseline + peak).tolist(), mode="lines", name=f"Peak {index}{suffix}",
                        line={"dash": "dash"}, row=1, col=1)
    fig.add_scatter(x=x.tolist(), y=residual.tolist(), name="Residual", showlegend=False, row=2, col=1)
    _style(fig, "Peak fit and residuals")
    fig.update_layout(height=620, showlegend=True)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(title_text=axis_title, row=2, col=1)
    fig.update_yaxes(title_text=_density_axis_title(unit), row=1, col=1)
    fig.update_yaxes(title_text=f"Residual (electrons/{unit})", row=2, col=1)
    return fig


def _axis_controls(title, button_label, apply_label, apply, build_fields, *, selector=None, note=None):
    def toggle():
        panel.set_visibility(not panel.visible)
        button.props(f'aria-expanded="{str(panel.visible).lower()}"')

    with ui.row().classes("w-full items-center gap-x-3 gap-y-1"):
        ui.label(title).classes("font-mono text-lg text-primary")
        if selector:
            selector()
        button = ui.button(button_label, icon="show_chart", on_click=toggle).props('flat aria-expanded="false"')
    with ui.column().classes("w-full gap-2") as panel:
        panel.set_visibility(False)
        if note:
            ui.label(note).classes("vmi-subtitle")
        fields = build_fields()
        ui.button(apply_label, on_click=apply).props("flat")
    return fields


def _axis_fields(label, prefix, *, auto_label=False):
    with field_grid():
        return tuple(persist(num_input(f"{label} {bound}" + (" (blank = auto)" if auto_label else ""),
                                       None, step="any").props('placeholder="Auto"'),
                             f"{prefix}_{bound}") for bound in ("min", "max"))


def _axis_values(fields):
    low, high = (field.value for field in fields)
    linear_axis_limits(low, high)
    return low, high


def _uniform_data(energy, intensity, beta, width):
    edges = uniform_bin_edges(energy[0], energy[-1], width)
    moments = [intensity, *(np.where(intensity == 0, 0, intensity * values) for values in beta.values())]
    integrated = integrate_spectral_bins(energy, moments, edges)
    return (edges[:-1] + np.diff(edges) / 2, integrated[0] / np.diff(edges),
            dict(zip(beta, anisotropy_values(integrated))))


def _show_uniform(energy, intensity, beta, unit, x_label, name):
    prefix = f"{OPERATION}.uniform_{'ev' if unit == 'eV' else 'pixel2'}_"
    key = prefix + "bin_width"
    store = shared.settings_store()
    configured_unit = "eV" if store.get(f"{OPERATION}.alpha") is not None else "pixel²"
    prior_width = store.get(f"{OPERATION}.delta_e") or legacy_energy_grid(store.get(f"{OPERATION}.windows")).get("delta_e")
    default_width = default_uniform_bin_width(energy[0], energy[-1])
    initial_width = store.get(key) or (prior_width if unit == configured_unit else None) or default_width
    expansion_props = 'header-class="vmi-section-toggle text-primary" hide-expand-icon'
    settings = {}
    chart = None

    def field(label, setting):
        settings[setting] = num_input(label, store.get(prefix + setting), step="any").props('placeholder="Auto"')
        return settings[setting]

    def range_fields(label, axis):
        with field_grid():
            return tuple(field(f"{label} {bound}", f"{axis}_{bound}") for bound in ("min", "max"))

    with ui.expansion("Uniform-grid spectra", icon="show_chart", value=False).classes("w-full").props(
            expansion_props) as section:
        with ui.expansion("Plot settings", icon="tune", value=False).classes("w-full").props(expansion_props):
            with ui.column().classes("w-full"):
                with ui.row().classes("items-center gap-2"):
                    width = num_input(f"Bin width ({unit})", initial_width, step="any")
                    x_fields = tuple(field(f"{x_label} {bound} ({unit})", f"x_{bound}") for bound in ("min", "max"))
                intensity_fields = range_fields("Bin-average intensity Y", "intensity_y")
                beta_fields = [range_fields(f"Resampled β{order} Y", f"beta_{order}_y") for order in beta]
                ui.button("Apply plot settings", on_click=lambda: redraw(save=True)).props("flat")
                ui.label("Intensity is averaged over each bin. Edge bins include only the measured yield."
                         + (" β ranges can extend to align zero." if beta else "")).classes("vmi-subtitle")
        plots = ui.column().classes("w-full gap-0")

    def redraw(*, save=False):
        nonlocal chart
        try:
            x, y, resampled_beta = _uniform_data(energy, intensity, beta, width.value)
            x_axis = linear_axis_limits(*_axis_values(x_fields))
            y_axis = linear_axis_limits(*_axis_values(intensity_fields))
            beta_limits = [_axis_values(pair) for pair in beta_fields]
            if save:
                store.update({key: width.value, **{prefix + name: field.value for name, field in settings.items()}})
        except (ValueError, OSError) as exc:
            ui.notify(str(exc), type="warning")
            if save:
                return
            x, y, resampled_beta = _uniform_data(energy, intensity, beta, default_width)
            x_axis = y_axis = linear_axis_limits(None, None)
            beta_limits = [(None, None)] * len(beta)
        rows = 2 if beta else 1
        fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.04)
        fig.add_scatter(**_spectrum_trace(x, y, name), row=1, col=1)
        _style_comparison_plot(fig, 610 if beta else 347, beta_orders=beta)
        fig.update_yaxes(title_text=f"Bin-averaged {_density_axis_title(unit)}", row=1, col=1, **y_axis)
        if beta:
            _add_beta_axes(fig, x, resampled_beta, beta_limits, subplot=2)
        fig.update_xaxes(**x_axis)
        fig.update_xaxes(title_text=f"{x_label} ({unit})", row=rows, col=1)
        if chart is None:
            with plots:
                chart = _chart()
        chart.update_figure(_plot_data(fig))

    section.on_value_change(lambda event: redraw() if event.value and chart is None else None)


def _show_uncertainties(jobs, job):
    if job.status != "done":
        return
    if JOINT_RESULT in job.extra:
        path = shared.checked_path(job.extra[JOINT_RESULT])
        with jobs.preview_read_access([path]):
            meta, arrays = load_plot_data(path)
        return show_joint(meta, arrays, _chart, _plot_data)
    path = shared.checked_path(job.extra[RESULT])
    with jobs.preview_read_access([path]):
        content = path.read_text(encoding="utf-8")
    form = job.extra["panel_form"]
    bootstrap = form["mode"] == "shots"
    confidence = form.get("confidence", DEFAULT_CONFIDENCE)
    percentile_label = f"{confidence * 100:g}% bootstrap percentile interval" if bootstrap else None
    unit = "eV" if job.extra["alpha"] is not None else "detector pixel²"
    theme.form_section("Shot-bootstrap errors" if bootstrap else "Poisson counting errors")
    if basis := job.extra.get("basis"):
        ui.label(f"Basis · {basis}").classes("vmi-caption break-all")
    ui.label(f"Detector quadrants after rotation · {_quadrant_description(job.extra.get('quadrants'))}") \
        .classes("vmi-caption")
    rows = []
    yields = []
    yield_names = []
    beta_by_peak = {}
    angular_by_peak = {}
    direct_bins = {}
    peaks = job.extra["peak_windows"]
    peak_index = -1
    for row in csv.DictReader(io.StringIO(content)):
        if row["kind"] not in ("window", "angular", "direct") or row["quantity"] == "spectrum":
            continue
        if row["quantity"] == "yield":
            peak_index += 1
        peak = peaks[peak_index]
        peak_number, center = peak["peak"], peak["center"]
        label = escape(peak.get("name") or f"Peak {peak_number}")
        value = float(row["value"] or "nan")
        error = float(row["se"] or "nan")
        interval = _percentile_interval(row) if bootstrap else None
        estimate = (value if np.isfinite(value) else None, error if np.isfinite(error) else None, interval)
        if row["kind"] in ("angular", "direct"):
            target = angular_by_peak if row["kind"] == "angular" else direct_bins.setdefault(int(row["bin_width_deg"]), {})
            target.setdefault(peak_index, []).append(_UncertaintyPoint(float(row["coordinate"]), *estimate))
            continue
        if row["quantity"] == "yield":
            yields.append(_UncertaintyPoint(center, *estimate))
            yield_names.append(label)
        else:
            beta_by_peak.setdefault(peak_index, []).append(_UncertaintyPoint(int(row["order"]), *estimate))
        rows.append(dict(peak=peak_number, peak_name=peak.get("name") or "—",
                         window=f"{_display(row['lower'])} to {_display(row['upper'])}",
                         quantity=f"β{row['order']}" if row["quantity"] == "beta" else "Yield",
                         value=_display(row["value"]), se=_display(row["se"]),
                         ci=" to ".join(map(_display, interval)) if interval else "—",
                         valid=row.get("valid_replicates", "")))
    headers = {"peak": "Peak", "peak_name": "Peak name", "window": f"FWHM window ({unit})", "quantity": "Quantity",
               "value": "Estimate", "se": "Standard error"}
    if bootstrap:
        headers.update(ci=percentile_label, valid="Valid β draws")
    show_peak_plots(yields, yield_names, beta_by_peak, peaks, unit, percentile_label,
                    chart=_chart, plot_data=_plot_data, yield_unit="Integrated yield (electrons)",
                    angular_by_peak=angular_by_peak, direct_bins=direct_bins,
                    slice_note="Direct points sample the inverted slice as in PyAbel. Both PBASEX traces share the fitted angular orders and symmetry.")
    _table(headers, rows)
    ui.button("Download uncertainty CSV", icon="download",
              on_click=lambda: ui.download.content(content, path.name, "text/csv")).props("flat")


def _show_block_diagnostics(jobs, job, apply):
    if job.status != "done":
        return
    shots, acf, errors = _read_block_result(jobs, job)
    names = {index: peak.get("name") or f"Peak {peak['peak']}"
             for index, peak in enumerate(job.extra["peak_windows"], 1)}
    suggestion = recommend(shots, acf, errors)
    form = job.extra["panel_form"]
    ui.label(f"{shots:,} shots in acquisition order · {form['replicates']:,} draws per tested length "
             f"· {form['confidence']:.2%} confidence").classes("vmi-caption")
    ui.label(f"Detector quadrants after rotation · {_quadrant_description(job.extra.get('quadrants'))}") \
        .classes("vmi-caption")
    if suggestion:
        length, low, high = suggestion
        with ui.row().classes("items-center gap-3"):
            ui.label(f"Suggested block length: {length} shots · Sensitivity range: {low}–{high} shots")
            ui.button("Apply", on_click=lambda: apply(job, length)).props('aria-label="Apply suggested block length"')
        ui.label(
            "Through the longest tested block, each usable yield standard error stays within 5% of its value at "
            f"the suggested length. A resample at this length contains {shots // length} full blocks."
        ).classes("vmi-caption")
    else:
        ui.label("No block length suggested. The tested lengths did not show a stable range "
                 "across the usable peak yields.").classes("vmi-caption")

    autocorrelation = go.Figure()
    for peak, series in acf.items():
        autocorrelation.add_scatter(x=list(series), y=list(series.values()), name=escape(names[peak]),
                                    mode="lines", connectgaps=False)
    band = 1.96 / np.sqrt(shots)
    autocorrelation.add_hrect(y0=-band, y1=band, fillcolor="gray", opacity=0.15, line_width=0, layer="below")
    autocorrelation.update_xaxes(title_text="Shot separation (shots)")
    autocorrelation.update_yaxes(title_text="Autocorrelation")
    _style(autocorrelation, "Fitted shot-yield autocorrelation")
    autocorrelation.update_layout(height=BLOCK_DIAGNOSTIC_PLOT_HEIGHT, margin_t=60, showlegend=True)
    _chart().update_figure(_plot_data(autocorrelation))
    ui.label("The shaded band gives approximate pointwise 95% bounds under independent shots. "
             "The checkpoint is treated as one acquisition.").classes("vmi-caption")
    choice = ui.select(names, value=next(iter(names)), label="Peak for bootstrap sensitivity").props("outlined dense")
    chart = _chart()

    def sensitivity():
        figure = go.Figure()
        for (peak, order), series in errors.items():
            if peak != choice.value:
                continue
            baseline = series.get(1)
            if baseline is None or baseline <= 0:
                continue
            figure.add_scatter(x=list(series), y=[value / baseline if value is not None else None
                                                  for value in series.values()],
                               name=f"β{order}" if order else "Yield", mode="lines+markers", connectgaps=False)
        if suggestion:
            figure.add_vrect(x0=low, x1=high, fillcolor="gray", opacity=0.15, line_width=0, layer="below")
            figure.add_vline(x=length, line_dash="dot")
        _style(figure, "Moving-block bootstrap sensitivity")
        figure.update_layout(height=BLOCK_DIAGNOSTIC_PLOT_HEIGHT, margin_t=60, showlegend=True)
        figure.update_xaxes(title_text="Block length (shots)")
        figure.update_yaxes(title_text="Standard error / standard error at length 1")
        chart.update_figure(_plot_data(figure))

    choice.on_value_change(lambda _: sensitivity())
    sensitivity()
    ui.label("A curve is omitted when its independent-shot standard error is zero or unavailable.").classes("vmi-caption")


def build(jobs, *, status_slot, ask_agent=None):
    if not shared.julia_backend_available("pbasex"):
        ui.label(LOCAL_MESSAGE).classes("vmi-subtitle")
        return

    state = {}
    peaks = []
    generation_fields = {}
    error_fields = {}

    def form_field(fields, key, element):
        fields[key] = persist(element, f"{OPERATION}.{key}")
        return fields[key]

    def report(label, submit, view):
        try:
            view.attach(jobs.submit(submit()))
        except (ValueError, OSError, EOFError, ResourceBusyError) as exc:
            label.text = str(exc)
            label.set_visibility(True)
        else:
            label.set_visibility(False)

    def error_label():
        label = ui.label().classes("text-negative").props('role="alert"')
        label.set_visibility(False)
        return label

    def belongs_to(job, key, parent):
        selected = state.get(parent)
        return selected is not None and job.extra.get(key) == selected.id

    def latest(view, predicate):
        candidates = [j for j in jobs.jobs() if j.name == view.job_name and predicate(j)]
        active = [j for j in candidates if j.status in ("running", "queued")]
        view.attach(next(iter(active), candidates[-1] if candidates else None))

    def restore_fields(job, fields, *, settings=None):
        form = adopt_agent_form(job, OPERATION, settings=settings)
        for key, value in form.items():
            if key in fields:
                fields[key].value = value

    def show_fit_quadrants():
        archive_path = error_fields[ARCHIVE].value.strip()
        fit_quadrants_label.set_visibility(False)
        if archive_path:
            try:
                path = shared.checked_path(archive_path, cwd=shared.workspace_root())
                with jobs.preview_read_access([path]):
                    archive, _ = load_fit_archive(path)
                form = archive["context"]["inversion"]
            except (ValueError, OSError, ResourceBusyError):
                return
        elif state.get("fit") is not None:
            form = state["spectrum"].extra["panel_form"]
        else:
            return
        fit_quadrants_label.set_text(f"Fit quadrants after rotation · {_quadrant_description(form.get('quadrants'))}")
        fit_quadrants_label.set_visibility(True)

    def uncertainty_matches(job):
        selected = error_fields[ARCHIVE].value.strip()
        agent_job = job.extra.get("agent_panel")
        if archive := job.extra.get(ARCHIVE):
            return agent_job or (
                selected and shared.checked_path(selected, cwd=shared.workspace_root()) == Path(archive))
        return (not selected or agent_job) and belongs_to(job, "fit_job_id", "fit")

    def clear_current_fit_uncertainties():
        if uncertainty_view.job is not None and not uncertainty_view.job.extra.get(ARCHIVE):
            uncertainty_view.attach(None)

    def clear_guesses():
        peaks.clear()
        peak_inputs.clear()

    def peak_values():
        return [{key: field.value for key, field in row.items()} for row in peaks]

    def save_peaks():
        peak_store.value = json.dumps(peak_values())

    def add_peak(guess=None):
        guess = guess or {}
        with peak_inputs, ui.row().classes("w-full gap-3 items-center") as row:
            profile = ui.select(list(PROFILES), value=guess.get("profile", "Gaussian"), label="Profile") \
                .props("outlined dense").classes("w-28")
            center = num_input("Peak center", guess.get("center"), step="any")
            gaussian = num_input("Gaussian FWHM", guess.get("gaussian_fwhm"), step="any")
            lorentzian = num_input("Lorentzian FWHM", guess.get("lorentzian_fwhm", 0), step="any")
            lorentzian.bind_visibility_from(profile, "value", lambda value: value == "Voigt")
            fields = dict(profile=profile, center=center, gaussian_fwhm=gaussian, lorentzian_fwhm=lorentzian)
            peaks.append(fields)

            def remove():
                peaks.remove(fields)
                row.delete()
                save_peaks()

            ui.button(icon="remove_circle_outline", on_click=remove).props('flat round aria-label="Remove peak"')
            for field in fields.values():
                field.on_value_change(save_peaks)

    def native_figure(axis_title, name, beta, x_axis, y_axis, revision, selecting):
        fig = go.Figure()
        fig.add_scatter(**_spectrum_trace(state["energy"], state["intensity"], name))
        low, high = fit_low.value, fit_high.value
        if low is not None and high is not None and low < high:
            fig.add_vrect(x0=low, x1=high, fillcolor=SERIES_COLORS[0], opacity=0.14, line_width=0, layer="below")
        record = state.get("fit_record")
        if record:
            x, total, _, _ = evaluate_fit_for_plot(np.asarray(record["fit_x"]),
                                                  np.asarray(record["background"]), record["peaks"])
            add_fit_overlay(fig, x, total, record["peaks"])
        _style_comparison_plot(fig, 402, beta_orders=beta)
        fig.update_layout(uirevision=revision, selectdirection="h", selections=[], selectionrevision=f"{low}:{high}",
                          dragmode="select" if selecting else "zoom")
        fig.update_xaxes(title_text=axis_title, **x_axis)
        fig.update_yaxes(title_text=_density_axis_title(state["unit"]), **y_axis)
        return fig

    def refresh_spectrum():
        if redraw := state.get("redraw"):
            redraw()

    def reset_fit(job):
        state.pop("fit", None)
        state.pop("fit_record", None)
        show_fit_quadrants()
        clear_current_fit_uncertainties()
        refresh_spectrum()
        settings = _fit_panel_settings(job)
        guesses = json.loads(settings["peak_guesses"])
        fit_low.value, fit_high.value = settings["fit_xmin"], settings["fit_xmax"]
        baseline.value = settings["baseline"]
        if ARCHIVE in settings:
            fit_archive.value = settings[ARCHIVE]
        clear_guesses()
        for guess in guesses:
            add_peak(guess)
        save_peaks()

    def show_fit(job):
        if job.status != "done" or not belongs_to(job, "spectrum_job_id", "spectrum"):
            return
        path = shared.checked_path(job.extra[FIT])
        with jobs.preview_read_access([path]):
            record = load_fit(path)
        names = job.extra.setdefault("peak_names", {})
        for peak in record["peaks"]:
            if peak["peak"] in names:
                peak["name"] = names[peak["peak"]]
        state.update(fit=job, fit_record=record)
        refresh_spectrum()
        unit = state["unit"]
        if not record["guesses"]:
            ui.label(f"Peak estimates detected automatically ({record.get('auto_profile', 'Gaussian')}).") \
                .classes("vmi-subtitle")
        table = _table({"peak": "Peak", "peak_name": "Peak name", "profile": "Profile", "center": f"Center ({unit})",
                        "fwhm": f"FWHM ({unit})", "window": "Integration window", "area": "Fit area"},
                       [dict(peak=peak["peak"], peak_name=peak.get("name") or str(peak["peak"]),
                             profile=peak["profile"], center=_display(peak["center"]),
                             fwhm=_display(peak["fwhm"]), window=" to ".join(map(_display, peak["window"])),
                             area=_display(peak["area"])) for peak in record["peaks"]],
                       compact_columns=("peak_name", "profile"))

        def name_changed(event):
            index, value = event.args
            if type(index) is not int or not 0 <= index < len(record["peaks"]) or not isinstance(value, str):
                return
            peak = record["peaks"][index]
            value = value.strip()
            peak["name"] = names[peak["peak"]] = None if value in ("", str(peak["peak"])) else value

        table.add_slot("body-cell-peak_name", '''
            <q-td :props="props">
              <q-input v-model="props.row.peak_name" dense outlined
                       :aria-label="'Name for peak ' + props.row.peak"
                       @update:model-value="value => $parent.$emit('peak_name_changed', [props.row.id, value])" />
            </q-td>
        ''')
        table.on("peak_name_changed", name_changed)
        with ui.row().classes("w-full items-center gap-2"):
            path_input("Fit results file (.json)", browse="save", filters=[".json"], default_name="pbasex_peak_fits.json") \
                .bind_value(fit_archive).classes(remove="w-full", add="grow min-w-0")
            ui.button("Save fit results", icon="save", on_click=lambda: save_fit_results(job, record)) \
                .bind_enabled_from(fit_archive, "value", lambda value: bool(value.strip()))
            ui.button("Delete fit results file", icon="delete", on_click=delete_fit_archive) \
                .props("flat color=negative").classes("vmi-action-danger") \
                .bind_enabled_from(fit_archive, "value", lambda value: bool(value.strip()))
        ui.label("Use one file for fits from the same count image and inversion settings.").classes("vmi-caption")
        name = state["spectrum_name"]
        ui.select([name], value=name, label="Inspect fit").props("outlined dense")
        _chart().update_figure(_plot_data(
            _fit_figure(record, state["energy"], state["intensity"], state["axis_title"], unit)))
        if job.extra.get(ARCHIVE) and not error_fields[ARCHIVE].value.strip():
            error_fields[ARCHIVE].value = job.extra[ARCHIVE]
        show_fit_quadrants()
        if uncertainty_view.job is None:
            latest(uncertainty_view, uncertainty_matches)

    def reset_spectrum(job):
        state.clear()
        fit_card.set_visibility(False)
        fit_view.attach(None)
        clear_current_fit_uncertainties()
        settings = job.extra.get("panel_form", {}).copy()
        selected = normalize_quadrants(settings.pop("quadrants", None)).split(",")
        settings.update({f"quadrant_{name}": name in selected for name in QUADRANT_ORDER})
        restore_fields(job, generation_fields, settings=settings)
        show_fit_quadrants()

    def show_spectrum(job):
        if job.status != "done":
            return
        path = shared.checked_path(job.extra[SPECTRUM])
        with jobs.preview_read_access([path]):
            energy, intensity, beta = load_spectrum(path)
        form = job.extra["panel_form"]
        alpha = form["alpha"]
        unit, x_label = ("eV", "Kinetic energy") if alpha is not None else ("pixel²", "Squared detector radius")
        name = f"1. {Path(form['counts']).name}"
        axis_title = f"{x_label} ({unit})"
        fit_low.label, fit_high.label = f"Fit X min ({unit})", f"Fit X max ({unit})"
        state.update(spectrum=job, energy=energy, intensity=intensity, unit=unit, spectrum_name=name, axis_title=axis_title)
        padding = (energy[-1] - energy[0]) / 16
        start, end = float(energy[0] - padding), float(energy[-1] + padding)
        x_axis = linear_axis_limits(start, end)
        y_axis = linear_axis_limits(None, None)
        beta_limits = [(None, None)] * len(beta)
        revision = beta_revision = 0
        beta_chart = None

        def redraw():
            chart.update_figure(_plot_data(native_figure(axis_title, name, beta, x_axis, y_axis, revision,
                                                         drag_mode.value == "Select fit range")))

        def redraw_beta():
            if beta_chart is not None:
                fig = go.Figure()
                _style_comparison_plot(fig, 402, beta_orders=beta)
                _add_beta_axes(fig, energy, beta, beta_limits)
                fig.update_layout(uirevision=beta_revision)
                fig.update_xaxes(title_text=axis_title, uirevision=revision, **x_axis)
                beta_chart.update_figure(_plot_data(fig))

        def apply_spectrum_axes(*, initialize=False):
            nonlocal x_axis, y_axis, revision
            try:
                low, high = _axis_values(x_fields)
                new_y = linear_axis_limits(*_axis_values(y_fields))
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                if initialize:
                    redraw()
                    redraw_beta()
                return
            span = end - start
            if low is None:
                low = start if high is None or high > start else high - span
            if high is None:
                high = end if low < end else low + span
            x_axis, y_axis = linear_axis_limits(low, high), new_y
            revision += 1
            redraw()
            redraw_beta()

        def apply_beta_axes(*, initialize=False):
            nonlocal beta_limits, beta_revision
            try:
                beta_limits = [_axis_values(pair) for pair in beta_fields]
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                return
            beta_revision += 1
            if not initialize:
                redraw_beta()

        def select_range(event):
            if drag_mode.value == "Select fit range" and event.args:
                limits = event.args.get("x")
                if limits and len(limits) == 2:
                    fit_low.value, fit_high.value = sorted(limits)

        def download_spectrum():
            radius_squared = energy if alpha is None else energy / alpha
            _csv_download(((name, r2, x, y) for r2, x, y in zip(radius_squared, energy, intensity)),
                          ("spectrum", "r2_detector_px2", f"x ({unit})", "intensity"), "pes-pbasex-spectra.csv")

        def download_beta():
            _csv_download(((name, point, *(value if np.isfinite(value) else "" for value in values))
                           for point, *values in zip(energy, *beta.values())),
                          ("spectrum", f"x ({unit})", *(f"beta_{order}" for order in beta)),
                          "pes-pbasex-anisotropy.csv")

        ui.label(f"{name} · {form['counts']}").classes("vmi-subtitle break-all")
        ui.label(f"α = {alpha:g} eV/pixel²" if alpha is not None else "Uncalibrated").classes("vmi-caption")
        with ui.row().classes("items-center gap-2"):
            drag_mode = ui.toggle(["Zoom", "Select fit range"], value="Zoom", on_change=lambda _: redraw())
            ui.button("Clear fit range", on_click=clear_fit_range).props("flat")
        with ui.column().classes("w-full gap-0"):
            x_fields, y_fields = _axis_controls(
                "Photoelectron spectra", "Spectrum axes", "Apply axes", apply_spectrum_axes,
                lambda: [_axis_fields(f"Spectrum {axis}", f"{OPERATION}.{axis.lower()}", auto_label=True)
                         for axis in ("X", "Y")],
                note="The spectrum and β plots share the X limits." if beta else None,
            )
            chart = _chart()
            chart.on("plotly_selected", select_range, js_handler="event => emit(event?.range ?? null)")
            if beta:
                beta_fields = _axis_controls(
                    "Angular anisotropy (β)", "β plot axes", "Apply β axes", apply_beta_axes,
                    lambda: [_axis_fields(f"β{order} Y", f"{OPERATION}.beta_{order}_y", auto_label=True)
                             for order in beta],
                    selector=lambda: ui.select([name], value=name, label="β spectrum")
                    .props("outlined dense").classes("max-w-full"),
                    note="Leave limits blank to use the data range. β ranges can extend to align zero. "
                         "β can be unreliable where the signal is weak.",
                )
                beta_chart = _chart()
                for source, target in ((chart, beta_chart), (beta_chart, chart)):
                    source.on("plotly_relayout", js_handler=(
                        f"event => vmiSyncPesX(event, getElement({source.id}), getElement({target.id}))"
                    ))
                apply_beta_axes(initialize=True)
            apply_spectrum_axes(initialize=True)
            _show_uniform(energy, intensity, beta, unit, x_label, name)
        with ui.row().classes("gap-2"):
            ui.button("Download spectra CSV", icon="download", on_click=download_spectrum).props("flat")
            if beta:
                ui.button("Download β CSV", icon="download", on_click=download_beta).props("flat")
        state["redraw"] = redraw
        fit_targets.set_options([name], value=[name])
        fit_card.set_visibility(True)
        latest(fit_view, lambda candidate: belongs_to(candidate, "spectrum_job_id", "spectrum"))

    def generate():
        report(generation_error, lambda: spectrum_job(
            generation_fields["counts"].value, generation_fields["basis"].value,
            generation_fields["pbasex_repo"].value if "pbasex_repo" in generation_fields else None,
            quadrants=",".join(name for name, field in quadrant_fields.items() if field.value),
            **{key: generation_fields[key].value for key in _INVERSION}),
            spectrum_view)

    def fit():
        values = peak_values()
        entered = [item for item in values if item["center"] is not None or item["gaussian_fwhm"] is not None
                   or (item["profile"] == "Voigt" and item["lorentzian_fwhm"])]
        if not fit_targets.value:
            fit_error.text = "Select at least one of the displayed spectra to fit."
            fit_error.set_visibility(True)
            return
        report(fit_error, lambda: peak_fit_job(
            state["spectrum"], [fit_low.value, fit_high.value], entered, baseline.value,
            auto_profile=values[0]["profile"] if values else "Gaussian"), fit_view)

    def clear_fit_range():
        fit_low.value = fit_high.value = None

    def save_fit_results(job, record):
        try:
            path = _path(fit_archive.value.strip(), cwd=shared.workspace_root(), label="fit results file")
            parent = require_completed_job(jobs, job.extra["spectrum_job_id"], name=JOB_NAME)
            context = dict(inversion=parent.extra["panel_form"], image_shape=parent.extra["image_shape"])
            with jobs.write_access([path]):
                added, renamed = append_fit_archive(path, record, context, fit_output=job.extra[FIT])
        except (ValueError, OSError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")
            return
        if not error_fields[ARCHIVE].value.strip():
            error_fields[ARCHIVE].value = str(path)
        skipped = len(record["peaks"]) - added - renamed
        peak_label = "peak" if added == 1 else "peaks"
        if renamed:
            name_label = "peak name" if renamed == 1 else "peak names"
            ui.notify(f"Saved {added} new {peak_label} and updated {renamed} {name_label}.", type="positive")
        elif not added:
            ui.notify("All fitted peaks are already in this file.", type="info")
        elif skipped:
            ui.notify(f"Saved {added} new {peak_label} and skipped {skipped} already saved.", type="positive")
        else:
            ui.notify(f"Saved {added} fitted {peak_label}.", type="positive")

    def delete_fit_archive():
        cwd = shared.workspace_root()

        def cleared():
            selected = error_fields[ARCHIVE]
            if not path.exists() and selected.value and shared.checked_path(selected.value.strip(), cwd=cwd) == path:
                selected.value = ""

        try:
            path = input_file(_path(fit_archive.value.strip(), cwd=cwd, label="fit results file"),
                              (".json",), "fit results file")
            with jobs.preview_read_access([path]):
                archive, _ = load_fit_archive(path)
                repo = Path(archive["context"]["inversion"]["pbasex_repo"]).resolve()
                if path.is_relative_to(repo):
                    raise ValueError("Choose a fit results file outside the PBASEX-Julia checkout.")
                confirm_clear_outputs([path], "Delete this PBASEX fit results file?", on_cleared=cleared)
        except (ValueError, OSError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def calculate_errors():
        settings = {key: field.value for key, field in error_fields.items()}
        settings[ARCHIVE] = settings[ARCHIVE].strip()
        parent = None if settings[ARCHIVE] else state.get("fit")
        report(uncertainty_error, lambda: uncertainty_job(
            jobs, parent, basis=generation_fields["basis"].value, **settings), uncertainty_view)

    def diagnostic_source():
        settings = {key: error_fields[key].value for key in ("shots", ARCHIVE, "seed", "window_batch", "confidence")}
        settings["basis"] = generation_fields["basis"].value
        settings[ARCHIVE] = settings[ARCHIVE].strip()
        if not settings[ARCHIVE] and state.get("fit") is not None:
            settings["fit_job_id"] = state["fit"].id
        return settings

    def request_block_length():
        settings = diagnostic_source()
        try:
            _prepare_block_length(jobs, settings)
        except (ValueError, OSError, EOFError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")
            return

        def review(job, summary, approve, decline):
            block_review.clear()
            with block_review:
                theme.form_section("Review Agent block-length diagnostic")
                for label in ("Checkpoint", "Fit", "Basis", "Detector quadrants after rotation",
                              "Replicates per block length", "Confidence level", "Random seed", "Windows per batch"):
                    ui.label(f"{label} · {summary[label]}").classes("break-all")
                with ui.row().classes("gap-2"):
                    async def accept():
                        await approve({})

                    ui.button("Run diagnostic", on_click=accept)
                    ui.button("Decline", on_click=decline).props("flat")

        ask_agent(PanelView(
            panel=BLOCK_JOB_NAME, operation=BLOCK_OPERATION, label="PES (PBASEX) block-length diagnostic",
            instruction="Propose the diagnostic with the supplied settings. After approval, wait for the job and "
                        "measure it with empty parameters. Report the suggested length and sensitivity range, or "
                        "the absence of a stable range. The plots and Apply button are in Peak uncertainties.",
            settings=settings, bind=lambda params: {**settings, "replicates": params.get("replicates", BLOCK_REPLICATES)},
            render_review=review, review_container=block_review,
            prompt="Run the shot-bootstrap block-length diagnostic for these fitted peaks.",
        ))

    def apply_block_length(job, length):
        try:
            current, _ = _prepare_block_length(jobs, diagnostic_source())
            keys = ("fit_record", "fit_job_id", "archive_digest")
            if current.reads != job.reads or any(current.extra.get(key) != job.extra.get(key) for key in keys):
                raise ValueError("Select the fit and checkpoint used for this diagnostic before applying its suggestion.")
        except (ValueError, OSError, EOFError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")
        else:
            error_fields["block_length"].value = length
            ui.notify(f"Block length set to {length} shots.", type="positive")

    spectrum_view = JobView(jobs, job_name=JOB_NAME, results_builder=show_spectrum, attach_builder=reset_spectrum)
    fit_view = JobView(jobs, job_name=FIT_JOB_NAME, results_builder=show_fit, attach_builder=reset_fit,
                       job_filter=lambda job: belongs_to(job, "spectrum_job_id", "spectrum"))
    uncertainty_view = JobView(jobs, job_name=ERROR_JOB_NAME, results_builder=lambda job: _show_uncertainties(jobs, job),
                               attach_builder=lambda job: restore_fields(job, error_fields),
                               job_filter=uncertainty_matches)
    with status_slot:
        spectrum_view.place_status()
    with theme.panel_card().classes("vmi-pes-julia"):
        target = shared.circularization_dir()
        form_field(generation_fields, "counts", path_input("Integer count image (.npy)",
                   str(target / "image_circularized_counts.npy"), browse="file", filters=[".npy"]))
        form_field(generation_fields, "basis", path_input("Existing pBASEX basis (.h5)", browse="file",
                   filters=list(HDF5_SUFFIXES)))
        if shared.SERVER:
            ui.label("Uses the server-managed PBASEX-Julia checkout.").classes("vmi-caption")
        else:
            sibling = WORKSPACE_ROOT.parent / "PBASEX-Julia"
            form_field(generation_fields, "pbasex_repo", path_input("PBASEX-Julia checkout",
                       str(sibling) if sibling.is_dir() else "", browse="dir"))
        theme.form_section("Inversion")
        with field_grid():
            for key, label, value in (
                ("resolution", "Bins per detector pixel", 1), ("alpha", "Alpha (eV/detector pixel²)", None),
                ("center_x", "Center X (one-based column)", None), ("center_y", "Center Y (one-based row)", None),
                ("regularization", "Regularization", 0),
            ):
                form_field(generation_fields, key, num_input(label, value, step="any"))
            form_field(generation_fields, "rotation", ui.select(list(ROTATIONS), value=0,
                       label="Rotation (° counterclockwise)").props("outlined dense"))
        ui.label("Leave the center blank to use the image midpoint.").classes("vmi-caption")
        with ui.expansion("Detector quadrants after rotation", icon="tune").classes("w-full vmi-abel-options"):
            quadrant_fields = detector_quadrant_fields(lambda field, key: form_field(generation_fields, key, field))
        generation_error = error_label()
        with action_bar(spectrum_view, "Generate pBASEX spectrum", on_click=generate):
            pass
        console = ui.column().classes("w-full")

    with theme.panel_card().classes("vmi-pes-julia") as fit_card:
        theme.form_section("Peak fitting")
        ui.label("Drag an interval on the spectrum in Select fit range mode, or enter the limits below.") \
            .classes("vmi-subtitle")
        with field_grid():
            fit_low = persist(num_input("Fit X min", None, step="any"), f"{FIT_OPERATION}.fit_xmin")
            fit_high = persist(num_input("Fit X max", None, step="any"), f"{FIT_OPERATION}.fit_xmax")
            baseline = persist(ui.select(list(BASELINE_PARAMETERS), value=DEFAULT_FIT_BASELINE, label="Baseline")
                               .props("outlined dense"), f"{FIT_OPERATION}.baseline")
            fit_targets = ui.select([], multiple=True, label="Spectra to fit").props("outlined dense use-chips")
        for field in (fit_low, fit_high):
            field.on_value_change(lambda _: refresh_spectrum())
        peak_store = persist(ui.input(value="[{}]"), f"{FIT_OPERATION}.peak_guesses")
        peak_store.set_visibility(False)
        ui.label("Leave peak estimates blank to detect peaks automatically. Use the first row to choose the profile.") \
            .classes("vmi-subtitle")
        peak_inputs = ui.column().classes("w-full")
        try:
            for guess in json.loads(peak_store.value):
                add_peak(guess)
        except (AttributeError, TypeError, ValueError):
            clear_guesses()
            add_peak()
        fit_archive = persist(ui.input(), f"{FIT_OPERATION}.{ARCHIVE}")
        fit_archive.set_visibility(False)
        fit_error = error_label()
        with ui.row().classes("gap-2"):
            ui.button("Add peak", icon="add", on_click=lambda: (add_peak(), save_peaks())).props("flat")
            fit_view.run_button("Fit peaks", on_click=fit).props("icon=show_chart")
        fit_view.place_console()
    fit_card.set_visibility(False)

    with theme.panel_card().classes("vmi-pes-julia"):
        theme.panel_header("Peak uncertainties", view=uncertainty_view)
        ui.label("FWHM integration includes overlapping signal. Simultaneous fitting uses shot data.").classes("vmi-caption")
        archive_input = form_field(error_fields, ARCHIVE,
                                   path_input("Saved fit results (.json)", browse="file", filters=[".json"]))
        ui.label("Leave blank to use the current fit. Select a file to use all peaks saved in it.").classes("vmi-caption")
        ui.label("Uncertainties and block-length diagnostics use the selected pBASEX basis. "
                 "The fit supplies the integration windows, inversion settings, and detector quadrants.") \
            .classes("vmi-caption")
        fit_quadrants_label = ui.label().classes("vmi-caption")
        archive_input.on_value_change(show_fit_quadrants)
        show_fit_quadrants()
        mode = form_field(error_fields, "mode", ui.select(
            MODES, value="counts", label="Uncertainty input").props("outlined dense").classes("w-full"))
        error_fields.update(joint_fields(OPERATION))
        method = error_fields["method"]
        method.on_value_change(lambda e: mode.set_value("shots") if e.value == "joint" else None)
        mode.on_value_change(lambda e: method.set_value("window") if e.value == "counts" else None)
        if method.value == "joint":
            mode.set_value("shots")
        with ui.column().classes("w-full").bind_visibility_from(mode, "value", lambda value: value == "shots"):
            form_field(error_fields, "shots", path_input("Matching shot-resolved checkpoint (.h5)",
                       str(target / "localizations_circularized.h5"), browse="file", filters=list(HDF5_SUFFIXES)))
            with field_grid():
                for key, label, value in (
                    ("replicates", "Replicates", DEFAULT_REPLICATES), ("confidence", "Confidence level", DEFAULT_CONFIDENCE),
                    ("block_length", "Block length (shots)", 1), ("seed", "Random seed", DEFAULT_SEED),
                ):
                    form_field(error_fields, key, num_input(label, value, step="any" if key == "confidence" else 1))
                form_field(error_fields, "window_batch", num_input("Windows per batch", DEFAULT_WINDOW_BATCH, step=1)) \
                    .bind_visibility_from(method, "value", lambda v: v == "window")
                if ask_agent:
                    block_view = JobView(jobs, job_name=BLOCK_JOB_NAME,
                                         results_builder=lambda job: _show_block_diagnostics(jobs, job, apply_block_length))
                    with ui.row().classes("w-full min-w-0 items-center gap-3"):
                        block_view.run_button("Ask Agent about block length", on_click=request_block_length) \
                            .props("icon=smart_toy")
                        block_view.place_status()
            if ask_agent:
                block_review = ui.column().classes("w-full gap-2")
                block_view.place_console("Block-length diagnostic")
        uncertainty_error = error_label()
        with action_bar(uncertainty_view, "Calculate peak uncertainties", on_click=calculate_errors):
            pass
        uncertainty_view.place_console()

    with console:
        spectrum_view.place_console()
    if spectrum_view.job is None:
        latest(spectrum_view, lambda job: job.status == "done")
