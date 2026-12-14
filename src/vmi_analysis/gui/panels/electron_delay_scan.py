"""Build an electron histogram and fit a spectrum at each delay."""

import csv
from functools import partial
import json
from math import isclose, isfinite
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from nicegui import ui
import numpy as np
import plotly.graph_objects as go
from pybaselines import Baseline

from vmi_analysis.centroiding.options import (ABEL_CENTER_KEYS, QUADRANT_KEYS,
                                               RECOVERY_OUTPUT_SUBDIR, central_recovery, validate_abel_center)
from vmi_analysis.centroiding.plot_data import RAW_IMAGE, SPECTRUM_CSV, SUMMARY_DATA
from vmi_analysis.gmd.build_gmd_map import validate_h5_pattern
from vmi_analysis.imaging.abel_methods import ABEL_METHODS, QUADRANT_ORDER, parse_quadrants, quadrant_transform_options
from vmi_analysis.ion_pipeline import MM_PER_PS
from vmi_analysis.pes import integrate_spectral_bins
from vmi_analysis.pes_julia import HDF5_SUFFIXES, analysis_options, input_file, julia_executable, pbasex_repo_path
from vmi_analysis.pes_julia_fit import load_spectrum

from .. import shared, theme
from ..agent_panels import number
from ..centroid_plots import (SERIES_COLORS, SPECTRUM_PLOT_HEIGHT, SPECTRUM_X_DOMAIN, SUMMARY_PLOT_MARGINS,
                              _heatmap, _image_axes, _style, linear_axis_limits, plot_options, style_delay_scan_fonts)
from ..jobs import Job, ResourceBusyError, Stage, TERMINAL
from ..plot_deck import capture_plot, powerpoint_button
from ..settings import centroid_settings
from .abel_quadrants import abel_quadrant_fields
from .centroid import (centroid_job, centroid_result_label, scan_centroid_backend_field, scan_centroid_metadata,
                       set_scan_centroid_destination)
from .common import (JobView, action_bar, bind_plot_range, field_grid, file_url, num_input, path_input, persist,
                     plot_range_fields, relayout_axis)
from .ion_delay_scan import positive_gmd2
from .ion_pipeline import bind_delay_controls, delay_axis_layout, delay_range_fields, resizable_delay_plot


JOB_NAME = "Electron Delay Scan"
RUN_PREFIX = "electron-delay-scan-"
SCAN_SETTINGS = "electron-delay-scan.json"
INVERSION_BACKENDS = {"pyabel": "PyAbel", "pbasex": "Julia pBASEX"}
PBASEX_SPECTRUM = "pbasex-spectrum.csv"
DELAY_FOLDER = re.compile(r"^(?:Tr)?(\d+(?:[p.]\d+)?)(?:_\d+)?(?:_?(?:e|ele|electron))?$", re.IGNORECASE)
GMD2_MATCH_TOLERANCE_MM = 0.0001
HISTOGRAM_PREVIEW_BINS = 200
ENERGY_EDGES = (0, 15, 22, 28)
YIELD_SCENARIOS = {
    "raw": "Raw spectrum",
    "endpoint": "Endpoint baseline on 22–28 eV",
    "asls_upper": "AsLS baseline on 22–28 eV",
    "asls_both": "AsLS baseline on both windows",
}


def electron_positions(root):
    return sorted(
        (float(match[1].replace("p", ".").replace("P", ".")), path.name, shared.checked_path(path))
        for path in root.iterdir() if path.is_dir() and (match := DELAY_FOLDER.fullmatch(path.name))
    )


def electron_scan_job(source, output_parent, box_size, gradient, alpha, *, center=None, rotation=None,
                      delay_limit=0, abel_method="hansenlaw", daun_nonnegative=False,
                      quadrants=QUADRANT_ORDER, symmetry_axis="none", backend="pyabel",
                      basis=None, repo=None, regularization=0, centroid_backend="picasso"):
    validate_abel_center(center)
    quadrant_list = ",".join(quadrants)
    if backend not in INVERSION_BACKENDS:
        raise ValueError("Choose a supported electron inversion backend.")
    pyabel = backend == "pyabel"
    if pyabel:
        abel_options = quadrant_transform_options(quadrant_list, symmetry_axis)
        if abel_method not in ABEL_METHODS:
            raise ValueError("Choose a supported Abel method.")
        if daun_nonnegative and abel_method != "daun":
            raise ValueError("Nonnegative regularization is available only for Daun.")
    else:
        if not shared.julia_backend_available("pbasex"):
            raise ValueError("Julia pBASEX requires a server-managed checkout in shared mode.")
        parse_quadrants(quadrant_list)
        if not basis:
            raise ValueError("Choose a pBASEX basis.")
        basis = input_file(shared.checked_path(basis), HDF5_SUFFIXES, "pBASEX basis")
        if managed := shared.managed_checkout("pbasex"):
            repo = managed
        else:
            if not repo:
                raise ValueError("Choose the PBASEX-Julia checkout.")
            repo = pbasex_repo_path(shared.checked_path(repo))
            julia_executable()
    delay_limit = number(0 if delay_limit is None else delay_limit)
    if delay_limit < 0 or delay_limit != int(delay_limit):
        raise ValueError("Enter a nonnegative whole number for the delay subfolder limit.")
    source = shared.checked_path(source)
    requested_source = source
    if not source.is_dir():
        raise ValueError("Choose an existing electron delay-scan root.")
    points = electron_positions(source)
    if not points:
        companions = []
        for suffix in ("e", "ele"):
            candidate = source.with_name(source.name + suffix)
            try:
                candidate = shared.checked_path(candidate)
            except shared.WorkspaceDenied:
                continue
            if candidate.is_dir():
                if positions := electron_positions(candidate):
                    companions.append((candidate, positions))
        if len(companions) != 1:
            raise ValueError("Choose a root with one electron subfolder per delay, such as 186p025e.")
        source, points = companions[0]
    snapshot = centroid_settings()
    vmi = snapshot["vmi_picasso"]
    detection = scan_centroid_metadata(vmi, centroid_backend)
    pattern = vmi["h5_pattern"]
    validate_h5_pattern(pattern)
    vmi["processing"]["tuning_only"] = False
    vmi["histogram"]["enable_abel"] = pyabel
    if pyabel:
        histogram = vmi["histogram"]
        histogram.update(symmetry_axis=symmetry_axis, abel_brightest=center is None)
        histogram.update(zip(ABEL_CENTER_KEYS, center if center is not None else (None, None), strict=True))
        histogram.update(zip(QUADRANT_KEYS, abel_options["use_quadrants"], strict=True))
    if rotation is not None:
        vmi["histogram"]["abel_rotation_deg"] = rotation
    vmi["energy_calibration"]["alpha"] = alpha
    if centroid_backend == "picasso":
        vmi.update(box_size=box_size, min_net_gradient=gradient)
    angle = vmi["histogram"]["abel_rotation_deg"]
    if not pyabel:
        # This panel calibrates per histogram pixel squared, so use unit resolution in the fit.
        julia_options = analysis_options(
            "counts", alpha=alpha, rotation=angle % 360, regularization=regularization, quadrants=quadrant_list,
            center_x=None if center is None else center[0] + 1,
            center_y=None if center is None else center[1] + 1,
        )

    axis_options = {
        axis: linear_axis_limits(*(None if value == -1 else value for value in
                                   (vmi["spectrum_plot"][f"{axis}_min"], vmi["spectrum_plot"][f"{axis}_max"])))
        for axis in ("x", "y")
    }
    job = Job(JOB_NAME, stages=[])
    output_parent = shared.checked_path(output_parent, write=True)
    output = output_parent / f"{RUN_PREFIX}{job.id}"
    cache = output_parent / "electron-delay-checkpoints" / source.name
    if not pyabel:
        job.reads.extend(map(str, (basis, repo)))
        job.writes.append(str(output))
    checkpoint_stem = Path(vmi["checkpoint_file"]).stem
    # Standard RAW files and the delay-prefixed RAW names both belong to the neutral default.
    if pattern == "RAW-*.h5" and not any(any(path.glob(pattern)) for _, _, path in points):
        pattern = "ODL-*-RAW-*.h5"
        vmi["h5_pattern"] = pattern

    results = []
    for delay, name, path in points[:int(delay_limit) or None]:
        delay_folder = output / name
        destination = delay_folder / RECOVERY_OUTPUT_SUBDIR if central_recovery(vmi) else delay_folder
        spectrum = destination / (SPECTRUM_CSV if pyabel else PBASEX_SPECTRUM)
        has_input = any(file.is_file() for file in path.glob(pattern))
        if has_input:
            set_scan_centroid_destination(vmi, path, delay_folder, checkpoint_stem)
            child = centroid_job(snapshot)
            checkpoint_dir = shared.checked_path(cache / name, write=True)
            child.cmd.extend(["--checkpoint-cache", str(checkpoint_dir)])
            if pyabel:
                child.cmd.extend(["--abel-method", abel_method])
                if daun_nonnegative:
                    child.cmd.append("--daun-nonnegative")
            job.stages.append(Stage(f"{delay:g} mm · {name}", child.cmd, child.cwd, continue_on_error=True))
            if not pyabel:
                cmd = [sys.executable, "-m", "vmi_analysis.pes_julia", "counts", str(destination / RAW_IMAGE),
                       str(basis), "--pbasex-repo", str(repo), "--spectrum-only", "--output", str(spectrum)]
                for key, value in julia_options.items():
                    if key != "windows" and value is not None:
                        cmd.extend(("--" + key.replace("_", "-"), str(value)))
                if center is None:
                    cmd.append("--brightest-center")
                job.stages.append(Stage(f"{delay:g} mm · Julia pBASEX", cmd, child.cwd, continue_on_error=True))
        results.append((delay, name, str(spectrum), has_input))
    if not job.stages:
        raise ValueError(f"No electron files match the Centroiding HDF5 pattern {pattern!r} in {source}.")
    job.extra.update(source=str(source), requested_source=str(requested_source), output=str(output),
                     results=results, alpha=alpha, axis_options=axis_options,
                     center=center, rotation=angle, checkpoint_dir=str(cache), backend=backend,
                     quadrants=list(quadrants))
    job.extra.update(detection)
    if pyabel:
        job.extra.update(abel_method=abel_method, daun_nonnegative=daun_nonnegative, symmetry_axis=symmetry_axis)
    else:
        job.extra.update(basis=str(basis), repo=str(repo), regularization=julia_options["regularization"])
        if shared.managed_checkout("pbasex"):
            job.extra["pbasex_runtime_id"] = shared.SERVER.julia.pbasex_id
    return job


def save_scan_settings(job):
    directory = Path(job.extra["output"])
    directory.mkdir(parents=True, exist_ok=True)
    settings = {key: value for key, value in job.extra.items() if key not in ("output", "results")}
    settings["positions"] = {name: has_input for _, name, _, has_input in job.extra["results"]}
    with TemporaryDirectory(dir=directory, prefix=".scan-settings-") as scratch:
        pending = Path(scratch) / SCAN_SETTINGS
        pending.write_text(json.dumps(settings, allow_nan=False), encoding="utf-8")
        pending.replace(directory / SCAN_SETTINGS)


def scan_file(directory, name):
    path = shared.checked_path(directory / name)
    if not path.is_relative_to(directory):
        raise ValueError(f"A saved scan file is outside {directory}.")
    return path


def read_saved_scan(directory):
    manifest = scan_file(directory, SCAN_SETTINGS)
    settings = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    if not isinstance(settings, dict):
        raise ValueError("The saved electron scan settings are invalid.")
    positions = settings.get("positions", {})
    if not isinstance(positions, dict):
        raise ValueError("The saved electron scan positions are invalid.")
    points = (sorted((float(match[1].lower().replace("p", ".")), name, scan_file(directory, name))
                     for name in positions if (match := DELAY_FOLDER.fullmatch(name)))
              if positions else electron_positions(directory))
    results = []
    found = False
    for delay, name, folder in points:
        if not folder.is_relative_to(directory):
            continue
        if settings.get("picasso_mode") == "central_recovery":
            recovery_folder = scan_file(folder, RECOVERY_OUTPUT_SUBDIR)
            if recovery_folder.is_dir():
                folder = recovery_folder
        julia = scan_file(folder, PBASEX_SPECTRUM)
        use_julia = settings.get("backend") == "pbasex" or ("backend" not in settings and julia.is_file())
        spectrum = julia if use_julia else scan_file(folder, SPECTRUM_CSV)
        available = spectrum.is_file() or scan_file(folder, RAW_IMAGE).is_file()
        found |= available
        if available or name in positions:
            results.append((delay, name, str(spectrum), positions.get(name, True)))
        if "alpha" not in settings:
            summary = scan_file(folder, SUMMARY_DATA)
            if summary.is_file():
                try:
                    with np.load(summary, allow_pickle=False) as saved:
                        metadata = json.loads(str(saved["metadata"]))
                    axes = {axis: linear_axis_limits(*(None if value == -1 else value for value in
                                      (metadata.get(f"{axis}_min", -1), metadata.get(f"{axis}_max", -1))))
                            for axis in ("x", "y")}
                    settings.update(alpha=metadata["alpha"], axis_options=axes)
                except (OSError, ValueError, TypeError, KeyError, AttributeError, BadZipFile):
                    continue
    if not found:
        raise ValueError(f"No saved histograms or spectra in {directory}.")
    return {**settings, "results": results, "saved_directory": str(directory)}


def find_saved_scan(directory, source=None):
    if not directory.is_dir():
        raise ValueError("Choose an existing output directory to view saved results.")
    if re.fullmatch(RUN_PREFIX + r"[0-9a-f]{8}", directory.name) or scan_file(directory, SCAN_SETTINGS).is_file():
        return read_saved_scan(directory)

    candidates = sorted((path for path in directory.glob(f"{RUN_PREFIX}*") if path.is_dir()
                         and not path.is_symlink()), key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
    legacy = None
    for path in candidates:
        try:
            settings = read_saved_scan(path)
            sources = [shared.checked_path(settings[key]) for key in ("source", "requested_source") if settings.get(key)]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if source is None or source in sources:
            return settings
        if not sources and legacy is None:
            legacy = settings
    if legacy is not None:
        return legacy
    raise ValueError("No saved electron scan matches this dataset in the output directory.")


def read_spectrum(path):
    if path.name == PBASEX_SPECTRUM:
        energy, intensity, _ = load_spectrum(path)
        return energy.tolist(), intensity.tolist()
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [float(row["energy"]) for row in rows], [float(row["intensity"]) for row in rows]


def histogram_figure(data):
    if not isinstance(data, np.ndarray) or data.ndim != 2 or not data.size or data.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty numeric 2D histogram.")
    ny, nx = data.shape
    # Sum detector bins so a long scan can show all previews without sending each full matrix.
    step = (max(data.shape) + HISTOGRAM_PREVIEW_BINS - 1) // HISTOGRAM_PREVIEW_BINS
    x, y = np.arange(0, nx, step), np.arange(0, ny, step)
    counts = np.add.reduceat(np.add.reduceat(data, y, axis=0), x, axis=1) if step > 1 else data
    trace = _heatmap(counts, logarithmic=True, colorbar={"thickness": 12, "len": .78})
    trace.x, trace.y = np.r_[x, nx] - .5, np.r_[y, ny] - .5
    title = "Raw electron histogram (log)"
    if step > 1:
        title += f"<br><sup>Up to {step} × {step} detector bins per display bin</sup>"
    fig = _style(go.Figure(trace), title)
    _image_axes(fig, data)
    fig.update_layout(height=SPECTRUM_PLOT_HEIGHT + 80, margin=dict(l=65, r=75, t=60, b=60))
    return style_delay_scan_fonts(fig)


def spectrum_figure(samples, calibrated, axis_options, *, asls=None):
    energy, intensity = samples
    fig = go.Figure(go.Scatter(x=energy, y=intensity, mode="lines",
                               hovertemplate="%{x:.6g}<br>Intensity %{y:.6g}<extra></extra>"))
    _style(fig, "")
    margins = dict(SUMMARY_PLOT_MARGINS, t=20)
    fig.update_layout(height=SPECTRUM_PLOT_HEIGHT + margins["t"] + margins["b"], margin=margins)
    x_label = {True: "Kinetic energy (eV)", False: "Squared radius (pixel²)", None: "Spectrum coordinate"}
    fig.update_xaxes(title_text=x_label[calibrated],
                     domain=SPECTRUM_X_DOMAIN,
                     **axis_options["x"])
    fig.update_yaxes(title_text="Intensity", **axis_options["y"])
    if calibrated:
        fig.update_layout(uirevision="electron-spectrum", legend=dict(x=1, xanchor="right", y=1, yanchor="top"))
        if asls is not None:
            fig.add_scatter(x=energy, y=asls.tolist(), name="AsLS baseline", visible=False,
                            mode="lines", line=dict(color="#a21caf"))
        if (endpoints := endpoint_baseline(energy, intensity)) is not None:
            fig.add_scatter(x=ENERGY_EDGES[2:], y=endpoints, name="Endpoint baseline", visible=False,
                            mode="lines", line=dict(color="#b45309", dash="dash"))
        for (left, right), color in zip((ENERGY_EDGES[:2], ENERGY_EDGES[2:]), SERIES_COLORS):
            fig.add_vrect(x0=left, x1=right, fillcolor=color, opacity=0.12, line_width=0,
                          layer="below", visible=False)
        fig.data[0].showlegend = False
    return style_delay_scan_fonts(fig)


def spectrum_axis_controls(axis_options, calibrated):
    fields = {}
    with ui.column().classes("w-full gap-2") as controls:
        theme.form_section("Shared spectrum axes")
        with field_grid(4):
            for axis in ("x", "y"):
                options = axis_options[axis]
                automatic = options.get("autorangeoptions", {})
                low, high = options.get("range") or (automatic.get("minallowed"), automatic.get("maxallowed"))
                unit = {True: " (eV)", False: " (pixel²)", None: ""}[calibrated]
                suffix = unit if axis == "x" else ""
                fields[axis] = [
                    num_input(f"All spectra {axis.upper()} {bound}{suffix}", value, step="any")
                    .props('placeholder="Auto"')
                    for bound, value in (("min", low), ("max", high))
                ]
        ui.label("Per-spectrum Y limits override shared limits. Leave them blank to inherit."
                 ).classes("vmi-caption")
        warning = ui.label("Enter finite axis limits with each min below its max."
                           ).classes("vmi-caption text-negative").props("role=status")
        warning.set_visibility(False)

    def validate_axes():
        try:
            for minimum, maximum in fields.values():
                linear_axis_limits(minimum.value, maximum.value)
        except ValueError:
            warning.set_visibility(True)
        else:
            warning.set_visibility(False)

    for bounds in fields.values():
        for control in bounds:
            control.on_value_change(validate_axes)
    return controls, fields


def spectrum_plot(samples, calibrated, axis_options, shared_fields, *, histogram=None, asls=None, overlays=None):
    with field_grid():
        y_fields = [num_input(f"Y {bound}", None, step="any").props('placeholder="Shared limit"')
                    for bound in ("min", "max")]
    warning = ui.label("This spectrum’s Y min must be below its Y max."
                       ).classes("vmi-caption text-negative").props("role=status")
    warning.set_visibility(False)
    figure = spectrum_figure(samples, calibrated, axis_options, asls=asls)
    histogram_chart = None
    with ui.element("div").classes("vmi-electron-delay-row" if histogram is not None else "w-full"):
        if histogram is not None:
            histogram_chart = ui.plotly(plot_options(histogram)).classes("w-full")
            figure.update_xaxes(domain=(0, 1))
            figure.update_layout(margin_r=25)
        chart = ui.plotly(plot_options(figure)).classes("w-full")
    if overlays is not None:
        def toggle_overlays(event):
            visible = event.value
            for trace in chart.figure["data"][1:]:
                trace["visible"] = visible
            layout = chart.figure["layout"]
            for shape in layout["shapes"]:
                shape["visible"] = visible
            layout["showlegend"] = visible
            chart.update()

        overlays.on_value_change(toggle_overlays)

    def update_x():
        try:
            relayout_axis(chart, "xaxis", *(field.value for field in shared_fields["x"]))
        except ValueError:
            # The shared controls display the validation message.
            return

    def update_y():
        low, high = (individual.value if individual.value is not None else shared_field.value
                     for individual, shared_field in zip(y_fields, shared_fields["y"], strict=True))
        try:
            relayout_axis(chart, "yaxis", low, high)
        except ValueError:
            warning.set_visibility(True)
        else:
            warning.set_visibility(False)

    for field in shared_fields["x"]:
        field.on_value_change(update_x)
    for field in (*shared_fields["y"], *y_fields):
        field.on_value_change(update_y)
    return histogram_chart, chart


async def _capture_delay_plots(histogram, spectrum):
    return await capture_plot(histogram, width=510), await capture_plot(spectrum, width=780)


def fit_asls_baseline(intensity):
    intensity = np.asarray(intensity, dtype=float)
    if intensity.size < 3 or not np.isfinite(intensity).all() or (peak := intensity.max()) <= 0:
        return None
    baseline, _ = Baseline().asls(intensity / peak, lam=100, p=0.001, max_iter=50, tol=0.001, diff_order=2)
    return baseline * peak


def endpoint_baseline(energy, intensity):
    left, right = ENERGY_EDGES[2:]
    if len(energy) < 2 or energy[0] > left or energy[-1] < right:
        return None
    endpoints = np.interp((left, right), energy, intensity)
    return endpoints.tolist() if np.isfinite(endpoints).all() else None


def window_areas(energy, intensity):
    try:
        low_area, _, high_area = integrate_spectral_bins(energy, intensity, ENERGY_EDGES)
    except ValueError:
        return None, None
    low = float(low_area) if isfinite(low_area) and energy[-1] >= ENERGY_EDGES[1] else None
    high = (float(high_area) if isfinite(high_area)
            and energy[0] <= ENERGY_EDGES[2] and energy[-1] >= ENERGY_EDGES[3] else None)
    return low, high


def yield_pair(low, high):
    ratio = high / low if high is not None and low is not None and low > 0 else None
    if ratio is not None and not isfinite(ratio):
        ratio = None
    return low, high, ratio


def electron_window_yields(energy, intensity, *, asls=None):
    low, high = window_areas(energy, intensity)
    endpoint_high = None
    if high is not None and (endpoints := endpoint_baseline(energy, intensity)) is not None:
        endpoint_high = high - (ENERGY_EDGES[3] - ENERGY_EDGES[2]) * sum(endpoints) / 2
    asls_low, asls_high = (None, None) if asls is None else window_areas(
        energy, np.maximum(np.asarray(intensity) - asls, 0))
    return {
        "raw": yield_pair(low, high),
        "endpoint": yield_pair(low, endpoint_high),
        "asls_upper": yield_pair(low, asls_high),
        "asls_both": yield_pair(asls_low, asls_high),
    }


def match_ion_gmd2(path, delays):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"delay_mm", "mean_gmd2_na"}.issubset(reader.fieldnames or ()):
            raise ValueError("Select an ion-delay-energy.csv file with delay_mm and mean_gmd2_na columns.")
        ion_points = []
        for row in reader:
            try:
                position = float(row["delay_mm"])
            except (TypeError, ValueError):
                continue
            if isfinite(position):
                ion_points.append((position, positive_gmd2(row["mean_gmd2_na"])))

    matches = {}
    for delay in delays:
        nearby = [mean for position, mean in ion_points
                  if isclose(delay, position, rel_tol=0, abs_tol=GMD2_MATCH_TOLERANCE_MM)]
        if len(nearby) == 1 and nearby[0] is not None:
            matches[delay] = nearby[0]
    return matches


def electron_yield_figure(points, *, ratio=False, gmd2_by_delay=None, scenario="endpoint"):
    delays, folders, low, high, ratios = zip(*sorted(points, key=lambda point: point[:2]))
    fig = go.Figure()
    low_label = "0–15 eV above baseline" if scenario == "asls_both" else "0–15 eV"
    high_label = "22–28 eV" if scenario == "raw" else "22–28 eV above baseline"
    series = (("22–28 eV / 0–15 eV", ratios),) if ratio else ((low_label, low), (high_label, high))
    units = "" if ratio else " (arb. units)"
    customdata = [[name, delay / MM_PER_PS] for name, delay in zip(folders, delays, strict=True)]
    hover = "%{customdata[0]}<br>%{x:.6g} mm · %{customdata[1]:.6g} ps<br>%{y:.6g}"
    means = None
    if not ratio and gmd2_by_delay is not None:
        units = " (arb. units/nA)"
        means = [gmd2_by_delay.get(delay) for delay in delays]
        for data, mean in zip(customdata, means, strict=True):
            data.append(mean)
        hover += " per nA<br>Ion mean GMD2 %{customdata[2]:.6g} nA"
    for index, (label, values) in enumerate(series):
        color = SERIES_COLORS[index]
        yaxis = "y" if index == 0 else "y2"
        if means is not None:
            values = [value / mean if value is not None and mean is not None else None
                      for value, mean in zip(values, means, strict=True)]
        fig.add_scatter(
            x=delays, y=values, yaxis=yaxis, mode="lines+markers", connectgaps=False, name=label,
            line=dict(color=color, dash="solid" if index == 0 else "dash"),
            customdata=customdata, hovertemplate=hover + "<extra>%{fullData.name}</extra>",
        )
        axis = dict(title=dict(text=label + units, font=dict(color=color)),
                    tickfont=dict(color=color), automargin=True)
        if index == 0:
            fig.update_layout(yaxis=axis)
        else:
            fig.update_layout(yaxis2=dict(**axis, overlaying="y", side="right", anchor="x", showgrid=False))
    fig.add_scatter(x=[None], y=[None], xaxis="x2", showlegend=False, hoverinfo="skip")
    _style(fig, "")
    fig.update_layout(margin=dict(l=96, r=96, t=75, b=66), **delay_axis_layout(delays))
    return style_delay_scan_fonts(fig)


def show_electron_yields(scenarios, calibrated):
    theme.form_section("Integrated electron yields")
    if not calibrated:
        ui.label("Supply α to calculate yields in the 0–15 eV and 22–28 eV windows.").classes("vmi-caption")
        return []
    if not any(low is not None or high is not None for _, _, low, high, _ in scenarios["raw"]):
        ui.label("No spectra cover the energy windows.").classes("vmi-caption")
        return []
    ui.label("Endpoint subtraction uses the line between 22 and 28 eV. AsLS uses λ = 100 and p = 0.001. "
             "Negative AsLS residuals are clipped to zero. Delay time is referenced to 0 mm.").classes("vmi-caption")

    gmd2 = {}
    delays = {delay for delay, _, low, high, _ in scenarios["raw"] if low is not None or high is not None}
    yield_charts = {}

    def update_yields():
        means = gmd2 if normalize.value else None
        for scenario, chart in yield_charts.items():
            figure = electron_yield_figure(scenarios[scenario], gmd2_by_delay=means, scenario=scenario)
            layout = chart.figure["layout"]
            figure.update_layout(xaxis=layout["xaxis"], xaxis2=layout["xaxis2"], height=None, autosize=True)
            for axis in ("yaxis", "yaxis2"):
                figure.layout[axis].update({key: layout[axis][key] for key in ("range", "autorange", "autorangeoptions")
                                            if key in layout[axis]})
            chart.update_figure(plot_options(figure))

    def load_gmd2():
        nonlocal gmd2
        gmd2 = {}
        message = source_hint
        if filename := ion_csv.value.strip():
            try:
                gmd2 = match_ion_gmd2(shared.checked_path(filename), delays)
                message = f"Matched positive ion GMD2 at {len(gmd2)} of {len(delays)} electron yield positions."
            except (OSError, ValueError) as exc:
                message = str(exc)
        status.set_text(message)
        normalize.set_enabled(bool(gmd2))
        if normalize.value:
            if gmd2:
                update_yields()
            else:
                normalize.value = False

    ion_csv = path_input("Ion Delay Scan GMD2 CSV", browse="file", filters=[".csv"]).props("debounce=350")
    normalize = ui.checkbox("Normalize by mean GMD2", on_change=update_yields)
    normalize.disable()
    source_hint = "Choose the ion-delay-energy.csv from the corresponding ion scan."
    status = ui.label(source_hint).classes("vmi-caption").props("role=status")
    ui.label("Uses the ion scan’s mean GMD2 at matching positions. Unmatched positions appear as gaps. "
             "The common divisor cancels in the yield ratio.").classes("vmi-caption") \
        .bind_visibility_from(normalize, "value")
    ion_csv.on_value_change(load_gmd2)

    def delay_chart(figure, *, ratio=False):
        x_fields = delay_range_fields()
        left_fields = plot_range_fields("Y" if ratio else "0–15 eV Y")
        right_fields = None if ratio else plot_range_fields("22–28 eV Y")
        chart = resizable_delay_plot(figure)
        bind_delay_controls(chart, 0, x_fields)
        bind_plot_range(chart, "yaxis", left_fields)
        if right_fields is not None:
            bind_plot_range(chart, "yaxis2", right_fields)
        return chart

    slides = []
    for scenario, label in YIELD_SCENARIOS.items():
        points = scenarios[scenario]
        with theme.panel_card():
            theme.form_section(label)
            yield_charts[scenario] = delay_chart(electron_yield_figure(points, scenario=scenario))
            slides.append((f"{label} · Electron yields", "", yield_charts[scenario]))
            theme.form_section("Yield ratio")
            if any(ratio is not None for _, _, _, _, ratio in points):
                ratio_chart = delay_chart(electron_yield_figure(points, ratio=True, scenario=scenario), ratio=True)
                slides.append((f"{label} · Yield ratio", "22–28 eV divided by 0–15 eV", ratio_chart))
            else:
                ui.label("The ratio needs both yields and a positive 0–15 eV yield.").classes("vmi-caption")
    return slides


def show_results(job):
    render_results(job.extra)


def render_results(settings):
    if directory := settings.get("saved_directory"):
        ui.label(f"Saved results · {directory}").classes("vmi-caption break-all")
    if source := settings.get("source"):
        ui.label(f"Electron scan · {source}").classes("vmi-caption")
    if "rotation" in settings:
        center = settings["center"]
        origin = f"X = {center[0]:g}, Y = {center[1]:g} px" if center else "brightest pixel per delay"
        ui.label(f"Abel center · {origin} · Rotation {settings['rotation']:g}° CCW").classes("vmi-caption")
    if "abel_method" in settings:
        method = ABEL_METHODS[settings["abel_method"]]
        if settings["daun_nonnegative"]:
            method += " (nonnegative)"
        ui.label(f"Abel method · {method}").classes("vmi-caption")
    elif settings.get("backend") == "pbasex":
        ui.label(f"Julia pBASEX · Regularization {settings['regularization']:g}").classes("vmi-caption")
    if "quadrants" in settings:
        selected = ", ".join(f"Q{index}" for index, name in enumerate(QUADRANT_ORDER)
                             if name in settings["quadrants"])
        symmetry = f" · Symmetry · {settings['symmetry_axis']}" if "symmetry_axis" in settings else ""
        ui.label(f"Abel quadrants · {selected}{symmetry}").classes("vmi-caption")
    if "checkpoint_dir" in settings:
        ui.label(f"Reusable checkpoints · {settings['checkpoint_dir']}").classes("vmi-caption")
    calibrated = settings["alpha"] is not None if "alpha" in settings else None
    axis_options = settings.get("axis_options", {"x": {}, "y": {}})
    slides = []
    dataset_name = Path(settings.get("source") or settings["saved_directory"]).name
    detection = centroid_result_label(settings)
    if detection:
        ui.label(f"Electron centroiding · {detection}").classes("vmi-caption")
    slide_context = f"{dataset_name} · {detection}" if detection else dataset_name
    with ui.row().classes("w-full items-center gap-2") as export_actions:
        powerpoint_button("electron-delay-scan", slides, dataset_name=dataset_name)
    summary = ui.column().classes("w-full gap-3")
    controls, shared_fields = spectrum_axis_controls(axis_options, calibrated)
    overlays = ui.checkbox("Show baselines and energy windows") if calibrated else None
    scenarios = {key: [] for key in YIELD_SCENARIOS}
    has_spectra = False
    for delay, name, filename, has_input in settings["results"]:
        windows = {}
        title = f"{delay:.12g} mm · {name}"
        with ui.column().classes("w-full gap-3"):
            theme.form_section(title)
            path = shared.checked_path(filename)
            has_spectrum = path.is_file()
            histogram_path = shared.checked_path(path.with_name(RAW_IMAGE))
            histogram = None
            if histogram_path.is_file():
                try:
                    histogram = histogram_figure(np.load(histogram_path, mmap_mode="r", allow_pickle=False))
                except (OSError, ValueError, EOFError):
                    ui.label("Could not read the saved raw histogram.").classes("vmi-caption")
            elif has_spectrum:
                ui.label("No raw histogram was saved for this delay.").classes("vmi-caption")
            if has_spectrum:
                url = file_url(path)
                ui.button("Spectrum CSV", icon="download",
                          on_click=lambda url=url, name=path.name: ui.download.from_url(url, filename=name)).props("flat")
                samples = read_spectrum(path)
                has_spectra = True
                baseline = fit_asls_baseline(samples[1]) if calibrated else None
                histogram_chart, chart = spectrum_plot(samples, calibrated, axis_options, shared_fields,
                                                       histogram=histogram, asls=baseline, overlays=overlays)
                if calibrated:
                    windows = electron_window_yields(*samples, asls=baseline)
                if histogram_chart is not None:
                    slides.append((title, f"{slide_context} · Raw histogram and photoelectron spectrum",
                                   partial(_capture_delay_plots, histogram_chart, chart)))
                else:
                    slides.append((title, f"{slide_context} · Photoelectron spectrum", chart))
            else:
                if histogram is not None:
                    histogram_chart = ui.plotly(plot_options(histogram)).classes("w-full vmi-electron-delay-histogram")
                    slides.append((title, f"{slide_context} · Raw electron histogram", histogram_chart))
                message = ("No spectrum was produced at this delay. See the console for the stage output."
                           if has_input else "No matching electron HDF5 files at this delay.")
                ui.label(message).classes("vmi-caption")
        for key, points in scenarios.items():
            points.append((delay, name, *windows.get(key, (None, None, None))))
    controls.set_visibility(has_spectra)
    export_actions.set_visibility(bool(slides))
    if overlays is not None:
        overlays.set_visibility(has_spectra)
    if has_spectra:
        with summary:
            slides[:0] = show_electron_yields(scenarios, calibrated)


def build(jobs):
    def save(field, key):
        return persist(field, f"electron_delay_scan.{key}")

    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Show the electron histogram and energy spectrum at each delay.", view=view)
    store = shared.settings_store()

    def submit():
        try:
            if not source.value.strip() or not output.value.strip():
                raise ValueError("Choose the electron scan root and an output directory.")
            center = (center_x.value, center_y.value)
            job = electron_scan_job(source.value.strip(), output.value.strip(), box_size.value, gradient.value,
                                    alpha.value, center=None if center == (None, None) else center,
                                    rotation=rotation.value, delay_limit=delay_limit.value,
                                    abel_method=method.value,
                                    daun_nonnegative=method.value == "daun" and nonnegative.value,
                                    quadrants=[name for name, field in quadrant_fields.items() if field.value],
                                    symmetry_axis=symmetry_axis.value, backend=backend.value,
                                    basis=basis.value.strip() if basis is not None else None,
                                    repo=repo.value.strip() if repo is not None else None,
                                    regularization=regularization.value if regularization is not None else 0,
                                    centroid_backend=centroid_backend.value)
            with jobs.write_access([job.extra["output"]]):
                save_scan_settings(job)
            view.attach(jobs.submit(job))
        except (OSError, ValueError, OverflowError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def show_saved():
        if view.job is not None and view.job.status not in TERMINAL:
            ui.notify("Wait for the current scan to finish before loading saved results.", type="info")
            return
        try:
            directory = output.value.strip()
            if not directory:
                raise ValueError("Choose an output directory to view saved results.")
            selected_source = shared.checked_path(source.value.strip()) if source.value.strip() else None
            settings = find_saved_scan(shared.checked_path(directory), selected_source)
            with jobs.preview_read_access([settings["saved_directory"]]):
                view.results.clear()
                with view.results:
                    render_results(settings)
        except (OSError, ValueError, KeyError, TypeError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    with theme.panel_card():
        theme.form_section("Electron delay scan")
        source = save(path_input("Dataset root (one electron subfolder per delay)", browse="dir"), "input")
        output = save(path_input("Output directory", str(Path(shared.workspace_root()) / "electron-delay-scan"),
                                 browse="dir"), "output")
        with field_grid():
            delay_limit = save(num_input("Delay subfolder limit (0 = all)", 0, min=0, step=1), "delay_limit")
            alpha = save(num_input("α (eV/pixel²; blank = uncalibrated)", 0.00071605727, step="any"), "alpha")
        theme.form_section("Electron centroiding")
        centroid_backend = scan_centroid_backend_field(save)
        with field_grid().bind_visibility_from(centroid_backend, "value", lambda value: value == "picasso"):
            box_size = save(num_input("Box size (odd)", 5, min=3, step=2), "box_size")
            gradient = save(num_input("Min net gradient", 300, step="any"), "min_net_gradient")
        theme.form_section("Abel inversion")
        choices = INVERSION_BACKENDS if shared.julia_backend_available("pbasex") else {"pyabel": "PyAbel"}
        backend = ui.select(choices, value="pyabel", label="Inversion backend").classes("w-full").props("outlined dense")
        if "pbasex" not in choices:
            backend.disable()
        else:
            save(backend, "backend")
        with field_grid().bind_visibility_from(backend, "value", lambda value: value == "pyabel"):
            method = save(ui.select(ABEL_METHODS, value="hansenlaw", label="Abel method")
                          .props("outlined dense"), "abel_method")
            nonnegative = save(ui.checkbox("Nonnegative reconstruction"), "daun_nonnegative")
            nonnegative.bind_visibility_from(method, "value", lambda value: value == "daun")
        basis = repo = regularization = None
        if "pbasex" in choices:
            with field_grid(3).bind_visibility_from(backend, "value", lambda value: value == "pbasex"):
                basis = save(path_input("pBASEX basis (.h5)", store.get("pes_julia.basis", ""),
                                        browse="file", filters=list(HDF5_SUFFIXES)), "pbasex_basis")
                if shared.SERVER:
                    ui.label("Uses the server-managed PBASEX-Julia checkout.").classes("vmi-caption")
                else:
                    sibling = Path(shared.workspace_root()).parent / "PBASEX-Julia"
                    repo = save(path_input("PBASEX-Julia checkout", store.get("pes_julia.pbasex_repo",
                                           str(sibling) if sibling.is_dir() else ""), browse="dir"), "pbasex_repo")
                regularization = save(num_input("pBASEX regularization", store.get("pes_julia.regularization", 0),
                                               min=0, step="any"), "pbasex_regularization")
        with field_grid(3):
            center_x = save(num_input("Abel center X (histogram px)", None, min=0, step="any"), "abel_center_x")
            center_y = save(num_input("Abel center Y (histogram px)", None, min=0, step="any"), "abel_center_y")
            rotation = save(num_input("Abel rotation (° CCW)", None, step="any"), "abel_rotation_deg")
        ui.label("Leave both center fields blank for the brightest pixel at each delay. "
                 "X is the zero-based column and Y is the zero-based row. "
                 "Leave rotation blank to use the Centroiding angle."
                 ).classes("vmi-caption")
        ui.label("Julia pBASEX uses whole-pixel centers and rotations in multiples of 90°.").classes("vmi-caption") \
            .bind_visibility_from(backend, "value", lambda value: value == "pbasex")
        quadrant_fields, symmetry_axis = abel_quadrant_fields(save, backend=backend)
        with action_bar(view, "Run electron delay scan", on_click=submit):
            ui.button("View saved results", icon="insights", on_click=show_saved).props("flat color=secondary")
        ui.label("Use the same output directory to reuse matching centroid checkpoints."
                 ).classes("vmi-caption")
    view.place_console()
