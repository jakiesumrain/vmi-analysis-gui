"""Workbench panel for a gated ion momentum delay scan."""

import csv
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from nicegui import ui

from vmi_analysis.ion_delay_scan import (
    COLUMNS, CSV_NAME, DEFAULT_MOMENTUM_SLOPE, ENERGY_LABEL, GMD2_LABEL, REUSED_OUTPUT_PREFIX, RUN_NAME,
    SELECTED_GMD2_COLUMN, energy_ev_from_proxy, source_results_dir, validate,
)
from vmi_analysis.ion_momenta import DEFAULT_MM_PER_PIXEL
from vmi_analysis.ion_pipeline import CSV_NAME as YIELD_CSV
from vmi_analysis.ion_pipeline import MM_PER_PS, positions

from .. import shared, theme
from ..agent_panels import boolean, number
from ..centroid_plots import (COLORMAPS, DELAY_SCAN_TICK_SIZE, DELAY_SCAN_TITLE_SIZE,
                              _compact_values, _style, plot_options, style_delay_scan_fonts)
from ..jobs import TERMINAL, Job
from ..plot_deck import powerpoint_button
from .common import (JobView, action_bar, field_grid, file_url, num_input,
                     open_folder_button, path_input, persist, zoomable_image)
from .ion_pipeline import (FIT_SOURCES, _capture_progress, _pipeline_settings, bind_delay_controls,
                           delay_axis_layout, delay_range_fields, peak_yield_plot, resizable_delay_plot)
from .ion_pipeline_options import integer, luna_settings, options_form


JOB_NAME = "Ion Delay Scan"
SETTINGS_KEY = "ion_delay_scan"
LEGACY_ENERGY_COLUMN = "mean_energy_proxy"
YIELD_PEAKS = (
    {"name": "Xe+", "low": 9400, "high": 10500, "center": 9900},
    {"name": "Xe2+", "low": 8450, "high": 9100, "center": 8720},
)
FIELDS = (
    ("tof_low", "TOF minimum (ns)", None),
    ("tof_high", "TOF maximum (ns)", None),
    ("mass_u", "Ion mass (u)", None),
    ("center_x", "Detector center X (px)", None),
    ("center_y", "Detector center Y (px)", None),
    ("mm_per_pixel", "Detector scale (mm/px)", DEFAULT_MM_PER_PIXEL),
    ("momentum_slope", "Momentum slope (a.u./mm)", DEFAULT_MOMENTUM_SLOPE),
    ("zero_mm", "Position at zero delay (mm)", 0),
)


def capture_scan_output(job, line):
    if line.startswith(REUSED_OUTPUT_PREFIX):
        run_name = line.removeprefix(REUSED_OUTPUT_PREFIX)
        if RUN_NAME.fullmatch(run_name):
            job.extra["output"] = str(Path(job.extra["output"]).with_name(run_name))
            job.extra["reused"] = True
            job.progress = 1.0
    return _capture_progress(job, line)


def scan_job(source, parent, values):
    source = shared.checked_path(source)
    parent = shared.checked_path(parent, write=True)
    if not source.is_dir() or (parent.exists() and not parent.is_dir()):
        raise ValueError("Choose an existing delay-scan root and a valid output directory.")
    inputs = [shared.checked_path(path) for _, path in positions(source)]
    if not inputs:
        raise ValueError("No delay-position folders were found.")
    options = luna_settings(values)
    options.update({key: number(values.get(key, default)) for key, _, default in FIELDS})
    options.update(workers=integer(values.get("workers", 1), "parallel delay positions"),
                   keep_dumps=boolean(values.get("keep_dumps", False)))
    validate(options)
    if values.get("yield_enabled"):
        peak_options = {key: values[f"yield_{key}"] for key in
                        ("gate_gmd", "gmd_min", "gmd_max", "gmd_shift", "fit_tof", "fit_bins", "window_sigma")}
        peak_options["peaks"] = [
            {key: values[f"yield_peak{index}_{key}"] for key in peak}
            for index, peak in enumerate(YIELD_PEAKS)
        ]
        options["peak_yields"] = _pipeline_settings(options | peak_options, fallback=False)
    job = Job(JOB_NAME, cwd=str(shared.workspace_root()))
    group = source_results_dir(parent, source)
    output = shared.checked_path(group / f"run-{job.id}", write=True)
    if output.parent != group:
        raise ValueError("The source results folder must be inside the chosen output directory.")
    job.cmd = [sys.executable, "-m", "vmi_analysis.ion_delay_scan", "--input", str(source),
               "--output-dir", str(output), "--settings", json.dumps(options, allow_nan=False), "--reuse-saved"]
    job.reads = [str(path) for path in inputs]
    job.extra.update(output=str(output),
                     panel_form=dict(options, input=str(source), output=str(parent), dataset_name=source.name))
    job.consume_output = capture_scan_output
    return job


def positive_gmd2(value):
    try:
        mean = float(value)
    except (TypeError, ValueError):
        return None
    return mean if isfinite(mean) and mean > 0 else None


def scan_figure(rows, zero_mm, *, gmd2=False, normalize_by_gmd2=False):
    positions_mm = [float(row["delay_mm"]) for row in rows]
    column, label = ("mean_gmd2_na", GMD2_LABEL) if gmd2 else ("mean_energy_ev", ENERGY_LABEL)
    values = [float(row[column]) if row.get(column) not in ("", None) else None for row in rows]
    customdata = [[row["folder"], float(row["delay_ps"]), row.get("count")] for row in rows]
    hover = "%{customdata[0]}<br>%{x:.6g} mm · %{customdata[1]:.6g} ps"
    empty_message = "No gated momentum measurements"
    if gmd2:
        hover += "<br>Mean GMD2 %{y:.6g} nA"
        empty_message = "No finite GMD2 readings"
    elif normalize_by_gmd2:
        label = "Estimated mean kinetic energy / GMD2 (eV/nA)"
        means = [positive_gmd2(row.get("mean_gmd2_na")) for row in rows]
        values = [value / mean if value is not None and mean is not None else None
                  for value, mean in zip(values, means, strict=True)]
        for data, mean in zip(customdata, means, strict=True):
            data.append(mean)
        hover += "<br>%{y:.6g} eV/nA<br>Mean GMD2 %{customdata[3]:.6g} nA<br>N = %{customdata[2]}"
        empty_message = "No energy measurements with a positive mean GMD2"
    else:
        hover += "<br>Estimated mean kinetic energy %{y:.6g} eV<br>N = %{customdata[2]}"
    figure = go.Figure(go.Scatter(
        x=positions_mm, y=values, mode="lines+markers", connectgaps=False,
        customdata=customdata, hovertemplate=hover + "<extra></extra>",
    ))
    figure.add_scatter(x=[None], y=[None], xaxis="x2", hoverinfo="skip", showlegend=False)
    _style(figure, "")
    figure.update_layout(
        height=460, margin=dict(l=75, r=30, t=70, b=65),
        yaxis=dict(title_text=label, automargin=True),
        **delay_axis_layout(positions_mm, zero_mm=zero_mm),
    )
    if all(value is None for value in values):
        figure.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                              text=empty_message)
    return style_delay_scan_fonts(figure)


def scan_plot(rows, *, zero_mm=None, gmd2=False):
    if zero_mm is None:
        zero_mm = float(rows[0]["delay_mm"]) - float(rows[0]["delay_ps"]) * MM_PER_PS

    def update():
        figure = scan_figure(rows, zero_mm, normalize_by_gmd2=normalize.value)
        layout = chart.figure["layout"]
        figure.update_layout(xaxis=layout["xaxis"], xaxis2=layout["xaxis2"], height=None, autosize=True)
        chart.update_figure(plot_options(figure))

    if not gmd2:
        can_normalize = any(row.get("mean_energy_ev") not in ("", None) and positive_gmd2(row.get("mean_gmd2_na"))
                            for row in rows)
        normalize = ui.checkbox("Normalize by mean GMD2", on_change=update)
        normalize.set_enabled(can_normalize)
        if can_normalize:
            ui.label("Divides the mean kinetic energy by the mean GMD2 at each delay. "
                     "Delays without a positive mean are omitted.").classes("vmi-caption") \
                .bind_visibility_from(normalize, "value")
        else:
            ui.label("Normalization needs an energy measurement and a positive saved mean GMD2 at the same delay."
                     ).classes("vmi-caption")
    fields = delay_range_fields()
    chart = resizable_delay_plot(scan_figure(rows, zero_mm, gmd2=gmd2))
    bind_delay_controls(chart, zero_mm, fields)
    return chart


def radial_profile(edges, counts):
    """Sum the square map bins into radial bins using their centers."""
    centers = (edges[:-1] + edges[1:]) / 2
    width = (edges[-1] - edges[0]) / len(centers)
    radius = np.hypot(centers[:, None], centers)
    indices = np.floor(radius / width).astype(np.intp)
    totals = np.zeros(indices.max() + 1, dtype=np.int64)
    np.add.at(totals, indices.ravel(), counts.ravel())
    return (np.arange(len(totals)) + 0.5) * width, totals


def axis_view(limits, full_range, bin_width, revision):
    low, high = limits
    bounds = None
    if low is not None or high is not None:
        if low is None:
            low = full_range[0] if full_range[0] < high else high - bin_width
        if high is None:
            high = full_range[1] if low < full_range[1] else low + bin_width
        bounds = [float(low), float(high)]
    return dict(range=bounds, autorange=bounds is None, uirevision=str(revision))


def momentum_figure(row, edges, counts, profile, colormap, scale, limits, radial_limits=(None, None),
                    map_limits=((None, None), (None, None))):
    low, high = limits
    colorbar = dict(title=dict(text="Counts per bin", side="top", font=dict(size=DELAY_SCAN_TITLE_SIZE)),
                    tickfont=dict(size=DELAY_SCAN_TICK_SIZE), thickness=10,
                    orientation="h", len=0.52, x=0.26, xanchor="center", y=-0.22, yanchor="top")
    if scale == "log":
        positive = counts > 0
        values = counts[positive]
        z = np.full(counts.shape, np.nan, dtype=np.float32)
        z[positive] = np.log10(values)
        zmin, zmax = np.log10([low, high])
        ticks = np.unique([zmin, *range(int(np.ceil(zmin)), int(np.floor(zmax)) + 1), zmax])
        colorbar.update(tickvals=ticks.tolist(), ticktext=[f"{10**tick:.4g}" for tick in ticks])
    else:
        z = _compact_values(counts)
        zmin, zmax = limits

    figure = make_subplots(rows=1, cols=2, column_widths=(0.62, 0.38), horizontal_spacing=0.12)
    figure.add_trace(go.Heatmap(
        x=edges.tolist(), y=edges.tolist(), z=z, colorscale=colormap, zmin=zmin, zmax=zmax,
        customdata=_compact_values(counts) if scale == "log" else None, colorbar=colorbar, hoverongaps=False,
        hovertemplate=("pₓ %{x:.6g} a.u.<br>pᵧ %{y:.6g} a.u.<br>"
                       + ("%{customdata:,}" if scale == "log" else "%{z:,}") + " counts<extra></extra>"),
    ), row=1, col=1)
    radius, radial_counts = profile
    figure.add_scatter(
        x=radius.tolist(), y=radial_counts.tolist(), mode="lines", line_shape="hvh",
        hovertemplate="p⊥ %{x:.6g} a.u.<br>%{y:,} radial counts<extra></extra>",
        row=1, col=2,
    )
    _style(figure, "")
    figure.update_layout(height=430, margin=dict(l=49, r=53, t=30, b=112), uirevision="momentum")
    bin_width = 2 * radius[0]
    map_range = (edges[0], edges[-1])
    x_limits, y_limits = map_limits
    # Plotly adjusts the linked axes together. Reset both when either requested range changes.
    map_revision = (x_limits, y_limits)
    if any(bound is not None for limits in map_revision for bound in limits):
        if x_limits == (None, None):
            x_limits = map_range
        if y_limits == (None, None):
            y_limits = map_range
    figure.update_xaxes(title_text="pₓ (a.u.)", constrain="domain", row=1, col=1,
                        **axis_view(x_limits, map_range, bin_width, map_revision))
    figure.update_yaxes(title_text="pᵧ (a.u.)", constrain="domain", scaleanchor="x", scaleratio=1, row=1, col=1,
                        **axis_view(y_limits, map_range, bin_width, map_revision))
    figure.update_xaxes(title_text="p⊥ (a.u.)", rangemode="tozero", row=1, col=2,
                        **axis_view(radial_limits, (0, radius[-1] + radius[0]), bin_width, radial_limits))
    figure.update_yaxes(title_text="Counts per radial bin", side="right", rangemode="tozero", row=1, col=2)
    if not int(row["count"]):
        color = "white" if scale == "linear" else "#475569"
        figure.add_annotation(x=0, y=0, showarrow=False, text="No hits in the TOF gate", font=dict(color=color))
    return style_delay_scan_fonts(figure)


def delay_caption(row):
    return f"{row['folder']} · {float(row['delay_mm']):.6g} mm · {float(row['delay_ps']):.6g} ps"


def momentum_caption(row):
    if not row["image"]:
        return row["status"]
    energy = row["mean_energy_ev"]
    value = f"{float(energy):.6g} eV" if energy not in ("", None) else "unavailable"
    return f"N = {int(row['count']):,} · Estimated mean kinetic energy = {value}"


def momentum_card(output, row, colormap, scale, color_fields, radial_fields, map_fields):
    shared_minimum, shared_maximum = color_fields
    with ui.column().classes("w-full min-w-0 gap-2"):
        ui.label(delay_caption(row)).classes("vmi-caption")
        if not row["image"]:
            ui.label(row["status"]).classes("vmi-caption")
            return
        ui.label(momentum_caption(row)).classes("vmi-caption")
        image_path = shared.checked_path(output / row["image"])
        histogram = shared.checked_path((output / row["image"]).with_suffix(".npz"))
        if not histogram.is_relative_to(output) or not histogram.is_file():
            if image_path.is_relative_to(output) and image_path.is_file():
                zoomable_image(file_url(image_path)).classes("w-full")
                ui.label("Color controls and the radial profile require saved histogram data.").classes("vmi-caption")
                return image_path
            else:
                ui.label("The saved momentum map is unavailable for this delay.").classes("vmi-caption")
            return
        with np.load(histogram, allow_pickle=False) as data:
            edges, counts = data["edges"], data["counts"]
        profile = radial_profile(edges, counts)
        positive = counts[counts > 0]
        auto_linear = (0, max(1, int(counts.max())))
        auto_log = ((int(positive.min()), max(int(positive.max()), int(positive.min()) + 1))
                    if positive.size else (1, 10))
        displayed_scale = scale.value
        limits = auto_linear if displayed_scale == "linear" else auto_log
        with field_grid():
            minimum = num_input("Vmin (counts/bin)", None, step="any").props(f'placeholder="Auto ({limits[0]:,})"')
            maximum = num_input("Vmax (counts/bin)", None, step="any").props(f'placeholder="Auto ({limits[1]:,})"')
        warning = ui.label().classes("vmi-caption text-negative")
        warning.set_visibility(False)
        radial_limits = (None, None)
        map_limits = [(None, None), (None, None)]

        def current_figure():
            nonlocal limits, displayed_scale, radial_limits
            logarithmic = scale.value == "log"
            auto_low, auto_high = auto_log if logarithmic else auto_linear
            minimum.props(f'placeholder="Auto ({auto_low:,})"')
            maximum.props(f'placeholder="Auto ({auto_high:,})"')
            minimum.set_enabled(shared_minimum.value is None)
            maximum.set_enabled(shared_maximum.value is None)
            low = minimum.value if shared_minimum.value is None else shared_minimum.value
            high = maximum.value if shared_maximum.value is None else shared_maximum.value
            if low is None:
                low = high / 2 if logarithmic and high is not None and 0 < high <= auto_low else auto_low
            if high is None:
                high = max(auto_high, low + max(1, low * 0.01)) if low >= auto_high else auto_high
            valid = isfinite(low) and isfinite(high) and 0 <= low < high and (not logarithmic or low > 0)
            warning.set_text("Enter 0 < Vmin < Vmax for a log scale." if logarithmic
                             else "Enter 0 ≤ Vmin < Vmax.")
            warning.set_visibility(not valid)
            if valid:
                limits = low, high
            elif displayed_scale != scale.value:
                limits = auto_low, auto_high
            displayed_scale = scale.value
            next_radial_limits = tuple(field.value for field in radial_fields)
            if valid_radial_limits(*next_radial_limits):
                radial_limits = next_radial_limits
            for index, fields in enumerate(map_fields):
                bounds = tuple(field.value for field in fields)
                if valid_axis_limits(*bounds):
                    map_limits[index] = bounds
            return momentum_figure(row, edges, counts, profile, colormap.value, displayed_scale, limits,
                                   radial_limits, map_limits)

        chart = ui.plotly(plot_options(current_figure())).classes("w-full")

        def redraw():
            updated = current_figure()
            chart.update_figure(plot_options(updated))
            if updated.layout.xaxis.range is not None:
                # Plotly.react can retain the old aspect-ratio constraint. Relayout both ranges together.
                chart.run_plot_method("relayout", {
                    "xaxis.range": list(updated.layout.xaxis.range),
                    "yaxis.range": list(updated.layout.yaxis.range),
                    "xaxis.autorange": False,
                    "yaxis.autorange": False,
                })

        minimum.on_value_change(redraw)
        maximum.on_value_change(redraw)
        shared_minimum.on_value_change(redraw)
        shared_maximum.on_value_change(redraw)
        colormap.on_value_change(redraw)
        scale.on_value_change(redraw)
        for field in (*radial_fields, *map_fields[0], *map_fields[1]):
            field.on_value_change(redraw)
        return chart


def valid_axis_limits(low, high):
    return ((low is None or isfinite(low)) and (high is None or isfinite(high))
            and (low is None or high is None or low < high))


def valid_radial_limits(low, high):
    return valid_axis_limits(low, high) and (low is None or low >= 0) and (high is None or high > 0)


def read_scan(output):
    table = shared.checked_path(output / CSV_NAME)
    if not table.is_relative_to(output) or not table.is_file():
        raise ValueError(f"Select a scan run folder containing {CSV_NAME}.")
    with table.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    fields = set(reader.fieldnames or ())
    energy_column = "mean_energy_ev" if "mean_energy_ev" in fields else LEGACY_ENERGY_COLUMN
    required = (set(COLUMNS) - {"mean_energy_ev", "mean_gmd2_na"}) | {energy_column}
    if not rows or not required.issubset(fields):
        raise ValueError("The saved scan CSV is empty or missing required columns.")
    try:
        for row in rows:
            number(float(row["delay_mm"]))
            number(float(row["delay_ps"]))
            if row[energy_column]:
                number(float(row[energy_column]))
            if row.get("mean_gmd2_na"):
                number(float(row["mean_gmd2_na"]))
            if row["image"]:
                image = Path(row["image"])
                if image.name != row["image"] or image.suffix.lower() != ".png" or int(row["count"]) < 0:
                    raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("The saved scan CSV contains invalid result values.") from exc
    return table, rows


def latest_saved_scan(directory, source=None):
    if not directory.is_dir():
        raise ValueError("Choose an existing output directory to view saved results.")
    if (directory / CSV_NAME).is_file():
        return directory, *read_scan(directory)

    scans = []
    groups = [child for child in directory.glob("ion-delay-scan-*") if child.is_dir() and not child.is_symlink()]
    preferred = source_results_dir(directory, source) if source is not None else None
    candidates = [*groups, *directory.glob("run-*")]
    for group in groups:
        candidates.extend(group.glob("run-*"))
    for child in candidates:
        if child.is_symlink() or not child.is_dir():
            continue
        try:
            output = shared.checked_path(child)
            table = shared.checked_path(output / CSV_NAME)
            if output.is_relative_to(directory) and table.is_relative_to(output) and table.is_file():
                scans.append((output.parent == preferred, table.stat().st_mtime_ns, output))
        except (OSError, ValueError):
            continue

    for _, _, output in sorted(scans, reverse=True):
        try:
            return output, *read_scan(output)
        except (OSError, ValueError):
            continue
    raise ValueError("No saved ion delay scans were found in the output directory.")


def show_results(job):
    output = shared.checked_path(job.extra["output"])
    if (output / CSV_NAME).is_file():
        table, rows = read_scan(output)
        if job.extra.get("reused"):
            ui.label("Loaded saved results for this source.").classes("vmi-caption")
        render_results(output, table, rows, job.extra.get("panel_form", {}))


def yield_gmd2_by_folder(scan_rows, yield_rows, *, gated):
    source, column = (yield_rows, SELECTED_GMD2_COLUMN) if gated else (scan_rows, "mean_gmd2_na")
    means = {}
    for row in source:
        if (mean := positive_gmd2(row.get(column))) is not None:
            means[row["folder"]] = mean
    return {row["folder"]: means[row["folder"]] for row in yield_rows
            if row["status"] == "OK" and row["folder"] in means}


def render_results(output, table, rows, settings):
    legacy = "mean_energy_ev" not in rows[0]
    if legacy:
        mass = settings.get("mass_u")
        valid_mass = type(mass) in (int, float) and isfinite(mass) and mass > 0
        rows = [
            dict(row, mean_energy_ev=energy_ev_from_proxy(float(row[LEGACY_ENERGY_COLUMN]), mass)
                 if valid_mass and row[LEGACY_ENERGY_COLUMN] else None)
            for row in rows
        ]
        message = ("Energy converted to eV using the saved ion mass. Original exports retain the old values."
                   if valid_mass else "Energy is unavailable because this run has no saved ion mass.")
        ui.label(message).classes("vmi-caption")
    ui.label(f"{output.name} · {sum(row['status'] == 'OK' for row in rows):,} of {len(rows):,} delay positions "
             "with gated measurements").classes("vmi-caption")
    slides = []

    gate = ""
    if all(type(settings.get(key)) in (int, float) for key in ("tof_low", "tof_high")):
        gate = f"TOF gate {settings['tof_low']:.6g}–{settings['tof_high']:.6g} ns"
        if "momentum_slope" in settings:
            gate += f" · Momentum slope {settings['momentum_slope']:.6g} a.u./mm"
    with ui.row().classes("items-center"):
        url = file_url(table)
        ui.button("Download original scan CSV" if legacy else "Download scan CSV", icon="download",
                  on_click=lambda: ui.download.from_url(url, filename=table.name)).props("flat")
        dataset_name = settings.get("dataset_name") or Path(settings.get("input") or "").name
        powerpoint_button("ion-delay-scan", slides, dataset_name=dataset_name)
        if not shared.SERVER:
            open_folder_button(output, "Open output folder")
    with theme.panel_card():
        theme.form_section("Estimated mean kinetic energy across the scan")
        slides.append(("Estimated mean kinetic energy across the scan", gate,
                       scan_plot(rows, zero_mm=settings.get("zero_mm"))))
    yield_options = settings.get("peak_yields")
    yield_path = shared.checked_path(output / YIELD_CSV)
    if yield_options and yield_path.is_relative_to(output) and yield_path.is_file():
        with yield_path.open(encoding="utf-8", newline="") as file:
            yield_rows = list(csv.DictReader(file))
        with theme.panel_card():
            theme.form_section("Peak yield comparison")
            url = file_url(yield_path)
            ui.button("Yield CSV", icon="download",
                      on_click=lambda: ui.download.from_url(url, filename=YIELD_CSV)).props("flat")
            if any(row["status"] == "OK" for row in yield_rows):
                gmd2 = yield_gmd2_by_folder(rows, yield_rows, gated=yield_options.get("gate_gmd", False))
                if not gmd2:
                    ui.label("Normalization needs a positive saved mean GMD2 for the yield shots."
                             ).classes("vmi-caption")
                chart = peak_yield_plot(yield_rows, options=settings | yield_options,
                                        names=[peak["name"] for peak in yield_options["peaks"]],
                                        zero_mm=settings.get("zero_mm", 0), delay_scan=True,
                                        gmd2_by_folder=gmd2)
                slides.append(("Peak yield comparison", "", chart))
            else:
                status = next((row["status"] for row in yield_rows), "No peak measurements were saved.")
                ui.label(status).classes("vmi-caption")
    with theme.panel_card():
        theme.form_section("Mean GMD2 across the scan")
        if "mean_gmd2_na" in rows[0]:
            caption = "Mean of all finite GMD2 readings at each delay."
            ui.label(caption).classes("vmi-caption")
            chart = scan_plot(rows, zero_mm=settings.get("zero_mm"), gmd2=True)
            slides.append(("Mean GMD2 across the scan", caption, chart))
        else:
            ui.label("This saved scan has no mean GMD2 values. Run the scan again to include them."
                     ).classes("vmi-caption")
    with theme.panel_card():
        theme.form_section("Transverse momentum by delay")
        if gate:
            ui.label(gate).classes("vmi-caption")
        with field_grid(4):
            colormap = ui.select(list(COLORMAPS), label="Colormap", value="Turbo").props("outlined dense")
            scale = ui.select({"linear": "Linear", "log": "Logarithmic"}, label="Color scale",
                              value="log").props("outlined dense")
            shared_minimum = num_input("All maps Vmin (counts/bin)", None, step="any")
            shared_maximum = num_input("All maps Vmax (counts/bin)", 8000, step="any")
        ui.label("Shared color limits override individual settings. Leave a shared field blank to use "
                 "each map’s setting or automatic limit."
                 ).classes("vmi-caption")
        with field_grid(4):
            map_fields = [
                tuple(num_input(f"{axis} {bound} (a.u.)", value, step="any").props('placeholder="Auto"')
                      for bound, value in (("min", -2000), ("max", 2000)))
                for axis in ("pₓ", "pᵧ")
            ]
        map_warning = ui.label("Each momentum axis needs finite limits with min below max."
                               ).classes("vmi-caption text-negative")
        map_warning.set_visibility(False)

        def update_map_warning():
            map_warning.set_visibility(any(not valid_axis_limits(low.value, high.value) for low, high in map_fields))

        for axis_fields in map_fields:
            for field in axis_fields:
                field.on_value_change(update_map_warning)
        with field_grid():
            radial_min = num_input("p⊥ X min (a.u.)", 0, step="any").props('placeholder="Auto"')
            radial_max = num_input("p⊥ X max (a.u.)", 1000, step="any").props('placeholder="Auto"')
        radial_warning = ui.label("Enter a nonnegative X min and a positive X max above it."
                                  ).classes("vmi-caption text-negative")
        radial_warning.set_visibility(False)

        def update_radial_warning():
            radial_warning.set_visibility(not valid_radial_limits(radial_min.value, radial_max.value))

        radial_min.on_value_change(update_radial_warning)
        radial_max.on_value_change(update_radial_warning)
        with ui.element("div").classes("grid grid-cols-1 lg:grid-cols-2 gap-4 w-full"):
            for row in sorted(rows, key=lambda item: (float(item["delay_ps"]), item["folder"])):
                source = momentum_card(output, row, colormap, scale, (shared_minimum, shared_maximum),
                                       (radial_min, radial_max), map_fields)
                subtitle = (momentum_caption(row) if source is not None or not row["image"]
                            else "The saved momentum map is unavailable for this delay.")
                slides.append((delay_caption(row), subtitle, source))


def peak_yield_fields(save):
    theme.form_section("Xe+ and Xe2+ yields")
    enabled = save(ui.checkbox("Measure peak yields", value=True), "yield_enabled")
    with ui.column().classes("w-full") as fields:
        gate = save(ui.checkbox("Filter by GMD2", value=True), "yield_gate_gmd")
        with field_grid(3):
            for key, label, default in (
                ("gmd_min", "GMD2 minimum (nA)", 0.01),
                ("gmd_max", "GMD2 maximum (nA)", 12),
                ("gmd_shift", "GMD2 alignment shift d (frames)", -1),
            ):
                control = save(num_input(label, default, step=1 if key == "gmd_shift" else "any"), f"yield_{key}")
                control.bind_enabled_from(gate, "value")
        with field_grid(3):
            save(ui.select(FIT_SOURCES, value="gated", label="TOF used to fit peak windows").props("outlined dense"),
                 "yield_fit_tof")
            save(num_input("Histogram bins per peak fit", 60, min=4, step=1), "yield_fit_bins")
            save(num_input("Count-window half-width (σ)", 3, step="any"), "yield_window_sigma")
        for index, peak in enumerate(YIELD_PEAKS):
            with field_grid(4):
                save(ui.input("Peak name", value=peak["name"]).props("outlined dense"), f"yield_peak{index}_name")
                for key, label in (("low", "Fit minimum (ns)"), ("high", "Fit maximum (ns)"),
                                   ("center", "Initial center (ns)")):
                    save(num_input(label, peak[key], step="any"), f"yield_peak{index}_{key}")
    fields.bind_visibility_from(enabled, "value")


def build(jobs):
    widgets = {}

    def save(field, key):
        widgets[key] = persist(field, f"{SETTINGS_KEY}.{key}")
        return field

    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Track the transverse momentum and estimated mean kinetic energy of a TOF-gated ion.", view=view)

    def submit():
        try:
            values = {key: field.value for key, field in widgets.items()}
            if not values["input"].strip() or not values["output"].strip():
                raise ValueError("Choose the delay-scan root and output directory.")
            view.attach(jobs.submit(scan_job(values["input"].strip(), values["output"].strip(), values)))
        except (OSError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")

    def show_saved():
        if view.job is not None and view.job.status not in TERMINAL:
            ui.notify("Wait for the current scan to finish before loading saved results.", type="info")
            return
        try:
            directory = (widgets["output"].value or "").strip()
            if not directory:
                raise ValueError("Choose an output directory to view saved results.")
            source = (widgets["input"].value or "").strip()
            output, table, rows = latest_saved_scan(shared.checked_path(directory),
                                                    shared.checked_path(source) if source else None)
            settings_path = shared.checked_path(output / "settings.json")
            settings = {}
            if settings_path.is_relative_to(output) and settings_path.is_file():
                try:
                    saved = json.loads(settings_path.read_text(encoding="utf-8"))
                except (UnicodeError, json.JSONDecodeError):
                    saved = {}
                if isinstance(saved, dict):
                    settings = saved
            if view.job is not None and view.job.extra["output"] == str(output):
                settings = view.job.extra.get("panel_form", {}) | settings
            view.results.clear()
            with view.results:
                render_results(output, table, rows, settings)
            view.open_console()
        except (OSError, ValueError) as exc:
            ui.notify(str(exc), type="warning")

    with theme.panel_card():
        theme.form_section("Delay scan")
        save(path_input("Dataset root (one subfolder per delay position)", browse="dir"), "input")
        save(path_input("Output directory", str(Path(shared.workspace_root()) / "ion-delay-scan"),
                        browse="dir"), "output")
        with field_grid():
            save(num_input("Parallel delay positions", 1, min=1, max=8, step=1), "workers")
            save(ui.checkbox("Keep intermediate HDF5 dumps"), "keep_dumps")
        options_form(save)
        theme.form_section("TOF gate and momentum calibration")
        with field_grid(3):
            for key, label, default in FIELDS:
                save(num_input(label, default, step="any"), key)
        ui.label("Momentum is the slope times the signed X or Y offset in mm. Both TOF limits are inclusive."
                 ).classes("vmi-caption")
        ui.label(f"Delay time = (position − zero position) / {MM_PER_PS:g} mm/ps."
                 ).classes("vmi-caption")
        peak_yield_fields(save)
        with action_bar(view, "Run ion delay scan", on_click=submit):
            ui.button("View saved results", icon="insights",
                      on_click=show_saved).props("flat color=secondary")
    view.place_console()
