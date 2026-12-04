"""Compare electron covariance spectra from named ion TOF gates."""

import asyncio
import csv
from functools import partial
import io
from pathlib import Path
import sys

import h5py
from nicegui import background_tasks, run, ui
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.ion_gated_electron_spectra import (DEFAULT_BLOCK, DEFAULT_REPLICATES, DEFAULT_SEED,
                                                    RESULT_NAME, archive_sources, checkpoint_inputs,
                                                    energy_binning, gate_bins, parse_gates, read_axis,
                                                    validate_bootstrap)
from vmi_analysis.tof_energy_covariance import FORMAT

from .. import shared, theme
from ..centroid_plots import SERIES_COLORS, _style, linear_axis_limits, style_delay_scan_fonts
from ..jobs import Job, ResourceBusyError
from ..plot_deck import capture_figure, powerpoint_button
from ..settings import ION_GATED_SPECTRA_KEY as SETTINGS_KEY, ION_GATED_SPECTRA_VIEW_DEFAULTS
from .common import JobView, action_bar, field_grid, num_input, path_input, persist, plot_range_fields, relayout_axis
from .ion_pipeline import resizable_delay_plot
from .ion_pipeline_options import integer
from .picker import LocalFilePicker
from .shot_covariance import replace_plot_traces, uncertainty_fields
from .tof_energy_covariance import MODES


JOB_NAME = "Ion-gated electron spectra"


def source_details(path):
    sources = archive_sources(path)
    tof_grids, energy_grids = [], []
    for source in sources:
        with h5py.File(source, "r") as file:
            if file.attrs.get("format") != FORMAT:
                raise ValueError("Choose a saved TOF–electron covariance archive.")
            tof_grids.append(read_axis(file, "tof_edges_ns"))
            energy_grids.append(read_axis(file, "electron_edges_ev"))
    count = f"{len(sources)} saved delays · " if len(sources) > 1 else ""

    def describe(grids, label, unit):
        edges = grids[0]
        if any(not np.array_equal(edges, grid) for grid in grids[1:]):
            return f"Saved {label} grids vary"
        widths = np.diff(edges)
        spacing = f" ({widths[0]:g} {unit} bins)" if np.allclose(widths, widths[0]) else ""
        return f"Saved {label} grid {edges[0]:g}–{edges[-1]:g} {unit}{spacing}"

    tof = describe(tof_grids, "TOF", "ns")
    energy = describe(energy_grids, "energy", "eV")
    return sources, f"{count}{tof} · {energy}"


def validate_sources(sources, gates, energy_bin_width):
    reads = set()
    for source in sources:
        try:
            with h5py.File(source, "r") as file:
                if file.attrs.get("format") != FORMAT:
                    raise ValueError("Choose a saved TOF–electron covariance archive.")
                gate_bins(read_axis(file, "tof_edges_ns"), gates)
                _, starts = energy_binning(read_axis(file, "electron_edges_ev"), energy_bin_width, len(gates))
                if starts is None:
                    _, _, paths = checkpoint_inputs(source, file)
                    reads.update(paths)
        except (OSError, TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{source.parent.name}: {exc}") from exc
    return reads


def spectra_job(sources, gates, replicates, block, energy_bin_width=None):
    cwd = shared.workspace_root()
    if not sources:
        raise ValueError("Choose a saved TOF–electron covariance archive or run folder.")
    sources = [shared.checked_path(source, cwd=cwd) for source in sources]
    for source in sources:
        if not source.is_file():
            raise ValueError(f"The archive does not exist: {source}")
    parsed = parse_gates(gates or "")
    replicates = integer(replicates, "bootstrap draws")
    block = integer(block, "bootstrap block length")
    validate_bootstrap(replicates, block, DEFAULT_SEED)
    reads = validate_sources(sources, parsed, energy_bin_width)
    job = Job(JOB_NAME, cwd=str(cwd))
    job.reads = [str(shared.checked_path(path, cwd=cwd)) for path in sorted(reads)]
    directory = shared.generated_dir() / f"ion-gated-spectra-{job.id}"
    archive_args = [f"--archive={source}" for source in sources]
    job.cmd = [sys.executable, "-m", "vmi_analysis.ion_gated_electron_spectra", *archive_args,
               f"--gates={gates}", "--replicates", str(replicates), "--block", str(block), "--output-dir", str(directory)]
    if energy_bin_width is not None:
        job.cmd.extend(("--energy-bin-width", str(energy_bin_width)))
    job.extra.update(archives=[str(source) for source in sources], result=str(directory / RESULT_NAME),
                     replicates=replicates)
    return job


def tof_figure(result):
    edges = result["tof_edges_ns"]
    counts = result["tof_counts"]
    label = {"clusters": "Clustered arrivals", "pixels": "Pixel hits"}.get(str(result["source"]), "Ion counts")
    figure = go.Figure(go.Scatter(x=np.repeat(edges, 2)[1:-1], y=np.repeat(counts, 2), mode="lines",
                                  name=label, showlegend=False, line=dict(color=SERIES_COLORS[0])))
    for index, (lo, hi) in enumerate(zip(result["gate_lo_ns"], result["gate_hi_ns"], strict=True)):
        figure.add_vrect(x0=lo, x1=hi, fillcolor=SERIES_COLORS[index % len(SERIES_COLORS)],
                         opacity=.16, layer="below", line_width=0)
    _style(figure, "")
    figure.update_layout(xaxis_title="Ion time of flight (ns)", yaxis_title=label, height=275,
                         margin=dict(l=72, r=24, t=16, b=55))
    return style_delay_scan_fonts(figure)


def spectra_figure(result, mode, intervals, *, show_sigma=False):
    edges = result["electron_edges_ev"]
    x = np.repeat(edges, 2)[1:-1]
    centers = (edges[:-1] + edges[1:]) / 2
    figure = go.Figure()
    for index, name in enumerate(result["gate_names"]):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        group = str(index)
        low, high = (result[key][mode, index] for key in ("lo", "hi"))
        if intervals and np.isfinite(low).any():
            red, green, blue = (int(color[start:start + 2], 16) for start in (1, 3, 5))
            fill_color = f"rgba({red},{green},{blue},0.18)"
            for values, fill in ((low, "none"), (high, "tonexty")):
                figure.add_scatter(x=x, y=np.repeat(values, 2), mode="lines", line=dict(width=0),
                                   fill=fill, fillcolor=fill_color, legendgroup=group,
                                   showlegend=False, hoverinfo="skip")
        lo, hi = result["gate_lo_ns"][index], result["gate_hi_ns"][index]
        values = result["covariance"][mode, index]
        sigma = result["se"][mode, index]
        valid_sigma = np.isfinite(values) & np.isfinite(sigma)
        custom = np.repeat(np.column_stack((edges[:-1], edges[1:], low, high, sigma)), 2, axis=0)
        figure.add_scatter(x=x, y=np.repeat(values, 2), customdata=custom, mode="lines",
                           name=f"{name} ({lo:g}–{hi:g} ns)", legendgroup=group, line=dict(color=color),
                           hovertemplate="%{customdata[0]:g}–%{customdata[1]:g} eV<br>Partial covariance %{y:.5g}"
                                         + ("<br>Bootstrap σ %{customdata[4]:.5g}" if show_sigma and valid_sigma.any() else "")
                                         + ("<br>95% interval [%{customdata[2]:.5g}, %{customdata[3]:.5g}]"
                                            if intervals and np.isfinite(low).any() else ""))
        if show_sigma and valid_sigma.any():
            figure.add_scatter(x=centers[valid_sigma], y=values[valid_sigma], mode="markers",
                               marker=dict(size=0, opacity=0, color=color), showlegend=False,
                               legendgroup=group, hoverinfo="skip",
                               error_y=dict(type="data", array=sigma[valid_sigma], color=color, thickness=1, width=2))
    _style(figure, "")
    figure.update_layout(xaxis_title="Electron kinetic energy (eV)", yaxis_title="Partial covariance",
                         showlegend=True, legend=dict(groupclick="togglegroup", orientation="h",
                                                      x=0, y=1.02, yanchor="bottom"))
    figure.update_yaxes(zeroline=True)
    return style_delay_scan_fonts(figure)


def download_csv(results, mode):
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(("gate", "tof_lo_ns", "tof_hi_ns", "energy_lo_ev", "energy_hi_ev",
                     "partial_covariance", "bootstrap_se", "pointwise_95_lo", "pointwise_95_hi", "controls",
                     "stage_position_mm", "archive", "paired_shots"))
    for path, result in results:
        edges = result["electron_edges_ev"]
        position = float(result["delay_mm"])
        metadata = (position if np.isfinite(position) else "", f"{path.parent.name}/{path.name}", int(result["matched"]))
        for index, name in enumerate(result["gate_names"]):
            statistics = (result[key][mode, index] for key in ("covariance", "se", "lo", "hi"))
            for lo, hi, *values in zip(edges[:-1], edges[1:], *statistics, strict=True):
                writer.writerow((name, result["gate_lo_ns"][index], result["gate_hi_ns"][index], lo, hi,
                                 *(float(value) if np.isfinite(value) else "" for value in values),
                                 tuple(MODES)[mode], *metadata))
    ui.download.content(data.getvalue(), "ion-gated-electron-spectra.csv", "text/csv")


def load_results(job):
    sources = [Path(path) for path in job.extra["archives"]]
    with np.load(job.extra["result"], allow_pickle=False) as archive:
        if len(sources) == 1:
            return [(sources[0], dict(archive))]
        results = [(source, {}) for source in sources]
        for key in archive.files:
            index, field = key.split("/", 1)
            results[int(index)][1][field] = archive[key]
    return results


def delay_title(path, result):
    position = float(result["delay_mm"])
    return f"{position:g} mm" if np.isfinite(position) else path.parent.name


def show_results(job):
    if job.status != "done":
        return
    results = load_results(job)
    single = len(results) == 1
    charts = []
    store = shared.settings_store()
    defaults = ION_GATED_SPECTRA_VIEW_DEFAULTS
    replicates = job.extra["replicates"]
    theme.form_section("Electron covariance spectra")
    with field_grid():
        controls = persist(ui.select(MODES, value=defaults["controls"], label="Covariance controls")
                           .props("outlined dense"), f"{SETTINGS_KEY}.controls")
        sigma, intervals = uncertainty_fields(replicates, show_sigma=defaults["show_sigma"],
                                              show_interval=defaults["show_intervals"])
        if replicates:
            persist(sigma, f"{SETTINGS_KEY}.show_sigma")
            persist(intervals, f"{SETTINGS_KEY}.show_intervals")
        intervals.text = "Show pointwise 95% bootstrap intervals"

    theme.form_section("Axis limits for all electron spectra")
    axis_limits = {}

    def bind_axis(axis, fields):
        minimum, maximum, warning = fields
        axis_key = f"{axis}axis"
        names = f"{axis}_min", f"{axis}_max"
        keys = tuple(f"{SETTINGS_KEY}.{name}" for name in names)
        initial = tuple(store.get(key, defaults[name]) for key, name in zip(keys, names, strict=True))
        try:
            axis_limits[axis_key] = linear_axis_limits(*initial)
        except (TypeError, ValueError):
            initial = tuple(defaults[name] for name in names)
            axis_limits[axis_key] = linear_axis_limits(*initial)
        minimum.value, maximum.value = initial

        def update_axis():
            bounds = minimum.value, maximum.value
            try:
                limits = linear_axis_limits(*bounds)
            except ValueError:
                warning.set_visibility(True)
                return
            warning.set_visibility(False)
            store.update(dict(zip(keys, bounds, strict=True)))
            axis_limits[axis_key] = limits
            for _, _, chart in charts:
                relayout_axis(chart, axis_key, *bounds)

        minimum.on_value_change(update_axis)
        maximum.on_value_change(update_axis)

    bind_axis("x", plot_range_fields("X", "eV"))
    bind_axis("y", plot_range_fields("Y"))

    def active_mode():
        return tuple(MODES).index(controls.value)

    def plot(result, mode, status):
        intervals_available = np.isfinite(result["lo"][mode]).any()
        if not np.isfinite(result["covariance"][mode]).any():
            message = "Covariance is undefined for these controls."
        elif replicates and not intervals_available:
            message = "No bootstrap intervals are available. Try a shorter block length."
        else:
            message = ""
        status.set_text(message)
        status.set_visibility(bool(message))
        return spectra_figure(result, mode, intervals_available and intervals.value, show_sigma=sigma.value)

    def update_controls(mode):
        intervals.set_enabled(any(np.isfinite(result["lo"][mode]).any() for _, result in results))
        sigma.set_enabled(any(np.isfinite(result["se"][mode]).any() for _, result in results))

    def add_delay(path, result):
        ui.label(delay_title(path, result)).classes("vmi-subtitle vmi-ion-delay")
        ui.label(f"{int(result['matched']):,} paired shots · "
                 f"{path.name if single else path.parent.name}").classes("vmi-caption")
        if single:
            ui.plotly(tof_figure(result)).classes("w-full min-w-0")
        status = ui.label().classes("vmi-caption").props("role=status")
        figure = plot(result, active_mode(), status)
        for axis, limits in axis_limits.items():
            figure.layout[axis].update(limits)
        if single:
            chart = resizable_delay_plot(figure)
        else:
            figure.update_layout(height=340, margin=dict(l=68, r=16, t=54, b=56))
            chart = ui.plotly(figure.to_plotly_json()).classes("w-full min-w-0")
            tof = ui.expansion("Ion TOF gates").classes("w-full")

            def show_tof():
                if tof.value and not tof.default_slot.children:
                    with tof:
                        ui.plotly(tof_figure(result)).classes("w-full min-w-0")

            tof.on_value_change(show_tof)
        charts.append((result, status, chart))

    def deck_slides():
        mode = active_mode()
        controls_label = MODES[controls.value]
        show_sigma, show_intervals = sigma.value, intervals.value
        limits = axis_limits.copy()

        async def capture_spectrum(result):
            figure = spectra_figure(result, mode, show_intervals, show_sigma=show_sigma)
            figure.update_layout(limits)
            return await capture_figure(figure)

        slides = []
        for path, result in results:
            title = f"{JOB_NAME} · {delay_title(path, result)}"
            caption = f"{controls_label} · {int(result['matched']):,} paired shots · {path.parent.name}"
            if not np.isfinite(result["covariance"][mode]).any():
                caption += " · Covariance undefined"
            slides.append((title, caption, partial(capture_spectrum, result)))
        return slides

    update_controls(active_mode())
    with ui.row().classes("items-center gap-2"):
        ui.button("Download spectra (CSV)", icon="download",
                  on_click=lambda: download_csv(results, active_mode())).props("flat")
        powerpoint_button("ion-gated-electron-spectra", deck_slides)
    if single:
        add_delay(*results[0])
    else:
        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-2 gap-4 w-full"):
            def render_delays():
                for path, result in results:
                    with theme.panel_card().classes("min-w-0"):
                        add_delay(path, result)

            # Connect the tab before mounting all the plots on a reload.
            ui.timer(0, render_delays, once=True)

    def redraw():
        mode = active_mode()
        update_controls(mode)
        for result, status, chart in charts:
            replace_plot_traces(chart, plot(result, mode, status))

    controls.on_value_change(redraw)
    sigma.on_value_change(redraw)
    intervals.on_value_change(redraw)


def build(jobs):
    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Compare electron spectra associated with selected ion TOF peaks.", view=view)
    if shared.SERVER:
        ui.label("This panel runs on a local server.").classes("vmi-caption")
        return

    source_lock = asyncio.Lock()
    loaded_source = None
    sources = ()
    submitting = False

    def source_text():
        return (archive.value or "").strip().strip('"')

    async def refresh_source():
        nonlocal loaded_source, sources
        async with source_lock:
            value = source_text()
            if value == loaded_source:
                return
            found, details, message = (), "", ""
            if value:
                try:
                    path = shared.checked_path(value, cwd=shared.workspace_root())
                    with jobs.preview_read_access([path]):
                        found, details = await run.io_bound(source_details, path)
                except (OSError, ValueError, KeyError, ResourceBusyError) as exc:
                    message = str(exc)
            if value != source_text() or archive.is_deleted:
                return
            loaded_source = value if not message else None
            sources = found
            grid.set_text(details)
            grid.set_visibility(bool(details))
            error.set_text(message)
            error.set_visibility(bool(message))

    async def browse(mode):
        path = await LocalFilePicker(start=source_text(), mode=mode,
                                     filters=[".h5", ".hdf5"] if mode == "file" else None)
        if path:
            archive.value = path
            await refresh_source()

    async def prepare_and_submit():
        nonlocal submitting
        try:
            await refresh_source()
            if archive.is_deleted:
                return
            if not sources or source_text() != loaded_source:
                raise ValueError(error.text or "Choose a saved covariance archive or run folder.")
            selected = sources
            gate_text, draws, length = gates.value or "", replicates.value, block.value
            with jobs.preview_read_access(selected):
                job = await run.io_bound(spectra_job, selected, gate_text, draws, length, energy_bin_width.value)
            if form.is_deleted:
                return
            with form:
                view.attach(jobs.submit(job))
        except (OSError, ValueError, KeyError, ResourceBusyError) as exc:
            if not form.is_deleted:
                with form:
                    ui.notify(str(exc), type="warning")
        finally:
            submitting = False

    def submit():
        nonlocal submitting
        if not submitting:
            submitting = True
            background_tasks.create(prepare_and_submit(), name="ion-gated-spectra-submit")

    with theme.panel_card() as form:
        archive = persist(path_input("Covariance archive or run folder").props("debounce=250"),
                          f"{SETTINGS_KEY}.archive")
        with archive.add_slot("append"):
            for mode, icon, label in (("file", "description", "Browse archive file"),
                                      ("dir", "folder_open", "Browse run folder")):
                async def pick(mode=mode):
                    await browse(mode)

                ui.button(icon=icon, on_click=pick).classes("vmi-browse-icon").props(
                    f'flat dense round aria-label="{label}"').tooltip(label)
        archive.on_value_change(refresh_source)
        error = ui.label().classes("vmi-caption text-negative").props("role=status")
        error.set_visibility(False)
        grid = ui.label().classes("vmi-caption")
        grid.set_visibility(False)
        gates = persist(ui.textarea("TOF gates (name, lower ns, upper ns)",
                                   placeholder="Ion peak, 9800, 10100\nOff-peak, 10700, 11000")
                        .props("outlined dense rows=4").classes("w-full"), f"{SETTINGS_KEY}.gates")
        ui.label("Enter one gate per line. Use bin edges from the saved TOF map.").classes("vmi-caption")
        with field_grid():
            energy_bin_width = persist(num_input("Electron energy bin width (eV)", None, step="any")
                                       .props('placeholder="Saved bins"'), f"{SETTINGS_KEY}.energy_bin_width")
        ui.label("Leave blank to use the saved grid. Finer bins use the original electron checkpoint.") \
            .classes("vmi-caption")
        with field_grid():
            replicates = persist(num_input("Bootstrap draws (0 = off)", DEFAULT_REPLICATES, step=1),
                                 f"{SETTINGS_KEY}.replicates")
            block = persist(num_input("Bootstrap block length (shots)", DEFAULT_BLOCK, step=1), f"{SETTINGS_KEY}.block")
        with action_bar(view, label="Extract spectra", on_click=submit):
            pass
    view.place_console()
    if source_text():
        ui.timer(0, refresh_source, once=True)
