"""Compare electron covariance spectra from named ion TOF gates."""

import asyncio
import csv
import io
from pathlib import Path
import sys

import h5py
from nicegui import background_tasks, run, ui
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.ion_gated_electron_spectra import (DEFAULT_BLOCK, DEFAULT_REPLICATES, DEFAULT_SEED,
                                                    RESULT_NAME, gate_bins, parse_gates, read_axis, validate_bootstrap)
from vmi_analysis.tof_energy_covariance import ARCHIVE, FORMAT

from .. import shared, theme
from ..centroid_plots import SERIES_COLORS, _style, style_delay_scan_fonts
from ..jobs import Job, ResourceBusyError
from ..workflow import register_value
from .common import JobView, action_bar, field_grid, num_input, path_input, persist
from .ion_pipeline_options import integer
from .picker import LocalFilePicker
from .shot_covariance import covariance_plot, replace_plot_traces, uncertainty_fields
from .tof_energy_covariance import MODES, archives


JOB_NAME = "Ion-gated electron spectra"
SETTINGS_KEY = "ion_gated_electron_spectra"


def archive_options(path):
    if path.is_file():
        return {str(path): path.name}
    if not path.is_dir():
        raise ValueError("The selected archive or run folder does not exist.")
    if (direct := path / ARCHIVE).is_file():
        return {str(direct): path.name}
    options = {str(source): f"{meta['delay_mm']:g} mm · {source.parent.name}" for source, meta in archives(path)}
    if not options:
        raise ValueError("No saved TOF–electron covariance archives were found in this run folder.")
    return options


def archive_tof_edges(path):
    with h5py.File(path, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError("Choose a saved TOF–electron covariance archive.")
        return read_axis(file, "tof_edges_ns")


def spectra_job(archive, gates, replicates, block):
    cwd = shared.workspace_root()
    if not archive or not archive.strip():
        raise ValueError("Choose a saved TOF–electron covariance archive.")
    source = shared.checked_path(archive.strip(), cwd=cwd)
    if not source.is_file():
        raise ValueError("The selected archive does not exist.")
    parse_gates(gates or "")
    replicates = integer(replicates, "bootstrap draws")
    block = integer(block, "bootstrap block length")
    validate_bootstrap(replicates, block, DEFAULT_SEED)
    job = Job(JOB_NAME, cwd=str(cwd))
    directory = shared.generated_dir() / f"ion-gated-spectra-{job.id}"
    job.cmd = [sys.executable, "-m", "vmi_analysis.ion_gated_electron_spectra", "--archive", str(source),
               f"--gates={gates}", "--replicates", str(replicates), "--block", str(block), "--output-dir", str(directory)]
    job.extra.update(archive=str(source), result=str(directory / RESULT_NAME), replicates=replicates)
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
                         showlegend=True, legend=dict(groupclick="togglegroup", orientation="h", y=1.02))
    figure.update_yaxes(zeroline=True)
    return style_delay_scan_fonts(figure)


def download_csv(result, mode):
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(("gate", "tof_lo_ns", "tof_hi_ns", "energy_lo_ev", "energy_hi_ev",
                     "partial_covariance", "bootstrap_se", "pointwise_95_lo", "pointwise_95_hi", "controls"))
    edges = result["electron_edges_ev"]
    for index, name in enumerate(result["gate_names"]):
        statistics = (result[key][mode, index] for key in ("covariance", "se", "lo", "hi"))
        for lo, hi, *values in zip(edges[:-1], edges[1:], *statistics, strict=True):
            writer.writerow((name, result["gate_lo_ns"][index], result["gate_hi_ns"][index], lo, hi,
                             *(float(value) if np.isfinite(value) else "" for value in values), tuple(MODES)[mode]))
    ui.download.content(data.getvalue(), "ion-gated-electron-spectra.csv", "text/csv")


def show_results(job):
    if job.status != "done":
        return
    with np.load(job.extra["result"], allow_pickle=False) as archive:
        result = dict(archive)
    position = float(result["delay_mm"])
    metadata = f"{int(result['matched']):,} paired shots · {Path(job.extra['archive']).name}"
    if np.isfinite(position):
        metadata += f" · Stage position {position:g} mm"
    ui.label(metadata).classes("vmi-caption")
    theme.form_section("Ion TOF gates")
    ui.plotly(tof_figure(result)).classes("w-full min-w-0")
    theme.form_section("Electron covariance spectra")
    with field_grid():
        controls = ui.select(MODES, value="gmd", label="Covariance controls").props("outlined dense")
        sigma, intervals = uncertainty_fields(job.extra["replicates"], show_sigma=False, show_interval=True)
        intervals.text = "Show pointwise 95% bootstrap intervals"
    status = ui.label().classes("vmi-caption").props("role=status")
    chart = covariance_plot(spectra_figure(result, 0, True), x_unit="eV")

    def active_mode():
        return tuple(MODES).index(controls.value)

    def redraw():
        mode = active_mode()
        available = np.isfinite(result["lo"][mode]).any()
        sigma_available = np.isfinite(result["se"][mode]).any()
        intervals.set_enabled(available)
        sigma.set_enabled(sigma_available)
        if not np.isfinite(result["covariance"][mode]).any():
            message = "Covariance is undefined for these controls. Choose GMD2 only."
        elif job.extra["replicates"] and not available:
            message = "No bootstrap intervals are available. Try a shorter block length."
        else:
            message = ""
        status.set_text(message)
        status.set_visibility(bool(message))
        replace_plot_traces(chart, spectra_figure(result, mode, available and intervals.value,
                                                  show_sigma=sigma_available and sigma.value))

    controls.on_value_change(redraw)
    sigma.on_value_change(redraw)
    intervals.on_value_change(redraw)
    redraw()
    ui.button("Download spectra (CSV)", icon="download", on_click=lambda: download_csv(result, active_mode())).props("flat")


def build(jobs):
    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Compare electron spectra associated with selected ion TOF peaks.", view=view)
    if shared.SERVER:
        ui.label("This panel runs on a local server.").classes("vmi-caption")
        return

    store = shared.settings_store()
    selection_key = f"{SETTINGS_KEY}.selected_archive"
    register_value(selection_key, lambda: store.get(selection_key),
                   lambda value: value is None or isinstance(value, str))
    source_lock = asyncio.Lock()
    loaded_source = None
    submitting = False

    def source_text():
        return (archive.value or "").strip().strip('"')

    def show_grid():
        if not delay.value:
            grid.set_text("")
            grid.set_visibility(False)
            return
        store[selection_key] = delay.value
        try:
            with jobs.preview_read_access([delay.value]):
                edges = archive_tof_edges(delay.value)
            widths = np.diff(edges)
            spacing = f" · {widths[0]:g} ns bins" if np.allclose(widths, widths[0]) else ""
            message = f"Saved TOF grid {edges[0]:g}–{edges[-1]:g} ns{spacing}"
        except (OSError, ValueError, KeyError, ResourceBusyError) as exc:
            message = str(exc)
        grid.set_text(message)
        grid.set_visibility(True)

    async def refresh_source():
        nonlocal loaded_source
        async with source_lock:
            value = source_text()
            if value == loaded_source:
                return
            options, message = {}, ""
            if value:
                try:
                    path = shared.checked_path(value, cwd=shared.workspace_root())
                    with jobs.preview_read_access([path]):
                        options = await run.io_bound(archive_options, path)
                except (OSError, ValueError, KeyError, ResourceBusyError) as exc:
                    message = str(exc)
            if value != source_text() or archive.is_deleted:
                return
            loaded_source = value if not message else None
            selected = store.get(selection_key)
            if selected not in options:
                selected = next(iter(options)) if len(options) == 1 else None
            delay.set_options(options, value=selected)
            delay.set_visibility(len(options) > 1)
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
            if not delay.value or source_text() != loaded_source:
                raise ValueError(error.text or "Choose an archive or run folder and select a recorded delay.")
            with jobs.preview_read_access([delay.value]):
                gate_bins(archive_tof_edges(delay.value), parse_gates(gates.value or ""))
            with form:
                view.attach(jobs.submit(spectra_job(delay.value, gates.value, replicates.value, block.value)))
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
        delay = ui.select({}, label="Recorded delay").props('outlined dense aria-label="Recorded delay"').classes("w-full")
        delay.set_visibility(False)
        delay.on_value_change(show_grid)
        error = ui.label().classes("vmi-caption text-negative").props("role=status")
        error.set_visibility(False)
        grid = ui.label().classes("vmi-caption")
        grid.set_visibility(False)
        gates = persist(ui.textarea("TOF gates (name, lower ns, upper ns)",
                                   placeholder="Ion peak, 9800, 10100\nOff-peak, 10700, 11000")
                        .props("outlined dense rows=4").classes("w-full"), f"{SETTINGS_KEY}.gates")
        ui.label("Enter one gate per line. Use bin edges from the saved TOF map.").classes("vmi-caption")
        with field_grid():
            replicates = persist(num_input("Bootstrap draws (0 = off)", DEFAULT_REPLICATES, step=1),
                                 f"{SETTINGS_KEY}.replicates")
            block = persist(num_input("Bootstrap block length (shots)", DEFAULT_BLOCK, step=1), f"{SETTINGS_KEY}.block")
        with action_bar(view, label="Extract spectra", on_click=submit):
            pass
    view.place_console()
    if source_text():
        ui.timer(0, refresh_source, once=True)
