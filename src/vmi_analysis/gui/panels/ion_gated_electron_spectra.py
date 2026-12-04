"""Compare electron covariance spectra from named ion TOF gates."""

import csv
import io
from pathlib import Path
import sys

from nicegui import ui
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.ion_gated_electron_spectra import (DEFAULT_BLOCK, DEFAULT_REPLICATES, DEFAULT_SEED,
                                                    RESULT_NAME, parse_gates, validate_bootstrap)

from .. import shared, theme
from ..centroid_plots import SERIES_COLORS, _style, style_delay_scan_fonts
from ..jobs import Job, ResourceBusyError
from .common import JobView, action_bar, field_grid, num_input, path_input, persist
from .ion_pipeline_options import integer
from .shot_covariance import covariance_plot, replace_plot_traces
from .tof_energy_covariance import MODES


JOB_NAME = "Ion-gated electron spectra"
SETTINGS_KEY = "ion_gated_electron_spectra"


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


def spectra_figure(result, mode, intervals):
    edges = result["electron_edges_ev"]
    x = np.repeat(edges, 2)[1:-1]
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
        custom = np.repeat(np.column_stack((edges[:-1], edges[1:], low, high)), 2, axis=0)
        figure.add_scatter(x=x, y=np.repeat(values, 2), customdata=custom, mode="lines",
                           name=f"{name} ({lo:g}–{hi:g} ns)", legendgroup=group, line=dict(color=color),
                           hovertemplate="%{customdata[0]:g}–%{customdata[1]:g} eV<br>Partial covariance %{y:.5g}"
                                         + ("<br>95% interval [%{customdata[2]:.5g}, %{customdata[3]:.5g}]"
                                            if intervals and np.isfinite(low).any() else ""))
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
        intervals = ui.checkbox("Show pointwise 95% bootstrap intervals", value=True)
    status = ui.label().classes("vmi-caption").props("role=status")
    chart = covariance_plot(spectra_figure(result, 0, True), x_unit="eV")

    def active_mode():
        return tuple(MODES).index(controls.value)

    def redraw():
        mode = active_mode()
        available = np.isfinite(result["lo"][mode]).any()
        intervals.set_enabled(available)
        if not np.isfinite(result["covariance"][mode]).any():
            message = "Covariance is undefined for these controls. Choose GMD2 only."
        elif job.extra["replicates"] and not available:
            message = "No bootstrap intervals are available. Try a shorter block length."
        else:
            message = ""
        status.set_text(message)
        status.set_visibility(bool(message))
        replace_plot_traces(chart, spectra_figure(result, mode, available and intervals.value))

    controls.on_value_change(redraw)
    intervals.on_value_change(redraw)
    redraw()
    ui.button("Download spectra (CSV)", icon="download", on_click=lambda: download_csv(result, active_mode())).props("flat")


def build(jobs):
    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Compare electron spectra associated with selected ion TOF peaks.", view=view)
    if shared.SERVER:
        ui.label("This panel runs on a local server.").classes("vmi-caption")
        return

    def submit():
        try:
            view.attach(jobs.submit(spectra_job(archive.value, gates.value, replicates.value, block.value)))
        except (OSError, ValueError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    with theme.panel_card():
        archive = persist(path_input("TOF–electron covariance archive", browse="file", filters=[".h5", ".hdf5"]),
                          f"{SETTINGS_KEY}.archive")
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
