"""Manual plots of ion and electron counts against paired GMD2 readings."""

import csv
from pathlib import Path
import sys

from nicegui import ui
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vmi_analysis.gmd2_shot_counts import CSV_NAME, LABELS, SOURCES, log_power_fit, power_amplitude, validate_tof_range
from vmi_analysis.shot_pairing import REPORT_NAME

from .. import shared, theme
from ..centroid_plots import SERIES_COLORS, _style, plot_options
from ..jobs import Job
from .common import JobView, action_bar, field_grid, file_url, num_input, path_input, persist
from .ion_pipeline import resizable_delay_plot


JOB_NAME = "GMD2 Shot Counts"
SETTINGS_KEY = "gmd2_shot_counts"
ION_SOURCES = {"both": "Raw hits and clusters", "pixels": "Raw hits", "clusters": "Clusters"}


def counts_job(pairing, ion_dump, ion_metadata, electron_checkpoint, ion_source, tof_min=None, tof_max=None):
    cwd = shared.workspace_root()
    validate_tof_range(tof_min, tof_max)

    def existing_file(value, label):
        if not value or not str(value).strip():
            raise ValueError(f"Choose {label}.")
        path = shared.checked_path(str(value).strip(), cwd=cwd)
        if not path.is_file():
            raise ValueError(f"Choose an existing file for {label}.")
        return path

    pairing = existing_file(pairing, "the Shot Pairing report")
    ion_dump = existing_file(ion_dump, "the LUNA dump or segment collection")
    electron = existing_file(electron_checkpoint, "the raw Centroiding checkpoint")
    if ion_source not in SOURCES:
        raise ValueError("Choose raw hits, clusters, or both.")
    job = Job(JOB_NAME, cwd=str(cwd))
    output = shared.checked_path(shared.generated_dir() / f"gmd2-shot-counts-{job.id}", write=True)
    job.cmd = [sys.executable, "-m", "vmi_analysis.gmd2_shot_counts", "--pairing", str(pairing),
               "--ion-dump", str(ion_dump), "--electron-checkpoint", str(electron), "--ion-source", ion_source,
               "--output-dir", str(output)]
    if ion_dump.suffix.lower() != ".json":
        metadata = existing_file(ion_metadata or ion_dump.with_name(f"{ion_dump.stem}_metadata.h5"),
                                 "the matching ion acquisition metadata")
        job.cmd += ["--ion-metadata", str(metadata)]
    for flag, limit in (("--tof-min", tof_min), ("--tof-max", tof_max)):
        if limit is not None:
            job.cmd += [flag, str(limit)]
    job.extra.update(counts_csv=str(output / CSV_NAME), ion_source=ion_source, tof_min=tof_min, tof_max=tof_max)
    return job


def _power_fit(gmd2, counts, *, log_log):
    try:
        log_amplitude, exponent = log_power_fit(gmd2, counts)
    except ValueError:
        return [], [], "Fit needs two distinct positive GMD2 readings with positive counts"
    fit_x = np.geomspace(min(gmd2), max(gmd2), num=2 if log_log else 100)
    fit_y = np.exp(log_amplitude + exponent * np.log(fit_x))
    equation = "log(yield) = log(a) + b × log(GMD2)" if log_log else "yield = a × GMD2<sup>b</sup>"
    amplitude = power_amplitude(log_amplitude)
    amplitude_label = f"a = {amplitude:.4g}" if amplitude is not None else f"log(a) = {log_amplitude:.4g}"
    label = f"{equation}<br>{amplitude_label} · b = {exponent:.4g}"
    return fit_x.tolist(), fit_y.tolist(), label


def count_figure(rows, source, *, log_log=False):
    columns = (*SOURCES[source], "electrons")
    figure = make_subplots(rows=len(columns), cols=1, shared_xaxes=True, vertical_spacing=0.055)
    gmd2 = [float(row["gmd2_na"]) for row in rows]
    frames = [[int(row["ion_frame"]), row["camera_file"], int(row["camera_row"])] for row in rows]
    for index, key in enumerate(columns, start=1):
        counts = [int(row[key]) for row in rows]
        valid = [i for i, (reading, count) in enumerate(zip(gmd2, counts, strict=True)) if reading > 0 and count > 0]
        fit_gmd2 = [gmd2[i] for i in valid]
        fit_counts = [counts[i] for i in valid]
        x, y, shot_ids = gmd2, counts, frames
        if log_log:
            x, y, shot_ids = fit_gmd2, fit_counts, [frames[i] for i in valid]
        color = SERIES_COLORS[index - 1]
        figure.add_trace(go.Scattergl(x=x, y=y, customdata=shot_ids,
                                      mode="markers", marker=dict(size=5, opacity=0.65, color=color),
                                      hovertemplate="GMD2 %{x:.5g} nA<br>Count %{y}<br>Ion frame %{customdata[0]}"
                                                    "<br>%{customdata[1]} · row %{customdata[2]}<extra></extra>"),
                         row=index, col=1)
        fit_x, fit_y, fit_label = _power_fit(fit_gmd2, fit_counts, log_log=log_log)
        if fit_x:
            figure.add_trace(go.Scatter(x=fit_x, y=fit_y, mode="lines",
                                        line=dict(color="black", width=2.5, dash="solid"),
                                        hovertemplate=fit_label + "<extra></extra>"), row=index, col=1)
            fit_label += f" · {len(valid):,} of {len(rows):,} shots"
        figure.add_annotation(x=0.02, y=0.97, xref="x domain", yref="y domain", xanchor="left",
                              yanchor="top", align="left", text=fit_label, showarrow=False, row=index, col=1)
        figure.update_yaxes(title_text=LABELS[key], type="log" if log_log else "linear",
                            rangemode="normal" if log_log else "tozero", row=index, col=1)
    figure.update_xaxes(type="log" if log_log else "linear")
    figure.update_xaxes(title_text="GMD2 (nA)", row=len(columns), col=1)
    _style(figure, "")
    return figure.update_layout(height=225 * len(columns) + 60, showlegend=False,
                                margin=dict(l=80, r=24, t=15, b=55))


def _results(job):
    if job.status != "done":
        return
    path = shared.checked_path(job.extra["counts_csv"])
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    plotted = [row for row in rows if row["electrons"] != ""]
    ui.label(f"{len(plotted):,} of {len(rows):,} paired shots plotted").classes("vmi-subtitle")
    limits = [f"{sign} {job.extra[key]:g}" for key, sign in (("tof_min", "≥"), ("tof_max", "≤"))
              if job.extra.get(key) is not None]
    if limits:
        ui.label(f"Ion TOF {' and '.join(limits)} ns").classes("vmi-caption")
    if len(plotted) != len(rows):
        ui.label("The plots omit camera frames that Centroiding skipped or failed to process.").classes("vmi-caption")
    source = job.extra["ion_source"]
    log_log = ui.switch("Log–log axes")
    ui.label("Each fit uses shots with positive GMD2 and positive counts in that series.").classes("vmi-caption")
    figure = count_figure(plotted, source)
    chart = resizable_delay_plot(figure, default_height=figure.layout.height, settings_prefix=f"{SETTINGS_KEY}.plot")

    def update_axes(event):
        figure = count_figure(plotted, source, log_log=event.value).update_layout(height=None, autosize=True)
        chart.update_figure(plot_options(figure))

    log_log.on_value_change(update_axes)
    url = file_url(path)
    ui.button("Download shot counts", icon="download",
              on_click=lambda: ui.download.from_url(url, filename=CSV_NAME)).props("flat")


def build(jobs):
    view = JobView(jobs, job_name=JOB_NAME, results_builder=_results)
    theme.panel_header(JOB_NAME, "Compare ion and electron counts against GMD2 for the same paired shots.", view=view)

    def use_latest_pairing():
        reports = shared.generated_dir().glob(f"shot-pairing-*/{REPORT_NAME}")
        try:
            path = max((shared.checked_path(path) for path in reports),
                       key=lambda path: path.stat().st_mtime_ns, default=None)
        except OSError as exc:
            ui.notify(str(exc), type="warning")
            return
        if path is None:
            ui.notify("Run Ion–Electron Shot Pairing first, or choose a saved report.", type="warning")
            return
        fields["pairing"].value = str(path)

    def run():
        try:
            view.attach(jobs.submit(counts_job(**{key: field.value for key, field in fields.items()})))
        except (OSError, ValueError) as exc:
            ui.notify(str(exc), type="warning")

    with theme.panel_card():
        with field_grid():
            fields = {
                "pairing": path_input("Shot Pairing report (.json)", browse="file"),
                "electron_checkpoint": path_input("Raw Centroiding checkpoint (.h5)", browse="file"),
                "ion_dump": path_input("LUNA dump (.h5 or .segments.json)", browse="file"),
                "ion_metadata": path_input("Ion metadata (standalone dumps)", browse="file",
                                           placeholder="Defaults to the dump's _metadata.h5"),
            }
        with field_grid(3):
            fields["ion_source"] = ui.select(ION_SOURCES, value="both", label="Ion counts").props("outlined dense")
            fields["tof_min"] = num_input("TOF minimum (ns)", None, min=0, step="any").props("placeholder=Unbounded")
            fields["tof_max"] = num_input("TOF maximum (ns)", None, min=0, step="any").props("placeholder=Unbounded")
        for key, field in fields.items():
            persist(field, f"{SETTINGS_KEY}.{key}")
        with action_bar(view, label="Plot shot counts", on_click=run):
            ui.button("Use latest shot pairing", on_click=use_latest_pairing).props("flat")
    view.place_console()
