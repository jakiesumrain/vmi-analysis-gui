"""Manual panel for comparing a paired-shot feature across delays."""

import csv
import io
import json
from pathlib import Path
import sys

from nicegui import ui
import plotly.graph_objects as go

from vmi_analysis.delay_feature_covariance import (DEFAULT_ELECTRON_BAND, DEFAULT_ION_GATE, DEFAULT_LAG,
                                                  RESULT_NAME, validate_options)
from vmi_analysis.ion_gated_electron_spectra import DEFAULT_BLOCK, DEFAULT_REPLICATES, DEFAULT_SEED
from vmi_analysis.ion_pipeline import MM_PER_PS

from .. import shared, theme
from ..centroid_plots import SERIES_COLORS, _style, plot_options, style_delay_scan_fonts
from ..jobs import Job, ResourceBusyError
from .common import JobView, action_bar, field_grid, num_input, persist
from .ion_pipeline import bind_delay_ticks, delay_axis_layout
from .ion_pipeline_options import integer
from .picker import LocalFilePicker
from .shot_covariance import covariance_plot


JOB_NAME = "Delay-feature test"
SETTINGS_KEY = "delay_feature_covariance"


def delay_feature_job(folders, ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block):
    cwd = shared.workspace_root()
    runs = [shared.checked_path(line.strip().strip('"'), cwd=cwd)
            for line in (folders or "").splitlines() if line.strip().strip('"')]
    if not runs:
        raise ValueError("Choose at least one covariance run folder.")
    for path in runs:
        if not path.is_dir():
            raise ValueError(f"Choose an existing covariance run folder. {path}")
    if len(set(runs)) != len(runs):
        raise ValueError("Enter each independent scan folder once.")
    if None in (*ion_gate, *electron_band):
        raise ValueError("Enter both bounds for the ion TOF gate and electron energy band.")
    lag = integer(lag, "shifted-shot lag")
    replicates = integer(replicates, "bootstrap draws")
    block = integer(block, "bootstrap block length")
    validate_options(ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block, DEFAULT_SEED)
    job = Job(JOB_NAME, cwd=str(cwd))
    output = shared.generated_dir() / f"delay-feature-{job.id}"
    job.cmd = [sys.executable, "-m", "vmi_analysis.delay_feature_covariance",
               *(f"--run={path}" for path in runs), "--ion-gate", *map(str, ion_gate),
               "--electron-band", *map(str, electron_band), "--lag", str(lag), "--replicates", str(replicates),
               "--block", str(block), "--output-dir", str(output)]
    for flag, value in (("--reference-mm", reference_mm), ("--zero-mm", zero_mm)):
        if value is not None:
            job.cmd += [flag, str(value)]
    job.extra["result"] = str(output / RESULT_NAME)
    return job


def scan_name(scan, index):
    return f"Scan {index + 1} · {Path(scan['path']).name}"


def add_interval(figure, xs, lows, highs, color, group):
    if not any(low is not None for low in lows):
        return
    red, green, blue = (int(color[start:start + 2], 16) for start in (1, 3, 5))
    for values, fill in ((lows, "none"), (highs, "tonexty")):
        figure.add_scatter(x=xs, y=values, mode="lines", line=dict(width=0), fill=fill,
                           fillcolor=f"rgba({red},{green},{blue},0.18)", legendgroup=group,
                           showlegend=False, hoverinfo="skip")


def feature_figures(report):
    matched, shifted, difference = go.Figure(), go.Figure(), go.Figure()
    zero, lag = report["zero_mm"] or 0, report["lag"]
    unit = "shot" if lag == 1 else "shots"
    offsets = (("lag_matched", "Matched subset", "solid"),
               ("lag_minus", f"Electron −{lag} {unit}", "dash"),
               ("lag_plus", f"Electron +{lag} {unit}", "dot"))
    positions = []
    for index, scan in enumerate(report["runs"]):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        name = scan_name(scan, index)
        rows = scan["acquisitions"]
        xs = [row["delay_mm"] for row in rows]
        positions.extend(xs)
        add_interval(matched, xs, [row["lo95"] for row in rows], [row["hi95"] for row in rows], color, name)
        matched.add_scatter(x=xs, y=[row["correlation"] for row in rows], mode="lines+markers",
                            name=name, legendgroup=name, line=dict(color=color),
                            customdata=[row["paired_shots"] for row in rows],
                            hovertemplate="%{x:.6g} mm<br>Partial r %{y:+.3f}<br>%{customdata} paired shots")
        for offset, (key, label, dash) in enumerate(offsets):
            trace_color = SERIES_COLORS[(index + offset) % len(SERIES_COLORS)]
            shifted.add_scatter(x=xs, y=[row[key] for row in rows], name=f"{index + 1} · {label}",
                                mode="lines+markers", line=dict(color=trace_color, dash=dash),
                                customdata=[row["lag_shots"] for row in rows],
                                hovertemplate="%{x:.6g} mm<br>r %{y:+.3f}<br>%{customdata} common shots")
        if "reference_correlation" in scan:
            difference.add_scatter(x=xs, y=[row.get("delta_r") for row in rows], name=name,
                                   mode="lines+markers", line=dict(color=color))

    reference = report["reference_mm"]
    if reference is not None:
        summary = report["differences"]
        xs = [row["delay_mm"] for row in summary]
        color = "#172c43"
        if len(report["runs"]) > 1:
            add_interval(difference, xs, [row["lo95"] for row in summary], [row["hi95"] for row in summary],
                         color, "Mean paired change")
            difference.add_scatter(x=xs, y=[row["mean_delta_r"] for row in summary], name="Mean paired change",
                                   mode="lines+markers", legendgroup="Mean paired change", line=dict(color=color, width=3),
                                   customdata=[row["repeats"] for row in summary],
                                   hovertemplate="%{x:.6g}<br>Mean Δr %{y:+.3f}<br>%{customdata} paired scans")
        difference.add_vline(x=reference, line_dash="dot", line_color=color)

    figures = [(matched, "GMD2-adjusted correlation (r)"), (shifted, "Shifted-shot correlation (r)")]
    if reference is not None:
        figures.append((difference, "Change from reference (Δr)"))
    for figure, ytitle in figures:
        figure.add_scatter(x=[None], y=[None], xaxis="x2", showlegend=False, hoverinfo="skip")
        _style(figure, "")
        figure.update_layout(yaxis=dict(title_text=ytitle, zeroline=True, automargin=True), height=460,
                             showlegend=True, margin=dict(l=88, r=34, t=104, b=110),
                             legend=dict(orientation="h", xref="container", x=0.5, xanchor="center",
                                         yref="container", y=0, yanchor="bottom"),
                             **delay_axis_layout(positions, zero_mm=zero))
        style_delay_scan_fonts(figure)
    return [figure for figure, _ in figures]


def download_results(report, *, paired=False):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    zero = report["zero_mm"] or 0
    settings_fields = ("ion_lo_ns", "ion_hi_ns", "electron_lo_ev", "electron_hi_ev", "bootstrap_draws", "block_shots")
    settings = (*report["ion_gate"], *report["electron_band"], report["replicates"], report["block"])
    if paired:
        fields = ("delay_mm", "mean_delta_r", "repeats", "lo95", "hi95")
        writer.writerow((*fields, "delay_ps", "reference_mm", *settings_fields))
        for row in report["differences"]:
            delay_ps = (row["delay_mm"] - zero) / MM_PER_PS
            writer.writerow((*(row[key] for key in fields), delay_ps,
                             report["reference_mm"], *settings))
    else:
        fields = ("archive", "delay_mm", "paired_shots", "correlation", "lo95", "hi95",
                  "lag_shots", "lag_matched", "lag_minus", "lag_plus", "delta_r")
        writer.writerow(("scan", *fields, "delay_ps", "lag", "reference_mm", *settings_fields))
        for scan in report["runs"]:
            rows = scan["acquisitions"]
            for row in rows:
                delay_ps = (row["delay_mm"] - zero) / MM_PER_PS
                writer.writerow((scan["path"], *(row.get(key) for key in fields), delay_ps,
                                 report["lag"], report["reference_mm"], *settings))
    name = "delay-feature-paired-changes.csv" if paired else "delay-feature-acquisitions.csv"
    ui.download.content(stream.getvalue(), name, "text/csv")


def show_results(job):
    if job.status != "done":
        return
    report = json.loads(Path(job.extra["result"]).read_text(encoding="utf-8"))
    scans = report["runs"]
    rows = [row for scan in scans for row in scan["acquisitions"]]
    ion_lo, ion_hi = report["ion_gate"]
    electron_lo, electron_hi = report["electron_band"]
    ui.label(f"{len(rows)} acquisitions · {len(scans)} scans · Ion gate {ion_lo:g}–{ion_hi:g} ns · "
             f"Electron band {electron_lo:g}–{electron_hi:g} eV").classes("vmi-caption")
    figures = feature_figures(report)
    zero_mm = report["zero_mm"] or 0

    theme.form_section("Matched-shot feature by delay")
    if report["replicates"]:
        ui.label("Shading shows pointwise 95% intervals from paired shot blocks.").classes("vmi-caption")
    covariance_plot(figures[0], zero_mm=zero_mm, min_height=340)
    theme.form_section("Shifted-shot control")
    ui.label("All three offsets use the same ion rows. Shifts stay within contiguous shots.").classes("vmi-caption")
    covariance_plot(figures[1], zero_mm=zero_mm, min_height=340)
    if report["reference_mm"] is not None:
        theme.form_section("Change from the paired reference")
        with_reference = sum("reference_correlation" in scan for scan in scans)
        ui.label(f"{with_reference} of {len(scans)} scans contain a usable reference at {report['reference_mm']:g} mm. "
                 "Pointwise mean intervals use paired scans at stages with at least two repeats.").classes("vmi-caption")
        chart = ui.plotly(plot_options(figures[2])).classes("w-full min-w-0")
        bind_delay_ticks(chart, zero_mm)
    with ui.row().classes("items-center gap-2"):
        ui.button("Download acquisitions (CSV)", icon="download", on_click=lambda: download_results(report)).props("flat")
        if report["reference_mm"] is not None:
            ui.button("Download paired changes (CSV)", icon="download",
                      on_click=lambda: download_results(report, paired=True)).props("flat")


def build(jobs):
    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Track an ion and electron feature across delays and repeat scans.", view=view)
    if shared.SERVER:
        ui.label("This panel runs on a local server.").classes("vmi-caption")
        return

    async def browse():
        lines = (folders.value or "").splitlines()
        path = await LocalFilePicker(start=lines[-1] if lines else "", mode="dir")
        if path:
            folders.value = "\n".join((*lines, str(path)))

    def submit():
        try:
            view.attach(jobs.submit(delay_feature_job(folders.value, (ion_lo.value, ion_hi.value),
                                                       (electron_lo.value, electron_hi.value), lag.value,
                                                       reference.value, zero.value, replicates.value, block.value)))
        except (OSError, ValueError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    def number(key, label, value, *, step="any"):
        return persist(num_input(label, value, step=step), f"{SETTINGS_KEY}.{key}")

    with theme.panel_card():
        folders = persist(ui.textarea("Covariance run folders (one per independent scan)")
                          .props("outlined dense rows=3").classes("w-full"), f"{SETTINGS_KEY}.folders")
        ui.button("Add run folder", icon="folder_open", on_click=browse).props("flat")
        theme.form_section("Feature windows")
        with field_grid():
            ion_lo = number("ion_lo", "Ion TOF min (ns)", DEFAULT_ION_GATE[0])
            ion_hi = number("ion_hi", "Ion TOF max (ns)", DEFAULT_ION_GATE[1])
            electron_lo = number("electron_lo", "Electron energy min (eV)", DEFAULT_ELECTRON_BAND[0])
            electron_hi = number("electron_hi", "Electron energy max (eV)", DEFAULT_ELECTRON_BAND[1])
        theme.form_section("Reference and uncertainty")
        with field_grid():
            reference = number("reference_mm", "Reference stage (mm, optional)", None)
            zero = number("zero_mm", "Position at zero delay (mm)", 0)
        with field_grid(3):
            lag = number("lag", "Shifted-shot lag (shots)", DEFAULT_LAG, step=1)
            replicates = number("replicates", "Bootstrap draws (0 = off)", DEFAULT_REPLICATES, step=1)
            block = number("block", "Bootstrap block length (shots)", DEFAULT_BLOCK, step=1)
        with action_bar(view, label="Test delay feature", on_click=submit):
            pass
    view.place_console()
