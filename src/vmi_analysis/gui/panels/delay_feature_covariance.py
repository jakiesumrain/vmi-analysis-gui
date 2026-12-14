"""Manual panel for comparing a paired-shot feature across delays."""

import csv
import io
import json
from pathlib import Path
import sys

from nicegui import ui
import plotly.graph_objects as go

from vmi_analysis.delay_feature_covariance import (DEFAULT_ELECTRON_BAND, DEFAULT_ION_GATE, DEFAULT_LAG,
                                                  RESULT_NAME, SHIFT_KEYS, validate_options)
from vmi_analysis.ion_gated_electron_spectra import DEFAULT_BLOCK, DEFAULT_REPLICATES, DEFAULT_SEED, archive_candidates
from vmi_analysis.ion_pipeline import MM_PER_PS

from .. import shared, theme
from ..centroid_plots import SERIES_COLORS, _style, plot_options, style_delay_scan_fonts
from ..jobs import Job, ResourceBusyError
from .common import JobView, action_bar, field_grid, num_input, persist
from .ion_pipeline import bind_delay_ticks, delay_axis_layout
from .ion_pipeline_options import integer
from .picker import LocalFilePicker
from .shot_covariance import covariance_plot, replace_plot_traces, uncertainty_fields


JOB_NAME = "Delay-feature test"
SETTINGS_KEY = "delay_feature_covariance"


def delay_feature_job(folders, ion_gate, electron_band, lag, reference_mm, zero_mm, replicates, block):
    if shared.SERVER and shared.current_account() is None:
        raise shared.WorkspaceDenied("Sign in again to analyze covariance archives.")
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
    if shared.SERVER:
        groups = [[str(shared.checked_path(candidate)) for candidate in archive_candidates(path)] for path in runs]
        job.reads = [archive for group in groups for archive in group]
        job.cmd.extend(("--archive-groups", json.dumps(groups)))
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


def add_correlation(figure, xs, rows, key, name, color, dash, *, show_sigma, show_interval):
    shifted = key in SHIFT_KEYS
    prefix = f"{key}_" if shifted else ""
    if show_interval:
        add_interval(figure, xs, [row.get(prefix + "lo95") for row in rows],
                     [row.get(prefix + "hi95") for row in rows], color, name)
    count_key = "lag_shots" if shifted else "paired_shots"
    description = "common" if shifted else "paired"
    figure.add_scatter(x=xs, y=[row[key] for row in rows], mode="lines+markers", name=name, legendgroup=name,
                       line=dict(color=color, dash=dash), customdata=[row[count_key] for row in rows],
                       hovertemplate=f"%{{x:.6g}} mm<br>r %{{y:+.3f}}<br>%{{customdata}} {description} shots")
    if show_sigma:
        points = [(x, row[key], row[prefix + "se"]) for x, row in zip(xs, rows, strict=True)
                  if row[key] is not None and row.get(prefix + "se") is not None]
        if points:
            x, y, errors = zip(*points)
            figure.add_scatter(x=x, y=y, mode="markers", marker=dict(size=0, opacity=0), hoverinfo="skip",
                               legendgroup=name, showlegend=False,
                               error_y=dict(type="data", array=errors, color=color, thickness=1.4, width=3))


def style_feature_figure(figure, report, ytitle):
    positions = [row["delay_mm"] for scan in report["runs"] for row in scan["acquisitions"]]
    figure.add_scatter(x=[None], y=[None], xaxis="x2", showlegend=False, hoverinfo="skip")
    _style(figure, "")
    figure.update_layout(yaxis=dict(title_text=ytitle, zeroline=True, automargin=True), height=460,
                         showlegend=True, margin=dict(l=88, r=34, t=104, b=110),
                         legend=dict(orientation="h", xref="container", x=0.5, xanchor="center",
                                     yref="container", y=0, yanchor="bottom", groupclick="togglegroup"),
                         **delay_axis_layout(positions, zero_mm=report["zero_mm"] or 0))
    return style_delay_scan_fonts(figure)


def correlation_figure(report, *, shifted=False, show_sigma=False, show_interval=True):
    figure = go.Figure()
    lag = report["lag"]
    unit = "shot" if lag == 1 else "shots"
    labels = ("Matched subset", f"Electron −{lag} {unit}", f"Electron +{lag} {unit}")
    for index, scan in enumerate(report["runs"]):
        rows = scan["acquisitions"]
        xs = [row["delay_mm"] for row in rows]
        if shifted:
            for offset, (key, label, dash) in enumerate(zip(SHIFT_KEYS, labels, ("solid", "dash", "dot"), strict=True)):
                color = SERIES_COLORS[(index + offset) % len(SERIES_COLORS)]
                add_correlation(figure, xs, rows, key, f"{index + 1} · {label}", color, dash,
                                show_sigma=show_sigma, show_interval=show_interval)
        else:
            color = SERIES_COLORS[index % len(SERIES_COLORS)]
            add_correlation(figure, xs, rows, "correlation", scan_name(scan, index), color, "solid",
                            show_sigma=show_sigma, show_interval=show_interval)
    title = "Shifted-shot correlation (r)" if shifted else "GMD2-adjusted correlation (r)"
    return style_feature_figure(figure, report, title)


def reference_figure(report):
    figure = go.Figure()
    for index, scan in enumerate(report["runs"]):
        if "reference_correlation" in scan:
            rows = scan["acquisitions"]
            figure.add_scatter(x=[row["delay_mm"] for row in rows], y=[row.get("delta_r") for row in rows],
                               name=scan_name(scan, index), mode="lines+markers",
                               line=dict(color=SERIES_COLORS[index % len(SERIES_COLORS)]))
    color = "#172c43"
    if len(report["runs"]) > 1:
        summary = report["differences"]
        xs = [row["delay_mm"] for row in summary]
        add_interval(figure, xs, [row["lo95"] for row in summary], [row["hi95"] for row in summary],
                     color, "Mean paired change")
        figure.add_scatter(x=xs, y=[row["mean_delta_r"] for row in summary], name="Mean paired change",
                           mode="lines+markers", legendgroup="Mean paired change", line=dict(color=color, width=3),
                           customdata=[row["repeats"] for row in summary],
                           hovertemplate="%{x:.6g} mm<br>Mean Δr %{y:+.3f}<br>%{customdata} paired scans")
    figure.add_vline(x=report["reference_mm"], line_dash="dot", line_color=color)
    return style_feature_figure(figure, report, "Change from reference (Δr)")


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
        uncertainty = ("se", *(f"{key}_{stat}" for key in SHIFT_KEYS for stat in ("se", "lo95", "hi95")))
        writer.writerow(("scan", *fields, "delay_ps", "lag", "reference_mm", *settings_fields, *uncertainty))
        for scan in report["runs"]:
            rows = scan["acquisitions"]
            for row in rows:
                delay_ps = (row["delay_mm"] - zero) / MM_PER_PS
                writer.writerow((scan["path"], *(row.get(key) for key in fields), delay_ps,
                                 report["lag"], report["reference_mm"], *settings,
                                 *(row.get(key) for key in uncertainty)))
    name = "delay-feature-paired-changes.csv" if paired else "delay-feature-acquisitions.csv"
    ui.download.content(stream.getvalue(), name, "text/csv")


def show_correlation_plot(report, rows, *, shifted=False):
    prefixes = tuple(f"{key}_" for key in SHIFT_KEYS) if shifted else ("",)
    sigma_available = any(row.get(prefix + "se") is not None for row in rows for prefix in prefixes)
    interval_available = any(row.get(prefix + "lo95") is not None and row.get(prefix + "hi95") is not None
                             for row in rows for prefix in prefixes)
    sigma, interval = uncertainty_fields(report["replicates"], show_sigma=False,
                                         show_interval=interval_available and not shifted)
    if report["replicates"]:
        for field, available in ((sigma, sigma_available), (interval, interval_available)):
            if not available:
                field.disable()
                field.tooltip("Run the scan again with enough bootstrap draws and a block length that fits the shot runs.")

    def figure():
        return correlation_figure(report, shifted=shifted, show_sigma=sigma.value, show_interval=interval.value)

    chart = covariance_plot(figure(), zero_mm=report["zero_mm"] or 0, min_height=340)

    def update():
        replace_plot_traces(chart, figure())

    sigma.on_value_change(update)
    interval.on_value_change(update)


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
    theme.form_section("Matched-shot feature by delay")
    if report["replicates"]:
        ui.label("Uncertainty is estimated by resampling paired shot blocks.").classes("vmi-caption")
    show_correlation_plot(report, rows)
    theme.form_section("Shifted-shot control")
    ui.label("All three offsets use the same ion rows. Shifts stay within contiguous shots.").classes("vmi-caption")
    show_correlation_plot(report, rows, shifted=True)
    if report["reference_mm"] is not None:
        theme.form_section("Change from the paired reference")
        with_reference = sum("reference_correlation" in scan for scan in scans)
        ui.label(f"{with_reference} of {len(scans)} scans contain a usable reference at {report['reference_mm']:g} mm. "
                 "Pointwise mean intervals use paired scans at stages with at least two repeats.").classes("vmi-caption")
        chart = ui.plotly(plot_options(reference_figure(report))).classes("w-full min-w-0")
        bind_delay_ticks(chart, report["zero_mm"] or 0)
    with ui.row().classes("items-center gap-2"):
        ui.button("Download acquisitions (CSV)", icon="download", on_click=lambda: download_results(report)).props("flat")
        if report["reference_mm"] is not None:
            ui.button("Download paired changes (CSV)", icon="download",
                      on_click=lambda: download_results(report, paired=True)).props("flat")


def build(jobs):
    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Track an ion and electron feature across delays and repeat scans.", view=view)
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
