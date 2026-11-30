"""Workbench panel for a gated ion momentum delay scan."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
from nicegui import ui

from vmi_analysis.ion_delay_scan import COLUMNS, CSV_NAME, ENERGY_LABEL, FIGURE_NAME, validate
from vmi_analysis.ion_momenta import DEFAULT_MM_PER_PIXEL
from vmi_analysis.ion_pipeline import MM_PER_PS, positions

from .. import shared, theme
from ..agent_panels import PanelOperation, boolean, number, resolve_path
from ..centroid_plots import _style, plot_options
from ..jobs import TERMINAL, Job
from .common import (JobView, action_bar, adopt_agent_form, field_grid, file_url, num_input,
                     open_folder_button, path_input, persist, zoomable_image)
from .ion_pipeline import _capture_progress, delay_ticks
from .ion_pipeline_options import LUNA_DEFAULTS, WSL_FIELDS, integer, luna_settings, options_form
from .picker import LocalFilePicker


JOB_NAME = "Ion Delay Scan"
SETTINGS_KEY = "ion_delay_scan"
FIELDS = (
    ("tof_low", "TOF minimum (ns)", None),
    ("tof_high", "TOF maximum (ns)", None),
    ("mass_u", "Ion mass (u)", None),
    ("center_x", "Detector center X (px)", None),
    ("center_y", "Detector center Y (px)", None),
    ("mm_per_pixel", "Detector scale (mm/px)", DEFAULT_MM_PER_PIXEL),
    ("zero_mm", "Position at zero delay (mm)", 0),
)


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
    job = Job(JOB_NAME, cwd=str(shared.workspace_root()))
    output = shared.checked_path(parent / f"ion-delay-scan-{job.id}", write=True)
    job.cmd = [sys.executable, "-m", "vmi_analysis.ion_delay_scan", "--input", str(source),
               "--output-dir", str(output), "--settings", json.dumps(options, allow_nan=False)]
    job.reads = [str(path) for path in inputs]
    job.extra.update(output=str(output), scan_csv=str(output / CSV_NAME), scan_plot=str(output / FIGURE_NAME),
                     panel_form=dict(options, input=str(source), output=str(parent)))
    job.consume_output = _capture_progress
    return job


def prepare(jobs, params):
    source = resolve_path(params.get("input"))
    parent = resolve_path(params.get("output"), write=True)
    saved = shared.settings_store()
    job = scan_job(source, parent, params | {key: saved.get(f"{SETTINGS_KEY}.{key}", "") for key in WSL_FIELDS})
    form = job.extra["panel_form"]
    return job, {"Scan root": str(source), "Delay positions": len(job.reads),
                 "Run folder": job.extra["output"],
                 **{label: form[key] for key, label, _ in FIELDS},
                 "LUNA and execution settings": {key: form[key] for key in
                                                 (*LUNA_DEFAULTS, "workers", "keep_dumps")}}


def agent_operations():
    parameters = {
        "input": {"type": "path", "description": "Root with one subfolder per delay position"},
        "output": {"type": "path", "description": "Parent directory for the run outputs"},
        "workers": {"type": "integer", "default": 1},
        "keep_dumps": {"type": "boolean", "default": False},
        **{key: {"type": "number", "description": label, **({"default": default} if default is not None else {})}
           for key, label, default in FIELDS},
        **{key: {"type": "boolean" if isinstance(default, bool) else
                 "integer" if isinstance(default, int) else "string", "default": default}
           for key, default in LUNA_DEFAULTS.items()},
    }
    description = {"panel": JOB_NAME, "manual": JOB_NAME, "parameters": parameters,
                   "summary": "Dump a TPX3 delay scan and plot gated transverse momentum and mean energy proxy."}
    return (PanelOperation(SETTINGS_KEY, description, prepare, (JOB_NAME,), outputs=("scan_csv", "scan_plot")),)


def time_ticks(low, high, zero_mm):
    positions_mm, labels = delay_ticks(low - zero_mm, high - zero_mm)
    return [position + zero_mm for position in positions_mm], labels


def scan_figure(rows, zero_mm):
    positions_mm = [float(row["delay_mm"]) for row in rows]
    energies = [float(row["mean_energy_proxy"]) if row["mean_energy_proxy"] else None for row in rows]
    figure = go.Figure(go.Scatter(
        x=positions_mm, y=energies, mode="lines+markers", connectgaps=False,
        customdata=[[row["folder"], float(row["delay_ps"]), row["count"]] for row in rows],
        hovertemplate="%{customdata[0]}<br>%{x:.6g} mm · %{customdata[1]:.6g} ps"
                      "<br>Mean kinetic-energy proxy %{y:.6g}<br>N = %{customdata[2]}<extra></extra>",
    ))
    figure.add_scatter(x=[None], y=[None], xaxis="x2", hoverinfo="skip", showlegend=False)
    _style(figure, "")
    low, high = min(positions_mm), max(positions_mm)
    padding = (high - low) * 0.06 or MM_PER_PS
    bounds = [low - padding, high + padding]
    tickvals, ticktext = time_ticks(*bounds, zero_mm)
    figure.update_layout(
        height=460, margin=dict(l=75, r=30, t=70, b=65),
        xaxis=dict(side="top", title_text="Delay position (mm)", range=bounds, automargin=True),
        xaxis2=dict(side="bottom", title_text="Delay time (ps)", overlaying="x", matches="x",
                    showgrid=False, tickmode="array", tickvals=tickvals, ticktext=ticktext, automargin=True),
        yaxis=dict(title_text=ENERGY_LABEL, automargin=True),
    )
    if all(energy is None for energy in energies):
        figure.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                              text="No gated momentum measurements")
    return figure


def scan_plot(rows):
    if not rows:
        return
    zero_mm = float(rows[0]["delay_mm"]) - float(rows[0]["delay_ps"]) * MM_PER_PS
    chart = ui.plotly(plot_options(scan_figure(rows, zero_mm))).classes("w-full")

    def update_ticks(event):
        tickvals, ticktext = time_ticks(*event.args, zero_mm)
        chart.run_plot_method("relayout", {"xaxis2.tickvals": tickvals, "xaxis2.ticktext": ticktext})

    chart.on("plotly_relayout", update_ticks, js_handler=fr"""event => {{
        if (event && Object.keys(event).some(key => /^xaxis2?\.(range|autorange)/.test(key))) {{
            emit(getHtmlElement({chart.id})._fullLayout.xaxis.range);
        }}
    }}""")


def momentum_figure(row, edges, counts):
    energy = row["mean_energy_proxy"]
    value = f"{float(energy):.6g} (momentum a.u. squared)" if energy else "unavailable"
    figure = go.Figure(go.Heatmap(
        x=edges.tolist(), y=edges.tolist(), z=counts.tolist(), colorscale="Viridis", zmin=0,
        colorbar=dict(title="Counts per bin"),
        hovertemplate="pₓ %{x:.6g} a.u.<br>pᵧ %{y:.6g} a.u.<br>%{z:,} counts<extra></extra>",
    ))
    _style(figure, "")
    figure.update_layout(height=550, margin=dict(l=65, r=35, t=25, b=55))
    figure.update_xaxes(title_text="pₓ (a.u.)", constrain="domain")
    figure.update_yaxes(title_text="pᵧ (a.u.)", constrain="domain", scaleanchor="x", scaleratio=1)
    if not int(row["count"]):
        figure.add_annotation(x=0, y=0, showarrow=False, text="No hits in the TOF gate", font=dict(color="white"))
    title = (f"{row['folder']} · {float(row['delay_mm']):.6g} mm · {float(row['delay_ps']):.6g} ps"
             f" · N = {int(row['count']):,} · Mean kinetic-energy proxy = {value}")
    return title, figure


def read_scan(output):
    table = shared.checked_path(output / CSV_NAME)
    if not table.is_relative_to(output) or not table.is_file():
        raise ValueError(f"Select a scan run folder containing {CSV_NAME}.")
    with table.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not rows or not set(COLUMNS).issubset(reader.fieldnames or ()):
        raise ValueError("The saved scan CSV is empty or missing required columns.")
    try:
        for row in rows:
            number(float(row["delay_mm"]))
            number(float(row["delay_ps"]))
            if row["mean_energy_proxy"]:
                number(float(row["mean_energy_proxy"]))
            if row["image"]:
                image = Path(row["image"])
                if image.name != row["image"] or image.suffix.lower() != ".png" or int(row["count"]) < 0:
                    raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("The saved scan CSV contains invalid result values.") from exc
    return table, rows


def show_results(job):
    output = shared.checked_path(job.extra["output"])
    if (output / CSV_NAME).is_file():
        table, rows = read_scan(output)
        render_results(output, table, rows, job.extra.get("panel_form", {}))


def render_results(output, table, rows, settings):
    ui.label(f"{output.name} · {sum(row['status'] == 'OK' for row in rows):,} of {len(rows):,} delay positions "
             "with gated measurements").classes("vmi-caption")
    with ui.row().classes("items-center"):
        url = file_url(table)
        ui.button("Download scan CSV", icon="download",
                  on_click=lambda: ui.download.from_url(url, filename=table.name)).props("flat")
        if not shared.SERVER:
            open_folder_button(output, "Open output folder")
    with theme.panel_card():
        theme.form_section("Mean kinetic-energy proxy across the scan")
        scan_plot(rows)
    with theme.panel_card():
        theme.form_section("Transverse momentum by delay")
        if "tof_low" in settings and "tof_high" in settings:
            ui.label(f"TOF gate {settings['tof_low']:.6g}–{settings['tof_high']:.6g} ns").classes("vmi-caption")
        labels = {index: f"{float(row['delay_ps']):.6g} ps · {float(row['delay_mm']):.6g} mm · {row['folder']}"
                  for index, row in enumerate(rows)}
        selected = next((i for i, row in enumerate(rows) if row["status"] == "OK"), 0)
        control = ui.select(labels, value=selected, label="Delay position").props("outlined dense").classes("w-full")
        preview = ui.column().classes("w-full")

        def draw():
            row = rows[control.value]
            preview.clear()
            with preview:
                if row["image"]:
                    image_path = shared.checked_path(output / row["image"])
                    histogram = shared.checked_path((output / row["image"]).with_suffix(".npz"))
                    if histogram.is_relative_to(output) and histogram.is_file():
                        with np.load(histogram, allow_pickle=False) as data:
                            title, figure = momentum_figure(row, data["edges"], data["counts"])
                        ui.label(title).classes("vmi-caption")
                        ui.plotly(plot_options(figure)).classes("w-full max-w-4xl")
                    elif image_path.is_relative_to(output) and image_path.is_file():
                        zoomable_image(file_url(image_path)).classes("w-full max-w-3xl")
                    else:
                        ui.label("The saved momentum map is unavailable for this delay.").classes("vmi-caption")
                else:
                    ui.label(row["status"]).classes("vmi-caption")

        control.on_value_change(draw)
        draw()


def build(jobs):
    widgets = {}

    def save(field, key):
        widgets[key] = persist(field, f"{SETTINGS_KEY}.{key}")
        return field

    def restore(job):
        form = adopt_agent_form(job, SETTINGS_KEY)
        for key in widgets.keys() & form.keys():
            widgets[key].value = form[key]

    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results, attach_builder=restore)
    theme.panel_header(JOB_NAME, "Track the transverse momentum and mean kinetic-energy proxy of a TOF-gated ion.", view=view)

    def submit():
        try:
            values = {key: field.value for key, field in widgets.items()}
            if not values["input"].strip() or not values["output"].strip():
                raise ValueError("Choose the delay-scan root and output directory.")
            view.attach(jobs.submit(scan_job(values["input"].strip(), values["output"].strip(), values)))
        except (OSError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")

    async def show_saved():
        if view.job is not None and view.job.status not in TERMINAL:
            ui.notify("Wait for the current scan to finish before loading saved results.", type="info")
            return
        start = view.job.extra["output"] if view.job else widgets["output"].value
        chosen = await LocalFilePicker(start=start, mode="dir")
        if not chosen or (view.job is not None and view.job.status not in TERMINAL):
            return
        try:
            output = shared.checked_path(chosen)
            table, rows = read_scan(output)
            settings_path = shared.checked_path(output / "settings.json")
            settings = {}
            if settings_path.is_relative_to(output) and settings_path.is_file():
                try:
                    saved = json.loads(settings_path.read_text(encoding="utf-8"))
                except (UnicodeError, json.JSONDecodeError):
                    saved = {}
                if isinstance(saved, dict) and all(type(saved.get(key)) in (int, float)
                                                   for key in ("tof_low", "tof_high")):
                    settings = saved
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
        ui.label(f"Both TOF limits are inclusive. Delay time = (position − zero position) / {MM_PER_PS:g} mm/ps."
                 ).classes("vmi-caption")
        with action_bar(view, "Run ion delay scan", on_click=submit):
            ui.button("View saved results", icon="insights",
                      on_click=show_saved).props("flat color=secondary")
    view.place_console()
