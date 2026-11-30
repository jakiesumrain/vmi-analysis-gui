"""Workbench panel for a gated ion momentum delay scan."""

import csv
import json
from pathlib import Path
import sys

from nicegui import ui

from vmi_analysis.ion_delay_scan import CSV_NAME, FIGURE_NAME, validate
from vmi_analysis.ion_momenta import DEFAULT_MM_PER_PIXEL
from vmi_analysis.ion_pipeline import MM_PER_PS, positions

from .. import shared, theme
from ..agent_panels import PanelOperation, boolean, number, resolve_path
from ..jobs import Job
from .common import (JobView, action_bar, adopt_agent_form, field_grid, file_url, num_input,
                     open_folder_button, path_input, persist, zoomable_image)
from .ion_pipeline import _capture_progress
from .ion_pipeline_options import LUNA_DEFAULTS, WSL_FIELDS, integer, luna_settings, options_form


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


def show_results(job):
    output = shared.checked_path(job.extra["output"])
    table = output / CSV_NAME
    if not table.is_file():
        return
    with table.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    ui.label(f"{sum(row['status'] == 'OK' for row in rows):,} of {len(rows):,} delay positions "
             "with gated measurements").classes("vmi-caption")
    with ui.row().classes("items-center"):
        url = file_url(table)
        ui.button("Download scan CSV", icon="download",
                  on_click=lambda: ui.download.from_url(url, filename=table.name)).props("flat")
        if not shared.SERVER:
            open_folder_button(output, "Open output folder")
    with theme.panel_card():
        theme.form_section("Mean kinetic-energy proxy across the scan")
        zoomable_image(file_url(output / FIGURE_NAME)).classes("w-full max-w-5xl")
    with theme.panel_card():
        theme.form_section("Transverse momentum by delay")
        if not rows:
            return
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
                    zoomable_image(file_url(output / row["image"])).classes("w-full max-w-3xl")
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
            pass
    view.place_console()
