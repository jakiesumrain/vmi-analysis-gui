"""Inspect the three-way shot correspondence for a pair of delay folders."""

import json
from pathlib import Path
import sys

from nicegui import ui

from vmi_analysis.ion_pipeline_backend import DEFAULT_SHIFT, SHIFT_HELP
from vmi_analysis.shot_pairing import REPORT_NAME

from .. import shared, theme
from ..agent_panels import PanelOperation, require_completed_job, resolve_path
from ..jobs import Job
from .common import JobView, action_bar, adopt_agent_form, field_grid, num_input, path_input, persist
from .ion_pipeline_options import integer
from .ion_tof import FILTER_JOB_NAME


PANEL_NAME = "Ion–Electron Shot Pairing"
SETTINGS_KEY = "shot_pairing"
ROWS_PER_PAGE = 40
COLUMNS = (
    ("ion", "Ion frame"), ("ion_gap", "Ion gap (ms)"), ("slot", "Ion slot"),
    ("counter", "Camera counter"), ("row", "Camera row"), ("camera_gap", "Camera gap (ms)"),
    ("gmd", "GMD2 (nA)"), ("source", "GMD2 source frame"),
    ("residual", "Clock residual (µs)"), ("file", "Camera HDF5 file"),
)


def pairing_job(ion, electron, gmd_shift=DEFAULT_SHIFT):
    cwd = shared.workspace_root()
    if not all(isinstance(value, (str, Path)) and str(value).strip() for value in (ion, electron)):
        raise ValueError("Choose an ion data subfolder and an electron data subfolder.")
    ion, electron = (shared.checked_path(str(value).strip(), cwd=cwd) for value in (ion, electron))
    if not ion.is_dir() or not electron.is_dir():
        raise ValueError("Choose two existing data subfolders.")
    shift = integer(gmd_shift, "the GMD2 shift")
    job = Job(PANEL_NAME, cwd=str(cwd))
    output_dir = shared.checked_path(shared.generated_dir() / f"shot-pairing-{job.id}", write=True)
    report = shared.checked_path(output_dir / REPORT_NAME, write=True)
    job.cmd = [sys.executable, "-m", "vmi_analysis.shot_pairing", "--ion-dir", str(ion),
               "--electron-dir", str(electron), "--gmd-shift", str(shift), "--output-dir", str(output_dir)]
    job.extra.update(pairing_report=str(report), panel_form=dict(ion=str(ion), electron=str(electron), gmd_shift=shift))
    return job


def _prepare_agent(jobs, params):
    gate = None
    shift = params.get("gmd_shift", DEFAULT_SHIFT)
    if "tof_gate_job_id" in params:
        if "gmd_shift" in params:
            raise ValueError("Specify the GMD2 shift or an Ion TOF gate, one at a time.")
        gate = require_completed_job(jobs, params["tof_gate_job_id"], name=FILTER_JOB_NAME)
        shift = gate.extra.get("gmd_shift")
    job = pairing_job(resolve_path(params.get("ion")), resolve_path(params.get("electron")), shift)
    form = job.extra["panel_form"]
    summary = {"Ion data subfolder": form["ion"], "Electron data subfolder": form["electron"],
               "GMD2 shift (frames)": form["gmd_shift"]}
    if gate is not None:
        summary["Ion TOF gate job ID"] = gate.id
    return job, summary


def _read_report(job):
    path = shared.checked_path(job.extra["pairing_report"], cwd=job.cwd)
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _measure_pairing(_jobs, job, params):
    if params:
        raise ValueError("Use an empty set of measurement parameters for the shot pairing summary.")
    return _read_report(job)["summary"]


def agent_operations():
    description = {
        "panel": PANEL_NAME,
        "summary": "Match ion and electron timestamps and attach shifted GMD2 readings for one delay.",
        "parameters": {
            "ion": {"type": "path", "description": "Subfolder with prefixed, frame-numbered TPX3 files"},
            "electron": {"type": "path", "description": "Matching subfolder with timestamped electron HDF5 files"},
            "gmd_shift": {"type": "integer", "default": DEFAULT_SHIFT, "description": SHIFT_HELP},
            "tof_gate_job_id": {"type": "string", "description": "Optional completed Ion TOF GMD2 gate for the same "
                                                                "acquisition. Omit gmd_shift to reuse its shift."},
        },
        "measurements": {},
        "manual": PANEL_NAME,
    }
    return (PanelOperation("shot_pairing", description, _prepare_agent, (PANEL_NAME,),
                           outputs=("pairing_report",), measure_result=_measure_pairing),)


def _results(job):
    if job.status != "done":
        return
    try:
        report = _read_report(job)
    except (OSError, ValueError) as exc:
        ui.label(f"Could not read the shot pairing report. {exc}").classes("vmi-caption")
        return
    summary = report["summary"]
    ui.label(f'{summary["complete_triples"]:,} complete triples from {summary["timestamp_pairs"]:,} timestamp pairs · '
             f'{summary["ion_frames"]:,} ion frames · {summary["electron_frames"]:,} electron frames · '
             f'GMD2 shift {summary["gmd_shift"]:+d} frames').classes("vmi-caption").props('role="status"')
    ui.label("Gaps are measured from the preceding saved frame. Camera rows are zero-based within each file. "
             "GMD2 values are shown for complete triples.").classes("vmi-caption")
    unaligned_ion = summary["unaligned_ion_frames"]
    unaligned_camera = summary["unaligned_electron_frames"]
    if unaligned_ion or unaligned_camera:
        ui.label(f"Acquisitions without a timestamp match contain {unaligned_ion:,} ion frames and "
                 f"{unaligned_camera:,} camera frames.").classes("vmi-caption")
    with ui.column().classes("w-full overflow-x-auto"):
        for timeline in report["timelines"]:
            if len(report["timelines"]) > 1:
                ui.label(f'Ion frame {timeline["first_ion_frame"]} · {timeline["first_camera_file"]}') \
                    .classes("vmi-caption")
            table = ui.table(columns=[dict(name=key, label=label, field=key, sortable=key != "slot",
                                           align="left" if key == "file" else "right") for key, label in COLUMNS],
                             rows=timeline["rows"], row_key="slot", pagination=ROWS_PER_PAGE)
            table.classes("w-full vmi-numeric vmi-shot-pairing-table").props(
                'dense flat separator="none" :rows-per-page-options="[25, 40, 80]"')
            table.add_slot("body", '''
                <q-tr :props="props" :class="{'vmi-shot-pairing-first': props.row.first_match}">
                    <q-td v-for="col in props.cols" :key="col.name" :props="props">
                        {{ col.value == null ? '–' :
                           (col.name === 'ion_gap' || col.name === 'camera_gap') ? col.value.toFixed(3) : col.value }}
                    </q-td>
                </q-tr>
            ''')


def build(jobs):
    def restore_form(job):
        for key, value in adopt_agent_form(job, SETTINGS_KEY).items():
            fields[key].value = value

    view = JobView(jobs, job_name=PANEL_NAME, results_builder=_results, attach_builder=restore_form)
    theme.panel_header(PANEL_NAME, "Match GMD2 readings, ion frames, and electron frames for one delay.", view=view)

    def run():
        try:
            view.attach(jobs.submit(pairing_job(**{key: field.value for key, field in fields.items()})))
        except (OSError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")

    def use_latest_shift():
        for job in reversed(jobs.jobs()):
            if job.name == FILTER_JOB_NAME and job.status == "done" and type(job.extra.get("gmd_shift")) is int:
                fields["gmd_shift"].value = job.extra["gmd_shift"]
                return
        ui.notify("Apply a GMD2 range in Ion TOF first, or enter the shift from its diagnostics.", type="warning")

    with theme.panel_card():
        with field_grid():
            ion = persist(path_input("Ion data subfolder", browse="dir"), f"{SETTINGS_KEY}.ion")
            electron = persist(path_input("Electron data subfolder", browse="dir"), f"{SETTINGS_KEY}.electron")
        with field_grid():
            shift = persist(num_input("GMD2 shift (frames)", DEFAULT_SHIFT, step=1), f"{SETTINGS_KEY}.gmd_shift")
            shift.tooltip(SHIFT_HELP)
        fields = dict(ion=ion, electron=electron, gmd_shift=shift)
        with action_bar(view, label="Pair shots", on_click=run):
            ui.button("Use latest Ion TOF shift", on_click=use_latest_shift).props("flat").tooltip(
                "Use this shift if the latest completed Ion TOF gate used the same acquisition.")
    view.place_console()
