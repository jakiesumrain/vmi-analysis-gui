"""Inspect the three-way shot correspondence for a pair of delay folders."""

from math import isfinite

from nicegui import run, ui

from vmi_analysis.ion_pipeline_backend import DEFAULT_SHIFT, SHIFT_HELP
from vmi_analysis.shot_pairing import pair_shots

from .. import shared, theme
from ..jobs import ResourceBusyError
from .common import field_grid, num_input, path_input, persist


PANEL_NAME = "Ion–Electron Shot Pairing"
ROWS_PER_PAGE = 40
COLUMNS = (
    ("ion", "Ion frame"), ("ion_gap", "Ion gap (ms)"), ("slot", "Ion slot"),
    ("counter", "Camera counter"), ("row", "Camera row"), ("camera_gap", "Camera gap (ms)"),
    ("gmd", "GMD2 (nA)"), ("source", "GMD2 source frame"),
    ("residual", "Clock residual (µs)"), ("file", "Camera HDF5 file"),
)


def alignment_rows(pairs, timeline):
    ion_by_slot = {int(slot): index for index, slot in enumerate(timeline.ion_slots)}
    camera_by_slot = {int(slot): index for index, slot in enumerate(timeline.camera_slots)}
    triples = {(int(i), int(c)): (int(g), float(reading)) for i, c, g, reading in zip(
        pairs.ion_index, pairs.camera_index, pairs.gmd_index, pairs.gmd2_na, strict=True)}
    observed = sorted(ion_by_slot.keys() | camera_by_slot.keys())
    first_match = min(ion_by_slot.keys() & camera_by_slot.keys())
    rows = []
    previous = observed[0] - 1
    for slot in observed:
        # Keep the timeline readable even if the instruments paused for a long interval.
        if slot - previous - 1 > ROWS_PER_PAGE:
            rows.append(dict(slot=f"{previous + 1}–{slot - 1}"))
        else:
            rows.extend(dict(slot=s) for s in range(previous + 1, slot))
        previous = slot
        row = dict(slot=slot, first_match=slot == first_match)
        ion_row, camera_row = ion_by_slot.get(slot), camera_by_slot.get(slot)
        if ion_row is not None:
            ion_index = timeline.ion_indices[ion_row]
            row["ion"] = int(pairs.ion_numbers[ion_index])
            if isfinite(gap := timeline.ion_gap_ms[ion_row]):
                row["ion_gap"] = float(gap)
            if isfinite(residual := timeline.ion_residual_us[ion_row]):
                row["residual"] = round(float(residual), 4)
        if camera_row is not None:
            camera_index = timeline.camera_indices[camera_row]
            frame = pairs.camera_frames[camera_index]
            row.update(counter=frame.counter, row=frame.row, file=frame.file.name)
            if isfinite(gap := timeline.camera_gap_ms[camera_row]):
                row["camera_gap"] = float(gap)
        if ion_row is not None and camera_row is not None and (triple := triples.get((ion_index, camera_index))):
            source, reading = triple
            row.update(gmd=round(reading, 6), source=int(pairs.ion_numbers[source]))
        rows.append(row)
    return rows


def build(jobs):
    theme.panel_header(PANEL_NAME, "Match GMD2 readings, ion frames, and electron frames for one delay.")

    async def show_pairs():
        results.clear()
        button.disable()
        status.set_text("Reading acquisition timestamps…")
        try:
            if not ion.value.strip() or not electron.value.strip():
                raise ValueError("Choose an ion data subfolder and an electron data subfolder.")
            if shift.value is None or int(shift.value) != shift.value:
                raise ValueError("Enter a whole number for the GMD2 shift.")
            ion_folder, electron_folder = (shared.checked_path(field.value.strip()) for field in (ion, electron))
            if not ion_folder.is_dir() or not electron_folder.is_dir():
                raise ValueError("Choose two existing data subfolders.")
            with jobs.preview_read_access([ion_folder, electron_folder]):
                camera_files = [path for path in electron_folder.glob("*.h5") if path.is_file()]
                pairs = await run.io_bound(pair_shots, ion_folder, camera_files, shift=int(shift.value))
        except (OSError, ValueError, OverflowError, ResourceBusyError) as exc:
            status.set_text(str(exc))
            return
        finally:
            button.enable()

        status.set_text(f"{len(pairs.ion_index):,} complete triples from {pairs.timing_count:,} timestamp pairs · "
                        f"{len(pairs.ion_numbers):,} ion frames · {len(pairs.camera_frames):,} electron frames")
        with results:
            ui.label("Gaps are measured from the preceding saved frame. Camera rows are zero-based within each file. "
                     "GMD2 values are shown for complete triples.").classes("vmi-caption")
            unaligned_ion = len(pairs.ion_numbers) - len({i for t in pairs.timelines for i in t.ion_indices})
            unaligned_camera = len(pairs.camera_frames) - len({c for t in pairs.timelines for c in t.camera_indices})
            if unaligned_ion or unaligned_camera:
                ui.label(f"Acquisitions without a timestamp match contain {unaligned_ion:,} ion frames and "
                         f"{unaligned_camera:,} camera frames.").classes("vmi-caption")
            for timeline in pairs.timelines:
                if len(pairs.timelines) > 1:
                    frame = pairs.camera_frames[timeline.camera_indices[0]]
                    ui.label(f"Ion frame {pairs.ion_numbers[timeline.ion_indices[0]]} · {frame.file.name}") \
                        .classes("vmi-caption")
                table = ui.table(columns=[dict(name=key, label=label, field=key, sortable=key != "slot",
                                               align="left" if key == "file" else "right") for key, label in COLUMNS],
                                 rows=alignment_rows(pairs, timeline), row_key="slot", pagination=ROWS_PER_PAGE)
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

    with theme.panel_card():
        with field_grid():
            ion = persist(path_input("Ion data subfolder", browse="dir"), "shot_pairing.ion")
            electron = persist(path_input("Electron data subfolder", browse="dir"), "shot_pairing.electron")
        with field_grid():
            shift = persist(num_input("GMD2 shift (frames)", DEFAULT_SHIFT, step=1), "shot_pairing.gmd_shift")
            shift.tooltip(SHIFT_HELP)
        button = ui.button("Pair shots", icon="link", on_click=show_pairs)
    status = ui.label().classes("vmi-caption").props('role="status"')
    results = ui.column().classes("w-full overflow-x-auto")
