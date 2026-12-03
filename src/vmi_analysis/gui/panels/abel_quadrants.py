"""Shared quadrant and symmetry fields for Abel inversion."""

from nicegui import ui

from vmi_analysis.imaging.abel_methods import QUADRANT_LABELS, QUADRANT_ORDER

from .common import check_grid, field_grid


def abel_quadrant_fields(save, *, backend=None):
    with ui.expansion("Abel inversion options", icon="tune", value=False).classes(
            "w-full vmi-abel-options").props(
            'header-class="vmi-section-toggle text-primary" expand-icon-class="text-primary"'):
        note = ui.label("Choose the detector quadrants used by the inversion and optional symmetry averaging. "
                        "All four quadrants with no symmetry is the default full-image inversion.") \
                 .classes("vmi-subtitle")
        if backend is not None:
            note.bind_visibility_from(backend, "value", lambda value: value == "pyabel")
            ui.label("pBASEX folds the selected quadrants before fitting.").classes("vmi-subtitle") \
                .bind_visibility_from(backend, "value", lambda value: value == "pbasex")
        with ui.row().classes("w-full items-start gap-x-8 gap-y-4"):
            with ui.column().classes("flex-1 min-w-64"):
                with check_grid():
                    quadrant_fields = {
                        name: save(ui.checkbox(f"{QUADRANT_LABELS[name]} (Q{index})", value=True),
                                   f"quadrant_{name}")
                        for index, name in enumerate(QUADRANT_ORDER)
                    }
                with field_grid() as symmetry_controls:
                    symmetry_axis = save(ui.select(
                        {"none": "None (independent quadrants)", "vertical": "Vertical axis",
                         "horizontal": "Horizontal axis", "both": "Both axes"},
                        value="none", label="Symmetry axis").props("outlined dense"), "symmetry_axis")
                guidance = ui.label("Selecting a subset of quadrants requires a symmetry axis. "
                                    "Symmetry averaging combines the selected quadrants before inversion.") \
                             .classes("vmi-subtitle")
                if backend is not None:
                    symmetry_controls.bind_visibility_from(backend, "value", lambda value: value == "pyabel")
                    guidance.bind_visibility_from(backend, "value", lambda value: value == "pyabel")
            with ui.column().classes("shrink-0 max-w-full gap-1"):
                ui.label("Unrotated image (0°)").classes("vmi-caption")
                ui.label(
                    "     Column increases →\n"
                    "┌────────────┬────────────┐\n"
                    "│ Q1         │ Q0         │\n"
                    "│ Upper left │ Upper right│\n"
                    "├────────────┼────────────┤ ← Center\n"
                    "│ Q2         │ Q3         │\n"
                    "│ Lower left │ Lower right│\n"
                    "└────────────┴────────────┘\n"
                    "Row increases ↓"
                ).classes("font-mono text-xs whitespace-pre max-w-full overflow-x-auto")
        ui.label("Quadrant selection applies after the rotation specified above.").classes("vmi-subtitle")
    return quadrant_fields, symmetry_axis
