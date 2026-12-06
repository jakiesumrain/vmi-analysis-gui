"""Manual checklist for choosing clustering gaps on a new ion dataset."""

from dataclasses import dataclass

from nicegui import ui

from .. import shared, theme
from . import gmd2_shot_counts, ion_tof, shot_pairing

PANEL_NAME = "Ion Clustering Checklist"
DATASETS_KEY = "ion_clustering_checklist.datasets"
ACTIVE_KEY = "ion_clustering_checklist.active_dataset"


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    instructions: tuple[str, ...]
    notes: str
    tools: tuple[str, ...] = ()


STEPS = (
    Step(
        "comparison", "Pick a clean ion peak",
        (
            "Plot the raw ion arrival times. Choose a clean peak and record its time-of-flight (TOF) limits.",
            "Use the same trigger edge, timing correction, and shot list for each comparison.",
            "If you compare yield against GMD2, match each ion frame with its GMD2 reading. "
            "If you also use electron counts, keep only shots with all three records.",
        ),
        "TOF limits (ns), trigger, timing correction, and shot list",
        (ion_tof.JOB_NAME, shot_pairing.PANEL_NAME),
    ),
    Step(
        "isolated", "Find isolated ion flashes",
        (
            "If you can take more data, lower the target density. Keep pulse energy, camera threshold, detector gain, and focus fixed.",
            "If the background in the TOF window is low, aim for about 95% of shots to have no hits there.",
            "If you only have existing data, pick compact raw spots from low-GMD2 shots. "
            "Exclude spots with extra hits nearby in both time and position.",
            "Save the candidate list before you run clustering. Two nearby ions can still pass these selection rules.",
        ),
        "Selection rules, number of candidates, and reference to the saved list",
    ),
    Step(
        "time_gap", "Test the time gap at 1 pixel",
        (
            "Use candidates whose hit pixels already touch, including diagonally. Ignore hit times when you select them.",
            "For a first sweep, try 50, 100, 150, 200, and 250 ns at 1 pixel. Use the same candidates at each time gap.",
            "Count how often one flash breaks into several clusters. Choose the shortest gap after which longer gaps barely reduce splitting.",
        ),
        "Split counts by time gap and the chosen gap (ns)",
        ("TPX3 Dump",),
    ),
    Step(
        "space_gap", "Compare 1 and 2 pixels",
        (
            "Set limits for how often one flash can split and how often two flashes can merge in your measurement.",
            "Keep the time gap from Step 3 fixed. Measure how often each space gap splits the same isolated flashes.",
            "Place copies of two recorded flashes into one test shot at a known distance and time offset. Use the same pairs at both gaps.",
            "Record how often a cluster contains hits from both flashes. This rate applies to the distances and offsets you tested.",
        ),
        "Acceptable limits, distances and offsets tested, and measured split and merge rates",
        ("TPX3 Dump",),
    ),
    Step(
        "ion_rate", "Test both gaps at your usual ion rate",
        (
            "Count clusters by their arrival time within the same TOF window. Use the same shots at both space gaps.",
            "If the yield scales with density at low density, raise the target density toward your usual rate with the same detector settings.",
            "Compare counts per unit density in the same narrow GMD2 range. Check that the TOF peak and ion image stay stable.",
            "Use 2 pixels if it keeps more single flashes together and passes these tests. Use 1 pixel if it better preserves the yield.",
            "If neither gap passes, lower the number of ions per shot and repeat the tests.",
        ),
        "Density range, counts per unit density, and changes in the peak or image",
        (ion_tof.JOB_NAME, gmd2_shot_counts.JOB_NAME),
    ),
    Step(
        "result", "Record the settings and the effect on yield",
        (
            "If you fit yield against GMD2, use the same paired shots and the same fit rule for both settings.",
            "If you average yield within GMD2 ranges, include zero-ion shots. For a per-shot log fit, use shots with positive GMD2 and positive counts at both settings.",
            "Save the chosen gaps and the change in the fitted exponent or other final measurement.",
            "If you change the detector settings or the hit times used for grouping, repeat the tests.",
        ),
        "Final time gap (ns), space gap (pixels), and change in yield or fitted exponent",
        (gmd2_shot_counts.JOB_NAME,),
    ),
)


def build(*, navigate):
    store = shared.settings_store()
    theme.panel_header(PANEL_NAME, "Choose clustering gaps and record the evidence for each dataset.")

    def save(name, key, value):
        datasets = store.get(DATASETS_KEY, {})
        record = {**datasets[name], key: value}
        store[DATASETS_KEY] = {**datasets, name: record}
        return record

    def update_progress(progress, record):
        completed = sum(bool(record.get(step.key)) for step in STEPS)
        progress.text = f"{completed} of {len(STEPS)} steps complete"

    def mark_complete(event, name, key, expansion, progress):
        record = save(name, key, event.value)
        expansion.props('caption="Complete"' if event.value else 'caption="To do"')
        update_progress(progress, record)

    @ui.refreshable
    def checklist(name):
        if name is None:
            ui.label("Create a checklist for a new dataset, or select one to continue.").classes("vmi-subtitle")
            return

        record = store[DATASETS_KEY][name]
        next_step = next((step.key for step in STEPS if not record.get(step.key)), None)
        with theme.panel_card():
            progress = ui.label().classes("vmi-subtitle vmi-numeric").props('role="status"')
            update_progress(progress, record)
            ui.label("Try 200 ns and 1 pixel as a starting point. "
                     "Use the checklist to test that choice on this dataset.").classes("vmi-caption")
            for number, step in enumerate(STEPS, start=1):
                completed = record.get(step.key, False)
                with ui.expansion(f"{number}. {step.title}", caption="Complete" if completed else "To do",
                                  value=step.key == next_step).classes("w-full") as expansion:
                    with ui.column().classes("w-full gap-3 q-px-md q-py-sm"):
                        with ui.element("ul").classes("list-disc pl-5 m-0 space-y-2"):
                            for instruction in step.instructions:
                                with ui.element("li"):
                                    ui.label(instruction)
                        if step.tools:
                            with ui.row().classes("gap-2"):
                                for target in step.tools:
                                    ui.button(f"Open {target}", on_click=lambda target=target: navigate(target)).props("flat")
                        ui.textarea(step.notes, value=record.get(f"{step.key}_notes", ""),
                                    on_change=lambda event, key=step.key: save(name, f"{key}_notes", event.value)) \
                            .props("outlined dense autogrow").classes("w-full")
                        ui.checkbox("Mark step complete", value=completed, on_change=lambda event, key=step.key,
                                    section=expansion: mark_complete(event, name, key, section, progress))
                if number < len(STEPS):
                    ui.separator()

    def select_dataset(event):
        store[ACTIVE_KEY] = event.value
        checklist.refresh(event.value)

    def create_dataset():
        name = new_name.value.strip()
        if not name:
            ui.notify("Enter a dataset name.", type="warning")
            return
        datasets = store.get(DATASETS_KEY, {})
        if name in datasets:
            ui.notify("A checklist with this dataset name already exists.", type="warning")
            return
        store[DATASETS_KEY] = {**datasets, name: {}}
        selector.set_options(sorted(store[DATASETS_KEY], key=str.casefold), value=name)
        dialog.close()

    with ui.dialog() as dialog, ui.card().classes("w-full"):
        ui.label("New clustering checklist").classes("vmi-title vmi-title-sm")
        new_name = ui.input("Dataset name", placeholder="20261113 / 1705_1ms_ion").props("outlined dense maxlength=160") \
            .classes("w-full").on("keydown.enter", create_dataset)
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            theme.run_button("Create checklist", on_click=create_dataset)

    def open_dialog():
        new_name.value = ""
        dialog.open()

    datasets = store.get(DATASETS_KEY, {})
    active = store.get(ACTIVE_KEY)
    with theme.panel_card():
        with ui.row().classes("w-full items-center gap-3"):
            selector = ui.select(sorted(datasets, key=str.casefold), label="Dataset",
                                 value=active if active in datasets else None, on_change=select_dataset) \
                .props("outlined dense").classes("grow basis-64")
            theme.run_button("New checklist", icon="add", on_click=open_dialog)
        ui.label("Your notes and progress save automatically for the selected dataset.").classes("vmi-caption")
    checklist(selector.value)
