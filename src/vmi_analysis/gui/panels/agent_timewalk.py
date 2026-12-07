"""One-run authorization for an Agent timewalk calibration."""

from dataclasses import dataclass
from fnmatch import filter as match_names
from functools import partial
from itertools import groupby
import json
from pathlib import Path

from nicegui import ui

from vmi_analysis.ion_luna import input_files

from .. import shared, theme
from ..agent_panels import _container_path, resolve_path
from ..resources import command_access, job_access, overlaps
from .common import field_grid, path_input
from .ion_luna import (DUMP_OPTIONS, HDF5_TYPES, OPTIONS, PANEL_DEFAULTS, TIMEWALK_OPERATION, TIMEWALK_WORKFLOW,
                       _active_dump_options, dump_option_input)


def _check_outputs(paths, *, seed, replace):
    for path in paths:
        if path.resolve() != path or (path.exists() and (
                not replace or not path.is_file() or path.samefile(seed))):
            raise ValueError(f"The authorization does not cover replacing {path}.")


class IncompleteTimewalkBatch(ValueError):
    """A proposal must be corrected before it can use a batch authorization."""


def _recordings_in(root):
    if root.is_file():
        return {root}

    def fail_scan(error):
        raise IncompleteTimewalkBatch(f"Could not scan authorized recording folder {root}: {error}") from error

    recordings = set()
    for directory, subfolders, filenames in root.walk(on_error=fail_scan):
        subfolders[:] = [name for name in subfolders if not (directory / name).is_junction()]
        if any((directory / name).is_file() for name in match_names(filenames, "*.tpx3")):
            recordings.add(directory)
    if not recordings:
        raise IncompleteTimewalkBatch(f"No TPX3 recordings in the authorized folder {root}.")
    return recordings


@dataclass(frozen=True)
class TimewalkAuthorization:
    roots: tuple[Path, ...]
    seed: Path
    output: Path
    prefixed: bool
    skip_segmented: bool
    options: tuple[tuple[str, object], ...]
    replace: bool

    def model_context(self):
        scope = {
            "recording_roots": [_container_path(str(path)) for path in self.roots],
            "seed": _container_path(str(self.seed)), "output": _container_path(str(self.output)),
            "prefixed": self.prefixed, "skip_segmented": self.skip_segmented, "options": dict(self.options),
        }
        return ("\n\n[The user authorized one timewalk calibration batch after preflight. Include every recording in "
                "the listed roots in the supplied order. Use each directory containing TPX3 frames as a recording. "
                "Use vmi_panel propose with operation " + TIMEWALK_OPERATION
                + ", the resulting ordered recordings list, and the settings below. Keep the seed and output paths "
                "as supplied. The workbench checks the scope and queues a match. Report skipped recordings and follow "
                "the returned job. Use the workbench to run this calibration.]\n" + json.dumps(scope, ensure_ascii=False))

    def prepare_submission(self, operation, params, job):
        """Check a prepared proposal against the user's scope before it can be queued."""
        if operation != TIMEWALK_OPERATION or "target" in params:
            raise ValueError("The authorization covers one timewalk calibration without a correction target.")
        form = job.stages[0].result.extra["panel_form"]
        if (form["timewalk_file"] != str(self.seed) or job.extra["master_calibration"] != str(self.output)
                or form["acquisition_prefix"] != self.prefixed
                or params.get("skip_segmented", False) != self.skip_segmented
                or any(form.get(key) != value for key, value in self.options)):
            raise ValueError("The proposed seed, output, or settings differ from the authorization.")

        # Check the actual files, including recordings that preflight skipped.
        proposed = set()
        matched_roots = []
        for entry in params["recordings"]:
            source = resolve_path(entry)
            files = [shared.checked_path(path) for path in input_files(source)]
            root = next((root for root in self.roots if source.is_relative_to(root)
                         and all(path.is_relative_to(root) for path in files)), None)
            if root is None:
                raise ValueError(f"The recording {entry} is outside the authorized folders and files.")
            proposed.add(source)
            matched_roots.append(root)

        expected_recordings = set().union(*(_recordings_in(root) for root in self.roots))
        if missing := sorted(expected_recordings - proposed):
            paths = ", ".join(_container_path(str(path)) for path in missing)
            raise IncompleteTimewalkBatch(f"Include every authorized recording. Missing: {paths}")
        if proposed - expected_recordings:
            raise IncompleteTimewalkBatch("Propose each authorized recording once using its folder or selected file.")
        if tuple(root for root, _ in groupby(matched_roots)) != self.roots:
            raise ValueError("The proposal must use all authorized recording roots in the supplied order.")

        # Recognize the exact file family the calibration builder generates.
        outputs = [self.output.with_name(f"{self.output.stem}_step_{index:03d}{self.output.suffix}")
                   for index in range(1, len(job.stages))] + [self.output]
        expected = set(outputs)
        if self.prefixed:
            expected.update(path.with_name(f"{path.stem}_metadata.h5") for path in outputs)
        if job_access(job).writes != expected:
            raise ValueError("The proposal writes files outside the authorized batch output.")
        _check_outputs(sorted(expected), seed=self.seed, replace=self.replace)
        for stage in job.stages:
            paths = sorted(command_access(stage.cmd, stage.cwd).writes)
            # A previous job can create a file while this job waits for its reservation.
            stage.checkpoint = partial(_check_outputs, paths, seed=self.seed, replace=self.replace)


def _settings(jobs):
    latest = max((job for job in jobs.jobs() if job.name == TIMEWALK_WORKFLOW and job.status == "done"
                  and job.stages and job.stages[0].result is not None and "master_calibration" in job.extra),
                 key=lambda job: job.finished or job.created, default=None)
    if latest is not None:
        form = latest.stages[0].result.extra["panel_form"]
        return form, form["acquisition_prefix"], latest.extra["master_calibration"], "Latest completed calibration"
    store = shared.settings_store()
    form = {key: store.get(f"ion_luna.{key}", PANEL_DEFAULTS.get(key, OPTIONS[key].default)) for key in DUMP_OPTIONS}
    return form, store.get("ion_luna.acquisition_prefix", True), "", "TPX3 Dump settings"


def open_timewalk_authorization(jobs, send):
    """Capture the user's scope before sending their instruction to the Agent."""
    form, prefixed, seed, source_label = _settings(jobs)
    with ui.dialog() as dialog, theme.panel_card().style("width: 44rem; max-width: calc(100vw - 2rem)"):
        ui.label("Run timewalk batch after preflight").classes("vmi-title-sm")
        roots = ui.textarea("Recording folders or files, one per line").props("outlined dense autogrow").classes("w-full")
        ui.label("The Agent finds recordings in these folders and processes the folders in the listed order.") \
            .classes("vmi-caption")
        with field_grid():
            seed_input = path_input("Seed HDF5", seed, browse="file", filters=HDF5_TYPES)
            output = path_input("Master HDF5 output", browse="save", filters=HDF5_TYPES)
        replace = ui.checkbox("Allow replacement of this batch’s master, intermediate and metadata files")
        with ui.expansion("Calibration settings").classes("w-full"):
            ui.label(source_label).classes("vmi-caption")
            with ui.row().classes("gap-4"):
                prefix = ui.checkbox("Strip acquisition prefix", value=prefixed)
                skip = ui.checkbox("Skip recordings with restarts", value=True).bind_enabled_from(prefix, "value")
            with field_grid():
                fields = {key: dump_option_input(key, form.get(key, PANEL_DEFAULTS.get(key, OPTIONS[key].default)))
                          for key in DUMP_OPTIONS if key not in ("raw-only", "disable-clustering",
                                                               "calculate-timewalk-statistics")}
            fields["kuttruff-buffer-size"].bind_visibility_from(fields["clustering-algorithm"], "value",
                                                                backward=lambda value: value == "Kuttruff2024")
        error = ui.label().classes("vmi-agent-error break-all").props('role="alert"')
        error.visible = False

        async def authorize():
            try:
                paths = tuple(resolve_path(line.strip()) for line in roots.value.splitlines() if line.strip())
                if not paths or any(not (path.is_dir() or path.is_file() and path.suffix.lower() == ".tpx3")
                                    for path in paths):
                    raise ValueError("Enter existing recording folders or TPX3 files.")
                if any(overlaps(path, other) for index, path in enumerate(paths) for other in paths[:index]):
                    raise ValueError("Use distinct recording folders or files.")
                seed_path = resolve_path(seed_input.value.strip())
                output_path = resolve_path(output.value.strip(), write=True)
                if not seed_path.is_file() or seed_path.suffix.lower() not in HDF5_TYPES:
                    raise ValueError("Choose an existing seed HDF5 file.")
                if output_path == seed_path or output_path.suffix.lower() not in HDF5_TYPES:
                    raise ValueError("Choose a separate master HDF5 output.")
                options = {key: widget.value for key, widget in fields.items()}
                for key in ("eps-s", "kuttruff-buffer-size", "ctot-cut"):
                    value = options[key]
                    if value is None or not float(value).is_integer():
                        raise ValueError(f"Enter a whole number for {OPTIONS[key].label}.")
                    options[key] = int(value)
                options.update({"raw-only": False, "disable-clustering": False, "calculate-timewalk-statistics": True})
                scope = TimewalkAuthorization(paths, seed_path, output_path, prefix.value,
                                              prefix.value and skip.value,
                                              tuple(_active_dump_options(options.__getitem__).items()), replace.value)
            except (OSError, ValueError) as exc:
                error.text = str(exc)
                error.visible = True
                return
            dialog.close()
            await send(run_authorization=scope)

        with ui.row().classes("w-full justify-end items-center gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
            ui.button("Authorize and send", icon="play_arrow", on_click=authorize).props("unelevated no-caps")
    dialog.on("hide", dialog.delete)
    dialog.open()
