"""Run the standard Centroiding spectrum analysis at each electron delay."""

import csv
from pathlib import Path
import re

from nicegui import ui
import plotly.graph_objects as go

from vmi_analysis.centroiding.options import validate_abel_center
from vmi_analysis.centroiding.plot_data import SPECTRUM_CSV
from vmi_analysis.gmd.build_gmd_map import validate_h5_pattern
from vmi_analysis.imaging.abel_methods import ABEL_METHODS

from .. import shared, theme
from ..agent_panels import number
from ..centroid_plots import (SPECTRUM_PLOT_HEIGHT, SPECTRUM_X_DOMAIN, SUMMARY_PLOT_MARGINS,
                              _style, linear_axis_limits, plot_options)
from ..jobs import Job, Stage
from ..plot_deck import powerpoint_button
from ..settings import centroid_settings
from .centroid import centroid_job
from .common import JobView, action_bar, field_grid, file_url, num_input, path_input, persist


JOB_NAME = "Electron Delay Scan"
DELAY_FOLDER = re.compile(r"^(?:Tr)?(\d+(?:[p.]\d+)?)(?:_\d+)?(?:_?(?:e|ele|electron))?$", re.IGNORECASE)


def electron_positions(root):
    return sorted(
        (float(match[1].replace("p", ".").replace("P", ".")), path.name, shared.checked_path(path))
        for path in root.iterdir() if path.is_dir() and (match := DELAY_FOLDER.fullmatch(path.name))
    )


def electron_scan_job(source, output_parent, box_size, gradient, alpha, *, center=None, rotation=None,
                      delay_limit=0, abel_method="hansenlaw", daun_nonnegative=False):
    validate_abel_center(center)
    if abel_method not in ABEL_METHODS:
        raise ValueError("Choose a supported Abel method.")
    if daun_nonnegative and abel_method != "daun":
        raise ValueError("Nonnegative regularization is available only for Daun.")
    delay_limit = number(0 if delay_limit is None else delay_limit)
    if delay_limit < 0 or delay_limit != int(delay_limit):
        raise ValueError("Enter a nonnegative whole number for the delay subfolder limit.")
    source = shared.checked_path(source)
    if not source.is_dir():
        raise ValueError("Choose an existing electron delay-scan root.")
    points = electron_positions(source)
    if not points:
        companions = []
        for suffix in ("e", "ele"):
            candidate = source.with_name(source.name + suffix)
            try:
                candidate = shared.checked_path(candidate)
            except shared.WorkspaceDenied:
                continue
            if candidate.is_dir():
                if positions := electron_positions(candidate):
                    companions.append((candidate, positions))
        if len(companions) != 1:
            raise ValueError("Choose a root with one electron subfolder per delay, such as 186p025e.")
        source, points = companions[0]
    snapshot = centroid_settings()
    vmi = snapshot["vmi_picasso"]
    pattern = vmi["h5_pattern"]
    validate_h5_pattern(pattern)
    vmi["processing"]["tuning_only"] = False
    vmi["histogram"]["enable_abel"] = True
    if rotation is not None:
        vmi["histogram"]["abel_rotation_deg"] = rotation
    vmi["energy_calibration"]["alpha"] = alpha
    vmi.update(box_size=box_size, min_net_gradient=gradient)

    axis_options = {
        axis: linear_axis_limits(*(None if value == -1 else value for value in
                                   (vmi["spectrum_plot"][f"{axis}_min"], vmi["spectrum_plot"][f"{axis}_max"])))
        for axis in ("x", "y")
    }
    job = Job(JOB_NAME, stages=[])
    output_parent = shared.checked_path(output_parent, write=True)
    output = output_parent / f"electron-delay-scan-{job.id}"
    cache = output_parent / "electron-delay-checkpoints" / source.name
    checkpoint_stem = Path(vmi["checkpoint_file"]).stem
    # Standard RAW files and the delay-prefixed RAW names both belong to the neutral default.
    if pattern == "RAW-*.h5" and not any(any(path.glob(pattern)) for _, _, path in points):
        pattern = "ODL-*-RAW-*.h5"
        vmi["h5_pattern"] = pattern

    results = []
    for delay, name, path in points[:int(delay_limit) or None]:
        destination = output / name
        has_input = any(file.is_file() for file in path.glob(pattern))
        if has_input:
            vmi.update(h5_dir=str(path), output_dir=str(destination),
                       checkpoint_file=f"{checkpoint_stem}-{name}.h5")
            child = centroid_job(snapshot)
            checkpoint_dir = shared.checked_path(cache / name, write=True)
            child.cmd.extend(["--checkpoint-cache", str(checkpoint_dir), "--abel-method", abel_method])
            if daun_nonnegative:
                child.cmd.append("--daun-nonnegative")
            if center is not None:
                child.cmd.extend(["--abel-center", *map(str, center)])
            job.stages.append(Stage(f"{delay:g} mm · {name}", child.cmd, child.cwd, continue_on_error=True))
        results.append((delay, name, str(destination / SPECTRUM_CSV), has_input))
    if not job.stages:
        raise ValueError(f"No electron files match the Centroiding HDF5 pattern {pattern!r} in {source}.")
    job.extra.update(source=str(source), results=results, alpha=alpha, axis_options=axis_options,
                     center=center, rotation=vmi["histogram"]["abel_rotation_deg"], checkpoint_dir=str(cache),
                     abel_method=abel_method, daun_nonnegative=daun_nonnegative)
    return job


def spectrum_figure(path, calibrated, axis_options):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    fig = go.Figure(go.Scatter(x=[float(row["energy"]) for row in rows],
                               y=[float(row["intensity"]) for row in rows], mode="lines",
                               hovertemplate="%{x:.6g}<br>Intensity %{y:.6g}<extra></extra>"))
    _style(fig, "")
    margins = dict(SUMMARY_PLOT_MARGINS, t=20)
    fig.update_layout(height=SPECTRUM_PLOT_HEIGHT + margins["t"] + margins["b"], margin=margins)
    fig.update_xaxes(title_text="Kinetic energy (eV)" if calibrated else "Squared radius (pixel²)",
                     domain=SPECTRUM_X_DOMAIN,
                     **axis_options["x"])
    fig.update_yaxes(title_text="Intensity", **axis_options["y"])
    return fig


def spectrum_axis_controls(axis_options, calibrated):
    fields = {}
    with ui.column().classes("w-full gap-2") as controls:
        theme.form_section("Shared spectrum axes")
        with field_grid(4):
            for axis in ("x", "y"):
                options = axis_options[axis]
                automatic = options.get("autorangeoptions", {})
                low, high = options.get("range") or (automatic.get("minallowed"), automatic.get("maxallowed"))
                unit = " (eV)" if calibrated else " (pixel²)"
                suffix = unit if axis == "x" else ""
                fields[axis] = [
                    num_input(f"All spectra {axis.upper()} {bound}{suffix}", value, step="any")
                    .props('placeholder="Auto"')
                    for bound, value in (("min", low), ("max", high))
                ]
        ui.label("Per-spectrum Y limits override shared limits. Leave them blank to inherit."
                 ).classes("vmi-caption")
        warning = ui.label("Enter finite axis limits with each min below its max."
                           ).classes("vmi-caption text-negative").props("role=status")
        warning.set_visibility(False)

    def validate_axes():
        try:
            for minimum, maximum in fields.values():
                linear_axis_limits(minimum.value, maximum.value)
        except ValueError:
            warning.set_visibility(True)
        else:
            warning.set_visibility(False)

    for bounds in fields.values():
        for control in bounds:
            control.on_value_change(validate_axes)
    return controls, fields


def relayout_axis(chart, axis, low, high):
    limits = linear_axis_limits(low, high)
    chart.run_plot_method("relayout", {
        f"{axis}axis.range": limits["range"],
        f"{axis}axis.autorange": limits["autorange"],
        f"{axis}axis.autorangeoptions.minallowed": limits["autorangeoptions"].get("minallowed"),
        f"{axis}axis.autorangeoptions.maxallowed": limits["autorangeoptions"].get("maxallowed"),
    })


def spectrum_plot(path, calibrated, axis_options, shared_fields):
    with field_grid():
        y_fields = [num_input(f"Y {bound}", None, step="any").props('placeholder="Shared limit"')
                    for bound in ("min", "max")]
    warning = ui.label("This spectrum’s Y min must be below its Y max."
                       ).classes("vmi-caption text-negative").props("role=status")
    warning.set_visibility(False)
    figure = spectrum_figure(path, calibrated, axis_options)
    chart = ui.plotly(plot_options(figure)).classes("w-full")

    def update_x():
        try:
            relayout_axis(chart, "x", *(field.value for field in shared_fields["x"]))
        except ValueError:
            # The shared controls display the validation message.
            return

    def update_y():
        low, high = (individual.value if individual.value is not None else shared_field.value
                     for individual, shared_field in zip(y_fields, shared_fields["y"], strict=True))
        try:
            relayout_axis(chart, "y", low, high)
        except ValueError:
            warning.set_visibility(True)
        else:
            warning.set_visibility(False)

    for field in shared_fields["x"]:
        field.on_value_change(update_x)
    for field in (*shared_fields["y"], *y_fields):
        field.on_value_change(update_y)
    return chart


def show_results(job):
    ui.label(f"Electron scan: {job.extra['source']}").classes("vmi-caption")
    if "rotation" in job.extra:
        center = job.extra["center"]
        origin = f"X = {center[0]:g}, Y = {center[1]:g} px" if center else "brightest pixel per delay"
        ui.label(f"Abel center · {origin} · Rotation {job.extra['rotation']:g}° CCW").classes("vmi-caption")
    if "abel_method" in job.extra:
        method = ABEL_METHODS[job.extra["abel_method"]]
        if job.extra["daun_nonnegative"]:
            method += " (nonnegative)"
        ui.label(f"Abel method · {method}").classes("vmi-caption")
    if "checkpoint_dir" in job.extra:
        ui.label(f"Reusable checkpoints: {job.extra['checkpoint_dir']}").classes("vmi-caption")
    calibrated = job.extra["alpha"] is not None
    axis_options = job.extra["axis_options"]
    slides = []
    dataset_name = Path(job.extra["source"]).name
    with ui.row().classes("w-full items-center gap-2") as export_actions:
        powerpoint_button("electron-delay-scan", slides, dataset_name=dataset_name)
    controls, shared_fields = spectrum_axis_controls(axis_options, calibrated)
    for delay, name, filename, has_input in job.extra["results"]:
        title = f"{delay:.12g} mm · {name}"
        with ui.column().classes("w-full gap-3"):
            theme.form_section(title)
            path = shared.checked_path(filename)
            if path.is_file():
                url = file_url(path)
                ui.button("Spectrum CSV", icon="download",
                          on_click=lambda url=url: ui.download.from_url(url, filename=SPECTRUM_CSV)).props("flat")
                chart = spectrum_plot(path, calibrated, axis_options, shared_fields)
                slides.append((title, f"{dataset_name} · Photoelectron spectrum", chart))
            elif not has_input:
                ui.label("No matching electron HDF5 files at this delay.").classes("vmi-caption")
            else:
                ui.label("No spectrum was produced at this delay. See the console for the stage output."
                         ).classes("vmi-caption")
    controls.set_visibility(bool(slides))
    export_actions.set_visibility(bool(slides))


def build(jobs):
    def save(field, key):
        return persist(field, f"electron_delay_scan.{key}")

    view = JobView(jobs, job_name=JOB_NAME, results_builder=show_results)
    theme.panel_header(JOB_NAME, "Plot one electron spectrum per delay using the current Centroiding settings.", view=view)

    def submit():
        try:
            if not source.value.strip() or not output.value.strip():
                raise ValueError("Choose the electron scan root and an output directory.")
            center = (center_x.value, center_y.value)
            job = electron_scan_job(source.value.strip(), output.value.strip(), box_size.value, gradient.value,
                                    alpha.value, center=None if center == (None, None) else center,
                                    rotation=rotation.value, delay_limit=delay_limit.value,
                                    abel_method=method.value,
                                    daun_nonnegative=method.value == "daun" and nonnegative.value)
            view.attach(jobs.submit(job))
        except (OSError, ValueError, OverflowError) as exc:
            ui.notify(str(exc), type="warning")

    with theme.panel_card():
        theme.form_section("Electron delay scan")
        source = save(path_input("Dataset root (one electron subfolder per delay)", browse="dir"), "input")
        output = save(path_input("Output directory", str(Path(shared.workspace_root()) / "electron-delay-scan"),
                                 browse="dir"), "output")
        with field_grid(4):
            delay_limit = save(num_input("Delay subfolder limit (0 = all)", 0, min=0, step=1), "delay_limit")
            box_size = save(num_input("Box size (odd)", 5, min=3, step=2), "box_size")
            gradient = save(num_input("Min net gradient", 300, step="any"), "min_net_gradient")
            alpha = save(num_input("α (eV/pixel²; blank = uncalibrated)", 0.00071605727, step="any"), "alpha")
        theme.form_section("Abel inversion")
        with field_grid():
            method = save(ui.select(ABEL_METHODS, value="hansenlaw", label="Abel method")
                          .props("outlined dense"), "abel_method")
            nonnegative = save(ui.checkbox("Nonnegative reconstruction"), "daun_nonnegative")
            nonnegative.bind_visibility_from(method, "value", lambda value: value == "daun")
        with field_grid(3):
            center_x = save(num_input("Abel center X (histogram px)", None, min=0, step="any"), "abel_center_x")
            center_y = save(num_input("Abel center Y (histogram px)", None, min=0, step="any"), "abel_center_y")
            rotation = save(num_input("Abel rotation (° CCW)", None, step="any"), "abel_rotation_deg")
        ui.label("Leave both center fields blank for the brightest pixel at each delay. "
                 "X is the zero-based column and Y is the zero-based row. "
                 "Leave rotation blank to use the Centroiding angle."
                 ).classes("vmi-caption")
        with action_bar(view, "Run electron delay scan", on_click=submit):
            pass
        ui.label("Use the same output directory to reuse matching centroid checkpoints."
                 ).classes("vmi-caption")
    view.place_console()
