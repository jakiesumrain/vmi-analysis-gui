"""Ion workbench panel and Agent operation for TOF–electron covariance."""

import asyncio
from functools import partial
import json
from pathlib import Path
import sys

from nicegui import background_tasks, ui
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.ion_pipeline_backend import LUNA_DEFAULTS
from vmi_analysis.tof_energy_covariance import ARCHIVE, archives, read_map

from .. import shared, theme
from ..agent_panels import PanelOperation, number, resolve_path
from ..centroid_plots import _style, style_delay_scan_fonts
from ..jobs import TERMINAL
from ..panel_probe import run_panel_probe
from ..plot_deck import capture_figure, powerpoint_button
from . import shot_covariance
from .centroid import centroid_backend_choices, centroid_result_label
from .common import field_grid, file_url
from .ion_pipeline_options import ALGORITHMS, COUNT_SOURCES, WSL_FIELDS


JOB_NAME = shot_covariance.TOF_JOB_NAME
MODES = {"gmd": "GMD2 only", "gmd_4d": "GMD2 + 4d yield"}
MODULE = [sys.executable, "-m", "vmi_analysis.tof_energy_covariance"]


def _map_artifacts(job):
    return tuple(key for key in job.extra if key.startswith("covariance_map_"))


def _prepare_agent(_jobs, params):
    defaults = {**LUNA_DEFAULTS, **shot_covariance.scan_defaults(), "source": "clusters",
                **{key: default for key, (_, default) in shot_covariance.TOF_NUMBERS.items()}}
    store = shared.settings_store()
    values = {**defaults, **{key: store.get(f"{shot_covariance.TOF_SETTINGS_KEY}.{key}", "") for key in WSL_FIELDS},
              **params}
    for key in ("pattern", "dataset", "electron_backend", "abel_method", "symmetry_axis"):
        if not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"Enter a valid {key.replace('_', ' ')}.")
    paths = ["ion", "electron", "output"]
    if values["electron_backend"] == "pbasex":
        paths.append("basis")
        if not shared.SERVER:
            paths.append("repo")
    for key in paths:
        if not values.get(key):
            raise ValueError(f"Choose the {key} path.")
        values[key] = str(resolve_path(values[key], write=key == "output"))
    job = shot_covariance.scan_job(values, tof_map=True)
    cfg = job.extra["settings"]
    summary = {
        "Ion scan root": cfg["ion_root"], "Electron scan root": cfg["electron_root"],
        "Run folder": job.extra["output"], "Delay maps": len(_map_artifacts(job)),
        "Count source": COUNT_SOURCES[cfg["source"]], "Electron inversion": shot_covariance.inversion_label(cfg),
        "Electron centroiding": centroid_result_label(cfg),
        "TOF grid (min, max, width in ns)": [cfg[key] for key in ("map_tof_min", "map_tof_max", "map_tof_bin_width")],
        "Energy grid (min, max, width in eV)": [cfg[key] for key in ("map_energy_min", "map_energy_max", "map_bin_width")],
        "Resolved settings": {key: value for key, value in cfg.items() if key not in ("ion_root", "electron_root")},
    }
    return job, summary


def _map_measurement(_jobs, job, params):
    entries = _archive_entries(shared.checked_path(job.extra["output"], cwd=job.cwd))
    if not params:
        return {"delays": [
            {"delay_mm": float(meta["delay_mm"]), "delay_ps": float(meta["delay_ps"]),
             "matched_shots": int(meta["matched"]), "ion_frames": int(meta["total"]), "archive": str(path)}
            for path, meta in entries
        ]}
    if params.keys() != {"delay_mm", "controls", "tof_ns", "energy_ev"}:
        raise ValueError("Specify delay_mm, controls, tof_ns, and energy_ev to read a map cell.")
    delay = number(params["delay_mm"])
    controls = params["controls"]
    if not isinstance(controls, str) or controls not in MODES:
        raise ValueError("Choose gmd or gmd_4d for covariance controls.")
    entry = next(((path, meta) for path, meta in entries if meta["delay_mm"] == delay), None)
    if entry is None:
        raise ValueError("Choose a recorded stage position in mm from the completed run.")
    path, meta = entry
    data = _map_arrays(path, controls)
    bins, bounds = [], []
    for axis, key in (("tof_edges_ns", "tof_ns"), ("electron_edges_ev", "energy_ev")):
        edges = data[axis]
        coordinate = number(params[key])
        if not edges[0] <= coordinate <= edges[-1]:
            raise ValueError(f"Choose {key} within the saved map grid.")
        index = min(int(np.searchsorted(edges, coordinate, side="right")) - 1, len(edges) - 2)
        bins.append(index)
        bounds.append(edges[index:index + 2].tolist())
    cell = {key: float(data[key][tuple(bins)]) for key in ("covariance", "se", "lo", "hi")}
    cell = {key: value if np.isfinite(value) else None for key, value in cell.items()}
    return {"archive": str(path), "delay_mm": delay, "delay_ps": float(meta["delay_ps"]),
            "controls": controls, "matched_shots": int(meta["matched"]), "tof_bin_ns": bounds[0],
            "energy_bin_ev": bounds[1], "partial_covariance": cell["covariance"],
            "bootstrap_se": cell["se"], "lo95": cell["lo"], "hi95": cell["hi"]}


def agent_operations():
    if not shared.agent_enabled():
        return ()
    parameters = {
        "ion": {"type": "path", "description": "Ion scan root with frame-numbered TPX3 delay subfolders"},
        "electron": {"type": "path", "description": "Camera HDF5 scan root with matching delay subfolders"},
        "output": {"type": "path", "description": "Parent directory for the new run folder and checkpoint cache"},
        "basis": {"type": "path", "description": "HDF5 pBASEX basis. Required for pbasex."},
        "repo": {"type": "path", "description": "PBASEX-Julia checkout. Required for pbasex."},
        "pattern": {"type": "string", "description": "Camera filename pattern"},
        "dataset": {"type": "string", "description": "Camera frame dataset within each HDF5 file"},
        "centroid_backend": {"type": "string", "choices": list(centroid_backend_choices()),
                             "description": "Electron centroiding. HGCM uses the saved HGCM settings from Centroiding."},
        "electron_backend": {"type": "string", "choices": list(shot_covariance.inversion_choices())},
        "rotation": {"type": "integer", "unit": "degrees CCW", "choices": [0, 90, 180, 270]},
        "abel_method": {"type": "string", "choices": list(shot_covariance.ABEL_METHODS), "description": "PyAbel only"},
        "symmetry_axis": {"type": "string", "choices": ["none", "vertical", "horizontal", "both"],
                          "description": "PyAbel only"},
        "subtract_background": {"type": "boolean", "description": "Subtract the local continuum from the 4d control"},
        **{f"q{i}": {"type": "boolean", "description": f"Include the {name} quadrant after rotation"}
           for i, name in enumerate(("upper right", "upper left", "lower left", "lower right"))},
        "source": {"type": "string", "choices": list(COUNT_SOURCES), "description": "Ion count source"},
        "timewalk": {"type": "boolean", "description": "Apply LUNA timewalk correction"},
        "clustering_algorithm": {"type": "string", "choices": list(ALGORITHMS)},
        "eps_t": {"type": "string", "description": "Clustering time gap with units"},
        "eps_s": {"type": "integer", "unit": "pixels", "description": "Clustering space gap"},
        "kuttruff_buffer_size": {"type": "integer", "description": "Buffer size for Kuttruff2024 clustering"},
        "ctot_cut": {"type": "integer", "unit": "ns", "description": "Timewalk cluster ToT cut"},
        "disable_clustering": {"type": "boolean", "description": "Available for raw pixel counts with timewalk off"},
        "wsl_distribution": {"type": "string", "description": "Optional Windows WSL distribution. Uses the saved setting if omitted."},
        "wsl_executable": {"type": "string", "description": "Optional LUNA executable in WSL. Uses the saved setting if omitted."},
    }
    if shared.SERVER:
        for key in ("repo", *WSL_FIELDS):
            parameters.pop(key, None)
    for key, (label, default) in shot_covariance.TOF_NUMBERS.items():
        parameters[key] = {"type": "integer" if key in shot_covariance.INTEGERS else "number",
                           "default": default, "description": label}
    for key, value in (LUNA_DEFAULTS | shot_covariance.scan_defaults() | {"source": "clusters"}).items():
        parameters[key]["default"] = value
    description = {
        "panel": JOB_NAME,
        "summary": "Pair ion and electron shots across a scan and calculate TOF versus "
                   "electron energy partial covariance maps for GMD2 and GMD2 plus 4d yield.",
        "parameters": parameters,
        "measurements": {
            "delay_mm": {"type": "number", "description": "Use empty parameters to list delays. For one cell, "
                                                          "specify an exact recorded position and all other fields."},
            "controls": {"type": "string", "choices": list(MODES)},
            "tof_ns": {"type": "number", "description": "Ion TOF coordinate in ns"},
            "energy_ev": {"type": "number", "description": "Electron kinetic energy coordinate in eV"},
        },
        "manual": JOB_NAME,
    }
    return (PanelOperation("tof_energy_covariance", description, _prepare_agent, (JOB_NAME,),
                           artifacts=_map_artifacts, measure_result=_map_measurement),)


def _archive_entries(directory):
    if not shared.SERVER:
        return archives(directory)
    paths = [str(shared.checked_path(path)) for path in directory.glob(f"*/{ARCHIVE}")]
    if not paths:
        return []
    return [(Path(path), meta) for path, meta in json.loads(run_panel_probe([*MODULE, "catalog", *paths]))]


def _map_arrays(path, mode):
    if not shared.SERVER:
        return read_map(path, mode)
    result = json.loads(run_panel_probe([*MODULE, "view", str(shared.checked_path(path)), mode]))
    return {key: np.asarray(values) for key, values in result.items()}


def find_saved_maps(directory, sources):
    candidates = sorted((path for path in directory.iterdir()
                         if path.is_dir() and path.name.startswith(shot_covariance.TOF_RUN_PREFIX)),
                        key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for output in (directory, *candidates):
        entries = _archive_entries(shared.checked_path(output))
        if entries and (output == directory or all(
                Path(entries[0][1][key]).resolve() == path for key, path in sources.items())):
            return output, entries
    raise ValueError("No saved TOF–electron covariance maps match this delay scan.")


def map_figure(path, mode, color_limit, *, highlight=False):
    data = _map_arrays(path, mode)
    tof, energy = data["tof_edges_ns"], data["electron_edges_ev"]
    value, error, low, high = (data[key].T for key in ("covariance", "se", "lo", "hi"))
    x = np.broadcast_to(tof[:-1], value.shape)
    x_end = np.broadcast_to(tof[1:], value.shape)
    y = np.broadcast_to(energy[:-1, None], value.shape)
    y_end = np.broadcast_to(energy[1:, None], value.shape)
    custom = np.stack((x, x_end, y, y_end, error, low, high), axis=-1)
    figure = go.Figure(go.Heatmap(
        x=tof.tolist(), y=energy.tolist(), z=value, customdata=custom,
        colorscale="RdBu_r", zmin=-color_limit, zmax=color_limit, zsmooth=False, hoverongaps=False,
        colorbar=dict(title_text="Partial<br>covariance"),
        hovertemplate="Ion TOF %{customdata[0]:.6g}–%{customdata[1]:.6g} ns"
                      "<br>Electron energy %{customdata[2]:.6g}–%{customdata[3]:.6g} eV"
                      "<br>Partial covariance %{z:.5g}<br>Bootstrap σ %{customdata[4]:.4g}"
                      "<br>95% interval [%{customdata[5]:.4g}, %{customdata[6]:.4g}]<extra></extra>",
    ))
    if highlight:
        j, i = np.nonzero((low > 0) | (high < 0))
        figure.add_scatter(x=((tof[i] + tof[i + 1]) / 2).tolist(),
                           y=((energy[j] + energy[j + 1]) / 2).tolist(),
                           mode="markers", marker=dict(size=5, color="#172c43", line=dict(color="white", width=.8)),
                           hoverinfo="skip", showlegend=False)
    _style(figure, "")
    figure.update_layout(margin=dict(l=90, r=55, t=24, b=65),
                         xaxis=dict(title_text="Ion time of flight (ns)", range=[tof[0], tof[-1]], automargin=True),
                         yaxis=dict(title_text="Electron kinetic energy (eV)", range=[energy[0], energy[-1]],
                                    automargin=True))
    return style_delay_scan_fonts(figure)


def _prepare_map_view(output, entries):
    color_limit = max((float(meta["max_abs_covariance"]) for _, meta in entries), default=0.) or 1.
    initial = map_figure(entries[0][0], "gmd", color_limit) if entries else None
    return output, entries, color_limit, initial


def render_results(output, entries, color_limit, initial):
    theme.form_section("TOF × electron-energy partial covariance")
    if not entries:
        ui.label("No completed delay maps are available.").classes("vmi-caption")
        return
    ui.label(str(output)).classes("vmi-caption break-all")
    labels = {i: f"{meta['delay_ps']:.8g} ps · {meta['delay_mm']:.8g} mm" for i, (_, meta) in enumerate(entries)}
    with field_grid():
        delay = ui.select(labels, value=0, label="Recorded delay").props("outlined dense")
        mode = ui.select(MODES, value="gmd", label="Covariance controls").props("outlined dense")
    ui.label("All delays and both control choices share a color scale centered at zero.").classes("vmi-caption")
    context = ui.label("").classes("vmi-caption").props("role=status")
    highlight = ui.checkbox("Mark cells with pointwise 95% intervals excluding zero")
    if not any(meta["replicates"] for _, meta in entries):
        highlight.disable()

    def describe(meta, controls):
        band = f"{meta['band_min']:g}–{meta['band_max']:g} eV"
        continuum = "above the local continuum" if meta["subtract_background"] else "including continuum"
        ion_unit = "clustered arrivals" if meta["source"] == "clusters" else "pixel hits"
        mode_label = centroid_result_label(meta)
        context.set_text(f"{shot_covariance.inversion_label(meta)} · "
                         + (f"Electron centroiding · {mode_label} · " if mode_label else "") +
                         f"{meta['matched']:,}/{meta['total']:,} matched shots · {ion_unit}"
                         + (f" · 4d control {band}, {continuum}" if controls == "gmd_4d" else ""))

    describe(entries[0][1], "gmd")
    chart = shot_covariance.covariance_plot(initial, x_unit="ns", y_unit="eV", default_height=560)
    request = 0

    async def redraw():
        nonlocal request
        request += 1
        current = request
        path, meta = entries[delay.value]
        controls = mode.value
        context.set_text("Loading covariance map…")
        try:
            figure = await asyncio.to_thread(map_figure, path, controls, color_limit, highlight=highlight.value)
        except (OSError, ValueError, KeyError) as exc:
            if current == request and not chart.is_deleted:
                context.set_text(f"Could not load covariance map: {exc}")
            return
        if current == request and not chart.is_deleted:
            shot_covariance.replace_plot_traces(chart, figure)
            describe(meta, controls)

    for control in (delay, mode, highlight):
        control.on_value_change(redraw)

    async def capture_map(path, controls, ranges, mark_intervals):
        figure = await asyncio.to_thread(map_figure, path, controls, color_limit, highlight=mark_intervals)
        figure.update_layout(ranges)
        figure.update_traces(customdata=None, hovertemplate=None, selector=dict(type="heatmap"))
        return await capture_figure(figure)

    def deck_slides():
        axis_limits = ("range", "autorange", "autorangeoptions")
        ranges = {axis: {key: chart.figure["layout"][axis][key] for key in axis_limits
                         if key in chart.figure["layout"][axis]} for axis in ("xaxis", "yaxis")}
        slides = []
        for index, (path, meta) in enumerate(entries):
            title = f"TOF × electron energy · {labels[index]}"
            for controls, label in MODES.items():
                caption = f"{label} · {meta['matched']:,}/{meta['total']:,} matched shots"
                if detection := centroid_result_label(meta):
                    caption += f" · {detection}"
                if controls == "gmd_4d":
                    caption += f" · 4d band {meta['band_min']:g}–{meta['band_max']:g} eV"
                    caption += " above local continuum" if meta["subtract_background"] else " including continuum"
                slides.append((title, caption, partial(capture_map, path, controls, ranges, highlight.value)))
        return slides

    with ui.row().classes("items-center gap-2"):
        ui.button("Map and matched shots HDF5", icon="download",
                  on_click=lambda: ui.download(file_url(entries[delay.value][0]))).props("flat")
        powerpoint_button("tof-electron-covariance", deck_slides,
                          dataset_name=Path(entries[0][1].get("ion_root", "")).name)


def show_results(job):
    output = Path(job.extra["output"])
    with ui.column().classes("w-full") as target:
        status = ui.label("Loading covariance maps…").classes("vmi-caption").props("role=status")

    def prepare():
        return _prepare_map_view(output, _archive_entries(output))

    async def load():
        try:
            prepared = await asyncio.to_thread(prepare)
        except (OSError, ValueError, KeyError) as exc:
            if not target.is_deleted:
                status.set_text(f"Could not load covariance maps: {exc}")
            return
        if not target.is_deleted:
            status.delete()
            with target:
                render_results(*prepared)

    background_tasks.create(load(), name="tof-covariance-load-maps")


async def show_saved(view, fields):
    if view.job is not None and view.job.status not in TERMINAL:
        ui.notify("Wait for the current scan to finish before loading saved results.", type="info")
        return
    try:
        directory = (fields["output"].value or "").strip()
        if not directory:
            raise ValueError("Choose the output directory for this scan.")
        sources = {key + "_root": shared.checked_path(value) for key in ("ion", "electron")
                   if (value := (fields[key].value or "").strip())}
        directory = shared.checked_path(directory)

        def prepare():
            return _prepare_map_view(*find_saved_maps(directory, sources))

        prepared = await asyncio.to_thread(prepare)
        if view.results.is_deleted or (view.job is not None and view.job.status not in TERMINAL):
            return
        view.results.clear()
        with view.results:
            render_results(*prepared)
        view.open_console()
    except (OSError, ValueError, KeyError) as exc:
        ui.notify(str(exc), type="warning")


def build(jobs):
    shot_covariance.build(jobs, tof_map=True, results_builder=show_results, saved_results=show_saved)
