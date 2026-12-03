"""Experimental TOF–electron covariance map viewer."""

from functools import partial
from pathlib import Path

import h5py
from nicegui import run, ui
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.tof_energy_covariance import ARCHIVE, FORMAT

from .. import shared, theme
from ..centroid_plots import _style, style_delay_scan_fonts
from ..jobs import TERMINAL
from ..plot_deck import capture_figure, powerpoint_button
from . import shot_covariance
from .common import field_grid, file_url


JOB_NAME = shot_covariance.TOF_JOB_NAME
MODES = {"gmd": "GMD2 only", "gmd_4d": "GMD2 + 4d yield"}


def archives(output):
    entries = []
    for path in output.glob(f"*/{ARCHIVE}"):
        with h5py.File(path, "r") as file:
            if file.attrs.get("format") == FORMAT:
                entries.append((path, dict(file.attrs)))
    return sorted(entries, key=lambda entry: entry[1]["delay_mm"])


def find_saved_maps(directory, sources):
    candidates = sorted((path for path in directory.iterdir()
                         if path.is_dir() and path.name.startswith(shot_covariance.TOF_RUN_PREFIX)),
                        key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for output in (directory, *candidates):
        entries = archives(output)
        if entries and (output == directory or all(
                Path(entries[0][1][key]).resolve() == path for key, path in sources.items())):
            return output, entries
    raise ValueError("No saved TOF–electron covariance maps match this delay scan.")


def map_figure(path, mode, color_limit, *, highlight=False):
    with h5py.File(path, "r") as file:
        tof = file["axes/tof_edges_ns"][:]
        energy = file["axes/electron_edges_ev"][:]
        group = file[f"maps/{mode}"]
        value, error, low, high = (group[key][:].T for key in ("covariance", "se", "lo", "hi"))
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


def render_results(output, entries):
    theme.form_section("TOF × electron-energy partial covariance")
    if not entries:
        ui.label("No completed delay maps are available.").classes("vmi-caption")
        return
    ui.label(str(output)).classes("vmi-caption break-all")
    labels = {i: f"{meta['delay_ps']:.8g} ps · {meta['delay_mm']:.8g} mm" for i, (_, meta) in enumerate(entries)}
    color_limit = max(float(meta["max_abs_covariance"]) for _, meta in entries) or 1.
    with field_grid():
        delay = ui.select(labels, value=0, label="Recorded delay").props("outlined dense")
        mode = ui.select(MODES, value="gmd", label="Covariance controls").props("outlined dense")
    ui.label("All delays and both control choices share a color scale centered at zero.").classes("vmi-caption")
    context = ui.label("").classes("vmi-caption").props("role=status")
    highlight = ui.checkbox("Mark cells with pointwise 95% intervals excluding zero")
    if not any(meta["replicates"] for _, meta in entries):
        highlight.disable()

    def selected_figure():
        path, meta = entries[delay.value]
        band = f"{meta['band_min']:g}–{meta['band_max']:g} eV"
        continuum = "above the local continuum" if meta["subtract_background"] else "including continuum"
        ion_unit = "clustered arrivals" if meta["source"] == "clusters" else "pixel hits"
        context.set_text(f"{shot_covariance.inversion_label(meta)} · "
                         f"{meta['matched']:,}/{meta['total']:,} matched shots · {ion_unit}"
                         + (f" · 4d control {band}, {continuum}" if mode.value == "gmd_4d" else ""))
        return map_figure(path, mode.value, color_limit, highlight=highlight.value)

    chart = shot_covariance.covariance_plot(selected_figure(), x_unit="ns", y_unit="eV", default_height=560)

    def redraw():
        shot_covariance.replace_plot_traces(chart, selected_figure())

    for control in (delay, mode, highlight):
        control.on_value_change(redraw)

    async def capture_map(path, controls, ranges, mark_intervals):
        figure = await run.io_bound(map_figure, path, controls, color_limit, highlight=mark_intervals)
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
    render_results(output, archives(output))


def show_saved(view, fields):
    if view.job is not None and view.job.status not in TERMINAL:
        ui.notify("Wait for the current scan to finish before loading saved results.", type="info")
        return
    try:
        directory = (fields["output"].value or "").strip()
        if not directory:
            raise ValueError("Choose the output directory for this scan.")
        sources = {key + "_root": shared.checked_path(value) for key in ("ion", "electron")
                   if (value := (fields[key].value or "").strip())}
        output, entries = find_saved_maps(shared.checked_path(directory), sources)
        view.results.clear()
        with view.results:
            render_results(output, entries)
        view.open_console()
    except (OSError, ValueError, KeyError) as exc:
        ui.notify(str(exc), type="warning")


def build(jobs):
    shot_covariance.build(jobs, tof_map=True, results_builder=show_results, saved_results=show_saved)
