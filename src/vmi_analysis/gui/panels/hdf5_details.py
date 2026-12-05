"""File details disclosure for HDF5 inputs and results."""

import asyncio
from pathlib import Path

from nicegui import ui
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vmi_analysis.hdf5_details import TPX3_TOT_BIN_NS, inspect_hdf5, read_timewalk_data

from ..centroid_plots import SERIES_COLORS, _style, plot_options
from ..shared import workspace_root
from ..jobs import ResourceBusyError
from .common import REPO_ROOT, num_input, path_input


DEFAULT_MINIMUM_SAMPLES = 100
PIXEL_TOT_BANDS = (0, 500, 1000, 1500, 2000)
PROFILE_DASHES = ("solid", "dash", "dot", "dashdot", "longdash")


def _visible_delays(matrix, minimum):
    return np.where(matrix.samples >= minimum, matrix.mean_dtoa_ns, np.nan)


def _delay_scale(delays):
    limit = np.nanmax(np.abs(delays), initial=1.0)
    return dict(z=delays, zmin=-limit, zmax=limit)


def timewalk_figure(matrix, minimum=DEFAULT_MINIMUM_SAMPLES):
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                           subplot_titles=("Timewalk matrix", "Sample count"))
    coordinates = dict(x0=float(matrix.cluster_tot_ns[0]), dx=TPX3_TOT_BIN_NS,
                       y0=float(matrix.pixel_tot_ns[0]), dy=TPX3_TOT_BIN_NS,
                       zsmooth=False, hoverongaps=False)
    hover = "Cluster ToT %{x:g} ns<br>Pixel ToT %{y:g} ns<br>Samples %{customdata:,.0f}"
    figure.add_trace(go.Heatmap(
        **coordinates, **_delay_scale(_visible_delays(matrix, minimum)), customdata=matrix.samples,
        colorscale="RdBu_r",
        colorbar=dict(title_text="Mean ΔToA<br>(ns)", y=0.78, len=0.44),
        hovertemplate=hover + "<br>Mean ΔToA %{z:.2f} ns<extra></extra>",
    ), row=1, col=1)

    log_samples = np.log10(matrix.samples, out=np.full_like(matrix.samples, np.nan), where=matrix.samples > 0)
    max_log = np.nanmax(log_samples, initial=1.0)
    decades = list(range(0, int(max_log) + 1, max(1, int(max_log) // 5)))
    figure.add_trace(go.Heatmap(
        **coordinates, z=log_samples, customdata=matrix.samples, zmin=0, zmax=max_log,
        colorscale="Viridis",
        colorbar=dict(title_text="Samples<br>(log scale)", y=0.22, len=0.44, tickmode="array",
                      tickvals=decades, ticktext=[f"{10 ** power:,}" for power in decades]),
        hovertemplate=hover + "<extra></extra>",
    ), row=2, col=1)

    _style(figure, "")
    figure.update_layout(height=690, margin=dict(l=72, r=100, t=36, b=62), uirevision="timewalk")
    figure.update_yaxes(title_text="Pixel ToT (ns)", automargin=True)
    figure.update_yaxes(matches="y", row=2, col=1)
    figure.update_xaxes(title_text="Cluster ToT (ns)", automargin=True, row=2, col=1)
    return figure


def _show_timewalk(matrix):
    occupied = np.count_nonzero(matrix.samples)

    def coverage(minimum):
        visible = np.count_nonzero(np.isfinite(_visible_delays(matrix, minimum)))
        return f"{visible:,} of {occupied:,} populated bins shown in the timewalk matrix."

    def update_minimum(event):
        minimum = event.value
        if minimum is None or not np.isfinite(minimum) or minimum < 1 or int(minimum) != minimum:
            return
        figure.data[0].update(_delay_scale(_visible_delays(matrix, int(minimum))))
        chart.update_figure(plot_options(figure))
        status.text = coverage(int(minimum))

    with ui.row().classes("w-full items-center gap-4"):
        num_input("Minimum samples per bin", DEFAULT_MINIMUM_SAMPLES, min=1, step=1,
                  on_change=update_minimum).props("debounce=250").classes("w-56 max-w-full")
        status = ui.label(coverage(DEFAULT_MINIMUM_SAMPLES)).classes("vmi-subtitle").props('role="status"')
    ui.label("The minimum filters the timewalk matrix. Sample count shows every populated bin.").classes("vmi-caption")
    figure = timewalk_figure(matrix)
    chart = ui.plotly(plot_options(figure)).classes("w-full min-w-0")


def timewalk_lut_figure(lut):
    figure = go.Figure(go.Scatter(
        x=lut.pixel_tot_ns, y=lut.correction_ns, customdata=lut.samples,
        mode="lines+markers", marker=dict(size=4),
        hovertemplate="Pixel ToT %{x:g} ns<br>Correction %{y:.2f} ns<br>Samples %{customdata:,.0f}<extra></extra>",
    ))
    _style(figure, "Timewalk correction curve (LUT)")
    figure.update_layout(height=355, margin=dict(l=58, r=20, t=60, b=65))
    figure.update_xaxes(title_text="Pixel ToT (ns)", automargin=True)
    figure.update_yaxes(title_text="Correction to subtract (ns)", automargin=True)
    return figure


def _cutoff_profile(matrix, low, high):
    band = (matrix.pixel_tot_ns >= low) & (matrix.pixel_tot_ns < high)
    timing = matrix.mean_dtoa_ns[band]
    finite = np.isfinite(timing)
    weights = np.where(finite, matrix.samples[band], 0)
    samples = weights.sum(axis=0)
    timing_sum = (np.where(finite, timing, 0) * weights).sum(axis=0)
    mean = np.divide(timing_sum, samples, out=np.full(samples.shape, np.nan), where=samples > 0)
    return mean, samples


def timewalk_cutoff_figure(matrix, cutoff):
    figure = go.Figure()
    profiles = []
    for low in PIXEL_TOT_BANDS:
        high = low + 200
        mean, samples = _cutoff_profile(matrix, low, high)
        if np.any(samples):
            profiles.append((low, high, mean, samples))
    if not profiles:
        low, high = int(matrix.pixel_tot_ns[0]), int(matrix.pixel_tot_ns[-1]) + TPX3_TOT_BIN_NS
        mean, samples = _cutoff_profile(matrix, low, high)
        if np.any(samples):
            profiles.append((low, high, mean, samples))
    for index, (low, high, mean, samples) in enumerate(profiles):
        figure.add_trace(go.Scatter(
            x=matrix.cluster_tot_ns, y=mean, customdata=samples,
            name=f"{low}–{high - TPX3_TOT_BIN_NS} ns", mode="lines+markers", marker=dict(size=3),
            line=dict(color=SERIES_COLORS[index], dash=PROFILE_DASHES[index]),
            hovertemplate="Cluster ToT %{x:g} ns<br>Mean ΔToA %{y:.2f} ns"
                          "<br>Samples %{customdata:,.0f}<extra>Pixel ToT %{fullData.name}</extra>",
        ))
    figure.add_vline(x=cutoff, line=dict(color="#475569", dash="dash", width=1.5))
    _style(figure, "Cluster ToT cutoff analysis")
    figure.update_layout(height=420, margin=dict(l=58, r=20, t=60, b=130), uirevision="timewalk-cutoff",
                         showlegend=True, legend=dict(orientation="h", yanchor="top", y=-0.23, xanchor="left", x=0))
    half_bin = TPX3_TOT_BIN_NS / 2
    figure.update_xaxes(title_text="Cluster ToT (ns)", automargin=True,
                        range=[matrix.cluster_tot_ns[0] - half_bin, matrix.cluster_tot_ns[-1] + half_bin])
    figure.update_yaxes(title_text="Mean ΔToA (ns)", automargin=True)
    return figure


def _show_cutoff(matrix, cutoff):
    if cutoff is None or not np.isfinite(cutoff) or cutoff < 0 or int(cutoff) != cutoff:
        cutoff = int(matrix.cluster_tot_ns[0])
    counts = matrix.samples.sum(axis=0)
    total = counts.sum()

    def coverage(value):
        included = counts[matrix.cluster_tot_ns >= value].sum()
        return f"{included:,.0f} of {total:,.0f} samples at or above {value:g} ns."

    def update_cutoff(event):
        value = event.value
        if value is None or not np.isfinite(value) or value < 0 or int(value) != value:
            return
        figure.layout.shapes[0].update(x0=value, x1=value)
        chart.update_figure(plot_options(figure))
        status.text = coverage(value)

    figure = timewalk_cutoff_figure(matrix, cutoff)
    chart = ui.plotly(plot_options(figure)).classes("w-full min-w-0")
    with ui.row().classes("w-full items-center gap-3"):
        num_input("Preview cutoff (ns)", cutoff, min=0, step=TPX3_TOT_BIN_NS,
                  on_change=update_cutoff).props("debounce=250").classes("w-48 max-w-full")
        status = ui.label(coverage(cutoff)).classes("vmi-subtitle").props('role="status"')
    ui.label("Each line covers a pixel ToT band. Points are weighted by sample count. "
             "The dashed line marks the preview cutoff.").classes("vmi-caption")


def file_details(jobs, *, get_cutoff=lambda: None):
    def read(path):
        with jobs.preview_read_access([path]) as stopping:
            rows, structure = inspect_hdf5(path, stopping)
            matrix, lut = read_timewalk_data(path, stopping)
            return rows, structure, matrix, lut

    async def inspect_selected():
        selected = file_input.value.strip()
        if not selected:
            status.text = "Choose an HDF5 file."
            return
        output.clear()
        inspect_button.disable()
        status.text = "Inspecting HDF5 file…"
        try:
            path = (workspace_root(REPO_ROOT) / Path(selected).expanduser()).resolve()
            rows, structure, matrix, lut = await asyncio.to_thread(read, path)
            status.text = str(path)
            with output:
                if matrix is not None:
                    _show_timewalk(matrix)
                elif any(row["dataset"] == "/TimewalkMatrix" for row in rows):
                    ui.label("No populated timewalk bins are available to plot.").classes("vmi-subtitle")
                if matrix is not None or lut is not None:
                    columns = " xl:grid-cols-2" if matrix is not None and lut is not None else ""
                    with ui.element("div").classes(f"w-full grid grid-cols-1 gap-4{columns}"):
                        if lut is not None:
                            ui.plotly(plot_options(timewalk_lut_figure(lut))).classes("w-full min-w-0")
                        if matrix is not None:
                            with ui.column().classes("w-full min-w-0"):
                                _show_cutoff(matrix, get_cutoff())
                if rows:
                    columns = [dict(name=key, field=key, label=label, align="left")
                               for key, label in (("dataset", "Dataset"), ("metric", "Metric"), ("value", "Value"))]
                    ui.table(columns=columns, rows=[dict(row, id=index) for index, row in enumerate(rows)],
                             pagination=10).classes("w-full").props("flat dense")
                else:
                    ui.label("No recognized LUNA datasets. Open HDF5 structure to inspect this file.").classes("vmi-subtitle")
                with ui.expansion("HDF5 structure", icon="account_tree").classes("w-full"):
                    ui.label(structure).classes("block w-full font-mono text-xs overflow-auto") \
                        .style("white-space: pre; max-height: 28rem")
        except (OSError, ValueError, ResourceBusyError) as exc:
            status.text = f"Could not inspect the file. {exc}"
        finally:
            inspect_button.enable()

    with ui.expansion("Inspect HDF5 files", icon="description").classes("w-full") \
            .style("scroll-margin-top: var(--vmi-header-h)") as details:
        with ui.row().classes("w-full items-center"):
            file_input = path_input("HDF5 file", browse="file", filters=[".h5", ".hdf5"]).classes("flex-1")
            inspect_button = ui.button("Inspect file", on_click=inspect_selected).props("outline")
        status = ui.label("").classes("vmi-subtitle break-all").props('role="status"')
        output = ui.column().classes("w-full")

    async def inspect_output(path):
        if not inspect_button.enabled:
            return
        details.open()
        file_input.value = str(path)
        ui.run_javascript(f'getHtmlElement({details.id}).scrollIntoView({{block: "start"}})')
        await inspect_selected()

    return inspect_output
