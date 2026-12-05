"""File details disclosure for HDF5 inputs and results."""

import asyncio
from pathlib import Path

from nicegui import ui
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vmi_analysis.hdf5_details import TPX3_TOT_BIN_NS, inspect_hdf5, read_timewalk_grid

from ..centroid_plots import _style, plot_options
from ..shared import workspace_root
from ..jobs import ResourceBusyError
from .common import REPO_ROOT, num_input, path_input


DEFAULT_MINIMUM_SAMPLES = 100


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


def file_details(jobs):
    def read(path):
        with jobs.preview_read_access([path]) as stopping:
            rows, structure = inspect_hdf5(path, stopping)
            return rows, structure, read_timewalk_grid(path, stopping)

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
            rows, structure, matrix = await asyncio.to_thread(read, path)
            status.text = str(path)
            with output:
                if matrix is not None:
                    _show_timewalk(matrix)
                elif any(row["dataset"] == "/TimewalkMatrix" for row in rows):
                    ui.label("No populated timewalk bins are available to plot.").classes("vmi-subtitle")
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
