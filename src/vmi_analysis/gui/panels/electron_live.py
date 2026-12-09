"""Experimental local preview and accumulation of electron frames."""

import asyncio
from dataclasses import dataclass
from importlib.util import find_spec
from math import isfinite, log10
from subprocess import SubprocessError

from nicegui import app, ui
import numpy as np
import plotly.graph_objects as go

from vmi_analysis.live_electron import (
    DEFAULT_FLASH_PROFILE, MAX_SIDE, FlashSettings, FrameResult, FrameSettings, LiveFrameWorker,
)
from vmi_analysis.pes_julia import HDF5_SUFFIXES, ROTATIONS

from .. import shared, theme
from ..centroid_plots import COLORMAPS, _heatmap, _log_colorbar_ticks, _style, linear_axis_limits, plot_options
from .abel_quadrants import detector_quadrant_fields
from .common import acquisition_endpoint, field_grid, num_input, path_input, persist


PANEL_NAME = "Live Electron Frame"
FRAME_QUEUE = 8
MAX_FRAME_BYTES = MAX_SIDE ** 2 * 2
DEFAULT_ENDPOINT = "tcp://127.0.0.1:5557"


@dataclass(frozen=True)
class FrameRejections:
    count: int = 0
    last_size: int = 0
    last_parts: int = 0


@dataclass
class FrameFeed:
    worker: LiveFrameWorker
    close_task: asyncio.Task[None] | None = None
    receiver: asyncio.Task[None] | None = None
    frames: int = 0
    latest: FrameResult | None = None
    totals: tuple[np.ndarray, np.ndarray] | None = None
    quadrant_total: np.ndarray | None = None
    rejections: FrameRejections = FrameRejections()
    error: str = ""

    @property
    def stopping(self) -> bool:
        return self.close_task is not None

    def add_frame(self, result: FrameResult):
        if self.totals is None:
            self.totals = result.histogram.astype(np.uint64), result.density.copy()
        else:
            counts, density = self.totals
            counts += result.histogram
            density += result.density
        if result.quadrant_histogram is not None:
            if self.quadrant_total is None:
                self.quadrant_total = result.quadrant_histogram.astype(np.uint64)
            else:
                self.quadrant_total += result.quadrant_histogram
        self.latest = result
        self.frames += 1


@dataclass(frozen=True)
class PlotDisplay:
    detector_x: tuple[float | None, float | None] = (None, None)
    detector_y: tuple[float | None, float | None] = (None, None)
    spectrum_x: tuple[float | None, float | None] = (None, None)
    spectrum_y: tuple[float | None, float | None] = (None, None)
    log_counts: bool = False
    live_colormap: str = "Viridis"
    accumulated_colormap: str = "Viridis"


_feeds: dict[int, FrameFeed] = {}


async def _close_feed(feed):
    if feed.close_task is None:
        feed.close_task = asyncio.create_task(_finish_close_feed(feed))
    await asyncio.shield(feed.close_task)


async def _finish_close_feed(feed):
    try:
        await asyncio.to_thread(feed.worker.close)
    finally:
        if feed.receiver is not None:
            await asyncio.gather(feed.receiver, return_exceptions=True)
        _feeds.pop(id(feed), None)


@app.on_shutdown
async def _close_feeds():
    await asyncio.gather(*(_close_feed(feed) for feed in tuple(_feeds.values())))


def _receive_frames(feed, endpoint, loop, ready):
    import zmq

    expected = feed.worker.settings.frame_bytes

    async def publish(result):
        if not feed.stopping:
            feed.add_frame(result)

    try:
        with zmq.Context.instance().socket(zmq.SUB) as socket:
            socket.linger = 0
            socket.rcvtimeo = 100
            socket.rcvhwm = FRAME_QUEUE
            # Leave room to diagnose a publisher using another supported frame size.
            socket.maxmsgsize = MAX_FRAME_BYTES
            socket.subscribe(b"")
            socket.connect(endpoint)
            loop.call_soon_threadsafe(ready.set_result, None)
            while not feed.stopping:
                try:
                    message = socket.recv(copy=False)
                except zmq.Again:
                    continue
                data = message.buffer
                size, parts = len(data), 1
                while socket.getsockopt(zmq.RCVMORE) and not feed.stopping:
                    size += len(socket.recv(copy=False).buffer)
                    parts += 1
                if feed.stopping:
                    break
                if parts != 1 or size != expected:
                    feed.rejections = FrameRejections(feed.rejections.count + 1, size, parts)
                else:
                    result = feed.worker.process_frame(data)
                    asyncio.run_coroutine_threadsafe(publish(result), loop).result()
    except (zmq.ZMQError, OSError, RuntimeError, ValueError) as exc:
        def report(error):
            if not ready.done():
                ready.set_exception(error)
            elif not feed.stopping:
                feed.error = str(error)
        loop.call_soon_threadsafe(report, exc)


async def _start_receiver(feed, endpoint):
    loop = asyncio.get_running_loop()
    ready = loop.create_future()
    feed.receiver = asyncio.create_task(asyncio.to_thread(_receive_frames, feed, endpoint, loop, ready))
    await asyncio.shield(ready)


def _spectrum_axis(bounds, values):
    minimum, maximum = bounds
    if maximum is None and minimum is not None and minimum >= values.max():
        maximum = minimum + max(abs(minimum) * 0.05, 1.0)
        if not isfinite(maximum):
            minimum = maximum = None
    elif minimum is None and maximum is not None and maximum <= values.min():
        minimum = maximum - max(abs(maximum) * 0.05, 1.0)
        if not isfinite(minimum):
            minimum = maximum = None
    return linear_axis_limits(minimum, maximum)


def _centroid_heatmap(counts, edges, log_counts, colormap, *, selected_only=False):
    hover = "X %{x:.1f}<br>Y %{y:.1f}<br>"
    if not log_counts:
        values = np.where(counts > 0, counts, np.nan) if selected_only else counts
        return go.Heatmap(x=edges, y=edges, z=values, zmin=0, colorscale=colormap, hoverongaps=False,
                          colorbar={"title": "Counts", "thickness": 12},
                          hovertemplate=hover + "%{z} counts<extra></extra>")
    trace = _heatmap(counts, logarithmic=True)
    high = max(float(trace.zmax), log10(2))
    ticks, labels = _log_colorbar_ticks(0, high, include_endpoints=True)
    return trace.update(x=edges, y=edges, zmin=0, zmax=high, colorscale=colormap,
                        colorbar={"title": "Counts<br>(log)", "thickness": 12, "tickvals": ticks, "ticktext": labels},
                        hovertemplate=hover + "%{customdata} counts<extra></extra>")


def _figures(settings=None, energy=None, data=None, *, revision="live", accumulated=False, display=PlotDisplay(),
             selected_only=False):
    histogram_title = "Accumulated 2D centroid histogram" if accumulated else "2D centroid histogram"
    if selected_only:
        histogram_title += " · pBASEX quadrants"
    histogram = _style(go.Figure(), histogram_title)
    spectrum = _style(go.Figure(), "Accumulated energy spectrum" if accumulated else "Energy spectrum")
    for chart in (histogram, spectrum):
        chart.update_layout(height=660, margin={"t": 60})
    histogram.update_layout(uirevision=f"{revision}:{display.detector_x}:{display.detector_y}")
    spectrum.update_layout(uirevision=f"{revision}:{display.spectrum_x}:{display.spectrum_y}")
    histogram.update_xaxes(title="Detector X (pixels)", constrain="domain")
    histogram.update_yaxes(title="Detector Y (pixels)", scaleanchor="x", scaleratio=1, constrain="domain")
    calibrated = settings is not None and settings.alpha is not None
    spectrum.update_xaxes(title="Electron kinetic energy (eV)" if calibrated else "Radius squared (px²)")
    spectrum.update_yaxes(title="Electron yield (electrons/eV)" if calibrated else "Electron yield (electrons/px²)")
    if settings is not None:
        maximum = settings.side + 0.5
        for axis, (minimum, upper) in ((histogram.update_xaxes, display.detector_x),
                                       (histogram.update_yaxes, display.detector_y)):
            axis(range=[0.5 if minimum is None else minimum, maximum if upper is None else upper])
    if data is not None:
        counts, density = data
        colormap = display.accumulated_colormap if accumulated else display.live_colormap
        histogram.add_trace(_centroid_heatmap(counts, settings.histogram_edges, display.log_counts, colormap,
                                             selected_only=selected_only))
        spectrum.update_xaxes(**_spectrum_axis(display.spectrum_x, energy))
        spectrum.update_yaxes(**_spectrum_axis(display.spectrum_y, density))
        spectrum.add_scatter(x=energy, y=density, mode="lines",
                             hovertemplate="%{x:.5g}<br>%{y:.5g}<extra></extra>")
    return histogram, spectrum


def build(_jobs):
    theme.panel_header(PANEL_NAME, "View the histogram and spectrum of each electron frame and the running totals.")
    if shared.SERVER:
        ui.label("Available in the local workbench.").classes("vmi-subtitle")
        return

    client = ui.context.client
    store = shared.settings_store()
    sibling = shared.workspace_root().parent
    feed = None
    shown_feed = None
    displayed = 0
    displayed_rejections = 0

    def field(key, widget):
        return persist(widget, f"electron_live.{key}")

    def number(key, label, value=None):
        return field(key, num_input(label, value, step="any"))

    with theme.panel_card():
        with field_grid():
            basis = field("basis", path_input("Existing pBASEX quadrant basis", store.get("pes_julia.basis", ""),
                                             browse="file", filters=list(HDF5_SUFFIXES)))
            side = number("side", "Square frame side (pixels)", 1024)
            pbasex = field("pbasex_repo", path_input("PBASEX-Julia checkout", store.get("pes_julia.pbasex_repo",
                                                    str(sibling / "PBASEX-Julia")), browse="dir"))
            hgcm = field("hgcm_repo", path_input("HGCM.jl checkout", str(sibling / "HGCM.jl"), browse="dir"))
        with ui.expansion("Detector geometry and energy calibration").classes("w-full"):
            with field_grid(3):
                center_x = number("center_x", "Center X (one-based column)")
                center_y = number("center_y", "Center Y (one-based row)")
                rotation = field("rotation", ui.select(list(ROTATIONS), value=0, label="Rotation (° counterclockwise)")
                                 .props("outlined dense"))
                alpha = number("alpha", "Energy calibration (eV/px²)")
                reg = number("regularization", "Regularization", 10)
            ui.label("Enter the center before rotation. A blank center uses the frame midpoint. "
                     "A blank calibration displays the spectrum in px².").classes("vmi-caption")
            theme.form_section("pBASEX quadrants after rotation")
            quadrant_fields = detector_quadrant_fields(lambda widget, key: field(key, widget))
            ui.label("Use Plot display to show the selected quadrants in both histograms.") \
                .classes("vmi-caption")
        with ui.expansion("HGCM centroiding", value=True).classes("w-full"):
            with field_grid():
                overlap_method = field("overlap_method", ui.select({"profile": "Flash profile fitting",
                                                                    "gradient": "Gradient splitting"},
                                                                   value="profile", label="Overlap method")
                                       .props("outlined dense"))
                threshold = number("threshold", "Threshold above background", 28)
                min_area = number("min_area", "Minimum area (pixels)", 2)
                overlap_area = number("overlap_area", "Overlap area (pixels)", 200)
                workers = number("workers", "Julia workers").props('placeholder="Auto"')
                tiles = number("tiles", "Labeling strips", 8)
            with ui.column().classes("w-full") as gradient_fields:
                merge_radius = number("merge_radius", "Merge radius (pixels)", 1.5)
            gradient_fields.bind_visibility_from(overlap_method, "value", lambda value: value == "gradient")
            with ui.column().classes("w-full") as template_fields:
                with field_grid():
                    default_profile = str(DEFAULT_FLASH_PROFILE)
                    profile = field("profile", path_input("Measured flash profile (HDF5)", default_profile,
                                                          browse="file", filters=list(HDF5_SUFFIXES)))
                    if not profile.value:
                        profile.value = default_profile
                    profile_dataset = field("profile_dataset", ui.input("HDF5 profile dataset", value="profile")
                                            .props("outlined dense"))
                    amplitude = number("min_amplitude", "Minimum fitted amplitude (ADU)", 60)
                    separation = number("min_separation", "Minimum fitted separation (pixels)", 2)
                    passes = number("fit_passes", "Fit passes", 3)
                    subpixels = number("subpixels", "Subpixel subdivisions", 4)
                    saturation = number("saturation", "Saturation level (ADU)").props('placeholder="Off"')
                    warm_start = field("gradient_warm_start", ui.checkbox("Gradient warm start", value=True))
                ui.label("Use a measured template from the same detector settings. "
                         "The 2D HDF5 dataset uses row and column order.").classes("vmi-caption")
            template_fields.bind_visibility_from(overlap_method, "value", lambda value: value == "profile")
        publisher = field("endpoint", ui.input("Acquisition publisher", value=DEFAULT_ENDPOINT)
                          .props("outlined dense").classes("w-full"))
        with ui.row().classes("items-center gap-4"):
            button = theme.run_button("Start receiving")
            status = ui.label("Stopped").classes("vmi-caption").props('role="status"')
        rejection_status = ui.label().classes("vmi-caption text-negative").props('role="status"')
        rejection_status.set_visibility(False)
        with ui.expansion("Send a frame").classes("w-full") as sender:
            ui.label("Publish one little-endian UInt16 frame in row-major (Y, X) order per message. "
                     "The panel may miss frames if it falls behind.") \
                .classes("vmi-caption")
            example = ui.code("", language="python").classes("w-full")
        sender.visible = False

    with theme.panel_card(), ui.expansion("Plot display", value=False).classes("w-full"):
        with field_grid():
            limit_fields = [
                tuple(number(f"{key}_{bound}", f"{label} {bound}{unit}").props('placeholder="Auto"')
                      for bound in ("min", "max"))
                for key, label, unit in (("detector_x", "Detector X", " (pixels)"),
                                         ("detector_y", "Detector Y", " (pixels)"),
                                         ("spectrum_x", "Spectrum X", ""), ("spectrum_y", "Spectrum Y", ""))
            ]
        log_counts = field("log_counts", ui.checkbox("Log color scale for both 2D histograms", value=False))
        show_quadrants = field("show_quadrants", ui.checkbox("Show only selected pBASEX quadrants in both histograms",
                                                           value=False))
        with field_grid():
            live_colormap = field("live_colormap", ui.select(list(COLORMAPS), value="Viridis",
                                                             label="Live histogram colormap").props("outlined dense"))
            accumulated_colormap = field("accumulated_colormap", ui.select(list(COLORMAPS), value="Viridis",
                                                                           label="Accumulated histogram colormap")
                                         .props("outlined dense"))
        limit_warning = ui.label("Enter finite limits with each minimum below its maximum.") \
            .classes("vmi-caption text-negative").props("role=status")
        limit_warning.set_visibility(False)

    def plot_pair(*, accumulated=False):
        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-2 gap-4 w-full"):
            return [ui.plotly(plot_options(figure)).classes("w-full min-w-0")
                    for figure in _figures(accumulated=accumulated)]

    plots = plot_pair()
    counters = ui.label().classes("vmi-caption")
    total_counters = ui.label("0 frames accumulated").classes("vmi-caption")
    plots.extend(plot_pair(accumulated=True))
    controls = (publisher, basis, side, pbasex, hgcm, center_x, center_y, rotation, alpha, reg, *quadrant_fields.values(),
                threshold, min_area, overlap_area, merge_radius, overlap_method, workers, tiles,
                profile, profile_dataset, amplitude, separation, passes, subpixels, saturation, warm_start)

    def draw():
        nonlocal displayed
        settings = shown_feed.worker.settings if shown_feed is not None else None
        energy = shown_feed.worker.energy if shown_feed is not None else None
        latest = shown_feed.latest if shown_feed is not None else None
        totals = shown_feed.totals if shown_feed is not None else None
        detector_max = settings.side + 0.5 if settings is not None else float("inf")
        bounds = []
        invalid = False
        for index, (lower, upper) in enumerate(limit_fields):
            low, high = lower.value, upper.value
            effective_low = 0.5 if low is None and index < 2 else low
            effective_high = detector_max if high is None and index < 2 and settings is not None else high
            try:
                linear_axis_limits(effective_low, effective_high)
            except ValueError:
                invalid = True
                low = high = None
            bounds.append((low, high))
        limit_warning.set_visibility(invalid)
        display = PlotDisplay(*bounds, log_counts=log_counts.value, live_colormap=live_colormap.value,
                              accumulated_colormap=accumulated_colormap.value)
        latest_data = (latest.histogram, latest.density) if latest is not None else None
        selected_only = show_quadrants.value and latest is not None and latest.quadrant_histogram is not None
        if selected_only:
            latest_data = (latest.quadrant_histogram, latest.density)
            totals = (shown_feed.quadrant_total, totals[1])
        figures = (*_figures(settings, energy, latest_data, revision=id(shown_feed), display=display,
                             selected_only=selected_only),
                   *_figures(settings, energy, totals, revision=id(shown_feed), display=display, accumulated=True,
                             selected_only=selected_only))
        for plot, figure in zip(plots, figures, strict=True):
            plot.update_figure(plot_options(figure))
        if latest is not None:
            displayed = shown_feed.frames
            counters.set_text(f"Frame {displayed:,} · {int(latest_data[0].sum()):,} detections · {latest.elapsed_ms:.1f} ms")
            total_counters.set_text(f"Frames accumulated {displayed:,} · {int(totals[0].sum()):,} detections")

    for pair in limit_fields:
        for widget in pair:
            widget.on_value_change(draw)
    for widget in (log_counts, show_quadrants, live_colormap, accumulated_colormap):
        widget.on_value_change(draw)

    def show_rejections(active_feed):
        nonlocal displayed_rejections
        rejected = active_feed.rejections
        if rejected.count == displayed_rejections:
            return
        displayed_rejections = rejected.count
        frames = "frame" if rejected.count == 1 else "frames"
        parts = f" across {rejected.last_parts:,} parts" if rejected.last_parts > 1 else ""
        rejection_status.set_text(
            f"Rejected {rejected.count:,} {frames}. Expected one part of {active_feed.worker.settings.frame_bytes:,} bytes. "
            f"The last message had {rejected.last_size:,} bytes{parts}."
        )
        rejection_status.set_visibility(True)

    async def stop(message="Stopped", *, update_ui=True):
        nonlocal feed
        if feed is None:
            return
        active_feed = feed
        if update_ui:
            button.disable()
        try:
            await _close_feed(active_feed)
        except (OSError, SubprocessError) as exc:
            message = str(exc)
        finally:
            if feed is active_feed:
                feed = None
                timer.deactivate()
                if update_ui and not client.is_deleted:
                    sender.visible = False
                    status.set_text(message)
                    button.text = "Start receiving"
                    button.props("color=primary")
                    button.enable()
                    for control in controls:
                        control.enable()
                    show_rejections(active_feed)
                    if active_feed.frames != displayed:
                        draw()

    async def refresh():
        if feed is None or feed.stopping:
            return
        if feed.error or feed.worker.process.poll() is not None:
            await stop(feed.error or str(feed.worker._failure()))
            return
        show_rejections(feed)
        if feed.frames and status.text == "Waiting for frames":
            status.set_text("Receiving frames")
        if feed.frames != displayed:
            draw()

    timer = ui.timer(0.25, refresh, active=False)

    async def start_or_stop():
        nonlocal feed, shown_feed, displayed, displayed_rejections
        if feed is not None:
            await stop()
            return
        if find_spec("zmq") is None:
            status.set_text("Install live monitoring with uv sync --extra live, then restart the server.")
            return
        import zmq

        try:
            endpoint = acquisition_endpoint(publisher.value)
            flash = None
            if overlap_method.value == "profile":
                flash = FlashSettings.validated(profile.value, profile_dataset.value, amplitude.value,
                                                separation.value, passes.value, saturation.value, subpixels.value,
                                                gradient_warm_start=warm_start.value)
            settings = FrameSettings.validated(side.value, center_x.value, center_y.value, rotation.value, alpha.value,
                                               reg.value, threshold.value, min_area.value, overlap_area.value,
                                               merge_radius.value if flash is None else 1.5, flash=flash,
                                               workers=workers.value, tiles=tiles.value,
                                               quadrants=",".join(name for name, checkbox in quadrant_fields.items()
                                                                  if checkbox.value))
            feed = active = FrameFeed(LiveFrameWorker(pbasex.value, hgcm.value, basis.value, settings))
        except (ValueError, OSError) as exc:
            status.set_text(str(exc))
            return
        _feeds[id(active)] = active
        shown_feed = active
        displayed = 0
        displayed_rejections = 0
        rejection_status.set_visibility(False)
        counters.set_text("")
        total_counters.set_text("0 frames accumulated")
        draw()
        status.set_text("Preparing Julia and the pBASEX response…")
        button.text = "Stop receiving"
        button.props("color=negative")
        for control in controls:
            control.disable()
        try:
            await asyncio.to_thread(active.worker.wait_ready)
        except (RuntimeError, OSError, ValueError) as exc:
            if feed is active and not active.stopping:
                await stop(str(exc))
            return
        if feed is not active or active.stopping:
            return
        try:
            await _start_receiver(active, endpoint)
        except (zmq.ZMQError, OSError, RuntimeError, ValueError) as exc:
            if feed is active and not active.stopping:
                await stop(str(exc))
            return
        if feed is not active or active.stopping:
            return
        status.set_text("Waiting for frames")
        example.content = (
            'import time\nimport numpy as np\nimport zmq\n\n'
            'with zmq.Context() as context, context.socket(zmq.PUB) as socket:\n'
            f'    socket.sndhwm = {FRAME_QUEUE}\n'
            '    socket.linger = 1000\n'
            f'    socket.bind({endpoint!r})\n'
            '    time.sleep(1)  # Give the subscriber time to connect.\n'
            '    data = np.ascontiguousarray(frame, dtype="<u2").tobytes()\n'
            '    socket.send(data)'
        )
        sender.visible = True
        timer.activate()

    def disconnect():
        if feed is not None:
            return stop(update_ui=False)

    button.on_click(start_or_stop)
    client.on_delete(disconnect)
