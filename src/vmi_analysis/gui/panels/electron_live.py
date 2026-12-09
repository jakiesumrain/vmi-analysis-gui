"""Experimental local preview and accumulation of electron frames."""

import asyncio
from dataclasses import dataclass
from ipaddress import ip_address
from math import isfinite, log10
from secrets import token_urlsafe
from subprocess import SubprocessError

from fastapi import HTTPException, Request
from nicegui import app, ui
import numpy as np
import plotly.graph_objects as go
from starlette.requests import ClientDisconnect

from vmi_analysis.live_electron import DEFAULT_FLASH_PROFILE, FlashSettings, FrameResult, FrameSettings, LiveFrameWorker
from vmi_analysis.pes_julia import HDF5_SUFFIXES, ROTATIONS

from .. import shared, theme
from ..centroid_plots import _heatmap, _log_colorbar_ticks, _style, linear_axis_limits, plot_options
from .common import field_grid, num_input, path_input, persist


PANEL_NAME = "Live Electron Frame"
FRAME_ROUTE = "/live-electron/frame"


@dataclass
class FrameFeed:
    worker: LiveFrameWorker
    ready: bool = False
    stopping: bool = False
    busy: bool = False
    frames: int = 0
    latest: FrameResult | None = None
    totals: tuple[np.ndarray, np.ndarray] | None = None
    error: str = ""

    def add_frame(self, result: FrameResult):
        if self.totals is None:
            self.totals = result.histogram.astype(np.uint64), result.density.copy()
        else:
            counts, density = self.totals
            counts += result.histogram
            density += result.density
        self.latest = result
        self.frames += 1


@dataclass(frozen=True)
class PlotDisplay:
    detector_x: tuple[float | None, float | None] = (None, None)
    detector_y: tuple[float | None, float | None] = (None, None)
    spectrum_x: tuple[float | None, float | None] = (None, None)
    spectrum_y: tuple[float | None, float | None] = (None, None)
    log_counts: bool = False


_feeds: dict[str, FrameFeed] = {}


async def _close_feed(token, feed):
    feed.stopping = True
    try:
        await asyncio.to_thread(feed.worker.close)
    finally:
        _feeds.pop(token, None)


@app.on_shutdown
async def _close_feeds():
    await asyncio.gather(*(_close_feed(token, feed) for token, feed in tuple(_feeds.items())))


@app.post(FRAME_ROUTE)
async def receive_frame(request: Request):
    host = request.client.host if request.client else ""
    try:
        local = ip_address(host).is_loopback
    except ValueError:
        local = False
    auth = request.headers.get("authorization", "")
    feed = _feeds.get(auth.removeprefix("Bearer ")) if auth.startswith("Bearer ") else None
    if shared.SERVER or not local or feed is None or feed.stopping:
        raise HTTPException(404, "No local frame receiver for this token.")
    if feed.error or not feed.ready:
        raise HTTPException(409, feed.error or "Wait for Julia to prepare the live fit.")
    if feed.busy:
        raise HTTPException(429, "Wait for the current frame to finish before sending another.")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise HTTPException(415, "Send one raw UInt16 frame as application/octet-stream.")
    expected = feed.worker.settings.frame_bytes
    length = request.headers.get("content-length")
    if length is not None and length != str(expected):
        raise HTTPException(400, f"Expected {expected} bytes for one frame.")

    feed.busy = True
    try:
        data = bytearray()
        async with asyncio.timeout(15):
            async for chunk in request.stream():
                if len(data) + len(chunk) > expected:
                    raise HTTPException(413, f"Expected {expected} bytes for one frame.")
                data.extend(chunk)
        if len(data) != expected:
            raise HTTPException(400, f"Expected {expected} bytes for one frame.")
        if feed.stopping:
            raise HTTPException(409, "The frame receiver stopped.")
        processing = asyncio.create_task(asyncio.to_thread(feed.worker.process_frame, data))
        try:
            result = await asyncio.shield(processing)
        except asyncio.CancelledError:
            # Keep the pipes reserved until the in-flight frame returns or Stop closes them.
            await processing
            raise
        if feed.stopping:
            raise HTTPException(409, "The frame receiver stopped.")
        feed.add_frame(result)
        return {"frame": feed.frames, "detections": int(result.histogram.sum())}
    except ClientDisconnect as exc:
        raise HTTPException(400, "The sender disconnected before the frame arrived.") from exc
    except TimeoutError as exc:
        raise HTTPException(408, "The frame did not arrive in time.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        feed.error = str(exc)
        raise HTTPException(503, feed.error) from exc
    finally:
        feed.busy = False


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


def _centroid_heatmap(counts, edges, log_counts):
    hover = "X %{x:.1f}<br>Y %{y:.1f}<br>"
    if not log_counts:
        return go.Heatmap(x=edges, y=edges, z=counts, zmin=0, colorscale="Viridis",
                          colorbar={"title": "Counts", "thickness": 12},
                          hovertemplate=hover + "%{z} counts<extra></extra>")
    trace = _heatmap(counts, logarithmic=True)
    high = max(float(trace.zmax), log10(2))
    ticks, labels = _log_colorbar_ticks(0, high, include_endpoints=True)
    return trace.update(x=edges, y=edges, zmin=0, zmax=high, colorscale="Viridis",
                        colorbar={"title": "Counts<br>(log)", "thickness": 12, "tickvals": ticks, "ticktext": labels},
                        hovertemplate=hover + "%{customdata} counts<extra></extra>")


def _figures(settings=None, energy=None, data=None, *, revision="live", accumulated=False, display=PlotDisplay()):
    histogram = _style(go.Figure(), "Accumulated 2D centroid histogram" if accumulated else "2D centroid histogram")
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
        histogram.add_trace(_centroid_heatmap(counts, settings.histogram_edges, display.log_counts))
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
    token = None
    feed = None
    shown_feed = None
    displayed = 0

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
                ui.label("Use a measured template from the same detector settings. "
                         "The 2D HDF5 dataset uses row and column order.").classes("vmi-caption")
            template_fields.bind_visibility_from(overlap_method, "value", lambda value: value == "profile")
        with ui.row().classes("items-center gap-4"):
            button = theme.run_button("Start receiving")
            status = ui.label("Stopped").classes("vmi-caption").props('role="status"')
        with ui.expansion("Send a frame").classes("w-full") as sender:
            ui.label("Send one little-endian UInt16 frame in row-major (Y, X) order. Wait for each response before sending another.") \
                .classes("vmi-caption")
            example = ui.code("", language="python").classes("w-full")
        sender.visible = False

    with theme.panel_card():
        theme.form_section("Plot display")
        with field_grid():
            limit_fields = [
                tuple(number(f"{key}_{bound}", f"{label} {bound}{unit}").props('placeholder="Auto"')
                      for bound in ("min", "max"))
                for key, label, unit in (("detector_x", "Detector X", " (pixels)"),
                                         ("detector_y", "Detector Y", " (pixels)"),
                                         ("spectrum_x", "Spectrum X", ""), ("spectrum_y", "Spectrum Y", ""))
            ]
        log_counts = field("log_counts", ui.checkbox("Log color scale for both 2D histograms", value=False))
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
    controls = (basis, side, pbasex, hgcm, center_x, center_y, rotation, alpha, reg,
                threshold, min_area, overlap_area, merge_radius, overlap_method, workers, tiles,
                profile, profile_dataset, amplitude, separation, passes, subpixels, saturation)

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
        display = PlotDisplay(*bounds, log_counts.value)
        latest_data = (latest.histogram, latest.density) if latest is not None else None
        figures = (*_figures(settings, energy, latest_data, revision=id(shown_feed), display=display),
                   *_figures(settings, energy, totals, revision=id(shown_feed), display=display, accumulated=True))
        for plot, figure in zip(plots, figures, strict=True):
            plot.update_figure(plot_options(figure))
        if latest is not None:
            displayed = shown_feed.frames
            counters.set_text(f"Frame {displayed:,} · {int(latest.histogram.sum()):,} detections · {latest.elapsed_ms:.1f} ms")
            total_counters.set_text(f"Frames accumulated {displayed:,} · {int(totals[0].sum()):,} detections")

    for pair in limit_fields:
        for widget in pair:
            widget.on_value_change(draw)
    log_counts.on_value_change(draw)

    async def stop(message="Stopped", *, update_ui=True):
        nonlocal token, feed
        if feed is None:
            return
        active_token, active_feed = token, feed
        if update_ui:
            button.disable()
            if active_feed.frames != displayed:
                draw()
        try:
            await _close_feed(active_token, active_feed)
        except (OSError, SubprocessError) as exc:
            message = str(exc)
        finally:
            token, feed = None, None
            timer.deactivate()
            if update_ui:
                sender.visible = False
                status.set_text(message)
                button.text = "Start receiving"
                button.enable()
                for control in controls:
                    control.enable()

    async def refresh():
        if feed is None or feed.stopping:
            return
        if feed.error or feed.worker.process.poll() is not None:
            await stop(feed.error or str(feed.worker._failure()))
        elif feed.frames != displayed:
            draw()

    timer = ui.timer(0.25, refresh, active=False)

    async def start_or_stop():
        nonlocal token, feed, shown_feed, displayed
        if feed is not None:
            await stop()
            return
        try:
            flash = None
            if overlap_method.value == "profile":
                flash = FlashSettings.validated(profile.value, profile_dataset.value, amplitude.value,
                                                separation.value, passes.value, saturation.value, subpixels.value)
            settings = FrameSettings.validated(side.value, center_x.value, center_y.value, rotation.value, alpha.value,
                                               reg.value, threshold.value, min_area.value, overlap_area.value,
                                               merge_radius.value if flash is None else 1.5, flash=flash,
                                               workers=workers.value, tiles=tiles.value)
            feed = active = FrameFeed(LiveFrameWorker(pbasex.value, hgcm.value, basis.value, settings))
        except (ValueError, OSError) as exc:
            status.set_text(str(exc))
            return
        token = token_urlsafe(24)
        _feeds[token] = active
        shown_feed = active
        displayed = 0
        counters.set_text("")
        total_counters.set_text("0 frames accumulated")
        draw()
        status.set_text("Preparing Julia and the pBASEX response…")
        button.text = "Stop receiving"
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
        active.ready = True
        status.set_text("Waiting for frames")
        port = client.request.url.port or (443 if client.request.url.scheme == "https" else 80)
        example.content = (
            'import numpy as np\nfrom urllib.request import Request, urlopen\n\n'
            'data = np.ascontiguousarray(frame, dtype="<u2").tobytes()\n'
            f'request = Request("http://127.0.0.1:{port}{FRAME_ROUTE}", data=data, headers={{\n'
            f'    "Authorization": "Bearer {token}",\n'
            '    "Content-Type": "application/octet-stream",\n})\n'
            'with urlopen(request) as response:\n    print(response.read().decode())'
        )
        sender.visible = True
        timer.activate()

    def disconnect():
        if feed is not None:
            return stop(update_ui=False)

    button.on_click(start_or_stop)
    client.on_delete(disconnect)
