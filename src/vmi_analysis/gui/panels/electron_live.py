"""Experimental local preview and accumulation of electron frames."""

import asyncio
from dataclasses import dataclass
from ipaddress import ip_address
from secrets import token_urlsafe
from subprocess import SubprocessError

from fastapi import HTTPException, Request
from nicegui import app, ui
import numpy as np
import plotly.graph_objects as go
from starlette.requests import ClientDisconnect

from vmi_analysis.live_electron import FrameResult, FrameSettings, LiveFrameWorker
from vmi_analysis.pes_julia import HDF5_SUFFIXES, ROTATIONS

from .. import shared, theme
from ..centroid_plots import _style, plot_options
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


def _figures(settings=None, energy=None, data=None, *, revision="live", accumulated=False):
    histogram = _style(go.Figure(), "Accumulated 2D centroid histogram" if accumulated else "2D centroid histogram")
    spectrum = _style(go.Figure(), "Accumulated energy spectrum" if accumulated else "Energy spectrum")
    for chart in (histogram, spectrum):
        chart.update_layout(height=660, margin={"t": 60}, uirevision=revision)
    histogram.update_xaxes(title="Detector X (pixels)", constrain="domain")
    histogram.update_yaxes(title="Detector Y (pixels)", scaleanchor="x", scaleratio=1, constrain="domain")
    calibrated = settings is not None and settings.alpha is not None
    spectrum.update_xaxes(title="Electron kinetic energy (eV)" if calibrated else "Radius squared (px²)")
    spectrum.update_yaxes(title="Electron yield (electrons/eV)" if calibrated else "Electron yield (electrons/px²)")
    if settings is not None:
        histogram.update_xaxes(range=[0.5, settings.side + 0.5])
        histogram.update_yaxes(range=[0.5, settings.side + 0.5])
    if data is not None:
        counts, density = data
        edges = settings.histogram_edges
        histogram.add_heatmap(x=edges, y=edges, z=counts, zmin=0, colorscale="Viridis",
                              colorbar={"title": "Counts", "thickness": 12},
                              hovertemplate="X %{x:.1f}<br>Y %{y:.1f}<br>%{z} counts<extra></extra>")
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
        with ui.expansion("HGCM centroiding").classes("w-full"):
            with field_grid(4):
                threshold = number("threshold", "Threshold above background", 28)
                min_area = number("min_area", "Minimum area (pixels)", 2)
                overlap_area = number("overlap_area", "Overlap area (pixels)", 200)
                merge_radius = number("merge_radius", "Merge radius (pixels)", 1.5)
        with ui.row().classes("items-center gap-4"):
            button = theme.run_button("Start receiving")
            status = ui.label("Stopped").classes("vmi-caption").props('role="status"')
        with ui.expansion("Send a frame").classes("w-full") as sender:
            ui.label("Send one little-endian UInt16 frame in row-major (Y, X) order. Wait for each response before sending another.") \
                .classes("vmi-caption")
            example = ui.code("", language="python").classes("w-full")
        sender.visible = False

    def plot_pair(*, accumulated=False):
        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-2 gap-4 w-full"):
            return [ui.plotly(plot_options(figure)).classes("w-full min-w-0")
                    for figure in _figures(accumulated=accumulated)]

    plots = plot_pair()
    counters = ui.label().classes("vmi-caption")
    total_counters = ui.label("0 frames accumulated").classes("vmi-caption")
    plots.extend(plot_pair(accumulated=True))
    controls = (basis, side, pbasex, hgcm, center_x, center_y, rotation, alpha, reg,
                threshold, min_area, overlap_area, merge_radius)

    def draw(settings, energy=None, latest=None, totals=None):
        latest_data = (latest.histogram, latest.density) if latest is not None else None
        figures = (*_figures(settings, energy, latest_data, revision=token),
                   *_figures(settings, energy, totals, revision=token, accumulated=True))
        for plot, figure in zip(plots, figures, strict=True):
            plot.update_figure(plot_options(figure))

    def show_frames(active_feed):
        nonlocal displayed
        if active_feed.frames == displayed:
            return
        displayed = active_feed.frames
        result = active_feed.latest
        draw(active_feed.worker.settings, active_feed.worker.energy, result, active_feed.totals)
        counters.set_text(f"Frame {displayed:,} · {int(result.histogram.sum()):,} detections · {result.elapsed_ms:.1f} ms")
        total_counters.set_text(f"Frames accumulated {displayed:,} · {int(active_feed.totals[0].sum()):,} detections")

    async def stop(message="Stopped", *, update_ui=True):
        nonlocal token, feed
        if feed is None:
            return
        active_token, active_feed = token, feed
        if update_ui:
            button.disable()
            show_frames(active_feed)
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
        else:
            show_frames(feed)

    timer = ui.timer(0.25, refresh, active=False)

    async def start_or_stop():
        nonlocal token, feed, displayed
        if feed is not None:
            await stop()
            return
        try:
            settings = FrameSettings.validated(side.value, center_x.value, center_y.value, rotation.value, alpha.value,
                                               reg.value, threshold.value, min_area.value, overlap_area.value,
                                               merge_radius.value)
            feed = active = FrameFeed(LiveFrameWorker(pbasex.value, hgcm.value, basis.value, settings))
        except (ValueError, OSError) as exc:
            status.set_text(str(exc))
            return
        token = token_urlsafe(24)
        _feeds[token] = active
        displayed = 0
        counters.set_text("")
        total_counters.set_text("0 frames accumulated")
        draw(settings)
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
