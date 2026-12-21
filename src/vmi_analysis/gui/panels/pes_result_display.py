"""Shared PES peak result tables and uncertainty displays."""

from html import escape
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go
from nicegui import ui

from vmi_analysis.pes import SPECTRUM_DENSITY_VERSION

from ..centroid_plots import SERIES_COLORS, _style


def spectrum_density_units(meta):
    x_unit = "eV" if meta.get("alpha") is not None else "detector pixel²"
    if meta.get("density_version") != SPECTRUM_DENSITY_VERSION:
        return "arb. units", f"arb. units × {x_unit}"
    numerator = "electrons" if meta.get("checkpoint_stamp") else "signal"
    return f"{numerator}/{x_unit}", numerator


def spectrum_density_title(meta):
    unit, numerator = spectrum_density_units(meta)
    if unit == "arb. units":
        quantity = "Intensity"
    elif numerator == "electrons":
        quantity = "dN/dE" if meta.get("alpha") is not None else "dN/d(r²)"
    else:
        quantity = "Signal density"
    return f"{quantity} ({unit})"


def add_fit_overlay(fig, x, total, peaks, *, name="Peak fit", color=SERIES_COLORS[1], dash="solid"):
    fig.add_scatter(x=x.tolist(), y=total.tolist(), name=name, mode="lines",
                    line={"color": color, "dash": dash})
    for peak in peaks:
        low, high = peak["window"]
        fig.add_vrect(x0=low, x1=high, fillcolor=color, line_width=0, opacity=0.10)


def result_table(headers, rows, *, compact_columns=()):
    columns = [dict(name=key, field=key, label=label) for key, label in headers.items()]
    for column in columns:
        if column["name"] in compact_columns:
            column.update(classes="vmi-pbasex-fit-column", headerClasses="vmi-pbasex-fit-column")
    return ui.table(columns=columns,
                    rows=[{"id": index, **row} for index, row in enumerate(rows)],
                    row_key="id", pagination=12).classes("w-full")


def display_number(value):
    value = float(value) if value != "" else np.nan
    return f"{value:.6g}" if np.isfinite(value) else "—"


class UncertaintyPoint(NamedTuple):
    x: float
    estimate: float | None
    se: float | None
    interval: tuple[float, float] | None


def percentile_interval(row):
    try:
        low, high = (float(row[key]) for key in ("ci_lower", "ci_upper"))
    except (KeyError, TypeError, ValueError):
        return None
    return (low, high) if np.isfinite((low, high)).all() and low <= high else None


def uncertainty_figure(series, title, x_title, y_title, *, orders=None, point_names=None,
                        percentile_label=None, show_percentiles=False):
    fig = go.Figure()
    extra = "<extra></extra>" if orders is None else "<extra>%{fullData.name}</extra>"
    hover = "<b>%{customdata}</b><br>%{x:.6g}, %{y:.6g}" if orders is None else "β%{x}: %{y:.6g}"
    interval_traces = []
    for index, (name, points) in enumerate(series):
        x, values, errors, intervals = zip(*points)
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        group = str(index)
        customdata = point_names
        template = hover
        if percentile_label:
            descriptions = [f"{interval[0]:.10g} to {interval[1]:.10g}" if interval else "unavailable"
                            for interval in intervals]
            customdata = list(zip(point_names or [""] * len(points), descriptions, strict=True))
            template = hover.replace("%{customdata}", "%{customdata[0]}") + f"<br>{percentile_label}: %{{customdata[1]}}"
        fig.add_scatter(name=name, x=x, y=values, mode="markers", marker={"size": 8, "color": color},
                        offsetgroup=group, legendgroup=group, hovertemplate=template + extra, customdata=customdata,
                        error_y=None if show_percentiles else {"type": "data", "array": errors})
        if show_percentiles:
            valid = [(point.x, *point.interval) for point in points
                     if point.estimate is not None and point.interval is not None]
            if valid:
                positions, lows, highs = zip(*valid)
                # Anchor the interval independently so a fitted estimate outside it stays visible at its true value.
                midpoints = [low / 2 + high / 2 for low, high in zip(lows, highs, strict=True)]
                interval_traces.append(go.Scatter(
                    x=positions, y=midpoints, mode="markers", marker={"size": 8, "color": "rgba(0,0,0,0)"},
                    offsetgroup=group, legendgroup=group, showlegend=False, hoverinfo="skip",
                    error_y={"type": "data", "symmetric": False, "color": color,
                             "array": [high - mid for high, mid in zip(highs, midpoints, strict=True)],
                             "arrayminus": [mid - low for mid, low in zip(midpoints, lows, strict=True)]},
                ))
    fig.add_traces(interval_traces)
    _style(fig, title)
    fig.update_layout(height=544, margin={"l": 80, "r": 30, "t": 60, "b": 60})
    fig.update_xaxes(title_text=x_title, automargin=True)
    fig.update_yaxes(title_text=y_title, automargin=True)
    if orders is not None:
        fig.update_layout(scattermode="group", scattergap=0.55, showlegend=True,
                          legend={"orientation": "v", "x": 1.02, "xanchor": "left", "y": 1, "yanchor": "top"})
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=orders,
                         tickmode="array", tickvals=orders, ticktext=[f"β{order}" for order in orders])
    return fig


def _polar_errors(points, show_percentiles, bin_width=0):
    theta, radii, bounds = [], [], []
    cap = min(1.5, bin_width * .25) if bin_width else 1.5
    for point in points:
        interval = point.interval if show_percentiles else None
        if not show_percentiles and point.se is not None and point.estimate is not None:
            interval = (point.estimate - point.se, point.estimate + point.se)
        bounds.append(" to ".join(map(display_number, interval)) if interval else "unavailable")
        if interval is None or point.estimate is None or (not bin_width and (point.x % 15 or point.x == 360)):
            continue
        # Draw each bar independently of the estimate, which can lie outside a percentile interval.
        low, high = interval
        theta.extend([point.x, point.x, None])
        radii.extend([low, high, None])
        for end in interval:
            theta.extend([point.x - cap, point.x + cap, None])
            radii.extend([end, end, None])
    return theta, radii, bounds


def angular_figure(points, *, percentile_label, show_percentiles, direct=(), bin_width=0,
                   reference=(), normalized=False):
    """Mirror point angles and interior bin centers about the polarization axis."""
    full = [*points, *(point._replace(x=360 - point.x) for point in points[-2::-1])]
    bins = [*direct, *(point._replace(x=360 - point.x) for point in reversed(direct))]
    comparison = [*reference, *(point._replace(x=360 - point.x) for point in reference[-2::-1])]
    other_theta, other_radii, other_bounds = _polar_errors(comparison, show_percentiles)
    unit = " × spherical mean" if normalized else " electrons/sr"
    theta, radii, bounds = _polar_errors(full, show_percentiles)
    direct_theta, direct_radii, direct_bounds = _polar_errors(bins, show_percentiles, bin_width)

    angles = [point.x for point in full]
    values = [point.estimate for point in full]
    extent = [v for v in [*values, *radii, *direct_radii, *other_radii,
                          *(p.estimate for p in bins + comparison)] if v is not None]
    minimum = min(0, min(extent, default=0))
    maximum = max(0, max(extent, default=0))
    pad = (maximum - minimum or 1) * 0.07
    if minimum < 0:
        minimum -= pad
    maximum += pad
    # Keep the scale readable where the curve crosses the radial labels.
    step = float(f"{(maximum - minimum) / 4:.1g}")
    ticks = np.arange(np.ceil(minimum / step), np.ceil(maximum / step)) * step
    crossing = min(points or bins, key=lambda point: abs(point.x - 72)).estimate
    tick_labels = [" " if crossing is not None and abs(tick - crossing) < pad * 1.5 else f"{tick:.3g}"
                   for tick in ticks]
    fig = go.Figure()
    _style(fig, "")
    fig.update_layout(
        height=410, margin=dict(l=48, r=48, t=44, b=44),
        polar=dict(bgcolor="white",
                   angularaxis=dict(rotation=90, direction="clockwise", dtick=30, ticksuffix="°",
                                    gridcolor="#dbe3ee", linecolor="#b6c6d9"),
                   radialaxis=dict(range=[minimum, maximum], angle=18, tickvals=ticks.tolist(), ticktext=tick_labels,
                                   tickfont_size=11,
                                   showline=False, gridcolor="#dbe3ee")))
    if minimum < 0:
        fig.add_scatterpolar(theta=list(range(361)), r=[0] * 361, mode="lines", hoverinfo="skip",
                             line=dict(color="#64748b", width=1))
    fig.add_scatterpolar(theta=[0, 0, 180, 180], r=[maximum, minimum, minimum, maximum],
                         mode="lines", hoverinfo="skip", line=dict(color="#64748b", width=1.4, dash="dash"))
    label = percentile_label if show_percentiles else "±1 SE"
    fig.add_scatterpolar(theta=angles, r=values, mode="lines", line=dict(color="#086c9f", width=2.5),
                         fill="toself" if minimum == 0 else "none", fillcolor="rgba(8,108,159,0.09)",
                         name="Legendre", customdata=bounds, hovertemplate="Legendre · %{theta} · %{r:.6g}" + unit + "<br>"
                         + label + ": %{customdata}<extra></extra>")
    markers = [point for point in full if point.x % 15 == 0 and point.x < 360]
    fig.add_scatterpolar(theta=[p.x for p in markers], r=[p.estimate for p in markers],
                         mode="markers", hoverinfo="skip",
                         marker=dict(size=5, color="white", line=dict(color="#086c9f", width=1.3)))
    if radii:
        fig.add_scatterpolar(theta=theta, r=radii, mode="lines", hoverinfo="skip",
                             line=dict(color="#086c9f" if bins or comparison else "#c75026", width=1.4))
    if comparison:
        fig.add_scatterpolar(theta=[p.x for p in comparison], r=[p.estimate for p in comparison],
                             mode="lines", name="FWHM window", line=dict(color="#b34719", dash="dash", width=2),
                             customdata=other_bounds, hovertemplate="FWHM · %{theta} · %{r:.6g}" + unit +
                             "<br>" + label + ": %{customdata}<extra></extra>")
        fig.add_scatterpolar(theta=other_theta, r=other_radii, mode="lines", hoverinfo="skip",
                             line=dict(color="#b34719", width=1.2))
    if bins:
        fig.add_scatterpolar(theta=direct_theta, r=direct_radii, mode="lines", hoverinfo="skip",
                             line=dict(color="#b34719", width=1.4))
        fig.add_scatterpolar(theta=[p.x for p in bins], r=[p.estimate for p in bins],
                             mode="markers", name="Direct slice", customdata=direct_bounds,
                             marker=dict(size=4 if bin_width < 5 else 6, color="#b34719", symbol="diamond"),
                             hovertemplate=f"Direct slice · {bin_width}° bin centered at "
                             + "%{theta} · %{r:.6g} electrons/sr<br>" + label + ": %{customdata}<extra></extra>")
    return fig


def show_peak_plots(yields, yield_names, beta_by_peak, peaks, unit, percentile_label, *,
                    chart, plot_data, yield_unit, angular_by_peak, direct_bins=None, slice_note="", joint=None,
                    default_percentiles=True):
    if not yields and not beta_by_peak:
        return
    bootstrap = percentile_label is not None
    if bootstrap:
        display = ui.select({"percentile": percentile_label, "se": "±1 standard error"},
                            value="percentile" if default_percentiles else "se", label="Error bars").props("outlined dense")
    else:
        ui.label("Error bars show ±1 standard error.").classes("vmi-caption")
    yield_chart = chart() if yields else None
    beta_chart = chart() if beta_by_peak else None
    series = [(escape(peaks[index].get("name") or f"Peak {peaks[index]['peak']}"), beta_by_peak[index])
              for index in sorted(beta_by_peak, key=lambda index: peaks[index]["center"])]
    orders = sorted({point.x for _, points in series for point in points})
    polar_charts = {}
    width = None
    if angular_by_peak:
        if joint:
            ui.label("Fitted angular distributions").classes("font-medium")
            with ui.row().classes("w-full items-center gap-4"):
                scale = ui.select({"angular": "Absolute (electrons/sr)", "angular_normalized": "Spherical mean = 1"},
                                  value="angular", label="Angular scale").props("outlined dense").classes("w-60")
                overlay = ui.checkbox("Overlay FWHM window", value=False)
            ui.label("Blue · full peak     Dashed orange · original window including background and overlap. "
                     "0° follows the polarization axis. Bars show pointwise uncertainty every 15°.").classes("vmi-caption")
        else:
            ui.label("Angular distributions · dN/dΩ (electrons/sr)").classes("font-medium")
        if direct_bins:
            options = {w: f"{w}°" for w in sorted(direct_bins)}
            options[0] = "Hide direct points"
            with ui.row().classes("w-full items-center gap-3"):
                width = ui.select(options, value=10 if 10 in direct_bins else min(direct_bins),
                                  label="Angular bin width").props("outlined dense").classes("w-48")
                ui.label("Blue curve · Legendre (bars every 15°)     ◆ Orange diamonds · direct slice (bars per bin)") \
                    .classes("vmi-caption")
            ui.label("0° follows the polarization axis. " + slice_note).classes("vmi-caption")
        elif not joint:
            ui.label("0° follows the polarization axis. Bars show pointwise uncertainty every 15°.").classes("vmi-caption")
        with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-4 w-full"):
            for index in sorted(angular_by_peak, key=lambda i: peaks[i]["center"]):
                peak = peaks[index]
                name = peak.get("name") or f"Peak {peak['peak']}"
                with ui.column().classes("w-full min-w-0 gap-1"):
                    ui.label(f"{name} · {peak['center']:.6g} {unit}").classes("font-medium break-all")
                    has_curve = any(p.estimate is not None for p in angular_by_peak[index])
                    if has_curve or (direct_bins and any(p.estimate is not None for group in direct_bins.values()
                                                         for p in group.get(index, ()))):
                        polar_charts[index] = chart()
                        if not has_curve:
                            ui.label("The Legendre curve is unavailable for this window.").classes("vmi-caption")
                    else:
                        ui.label("Insufficient angular data in this FWHM window.").classes("vmi-caption")

    def redraw(show_percentiles):
        options = {"percentile_label": percentile_label, "show_percentiles": show_percentiles}
        if yield_chart is not None:
            yield_chart.update_figure(plot_data(uncertainty_figure(
                [("Yield", yields)], "Peak yield", f"Fitted peak center ({unit})", yield_unit,
                point_names=yield_names, **options)))
        if beta_chart is not None:
            beta_chart.update_figure(plot_data(uncertainty_figure(
                series, "Peak angular anisotropy", "Legendre order (L)", "β (dimensionless)", orders=orders, **options)))
        redraw_polar()

    def redraw_polar():
        selected = width.value if width is not None else 0
        bins = direct_bins.get(selected, {}) if direct_bins else {}
        normalized = joint is not None and scale.value == "angular_normalized"
        curves = joint[scale.value] if joint else angular_by_peak
        comparison = joint["window_normalized" if normalized else "window"] if joint and overlay.value else {}
        for index, polar_chart in polar_charts.items():
            polar_chart.update_figure(plot_data(angular_figure(
                curves[index], percentile_label=percentile_label, normalized=normalized,
                reference=comparison.get(index, ()),
                show_percentiles=bootstrap and display.value == "percentile",
                direct=bins.get(index, ()), bin_width=selected)))

    if width is not None:
        width.on_value_change(lambda _: redraw_polar())
    if joint:
        scale.on_value_change(lambda _: redraw_polar())
        overlay.on_value_change(lambda _: redraw_polar())
    if bootstrap:
        display.on_value_change(lambda event: redraw(event.value == "percentile"))
    redraw(bootstrap and default_percentiles)
