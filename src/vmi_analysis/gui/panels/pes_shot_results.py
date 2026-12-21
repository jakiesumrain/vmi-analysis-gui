"""Fit records and displays for checkpoint-based PyAbel analysis."""

import csv
from html import escape
import io
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import plotly.graph_objects as go
from nicegui import ui

from vmi_analysis.centroiding.plot_data import load_plot_data
from vmi_analysis.pes import BASELINE_PARAMETERS, evaluate_fit_for_plot, same_peak_window
from vmi_analysis.pes_shots import peak_windows

from .. import theme
from ..centroid_plots import SERIES_COLORS, _style, plot_options
from ..shared import checked_path
from .pes_result_display import (UncertaintyPoint, display_number, percentile_interval, result_table,
                                 show_peak_plots, spectrum_density_title, spectrum_density_units)

FIT_SCHEMA = "pyabel-checkpoint-fit-2"
SINGLE_FIT_SCHEMA = "pyabel-checkpoint-fit-1"
RESULT_COLUMNS = ("kind", "quantity", "order", "peak", "peak_name", "x", "lower", "upper", "value", "se",
                  "ci_lower", "ci_upper", "valid_replicates")


def read_checkpoint_fit(path, *, context=None):
    archive = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(archive, dict) or archive.get("schema") not in (FIT_SCHEMA, SINGLE_FIT_SCHEMA):
        raise ValueError("Choose a PyAbel checkpoint fit results file.")
    if context is not None and archive.get("context") != context:
        saved_context = archive.get("context")
        if isinstance(saved_context, dict) and saved_context.get("density_version") != context.get("density_version"):
            raise ValueError("The fit file uses a different intensity scale. Fit the new spectrum and choose a new JSON file.")
        raise ValueError("The fit file belongs to a different checkpoint or inversion settings.")
    if archive["schema"] == SINGLE_FIT_SCHEMA:
        old = {key: value for key, value in archive.items() if key not in ("schema", "context")}
        archive = dict(schema=FIT_SCHEMA, context=archive.get("context"), fits=[old])
    if not isinstance(archive.get("fits"), list) or not archive["fits"]:
        raise ValueError("The fit results file contains no saved fits.")
    for record in archive["fits"]:
        _fit_arrays(record)
    return archive


def checkpoint_archive_peaks(archive):
    windows = []
    for record in archive["fits"]:
        for peak in record["peaks"]:
            if not any(same_peak_window(peak, saved) for saved in windows):
                windows.append(dict(peak, peak=len(windows) + 1))
    return windows


def save_checkpoint_fit(path, context, model, result):
    if path.suffix.lower() != ".json":
        raise ValueError("Choose a .json fit results file.")
    archive = (read_checkpoint_fit(path, context=context) if path.exists()
               else dict(schema=FIT_SCHEMA, context=context, fits=[]))
    x, _, background, _, _, peaks = result
    record = dict(baseline=model, fit_x=x.tolist(), background=background.tolist(),
                  peaks=[dict(peak) for peak in peaks])
    _fit_arrays(record)
    existing = [peak for fit in archive["fits"] for peak in fit["peaks"]]
    added = renamed = 0
    for peak in record["peaks"]:
        matches = [saved for saved in existing if same_peak_window(peak, saved)]
        if not matches:
            added += 1
            existing.append(peak)
        elif "name" in peak and any(saved.get("name", "") != peak["name"] for saved in matches):
            for saved in matches:
                saved["name"] = peak["name"]
            renamed += 1
        elif "name" not in peak and matches[0].get("name"):
            peak["name"] = matches[0]["name"]
    if not (added or renamed):
        return added, renamed
    if added:
        # Retain the full component model for the residuals, even when only some windows are new.
        archive["fits"].append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pyabel-fit-", dir=path.parent) as folder:
        pending = Path(folder) / "fit.json"
        pending.write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)
    return added, renamed


def _fit_arrays(record):
    try:
        x, background = (np.asarray(record[key], dtype=float) for key in ("fit_x", "background"))
        peaks = record["peaks"]
        model = record["baseline"]
        if (model not in BASELINE_PARAMETERS or x.ndim != 1 or len(x) < 2 or background.shape != x.shape
                or not np.isfinite(x).all() or not np.isfinite(background).all() or np.any(np.diff(x) <= 0)
                or not isinstance(peaks, list) or not peaks):
            raise ValueError
        peak_windows(peaks)
        for peak in peaks:
            center, fwhm = peak["center"], peak["fwhm"]
            if (peak["profile"] not in ("Gaussian", "Voigt") or type(peak["peak"]) is not int
                    or any(not np.isfinite(peak[k]) for k in ("area", "gaussian_fwhm", "lorentzian_fwhm", "fwhm"))
                    or peak["gaussian_fwhm"] <= 0 or peak["lorentzian_fwhm"] < 0
                    or peak["window"] != [center - fwhm / 2, center + fwhm / 2]):
                raise ValueError
        return model, x, background, peaks
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("The fit file has invalid peak or spectrum records.") from exc


def load_checkpoint_fits(path, context, energy, intensity):
    fits = []
    for record in read_checkpoint_fit(path, context=context)["fits"]:
        model, x, background, peaks = _fit_arrays(record)
        positions = np.searchsorted(energy, x)
        if np.any(positions >= len(energy)) or not np.array_equal(energy[positions], x):
            raise ValueError("The fit file contains coordinates outside the current native spectrum.")
        grid, total, _, components = evaluate_fit_for_plot(x, background, peaks)
        native = np.searchsorted(grid, x)
        fitted = total[native]
        fits.append((model, (x, fitted, background, components[:, native], intensity[positions] - fitted, peaks)))
    return fits


def _result_rows(meta, arrays):
    fields = zip(*(arrays[name] for name in ("estimate", "se", "ci_lower", "ci_upper", "valid_replicates")), strict=True)

    def row(kind, quantity, x, order="", peak="", peak_name="", lower="", upper=""):
        data = dict(zip(RESULT_COLUMNS[8:], next(fields), strict=True))
        data["valid_replicates"] = int(data["valid_replicates"])
        return dict(kind=kind, quantity=quantity, x=x, order=order, peak=peak, peak_name=peak_name,
                    lower=lower, upper=upper, **data)

    spectrum = [row("point", "spectrum", x) for x in arrays["energy"]]
    peaks = meta["peaks"]
    yields = [row("window", "yield", peak["center"], peak=peak["peak"], peak_name=peak["name"],
                  lower=peak["window"][0], upper=peak["window"][1]) for peak in peaks]
    orders = range(2, meta["beta_order"] + 1, 2)
    beta = {order: [row("point", "beta", x, order=order) for x in arrays["beta_energy"]] for order in orders}
    window_beta = [[row("window", "beta", peak["center"], order=order, peak=peak["peak"], peak_name=peak["name"],
                        lower=peak["window"][0], upper=peak["window"][1]) for order in orders] for peak in peaks]
    angular, direct = {}, {}
    for kind, grid in (("angular", "angles_deg"), ("direct", "direct_angles_deg")):
        if grid not in arrays:
            continue
        for index, peak in enumerate(peaks):
            for column, angle in enumerate(arrays[grid]):
                width = int(arrays["direct_width_deg"][column]) if kind == "direct" else ""
                target = direct.setdefault(width, {}) if width else angular
                target.setdefault(index, []).append(dict(
                    kind=kind, quantity="dN_dOmega", order="", peak=peak["peak"], peak_name=peak["name"],
                    x=angle, lower=peak["window"][0], upper=peak["window"][1], bin_width_deg=width,
                    value=arrays[f"{kind}_estimate"][index, column], se=arrays[f"{kind}_se"][index, column],
                    ci_lower=arrays[f"{kind}_ci_lower"][index, column],
                    ci_upper=arrays[f"{kind}_ci_upper"][index, column],
                    valid_replicates=arrays[f"{kind}_valid_replicates"][index, column]))
    return spectrum, yields, beta, window_beta, angular, direct


def _point(row, x):
    value, error = (float(row[key]) for key in ("value", "se"))
    return UncertaintyPoint(x, value if np.isfinite(value) else None,
                            error if np.isfinite(error) else None, percentile_interval(row))


def _pointwise_plot(series, title, x_label, y_label, interval_label):
    fig = go.Figure()
    for index, (name, rows) in enumerate(series):
        x = [row["x"] for row in rows]
        points = [_point(row, row["x"]) for row in rows]
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        group = str(index)
        valid = np.asarray([point.interval is not None for point in points])
        transitions = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for start, stop in transitions.reshape(-1, 2):
            low, high = zip(*(points[i].interval for i in range(start, stop)))
            # Use a separate polygon for each supported span so missing bins create a gap.
            span = x[start:stop]
            if len(span) == 1:
                fig.add_scatter(x=span * 2, y=[low[0], high[0]], mode="lines", line={"color": color},
                                showlegend=False, hoverinfo="skip", legendgroup=group)
            else:
                fig.add_scatter(x=span + span[::-1], y=[*low, *high[::-1]], mode="none", fill="toself",
                                fillcolor=color, opacity=0.18, showlegend=False, hoverinfo="skip", legendgroup=group)
        hover = [[f"{point.interval[0]:.10g} to {point.interval[1]:.10g}" if point.interval else "unavailable",
                  display_number(row["se"]), row["valid_replicates"]] for point, row in zip(points, rows, strict=True)]
        fig.add_scatter(x=x, y=[point.estimate for point in points], name=name, mode="lines+markers",
                        marker={"size": 4, "color": color}, line={"color": color},
                        legendgroup=group, customdata=hover,
                        hovertemplate=f"%{{x:.6g}}, %{{y:.6g}}<br>{interval_label}: %{{customdata[0]}}"
                                      "<br>Standard error: %{customdata[1]}<br>Valid draws: %{customdata[2]}"
                                      "<extra>%{fullData.name}</extra>")
    _style(fig, title)
    fig.update_layout(height=390, showlegend=len(series) > 1)
    fig.update_xaxes(title_text=x_label, automargin=True)
    fig.update_yaxes(title_text=y_label, automargin=True)
    return fig


def show_shot_results(jobs, job, result_key, chart):
    if job.status != "done":
        return
    try:
        path = checked_path(job.extra[result_key])
        with jobs.preview_read_access([path]):
            meta, arrays = load_plot_data(path)
        if "joint" in meta:
            from .pes_joint_results import show_joint
            return show_joint(meta, arrays, chart, plot_options)
        spectrum, yields, beta, window_beta, angular, direct = _result_rows(meta, arrays)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        ui.label(f"Could not open the shot-bootstrap result. {exc}").classes("text-negative")
        return
    settings = meta["bootstrap"]
    confidence = f"{settings['confidence'] * 100:g}%"
    interval_label = f"{confidence} bootstrap percentile interval"
    pointwise = f"{confidence} pointwise percentile interval"
    unit = "eV" if meta["alpha"] is not None else "detector pixel²"
    x_label = f"Kinetic energy ({unit})" if meta["alpha"] is not None else f"Squared detector radius ({unit})"
    density_unit, yield_unit = spectrum_density_units(meta)
    ui.label(meta["images"][0]["path"]).classes("vmi-caption break-all")
    ui.label(f"{settings['replicates']:,} draws · {meta['shots']:,} shots · "
             f"block length {settings['block_length']} · seed {settings['seed']}").classes("vmi-caption")
    if beta:
        fraction = meta["minimum_valid_beta_fraction"]
        ui.label(f"β uncertainties require at least two valid draws and at least {fraction:.0%} valid draws. "
                 "A valid draw has a finite β and positive isotropic signal.").classes("vmi-caption")
    if yields:
        show_peak_plots([_point(row, row["x"]) for row in yields],
                        [escape(row["peak_name"] or f"Peak {row['peak']}") for row in yields],
                        {i: [_point(row, row["order"]) for row in rows] for i, rows in enumerate(window_beta) if rows},
                        meta["peaks"], unit, interval_label, chart=chart, plot_data=plot_options,
                        angular_by_peak={i: [_point(row, row["x"]) for row in rows] for i, rows in angular.items()},
                        direct_bins={width: {i: [_point(row, row["x"]) for row in rows] for i, rows in group.items()}
                                     for width, group in direct.items()},
                        slice_note="PyAbel averages both sides of the inverted slice about the polarization axis.",
                        yield_unit=f"Integrated yield ({yield_unit})")
        peak_rows = []
        for yield_row, beta_rows in zip(yields, window_beta, strict=True):
            for row in (yield_row, *beta_rows):
                interval = percentile_interval(row)
                peak_rows.append(dict(peak=row["peak"], name=row["peak_name"] or "—",
                                      window=f"{row['lower']:.6g} to {row['upper']:.6g}",
                                      quantity=f"β{row['order']}" if row["order"] else "Yield",
                                      value=display_number(row["value"]), se=display_number(row["se"]),
                                      interval=" to ".join(map(display_number, interval)) if interval else "—",
                                      valid=row["valid_replicates"]))
        result_table({"peak": "Peak", "name": "Peak name", "window": f"FWHM window ({unit})", "quantity": "Quantity",
                      "value": "Estimate", "se": "Standard error", "interval": interval_label,
                      "valid": "Valid draws"}, peak_rows)
    pointwise_section = ui.expansion("Pointwise uncertainties", icon="show_chart", value=False).classes("w-full").props(
        'header-class="vmi-section-toggle text-primary" expand-icon-class="text-primary"')
    rendered = False

    def show_pointwise(event):
        nonlocal rendered
        if not event.value or rendered:
            return
        with pointwise_section:
            chart().update_figure(plot_options(_pointwise_plot(
                [("Spectrum", spectrum)], "Spectrum uncertainty", x_label, spectrum_density_title(meta), pointwise)))
            if beta:
                chart().update_figure(plot_options(_pointwise_plot(
                    [(f"β{order}", rows) for order, rows in beta.items()], "Angular anisotropy uncertainty",
                    x_label, "β (dimensionless)", pointwise)))
        rendered = True

    pointwise_section.on_value_change(show_pointwise)

    def download():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, (*RESULT_COLUMNS, "x_unit", "value_unit", "bin_width_deg"))
        writer.writeheader()
        windows = [row for group in zip(yields, window_beta, strict=True) for row in (group[0], *group[1])]
        units = {"spectrum": density_unit, "yield": yield_unit, "beta": "dimensionless", "dN_dOmega": "electrons/sr"}
        bins = (row for group in direct.values() for rows in group.values() for row in rows)
        for row in chain(windows, spectrum, *beta.values(), *angular.values(), bins):
            x_unit = "degrees" if row["kind"] in ("angular", "direct") else unit
            values = {key: "" if isinstance(value, float) and not np.isfinite(value) else value
                      for key, value in row.items()}
            writer.writerow(dict(values, x_unit=x_unit, value_unit=units[row["quantity"]]))
        ui.download.content(stream.getvalue(), "pyabel-shot-uncertainties.csv", "text/csv")

    with ui.row().classes("gap-2"):
        ui.button("Download uncertainty CSV", icon="download", on_click=download).props("flat")
        ui.button("Download job settings", icon="download", on_click=lambda: ui.download.content(
            json.dumps(meta, indent=2), "pyabel-shot-settings.json", "application/json")).props("flat")
