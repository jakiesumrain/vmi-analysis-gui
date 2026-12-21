"""Shared PES controls and diagnostics for simultaneous Legendre fits."""

import csv
from html import escape
import io

import numpy as np
from nicegui import ui
from plotly.subplots import make_subplots

from vmi_analysis.pes_joint import METHODS
from vmi_analysis.pes import evaluate_fit_for_plot
from .. import theme
from ..centroid_plots import SERIES_COLORS, _style
from .common import field_grid, num_input, persist
from .pes_result_display import UncertaintyPoint, display_number, result_table, show_peak_plots


def fit_domain(records):
    baselines = {record["baseline"] for record in records}
    if len(baselines) != 1:
        raise ValueError("For a simultaneous fit, use peaks with the same background model.")
    ranges = [record["region"] if "region" in record else record["fit_x"] for record in records]
    return dict(region=[min(x[0] for x in ranges), max(x[-1] for x in ranges)], baseline=baselines.pop())


def joint_fields(prefix):
    method = persist(ui.select(METHODS, value="window", label="Peak analysis method")
                     .props("outlined dense").classes("w-full"), f"{prefix}.method")
    with ui.column().classes("w-full gap-2").bind_visibility_from(method, "value", lambda v: v == "joint"):
        ui.label("Use a shot checkpoint and fit the peaks together first. Every draw refits the shared shapes "
                 "and a separate background per order over the full selected range.").classes("vmi-caption")
        with field_grid():
            maximum = num_input("Maximum even order (up to inversion limit)", 10, step=2)
            limits = ui.input("Order limits by increasing peak energy", placeholder="Blank for all, or 4,8") \
                .props("outlined dense").classes("w-full")
            weights = ui.select({"covariance": "Bootstrap covariance", "diagonal": "Pointwise standard errors"},
                                label="Fit weighting", value="covariance").props("outlined dense").classes("w-full")
            nonnegative = ui.checkbox("Require nonnegative angular distributions", value=False)
        ui.label("When enabled, each peak must have dN/dΩ ≥ 0 every 0.25° in the fit and all bootstrap draws. "
                 "β values and backgrounds can be negative.").classes("vmi-caption")
    return dict(method=method, max_order=persist(maximum, f"{prefix}.max_order"),
                order_limits=persist(limits, f"{prefix}.order_limits"),
                weighting=persist(weights, f"{prefix}.weighting"),
                nonnegative=persist(nonnegative, f"{prefix}.nonnegative"))


def component_figure(data, index, names, unit):
    x = data["energy"].tolist()
    order = data["orders"][index]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.72, .28], vertical_spacing=.06)
    fig.add_scatter(x=x, y=data["observed"][index].tolist(), name="Measured", mode="markers",
                    marker=dict(size=5, color="#2949a9"),
                    error_y=dict(type="data", array=data["observed_se"][index].tolist(), width=2, thickness=1),
                    row=1, col=1)
    shapes = [dict(center=center, fwhm=width, gaussian_fwhm=gaussian, lorentzian_fwhm=wing, area=area)
              for (center, width), (gaussian, wing), area in zip(data["stats"][0, :, :2], data["fitted_widths"],
                                                               data["areas"][0, :, index])]
    grid, total, background, components = evaluate_fit_for_plot(data["energy"], data["background"][index], shapes)
    fig.add_scatter(x=grid.tolist(), y=total.tolist(), name="Fit", mode="lines",
                    line=dict(color="#c75026", width=2), row=1, col=1)
    fig.add_scatter(x=grid.tolist(), y=background.tolist(), name="Background", mode="lines",
                    line=dict(color="#477763", dash="dot"), row=1, col=1)
    for i, name in enumerate(names):
        fig.add_scatter(x=grid.tolist(), y=components[i].tolist(), name=name, mode="lines",
                        line=dict(color=SERIES_COLORS[(i+2) % len(SERIES_COLORS)], dash="dash"), row=1, col=1)
    fig.add_scatter(x=x, y=data["residual"][index].tolist(), name="Residual", mode="lines+markers",
                    marker=dict(size=4, color="#086c9f"), showlegend=False, row=2, col=1)
    _style(fig, f"I{str(order).translate(str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉'))} · component fit")
    fig.update_layout(height=440, margin=dict(t=95, b=55, l=70, r=18), showlegend=True,
                      title_y=.985, legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0))
    fig.update_yaxes(title_text=f"Electrons/{unit}", automargin=True, row=1, col=1)
    fig.update_yaxes(title_text="Residual", zeroline=True, row=2, col=1)
    fig.update_xaxes(title_text=f"Energy ({unit})" if unit == "eV" else "Squared radius (detector pixel²)",
                     row=2, col=1)
    return fig


def _point(x, summary):
    value, se, low, high, _ = summary
    return UncertaintyPoint(float(x), float(value) if np.isfinite(value) else None,
                            float(se) if np.isfinite(se) else None,
                            (float(low), float(high)) if np.isfinite([low, high]).all() else None)


def parameter_rows(meta, data):
    unit = "eV" if meta["alpha"] is not None else "detector pixel²"
    for i, peak in enumerate(meta["joint"]["peaks"]):
        for j, label in enumerate(["Center", "FWHM", "Yield", *(f"β{l}" for l in data["orders"][1:])]):
            if j > 2 and data["orders"][j-2] > peak["limit"]:
                continue
            yield i, label, unit if j < 2 else "electrons" if j == 2 else "1", data["stats"][:, i, j]


def joint_csv(meta, data):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["peak", "name", "quantity", "unit", "angle_deg", "estimate", "se", "ci_lower", "ci_upper",
                     "valid_draws", "confidence", "nonnegative_fit"])
    names = [p["name"] for p in meta["joint"]["peaks"]]

    def write(i, label, unit, point, angle=""):
        writer.writerow([i+1, names[i], label, unit, angle, *(float(v) if np.isfinite(v) else "" for v in point[:4]),
                         int(point[4]), meta["bootstrap"]["confidence"], meta["joint"].get("nonnegative", False)])

    for i, label, unit, point in parameter_rows(meta, data):
        write(i, label, unit, point)
    for i, peak in enumerate(meta["joint"]["peaks"]):
        for j, order in enumerate(data["orders"]):
            if order <= peak["limit"]:
                write(i, f"A{order}", "electrons", data["areas"][:, i, j])
        for key in ("angular", "angular_normalized", "window", "window_normalized"):
            for angle, point in zip(data["angles"], data[key][:, i].T):
                write(i, key, "1" if key.endswith("normalized") else "electrons/sr", point, angle)
    return output.getvalue()


def component_csv(data):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["order", "energy", "observed", "se", "total", "background", "residual",
                     *(f"peak_{i+1}" for i in range(len(data["components"])))])
    for j, order in enumerate(data["orders"]):
        for k, energy in enumerate(data["energy"]):
            writer.writerow([order, energy, *(data[key][j, k] for key in
                             ("observed", "observed_se", "total", "background", "residual")),
                             *data["components"][:, j, k]])
    return output.getvalue()


def show_joint(meta, data, chart, plot_data):
    model, settings, diag = meta["joint"], meta["bootstrap"], meta["diagnostics"]
    unit = "eV" if meta["alpha"] is not None else "detector pixel²"
    peaks = [dict(p, center=float(data["stats"][0, i, 0])) for i, p in enumerate(model["peaks"])]
    names = [escape(p.get("name") or f"Peak {i+1}") for i, p in enumerate(peaks)]
    confidence = f"{settings['confidence']*100:g}%"
    theme.form_section("Simultaneous Legendre-component fit")
    if meta["engine"] == "PyAbel":
        ui.label(f"{meta['abel_method']} · quadrants {', '.join(meta['quadrants'])} · "
                 f"symmetry {meta['symmetry_axis']}").classes("vmi-caption")
    else:
        inv = meta["inversion"]
        ui.label(f"Basis · {meta['basis']} · quadrants {inv['quadrants']} · "
                 f"regularization {inv['regularization']:g}").classes("vmi-caption break-all")
    ui.label(f"{meta['engine']} · {model['region'][0]:.6g} to {model['region'][1]:.6g} {unit} · "
             f"{model['baseline']} background per order · {meta['shots']} shots · "
             f"block length {settings['block_length']} · seed {settings['seed']}").classes("vmi-caption")
    ui.label(f"{diag['valid']} / {settings['replicates']} valid refits · {diag['failed']} failed · "
             f"{diag['ambiguous']} ambiguous · {diag['bounded']} at a width bound · "
             f"{diag['omitted']} energy samples omitted").classes("vmi-caption")
    ui.label(f"{diag['weighting']} · weighted residual sum {diag['cost']:.5g} · {diag['dof']} nominal degrees of freedom. "
             "Inspect residuals for changes in angular shape across each peak.").classes("vmi-caption")
    ui.label(f"Fitted orders · {', '.join(map(str, data['orders']))} · "
             f"Peak limits in energy order · {model['order_limits'] or 'all fitted orders'}").classes("vmi-caption")
    if model.get("nonnegative", False):
        ui.label("Nonnegative angular distributions · enforced every 0.25° for each fitted peak. "
                 "A zero at the constraint boundary alone does not establish a physical node.").classes("vmi-caption")
        for i, (touches, draws) in enumerate(zip(diag["angular_boundary"], diag["angular_boundary_draws"])):
            if touches or draws:
                state = "reaches zero" if touches else "stays above zero"
                ui.label(f"Peak {i+1} {state} in the pooled fit. {draws} of {diag['valid']} valid refits reach zero.") \
                    .classes("vmi-caption")
    else:
        ui.label("Angular distributions · unconstrained fit").classes("vmi-caption")
    if diag["valid"] < .9 * settings["replicates"]:
        ui.label("Fewer than 90% of the refits were valid. Fit uncertainties are unavailable.").classes("text-negative")
    if diag["pooled_bound"]:
        ui.label("A fitted width reached a bound. Check peak separation and the fit range.").classes("text-negative")
    for i, negative in enumerate(diag["negative"]):
        if negative:
            ui.label(f"Peak {i+1} has negative fitted angular intensity. Check the model and order limits.") \
                .classes("text-negative")
    ui.label("Measured components with ±1 SE, fitted sum, individual peaks and background. "
             "Residuals are measured minus fitted.").classes("vmi-caption")
    with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-4 w-full"):
        for j in range(len(data["orders"])):
            with ui.column().classes("w-full min-w-0 gap-1"):
                chart().update_figure(plot_data(component_figure(data, j, names, unit)))
    theme.form_section("Fitted peak parameters")
    ui.label("Yield is the full peak area after background separation. β values use signed area ratios. "
             "Omitted orders above a peak limit are fixed at zero.").classes("vmi-caption")
    rows = []
    for i, label, quantity_unit, point in parameter_rows(meta, data):
        value, error, low, high, n = point
        rows.append(dict(name=peaks[i].get("name") or f"Peak {i+1}", profile=peaks[i]["profile"], quantity=label,
                         unit=quantity_unit, estimate=display_number(value), se=display_number(error),
                         interval=f"{display_number(low)} to {display_number(high)}", valid=int(n)))
    result_table(dict(name="Peak", profile="Profile", quantity="Parameter", unit="Unit", estimate="Estimate",
                      se="Standard error", interval=f"{confidence} percentile interval", valid="Valid draws"), rows)
    with ui.row().classes("items-center gap-2"):
        ui.button("Download peak and angular CSV", icon="download",
                  on_click=lambda: ui.download.content(joint_csv(meta, data), "pes-joint-peaks.csv", "text/csv")).props("flat")
        ui.button("Download component CSV", icon="download",
                  on_click=lambda: ui.download.content(component_csv(data), "pes-components.csv", "text/csv")).props("flat")
    yields = [_point(p["center"], data["stats"][:, i, 2]) for i, p in enumerate(peaks)]
    beta = {i: [_point(order, data["stats"][:, i, j+2]) for j, order in enumerate(data["orders"])
                if 0 < order <= p["limit"]] for i, p in enumerate(peaks)}
    if model.get("nonnegative", False):
        ui.label("Percentile intervals respect the zero boundary. Symmetric ±1 SE bars can extend below zero.") \
            .classes("vmi-caption")
    curves = {key: {i: [_point(angle, pt) for angle, pt in zip(data["angles"], data[key][:, i].T)]
                    for i in range(len(peaks))} for key in ("angular", "angular_normalized", "window", "window_normalized")}
    show_peak_plots(yields, names, {k: v for k, v in beta.items() if v}, peaks, unit,
                    f"{confidence} bootstrap percentile interval", chart=chart, plot_data=plot_data,
                    yield_unit="Full fitted yield (electrons)", angular_by_peak=curves["angular"], joint=curves,
                    default_percentiles=model.get("nonnegative", False))
