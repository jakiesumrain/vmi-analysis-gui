"""Experimental electron–ion partial covariance across delay positions."""

import asyncio
import csv
import json
from math import isfinite
from pathlib import Path
import sys

from nicegui import ui
import plotly.graph_objects as go

from vmi_analysis.gmd.build_gmd_map import validate_h5_pattern
from vmi_analysis.imaging.abel_methods import ABEL_METHODS
from vmi_analysis.ion_pipeline import positions
from vmi_analysis.pes_julia import HDF5_SUFFIXES, input_file, julia_executable, pbasex_repo_path
from vmi_analysis.shot_covariance import (
    COVARIANCE_KEYS, ELECTRON_BACKENDS, ENERGY_CSV, ENERGY_FIELDS, YIELD_REFERENCE_4D, YIELD_REFERENCE_GMD2,
    YIELD_SERIES, energy_windows, four_d_windows, restore_standard_errors, saved_yields, validate_energy_coverage, windows_for,
    yields_at_reference,
)
from vmi_analysis.tof_energy_covariance import ARCHIVE, TOF_FIELDS, map_grids
from .. import shared, theme
from ..agent_panels import boolean, number
from ..centroid_plots import SERIES_COLORS, _style, style_delay_scan_fonts
from ..jobs import TERMINAL, Job, ResourceBusyError, Stage
from ..plot_deck import powerpoint_button
from ..settings import centroid_settings
from .centroid import (centroid_job, centroid_result_label, scan_centroid_backend_field, scan_centroid_metadata,
                       set_scan_centroid_destination)
from .common import (JobView, action_bar, adopt_agent_form, bind_plot_range, check_grid, field_grid, file_url,
                     num_input, path_input, persist, plot_range_fields)
from .electron_delay_scan import electron_positions
from .ion_pipeline import bind_delay_controls, delay_axis_layout, delay_range_fields, resizable_delay_plot
from .ion_pipeline_options import integer, luna_settings, options_form


JOB_NAME = "Electron–Ion Covariance"
TOF_JOB_NAME = "TOF–Electron Covariance"
TOF_SETTINGS_KEY = "tof_energy_covariance"
COVARIANCE_CSV = "covariance.csv"
RUN_PREFIX = "covariance-"
TOF_RUN_PREFIX = "tof-energy-covariance-"
MODULE = [sys.executable, "-m", "vmi_analysis.shot_covariance"]
CONTROL_LABELS = ("GMD2 only", "GMD2 + 4d yield")
INTERVAL_FILLS = ("rgba(45,87,179,0.13)", "rgba(219,118,20,0.13)")
NUMBERS = {
    "tof_min": ("Ion TOF min (ns)", 9400), "tof_max": ("Ion TOF max (ns)", 10500),
    "gmd_shift": ("GMD2 shift (frames)", -1), "zero_mm": ("Position at zero delay (mm)", 0),
    "limit": ("Delay limit (0 = all)", 0), "box": ("Centroid box size (odd px)", 5),
    "gradient": ("Min net gradient", 300), "center_x": ("Center X (zero-based histogram px)", 476),
    "center_y": ("Center Y (zero-based histogram px)", 473), "resolution": ("Bins per detector pixel", 1),
    "alpha": ("α (eV/detector pixel²)", .00071605727), "reg": ("pBASEX regularization", 0),
    "low_min": ("Low-energy min (eV)", 0), "low_max": ("Low-energy max (eV)", 15),
    "band_min": ("4d min (eV)", 22), "band_max": ("4d max (eV)", 28),
    "left_min": ("Left sideband min (eV)", 20), "left_max": ("Left sideband max (eV)", 22),
    "right_min": ("Right sideband min (eV)", 28), "right_max": ("Right sideband max (eV)", 30),
    "map_energy_min": ("Energy min (eV)", 0), "map_energy_max": ("Energy max (eV)", 15),
    "map_bin_width": ("Energy bin width (eV)", 1),
    "replicates": ("Bootstrap draws (0 = off)", 1000), "block": ("Bootstrap block length (shots)", 1),
    "seed": ("Random seed", 42),
}
INTEGERS = {"limit", "replicates", "block", "seed", "box", "resolution", "gmd_shift", "center_x", "center_y"}
TOF_NUMBERS = {
    **{key: field for key, field in NUMBERS.items() if key not in {"tof_min", "tof_max", "low_min", "low_max"}},
    "map_energy_max": ("Energy max (eV)", 30),
    "map_tof_min": ("Ion TOF min (ns)", 8000), "map_tof_max": ("Ion TOF max (ns)", 11000),
    "map_tof_bin_width": ("Ion TOF bin width (ns)", 100),
}
SCAN_DEFAULTS = dict(pattern="*.h5", dataset="raw/data", centroid_backend="picasso", electron_backend="pbasex", rotation=90,
                     abel_method="hansenlaw", symmetry_axis="none", subtract_background=False,
                     q0=True, q1=True, q2=True, q3=True)


def inversion_label(cfg):
    backend = cfg.get("electron_backend", "pbasex")
    label = ELECTRON_BACKENDS[backend]
    if backend == "pyabel":
        label += f" · {ABEL_METHODS[cfg.get('abel_method', 'hansenlaw')]}"
    return label


def inversion_choices():
    return ELECTRON_BACKENDS if shared.julia_backend_available("pbasex") else {"pyabel": ELECTRON_BACKENDS["pyabel"]}


def scan_defaults():
    return {**SCAN_DEFAULTS, "electron_backend": "pyabel"} if shared.SERVER else SCAN_DEFAULTS


def ion_gate_label(cfg):
    low, high = cfg.get("tof_min"), cfg.get("tof_max")
    if low is None or high is None:
        return "Selected ion TOF gate"
    return f"Ion TOF {float(low):g}–{float(high):g} ns"


def pair_positions(ions, electrons):
    def index(entries):
        result = {}
        for delay, path in entries:
            if delay in result:
                raise ValueError(f"Multiple folders represent {delay:g} mm: {path.name} and {result[delay].name}.")
            result[delay] = path
        return result

    ion = index(positions(ions))
    electron = index((delay, path) for delay, _, path in electron_positions(electrons))
    if missing := ion.keys() ^ electron.keys():
        raise ValueError("Electron and ion folders differ at " + ", ".join(f"{d:g} mm" for d in sorted(missing)))
    if not ion:
        raise ValueError("Choose scan roots with matching electron and ion delay subfolders.")
    return [(delay, ion[delay], electron[delay]) for delay in sorted(ion)]


def scan_job(values, *, tof_map=False):
    backend = values.get("electron_backend", scan_defaults()["electron_backend"])
    if backend not in inversion_choices():
        raise ValueError("Choose an available electron inversion backend. Shared pBASEX requires a managed checkout.")
    snapshot = centroid_settings()
    vmi = snapshot["vmi_picasso"]
    detection = scan_centroid_metadata(vmi, values.get("centroid_backend", SCAN_DEFAULTS["centroid_backend"]))
    picasso = vmi["backend"] == "picasso"
    paths = {}
    managed_repo = shared.managed_checkout("pbasex") if backend == "pbasex" else None
    julia_inputs = (("basis",) if managed_repo else ("basis", "repo")) if backend == "pbasex" else ()
    for key in ("ion", "electron", "output", *julia_inputs):
        if not values.get(key) or not values[key].strip():
            raise ValueError(f"Choose the {key} path.")
        paths[key] = shared.checked_path(values[key].strip(), write=key == "output")
    if not all(paths[k].is_dir() for k in ("ion", "electron")):
        raise ValueError("Choose two existing scan roots.")
    if paths["output"].exists() and not paths["output"].is_dir():
        raise ValueError("Choose a directory for the covariance results.")
    cfg = luna_settings(values)
    cfg.update(detection)
    cfg.update(electron_backend=backend, subtract_background=boolean(values["subtract_background"]),
               rotation=integer(values["rotation"], "rotation"))
    if backend == "pbasex":
        if managed_repo is None:
            julia_executable()
        cfg.update(repo=str(managed_repo or pbasex_repo_path(paths["repo"])),
                   basis=str(input_file(paths["basis"], HDF5_SUFFIXES, "pBASEX basis")))
        if managed_repo:
            cfg["pbasex_runtime_id"] = shared.SERVER.julia.pbasex_id
    else:
        cfg.update(abel_method=values.get("abel_method", "hansenlaw"),
                   symmetry_axis=values.get("symmetry_axis", "none"))
    cfg["quadrants"] = [int(boolean(values.get(f"q{i}", True))) for i in range(4)]
    if not any(cfg["quadrants"]):
        raise ValueError("Select at least one detector quadrant.")
    for key, (label, _) in (TOF_NUMBERS if tof_map else NUMBERS).items():
        if key in ("box", "gradient") and not picasso:
            continue
        if key == "reg" and backend == "pyabel":
            continue
        if key.startswith(("left_", "right_")) and not cfg["subtract_background"]:
            continue
        cfg[key] = integer(values[key], label) if key in INTEGERS else number(values[key])
    if tof_map:
        _, energies = map_grids(cfg)
        windows = four_d_windows(cfg) + energies
    else:
        windows = windows_for(cfg) + energy_windows(cfg)
        if not 0 <= cfg["tof_min"] < cfg["tof_max"]:
            raise ValueError("Enter increasing ion TOF bounds in ns.")
    if min(cfg["center_x"], cfg["center_y"], cfg.get("reg", 0), cfg.get("gradient", 0), cfg["limit"], cfg["seed"]) < 0:
        raise ValueError("Center, regularization, gradient, delay limit and seed must be nonnegative.")
    if cfg["rotation"] not in (0, 90, 180, 270) or cfg["alpha"] <= 0 or cfg["resolution"] < 1:
        raise ValueError("Choose a quarter-turn rotation and positive calibration and histogram resolution.")
    if not managed_repo:
        validate_energy_coverage(cfg, windows)
    if cfg["block"] < 1 or cfg["replicates"] < 0 or cfg["replicates"] == 1:
        raise ValueError("Use a positive block length and either zero or at least two bootstrap draws.")
    if picasso and (cfg["box"] < 3 or cfg["box"] % 2 == 0):
        raise ValueError("Use an odd centroid box size of at least 3 pixels.")
    pattern = values["pattern"]
    validate_h5_pattern(pattern)
    if not values["dataset"].strip():
        raise ValueError("Enter the camera frame dataset.")
    cfg.update(camera_dataset=values["dataset"].strip(), camera_pattern=pattern,
               ion_root=str(paths["ion"]), electron_root=str(paths["electron"]))
    pairs = pair_positions(paths["ion"], paths["electron"])[:cfg["limit"] or None]
    job = Job(TOF_JOB_NAME if tof_map else JOB_NAME, stages=[], cwd=str(shared.workspace_root()))
    prefix = TOF_RUN_PREFIX if tof_map else RUN_PREFIX
    output = paths["output"] / f"{prefix}{paths['ion'].name}-{job.id}"
    cache = paths["output"] / "electron-delay-checkpoints" / paths["electron"].name
    job.reads = [str(paths[k]) for k in ("ion", "electron", *julia_inputs)]
    job.writes = [str(output)]
    job.extra.update(output=str(output), settings=cfg)
    cfg["camera_meta"] = vmi["h5_meta"]
    if tof_map:
        job.extra["panel_form"] = {**values, **{key: cfg[key] for key in values.keys() & cfg.keys()},
                                   **{key: str(path) for key, path in paths.items()},
                                   "pattern": cfg["camera_pattern"], "dataset": cfg["camera_dataset"],
                                   "centroid_backend": cfg["centroid_backend"]}
    stem = Path(vmi["checkpoint_file"]).stem
    if picasso:
        vmi.update(box_size=cfg["box"], min_net_gradient=cfg["gradient"])
    vmi.update(h5_pattern=pattern, h5_dataset=cfg["camera_dataset"])
    vmi["processing"].update(frame_limit=0, tuning_only=False)
    vmi["histogram"]["enable_abel"] = False
    vmi["gmd"]["enable_gmd_weighting"] = False
    command = [sys.executable, "-m", "vmi_analysis.tof_energy_covariance"] if tof_map else MODULE
    for index, (delay, ion, electron) in enumerate(pairs, 1):
        ion, electron = shared.checked_path(ion), shared.checked_path(electron)
        if not any(f.is_file() for f in electron.glob(pattern)):
            raise ValueError(f"No camera files match {pattern} in {electron}.")
        destination = output / electron.name
        if tof_map:
            job.extra[f"covariance_map_{index}"] = str(destination / ARCHIVE)
        set_scan_centroid_destination(vmi, electron, destination, stem)
        centroid = centroid_job(snapshot, checkpoint_only=True)
        checkpoint_cache = cache / electron.name
        job.stages.append(Stage(f"{delay:g} mm · Centroid electrons",
                                centroid.cmd + ["--checkpoint-cache", str(checkpoint_cache)], centroid.cwd))
        args = [*command, "position", str(ion), str(destination), str(delay), json.dumps(cfg)]
        if shared.SERVER:
            args.extend(("--camera-dir", str(electron), "--checkpoint-cache", str(checkpoint_cache)))
        if managed_repo:
            args.extend(("--managed-pbasex", str(managed_repo)))
        job.stages.append(Stage(f"{delay:g} mm · Match shots and calculate covariance",
                                args, job.cwd))
    if not tof_map:
        job.stages.append(Stage("Collect delay scan", [*MODULE, "collect", str(output)], job.cwd))
    return job


def plot_values(rows, column):
    values = [float(row[column]) if row.get(column) not in (None, "") else float("nan") for row in rows]
    return [value if isfinite(value) else None for value in values]


def add_interval(fig, x, rows, key, index, *, yaxis="y"):
    lower, upper = (plot_values(rows, key + suffix) for suffix in ("_lo", "_hi"))
    valid = [lo is not None and hi is not None for lo, hi in zip(lower, upper, strict=True)]
    if not any(valid):
        return
    options = dict(mode="lines", yaxis=yaxis, legendgroup=key, showlegend=False, hoverinfo="skip")
    for values, fill in ((lower, None), (upper, "tonexty")):
        fig.add_scatter(x=x, y=[value if ok else None for value, ok in zip(values, valid, strict=True)],
                        line=dict(width=0), fill=fill, fillcolor=INTERVAL_FILLS[index], **options)
    # A single supported point is too narrow to form a shaded band.
    isolated = [i for i, ok in enumerate(valid) if ok and (i == 0 or not valid[i - 1])
                and (i == len(valid) - 1 or not valid[i + 1])]
    if isolated:
        fig.add_scatter(x=[value for i in isolated for value in (x[i], x[i], None)],
                        y=[value for i in isolated for value in (lower[i], upper[i], None)],
                        line=dict(color=SERIES_COLORS[index], width=3), opacity=.35, **options)


def covariance_figure(rows, cfg, *, show_sigma=False, show_interval=True):
    delays = [float(r["delay_mm"]) for r in rows]
    fig = go.Figure()
    for i, (key, label) in enumerate(zip(COVARIANCE_KEYS, CONTROL_LABELS, strict=True)):
        if show_interval:
            add_interval(fig, delays, rows, key, i)
        fig.add_scatter(x=delays, y=plot_values(rows, key), mode="lines+markers", name=label,
                        legendgroup=key, showlegend=True,
                        line=dict(color=SERIES_COLORS[i], dash="dash" if i else "solid"),
                        error_y=dict(type="data", array=plot_values(rows, key + "_se"), visible=show_sigma,
                                     thickness=1.4, width=3, color=SERIES_COLORS[i]),
                        customdata=[[r["delay_ps"], r["matched"]] for r in rows],
                        hovertemplate="%{x:g} mm · %{customdata[0]} ps<br>Covariance %{y:.5g}"
                                      "<br>%{customdata[1]} matched shots<extra>%{fullData.name}</extra>")
    fig.add_scatter(x=[None], y=[None], xaxis="x2", showlegend=False, hoverinfo="skip")
    _style(fig, "")
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", title_text="Controls", font_size=15, groupclick="togglegroup",
                    xref="container", x=0.5, xanchor="center", yref="container", y=0, yanchor="bottom"),
        margin=dict(l=88, r=34, t=112, b=110),
        yaxis=dict(title_text="Partial covariance", automargin=True),
        **delay_axis_layout(delays, zero_mm=cfg["zero_mm"]),
    )
    return style_delay_scan_fonts(fig)


def energy_map_figures(delay_rows):
    """Use common colors and exact bin edges for the two control choices."""
    delays = [float(rows[0]["delay_ps"]) for rows in delay_rows]
    windows = [(float(row["energy_min_ev"]), float(row["energy_max_ev"])) for row in delay_rows[0]]
    edges = [windows[0][0], *(hi for _, hi in windows)]
    positions = [float(rows[0]["delay_mm"]) for rows in delay_rows]
    delay_edges = [(a + b) / 2 for a, b in zip(delays, delays[1:])]
    delay_edges = ([2 * delays[0] - delay_edges[0], *delay_edges, 2 * delays[-1] - delay_edges[-1]]
                   if delay_edges else [delays[0] - .5, delays[0] + .5])
    by_energy = list(zip(*delay_rows, strict=True))
    matrices = [[plot_values(rows, key) for rows in by_energy] for key in COVARIANCE_KEYS]
    color_limit = max((abs(value) for matrix in matrices for row in matrix
                       for value in row if value is not None), default=0) or 1
    figures = []
    for key, matrix in zip(COVARIANCE_KEYS, matrices, strict=True):
        fig = go.Figure()
        points = [[(delay, mm, lo, hi, error) for delay, mm, error in
                   zip(delays, positions, plot_values(rows, key + "_se"), strict=True)]
                  for (lo, hi), rows in zip(windows, by_energy, strict=True)]
        fig.add_heatmap(x=delay_edges, y=edges, z=matrix, coloraxis="coloraxis", zsmooth=False,
                        customdata=points, hoverongaps=False,
                        hovertemplate="%{customdata[0]:.6g} ps · %{customdata[1]:.6g} mm"
                                      "<br>%{customdata[2]:.6g}–%{customdata[3]:.6g} eV"
                                      "<br>Covariance %{z:.5g}<br>Bootstrap σ %{customdata[4]:.4g}<extra></extra>")
        marked = [(delay, (lo + hi) / 2)
                  for (lo, hi), rows in zip(windows, by_energy, strict=True)
                  for delay, a, b in zip(delays, plot_values(rows, key + "_lo"),
                                         plot_values(rows, key + "_hi"), strict=True)
                  if a is not None and b is not None and (a > 0 or b < 0)]
        if marked:
            x, y = zip(*marked)
            fig.add_scatter(x=x, y=y, mode="markers", marker=dict(size=5, color="#172c43",
                            line=dict(color="white", width=.8)), hoverinfo="skip")
        _style(fig, "")
        fig.update_layout(margin=dict(l=80, r=35, t=36, b=64),
                          coloraxis=dict(colorscale="RdBu_r", cmin=-color_limit, cmax=color_limit,
                                         colorbar=dict(title=dict(text="Partial<br>covariance"))))
        fig.update_yaxes(title_text="Electron energy (eV)", automargin=True)
        fig.update_xaxes(title_text="Delay time (ps)", automargin=True)
        figures.append(style_delay_scan_fonts(fig))
    return figures


def energy_cut_figure(rows, *, show_sigma=True, show_interval=False):
    windows = [(float(row["energy_min_ev"]), float(row["energy_max_ev"])) for row in rows]
    centers = [(lo + hi) / 2 for lo, hi in windows]
    fig = go.Figure()
    for i, (key, label) in enumerate(zip(COVARIANCE_KEYS, CONTROL_LABELS, strict=True)):
        if show_interval:
            add_interval(fig, centers, rows, key, i)
        fig.add_scatter(x=centers, y=plot_values(rows, key), name=label, mode="lines+markers",
                        legendgroup=key, showlegend=True,
                        line=dict(color=SERIES_COLORS[i], dash="dash" if i else "solid"),
                        error_y=dict(type="data", array=plot_values(rows, key + "_se"),
                                     color=SERIES_COLORS[i], visible=show_sigma),
                        customdata=windows,
                        hovertemplate="%{customdata[0]:.6g}–%{customdata[1]:.6g} eV"
                                      "<br>Covariance %{y:.5g}<extra>%{fullData.name}</extra>")
    _style(fig, "")
    fig.update_layout(showlegend=True, margin=dict(l=85, r=25, t=32, b=96),
                      legend=dict(orientation="h", x=.5, xanchor="center", y=-.22, yanchor="top",
                                  groupclick="togglegroup"),
                      xaxis=dict(title_text="Electron kinetic energy (eV)", range=[windows[0][0], windows[-1][1]]),
                      yaxis=dict(title_text="Partial covariance", automargin=True))
    return style_delay_scan_fonts(fig)


def yield_figure(rows, cfg, mode, low_band, ion_unit, *, show_sigma=True, show_interval=False):
    positions = [float(row["delay_mm"]) for row in rows]
    names = ("Gated ions", f"{low_band[0]:g}–{low_band[1]:g} eV electrons")
    electron_unit = "integrated yield" if cfg.get("electron_backend") == "pyabel" else "fitted yield"
    units = (f"{ion_unit}/shot", f"{electron_unit}/shot")
    context = [[float(row["delay_ps"]), int(row["matched"])] for row in rows]
    fig = go.Figure()
    for index, (series, name, unit) in enumerate(zip(YIELD_SERIES, names, units, strict=True)):
        color = SERIES_COLORS[index]
        key = f"{series}_{mode}"
        yaxis = "y2" if index else "y"
        if show_interval:
            add_interval(fig, positions, rows, key, index, yaxis=yaxis)
        fig.add_scatter(x=positions, y=plot_values(rows, key), yaxis=yaxis,
                        name=name, mode="lines+markers", connectgaps=False, legendgroup=key, showlegend=True,
                        line=dict(color=color, dash="dash" if index else "solid"),
                        error_y=dict(type="data", array=plot_values(rows, key + "_se"), color=color, visible=show_sigma),
                        customdata=context, hovertemplate="%{x:.6g} mm · %{customdata[0]:.6g} ps"
                        f"<br>%{{y:.5g}} {unit}<br>%{{customdata[1]}} matched shots<extra>%{{fullData.name}}</extra>")
    fig.add_scatter(x=[None], y=[None], xaxis="x2", showlegend=False, hoverinfo="skip")
    _style(fig, "")
    fig.update_layout(showlegend=True, margin=dict(l=95, r=95, t=90, b=105),
                      legend=dict(orientation="h", xref="container", x=.5, xanchor="center",
                                  yref="container", y=0, yanchor="bottom", groupclick="togglegroup"),
                      **delay_axis_layout(positions, zero_mm=cfg["zero_mm"]))
    for axis_key, name, unit, color in zip(("yaxis", "yaxis2"), names, units, SERIES_COLORS[:2], strict=True):
        fig.update_layout({axis_key: dict(title_text=f"{name} ({unit})", title_font_color=color,
                                         tickfont_color=color, automargin=True)})
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", anchor="x", showgrid=False, zeroline=False))
    return style_delay_scan_fonts(fig)


def control_histogram_figure(histogram, x_label, reference, color):
    counts, edges = histogram
    lows, highs = edges[:-1], edges[1:]
    figure = go.Figure(go.Bar(x=((lows + highs) / 2).tolist(), y=counts.tolist(),
                              width=(highs - lows).tolist(), marker_color=color,
                              customdata=list(zip(lows.tolist(), highs.tolist(), strict=True)),
                              hovertemplate="%{customdata[0]:.5g}–%{customdata[1]:.5g}"
                                            "<br>%{y:,d} matched shots<extra></extra>"))
    _style(figure, "")
    figure.update_layout(margin=dict(l=85, r=32, t=30, b=65),
                         xaxis=dict(title_text=x_label, range=[float(edges[0]), float(edges[-1])], automargin=True),
                         yaxis=dict(title_text="Matched shots per bin", rangemode="tozero", automargin=True))
    figure.add_vline(x=reference, line_color="#475569", line_dash="dash", line_width=2)
    return style_delay_scan_fonts(figure)


def covariance_plot(figure, *, x_unit="ps", y_unit="", zero_mm=None, default_height=460, min_height=260,
                    yield_axes=False):
    x_fields = delay_range_fields() if zero_mm is not None else plot_range_fields("X", x_unit)
    y_fields = plot_range_fields("Ion Y" if yield_axes else "Y", y_unit)
    electron_fields = plot_range_fields("Electron Y") if yield_axes else None
    chart = resizable_delay_plot(figure, min_height=min_height, default_height=default_height)
    if zero_mm is not None:
        bind_delay_controls(chart, zero_mm, x_fields)
    else:
        bind_plot_range(chart, "xaxis", x_fields)
    bind_plot_range(chart, "yaxis", y_fields)
    if electron_fields is not None:
        bind_plot_range(chart, "yaxis2", electron_fields)
    return chart


def uncertainty_fields(replicates, *, show_sigma, show_interval):
    with check_grid():
        sigma = ui.checkbox("Show ±1σ error bars", value=bool(replicates and show_sigma))
        interval = ui.checkbox("Show 95% bootstrap interval", value=bool(replicates and show_interval))
    if not replicates:
        for field in (sigma, interval):
            field.disable()
            field.tooltip("Run the scan with bootstrap draws to estimate uncertainty.")
    return sigma, interval


def replace_plot_traces(chart, figure):
    chart.figure["data"] = figure.to_plotly_json()["data"]
    chart.update()


def uncertainty_plot(make_figure, replicates, *, show_interval=False, **plot_settings):
    sigma, interval = uncertainty_fields(replicates, show_sigma=True, show_interval=show_interval)

    def figure():
        return make_figure(show_sigma=sigma.value, show_interval=interval.value)

    chart = covariance_plot(figure(), **plot_settings)

    def update():
        replace_plot_traces(chart, figure())

    sigma.on_value_change(update)
    interval.on_value_change(update)
    return chart, update


def show_yield_results(output, rows, cfg, low_band, ion_unit, slides, on_ready):
    gate = ion_gate_label(cfg)
    with ui.column().classes("w-full gap-2") as target:
        status = ui.label("Loading yields from matched shots…").classes("vmi-caption").props("role=status")

    async def load():
        results = await asyncio.to_thread(saved_yields, output, rows, replicates=cfg["replicates"],
                                          block=cfg.get("block", 1), seed=cfg.get("seed", 42),
                                          check_path=shared.checked_path)
        if target.is_deleted or results is None:
            return
        data, histograms = results
        available = sum(value is not None for value in plot_values(data, "xe_measured"))
        if not available:
            status.set_text("Yield plots require saved matched-shot CSVs.")
            return
        status.delete()
        with target:
            theme.form_section("Measured mean yields")
            note = "Means use the same matched shots as the covariance."
            if available < len(data):
                note += f" Matched shots are available for {available} of {len(data)} delays."
            ui.label(note).classes("vmi-caption")
            measured_chart, _ = uncertainty_plot(
                lambda **flags: yield_figure(data, cfg, "measured", low_band, ion_unit, **flags),
                cfg["replicates"], zero_mm=cfg["zero_mm"], yield_axes=True,
            )
            slides.append(("Measured mean yields", f"{gate} · {note}", measured_chart))

            theme.form_section("Adjusted mean yields")
            ui.label("Each delay's linear fit is evaluated at the same reference values.").classes("vmi-caption")
            band_unit = "integrated yield units" if cfg.get("electron_backend") == "pyabel" else "fitted units"
            with field_grid():
                gmd2 = num_input("Reference GMD2 (nA)", YIELD_REFERENCE_GMD2, step="any")
                band = num_input(f"Reference 4d yield ({band_unit})", YIELD_REFERENCE_4D, step="any")
            warning = ui.label("Enter two finite reference values. The plot shows the last valid pair."
                               ).classes("vmi-caption text-negative").props("role=status")
            warning.set_visibility(False)
            adjusted = sum(value is not None for value in plot_values(data, "xe_adjusted"))
            if adjusted < available:
                ui.label("Some delays have too few matched shots or dependent controls for a linear fit."
                         ).classes("vmi-caption")
            projected = data
            reference = gmd2.value, band.value
            adjusted_chart, redraw = uncertainty_plot(
                lambda **flags: yield_figure(projected, cfg, "adjusted", low_band, ion_unit, **flags),
                cfg["replicates"], zero_mm=cfg["zero_mm"], yield_axes=True,
            )

            def reference_caption():
                return f"{gate} · GMD2 {reference[0]:g} nA · 4d yield {reference[1]:g} {band_unit}"

            slides.append(("Adjusted mean yields", reference_caption, adjusted_chart))

            theme.form_section("Adjustment reference distributions")
            shot_count = int(histograms["gmd2"][0].sum())
            ui.label(f"Pooled across the scan · {shot_count:,} matched shots. Dashed lines mark the current references."
                     ).classes("vmi-caption")
            gmd_chart = covariance_plot(control_histogram_figure(histograms["gmd2"], "GMD2 (nA)",
                                                                gmd2.value, SERIES_COLORS[0]),
                                        x_unit="nA", default_height=350)
            band_chart = covariance_plot(control_histogram_figure(histograms["4d"], f"4d yield ({band_unit})",
                                                                 band.value, SERIES_COLORS[1]),
                                         x_unit=band_unit, default_height=350)
            slides.extend((("GMD2 distribution", reference_caption, gmd_chart),
                           ("4d yield distribution", reference_caption, band_chart)))

            def update_reference():
                nonlocal projected, reference
                valid = all(value is not None and isfinite(value) for value in (gmd2.value, band.value))
                warning.set_visibility(not valid)
                if valid:
                    projected = yields_at_reference(data, gmd2=gmd2.value, band=band.value)
                    reference = gmd2.value, band.value
                    redraw()
                    for histogram, value in ((gmd_chart, gmd2.value), (band_chart, band.value)):
                        histogram.figure["layout"]["shapes"][0].update(x0=value, x1=value)
                        histogram.run_plot_method("relayout", {"shapes[0].x0": value, "shapes[0].x1": value})

            gmd2.on_value_change(update_reference)
            band.on_value_change(update_reference)

    async def load_and_enable_export():
        try:
            await load()
        finally:
            if not target.is_deleted:
                on_ready()

    ui.timer(0, load_and_enable_export, once=True)


def show_energy_results(path, cfg, slides):
    path = shared.checked_path(path)
    theme.form_section("Partial covariance by electron energy and delay")
    if not path.is_file():
        ui.label("Run the scan with energy bins to generate the maps and traces.").classes("vmi-caption")
        return
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    grouped = {}
    for row in rows:
        grouped.setdefault(float(row["delay_ps"]), []).append(row)
    delay_rows = [sorted(grouped[delay], key=lambda row: float(row["energy_min_ev"])) for delay in sorted(grouped)]
    if not delay_rows:
        return
    ui.label("Each column shows one recorded delay. Dots mark pointwise 95% bootstrap intervals excluding zero."
             if cfg["replicates"] else "Each column shows one recorded delay.").classes("vmi-caption")
    gate = ion_gate_label(cfg)
    for label, figure in zip(CONTROL_LABELS, energy_map_figures(delay_rows), strict=True):
        theme.form_section(label)
        chart = covariance_plot(figure, y_unit="eV", default_height=390)
        slides.append(("Partial covariance by electron energy and delay", f"{gate} · {label}", chart))

    windows = {i: f"{float(row['energy_min_ev']):.8g}–{float(row['energy_max_ev']):.8g} eV"
               for i, row in enumerate(delay_rows[0])}
    delay_options = {i: f"{float(rows[0]['delay_ps']):.8g} ps · {float(rows[0]['delay_mm']):.8g} mm"
                     for i, rows in enumerate(delay_rows)}
    default_delay, default_bin = max(
        ((i, j) for i, group in enumerate(delay_rows) for j in range(len(group))),
        key=lambda ij: abs(value) if isfinite(value := float(delay_rows[ij[0]][ij[1]]["gmd_4d"])) else -1,
    )
    theme.form_section("Delay trace at one energy bin")
    window = ui.select(windows, value=default_bin, label="Electron energy bin").props("outlined dense").classes("w-full")
    delay_chart, update_delay_trace = uncertainty_plot(
        lambda **flags: covariance_figure([rows[window.value] for rows in delay_rows], cfg, **flags),
        cfg["replicates"], show_interval=True, zero_mm=cfg["zero_mm"], default_height=415, min_height=340,
    )
    window.on_value_change(update_delay_trace)
    slides.append(("Delay trace at one energy bin", lambda: f"{gate} · {windows[window.value]}", delay_chart))

    theme.form_section("Energy cut at one delay")
    delay = ui.select(delay_options, value=default_delay, label="Recorded delay").props("outlined dense").classes("w-full")
    energy_chart, update_energy_cut = uncertainty_plot(lambda **flags: energy_cut_figure(delay_rows[delay.value], **flags),
                                                       cfg["replicates"], x_unit="eV", default_height=375)
    delay.on_value_change(update_energy_cut)
    slides.append(("Energy cut at one delay", lambda: f"{gate} · {delay_options[delay.value]}", energy_chart))
    ui.button("Energy covariance CSV", icon="download", on_click=lambda: ui.download(file_url(path))).props("flat")


def show_results(job):
    output = Path(job.extra["output"])
    path = output / COVARIANCE_CSV
    if path.is_file():
        render_results(output, read_covariance_rows(path), job.extra["settings"])


def read_covariance_rows(path):
    with shared.checked_path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_saved_scan(output):
    rows = read_covariance_rows(output / COVARIANCE_CSV)
    if not rows:
        raise ValueError("The saved covariance CSV has no delay rows.")
    folders = {row["electron_folder"] for row in rows}
    if any(not name or Path(name).name != name or name in (".", "..") for name in folders):
        raise ValueError("The saved covariance CSV contains an invalid delay folder.")
    for row in rows:
        path = shared.checked_path(output / row["electron_folder"] / "settings.json")
        if path.is_file():
            cfg = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict) or not {"source", "zero_mm", "replicates"}.issubset(cfg):
                raise ValueError("The saved covariance scan settings are incomplete.")
            windows_for(cfg)
            return output, rows, cfg
    raise ValueError("The saved covariance scan is missing its delay settings.")


def find_saved_scan(directory, sources):
    if not directory.is_dir():
        raise ValueError("Choose an existing output directory to view saved results.")
    if (directory / COVARIANCE_CSV).is_file():
        return read_saved_scan(directory)

    tables = sorted(directory.glob(f"{RUN_PREFIX}*/{COVARIANCE_CSV}"),
                    key=lambda table: (table.stat().st_mtime_ns, table.parent.name), reverse=True)
    for table in tables:
        try:
            output, rows, cfg = read_saved_scan(table.parent)
            if all(cfg.get(key) and shared.checked_path(cfg[key]) == expected for key, expected in sources.items()):
                return output, rows, cfg
        except (KeyError, OSError, TypeError, ValueError):
            continue
    raise ValueError("No saved electron–ion covariance scan matches the selected scan roots in this directory.")


def show_saved(view, fields):
    if view.job is not None and view.job.status not in TERMINAL:
        ui.notify("Wait for the current scan to finish before loading saved results.", type="info")
        return
    try:
        directory = (fields["output"].value or "").strip()
        if not directory:
            raise ValueError("Choose an output directory to view saved results.")
        sources = {key + "_root": shared.checked_path(value) for key in ("ion", "electron")
                   if (value := (fields[key].value or "").strip())}
        output, rows, cfg = find_saved_scan(shared.checked_path(directory), sources)
        with view.jobs.preview_read_access([output]):
            view.results.clear()
            with view.results:
                render_results(output, rows, cfg)
            view.open_console()
    except (OSError, ValueError, KeyError, TypeError, ResourceBusyError) as exc:
        ui.notify(str(exc), type="warning")


def render_results(output, rows, cfg):
    path = output / COVARIANCE_CSV
    ui.label(str(output)).classes("vmi-caption break-all")
    yield_slides, energy_slides = [], []

    def deck_slides():
        return [("Partial covariance by delay", caption, chart), *yield_slides, *energy_slides]

    with ui.row().classes("items-center gap-2"):
        ui.button("Covariance CSV", icon="download", on_click=lambda: ui.download(file_url(path))).props("flat")
        export = powerpoint_button("electron-ion-covariance", deck_slides,
                                   dataset_name=Path(cfg.get("ion_root", "")).name, align_delay_axes=False)
        export.disable()
    theme.form_section("Partial covariance by delay")
    low, band, *_ = windows_for(cfg)
    ion_unit = "pixel hits" if cfg["source"] == "pixels" else "clustered arrivals"
    caption = (f"{ion_gate_label(cfg)} · {inversion_label(cfg)} · Low electrons {low[0]:g}–{low[1]:g} eV · "
               f"4d control {band[0]:g}–{band[1]:g} eV"
               + (" above local continuum" if cfg["subtract_background"] else " including continuum"))
    if detection := centroid_result_label(cfg):
        caption += f" · Electron centroiding · {detection}"
    electron_unit = "integrated" if cfg.get("electron_backend") == "pyabel" else "fitted"
    ui.label(f"{caption} · Covariance units are {ion_unit} × {electron_unit} electron yield.").classes("vmi-caption")
    sigma, interval = uncertainty_fields(cfg["replicates"], show_sigma=False, show_interval=True)
    sigma_status = ui.label("").classes("vmi-caption").props("role=status")
    sigma_status.set_visibility(False)
    figure = covariance_figure(rows, cfg, show_interval=interval.value)
    chart = covariance_plot(figure, zero_mm=cfg["zero_mm"], min_height=340)
    legacy_pending = any(row.get(key + "_se") in (None, "")
                         for row in rows for key in COVARIANCE_KEYS)

    def update_uncertainty():
        replace_plot_traces(chart, covariance_figure(rows, cfg, show_sigma=sigma.value,
                                                     show_interval=interval.value))

    async def toggle_sigma(event):
        nonlocal rows, legacy_pending
        if event.value and legacy_pending:
            sigma.disable()
            sigma_status.set_text("Recalculating bootstrap errors from saved shots…")
            sigma_status.set_visibility(True)
            try:
                rows = await asyncio.to_thread(restore_standard_errors, output, rows, check_path=shared.checked_path,
                                               **{key: cfg[key] for key in ("replicates", "block", "seed")})
                legacy_pending = False
            except (OSError, ValueError, KeyError) as exc:
                ui.notify(f"Could not calculate bootstrap errors: {exc}", type="warning")
                sigma.value = False
                return
            finally:
                sigma_status.set_visibility(False)
                sigma.enable()
        errors = [plot_values(rows, key + "_se") for key in COVARIANCE_KEYS]
        if event.value and not any(value is not None for series in errors for value in series):
            sigma_status.set_text("Bootstrap errors are unavailable for these results.")
            sigma_status.set_visibility(True)
            return
        sigma_status.set_visibility(False)
        update_uncertainty()

    sigma.on_value_change(toggle_sigma)
    interval.on_value_change(update_uncertainty)
    show_yield_results(output, rows, cfg, low, ion_unit, yield_slides, export.enable)
    show_energy_results(output / ENERGY_CSV, cfg, energy_slides)
    with ui.expansion("Matched shots by delay", icon="table_view").classes("w-full"):
        for row in rows:
            folder = output / row["electron_folder"]
            ui.button(f"{row['delay_mm']} mm · {row['matched']}/{row['total']} shots", icon="download",
                      on_click=lambda _, p=folder/"shots.csv": ui.download(file_url(p))).props("flat")


def build(jobs, *, tof_map=False, results_builder=show_results, saved_results=show_saved):
    job_name = TOF_JOB_NAME if tof_map else JOB_NAME
    fields = {}

    def restore_form(job):
        for key, value in adopt_agent_form(job, TOF_SETTINGS_KEY).items():
            if key in fields:
                fields[key].value = value

    view = JobView(jobs, job_name=job_name, results_builder=results_builder,
                   attach_builder=restore_form if tof_map else None)
    summary = ("Map shot-to-shot covariance between ion TOF and electron energy at each delay." if tof_map else
               "Measure covariance between gated ion counts and electron yield at each delay.")
    theme.panel_header(job_name, summary, view=view)
    store = shared.settings_store()
    settings_key = TOF_SETTINGS_KEY if tof_map else "shot_covariance"
    number_fields = TOF_NUMBERS if tof_map else NUMBERS

    def save(control, key):
        inherited = f"shot_covariance.{key}"
        if tof_map and key not in ENERGY_FIELDS and key != "centroid_backend" and inherited in store:
            if key != "electron_backend" or store[inherited] in inversion_choices():
                control.value = store[inherited]
        fields[key] = persist(control, f"{settings_key}.{key}")
        return fields[key]

    def numbers(*keys):
        with field_grid(min(len(keys), 4)):
            for key in keys:
                label, value = number_fields[key]
                save(num_input(label, value, step=1 if key in INTEGERS else "any"), key)

    def submit():
        try:
            view.attach(jobs.submit(scan_job({k: w.value for k, w in fields.items()}, tof_map=tof_map)))
        except (OSError, ValueError, ResourceBusyError) as exc:
            ui.notify(str(exc), type="warning")

    with theme.panel_card():
        theme.form_section("Coincident delay scan")
        with field_grid():
            ion_root = store.get("ion_delay_scan.input", "")
            electron_root = store.get("electron_delay_scan.input", "")
            if tof_map:
                ion_root = store.get("shot_covariance.ion", ion_root)
                electron_root = store.get("shot_covariance.electron", electron_root)
            save(path_input("Ion scan root", ion_root, browse="dir"), "ion")
            save(path_input("Electron scan root", electron_root, browse="dir"), "electron")
        output = store.get("electron_delay_scan.output", str(shared.workspace_root()))
        if tof_map:
            output = store.get("shot_covariance.output", output)
        save(path_input("Output directory", output,
                        browse="dir"), "output")
        numbers("zero_mm", "limit")
        theme.form_section("Ion TOF and shot GMD2" if tof_map else "Ion TOF gate and shot GMD2")
        if tof_map:
            numbers(*TOF_FIELDS, "gmd_shift")
        else:
            numbers("tof_min", "tof_max", "gmd_shift")
        ui.label("GMD2 row j belongs to ion frame j + shift within its acquisition. "
                 "Electron and ion shots are matched by hardware timestamps.").classes("vmi-caption")
        options_form(save, default_source="clusters")
        theme.form_section("Electron centroiding")
        centroid_backend = scan_centroid_backend_field(save)
        with field_grid():
            save(ui.input("Camera HDF5 pattern", value=SCAN_DEFAULTS["pattern"]).props("outlined dense"), "pattern")
            save(ui.input("Frame dataset", value=SCAN_DEFAULTS["dataset"]).props("outlined dense"), "dataset")
        with ui.column().classes("w-full").bind_visibility_from(centroid_backend, "value", lambda value: value == "picasso"):
            numbers("box", "gradient")
        ui.label("Other detection settings come from Centroiding. Matching checkpoints in the output "
                 "directory are reused.").classes("vmi-caption")
        theme.form_section("Electron inversion")
        choices = inversion_choices()
        backend = ui.select(choices, value=scan_defaults()["electron_backend"], label="Inversion backend") \
            .classes("w-full").props("outlined dense")
        if "pbasex" in choices:
            save(backend, "electron_backend")
        else:
            backend.disable()
        sibling = Path(shared.workspace_root()).parent / "PBASEX-Julia"
        with field_grid().bind_visibility_from(backend, "value", lambda value: value == "pbasex"):
            save(path_input("pBASEX basis (.h5)", store.get("pes_julia.basis", ""), browse="file",
                            filters=list(HDF5_SUFFIXES)), "basis")
            if shared.SERVER:
                ui.label("Uses the server-managed PBASEX-Julia checkout.").classes("vmi-caption")
            else:
                save(path_input("PBASEX-Julia checkout", store.get("pes_julia.pbasex_repo",
                                str(sibling) if sibling.is_dir() else ""), browse="dir"), "repo")
        numbers("center_x", "center_y", "resolution")
        with field_grid(3):
            for key in ("alpha", "reg"):
                label, value = NUMBERS[key]
                saved_key = "pes_julia.regularization" if key == "reg" else "pes_julia.alpha"
                if store.get(saved_key) is not None:
                    value = store[saved_key]
                field = save(num_input(label, value, step="any"), key)
                if key == "reg":
                    field.bind_visibility_from(backend, "value", lambda value: value == "pbasex")
            save(ui.select([0, 90, 180, 270], value=SCAN_DEFAULTS["rotation"], label="Rotation (° CCW)")
                 .props("outlined dense"), "rotation")
        with field_grid().bind_visibility_from(backend, "value", lambda value: value == "pyabel"):
            save(ui.select(ABEL_METHODS, value=SCAN_DEFAULTS["abel_method"], label="PyAbel method")
                 .props("outlined dense"), "abel_method")
            save(ui.select({"none": "None (independent quadrants)", "vertical": "Vertical axis",
                            "horizontal": "Horizontal axis", "both": "Both axes"},
                           value=SCAN_DEFAULTS["symmetry_axis"], label="PyAbel symmetry axis")
                 .props("outlined dense"), "symmetry_axis")
        ui.label("PyAbel inverts each shot separately and keeps signed energy-window yields.") \
            .classes("vmi-caption").bind_visibility_from(backend, "value", lambda value: value == "pyabel")
        with ui.expansion("Detector quadrants after rotation", icon="tune").classes("w-full"), field_grid(4):
            for i, name in enumerate(("Upper right", "Upper left", "Lower left", "Lower right")):
                save(ui.checkbox(f"{name} (Q{i})", value=SCAN_DEFAULTS[f"q{i}"]), f"q{i}")
        if tof_map:
            numbers("band_min", "band_max")
        else:
            numbers("low_min", "low_max", "band_min", "band_max")
        background = save(ui.checkbox("Subtract local continuum from the 4d control",
                                      value=SCAN_DEFAULTS["subtract_background"]), "subtract_background")
        with ui.column().classes("w-full").bind_visibility_from(background, "value"):
            numbers("left_min", "left_max", "right_min", "right_max")
        theme.form_section("Electron energy grid" if tof_map else "Energy–delay maps")
        numbers(*ENERGY_FIELDS)
        if not tof_map:
            ui.label("Choose a range that divides evenly into bins. The low-energy band above sets the integrated trace."
                     ).classes("vmi-caption")
        theme.form_section("Uncertainty")
        numbers("replicates", "block", "seed")
        with action_bar(view, "Run TOF covariance scan" if tof_map else "Run covariance scan", on_click=submit):
            ui.button("View saved results", icon="insights", on_click=lambda: saved_results(view, fields)
                      ).props("flat color=secondary")
    view.place_console()
