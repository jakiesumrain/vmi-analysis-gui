"""Portable snapshots of the GUI's panel settings."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Callable

from nicegui import ui

from vmi_analysis.pes import BETA_ORDERS
from vmi_analysis.pes_julia import legacy_energy_grid
from vmi_analysis.shot_covariance import COVARIANCE_KEYS

from .centroid_plots import COLORMAPS, RESULT_COLORMAP_DEFAULTS
from .settings import ION_GATED_SPECTRA_KEY, ION_GATED_SPECTRA_VIEW_DEFAULTS, ION_MOMENTUM_GEOMETRY_KEYS, storage_key

SCHEMA = "vmi-workflow/1"
PES_UNIFORM_PREFIXES = {"eV": "pes.uniform_ev_", "pixel²": "pes.uniform_pixel2_"}
PES_DENSITY_AXIS_PREFIXES = {"eV": "pes.density_ev_", "pixel²": "pes.density_pixel2_"}
# The Julia basis determines the available Legendre orders after the spectrum runs.
PBASEX_AXIS_KEY = re.compile(
    r"pes_julia\.(?:[xy]|beta_[1-9][0-9]*_y|uniform_(?:ev|pixel2)_(?:x|intensity_y|beta_[1-9][0-9]*_y))_(?:min|max)"
)
ION_MOMENTUM_CALIBRATION_KEY = re.compile(
    r"ion_momenta\.calibration\.[A-Za-z0-9._~%\-]+/-?[1-9][0-9]*/"
    r"(?:b[0-7]|c[0-5]|(?:pixels|clusters)/TDC[12](?:Rising|Falling)/t0_ns)"
)
Value = str | bool | int | float | None


@dataclass(frozen=True)
class Field:
    read: Callable[[], Value]
    accepts: Callable[[Value], bool]


_fields: ContextVar[dict[str, Field] | None] = ContextVar("workflow_fields", default=None)


@contextmanager
def collect_fields(fields):
    token = _fields.set(fields)
    try:
        yield
    finally:
        _fields.reset(token)


def result_fields(store):
    """Include settings whose controls are built only with results."""
    fields = {key: Field(lambda key=key, default=default: store.get(key, default), COLORMAPS.__contains__)
              for key, default in RESULT_COLORMAP_DEFAULTS.items()}
    for prefix in ("pes.", "pes.beta_"):
        for bound in ("xmin", "xmax", "ymin", "ymax"):
            key = prefix + bound
            fields[key] = Field(lambda key=key: store.get(key),
                                lambda value: value is None or _accepts_number(value))
    for prefix in PES_DENSITY_AXIS_PREFIXES.values():
        for bound in ("ymin", "ymax"):
            key = prefix + bound
            fields[key] = Field(lambda key=key: store.get(key), _accepts_limit)
    beta_axes = tuple(f"beta_{order}_y" for order in BETA_ORDERS if order)
    for key in (f"pes.{axis}_{bound}" for axis in beta_axes for bound in ("min", "max")):
        fields[key] = Field(lambda key=key: store.get(key), _accepts_limit)
    for prefix in PES_UNIFORM_PREFIXES.values():
        key = prefix + "bin_width"
        fields[key] = Field(lambda key=key: store.get(key),
                            lambda value: value is None or (_accepts_number(value) and value > 0))
        for axis in ("x", "intensity_y", "density_y", *beta_axes):
            for bound in ("min", "max"):
                key = f"{prefix}{axis}_{bound}"
                fields[key] = Field(lambda key=key: store.get(key), _accepts_limit)
    for bound in ("x_min", "x_max", "y_min", "y_max"):
        key = storage_key("spectrum_plot", bound)
        fields[key] = Field(lambda key=key: store.get(key, -1.0),
                            lambda value: value is None or _accepts_number(value))
    for unit in ("ev", "pixel2"):
        key = f"pes_julia.uniform_{unit}_bin_width"
        fields[key] = Field(lambda key=key: store.get(key),
                            lambda value: value is None or (_accepts_number(value) and value > 0))
    for name, default in ION_GATED_SPECTRA_VIEW_DEFAULTS.items():
        key = f"{ION_GATED_SPECTRA_KEY}.{name}"
        if name == "controls":
            accepts = COVARIANCE_KEYS.__contains__
        elif isinstance(default, bool):
            accepts = _accepts_bool
        else:
            accepts = _accepts_limit
        fields[key] = Field(lambda key=key, default=default: store.get(key, default), accepts)
    for key in ("gmd2_shot_counts.plot_width", "gmd2_shot_counts.plot_height"):
        fields[key] = Field(lambda key=key: store.get(key), _accepts_limit)
    for key in ION_MOMENTUM_GEOMETRY_KEYS:
        fields[key] = Field(lambda key=key: store.get(key), _accepts_limit)
    return fields


def _accepts_number(value):
    return (type(value) is int and abs(value) < 2**53) or (type(value) is float and isfinite(value))


def _accepts_limit(value):
    return value is None or _accepts_number(value)


def _accepts_bool(value):
    return isinstance(value, bool)


def register_value(key, read, accepts):
    if (fields := _fields.get()) is not None:
        fields[key] = Field(read, accepts)


def register_field(key, widget):
    fields = _fields.get()
    if fields is None:
        return
    if isinstance(widget, ui.select):
        # Capture choices before another field narrows them (e.g. filter placement).
        choices = tuple(widget.options)
        accepts = choices.__contains__
    elif isinstance(widget, ui.checkbox):
        accepts = _accepts_bool
    elif isinstance(widget, (ui.number, ui.slider)):
        accepts = lambda value: (
            (value is None and isinstance(widget, ui.number))
            or _accepts_number(value)
        )
    else:
        accepts = lambda value: isinstance(value, str)
    fields[key] = Field(lambda: widget.value, accepts)


def _read(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(doc, dict) or doc.get("schema") != SCHEMA
            or not isinstance(doc.get("settings"), dict)):
        raise ValueError("Choose a VMI workflow JSON file.")
    return doc["settings"]


def _dynamic_result_key(key):
    return PBASEX_AXIS_KEY.fullmatch(key) or ION_MOMENTUM_CALIBRATION_KEY.fullmatch(key)


def save_workflow(path, fields, *, store=None):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".json":
        raise ValueError("Choose a workflow file ending in .json.")
    if path.exists():
        _read(path)  # Only replace an existing workflow file.
    settings = {key: field.read() for key, field in fields.items()}
    if store is not None:
        settings.update((key, value) for key, value in store.items()
                        if key in ION_MOMENTUM_GEOMETRY_KEYS or _dynamic_result_key(key))
    data = json.dumps({"schema": SCHEMA, "settings": settings},
                      indent=2, sort_keys=True, allow_nan=False)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                   suffix=".tmp", delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(data + "\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_workflow(path, fields):
    saved = _read(Path(path))
    grid = legacy_energy_grid(saved.get("pes_julia.windows"))
    width = saved.get("pes_julia.delta_e", grid.get("delta_e"))
    if _accepts_number(width) and width > 0:
        unit = "ev" if saved.get("pes_julia.alpha") is not None else "pixel2"
        saved.setdefault(f"pes_julia.uniform_{unit}_bin_width", width)
    for bound in ("min", "max"):
        legacy_key = f"calibration.color_{bound}_pct"
        if legacy_key in saved:
            for image in ("raw", "processed"):
                saved.setdefault(f"calibration.{image}_color_{bound}_pct", saved[legacy_key])
    settings = {key: value for key, value in saved.items() if key in fields or _dynamic_result_key(key)}
    if not settings:
        raise ValueError("This workflow has no recognized panel settings.")
    for key, value in settings.items():
        accepts = _accepts_limit if _dynamic_result_key(key) else fields[key].accepts
        if not accepts(value):
            raise ValueError(f"Invalid workflow value for {key}.")
    return settings
