"""Saved GUI settings, with a one-time read-only migration from legacy TOML."""

from pathlib import Path

from vmi_analysis.centroiding.options import (
    DEFAULT_CONFIG, HGCM_RECOVERY_GEOMETRY_KEYS, configured_output, load_settings, options, section,
)

from vmi_analysis.paths import CENTROID_DIR
from . import shared
from .shared import centroid_dir, checked_path, settings_store
LEGACY_CONFIG = CENTROID_DIR / "config.toml"
MIGRATED_KEY = "centroid.settings_migrated"
RETIRED_HGCM_RECOVERY_KEYS = ("hgcm_central_recovery", *HGCM_RECOVERY_GEOMETRY_KEYS)
ION_GATED_SPECTRA_KEY = "ion_gated_electron_spectra"
ION_MOMENTUM_GEOMETRY_KEYS = tuple(f"ion_momenta.{name}" for name in ("center_x", "center_y", "mm_per_pixel"))
ION_GATED_SPECTRA_VIEW_DEFAULTS = {
    "controls": "gmd",
    "show_sigma": False,
    "show_intervals": False,
    "x_min": 0,
    "x_max": 30,
    "y_min": -500,
    "y_max": 1500,
}


def storage_key(group, key):
    return f"centroid.{group}.{key}"


def centroid_panel_options():
    """Yield settings exposed by the Centroiding form and its Agent operation."""
    return ((group, key, default) for group, key, default in options()
            if group != "picasso_recovery" and key not in ("picasso_mode", *RETIRED_HGCM_RECOVERY_KEYS))


def centroid_settings(store=None, legacy_path=None):
    """Copy current settings; existing saved keys always win over migration."""
    store = settings_store() if store is None else store
    legacy_path = centroid_dir(LEGACY_CONFIG.parent) / LEGACY_CONFIG.name if legacy_path is None else legacy_path
    # Retain inactive geometry solely to find older standard HGCM checkpoints.
    defaults = section(DEFAULT_CONFIG, "hgcm")
    saved_options = (*centroid_panel_options(),
                     *(("hgcm", key, defaults[key]) for key in HGCM_RECOVERY_GEOMETRY_KEYS))
    if not store.get(MIGRATED_KEY):
        legacy = load_settings(legacy_path if not shared.SERVER and Path(legacy_path).exists() else None)
        for group, key, _ in saved_options:
            name = storage_key(group, key)
            if name not in store:
                store[name] = section(legacy, group)[key]
        store[MIGRATED_KEY] = True
    result = load_settings()
    for group, key, default in saved_options:
        value = store.get(storage_key(group, key), default)
        if value is None and (group == "spectrum_plot" or key == "abel_rotation_deg"):
            value = default
        section(result, group)[key] = value
    return result


def output_dir(config, *, checkpoint_only=False):
    path = Path(configured_output(config, checkpoint_only=checkpoint_only))
    return path if path.is_absolute() else centroid_dir(CENTROID_DIR) / path


def binning_inputs(store=None):
    """Migrate the former Binning config picker to explicit saved inputs once."""
    store = settings_store() if store is None else store
    config = centroid_settings(store)
    if not store.get("binning.inputs_migrated"):
        old_path = store.get("binning.config")
        if not shared.SERVER and old_path and (local := checked_path(old_path)).is_file():
            config = load_settings(local)
        vmi = config["vmi_picasso"]
        defaults = {"checkpoint": str(output_dir(config) / vmi["checkpoint_file"]),
                    "output_dir": str(output_dir(config)), "gmd_map": vmi["gmd_map_path"],
                    "resolution_factor": vmi["histogram"]["resolution_factor"],
                    "gmd_weight_min": vmi["gmd"]["gmd_weight_min"],
                    "gmd_weight_max": vmi["gmd"]["gmd_weight_max"]}
        for key, value in defaults.items():
            if "binning." + key not in store:
                store["binning." + key] = value
        store["binning.inputs_migrated"] = True
    return {key: store["binning." + key] for key in (
        "checkpoint", "output_dir", "gmd_map", "resolution_factor", "gmd_weight_min", "gmd_weight_max")}


def binning_cli_args(config):
    """Explicit shared inputs for a binning job from a centroiding snapshot."""
    vmi = config["vmi_picasso"]
    return ["--checkpoint-path", str(output_dir(config) / vmi["checkpoint_file"]),
            "--output-dir", str(output_dir(config)), "--gmd-map-path", vmi["gmd_map_path"],
            "--resolution-factor", str(int(vmi["histogram"]["resolution_factor"])),
            "--gmd-weight-min", str(vmi["gmd"]["gmd_weight_min"]),
            "--gmd-weight-max", str(vmi["gmd"]["gmd_weight_max"])]
