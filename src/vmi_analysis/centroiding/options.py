"""Neutral defaults and explicit CLI inputs shared by centroiding and its GUI."""

import argparse
from copy import deepcopy
import math
from numbers import Real
from pathlib import Path
import tomllib

from vmi_analysis.imaging.abel_methods import (
    ABEL_METHODS, QUADRANT_ORDER, SYMMETRY_AXES, parse_quadrants, quadrant_transform_options,
)


QUADRANT_KEYS = tuple(f"quadrant_{name}" for name in QUADRANT_ORDER)
ABEL_CENTER_KEYS = ("abel_center_x", "abel_center_y")
PICASSO_MODES = {"standard": "Standard PicassoSR", "central_recovery": "Central flash recovery (experimental)"}
RECOVERY_CENTER_KEYS = ("recovery_center_x", "recovery_center_y")
HGCM_RECOVERY_CENTER_KEYS = ("hgcm_recovery_center_x", "hgcm_recovery_center_y")
HGCM_RECOVERY_GEOMETRY_KEYS = (*HGCM_RECOVERY_CENTER_KEYS, "hgcm_recovery_radius")
RECOVERY_OUTPUT_SUBDIR = "picasso-central-recovery"


DEFAULT_CONFIG = {"vmi_picasso": {
    "backend": "picasso",
    "picasso_mode": "standard",
    "h5_dir": "", "h5_pattern": "RAW-*.h5", "h5_dataset": "raw/data",
    "h5_meta": "raw/meta", "meta_column_gmd": 1, "gmd_map_path": "",
    "dark_file": "",
    "output_dir": "vmi_output", "checkpoint_file": "vmi_results_raw.h5",
    "box_size": 5, "min_net_gradient": 400.0, "camera_baseline": 0.0,
    "camera_sensitivity": 1.0, "camera_gain": 1.0, "camera_qe": 0.9,
    "mle_convergence": 0.1, "mle_max_iterations": 50, "mle_method": "sigma",
    "fitting_method": "mle", "tuning_frame_index": None,
    "tuning_bins_photons": 40, "tuning_bins_net_gradient": 40, "tuning_bins_precision": 40,
    "picasso_recovery": {**dict.fromkeys(RECOVERY_CENTER_KEYS), "recovery_radius": 26.0,
                        "recovery_profile": "", "recovery_profile_dataset": "profile",
                        "recovery_min_amplitude": 48.0, "recovery_min_separation": 2.5},
    "hgcm": {"hgcm_repo": "", "hgcm_output_dir": "vmi_output_hgcm", "hgcm_threshold": 28.0,
             "hgcm_min_area": 2, "hgcm_overlap_area": 40, "hgcm_overlap_method": "profile",
             "hgcm_merge_radius": 1.5, "hgcm_profile": "", "hgcm_profile_dataset": "profile",
             "hgcm_min_amplitude": 60.0, "hgcm_min_separation": 2.0, "hgcm_fit_passes": 3,
             "hgcm_subpixels": 4, "hgcm_saturation": None, "hgcm_gradient_warm_start": True,
             "hgcm_split_min_rms_gain": None,
             "hgcm_central_recovery": False,
             **dict.fromkeys(HGCM_RECOVERY_CENTER_KEYS), "hgcm_recovery_radius": 26.0,
             "hgcm_tiles": 8},
    "processing": {"enable_parallel": True, "num_cores": 6, "frame_limit": 0,
                   "enable_dark_subtraction": False, "enable_median_subtraction": True,
                   "enable_flat_field": False,
                   "flat_field_file": "", "enable_circular_mask": False,
                   "mask_center_x": None, "mask_center_y": None, "mask_radius": None,
                   "tuning_only": False},
    "histogram": {"resolution_factor": 1, "enable_abel": True, "abel_rotation_deg": 0.0,
                  "abel_brightest": True, **dict.fromkeys(ABEL_CENTER_KEYS),
                  **dict.fromkeys(QUADRANT_KEYS, True), "symmetry_axis": "none"},
    "energy_calibration": {"alpha": None, "fit_xe_4d": False,
                           "fit_min_px2": None, "fit_max_px2": None},
    "spectrum_plot": {"x_min": -1.0, "x_max": -1.0, "y_min": -1.0, "y_max": -1.0},
    "gmd": {"enable_gmd_weighting": False, "gmd_weight_min": 0.0, "gmd_weight_max": 4.0},
}}


def section(config, group):
    return config["vmi_picasso"] if group == "vmi_picasso" else config["vmi_picasso"][group]


def options():
    for key, value in DEFAULT_CONFIG["vmi_picasso"].items():
        if isinstance(value, dict):
            for child, default in value.items():
                yield key, child, default
        else:
            yield "vmi_picasso", key, value


def load_settings(config_path=None):
    """Read only an explicitly supplied TOML file; CLI defaults need no file."""
    result = deepcopy(DEFAULT_CONFIG)
    if config_path:
        with Path(config_path).open("rb") as handle:
            legacy = tomllib.load(handle)["vmi_picasso"]
        for group, key, _ in options():
            source = legacy if group == "vmi_picasso" else legacy.get(group, {})
            if key in source:
                section(result, group)[key] = source[key]
    return result


def flag_name(group, key):
    name = key.removeprefix("enable_")
    if group == "spectrum_plot":
        name = "spectrum_" + key
    return name.replace("_", "-")


def selected_quadrants(histogram):
    return ",".join(name for name, key in zip(QUADRANT_ORDER, QUADRANT_KEYS, strict=True) if histogram[key])


def configured_output(config, *, checkpoint_only=False):
    vmi = config["vmi_picasso"]
    if vmi["backend"] == "hgcm":
        return vmi["hgcm"]["hgcm_output_dir"]
    output = vmi["output_dir"]
    if (str(output).strip() and central_recovery(vmi)
            and (not checkpoint_only or vmi["processing"]["tuning_only"])):
        return str(Path(output) / RECOVERY_OUTPUT_SUBDIR)
    return output


def _inverts(vmi):
    return vmi["histogram"]["enable_abel"] and not vmi["processing"]["tuning_only"]


def central_recovery(vmi):
    return vmi["backend"] == "picasso" and vmi["picasso_mode"] == "central_recovery"


def validate_checkpoint_filename(filename):
    if not filename.strip() or filename in (".", "..") or any(char in filename for char in "/\\:"):
        raise ValueError("Enter a checkpoint filename inside the output directory.")


def validate_settings(config, require_input=False):
    vmi = config["vmi_picasso"]
    if require_input and not str(vmi["h5_dir"]).strip():
        raise ValueError("Provide an HDF5 directory (--h5-dir)")
    if not str(configured_output(config)).strip() or not str(vmi["checkpoint_file"]).strip():
        raise ValueError("Output directory and checkpoint filename must not be empty")
    for group, key, default in options():
        if ((group == "hgcm" and vmi["backend"] != "hgcm")
                or (group == "picasso_recovery" and not central_recovery(vmi))):
            continue
        value = section(config, group)[key]
        if value is None:
            if default is not None:
                raise ValueError(f"{key} must not be empty")
            continue
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if key == "tuning_frame_index" or (isinstance(default, int) and not isinstance(default, bool)):
            if not isinstance(value, (int, float)) or value != int(value):
                raise ValueError(f"{key} must be an integer")
    if vmi["backend"] not in ("picasso", "hgcm"):
        raise ValueError("Choose PicassoSR or HGCM as the Centroiding backend.")
    if vmi["backend"] == "hgcm":
        hgcm, proc = vmi["hgcm"], vmi["processing"]
        if not hgcm["hgcm_repo"].strip():
            raise ValueError("Choose the HGCM.jl checkout folder.")
        if proc["enable_flat_field"] or proc["enable_circular_mask"]:
            raise ValueError("Turn off flat field and circular mask to run HGCM.")
        if hgcm["hgcm_overlap_method"] not in ("gradient", "profile"):
            raise ValueError("Choose an HGCM overlap method.")
        if hgcm["hgcm_central_recovery"]:
            center = [hgcm[key] for key in HGCM_RECOVERY_CENTER_KEYS]
            if any(type(value) not in (int, float) or value < 0 for value in center):
                raise ValueError("Enter both zero-based HGCM recovery center coordinates.")
            if hgcm["hgcm_recovery_radius"] <= 0:
                raise ValueError("Enter a positive HGCM recovery radius.")
        if (hgcm["hgcm_threshold"] <= 0 or hgcm["hgcm_merge_radius"] < 0
                or not 1 <= hgcm["hgcm_min_area"] <= hgcm["hgcm_overlap_area"]
                or hgcm["hgcm_tiles"] < 1):
            raise ValueError("Enter a positive HGCM threshold, minimum area and strip count. "
                             "Overlap area must be at least the minimum area and merge radius must be nonnegative.")
        split_gain = hgcm["hgcm_split_min_rms_gain"]
        if (hgcm["hgcm_overlap_method"] == "profile" and split_gain is not None
                and (isinstance(split_gain, bool) or not isinstance(split_gain, Real) or split_gain <= 0)):
            raise ValueError("Enter a positive split minimum RMS gain or leave it blank to skip the pair test.")
    elif vmi["box_size"] < 3 or vmi["box_size"] % 2 != 1:
        raise ValueError("Box size must be an odd integer of at least 3")
    if vmi["backend"] == "picasso" and vmi["picasso_mode"] not in PICASSO_MODES:
        raise ValueError("Choose a PicassoSR detection mode.")
    if central_recovery(vmi):
        if not vmi["processing"]["tuning_only"]:
            validate_checkpoint_filename(vmi["checkpoint_file"])
        recovery = vmi["picasso_recovery"]
        center = [recovery[key] for key in RECOVERY_CENTER_KEYS]
        if any(type(value) not in (int, float) or value < 0 for value in center):
            raise ValueError("Enter both zero-based detector center coordinates for central flash recovery.")
        for key in ("recovery_radius", "recovery_min_amplitude", "recovery_min_separation"):
            if type(recovery[key]) not in (int, float) or recovery[key] <= 0:
                raise ValueError(f"{key.replace('_', ' ').capitalize()} must be positive.")
        if not recovery["recovery_profile_dataset"].strip():
            raise ValueError("Enter the HDF5 flash profile dataset.")
    if vmi["histogram"]["resolution_factor"] < 1 or vmi["processing"]["num_cores"] < 1:
        raise ValueError("Histogram resolution and CPU cores must be positive integers")
    if vmi["processing"]["frame_limit"] < 0:
        raise ValueError("Frame limit must be zero or a positive integer")
    if not isinstance(vmi["histogram"]["abel_rotation_deg"], (int, float)):
        raise ValueError("Abel rotation must be a number in degrees")
    histogram = vmi["histogram"]
    if type(histogram["abel_brightest"]) is not bool:
        raise ValueError("Use brightest pixel as center must be true or false.")
    if any(type(histogram[key]) is not bool for key in QUADRANT_KEYS):
        raise ValueError("Detector quadrant selections must be true or false.")
    if not isinstance(histogram["symmetry_axis"], str) or histogram["symmetry_axis"] not in SYMMETRY_AXES:
        raise ValueError("Choose a supported symmetry axis.")
    if _inverts(vmi):
        if not histogram["abel_brightest"]:
            validate_abel_center(tuple(histogram[key] for key in ABEL_CENTER_KEYS))
        quadrant_transform_options(selected_quadrants(histogram), histogram["symmetry_axis"])
    # Import lazily so basic argument parsing does not import numerical libraries.
    if __package__:
        from .spectrum_calibration import CalibrationSettings
    else:
        from spectrum_calibration import CalibrationSettings
    CalibrationSettings.from_config(vmi["energy_calibration"])


def validate_abel_center(center):
    if center is not None and (len(center) != 2 or any(
        not isinstance(value, Real) or not math.isfinite(value) or value < 0 for value in center
    )):
        raise ValueError("Enter both Abel center coordinates as finite, nonnegative pixel positions.")


def parse_centroid_args(argv=None):
    parser = argparse.ArgumentParser(description="Picasso centroiding and VMI spectrum analysis")
    parser.add_argument("--config", help="Optional legacy TOML defaults; explicit arguments take precedence")
    parser.add_argument("--abel-method", choices=ABEL_METHODS, default="hansenlaw")
    parser.add_argument("--daun-nonnegative", action="store_true",
                        help="Use Daun's nonnegative solver for inverse Abel reconstruction")
    parser.add_argument("--abel-center", nargs=2, type=float, metavar=("X", "Y"),
                        help="Fixed zero-based histogram pixel center for Abel inversion")
    parser.add_argument("--quadrants",
                        help="Comma-separated detector quadrants after rotation: ur, ul, ll, lr")
    parser.add_argument("--checkpoint-cache", type=Path,
                        help="Directory for reusable checkpoints keyed by raw inputs and detection settings.")
    parser.add_argument("--checkpoint-only", action="store_true",
                        help="Stop after centroiding and write checkpoint.json in the output directory.")
    parser.add_argument("--require-new-checkpoint", action="store_true",
                        help="Fail if the batch checkpoint already exists.")
    choices = {"mle_method": ["sigma", "sigmaxy"], "fitting_method": ["mle", "lq"],
               "backend": ["picasso", "hgcm"], "hgcm_overlap_method": ["gradient", "profile"],
               "picasso_mode": list(PICASSO_MODES)}
    for group, key, default in options():
        if key in QUADRANT_KEYS:
            continue
        kwargs = {"dest": f"{group}__{key}", "default": argparse.SUPPRESS}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default) if default is not None else float
        if key in choices:
            kwargs["choices"] = choices[key]
        if key == "abel_rotation_deg":
            kwargs["help"] = "Counterclockwise rotation after centering and before Abel inversion (default: 0 degrees)"
        elif key == "abel_brightest":
            kwargs["help"] = "Center on the brightest histogram pixel (default: on)"
        elif key in ABEL_CENTER_KEYS:
            coordinate = "column" if key == "abel_center_x" else "row"
            kwargs["help"] = f"Fixed zero-based histogram {coordinate} before rotation; requires --no-abel-brightest"
        elif key == "symmetry_axis":
            kwargs.update(choices=SYMMETRY_AXES, help="Symmetry averaging for Abel inversion")
        elif key == "tuning_frame_index":
            kwargs.update(type=int, help="Global tuning frame index (default: random frame)")
        elif key == "frame_limit":
            kwargs["help"] = "Process the first N frames in file order (0 = all; ignored in Tuning mode)"
        elif key == "enable_median_subtraction":
            kwargs["help"] = "Subtract each frame's 3-sigma-clipped median (default: on; ignored with dark subtraction)"
        elif key == "dark_file":
            kwargs["help"] = "Precomputed dark .npy file (required with --dark-subtraction)"
        parser.add_argument("--" + flag_name(group, key), **kwargs)
    args = parser.parse_args(argv)
    if args.daun_nonnegative and args.abel_method != "daun":
        parser.error("--daun-nonnegative requires --abel-method daun")
    try:
        args.settings = load_settings(args.config)
        for group, key, _ in options():
            attr = f"{group}__{key}"
            if hasattr(args, attr):
                section(args.settings, group)[key] = getattr(args, attr)
        vmi = args.settings["vmi_picasso"]
        if (vmi["backend"] == "hgcm" and hasattr(args, "vmi_picasso__output_dir")
                and not hasattr(args, "hgcm__hgcm_output_dir")):
            vmi["hgcm"]["hgcm_output_dir"] = vmi["output_dir"]
        histogram = vmi["histogram"]
        if args.quadrants is not None:
            selected = parse_quadrants(args.quadrants) if args.quadrants else (False,) * len(QUADRANT_KEYS)
            histogram.update(zip(QUADRANT_KEYS, selected, strict=True))
        validate_abel_center(args.abel_center)
        if args.abel_center is not None:
            histogram["abel_brightest"] = False
            histogram.update(zip(ABEL_CENTER_KEYS, args.abel_center, strict=True))
        validate_settings(args.settings, require_input=True)
        if args.abel_center is None and _inverts(vmi) and not histogram["abel_brightest"]:
            args.abel_center = [histogram[key] for key in ABEL_CENTER_KEYS]
        args.quadrants = selected_quadrants(histogram)
        args.symmetry_axis = histogram["symmetry_axis"]
        args.quadrant_options = (quadrant_transform_options(args.quadrants, args.symmetry_axis)
                                 if _inverts(vmi) else {})
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return args


def centroid_cli_args(config):
    """Serialize a settings snapshot, including explicit false boolean overrides."""
    validate_settings(config, require_input=True)
    result = []
    hgcm = config["vmi_picasso"]["backend"] == "hgcm"
    for group, key, default in options():
        if key in QUADRANT_KEYS:
            continue
        if (not hgcm and (group == "hgcm" or key == "backend")) or key == "hgcm_output_dir":
            continue
        if (key == "picasso_mode" and hgcm
                or group == "picasso_recovery" and not central_recovery(config["vmi_picasso"])):
            continue
        value = section(config, group)[key]
        if key == "output_dir" and hgcm:
            value = configured_output(config)
        if value is None:
            continue
        flag = flag_name(group, key)
        if isinstance(default, bool):
            result.append("--" + ("" if value else "no-") + flag)
        else:
            if key == "tuning_frame_index" or isinstance(default, int):
                value = int(value)
            result.append("--" + flag + "=" + str(value))
    result.append("--quadrants=" + selected_quadrants(section(config, "histogram")))
    return result
