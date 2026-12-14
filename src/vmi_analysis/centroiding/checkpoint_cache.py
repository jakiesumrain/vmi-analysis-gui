"""Identify reusable raw centroid checkpoints by their inputs and detection settings."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path


def input_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def camera_input_signature(files, dataset):
    """Fingerprint the camera files and image dataset of a standard checkpoint."""
    payload = [dataset.lstrip("/"), [input_identity(path) for path in files]]
    return sha256(json.dumps(payload).encode()).hexdigest()


def localization_signature(files, config, *, background, dark_file=None, flat_file=None):
    processing = config["processing"]
    detection = {key: config[key] for key in (
        "h5_dataset", "box_size", "min_net_gradient", "camera_baseline", "camera_sensitivity", "camera_gain",
        "camera_qe", "mle_convergence", "mle_max_iterations", "mle_method", "fitting_method",
    )}
    if processing["enable_circular_mask"]:
        detection["mask"] = [processing[key] for key in ("mask_center_x", "mask_center_y", "mask_radius")]
    payload = {
        "schema": 1,
        "picasso": version("picassosr"),
        "files": [input_identity(path) for path in files],
        "detection": detection,
        "frame_limit": processing["frame_limit"],
        "background": background,
        "dark": input_identity(dark_file) if dark_file else None,
        "flat_field": input_identity(flat_file) if flat_file else None,
    }
    if config.get("picasso_mode") == "central_recovery":
        from vmi_analysis.centroiding.picasso_recovery import RECOVERY_VERSION, profile_path

        recovery = config["picasso_recovery"]
        payload["central_recovery"] = {
            **recovery, "recovery_profile": input_identity(profile_path(recovery)),
            "version": RECOVERY_VERSION,
        }
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def cached_checkpoint(directory, filename, files, config, **inputs):
    return Path(directory) / localization_signature(files, config, **inputs) / Path(filename).name
