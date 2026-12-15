#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMI Photoelectron Analysis - PICASSO V5 (Batch HDF5, LQ/MLE)
==============================================================
Batch-optimized version of V4 with configurable fitting method:
  lq:  Least Squares (fast, robust, no divergence issues)
  mle: Maximum Likelihood (Poisson optimal, slower, needs tuning)

Key difference from V3:
- Single movie (N_frames, H, W) → Picasso identify/get_spots
  instead of per-frame (1, H, W) → Picasso
- Eliminates 125× redundant Python→numba boundary overhead per file
- ~3-5× speedup for large datasets

Data model:
  HDF5 file structure:
    raw/data  -> (N_frames, height, width)  uint16
    raw/meta  -> (N_frames, N_columns)       uint64

Author: TAO Jianfei (jakiesumrain@163.com)
Date: 2026-07-03 (v5: LQ/MLE configurable fitting)
"""

from __future__ import annotations
import os
import sys
import glob
import json
from itertools import groupby, islice
from operator import itemgetter
from pathlib import Path
from random import randrange
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
from vmi_analysis.centroiding.frame_roster import (
    FAILED, PROCESSED, ROSTER, SKIPPED, matches_source_frames, write_frame_roster,
)
from vmi_analysis.imaging.abel_methods import ABEL_METHODS, transform_options
from vmi_analysis.imaging.centering import brightest_pixel
from vmi_analysis.paths import CENTROID_DIR

if __package__:
    from .spectrum_calibration import CalibrationSettings, fit_xe_4d, scale_spectrum
    from .plot_data import (ABEL_IMAGE, RAW_IMAGE, SPECTRUM_CSV, SUMMARY_DATA,
                            SUMMARY_PNG, TUNING_DATA, TUNING_PNG, save_plot_data)
else:
    from spectrum_calibration import CalibrationSettings, fit_xe_4d, scale_spectrum
    from plot_data import (ABEL_IMAGE, RAW_IMAGE, SPECTRUM_CSV, SUMMARY_DATA,
                           SUMMARY_PNG, TUNING_DATA, TUNING_PNG, save_plot_data)

# Set Picasso CPU utilization BEFORE importing Picasso to suppress warning
os.environ['PICASSO_CPU_UTILIZATION'] = '0.8'

# Set matplotlib backend
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import h5py
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings

# For per-frame background estimation when no dark frame available
from astropy.stats import sigma_clipped_stats

# Suppress Picasso CRLB sqrt warnings (negative CRLBs from unconverged fits)
warnings.filterwarnings('ignore', message='invalid value encountered in sqrt')

# Picasso imports
try:
    from picasso import localize
    from picasso import gaussmle
    from picasso import gausslq
    from picasso import io as picasso_io
    picasso_available = True
except ImportError:
    picasso_available = False
    print("[ERROR] Picasso not installed!")
    print("Install with: pip install picassosr")
    sys.exit(1)

# ==============================================================================
# RESOLVE EXPLICIT CLI INPUTS (optional legacy TOML defaults)
# ==============================================================================

if __package__:
    from .checkpoint_cache import cached_checkpoint, camera_input_signature, localization_signature
    from .options import PICASSO_MODES, central_recovery, configured_output, parse_centroid_args
else:
    from checkpoint_cache import cached_checkpoint, camera_input_signature, localization_signature
    from options import PICASSO_MODES, central_recovery, configured_output, parse_centroid_args

CLI_ARGS = parse_centroid_args()
CONFIG = CLI_ARGS.settings
vmi_cfg = CONFIG["vmi_picasso"]
USE_HGCM = vmi_cfg["backend"] == "hgcm"
RECOVER_CENTER = central_recovery(vmi_cfg)
PICASSO_LABEL = PICASSO_MODES[vmi_cfg["picasso_mode"]] if not USE_HGCM else ""
if RECOVER_CENTER:
    from vmi_analysis.centroiding.picasso_recovery import CentralRecovery, profile_path
if USE_HGCM:
    from vmi_analysis.centroiding.hgcm_backend import HGCM_COLUMNS, METHODS, checkpoint_digests, detect_file, open_worker
proc_cfg = CONFIG["vmi_picasso"]["processing"]
hist_cfg = CONFIG["vmi_picasso"]["histogram"]
gmd_cfg = CONFIG["vmi_picasso"]["gmd"]

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# --- INPUT/OUTPUT (HDF5) ---
H5_DIR = vmi_cfg["h5_dir"]
H5_PATTERN = os.path.join(H5_DIR, vmi_cfg.get("h5_pattern", "*.h5"))
H5_DATASET = vmi_cfg.get("h5_dataset", "raw/data")
H5_META = vmi_cfg.get("h5_meta", "raw/meta")
META_COLUMN_GMD = vmi_cfg.get("meta_column_gmd", 1)  # DEPRECATED — see GMD_MAP_PATH

# Pre-computed frame-to-GMD map file
GMD_MAP_PATH = vmi_cfg.get("gmd_map_path", "")
GMD_MAP_PATH = os.path.abspath(GMD_MAP_PATH) if GMD_MAP_PATH else ""

OUTPUT_DIR = configured_output(CONFIG, checkpoint_only=CLI_ARGS.checkpoint_only)
OUTPUT_H5 = os.path.join(OUTPUT_DIR, "vmi_results.h5")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "vmi_results.csv")
CHECKPOINT_FILE = vmi_cfg.get("checkpoint_file", "vmi_results_raw.h5")

# --- DARK/BACKGROUND DATA ---
# --- CAMERA/DETECTOR ---
SATURATION_LEVEL = 65535  # 16-bit camera

# --- PICASSO LOCALIZATION PARAMETERS ---
BOX_SIZE = vmi_cfg["box_size"]
MIN_NET_GRADIENT = vmi_cfg["min_net_gradient"]

# Camera parameters for MLE fitting
CAMERA_BASELINE = vmi_cfg["camera_baseline"]
CAMERA_SENSITIVITY = vmi_cfg["camera_sensitivity"]
CAMERA_GAIN = vmi_cfg["camera_gain"]
CAMERA_QE = vmi_cfg["camera_qe"]

# MLE convergence parameters
MLE_CONVERGENCE = vmi_cfg["mle_convergence"]
MLE_MAX_ITERATIONS = vmi_cfg["mle_max_iterations"]
MLE_METHOD = vmi_cfg.get("mle_method", "sigmaxy")
FITTING_METHOD = vmi_cfg.get("fitting_method", "mle")

# Tuning plot histogram bins
TUNING_BINS_PHOTONS = vmi_cfg.get("tuning_bins_photons", 50)
TUNING_BINS_NET_GRADIENT = vmi_cfg.get("tuning_bins_net_gradient", 50)
TUNING_BINS_PRECISION = vmi_cfg.get("tuning_bins_precision", 50)
TUNING_FRAME_INDEX = vmi_cfg["tuning_frame_index"]

# --- PARALLEL PROCESSING ---
ENABLE_PARALLEL = proc_cfg["enable_parallel"]
NUM_CORES = proc_cfg["num_cores"]
FRAME_LIMIT = proc_cfg["frame_limit"]

# --- DARK FRAME SUBTRACTION ---
DARK_FILE = vmi_cfg.get("dark_file", "")
if DARK_FILE and not os.path.isabs(DARK_FILE):
    DARK_FILE = os.path.join(CENTROID_DIR, DARK_FILE)
ENABLE_DARK_SUBTRACTION = proc_cfg["enable_dark_subtraction"]
ENABLE_MEDIAN_SUBTRACTION = proc_cfg["enable_median_subtraction"] and not ENABLE_DARK_SUBTRACTION

# --- FLAT FIELD CORRECTION ---
ENABLE_FLAT_FIELD = proc_cfg["enable_flat_field"]
FLAT_FIELD_FILE = proc_cfg.get("flat_field_file", None)

# --- CIRCULAR MASK ---
ENABLE_CIRCULAR_MASK = proc_cfg["enable_circular_mask"]
MASK_CENTER_X = proc_cfg.get("mask_center_x", None)
MASK_CENTER_Y = proc_cfg.get("mask_center_y", None)
MASK_RADIUS = proc_cfg.get("mask_radius", None)

# --- HISTOGRAM PARAMETERS ---
HISTOGRAM_RESOLUTION_FACTOR = hist_cfg["resolution_factor"]
ABEL_ROTATION_DEG = float(hist_cfg["abel_rotation_deg"])
ABEL_CENTER_XY = CLI_ARGS.abel_center

# --- SUMMARY SPECTRUM PLOT AXES ---
# Optional [vmi_picasso.spectrum_plot] section: axis limits for the
# Photoelectron Spectrum panel of 04_final_summary.png. A negative value
# (or a missing key) means automatic scaling.
spec_cfg = vmi_cfg.get("spectrum_plot", {})
SPECTRUM_X_MIN = float(spec_cfg.get("x_min", -1.0))
SPECTRUM_X_MAX = float(spec_cfg.get("x_max", -1.0))
SPECTRUM_Y_MIN = float(spec_cfg.get("y_min", -1.0))
SPECTRUM_Y_MAX = float(spec_cfg.get("y_max", -1.0))
ENERGY_CALIBRATION = CalibrationSettings.from_config(vmi_cfg.get("energy_calibration", {}))

# --- PROCESSING MODE ---
TUNING_ONLY = proc_cfg["tuning_only"]

# --- GMD NORMALIZATION ---
ENABLE_GMD_WEIGHTING = gmd_cfg["enable_gmd_weighting"]
GMD_WEIGHT_MIN = gmd_cfg.get("gmd_weight_min", 0.0)
GMD_WEIGHT_MAX = gmd_cfg.get("gmd_weight_max", 0.0)

# Optional: Enable Abel transform
try:
    import abel
    abel_available = hist_cfg.get("enable_abel", False) and True
except ImportError:
    abel_available = False
    if hist_cfg.get("enable_abel", False):
        print("[Warning] PyAbel not installed. Abel transform disabled.")
        print("Install with: pip install pyabel")

# ==============================================================================
# SETUP
# ==============================================================================

def create_output_dir():
    """Create output directory"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_frames_and_metadata():
    """Scan HDF5 files and build frame index.

    Returns:
        h5_files: sorted list of HDF5 file paths
        frame_info: list of (h5_path, frame_in_file) per global frame
        img_shape: (height, width) from first file
        n_total_frames: total frames across all files
    """
    print(f"[Load] Searching: {H5_PATTERN}")
    h5_files = sorted(glob.glob(H5_PATTERN))

    if len(h5_files) == 0:
        print(f"[ERROR] No HDF5 files found matching pattern!")
        sys.exit(1)

    # Determine image shape and count total frames
    with h5py.File(h5_files[0], 'r') as hf:
        dset = hf[H5_DATASET]
        img_shape = dset.shape[1:]  # (height, width)
        print(f"[Load] Image size: {img_shape[1]}×{img_shape[0]} pixels")

    # Build flat frame index
    frame_info = []  # index = global_frame_idx -> (h5_path, frame_in_h5)
    for h5_path in h5_files:
        with h5py.File(h5_path, 'r') as hf:
            n_frames = hf[H5_DATASET].shape[0]
        for i in range(n_frames):
            frame_info.append((h5_path, i))

    n_total_frames = len(frame_info)
    print(f"[Load] Found {len(h5_files)} HDF5 files, {n_total_frames} total frames")
    print(f"[Load] Frames per file: {n_total_frames // len(h5_files)}")

    return h5_files, frame_info, img_shape, n_total_frames

def load_dark_frame():
    if not DARK_FILE or not DARK_FILE.lower().endswith(".npy"):
        raise SystemExit("[Dark] Select a precomputed dark .npy file or turn off Dark subtraction.")
    try:
        with open(DARK_FILE, "rb") as handle:
            dark_frame = np.load(handle, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise SystemExit(f"[Dark] Cannot load precomputed dark frame {DARK_FILE}: {exc}") from exc
    if (not isinstance(dark_frame, np.ndarray) or dark_frame.ndim != 2
            or dark_frame.dtype.kind not in "iuf" or not np.isfinite(dark_frame).all()):
        raise SystemExit(f"[Dark] Expected a finite 2D numeric array in {DARK_FILE}.")
    print(f"[Dark] Loaded {DARK_FILE}: mean={dark_frame.mean():.1f}, std={dark_frame.std():.1f}")
    return dark_frame


def _background_mode(dark_frame):
    if dark_frame is not None:
        return "dark frame"
    return "per-frame median" if ENABLE_MEDIAN_SUBTRACTION else "none"


def load_flat_field():
    """Load flat field correction (still from TIFF -- single image)."""
    if not ENABLE_FLAT_FIELD or FLAT_FIELD_FILE is None:
        return None
    try:
        import tifffile
    except ImportError:
        print("[Flat] WARNING: tifffile not installed, skipping flat field")
        return None
    print(f"[Flat] Loading: {FLAT_FIELD_FILE}")
    flat_field = tifffile.imread(FLAT_FIELD_FILE)
    flat_field_normalized = flat_field / flat_field.mean()
    print(f"[Flat] Flat field correction loaded")
    return flat_field_normalized

# ==============================================================================
# GMD EXTRACTION (from pre-computed timestamp-based map)
# ==============================================================================

def load_gmd_map(map_path):
    """Load the pre-computed frame-to-GMD correspondence map.

    Returns:
        gmd_for_frame: numpy array of length n_total_frames with GMD values (method 1)
        or None if the map file cannot be loaded.
    """
    if not os.path.exists(map_path):
        print(f"[GMD] WARNING: GMD map file not found: {map_path}")
        print(f"[GMD] Falling back: all events will have weight = 1.0")
        return None

    print(f"[GMD] Loading frame-to-GMD map from: {map_path}")
    try:
        # Columns: frame_idx, h5_file(str!), frame_in_file, gmd_idx, gmd_val1, gmd_val2, time_diff_ms
        # Skip column 1 (string filename) — load only numeric columns
        map_data = np.loadtxt(map_path, comments='#', usecols=(0, 2, 3, 4, 5, 6))
        if map_data.ndim == 1:
            map_data = map_data[np.newaxis, :]

        frame_indices = map_data[:, 0].astype(int)
        gmd_values = map_data[:, 3]  # column 4 in original = index 3 after dropping string col

        # Clamp near-zero GMD values (measurement noise can produce tiny negatives)
        n_neg = (gmd_values < 0).sum()
        if n_neg:
            print(f"[GMD] Clamping {n_neg} negative GMD values to 1e-12")
            gmd_values = np.maximum(gmd_values, 1e-12)

        n_total = int(frame_indices.max()) + 1
        gmd_arr = np.full(n_total, np.nan)
        gmd_arr[frame_indices] = gmd_values

        n_valid = np.isfinite(gmd_arr).sum()
        print(f"[GMD] Map loaded: {n_valid}/{n_total} frames have GMD data")
        print(f"[GMD] GMD range: [{gmd_values.min():.3e}, {gmd_values.max():.3e}]")
        return gmd_arr

    except Exception as e:
        print(f"[GMD] ERROR loading map file: {e}")
        return None

# ==============================================================================
# PICASSO LOCALIZATION -- BATCH VERSION
# ==============================================================================
# Processes all N frames from one H5 file through Picasso in a single call:
#   movie (N, H, W) -> identify() -> get_spots() -> gaussmle() -> locs_from_fits()
#
# The old per-frame loop called this chain 126× per file; here it is 1×.

def _camera_info():
    return {
        'Baseline': CAMERA_BASELINE,
        'Sensitivity': CAMERA_SENSITIVITY,
        'Gain': CAMERA_GAIN,
        'Qe': CAMERA_QE,
    }


def _recovery_metadata():
    metadata = {"picasso_mode": vmi_cfg["picasso_mode"]}
    if RECOVER_CENTER:
        settings = vmi_cfg["picasso_recovery"]
        metadata["picasso_recovery"] = {**settings, "recovery_profile": str(profile_path(settings).resolve())}
    return metadata


def _run_picasso_batch(movie, box_size, min_net_gradient, *, strict=False):
    """Run identify + fit on a multi-frame movie in one batch call.

    Fitting method (controlled by config fitting_method):
      lq:  Least Squares (gausslq) — fast, no divergence
      mle: Maximum Likelihood (gaussmle) — slower, Poisson-optimal

    Args:
        movie: (N, H, W) uint16 — corrected frames

    Returns:
        locs DataFrame, or None if no spots found.
    """
    # 1. Identify spots across ALL frames simultaneously
    try:
        ids = localize.identify(movie, min_net_gradient, box_size, threaded=False)
        # picassosr >= 0.11 returns (locs, info) by default (return_info=True)
        if isinstance(ids, tuple):
            ids = ids[0]
        locs = None
        # Extract spot patches and convert to photons.
        camera = _camera_info()
        if len(ids):
            spots = localize.get_spots(movie, ids, box_size, camera)
            if FITTING_METHOD == "lq":
                theta = gausslq.fit_spots(spots)
                locs = gausslq.locs_from_fits(ids, theta, box_size, em=False)
            else:
                fits = gaussmle.gaussmle(spots, MLE_CONVERGENCE, MLE_MAX_ITERATIONS, method=MLE_METHOD)
                locs = gaussmle.locs_from_fits(ids, *fits, box_size)
        if locs is not None:
            # Reject degenerate standard fits before matching them against
            # recovered spots. Otherwise an invalid fit could suppress a hit.
            valid = (locs["sx"].values > 0.3) & (locs["sy"].values > 0.3)
            if not valid.any():
                locs = None
            elif not valid.all():
                locs = locs[valid].reset_index(drop=True)
        if RECOVER_CENTER:
            recovery = CentralRecovery(vmi_cfg["picasso_recovery"], movie.shape[1:])
            standard_by_frame = dict(iter(locs.groupby("frame", sort=False))) if locs is not None else {}
            groups = []
            recovery_errors = []
            for index, frame in enumerate(movie):
                standard = standard_by_frame.get(index)
                try:
                    recovered = recovery.detect(frame, index, camera, MLE_CONVERGENCE, MLE_MAX_ITERATIONS)
                except (ArithmeticError, RuntimeError, ValueError) as exc:
                    merged = standard
                    recovery_errors.append(str(exc))
                else:
                    merged = recovery.merge_frame(standard, recovered)
                if merged is not None and len(merged):
                    groups.append(merged)
            if recovery_errors:
                print(f"[Central flash recovery] Kept Standard PicassoSR results for {len(recovery_errors)} "
                      f"of {len(movie)} frames in this batch. First recovery error: {recovery_errors[0]}")
            locs = pd.concat(groups, ignore_index=True) if groups else None
    except Exception:
        if strict:
            raise
        return None

    return locs

def _batch_to_trackpy(locs, base_frame_idx):
    """Convert batch Picasso output to trackpy-style DataFrame.

    locs_from_fits already has a 'frame' column (0-indexed within movie).
    We adjust it to global frame numbers and add derived columns.

    Args:
        locs: DataFrame from _run_picasso_batch
        base_frame_idx: global index of the first frame in this batch

    Returns:
        DataFrame with columns: x, y, mass, size, ecc, signal, frame, net_gradient
    """
    if locs is None or len(locs) == 0:
        return None

    df = pd.DataFrame()
    df['x'] = locs['x'].values
    df['y'] = locs['y'].values
    df['mass'] = locs['photons'].values
    df['size'] = (locs['sx'].values + locs['sy'].values) / 2.0

    # Eccentricity: guard against zero width
    sx = locs['sx'].values
    sy = locs['sy'].values
    minor = np.minimum(sx, sy)
    major = np.maximum(sx, sy)
    major = np.maximum(major, 0.3)  # prevent 0/0
    df['ecc'] = 1.0 - (minor / major)

    # Signal: guard against zero size
    size_safe = np.maximum(df['size'].values, 0.3)
    df['signal'] = locs['photons'].values / (np.pi * size_safe**2)

    # Global frame number (Picasso's frame is 0-indexed within the movie)
    df['frame'] = locs['frame'].values + base_frame_idx
    df['net_gradient'] = locs['net_gradient'].values

    return df

def process_h5_file_batch(args):
    """Worker: process the requested prefix of one HDF5 file in a single batch.

    Instead of looping 126× through (identify + get_spots + gaussmle),
    we apply corrections to all frames at once then pass the full
    (N, H, W) movie through the Picasso pipeline once.

    Args:
        args: (h5_path, base_frame_idx, stop, dark_frame, flat_field_normalized,
               box_size, min_net_gradient)

    Returns:
        Processing outcome and a DataFrame of detections, if any.
    """
    h5_path, base_frame_idx, stop, dark_frame, flat_field_normalized, box_size, min_net_gradient = args

    try:
        with h5py.File(h5_path, 'r') as hf:
            data = hf[H5_DATASET][:stop]  # (N, H, W) uint16
        if len(data) != stop:
            raise ValueError(f"Expected {stop} frames, read {len(data)}")
        corrected = data.astype(np.float64)
        if dark_frame is not None:
            corrected -= dark_frame
        elif ENABLE_MEDIAN_SUBTRACTION:
            for frame in corrected:
                _, median_bkg, _ = sigma_clipped_stats(frame, sigma=3.0)
                frame -= median_bkg
        if flat_field_normalized is not None:
            corrected = corrected / flat_field_normalized

        # Keep negative values for zero-centered fitted background statistics.
        locs = _run_picasso_batch(corrected, box_size, min_net_gradient, strict=True)
        features = _batch_to_trackpy(locs, base_frame_idx)
    except Exception as e:
        print(f"[Warning] Failed to process {h5_path}: {e}")
        return FAILED, None
    return PROCESSED, features

# ==============================================================================
# BATCH PROCESSING (HDF5 files)
# ==============================================================================

def run_batch_processing_picasso(frame_info, total_frames, dark_frame, flat_field_normalized, checkpoint_path,
                                 *, hgcm_signature=None, recovery_signature=None, camera_signature=None,
                                 img_shape=None):
    """Write localizations from one HDF5 file at a time.

    Streams per-file results directly to an HDF5 checkpoint to avoid holding
    all per-file DataFrames in memory simultaneously. Peak memory is bounded
    to ~1 per-file result + the final concatenated copy, rather than
    (#files × per-file result) + concatenated copy.

    Args:
        frame_info: acquisition-order (source file, frame within file) pairs
        total_frames: number of leading frames to process
        dark_frame: dark frame array or None
        flat_field_normalized: flat field array or None

    Returns:
        Nothing. Results are streamed to vmi_results_raw.h5 on disk.
    """
    print("=" * 80)
    print("BATCH PROCESSING (V5)")
    print("=" * 80)

    n_cores = NUM_CORES if NUM_CORES is not None else cpu_count()
    print(f"[Batch] Parallel processing: {n_cores} cores")

    # Build batch arguments -- one per HDF5 file
    h5_batch_args = []
    idx = 0
    for h5_path, frames in groupby(islice(frame_info, total_frames), key=itemgetter(0)):
        stop = sum(1 for _ in frames)
        h5_batch_args.append((h5_path, idx, stop, dark_frame, flat_field_normalized,
                              BOX_SIZE, MIN_NET_GRADIENT))
        idx += stop

    n_files = len(h5_batch_args)
    algorithm = "HGCM" if hgcm_signature is not None else PICASSO_LABEL
    print(f"[Batch] Processing {n_files} HDF5 files ({total_frames} frames) with {algorithm}...")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Stream results directly to HDF5 — never accumulate a list of DataFrames.
    # Each per-file result is freed as soon as it's written to disk.
    n_total = 0
    files_with_detections = 0
    outcomes = np.full(len(frame_info), SKIPPED, dtype=np.uint8)

    def save_results(store, results):
        nonlocal n_total, files_with_detections
        for args, (status, result) in zip(h5_batch_args, results, strict=True):
            first, count = args[1:3]
            outcomes[first:first + count] = status
            if result is not None:
                store.append("localizations", result, index=False)
                n_total += len(result)
                files_with_detections += 1

    def hgcm_results(worker):
        for path, first, count, *_ in tqdm(h5_batch_args, desc="Processing HDF5 files"):
            try:
                with h5py.File(path, "r") as source:
                    result = detect_file(worker, source, H5_DATASET, first, count)
            except OSError as exc:
                print(f"[Warning] Failed to read {path}: {exc}")
                yield FAILED, None
            else:
                yield PROCESSED, result

    with TemporaryDirectory(dir=checkpoint_path.parent, prefix=".centroiding-") as directory:
        staged = Path(directory) / "checkpoint.h5"
        with pd.HDFStore(staged, mode="w", complevel=1) as store:
            attrs = store.root._v_attrs
            attrs.background_subtraction = _background_mode(dark_frame)
            if camera_signature is not None:
                attrs.camera_input_signature = camera_signature
            if recovery_signature is not None:
                attrs.picasso_mode = vmi_cfg["picasso_mode"]
                attrs.picasso_signature = recovery_signature
                attrs.picasso_recovery = json.dumps(_recovery_metadata()["picasso_recovery"])
            if FRAME_LIMIT:
                attrs.frame_limit = FRAME_LIMIT
            if hgcm_signature is not None:
                attrs.detection_backend = "hgcm"
                attrs.hgcm_signature = hgcm_signature
                if runtime_id := os.environ.get("VMI_MANAGED_JULIA_ID"):
                    attrs.hgcm_runtime_id = runtime_id
                attrs.hgcm_methods = ",".join(METHODS)
                with open_worker(vmi_cfg, img_shape, dark_frame, ENABLE_MEDIAN_SUBTRACTION,
                                 Path(directory)) as worker:
                    save_results(store, hgcm_results(worker))
            elif ENABLE_PARALLEL:
                with Pool(min(n_cores, n_files)) as pool:
                    save_results(store, tqdm(pool.imap(process_h5_file_batch, h5_batch_args),
                                             total=n_files, desc="Processing HDF5 files"))
            else:
                save_results(store, map(process_h5_file_batch, tqdm(h5_batch_args)))
            if FRAME_LIMIT:
                attrs.limited_frames_attempted = total_frames
                attrs.limited_frames_processed = int(np.count_nonzero(outcomes == PROCESSED))
            if not n_total:
                # An empty append does not create a PyTables table. Keep the
                # existing table schema available for downstream raw readers.
                columns = HGCM_COLUMNS if hgcm_signature is not None else {
                    key: np.uint32 if key == "frame" else np.float32
                    for key in ("x", "y", "mass", "size", "ecc", "signal", "frame", "net_gradient")
                }
                seed = pd.DataFrame({key: np.zeros(1, dtype=dtype) for key, dtype in columns.items()})
                store.append("localizations", seed, index=False)
                store.remove("localizations", start=0, stop=1)
        with h5py.File(staged, "r+") as checkpoint:
            write_frame_roster(checkpoint, frame_info, outcomes)
        if ((CLI_ARGS.checkpoint_cache is not None or hgcm_signature is not None or RECOVER_CENTER)
                and not np.any(outcomes == PROCESSED)):
            raise SystemExit("[Error] No camera frames were successfully processed.")
        staged.replace(checkpoint_path)

    print(f"[Batch] Total detections: {n_total} events")
    print(f"[Batch] Failed frames: {np.count_nonzero(outcomes == FAILED)}")
    print(f"[Batch] Events/frame: {n_total / total_frames:.1f} avg")
    print(f"[Batch] Files with detections: {files_with_detections}/{n_files}")

    # Data is in the checkpoint on disk — caller reads it back in chunks
    # via build_vmi_histogram_from_checkpoint.

# ==============================================================================
# VMI HISTOGRAM (chunked from HDF5 checkpoint — memory-bounded)
# ==============================================================================

def build_vmi_histogram_from_checkpoint(
    checkpoint_path, img_shape,
    gmd_array=None, gmd_mean=None,
    gmd_weight_min=0.0, gmd_weight_max=0.0,
    chunksize=500_000,
):
    """Build 2D VMI histogram by reading events from HDF5 checkpoint in chunks.

    Eliminates the need to hold all detected events in RAM simultaneously.
    For each chunk:
      1. Read events from the checkpoint
      2. Apply GMD weighting (vectorised per-chunk)
      3. Accumulate into the 2D histogram
      4. Discard the chunk

    Peak memory ≈ chunksize × 10 columns × 8 bytes ≈ 40 MB at default chunksize,
    plus the accumulated histogram itself (~8 MB for 2048×2048 float64).

    Args:
        checkpoint_path: Path to vmi_results_raw.h5 written by run_batch_processing_picasso.
        img_shape: (height, width) of the raw camera frames.
        gmd_array: Preprocessed GMD array (NaNs filled with mean), or None.
                   When None all weights default to 1.0.
        gmd_mean: Scalar mean GMD value for normalisation (required if gmd_array
                  is not None).
        gmd_weight_min: Weights below this are zeroed (0 = no clamp).
        gmd_weight_max: Weights above this are zeroed (0 = no clamp).
        chunksize: Number of event rows to read per chunk.

    Returns:
        vmi_2d: 2D histogram array of shape (hist_ny, hist_nx).
        n_events: Total number of events processed.
        max_frame: Maximum global frame index that contained any detection.
    """
    print("=" * 80)
    print("VMI HISTOGRAM (chunked from checkpoint)")
    print("=" * 80)

    ny, nx = img_shape
    hist_nx = nx * HISTOGRAM_RESOLUTION_FACTOR
    hist_ny = ny * HISTOGRAM_RESOLUTION_FACTOR
    print(f"[Histogram] Resolution: {hist_nx}×{hist_ny}, "
          f"chunksize: {chunksize:,} events")

    vmi_2d = np.zeros((hist_ny, hist_nx), dtype=np.float64)
    n_events = 0
    max_frame = 0
    n_zeroed = 0
    use_gmd = gmd_array is not None and gmd_mean is not None

    # Pre-count total rows for an accurate progress bar.
    with h5py.File(checkpoint_path, "r") as hf:
        total_rows = hf["localizations/table"].shape[0]

    with tqdm(total=total_rows, desc="Building histogram",
              unit=" events", mininterval=1) as pbar:
        for chunk in pd.read_hdf(checkpoint_path, "localizations",
                                 chunksize=chunksize):
            x = chunk["x"].values * HISTOGRAM_RESOLUTION_FACTOR
            y = chunk["y"].values * HISTOGRAM_RESOLUTION_FACTOR

            if use_gmd:
                frame_idx = chunk["frame"].values.astype(np.int64)
                gmd_energy = gmd_array[frame_idx]
                weight = gmd_mean / gmd_energy
                if gmd_weight_max > 0:
                    weight[weight > gmd_weight_max] = 0.0
                if gmd_weight_min > 0:
                    weight[weight < gmd_weight_min] = 0.0
                if gmd_weight_max > 0 or gmd_weight_min > 0:
                    n_zeroed += int((weight == 0).sum())
                weights = weight
                # Log confirmation on the first chunk only
                if n_events == 0:
                    print(f"[Histogram] GMD weighting active: mean={gmd_mean:.3e}, "
                          f"weight range [{weight.min():.4f}, {weight.max():.4f}]")
            else:
                weights = None

            chunk_hist, _, _ = np.histogram2d(
                y, x,
                bins=[hist_ny, hist_nx],
                range=[[0, hist_ny], [0, hist_nx]],
                weights=weights,
            )
            vmi_2d += chunk_hist
            n_events += len(chunk)
            max_frame = max(max_frame, chunk["frame"].max())
            pbar.update(len(chunk))

    print(f"[Histogram] Total events: {n_events:,}")
    print(f"[Histogram] Total weighted counts: {vmi_2d.sum():.0f}")
    print(f"[Histogram] Max frame with detections: {max_frame}")

    if use_gmd and (gmd_weight_min > 0 or gmd_weight_max > 0):
        print(f"[Histogram] Weight filter [{gmd_weight_min}, {gmd_weight_max}]: "
              f"{n_zeroed:,}/{n_events:,} events zeroed")

    return vmi_2d, n_events, max_frame

# ==============================================================================
# ABEL TRANSFORM
# ==============================================================================

def center_and_rotate(vmi_2d, verbose=True):
    """Center the image and apply the configured Abel rotation."""
    if ABEL_CENTER_XY is None:
        row, col = brightest_pixel(vmi_2d)
        if verbose:
            print(f"[Abel] Brightest spot: row={row}, col={col}")
        vmi_2d = abel.tools.center.center_image(vmi_2d, (row, col), odd_size=True, square=True)
    else:
        col, row = ABEL_CENTER_XY
        height, width = vmi_2d.shape
        if not (0 <= col <= width - 1 and 0 <= row <= height - 1):
            raise ValueError(f"Abel center X={col:g}, Y={row:g} is outside the {width}×{height} histogram.")
        if verbose:
            print(f"[Abel] Fixed center: row={row:g}, col={col:g}")
        # Shift before cropping so the coordinates refer to the original histogram.
        centered = abel.tools.center.set_center(vmi_2d, origin=(row, col))
        half = (min(height, width) - 1) // 2
        cy, cx = height // 2, width // 2
        vmi_2d = centered[cy - half:cy + half + 1, cx - half:cx + half + 1]
    angle = ABEL_ROTATION_DEG % 360
    if angle % 90 == 0:
        vmi_2d = np.rot90(vmi_2d, int(angle // 90))
    else:
        from scipy.ndimage import rotate

        vmi_2d = rotate(vmi_2d, angle, reshape=False, order=1)
    if verbose:
        print(f"[Abel] Centered image. Configured rotation: {ABEL_ROTATION_DEG:g} deg CCW.")
    return vmi_2d

def fit_xe_energy_calibration(q, pes_px2):
    """Fit peak positions in pixel² and infer alpha/hv using Ek = hv - IP."""
    if not ENERGY_CALIBRATION.fit_xe_4d:
        return
    try:
        fit = fit_xe_4d(q, pes_px2, ENERGY_CALIBRATION.fit_min_px2,
                       ENERGY_CALIBRATION.fit_max_px2)
    except ValueError as exc:
        print(f"[Xe 4d fit] No calibration reported: {exc}")
        return
    print(f"[Xe 4d fit] Fitted centers: 4d3/2 = {fit.q_3_2:.3f} pixel^2; "
          f"4d5/2 = {fit.q_5_2:.3f} pixel^2")
    print("[Xe 4d fit] Ek = alpha*r^2 = hv - IP; "
          "IP(4d3/2) = 69.537 eV, IP(4d5/2) = 67.548 eV")
    print(f"[Xe 4d fit] alpha = {fit.alpha:.8g} +/- {fit.alpha_std:.2g} eV/pixel^2")
    print(f"[Xe 4d fit] hv = {fit.photon_energy_ev:.6f} +/- "
          f"{fit.photon_energy_std_ev:.2g} eV (formal fit errors only)")
    print("[Xe 4d fit] Assumes the selected two peaks are the Xe 4d doublet. "
          "The fitted alpha is advisory; the spectrum uses your input alpha.")


def perform_abel_transform(vmi_2d):
    """Perform inverse Abel transform to get 3D distribution, then the
    photoelectron energy spectrum with PyAbel's angular_integration_3D + toPES.

    PyAbel assumes the cylindrical symmetry axis (the laser polarization for
    VMI) is vertical. The image is centered on the selected origin and rotated
    by the user-specified angle before inversion.
    Energy calibration:
    E = alpha * r^2 (eV if alpha is supplied, otherwise pixel^2).
    Optionally fit the Xe 4d peaks before scaling. Outputs energy_spectrum.csv and
    returns (vmi_3d, energy, pes) for plot_final_summary.
    """

    if not abel_available:
        print("[Abel] Skipped (PyAbel not installed)")
        return None, None, None

    print("=" * 80)
    print("ABEL TRANSFORM")
    print("=" * 80)

    try:
        # Center and rotate before inversion.
        vmi_2d = center_and_rotate(vmi_2d)

        regularization = " (nonnegative)" if CLI_ARGS.daun_nonnegative else ""
        print(f"[Abel] Method: {ABEL_METHODS[CLI_ARGS.abel_method]}{regularization} inverse Abel transform")
        print(f"[Abel] Quadrants: {CLI_ARGS.quadrants}, symmetry: {CLI_ARGS.symmetry_axis}")
        tr = abel.Transform(
            vmi_2d,
            method=CLI_ARGS.abel_method,
            direction="inverse",
            transform_options=transform_options(CLI_ARGS.abel_method,
                                                daun_nonnegative=CLI_ARGS.daun_nonnegative),
            verbose=False,
            **CLI_ARGS.quadrant_options,
        )
        vmi_3d = tr.transform
        print(f"[Abel] Reconstructed 3D distribution: {vmi_3d.shape}")

        # --- Energy spectrum: PyAbel pipeline ---
        # 1) speed distribution dN/dr from the Abel-inverted image
        #    (image is centered on the origin, so the default center is used)
        r, speed = abel.tools.vmi.angular_integration_3D(vmi_3d)

        # keep only radii fully inside the image
        ny, nx = vmi_3d.shape
        r_max = min(ny, nx) / 2 - 1
        mask = (r > 0) & (r <= r_max)
        r_t = r[mask]
        speed_dr = speed[mask].copy()   # dN/dr for CSV/plots

        # 2) Build the reference (r², intensity) spectrum with factor 1.
        #    User calibration changes only x; preserve this reference intensity.
        q, pes_px2 = abel.tools.vmi.toPES(r_t, speed_dr.copy(), 1.0)
        fit_xe_energy_calibration(q, pes_px2)
        energy, pes = scale_spectrum(q, pes_px2, ENERGY_CALIBRATION.alpha)
        if ENERGY_CALIBRATION.alpha is None:
            print("[Spectrum] Uncalibrated: x = r^2 (pixel^2)")
        else:
            print(f"[Spectrum] E = alpha*r^2; input alpha = "
                  f"{ENERGY_CALIBRATION.alpha:.8g} eV/pixel^2; x in eV, original intensity retained")

        spectrum_path = os.path.join(OUTPUT_DIR, SPECTRUM_CSV)
        np.savetxt(spectrum_path,
                   np.column_stack([r_t, r_t**2, energy, speed_dr, pes]),
                   delimiter=",",
                   header="r_px,r2_px2,energy,dN_per_dr,intensity",
                   comments="")
        print(f"[Spectrum] Saved: {spectrum_path} ({len(r_t)} radial bins)")

        return vmi_3d, energy, pes
    except Exception as e:
        print(f"[Abel] Error: {e}")
        return None, None, None

# ==============================================================================
# SAVE RESULTS
# ==============================================================================

def save_results(vmi_2d, vmi_3d):
    """Save 2D histogram and optional Abel transform to disk.
    Raw detections are already saved as checkpoint (vmi_results_raw.h5)."""
    print("=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)

    vmi_2d_path = os.path.join(OUTPUT_DIR, RAW_IMAGE)
    np.save(vmi_2d_path, vmi_2d)
    print(f"[Save] 2D histogram: {vmi_2d_path}")

    if vmi_3d is not None:
        vmi_3d_path = os.path.join(OUTPUT_DIR, ABEL_IMAGE)
        np.save(vmi_3d_path, vmi_3d)
        print(f"[Save] Abel inverted: {vmi_3d_path}")

# ==============================================================================
# VISUALIZATION
# ==============================================================================

def plot_final_summary(vmi_2d, vmi_3d, n_events, n_frames, energy=None, pes=None):
    """Create final summary plot (scalar stats, no DataFrame needed)."""

    print("=" * 80)
    print("FINAL VISUALIZATION")
    print("=" * 80)

    fig = plt.figure(figsize=(12, 10), facecolor='white')
    fig.patch.set_facecolor('white')

    # log-scale 'hot' colormap shared by both 2D panels; zero/negative cells
    # are masked by LogNorm and render black to blend with the background
    cmap = plt.get_cmap('turbo').copy()
    cmap.set_bad('black')

    def _mesh_axes(ax, data, title):
        vmax = data.max()
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0
        # 1D edge arrays shifted by -0.5 so pixel centers land on integer indices
        im = ax.pcolormesh(np.arange(data.shape[1] + 1) - 0.5,
                           np.arange(data.shape[0] + 1) - 0.5,
                           data, cmap=cmap,
                           norm=LogNorm(vmin=vmax * 1e-4, vmax=vmax),
                           shading='auto')
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.grid(False)
        return im

    ax1 = plt.subplot(2, 2, 1)
    detector_settings = (
        {"backend": "hgcm", "hgcm_threshold": vmi_cfg["hgcm"]["hgcm_threshold"],
         "hgcm_overlap_area": vmi_cfg["hgcm"]["hgcm_overlap_area"],
         "hgcm_central_recovery": vmi_cfg["hgcm"]["hgcm_central_recovery"]}
        if USE_HGCM else {"box_size": BOX_SIZE, "min_net_gradient": MIN_NET_GRADIENT, **_recovery_metadata()}
    )
    save_plot_data(os.path.join(OUTPUT_DIR, SUMMARY_DATA), {
        "n_events": int(n_events), "n_frames": int(n_frames),
        **detector_settings,
        "dark_subtraction": ENABLE_DARK_SUBTRACTION, "flat_field": ENABLE_FLAT_FIELD,
        "circular_mask": ENABLE_CIRCULAR_MASK, "alpha": ENERGY_CALIBRATION.alpha,
        "x_min": SPECTRUM_X_MIN, "x_max": SPECTRUM_X_MAX,
        "y_min": SPECTRUM_Y_MIN, "y_max": SPECTRUM_Y_MAX,
    }, raw=vmi_2d, abel=vmi_3d if vmi_3d is not None else np.empty((0, 0)),
        energy=energy if energy is not None else np.array([]),
        intensity=pes if pes is not None else np.array([]))
    im1 = _mesh_axes(ax1, vmi_2d, f"2D VMI Image (Raw, log)\n{n_events} events")
    plt.colorbar(im1, ax=ax1, label='Counts')

    ax2 = plt.subplot(2, 2, 2)
    if vmi_3d is not None:
        im2 = _mesh_axes(ax2, vmi_3d, "3D VMI (Abel Inverted, log)")
        plt.colorbar(im2, ax=ax2, label='Counts')
    else:
        ax2.text(0.5, 0.5, "Abel transform\nnot available",
                ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title("3D VMI (Abel Inverted)", fontsize=12, fontweight='bold')

    ax3 = plt.subplot(2, 2, 3)
    if energy is not None and pes is not None:
        pos = pes > 0
        ax3.plot(energy[pos], pes[pos], 'r-', lw=0.8)
        #ax3.set_yscale('log')
        x_lo = SPECTRUM_X_MIN if SPECTRUM_X_MIN >= 0 else 0.0
        x_hi = SPECTRUM_X_MAX if SPECTRUM_X_MAX > 0 else float(energy.max())
        ax3.set_xlim(x_lo, x_hi)
        y_lo = SPECTRUM_Y_MIN if SPECTRUM_Y_MIN >= 0 else 0.0
        y_hi = SPECTRUM_Y_MAX if SPECTRUM_Y_MAX > 0 else None
        ax3.set_ylim(y_lo, y_hi)
    else:
        ax3.text(0.5, 0.5, "Energy spectrum\nnot available",
                ha='center', va='center', transform=ax3.transAxes)
    ax3.set_title("Photoelectron Spectrum", fontsize=12, fontweight='bold')
    calibrated = ENERGY_CALIBRATION.alpha is not None
    ax3.set_xlabel("Kinetic energy (eV)" if calibrated else "Squared radius (pixel²)")
    ax3.set_ylabel("Intensity (arb. units)")

    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')

    ev_per_frame = n_events / max(n_frames, 1)
    name = "HGCM" if USE_HGCM else PICASSO_LABEL
    detector_text = (
        f"HGCM threshold: {vmi_cfg['hgcm']['hgcm_threshold']:g} ADU\n"
        f"    Overlap area: {vmi_cfg['hgcm']['hgcm_overlap_area']} pixels"
        if USE_HGCM else f"Box size: {BOX_SIZE} pixels\n    Min Net Gradient: {MIN_NET_GRADIENT}"
    )
    summary_text = f"""{name} ANALYSIS COMPLETE (V5 CHUNKED)

Input:
    Frames: {n_frames}
    Resolution: {vmi_2d.shape[1]}×{vmi_2d.shape[0]}

Detection:
    Total events: {n_events:,}
    Events/frame: {ev_per_frame:.1f}

Parameters:
    {detector_text}

Corrections:
    Dark frame: {'✓' if ENABLE_DARK_SUBTRACTION else '✗'}
    Flat field: {'✓' if ENABLE_FLAT_FIELD else '✗'}
    Circular mask: {'✓' if ENABLE_CIRCULAR_MASK else '✗'}

Output:
    VMI histogram: {vmi_2d.shape[1]}×{vmi_2d.shape[0]}
    Abel transform: {'✓' if vmi_3d is not None else '✗'}
    Energy spectrum: {'✓' if pes is not None else '✗'}
"""

    ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace')

    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, SUMMARY_PNG)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[Plot] Saved: {output_path}")
    plt.show()
    plt.close()

# ==============================================================================
# TUNING MODE (single frame -- unchanged from V3)
# ==============================================================================

def run_tuning_check(frame_info, dark_frame, flat_field_normalized):
    """Run detection on one frame (from HDF5) to tune parameters"""
    if not frame_info:
        raise ValueError("No HDF5 frames are available for the tuning check.")

    print("=" * 80)
    print("TUNING CHECK")
    print("=" * 80)

    if TUNING_FRAME_INDEX is None:
        test_global_idx = randrange(len(frame_info))
        print("[Tuning] Selected a random frame.")
    else:
        test_global_idx = min(int(TUNING_FRAME_INDEX), len(frame_info) - 1)
    h5_path, frame_in_h5 = frame_info[test_global_idx]

    print(f"[Tuning] Global frame index: {test_global_idx}")
    print(f"[Tuning] HDF5 file: {os.path.basename(h5_path)}")
    print(f"[Tuning] Frame within file: {frame_in_h5}")

    with h5py.File(h5_path, 'r') as hf:
        test_frame = hf[H5_DATASET][frame_in_h5]

    if USE_HGCM:
        export_hgcm_tuning(test_frame, test_global_idx, dark_frame)
        return

    # Apply corrections
    if dark_frame is not None:
        corrected = test_frame.astype(np.float64) - dark_frame
    else:
        corrected = test_frame.astype(np.float64)
        if ENABLE_MEDIAN_SUBTRACTION:
            mean_bkg, median_bkg, std_bkg = sigma_clipped_stats(corrected, sigma=3.0)
            corrected -= median_bkg
            print(f"[Tuning] Per-frame background: mean={mean_bkg:.1f}, "
                  f"median={median_bkg:.1f}, std={std_bkg:.1f}")

    if flat_field_normalized is not None:
        corrected = corrected / flat_field_normalized

    # Single-frame Picasso call (float64 — no clamp, no uint16 round-trip)
    fit_options = {"strict": True} if RECOVER_CENTER else {}
    locs = _run_picasso_batch(
        corrected[np.newaxis, :, :], BOX_SIZE, MIN_NET_GRADIENT, **fit_options
    )

    print(f"[Tuning] Box size: {BOX_SIZE} pixels")
    print(f"[Tuning] Min Net Gradient: {MIN_NET_GRADIENT}")
    print(f"[Tuning] Detected {len(locs) if locs is not None else 0} events")

    if locs is not None and len(locs) > 0:
        print(f"[Tuning] Photon range: {locs['photons'].min():.0f} - {locs['photons'].max():.0f}")
        print(f"[Tuning] Net Gradient range: {locs['net_gradient'].min():.0f} - {locs['net_gradient'].max():.0f}")
        if 'iterations' in locs.columns:
            it = locs['iterations']
            print(f"[Tuning] Iterations: median={it.median():.0f}  max={it.max():.0f}  "
                  f"lt10={((it <= 10).mean()*100):.0f}%  lt50={((it <= 50).mean()*100):.0f}%")

    # Save the corrected frame and localization diagnostics for an interactive
    # GUI figure without importing the analysis script into the web process.
    columns = {}
    for column in ("x", "y", "photons", "net_gradient", "lpx", "lpy"):
        columns[column] = (locs[column].to_numpy() if locs is not None and column in locs
                           else np.array([]))
    save_plot_data(os.path.join(OUTPUT_DIR, TUNING_DATA), {
        "frame_index": int(test_global_idx), "n_events": len(locs) if locs is not None else 0,
        "min_net_gradient": MIN_NET_GRADIENT, "fitting_method": FITTING_METHOD,
        "bins_photons": TUNING_BINS_PHOTONS, "bins_net_gradient": TUNING_BINS_NET_GRADIENT,
        "bins_precision": TUNING_BINS_PRECISION,
        **_recovery_metadata(),
    }, frame=corrected, **columns)

    # Visualization
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    ax1 = axes[0]
    ax1.imshow(corrected, cmap='gray', origin='lower', interpolation='none',
               vmin=0, vmax=np.percentile(corrected, 99.9))
    ax1.grid(False)
    if locs is not None and len(locs) > 0:
        ax1.plot(locs['x'], locs['y'], 'ro', markersize=10, fillstyle='none',
                markeredgewidth=0.8)
    ax1.set_title(f"Tuning Check: {len(locs) if locs is not None else 0} events\n{PICASSO_LABEL}",
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel("X (pixels)")
    ax1.set_ylabel("Y (pixels)")

    ax2 = axes[1]
    if locs is not None and len(locs) > 0:
        ax2.hist(locs['photons'], bins=TUNING_BINS_PHOTONS, alpha=0.7, edgecolor='black')
        ax2.axvline(np.median(locs['photons']), color='red', linestyle='--',
                   label=f"Median = {np.median(locs['photons']):.0f}")
    ax2.set_title("Photon Distribution")
    ax2.set_xlabel("Photons (integrated intensity)")
    ax2.set_ylabel("Count")
    ax2.legend()

    ax3 = axes[2]
    if locs is not None and len(locs) > 0:
        gradient = locs['net_gradient'].to_numpy()
        ax3.hist(gradient[np.isfinite(gradient)], bins=TUNING_BINS_NET_GRADIENT,
                 alpha=0.7, edgecolor='black', color='green')
        ax3.axvline(MIN_NET_GRADIENT, color='red', linestyle='--',
                   label=f"Threshold = {MIN_NET_GRADIENT}")
    ax3.set_title("Standard PicassoSR net gradient" if RECOVER_CENTER else
                  "Net Gradient Distribution\n(Pile-up Detection)")
    ax3.set_xlabel("Net Gradient")
    ax3.set_ylabel("Count")
    ax3.legend()

    ax4 = axes[3]
    if locs is not None and len(locs) > 0:
        precision = (locs['lpx'] + locs['lpy']) / 2.0
        precision_valid = precision[np.isfinite(precision)]
        if len(precision_valid) > 0:
            ax4.hist(precision_valid, bins=TUNING_BINS_PRECISION, alpha=0.7, edgecolor='black', color='orange')
            ax4.axvline(np.median(precision_valid), color='red', linestyle='--',
                       label=f"Median = {np.median(precision_valid):.3f} px")
            ax4.legend()
    ax4.set_title("Localization Precision\n(MLE uncertainty)")
    ax4.set_xlabel("Precision (pixels)")
    ax4.set_ylabel("Count")

    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, TUNING_PNG)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[Tuning] Saved: {output_path}")
    plt.show()
    plt.close()

# ==============================================================================
# MAIN
# ==============================================================================

def export_hgcm_tuning(frame, frame_index, dark_frame):
    with open_worker(vmi_cfg, frame.shape, dark_frame, ENABLE_MEDIAN_SUBTRACTION, OUTPUT_DIR) as worker:
        background, hits = worker.detect(frame)
    corrected = frame.astype(np.float64) - (dark_frame if dark_frame is not None else background)
    x, y, weight, area, method = hits.T
    save_plot_data(Path(OUTPUT_DIR) / TUNING_DATA, {
        "backend": "hgcm", "frame_index": frame_index, "n_events": len(hits), "bins": TUNING_BINS_PHOTONS,
        "hgcm_central_recovery": vmi_cfg["hgcm"]["hgcm_central_recovery"],
    }, frame=corrected, x=x, y=y, hgcm_weight_adu=weight, hgcm_group_area=area, hgcm_method=method.astype(np.uint8))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    axes[0].imshow(corrected, cmap="gray")
    axes[0].scatter(x, y, facecolors="none", edgecolors="red")
    axes[0].set_title(f"Corrected frame · {len(hits)} detections")
    for ax, values, label in zip(axes[1:], (weight, area), ("HGCM detection weight (ADU)", "Group area (pixels)"),
                                 strict=True):
        ax.hist(values, bins=TUNING_BINS_PHOTONS)
        ax.set(xlabel=label, ylabel="Count")
    fig.savefig(Path(OUTPUT_DIR) / TUNING_PNG, dpi=150)
    plt.close(fig)
    print(f"[Tuning] Detected {len(hits)} HGCM events")


def main():
    print("=" * 80)
    print("VMI PHOTOELECTRON ANALYSIS - HGCM BATCH (HDF5 Input)" if USE_HGCM
          else "VMI PHOTOELECTRON ANALYSIS - PICASSO V4 BATCH (HDF5 Input)")
    print("=" * 80)
    print(f"[Config] Inputs: {CLI_ARGS.config or 'CLI arguments / built-in defaults'}")
    print(f"[Config] HDF5 dir: {H5_DIR}")
    print(f"[Config] HDF5 dataset: {H5_DATASET}")
    print(f"[Config] GMD map: {GMD_MAP_PATH}")
    print(f"[Config] Output dir: {OUTPUT_DIR}")
    if USE_HGCM:
        print(f"[Config] HGCM threshold: {vmi_cfg['hgcm']['hgcm_threshold']:g} ADU "
              f"({vmi_cfg['hgcm']['hgcm_overlap_method']})")
        if vmi_cfg["hgcm"]["hgcm_central_recovery"]:
            print("[Config] HGCM central flash recovery enabled")
    else:
        print(f"[Config] {PICASSO_LABEL} · BOX_SIZE={BOX_SIZE}, MIN_NET_GRADIENT={MIN_NET_GRADIENT}")
    print(f"[Config] Dark subtraction: {'ON' if ENABLE_DARK_SUBTRACTION else 'OFF'}")
    print(f"[Config] GMD weighting: {'ON' if ENABLE_GMD_WEIGHTING else 'OFF'}")
    print(f"[Config] Parallel: {'ON' if ENABLE_PARALLEL else 'OFF'} ({NUM_CORES} cores)")
    print(f"[Config] Tuning mode: {'ON' if TUNING_ONLY else 'OFF'}")
    if not USE_HGCM:
        print(f"[Config] Batch mode: ON  Fitting method: {FITTING_METHOD}")
    print("=" * 80)

    dark_frame = load_dark_frame() if ENABLE_DARK_SUBTRACTION else None
    h5_files, frame_info, img_shape, n_total_frames = load_frames_and_metadata()
    if RECOVER_CENTER:
        try:
            CentralRecovery(vmi_cfg["picasso_recovery"], img_shape)
        except ValueError as exc:
            raise SystemExit(f"[Central flash recovery] {exc}") from exc
    if dark_frame is not None and dark_frame.shape != img_shape:
        raise SystemExit(f"[Dark] Dark frame shape {dark_frame.shape} does not match camera frame shape {img_shape}.")
    create_output_dir()

    background_mode = _background_mode(dark_frame)
    print(f"[Config] Background subtraction: {background_mode}")

    flat_field_normalized = load_flat_field()

    # Tuning mode
    if TUNING_ONLY:
        run_tuning_check(frame_info, dark_frame, flat_field_normalized)
        print("\n" + "=" * 80)
        print("TUNING MODE - Batch processing skipped")
        print("=" * 80)
        print("\nAdjust parameters and re-run until satisfied, then set TUNING_ONLY = False")
        return

    # ========================================================================
    # BATCH PROCESSING or RESUME FROM CHECKPOINT
    # ========================================================================
    # run_batch_processing_picasso streams per-file results directly to
    # CHECKPOINT_FILE (never accumulates a list of DataFrames in RAM).
    checkpoint_path = Path(OUTPUT_DIR) / CHECKPOINT_FILE
    hgcm_digests = ()
    recovery_digest = None
    camera_digest = None
    picasso_inputs = dict(background=background_mode, dark_file=DARK_FILE if dark_frame is not None else None,
                          flat_file=FLAT_FIELD_FILE if flat_field_normalized is not None else None)
    if USE_HGCM:
        hgcm_digests = checkpoint_digests(
            vmi_cfg, h5_files, background_mode, DARK_FILE if dark_frame is not None else None,
        )
    elif RECOVER_CENTER:
        recovery_digest = localization_signature(h5_files, vmi_cfg, **picasso_inputs)
    else:
        camera_digest = camera_input_signature(h5_files, H5_DATASET)
    if CLI_ARGS.checkpoint_cache is not None:
        if USE_HGCM:
            candidates = [CLI_ARGS.checkpoint_cache / digest[:16] / CHECKPOINT_FILE for digest in hgcm_digests]
            checkpoint_path = next((path for path in candidates if os.path.lexists(path)), candidates[0])
        else:
            checkpoint_path = cached_checkpoint(
                CLI_ARGS.checkpoint_cache, CHECKPOINT_FILE, h5_files, vmi_cfg, **picasso_inputs,
            )
        print(f"[Checkpoint] {checkpoint_path}")
    total_frames = min(FRAME_LIMIT, n_total_frames) if FRAME_LIMIT else n_total_frames
    if not total_frames:
        raise SystemExit("[Error] No camera frames found.")
    if FRAME_LIMIT:
        print(f"[Batch] Using the first {total_frames} of {n_total_frames} frames "
              f"(requested {FRAME_LIMIT})")
    if CLI_ARGS.require_new_checkpoint and os.path.lexists(checkpoint_path):
        raise SystemExit(f"[Error] {checkpoint_path} already exists. Choose a new checkpoint filename "
                         "or explicitly request reuse.")
    if os.path.exists(checkpoint_path):
        with h5py.File(checkpoint_path, "r") as checkpoint:
            saved_backend = checkpoint.attrs.get("detection_backend", "picasso")
            saved_signature = checkpoint.attrs.get("hgcm_signature")
            if isinstance(saved_backend, bytes):
                saved_backend = saved_backend.decode("utf-8")
            if isinstance(saved_signature, bytes):
                saved_signature = saved_signature.decode("utf-8")
            if saved_backend != vmi_cfg["backend"]:
                raise SystemExit(f"[Error] {checkpoint_path} belongs to {saved_backend}. Choose a different checkpoint.")
            if USE_HGCM and (not isinstance(saved_signature, str) or saved_signature not in hgcm_digests):
                raise SystemExit(f"[Error] HGCM settings or inputs changed for {checkpoint_path}. "
                                 "Choose a new checkpoint or clear the current checkpoint.")
            saved_recovery = checkpoint.attrs.get("picasso_signature")
            if isinstance(saved_recovery, bytes):
                saved_recovery = saved_recovery.decode("utf-8")
            if not USE_HGCM and saved_recovery != recovery_digest:
                raise SystemExit(f"[Error] PicassoSR mode, settings, or inputs changed for {checkpoint_path}. "
                                 "Choose a new checkpoint filename.")
            if camera_digest is not None:
                saved_camera = checkpoint.attrs.get("camera_input_signature")
                if isinstance(saved_camera, bytes):
                    saved_camera = saved_camera.decode("ascii", errors="replace")
                if saved_camera is None:
                    verified = matches_source_frames(checkpoint, frame_info, H5_DATASET)
                else:
                    verified = isinstance(saved_camera, str) and saved_camera == camera_digest
                if not verified:
                    raise SystemExit(f"[Error] Cannot verify that {checkpoint_path} matches the selected camera files "
                                     "and frames. Choose a new checkpoint filename.")
            saved_limit = checkpoint.attrs.get("frame_limit", 0)
            saved_frames = checkpoint.attrs.get("limited_frames_attempted",
                                                checkpoint.attrs.get("limited_frames_processed"))
            saved_background = checkpoint.attrs.get("background_subtraction")
        if isinstance(saved_background, bytes):
            saved_background = saved_background.decode("utf-8")
        if saved_background != background_mode and (saved_background is not None or background_mode == "none"):
            raise SystemExit(f"[Error] {checkpoint_path} does not match background subtraction mode "
                             f"'{background_mode}'. Choose a different checkpoint filename or clear the existing checkpoint.")
        if saved_limit != FRAME_LIMIT or (FRAME_LIMIT and saved_frames != total_frames):
            raise SystemExit(f"[Error] {checkpoint_path} does not contain a complete checkpoint "
                             f"for frame limit {FRAME_LIMIT}. Choose a different checkpoint "
                             "filename or clear the existing checkpoint.")
        print(f"\n[Resume] Found checkpoint: {checkpoint_path}")
    else:
        run_batch_processing_picasso(frame_info, total_frames, dark_frame,
                                     flat_field_normalized, checkpoint_path,
                                     hgcm_signature=hgcm_digests[0] if USE_HGCM else None,
                                     recovery_signature=recovery_digest,
                                     camera_signature=camera_digest,
                                     img_shape=img_shape)
    with h5py.File(checkpoint_path, "r") as checkpoint:
        if ROSTER in checkpoint and not np.any(checkpoint[f"{ROSTER}/status"][:] == PROCESSED):
            raise SystemExit("[Error] No camera frames were successfully processed.")
    if CLI_ARGS.checkpoint_only:
        with (Path(OUTPUT_DIR) / "checkpoint.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(path=str(checkpoint_path.resolve()), camera_shape=img_shape,
                           acquisition_frames=n_total_frames,
                           **({} if USE_HGCM else _recovery_metadata())), stream)
        return
    # The checkpoint exists on disk — downstream steps read it in chunks.

    # ========================================================================
    # GMD PREPARATION  (preprocess the small GMD array — ~2 MB — only once)
    # ========================================================================
    gmd_array = None   # passed to chunked histogram builder
    gmd_mean = None

    if ENABLE_GMD_WEIGHTING:
        print(f"\n{'=' * 80}")
        print("GMD NORMALIZATION")
        print(f"{'=' * 80}")
        print("[GMD] Loading frame-to-GMD map...")
        gmd_raw = load_gmd_map(GMD_MAP_PATH)

        if gmd_raw is not None:
            valid_mask = np.isfinite(gmd_raw)
            n_valid = valid_mask.sum()
            n_total_gmd = len(gmd_raw)
            print(f"[GMD] Valid GMD values: {n_valid}/{n_total_gmd} frames")
            gmd_mean = gmd_raw[valid_mask].mean()
            gmd_array = np.where(np.isnan(gmd_raw), gmd_mean, gmd_raw)
            print(f"[GMD] Mean: {gmd_mean:.3e}")
        else:
            print(f"[GMD] WARNING: Cannot load GMD map — all weights = 1.0")
    else:
        print(f"\n{'=' * 80}")
        print("GMD NORMALIZATION")
        print(f"{'=' * 80}")
        print("[GMD] Weighting DISABLED — all weights = 1.0")

    # ========================================================================
    # VMI HISTOGRAM  (built from HDF5 checkpoint in chunks — memory bounded)
    # ========================================================================
    vmi_2d, n_events, max_frame = build_vmi_histogram_from_checkpoint(
        checkpoint_path, img_shape,
        gmd_array=gmd_array,
        gmd_mean=gmd_mean,
        gmd_weight_min=GMD_WEIGHT_MIN,
        gmd_weight_max=GMD_WEIGHT_MAX,
    )

    # Abel transform
    vmi_3d, energy, pes = perform_abel_transform(vmi_2d) if n_events else (None, None, None)

    # Save results
    save_results(vmi_2d, vmi_3d)

    # Visualization (scalar stats — no full DataFrame needed)
    plot_final_summary(vmi_2d, vmi_3d, n_events, total_frames, energy, pes)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
