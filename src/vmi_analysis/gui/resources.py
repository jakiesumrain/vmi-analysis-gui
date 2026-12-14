"""File and shared-resource reservations for submitted command snapshots."""

from dataclasses import dataclass
import os
from pathlib import Path

from vmi_analysis.centroiding.binning_options import (
    DEFAULT_THRESHOLDS, DEFAULT_WEIGHT_MODE, DEFAULT_WEIGHT_POWER, binning_artifact_names, parse_thresholds,
    weight_suffix,
)
from vmi_analysis.centroiding.options import RECOVERY_OUTPUT_SUBDIR
from vmi_analysis.centroiding.plot_data import (ABEL_IMAGE, RAW_IMAGE, SPECTRUM_CSV, SUMMARY_DATA,
                                                SUMMARY_PNG, TUNING_DATA, TUNING_PNG)
from vmi_analysis.ion_acquisition import collection_reads, manifest_path
from .shared import centroid_dir, circularization_dir


def canonical_path(value, cwd=None):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(cwd or Path.cwd()) / path
    return Path(os.path.normcase(str(path.resolve())))


def overlaps(first, second):
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _file_identity(path):
    try:
        info = path.stat()
    except OSError:
        return None
    if info.st_ino:
        return info.st_dev, info.st_ino
    return None


def _conflicting_path(writes, targets):
    if not writes or not targets:
        return None
    for write in writes:
        for path in targets:
            if overlaps(write, path):
                return path
    # Canonical paths resolve symlinks. Hard links can still give one file two paths.
    identities = {identity for path in writes if (identity := _file_identity(path)) is not None}
    if identities:
        return next((path for path in targets if _file_identity(path) in identities), None)
    return None


@dataclass(frozen=True)
class Access:
    reads: frozenset[Path] = frozenset()
    writes: frozenset[Path] = frozenset()
    exclusive: frozenset[str] = frozenset()

    def union(self, other):
        return Access(self.reads | other.reads, self.writes | other.writes,
                      self.exclusive | other.exclusive)

    def conflict(self, other):
        shared = self.exclusive & other.exclusive
        if shared:
            return sorted(shared)[0]
        path = (_conflicting_path(self.writes, other.reads | other.writes)
                or _conflicting_path(other.writes, self.reads))
        return str(path) if path is not None else None


def command_access(cmd, cwd=None, *, prior_outputs=()):
    """Declare actual GUI command inputs/outputs without importing analysis scripts.

    Reserve individual files when their names are known at submission.
    A pipeline reserves the union for its entire run, including future stages.
    """
    if not cmd or len(cmd) < 3 or cmd[1] != "-m":
        return Access()
    module = cmd[2]
    args = [str(arg) for arg in cmd[3:]]

    def values(flag):
        for index, arg in enumerate(args):
            if arg == flag:
                yield args[index + 1]
            elif arg.startswith(flag + "="):
                yield arg.split("=", 1)[1]

    def value(flag, default=""):
        return next(values(flag), default)

    reads, writes = set(), set()

    def read(path, base=cwd):
        if path:
            reads.add(canonical_path(path, base))

    def write(path):
        if path:
            writes.add(canonical_path(path, cwd))

    def read_collection(path):
        read(path)
        if path:
            candidate = canonical_path(path, cwd)
            if candidate.suffix.lower() == ".json" and candidate not in prior_outputs:
                for item in collection_reads(candidate):
                    read(item)

    if module == "vmi_analysis.gmd.build_gmd_map":
        read(value("--h5-dir")); read(value("--gmd-path"))
        write(value("--output-path", "gmd_map_all.txt"))
    elif module == "vmi_analysis.imaging.h5_play_frames_movie":
        read(value("--h5-dir")); read(value("--dark-path"))
        write(value("--dump-frames"))
        if "--no-save-movie" not in args:
            name = Path(value("--h5-dir")).name
            directory = Path(value("--movie-dir") or cwd or Path.cwd())
            write(directory / (name + value("--movie-ext", ".mp4")))
            write(directory / (name + ".gif"))  # ffmpeg fallback
    elif module == "vmi_analysis.imaging.h5_accumulate_fast_gmd":
        read(value("--h5-dir")); read(value("--dark-path"))
        if "--enable-gmd" in args:
            read(value("--gmd-map-path"))
        output = value("--output-path", "accumulated_result.txt")
        if output:
            write(output); write(Path(output).with_suffix(".png"))
        write(value("--live-path"))
    elif module == "vmi_analysis.centroiding.compute_dark":
        read(value("--dark-dir"))
        directory = Path(value("--output-dir", str(centroid_dir())))
        method = value("--method", "median")
        write(directory / f"dark_{method}.npy")
        write(directory / f"dark_{method}_info.txt")
    elif module == "vmi_analysis.centroiding.process_andor_vmi_PICASSO_v5_h5_batch":
        read(value("--h5-dir"))
        recovery = value("--picasso-mode") == "central_recovery" and value("--backend") != "hgcm"
        if recovery:
            # The bundled default is part of the installed, read-only runtime.
            read(value("--recovery-profile"))
        if value("--backend") == "hgcm":
            read(value("--hgcm-repo"))
            if value("--hgcm-overlap-method", "profile") == "profile":
                profile = value("--hgcm-profile")
                # The bundled default is part of the installed, read-only runtime.
                read(profile)
        if "--dark-subtraction" in args:
            read(value("--dark-file"), centroid_dir())
        if "--flat-field" in args:
            read(value("--flat-field-file"))
        directory = Path(value("--output-dir", "vmi_output"))
        if recovery and ("--checkpoint-only" not in args or "--tuning-only" in args):
            directory /= RECOVERY_OUTPUT_SUBDIR
        if "--tuning-only" in args:
            write(directory / TUNING_DATA)
            write(directory / TUNING_PNG)
        else:
            # The cache subdirectory is selected at runtime from the input fingerprint.
            write(value("--checkpoint-cache") or directory / value("--checkpoint-file", "vmi_results_raw.h5"))
            if "--checkpoint-only" in args:
                write(directory / "checkpoint.json")
            else:
                if "--gmd-weighting" in args:
                    read(value("--gmd-map-path"))
                for filename in (RAW_IMAGE, SUMMARY_DATA, SUMMARY_PNG):
                    write(directory / filename)
                if "--no-abel" not in args:
                    write(directory / ABEL_IMAGE)
                    write(directory / SPECTRUM_CSV)
    elif module == "vmi_analysis.centroiding.vmi_histogram_gmd_bins":
        read(value("--checkpoint-path")); read(value("--gmd-map-path"))
        directory = Path(value("--output-dir", "vmi_output"))
        thresholds = parse_thresholds(value("--thresholds", DEFAULT_THRESHOLDS))
        suffix = weight_suffix(value("--weight-mode", DEFAULT_WEIGHT_MODE),
                               float(value("--weight-power", DEFAULT_WEIGHT_POWER)))
        for filename in binning_artifact_names(thresholds, suffix).values():
            write(directory / filename)
    elif module == "vmi_analysis.circularization.circularization":
        if value("--coordinate-correction", "circularize") == "circularize":
            read(value("--extracted", "extracted.txt"))
        if value("--checkpoint"):
            read(value("--checkpoint"))
            if value("--coordinate-correction", "circularize") == "circularize":
                read(value("--reassign-file"))
            write(value("--corrected-checkpoint"))
            write(value("--counts-output"))
            write(value("--polar-preview"))
        elif "--summary-only" not in args:
            read(value("--input", "image.txt"))
            reassignment = value("--reassign-file")
            read(reassignment)
            write(value("--output", "image_circularized.txt"))
            write(value("--polar-preview"))
            plot_dir = Path(value("--plot-dir", "trig_fit_plots"))
            if "--no-plots" not in args:
                write(plot_dir)
            elif reassignment:
                write(plot_dir / "reassignment_map.png")
    elif module == "vmi_analysis.circularization.process_gmd_bins":
        read(value("--bin-dir", str(centroid_dir() / "vmi_analysis_output_xe_j_100_sig")))
        for filename in ("extracted-FOC100eV-20260710.txt", "reassignment-FOC100eV-20260710.txt"):
            read(circularization_dir() / filename)
        name = ("gmd_bins_results" + value("--weight-suffix", "_w-gmd_norm")
                + "_pyabel_" + value("--pyabel-method", "daun"))
        write(value("--output-dir", str(circularization_dir() / name)))
    elif module == "vmi_analysis.ion_luna":
        read_collection(value("--input"))
        read(value("--timewalk-file"))
        write(value("--output"))
        write(value("--metadata-output"))
        if "--split-acquisitions" in args or value("--input").lower().endswith(".json"):
            output = canonical_path(value("--output"), cwd)
            write(manifest_path(output))
            write(output.parent / (output.stem + "_segments"))
    elif module in ("vmi_analysis.ion_pipeline", "vmi_analysis.ion_delay_scan"):
        read(value("--input"))
        output = value("--output-dir")
        if output and module == "vmi_analysis.ion_delay_scan" and "--reuse-saved" in args:
            write(canonical_path(output, cwd).parent)
        else:
            write(output)
    elif module == "vmi_analysis.ion_verification":
        read(value("--input"))
        write(value("--output"))
    elif module == "vmi_analysis.ion_momenta":
        read_collection(value("--input"))
        write(value("--output"))
    elif module in ("vmi_analysis.shot_covariance", "vmi_analysis.tof_energy_covariance"):
        if len(args) >= 3 and args[0] in ("position", "recalculate"):
            read(args[1])
            read(value("--camera-dir"))
            read(value("--checkpoint-cache"))
            read(value("--managed-pbasex"))
            write(args[2])
    elif module == "vmi_analysis.ion_gated_electron_spectra":
        for flag in ("--archive", "--read-file"):
            for path in values(flag):
                read(path)
        read(value("--managed-pbasex"))
        write(value("--output-dir"))
    elif module == "vmi_analysis.delay_feature_covariance":
        for run in values("--run") if not value("--archive-groups") else ():
            read(run)
        write(value("--output-dir"))
    elif module == "vmi_analysis.shot_pairing":
        read(value("--ion-dir"))
        read(value("--electron-dir"))
        write(value("--output-dir"))
        write(value("--report-output"))
    elif module == "vmi_analysis.gmd2_shot_counts":
        read(value("--pairing"))
        read_collection(value("--ion-dump"))
        read(value("--ion-metadata"))
        read(value("--electron-checkpoint"))
        write(value("--output-dir"))
    elif module == "vmi_analysis.ion_tof":
        read_collection(value("--input"))
        read_collection(value("--metadata"))
        read(value("--tof-result"))
        read(value("--filtered-result"))
        write(value("--output"))
    return Access(frozenset(reads), frozenset(writes))


def job_access(job):
    panel = f"panel:{job.owner}:{job.name}" if job.owner else f"panel:{job.name}"
    access = Access(frozenset(canonical_path(p, job.cwd) for p in job.reads),
                    frozenset(canonical_path(p, job.cwd) for p in job.writes),
                    frozenset([*job.exclusive, panel]))
    if job.stages is None:
        return access.union(command_access(job.cmd, job.cwd))
    for stage in job.stages:
        access = access.union(command_access(stage.cmd, stage.cwd, prior_outputs=access.writes))
        access = access.union(Access(writes=frozenset(canonical_path(p, stage.cwd) for p in stage.outputs)))
    return access
