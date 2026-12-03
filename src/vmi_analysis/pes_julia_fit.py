"""Fit a saved pBASEX spectrum and write peak records with FWHM windows."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from .paths import validate_distinct_output
from .pes import BASELINE_PARAMETERS, PeakGuess, fit_peaks, same_peak_window
from .pes_julia import normalize_quadrants

FIT_SCHEMA = "vmi-pbasex-peak-fit/1"
ARCHIVE_SCHEMA = "vmi-pbasex-fit-archive/1"
PROFILES = ("Gaussian", "Voigt")


def load_spectrum(path):
    columns = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["kind"] == "native":
                columns.setdefault(int(row["order"]), []).append(
                    (float(row["coordinate"]), float(row["value"])))
    isotropic = np.asarray(columns.pop(0, ()), dtype=float)
    if (isotropic.ndim != 2 or len(isotropic) < 2 or not np.isfinite(isotropic).all()
            or not np.all(np.diff(isotropic[:, 0]) > 0)):
        raise ValueError("The pBASEX run has no usable native spectrum.")
    coordinate, intensity = isotropic.T
    beta = {}
    for order, values in columns.items():
        angular = np.asarray(values)
        if not np.array_equal(angular[:, 0], coordinate):
            raise ValueError("The spectrum and β coordinates do not match.")
        beta[order] = angular[:, 1]
    return coordinate, intensity, beta


def fit_settings(region, peaks, baseline, *, auto_profile="Gaussian"):
    if not isinstance(region, (tuple, list)) or len(region) != 2 or None in region:
        raise ValueError("Select a fit range or enter both endpoints.")
    if any(type(value) not in (float, int) or not np.isfinite(value) for value in region) or region[0] >= region[1]:
        raise ValueError("Enter an increasing, finite fit range.")
    if not isinstance(baseline, str) or baseline not in BASELINE_PARAMETERS:
        raise ValueError("Choose None, Constant, or Linear for the baseline.")
    if auto_profile not in PROFILES:
        raise ValueError("Choose a valid peak profile.")
    if not isinstance(peaks, (tuple, list)):
        raise ValueError("Provide one object per peak estimate.")
    low, high = region
    guesses = []
    for peak in peaks:
        if not isinstance(peak, dict) or peak.keys() - {"profile", "center", "gaussian_fwhm", "lorentzian_fwhm"}:
            raise ValueError("Enter a profile, center, and initial widths for each peak.")
        profile = peak.get("profile", "Gaussian")
        center, width = peak.get("center"), peak.get("gaussian_fwhm")
        wing = (peak.get("lorentzian_fwhm") or 0) if profile == "Voigt" else 0
        if (profile not in PROFILES or any(type(v) not in (int, float) or not np.isfinite(v) for v in (center, width, wing))
                or not low <= center <= high or not 0 < width <= high - low or not 0 <= wing <= high - low):
            raise ValueError("Peak centers must lie in the fit range. Enter valid initial widths.")
        guesses.append(PeakGuess(profile, center, width, wing))
    return [float(low), float(high)], [asdict(guess) for guess in guesses], baseline


def load_fit(path):
    return _validate_fit(json.loads(Path(path).read_text(encoding="utf-8")))


def _validate_fit(record):
    if (not isinstance(record, dict) or record.get("schema") != FIT_SCHEMA
            or not isinstance(record.get("spectrum"), str)
            or not isinstance(record.get("peaks"), list) or not record["peaks"]):
        raise ValueError("Choose a saved pBASEX peak fit record.")
    for peak in record["peaks"]:
        if not isinstance(peak, dict) or not isinstance(peak.get("window"), list) or len(peak["window"]) != 2:
            raise ValueError("The fit record has an invalid FWHM window.")
        if peak.get("name") is not None and not isinstance(peak["name"], str):
            raise ValueError("A saved peak name must be text.")
        center, fwhm = peak.get("center"), peak.get("fwhm")
        if any(type(value) not in (int, float) or not np.isfinite(value) for value in (center, fwhm)) or fwhm <= 0:
            raise ValueError("The fit record has an invalid peak center or FWHM.")
        if peak["window"] != [center - fwhm / 2, center + fwhm / 2]:
            raise ValueError("The saved window does not match its peak center and FWHM.")
    return record


def _validate_context(context):
    if not isinstance(context, dict):
        raise ValueError("The fit archive is missing the inversion settings.")
    form, shape = context.get("inversion"), context.get("image_shape")
    if (not isinstance(form, dict) or any(not isinstance(form.get(key), str) or not Path(form[key]).is_absolute()
                                         for key in ("counts", "basis", "pbasex_repo"))
            or not isinstance(shape, list) or len(shape) != 2
            or any(type(dimension) is not int or dimension < 1 for dimension in shape)):
        raise ValueError("The fit archive has invalid inversion settings or image shape.")
    return {**context, "inversion": {**form, "quadrants": normalize_quadrants(form.get("quadrants"))}}


def _validate_archive(archive):
    if not isinstance(archive, dict) or archive.get("schema") != ARCHIVE_SCHEMA:
        raise ValueError("Choose a PBASEX fit results file created by the Peak fitting panel.")
    archive["context"] = _validate_context(archive.get("context"))
    if not isinstance(archive.get("fits"), list) or not archive["fits"]:
        raise ValueError("The fit results file contains no fits.")
    for fit in archive["fits"]:
        _validate_fit(fit)
    return archive


def load_fit_archive(path):
    data = Path(path).read_bytes()
    return _validate_archive(json.loads(data)), sha256(data).hexdigest()


def archive_peaks(archive):
    peaks = (peak for fit in archive["fits"] for peak in fit["peaks"])
    return [dict(peak, peak=index) for index, peak in enumerate(_new_peaks(peaks), 1)]


def _matching_peak(peak, existing):
    return next((other for other in existing if same_peak_window(peak, other)), None)


def _new_peaks(peaks):
    seen = []
    for peak in peaks:
        if _matching_peak(peak, seen) is not None:
            continue
        seen.append(peak)
        yield peak


def load_uncertainty_fit(path, archive_digest=None):
    data = Path(path).read_bytes()
    if archive_digest is not None and sha256(data).hexdigest() != archive_digest:
        raise ValueError("The saved fit results changed after preparation. Calculate uncertainties again.")
    record = json.loads(data)
    if isinstance(record, dict) and record.get("schema") == ARCHIVE_SCHEMA:
        archive = _validate_archive(record)
        return archive_peaks(archive), archive["context"]["inversion"]
    return _validate_fit(record)["peaks"], None


def _write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pbasex-fit-", dir=path.parent) as directory:
        pending = Path(directory) / "fit.json"
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)


def append_fit_archive(path, record, context, *, fit_output):
    """Save new windows and edited names. Return the counts added and renamed."""
    context = _validate_context(context)
    form = context["inversion"]
    path = validate_distinct_output(
        path, [("native spectrum", record["spectrum"]), ("fit output", fit_output),
               ("count image", form["counts"]), ("basis", form["basis"])],
        output_label="fit results file")
    if path.suffix.lower() != ".json" or path.is_relative_to(Path(form["pbasex_repo"]).resolve()):
        raise ValueError("Choose a .json fit results file outside the PBASEX-Julia checkout.")
    if path.exists():
        archive, _ = load_fit_archive(path)
        if archive["context"] != context:
            raise ValueError("Choose a different fit results file for this count image or inversion settings.")
    else:
        archive = dict(schema=ARCHIVE_SCHEMA, context=context, fits=[])
    existing = [peak for fit in archive["fits"] for peak in fit["peaks"]]
    peaks = []
    renamed = 0
    for peak in _validate_fit(record)["peaks"]:
        match = _matching_peak(peak, existing)
        if match is None:
            saved = dict(peak)
            peaks.append(saved)
            existing.append(saved)
        elif "name" in peak and match.get("name") != peak["name"]:
            if peak["name"]:
                match["name"] = peak["name"]
            else:
                match.pop("name", None)
            renamed += 1
    if peaks:
        archive["fits"].append(dict(record, peaks=peaks))
    if peaks or renamed:
        _write_json(path, archive)
    return len(peaks), renamed


def run(spectrum, output, *, region, peaks=(), baseline="Constant", auto_profile="Gaussian",
        fit_archive=None, archive_context=None):
    spectrum = Path(spectrum).resolve()
    output = validate_distinct_output(output, [("native spectrum", spectrum)], output_label="peak fit record")
    region, guesses, baseline = fit_settings(region, peaks, baseline, auto_profile=auto_profile)
    energy, intensity, _ = load_spectrum(spectrum)
    x, _, background, _, _, fitted = fit_peaks(
        energy, intensity, region, [PeakGuess(**guess) for guess in guesses], baseline, auto_profile=auto_profile)
    for peak in fitted:
        center, half = peak["center"], peak["fwhm"] / 2
        low, high = center - half, center + half
        if not energy[0] <= low < high <= energy[-1]:
            raise ValueError(f"Peak {peak['peak']}'s fitted FWHM extends outside the native spectrum.")
        peak["window"] = [low, high]
    record = dict(schema=FIT_SCHEMA, spectrum=str(spectrum), region=region, baseline=baseline,
                  auto_profile=auto_profile, guesses=guesses, peaks=fitted, fit_x=x.tolist(), background=background.tolist())
    _write_json(output, record)
    if fit_archive:
        added, _ = append_fit_archive(fit_archive, record, archive_context, fit_output=output)
        print(f"Added {added} of {len(fitted)} fitted peaks to {fit_archive}")
    print(f"Saved {len(fitted)} fitted FWHM windows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum")
    parser.add_argument("--output", required=True)
    parser.add_argument("--region", nargs=2, type=float, required=True)
    parser.add_argument("--peaks", type=json.loads, default=[])
    parser.add_argument("--auto-profile", choices=PROFILES, default="Gaussian")
    parser.add_argument("--baseline", choices=BASELINE_PARAMETERS, default="Constant")
    parser.add_argument("--fit-archive", help="Append the successful fit to this PBASEX results file")
    parser.add_argument("--archive-context", type=json.loads, help="Inversion settings and image shape for the archive")
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"pBASEX peak fit: {exc}\n")


if __name__ == "__main__":
    main()
