"""Summarize shot-bootstrap block-length diagnostics."""

import csv
from math import isfinite, sqrt
from pathlib import Path
from statistics import NormalDist


def read_diagnostics(path):
    acf, errors = {}, {}
    shots = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            peak, order, step, shots = (int(row[key]) for key in ("peak", "order", "step", "shots"))
            value = float(row["value"])
            if row["kind"] == "acf":
                acf.setdefault(peak, {})[step] = value if isfinite(value) else None
            elif row["kind"] == "se":
                errors.setdefault((peak, order), {})[step] = value if isfinite(value) else None
    if not errors or not shots:
        raise ValueError("The block-length diagnostic has no bootstrap results.")
    return shots, acf, errors


def recommend(shots, acf, errors, *, tolerance=0.05):
    """Find a stable range through the longest tested block length."""
    yields = {peak: series for (peak, order), series in errors.items() if order == 0 and (series.get(1) or 0) > 0}
    lengths = sorted({length for series in yields.values() for length in series if shots // length >= 10})
    correlations = [value for peak in yields for value in acf.get(peak, {}).values() if value is not None]
    # The pointwise bands in the plot are narrower than this simultaneous
    # screen. Checking many lags against pointwise bands flags noise.
    iid_compatible = False
    if correlations:
        bound = NormalDist().inv_cdf(1 - 0.025 / len(correlations)) / sqrt(shots)
        iid_compatible = all(abs(value) <= bound for value in correlations)
    best = None
    for index, length in enumerate(lengths[:-1]):
        references = [series.get(length) for series in yields.values()]
        if any(not ref or ref < 0 for ref in references):
            continue

        def agrees(candidate):
            return all((value := series.get(candidate)) is not None
                       and abs(value / ref - 1) <= tolerance for series, ref in zip(yields.values(), references))

        if not all(agrees(candidate) for candidate in lengths[index + 1:]):
            continue
        left = index
        while left and agrees(lengths[left - 1]):
            left -= 1
        if len(lengths) - left < 3:
            continue
        if (length == 1 and iid_compatible) or left < index:
            candidate = (length, lengths[left], lengths[-1])
            if best is None or left < best[0]:
                best = (left, candidate)
    return best[1] if best else None
