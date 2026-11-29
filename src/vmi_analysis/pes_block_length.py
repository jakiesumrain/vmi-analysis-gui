"""Summarize shot-bootstrap block-length diagnostics."""

import csv
from math import isfinite, sqrt
from pathlib import Path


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
    """Find a contiguous tested range around a working length using fitted yield SEs."""
    yields = [series for (_, order), series in errors.items() if order == 0 and (series.get(1) or 0) > 0]
    lengths = sorted({length for series in yields for length in series if shots // length >= 10})
    iid_band = 1.96 / sqrt(shots)
    correlated_at_one = any(abs(series.get(1) or 0) > iid_band for series in acf.values())
    best = None
    for index, length in enumerate(lengths):
        references = [series.get(length) for series in yields]
        if any(not ref or ref < 0 for ref in references):
            continue

        def agrees(candidate):
            return all((value := series.get(candidate)) is not None
                       and abs(value / ref - 1) <= tolerance for series, ref in zip(yields, references))

        left = right = index
        while left and agrees(lengths[left - 1]):
            left -= 1
        while right + 1 < len(lengths) and agrees(lengths[right + 1]):
            right += 1
        if right - left < 2:
            continue
        if (length == 1 and not correlated_at_one) or left < index < right:
            candidate = (length, lengths[left], lengths[right])
            if best is None or right - left > best[0]:
                best = (right - left, candidate)
    return best[1] if best else None
