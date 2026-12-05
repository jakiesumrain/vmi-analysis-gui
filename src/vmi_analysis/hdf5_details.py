"""Read an HDF5 file's structure and summarize known LUNA datasets."""

from collections import Counter
from dataclasses import dataclass

import h5py
import numpy as np


ROWS_PER_BLOCK = 65_536
TPX3_TOT_BIN_NS = 25
TPX3_TOT_LEVELS = 1024
FIELDS = {
    "Clusters": {"cx": ("Centroid X", "px"), "cy": ("Centroid Y", "px"),
                 "size": ("Cluster size", "pixels"), "ctot": ("Cluster ToT", "ns"),
                 "sum_tot": ("Sum of pixel ToT", "ns"), "ctoa": None},
    "PixelHits": {"tot": ("Pixel ToT", "ns"), "toa": None},
    "TDCEvents": {"tdc_type": None, "timestamp": None},
    "frames": {"gmd1": ("GMD 1", ""), "gmd2": ("GMD 2", ""), "timestamp_ns": None},
}
TIME_FIELDS = {"Clusters": "ctoa", "PixelHits": "toa", "TDCEvents": "timestamp", "frames": "timestamp_ns"}


@dataclass(frozen=True)
class TimewalkGrid:
    cluster_tot_ns: np.ndarray
    pixel_tot_ns: np.ndarray
    mean_dtoa_ns: np.ndarray
    samples: np.ndarray


@dataclass(frozen=True)
class TimewalkLut:
    pixel_tot_ns: np.ndarray
    correction_ns: np.ndarray
    samples: np.ndarray
    standard_error_ns: np.ndarray


def timewalk_lut_from_matrix(matrix, cutoff):
    """Average retained cluster ToT bin means at each pixel ToT."""
    if cutoff < matrix.cluster_tot_ns[0]:
        return None
    start = matrix.cluster_tot_ns.searchsorted(cutoff)
    delays = matrix.mean_dtoa_ns[:, start:]
    valid = np.isfinite(delays) & (matrix.samples[:, start:] > 0)
    count = valid.sum(axis=1)
    populated = np.flatnonzero(count)
    if populated.size == 0:
        return None

    # LUNA's LUT gives each populated matrix bin equal weight.
    means = np.divide(np.where(valid, delays, 0).sum(axis=1), count,
                      out=np.full(count.shape, np.nan), where=count > 0)
    residuals = np.where(valid, delays - means[:, None], 0)
    variance_of_mean = np.divide((residuals ** 2).sum(axis=1), count * (count - 1),
                                 out=np.full(count.shape, np.nan), where=count > 1)
    span = slice(populated[0], populated[-1] + 1)
    return TimewalkLut(matrix.pixel_tot_ns[span], means[span], count[span], np.sqrt(variance_of_mean[span]))


def check_cancelled(stopping):
    if stopping():
        raise ValueError("HDF5 inspection was stopped.")


def update_stats(stats, key, values):
    values = values[np.isfinite(values)]
    if values.size:
        low, high, total, count = stats.get(key, (float("inf"), float("-inf"), 0.0, 0))
        stats[key] = (min(low, values.min().item()), max(high, values.max().item()),
                      total + values.sum(dtype=np.float64), count + values.size)


def describe(stats, units):
    low, high, total, count = stats
    suffix = f" {units}" if units else ""
    return f"Mean {total / count:,.6g}{suffix} · range {low:,.6g} to {high:,.6g}{suffix}"


def event_summary(name, dataset, stopping):
    fields = [key for key in FIELDS[name] if key in (dataset.dtype.names or ())
              and dataset.dtype[key].kind in "uif"]
    if dataset.ndim != 1 or not fields:
        return []
    stats, types = {}, Counter()
    reader = dataset.fields(fields)
    for start in range(0, len(dataset), ROWS_PER_BLOCK):
        check_cancelled(stopping)
        block = reader[start:start + ROWS_PER_BLOCK]
        for key in fields:
            if key == "tdc_type":
                kinds, counts = np.unique(block[key], return_counts=True)
                types.update(dict(zip(kinds.tolist(), counts.tolist())))
            else:
                update_stats(stats, key, block[key])
    summary = []
    for key, spec in FIELDS[name].items():
        if spec is not None and key in stats:
            label, units = spec
            summary.append((label, describe(stats[key], units)))
    if time := stats.get(TIME_FIELDS[name]):
        low, high, _, count = time
        seconds = (high - low) * (1e-9 if name == "frames" else 1e-13)
        summary.append(("Time span", f"{seconds:,.6g} s"))
        if seconds > 0 and name != "frames":
            summary.append(("Mean rate", f"{count / seconds:,.6g} Hz"))
    if types:
        summary.append(("TDC types", " · ".join(f"{key}: {count:,}" for key, count in sorted(types.items()))))
    return summary


def _timewalk_columns(dataset):
    cols = np.asarray(dataset.attrs.get("col_names", []))
    if cols.dtype.names:
        cols = cols[cols.dtype.names[0]]
    return [item.decode(errors="replace") if isinstance(item, bytes) else str(item) for item in cols.flat]


def timewalk_summary(dataset, stopping):
    if dataset.ndim != 2 or dataset.dtype.kind not in "uif":
        return []
    names = _timewalk_columns(dataset)
    if len(names) != dataset.shape[1] or "Count" not in names:
        return []
    count_col = names.index("Count")
    correction_col = names.index("AverageDToA") if "AverageDToA" in names else None
    stats = {}
    populated = high_count = samples = 0
    for start in range(0, len(dataset), ROWS_PER_BLOCK):
        check_cancelled(stopping)
        block = dataset[start:start + ROWS_PER_BLOCK]
        counts = block[:, count_col]
        valid = np.isfinite(counts) & (counts > 0)
        populated += np.count_nonzero(valid)
        high_count += np.count_nonzero(counts[valid] > 100)
        samples += int(counts[valid].sum(dtype=np.float64))
        if correction_col is not None:
            update_stats(stats, "correction", block[valid, correction_col].astype(np.float64) * 1e-4)
    summary = [("Populated bins", f"{populated:,}"), ("Bins with over 100 samples", f"{high_count:,}"),
               ("Samples", f"{samples:,}")]
    if "correction" in stats:
        summary.append(("Average ΔToA", describe(stats["correction"], "ns")))
    return summary


def _timewalk_rows(file, name, fields, stopping, *, optional_fields=()):
    if not isinstance(file.get(name, getlink=True), h5py.HardLink):
        return
    dataset = file[name]
    if (not isinstance(dataset, h5py.Dataset) or dataset.ndim != 2 or dataset.dtype.kind not in "uif"
            or dataset.is_virtual or dataset.external):
        return
    names = _timewalk_columns(dataset)
    if len(names) != dataset.shape[1] or not all(name in names for name in fields):
        return
    columns = [names.index(name) for name in fields]
    optional_columns = [names.index(name) if name in names else None for name in optional_fields]
    for start in range(0, len(dataset), ROWS_PER_BLOCK):
        check_cancelled(stopping)
        block = dataset[start:start + ROWS_PER_BLOCK]
        required = block[:, columns]
        if optional_columns:
            extra = [block[:, index] if index is not None else np.full(len(block), np.nan)
                     for index in optional_columns]
            required = np.column_stack((required, *extra))
        yield required


def _valid_tot_bins(coordinates):
    bins = coordinates / TPX3_TOT_BIN_NS
    return (bins >= 0) & (bins < TPX3_TOT_LEVELS) & (bins == np.floor(bins))


def _read_timewalk_grid(file, stopping):
    blocks = []
    fields = ("CToT", "ToT", "AverageDToA", "Count")
    for block in _timewalk_rows(file, "TimewalkMatrix", fields, stopping):
        counts = block[:, 3]
        valid = np.isfinite(counts) & (counts > 0) & _valid_tot_bins(block[:, :2]).all(axis=1)
        if np.any(valid):
            blocks.append(block[valid])
    if not blocks:
        return None

    cluster_tot, pixel_tot, delay, counts = np.concatenate(blocks).T
    x = (cluster_tot / TPX3_TOT_BIN_NS).astype(int)
    y = (pixel_tot / TPX3_TOT_BIN_NS).astype(int)
    x_axis = np.arange(x.min(), x.max() + 1)
    y_axis = np.arange(y.min(), y.max() + 1)
    shape = (len(y_axis), len(x_axis))
    cells = (y - y_axis[0]) * len(x_axis) + x - x_axis[0]
    size = len(x_axis) * len(y_axis)
    samples = np.bincount(cells, weights=counts, minlength=size)
    finite = np.isfinite(delay)
    supported = np.bincount(cells[finite], weights=counts[finite], minlength=size)
    delay_sum = np.bincount(cells[finite], weights=delay[finite] * counts[finite].astype(float), minlength=size)
    # LUNA stores arrival-time differences in 100 fs ticks and ToT in ns.
    mean = np.divide(delay_sum * 1e-4, supported, out=np.full(size, np.nan), where=supported > 0)
    return TimewalkGrid(x_axis * TPX3_TOT_BIN_NS, y_axis * TPX3_TOT_BIN_NS,
                        mean.reshape(shape), samples.reshape(shape))


def _read_timewalk_lut(file, stopping):
    lookup = np.full(TPX3_TOT_LEVELS, np.nan)
    samples = np.zeros(TPX3_TOT_LEVELS)
    standard_error = np.full(TPX3_TOT_LEVELS, np.nan)
    fields = ("ToT", "AverageDToA", "Count")
    for block in _timewalk_rows(file, "TimewalkLookupTable", fields, stopping, optional_fields=("Std",)):
        tot, delay, count, spread = block.T
        valid = _valid_tot_bins(tot) & np.isfinite(delay) & np.isfinite(count) & (count > 0)
        bins = (tot[valid] / TPX3_TOT_BIN_NS).astype(int)
        count = count[valid].astype(float)
        spread = spread[valid].astype(float)
        lookup[bins] = delay[valid].astype(float) * 1e-4
        samples[bins] = count
        # LUNA's LUT Count and Std describe the contributing matrix-bin means.
        supported = (count >= 2) & np.isfinite(spread) & (spread >= 0)
        standard_error[bins] = np.where(supported, spread * 1e-4 / np.sqrt(count), np.nan)
    populated = np.flatnonzero(samples)
    if populated.size == 0:
        return None
    first, last = populated[0], populated[-1] + 1
    return TimewalkLut(np.arange(first, last) * TPX3_TOT_BIN_NS, lookup[first:last], samples[first:last],
                       standard_error[first:last])


def read_timewalk_grid(path, stopping):
    """Read LUNA's long-form matrix as pixel ToT rows and cluster ToT columns."""
    with h5py.File(path, "r") as file:
        return _read_timewalk_grid(file, stopping)


def read_timewalk_data(path, stopping):
    """Read the timewalk matrix and the recorded correction table, when available."""
    with h5py.File(path, "r") as file:
        return _read_timewalk_grid(file, stopping), _read_timewalk_lut(file, stopping)


def inspect_hdf5(path, stopping):
    """Return display-ready summary rows and a text tree without retaining datasets."""
    summary, structure = [], []
    with h5py.File(path, "r") as file:
        def visit(name, item):
            check_cancelled(stopping)
            indent = "  " * (name.count("/") + 1) if name else ""
            path_label = f"/{name}"
            if isinstance(item, h5py.Dataset):
                structure.append(f"{indent}{path_label}  dataset  shape={item.shape}  dtype={item.dtype}")
                if datatype := h5py.check_string_dtype(item.dtype):
                    structure.append(f"{indent}  String encoding: {datatype.encoding}")
                for field in item.dtype.names or ():
                    field_type = item.dtype[field]
                    strings = h5py.check_string_dtype(field_type)
                    representation = f"{strings.encoding} string" if strings else str(field_type)
                    structure.append(f"{indent}  {field}: {representation}")
            else:
                structure.append(f"{indent}{path_label}  {type(item).__name__.lower()}")
            for key in item.attrs:
                value = item.attrs[key] if item.attrs.get_id(key).get_storage_size() <= 65_536 else "[large attribute]"
                preview = np.array2string(value, threshold=12) if isinstance(value, np.ndarray) else repr(value)
                structure.append(f"{indent}  @{key} = {preview}")

        visit("", file)
        file.visititems(visit)
        for name in (*FIELDS, "TimewalkMatrix", "TimewalkLookupTable", "ExposureTimeBoundaries", "RawData"):
            if not isinstance(dataset := file.get(name), h5py.Dataset) or dataset.shape is None:
                continue
            rows = [("Rows", f"{dataset.shape[0]:,}")] if dataset.ndim else [("Elements", "1")]
            try:
                if name in FIELDS:
                    rows += event_summary(name, dataset, stopping)
                elif name in ("TimewalkMatrix", "TimewalkLookupTable"):
                    rows += timewalk_summary(dataset, stopping)
            except OSError as exc:
                rows.append(("Statistics unavailable", str(exc)))
            summary.extend({"dataset": f"/{name}", "metric": metric, "value": value}
                           for metric, value in rows)
    return summary, "\n".join(structure)
