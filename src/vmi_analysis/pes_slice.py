"""Integrate a calibrated annulus of an inverse Abel slice, independent of the β fit."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix


# Equal bins covering 0–180°. Save summaries for all widths so changing the
# display does not require another inversion or retention of individual shots.
BIN_WIDTHS = tuple(width for width in range(1, 46) if 180 % width == 0)


class SliceWeights(NamedTuple):
    """Nonzero pixel weights on the right half of the slice, relative to its center."""
    dy: np.ndarray
    dx: np.ndarray
    sector: np.ndarray
    weight: np.ndarray

    def sample(self, image):
        cy, cx = np.array(image.shape) // 2
        right = image[cy + self.dy, cx + self.dx]
        left = image[cy + self.dy, cx - self.dx]
        return np.bincount(self.sector, weights=self.weight * (left + right) / 2, minlength=180)


def slice_weights(window, alpha, resolution):
    """Integrate f(r,θ) r² dr sinθ dθ per degree using bilinear pixel interpolation."""
    low, high = resolution * np.sqrt(np.asarray(window) / (1 if alpha is None else alpha))
    side = int(np.ceil(high)) + 1
    # Sample at least twice per pixel in both directions, including fractional edges.
    n = max(2, int(np.ceil(np.deg2rad(1) * high * 2)))
    edges = np.linspace(0, np.pi, 180 * n + 1)
    theta = (edges[1:] + edges[:-1]) / 2
    dr = np.linspace(low, high, max(2, int(np.ceil((high - low) * 2))) + 1)
    radial = np.diff(dr**3) / 3
    sectors = np.arange(len(theta)) // n
    total = None
    for start in range(0, len(radial), 32):
        part = slice(start, start + 32)
        r = ((dr[:-1][part] + dr[1:][part]) / 2)[:, None]
        y, x = -r * np.cos(theta), r * np.sin(theta)
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        volume = radial[part, None] * -np.diff(np.cos(edges))
        rows = np.broadcast_to(sectors, volume.shape).ravel()
        for yy in (y0, y0 + 1):
            for xx in (x0, x0 + 1):
                weights = volume * (1 - abs(yy - y)) * (1 - abs(xx - x))
                pixels = (yy + side - 1) * side + xx
                matrix = coo_matrix((weights.ravel(), (rows, pixels.ravel())),
                                    shape=(180, (2 * side - 1) * side)).tocsr()
                total = matrix if total is None else total + matrix
    total.eliminate_zeros()
    entries = total.tocoo()
    return SliceWeights(entries.col // side - (side - 1), entries.col % side, entries.row, entries.data)


def slice_sectors(image, windows, alpha, resolution):
    return np.array([slice_weights(w, alpha, resolution).sample(image) for w in windows])


def bin_grid():
    widths = np.concatenate([np.full(180 // width, width) for width in BIN_WIDTHS])
    centers = np.concatenate([np.arange(width / 2, 180, width) for width in BIN_WIDTHS])
    area = np.cos(np.deg2rad(centers - widths / 2)) - np.cos(np.deg2rad(centers + widths / 2))
    return widths, centers, area


def summarize_sectors(sectors, confidence):
    """Rebin each correlated draw before calculating SEs or percentile intervals."""
    widths, centers, areas = bin_grid()
    tail = (1 - confidence) / 2
    results = np.empty((5, sectors.shape[1], len(widths)))
    # Row zero holds the pooled estimate. Each later row is a bootstrap draw.
    for peak in range(sectors.shape[1]):
        samples = sectors[:, peak, :]
        start = 0
        for width in BIN_WIDTHS:
            area = areas[start:start + 180 // width]
            density = samples.reshape(len(samples), -1, width).sum(axis=2) / area
            draws = density[1:]
            valid = np.isfinite(draws).sum(axis=0)
            block = results[:, peak, start:start + len(area)]
            block[0] = density[0]
            block[1] = draws.std(axis=0, ddof=1)
            block[2:4] = np.quantile(draws, [tail, 1 - tail], axis=0)
            block[4] = valid
            start += len(area)
    return dict(direct_angles_deg=centers, direct_width_deg=widths, direct_estimate=results[0],
                direct_se=results[1], direct_ci_lower=results[2], direct_ci_upper=results[3],
                direct_valid_replicates=results[4].astype(np.int64))
