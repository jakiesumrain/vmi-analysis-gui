"""Integrate a calibrated annulus of an inverse Abel slice, independent of the β fit."""

import numpy as np
from scipy.ndimage import map_coordinates


# Equal bins covering 0–180°. Save summaries for all widths so changing the
# display does not require another inversion or retention of individual shots.
BIN_WIDTHS = tuple(width for width in range(1, 46) if 180 % width == 0)


def slice_sectors(image, windows, alpha, resolution):
    """Return ∫ f(r,θ) r² dr sinθ dθ per degree. Average the two sides of the axis."""
    cy, cx = np.array(image.shape) // 2
    sectors = np.empty((len(windows), 180))
    for index, window in enumerate(windows):
        low, high = resolution * np.sqrt(np.asarray(window) / (1 if alpha is None else alpha))
        # Sample at least twice per pixel in both directions. Use exact cell
        # volumes, including the fractional radial cells at the FWHM edges.
        n = max(2, int(np.ceil(np.deg2rad(1) * high * 2)))
        edges = np.linspace(0, np.pi, 180 * n + 1)
        theta = (edges[1:] + edges[:-1]) / 2
        dr = np.linspace(low, high, max(2, int(np.ceil((high - low) * 2))) + 1)
        radial = np.diff(dr**3) / 3
        density = np.zeros_like(theta)
        # Bound interpolation memory for wide windows on large detectors.
        for start in range(0, len(radial), 32):
            part = slice(start, start + 32)
            r = ((dr[:-1][part] + dr[1:][part]) / 2)[:, None]
            y = cy - r * np.cos(theta)
            dx = r * np.sin(theta)
            for x in (cx - dx, cx + dx):
                values = map_coordinates(image, (y, x), order=1, output=float, cval=np.nan)
                density += (values * radial[part, None]).sum(axis=0) / 2
        sectors[index] = (density * -np.diff(np.cos(edges))).reshape(180, n).sum(axis=1)
    return sectors


def summarize_sectors(sectors, confidence):
    """Rebin each correlated draw before calculating SEs or percentile intervals."""
    widths = np.concatenate([np.full(180 // width, width) for width in BIN_WIDTHS])
    centers = np.concatenate([np.arange(width / 2, 180, width) for width in BIN_WIDTHS])
    tail = (1 - confidence) / 2
    results = np.empty((5, sectors.shape[1], len(widths)))
    # Row zero holds the pooled estimate. Each later row is a bootstrap draw.
    for peak in range(sectors.shape[1]):
        samples = sectors[:, peak, :]
        start = 0
        for width in BIN_WIDTHS:
            area = -np.diff(np.cos(np.deg2rad(np.arange(0, 181, width))))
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
