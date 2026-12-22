"""Include the needed functions in a reviewed analysis_python snapshot."""

import numpy as np


def band_areas(energy, signal, window, sidebands):
    """Integrate a contiguous native energy grid along the final axis."""
    from vmi_analysis.pes import integrate_spectral_bins

    left, right = sidebands
    a, b = window
    if not energy[0] <= left[0] < left[1] <= a < b <= right[0] < right[1] <= energy[-1]:
        raise ValueError("The measured grid must cover the band and both flanking windows.")

    def area(bounds):
        return integrate_spectral_bins(energy, signal, bounds)[..., 0]

    gross = area(window)
    step = (np.mean(window) - np.mean(left)) / (np.mean(right) - np.mean(left))
    background = (b - a) * ((1 - step) * area(left) / (left[1] - left[0])
                            + step * area(right) / (right[1] - right[0]))
    return gross, background, gross - background


def angular_density(moments, orders, degrees):
    """Evaluate signed Legendre coefficients on an angle grid, per steradian."""
    from scipy.special import eval_legendre

    moments, orders, degrees = map(np.asarray, (moments, orders, degrees))
    if (orders.ndim != 1 or not len(orders) or orders[0] != 0 or orders.dtype.kind not in "iu"
            or np.any(orders[1:] <= orders[:-1]) or np.any(orders % 2)
            or degrees.ndim != 1 or not moments.ndim or moments.shape[-1] != len(orders)):
        raise ValueError("Use a final axis of ascending even orders starting at zero.")
    basis = eval_legendre(orders[:, None], np.cos(np.deg2rad(degrees)))
    return (moments @ basis) / (4 * np.pi)


def block_counts(segment, frame, length, draws, seed):
    """Draw whole blocks within each segment, preserving original camera gaps."""
    segment, frame = np.asarray(segment), np.asarray(frame)
    if (frame.ndim != 1 or not len(frame) or segment.shape != frame.shape
            or frame.dtype.kind not in "iu" or length < 1 or draws < 1):
        raise ValueError("Supply segment IDs and integer frame indices for each retained shot.")
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws + 1, len(frame)), dtype=np.int32)
    for key in np.unique(segment):
        use = segment == key
        indices = frame[use].astype(np.int64)
        if not len(indices) or np.any(np.diff(indices) <= 0):
            raise ValueError("Check segment identity, duplicate matches and camera order.")
        blocks = (indices - indices[0]) // length
        size = int(blocks[-1]) + 1
        if np.unique(blocks).size < 2:
            raise ValueError("Too few independent blocks for this segment.")
        counts[1:, use] = rng.multinomial(size, np.full(size, 1 / size), draws)[:, blocks]
    counts[0] = 1
    return counts


def equal_bins(gmd, edges, counts):
    """Return normalized weights and a validity mask in original draw order."""
    gmd, edges, counts = map(np.asarray, (gmd, edges, counts))
    if (gmd.ndim != 1 or not np.all(np.isfinite(gmd) & (gmd > 0))
            or edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or counts.ndim != 2
            or counts.shape[1] != len(gmd) or not len(counts)
            or not np.isfinite(counts).all() or np.any(counts < 0)):
        raise ValueError("Check positive paired currents, increasing edges and draw counts.")
    weights = np.zeros_like(counts, dtype=float)
    valid = np.ones(len(counts), dtype=bool)
    for lo, hi in zip(edges[:-1], edges[1:]):
        cols = (lo <= gmd) & (gmd < hi)
        total = counts[:, cols].sum(axis=1)
        valid &= total > 0
        weights[:, cols] = counts[:, cols] / np.where(total > 0, total, 1)[:, None]
    if not valid[0]:
        raise ValueError("Empty observed bin. Choose a shared range with actual support.")
    weights[~valid] = np.nan
    return weights / (len(edges) - 1), valid


def residual_stats(ions, electrons, gmd):
    """Linear partial covariance and r. Input rows are paired shots, repeated for a draw."""
    gmd = np.asarray(gmd, dtype=float)
    design = np.column_stack((np.ones(len(gmd)), gmd))
    data = np.column_stack((ions, electrons))
    if (gmd.ndim != 1 or len(gmd) < 3 or not np.isfinite(design).all()
            or len(data) != len(gmd) or not np.isfinite(data).all()
            or np.linalg.matrix_rank(design) != 2):
        raise ValueError("Check complete pairs and GMD2 variation.")
    fit = np.linalg.lstsq(design, data, rcond=None)[0]
    residual = data - design @ fit
    split = 1 if np.ndim(ions) == 1 else np.shape(ions)[1]
    cross = residual[:, :split].T @ residual[:, split:]
    norm = np.linalg.norm(residual, axis=0)
    norm[norm <= np.finfo(float).eps * len(gmd) * np.linalg.norm(data, axis=0)] = 0
    scale = np.outer(norm[:split], norm[split:])
    return cross / (len(gmd) - 1), np.divide(
        cross, scale, out=np.full_like(cross, np.nan), where=scale > 0
    )


def modulation_test(energy, spectra, period, window):
    """Fit I2 rows (estimate, then bootstrap draws) and test the cosine/sine vector."""
    energy, spectra = np.asarray(energy), np.asarray(spectra)
    inside = (energy >= window[0]) & (energy <= window[1])
    x = energy[inside]
    if (spectra.ndim != 2 or spectra.shape[1] != len(energy) or len(spectra) < 4
            or len(x) <= 5 or np.any(np.diff(x) <= 0) or not np.isfinite(period)
            or period <= 0 or not np.isfinite(spectra[:, inside]).all()):
        raise ValueError("Check energy grid, period and valid bootstrap spectra.")
    t, angle = x - x.mean(), 2 * np.pi * x / period
    weight = np.sqrt(np.gradient(x))[:, None]
    model = np.column_stack((np.ones_like(x), t, t*t, np.cos(angle), np.sin(angle)))
    coef, _, rank, _ = np.linalg.lstsq(model * weight, spectra[:, inside].T * weight, rcond=None)
    if rank != 5:
        raise ValueError("The fit cannot resolve all five coefficients.")
    vectors = coef[-2:].T
    cov = np.cov(vectors[1:].T)
    if np.linalg.matrix_rank(cov) != 2:
        raise ValueError("Singular modulation uncertainty. Withhold the phase.")
    delta = vectors - vectors[0]
    delta[0] = vectors[0]
    dist = np.sqrt(np.sum(delta * np.linalg.solve(cov, delta.T).T, axis=1))
    return vectors, dist[0], np.quantile(dist[1:], 0.95)
