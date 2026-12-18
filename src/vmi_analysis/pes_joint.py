"""Shared, shot-resolved Legendre component fitting for the PES estimators."""

import numpy as np
from scipy.optimize import brentq, least_squares, nnls
from scipy.special import voigt_profile
from tqdm import tqdm

from .centroiding.plot_data import save_plot_data
from .pes import BASELINE_PARAMETERS, _FWHM_PER_SIGMA

METHODS = {"window": "FWHM integration", "joint": "Simultaneous Legendre-component fitting"}
_ANGULAR_ZERO_RTOL = 1e-9  # Relative to the peak's isotropic area.
PARAMETERS = {
    "method": {"type": "string", "choices": list(METHODS), "default": "window"},
    "max_order": {"type": "integer", "default": 10, "description": "Highest even order, limited by the inversion."},
    "order_limits": {"type": "string", "description": "Optional comma-separated even maxima in ascending peak energy."},
    "weighting": {"type": "string", "choices": ["covariance", "diagonal"], "default": "covariance"},
    "nonnegative": {"type": "boolean", "default": False,
                    "description": "Require nonnegative angular intensity for each fitted peak every 0.25°."},
}


def joint_model(peaks, region, baseline="Linear", max_order=10, order_limits="", weighting="covariance",
                nonnegative=False):
    """Freeze seed shapes, labels and model choices before the job starts."""
    if (not peaks or not isinstance(region, (list, tuple)) or len(region) != 2
            or baseline not in BASELINE_PARAMETERS):
        raise ValueError("Fit peaks over a common energy range before simultaneous fitting.")
    low, high = map(float, region)
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Choose a finite increasing fit range.")
    if weighting not in ("covariance", "diagonal"):
        raise ValueError("Choose covariance or diagonal weighting.")
    if not isinstance(nonnegative, bool):
        raise ValueError("The nonnegative option must be true or false.")
    if type(max_order) not in (float, int) or not 2 <= max_order <= 2**31 - 1 or max_order % 2:
        raise ValueError("Choose a positive even maximum Legendre order.")
    try:
        limits = [int(s) for s in order_limits.split(",")] if order_limits else []
    except (AttributeError, ValueError):
        raise ValueError("Enter comma-separated even orders, such as 4,8.") from None
    if limits and (len(limits) != len(peaks) or any(order < 0 or order > max_order or order % 2 for order in limits)):
        raise ValueError("Supply one even order per peak between zero and the maximum order.")
    seeds = []
    if any(not isinstance(p, dict) or "window" not in p or "center" not in p for p in peaks):
        raise ValueError("Each peak needs a center and a fitted window.")
    for i, peak in enumerate(sorted(peaks, key=lambda p: float(p["center"]))):
        center = float(peak["center"])
        a, b = map(float, peak["window"])
        profile = peak.get("profile", "Gaussian")
        width = float(peak.get("gaussian_fwhm", b - a))
        wing = float(peak.get("lorentzian_fwhm", 0))
        if (not np.isfinite([center, a, b, width, wing]).all() or not a < center < b or
                not low <= center <= high or profile not in ("Gaussian", "Voigt") or
                not 0 < width <= high - low or not 0 <= wing <= high - low):
            raise ValueError("Check the peak centers, profiles and widths inside the selected fit range.")
        if seeds and center == seeds[-1]["center"]:
            raise ValueError("Indistinguishable seed centers. Choose a single fit with distinct peaks.")
        seeds.append(dict(peak=peak.get("peak", i + 1), name=peak.get("name", ""), center=center,
                          window=[a, b], profile=profile, gaussian_fwhm=width, lorentzian_fwhm=wing,
                          limit=limits[i] if limits else int(max_order)))
    return dict(peaks=seeds, region=[low, high], baseline=baseline, max_order=int(max_order),
                weighting=weighting, order_limits=order_limits, nonnegative=nonnegative)


class AmbiguousFit(ValueError):
    """Two adjacent peaks cannot be reliably assigned to the original seeds."""


class AngularConstraint:
    """Require each peak's Legendre sum to be nonnegative, leaving backgrounds free."""

    def __init__(self, orders, active, npeaks):
        # All orders are even, so one quadrant covers the full polar plot.
        cosine = np.cos(np.deg2rad(np.linspace(0, 90, 361)))
        self.basis = np.polynomial.legendre.legvander(cosine, int(orders[-1]))[:, orders]
        self.order, self.column = np.nonzero(active)
        self.active = active
        self.npeaks = npeaks

    def solve(self, design, target, *, final=False):
        # For X = QR, minimize ||z - u||² with z = R a, u = Qᵀy and C a >= 0.
        # The dual is NNLS in the multipliers, never in the signed peak areas.
        q, r = np.linalg.qr(design, mode="reduced")
        if np.linalg.matrix_rank(r) < len(r):
            raise AmbiguousFit("The component design is rank deficient. Check overlapping peaks.")
        u = q.T @ target
        coeff = np.linalg.solve(r, u)
        # Keep a scale even if the projection drives every peak to zero.
        tolerance = 1e-11 * np.max(np.abs(coeff[self.column < self.npeaks]))
        amplitudes = np.zeros(self.active.shape)
        cuts = []
        # Add only violated peak/angle rows. A feasible solution of this
        # relaxed problem is also optimal for the full grid.
        for _ in range(4 * len(coeff)):
            amplitudes[self.active] = coeff
            areas = amplitudes[:, :self.npeaks].T
            density = areas @ self.basis.T
            peak, angle = np.unravel_index(np.argmin(density), density.shape)
            if density[peak, angle] >= -tolerance:
                if final and np.any(areas[:, 0] <= tolerance):
                    raise ValueError("The constrained fit has an unresolved peak yield.")
                return coeff
            row = self.basis[angle, self.order] * (self.column == peak)
            cuts.append(row)
            dual = np.linalg.solve(r.T, np.asarray(cuts).T)
            multipliers, _ = nnls(dual, -u, maxiter=max(200, 3 * len(cuts)))
            coeff = np.linalg.solve(r, u + dual @ multipliers)
        raise ValueError("The nonnegative angular fit did not converge.")


class ComponentFit:
    """Variable projection. Only the centers and widths are nonlinear."""

    def __init__(self, energy, orders, data, model):
        self.energy, self.orders = energy, orders
        self.peaks = model["peaks"]
        low, high = model["region"]
        span = high - low
        self.nbase = BASELINE_PARAMETERS[model["baseline"]]
        self.background = np.column_stack((np.ones_like(energy), (energy - low)/span - .5))[:, :self.nbase]
        centers = np.array([p["center"] for p in self.peaks])
        # Disjoint center intervals keep bootstrap labels anchored to the seed fit.
        edges = np.r_[low, (centers[1:] + centers[:-1])/2, high]
        start, lower, upper = [], [], []
        self.parts = []
        for i, peak in enumerate(self.peaks):
            pos = len(start)
            start.extend([peak["center"], peak["gaussian_fwhm"]])
            lower.extend([edges[i], span * 1e-6])
            upper.extend([edges[i+1], span])
            if peak["profile"] == "Voigt":
                start.append(peak["lorentzian_fwhm"])
                lower.append(0.)
                upper.append(span)
            self.parts.append(slice(pos, len(start)))
        self.start, self.bounds = np.array(start), (lower, upper)
        self.active = np.array([[order <= peak["limit"] for peak in self.peaks] +
                                [True] * self.nbase for order in orders])
        self.constraint = (AngularConstraint(orders, self.active, len(self.peaks))
                           if model.get("nonnegative", False) else None)
        self.dof = len(energy)*len(orders) - self.active.sum() - len(start)
        if len(energy) <= len(self.peaks) + self.nbase + len(start) or self.dof <= 0:
            raise ValueError("Too few independent energy samples. Widen the range or remove a peak.")
        # Estimate weights once. Every draw uses the same metric and observation grid.
        samples = data[1:].reshape(len(data)-1, -1)
        sigma = samples.std(axis=0, ddof=1)
        if not np.isfinite(sigma).all() or not np.any(sigma > 0):
            raise ValueError("No bootstrap variation. Check the shots and block length.")
        # The mean of identical floating point values can differ by an ulp.
        # Never use that rounding error as a very precise observation.
        constant = np.ptp(samples, axis=0) == 0
        if constant.all():
            raise ValueError("No bootstrap variation. Check the shots and block length.")
        typical = np.median(sigma[~constant])
        self.scale = np.where(constant, typical, np.maximum(sigma, typical * 1e-6))
        self.white = None
        self.weighting = "Diagonal bootstrap errors"
        if model["weighting"] == "covariance":
            if len(sigma) > 600:
                self.weighting += " (covariance limited to 600 observations)"
            else:
                # Shrink the correlation matrix toward identity to stabilize noisy
                # or rank-deficient estimates, especially with long shot blocks.
                z = (samples - samples.mean(axis=0)) / self.scale
                z[:, constant] = 0
                corr = .8 * (z.T @ z) / (len(z)-1) + .2 * np.eye(len(sigma))
                np.fill_diagonal(corr, 1.)
                self.white = np.linalg.inv(np.linalg.cholesky(corr))
                self.weighting = f"Bootstrap covariance · 20% diagonal shrinkage · condition {np.linalg.cond(corr):.3g}"

    def profiles(self, shape):
        for part in self.parts:
            center, width, *wing = shape[part]
            yield voigt_profile(self.energy - center, width/_FWHM_PER_SIGMA, wing[0]/2 if wing else 0.)

    def solve(self, values, initial):
        target = values.ravel() / self.scale
        if self.white is not None:
            target = self.white @ target
        n = len(self.energy)
        cols = [np.flatnonzero(mask) for mask in self.active]
        matrix = np.zeros((target.size, self.active.sum()))

        def evaluate(shape, details=False):
            profiles = np.column_stack([*self.profiles(shape), self.background])
            offset = 0
            for i, keep in enumerate(cols):
                rows = slice(i*n, (i+1)*n)
                matrix[rows, offset:offset+len(keep)] = profiles[:, keep] / self.scale[rows, None]
                offset += len(keep)
            design = matrix if self.white is None else self.white @ matrix
            if self.constraint is None:
                coeff, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
                if rank < len(coeff):
                    raise AmbiguousFit("The component design is rank deficient. Check overlapping peaks.")
            else:
                coeff = self.constraint.solve(design, target, final=details)
            if not details:
                return design @ coeff - target
            amplitudes = np.zeros(self.active.shape)
            amplitudes[self.active] = coeff
            return profiles, amplitudes

        fit = least_squares(evaluate, initial, bounds=self.bounds, x_scale="jac", max_nfev=150)
        if not fit.success:
            raise ValueError("The simultaneous peak fit did not converge.")
        if any(fit.active_mask[p.start] for p in self.parts):
            raise AmbiguousFit("A center reached its assignment boundary. Check the fit range and peak seeds.")
        profiles, coefficients = evaluate(fit.x, True)
        areas = coefficients[:, :len(self.peaks)].T
        if np.any(areas[:, 0] <= 0) or not np.isfinite(coefficients).all():
            raise ValueError("The joint fit has an unresolved or nonpositive peak yield.")
        boundary = None
        if self.constraint is not None:
            minimum = (areas @ self.constraint.basis.T).min(axis=1)
            tolerance = _ANGULAR_ZERO_RTOL * areas[:, 0]
            if np.any(minimum < -tolerance):
                raise ValueError("A peak's angular intensity could not be resolved at the constraint tolerance.")
            boundary = minimum <= tolerance
        widths = []
        for part in self.parts:
            _, width, *wing = fit.x[part]
            if wing:
                sigma, gamma = width/_FWHM_PER_SIGMA, wing[0]/2
                half = voigt_profile(0., sigma, gamma)/2
                width = 2 * brentq(lambda r: voigt_profile(r, sigma, gamma) - half, 0, width + wing[0])
            widths.append(width)
        stats = np.column_stack(([fit.x[p.start] for p in self.parts], widths, areas[:, 0],
                                 areas[:, 1:] / areas[:, :1]))
        return dict(shape=fit.x, stats=stats, areas=areas, total=coefficients @ profiles.T,
                    background=coefficients[:, len(self.peaks):] @ self.background.T,
                    components=areas[:, :, None] * profiles[:, :len(self.peaks)].T[:, None, :],
                    cost=float(fit.fun @ fit.fun), bound=bool(np.any(fit.active_mask)), angular_boundary=boundary)


def summarize(values, confidence, minimum):
    """Rows are pooled estimate, SE, percentile limits and valid draw count."""
    values = np.asarray(values)
    result = np.full((5, *values.shape[1:]), np.nan)
    result[0] = values[0]
    draws = values[1:]
    result[4] = np.isfinite(draws).sum(axis=0)
    tail = (1 - confidence)/2
    supported = result[4] >= max(2, minimum)
    if np.any(supported):
        kept = draws[:, supported]
        result[1][supported] = np.nanstd(kept, axis=0, ddof=1)
        result[2:4, supported] = np.nanquantile(kept, [tail, 1-tail], axis=0)
    return result


def fit_components(energy, orders, data, reference, model, settings):
    """Input axes are pooled then resamples, Legendre order, native energy."""
    energy, orders = np.asarray(energy), np.asarray(orders)
    count = settings["replicates"]
    npeaks = len(model["peaks"])
    if (data.shape != (count + 1, len(orders), len(energy)) or len(orders) < 2 or
            orders[0] != 0 or np.any(orders % 2) or np.any(np.diff(orders) <= 0) or
            np.any(np.diff(energy) <= 0) or reference.shape != (count+1, npeaks, 182)):
        raise ValueError("Expected aligned shot draws and increasing, even Legendre orders starting at zero.")
    keep = np.isfinite(data).all(axis=(0, 1)) & np.isfinite(energy)
    energy, data = energy[keep], data[:, :, keep]
    if not len(energy):
        raise ValueError("No valid Legendre samples in this energy range.")
    if model["order_limits"] and max(p["limit"] for p in model["peaks"]) > orders[-1]:
        raise ValueError("A peak order exceeds the available inversion orders.")
    solver = ComponentFit(energy, orders, data, model)
    pooled = solver.solve(data[0], solver.start)
    stats = np.full((count+1, *pooled["stats"].shape), np.nan)
    areas = np.full((count+1, *pooled["areas"].shape), np.nan)
    stats[0], areas[0] = pooled["stats"], pooled["areas"]
    # Retain failure codes in bootstrap draw order, including rejected fits.
    status = np.zeros(count, dtype=np.int8)
    boundary_draws = np.zeros(npeaks, dtype=int)
    for i in tqdm(range(1, count+1), desc="Refitting Legendre components"):
        try:
            fit = solver.solve(data[i], pooled["shape"])
        except AmbiguousFit:
            status[i-1] = 2
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
            status[i-1] = 1
        else:
            stats[i], areas[i] = fit["stats"], fit["areas"]
            if solver.constraint is not None:
                boundary_draws += fit["angular_boundary"]
            if fit["bound"]:
                status[i-1] = 3
    valid = int(np.count_nonzero((status == 0) | (status == 3)))
    minimum = int(np.ceil(.9 * count))
    confidence = settings["confidence"]
    angles = np.arange(181)
    cos = np.cos(np.deg2rad(angles))
    basis = np.polynomial.legendre.legvander(cos, int(orders[-1]))[:, orders]
    summary = dict(energy=energy, orders=orders, observed=data[0], observed_se=data[1:].std(axis=0, ddof=1),
                   fitted_widths=np.array([[pooled["shape"][p][1], pooled["shape"][p][2] if p.stop-p.start == 3 else 0.]
                                           for p in solver.parts]),
                   total=pooled["total"], background=pooled["background"], components=pooled["components"],
                   residual=data[0] - pooled["total"], angles=angles, status=status, area_draws=areas,
                   parameter_draws=stats, stats=summarize(stats, confidence, minimum),
                   areas=summarize(areas, confidence, minimum))
    angular = areas @ basis.T
    if solver.constraint is not None:
        # Remove only roundoff at verified grid zeros, before computing intervals.
        angular[np.abs(angular) <= _ANGULAR_ZERO_RTOL * areas[:, :, :1]] = 0.
    for key, curves, mean in (("angular", angular, areas[:, :, :1]),
                              ("window", reference[:, :, 1:], reference[:, :, :1])):
        summary[key] = summarize(curves / (4*np.pi), confidence, minimum)
        normalized = np.divide(curves, mean, out=np.full_like(curves, np.nan), where=mean > 0)
        summary[key + "_normalized"] = summarize(normalized, confidence, minimum)
    diagnostics = dict(valid=valid, failed=int(sum(status == 1)), ambiguous=int(sum(status == 2)),
                       bounded=int(sum(status == 3)), pooled_bound=pooled["bound"],
                       negative=[bool(np.any(row < 0)) for row in summary["angular"][0]],
                       weighting=solver.weighting, cost=pooled["cost"], dof=int(solver.dof),
                       omitted=int((~keep).sum()))
    if solver.constraint is not None:
        diagnostics.update(angular_boundary=pooled["angular_boundary"].tolist(),
                           angular_boundary_draws=boundary_draws.tolist())
    return diagnostics, summary


def window_curves(areas, orders):
    # Use all original orders for the FWHM reference even if the fit is restricted.
    cosine = np.cos(np.deg2rad(np.arange(181)))
    basis = np.polynomial.legendre.legvander(cosine, int(orders[-1]))[:, orders]
    return np.concatenate([areas[:, :, :1], areas @ basis.T], axis=2)


def save_joint(path, meta, model, settings, energy, orders, data, reference):
    diagnostics, arrays = fit_components(energy, orders, data, reference, model, settings)
    print(f"Legendre fit: {diagnostics['valid']} valid, {diagnostics['failed']} failed, "
          f"{diagnostics['ambiguous']} ambiguous bootstrap fits.", flush=True)
    save_plot_data(path, dict(meta, joint=model, bootstrap=settings, diagnostics=diagnostics), **arrays)
