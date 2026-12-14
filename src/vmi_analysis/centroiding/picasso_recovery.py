"""Measured-profile candidate search for crowded central PicassoSR spots."""

from importlib.resources import files
from math import ceil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import nnls
from scipy.signal import fftconvolve
from scipy.spatial.distance import cdist

from .options import RECOVERY_CENTER_KEYS


DEFAULT_PROFILE = files("vmi_analysis").joinpath("data", "hgcm-flash-profile-187p75_ele.h5")
RECOVERY_VERSION = 4
TEMPLATE_HALF = 6
FIT_HALF = 3
BOUNDARY_MARGIN = 1.5
BOUNDARY_MATCH_DISTANCE = 1.0


def profile_path(settings):
    return Path(settings["recovery_profile"].strip() or str(DEFAULT_PROFILE)).expanduser()


def load_profile(settings):
    path = profile_path(settings)
    try:
        with h5py.File(path, "r") as source:
            dataset = source.get(settings["recovery_profile_dataset"].strip())
            if (not isinstance(dataset, h5py.Dataset) or dataset.dtype.kind not in "iuf"
                    or dataset.ndim != 2 or any(n < 3 or n % 2 == 0 for n in dataset.shape)):
                raise ValueError(f"Choose a numeric flash profile with odd height and width in {path}.")
            profile = np.asarray(dataset, dtype=float)
    except OSError as exc:
        raise ValueError(f"Cannot open the flash profile {path}.") from exc
    if not np.isfinite(profile).all() or profile.min() < 0 or profile.max() <= 0:
        raise ValueError("The flash profile must contain finite, nonnegative values and a positive peak.")
    return profile / profile.max()


def template_bank(profile):
    yy, xx = np.mgrid[-TEMPLATE_HALF:TEMPLATE_HALF+1, -TEMPLATE_HALF:TEMPLATE_HALF+1]
    x, y = xx.ravel()/TEMPLATE_HALF, yy.ravel()/TEMPLATE_HALF
    design = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    basis, _ = np.linalg.qr(design)
    cy, cx = np.array(profile.shape)//2
    phases = [(0., 0.)]
    shifts = (-.5, -.25, 0., .25, .5)
    phases.extend((dx, dy) for dy in shifts for dx in shifts if (dx, dy) != (0., 0.))
    profiles, filters, powers = [], [], []
    for dx, dy in phases:
        flash = map_coordinates(profile, (yy+cy-dy, xx+cx-dx), order=1, mode="grid-constant")
        unit = flash.ravel()
        projected = unit - basis @ (basis.T @ unit)
        power = np.linalg.norm(projected)
        if power < 1e-10:
            raise ValueError("The flash profile needs local structure for central flash recovery.")
        profiles.append(flash)
        filters.append(projected/power**2)
        powers.append(power)
    return np.array(phases), np.stack(profiles), np.stack(filters), np.asarray(powers)


class CentralRecovery:
    """Add recovered spots inside a fixed circle in native camera coordinates."""

    def __init__(self, settings, frame_shape):
        self.center = np.array([settings[key] for key in RECOVERY_CENTER_KEYS])
        self.radius = settings["recovery_radius"]
        self.amplitude = settings["recovery_min_amplitude"]
        self.separation = settings["recovery_min_separation"]
        self.frame_shape = frame_shape

        cx, cy = np.rint(self.center).astype(int)
        half = ceil(self.radius) + 12
        x0, y0 = cx-half, cy-half
        x1, y1 = cx+half+1, cy+half+1
        if x0 < 0 or y0 < 0 or x1 > frame_shape[1] or y1 > frame_shape[0]:
            raise ValueError("The central recovery circle needs at least 12 pixels of margin inside the camera frame.")
        self.crop = np.s_[y0:y1, x0:x1]
        self.origin = np.array([x0, y0])
        self.y, self.x = np.indices((2*half+1, 2*half+1))
        distance = np.hypot(self.x+x0-self.center[0], self.y+y0-self.center[1])
        self.search = distance <= self.radius+1
        radial = np.floor(distance+.5).astype(int)
        self.bands = [band for r in range(ceil(self.radius)+10) if (band := radial == r).any()]
        widths = np.array([.7, 1.35, 2.4, 4., 6., 9., 14., 22., 36., 64.])
        self.pedestal = np.exp(-.5*(distance[..., None]/widths)**2)
        self.reference = np.asarray([self.pedestal[band].mean(axis=0) for band in self.bands])
        self.phases, self.profiles, self.filters, self.powers = template_bank(load_profile(settings))
        self.kernel = self.filters[0].reshape(self.profiles[0].shape)[::-1, ::-1]

    def _candidates(self, residual):
        allowed = self.search.copy()
        half = TEMPLATE_HALF
        spots = []
        while allowed.any():
            amplitudes = fftconvolve(residual, self.kernel, mode="same")
            y, x = np.unravel_index(np.argmax(np.where(allowed, amplitudes, -np.inf)), residual.shape)
            if amplitudes[y, x] < self.amplitude:
                break
            # Always retire the seed, including for subpixel separations
            # smaller than its shift from the integer search position.
            allowed[y, x] = False
            patch = residual[y-half:y+half+1, x-half:x+half+1]
            trial = self.filters @ patch.ravel()
            shift = int(np.argmax(trial * self.powers))
            amplitude = trial[shift]
            if amplitude < self.amplitude:
                continue
            qx, qy = self.phases[shift] + [x, y]
            allowed &= (self.x-qx)**2 + (self.y-qy)**2 >= self.separation**2
            model = amplitude * self.profiles[shift]
            spots.append((x, y, qx, qy, model))
            patch -= model
        return spots

    def detect(self, frame, index, camera, convergence, iterations):
        from picasso import gaussmle

        crop = frame[self.crop].astype(float)
        if not np.isfinite(crop).all():
            raise ValueError("The central recovery crop contains nonfinite pixel values.")
        annuli = np.asarray([np.median(crop[band]) for band in self.bands])
        background = np.percentile(annuli[-6:], 25)
        coefficients, _ = nnls(self.reference, annuli-background)
        residual = crop - (background + np.einsum("ijk,k->ij", self.pedestal, coefficients))
        spots = self._candidates(residual)
        if not spots:
            return None
        coords, seeds, patches = [], [], []
        half = FIT_HALF
        center = slice(TEMPLATE_HALF-half, TEMPLATE_HALF+half+1)
        for x, y, qx, qy, model in spots:
            patch = residual[y-half:y+half+1, x-half:x+half+1] + model[center, center]
            patch = (patch-camera["Baseline"]) * camera["Sensitivity"]/camera["Gain"]
            patches.append(patch + max(0, 5-patch.min()))
            coords.append((x, y))
            seeds.append((qx, qy))

        patches = np.ascontiguousarray(patches, dtype=np.float32)
        n = len(spots)
        theta = np.zeros((n, 6), dtype=np.float32)
        crlb = np.zeros_like(theta)
        likelihood = np.zeros(n, dtype=np.float32)
        steps = np.zeros(n, dtype=np.int32)
        for i in range(n):
            try:
                gaussmle._mlefit_sigma(patches, i, theta, crlb, likelihood, steps, convergence, iterations)
            except (ZeroDivisionError, ValueError):
                theta[i] = 0
        positions = np.asarray(coords) + theta[:, :2] - half
        distance = np.linalg.norm(positions + self.origin - self.center, axis=1)
        good = (np.all(np.isfinite(theta), axis=1) & (theta[:, 4] >= .6) & (theta[:, 4] <= 3.6)
                & (np.linalg.norm(positions-seeds, axis=1) <= 1.35) & (distance < self.radius))
        if not good.any():
            return None
        x, y = (np.asarray(coords)[good] + self.origin).T
        ids = pd.DataFrame(dict(frame=index, x=x, y=y, net_gradient=np.float32(np.nan)))
        return gaussmle.locs_from_fits(ids, theta[good], crlb[good], likelihood[good], steps[good], 2*half+1)

    def merge_frame(self, standard, recovered):
        """Reconcile the fits where a flash can straddle the recovery boundary."""
        if recovered is not None:
            # Apply the cutoff to the stored coordinates as well. PicassoSR
            # rounds fit coordinates to float32 when it builds these rows.
            xy = recovered[["x", "y"]].to_numpy()
            recovered = recovered.iloc[np.linalg.norm(xy-self.center, axis=1) < self.radius]
        if standard is None or standard.empty:
            return recovered

        xy = standard[["x", "y"]].to_numpy()
        radii = np.linalg.norm(xy-self.center, axis=1)
        keep_standard = radii >= self.radius-BOUNDARY_MARGIN
        if recovered is None or recovered.empty:
            return standard.iloc[keep_standard]

        # Compare only spots close enough to the handoff to appear in both
        # outputs. Keep the standard fit outside and use the recovered fit
        # for a matched standard spot inside. Keep the standard fit in the
        # transition band when no recovered counterpart survived.
        standard_indices = np.flatnonzero(keep_standard & (radii < self.radius+BOUNDARY_MATCH_DISTANCE))
        recovered_xy = recovered[["x", "y"]].to_numpy()
        recovered_indices = np.flatnonzero(
            np.linalg.norm(recovered_xy-self.center, axis=1)
            >= self.radius-BOUNDARY_MARGIN-BOUNDARY_MATCH_DISTANCE)
        distances = cdist(xy[standard_indices], recovered_xy[recovered_indices])
        rows, cols = np.nonzero(distances <= BOUNDARY_MATCH_DISTANCE)
        matched_standard, matched_recovered = set(), set()
        keep_recovered = np.ones(len(recovered), dtype=bool)
        for pair in np.argsort(distances[rows, cols], kind="stable"):
            i, j = standard_indices[rows[pair]], recovered_indices[cols[pair]]
            if i in matched_standard or j in matched_recovered:
                continue
            matched_standard.add(i)
            matched_recovered.add(j)
            if radii[i] >= self.radius:
                keep_recovered[j] = False
            else:
                keep_standard[i] = False
        return pd.concat((standard.iloc[keep_standard], recovered.iloc[keep_recovered]), ignore_index=True)
