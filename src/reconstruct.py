"""Confocal Quasi-Fresnel reconstruction. All distances are in metres."""
from time import perf_counter

import numpy as np
from scipy.signal import wiener


def reconstruct(data, s=None, wiener_size=None, refine_ds=None, compute_depth=False):
    """Return normalized albedo or (albedo, depth). See README for data fields."""
    v = np.asarray(data["meas"])
    width = data["wall_size"]
    dr = 3e8 * data["bin_resolution"] / 2
    if (v.ndim != 3 or v.shape[0] != v.shape[1] or min(v.shape) < 1
            or not np.issubdtype(v.dtype, np.floating)):
        raise ValueError("meas must be a real floating-point N x N x Nt array")
    n, _, nt = v.shape
    if s is None:
        s = max(width / np.sqrt(4*np.pi*n), 0.5*np.sqrt(dr**2*nt/(0.2*np.pi)))
    for value in (width, dr, s, refine_ds):
        if value is not None and not (np.isfinite(value) and value > 0):
            raise ValueError("Geometry, s and refinement increment must be positive")
    if wiener_size is not None and (not isinstance(wiener_size, int) or wiener_size < 1):
        raise ValueError("wiener_size must be a positive integer")
    r = np.arange(nt) * dr
    power = 4 if data["is_diffuse"] else 2
    coords = np.linspace(-width, width, 2*n)
    # MATLAB conv2(..., 'same') starts at zero-based index n for a 2*n kernel.
    indices = n + np.subtract.outer(np.arange(n), np.arange(n))

    def field(z):
        weights = np.exp(-r**2 / (2*z**2)) * r**power
        integrated = np.einsum("ijt,t->ij", v, weights)
        kernel = np.exp(coords**2 / (2*z**2))[indices]
        return kernel @ integrated @ kernel.T

    sigma = (1-1j)*s
    start = perf_counter()
    base = field(sigma)
    albedo = np.abs(base)
    peak = albedo.max()
    if peak > 0:
        albedo /= peak
        if wiener_size is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                albedo = wiener(albedo, (wiener_size, wiener_size))
            albedo[~np.isfinite(albedo)] = 0
    if compute_depth:
        step = 1e-7*(1-1j)
        derivative = (field(sigma+step) - base) / step
        with np.errstate(divide="ignore", invalid="ignore"):
            depth_sq = np.abs(sigma**3 * derivative / base)
            if refine_ds is not None:
                z = sigma + refine_ds*(1-1j)
                omega = (1j/(2*z**2) - 1j/(2*sigma**2)).real
                phase = np.angle(field(z) / base)
                cycles = (omega*depth_sq - phase) / (2*np.pi)
                turns = np.sign(cycles)*np.floor(np.abs(cycles)+0.5)
                depth_sq = np.maximum(phase + 2*np.pi*turns, 0) / omega
        depth = np.sqrt(depth_sq)
        depth[~np.isfinite(depth)] = 0
    elapsed = perf_counter() - start
    print(f'Elapsed time is {elapsed:.6f} seconds.')
    return (albedo, depth) if compute_depth else albedo
