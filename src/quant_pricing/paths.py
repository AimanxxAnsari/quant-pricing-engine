"""Random numbers and price paths for Monte Carlo.

Normals come from a seeded ``numpy.random.Generator`` (PCG64) or from a scrambled Sobol
sequence pushed through the inverse normal CDF. Paths of geometric Brownian motion are built
two ways on the same normals, so the discretisation error can be measured exactly:

* exact:  S_{t+dt} = S_t exp((r - q - sigma^2 / 2) dt + sigma sqrt(dt) Z)
* Euler:  S_{t+dt} = S_t (1 + (r - q) dt + sigma sqrt(dt) Z)

The exact scheme has no time-step error at all (the log is a Brownian motion with drift). Euler
has weak order 1 (error in expectations ~ dt) and strong order 1/2 (pathwise error ~ sqrt(dt)).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri
from scipy.stats import qmc

from quant_pricing.core import BlackScholes
from quant_pricing.errors import InvalidParameterError

Scheme = Literal["exact", "euler"]
FloatArray = NDArray[np.float64]


def normals(n: int, dim: int, seed: int, sobol: bool = False) -> FloatArray:
    """An (n, dim) array of standard normals, pseudo-random or scrambled Sobol."""
    if n <= 0 or dim <= 0:
        raise InvalidParameterError(f"need n > 0 and dim > 0, got {n} and {dim}")
    if not sobol:
        return np.random.default_rng(seed).standard_normal((n, dim))
    if n & (n - 1):
        raise InvalidParameterError(f"Sobol points must come in a power of two, got {n}")
    u = qmc.Sobol(d=dim, scramble=True, seed=seed).random(n)
    # scrambling never gives exactly 0, but guard the inverse CDF against it anyway
    return np.asarray(ndtri(np.clip(u, 1e-16, 1 - 1e-16)), dtype=float)


def gbm_paths(
    model: BlackScholes, expiry: float, steps: int, z: FloatArray, scheme: Scheme = "exact"
) -> FloatArray:
    """Paths of shape (n, steps + 1) on an even grid from 0 to ``expiry``; column 0 is the spot.

    ``z`` has shape (n, steps): one standard normal per path and step.
    """
    if steps <= 0 or expiry <= 0:
        raise InvalidParameterError("need steps > 0 and expiry > 0")
    if z.ndim != 2 or z.shape[1] != steps:
        raise InvalidParameterError(f"z must have shape (n, {steps}), got {z.shape}")
    dt = expiry / steps
    mu = model.rate - model.dividend
    if scheme == "exact":
        log_steps = (mu - 0.5 * model.vol**2) * dt + model.vol * math.sqrt(dt) * z
        growth = np.exp(np.cumsum(log_steps, axis=1))
    elif scheme == "euler":
        growth = np.cumprod(1.0 + mu * dt + model.vol * math.sqrt(dt) * z, axis=1)
    else:
        raise InvalidParameterError(f"unknown scheme {scheme!r}")
    out = np.empty((z.shape[0], steps + 1))
    out[:, 0] = model.spot
    out[:, 1:] = model.spot * growth
    return out
