"""SSVI: a whole volatility surface with no static arbitrage by construction.

Gatheral and Jacquier (2014, section 4) write the total variance of every expiry as

    w(k, theta) = theta / 2 * (1 + rho phi(theta) k + sqrt((phi(theta) k + rho)^2 + 1 - rho^2))

where theta_t is the at-the-money total variance of expiry t and phi is a curvature function.
We use their power law

    phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma))

Their Remark 4.4: with theta_t non-decreasing in t, 0 < gamma <= 1/2 and eta (1 + |rho|) <= 2,
the surface has neither calendar nor butterfly arbitrage. The fit imposes exactly that:

* theta_1 > 0 and each later theta is the previous one plus a non-negative step;
* gamma in (0, 1/2];
* eta = 2 u / (1 + |rho|) with u in (0, 1].

So every fitted surface is arbitrage free, and the price paid is fit quality: one rho and one
curvature function for all expiries. Each SSVI slice is a raw SVI slice
(``slice_params`` gives the mapping, Gatheral and Jacquier Lemma 3.2 / section 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.svi import SviParams

MAX_GAMMA = 0.5


@dataclass(frozen=True)
class SsviSurface:
    """rho, eta, gamma shared by all expiries; theta[i] is the ATM total variance of
    expiry[i] (years, increasing)."""

    rho: float
    eta: float
    gamma: float
    expiry: tuple[float, ...]
    theta: tuple[float, ...]

    def __post_init__(self) -> None:
        if not -1 < self.rho < 1 or self.eta <= 0 or not 0 < self.gamma <= MAX_GAMMA:
            raise InvalidParameterError("SSVI needs |rho| < 1, eta > 0, 0 < gamma <= 1/2")
        if len(self.expiry) != len(self.theta) or not self.theta:
            raise InvalidParameterError("one theta per expiry")
        if any(t <= 0 for t in self.theta) or any(np.diff(self.theta) < 0):
            raise InvalidParameterError("theta must be positive and non-decreasing")

    @property
    def arbitrage_free(self) -> bool:
        """Gatheral-Jacquier Remark 4.4 holds (always true for a surface from ``fit_ssvi``)."""
        return self.eta * (1 + abs(self.rho)) <= 2 + 1e-12

    def phi(self, theta: ArrayLike) -> FloatArray:
        th = np.asarray(theta, dtype=float)
        return np.asarray(self.eta / (th**self.gamma * (1 + th) ** (1 - self.gamma)), dtype=float)

    def total_variance(self, k: ArrayLike, i: int) -> FloatArray:
        """w(k) on expiry ``i``."""
        th = self.theta[i]
        pk = float(self.phi(th)) * np.asarray(k, dtype=float)
        r = self.rho
        return np.asarray(th / 2 * (1 + r * pk + np.sqrt((pk + r) ** 2 + 1 - r * r)), dtype=float)

    def slice_params(self, i: int) -> SviParams:
        """The same slice in raw SVI form."""
        th, r = self.theta[i], self.rho
        ph = float(self.phi(th))
        root = math.sqrt(1 - r * r)
        return SviParams(a=th / 2 * (1 - r * r), b=th * ph / 2, rho=r, m=-r / ph, s=root / ph)


def _surface(x: FloatArray, expiry: tuple[float, ...]) -> SsviSurface:
    rho, u, gamma = float(x[0]), float(x[1]), float(x[2])
    theta = np.cumsum(x[3:])
    return SsviSurface(rho, 2 * u / (1 + abs(rho)), gamma, expiry, tuple(float(t) for t in theta))


def fit_ssvi(
    k: ArrayLike,
    w: ArrayLike,
    slice_index: ArrayLike,
    expiry: ArrayLike,
    weight: ArrayLike | None = None,
) -> SsviSurface:
    """Fit SSVI to total variances ``w`` at log-moneyness ``k``.

    slice_index[j] says which expiry (0-based index into the increasing ``expiry`` array,
    years) quote j belongs to; weight is on the error in w (default 1).
    """
    kk, ww = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    idx = np.asarray(slice_index, dtype=int)
    tt = tuple(float(t) for t in np.asarray(expiry, dtype=float))
    wt = np.ones_like(kk) if weight is None else np.asarray(weight, dtype=float)
    if not (kk.shape == ww.shape == idx.shape == wt.shape) or kk.ndim != 1:
        raise InvalidParameterError("k, w, slice_index and weight must have the same length")
    if any(np.diff(tt) <= 0) or idx.min() < 0 or idx.max() >= len(tt):
        raise InvalidParameterError("expiries must increase and every quote needs one")
    if np.any(~(ww > 0)) or np.any(~(wt > 0)):
        raise InvalidParameterError("w and weight must be positive")
    n = len(tt)
    # start theta from the quote nearest the money on each slice, made non-decreasing
    atm = np.array([ww[idx == i][np.argmin(np.abs(kk[idx == i]))] for i in range(n)])
    atm = np.maximum.accumulate(atm)
    steps = np.diff(atm, prepend=0.0)
    steps[0] = max(steps[0], 1e-6)

    def residual(x: FloatArray) -> FloatArray:
        theta = np.cumsum(x[3:])[idx]
        rho, eta, gamma = x[0], 2 * x[1] / (1 + abs(x[0])), x[2]
        phi = eta / (theta**gamma * (1 + theta) ** (1 - gamma))
        pk = phi * kk
        model = theta / 2 * (1 + rho * pk + np.sqrt((pk + rho) ** 2 + 1 - rho * rho))
        return np.asarray((model - ww) * wt, dtype=float)

    lower = np.r_[-0.999, 1e-6, 1e-6, 1e-8, np.zeros(n - 1)]
    upper = np.r_[0.999, 1.0, MAX_GAMMA, np.full(n, np.inf)]
    best = None
    for rho0 in (-0.5, 0.0, 0.5):
        for u0 in (0.3, 0.9):
            x0 = np.r_[rho0, u0, 0.4, np.maximum(steps, 1e-8)]
            res = least_squares(residual, np.clip(x0, lower, upper), bounds=(lower, upper),
                                xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)  # fmt: skip
            if best is None or res.cost < best.cost:
                best = res
    if best is None or not best.success:
        raise ConvergenceError("SSVI fit failed")
    return _surface(best.x, tt)
