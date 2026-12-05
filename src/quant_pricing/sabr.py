"""SABR: Hagan's implied-vol approximation, Obloj's correction, density check and fitting.

Dynamics of the forward (no drift; rates only discount):

    dF = a F^beta dW_1,   da = nu a dW_2,   d<W_1, W_2> = rho dt,   a_0 = alpha

**Hagan et al. (2002)** approximate the Black-76 implied vol as I0(K) (1 + I1 T) with

    I1 = (1 - beta)^2 alpha^2 / (24 (F K)^(1 - beta)) + rho beta nu alpha / (4 (F K)^((1-beta)/2))
         + (2 - 3 rho^2) nu^2 / 24

    I0_Hagan = alpha / ((F K)^((1-beta)/2) (1 + (1-beta)^2 L^2 / 24 + (1-beta)^4 L^4 / 1920))
               * z / x(z),   z = nu / alpha (F K)^((1-beta)/2) L,   L = ln(F / K)

with x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)).

**Obloj (2008)** shows Hagan's leading term I0 is not the exact small-time limit when beta < 1,
and replaces it with

    I0_Obloj = nu L / x(z),   z = nu (F^(1-beta) - K^(1-beta)) / (alpha (1 - beta))

(z = nu L / alpha when beta = 1, where the two formulas agree). Both blow up the wrong way at
low strikes for long expiries: the call prices they imply stop being convex in K, i.e. the
density goes negative. ``density`` measures that from prices on a strike grid.

At the money z -> 0 and x(z) -> 0; z / x(z) is then taken from its series 1 - rho z / 2 + ...
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.special import ndtr

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.paths import FloatArray

Formula = Literal["obloj", "hagan"]
SERIES_Z = 1e-6  # below this |z|, use the series for z / x(z)


@dataclass(frozen=True)
class SabrParams:
    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.alpha, self.beta, self.rho, self.nu)):
            raise InvalidParameterError("SABR parameters must be finite")
        if self.alpha <= 0 or self.nu < 0 or not 0 <= self.beta <= 1 or not -1 < self.rho < 1:
            raise InvalidParameterError("SABR needs alpha > 0, nu >= 0, 0 <= beta <= 1, |rho| < 1")


def _z_over_x(z: FloatArray, rho: float) -> FloatArray:
    small = np.abs(z) < SERIES_Z
    zs = np.where(small, 1.0, z)  # placeholder away from zero, to keep the log finite
    x = np.log((np.sqrt(1 - 2 * rho * zs + zs * zs) + zs - rho) / (1 - rho))
    series = 1 - 0.5 * rho * z + (2 - 3 * rho * rho) * z * z / 12
    return np.asarray(np.where(small, series, zs / x), dtype=float)


def implied_vol(
    forward: float, strike: ArrayLike, expiry: float, p: SabrParams, formula: Formula = "obloj"
) -> FloatArray:
    """Black-76 implied vol of SABR at each strike (strikes > 0)."""
    k = np.asarray(strike, dtype=float)
    if forward <= 0 or np.any(~(k > 0)) or expiry < 0:
        raise InvalidParameterError("SABR vols need forward, strikes > 0 and expiry >= 0")
    f, b, a, r, n = forward, p.beta, p.alpha, p.rho, p.nu
    fk = (f * k) ** ((1 - b) / 2)
    log_fk = np.log(f / k)
    i1 = (
        (1 - b) ** 2 * a * a / (24 * fk * fk)
        + r * b * n * a / (4 * fk)
        + (2 - 3 * r * r) * n * n / 24
    )
    if n == 0:
        # no vol of vol: CEV; both formulas reduce to the Hagan prefactor
        lead = a / (fk * (1 + (1 - b) ** 2 * log_fk**2 / 24 + (1 - b) ** 4 * log_fk**4 / 1920))
    elif formula == "hagan":
        z = n / a * fk * log_fk
        denom = fk * (1 + (1 - b) ** 2 * log_fk**2 / 24 + (1 - b) ** 4 * log_fk**4 / 1920)
        lead = a / denom * _z_over_x(z, r)
    elif formula == "obloj":
        if b < 1:
            z = n * (f ** (1 - b) - k ** (1 - b)) / (a * (1 - b))
        else:
            z = n * log_fk / a
        # nu L / x(z) = (nu L / z) (z / x(z)); nu L / z -> alpha / F^(beta-1)-type limit at L = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(np.abs(log_fk) < 1e-12, a * f ** (b - 1), n * log_fk / z)
        lead = ratio * _z_over_x(z, r)
    else:
        raise InvalidParameterError(f"unknown formula {formula!r}")
    return np.asarray(lead * (1 + i1 * expiry), dtype=float)


def _black_call(f: float, k: FloatArray, t: float, vol: FloatArray) -> FloatArray:
    sd = vol * math.sqrt(t)
    d1 = np.log(f / k) / sd + 0.5 * sd
    return np.asarray(f * ndtr(d1) - k * ndtr(d1 - sd), dtype=float)


def density(
    forward: float, strikes: ArrayLike, expiry: float, p: SabrParams, formula: Formula = "obloj"
) -> FloatArray:
    """Risk-neutral density of F_T at the interior points of an evenly spaced strike grid,
    d2C/dK2 by central differences of undiscounted call prices. Negative values mean butterfly
    arbitrage in the formula."""
    k = np.asarray(strikes, dtype=float)
    h = np.diff(k)
    if k.ndim != 1 or k.size < 3 or not np.allclose(h, h[0]):
        raise InvalidParameterError("density needs an evenly spaced grid of at least 3 strikes")
    c = _black_call(forward, k, expiry, implied_vol(forward, k, expiry, p, formula))
    return np.asarray((c[2:] - 2 * c[1:-1] + c[:-2]) / h[0] ** 2, dtype=float)


@dataclass(frozen=True)
class SabrFit:
    params: SabrParams
    rmse_vol_pts: float


def fit_sabr(
    forward: float,
    strikes: ArrayLike,
    expiry: float,
    vols: ArrayLike,
    beta: float,
    weight: ArrayLike | None = None,
    formula: Formula = "obloj",
) -> SabrFit:
    """Fit alpha, rho, nu to one expiry's vols with beta fixed (the usual practice: beta and
    rho both tilt the smile, so fitting both is poorly determined)."""
    k, v = np.asarray(strikes, dtype=float), np.asarray(vols, dtype=float)
    w = np.ones_like(k) if weight is None else np.asarray(weight, dtype=float)
    if k.ndim != 1 or k.shape != v.shape or k.shape != w.shape or k.size < 3:
        raise InvalidParameterError("strikes, vols and weight: 1-d, same length, at least 3")
    if np.any(~(v > 0)) or np.any(~(w > 0)) or expiry <= 0:
        raise InvalidParameterError("vols and weights must be positive, expiry > 0")
    atm = float(v[np.argmin(np.abs(np.log(k / forward)))])
    alpha0 = atm * forward ** (1 - beta)

    def residual(x: FloatArray) -> FloatArray:
        p = SabrParams(float(x[0]), beta, float(x[1]), float(x[2]))
        return np.asarray((implied_vol(forward, k, expiry, p, formula) - v) * w, dtype=float)

    lower, upper = [alpha0 * 1e-3, -0.999, 0.0], [alpha0 * 1e3, 0.999, 50.0]
    best = None
    for rho0, nu0 in ((-0.3, 1.0), (0.0, 3.0), (0.3, 0.5)):
        res = least_squares(residual, [alpha0, rho0, nu0], bounds=(lower, upper),
                            xtol=1e-12, ftol=1e-12, gtol=1e-12)  # fmt: skip
        if best is None or res.cost < best.cost:
            best = res
    if best is None or not best.success:
        raise ConvergenceError("SABR fit failed")
    p = SabrParams(float(best.x[0]), beta, float(best.x[1]), float(best.x[2]))
    err = implied_vol(forward, k, expiry, p, formula) - v
    return SabrFit(p, float(np.sqrt(np.mean(err**2)) * 100))


def monte_carlo_calls(
    forward: float,
    strikes: ArrayLike,
    expiry: float,
    p: SabrParams,
    steps: int,
    paths: int,
    seed: int,
) -> tuple[FloatArray, FloatArray]:
    """Undiscounted call prices and standard errors by simulation, as a reference for the
    formulas. The vol a_t is lognormal and stepped exactly; F takes Euler steps with a_t from the
    start of the step and is absorbed at zero (for beta < 1 the forward can reach zero). Euler
    is biased at low strikes, where paths near zero matter; the study reports how much the
    result moves when the steps are halved."""
    k = np.asarray(strikes, dtype=float)
    if steps < 1 or paths < 2 or expiry <= 0:
        raise InvalidParameterError("need steps >= 1, paths >= 2 and expiry > 0")
    rng = np.random.default_rng(seed)
    dt = expiry / steps
    f = np.full(paths, float(forward))
    a = np.full(paths, p.alpha)
    root = math.sqrt(1 - p.rho**2)
    for _ in range(steps):
        z1, z2 = rng.standard_normal(paths), rng.standard_normal(paths)
        dw = math.sqrt(dt) * (p.rho * z2 + root * z1)
        f = np.maximum(f + a * f**p.beta * dw, 0.0)  # zero stays zero: absorbed
        a = a * np.exp(p.nu * math.sqrt(dt) * z2 - 0.5 * p.nu**2 * dt)
    pay = np.maximum(f[:, None] - k[None, :], 0.0)
    return (
        np.asarray(pay.mean(axis=0), dtype=float),
        np.asarray(pay.std(axis=0, ddof=1) / math.sqrt(paths), dtype=float),
    )
