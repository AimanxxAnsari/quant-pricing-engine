"""Dupire local volatility from an implied total-variance surface, and the forward PDE that
reprices from it.

**Local variance** (Gatheral's form of Dupire's formula, zero rates, forward measure): with
w(k, T) the total implied variance at log-moneyness k = ln(K / F) and expiry T,

    sigma_loc^2(k, T) = (dw/dT) / g(k, T)
    g = (1 - k w_k / (2 w))^2 - w_k^2 / 4 (1 / w + 1 / 4) + w_kk / 2

g is the same function as the butterfly test in ``svi``, so local variance exists exactly where
the surface has no butterfly arbitrage (g > 0) and no calendar arbitrage (dw/dT >= 0).

**Surfaces in T.** The fits give slices at listed expiries; local vol needs w at every T:

* ``SsviTimeSurface``: theta(T) linear between the fitted (T_i, theta_i), from theta = 0 at
  T = 0, and continued with the last slope. theta stays non-decreasing, so with SSVI's bounds
  the surface stays arbitrage free at every T, and w_T comes in closed form.
* ``SviTimeSurface``: w linear in T at fixed k between SVI slices (w_1 T / T_1 before the first).
  If two slices cross at some k, w_T < 0 there and local variance does not exist.

**Forward Dupire PDE.** Undiscounted calls C(y, T) on y = ln(K / F), F = 1, satisfy

    C_T = 1/2 sigma_loc^2(y, T) (C_yy - C_y),   C(y, 0) = max(1 - e^y, 0)

so one sweep forward in T gives calls for every strike and expiry. Crank-Nicolson on a uniform
y grid with the local variance taken at the middle of each step. The payoff kink at T = 0 would
make Crank-Nicolson ring, so the first steps are fully implicit at half size (Rannacher), as in
the S2 PDE. Boundaries: C = 1 - e^y at the low end, 0 at the high end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.ssvi import SsviSurface
from quant_pricing.svi import SviParams, derivatives

Derivs = tuple[FloatArray, FloatArray, FloatArray, FloatArray]


class TotalVarianceSurface(Protocol):
    def derivs(self, k: FloatArray, t: float) -> Derivs:
        """w, dw/dk, d2w/dk2 and dw/dT at log-moneyness k and expiry t > 0."""
        ...


def _segment(times: tuple[float, ...], t: float) -> int:
    """Index i with times[i - 1] <= t < times[i] (times[-1] = 0 implied); last segment beyond."""
    return min(int(np.searchsorted(times, t, side="right")), len(times) - 1)


@dataclass(frozen=True)
class SsviTimeSurface:
    surface: SsviSurface

    def theta(self, t: float) -> tuple[float, float]:
        """theta(T) and dtheta/dT, piecewise linear through (0, 0) and the fitted points."""
        ts = (0.0, *self.surface.expiry)
        th = (0.0, *self.surface.theta)
        i = max(_segment(ts, t), 1)
        slope = (th[i] - th[i - 1]) / (ts[i] - ts[i - 1])
        return th[i - 1] + slope * (t - ts[i - 1]), slope

    def derivs(self, k: FloatArray, t: float) -> Derivs:
        s = self.surface
        th, dth = self.theta(t)
        r, g = s.rho, s.gamma
        ph = float(s.phi(th))
        dph = ph * (-g / th - (1 - g) / (1 + th))  # d phi / d theta
        x = ph * k + r
        root = np.sqrt(x * x + 1 - r * r)
        w = th / 2 * (1 + r * ph * k + root)
        w_k = th / 2 * (r * ph + ph * x / root)
        w_kk = th / 2 * ph * ph * (1 - r * r) / root**3
        dw_dth = w / th + th / 2 * (r * k * dph + x * k * dph / root)
        return w, w_k, w_kk, dw_dth * dth


@dataclass(frozen=True)
class SviTimeSurface:
    """SVI slices at increasing expiries, w linear in T between them at fixed k."""

    expiry: tuple[float, ...]
    slices: tuple[SviParams, ...]

    def __post_init__(self) -> None:
        if len(self.expiry) != len(self.slices) or not self.expiry:
            raise InvalidParameterError("one SVI slice per expiry")
        if any(np.diff(self.expiry) <= 0) or self.expiry[0] <= 0:
            raise InvalidParameterError("expiries must be positive and increasing")

    def derivs(self, k: FloatArray, t: float) -> Derivs:
        if t < self.expiry[0] or len(self.expiry) == 1:
            # scale the first slice from zero (also beyond it, if it is the only one)
            w, w1, w2 = derivatives(k, self.slices[0])
            c = t / self.expiry[0]
            return c * w, c * w1, c * w2, w / self.expiry[0]
        i = max(_segment(self.expiry, t), 1)
        t0, t1 = self.expiry[i - 1], self.expiry[i]
        a, b = derivatives(k, self.slices[i - 1]), derivatives(k, self.slices[i])
        c = (t - t0) / (t1 - t0)
        mix = [(1 - c) * x + c * y for x, y in zip(a, b, strict=True)]
        return mix[0], mix[1], mix[2], (b[0] - a[0]) / (t1 - t0)


def local_variance(surface: TotalVarianceSurface, k: ArrayLike, t: float) -> FloatArray:
    """sigma_loc^2 at log-moneyness k and expiry t; NaN where it does not exist (dw/dT < 0 or
    g <= 0: the surface has arbitrage there)."""
    kk = np.asarray(k, dtype=float)
    w, w_k, w_kk, w_t = surface.derivs(kk, t)
    g = (1 - kk * w_k / (2 * w)) ** 2 - w_k**2 / 4 * (1 / w + 0.25) + w_kk / 2
    ok = (w_t >= 0) & (g > 0) & (w > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(ok, w_t / g, np.nan), dtype=float)


def log_moneyness_paths(
    surface: TotalVarianceSurface, times: ArrayLike, steps_per_year: int, paths: int, seed: int
) -> FloatArray:
    """ln(S_t / F(0, t)) at each of ``times`` under Dupire local vol (Euler in log space, local
    variance read at the current log-moneyness). Shape (paths, len(times)). Euler leaves a
    small bias of order dt; NaN local variance (arbitrage in the surface) raises."""
    t = np.asarray(times, dtype=float)
    if t.size == 0 or t[0] <= 0 or np.any(np.diff(t) <= 0) or paths < 2 or steps_per_year < 1:
        raise InvalidParameterError("need increasing positive times, paths >= 2, steps >= 1")
    rng = np.random.default_rng(seed)
    x = np.zeros(paths)
    out = np.empty((paths, t.size))
    prev, now = 0.0, 0.0
    for j, tj in enumerate(t):
        n = max(1, math.ceil((tj - prev) * steps_per_year))
        dt = (tj - prev) / n
        for _ in range(n):
            # local variance at the start of the step (at t = 0 use a tiny positive time)
            var = local_variance(surface, x, max(now, 1e-6))
            if not np.all(np.isfinite(var)):
                raise InvalidParameterError("local variance undefined on a path (arbitrage)")
            x += -0.5 * var * dt + np.sqrt(var * dt) * rng.standard_normal(paths)
            now += dt
        out[:, j] = x
        prev = tj
    return out


@dataclass(frozen=True)
class PdeGrid:
    """y in [-half_width, half_width] with ``points`` nodes; ``steps_per_year`` time steps
    (at least ``min_steps`` per segment between output expiries)."""

    half_width: float = 3.0
    points: int = 801
    steps_per_year: int = 400
    min_steps: int = 20
    rannacher: int = 2


def forward_dupire_calls(
    surface: TotalVarianceSurface, expiries: ArrayLike, grid: PdeGrid | None = None
) -> tuple[FloatArray, dict[float, FloatArray]]:
    """Undiscounted calls on F = 1 at every grid y for each requested expiry, by the forward
    Dupire PDE. Returns (y, {T: C(y, T)}). Raises if local variance does not exist somewhere
    on the grid, since the PDE would then be meaningless."""
    g = grid or PdeGrid()
    targets = sorted(float(t) for t in np.atleast_1d(np.asarray(expiries, dtype=float)))
    if not targets or targets[0] <= 0 or g.points < 5:
        raise InvalidParameterError("need positive expiries and a grid of at least 5 points")
    y = np.linspace(-g.half_width, g.half_width, g.points)
    h = y[1] - y[0]
    c = np.maximum(1 - np.exp(y), 0.0)
    out: dict[float, FloatArray] = {}
    t, first = 0.0, True
    for target in targets:
        n = max(g.min_steps, math.ceil((target - t) * g.steps_per_year))
        dts = [(target - t) / n] * n
        if first and g.rannacher:
            # split the first steps in half and do them fully implicit (Rannacher)
            dts = [dts[0] / 2] * (2 * g.rannacher) + dts[g.rannacher :]
        for j, dt in enumerate(dts):
            theta = 1.0 if first and j < 2 * g.rannacher else 0.5
            var = local_variance(surface, y, t + dt / 2)
            if not np.all(np.isfinite(var)):
                bad = y[~np.isfinite(var)]
                raise InvalidParameterError(
                    f"local variance does not exist at T = {t + dt / 2:.4f} for y in "
                    f"[{bad.min():.3f}, {bad.max():.3f}]"
                )
            c = _step(c, y, h, var, dt, theta)
            t += dt
        first = False
        out[target] = c.copy()
    return y, out


def _step(
    c: FloatArray, y: FloatArray, h: float, var: FloatArray, dt: float, theta: float
) -> FloatArray:
    """One theta-scheme step of C_T = 1/2 var (C_yy - C_y) on interior nodes."""
    a = 0.5 * var * (1 / h**2 + 0.5 / h)  # coefficient of C_{j-1}
    b = -var / h**2  # of C_j
    cc = 0.5 * var * (1 / h**2 - 0.5 / h)  # of C_{j+1}
    lc = np.zeros_like(c)
    lc[1:-1] = a[1:-1] * c[:-2] + b[1:-1] * c[1:-1] + cc[1:-1] * c[2:]
    rhs = c + (1 - theta) * dt * lc
    lo_bc, hi_bc = 1 - math.exp(y[0]), 0.0
    n = c.size
    ab = np.zeros((3, n))
    ab[1, :] = 1.0
    ab[0, 2:] = -theta * dt * cc[1:-1]
    ab[1, 1:-1] = 1 - theta * dt * b[1:-1]
    ab[2, :-2] = -theta * dt * a[1:-1]
    rhs[0], rhs[-1] = lo_bc, hi_bc
    return np.asarray(solve_banded((1, 1), ab, rhs), dtype=float)


def prices_at(y: FloatArray, calls: FloatArray, k: ArrayLike) -> FloatArray:
    """Calls at log-moneyness k by cubic interpolation of the PDE solution."""
    return np.asarray(CubicSpline(y, calls)(np.asarray(k, dtype=float)), dtype=float)
