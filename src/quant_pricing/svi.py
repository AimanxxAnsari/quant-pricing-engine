"""Raw SVI smiles: fitting, the butterfly-arbitrage test and the implied density.

Gatheral's raw SVI gives the total implied variance w = sigma^2 T of one expiry as a function of
log-moneyness k = ln(K / F):

    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2))

with b >= 0, |rho| < 1, s > 0 (called sigma in the papers; ``s`` here to avoid confusion with
the implied vol). The wings are straight lines of slope b (1 - rho) on the left and b (1 + rho)
on the right; Lee's moment formula caps both at 2, so b (1 + |rho|) <= 2.

**Butterfly arbitrage** (Gatheral and Jacquier 2014, section 2): the risk-neutral density of k is

    p(k) = g(k) / sqrt(2 pi w) * exp(-d_minus^2 / 2),   d_minus = -k / sqrt(w) - sqrt(w) / 2
    g(k) = (1 - k w' / (2 w))^2 - w'^2 / 4 (1 / w + 1 / 4) + w'' / 2

so a slice is free of butterfly arbitrage exactly when g >= 0 everywhere. Raw SVI fitted
without care can have g < 0 (a negative density, so some butterfly spread has a negative price).

**Fitting** starts from the quasi-explicit idea (Zeliade 2009, De Marco and Martini): for fixed
(m, s), with y = (k - m) / s, w = a + d y + c sqrt(y^2 + 1) is linear in (a, c, d) =
(a, b s, rho b s), so a grid of (m, s) pairs gives starting points by plain linear least
squares. The best few are then polished in all five parameters by bounded least squares, after
a change of variables that turns Lee's wing bound and w >= 0 into box bounds (``_to_free``).
``fit_svi(..., no_butterfly=True)`` then refits all five parameters with g(k) >= 0 imposed on
a grid (SLSQP), and optionally no crossing with the previous expiry, which is how the
arbitrage-free fit is obtained.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import NonlinearConstraint, least_squares, minimize

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.paths import FloatArray

LEE_MAX_SLOPE = 2.0  # largest wing slope of total variance (Lee 2004)
G_GRID_POINTS = 401
G_TOLERANCE = 1e-10  # g below -this counts as arbitrage (rounding noise is around 1e-14)
RHO_MAX = 0.999
START_GRID = 15  # quasi-explicit starts: START_GRID^2 (m, s) pairs
POLISH_STARTS = 3


@dataclass(frozen=True)
class SviParams:
    """Raw SVI parameters for one expiry (total variance, not vol)."""

    a: float
    b: float
    rho: float
    m: float
    s: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.a, self.b, self.rho, self.m, self.s)):
            raise InvalidParameterError("SVI parameters must be finite")
        if self.b < 0 or not -1 < self.rho < 1 or self.s <= 0:
            raise InvalidParameterError("SVI needs b >= 0, |rho| < 1 and s > 0")
        if self.min_variance < -1e-12:
            raise InvalidParameterError(
                f"SVI total variance goes negative (minimum {self.min_variance:.3g})"
            )

    @property
    def min_variance(self) -> float:
        """Lowest total variance on the smile: a + b s sqrt(1 - rho^2)."""
        return self.a + self.b * self.s * math.sqrt(1 - self.rho**2)

    @property
    def wing_slopes(self) -> tuple[float, float]:
        """Slopes of w in k far to the left and far to the right (Lee: each at most 2)."""
        return self.b * (1 - self.rho), self.b * (1 + self.rho)

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return self.a, self.b, self.rho, self.m, self.s


def total_variance(k: ArrayLike, p: SviParams) -> FloatArray:
    x = np.asarray(k, dtype=float) - p.m
    return np.asarray(p.a + p.b * (p.rho * x + np.sqrt(x * x + p.s * p.s)), dtype=float)


def derivatives(k: ArrayLike, p: SviParams) -> tuple[FloatArray, FloatArray, FloatArray]:
    """w, dw/dk and d2w/dk2 in closed form."""
    x = np.asarray(k, dtype=float) - p.m
    r = np.sqrt(x * x + p.s * p.s)
    w = p.a + p.b * (p.rho * x + r)
    return w, p.b * (p.rho + x / r), p.b * p.s * p.s / r**3


def g_function(k: ArrayLike, p: SviParams) -> FloatArray:
    """Gatheral-Jacquier g(k); the slice has no butterfly arbitrage iff g >= 0 everywhere."""
    kk = np.asarray(k, dtype=float)
    w, w1, w2 = derivatives(kk, p)
    return np.asarray(
        (1 - kk * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2, dtype=float
    )


def density(k: ArrayLike, p: SviParams) -> FloatArray:
    """Risk-neutral density of k = ln(S_T / F) implied by the slice (integrates to 1 when the
    slice is arbitrage free)."""
    kk = np.asarray(k, dtype=float)
    w = total_variance(kk, p)
    d_minus = -kk / np.sqrt(w) - np.sqrt(w) / 2
    return np.asarray(
        g_function(kk, p) / np.sqrt(2 * math.pi * w) * np.exp(-0.5 * d_minus**2), dtype=float
    )


def check_grid(k: ArrayLike, half_width: float = 2.0) -> FloatArray:
    """Grid on which g is checked: the data range plus ``half_width`` on each side, since
    arbitrage in the wings beyond the last quote is still arbitrage."""
    kk = np.asarray(k, dtype=float)
    lo = min(float(kk.min()), 0.0) - half_width
    hi = max(float(kk.max()), 0.0) + half_width
    return np.linspace(lo, hi, G_GRID_POINTS)


def min_g(p: SviParams, grid: ArrayLike) -> float:
    return float(np.min(g_function(grid, p)))


def calendar_violation(earlier: SviParams, later: SviParams, grid: ArrayLike) -> float:
    """Largest amount by which the earlier slice's total variance exceeds the later one's on
    ``grid`` (0 when there is no calendar arbitrage: total variance must not fall with T)."""
    gap = total_variance(grid, earlier) - total_variance(grid, later)
    return float(max(np.max(gap), 0.0))


# --- fitting ---------------------------------------------------------------------------------


def _inner(k: FloatArray, w: FloatArray, weight: FloatArray, m: float, s: float) -> FloatArray:
    """Best (a, c, d) for fixed (m, s) by weighted linear least squares (unconstrained)."""
    y = (k - m) / s
    basis = np.column_stack([np.ones_like(y), np.sqrt(y * y + 1), y]) * weight[:, None]
    z, *_ = np.linalg.lstsq(basis, w * weight, rcond=None)
    return np.asarray(z, dtype=float)


def _to_free(p: tuple[float, float, float, float, float]) -> FloatArray:
    """Raw (a, b, rho, m, s) to the fitting variables (v, u, rho, m, s), clipped into bounds:
    b = LEE_MAX_SLOPE u / (1 + |rho|) with 0 <= u <= 1 (Lee), a = v - b s sqrt(1 - rho^2) with
    v >= 0 (v is the minimum total variance). So every constraint becomes a box bound."""
    a, b, rho, m, s = p
    rho = float(np.clip(rho, -RHO_MAX, RHO_MAX))
    b = max(b, 0.0)
    u = min(b * (1 + abs(rho)) / LEE_MAX_SLOPE, 1.0)
    b = LEE_MAX_SLOPE * u / (1 + abs(rho))
    v = max(a + b * s * math.sqrt(1 - rho * rho), 0.0)
    return np.array([v, u, rho, m, s])


def _from_free(x: FloatArray) -> tuple[float, float, float, float, float]:
    v, u, rho, m, s = (float(t) for t in x)
    b = LEE_MAX_SLOPE * u / (1 + abs(rho))
    return v - b * s * math.sqrt(1 - rho * rho), b, rho, m, s


def _raw_w(p: tuple[float, float, float, float, float], k: FloatArray) -> FloatArray:
    a, b, rho, m, s = p
    x = k - m
    return np.asarray(a + b * (rho * x + np.sqrt(x * x + s * s)), dtype=float)


def _fit_raw(k: FloatArray, w: FloatArray, weight: FloatArray) -> SviParams:
    """Quasi-explicit starts on an (m, s) grid, then a bounded least-squares polish of all five
    parameters from the best few starts."""
    span = float(k.max() - k.min())
    starts = []
    for m in np.linspace(k.min(), k.max(), START_GRID):
        for s in span * np.geomspace(0.01, 2.0, START_GRID):
            a, c, d = _inner(k, w, weight, float(m), float(s))
            raw = (a, c / s, d / c if c > 0 else 0.0, float(m), float(s))
            x = _to_free(raw)
            starts.append((float(np.sum(((_raw_w(_from_free(x), k) - w) * weight) ** 2)), x))
    starts.sort(key=lambda t: t[0])
    lower = np.array([0.0, 0.0, -RHO_MAX, float(k.min()) - 1.0, 1e-4])
    upper = np.array([np.inf, 1.0, RHO_MAX, float(k.max()) + 1.0, 10.0])

    def residual(x: FloatArray) -> FloatArray:
        return (_raw_w(_from_free(x), k) - w) * weight

    best = None
    for _, x0 in starts[:POLISH_STARTS]:
        res = least_squares(
            residual,
            np.clip(x0, lower, upper),
            bounds=(lower, upper),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
        )
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None
    return SviParams(*_from_free(best.x))


def _arbitrage_free_refit(
    k: FloatArray,
    w: FloatArray,
    weight: FloatArray,
    starts: list[SviParams],
    grid: FloatArray,
    floor: SviParams | None,
    floor_grid: FloatArray,
) -> SviParams:
    """SLSQP over (a, b, rho, m, s) with g >= 0 on ``grid`` and, if ``floor`` is given,
    w >= floor's total variance on ``floor_grid``; from each start, the best fit that satisfies
    both (to G_TOLERANCE) wins."""

    def model(v: FloatArray, kk: FloatArray) -> FloatArray:
        x = kk - v[3]
        return np.asarray(v[0] + v[1] * (v[2] * x + np.sqrt(x * x + v[4] ** 2)), dtype=float)

    def g_of(v: FloatArray) -> FloatArray:
        x = grid - v[3]
        r = np.sqrt(x * x + v[4] ** 2)
        ww = v[0] + v[1] * (v[2] * x + r)
        w1 = v[1] * (v[2] + x / r)
        w2 = v[1] * v[4] ** 2 / r**3
        return np.asarray(
            (1 - grid * w1 / (2 * ww)) ** 2 - w1**2 / 4 * (1 / ww + 0.25) + w2 / 2, dtype=float
        )

    floor_w = None if floor is None else total_variance(floor_grid, floor)

    def lee(v: FloatArray) -> FloatArray:
        return np.asarray(LEE_MAX_SLOPE - v[1] * (1 + np.array([v[2], -v[2]])), dtype=float)

    def min_variance(v: FloatArray) -> FloatArray:
        return np.array([v[0] + v[1] * v[4] * math.sqrt(max(1 - v[2] ** 2, 0))])

    # each function must be >= 0
    cons = [NonlinearConstraint(f, 0.0, np.inf) for f in (g_of, lee, min_variance)]
    if floor_w is not None:
        fw = floor_w
        cons.append(NonlinearConstraint(lambda v: model(v, floor_grid) - fw, 0.0, np.inf))
    bounds = [(None, None), (0.0, None), (-RHO_MAX, RHO_MAX), (None, None), (1e-4, None)]

    def ok(p: SviParams) -> bool:
        if min_g(p, grid) < -G_TOLERANCE:
            return False
        return floor is None or calendar_violation(floor, p, floor_grid) <= G_TOLERANCE

    def cost(v: FloatArray) -> float:
        return float(np.sum(((model(v, k) - w) * weight) ** 2))

    # SLSQP's tolerances are absolute: measure the error relative to the size of the data
    scale = float(np.sum((w * weight) ** 2))
    # a start that is already free of arbitrage is itself a valid answer, so SLSQP can only
    # improve on it (the previous slice, copied, always is one when there is a floor)
    best: tuple[float, SviParams] | None = None
    for start in starts:
        if ok(start) and (best is None or cost(np.array(start.as_tuple())) < best[0]):
            best = (cost(np.array(start.as_tuple())), start)

    def scaled(v: FloatArray) -> float:
        return cost(v) / scale

    for start in starts:
        res = minimize(
            scaled,
            np.array(start.as_tuple()),
            constraints=cons,
            bounds=bounds,
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        try:
            p = SviParams(*(float(x) for x in res.x))
        except InvalidParameterError:
            continue
        if ok(p) and (best is None or cost(res.x) < best[0]):
            best = (cost(res.x), p)
    if best is None:
        raise ConvergenceError("arbitrage-free SVI refit found no fit free of arbitrage")
    return best[1]


def fit_svi(
    k: ArrayLike,
    w: ArrayLike,
    weight: ArrayLike | None = None,
    no_butterfly: bool = False,
    feasible_start: SviParams | None = None,
    floor: SviParams | None = None,
    grid: ArrayLike | None = None,
    floor_grid: ArrayLike | None = None,
) -> SviParams:
    """Fit raw SVI to total variances ``w`` at log-moneyness ``k`` (one expiry).

    weight: per-point weights on the error in w (default 1); for market data, 1 / (bid-ask
        width in total variance) lets tight quotes count more.
    no_butterfly: if True and the plain fit has g < 0 on ``check_grid(k)``, refit with
        g >= 0 imposed there. The refit starts from the plain fit and, if given, from
        ``feasible_start`` (a slice already free of arbitrage, such as the matching SSVI slice),
        and keeps the best result that has g >= 0.
    floor: the previous expiry's slice. If given (with no_butterfly), the refit also keeps
        total variance at or above it on the grid, so the two slices have no calendar
        arbitrage (Gatheral and Jacquier 2014, section 5).
    grid: where g is checked (default ``check_grid(k)``).
    floor_grid: where the floor is checked (default: the same as ``grid``).
    """
    kk, ww = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    wt = np.ones_like(kk) if weight is None else np.asarray(weight, dtype=float)
    if kk.ndim != 1 or kk.shape != ww.shape or kk.shape != wt.shape:
        raise InvalidParameterError("k, w and weight must be 1-d arrays of the same length")
    if kk.size < 5:
        raise InvalidParameterError("SVI has five parameters: fit needs at least five points")
    if np.any(~np.isfinite(kk)) or np.any(~(ww > 0)) or np.any(~(wt > 0)):
        raise InvalidParameterError("k must be finite, w and weight positive")
    p = _fit_raw(kk, ww, wt)
    if floor is not None and not no_butterfly:
        raise InvalidParameterError("floor is only used by the arbitrage-free fit")
    if no_butterfly:
        gg = check_grid(kk) if grid is None else np.asarray(grid, dtype=float)
        fg = gg if floor_grid is None else np.asarray(floor_grid, dtype=float)
        crossed = floor is not None and calendar_violation(floor, p, fg) > G_TOLERANCE
        if crossed or min_g(p, gg) < -G_TOLERANCE:
            starts = [p, *(x for x in (feasible_start, floor) if x is not None)]
            p = _arbitrage_free_refit(kk, ww, wt, starts, gg, floor, fg)
    return p
