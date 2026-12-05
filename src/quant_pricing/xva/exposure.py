"""Exposure of SONIA swaps simulated under Hull-White (single curve).

**Paths.** x(t) and I(t) = int_0^t x are jointly Gaussian; over a step of length h from s,

    x(t) = x(s) e^{-a h} + e1,   I(t) = I(s) + x(s) B(h) + e2,

with (e1, e2) Gaussian, the same covariance as from 0 over h (``HullWhite.var_x``,
``var_integral``, ``cov_x_integral``). The pathwise discount factor is
D(0, t) = P(0, t) exp(-I(t) - Var I(t) / 2), so E[D(0, t)] = P(0, t) exactly.

**Swap value at time t on a path.** Floating leg on compounded SONIA, paying at each period's
end: the current period [s_j, e_j] (s_j <= t) has compounded A = exp(int_{s_j}^t r) =
D(0, s_j) / D(0, t) so far, and the rest telescopes, so

    float(t) = A - P(t, e_n)            (t inside a period; A = 1 at a reset date)
    float(t) = P(t, s_0) - P(t, e_n)    (before the swap starts)
    fixed(t) = K sum_{e_i > t} tau_i P(t, e_i),

with P(t, T) Hull-White's bond price given x(t). Payer value = N (float - fixed); 0 after the
last payment. Cash flows paid exactly at t are treated as already paid (exposure just after).

**Measures** at each date, over paths (risk-neutral; a real-world measure would need a drift
change, not modelled):

* EE(t) = E[V(t)^+], ENE(t) = E[V(t)^-] (both undiscounted), PFE(t) = a high quantile of V(t);
* discounted EE*(t) = E[D(0, t) V(t)^+], the quantity CVA integrates.

**Exact checks.** E[D(0, t) V(t)] = today's value of the cash flows after t. At a reset date
t = s_j the payer value is the payoff of a payer swaption into the remaining swap, so
EE*(t) = that swaption's price (Jamshidian) and the discounted ENE is the receiver's.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

import numpy as np

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.rates.bootstrap import year
from quant_pricing.rates.daycount import year_fraction
from quant_pricing.rates.hull_white import HullWhite
from quant_pricing.rates.risk import SwapPosition


@dataclass(frozen=True)
class SimSwap:
    """A swap in years from the curve date: period start and end times, accruals."""

    starts: tuple[float, ...]
    ends: tuple[float, ...]
    accruals: tuple[float, ...]
    rate: float
    notional: float
    payer: bool = True

    def __post_init__(self) -> None:
        if not (len(self.starts) == len(self.ends) == len(self.accruals) > 0):
            raise InvalidParameterError("one start, end and accrual per period")
        if self.starts[0] < 0 or any(e <= s for s, e in zip(self.starts, self.ends, strict=True)):
            raise InvalidParameterError("periods must start at or after today and have length")

    @property
    def maturity(self) -> float:
        return self.ends[-1]

    @property
    def dates(self) -> tuple[float, ...]:
        return tuple(sorted({*self.starts, *self.ends}))


def sim_swap(pos: SwapPosition, curve_date: dt.date) -> SimSwap:
    s = pos.swap
    periods = s.schedule.periods
    return SimSwap(
        tuple(year(curve_date, a) for a, _ in periods),
        tuple(year(curve_date, b) for _, b in periods),
        tuple(year_fraction(a, b, s.day_count) for a, b in periods),
        s.rate, pos.notional, pos.payer,
    )  # fmt: skip


@dataclass(frozen=True)
class Paths:
    grid: FloatArray  # times, starting at 0
    x: FloatArray  # (paths, len(grid))
    log_disc: FloatArray  # ln D(0, t), same shape


def simulate(model: HullWhite, grid: FloatArray, paths: int, seed: int) -> Paths:
    """Exact joint simulation of x and its integral on ``grid`` (which must start at 0)."""
    g = np.asarray(grid, dtype=float)
    if g.size < 2 or g[0] != 0 or np.any(np.diff(g) <= 0) or paths < 2:
        raise InvalidParameterError("grid must start at 0 and increase; paths >= 2")
    rng = np.random.default_rng(seed)
    x = np.zeros((paths, g.size))
    integral = np.zeros((paths, g.size))
    for k in range(1, g.size):
        h = float(g[k] - g[k - 1])
        vx, vi, c = model.var_x(h), model.var_integral(h), model.cov_x_integral(h)
        chol = np.linalg.cholesky(np.array([[vx, c], [c, vi]]) + 1e-300 * np.eye(2))
        e = rng.standard_normal((paths, 2)) @ chol.T
        x[:, k] = x[:, k - 1] * math.exp(-model.a * h) + e[:, 0]
        integral[:, k] = integral[:, k - 1] + x[:, k - 1] * model.b(0.0, h) + e[:, 1]
    p0 = np.array([model.p0(float(t)) for t in g])
    var_i = np.array([model.var_integral(float(t)) for t in g])
    log_disc = np.log(p0)[None, :] - integral - 0.5 * var_i[None, :]
    return Paths(g, x, log_disc)


def build_grid(exposure_times: FloatArray, swaps: list[SimSwap]) -> FloatArray:
    """Exposure times, every swap date and 0, sorted and de-duplicated (1e-12 tolerance)."""
    pts = np.concatenate([[0.0], np.asarray(exposure_times, dtype=float),
                          *[np.asarray(s.dates) for s in swaps]])  # fmt: skip
    pts = np.sort(pts)
    keep = np.r_[True, np.diff(pts) > 1e-12]
    return np.asarray(pts[keep], dtype=float)


def swap_values(model: HullWhite, swap: SimSwap, sim: Paths) -> FloatArray:
    """Swap value at every grid time on every path, shape (paths, len(grid))."""
    out = np.zeros_like(sim.x)
    starts, ends = np.asarray(swap.starts), np.asarray(swap.ends)
    sign = 1.0 if swap.payer else -1.0
    for k, t in enumerate(sim.grid):
        if t >= swap.maturity - 1e-12:
            continue
        x = sim.x[:, k]
        p_end = np.asarray(model.zcb(t, swap.maturity, x))
        if t < starts[0] - 1e-12:
            floating = np.asarray(model.zcb(t, starts[0], x)) - p_end
        else:
            j = int(np.searchsorted(starts, t + 1e-12, side="right")) - 1  # current period
            k0 = _grid_index(sim.grid, starts[j])
            compounded = np.exp(sim.log_disc[:, k0] - sim.log_disc[:, k])
            floating = compounded - p_end
        fixed = np.zeros_like(x)
        for e, tau in zip(ends, swap.accruals, strict=True):
            if e > t + 1e-12:
                fixed += swap.rate * tau * np.asarray(model.zcb(t, float(e), x))
        out[:, k] = sign * swap.notional * (floating - fixed)
    return out


def _grid_index(grid: FloatArray, t: float) -> int:
    i = int(np.argmin(np.abs(grid - t)))
    if abs(grid[i] - t) > 1e-9:
        raise InvalidParameterError(f"time {t} is not on the simulation grid")
    return i


@dataclass(frozen=True)
class Profiles:
    grid: FloatArray
    ee: FloatArray  # E[V^+]
    ene: FloatArray  # E[V^-], as a positive number
    pfe: FloatArray  # quantile of V
    ee_disc: FloatArray  # E[D V^+]
    ee_disc_se: FloatArray
    mean_disc: FloatArray  # E[D V]


def profiles(values: FloatArray, sim: Paths, quantile: float = 0.975) -> Profiles:
    if not 0 < quantile < 1:
        raise InvalidParameterError("quantile must be in (0, 1)")
    disc = np.exp(sim.log_disc)
    pos, neg = np.maximum(values, 0.0), np.maximum(-values, 0.0)
    n = values.shape[0]
    pd = disc * pos
    return Profiles(
        sim.grid, pos.mean(axis=0), neg.mean(axis=0), np.quantile(values, quantile, axis=0),
        pd.mean(axis=0), pd.std(axis=0, ddof=1) / math.sqrt(n), (disc * values).mean(axis=0),
    )  # fmt: skip


def remaining_value(model: HullWhite, swap: SimSwap, t: float) -> float:
    """Today's value of the swap's cash flows paid after t (the E[D V(t)] identity)."""
    p0 = model.p0
    if t >= swap.maturity:
        return 0.0
    starts = np.asarray(swap.starts)
    if t < starts[0]:
        start = swap.starts[0]
    else:  # inside period j: its floating payment is worth P(0, s_j) - P(0, e_j) today
        start = swap.starts[int(np.searchsorted(starts, t + 1e-12, side="right")) - 1]
    floating = p0(start) - p0(swap.maturity)
    fixed = sum(swap.rate * tau * p0(e) for e, tau in zip(swap.ends, swap.accruals, strict=True)
                if e > t + 1e-12)  # fmt: skip
    return (1.0 if swap.payer else -1.0) * swap.notional * (floating - fixed)
