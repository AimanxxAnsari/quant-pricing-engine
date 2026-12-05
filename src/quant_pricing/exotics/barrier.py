"""Single-barrier options under Black-Scholes: closed forms, discrete monitoring, Monte Carlo and
a PDE.

A barrier option is a European call or put that comes alive (knock-in) or dies (knock-out)
when the spot touches the barrier H, from below (up) or above (down). No rebate is paid. With
the spot already past the barrier, a knock-out is worth 0 and a knock-in is the vanilla.

**Closed forms** (continuous monitoring; Reiner and Rubinstein 1991, in Haug's "The Complete
Guide to Option Pricing Formulas" notation). With b = r - q, mu = (b - sigma^2/2)/sigma^2,
v = sigma sqrt(T), phi = +1 call / -1 put and eta = +1 down / -1 up:

    x1 = ln(S/K)/v + (1 + mu) v          x2 = ln(S/H)/v + (1 + mu) v
    y1 = ln(H^2/(S K))/v + (1 + mu) v    y2 = ln(H/S)/v + (1 + mu) v
    A = phi S e^{(b-r)T} N(phi x1) - phi K e^{-rT} N(phi x1 - phi v)
    B = the same with x2
    C = phi S e^{(b-r)T} (H/S)^{2(mu+1)} N(eta y1) - phi K e^{-rT} (H/S)^{2 mu} N(eta y1 - eta v)
    D = the same with y2

and each of the eight types is a sum of these (table in ``_COMBOS``).

**Discrete monitoring** (Broadie, Glasserman and Kou 1997): a barrier checked m times, every
dt = T/m, is priced by the continuous formula with the barrier moved away from the spot,
H exp(+-beta sigma sqrt(dt)), beta = -zeta(1/2)/sqrt(2 pi) = 0.5826. Accurate unless the spot
is within a few sigma sqrt(dt) of the barrier.

**Monte Carlo**: exact GBM on the monitoring grid. ``continuous=False`` checks the barrier only
at the grid dates (the discretely monitored option, no bias). ``continuous=True`` multiplies by
the Brownian-bridge probability of not touching H between two grid points,
1 - exp(-2 ln(H/S_i) ln(H/S_i+1) / (sigma^2 dt)), which prices continuous monitoring without
bias. Knock-ins are vanilla minus knock-out on the same paths.

**PDE**: Crank-Nicolson in x = ln S for a continuously monitored knock-out, with V = 0 on the
barrier (a grid node) and the far boundary of the vanilla; knock-ins by parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import ndtr

from quant_pricing.analytic import black76_value
from quant_pricing.core import BlackScholes, OptionKind
from quant_pricing.errors import InvalidParameterError
from quant_pricing.montecarlo import Estimate
from quant_pricing.paths import FloatArray, gbm_paths

BGK_BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi)
BATCH = 20_000  # paths per batch in Monte Carlo


class Direction(StrEnum):
    UP = "up"
    DOWN = "down"


class Knock(StrEnum):
    IN = "in"
    OUT = "out"


@dataclass(frozen=True)
class BarrierOption:
    kind: OptionKind
    strike: float
    expiry: float
    barrier: float
    direction: Direction
    knock: Knock

    def __post_init__(self) -> None:
        if not (self.strike > 0 and self.barrier > 0):
            raise InvalidParameterError("strike and barrier must be positive")
        if not self.expiry > 0:
            raise InvalidParameterError("barrier options need expiry > 0")

    @property
    def phi(self) -> int:
        return 1 if self.kind is OptionKind.CALL else -1

    @property
    def eta(self) -> int:
        return 1 if self.direction is Direction.DOWN else -1

    def breached(self, spot: float | FloatArray) -> bool | np.ndarray:
        """True where the spot is at or past the barrier."""
        s = np.asarray(spot)
        out = s <= self.barrier if self.direction is Direction.DOWN else s >= self.barrier
        return bool(out) if out.ndim == 0 else out


def vanilla(option: BarrierOption, model: BlackScholes) -> float:
    t = option.expiry
    return black76_value(option.phi, model.forward(t), option.strike, t, model.vol,
                         model.discount(t))  # fmt: skip


# which of A, B, C, D (with signs) give each type, for K > H and K <= H
_COMBOS: dict[tuple[OptionKind, Direction, Knock], tuple[dict[str, int], dict[str, int]]] = {
    (OptionKind.CALL, Direction.DOWN, Knock.IN): ({"C": 1}, {"A": 1, "B": -1, "D": 1}),
    (OptionKind.CALL, Direction.UP, Knock.IN): ({"A": 1}, {"B": 1, "C": -1, "D": 1}),
    (OptionKind.PUT, Direction.DOWN, Knock.IN): ({"B": 1, "C": -1, "D": 1}, {"A": 1}),
    (OptionKind.PUT, Direction.UP, Knock.IN): ({"A": 1, "B": -1, "D": 1}, {"C": 1}),
    (OptionKind.CALL, Direction.DOWN, Knock.OUT): ({"A": 1, "C": -1}, {"B": 1, "D": -1}),
    (OptionKind.CALL, Direction.UP, Knock.OUT): ({}, {"A": 1, "B": -1, "C": 1, "D": -1}),
    (OptionKind.PUT, Direction.DOWN, Knock.OUT): ({"A": 1, "B": -1, "C": 1, "D": -1}, {}),
    (OptionKind.PUT, Direction.UP, Knock.OUT): ({"B": 1, "D": -1}, {"A": 1, "C": -1}),
}


def _abcd(option: BarrierOption, model: BlackScholes, h: float) -> dict[str, float]:
    s, k, t, sig = model.spot, option.strike, option.expiry, model.vol
    r, b = model.rate, model.rate - model.dividend
    v = sig * math.sqrt(t)
    mu = (b - 0.5 * sig * sig) / (sig * sig)
    phi, eta = option.phi, option.eta
    carry, disc = s * math.exp((b - r) * t), k * math.exp(-r * t)
    x1 = math.log(s / k) / v + (1 + mu) * v
    x2 = math.log(s / h) / v + (1 + mu) * v
    y1 = math.log(h * h / (s * k)) / v + (1 + mu) * v
    y2 = math.log(h / s) / v + (1 + mu) * v
    hs1, hs0 = (h / s) ** (2 * (mu + 1)), (h / s) ** (2 * mu)

    def n(x: float) -> float:
        return float(ndtr(x))

    return {
        "A": phi * carry * n(phi * x1) - phi * disc * n(phi * x1 - phi * v),
        "B": phi * carry * n(phi * x2) - phi * disc * n(phi * x2 - phi * v),
        "C": phi * carry * hs1 * n(eta * y1) - phi * disc * hs0 * n(eta * y1 - eta * v),
        "D": phi * carry * hs1 * n(eta * y2) - phi * disc * hs0 * n(eta * y2 - eta * v),
    }


def closed_form(option: BarrierOption, model: BlackScholes, barrier: float | None = None) -> float:
    """Continuously monitored price (``barrier`` overrides the option's, for the BGK shift)."""
    h = option.barrier if barrier is None else barrier
    if model.vol <= 0:
        raise InvalidParameterError("the barrier closed form needs volatility > 0")
    moved = BarrierOption(option.kind, option.strike, option.expiry, h, option.direction,
                          option.knock)  # fmt: skip
    if moved.breached(model.spot):
        return vanilla(option, model) if option.knock is Knock.IN else 0.0
    terms = _abcd(option, model, h)
    combo = _COMBOS[(option.kind, option.direction, option.knock)][0 if option.strike > h else 1]
    return sum(sign * terms[name] for name, sign in combo.items())


def discrete_bgk(option: BarrierOption, model: BlackScholes, monitoring_dates: int) -> float:
    """Broadie-Glasserman-Kou price for a barrier checked ``monitoring_dates`` times."""
    if monitoring_dates < 1:
        raise InvalidParameterError("need at least one monitoring date")
    if option.breached(model.spot):
        return vanilla(option, model) if option.knock is Knock.IN else 0.0
    shift = BGK_BETA * model.vol * math.sqrt(option.expiry / monitoring_dates)
    h = option.barrier * math.exp(-shift if option.direction is Direction.DOWN else shift)
    return closed_form(option, model, h)


def monte_carlo(option: BarrierOption, model: BlackScholes, steps: int, paths: int, seed: int,
                continuous: bool, batch: int = BATCH) -> Estimate:  # fmt: skip
    """Monte Carlo on ``steps`` equal steps (the monitoring dates when ``continuous=False``).
    Paths are drawn in batches from one seeded generator, so memory stays small and the result
    depends only on ``seed`` and ``paths``."""
    if paths < 2:
        raise InvalidParameterError("need at least two paths")
    rng = np.random.default_rng(seed)
    total = total_sq = 0.0
    done = 0
    while done < paths:
        n = min(batch, paths - done)
        s = gbm_paths(model, option.expiry, steps, rng.standard_normal((n, steps)))
        v = _discounted_payoff(option, model, s, continuous)
        total += float(v.sum())
        total_sq += float((v * v).sum())
        done += n
    mean = total / paths
    var = max(total_sq / paths - mean * mean, 0.0) * paths / (paths - 1)
    return Estimate(mean, math.sqrt(var / paths))


def _discounted_payoff(option: BarrierOption, model: BlackScholes, s: FloatArray,
                       continuous: bool) -> FloatArray:  # fmt: skip
    steps = s.shape[1] - 1
    payoff = np.maximum(option.phi * (s[:, -1] - option.strike), 0.0)
    weight = (~np.asarray(option.breached(s[:, 1:])).any(axis=1)).astype(float)
    if continuous:
        weight *= _bridge_survival(s, option.barrier, model.vol, option.expiry / steps)
    if option.breached(model.spot):
        weight[:] = 0.0
    out = payoff * weight
    value = payoff - out if option.knock is Knock.IN else out
    result: FloatArray = model.discount(option.expiry) * value
    return result


def _bridge_survival(s: FloatArray, h: float, vol: float, dt: float) -> FloatArray:
    """Probability, per path, that a Brownian bridge between grid points never touches h."""
    a, b = np.log(h / s[:, :-1]), np.log(h / s[:, 1:])
    # touching needs both ends on the same side; a * b > 0 there
    hit = np.exp(-2.0 * np.maximum(a * b, 0.0) / (vol * vol * dt))
    return np.prod(1.0 - hit, axis=1)


def pde(option: BarrierOption, model: BlackScholes, space_steps: int = 400,
        time_steps: int = 400, width: float = 6.0) -> float:  # fmt: skip
    """Crank-Nicolson (two implicit start-up steps) for continuous monitoring."""
    if option.breached(model.spot):
        return vanilla(option, model) if option.knock is Knock.IN else 0.0
    out = BarrierOption(option.kind, option.strike, option.expiry, option.barrier,
                        option.direction, Knock.OUT)  # fmt: skip
    ko = _pde_knock_out(out, model, space_steps, time_steps, width)
    return vanilla(option, model) - ko if option.knock is Knock.IN else ko


def _pde_knock_out(option: BarrierOption, model: BlackScholes, n: int, steps: int,
                   width: float) -> float:  # fmt: skip
    t, sig, r, q = option.expiry, model.vol, model.rate, model.dividend
    xh, x0 = math.log(option.barrier), math.log(model.spot)
    far = width * sig * math.sqrt(t)
    # grid from the barrier (a node) to the far side, which sits beyond the spot
    end = x0 + far if option.direction is Direction.DOWN else x0 - far
    x = np.linspace(xh, end, n + 1)
    dx = abs(x[1] - x[0])
    if option.direction is Direction.UP:
        x = x[::-1]  # increasing in x for the scheme; barrier now last
    s = np.exp(x)
    v = np.maximum(option.phi * (s - option.strike), 0.0)
    nu = r - q - 0.5 * sig * sig
    a = 0.5 * sig * sig / dx**2 - 0.5 * nu / dx
    c = 0.5 * sig * sig / dx**2 + 0.5 * nu / dx
    b = -(sig**2) / dx**2 - r
    dt = t / steps
    m = n - 1
    for k in range(1, steps + 1):
        theta = 1.0 if k <= 2 else 0.5
        tau = k * dt
        far_value = max(option.phi * (s[-1 if option.direction is Direction.DOWN else 0]
                                      * math.exp(-q * tau) - option.strike * math.exp(-r * tau)),
                        0.0)  # fmt: skip
        lo, hi = (0.0, far_value) if option.direction is Direction.DOWN else (far_value, 0.0)
        rhs = v[1:-1] + (1 - theta) * dt * (a * v[:-2] + b * v[1:-1] + c * v[2:])
        rhs[0] += theta * dt * a * lo
        rhs[-1] += theta * dt * c * hi
        band = np.zeros((3, m))
        band[0, 1:], band[1, :], band[2, :-1] = -theta * dt * c, 1 - theta * dt * b, -theta * dt * a
        v = np.concatenate([[lo], solve_banded((1, 1), band, rhs), [hi]])
    return float(np.interp(x0, x, v))
