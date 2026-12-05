"""Finite-difference solution of the Black-Scholes PDE: explicit, implicit and Crank-Nicolson.

In x = ln S and time to expiry tau the PDE has constant coefficients:

    V_tau = 1/2 sigma^2 V_xx + (r - q - sigma^2 / 2) V_x - r V

A uniform grid in x with the strike on a node (today's spot is interpolated), and the
theta-scheme in time:

    (I - theta dt L) V^{n+1} = (I + (1 - theta) dt L) V^n

theta = 0 is explicit (stable only if sigma^2 dt / dx^2 <= 1, checked), theta = 1 implicit
(first order in time, always stable), theta = 1/2 Crank-Nicolson (second order, but the kink
in the payoff makes it ring, so the first ``rannacher_steps`` steps are fully implicit: the
Rannacher start). American options: after each step the value is floored at the exercise value
(the projection method, first order in time near the exercise boundary).

Boundaries are the known asymptotes (Dirichlet): far below the strike a put is worth
K e^{-r tau} - S e^{-q tau} (European) or K - S (American) and a call 0; far above, the other
way round. The grid spans ``width`` standard deviations of ln S_T either side of the spot, widened
when needed so the strike (shifted by the drift) sits well inside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import solve_banded

from quant_pricing.core import Exercise, Model, OptionKind, VanillaOption
from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.trees import as_spot_model

Scheme = Literal["explicit", "implicit", "crank-nicolson"]
THETA: dict[str, float] = {"explicit": 0.0, "implicit": 1.0, "crank-nicolson": 0.5}


@dataclass(frozen=True)
class PDEEngine:
    """space_steps: about the number of intervals in x (even);
    time_steps: steps in tau; width: half-width of the grid in standard deviations."""

    scheme: Scheme = "crank-nicolson"
    space_steps: int = 400
    time_steps: int = 400
    width: float = 6.0
    rannacher_steps: int = 2

    def __post_init__(self) -> None:
        if self.scheme not in THETA:
            raise InvalidParameterError(f"scheme must be one of {sorted(THETA)}")
        if self.space_steps < 4 or self.space_steps % 2:
            raise InvalidParameterError("space_steps must be even and >= 4")
        if self.time_steps < 1 or self.width <= 0 or self.rannacher_steps < 0:
            raise InvalidParameterError("need time_steps >= 1, width > 0, rannacher_steps >= 0")

    def price(self, option: VanillaOption, model: Model) -> float:
        m = as_spot_model(model)
        t = option.expiry
        if t == 0:
            return float(option.payoff(m.spot))
        if m.vol == 0:
            raise InvalidParameterError("the PDE grid needs volatility > 0")
        half = self.space_steps // 2
        dx = self.width * m.vol * math.sqrt(t) / half
        nu = m.rate - m.dividend - 0.5 * m.vol**2
        if m.vol**2 < abs(nu) * dx:
            raise InvalidParameterError(
                f"central differences oscillate here (sigma^2 < |r - q - sigma^2/2| dx); use "
                f"more than {self.space_steps} space steps or the closed form"
            )
        x0, xk = math.log(m.spot), math.log(option.strike)
        lo, hi = _node_range(x0, xk, nu * t, dx, half)
        # The strike sits exactly on a node: the payoff's kink then falls on the grid the same
        # way at every resolution, which gives clean convergence. Today's spot is generally
        # between nodes, so the price there is interpolated (cubic, error O(dx^4)).
        x = xk + dx * np.arange(lo, hi + 1, dtype=np.float64)
        s = np.exp(x)
        dt = t / self.time_steps
        if self.scheme == "explicit" and m.vol**2 * dt / dx**2 > 1.0:
            raise InvalidParameterError(
                f"explicit scheme unstable: sigma^2 dt / dx^2 = {m.vol**2 * dt / dx**2:.2f} > 1; "
                "use more time steps or an implicit scheme"
            )
        # L V at interior nodes = a V_{j-1} + b V_j + c V_{j+1}
        a = 0.5 * m.vol**2 / dx**2 - 0.5 * nu / dx
        c = 0.5 * m.vol**2 / dx**2 + 0.5 * nu / dx
        b = -(m.vol**2) / dx**2 - m.rate
        v = option.payoff(s)
        american = option.exercise is Exercise.AMERICAN
        for n in range(1, self.time_steps + 1):
            theta = THETA[self.scheme]
            if self.scheme == "crank-nicolson" and n <= self.rannacher_steps:
                theta = 1.0
            v = self._step(v, s, n * dt, dt, theta, (a, b, c), option, m.rate, m.dividend)
            if american:
                v = np.maximum(v, option.payoff(s))
        return _cubic_at(x, v, x0)

    @staticmethod
    def _boundaries(s: FloatArray, tau: float, option: VanillaOption, r: float, q: float,
                    ) -> tuple[float, float]:  # fmt: skip
        k = option.strike
        if option.exercise is Exercise.AMERICAN:
            low_put, high_call = k - s[0], s[-1] - k
        else:
            low_put = k * math.exp(-r * tau) - s[0] * math.exp(-q * tau)
            high_call = s[-1] * math.exp(-q * tau) - k * math.exp(-r * tau)
        if option.kind is OptionKind.PUT:
            return max(low_put, 0.0), 0.0
        return 0.0, max(high_call, 0.0)

    def _step(self, v: FloatArray, s: FloatArray, tau: float, dt: float, theta: float,
              abc: tuple[float, float, float], option: VanillaOption, r: float, q: float,
              ) -> FloatArray:  # fmt: skip
        a, b, c = abc
        m = len(v) - 2  # interior nodes
        explicit_part = v[1:-1] + (1 - theta) * dt * (a * v[:-2] + b * v[1:-1] + c * v[2:])
        lo, hi = self._boundaries(s, tau, option, r, q)
        new = np.empty_like(v)
        new[0], new[-1] = lo, hi
        if theta == 0.0:
            new[1:-1] = explicit_part
            return new
        rhs = explicit_part.copy()
        rhs[0] += theta * dt * a * lo
        rhs[-1] += theta * dt * c * hi
        banded = np.zeros((3, m))
        banded[0, 1:] = -theta * dt * c  # super-diagonal
        banded[1, :] = 1.0 - theta * dt * b  # diagonal
        banded[2, :-1] = -theta * dt * a  # sub-diagonal
        new[1:-1] = solve_banded((1, 1), banded, rhs)
        return new


def _node_range(x0: float, xk: float, drift: float, dx: float, half: int) -> tuple[int, int]:
    """First and last node index (node j sits at xk + j dx).

    The grid spans ``half`` nodes (width standard deviations) either side of the spot. The
    boundary values are asymptotes that hold far from the strike, so the grid is also widened,
    at the same spacing, until the strike shifted by the drift (r - q - sigma^2/2) T sits at
    least half that width inside each edge. With ordinary inputs this adds nothing; it matters
    at low volatility, where 6 standard deviations can fall short of the strike.
    """
    lo = math.floor((x0 - xk) / dx) - half
    hi = lo + 2 * half + 1
    margin = math.ceil(half / 2)
    lo = min(lo, math.floor(-max(drift, 0.0) / dx) - margin)
    hi = max(hi, math.ceil(max(-drift, 0.0) / dx) + margin)
    return lo, hi


def _cubic_at(x: FloatArray, v: FloatArray, x0: float) -> float:
    """Cubic Lagrange interpolation of v(x) at x0 through the four nearest nodes."""
    i = int(np.searchsorted(x, x0)) - 2
    i = min(max(i, 0), len(x) - 4)
    xs, vs = x[i : i + 4], v[i : i + 4]
    total = 0.0
    for j in range(4):
        w = 1.0
        for k in range(4):
            if k != j:
                w *= (x0 - xs[k]) / (xs[j] - xs[k])
        total += w * vs[j]
    return float(total)
