"""Discount curves: discount factors at pillars, joined by one of four interpolations, with a
choice of extrapolation beyond the last pillar.

Time is ACT/365F years from the curve date. Zero rates are continuously compounded:
D(t) = exp(-z(t) t). Instantaneous forwards f(t) = -d ln D / dt.

**Interpolation between pillars** (Hagan and West 2006, "Interpolation methods for curve
construction"):

* ``LOG_LINEAR_DF``: ln D linear in t, so the forward is flat between pillars (piecewise flat
  forwards; the market's default, robust, but forwards jump at pillars);
* ``LINEAR_ZERO``: z linear in t (forwards jump and saw-tooth);
* ``CUBIC_ZERO``: natural cubic spline through the zero rates (smooth, but can oscillate and
  give negative forwards; every pillar moves the whole curve);
* ``MONOTONE_CONVEX``: Hagan and West's method on forwards. The instantaneous forward is
  continuous, each interval reprices its pillar exactly, and with positive discrete forwards
  the forward stays positive (their positivity bounds are applied). Moving one pillar moves only
  nearby intervals. One departure: when exactly one end of an interval has g = 0 (a node forward
  equal to the interval's discrete forward), Hagan and West's regions (iii) and (iv) degenerate
  into a jump; region (i)'s quadratic is used instead, which keeps the forward continuous.

Before the first pillar the zero rate is flat (equal to the first pillar's).

**Extrapolation beyond the last pillar:**

* ``FLAT_FORWARD``: the last instantaneous forward continued;
* ``SMITH_WILSON``: the Smith-Wilson curve fitted exactly through every pillar, whose forward
  tends to the ultimate forward rate (UFR) at speed alpha (EIOPA's method for long-dated
  liabilities). W(t, u) = e^{-w(t+u)} (a min - e^{-a max} sinh(a min)), w = ln(1 + UFR).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray

G_ZERO = 1e-12


class Interpolation(StrEnum):
    LOG_LINEAR_DF = "log-linear discount"
    LINEAR_ZERO = "linear zero"
    CUBIC_ZERO = "cubic zero"
    MONOTONE_CONVEX = "monotone convex"


class Extrapolation(StrEnum):
    FLAT_FORWARD = "flat forward"
    SMITH_WILSON = "Smith-Wilson"


@dataclass(frozen=True)
class SmithWilson:
    """UFR as an annual compounded rate (EIOPA quotes it that way); alpha per year."""

    ufr: float = 0.0345
    alpha: float = 0.1

    def __post_init__(self) -> None:
        if not (self.ufr > -1 and self.alpha > 0):
            raise InvalidParameterError("Smith-Wilson needs UFR > -100% and alpha > 0")

    @property
    def omega(self) -> float:
        return math.log1p(self.ufr)

    def wilson(self, t: FloatArray, u: FloatArray) -> FloatArray:
        lo, hi = np.minimum(t, u), np.maximum(t, u)
        a, w = self.alpha, self.omega
        return np.asarray(
            np.exp(-w * (t + u)) * (a * lo - np.exp(-a * hi) * np.sinh(a * lo)), dtype=float
        )


def _monotone_convex_nodes(tau: FloatArray, fd: FloatArray, positive: bool) -> FloatArray:
    """Hagan-West node forwards f_0..f_n from discrete forwards fd_1..fd_n."""
    n = fd.size
    f = np.empty(n + 1)
    for i in range(1, n):
        w0 = (tau[i] - tau[i - 1]) / (tau[i + 1] - tau[i - 1])
        f[i] = w0 * fd[i] + (1 - w0) * fd[i - 1]
    if n == 1:
        f[0] = f[1] = fd[0]
    else:
        f[0] = fd[0] - 0.5 * (f[1] - fd[0])
        f[n] = fd[n - 1] - 0.5 * (f[n - 1] - fd[n - 1])
    if positive:
        f[0] = min(max(f[0], 0.0), 2 * fd[0])
        for i in range(1, n):
            f[i] = min(max(f[i], 0.0), 2 * min(fd[i - 1], fd[i]))
        f[n] = min(max(f[n], 0.0), 2 * fd[n - 1])
    return f


def _hw_g(g0: float, g1: float, x: float) -> tuple[float, float]:
    """Hagan-West g(x) and its integral G(x) = int_0^x g on one interval (x in [0, 1])."""
    # rounding can leave a g that should be zero at 1e-18; forwards are of order 1e-2
    g0 = 0.0 if abs(g0) < G_ZERO else g0
    g1 = 0.0 if abs(g1) < G_ZERO else g1
    if g0 == 0 and g1 == 0:
        return 0.0, 0.0
    # Exactly one of g0, g1 zero (a node forward equal to the interval's discrete forward, as
    # when two neighbouring discrete forwards are equal): regions (iii) and (iv) collapse into a
    # jump there, so use region (i)'s quadratic, which is continuous and still integrates to 0.
    exact_zero = g0 == 0 or g1 == 0
    if exact_zero or (g0 < 0 and -g0 / 2 <= g1 <= -2 * g0) or (g0 > 0 and -g0 / 2 >= g1 >= -2 * g0):
        g = g0 * (1 - 4 * x + 3 * x * x) + g1 * (-2 * x + 3 * x * x)
        big = g0 * (x - 2 * x * x + x**3) + g1 * (-x * x + x**3)
        return g, big
    if (g0 < 0 and g1 > -2 * g0) or (g0 > 0 and g1 < -2 * g0):
        eta = (g1 + 2 * g0) / (g1 - g0)
        if x <= eta:
            return g0, g0 * x
        s = (x - eta) / (1 - eta)
        return g0 + (g1 - g0) * s * s, g0 * x + (g1 - g0) * (x - eta) * s * s / 3
    if (g0 > 0 and 0 > g1 > -g0 / 2) or (g0 < 0 and 0 < g1 < -g0 / 2):
        eta = 3 * g1 / (g1 - g0)
        if x < eta:
            s = (eta - x) / eta
            return g1 + (g0 - g1) * s * s, g1 * x + (g0 - g1) * eta / 3 * (1 - s**3)
        return g1, g1 * x + (g0 - g1) * eta / 3
    # g0 and g1 of the same sign (or one of them zero)
    eta = g1 / (g1 + g0)
    a = -g0 * g1 / (g0 + g1)
    if x < eta:
        s = (eta - x) / eta
        return a + (g0 - a) * s * s, a * x + (g0 - a) * eta / 3 * (1 - s**3)
    s = (x - eta) / (1 - eta)
    big = a * x + (g0 - a) * eta / 3 + (g1 - a) * (x - eta) * s * s / 3
    return a + (g1 - a) * s * s, big


@dataclass(frozen=True)
class DiscountCurve:
    """Pillar times (years, increasing, > 0) and discount factors there."""

    times: tuple[float, ...]
    discounts: tuple[float, ...]
    interpolation: Interpolation = Interpolation.LOG_LINEAR_DF
    extrapolation: Extrapolation = Extrapolation.FLAT_FORWARD
    smith_wilson: SmithWilson = field(default_factory=SmithWilson)

    def __post_init__(self) -> None:
        # store plain tuples of floats whatever came in (arrays, lists): the caches hash them
        object.__setattr__(self, "times", tuple(float(x) for x in np.atleast_1d(self.times)))
        object.__setattr__(
            self, "discounts", tuple(float(x) for x in np.atleast_1d(self.discounts))
        )
        t, d = np.array(self.times), np.array(self.discounts)
        if t.size == 0 or t.size != d.size:
            raise InvalidParameterError("a curve needs one discount factor per pillar")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise InvalidParameterError("pillar times must be positive and increasing")
        if np.any(~(d > 0)) or np.any(~np.isfinite(d)):
            raise InvalidParameterError("discount factors must be positive and finite")

    # --- cached pieces -----------------------------------------------------------------------

    @property
    def _t(self) -> FloatArray:
        return np.array(self.times)

    @property
    def _z(self) -> FloatArray:
        return -np.log(np.array(self.discounts)) / self._t

    def _spline(self) -> CubicSpline:
        return _spline_cache(self.times, self.discounts)

    def _mc(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        return _mc_cache(self.times, self.discounts)

    def _sw(self) -> FloatArray:
        return _sw_cache(self.times, self.discounts, self.smith_wilson)

    # --- the curve ---------------------------------------------------------------------------

    def log_discount(self, t: float) -> float:
        """ln D(t)."""
        if t < 0:
            raise InvalidParameterError("curve time must be >= 0")
        if t == 0:
            return 0.0
        times, z = self._t, self._z
        if t <= times[0] and self.interpolation is not Interpolation.MONOTONE_CONVEX:
            return float(-z[0] * t)
        if t > times[-1]:
            return self._extrapolate(t)
        i = int(np.searchsorted(times, t))  # times[i - 1] < t <= times[i]
        if self.interpolation is Interpolation.MONOTONE_CONVEX:
            return self._monotone_convex(t, i)
        t0, t1 = times[i - 1], times[i]
        ln0, ln1 = -z[i - 1] * t0, -z[i] * t1
        match self.interpolation:
            case Interpolation.LOG_LINEAR_DF:
                return float(ln0 + (ln1 - ln0) * (t - t0) / (t1 - t0))
            case Interpolation.LINEAR_ZERO:
                zt = z[i - 1] + (z[i] - z[i - 1]) * (t - t0) / (t1 - t0)
                return float(-zt * t)
            case Interpolation.CUBIC_ZERO:
                return float(-self._spline()(t) * t)
        raise InvalidParameterError(f"unknown interpolation {self.interpolation!r}")

    def _monotone_convex(self, t: float, i: int) -> float:
        """ln D on interval i + 1 of the Hagan-West construction (tau_0 = 0, tau_j = pillar
        j - 1), from the closed-form integral of the forward."""
        tau, fd, f = self._mc()
        j = i + 1
        x = (t - tau[j - 1]) / (tau[j] - tau[j - 1])
        _, big = _hw_g(f[j - 1] - fd[j - 1], f[j] - fd[j - 1], x)
        integral = fd[j - 1] * (t - tau[j - 1]) + (tau[j] - tau[j - 1]) * big
        ln0 = 0.0 if j == 1 else math.log(self.discounts[j - 2])
        return float(ln0 - integral)

    def instantaneous_forward_mc(self, t: float) -> float:
        """Hagan-West forward in closed form (monotone convex only), for tests and charts."""
        if self.interpolation is not Interpolation.MONOTONE_CONVEX:
            raise InvalidParameterError("only for monotone convex curves")
        tau, fd, f = self._mc()
        j = max(int(np.searchsorted(tau, t)), 1)
        if j >= tau.size:
            raise InvalidParameterError("beyond the last pillar")
        x = (t - tau[j - 1]) / (tau[j] - tau[j - 1])
        g, _ = _hw_g(f[j - 1] - fd[j - 1], f[j] - fd[j - 1], x)
        return float(fd[j - 1] + g)

    def _extrapolate(self, t: float) -> float:
        last = self._t[-1]
        if self.extrapolation is Extrapolation.SMITH_WILSON:
            zeta = self._sw()
            sw = self.smith_wilson
            p = math.exp(-sw.omega * t) + float(sw.wilson(np.array([t]), self._t) @ zeta)
            if not p > 0:
                raise InvalidParameterError("Smith-Wilson discount factor is not positive")
            return math.log(p)
        return float(-self._z[-1] * last - self._last_forward() * (t - last))

    def _last_forward(self) -> float:
        """Instantaneous forward at the last pillar, from the left, in closed form."""
        times, z = self._t, self._z
        if times.size == 1:
            return float(z[0])
        t0, t1 = times[-2], times[-1]
        match self.interpolation:
            case Interpolation.LOG_LINEAR_DF:
                return float((z[-1] * t1 - z[-2] * t0) / (t1 - t0))
            case Interpolation.LINEAR_ZERO:
                return float(z[-1] + t1 * (z[-1] - z[-2]) / (t1 - t0))
            case Interpolation.CUBIC_ZERO:
                return float(z[-1] + t1 * self._spline()(t1, 1))
            case Interpolation.MONOTONE_CONVEX:
                return float(self._mc()[2][-1])
        raise InvalidParameterError(f"unknown interpolation {self.interpolation!r}")

    def discount(self, t: ArrayLike) -> FloatArray:
        return np.asarray([math.exp(self.log_discount(float(x))) for x in np.atleast_1d(t)])

    def zero(self, t: ArrayLike) -> FloatArray:
        tt = np.atleast_1d(np.asarray(t, dtype=float))
        return np.asarray([-self.log_discount(float(x)) / x if x > 0 else self._z[0] for x in tt])

    def forward(self, t: float, h: float = 1e-6) -> float:
        """Instantaneous forward at t (central difference of ln D; one-sided at 0 and at the
        last pillar, where some interpolations have a kink)."""
        if t <= h:
            return -(self.log_discount(t + h) - self.log_discount(t)) / h
        if math.isclose(t, self._t[-1]):
            return -(self.log_discount(t) - self.log_discount(t - h)) / h
        return -(self.log_discount(t + h) - self.log_discount(t - h)) / (2 * h)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously compounded forward from t1 to t2."""
        if not t2 > t1:
            raise InvalidParameterError("forward_rate needs t2 > t1")
        return (self.log_discount(t1) - self.log_discount(t2)) / (t2 - t1)


# Caches keyed on the immutable pillar data, so repeated queries do not refit.


@lru_cache(maxsize=256)
def _spline_cache(times: tuple[float, ...], discounts: tuple[float, ...]) -> CubicSpline:
    t = np.array(times)
    z = -np.log(np.array(discounts)) / t
    if t.size < 3:
        return CubicSpline(np.r_[0.0, t], np.r_[z[0], z], bc_type="natural")
    return CubicSpline(t, z, bc_type="natural")


@lru_cache(maxsize=256)
def _mc_cache(
    times: tuple[float, ...], discounts: tuple[float, ...]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    tau = np.r_[0.0, np.array(times)]
    lnd = np.r_[0.0, np.log(np.array(discounts))]
    fd = -np.diff(lnd) / np.diff(tau)
    return tau, fd, _monotone_convex_nodes(tau, fd, positive=bool(np.all(fd > 0)))


@lru_cache(maxsize=256)
def _sw_cache(
    times: tuple[float, ...], discounts: tuple[float, ...], sw: SmithWilson
) -> FloatArray:
    u = np.array(times)
    w = sw.wilson(u[:, None], u[None, :])
    target = np.array(discounts) - np.exp(-sw.omega * u)
    return np.asarray(np.linalg.solve(w, target), dtype=float)
