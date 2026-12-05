"""Hull-White one-factor model fitted to a discount curve.

    dr = (theta(t) - a r) dt + sigma dW      (risk-neutral; a > 0 mean reversion, sigma normal vol)

Written as r(t) = x(t) + alpha(t), with dx = -a x dt + sigma dW, x(0) = 0, and

    alpha(t) = f(0, t) + sigma^2 / (2 a^2) (1 - e^{-a t})^2,
    theta(t) = df(0, t)/dt + a f(0, t) + sigma^2 / (2 a) (1 - e^{-2 a t}),

where f(0, t) is the curve's instantaneous forward; this choice reprices every discount factor
P(0, T) of the curve exactly (Brigo and Mercurio, "Interest Rate Models", section 3.3).

**Bonds.** With B(t, T) = (1 - e^{-a (T - t)}) / a,

    P(t, T) = P(0, T) / P(0, t) exp(-B x - B sigma^2/(2 a^2) (1 - e^{-a t})^2
                                     - sigma^2/(4 a) (1 - e^{-2 a t}) B^2),

which uses only the curve's discount factors (the forward cancels when the bond is written in x).

**Bond options** (Jamshidian 1989): a call on P(T, S) struck at K, expiring at T:
sigma_p = sigma B(T, S) sqrt((1 - e^{-2 a T}) / (2 a)), h = ln(P(0,S) / (K P(0,T))) / sigma_p
+ sigma_p / 2, call = P(0, S) N(h) - K P(0, T) N(h - sigma_p), put by parity.

**Swaptions** (Jamshidian's trick). A receiver swaption into a swap starting at T0 with fixed
payments c_i = K tau_i at T_i (plus 1 at T_n) is a call, struck at 1, on the coupon bond
sum c_i P(T0, T_i). P is decreasing in x, so find x* with sum c_i P(T0, T_i; x*) = 1; the option
is then a sum of bond calls struck at X_i = P(T0, T_i; x*). Payers are bond puts.

**Trinomial tree** (Hull and White 1994): x on a grid j dx with dx = sqrt(3 V), V the exact
one-step variance; branching changes at |j| = j_max = ceil(0.184 / (a dt)) so the tree stays
finite. alpha_i is fitted step by step (forward induction on Arrow-Debreu prices) so the tree
reprices P(0, i dt) exactly. The tree's r is the dt-period rate.

**Monte Carlo**: x(T) and I(T) = int_0^T x are jointly Gaussian with known moments, so they are
sampled exactly; D(0, T) = P(0, T) exp(-I - (Var I) / 2) has mean P(0, T).

Times are years (ACT/365F, the curve's clock). Requires a > 0 (Ho-Lee, a = 0, is the limit and
is not supported) and sigma >= 0.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.rates.bootstrap import discount_fn, year
from quant_pricing.rates.curve import DiscountCurve
from quant_pricing.rates.daycount import year_fraction
from quant_pricing.rates.options import Swaption, VolModel

A_BOUNDS = (1e-4, 1.0)
SIGMA_BOUNDS = (1e-5, 0.05)
JMAX_FACTOR = 0.184  # Hull and White's choice: branching changes at j = 0.184 / (a dt)


@dataclass(frozen=True)
class HullWhite:
    curve: DiscountCurve
    a: float
    sigma: float

    def __post_init__(self) -> None:
        if not self.a > 0:
            raise InvalidParameterError("Hull-White needs mean reversion a > 0")
        if self.sigma < 0:
            raise InvalidParameterError("Hull-White sigma must be non-negative")

    # --- pieces ------------------------------------------------------------------------------

    def p0(self, t: float) -> float:
        return math.exp(self.curve.log_discount(t)) if t > 0 else 1.0

    def b(self, t: float, s: float) -> float:
        return -math.expm1(-self.a * (s - t)) / self.a

    def var_x(self, t: float) -> float:
        return self.sigma**2 * -math.expm1(-2 * self.a * t) / (2 * self.a)

    def var_integral(self, t: float) -> float:
        """Variance of int_0^t x(u) du."""
        a, s2 = self.a, self.sigma**2
        return s2 / a**2 * (t - 2 * self.b(0, t) - math.expm1(-2 * a * t) / (2 * a))

    def cov_x_integral(self, t: float) -> float:
        return self.sigma**2 / (2 * self.a**2) * math.expm1(-self.a * t) ** 2

    def alpha(self, t: float) -> float:
        return (
            self.curve.forward(t) + self.sigma**2 / (2 * self.a**2) * math.expm1(-self.a * t) ** 2
        )

    def theta(self, t: float, h: float = 1e-4) -> float:
        """Drift theta(t); the forward's slope by a central difference of width 2h."""
        f = self.curve.forward
        slope = (f(t + h) - f(max(t - h, 1e-8))) / (t + h - max(t - h, 1e-8))
        return slope + self.a * f(t) - self.sigma**2 * math.expm1(-2 * self.a * t) / (2 * self.a)

    # --- bonds and bond options ----------------------------------------------------------------

    def zcb(self, t: float, s: float, x: float | FloatArray) -> float | FloatArray:
        """P(t, s) given x(t) (scalar or array)."""
        b = self.b(t, s)
        a, s2 = self.a, self.sigma**2
        adj = (
            b * s2 / (2 * a**2) * math.expm1(-a * t) ** 2
            + s2 / (4 * a) * -math.expm1(-2 * a * t) * b**2
        )
        return self.p0(s) / self.p0(t) * np.exp(-b * np.asarray(x) - adj)

    def zcb_option(self, t: float, s: float, strike: float, call: bool) -> float:
        """Option at t on the bond paying 1 at s > t, struck at ``strike``."""
        if not 0 <= t < s:
            raise InvalidParameterError("need 0 <= option expiry < bond maturity")
        if strike <= 0:
            raise InvalidParameterError("bond option strike must be positive")
        p_t, p_s = self.p0(t), self.p0(s)
        sp = self.b(t, s) * math.sqrt(self.var_x(t))
        if sp == 0:
            fwd = p_s / p_t
            return p_t * max((fwd - strike) if call else (strike - fwd), 0.0)
        h = math.log(p_s / (strike * p_t)) / sp + sp / 2
        call_value = p_s * float(ndtr(h)) - strike * p_t * float(ndtr(h - sp))
        return call_value if call else call_value - p_s + strike * p_t

    # --- swaptions -----------------------------------------------------------------------------

    def critical_x(self, t0: float, times: FloatArray, coupons: FloatArray) -> float:
        def gap(x: float) -> float:
            return float(np.sum(coupons * np.array([self.zcb(t0, ti, x) for ti in times]))) - 1

        lo, hi = -0.5, 0.5
        while gap(lo) < 0 or gap(hi) > 0:  # the bond value falls as x rises
            lo, hi = 2 * lo, 2 * hi
            if hi > 100:
                raise ConvergenceError("no critical rate for the Jamshidian decomposition")
        return float(brentq(gap, lo, hi, xtol=1e-15, rtol=1e-14))

    def swaption(self, t0: float, times: FloatArray, accruals: FloatArray, strike: float,
                 payer: bool) -> float:  # fmt: skip
        """European swaption per unit notional: swap from t0 paying fixed ``strike`` x accrual
        at ``times``; single curve, so the floating leg is worth 1 at t0."""
        coupons = strike * np.asarray(accruals, dtype=float)
        coupons[-1] += 1.0
        if self.sigma == 0 or t0 == 0:
            bond = float(np.sum(coupons * np.array([self.p0(ti) for ti in times])))
            intrinsic = self.p0(t0) - bond if payer else bond - self.p0(t0)
            return max(intrinsic, 0.0)
        xs = self.critical_x(t0, np.asarray(times), coupons)
        strikes = [float(self.zcb(t0, ti, xs)) for ti in times]
        return math.fsum(
            c * self.zcb_option(t0, ti, k, call=not payer)
            for c, ti, k in zip(coupons, times, strikes, strict=True)
        )


def swaption_terms(sw: Swaption, curve_date: dt.date) -> tuple[float, FloatArray, FloatArray]:
    """Expiry, payment times and fixed accruals of a ``Swaption``'s underlying, in years."""
    s = sw.swap
    periods = s.schedule.periods
    times = np.array([year(curve_date, b) for _, b in periods])
    accruals = np.array([year_fraction(a, b, s.day_count) for a, b in periods])
    return year(curve_date, s.schedule.adjusted[0]), times, accruals


def swaption_value(model: HullWhite, sw: Swaption, curve_date: dt.date) -> float:
    t0, times, accruals = swaption_terms(sw, curve_date)
    return sw.notional * model.swaption(t0, times, accruals, sw.strike, sw.payer)


# --- Monte Carlo ---------------------------------------------------------------------------------


def sample_x_and_integral(
    model: HullWhite, t: float, paths: int, seed: int
) -> tuple[FloatArray, FloatArray]:
    """Exact joint draws of x(t) and int_0^t x, antithetic pairs (``paths`` even)."""
    if paths < 2 or paths % 2:
        raise InvalidParameterError("paths must be an even number >= 2")
    vx, vi, c = model.var_x(t), model.var_integral(t), model.cov_x_integral(t)
    chol = np.linalg.cholesky(np.array([[vx, c], [c, vi]]) + 1e-300 * np.eye(2))
    z = np.random.default_rng(seed).standard_normal((paths // 2, 2))
    draws = np.vstack([z, -z]) @ chol.T
    return draws[:, 0], draws[:, 1]


def mc_discount_and_x(
    model: HullWhite, t: float, paths: int, seed: int
) -> tuple[FloatArray, FloatArray]:
    """Pathwise D(0, t) and x(t)."""
    x, integral = sample_x_and_integral(model, t, paths, seed)
    disc = model.p0(t) * np.exp(-integral - 0.5 * model.var_integral(t))
    return disc, x


def mc_swaption(model: HullWhite, sw: Swaption, curve_date: dt.date, paths: int,
                seed: int) -> tuple[float, float]:  # fmt: skip
    """Monte Carlo value and standard error (per the swaption's notional)."""
    t0, times, accruals = swaption_terms(sw, curve_date)
    coupons = sw.strike * accruals
    coupons[-1] += 1.0
    disc, x = mc_discount_and_x(model, t0, paths, seed)
    bond = sum(c * np.asarray(model.zcb(t0, ti, x)) for c, ti in zip(coupons, times, strict=True))
    payoff = np.maximum((1 - bond) if sw.payer else (bond - 1), 0.0) * disc
    half = paths // 2
    pairs = 0.5 * (payoff[:half] + payoff[half:])  # antithetic pairs are the independent draws
    se = float(pairs.std(ddof=1) / math.sqrt(half))
    return sw.notional * float(pairs.mean()), sw.notional * se


# --- trinomial tree ------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrinomialTree:
    """Hull-White tree on ``steps`` equal steps up to ``horizon`` years."""

    model: HullWhite
    horizon: float
    steps: int
    _built: dict[str, FloatArray] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.steps < 1 or not self.horizon > 0:
            raise InvalidParameterError("tree needs steps >= 1 and a positive horizon")

    @property
    def dt(self) -> float:
        return self.horizon / self.steps

    def _geometry(self) -> tuple[int, float, FloatArray, FloatArray]:
        m = self.model
        v = m.sigma**2 * -math.expm1(-2 * m.a * self.dt) / (2 * m.a)
        dx = math.sqrt(3 * v)
        mm = math.expm1(-m.a * self.dt)  # E[dx] = mm x
        jmax = max(1, math.ceil(JMAX_FACTOR / (m.a * self.dt)))
        j = np.arange(-jmax, jmax + 1, dtype=float)
        shift = np.zeros(j.size, dtype=int)  # the middle branch goes to j + shift
        shift[-1], shift[0] = -1, 1  # at the edges branch inwards
        # expected landing point relative to the middle node, in units of dx; matching mean e
        # and variance 1/3 (dx^2 = 3 V) gives Hull and White's probabilities, edges included
        e = j * (1 + mm) - (j + shift)
        pu = 1 / 6 + (e * e + e) / 2
        pm = 2 / 3 - e * e
        pd = 1 / 6 + (e * e - e) / 2
        probs = np.stack([pd, pm, pu])
        if np.any(probs < -1e-12):
            raise InvalidParameterError("tree probabilities went negative")
        return jmax, dx, probs, shift.astype(float)

    def _build(self) -> dict[str, FloatArray]:
        if self._built:
            return self._built
        jmax, dx, probs, shift = self._geometry()
        width = 2 * jmax + 1
        x = dx * np.arange(-jmax, jmax + 1)
        dt = self.dt
        q = np.zeros(width)
        q[jmax] = 1.0
        alphas = np.empty(self.steps)
        for i in range(self.steps):
            target = self.model.p0((i + 1) * dt)
            alphas[i] = (math.log(float(np.sum(q * np.exp(-x * dt)))) - math.log(target)) / dt
            moved = q * np.exp(-(alphas[i] + x) * dt)
            q = self._spread(moved, probs, shift, jmax)
        built = {"alphas": alphas, "x": x, "probs": probs, "shift": shift,
                 "jmax": np.array([jmax], dtype=float), "q_end": q}  # fmt: skip
        self._built.update(built)
        return self._built

    @staticmethod
    def _spread(values: FloatArray, probs: FloatArray, shift: FloatArray, jmax: int) -> FloatArray:
        """Push values at step i forward to step i + 1 along the branches."""
        width = values.size
        out = np.zeros(width)
        mid = np.arange(width) + shift.astype(int)
        for b, off in enumerate((-1, 0, 1)):
            np.add.at(out, np.clip(mid + off, 0, width - 1), values * probs[b])
        return out

    def _roll_back(self, values: FloatArray, i: int) -> FloatArray:
        """Expected discounted value at step i of ``values`` given at step i + 1."""
        b = self._build()
        width = values.size
        mid = np.arange(width) + b["shift"].astype(int)
        exp = np.zeros(width)
        for k, off in enumerate((-1, 0, 1)):
            exp += b["probs"][k] * values[np.clip(mid + off, 0, width - 1)]
        out: FloatArray = np.exp(-(b["alphas"][i] + b["x"]) * self.dt) * exp
        return out

    def _step_of(self, t: float) -> int:
        n = round(t / self.dt)
        if abs(n * self.dt - t) > 1e-9 or not 0 <= n <= self.steps:
            raise InvalidParameterError(f"time {t} is not on the tree's grid")
        return n

    def discount(self, t: float) -> float:
        """P(0, t) from the tree (equals the curve at grid times by construction)."""
        values = np.ones(2 * int(self._build()["jmax"][0]) + 1)
        for i in reversed(range(self._step_of(t))):
            values = self._roll_back(values, i)
        return float(values[int(self._build()["jmax"][0])])

    def zcb_at_nodes(self, t: float, s: float) -> FloatArray:
        """Tree price at time t of the bond paying 1 at s, one value per node (middle node =
        x of 0)."""
        nt, ns = self._step_of(t), self._step_of(s)
        values = np.ones(2 * int(self._build()["jmax"][0]) + 1)
        for i in reversed(range(nt, ns)):
            values = self._roll_back(values, i)
        return values

    def zcb_option(self, t: float, s: float, strike: float, call: bool) -> float:
        """European option on the tree. The payoff's kink falls between nodes, so the error is
        first order in dt with a coefficient that drifts as the strike's place between nodes
        moves (dx shrinks like sqrt(dt)); with the strike on a node it is a clean first order."""
        nt = self._step_of(t)
        jmax = int(self._build()["jmax"][0])
        values = self.zcb_at_nodes(t, s)
        values = np.maximum((values - strike) if call else (strike - values), 0.0)
        for i in reversed(range(nt)):
            values = self._roll_back(values, i)
        return float(values[jmax])


# --- calibration ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class HullWhiteFit:
    model: HullWhite
    model_vols: FloatArray  # normal vols the fitted model implies, same order as the inputs
    rmse_bp: float


def calibrate(
    curve: DiscountCurve,
    curve_date: dt.date,
    swaptions: list[Swaption],
    normal_vols: FloatArray,
    start: tuple[float, float] = (0.03, 0.009),
) -> HullWhiteFit:
    """Fit (a, sigma) to swaption prices given as normal (Bachelier) vols. Residuals are in
    normal vol (each model price turned back into a vol), so every swaption counts alike."""
    df = discount_fn(curve, curve_date)
    vols = np.asarray(normal_vols, dtype=float)
    if len(swaptions) != vols.size or vols.size < 2:
        raise InvalidParameterError("need at least two swaptions, one vol each")

    def model_vols(p: FloatArray) -> FloatArray:
        m = HullWhite(curve, float(p[0]), float(p[1]))
        return np.array([
            sw.implied_vol(swaption_value(m, sw, curve_date), df, curve_date, VolModel.BACHELIER)
            for sw in swaptions
        ])  # fmt: skip

    def residuals(p: FloatArray) -> FloatArray:
        out: FloatArray = (model_vols(p) - vols) * 1e4  # in bp of normal vol
        return out

    res = least_squares(
        residuals, np.array(start),
        bounds=([A_BOUNDS[0], SIGMA_BOUNDS[0]], [A_BOUNDS[1], SIGMA_BOUNDS[1]]),
        x_scale=np.array([0.01, 0.001]), xtol=1e-12, ftol=1e-12,
    )  # fmt: skip
    if not res.success:
        raise ConvergenceError(f"Hull-White calibration failed: {res.message}")
    fitted = model_vols(res.x)
    return HullWhiteFit(
        HullWhite(curve, float(res.x[0]), float(res.x[1])),
        fitted,
        float(np.sqrt(np.mean((fitted - vols) ** 2)) * 1e4),
    )
