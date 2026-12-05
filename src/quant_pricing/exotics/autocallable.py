"""An autocallable note (a "Phoenix" with memory coupons and a European knock-in put).

Notional 1, reference level S_ref fixed at trade date, observation times t_1 < ... < t_n
(t_n = maturity), performance R_i = S(t_i) / S_ref. At each observation:

* coupon: if R_i >= coupon barrier, pay c, plus every coupon missed since the last one paid
  (memory); otherwise remember it as missed;
* autocall: if R_i >= autocall barrier (dates 1 to n - 1), repay 1 and stop;
* at maturity, if not called: repay 1 if R_n >= knock-in barrier, else R_n (the investor is
  short a put struck at S_ref that only bites below the barrier, observed at maturity only).

Rates are zero (options on the forward, no discounting), so the price
is the expected sum of payments. The underlying is S(t) = F(0, t) Z(t), with F(0, t) today's
forward curve and Z a martingale from 1 whose dynamics are the model. Everything is linear in
the coupon c, so on one set of paths the price is a + c b and the fair coupon (price = 1, no
fee) is (1 - a) / b.

**Static check.** With one observation (maturity only) the payoff depends on S(T) alone:
1 + c 1{R >= CB} - (1 - R)^+ 1{R < KI}, and 1{R < KI}(1 - R) = (KI - R)^+ + (1 - KI) 1{R < KI},
so the price is 1 + c D(CB) - P(KI) - (1 - KI)(1 - D(KI)) with D the digital (probability
above) and P the put on R. Any model that reprices European options gives the same number:
a check of each path simulator against its own vanilla prices.

**Delta** (Black-Scholes, spot relative to S_ref): the payoff jumps at the barriers, so
pathwise differentiation misses the jumps and is biased. Two estimators that see them:
bump and reprice with common random numbers, and the likelihood ratio
E[payoff x z_1 / (S sigma sqrt(t_1))] (z_1 the first step's normal).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray


@dataclass(frozen=True)
class Autocallable:
    observations: tuple[float, ...]  # years; the last is maturity
    autocall: float = 1.0
    coupon_barrier: float = 0.7
    knock_in: float = 0.6
    memory: bool = True

    def __post_init__(self) -> None:
        t = np.asarray(self.observations, dtype=float)
        if t.size == 0 or t[0] <= 0 or np.any(np.diff(t) <= 0):
            raise InvalidParameterError("observations must be positive and increasing")
        if not (0 < self.knock_in and 0 < self.coupon_barrier and 0 < self.autocall):
            raise InvalidParameterError("barriers must be positive")

    @property
    def maturity(self) -> float:
        return self.observations[-1]


@dataclass(frozen=True)
class Cashflows:
    """Per path: redemption (a) and coupon units (b, the number of coupons paid), plus when
    the note ended (index of the observation)."""

    redemption: FloatArray
    coupons: FloatArray
    ended: np.ndarray
    knocked_in: np.ndarray

    def price(self, coupon: float) -> tuple[float, float]:
        v = self.redemption + coupon * self.coupons
        return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size))

    def fair_coupon(self) -> float:
        b = float(self.coupons.mean())
        if b <= 0:
            raise InvalidParameterError("no coupon is ever paid: no fair coupon")
        return (1.0 - float(self.redemption.mean())) / b

    def summary(self, n_obs: int, observations: tuple[float, ...]) -> dict[str, Any]:
        ended = np.bincount(self.ended, minlength=n_obs) / self.ended.size
        return {
            "call_probability": ended[:-1].tolist(),
            "to_maturity": float(ended[-1]),
            "knock_in_probability": float(self.knocked_in.mean()),
            "expected_life": float(np.dot(ended, observations)),
            "fair_coupon": self.fair_coupon(),
        }


def cashflows(note: Autocallable, perf: FloatArray) -> Cashflows:
    """Payments for performance paths ``perf`` (shape (paths, n), R_i = S(t_i)/S_ref)."""
    r = np.asarray(perf, dtype=float)
    n = len(note.observations)
    if r.ndim != 2 or r.shape[1] != n:
        raise InvalidParameterError(f"performance must have shape (paths, {n})")
    paths = r.shape[0]
    alive = np.ones(paths, dtype=bool)
    missed = np.zeros(paths)
    coupons = np.zeros(paths)
    redemption = np.zeros(paths)
    ended = np.full(paths, n - 1)
    for i in range(n):
        above = r[:, i] >= note.coupon_barrier
        pay = alive & above
        coupons[pay] += 1.0 + (missed[pay] if note.memory else 0.0)
        missed[pay] = 0.0
        missed[alive & ~above] += 1.0
        if i < n - 1:
            call = alive & (r[:, i] >= note.autocall)
            redemption[call] = 1.0
            ended[call] = i
            alive &= ~call
    last = r[:, -1]
    knocked = alive & (last < note.knock_in)
    redemption[alive] = np.where(knocked[alive], last[alive], 1.0)
    return Cashflows(redemption, coupons, ended, knocked)


def static_price(note: Autocallable, coupon: float, digital: object, put: object) -> float:
    """One-observation note from European prices: ``digital(k)`` = P(R_T >= k) and
    ``put(k)`` = E[(k - R_T)^+], both undiscounted, on R = S_T / S_ref."""
    if len(note.observations) != 1:
        raise InvalidParameterError("the static price needs a single observation")
    assert callable(digital) and callable(put)
    ki = note.knock_in
    return (1.0 + coupon * float(digital(note.coupon_barrier)) - float(put(ki))
            - (1.0 - ki) * (1.0 - float(digital(ki))))  # fmt: skip


# --- Black-Scholes paths and delta ------------------------------------------------------------


def bs_normals(note: Autocallable, paths: int, seed: int) -> FloatArray:
    """One standard normal per path and observation interval (exact GBM needs no more)."""
    return np.random.default_rng(seed).standard_normal((paths, len(note.observations)))


def bs_performance(note: Autocallable, spot_ratio: float, vol: float, z: FloatArray,
                   growth: FloatArray | None = None) -> FloatArray:  # fmt: skip
    """R_i under Black-Scholes with zero rates: spot_ratio = S_0 / S_ref; ``growth`` optional
    F(0, t_i) / S_0 (forward drift), default 1."""
    t = np.r_[0.0, np.asarray(note.observations)]
    dt = np.diff(t)
    logs = np.cumsum(-0.5 * vol * vol * dt + vol * np.sqrt(dt) * z, axis=1)
    g = np.ones(dt.size) if growth is None else np.asarray(growth)
    out: FloatArray = spot_ratio * g * np.exp(logs)
    return out


def bs_deltas(note: Autocallable, coupon: float, vol: float, paths: int, seed: int,
              bump: float = 0.01) -> dict[str, tuple[float, float]]:  # fmt: skip
    """Delta with respect to S_0 / S_ref at 1: (estimate, standard error) for bump-and-reprice
    with common random numbers, likelihood ratio and pathwise."""
    z = bs_normals(note, paths, seed)

    def pay(m: float) -> FloatArray:
        c = cashflows(note, bs_performance(note, m, vol, z))
        out: FloatArray = c.redemption + coupon * c.coupons
        return out

    def est(x: FloatArray) -> tuple[float, float]:
        return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))

    bumped = (pay(1 + bump) - pay(1 - bump)) / (2 * bump)
    base = pay(1.0)
    t1 = note.observations[0]
    lr = base * z[:, 0] / (vol * math.sqrt(t1))
    # pathwise: only the knocked-in redemption R_n depends smoothly on the spot (dR/dS0 = R)
    perf = bs_performance(note, 1.0, vol, z)
    c = cashflows(note, perf)
    pathwise = np.where(c.knocked_in, perf[:, -1], 0.0)
    return {"bump": est(bumped), "likelihood_ratio": est(lr), "pathwise": est(pathwise)}
