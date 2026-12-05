"""Bootstrap a discount curve from instruments.

Each instrument contributes one pillar at its last payment date, and the curve has one unknown
discount factor per pillar. The solver is pure: it builds new ``DiscountCurve`` objects and
never changes one in place.

1. Start from a flat 3% curve, or from ``guess`` (a curve with the same pillars, such as the
   unbumped curve when computing risk: the sweeps then start next to the answer).
2. Sweep the pillars in order; for pillar k, solve (Brent) for the discount factor that makes
   instrument k's residual zero, holding the other pillars at their current values.
3. Repeat sweeps until no discount factor moves by more than ``TOL``.

With log-linear or linear-zero interpolation each instrument depends only on pillars up to its
own, so the first sweep is already exact and the second confirms it. A cubic spline or monotone
convex curve lets later pillars move earlier intervals, so several sweeps are needed (the same
iterative approach as QuantLib's bootstrap for global interpolations).

Times are ACT/365F years from ``curve_date``.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from typing import Protocol

from scipy.optimize import brentq

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.rates.curve import DiscountCurve, Extrapolation, Interpolation, SmithWilson
from quant_pricing.rates.daycount import DayCount, year_fraction
from quant_pricing.rates.instruments import DiscountFn

TOL = 1e-14  # discount factors; the root finder itself stops at about 1e-15 relative
MAX_SWEEPS = 100
DF_BRACKET = (1e-4, 2.0)


class Instrument(Protocol):
    @property
    def pillar(self) -> dt.date: ...

    def residual(self, df: DiscountFn) -> float: ...


def year(curve_date: dt.date, d: dt.date) -> float:
    return year_fraction(curve_date, d, DayCount.ACT_365F)


def discount_fn(curve: DiscountCurve, curve_date: dt.date) -> DiscountFn:
    def df(d: dt.date) -> float:
        t = year(curve_date, d)
        return math.exp(curve.log_discount(t)) if t > 0 else 1.0

    return df


def bootstrap(
    curve_date: dt.date,
    instruments: Sequence[Instrument],
    interpolation: Interpolation = Interpolation.LOG_LINEAR_DF,
    extrapolation: Extrapolation = Extrapolation.FLAT_FORWARD,
    smith_wilson: SmithWilson | None = None,
    guess: DiscountCurve | None = None,
) -> DiscountCurve:
    """Discount curve that prices every instrument exactly (residual zero to ~1e-15)."""
    ordered = sorted(instruments, key=lambda x: x.pillar)
    times = tuple(year(curve_date, x.pillar) for x in ordered)
    if not ordered or times[0] <= 0 or len(set(times)) != len(times):
        raise InvalidParameterError("instruments need distinct pillars after the curve date")
    sw = smith_wilson or SmithWilson()
    if guess is not None and len(guess.times) == len(times):
        dfs = [float(x) for x in guess.discount(times)]
    else:
        dfs = [math.exp(-0.03 * t) for t in times]

    def build(values: list[float]) -> DiscountCurve:
        return DiscountCurve(times, tuple(values), interpolation, extrapolation, sw)

    for _ in range(MAX_SWEEPS):
        moved = 0.0
        for k, inst in enumerate(ordered):

            def f(x: float, k: int = k, inst: Instrument = inst) -> float:
                trial = dfs.copy()
                trial[k] = x
                return inst.residual(discount_fn(build(trial), curve_date))

            try:
                new = float(brentq(f, *DF_BRACKET, xtol=1e-16, rtol=1e-15, maxiter=200))
            except ValueError as e:
                raise ConvergenceError(f"no discount factor prices {inst} in {DF_BRACKET}") from e
            moved = max(moved, abs(new - dfs[k]))
            dfs[k] = new
        if moved < TOL:
            return build(dfs)
    raise ConvergenceError(f"bootstrap did not settle in {MAX_SWEEPS} sweeps")
