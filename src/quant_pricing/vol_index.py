"""A 30-day volatility index built the way published vol indices are: from a variance swap.

For one expiry T with forward F, the fair variance of a variance swap is

    sigma_VS^2 T = 2 int_0^inf Q(K) / K^2 dK      (undiscounted, F = 1 after scaling)

where Q is the price of the out-of-the-money option at strike K (put below F, call above).
The VIX formula is a sum over listed strikes of this integral; here the integral is taken on a
fine log-strike grid from a smile given at a few strikes:

* implied vol is linear in k = ln(K / F) between the quoted strikes;
* beyond the outermost quotes, ``wings="truncate"`` stops the integral there (the VIX rule;
  biased down when strikes are few) and ``wings="flat"`` carries the last vol out to
  ``WING_SDS`` standard deviations (biased up when the wings are steep);
* in k the integral is 2 int Q(e^k) e^{-k} dk.

The 30-day index interpolates total variance between the two expiries either side of 30 days
(the VIX rule), converts to an annual vol and quotes it in percent:

    sigma_30^2 = (T1 s1^2 (T2 - T30) / (T2 - T1) + T2 s2^2 (T30 - T1) / (T2 - T1)) / T30
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray

Wings = Literal["truncate", "flat"]
THIRTY_DAYS = 30 / 365
WING_SDS = 6.0
GRID_POINTS = 2001


@dataclass(frozen=True)
class Smile:
    """One expiry: years to expiry, log-moneyness of the quotes and their implied vols."""

    expiry: float
    k: FloatArray
    vol: FloatArray

    def __post_init__(self) -> None:
        if self.expiry <= 0 or self.k.shape != self.vol.shape or self.k.size < 1:
            raise InvalidParameterError("a smile needs expiry > 0 and one vol per strike")
        if np.any(~(self.vol > 0)) or np.any(np.diff(self.k) <= 0):
            raise InvalidParameterError("vols must be positive and strikes increasing")


def variance_swap_vol(s: Smile, wings: Wings = "truncate") -> float:
    """sigma_VS from the smile (annual, decimal)."""
    if wings == "truncate":
        if s.k.size < 2:
            raise InvalidParameterError("truncated wings need at least two strikes")
        lo, hi = float(s.k.min()), float(s.k.max())
    elif wings == "flat":
        half = WING_SDS * float(s.vol.max()) * math.sqrt(s.expiry)
        lo, hi = min(-half, float(s.k.min())), max(half, float(s.k.max()))
    else:
        raise InvalidParameterError(f"unknown wings {wings!r}")
    k = np.linspace(lo, hi, GRID_POINTS)
    vol = np.interp(k, s.k, s.vol)  # linear inside, flat outside
    sd = vol * math.sqrt(s.expiry)
    d1 = -k / sd + 0.5 * sd
    call = ndtr(d1) - np.exp(k) * ndtr(d1 - sd)
    put = call - (1 - np.exp(k))
    q = np.where(k >= 0, call, put)
    total = 2 * np.trapezoid(q * np.exp(-k), k)
    return math.sqrt(total / s.expiry)


def thirty_day_index(
    near: Smile, far: Smile, target: float = THIRTY_DAYS, wings: Wings = "truncate"
) -> float:
    """The VIX-style index in percent from the expiries either side of ``target`` years."""
    t1, t2 = near.expiry, far.expiry
    if not t1 <= target <= t2 or t1 == t2:
        raise InvalidParameterError("need one expiry at or before the target and one after")
    v1, v2 = variance_swap_vol(near, wings) ** 2, variance_swap_vol(far, wings) ** 2
    total = (t1 * v1 * (t2 - target) + t2 * v2 * (target - t1)) / (t2 - t1)
    return 100 * math.sqrt(total / target)


def parity_forward(strikes: ArrayLike, calls: ArrayLike, puts: ArrayLike) -> float:
    """Forward from inverse-quoted call and put prices (a fraction of the forward) at the same
    strikes, no discounting: c - p = (F - K) / F, so F = K / (1 - (c - p)). Median over strikes."""
    k = np.asarray(strikes, dtype=float)
    diff = np.asarray(calls, dtype=float) - np.asarray(puts, dtype=float)
    if k.size == 0 or k.shape != diff.shape or np.any(diff >= 1):
        raise InvalidParameterError("need matching call and put marks, c - p < 1")
    return float(np.median(k / (1 - diff)))
