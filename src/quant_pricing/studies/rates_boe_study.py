"""Round trip on the Bank of England SONIA curve: how close does each interpolation get to the
Bank's own smooth curve when it only sees par swap rates?

    uv run python -m quant_pricing.studies.rates_boe_study

Needs the Bank's yield-curve zip, downloaded by hand into data/raw/boe/ (see
``rates.market_data``). For each day in the file:

1. Take the Bank's fitted curve as the truth. Between its grid points (monthly to 5 years,
   half-yearly to 25) ln D = -z t is joined by a cubic Hermite spline whose slopes are the
   Bank's own forwards; past 25 years the Bank's 25-year forward is held flat.
2. Price standard SONIA OIS swaps (1 month to 25 years, annual ACT/365F, UK calendar, modified
   following, start today) on the truth and take their par rates: the "quotes".
3. Bootstrap the quotes with each interpolation and compare its zero rates and instantaneous
   forwards with the Bank's at every grid point from 1 month to 25 years.

The truth's own interpolation adds a little error, measured by building it on every other grid
point and checking the points left out: an upper bound, since the full grid is twice as dense.
(A natural spline on the zero rate alone missed by 1 bp in the first months; with the forwards
as slopes the miss is about 0.01 bp.)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from quant_pricing import plotting
from quant_pricing.rates.bootstrap import bootstrap, discount_fn, year
from quant_pricing.rates.calendars import Calendar
from quant_pricing.rates.curve import DiscountCurve, Interpolation
from quant_pricing.rates.instruments import DiscountFn, OisSwap
from quant_pricing.rates.market_data import BoeCurve, boe_ois
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies.rates_curve_study import NAMES

UK = Calendar("UK")
TENORS = (
    "1M", "2M", "3M", "6M", "9M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y", "8Y", "9Y",
    "10Y", "12Y", "15Y", "20Y", "25Y",
)  # fmt: skip
JUMP_H = 1e-6  # one-sided step for instantaneous forwards, years


def _hermite(t: np.ndarray, z: np.ndarray, f: np.ndarray) -> CubicHermiteSpline:
    # y = z t has slope f, so the Bank's forwards give the exact slope at every grid point
    return CubicHermiteSpline(t, z * t, f)


def truth(boe: BoeCurve) -> DiscountFn:
    """Discount function of the Bank's curve between and beyond its grid points."""
    t, z = boe.times, boe.zeros
    y = _hermite(t, z, boe.forwards)
    t_end, f_end = t[-1], boe.forwards[-1]

    def df(d: Any) -> float:
        x = year(boe.date, d)
        if x <= t[0]:
            return math.exp(-z[0] * x)
        if x > t_end:
            return math.exp(-z[-1] * t_end - f_end * (x - t_end))
        return math.exp(-float(y(x)))

    return df


def quotes(boe: BoeCurve, df: DiscountFn) -> list[OisSwap]:
    swaps = [OisSwap(boe.date, tenor, 0.0, UK) for tenor in TENORS]
    return [OisSwap(boe.date, s.tenor, s.par_rate(df), UK) for s in swaps]


def _errors(boe: BoeCurve, curve: DiscountCurve) -> dict[str, Any]:
    zero = np.asarray(curve.zero(boe.times)) - boe.zeros
    fwd = np.array([curve.forward_rate(t, t + JUMP_H) for t in boe.times]) - boe.forwards
    return {
        "zero_bp": (zero * 1e4).tolist(),
        "forward_bp": (fwd * 1e4).tolist(),
        "zero_max_bp": float(np.max(np.abs(zero)) * 1e4),
        "zero_rms_bp": float(np.sqrt(np.mean(zero**2)) * 1e4),
        "forward_max_bp": float(np.max(np.abs(fwd)) * 1e4),
        "forward_rms_bp": float(np.sqrt(np.mean(fwd**2)) * 1e4),
    }


def _noise_bp(boe: BoeCurve) -> float:
    """Largest zero-rate miss of the truth built on half the grid, at the points left out."""
    t, z, f = boe.times, boe.zeros, boe.forwards
    half = _hermite(t[::2], z[::2], f[::2])
    out = t[1::2][t[1::2] < t[-1]]
    return float(np.max(np.abs(half(out) / out - z[1::2][: out.size])) * 1e4)


def one_day(boe: BoeCurve) -> dict[str, Any]:
    swaps = quotes(boe, truth(boe))
    out: dict[str, Any] = {
        "date": boe.date.isoformat(),
        "par_rates": {s.tenor: s.rate for s in swaps},
        "noise_bp": _noise_bp(boe),
    }
    for interp in Interpolation:
        curve = bootstrap(boe.date, swaps, interp)
        df = discount_fn(curve, boe.date)
        out[interp.value] = {
            **_errors(boe, curve),
            "max_residual": max(abs(s.residual(df)) for s in swaps),
        }
    return out


def run_all(days: list[BoeCurve]) -> dict[str, Any]:
    per_day = [one_day(d) for d in days]
    latest = per_day[-1]
    summary = {
        i.value: {
            "worst_zero_max_bp": max(d[i.value]["zero_max_bp"] for d in per_day),
            "mean_zero_rms_bp": float(np.mean([d[i.value]["zero_rms_bp"] for d in per_day])),
            "mean_forward_rms_bp": float(np.mean([d[i.value]["forward_rms_bp"] for d in per_day])),
        }
        for i in Interpolation
    }
    return {
        "days": len(per_day),
        "first": per_day[0]["date"],
        "latest": latest,
        "times": days[-1].times.tolist(),
        "boe_forwards": days[-1].forwards.tolist(),
        "summary": summary,
        "worst_noise_bp": max(d["noise_bp"] for d in per_day),
        "worst_residual": max(d[i.value]["max_residual"] for d in per_day for i in Interpolation),
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    times = np.array(res["times"])
    lat = res["latest"]
    ax1.plot(
        times, 100 * np.array(res["boe_forwards"]), color=t.ink, lw=2.2, label="Bank of England"
    )
    for i, interp in enumerate(Interpolation):
        e = lat[interp.value]
        f = np.array(res["boe_forwards"]) + np.array(e["forward_bp"]) / 1e4
        ax1.plot(times, 100 * f, color=t.series[i], lw=1.1, label=NAMES[interp])
        ax2.plot(times, e["zero_bp"], color=t.series[i], lw=1.2, label=NAMES[interp])
    ax1.set_xlabel("maturity (years)")
    ax1.set_ylabel("instantaneous forward (%)")
    plotting.title(ax1, "Rebuilt from 20 par swaps",
                   f"SONIA OIS, {lat['date']}, Bank of England curve as the truth", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="upper left")
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xlabel("maturity (years)")
    ax2.set_ylabel("zero rate minus the Bank's (bp)")
    plotting.title(ax2, "Zero-rate error between the pillars",
                   "at every point of the Bank's grid", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    lat, summ = res["latest"], res["summary"]
    rows = [
        [NAMES[i], f"{lat[i.value]['zero_max_bp']:.2f}", f"{lat[i.value]['zero_rms_bp']:.2f}",
         f"{lat[i.value]['forward_rms_bp']:.1f}", f"{lat[i.value]['forward_max_bp']:.1f}",
         f"{summ[i.value]['worst_zero_max_bp']:.2f}", f"{summ[i.value]['mean_forward_rms_bp']:.1f}"]
        for i in Interpolation
    ]  # fmt: skip
    table = md_table(
        ["interpolation", f"zero error, max (bp) {lat['date']}", "zero RMS (bp)",
         "forward RMS (bp)", "forward max (bp)", f"all {res['days']} days: worst zero max (bp)",
         "mean forward RMS (bp)"],
        rows,
    )  # fmt: skip
    by_zero = sorted(Interpolation, key=lambda i: summ[i.value]["worst_zero_max_bp"])
    by_fwd = sorted(Interpolation, key=lambda i: summ[i.value]["mean_forward_rms_bp"])
    best, worst = by_zero[0], by_zero[-1]
    noise_ratio = summ[best.value]["worst_zero_max_bp"] / res["worst_noise_bp"]
    fig = plotting.picture_md("reports/figures/rates_boe.png", "Bank of England round trip")
    return f"""
Generated by `uv run python -m quant_pricing.studies.rates_boe_study` from the Bank of England's
daily SONIA OIS curve, {res["first"]} to {lat["date"]} ({res["days"]} days; data through
{lat["date"]}). The Bank's site blocks scripted downloads, so the zip is saved by hand into
`data/raw/boe/` (git-ignored); the numbers change with the file used.

The Bank's fitted curve is taken as the truth. Twenty SONIA swaps (1 month to 25 years) are
priced on it, their par rates bootstrapped with each interpolation, and the result compared
with the Bank's zero rates and forwards at all {len(res["times"])} points of its grid.

{fig}

{table}

- Zero rates: {NAMES[best]} stays closest to the Bank's curve (worst
  {summ[best.value]["worst_zero_max_bp"]:.2f} bp over all days) and {NAMES[worst]} strays
  furthest ({summ[worst.value]["worst_zero_max_bp"]:.2f} bp).
- Forwards are harder: the closest on average is {NAMES[by_fwd[0]]}
  ({summ[by_fwd[0].value]["mean_forward_rms_bp"]:.1f} bp RMS), the furthest
  {NAMES[by_fwd[-1]]} ({summ[by_fwd[-1].value]["mean_forward_rms_bp"]:.1f} bp).
- Every method reprices the 20 swaps (largest error {res["worst_residual"]:.0e} per unit
  notional over all days); what differs is what each one assumes between the pillars.
- The truth curve itself is good to {res["worst_noise_bp"]:.3f} bp (built on half the Bank's
  grid and checked on the other half), {noise_ratio:.0f} times smaller than the smallest gap
  above, so the gaps are the interpolations' own.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all(boe_ois(root))
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "rates_boe.png"
    )
    slim = json.loads(json.dumps(res))
    for i in Interpolation:
        for k in ("zero_bp", "forward_bp"):
            slim["latest"][i.value].pop(k)
    slim.pop("times")
    slim.pop("boe_forwards")
    (root / "reports" / "rates_boe.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(root / "README.md", "RATES_BOE", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
