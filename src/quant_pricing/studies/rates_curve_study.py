"""How the choice of interpolation changes a bootstrapped curve, on the US Treasury par curve:

    uv run python -m quant_pricing.studies.rates_curve_study [--fetch]

``--fetch`` downloads this year's Treasury par yields again (free, no key); otherwise the copy in
data/raw/treasury/ is used (downloaded the first time). The latest day in the file is used.

1. Shape: bootstrap the same par yields with each of the four interpolations and compare the
   instantaneous forward curves: lowest forward, largest jump at an inner pillar (the first
   pillar is left out: before it the zero rate is held flat, a choice of extrapolation), and
   total variation (the sum of all ups and downs of the forward from 0 to 30 years).
2. Locality: move the 10-year par yield up 1 bp and rebuild. Bonds of 5 years and less have
   not changed, so a local method leaves the forward curve before 5 years where it was. After
   20 years every method must move: the 20- and 30-year bonds pay coupons on the moved part of
   the curve, so their pillars shift to keep them at par.
3. Long end: beyond the 30-year bond, the flat forward against Smith-Wilson with an ultimate
   forward rate.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.rates.bootstrap import bootstrap, discount_fn, year
from quant_pricing.rates.calendars import Calendar
from quant_pricing.rates.curve import DiscountCurve, Extrapolation, Interpolation, SmithWilson
from quant_pricing.rates.instruments import ParBond
from quant_pricing.rates.market_data import ParYields, treasury_par_yields
from quant_pricing.rates.schedule import Tenor
from quant_pricing.reporting import inject_file, md_table

US = Calendar("US")
GRID = np.linspace(0.005, 30.0, 6000)  # forward curve grid, years
JUMP_H = 1e-6  # one-sided step for forward limits at a pillar, years
BUMP_TENOR, BUMP = "10Y", 1e-4
SHORT, LONG = "5Y", "20Y"  # before SHORT nothing should move; after LONG coupons force a move
LONG_T = (40.0, 60.0)
SW = SmithWilson(ufr=0.0345, alpha=0.1)
NAMES = {
    Interpolation.LOG_LINEAR_DF: "log-linear DF",
    Interpolation.LINEAR_ZERO: "linear zero",
    Interpolation.CUBIC_ZERO: "cubic zero",
    Interpolation.MONOTONE_CONVEX: "monotone convex",
}


def _bonds(day: ParYields) -> list[ParBond]:
    return [ParBond(day.date, t, y, US) for t, y in day.as_dict().items()]


def _forwards(curve: DiscountCurve) -> np.ndarray:
    """Right-hand instantaneous forwards on GRID (one-sided, so a jump stays a jump)."""
    return np.array([curve.forward_rate(float(t), float(t) + JUMP_H) for t in GRID])


def _jumps(curve: DiscountCurve) -> np.ndarray:
    """Right minus left forward at each inner pillar."""
    out = []
    for t in curve.times[1:-1]:
        left = curve.forward_rate(t - JUMP_H, t)
        right = curve.forward_rate(t, t + JUMP_H)
        out.append(right - left)
    return np.array(out)


def _shape(curve: DiscountCurve) -> dict[str, float]:
    f = _forwards(curve)
    return {
        "min_forward": float(f.min()),
        "min_forward_at": float(GRID[f.argmin()]),
        "min_forward_after_first": float(f[GRID > curve.times[0]].min()),
        "max_jump_bp": float(np.max(np.abs(_jumps(curve))) * 1e4),
        "total_variation_bp": float(np.sum(np.abs(np.diff(f))) * 1e4),
    }


def _locality(day: ParYields, interp: Interpolation, base: np.ndarray) -> dict[str, Any]:
    quotes = day.as_dict()
    quotes[BUMP_TENOR] += BUMP
    bumped = replace(day, tenors=tuple(quotes), yields=tuple(quotes.values()))
    df = _forwards(bootstrap(day.date, _bonds(bumped), interp)) - base
    short, long = _pillar(day, SHORT), _pillar(day, LONG)
    return {
        "change_bp": (df * 1e4).tolist(),
        "max_short_bp": float(np.max(np.abs(df[GRID < short])) * 1e4),
        "max_long_bp": float(np.max(np.abs(df[GRID >= long])) * 1e4),
    }


def _pillar(day: ParYields, tenor: str) -> float:
    return year(day.date, ParBond(day.date, tenor, 0.0, US).pillar)


def _long_end(day: ParYields) -> dict[str, Any]:
    out: dict[str, Any] = {"ufr": SW.ufr, "alpha": SW.alpha}
    for ext in Extrapolation:
        c = bootstrap(day.date, _bonds(day), Interpolation.MONOTONE_CONVEX, ext, SW)
        out[ext.value] = {f"{t:g}": float(c.zero(t)[0]) for t in LONG_T} | {
            # annually compounded, the same basis as the UFR
            "forward_60": math.expm1(c.forward(LONG_T[1]))
        }
    return out


def run_all(day: ParYields) -> dict[str, Any]:
    methods: dict[str, Any] = {}
    for interp in Interpolation:
        curve = bootstrap(day.date, _bonds(day), interp)
        base = _forwards(curve)
        df = discount_fn(curve, day.date)
        methods[interp.value] = {
            "max_residual": max(abs(b.residual(df)) for b in _bonds(day)),
            **_shape(curve),
            "forward": base.tolist(),
            "locality": _locality(day, interp, base),
        }
    last = year(day.date, _bonds(day)[-1].pillar)
    return {
        "date": day.date.isoformat(),
        "quotes": day.as_dict(),
        "last_pillar_years": last,
        "methods": methods,
        "long_end": _long_end(day),
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, interp in enumerate(Interpolation):
        m = res["methods"][interp.value]
        ax1.plot(GRID, 100 * np.array(m["forward"]), color=t.series[i], lw=1.2,
                 label=NAMES[interp])  # fmt: skip
        ax2.plot(GRID, m["locality"]["change_bp"], color=t.series[i], lw=1.2,
                 label=NAMES[interp])  # fmt: skip
    ax1.set_xlabel("maturity (years)")
    ax1.set_ylabel("instantaneous forward (%)")
    plotting.title(ax1, "Same quotes, four forward curves",
                   f"US Treasury par curve, {res['date']}", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="upper left")
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.axvspan(0, Tenor.parse(SHORT).n, color=t.grid, alpha=0.6, lw=0)
    ax2.set_xlabel("maturity (years)")
    ax2.set_ylabel("change in forward (bp)")
    plotting.title(ax2, f"Move the {BUMP_TENOR} quote up 1 bp",
                   f"shaded: before {SHORT}, fixed by shorter bonds", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="lower left")
    fig.tight_layout()
    return fig


def _shape_table(res: dict[str, Any]) -> str:
    rows = []
    for interp in Interpolation:
        m = res["methods"][interp.value]
        loc = m["locality"]
        rows.append([
            NAMES[interp], f"{100 * m['min_forward']:.2f}", f"{m['max_jump_bp']:.1f}",
            f"{m['total_variation_bp']:.0f}", f"{loc['max_short_bp']:.4f}",
            f"{loc['max_long_bp']:.2f}",
        ])  # fmt: skip
    return md_table(
        ["interpolation", "lowest forward (%)", "largest jump at an inner pillar (bp)",
         "total variation, 0 to 30y (bp)", f"10Y +1 bp: largest forward move before {SHORT} (bp)",
         f"after {LONG} (bp)"],
        rows,
    )  # fmt: skip


def _join(items: list[str]) -> str:
    return " and ".join(items) if len(items) < 3 else ", ".join(items[:-1]) + " and " + items[-1]


def _first_interval_note(res: dict[str, Any]) -> str:
    """Monotone convex alone shapes the interval before the first pillar (the others hold the
    zero rate flat there); say so when that is where its lowest forward comes from."""
    m = res["methods"][Interpolation.MONOTONE_CONVEX.value]
    if m["min_forward"] >= m["min_forward_after_first"] - 1e-4:
        return ""
    return (
        f"- Monotone convex's lowest forward is at {m['min_forward_at']:.3f} years, before the"
        " first pillar: it shapes that interval from an extrapolated overnight end, where the"
        " other methods hold the rate flat. After the first pillar its lowest is"
        f" {100 * m['min_forward_after_first']:.2f}%.\n"
    )


def readme_block(res: dict[str, Any]) -> str:
    m = res["methods"]
    smooth = [i for i in Interpolation if m[i.value]["max_jump_bp"] < 0.1]
    roughest = max(Interpolation, key=lambda i: m[i.value]["total_variation_bp"])
    still = [i for i in Interpolation if m[i.value]["locality"]["max_short_bp"] < 1e-6]
    leakiest = max(Interpolation, key=lambda i: m[i.value]["locality"]["max_short_bp"])
    long_moves = [(i, m[i.value]["locality"]["max_long_bp"]) for i in Interpolation]
    lo, hi = min(long_moves, key=lambda x: x[1]), max(long_moves, key=lambda x: x[1])
    le = res["long_end"]
    ff, sw = le[Extrapolation.FLAT_FORWARD.value], le[Extrapolation.SMITH_WILSON.value]
    worst = max(m[i.value]["max_residual"] for i in Interpolation)
    fig = plotting.picture_md("reports/figures/rates_curves.png", "Forward curves by interpolation")
    names = _join([NAMES[i] for i in still]) or "no method"
    return f"""
Generated by `uv run python -m quant_pricing.studies.rates_curve_study --fetch` from the US
Treasury par yield curve for {res["date"]} (data through that date; free, no key; the numbers
change as new data arrives). Every method reprices every bond (largest pricing error
{worst:.0e} per unit notional); they differ only between the pillars.

{fig}

{_shape_table(res)}

{_first_interval_note(res)}- Forwards are continuous at the inner pillars only for
  {_join([NAMES[i] for i in smooth])}. The roughest forward curve is {NAMES[roughest]}
  (total variation {m[roughest.value]["total_variation_bp"]:.0f} bp).
- Locality: after a 1 bp move in the {BUMP_TENOR} quote, the forward curve before {SHORT}
  (fixed by shorter bonds) stays exactly still for {names}. The method that moves it most
  is {NAMES[leakiest]}, by up to {m[leakiest.value]["locality"]["max_short_bp"]:.4f} bp.
- After {LONG} the moves range from {lo[1]:.2f} bp ({NAMES[lo[0]]}) to {hi[1]:.2f} bp
  ({NAMES[hi[0]]}). The {LONG} and 30Y bonds pay coupons on the moved part of the curve, so
  even the local methods shift there a little; {NAMES[hi[0]]} carries the bump furthest.
- Beyond the {res["last_pillar_years"]:.0f}-year bond, the flat forward gives a 60-year zero rate of
  {100 * ff["60"]:.2f}%. Smith-Wilson (UFR {100 * le["ufr"]:.2f}%, alpha {le["alpha"]:g}, an
  illustrative choice) gives {100 * sw["60"]:.2f}%, and its 60-year forward is
  {100 * sw["forward_60"]:.2f}% (annually compounded, like the UFR).
"""


def run(root: Path, fetch: bool) -> dict[str, Any]:
    day = treasury_par_yields(root, dt.date.today().year, fetch)[-1]
    res = run_all(day)
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "rates_curves.png"
    )
    slim = {**res, "methods": {k: {kk: vv for kk, vv in v.items() if kk != "forward"}
                               for k, v in res["methods"].items()}}  # fmt: skip
    for v in slim["methods"].values():
        v["locality"] = {k: x for k, x in v["locality"].items() if k != "change_bp"}
    (root / "reports" / "rates_curves.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(root / "README.md", "RATES_CURVES", readme_block(res))
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true", help="download the Treasury par yields")
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[3], args.fetch)
