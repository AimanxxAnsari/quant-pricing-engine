"""Price and risk of instruments that fall between the pillars, under each interpolation:

    uv run python -m quant_pricing.studies.rates_risk_study

Every interpolation prices the curve's own quotes exactly, so they can only disagree on
instruments the quotes do not pin down. Two markets, the latest day of each (data as in the
curve studies; the Bank of England file is downloaded by hand):

* **SONIA.** Quotes: the 20 swaps of the Bank of England round trip, priced on the Bank's own
  curve. Positions (10m notional): receive fixed on a 13-year swap, and pay fixed on a 10-year
  swap starting in 10 years, both struck at the Bank curve's par rate. On the Bank's curve they
  are worth exactly 0, so each method's PV is its mispricing.
* **US Treasury.** Quotes: the day's par yields (par bonds). Positions (10m face): zero-coupon
  bonds (STRIPS) paying in 13 and 25 years. No outside truth here: the spread across methods
  is what the choice is worth.

For each: PV, parallel DV01, key-rate deltas (1 bp per quote, curve rebuilt), how many quotes
carry at least 1% of the DV01, how much risk sits on quotes of the opposite sign to the DV01,
and the gap between the sum of key-rate deltas and the parallel DV01 (non-linearity at 1 bp).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.rates.bootstrap import year
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.curve import Interpolation
from quant_pricing.rates.instruments import DiscountFn, OisSwap
from quant_pricing.rates.market_data import boe_ois, treasury_par_yields
from quant_pricing.rates.risk import CurveBuilder, Pricer, SwapPosition, risk_reports
from quant_pricing.rates.schedule import add_tenor
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies import rates_boe_study
from quant_pricing.studies.rates_curve_study import NAMES
from quant_pricing.studies.rates_curve_study import _bonds as treasury_bonds

UK, US = Calendar("UK"), Calendar("US")
NOTIONAL = 1e7
SHARE = 0.01  # a quote "carries" risk if its delta is at least 1% of the DV01
STRIPS = ("13Y", "25Y")
KINK_SHARE = 0.01  # up and down deltas this far apart (share of DV01) mean a kink
SHOWN = {"SONIA": "13Y receiver", "Treasury": "13Y STRIP"}  # charted positions


def _sonia(root: Path) -> dict[str, Any]:
    boe = boe_ois(root)[-1]
    truth = rates_boe_study.truth(boe)
    quotes = tuple(rates_boe_study.quotes(boe, truth))
    start = UK.adjust(add_tenor(boe.date, "10Y"), BusinessDay.MODIFIED_FOLLOWING)
    spot, fwd = OisSwap(boe.date, "13Y", 0.0, UK), OisSwap(start, "10Y", 0.0, UK)
    positions = {
        "13Y receiver": SwapPosition(
            OisSwap(spot.start, spot.tenor, spot.par_rate(truth), UK), NOTIONAL, payer=False
        ),
        "10Y into 10Y payer": SwapPosition(
            OisSwap(fwd.start, fwd.tenor, fwd.par_rate(truth), UK), NOTIONAL
        ),
    }
    return {
        "market": "SONIA",
        "builder": CurveBuilder(boe.date, quotes),
        "tenors": [q.tenor for q in quotes],
        "pricers": {k: p.pv for k, p in positions.items()},
        "rates": {k: p.par_rate for k, p in positions.items()},  # par rate on a curve
        "truth_rate": {k: p.swap.rate for k, p in positions.items()},
    }


def _strip(date: dt.date, tenor: str) -> tuple[Pricer, Any]:
    pay = US.adjust(add_tenor(date, tenor), BusinessDay.FOLLOWING)

    def price(df: DiscountFn) -> float:
        return NOTIONAL * df(pay)

    def zero(df: DiscountFn) -> float:  # continuously compounded zero rate to the payment
        return -math.log(df(pay)) / year(date, pay)

    return price, zero


def _treasury(root: Path) -> dict[str, Any]:
    day = treasury_par_yields(root, dt.date.today().year)[-1]
    strips = {f"{t} STRIP": _strip(day.date, t) for t in STRIPS}
    return {
        "market": "Treasury",
        "builder": CurveBuilder(day.date, tuple(treasury_bonds(day))),
        "tenors": list(day.tenors),
        "pricers": {k: v[0] for k, v in strips.items()},
        "rates": {k: v[1] for k, v in strips.items()},
        "truth_rate": {},
    }


def _summary(rep: dict[str, Any]) -> dict[str, Any]:
    krd = np.array(rep["key_rate"])
    dv01 = rep["dv01"]
    opposite = krd[np.sign(krd) == -np.sign(dv01)]
    gap = np.abs(np.array(rep["key_rate_up"]) - np.array(rep["key_rate_down"]))
    return {
        **rep,
        "asymmetry_share": float(gap.max() / abs(dv01)),
        "carrying": int(np.sum(np.abs(krd) >= SHARE * abs(dv01))),
        "opposite_share": float(np.sum(np.abs(opposite)) / abs(dv01)),
        "sum_gap_share": float((krd.sum() - dv01) / dv01),
    }


def run_market(m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"market": m["market"], "tenors": m["tenors"], "methods": {}}
    out["date"] = m["builder"].curve_date.isoformat()
    out["truth_rate"] = m["truth_rate"]
    for interp in Interpolation:
        b = m["builder"].with_method(interp)
        reps = risk_reports(b, m["pricers"])
        df = b.df(b.build())
        out["methods"][interp.value] = {
            k: {**_summary(r), "rate": m["rates"][k](df)} for k, r in reps.items()
        }
    return out


def run_all(root: Path) -> dict[str, Any]:
    return {mk["market"]: run_market(mk) for mk in (_sonia(root), _treasury(root))}


def _bars(ax: Any, res: dict[str, Any], position: str, t: plotting.Theme) -> None:
    methods = res["methods"]
    krd = np.array([methods[i.value][position]["key_rate"] for i in Interpolation])
    dv01 = max(abs(methods[i.value][position]["dv01"]) for i in Interpolation)
    keep = np.flatnonzero(np.max(np.abs(krd), axis=0) >= SHARE * dv01)
    x = np.arange(keep.size)
    width = 0.8 / len(Interpolation)
    for j, interp in enumerate(Interpolation):
        ax.bar(x + (j - 1.5) * width, krd[j, keep], width, color=t.series[j], label=NAMES[interp])
    ax.axhline(0, color=t.baseline, lw=0.8)
    ax.set_xticks(x, [res["tenors"][k] for k in keep])
    ax.set_xlabel("quote moved up 1 bp")
    ax.set_ylabel("change in PV (per 10m)")


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, (market, position) in zip(axes, SHOWN.items(), strict=True):
        r = res[market]
        _bars(ax, r, position, t)
        sub = f"key-rate deltas, {r['date']}, quotes carrying at least 1% shown"
        plotting.title(ax, f"{market}: {position}", sub, t)
    plotting.legend_top(axes[0], t=t, loc="lower left")
    fig.tight_layout()
    return fig


def _rows(res: dict[str, Any]) -> list[list[str]]:
    rows = []
    for market, r in res.items():
        positions = list(next(iter(r["methods"].values())))
        for pos in positions:
            for interp in Interpolation:
                s = r["methods"][interp.value][pos]
                gap = (
                    f"{(s['rate'] - r['truth_rate'][pos]) * 1e4:+.2f}"
                    if pos in r["truth_rate"] else "n/a"
                )  # fmt: skip
                rows.append([
                    market, pos, NAMES[interp], f"{s['pv']:,.0f}", f"{100 * s['rate']:.4f}", gap,
                    f"{s['dv01']:,.0f}", str(s["carrying"]), f"{100 * s['opposite_share']:.1f}",
                    f"{100 * s['sum_gap_share']:+.2f}", f"{100 * s['asymmetry_share']:.2f}",
                ])  # fmt: skip
    return rows


def _spread(r: dict[str, Any], pos: str, key: str) -> float:
    vals = [r["methods"][i.value][pos][key] for i in Interpolation]
    return float(max(vals) - min(vals))


def _risk_lines(res: dict[str, Any]) -> str:
    out = []
    for market, pos in (("SONIA", "13Y receiver"), ("Treasury", "13Y STRIP")):
        m = res[market]["methods"]
        by = sorted(Interpolation, key=lambda i: m[i.value][pos]["carrying"])
        lo, hi = by[0], by[-1]
        out.append(
            f"- Where the risk sits ({market} {pos}): {NAMES[lo]} puts it on "
            f"{m[lo.value][pos]['carrying']} quotes, {NAMES[hi]} on {m[hi.value][pos]['carrying']},"
            f" with {100 * m[hi.value][pos]['opposite_share']:.0f}% of the DV01 on quotes of the "
            "opposite sign: a hedge that sells some maturities to buy others."
        )
    so = res["SONIA"]["methods"]
    fwd = [so[i.value]["10Y into 10Y payer"]["opposite_share"] for i in Interpolation]
    out.append(
        f"- The forward swap is long one maturity and short another, so every method shows "
        f"{100 * min(fwd):.0f}% to {100 * max(fwd):.0f}% opposite-sign risk: that column only "
        "means something for single-maturity positions."
    )
    kinked = [
        (market, pos, i, s)
        for market, r in res.items()
        for i in Interpolation
        for pos, s in r["methods"][i.value].items()
        if s["asymmetry_share"] > KINK_SHARE
    ]
    if kinked:
        worst = max(kinked, key=lambda k: k[3]["asymmetry_share"])
        names = _join_names(sorted({k[2] for k in kinked}, key=list(Interpolation).index))
        out.append(
            f"- Kinks: only {names} has up and down deltas more than {100 * KINK_SHARE:g}% of the "
            f"DV01 apart (worst {100 * worst[3]['asymmetry_share']:.0f}%, {worst[0]} {worst[1]}), "
            f"and there the key-rate deltas miss the DV01 by up to "
            f"{100 * max(abs(k[3]['sum_gap_share']) for k in kinked):.1f}%. Its formula changes "
            "region as quotes move (see `rates/risk.py`), so its 1 bp risk depends on the bump."
        )
    else:
        out.append(f"- No method has up and down deltas more than {100 * KINK_SHARE:g}% apart.")
    return "\n".join(out)


def _join_names(items: list[Interpolation]) -> str:
    names = [NAMES[i] for i in items]
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + " and " + names[-1]


def readme_block(res: dict[str, Any]) -> str:
    table = md_table(
        ["market", "position", "interpolation", "PV", "rate (%)", "rate minus Bank curve (bp)",
         "DV01", "quotes carrying 1%+", "opposite-sign risk (% of DV01)",
         "key-rate sum minus DV01 (%)", "largest up/down delta gap (% of DV01)"],
        _rows(res),
    )  # fmt: skip
    so, tr = res["SONIA"], res["Treasury"]
    lines = []
    for market, r in res.items():
        for pos in next(iter(r["methods"].values())):
            worst = max(Interpolation, key=lambda i: abs(r["methods"][i.value][pos]["pv"]))
            spread = _spread(r, pos, "pv")
            dv_spread = _spread(r, pos, "dv01")
            dv01 = abs(r["methods"][Interpolation.LOG_LINEAR_DF.value][pos]["dv01"])
            note = (
                f"largest mispricing {NAMES[worst]} "
                f"({r['methods'][worst.value][pos]['pv']:,.0f})"
                if pos in r["truth_rate"] else "no outside truth"
            )  # fmt: skip
            lines.append(
                f"- {market} {pos}: the methods' PVs span {spread:,.0f} "
                f"(worth {spread / dv01:.2f} bp of rate; {note}); their DV01s differ by "
                f"{100 * dv_spread / dv01:.2f}%."
            )
    spread_lines = "\n".join(lines)
    risk_lines = _risk_lines(res)
    fig = plotting.picture_md("reports/figures/rates_risk.png", "Key-rate deltas by interpolation")
    return f"""
Generated by `uv run python -m quant_pricing.studies.rates_risk_study`: SONIA from the Bank of
England curve of {so["date"]} (the round-trip quotes above), US Treasury par yields of
{tr["date"]} (data through those dates; the numbers change with new data). Notional 10m.
DV01 and key-rate deltas are PV changes for a 1 bp rise in the quotes, with the curve rebuilt.

{fig}

{table}

{spread_lines}
{risk_lines}
"""


def _jsonable(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(res, default=float))
    return out


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "rates_risk.png"
    )
    (root / "reports" / "rates_risk.json").write_text(json.dumps(_jsonable(res), indent=2) + "\n")
    inject_file(root / "README.md", "RATES_RISK", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
