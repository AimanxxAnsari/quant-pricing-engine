"""Caps, floors and swaptions on the SONIA curve (Bank of England, latest day):

    uv run python -m quant_pricing.studies.rates_options_study

There are no free market quotes for SONIA cap or swaption volatilities, so one illustrative
normal volatility (``NORMAL_VOL``) is used throughout; the questions are about the models, not
about matching a market.

1. Black against Bachelier: price caps with a flat normal vol at strikes around the money and
   find the Black vol that gives the same price. A flat normal market shows up as a downward
   sloping Black smile.
2. Backward-looking caplets: value each caplet of a 5-year quarterly cap in arrears (variance to
   t_s + tau / 3) and forward-looking (variance to t_s), at the money.
3. Swaptions: at-the-money premia for a grid of expiries and tenors, the payer-receiver parity
   gap over the grid at three strikes, and how much the curve interpolation moves a premium.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.rates.bootstrap import year
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.curve import Interpolation
from quant_pricing.rates.instruments import DiscountFn, OisSwap
from quant_pricing.rates.market_data import boe_ois
from quant_pricing.rates.options import CapFloor, Swaption, VolModel
from quant_pricing.rates.risk import CurveBuilder, SwapPosition
from quant_pricing.rates.schedule import add_tenor
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies import rates_boe_study

UK = Calendar("UK")
NORMAL_VOL = 0.0090  # 90 bp a year, illustrative
NOTIONAL = 1e7
CAP_TENORS = ("1Y", "5Y", "10Y")
STRIKE_OFFSETS_BP = np.arange(-150, 151, 25)
ARREARS_TENOR = "5Y"
EXPIRIES = ("1Y", "2Y", "5Y", "10Y")
SWAP_TENORS = ("2Y", "5Y", "10Y")
PARITY_OFFSETS_BP = (-100, 0, 100)
METHOD_EXPIRY, METHOD_TENOR = "10Y", "10Y"


def _cap_swap(date: Any, tenor: str) -> OisSwap:
    return OisSwap(date, tenor, 0.0, UK, frequency="3M")


def _smile(df: DiscountFn, date: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tenor in CAP_TENORS:
        swap = _cap_swap(date, tenor)
        atm = swap.par_rate(df)  # the cap's at-the-money strike: the quarterly swap rate
        black = []
        for off in STRIKE_OFFSETS_BP:
            cap = CapFloor(swap, atm + off * 1e-4, NOTIONAL)
            price = cap.value(df, date, NORMAL_VOL, VolModel.BACHELIER)
            black.append(cap.implied_vol(price, df, date, VolModel.BLACK))
        out[tenor] = {"atm": atm, "black_vol": black}
    return out


def _arrears(df: DiscountFn, date: Any) -> dict[str, Any]:
    swap = _cap_swap(date, ARREARS_TENOR)
    atm = swap.par_rate(df)
    rows = []
    for c in CapFloor(swap, atm, NOTIONAL).caplets():
        old = type(c)(c.start, c.end, c.tau, c.cap, in_arrears=False)
        rows.append({
            "start_years": year(date, c.start),
            "arrears": NOTIONAL * c.value(df, date, atm, NORMAL_VOL, VolModel.BACHELIER),
            "forward_looking": NOTIONAL * old.value(df, date, atm, NORMAL_VOL, VolModel.BACHELIER),
        })  # fmt: skip
    total = {k: sum(r[k] for r in rows) for k in ("arrears", "forward_looking")}
    return {"atm": atm, "caplets": rows, "total": total}


def _start(date: Any, tenor: str) -> Any:
    return UK.adjust(add_tenor(date, tenor), BusinessDay.MODIFIED_FOLLOWING)


def _swaptions(df: DiscountFn, date: Any) -> dict[str, Any]:
    grid, parity = {}, 0.0
    for e in EXPIRIES:
        for n in SWAP_TENORS:
            swap = OisSwap(_start(date, e), n, 0.0, UK)
            s = swap.par_rate(df)
            atm = Swaption(swap, s, NOTIONAL)
            grid[f"{e}x{n}"] = {
                "forward": s,
                "premium_bp": atm.value(df, date, NORMAL_VOL, VolModel.BACHELIER) / NOTIONAL * 1e4,
            }
            for off in PARITY_OFFSETS_BP:
                k = s + off * 1e-4
                pay = Swaption(swap, k, NOTIONAL).value(df, date, NORMAL_VOL, VolModel.BACHELIER)
                rec = Swaption(swap, k, NOTIONAL, payer=False)
                gap = pay - rec.value(df, date, NORMAL_VOL, VolModel.BACHELIER)
                fwd = SwapPosition(OisSwap(swap.start, n, k, UK), NOTIONAL).pv(df)
                parity = max(parity, abs(gap - fwd))
    return {"grid": grid, "parity_max_gap": parity}


def _by_method(builder: CurveBuilder) -> dict[str, Any]:
    date = builder.curve_date
    swap = OisSwap(_start(date, METHOD_EXPIRY), METHOD_TENOR, 0.0, UK)
    base = builder.with_method(Interpolation.LOG_LINEAR_DF)
    base_df = base.df(base.build())
    strike = swap.par_rate(base_df)  # struck at the log-linear forward, held for all methods
    swpt = Swaption(swap, strike, NOTIONAL)
    vega = swpt.value(base_df, date, NORMAL_VOL + 1e-4, VolModel.BACHELIER) - swpt.value(
        base_df, date, NORMAL_VOL, VolModel.BACHELIER
    )  # premium change for 1 bp of normal vol
    out: dict[str, Any] = {"vega_per_bp": vega}
    for interp in Interpolation:
        df = builder.df(builder.with_method(interp).build())
        out[interp.value] = {
            "forward": swap.par_rate(df),
            "premium": Swaption(swap, strike, NOTIONAL).value(
                df, date, NORMAL_VOL, VolModel.BACHELIER
            ),
        }
    return out


def run_all(root: Path) -> dict[str, Any]:
    boe = boe_ois(root)[-1]
    quotes = tuple(rates_boe_study.quotes(boe, rates_boe_study.truth(boe)))
    builder = CurveBuilder(boe.date, quotes, Interpolation.MONOTONE_CONVEX)
    df = builder.df(builder.build())
    return {
        "date": boe.date.isoformat(),
        "normal_vol": NORMAL_VOL,
        "smile": _smile(df, boe.date),
        "arrears": _arrears(df, boe.date),
        "swaptions": _swaptions(df, boe.date),
        "by_method": _by_method(builder),
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, tenor in enumerate(CAP_TENORS):
        s = res["smile"][tenor]
        ax1.plot(STRIKE_OFFSETS_BP, 100 * np.array(s["black_vol"]), marker="o", ms=3,
                 color=t.series[i], label=f"{tenor} cap")  # fmt: skip
    ax1.set_xlabel("strike minus at-the-money (bp)")
    ax1.set_ylabel("Black vol giving the same price (%)")
    sub = f"caps priced at {NORMAL_VOL * 1e4:.0f} bp normal, SONIA {res['date']}"
    plotting.title(ax1, "A flat normal vol is a Black skew", sub, t)
    plotting.legend_top(ax1, t=t, loc="upper right")
    rows = res["arrears"]["caplets"]
    later = rows[1:]  # the first caplet is worth 0 fixed at the start: no ratio
    ax2.plot([r["start_years"] for r in later],
             [100 * (r["arrears"] / r["forward_looking"] - 1) for r in later],
             marker="o", ms=3, color=t.series[0])  # fmt: skip
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xlabel("caplet start (years)")
    ax2.set_ylabel("in-arrears value above fixed-at-start (%)")
    sub = (f"{ARREARS_TENOR} quarterly cap at the money; first caplet "
           f"{rows[0]['arrears']:,.0f} against 0 per 10m")  # fmt: skip
    plotting.title(ax2, "Backward-looking caplets are worth more", sub, t)
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    sm, ar, sw, bm = res["smile"], res["arrears"], res["swaptions"], res["by_method"]
    lo, hi = STRIKE_OFFSETS_BP[0], STRIKE_OFFSETS_BP[-1]
    smile_rows = [
        [t, f"{100 * sm[t]['atm']:.3f}", f"{100 * sm[t]['black_vol'][0]:.2f}",
         f"{100 * sm[t]['black_vol'][len(STRIKE_OFFSETS_BP) // 2]:.2f}",
         f"{100 * sm[t]['black_vol'][-1]:.2f}"]
        for t in CAP_TENORS
    ]  # fmt: skip
    smile_table = md_table(
        ["cap", "at-the-money strike (%)", f"Black vol at {lo:+d} bp (%)", "at the money",
         f"at {hi:+d} bp"],
        smile_rows,
    )  # fmt: skip
    grid_rows = [
        [e] + [f"{sw['grid'][f'{e}x{n}']['premium_bp']:.1f}" for n in SWAP_TENORS] for e in EXPIRIES
    ]
    grid_table = md_table(["expiry \\ tenor"] + list(SWAP_TENORS), grid_rows)
    first, rest = ar["caplets"][0], ar["caplets"][1:]
    uplift = ar["total"]["arrears"] / ar["total"]["forward_looking"] - 1
    later = np.mean([r["arrears"] / r["forward_looking"] - 1 for r in rest[-4:]])
    prem = [bm[i.value]["premium"] for i in Interpolation]
    fwds = [bm[i.value]["forward"] for i in Interpolation]
    vol_bp = (max(prem) - min(prem)) / bm["vega_per_bp"]
    fig = plotting.picture_md("reports/figures/rates_options.png", "Cap smiles and caplets")
    return f"""
Generated by `uv run python -m quant_pricing.studies.rates_options_study` on the Bank of England
SONIA curve of {res["date"]} (monotone convex), data through that date. There are no free
SONIA option quotes, so every option is priced at one illustrative normal vol of
{NORMAL_VOL * 1e4:.0f} bp; the results are about the models.

Caplet on the compounded rate over $[s, e]$, paid at $e$, with $F = (D(s)/D(e) - 1)/\\tau$:
$\\text{{caplet}} = N\\tau D(e)\\,\\text{{Bachelier}}(F, K, T_s + \\tau/3, \\sigma_n)$; swaption
$= N A\\,\\text{{Bachelier}}(S, K, T, \\sigma_n)$ with forward swap rate $S$ and annuity $A$.

{fig}

{smile_table}

- A market that is flat in normal vol needs a Black vol that falls with the strike: for the
  {CAP_TENORS[1]} cap it goes from {100 * sm[CAP_TENORS[1]]["black_vol"][0]:.1f}% at {lo:+d} bp to
  {100 * sm[CAP_TENORS[1]]["black_vol"][-1]:.1f}% at {hi:+d} bp. Lognormal vol scales with the
  rate level, so the same absolute moves are a larger share of a lower strike.
- In arrears, the first caplet (starting today) is worth {first["arrears"]:,.0f} against
  {first["forward_looking"]:,.0f} fixed at the start: its rate is still being set. Over the
  {ARREARS_TENOR} cap the backward-looking value is {100 * uplift:.1f}% higher; for the last
  year's caplets the gap is {100 * later:.1f}%, since tau / 3 is small next to their expiry.

At-the-money swaption premia (bp of notional, payer = receiver at the money):

{grid_table}

- Payer minus receiver equals the forward swap to {sw["parity_max_gap"]:.1e} per 10m over the
  grid at {", ".join(f"{o:+d}" for o in PARITY_OFFSETS_BP)} bp.
- Curve method: the {METHOD_EXPIRY}x{METHOD_TENOR} forward swap rate moves by
  {(max(fwds) - min(fwds)) * 1e4:.2f} bp across the four interpolations and a swaption struck
  at the log-linear forward by {max(prem) - min(prem):,.0f} per 10m, against a premium of
  {np.mean(prem):,.0f}. That is what {vol_bp:.2f} bp of normal vol would change.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "rates_options.png"
    )
    (root / "reports" / "rates_options.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "RATES_OPTIONS", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
