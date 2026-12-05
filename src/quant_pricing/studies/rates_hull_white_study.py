"""Hull-White on the SONIA curve (Bank of England, latest day, monotone convex):

    uv run python -m quant_pricing.studies.rates_hull_white_study

1. Calibrate (a, sigma) to the co-terminal swaptions into a 10-year end date (1Yx9Y to 9Yx1Y)
   at one illustrative flat normal vol (no free SONIA vols; the same 90 bp as the options
   study), and report the fit.
2. Use the fitted model on swaptions it was not fitted to: the normal vol it implies for a grid
   of expiries and tenors, against the flat market.
3. Numerics on the fitted model: the trinomial tree reprices the curve and converges to the
   analytic bond option as steps grow; Monte Carlo (exact sampling, fixed seed) against
   Jamshidian for every calibration swaption.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.curve import Interpolation
from quant_pricing.rates.hull_white import (
    HullWhite,
    TrinomialTree,
    calibrate,
    mc_swaption,
    swaption_value,
)
from quant_pricing.rates.instruments import DiscountFn, OisSwap
from quant_pricing.rates.market_data import boe_ois
from quant_pricing.rates.options import Swaption, VolModel
from quant_pricing.rates.risk import CurveBuilder
from quant_pricing.rates.schedule import add_tenor
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies import rates_boe_study
from quant_pricing.studies.rates_options_study import NORMAL_VOL

UK = Calendar("UK")
NOTIONAL = 1e7
COTERMINAL = [(f"{e}Y", f"{10 - e}Y") for e in range(1, 10)]
GRID_EXPIRIES = (1, 2, 5, 10)
GRID_TENORS = ("2Y", "5Y", "10Y")
TREE_STEPS = (28, 56, 84, 112, 168, 224, 336, 448, 672, 896)  # multiples of 7: 2 years is a node
TREE_OPTION = (2.0, 7.0)  # option expiry and bond maturity, years
MC_PATHS, MC_SEED = 200_000, 5


def _swaption(df: DiscountFn, date: Any, expiry: str, tenor: str) -> Swaption:
    start = UK.adjust(add_tenor(date, expiry), BusinessDay.MODIFIED_FOLLOWING)
    rate = OisSwap(start, tenor, 0.0, UK).par_rate(df)
    return Swaption(OisSwap(start, tenor, rate, UK), rate, NOTIONAL)


def _model_vol(m: HullWhite, sw: Swaption, df: DiscountFn, date: Any) -> float:
    return sw.implied_vol(swaption_value(m, sw, date), df, date, VolModel.BACHELIER)


def _tree(m: HullWhite) -> list[dict[str, float]]:
    t, s = TREE_OPTION
    k = m.p0(s) / m.p0(t)  # at the money forward
    exact = m.zcb_option(t, s, k, True)
    rows = []
    for n in TREE_STEPS:
        tree = TrinomialTree(m, s, n)
        curve_err = max(abs(tree.discount(i * tree.dt) - m.p0(i * tree.dt)) for i in range(n + 1))
        # the same option with the strike moved onto the middle node: no kink between nodes
        k_node = float(tree.zcb_at_nodes(t, s)[tree.zcb_at_nodes(t, s).size // 2])
        exact_node = m.zcb_option(t, s, k_node, True)
        rows.append({
            "steps": n,
            "curve_err": curve_err,
            "rel_err": (tree.zcb_option(t, s, k, True) - exact) / exact,
            "rel_err_node": (tree.zcb_option(t, s, k_node, True) - exact_node) / exact_node,
        })  # fmt: skip
    return rows


def run_all(root: Path) -> dict[str, Any]:
    boe = boe_ois(root)[-1]
    date = boe.date
    quotes = tuple(rates_boe_study.quotes(boe, rates_boe_study.truth(boe)))
    builder = CurveBuilder(date, quotes, Interpolation.MONOTONE_CONVEX)
    curve = builder.build()
    df = builder.df(curve)
    cal = [_swaption(df, date, e, n) for e, n in COTERMINAL]
    fit = calibrate(curve, date, cal, np.full(len(cal), NORMAL_VOL))
    m = fit.model
    grid = {
        f"{e}Yx{n}": _model_vol(m, _swaption(df, date, f"{e}Y", n), df, date)
        for e in GRID_EXPIRIES
        for n in GRID_TENORS
    }
    mc = []
    for i, ((e, n), sw) in enumerate(zip(COTERMINAL, cal, strict=True)):
        value = swaption_value(m, sw, date)
        est, se = mc_swaption(m, sw, date, MC_PATHS, MC_SEED + i)  # own seed: independent
        mc.append({"swaption": f"{e}x{n}", "jamshidian": value, "mc": est, "se": se})
    return {
        "date": date.isoformat(),
        "market_vol": NORMAL_VOL,
        "a": m.a,
        "sigma": m.sigma,
        "at_bound": m.a <= 1.0001e-4,
        "fit_vols": dict(
            zip([f"{e}x{n}" for e, n in COTERMINAL], fit.model_vols.tolist(), strict=True)
        ),  # fmt: skip
        "rmse_bp": fit.rmse_bp,
        "grid": grid,
        "tree": _tree(m),
        "mc": mc,
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, n in enumerate(GRID_TENORS):
        vols = [1e4 * res["grid"][f"{e}Yx{n}"] for e in GRID_EXPIRIES]
        ax1.plot(GRID_EXPIRIES, vols, marker="o", ms=3.5, color=t.series[i], label=f"{n} swaps")
    fit = res["fit_vols"]
    ax1.plot(range(1, 10), [1e4 * v for v in fit.values()], ls="none", marker="x", ms=6,
             color=t.ink2, label="calibration (co-terminal)")  # fmt: skip
    ax1.axhline(1e4 * res["market_vol"], color=t.baseline, lw=1.0, ls="--")
    ax1.set_xlabel("swaption expiry (years)")
    ax1.set_ylabel("Hull-White normal vol (bp)")
    sub = f"fitted a {res['a']:.4f}, sigma {1e4 * res['sigma']:.1f} bp; dashed: market"
    plotting.title(ax1, "One factor cannot be flat everywhere", sub, t)
    plotting.legend_top(ax1, t=t, loc="lower left")
    tr = res["tree"]
    steps = np.array([r["steps"] for r in tr])
    ax2.loglog(steps, [abs(r["rel_err"]) for r in tr], marker="o", ms=3.5, color=t.series[0],
               label="strike at the money (between nodes)")  # fmt: skip
    ax2.loglog(steps, [abs(r["rel_err_node"]) for r in tr], marker="o", ms=3.5,
               color=t.series[1], label="strike on a node")  # fmt: skip
    ax2.loglog(steps, abs(tr[0]["rel_err_node"]) * steps[0] / steps, ls="--", color=t.baseline,
               label="1 / steps")  # fmt: skip
    ax2.set_xlabel("tree steps")
    ax2.set_ylabel("|tree - closed form| / closed form")
    t0, s0 = TREE_OPTION
    plotting.title(ax2, "The tree converges to the closed form",
                   f"{t0:g}-year call on a {s0:g}-year bond, at the money", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    fit_rows = [[k, f"{1e4 * v:.2f}", f"{1e4 * (v - res['market_vol']):+.2f}"]
                for k, v in res["fit_vols"].items()]  # fmt: skip
    fit_table = md_table(["co-terminal swaption", "model normal vol (bp)", "minus market"],
                         fit_rows)  # fmt: skip
    grid_rows = [[f"{e}Y"] + [f"{1e4 * res['grid'][f'{e}Yx{n}']:.1f}" for n in GRID_TENORS]
                 for e in GRID_EXPIRIES]  # fmt: skip
    grid_table = md_table(["expiry \\ tenor"] + list(GRID_TENORS), grid_rows)
    grid_vals = np.array(list(res["grid"].values())) * 1e4
    z = [(r["mc"] - r["jamshidian"]) / r["se"] for r in res["mc"]]
    tr = res["tree"]
    scaled = [abs(r["rel_err"]) * r["steps"] for r in tr]
    scaled_node = [r["rel_err_node"] * r["steps"] for r in tr]
    signs = {np.sign(r["rel_err"]) for r in tr}
    wobble = " and changes sign" if len(signs) > 1 else ""
    bound = (
        " The mean reversion stopped at its lower bound (1e-4): a flat normal market wants no"
        " mean reversion, or a negative one, which this model does not allow."
        if res["at_bound"] else ""
    )  # fmt: skip
    fig = plotting.picture_md("reports/figures/rates_hull_white.png", "Hull-White fit and tree")
    return f"""
Generated by `uv run python -m quant_pricing.studies.rates_hull_white_study` on the Bank of
England SONIA curve of {res["date"]} (monotone convex), data through that date. Swaption vols
are one illustrative flat normal vol ({1e4 * res["market_vol"]:.0f} bp), as in the options
study.

$$ dr = (\\theta(t) - a r)\\,dt + \\sigma\\,dW, \\qquad
\\theta(t) = f_t(0,t) + a f(0,t) + \\frac{{\\sigma^2}}{{2a}}\\left(1 - e^{{-2at}}\\right), $$

so every discount factor on the curve is repriced. Swaptions by Jamshidian's decomposition into
bond options; checked against QuantLib's `JamshidianSwaptionEngine`, a trinomial tree and
Monte Carlo.

{fig}

Fitted to the nine co-terminal swaptions into a 10-year end date: a = {res["a"]:.4f},
sigma = {1e4 * res["sigma"]:.1f} bp, RMSE {res["rmse_bp"]:.2f} bp of normal vol.{bound}

{fit_table}

Normal vols the fitted model gives for swaptions it was not fitted to:

{grid_table}

- Off the calibration set the model ranges from {grid_vals.min():.1f} to {grid_vals.max():.1f}
  bp against a flat {1e4 * res["market_vol"]:.0f}: with one factor, every swaption's vol comes
  from the same a and sigma, so a flat surface in both expiry and tenor is out of reach.
- Tree: reprices the curve to {max(r["curve_err"] for r in tr):.0e} at every step. The at-the-money
  bond option error falls from {abs(tr[0]["rel_err"]):.1e} ({tr[0]["steps"]} steps) to
  {abs(tr[-1]["rel_err"]):.1e} ({tr[-1]["steps"]}), but not smoothly: error x steps wanders
  between {min(scaled):.2f} and {max(scaled):.2f}{wobble}, because the strike's place
  between nodes moves as the grid refines. With the strike on a node, error x steps stays
  between {min(scaled_node):+.3f} and {max(scaled_node):+.3f}: first order in the step.
- Monte Carlo ({MC_PATHS:,} paths, exact sampling, a separate seed per swaption) against
  Jamshidian on the nine swaptions: largest gap {max(abs(v) for v in z):.2f} standard errors.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "rates_hull_white.png"
    )
    (root / "reports" / "rates_hull_white.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "RATES_HULL_WHITE", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
