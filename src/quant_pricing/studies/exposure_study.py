"""Swap exposure under Hull-White on the SONIA curve (Bank of England, latest day):

    uv run python -m quant_pricing.studies.exposure_study

Hull-White parameters are the ones fitted in the Hull-White study (reports/rates_hull_white.json:
co-terminal swaptions at an illustrative flat 90 bp normal vol), so the exposures inherit
that assumption. Curve: monotone convex through the round-trip quotes.

1. A 10-year payer swap at par (10m): EE, ENE and the 97.5% PFE profile, monthly, and the
   exact check at every annual reset date: discounted EE equals the Jamshidian payer
   swaption into the remaining swap.
2. A netting set: the 10-year payer, a 5-year receiver and a 5-year swap starting in 5 years
   (payer), all at par. Netted EE against the sum of the stand-alone EEs.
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
from quant_pricing.rates.hull_white import HullWhite
from quant_pricing.rates.instruments import OisSwap
from quant_pricing.rates.market_data import boe_ois
from quant_pricing.rates.risk import CurveBuilder, SwapPosition
from quant_pricing.rates.schedule import add_tenor
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies import rates_boe_study
from quant_pricing.xva.exposure import build_grid, profiles, sim_swap, simulate, swap_values

UK = Calendar("UK")
NOTIONAL = 1e7
PATHS, SEED = 100_000, 41
MONTHS = 120
QUANTILE = 0.975


def _setup(root: Path) -> tuple[HullWhite, CurveBuilder, dict[str, Any]]:
    boe = boe_ois(root)[-1]
    quotes = tuple(rates_boe_study.quotes(boe, rates_boe_study.truth(boe)))
    builder = CurveBuilder(boe.date, quotes, Interpolation.MONOTONE_CONVEX)
    hw = json.loads((root / "reports" / "rates_hull_white.json").read_text())
    model = HullWhite(builder.build(), hw["a"], hw["sigma"])
    return model, builder, {"date": boe.date.isoformat(), "a": hw["a"], "sigma": hw["sigma"]}


def _par(
    builder: CurveBuilder, start: Any, tenor: str, payer: bool, notional: float
) -> SwapPosition:
    df = builder.df(builder.build())
    rate = OisSwap(start, tenor, 0.0, UK).par_rate(df)
    return SwapPosition(OisSwap(start, tenor, rate, UK), notional, payer)


def run_all(root: Path) -> dict[str, Any]:
    model, builder, meta = _setup(root)
    d0 = builder.curve_date
    fwd_start = UK.adjust(add_tenor(d0, "5Y"), BusinessDay.MODIFIED_FOLLOWING)
    book = {
        "10Y payer": _par(builder, d0, "10Y", True, NOTIONAL),
        "5Y receiver": _par(builder, d0, "5Y", False, NOTIONAL),
        "5Y into 5Y payer": _par(builder, fwd_start, "5Y", True, NOTIONAL),
    }
    swaps = {k: sim_swap(p, d0) for k, p in book.items()}
    grid = build_grid(np.arange(1, MONTHS + 1) / 12, list(swaps.values()))
    sim = simulate(model, grid, PATHS, SEED)
    values = {k: swap_values(model, s, sim) for k, s in swaps.items()}
    single = profiles(values["10Y payer"], sim, QUANTILE)
    sw = swaps["10Y payer"]
    checks = []
    for j in range(1, len(sw.starts)):
        t = sw.starts[j]
        k = int(np.argmin(np.abs(grid - t)))
        exact = NOTIONAL * model.swaption(t, np.array(sw.ends[j:]), np.array(sw.accruals[j:]),
                                          sw.rate, True)  # fmt: skip
        checks.append({"t": float(t), "mc": float(single.ee_disc[k]),
                       "se": float(single.ee_disc_se[k]), "jamshidian": exact})  # fmt: skip
    net = profiles(sum(values.values()), sim, QUANTILE)  # type: ignore[arg-type]
    standalone = {k: profiles(v, sim, QUANTILE) for k, v in values.items()}
    gross = sum(p.ee for p in standalone.values())
    return {
        "meta": meta,
        "grid": grid.tolist(),
        "single": {
            "ee": single.ee.tolist(),
            "ene": single.ene.tolist(),
            "pfe": single.pfe.tolist(),
            "ee_disc": single.ee_disc.tolist(),
        },  # fmt: skip
        "checks": checks,
        "net_ee": net.ee.tolist(),
        "gross_ee": np.asarray(gross).tolist(),
        "standalone_peak": {k: float(p.ee.max()) for k, p in standalone.items()},
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    g = np.array(res["grid"])
    s = res["single"]
    ax1.plot(
        g, np.array(s["pfe"]) / 1e3, color=t.series[2], lw=1.3, label=f"PFE {100 * QUANTILE:g}%"
    )
    ax1.plot(g, np.array(s["ee"]) / 1e3, color=t.series[0], lw=1.5, label="EE")
    ax1.plot(g, -np.array(s["ene"]) / 1e3, color=t.series[1], lw=1.3, label="minus ENE")
    ax1.plot(g, np.array(s["ee_disc"]) / 1e3, color=t.ink2, lw=1.0, ls="--",
             label="discounted EE (Monte Carlo)")  # fmt: skip
    ck = res["checks"]
    ax1.plot([c["t"] for c in ck], [c["jamshidian"] / 1e3 for c in ck], ls="none", marker="o",
             ms=4, color=t.ink, label="swaption at each reset (exact)")  # fmt: skip
    ax1.axhline(0, color=t.baseline, lw=0.8)
    ax1.set_xlabel("years")
    ax1.set_ylabel("exposure (thousands per 10m)")
    plotting.title(ax1, "A 10-year payer swap's exposure",
                   f"Hull-White on SONIA, {res['meta']['date']}", t)  # fmt: skip
    ax1.set_ylim(top=float(np.max(s["pfe"])) / 1e3 * 1.45)  # room for the legend
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.5, labelcolor=t.ink2)
    ax2.plot(g, np.array(res["gross_ee"]) / 1e3, color=t.series[1], lw=1.4,
             label="sum of stand-alone EEs")  # fmt: skip
    ax2.plot(g, np.array(res["net_ee"]) / 1e3, color=t.series[0], lw=1.5, label="netted EE")
    ax2.set_xlabel("years")
    ax2.set_ylabel("EE (thousands)")
    plotting.title(ax2, "Netting three swaps",
                   "10Y payer, 5Y receiver, 5Y into 5Y payer, all at par", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    g = np.array(res["grid"])
    s = res["single"]
    ee, pfe = np.array(s["ee"]), np.array(s["pfe"])
    ck = res["checks"]
    z = [(c["mc"] - c["jamshidian"]) / c["se"] for c in ck]
    rows = [[f"{c['t']:.2f}", f"{c['jamshidian']:,.0f}", f"{c['mc']:,.0f} +- {c['se']:,.0f}",
             f"{zz:+.1f}"] for c, zz in zip(ck, z, strict=True)]  # fmt: skip
    table = md_table(["reset (years)", "Jamshidian swaption", "Monte Carlo discounted EE",
                      "gap (se)"], rows)  # fmt: skip
    net, gross = np.array(res["net_ee"]), np.array(res["gross_ee"])
    live = gross > 0
    saving = 1 - net[live].sum() / gross[live].sum()
    early = 1 - net[live & (g <= 5.0)].sum() / gross[live & (g <= 5.0)].sum()
    late = 1 - net[live & (g > 5.1)].sum() / gross[live & (g > 5.1)].sum()
    epe_single = float(np.trapezoid(ee, g) / g[-1])
    peak = int(ee.argmax())
    fig = plotting.picture_md("reports/figures/exposure.png", "Swap exposure profiles")
    return f"""
Generated by `uv run python -m quant_pricing.studies.exposure_study` on the Bank of England
SONIA curve of {res["meta"]["date"]}, Hull-White a = {res["meta"]["a"]:.4f}, sigma =
{1e4 * res["meta"]["sigma"]:.1f} bp (fitted to an illustrative flat 90 bp normal vol, so the
levels are illustrative too); {PATHS:,} paths sampled exactly (no time-step bias).

On each path the swap is revalued in closed form: the floating leg is the compounding since
the last reset minus $P(t, T_n)$, the fixed leg $K\\sum \\tau_i P(t, T_i)$. At a reset date a
payer swap's positive value is the payoff of a payer swaption into the rest of the swap, so

$$ \\mathbb{{E}}\\big[D(0, t)\\, V(t)^+\\big]
= \\text{{Swaption}}_{{\\text{{payer}}}}(t \\to T_n). $$

{fig}

{table}

- The 10-year payer's EE peaks at {ee.max():,.0f} after {g[peak]:.2f} years, just before an
  annual payment while that year's net coupon is still owed; once it is paid EE drops to
  {ee[peak + 1]:,.0f}. That saw-tooth rides on a hump: exposure grows with rate uncertainty,
  then falls as fewer payments remain. The {100 * QUANTILE:g}% PFE peaks at {pfe.max():,.0f}
  after {g[int(pfe.argmax())]:.2f} years (per 10m). Time-averaged EE over the life:
  {epe_single:,.0f}.
- Monte Carlo equals the exact swaption value at every reset date, within
  {max(abs(x) for x in z):.1f} standard errors.
- Netting: over the first 5 years the netted EE is {100 * early:.0f}% below the sum of the
  stand-alone EEs, because the 5-year receiver offsets the payers' rate risk. After it matures
  only the two payers remain, they gain and lose together, and netting saves
  {100 * late:.0f}%. Over the whole 10 years: {100 * saving:.0f}%.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "exposure.png"
    )
    slim = {k: v for k, v in res.items() if k not in ("grid", "single", "net_ee", "gross_ee")}
    (root / "reports" / "exposure.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(root / "README.md", "EXPOSURE", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
