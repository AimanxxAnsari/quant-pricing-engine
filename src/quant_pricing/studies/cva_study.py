"""CVA of the exposure study's swaps, with netting and variation margin:

    uv run python -m quant_pricing.studies.cva_study

Same curve, Hull-White model and three par swaps (10m each) as the exposure study. The
counterparty is synthetic: a flat 100 bp CDS spread and 40% recovery (no free CDS data);
default independent of rates.

1. Stand-alone CVA of each swap and of the netting set, also as a running spread on the
   10-year swap (CVA divided by its annuity). Check: the 10-year swap's CVA on its annual
   reset dates equals the semi-analytic CVA from exact Jamshidian swaptions.
2. Variation margin on the netting set: CVA for thresholds from 0 to none and margin periods
   of risk of 0, 2 and 4 weeks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.schedule import add_tenor
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies.exposure_study import NOTIONAL, _par, _setup
from quant_pricing.xva.cva import (
    Credit,
    Csa,
    collateralised,
    cva,
    cva_from_profile,
    grid_indices,
    with_lags,
)
from quant_pricing.xva.exposure import build_grid, sim_swap, simulate, swap_values

UK = Calendar("UK")
CREDIT = Credit(spread=0.01, recovery=0.4)
PATHS, SEED = 100_000, 51
MPORS = {"none": 0.0, "2 weeks": 14 / 365, "4 weeks": 28 / 365}
THRESHOLDS = (0.0, 0.25e6, 0.5e6, 1e6, 2e6, 5e6, float("inf"))


def run_all(root: Path) -> dict[str, Any]:
    model, builder, meta = _setup(root)
    d0 = builder.curve_date
    fwd = UK.adjust(add_tenor(d0, "5Y"), BusinessDay.MODIFIED_FOLLOWING)
    book = {
        "10Y payer": _par(builder, d0, "10Y", True, NOTIONAL),
        "5Y receiver": _par(builder, d0, "5Y", False, NOTIONAL),
        "5Y into 5Y payer": _par(builder, fwd, "5Y", True, NOTIONAL),
    }
    swaps = {k: sim_swap(p, d0) for k, p in book.items()}
    base = build_grid(np.arange(1, 121) / 12, list(swaps.values()))[1:]
    times = base[base < max(s.maturity for s in swaps.values()) - 1e-9]
    sw = swaps["10Y payer"]
    resets = np.array([*sw.starts[1:], sw.maturity])
    pts = np.sort(np.concatenate([*[with_lags(times, m) for m in MPORS.values()], resets]))
    grid = pts[np.r_[True, np.diff(pts) > 1e-12]]  # union, near-equal dates merged
    sim = simulate(model, grid, PATHS, SEED)
    values = {k: swap_values(model, s, sim) for k, s in swaps.items()}
    net = np.sum(list(values.values()), axis=0)
    at = grid_indices(grid, times)

    def plain(v: np.ndarray) -> tuple[float, float]:
        r = cva(np.maximum(v[:, at], 0.0), sim, CREDIT, times)
        return r.value, r.std_error

    standalone = {k: plain(v) for k, v in values.items()}
    netted = plain(net)
    df = builder.df(builder.build())
    annuity = NOTIONAL * book["10Y payer"].swap.annuity(df)
    csa = {
        name: {
            f"{h:g}": cva(
                collateralised(net, grid, Csa(h, m), times),
                sim,
                CREDIT,
                times,
            ).value
            for h in THRESHOLDS
        }  # fmt: skip
        for name, m in MPORS.items()
    }
    profiles = {
        label: cva(collateralised(net, grid, c, times), sim, CREDIT, times).exposure.tolist()
        for label, c in {"no collateral": Csa(), "threshold 1m, 2 weeks": Csa(1e6, 14 / 365),
                         "threshold 0, 2 weeks": Csa(0.0, 14 / 365)}.items()
    }  # fmt: skip
    rv = values["10Y payer"][:, grid_indices(grid, resets)]
    mc_reset = cva(np.maximum(rv, 0.0), sim, CREDIT, resets)
    exact = [
        NOTIONAL * model.swaption(t, np.array(sw.ends[j + 1 :]), np.array(sw.accruals[j + 1 :]),
                                  sw.rate, True)
        for j, t in enumerate(sw.starts[1:])
    ] + [0.0]  # fmt: skip
    return {
        "meta": {**meta, "spread": CREDIT.spread, "recovery": CREDIT.recovery},
        "standalone": standalone,
        "netted": netted,
        "running_bp_10y": standalone["10Y payer"][0] / annuity * 1e4,
        "csa": csa,
        "times": times.tolist(),
        "profiles": profiles,
        "reset_check": {
            "mc": mc_reset.value,
            "se": mc_reset.std_error,
            "semi_analytic": cva_from_profile(resets, np.array(exact), CREDIT),
        },  # fmt: skip
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.array(res["times"])
    for i, (label, p) in enumerate(res["profiles"].items()):
        ax1.plot(x, np.array(p) / 1e3, color=t.series[i], lw=1.3, label=label)
    ax1.set_xlabel("years")
    ax1.set_ylabel("discounted EE (thousands)")
    plotting.title(ax1, "Collateral removes most of the exposure",
                   "netting set of three par swaps, 10m each", t)  # fmt: skip
    top = max(max(p) for p in res["profiles"].values()) / 1e3
    ax1.set_ylim(top=top * 1.25)  # clear space for the legend above the curves
    plotting.legend_top(ax1, t=t, loc="upper left")
    finite = [h for h in THRESHOLDS if np.isfinite(h)]
    for i, (name, row) in enumerate(res["csa"].items()):
        ax2.plot([h / 1e6 for h in finite], [row[f"{h:g}"] / 1e3 for h in finite], marker="o",
                 ms=3.5, color=t.series[i], label=f"margin period: {name}")  # fmt: skip
    ax2.axhline(res["netted"][0] / 1e3, color=t.baseline, lw=1.0, ls="--")
    ax2.set_xlabel("threshold (millions)")
    ax2.set_ylabel("CVA (thousands)")
    plotting.title(ax2, "CVA against the collateral threshold",
                   "dashed: no collateral agreement", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="lower right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    st, net = res["standalone"], res["netted"]
    rows = [[k, f"{v:,.0f} +- {se:,.0f}"] for k, (v, se) in st.items()]
    gross = sum(v for v, _ in st.values())
    rows += [
        ["sum of stand-alone", f"{gross:,.0f}"],
        ["netting set", f"{net[0]:,.0f} +- {net[1]:,.0f}"],
    ]
    table = md_table(["trade", "CVA (no collateral)"], rows)
    csa_rows = [
        [f"{h / 1e6:g}m" if np.isfinite(h) else "none"]
        + [f"{res['csa'][m][f'{h:g}']:,.0f}" for m in MPORS]
        for h in THRESHOLDS
    ]
    csa_table = md_table(["threshold"] + [f"margin period {m}" for m in MPORS], csa_rows)
    rc = res["reset_check"]
    z = (rc["mc"] - rc["semi_analytic"]) / rc["se"]
    two_wk = res["csa"]["2 weeks"]
    best = two_wk["0"]
    high = max(h for h in THRESHOLDS if np.isfinite(h))
    fig = plotting.picture_md("reports/figures/cva.png", "CVA with netting and collateral")
    return f"""
Generated by `uv run python -m quant_pricing.studies.cva_study`: the exposure study's curve
({res["meta"]["date"]}), Hull-White model and swaps, {PATHS:,} paths. The counterparty is
synthetic: a flat {1e4 * res["meta"]["spread"]:.0f} bp CDS spread and
{100 * res["meta"]["recovery"]:.0f}% recovery, so hazard $\\lambda = s/(1 - R)$; default is
independent of rates.

$$ \\text{{CVA}} = (1 - R)\\,\\mathbb{{E}}\\Big[\\sum_i D(0, t_i)\\, E(t_i)\\,
\\big(Q(t_{{i-1}}) - Q(t_i)\\big)\\Big], \\qquad
E(t) = \\big(V(t) - C(t)\\big)^+, $$

with collateral $C(t)$ called on $V(t - \\delta)$ above a threshold $H$ (two-way variation
margin, margin period of risk $\\delta$).

{fig}

{table}

- The 10-year payer's CVA is {res["running_bp_10y"]:.1f} bp a year as a running spread. On its
  annual reset dates the Monte Carlo CVA ({rc["mc"]:,.0f}) equals the semi-analytic CVA from
  exact Jamshidian swaptions ({rc["semi_analytic"]:,.0f}): they differ by {z:+.2f} standard
  errors.
- Netting cuts the set's CVA to {net[0]:,.0f} from {gross:,.0f} stand-alone
  ({100 * (1 - net[0] / gross):.0f}% less).

{csa_table}

- With a zero threshold and a two-week margin period the netted CVA falls to {best:,.0f}
  ({100 * best / net[0]:.0f}% of uncollateralised): only the value moves during the margin
  period stay at risk. At a {high / 1e6:g}m threshold collateral is almost never called and
  CVA is within {100 * (1 - two_wk[f"{high:g}"] / net[0]):.2f}% of uncollateralised.
- The spikes after each annual payment in the fully collateralised profile come from the
  classical margin model: for a margin period after a payment, the collateral still reflects
  the value before it, so collateral posted against a coupon that has since been paid is
  briefly at risk. Modelling the trade flows inside the margin period (Andersen, Pykhtin and
  Sokol) would change this; it is not done here.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    plotting.save_light_dark(lambda t: _figure(res, t), root / "reports" / "figures" / "cva.png")
    slim = {k: v for k, v in res.items() if k not in ("times", "profiles")}
    (root / "reports" / "cva.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(root / "README.md", "CVA", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
