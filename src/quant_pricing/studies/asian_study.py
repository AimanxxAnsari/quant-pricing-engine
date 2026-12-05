"""Asian options on synthetic inputs (fixed seeds):

    uv run python -m quant_pricing.studies.asian_study

One-year average-price options on 12 monthly fixings, S 100, r 5%, q 2%.

1. The geometric control variate: how much it cuts the Monte Carlo variance of an arithmetic
   Asian, across strikes and volatilities (the variance ratio is the factor of paths saved).
2. Levy's lognormal approximation (equal to QuantLib's Turnbull-Wakeman engine) against the
   controlled Monte Carlo, as volatility rises.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.core import BlackScholes, OptionKind
from quant_pricing.exotics.asian import AsianOption, geometric_price, levy_price, monte_carlo
from quant_pricing.reporting import inject_file, md_table

S, R, Q, T, FIXINGS = 100.0, 0.05, 0.02, 1.0, 12
PATHS, SEED = 100_000, 21
CV_VOLS = (0.15, 0.30, 0.50)
CV_STRIKES = (80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0)
LEVY_VOLS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80)
LEVY_STRIKES = (90.0, 100.0, 110.0)


def _model(vol: float) -> BlackScholes:
    return BlackScholes(S, R, vol, Q)


def _option(k: float) -> AsianOption:
    return AsianOption.equally_spaced(OptionKind.CALL, k, T, FIXINGS)


def _control_variate() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, vol in enumerate(CV_VOLS):
        rows = []
        for j, k in enumerate(CV_STRIKES):
            mc = monte_carlo(_option(k), _model(vol), PATHS, SEED + 100 * i + j)
            rows.append({
                "strike": k, "price": mc.controlled.value, "se_plain": mc.plain.std_error,
                "se_controlled": mc.controlled.std_error, "ratio": mc.variance_ratio,
                "beta": mc.beta,
            })  # fmt: skip
        out[f"{vol:g}"] = rows
    return out


def _levy() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, k in enumerate(LEVY_STRIKES):
        rows = []
        for j, vol in enumerate(LEVY_VOLS):
            m = _model(vol)
            mc = monte_carlo(_option(k), m, PATHS, SEED + 5000 + 100 * i + j)
            rows.append({
                "vol": vol, "mc": mc.controlled.value, "se": mc.controlled.std_error,
                "levy": levy_price(_option(k), m), "geometric": geometric_price(_option(k), m),
            })  # fmt: skip
        out[f"{k:g}"] = rows
    return out


def run_all() -> dict[str, Any]:
    return {"control_variate": _control_variate(), "levy": _levy()}


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, (vol, rows) in enumerate(res["control_variate"].items()):
        ax1.semilogy([r["strike"] for r in rows], [r["ratio"] for r in rows], marker="o", ms=3.5,
                     color=t.series[i], label=f"vol {100 * float(vol):.0f}%")  # fmt: skip
    ax1.set_xlabel("strike (spot 100)")
    ax1.set_ylabel("variance without / with control variate")
    plotting.title(ax1, "The geometric Asian removes most of the noise",
                   f"arithmetic Asian call, {FIXINGS} monthly fixings, 1 year", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="upper right")
    for i, (k, rows) in enumerate(res["levy"].items()):
        vols = np.array([100 * r["vol"] for r in rows])
        err = np.array([100 * (r["levy"] / r["mc"] - 1) for r in rows])
        band = np.array([200 * r["se"] / r["mc"] for r in rows])
        ax2.plot(vols, err, marker="o", ms=3.5, color=t.series[i], label=f"strike {k}")
        ax2.fill_between(vols, -band, band, color=t.series[i], alpha=0.12, lw=0)
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xlabel("volatility (%)")
    ax2.set_ylabel("Levy minus Monte Carlo (%)")
    plotting.title(ax2, "Levy's approximation drifts as vol rises",
                   "shaded: two Monte Carlo standard errors", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    cv = res["control_variate"]
    ratios = [r["ratio"] for rows in cv.values() for r in rows]
    by_vol = {v: (min(r["ratio"] for r in rows), max(r["ratio"] for r in rows))
              for v, rows in cv.items()}  # fmt: skip
    cv_rows = [
        [f"{100 * float(v):.0f}%", f"{lo:,.0f}", f"{hi:,.0f}"] for v, (lo, hi) in by_vol.items()
    ]
    cv_table = md_table(["volatility", "variance ratio, lowest over strikes", "highest"], cv_rows)
    lv = res["levy"]
    lv_rows = []
    for k, rows in lv.items():
        for r in rows:
            gap = r["levy"] - r["mc"]
            lv_rows.append([k, f"{100 * r['vol']:.0f}%", f"{r['mc']:.4f} +- {r['se']:.4f}",
                            f"{gap:+.4f} ({gap / r['se']:+.0f} se, {100 * gap / r['mc']:+.2f}%)",
                            f"{r['geometric']:.4f}"])  # fmt: skip
    lv_table = md_table(["strike", "vol", "arithmetic (controlled MC)", "Levy minus MC",
                         "geometric (exact)"], lv_rows)  # fmt: skip
    atm = lv["100"]
    lo_vol, hi_vol = atm[0], atm[-1]

    def pct(r: dict[str, float]) -> float:
        return 100 * (r["levy"] / r["mc"] - 1)

    worst = max((r for rows in lv.values() for r in rows), key=lambda r: abs(pct(r)))
    otm_k = list(lv)[-1]
    otm = lv[otm_k]
    peaks = ", ".join(
        f"{max(rows, key=lambda r: r['ratio'])['strike']:g} at {100 * float(v):.0f}% vol"
        for v, rows in cv.items()
    )
    worst_k = next(k for k, rows in lv.items() if worst in rows)
    fig = plotting.picture_md("reports/figures/asians.png", "Asian control variate and Levy")
    return f"""
Generated by `uv run python -m quant_pricing.studies.asian_study` (synthetic, fixed seeds):
1-year average-price calls on {FIXINGS} monthly fixings, S 100, r 5%, q 2%, {PATHS:,} paths.

The geometric average is lognormal, so its option has an exact Black price (Kemna and Vorst):
$\\ln G \\sim N\\big(\\ln S + (r - q - \\tfrac{{1}}{{2}}\\sigma^2)\\bar t,\\;
\\tfrac{{\\sigma^2}}{{n^2}}\\sum_{{i,j}} \\min(t_i, t_j)\\big)$. The arithmetic option is
priced by Monte Carlo with the geometric one as a control variate, and by Levy's lognormal fit
to the first two moments. Geometric prices equal QuantLib's to 1e-12, Levy equals QuantLib's
Turnbull-Wakeman engine to 1e-12, and the controlled Monte Carlo agrees with QuantLib's.

{fig}

{cv_table}

- The control variate cuts the variance by {min(ratios):,.0f} to {max(ratios):,.0f} times: the
  same accuracy for that many fewer paths. It helps most in and near the money (peak at strike
  {peaks}) and least far out of the money and at high vol, where the two averages' payoffs
  differ most: when one pays and the other does not, they stop moving together.

{lv_table}

- Levy is a lognormal with the right mean and variance, but the arithmetic average is not
  lognormal. At and in the money it overprices more as vol rises (at the money
  {pct(lo_vol):+.2f}% at {100 * lo_vol["vol"]:.0f}% vol, {pct(hi_vol):+.2f}% at
  {100 * hi_vol["vol"]:.0f}%). Out of the money (strike {otm_k}) the error changes sign:
  {pct(otm[0]):+.2f}% at {100 * otm[0]["vol"]:.0f}% vol, {pct(otm[-1]):+.2f}% at
  {100 * otm[-1]["vol"]:.0f}%. Largest relative miss: strike {worst_k} at
  {100 * worst["vol"]:.0f}% vol ({pct(worst):+.1f}%).
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(lambda t: _figure(res, t), root / "reports" / "figures" / "asians.png")
    (root / "reports" / "asians.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "ASIANS", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
