"""Barrier options on synthetic inputs (fixed seeds):

    uv run python -m quant_pricing.studies.barrier_study

1. Four methods on the same options: closed form (continuous monitoring), PDE, Monte Carlo
   with the Brownian-bridge correction, and Monte Carlo checked only on the grid dates.
2. Monitoring bias: a down-and-out and an up-and-out call checked 4 to 252 times a year. The
   discrete Monte Carlo has no bias, so it is the reference; compare the continuous formula
   (ignores the monitoring) and Broadie-Glasserman-Kou's shifted barrier.
3. Where BGK breaks: monthly up-and-out calls as the barrier comes closer to the spot,
   measured in units of sigma sqrt(dt) (BGK's own scale).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.core import BlackScholes, OptionKind
from quant_pricing.exotics.barrier import (
    BarrierOption,
    Direction,
    Knock,
    closed_form,
    discrete_bgk,
    monte_carlo,
    pde,
)
from quant_pricing.reporting import inject_file, md_table

MODEL = BlackScholes(spot=100.0, rate=0.05, vol=0.25, dividend=0.02)
T, K = 1.0, 100.0
OPTIONS = {
    "down-and-out call, H 90": BarrierOption(
        OptionKind.CALL, K, T, 90.0, Direction.DOWN, Knock.OUT
    ),
    "up-and-out call, H 120": BarrierOption(OptionKind.CALL, K, T, 120.0, Direction.UP, Knock.OUT),
    "down-and-in put, H 90": BarrierOption(OptionKind.PUT, K, T, 90.0, Direction.DOWN, Knock.IN),
}
DATES = (4, 12, 52, 252)
PATHS, SEED = 200_000, 11
DISTANCE_DATES = 12
BARRIERS = (104.0, 106.0, 108.0, 110.0, 113.0, 116.0, 120.0, 125.0, 130.0, 140.0)


def _methods() -> dict[str, Any]:
    out = {}
    for name, o in OPTIONS.items():
        mc = monte_carlo(o, MODEL, 252, PATHS, SEED, continuous=True)
        out[name] = {
            "closed_form": closed_form(o, MODEL),
            "pde": pde(o, MODEL, 800, 800),
            "mc_bridge": mc.value,
            "mc_bridge_se": mc.std_error,
        }
    return out


def _monitoring() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in list(OPTIONS)[:2]:
        o = OPTIONS[name]
        rows = []
        for m in DATES:
            mc = monte_carlo(o, MODEL, m, PATHS, SEED + m, continuous=False)
            rows.append({"dates": m, "mc": mc.value, "se": mc.std_error,
                         "bgk": discrete_bgk(o, MODEL, m)})  # fmt: skip
        out[name] = {"continuous": closed_form(o, MODEL), "rows": rows}
    return out


def _distance() -> list[dict[str, float]]:
    dt = T / DISTANCE_DATES
    rows = []
    for i, h in enumerate(BARRIERS):
        o = BarrierOption(OptionKind.CALL, K, T, h, Direction.UP, Knock.OUT)
        mc = monte_carlo(o, MODEL, DISTANCE_DATES, PATHS, SEED + 1000 + i, continuous=False)
        rows.append({
            "barrier": h,
            "distance": math.log(h / MODEL.spot) / (MODEL.vol * math.sqrt(dt)),
            "mc": mc.value, "se": mc.std_error, "bgk": discrete_bgk(o, MODEL, DISTANCE_DATES),
        })  # fmt: skip
    return rows


def run_all() -> dict[str, Any]:
    return {"methods": _methods(), "monitoring": _monitoring(), "distance": _distance()}


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, (name, d) in enumerate(res["monitoring"].items()):
        m = np.array([r["dates"] for r in d["rows"]])
        mc = np.array([r["mc"] for r in d["rows"]])
        bgk = np.array([r["bgk"] for r in d["rows"]])
        se = np.array([r["se"] for r in d["rows"]])
        short = name.split(" call")[0]  # "down-and-out" or "up-and-out"
        ax1.plot(m, 100 * (bgk / mc - 1), marker="o", ms=3.5, color=t.series[i],
                 label=f"{short}: BGK")  # fmt: skip
        ax1.plot(m, 100 * (d["continuous"] / mc - 1), marker="s", ms=3.5, ls="--",
                 color=t.series[i], label=f"{short}: continuous")  # fmt: skip
        ax1.fill_between(m, -200 * se / mc, 200 * se / mc, color=t.series[i], alpha=0.12, lw=0)
    ax1.axhline(0, color=t.baseline, lw=0.8)
    ax1.set_xscale("log")
    ax1.set_xticks(DATES, [str(x) for x in DATES])
    ax1.minorticks_off()
    ax1.set_xlabel("monitoring dates per year")
    ax1.set_ylabel("price minus discrete Monte Carlo (%)")
    plotting.title(ax1, "Ignoring the monitoring overstates the risk",
                   "shaded: two Monte Carlo standard errors", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="lower right")
    rows = res["distance"]
    x = np.array([r["distance"] for r in rows])
    mc = np.array([r["mc"] for r in rows])
    se = np.array([r["se"] for r in rows])
    bgk = np.array([r["bgk"] for r in rows])
    ax2.plot(x, 100 * (bgk / mc - 1), marker="o", ms=3.5, color=t.series[0], label="BGK")
    ax2.fill_between(x, -200 * se / mc, 200 * se / mc, color=t.series[0], alpha=0.12, lw=0)
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xlabel("barrier distance ln(H/S) / (sigma sqrt(dt))")
    ax2.set_ylabel("BGK minus discrete Monte Carlo (%)")
    plotting.title(ax2, "Monthly BGK overprices the up-and-out call",
                   f"up-and-out call, K {K:g}, {DISTANCE_DATES} monitoring dates", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    meth_rows = []
    for name, d in res["methods"].items():
        gap = d["mc_bridge"] - d["closed_form"]
        meth_rows.append([name, f"{d['closed_form']:.4f}", f"{d['pde'] - d['closed_form']:+.1e}",
                          f"{gap:+.4f} ({gap / d['mc_bridge_se']:+.1f} se)"])  # fmt: skip
    meth = md_table(["option (S 100, K 100, 1 year)", "closed form", "PDE minus closed form",
                     "bridge Monte Carlo minus closed form"], meth_rows)  # fmt: skip
    mon_rows = []
    for name, d in res["monitoring"].items():
        for r in d["rows"]:
            mon_rows.append([name, str(r["dates"]), f"{r['mc']:.4f} +- {r['se']:.4f}",
                             f"{(r['bgk'] - r['mc']) / r['se']:+.1f}",
                             f"{100 * (d['continuous'] / r['mc'] - 1):+.1f}"])  # fmt: skip
    mon = md_table(["option", "dates a year", "discrete Monte Carlo", "BGK minus MC (se)",
                    "continuous formula minus MC (%)"], mon_rows)  # fmt: skip
    dist = res["distance"]
    near, far = dist[0], dist[-1]
    up_rows = res["monitoring"]["up-and-out call, H 120"]["rows"]
    cont_gap = max(
        abs(100 * (d["continuous"] / r["mc"] - 1))
        for d in res["monitoring"].values()
        for r in d["rows"]
    )
    daily = up_rows[-1]

    def rel(r: dict[str, float]) -> float:
        return 100 * (r["bgk"] / r["mc"] - 1)

    def z(r: dict[str, float]) -> float:
        return (r["bgk"] - r["mc"]) / r["se"]

    fig = plotting.picture_md("reports/figures/barriers.png", "Barrier monitoring bias")
    return f"""
Generated by `uv run python -m quant_pricing.studies.barrier_study` (synthetic, fixed seeds):
S 100, r 5%, q 2%, sigma 25%, {PATHS:,} paths.

Continuous monitoring has closed forms (Reiner and Rubinstein); a barrier checked every
$\\Delta t$ is close to the continuous price with the barrier moved away from the spot
(Broadie, Glasserman and Kou):

$$ H \\to H e^{{\\pm \\beta \\sigma \\sqrt{{\\Delta t}}}}, \\qquad
\\beta = -\\zeta(1/2)/\\sqrt{{2\\pi}} \\approx 0.5826. $$

Monte Carlo on the grid with the Brownian-bridge weight
$\\prod_i \\big(1 - e^{{-2 \\ln(H/S_i) \\ln(H/S_{{i+1}}) / (\\sigma^2 \\Delta t)}}\\big)$ prices
continuous monitoring without bias. The closed forms equal QuantLib's to 1e-12.

{meth}

{fig}

{mon}

- Treating a discretely monitored barrier as continuous undervalues the knock-out by up to
  {cont_gap:.0f}% (fewest dates), because the path can cross and come back between checks.
- With {DISTANCE_DATES} dates a year, BGK overprices the up-and-out call at every barrier
  tried: by {rel(near):.0f}% with the barrier {near["distance"]:.1f} sigma sqrt(dt) from the
  spot, and still {rel(far):.1f}% ({z(far):.1f} se) at {far["distance"]:.1f}. BGK's shift is a
  result for many dates; this call pays the most (H - K) just below the barrier, where what
  the shift leaves out costs most. With {daily["dates"]} dates the same option agrees within
  {abs(z(daily)):.1f} se.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "barriers.png"
    )
    (root / "reports" / "barriers.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "BARRIERS", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
