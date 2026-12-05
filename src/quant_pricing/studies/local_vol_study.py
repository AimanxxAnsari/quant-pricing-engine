"""Dupire local vol on a known SSVI surface (synthetic, deterministic):

    uv run python -m quant_pricing.studies.local_vol_study

1. Local vol against implied vol across strikes, and the at-the-money skew ratio (the "rule of
   two": for short expiries local-vol skew is about twice implied-vol skew).
2. Self-consistency: the forward Dupire PDE run on the local vol must give back the surface's
   own implied vols. Error against grid size.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.implied_vol import black76_implied_vol
from quant_pricing.local_vol import (
    PdeGrid,
    SsviTimeSurface,
    forward_dupire_calls,
    local_variance,
    prices_at,
)
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.ssvi import SsviSurface

EXPIRIES = (7 / 365, 30 / 365, 91 / 365, 182 / 365, 1.0)
SURFACE = SsviSurface(
    rho=-0.35, eta=1.2, gamma=0.4, expiry=EXPIRIES,
    theta=tuple(0.25 * t * (1 - 0.1 * math.sqrt(t)) for t in EXPIRIES),
)  # fmt: skip
# (points, steps per year, minimum steps per expiry segment): space and time refined together
GRIDS = [(401, 100, 10), (801, 200, 20), (1601, 400, 40), (3201, 800, 80)]
CHECK_SD = np.linspace(-1.5, 1.5, 13)  # strikes at k = z * implied sd of the slice
SKEW_H = 1e-3
CHART_EXPIRIES = (30 / 365, 1.0)


def _implied(i: int, k: np.ndarray) -> np.ndarray:
    return np.sqrt(SURFACE.total_variance(k, i) / EXPIRIES[i])


def _check_strikes(i: int) -> np.ndarray:
    sd = math.sqrt(SURFACE.theta[i])
    return CHECK_SD * sd


def _repricing(points: int, steps: int, min_steps: int) -> list[float]:
    grid = PdeGrid(points=points, steps_per_year=steps, min_steps=min_steps)
    y, out = forward_dupire_calls(SsviTimeSurface(SURFACE), EXPIRIES, grid)
    errors = []
    for i, t in enumerate(EXPIRIES):
        k = _check_strikes(i)
        c = prices_at(y, out[t], k)
        price = np.where(k >= 0, c, c - (1 - np.exp(k)))
        iv = black76_implied_vol(price, 1.0, np.exp(k), t, k >= 0)
        errors.append(float(np.max(np.abs(iv - _implied(i, k)))))
    return errors


def _skew(t: float) -> dict[str, float]:
    ts = SsviTimeSurface(SURFACE)
    k = np.array([-SKEW_H, SKEW_H])
    w = ts.derivs(k, t)[0]
    implied = np.sqrt(w / t)
    local = np.sqrt(local_variance(ts, k, t))
    di, dl = (implied[1] - implied[0]) / (2 * SKEW_H), (local[1] - local[0]) / (2 * SKEW_H)
    return {
        "expiry": t,
        "implied_skew": float(di),
        "local_skew": float(dl),
        "ratio": float(dl / di),
    }


def run_all() -> dict[str, Any]:
    return {
        "surface": {
            "rho": SURFACE.rho,
            "eta": SURFACE.eta,
            "gamma": SURFACE.gamma,
            "expiry": list(EXPIRIES),
            "theta": list(SURFACE.theta),
        },  # fmt: skip
        "repricing": [
            {"points": p, "steps_per_year": s, "min_steps": m, "max_error": _repricing(p, s, m)}
            for p, s, m in GRIDS
        ],
        "skew": [_skew(t) for t in EXPIRIES],
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ts = SsviTimeSurface(SURFACE)
    k = np.linspace(-0.8, 0.8, 161)
    for j, tt in enumerate(CHART_EXPIRIES):
        i = EXPIRIES.index(tt)
        ax1.plot(k, 100 * _implied(i, k), color=t.series[j], lw=1.4,
                 label=f"implied, {tt * 365:.0f} days")  # fmt: skip
        ax1.plot(k, 100 * np.sqrt(local_variance(ts, k, tt)), "--", color=t.series[j], lw=1.4,
                 label=f"local, {tt * 365:.0f} days")  # fmt: skip
    ax1.set_xlabel("log-moneyness k")
    ax1.set_ylabel("vol (%)")
    plotting.title(ax1, "Local vol is steeper than implied vol", "the same SSVI surface", t)
    plotting.legend_top(ax1, t=t, loc="upper center")
    pts = [r["points"] for r in res["repricing"]]
    for i, tt in enumerate(EXPIRIES):
        err = [100 * r["max_error"][i] for r in res["repricing"]]
        ax2.loglog(pts, err, marker="o", ms=4, color=t.series[i % len(t.series)],
                   label=f"{tt * 365:.0f} days")  # fmt: skip
    ax2.set_xticks(pts, [str(p) for p in pts])
    ax2.minorticks_off()
    ax2.set_xlabel("grid points in log-strike (time steps scaled with them)")
    ax2.set_ylabel("largest repricing error (vol pts)")
    plotting.title(
        ax2, "The forward PDE gives the surface back", "13 strikes per expiry, -1.5 to 1.5 sd", t
    )
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    rows = [
        [f"{r['points']:,}", str(r["steps_per_year"]), *(f"{100 * e:.4f}" for e in r["max_error"])]
        for r in res["repricing"]
    ]
    table = md_table(
        ["grid points", "steps per year"] + [f"{t * 365:.0f} days" for t in EXPIRIES], rows
    )
    first, last = res["repricing"][0]["max_error"], res["repricing"][-1]["max_error"]
    orders = [
        math.log2(a / b) / math.log2(GRIDS[-1][0] / GRIDS[0][0])
        for a, b in zip(first, last, strict=True)
    ]
    skew = res["skew"]
    fig = plotting.picture_md("reports/figures/local_vol.png", "Local and implied vol")
    return f"""
Generated by `uv run python -m quant_pricing.studies.local_vol_study` (synthetic, deterministic).

Dupire's local vol, written in total implied variance $w(k, T)$ (Gatheral):

$$ \\sigma_{{loc}}^2(k, T) = \\frac{{\\partial w / \\partial T}}{{g(k, T)}}, $$

where $g$ is the butterfly function of the SVI section. So local vol exists exactly where the
surface has no butterfly arbitrage ($g > 0$) and no calendar arbitrage ($\\partial_T w \\ge 0$).
The forward Dupire PDE in $y = \\ln(K/F)$, $C_T = \\tfrac12\\sigma_{{loc}}^2(C_{{yy}} - C_y)$,
prices every strike and expiry in one sweep (Crank-Nicolson with a Rannacher start).

{fig}

{table}

- Self-consistency: run on the local vol, the PDE gives back the surface's own vols to
  {100 * min(last):.4f} to {100 * max(last):.4f} vol points on the finest grid. The error falls
  like $h^p$ with $p$ between {min(orders):.1f} and {max(orders):.1f} (measured over the grids
  above; lowest at {EXPIRIES[int(np.argmin(orders))] * 365:.0f} days), below Crank-Nicolson's 2.
  A likely cause, not tested further: with $\\theta$ rising from zero, SSVI's local vol grows
  very large near $T = 0$ away from the money, which a uniform grid resolves slowly.
- At the money the local-vol skew is {skew[0]["ratio"]:.2f} times the implied skew at
  {skew[0]["expiry"] * 365:.0f} days and {skew[-1]["ratio"]:.2f} times at
  {skew[-1]["expiry"] * 365:.0f} days: the short-expiry "rule of two".
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "local_vol.png"
    )
    (root / "reports" / "local_vol.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "LOCAL_VOL", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
