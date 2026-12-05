"""Trees, PDEs and Longstaff-Schwartz study for the README (synthetic, deterministic):

    uv run python -m quant_pricing.studies.numerics_study

1. Convergence of the European put from Longstaff and Schwartz (2001), Table 1 (S = 36,
   K = 40, r = 6%, sigma = 20%, T = 1) for the binomial tree and the implicit and
   Crank-Nicolson PDEs, against the closed form.
2. Crank-Nicolson with and without the Rannacher start when time steps are few.
3. The American put by tree, PDE and Longstaff-Schwartz, and its early-exercise boundary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import BlackScholes, Exercise, OptionKind, VanillaOption, plotting
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.lsm import LongstaffSchwartzEngine
from quant_pricing.pde import PDEEngine
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.trees import BinomialEngine

LS = BlackScholes(spot=36.0, rate=0.06, vol=0.2)
EU_PUT = VanillaOption(OptionKind.PUT, 40.0, 1.0)
AM_PUT = VanillaOption(OptionKind.PUT, 40.0, 1.0, Exercise.AMERICAN)
TREE_STEPS = list(range(50, 801, 10))
GRID_SIZES = [50, 100, 200, 400, 800, 1600]
RANNACHER_MODEL = BlackScholes(spot=100.0, rate=0.05, vol=0.25)
RANNACHER_OPTION = VanillaOption(OptionKind.CALL, 100.0, 0.5)
RANNACHER_STEPS = [4, 8, 16, 32, 64]
REFERENCE_TREE = 20_000
LSM_PATHS, LSM_DATES = 100_000, 50


def _slope(x: list[int], y: list[float]) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def convergence() -> dict[str, Any]:
    exact = AnalyticEngine().price(EU_PUT, LS)
    steps = sorted(TREE_STEPS)
    tree = [abs(BinomialEngine(n).price(EU_PUT, LS) - exact) for n in steps]
    pde = {
        scheme: [abs(PDEEngine(scheme, n, n).price(EU_PUT, LS) - exact) for n in GRID_SIZES]
        for scheme in ("implicit", "crank-nicolson")
    }
    return {
        "exact": exact,
        "tree_steps": steps,
        "tree": tree,
        "grid": GRID_SIZES,
        "pde": pde,
        "slope": {
            "tree": _slope(steps, tree),
            **{k: _slope(GRID_SIZES, v) for k, v in pde.items()},
        },
    }


def rannacher() -> dict[str, Any]:
    exact = AnalyticEngine().price(RANNACHER_OPTION, RANNACHER_MODEL)
    out: dict[str, Any] = {"steps": RANNACHER_STEPS}
    for label, r in (("plain", 0), ("rannacher", 2)):
        out[label] = [
            abs(
                PDEEngine("crank-nicolson", 800, n, rannacher_steps=r).price(
                    RANNACHER_OPTION, RANNACHER_MODEL
                )
                - exact
            )
            for n in RANNACHER_STEPS
        ]
        out[f"{label}_slope"] = _slope(RANNACHER_STEPS, out[label])
    return out


def american() -> dict[str, Any]:
    lsm = LongstaffSchwartzEngine(LSM_PATHS, LSM_DATES, seed=2026).estimate(AM_PUT, LS)
    times, boundary = BinomialEngine(2000).exercise_boundary(AM_PUT, LS)
    return {
        "european": AnalyticEngine().price(EU_PUT, LS),
        "tree": BinomialEngine(REFERENCE_TREE).price(AM_PUT, LS),
        "crank-nicolson": PDEEngine("crank-nicolson", 3200, 3200).price(AM_PUT, LS),
        "implicit": PDEEngine("implicit", 3200, 3200).price(AM_PUT, LS),
        "lsm": [lsm.value, lsm.std_error],
        "boundary_times": times[::20].tolist(),
        # null where no node is exercised (NaN is not valid JSON)
        "boundary": [None if np.isnan(b) else float(b) for b in boundary[::20]],
    }


def run_all() -> dict[str, Any]:
    return {"convergence": convergence(), "rannacher": rannacher(), "american": american()}


# ---------------------------------------------------------------- figures


def _convergence_figure(c: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.loglog(
        c["tree_steps"],
        c["tree"],
        lw=1.2,
        color=t.series[0],
        label=f"binomial tree (slope {c['slope']['tree']:.2f})",
    )
    names = {"implicit": "PDE, implicit", "crank-nicolson": "PDE, Crank-Nicolson"}
    for i, (name, e) in enumerate(c["pde"].items(), start=1):
        ax.loglog(
            c["grid"],
            e,
            marker="o",
            ms=4,
            color=t.series[i],
            label=f"{names[name]} (slope {c['slope'][name]:.2f})",
        )
    ax.set_xlabel("time steps (tree) or grid size n x n (PDE)")
    ax.set_ylabel("absolute error")
    plotting.title(
        ax,
        "European put: error against grid size",
        "S = 36, K = 40, r = 6%, sigma = 20%, T = 1; the tree's error oscillates as the "
        "strike moves between nodes",
        t,
    )
    plotting.legend_top(ax, t=t, loc="lower left")
    return fig


def _rannacher_figure(r: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, (label, key) in enumerate(
        (("plain Crank-Nicolson", "plain"), ("with Rannacher start", "rannacher"))
    ):
        ax.loglog(
            r["steps"],
            r[key],
            marker="o",
            ms=4,
            color=t.series[i],
            label=f"{label} (slope {r[f'{key}_slope']:.2f})",
        )
    ax.set_xticks(r["steps"], [str(n) for n in r["steps"]])
    ax.minorticks_off()
    ax.set_xlabel("time steps (800 space steps)")
    ax.set_ylabel("absolute error")
    plotting.title(
        ax,
        "Crank-Nicolson with few time steps",
        "At-the-money call, T = 0.5: the payoff's kink makes plain Crank-Nicolson ring",
        t,
    )
    plotting.legend_top(ax, t=t, loc="lower left")
    return fig


def _boundary_figure(a: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    boundary = np.array(a["boundary"], dtype=float)  # None -> NaN, a gap in the line
    ax.plot(a["boundary_times"], boundary, color=t.series[0], lw=2)
    ax.axhline(40.0, color=t.baseline, lw=1)
    ax.annotate(
        "strike 40",
        (0.0, 40.0),
        xytext=(4, 3),
        textcoords="offset points",
        fontsize=8.5,
        color=t.ink2,
    )
    lo = float(np.nanmin(boundary))
    ax.set_ylim(lo - 0.5, 41.0)  # room above the strike line for its label
    ax.set_xlabel("time from today (years)")
    ax.set_ylabel("critical stock price")
    plotting.title(
        ax,
        "American put: exercise below the line",
        "Binomial tree, 2,000 steps (the stairs are the tree's price grid); S = 36, K = 40, T = 1",
        t,
    )
    return fig


# ---------------------------------------------------------------- README block


def readme_block(res: dict[str, Any]) -> str:
    c, r, a = res["convergence"], res["rannacher"], res["american"]
    ref = a["tree"]
    lsm, lsm_se = a["lsm"]
    rows = [
        ["binomial tree", f"{REFERENCE_TREE:,} steps", f"{ref:.4f}", "reference"],
        [
            "PDE, Crank-Nicolson",
            "3,200 x 3,200",
            f"{a['crank-nicolson']:.4f}",
            f"{a['crank-nicolson'] - ref:+.4f}",
        ],
        ["PDE, implicit", "3,200 x 3,200", f"{a['implicit']:.4f}", f"{a['implicit'] - ref:+.4f}"],
        [
            "Longstaff-Schwartz",
            f"{LSM_PATHS:,} paths, {LSM_DATES} dates",
            f"{lsm:.4f} ± {lsm_se:.4f}",
            f"{lsm - ref:+.4f} ({(lsm - ref) / lsm_se:+.1f} s.e.)",
        ],
        ["European (closed form)", "", f"{a['european']:.4f}", f"{a['european'] - ref:+.4f}"],
    ]
    ratio = np.mean(np.array(r["plain"]) / np.array(r["rannacher"]))
    side = "below" if a["crank-nicolson"] < ref else "above"
    imp = c["pde"]["implicit"]
    implicit_ratio = imp[-2] / imp[-1]
    z = (lsm - ref) / lsm_se
    lsm_text = (
        f"here it is {z:+.1f} standard errors from the tree, so that low bias is smaller than "
        "the Monte Carlo noise."
        if abs(z) < 2
        else f"here it is {z:+.1f} standard errors from the tree."
    )
    return f"""
Generated by `uv run python -m quant_pricing.studies.numerics_study` (deterministic; every shown
digit reproduces on any platform, checked in CI). The test case is the American put from
Longstaff and Schwartz (2001), Table 1.

{plotting.picture_md("reports/figures/grid_convergence.png", "Tree and PDE error by grid size")}

Fitted slopes of log error on log grid size: tree {c["slope"]["tree"]:.2f} (theory -1, oscillating
as the strike's position between nodes changes with the step count), Crank-Nicolson
{c["slope"]["crank-nicolson"]:.2f} (theory -2), implicit
{c["slope"]["implicit"]:.2f}: refining space and time together mixes its second-order space
error with its first-order time error, and the error ratio on the last doubling is
{implicit_ratio:.2f}, heading towards 2 as the time error takes over. The strike sits on a grid
node and the price at the spot is interpolated, so the payoff's kink is treated the same way at
every resolution.

{plotting.picture_md("reports/figures/rannacher.png", "Crank-Nicolson with and without Rannacher")}

With few time steps, plain Crank-Nicolson converges with slope {r["plain_slope"]:.2f}; with two
implicit steps at the start (Rannacher) the slope is {r["rannacher_slope"]:.2f} (theory -2) and
the error is {ratio:.0f}x smaller on average.

American put, three methods:

{md_table(["method", "settings", "price", "difference from tree"], rows)}

Early exercise is worth {ref - a["european"]:.4f} here. The PDE floors the value at the exercise
value after each step, which is only first order in time near the boundary; at this grid size
it is {abs(a["crank-nicolson"] - ref):.4f} {side} the tree. Longstaff-Schwartz allows
exercise on {LSM_DATES} dates only and uses an estimated rule, both of which can only lower the
price; {lsm_text}

{plotting.picture_md("reports/figures/exercise_boundary.png", "American put exercise boundary")}
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    figs = root / "reports" / "figures"
    plotting.save_light_dark(
        lambda t: _convergence_figure(res["convergence"], t), figs / "grid_convergence.png"
    )
    plotting.save_light_dark(
        lambda t: _rannacher_figure(res["rannacher"], t), figs / "rannacher.png"
    )
    plotting.save_light_dark(
        lambda t: _boundary_figure(res["american"], t), figs / "exercise_boundary.png"
    )
    (root / "reports" / "numerics.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "NUMERICS", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
