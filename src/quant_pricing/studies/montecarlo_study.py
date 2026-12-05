"""Monte Carlo study for the README: error rates, variance reduction, Euler orders, Greeks.

Everything is synthetic with fixed seeds, so the numbers reproduce (to the last bits of
floating point across platforms):

    uv run python -m quant_pricing.studies.montecarlo_study

1. Root-mean-square error of an at-the-money call over ``SEEDS`` seeds, for each sampling
   method and path count, with the fitted slope of log error on log N (theory: -1/2 for Monte
   Carlo, close to -1 for Sobol in one dimension).
2. Euler scheme: weak error of E[S_T] (exact formula) and strong error E|S_euler - S_exact| on
   shared Brownian paths, with fitted orders (theory: 1 and 1/2).
3. Greeks of the same call: analytic, bump-and-reprice, pathwise and likelihood ratio.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import BlackScholes, OptionKind, VanillaOption, plotting
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.bump import bump_greeks
from quant_pricing.montecarlo import RQMC_REPS, MonteCarloEngine
from quant_pricing.paths import gbm_paths, normals
from quant_pricing.reporting import inject_file, md_table

MODEL = BlackScholes(spot=100.0, rate=0.05, vol=0.2, dividend=0.01)
OPTION = VanillaOption(OptionKind.CALL, 100.0, 1.0)
SEEDS = 40
PATH_COUNTS = [RQMC_REPS * 2 * 2**k for k in range(5, 14)]  # 1,024 to 262,144
METHODS: dict[str, dict[str, bool]] = {
    "plain": {},
    "antithetic": {"antithetic": True},
    "control variate": {"control_variate": True},
    "Sobol (randomised)": {"sobol": True},
    "all three": {"antithetic": True, "control_variate": True, "sobol": True},
}
EULER_STEPS = [4, 8, 16, 32, 64, 128]
EULER_FINE, EULER_PATHS = 1024, 4000
GREEK_PATHS = 1_000_000


@dataclass(frozen=True)
class Slope:
    slope: float

    def __str__(self) -> str:
        return f"{self.slope:.2f}"


def _fit(x: list[float], y: list[float]) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def convergence() -> dict[str, Any]:
    exact = AnalyticEngine().price(OPTION, MODEL)
    rmse: dict[str, list[float]] = {}
    for name, flags in METHODS.items():
        rmse[name] = []
        for n in PATH_COUNTS:
            errs = [
                MonteCarloEngine(n, seed, **flags).price(OPTION, MODEL) - exact
                for seed in range(SEEDS)
            ]
            rmse[name].append(float(np.sqrt(np.mean(np.square(errs)))))
    return {
        "exact": exact,
        "paths": PATH_COUNTS,
        "rmse": rmse,
        "slope": {k: _fit(PATH_COUNTS, v) for k, v in rmse.items()},
    }


def euler() -> dict[str, Any]:
    mu = MODEL.rate - MODEL.dividend
    t = OPTION.expiry
    weak = [abs(MODEL.spot * (1 + mu * t / n) ** n - MODEL.forward(t)) for n in EULER_STEPS]
    z = normals(EULER_PATHS, EULER_FINE, seed=7)
    exact = gbm_paths(MODEL, t, EULER_FINE, z, "exact")[:, -1]
    strong = []
    for steps in EULER_STEPS:
        k = EULER_FINE // steps
        coarse = z.reshape(EULER_PATHS, steps, k).sum(axis=2) / math.sqrt(k)
        strong.append(
            float(np.mean(np.abs(gbm_paths(MODEL, t, steps, coarse, "euler")[:, -1] - exact)))
        )
    dt = [t / n for n in EULER_STEPS]
    return {
        "dt": dt,
        "weak": weak,
        "strong": strong,
        "weak_order": _fit(dt, weak),
        "strong_order": _fit(dt, strong),
    }


def greeks() -> dict[str, Any]:
    engine = AnalyticEngine()
    exact = engine.greeks(OPTION, MODEL)
    bumped = bump_greeks(engine, OPTION, MODEL)
    mc = MonteCarloEngine(GREEK_PATHS, seed=11).greeks(OPTION, MODEL)
    out: dict[str, Any] = {}
    for g in ("delta", "gamma", "vega"):
        out[g] = {
            "analytic": getattr(exact, g),
            "bump": getattr(bumped, g),
            **{m: [e[g].value, e[g].std_error] for m, e in mc.items() if g in e},
        }
    return out


def run_all() -> dict[str, Any]:
    return {"convergence": convergence(), "euler": euler(), "greeks": greeks()}


# ---------------------------------------------------------------- figures


def _convergence_figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    n = np.array(res["paths"], dtype=float)
    for i, (name, err) in enumerate(res["rmse"].items()):
        ax.loglog(
            n, err, marker="o", ms=4, color=t.series[i], label=f"{name} ({res['slope'][name]:.2f})"
        )
    ref = res["rmse"]["plain"][0] * np.sqrt(n[0] / n)
    ax.loglog(n, ref, color=t.muted, lw=1, ls="--", label="1/sqrt(N) reference")
    ax.set_xlabel("paths N")
    ax.set_ylabel("root-mean-square error")
    plotting.title(
        ax,
        "Monte Carlo error for an at-the-money call",
        f"{SEEDS} seeds per point; fitted slope of log error on log N in brackets",
        t,
    )
    plotting.legend_top(ax, t=t, loc="lower left")
    return fig


def _euler_figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    dt = res["dt"]
    ax.loglog(
        dt,
        res["strong"],
        marker="o",
        ms=4,
        color=t.series[0],
        label=f"strong: E|S_euler - S_exact| (order {res['strong_order']:.2f})",
    )
    ax.loglog(
        dt,
        res["weak"],
        marker="o",
        ms=4,
        color=t.series[1],
        label=f"weak: |E S_euler - E S_exact| (order {res['weak_order']:.2f})",
    )
    ax.set_xlabel("time step dt (years)")
    ax.set_ylabel("error at expiry")
    plotting.title(
        ax,
        "Euler scheme for geometric Brownian motion",
        "Theory: strong order 1/2, weak order 1",
        t,
    )
    plotting.legend_top(ax, t=t, loc="lower right")
    return fig


# ---------------------------------------------------------------- README block


def _greeks_table(g: dict[str, Any]) -> str:
    rows = []
    for name, v in g.items():

        def mc(key: str, v: dict[str, Any] = v) -> str:
            return f"{v[key][0]:.4f} ± {v[key][1]:.4f}" if key in v else "not defined"

        rows.append(
            [
                name,
                f"{v['analytic']:.4f}",
                f"{v['bump']:.4f}",
                mc("pathwise"),
                mc("likelihood ratio"),
            ]
        )
    return md_table(
        [
            "Greek",
            "analytic",
            "bump-and-reprice",
            "pathwise (± 1 s.e.)",
            "likelihood ratio (± 1 s.e.)",
        ],
        rows,
    )


def _ratio_text(res: dict[str, Any]) -> str:
    last = {k: v[-1] for k, v in res["rmse"].items()}
    n = res["paths"][-1]
    parts = [f"{k} {last['plain'] / v:,.1f}x" for k, v in last.items() if k != "plain"]
    return f"At N = {n:,} the error is smaller than plain Monte Carlo by: " + ", ".join(parts) + "."


def readme_block(res: dict[str, Any]) -> str:
    c, e, g = res["convergence"], res["euler"], res["greeks"]
    lr_vs_pw = g["delta"]["likelihood ratio"][1] / g["delta"]["pathwise"][1]
    worst = max(
        abs(v[m][0] - v["analytic"]) / v[m][1]
        for v in g.values()
        for m in ("pathwise", "likelihood ratio")
        if m in v
    )
    sobol = c["slope"]["Sobol (randomised)"]
    sobol_text = (
        "close to 1/N: in one dimension quasi-Monte Carlo beats the 1/sqrt(N) rate"
        if sobol < -0.8
        else "no better than 1/sqrt(N) here"
    )
    return f"""
Generated by `uv run python -m quant_pricing.studies.montecarlo_study` (synthetic, fixed seeds;
every shown digit reproduces on any platform, checked in CI). At-the-money call: S = K = 100,
r = 5%, q = 1%, sigma = 20%, T = 1, exact price {c["exact"]:.4f}.

{plotting.picture_md("reports/figures/mc_convergence.png", "Monte Carlo error against path count")}

Plain Monte Carlo error falls with slope {c["slope"]["plain"]:.2f} (theory -0.50).
{_ratio_text(c)}
Randomised Sobol falls with slope {sobol:.2f} ({sobol_text}).

{plotting.picture_md("reports/figures/euler_orders.png", "Euler scheme strong and weak error")}

Fitted orders: strong {e["strong_order"]:.2f} (theory 0.5), weak {e["weak_order"]:.2f} (theory 1).
For European options the exact terminal distribution is used, so pricing has no time-step error.

Greeks three ways ({GREEK_PATHS:,} paths for Monte Carlo):

{_greeks_table(g)}

The largest gap between a Monte Carlo Greek and its analytic value is {worst:.1f} standard
errors. The likelihood-ratio delta is {lr_vs_pw:.1f}x noisier than the pathwise delta;
pathwise gamma is not defined because the call's payoff has a kink at the strike.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    figs = root / "reports" / "figures"
    plotting.save_light_dark(
        lambda t: _convergence_figure(res["convergence"], t), figs / "mc_convergence.png"
    )
    plotting.save_light_dark(lambda t: _euler_figure(res["euler"], t), figs / "euler_orders.png")
    (root / "reports" / "montecarlo.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "MONTECARLO", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
