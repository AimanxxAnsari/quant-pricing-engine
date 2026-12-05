"""A neural network learns the Black-Scholes call (synthetic, fixed seeds):

    uv run python -m quant_pricing.studies.ml_bs_study

The known-answer testbed for S7: the exact price and Greeks are available everywhere, so every
error is measured, not estimated. Two networks (softplus and ReLU) learn c(m, T, sigma) = C / S
on the training box of ``Domain`` from exact prices.

1. Inside the box: price, delta, gamma and vega errors (Greeks by autodiff of the network).
2. Outside the box: price error along moneyness, expiry and volatility, out to well past the
   edges, and the share of points where the network breaks the call's no-arbitrage shape.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from quant_pricing import plotting
from quant_pricing.ml.black_scholes import Domain, Pricer, arbitrage, call, greeks
from quant_pricing.ml.net import DTYPE, TrainConfig, fit
from quant_pricing.reporting import inject_file, md_table

DOMAIN = Domain()
WIDE = Domain(moneyness=(0.4, 1.8), expiry=(0.02, 4.0), vol=(0.03, 0.9))
TRAIN, TEST, SEED = 20_000, 20_000, 7
CONFIG = TrainConfig(hidden=64, depth=3, steps=6000, batch=4096, lr=1e-2, seed=SEED)
ACTIVATIONS = ("softplus", "relu")
BASE = {"moneyness": 1.0, "expiry": 1.0, "vol": 0.3}  # the other inputs along each sweep
SWEEPS = {"moneyness": (0.4, 1.8), "expiry": (0.02, 4.0), "vol": (0.03, 0.9)}


def _sweep(name: str, n: int = 281) -> torch.Tensor:
    col = {"moneyness": 0, "expiry": 1, "vol": 2}[name]
    x = torch.tensor([[BASE["moneyness"], BASE["expiry"], BASE["vol"]]] * n, dtype=DTYPE)
    x[:, col] = torch.linspace(*SWEEPS[name], n, dtype=DTYPE)
    return x


def _inside(net: Pricer, exact: Pricer, x: torch.Tensor) -> dict[str, float]:
    g, e = greeks(net, x), greeks(exact, x)
    out = {}
    for name in ("price", "delta", "gamma", "vega"):
        err = np.abs(getattr(g, name) - getattr(e, name))
        out[f"{name}_mean"], out[f"{name}_max"] = float(err.mean()), float(err.max())
    return out


def _where(net: Pricer, exact: Pricer, x: torch.Tensor) -> dict[str, Any]:
    """Where the network breaks each shape condition inside the box: median moneyness of the
    offending points, and for prices below intrinsic the exact time value there (how little
    room the network had)."""
    g, e = greeks(net, x), greeks(exact, x)
    m, t = x[:, 0].numpy(), x[:, 1].numpy()
    floor = np.maximum(1 - m * np.exp(-DOMAIN.rate * t), 0.0)
    masks = {"increasing_in_strike": g.dc_dm > 1e-6, "not_convex": g.d2c_dm2 < -1e-6,
             "below_intrinsic": g.price < floor - 1e-6}  # fmt: skip
    out: dict[str, Any] = {k: float(np.median(m[v])) if v.any() else None
                           for k, v in masks.items()}  # fmt: skip
    b = masks["below_intrinsic"]
    out["below_intrinsic_time_value"] = float(np.median(e.price[b] - floor[b])) if b.any() else None
    out["below_intrinsic_gap"] = float(np.median(floor[b] - g.price[b])) if b.any() else None
    return out


def run_all() -> dict[str, Any]:
    x = DOMAIN.sample(TRAIN, SEED)
    y = call(x, DOMAIN.rate)
    test, wide = DOMAIN.sample(TEST, SEED + 1), WIDE.sample(TEST, SEED + 2)
    inside = ((wide[:, 0] >= 0.7) & (wide[:, 0] <= 1.3) & (wide[:, 1] >= 0.1)
              & (wide[:, 1] <= 2.0) & (wide[:, 2] >= 0.1) & (wide[:, 2] <= 0.5))  # fmt: skip
    outside = wide[~inside]

    def exact(z: torch.Tensor) -> torch.Tensor:
        return call(z, DOMAIN.rate)

    res: dict[str, Any] = {"config": {"train": TRAIN, **CONFIG.__dict__}, "nets": {}}
    for act in ACTIVATIONS:
        net, hist = fit(x, y, replace(CONFIG, activation=act))  # type: ignore[arg-type]
        sweeps = {}
        for name in SWEEPS:
            s = _sweep(name)
            with torch.no_grad():
                err = (net(s) - exact(s))[:, 0].numpy()
            sweeps[name] = {"x": s[:, {"moneyness": 0, "expiry": 1, "vol": 2}[name]].tolist(),
                            "error": err.tolist()}  # fmt: skip
        gm = greeks(net, _sweep("moneyness"))
        res["nets"][act] = {
            "final_loss": hist[-1],
            "inside": _inside(net, exact, test),
            "arbitrage_inside": arbitrage(net, test, DOMAIN.rate).__dict__,
            "arbitrage_outside": arbitrage(net, outside, DOMAIN.rate).__dict__,
            "where": _where(net, exact, test),
            "sweeps": sweeps,
            "gamma_sweep": gm.gamma.tolist(),
        }
    res["exact_gamma_sweep"] = greeks(exact, _sweep("moneyness")).gamma.tolist()
    return res


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.0))
    edges = {"moneyness": DOMAIN.moneyness, "expiry": DOMAIN.expiry}
    for ax, name, label in ((ax1, "moneyness", "moneyness K / S"),
                            (ax2, "expiry", "expiry (years)")):  # fmt: skip
        for i, act in enumerate(ACTIVATIONS):
            sw = res["nets"][act]["sweeps"][name]
            ax.plot(sw["x"], 1e4 * np.array(sw["error"]), color=t.series[i], lw=1.3, label=act)
        ax.axvspan(*edges[name], color=t.grid, alpha=0.6, lw=0, label="training range")
        ax.axhline(0, color=t.baseline, lw=0.8)
        ax.set_xlabel(label)
        ax.set_ylabel("network minus exact (bp of spot)")
        ax.set_yscale("symlog", linthresh=10)
        if name == "moneyness":  # headroom for the legend above the curves
            top = max(max(res["nets"][a]["sweeps"][name]["error"]) for a in ACTIVATIONS)
            ax.set_ylim(top=1e4 * top * 25)
        fixed = {"moneyness": "T 1, vol 30%", "expiry": "K = S, vol 30%"}[name]
        plotting.title(ax, f"Price error along {name}", fixed, t)
        plotting.legend_top(ax, t=t, loc={"moneyness": "upper left", "expiry": "lower right"}[name])
    x = res["nets"]["softplus"]["sweeps"]["moneyness"]["x"]
    ax3.plot(x, res["exact_gamma_sweep"], color=t.ink, lw=1.6, label="exact")
    for i, act in enumerate(ACTIVATIONS):
        ax3.plot(x, res["nets"][act]["gamma_sweep"], color=t.series[i], lw=1.2, ls="--",
                 label=act)  # fmt: skip
    ax3.axvspan(*DOMAIN.moneyness, color=t.grid, alpha=0.6, lw=0)
    ax3.set_xlabel("moneyness K / S")
    ax3.set_ylabel("gamma x spot")
    plotting.title(ax3, "Gamma by autodiff", "T 1, vol 30%", t)
    plotting.legend_top(ax3, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def _bp(x: float) -> str:
    return f"{1e4 * x:.2f}"


def readme_block(res: dict[str, Any]) -> str:
    nets = res["nets"]
    rows = []
    for act in ACTIVATIONS:
        i = nets[act]["inside"]
        rows.append([act, _bp(i["price_mean"]), _bp(i["price_max"]), f"{i['delta_mean']:.1e}",
                     f"{i['gamma_mean']:.1e}", f"{i['vega_mean']:.1e}"])  # fmt: skip
    table = md_table(["network", "price error, mean (bp of spot)", "max", "delta error, mean",
                      "gamma error, mean", "vega error, mean"], rows)  # fmt: skip
    arb = []
    for act in ACTIVATIONS:
        for where in ("inside", "outside"):
            a = nets[act][f"arbitrage_{where}"]
            arb.append([act, where, *(f"{100 * a[k]:.1f}" for k in CHECKS)])
    head = ["network", "training box", "price rises with strike (%)", "not convex (%)",
            "below intrinsic (%)", "above spot (%)"]  # fmt: skip
    arb_table = md_table(head, arb)
    sp = nets["softplus"]
    worst_out = {n: max(abs(v) for v, xx in zip(sw["error"], sw["x"], strict=True)
                        if not SWEEPS_IN[n][0] <= xx <= SWEEPS_IN[n][1])
                 for n, sw in sp["sweeps"].items()}  # fmt: skip
    worst_in = {n: max(abs(v) for v, xx in zip(sw["error"], sw["x"], strict=True)
                       if SWEEPS_IN[n][0] <= xx <= SWEEPS_IN[n][1])
                for n, sw in sp["sweeps"].items()}  # fmt: skip
    gamma_ratio = nets["relu"]["inside"]["gamma_mean"] / sp["inside"]["gamma_mean"]
    w = sp["where"]
    c = res["config"]
    fig = plotting.picture_md("reports/figures/ml_black_scholes.png", "Black-Scholes surrogate")
    return f"""
Generated by `uv run python -m quant_pricing.studies.ml_bs_study` (synthetic, fixed seeds,
float64 on the CPU; the numbers reproduce on the same machine and library versions, and may
differ in the last digits on another CPU). A network with {c["depth"]} hidden layers of
{c["hidden"]} learns the call price per unit spot $c(m, T, \\sigma)$, $m = K/S$, from
{c["train"]:,} exact prices on $m \\in [0.7, 1.3]$, $T \\in [0.1, 2]$, $\\sigma \\in [0.1, 0.5]$
(rate 3%). Greeks come from autodiff of the network:

$$ \\Delta = c - m\\,\\partial_m c, \\qquad \\Gamma S = m^2\\,\\partial_m^2 c, \\qquad
\\mathcal{{V}} = \\partial_\\sigma c. $$

{fig}

{table}

- Inside the training box the softplus network prices to {_bp(sp["inside"]["price_mean"])} bp
  of spot on average. The ReLU network prices about as well, but its gamma error is
  {gamma_ratio:.0f} times larger: a ReLU network is piecewise linear, so its gamma is zero
  almost everywhere. Price accuracy says little about Greek accuracy.
- Outside the box the network has nothing to go on. Along each input the softplus network's
  worst error inside the box is {", ".join(f"{_bp(worst_in[n])} bp ({n})" for n in SWEEPS)};
  outside it is {", ".join(f"{_bp(worst_out[n])} bp ({n})" for n in SWEEPS)}.

{arb_table}

- No-arbitrage is not built in. Inside the box (softplus) the breaks sit where the true shape
  is nearly flat, so a few bp of error decide the sign: prices below intrinsic at a median
  moneyness of {w["below_intrinsic"]:.2f}, where the exact time value is only
  {_bp(w["below_intrinsic_time_value"])} bp against a median shortfall of
  {_bp(w["below_intrinsic_gap"])} bp; non-convex prices deep in the money (median
  {w["not_convex"]:.2f}); prices rising with the strike deep out of the money (median
  {w["increasing_in_strike"]:.2f}). The ReLU network never shows a negative second derivative
  only because its second derivative is zero everywhere: it passes the convexity check
  without learning any convexity.
- The shares are of {TEST:,} random points inside the training box and of the points of a wider
  box ($m \\in [0.4, 1.8]$, $T \\in [0.02, 4]$, $\\sigma \\in [0.03, 0.9]$) that fall outside it.
"""


CHECKS = ("increasing_in_strike", "not_convex", "below_intrinsic", "above_spot")
SWEEPS_IN = {"moneyness": DOMAIN.moneyness, "expiry": DOMAIN.expiry, "vol": DOMAIN.vol}


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(lambda t: _figure(res, t),
                             root / "reports" / "figures" / "ml_black_scholes.png")  # fmt: skip
    slim = {k: v for k, v in res.items() if k != "exact_gamma_sweep"}
    slim["nets"] = {a: {k: v for k, v in n.items() if k not in ("sweeps", "gamma_sweep")}
                    for a, n in res["nets"].items()}  # fmt: skip
    (root / "reports" / "ml_black_scholes.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(root / "README.md", "ML_BLACK_SCHOLES", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
