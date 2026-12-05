"""Differential ML on the Black-Scholes call (synthetic, fixed seeds):

    uv run python -m quant_pricing.studies.ml_diff_study

Huge and Savine's setting: the network never sees a price. Each training sample is one
simulated path from a random (spot, vol): its discounted payoff, and for differential training
also its pathwise derivatives to spot and vol. The same network and training budget are used
with and without the derivatives, for 256 to 16,384 samples, three seeds each; errors are
measured against the exact price, delta and vega on a fixed test set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from quant_pricing import plotting
from quant_pricing.ml.differential import CallSetup, samples
from quant_pricing.ml.net import DTYPE, Mlp, TrainConfig, fit
from quant_pricing.reporting import inject_file, md_table

SETUP = CallSetup()
SIZES = (256, 1024, 4096, 16384)
SEEDS = (1, 2, 3)
TEST = 2000
CONFIG = TrainConfig(hidden=64, depth=3, steps=3000, batch=1024, lr=3e-3)
METHODS = ("payoffs only", "payoffs and derivatives")
CURVE_SIZE, CURVE_VOL = 1024, 0.3  # the learned delta drawn in the figure


def _errors(model: Mlp, test: torch.Tensor) -> dict[str, float]:
    t = test.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(model(t).sum(), t)
    (e,) = torch.autograd.grad(SETUP.price(t).sum(), t)
    with torch.no_grad():
        price = (model(test) - SETUP.price(test)).abs().mean().item()
    return {"price": price, "delta": float((g[:, 0] - e[:, 0]).abs().mean()),
            "vega": float((g[:, 1] - e[:, 1]).abs().mean())}  # fmt: skip


def _delta_curve(model: Mlp, spots: torch.Tensor) -> list[float]:
    x = torch.stack([spots, torch.full_like(spots, CURVE_VOL)], 1).requires_grad_(True)
    (g,) = torch.autograd.grad(model(x).sum(), x)
    return g[:, 0].tolist()


def run_all() -> dict[str, Any]:
    test = SETUP.inputs(TEST, 999)
    spots = torch.linspace(*SETUP.spot, 111, dtype=DTYPE)
    out: dict[str, Any] = {"errors": {m: {} for m in METHODS}, "curves": {}}
    for n in SIZES:
        for method in METHODS:
            runs = []
            for seed in SEEDS:
                x, y, d = samples(SETUP, n, 100 * seed + n)
                cfg = TrainConfig(**{**CONFIG.__dict__, "seed": seed})
                model, _ = fit(x, y, cfg, dydx=d if method != METHODS[0] else None)
                runs.append(_errors(model, test))
                if n == CURVE_SIZE and seed == SEEDS[0]:
                    out["curves"][method] = _delta_curve(model, spots)
            out["errors"][method][str(n)] = {k: float(np.mean([r[k] for r in runs]))
                                             for k in runs[0]}  # fmt: skip
    xs = torch.stack([spots, torch.full_like(spots, CURVE_VOL)], 1).requires_grad_(True)
    (g,) = torch.autograd.grad(SETUP.price(xs).sum(), xs)
    out["curves"]["exact"] = g[:, 0].tolist()
    out["spots"] = spots.tolist()
    return out


def samples_to_match(res: dict[str, Any], greek: str, n: int) -> float | None:
    """How many plain samples reach the differential error at n samples (log-log
    interpolation of the plain curve); None if beyond the largest size tried."""
    target = res["errors"][METHODS[1]][str(n)][greek]
    plain = [(s, res["errors"][METHODS[0]][str(s)][greek]) for s in SIZES]
    for (s0, e0), (s1, e1) in zip(plain, plain[1:], strict=False):
        if e0 >= target >= e1:
            w = (np.log(e0) - np.log(target)) / (np.log(e0) - np.log(e1))
            return float(np.exp(np.log(s0) + w * (np.log(s1) - np.log(s0))))
    return None


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, greek in zip(axes[:2], ("price", "delta"), strict=True):
        for i, m in enumerate(METHODS):
            ax.loglog(SIZES, [res["errors"][m][str(n)][greek] for n in SIZES], marker="o",
                      ms=4, color=t.series[i], lw=1.4, label=m)  # fmt: skip
        ax.set_xlabel("training samples (one path each)")
        ax.set_ylabel(f"mean {greek} error")
        plotting.title(ax, f"{greek.capitalize()} error", "average of three seeds", t)
        plotting.legend_top(ax, t=t, loc="upper right")
    ax = axes[2]
    ax.plot(res["spots"], res["curves"]["exact"], color=t.ink, lw=1.8, label="exact")
    for i, m in enumerate(METHODS):
        ax.plot(res["spots"], res["curves"][m], color=t.series[i], lw=1.2, ls="--", label=m)
    ax.set_xlabel("spot (strike 1)")
    ax.set_ylabel("delta")
    plotting.title(ax, f"Learned delta, {CURVE_SIZE:,} samples", f"vol {CURVE_VOL:.0%}", t)
    top = max(max(res["curves"][k]) for k in res["curves"])
    ax.set_ylim(top=top + 1.2)  # room for the legend above the curves
    plotting.legend_top(ax, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    rows = []
    for n in SIZES:
        p, d = res["errors"][METHODS[0]][str(n)], res["errors"][METHODS[1]][str(n)]
        rows.append([f"{n:,}", *(f"{p[k]:.4f}" for k in ("price", "delta", "vega")),
                     *(f"{d[k]:.4f}" for k in ("price", "delta", "vega"))])  # fmt: skip
    table = md_table(["samples", "price (payoffs only)", "delta", "vega",
                      "price (with derivatives)", "delta", "vega"], rows)  # fmt: skip
    ratios = {g: {n: res["errors"][METHODS[0]][str(n)][g] / res["errors"][METHODS[1]][str(n)][g]
                  for n in SIZES} for g in ("price", "delta", "vega")}  # fmt: skip
    match = {g: samples_to_match(res, g, SIZES[0]) for g in ("price", "delta", "vega")}

    def matched(g: str) -> str:
        m = match[g]
        return (
            f"about {m:,.0f} samples without them"
            if m is not None
            else f"more than the largest run ({SIZES[-1]:,}) without them"
        )

    def span(g: str) -> str:
        return f"{min(ratios[g].values()):.1f} to {max(ratios[g].values()):.1f}"

    small_delta = res["errors"][METHODS[0]][str(SIZES[0])]["delta"]
    fig = plotting.picture_md("reports/figures/ml_differential.png", "Differential ML")
    c = CONFIG
    return f"""
Generated by `uv run python -m quant_pricing.studies.ml_diff_study` (synthetic, fixed seeds;
same reproducibility note as above). The network never sees a price: each sample is one
simulated path from a random spot in [{SETUP.spot[0]}, {SETUP.spot[1]}] and vol in
[{SETUP.vol[0]}, {SETUP.vol[1]}] (strike 1, one year, rate 3%), labelled with its discounted
payoff. Least squares then learns the conditional mean, which is the price. Differential
training (Huge and Savine 2020) adds each path's derivatives to the inputs, which are also
unbiased (their means are delta and vega, checked in the tests):

$$ \\frac{{\\partial\\,\\text{{payoff}}}}{{\\partial S_0}} = e^{{-rT}}\\,1_{{S_T > K}}\\,
\\frac{{S_T}}{{S_0}}, \\qquad
\\frac{{\\partial\\,\\text{{payoff}}}}{{\\partial \\sigma}} = e^{{-rT}}\\,1_{{S_T > K}}\\,S_T
\\left(\\sqrt{{T}} Z - \\sigma T\\right). $$

Same network ({c.depth} hidden layers of {c.hidden}, softplus), same {c.steps:,} steps; mean
absolute errors on {TEST:,} test points, averaged over {len(SEEDS)} seeds:

{fig}

{table}

- With the derivatives, errors are {span("price")} times smaller on price, {span("delta")} on
  delta and {span("vega")} on vega across these sizes.
- {SIZES[0]:,} samples with derivatives match the delta error of {matched("delta")}, and the
  vega error of {matched("vega")}. Each derivative is a second label from the same path, so
  the network learns the slope of the price directly instead of inferring it from noisy levels.
- Part of the small-sample gap is overfitting: with {SIZES[0]:,} samples, the same
  {c.steps:,} steps and no regularisation, the payoffs-only network's mean delta error is
  {small_delta:.2f}, against delta's whole range of 0 to 1; it fits the noise. The
  derivatives act as a regulariser. A payoffs-only network with weight decay or early stopping
  might close part of the gap; that is not tested here. At {SIZES[-1]:,} samples,
  {SIZES[-1] // SIZES[0]} times more data, the derivatives still cut the delta error
  {ratios["delta"][SIZES[-1]]:.1f} times.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(lambda t: _figure(res, t),
                             root / "reports" / "figures" / "ml_differential.png")  # fmt: skip
    slim = {"errors": res["errors"], "config": {**CONFIG.__dict__, "sizes": SIZES,
                                                "seeds": SEEDS}}  # fmt: skip
    (root / "reports" / "ml_differential.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(root / "README.md", "ML_DIFFERENTIAL", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
