"""SVI and SSVI on synthetic smiles, where the right answer is known (fixed seeds):

    uv run python -m quant_pricing.studies.svi_study

1. Vogt's smile: the raw SVI parameters Gatheral and Jacquier (2014, example 3.1) use to show
   that a smooth-looking SVI fit can have butterfly arbitrage. We compute g(k) and the implied
   density, find where the density goes negative, then refit the same smile with g >= 0
   imposed and report what that costs in fit.
2. Recovery: noise-free quotes from a known raw SVI and a known SSVI surface are fitted, and
   the fitted parameters compared with the true ones.
3. Noise: the SSVI quotes with seeded noise of one vol point, so the fit error is shown against
   the noise level.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.ssvi import SsviSurface, fit_ssvi
from quant_pricing.svi import (
    SviParams,
    check_grid,
    density,
    fit_svi,
    g_function,
    min_g,
    total_variance,
)

VOGT = SviParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, s=0.4153)  # T = 1
VOGT_K = np.linspace(-1.5, 1.5, 31)
KNOWN_SVI = SviParams(a=0.02, b=0.35, rho=-0.45, m=0.05, s=0.18)
SSVI_EXPIRIES = (7 / 365, 30 / 365, 91 / 365, 182 / 365, 1.0)
KNOWN_SSVI = SsviSurface(
    rho=-0.3,
    eta=1.2,
    gamma=0.4,
    expiry=SSVI_EXPIRIES,
    theta=tuple(0.5**2 * t * (1 - 0.15 * math.sqrt(t)) for t in SSVI_EXPIRIES),
)
G_FORMULA = (
    r"$$ g(k) = \left(1 - \frac{k w'}{2w}\right)^2"
    r" - \frac{w'^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w''}{2} \ \ge\ 0,"
    r" \qquad p(k) = \frac{g(k)}{\sqrt{2\pi w}} e^{-d_-^2/2}. $$"
)
SSVI_FORMULA = (
    r"$$ w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\varphi(\theta_t) k"
    r" + \sqrt{(\varphi(\theta_t)k + \rho)^2 + 1 - \rho^2}\right), \qquad"
    r" \varphi(\theta) = \frac{\eta}{\theta^\gamma (1+\theta)^{1-\gamma}}. $$"
)

NOISE_VOL, SEED = 0.01, 11
QUOTES_PER_EXPIRY = 21


def _vogt() -> dict[str, Any]:
    w = total_variance(VOGT_K, VOGT)
    free = fit_svi(VOGT_K, w, no_butterfly=True)
    grid = check_grid(VOGT_K)
    g = g_function(grid, VOGT)
    negative = grid[g < 0]
    dens = density(grid, VOGT)
    vol_gap = np.sqrt(total_variance(VOGT_K, free)) - np.sqrt(w)
    return {
        "params": VOGT.as_tuple(),
        "min_g": float(g.min()),
        "negative_g_range": [float(negative.min()), float(negative.max())],
        "min_density": float(dens.min()),
        "free_params": free.as_tuple(),
        "free_min_g": min_g(free, grid),
        "free_rmse_vol_pts": float(np.sqrt(np.mean(vol_gap**2)) * 100),
        "free_max_gap_vol_pts": float(np.max(np.abs(vol_gap)) * 100),
        "free_density_integral": float(
            np.trapezoid(density(np.linspace(-12, 12, 48001), free), np.linspace(-12, 12, 48001))
        ),  # fmt: skip
    }


def _ssvi_quotes(noise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    k, w, idx = [], [], []
    for i, t in enumerate(SSVI_EXPIRIES):
        kk = np.linspace(-0.5, 0.4, QUOTES_PER_EXPIRY) * math.sqrt(t / 0.25)
        vol = np.sqrt(KNOWN_SSVI.total_variance(kk, i) / t) + noise * rng.standard_normal(kk.size)
        k.append(kk)
        w.append(vol**2 * t)
        idx.append(np.full(kk.size, i))
    return np.concatenate(k), np.concatenate(w), np.concatenate(idx)


def _ssvi_fit(noise: float) -> dict[str, Any]:
    k, w, idx = _ssvi_quotes(noise)
    fit = fit_ssvi(k, w, idx, SSVI_EXPIRIES)
    t = np.array(SSVI_EXPIRIES)[idx]
    fitted = np.concatenate([fit.total_variance(k[idx == i], i) for i in range(len(SSVI_EXPIRIES))])
    true = np.concatenate(
        [KNOWN_SSVI.total_variance(k[idx == i], i) for i in range(len(SSVI_EXPIRIES))]
    )
    return {
        "rho": fit.rho,
        "eta": fit.eta,
        "gamma": fit.gamma,
        "theta": list(fit.theta),
        "rmse_vs_quotes_vol_pts": float(
            np.sqrt(np.mean((np.sqrt(fitted / t) - np.sqrt(w / t)) ** 2)) * 100
        ),
        "rmse_vs_truth_vol_pts": float(
            np.sqrt(np.mean((np.sqrt(fitted / t) - np.sqrt(true / t)) ** 2)) * 100
        ),
    }


def run_all() -> dict[str, Any]:
    k = np.linspace(-0.6, 0.6, 25)
    svi = fit_svi(k, total_variance(k, KNOWN_SVI))
    return {
        "vogt": _vogt(),
        "svi_recovery": {
            "true": KNOWN_SVI.as_tuple(),
            "fitted": svi.as_tuple(),
            "max_param_error": float(
                np.max(np.abs(np.array(svi.as_tuple()) - np.array(KNOWN_SVI.as_tuple())))
            ),
        },
        "ssvi_true": {
            "rho": KNOWN_SSVI.rho,
            "eta": KNOWN_SSVI.eta,
            "gamma": KNOWN_SSVI.gamma,
            "theta": list(KNOWN_SSVI.theta),
        },  # fmt: skip
        "ssvi_clean": _ssvi_fit(0.0),
        "ssvi_noisy": _ssvi_fit(NOISE_VOL),
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    free = SviParams(*res["vogt"]["free_params"])
    grid = check_grid(VOGT_K)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(VOGT_K, 100 * np.sqrt(total_variance(VOGT_K, VOGT)), "o", ms=3.5, color=t.ink2,
             label="quotes (Vogt's SVI)")  # fmt: skip
    ax1.plot(grid, 100 * np.sqrt(total_variance(grid, VOGT)), color=t.series[1], lw=1.4,
             label="SVI fit, unconstrained")  # fmt: skip
    ax1.plot(grid, 100 * np.sqrt(total_variance(grid, free)), color=t.series[0], lw=1.4,
             ls="--", label="SVI fit with g >= 0")  # fmt: skip
    ax1.set_xlabel("log-moneyness k")
    ax1.set_ylabel("implied vol (%), T = 1")
    ax1.set_title("The two smiles look alike", loc="left", color=t.ink, fontsize=10)
    plotting.legend_top(ax1, t=t, loc="upper center")
    ax2.plot(grid, g_function(grid, VOGT), color=t.series[1], lw=1.4, label="unconstrained")
    ax2.plot(grid, g_function(grid, free), color=t.series[0], lw=1.4, ls="--", label="g >= 0")
    ax2.axhline(0, color=t.baseline, lw=0.8)
    lo, hi = res["vogt"]["negative_g_range"]
    ax2.axvspan(lo, hi, color=t.series[1], alpha=0.12, lw=0)
    ax2.annotate(
        "g < 0: negative density",
        (hi, res["vogt"]["min_g"]),
        xytext=(8, -2),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
        color=t.ink2,
    )
    ax2.set_ylim(min(-0.12, 2 * res["vogt"]["min_g"]), None)
    ax2.set_xlabel("log-moneyness k")
    ax2.set_ylabel("g(k)")
    ax2.set_title("Only one has a positive density", loc="left", color=t.ink, fontsize=10)
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    v, rec = res["vogt"], res["svi_recovery"]
    clean, noisy, true = res["ssvi_clean"], res["ssvi_noisy"], res["ssvi_true"]
    lo, hi = v["negative_g_range"]
    rows = [
        [name, f"{d['rho']:.4f}", f"{d['eta']:.4f}", f"{d['gamma']:.4f}",
         "" if "rmse_vs_quotes_vol_pts" not in d else f"{d['rmse_vs_quotes_vol_pts']:.3f}",
         "" if "rmse_vs_truth_vol_pts" not in d else f"{d['rmse_vs_truth_vol_pts']:.3f}"]
        for name, d in (("true", true), ("fit, no noise", clean),
                        (f"fit, {100 * NOISE_VOL:.0f} vol point noise", noisy))
    ]  # fmt: skip
    table = md_table(
        ["SSVI", "rho", "eta", "gamma", "RMSE vs quotes (vol pts)", "RMSE vs true surface"],
        rows,
    )
    fig = plotting.picture_md("reports/figures/svi_arbitrage.png", "Vogt's SVI smile")
    return f"""
Generated by `uv run python -m quant_pricing.studies.svi_study` (synthetic, fixed seeds).

Raw SVI writes one expiry's total variance $w(k) = \\sigma^2 T$ against log-moneyness
$k = \\ln(K/F)$ as

$$ w(k) = a + b\\left(\\rho (k - m) + \\sqrt{{(k - m)^2 + s^2}}\\right). $$

A slice is free of butterfly arbitrage exactly when its implied density is non-negative,
which Gatheral and Jacquier (2014) reduce to

{G_FORMULA}

{fig}

- Vogt's smile (their example 3.1) looks harmless, but g reaches {v["min_g"]:.4f}: the
  density is negative for k between {lo:.2f} and {hi:.2f}, so a butterfly there has a
  negative price.
- Refitting the same quotes with g >= 0 imposed (SLSQP on a grid) moves the smile by
  {v["free_rmse_vol_pts"]:.2f} vol points RMSE ({v["free_max_gap_vol_pts"]:.2f} at worst), and
  the new density integrates to {v["free_density_integral"]:.6f}.
- On noise-free quotes from a known SVI smile the fit recovers all five parameters to
  {"within 1e-12" if rec["max_param_error"] < 1e-12 else f"{rec['max_param_error']:.1e}"}.

SSVI (Gatheral and Jacquier, section 4) ties every expiry together through the at-the-money
total variance $\\theta_t$:

{SSVI_FORMULA}

With $\\theta_t$ non-decreasing, $0 < \\gamma \\le 1/2$ and $\\eta(1 + |\\rho|) \\le 2$ the whole
surface is free of static arbitrage; the fit imposes exactly these bounds.

{table}

With {100 * NOISE_VOL:.0f} vol point noise on {QUOTES_PER_EXPIRY} quotes per expiry, the fitted
surface is {noisy["rmse_vs_truth_vol_pts"]:.2f} vol points from the true one: the fit averages
the noise out rather than following it.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "svi_arbitrage.png"
    )
    (root / "reports" / "svi.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "SVI", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
