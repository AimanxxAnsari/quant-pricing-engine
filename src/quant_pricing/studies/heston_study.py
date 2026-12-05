"""Heston on synthetic inputs, where every number can be checked (fixed seeds):

    uv run python -m quant_pricing.studies.heston_study

1. COS against the Lewis integral, and how the COS error falls with the number of terms.
2. The little Heston trap: Heston's original characteristic function against Albrecher et al.'s
   form, at the money, as the expiry grows.
3. Monte Carlo: Andersen's QE scheme and full-truncation Euler against COS, as the number of
   time steps grows (bias measured in standard errors).
4. Calibration: recover known parameters from a synthetic vol surface, without and with noise.

The benchmark parameters (v0 0.0175, kappa 1.5768, theta 0.0398, xi 0.5751, rho -0.5711) are the
set used by Albrecher et al. and by Fang and Oosterlee; they break the Feller condition, which is
the hard case for simulation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.heston import Heston, HestonParams, cos_prices, lewis_price
from quant_pricing.heston_calibration import VolQuotes, calibrate, model_vols
from quant_pricing.heston_mc import terminal_forwards
from quant_pricing.reporting import inject_file, md_table

BENCH = HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
CRYPTO = HestonParams(v0=0.30, kappa=3.0, theta=0.25, xi=1.8, rho=-0.35)
F, T = 100.0, 1.0
STRIKES = np.array([70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0])
TERMS = [16, 32, 64, 128, 256, 512]
TRAP_EXPIRIES = [1.0, 2.0, 5.0, 10.0, 20.0]
MC_STEPS = [1, 2, 4, 8, 16, 32]
MC_PATHS, MC_SEED = 200_000, 7
MC_STRIKES = (80.0, 100.0, 120.0)
CAL_DAYS = (7, 14, 30, 60, 120, 240)
CAL_K = np.linspace(-0.5, 0.5, 15)
NOISE_VOL, NOISE_SEED = 0.005, 4
SDE = (
    r"$$ \frac{dF_t}{F_t} = \sqrt{v_t}\,dW_1, \qquad"
    r" dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_2, \qquad"
    r" d\langle W_1, W_2\rangle = \rho\,dt. $$"
)


def _cos_vs_lewis() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, p in (("benchmark", BENCH), ("crypto-like", CRYPTO)):
        m = Heston(F, 0.0, p)
        call = STRIKES >= F
        lewis = np.array([lewis_price(m, k, T, c) for k, c in zip(STRIKES, call, strict=True)])
        errors = [
            float(np.max(np.abs(cos_prices(m, STRIKES, T, call, n_terms=n) - lewis))) for n in TERMS
        ]
        adaptive = float(np.max(np.abs(cos_prices(m, STRIKES, T, call) - lewis)))
        out[name] = {"params": p.as_tuple(), "feller": p.feller, "lewis": lewis.tolist(),
                     "max_error_by_terms": errors, "max_error_adaptive": adaptive}  # fmt: skip
    return out


def _trap() -> list[dict[str, float | None]]:
    m = Heston(F, 0.0, BENCH)
    rows: list[dict[str, float | None]] = []
    for t in TRAP_EXPIRIES:
        right = lewis_price(m, F, t, True)
        try:
            wrong: float | None = lewis_price(m, F, t, True, "original")
        except ArithmeticError:
            wrong = None
        rows.append({"expiry": t, "little_trap": right, "original": wrong,
                     "cos": float(cos_prices(m, F, t, True)[0])})  # fmt: skip
    return rows


def _monte_carlo() -> dict[str, Any]:
    m = Heston(F, 0.0, BENCH)
    ks = np.array(MC_STRIKES)
    ref = cos_prices(m, ks, T, ks >= F)
    out: dict[str, Any] = {"strikes": list(MC_STRIKES), "cos": ref.tolist(), "steps": MC_STEPS}
    for scheme in ("qe", "euler"):
        bias, se = [], []
        for n in MC_STEPS:
            f_t = terminal_forwards(m, T, n, MC_PATHS, MC_SEED, scheme)
            pay = np.where(
                ks >= F, np.maximum(f_t[:, None] - ks, 0), np.maximum(ks - f_t[:, None], 0)
            )
            bias.append((pay.mean(axis=0) - ref).tolist())
            se.append((pay.std(axis=0, ddof=1) / math.sqrt(MC_PATHS)).tolist())
        out[scheme] = {"bias": bias, "std_error": se}
    return out


def _calibration_quotes(p: HestonParams, noise: float) -> VolQuotes:
    e, f, k = [], [], []
    for d in CAL_DAYS:
        t = d / 365
        e += [t] * CAL_K.size
        f += [F] * CAL_K.size
        k += list(F * np.exp(CAL_K * math.sqrt(t / 0.25)))
    grid = VolQuotes.build(e, f, k, np.full(len(e), 0.5))
    vol = model_vols(p, grid)
    vol = vol + noise * np.random.default_rng(NOISE_SEED).standard_normal(vol.size)
    return VolQuotes.build(e, f, k, vol)


def _calibration() -> dict[str, Any]:
    out: dict[str, Any] = {"true": CRYPTO.as_tuple()}
    for name, noise in (("clean", 0.0), ("noisy", NOISE_VOL)):
        c = calibrate(_calibration_quotes(CRYPTO, noise))
        out[name] = {"params": c.params.as_tuple(), "rmse_vol_pts": c.rmse_vol_pts}
    return out


def run_all() -> dict[str, Any]:
    return {
        "cos_vs_lewis": _cos_vs_lewis(),
        "trap": _trap(),
        "monte_carlo": _monte_carlo(),
        "calibration": _calibration(),
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, (name, r) in enumerate(res["cos_vs_lewis"].items()):
        err = np.maximum(r["max_error_by_terms"], 1e-16)
        ax1.loglog(TERMS, err, marker="o", ms=4, color=t.series[i], label=name)
    ax1.set_xticks(TERMS, [str(n) for n in TERMS])
    ax1.minorticks_off()
    ax1.set_xlabel("cosine terms N")
    ax1.set_ylabel("largest |COS - Lewis| (price, F = 100)")
    plotting.title(ax1, "COS converges exponentially", "7 strikes, 1-year expiry", t)
    plotting.legend_top(ax1, t=t, loc="lower left")
    mc = res["monte_carlo"]
    j = mc["strikes"].index(F)
    for i, (scheme, label) in enumerate(
        (("qe", "QE (Andersen)"), ("euler", "Euler, full truncation"))
    ):
        bias = np.array([b[j] for b in mc[scheme]["bias"]])
        se = np.array([s[j] for s in mc[scheme]["std_error"]])
        ax2.errorbar(MC_STEPS, bias, yerr=2 * se, marker="o", ms=4, capsize=2,
                     color=t.series[i], label=label)  # fmt: skip
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(MC_STEPS, [str(n) for n in MC_STEPS])
    ax2.minorticks_off()
    ax2.set_xlabel("time steps over one year")
    ax2.set_ylabel("Monte Carlo minus COS (ATM call)")
    plotting.title(ax2, "QE's bias is far smaller than Euler's",
                   f"{MC_PATHS:,} paths, bars: 2 standard errors", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    cl = res["cos_vs_lewis"]
    worst_adaptive = max(r["max_error_adaptive"] for r in cl.values())
    trap_rows = [
        [f"{r['expiry']:g}", f"{r['little_trap']:.6f}", f"{r['cos']:.6f}",
         "fails (NaN)" if r["original"] is None else f"{r['original']:.6f}"]
        for r in res["trap"]
    ]  # fmt: skip
    first_bad = next(
        (r for r in res["trap"] if r["original"] is None
         or abs(r["original"] - r["little_trap"]) > 1e-6), None)  # fmt: skip
    mc, j = res["monte_carlo"], res["monte_carlo"]["strikes"].index(F)
    z = {s: [b[j] / e[j] for b, e in zip(mc[s]["bias"], mc[s]["std_error"], strict=True)]
         for s in ("qe", "euler")}  # fmt: skip
    cal = res["calibration"]
    names = ["v0", "kappa", "theta", "xi", "rho"]
    cal_rows = [[n, f"{cal['true'][i]:.4f}", f"{cal['clean']['params'][i]:.4f}",
                 f"{cal['noisy']['params'][i]:.4f}"] for i, n in enumerate(names)]  # fmt: skip
    rel = [abs(cal["noisy"]["params"][i] / cal["true"][i] - 1) for i in range(len(names))]
    worst_name, rel_err = names[int(np.argmax(rel))], max(rel)
    trap_text = (
        "the original form agrees at every expiry tested"
        if first_bad is None
        else f"from {first_bad['expiry']:g} years the original form gives the wrong price"
    )
    fig = plotting.picture_md("reports/figures/heston_checks.png", "Heston COS and Monte Carlo")
    noisy = f"fitted, {100 * NOISE_VOL:.1f} vol pt noise"
    cal_table = md_table(["parameter", "true", "fitted, no noise", noisy], cal_rows)
    return f"""
Generated by `uv run python -m quant_pricing.studies.heston_study` (synthetic, fixed seeds).

{SDE}

Prices come from the characteristic function $\\varphi(u) = E[e^{{iu\\ln(F_T/F)}}]$ by the COS
method (Fang and Oosterlee 2008): a put is $D K \\sum_k' \\mathrm{{Re}}[\\varphi(u_k)
e^{{iu_k(x-a)}}] V_k$ with $u_k = k\\pi/(b-a)$ and closed-form $V_k$. The Lewis integral and
Monte Carlo check it.

{fig}

- COS against Lewis: with the number of terms chosen from the decay of $\\varphi$, the largest
  gap over 7 strikes is {worst_adaptive:.1e} (prices on a forward of 100). The left chart shows
  the error falling exponentially in N until the truncation range is covered.
- Monte Carlo, at-the-money call, {MC_PATHS:,} paths: with {MC_STEPS[0]} step a year, QE is
  {z["qe"][0]:+.1f} standard errors from COS and Euler {z["euler"][0]:+.1f}; with
  {MC_STEPS[-1]} steps, {z["qe"][-1]:+.1f} and {z["euler"][-1]:+.1f}. These parameters break the
  Feller condition, so the variance often hits zero, which is where Euler's truncation biases it.

The little Heston trap (Albrecher et al. 2007), at-the-money call by the Lewis integral:
{trap_text}, because its complex logarithm crosses a branch cut.

{md_table(["expiry (years)", "little-trap form", "COS", "original form"], trap_rows)}

Calibration to a synthetic surface (6 expiries from 7 to 240 days, 15 strikes each) generated
from known parameters, by least squares on implied vols:

{cal_table}

Without noise the parameters come back to the digits shown. With noise, {worst_name} moves most
({rel_err:.1%} from its true value) and the fit is {cal["noisy"]["rmse_vol_pts"]:.2f} vol points
from the noisy quotes.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "heston_checks.png"
    )
    (root / "reports" / "heston.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "HESTON", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
