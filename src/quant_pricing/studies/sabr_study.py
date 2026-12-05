"""SABR on synthetic inputs (fixed seeds):

    uv run python -m quant_pricing.studies.sabr_study

1. Accuracy: Hagan's and Obloj's vols against a Monte Carlo SABR price, at the money and one
   standard deviation either side, as the expiry grows. The Monte Carlo has its own Euler bias,
   so it is also run with half the steps and the shift is reported next to the errors.
2. How much Obloj's correction changes the vol, for beta = 0, 0.5 and 1.
3. Negative densities at low strikes for long expiries, for both formulas.
4. Fit recovery with beta fixed, without and with noise.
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
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.sabr import SabrParams, density, fit_sabr, implied_vol, monte_carlo_calls

F = 1.0
P = SabrParams(alpha=0.25, beta=0.5, rho=-0.3, nu=0.8)
EXPIRIES = [0.05, 0.25, 1.0, 3.0]
SD_POINTS = np.array([-1.0, 0.0, 1.0])  # strikes at F exp(z 0.25 sqrt(T))
MC_PATHS, MC_SEED, STEPS_PER_YEAR, MIN_STEPS = 100_000, 3, 200, 50
BETAS = (0.0, 0.5, 1.0)
DENSITY_EXPIRIES = (1.0, 5.0, 10.0)
DENSITY_GRID = np.linspace(0.005, 3.0, 600)
FIT_T, FIT_K = 0.5, np.exp(np.linspace(-0.6, 0.6, 15))
NOISE_VOL, NOISE_SEED = 0.005, 8


def _strikes(t: float) -> np.ndarray:
    return F * np.exp(SD_POINTS * 0.25 * math.sqrt(t))


def _mc_vols(t: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    k = _strikes(t)
    price, se = monte_carlo_calls(F, k, t, P, steps, MC_PATHS, MC_SEED)
    vol = black76_implied_vol(price, F, k, t, True)
    sd = vol * math.sqrt(t)
    vega = (
        F
        * math.sqrt(t)
        * np.exp(-0.5 * (np.log(F / k) / sd + 0.5 * sd) ** 2)
        / math.sqrt(2 * math.pi)
    )
    return vol, se / vega


def _accuracy() -> list[dict[str, Any]]:
    rows = []
    for t in EXPIRIES:
        steps = max(MIN_STEPS, int(STEPS_PER_YEAR * t))
        mc, mc_se = _mc_vols(t, steps)
        mc_half, _ = _mc_vols(t, steps // 2)
        k = _strikes(t)
        rows.append({
            "expiry": t,
            "nu2_t": P.nu**2 * t,
            "mc_vol": mc.tolist(),
            "mc_se_vol": mc_se.tolist(),
            "mc_step_shift": (mc - mc_half).tolist(),
            "obloj_error": (implied_vol(F, k, t, P) - mc).tolist(),
            "hagan_error": (implied_vol(F, k, t, P, "hagan") - mc).tolist(),
        })  # fmt: skip
    return rows


def _correction_by_beta() -> list[dict[str, float]]:
    k = np.exp(np.linspace(-1.0, 1.0, 41))
    out = []
    for beta in BETAS:
        p = SabrParams(0.25 * F ** (1 - beta), beta, P.rho, P.nu)  # same ATM vol level
        gap = implied_vol(F, k, 1.0, p) - implied_vol(F, k, 1.0, p, "hagan")
        out.append({"beta": beta, "max_gap_vol_pts": float(np.max(np.abs(gap)) * 100)})
    return out


def _densities() -> list[dict[str, Any]]:
    out = []
    inner = DENSITY_GRID[1:-1]
    for t in DENSITY_EXPIRIES:
        row: dict[str, Any] = {"expiry": t}
        for formula in ("obloj", "hagan"):
            d = density(F, DENSITY_GRID, t, P, formula)
            idx = np.flatnonzero(d < 0)
            runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []
            row[formula] = {
                "min_density": float(d.min()),
                # each strike range where the density is negative, with its lowest value
                "negative_regions": [
                    [float(inner[r[0]]), float(inner[r[-1]]), float(d[r].min())] for r in runs
                ],
            }
        out.append(row)
    return out


def _fit() -> dict[str, Any]:
    clean = implied_vol(F, FIT_K, FIT_T, P)
    noisy = clean + NOISE_VOL * np.random.default_rng(NOISE_SEED).standard_normal(clean.size)
    out: dict[str, Any] = {"true": [P.alpha, P.rho, P.nu]}
    for name, v in (("clean", clean), ("noisy", noisy)):
        f = fit_sabr(F, FIT_K, FIT_T, v, P.beta)
        out[name] = {
            "params": [f.params.alpha, f.params.rho, f.params.nu],
            "rmse_vol_pts": f.rmse_vol_pts,
        }
    return out


def run_all() -> dict[str, Any]:
    return {
        "params": [P.alpha, P.beta, P.rho, P.nu],
        "accuracy": _accuracy(),
        "correction_by_beta": _correction_by_beta(),
        "densities": _densities(),
        "fit": _fit(),
    }


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    acc = res["accuracy"]
    ts = [r["expiry"] for r in acc]
    gap = max(
        abs(o - h) for r in acc for o, h in zip(r["obloj_error"], r["hagan_error"], strict=True)
    )
    for j, where in enumerate(("-1 sd", "ATM", "+1 sd")):
        err = [100 * r["obloj_error"][j] for r in acc]
        ax1.plot(ts, err, marker="o", ms=3.5, color=t.series[j], label=where)
    ax1.axhline(0, color=t.baseline, lw=0.8)
    ax1.set_xscale("log")
    ax1.set_xticks(ts, [f"{x:g}" for x in ts])
    ax1.minorticks_off()
    ax1.set_xlabel("expiry (years)")
    ax1.set_ylabel("formula vol minus Monte Carlo vol (vol pts)")
    plotting.title(ax1, "The expansion breaks down as nu^2 T grows",
                   f"Obloj shown; Hagan within {100 * gap:.2f} vol pts of it", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="upper left")
    shown = DENSITY_EXPIRIES[1]
    for i, formula in enumerate(("obloj", "hagan")):
        d = density(F, DENSITY_GRID, shown, P, formula)  # type: ignore[arg-type]
        ax2.plot(DENSITY_GRID[1:-1], d, color=t.series[i], lw=1.4, label=formula.capitalize())
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xlim(0, 1.2)
    ax2.set_xlabel("strike (forward = 1)")
    ax2.set_ylabel("density implied by the formula")
    plotting.title(ax2, "Both go negative at low strikes",
                   f"{shown:g}-year expiry, alpha 0.25, beta 0.5, rho -0.3, nu 0.8", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="lower right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    acc_rows = []
    for r in res["accuracy"]:
        acc_rows.append([
            f"{r['expiry']:g}", f"{r['nu2_t']:.2f}",
            " / ".join(f"{100 * x:.2f}" for x in r["mc_vol"]),
            " / ".join(f"{100 * x:+.2f}" for x in r["obloj_error"]),
            " / ".join(f"{100 * x:+.2f}" for x in r["hagan_error"]),
            f"{100 * max(r['mc_se_vol']):.2f} / "
            f"{100 * max(abs(x) for x in r['mc_step_shift']):.2f}",
        ])  # fmt: skip
    acc_table = md_table(
        ["expiry (years)", "nu^2 T", "Monte Carlo vol, -1 sd / ATM / +1 sd (%)",
         "Obloj minus MC (vol pts)", "Hagan minus MC",
         "MC: standard error / shift when steps halve"],
        acc_rows,
    )  # fmt: skip
    beta_text = ", ".join(
        f"{g['max_gap_vol_pts']:.2f} at beta = {g['beta']:g}" for g in res["correction_by_beta"]
    )

    def regions(d: dict[str, Any]) -> str:
        if not d["negative_regions"]:
            return "none"
        return "; ".join(
            f"K {a:.3f} to {b:.3f} (down to {m:.3f})" for a, b, m in d["negative_regions"]
        )

    dens_rows = [
        [f"{r['expiry']:g}", regions(r["obloj"]), regions(r["hagan"])] for r in res["densities"]
    ]
    dens_table = md_table(
        ["expiry (years)", "Obloj: where the density is negative", "Hagan: where it is negative"],
        dens_rows,
    )
    fit = res["fit"]
    fit_rows = [
        [n, f"{fit['true'][i]:.4f}", f"{fit['clean']['params'][i]:.4f}",
         f"{fit['noisy']['params'][i]:.4f}"]
        for i, n in enumerate(("alpha", "rho", "nu"))
    ]  # fmt: skip
    fit_table = md_table(
        ["parameter", "true", "fitted, no noise", f"fitted, {100 * NOISE_VOL:.1f} vol pt noise"],
        fit_rows,
    )
    short, long = res["accuracy"][0], res["accuracy"][-1]
    worst_short = 100 * max(abs(x) for x in short["obloj_error"] + short["hagan_error"])
    worst_long = 100 * max(abs(x) for x in long["obloj_error"] + long["hagan_error"])
    obloj_vs = (
        f"deeper than Hagan's at {res['densities'][1]['expiry']:g} years"
        if res["densities"][1]["obloj"]["min_density"] < res["densities"][1]["hagan"]["min_density"]
        else "no better than Hagan's"
    )
    short_se = 100 * max(short["mc_se_vol"])
    short_text = (
        f"which is inside the Monte Carlo's own standard error ({short_se:.2f}), so the check"
        " cannot tell them apart from exact there."
        if worst_short <= 2 * short_se
        else f"more than twice the Monte Carlo's standard error ({short_se:.2f})."
    )
    long_se = 100 * max(long["mc_se_vol"])
    long_shift = 100 * max(abs(x) for x in long["mc_step_shift"])
    fig = plotting.picture_md("reports/figures/sabr_checks.png", "SABR accuracy and densities")
    return f"""
Generated by `uv run python -m quant_pricing.studies.sabr_study` (synthetic, fixed seeds).

SABR: $dF = a F^\\beta dW_1$, $da = \\nu a\\, dW_2$, $d\\langle W_1, W_2\\rangle = \\rho\\,dt$,
$a_0 = \\alpha$. Hagan et al. (2002) give the implied vol as an expansion in $T$; Obloj (2008)
replaces its leading term with the exact short-expiry limit,
$\\sigma_0 = \\nu\\ln(F/K)/x(z)$ with
$z = \\nu(F^{{1-\\beta}} - K^{{1-\\beta}})/(\\alpha(1-\\beta))$.

{fig}

{acc_table}

- At {short["expiry"]:g} years both formulas are within {worst_short:.2f} vol points of Monte
  Carlo, {short_text} At {long["expiry"]:g} years they are up to {worst_long:.2f} points off, far
  beyond the Monte Carlo's noise ({long_se:.2f}) and step shift ({long_shift:.2f}): they are
  expansions in $\\nu^2 T$, and here $\\nu^2 T$ reaches {long["nu2_t"]:.1f}.
- Obloj's correction changes the vol by at most {beta_text} (strikes within one log-unit of the
  forward, 1-year expiry). It matters most for low beta and is zero at beta = 1.

{dens_table}

- Neither formula gives a valid density at low strikes for long expiries: the implied call
  prices stop being convex in the strike. Obloj's correction does not fix this here: its
  negative region is {obloj_vs}. Arbitrage-free SABR needs a different method (for example
  Hagan et al.'s 2014 PDE), which is not built here.

Fit with beta fixed at {P.beta:g} to 15 strikes at {FIT_T:g} years:

{fit_table}
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "sabr_checks.png"
    )
    (root / "reports" / "sabr.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "SABR", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
