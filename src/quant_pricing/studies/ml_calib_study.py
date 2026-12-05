"""Heston calibration through the surrogate, against direct COS calibration:

    uv run python -m quant_pricing.studies.ml_calib_study

1. Synthetic: 200 unseen parameter sets (the 7.3 test set). The surrogate is calibrated to each
   exact COS surface; the recovered parameters are priced again with COS and compared with the
   truth. On the first 20, the direct calibration (least squares on COS prices) does the same,
   for speed and accuracy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.heston_calibration import VolQuotes, calibrate
from quant_pricing.ml.calibration import calibrate_surrogate
from quant_pricing.ml.heston_surrogate import (
    GRID_T,
    GRID_X,
    NAMES,
    dataset,
    grid_log_moneyness,
    vol_grid,
)
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies.ml_heston_study import BOX, TEST, _cache, surrogate

SYNTHETIC, DIRECT = 200, 20


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(100 * np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def _grid_quotes(target: np.ndarray) -> VolQuotes:
    t = np.repeat(GRID_T, len(GRID_X))
    k = np.concatenate([np.exp(grid_log_moneyness(x)) for x in GRID_T])
    return VolQuotes.build(t, np.ones_like(t), k, target)


def synthetic(root: Path) -> dict[str, Any]:
    sur, _ = surrogate(root)
    test = dataset(BOX, TEST, 22, _cache(root))
    full = np.ones(len(GRID_T) * len(GRID_X), bool)
    rows = []
    for i in range(SYNTHETIC):
        f = calibrate_surrogate(sur, test.vols[i], full, BOX)
        rows.append({"true": test.params[i].tolist(), "fit": list(f.params.as_tuple()),
                     "surface": _rmse(vol_grid(f.params), test.vols[i]),
                     "seconds": f.seconds})  # fmt: skip
    direct = []
    for i in range(DIRECT):
        t0 = time.perf_counter()
        c = calibrate(_grid_quotes(test.vols[i]))
        direct.append({"surface": _rmse(vol_grid(c.params), test.vols[i]),
                       "seconds": time.perf_counter() - t0})  # fmt: skip
    true, fit = np.array([r["true"] for r in rows]), np.array([r["fit"] for r in rows])
    return {
        "surrogate": {
            "surface_median": float(np.median([r["surface"] for r in rows])),
            "surface_p90": float(np.percentile([r["surface"] for r in rows], 90)),
            "surface_max": float(np.max([r["surface"] for r in rows])),
            "seconds_median": float(np.median([r["seconds"] for r in rows])),
            "param_error_median": dict(
                zip(NAMES, np.median(np.abs(fit - true), 0).tolist(), strict=True)
            ),  # fmt: skip
            "param_error_p90": dict(
                zip(NAMES, np.percentile(np.abs(fit - true), 90, 0).tolist(), strict=True)
            ),  # fmt: skip
        },
        "direct": {
            "surface_median": float(np.median([r["surface"] for r in direct])),
            "surface_max": float(np.max([r["surface"] for r in direct])),
            "seconds_median": float(np.median([r["seconds"] for r in direct])),
        },
        "kappa_xi": {
            "kappa": true[:, 1].tolist(),
            "xi_error": np.abs(fit - true)[:, 3].tolist(),
            "surface": [r["surface"] for r in rows],
        },  # fmt: skip
    }


def run_all(root: Path) -> dict[str, Any]:
    return {"synthetic": synthetic(root)}


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, ax1 = plt.subplots(1, 1, figsize=(6.2, 4.0))
    _kappa_panel(fig, ax1, res, t)
    fig.tight_layout()
    return fig


def _kappa_panel(fig: plt.Figure, ax1: plt.Axes, res: dict[str, Any], t: plotting.Theme) -> None:
    kx = res["synthetic"]["kappa_xi"]
    sc = ax1.scatter(kx["kappa"], kx["xi_error"], c=kx["surface"], s=14,
                     cmap="viridis", vmin=0.0)  # fmt: skip
    fig.colorbar(sc, ax=ax1, fraction=0.04, pad=0.02, label="surface error at the fit (vol pts)")
    ax1.set_xlabel("true kappa (mean reversion)")
    ax1.set_ylabel("|fitted xi - true xi|")
    plotting.title(ax1, "Vol of vol is harder to pin down when kappa is large",
                   f"{SYNTHETIC} unseen parameter sets, surrogate calibration", t)  # fmt: skip


def readme_block(res: dict[str, Any]) -> str:
    sy = res["synthetic"]
    su, di = sy["surrogate"], sy["direct"]
    pe, p90 = su["param_error_median"], su["param_error_p90"]
    syn = md_table(
        ["calibration", "surface error at the fit, median (vol pts)", "worst", "time, median"],
        [["surrogate", f"{su['surface_median']:.3f}", f"{su['surface_max']:.3f}",
          f"{1e3 * su['seconds_median']:.0f} ms"],
         ["direct COS (S3)", f"{di['surface_median']:.1e}", f"{di['surface_max']:.1e}",
          f"{di['seconds_median']:.2f} s"]],
    )  # fmt: skip
    params = md_table(["parameter", "median error", "90th percentile"],
                      [[n, f"{pe[n]:.4f}", f"{p90[n]:.4f}"] for n in NAMES])  # fmt: skip
    speed = di["seconds_median"] / su["seconds_median"]
    kx = sy["kappa_xi"]
    kappa, xi_err = np.array(kx["kappa"]), np.array(kx["xi_error"])
    bands = [(lo, hi, float(np.median(xi_err[(kappa >= lo) & (kappa < hi)])))
             for lo, hi in ((0.5, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 20.0))]  # fmt: skip
    band_text = ", ".join(f"{e:.3f} for kappa {lo:g} to {hi:g}" for lo, hi, e in bands)
    fig = plotting.picture_md("reports/figures/ml_calibration.png", "Surrogate calibration")
    return f"""
Generated by `uv run python -m quant_pricing.studies.ml_calib_study`. The surrogate replaces
COS inside least squares; the fitted parameters are always priced again with COS, so the
errors below are real model errors, not the network's opinion of itself. Timings are from this
machine and vary from run to run; the errors do not.

{fig}

On {SYNTHETIC} unseen parameter sets, calibrated to their exact COS surfaces ({DIRECT} for the
direct calibration, which is slower):

{syn}

- The direct calibration is exact here because the target surfaces come from COS itself. The
  surrogate is about {speed:,.0f} times faster for a surface error of
  {su["surface_median"]:.3f} vol points at the median.
- Parameters are recovered closely, vol of vol worse when mean reversion is fast: its
  median error is {band_text}. Fast mean reversion pulls the variance back to theta before
  vol of vol can shape the smile, so the surface says less about it (left chart).

{params}
"""


def _write(res: dict[str, Any], out: Path) -> None:
    plotting.save_light_dark(lambda t: _figure(res, t),
                             out / "figures" / "ml_calibration.png")  # fmt: skip
    slim = {"synthetic": {k: v for k, v in res["synthetic"].items() if k != "kappa_xi"}}
    (out / "ml_calibration.json").write_text(json.dumps(slim, indent=2) + "\n")


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    _write(res, root / "reports")
    inject_file(root / "README.md", "ML_CALIBRATION", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
