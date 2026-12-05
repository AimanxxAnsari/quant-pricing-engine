"""A grid-based Heston surrogate (synthetic, fixed seeds):

    uv run python -m quant_pricing.studies.ml_heston_study

A network maps the five Heston parameters to implied vols on 8 expiries x 11 strikes
(Horvath, Muguruza and Tomas 2021), trained on the C++ COS pricer over ``ParamBox``.

1. Accuracy on parameter sets it never saw: error per surface, per grid point, and against
   the vol of vol.
2. Speed: COS plus implied-vol inversion against one forward pass.

Training data and the trained network are cached under data/cache/ (git-ignored); step 7.4
reuses the network through ``surrogate``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from quant_pricing import plotting
from quant_pricing.heston import HestonParams
from quant_pricing.ml.heston_surrogate import (
    GRID_T,
    GRID_X,
    NAMES,
    ParamBox,
    Surrogate,
    dataset,
    vol_grid,
)
from quant_pricing.ml.net import DTYPE, Mlp, TrainConfig, fit
from quant_pricing.reporting import inject_file, md_table

BOX = ParamBox()
TRAIN, TEST = 40_000, 4_000
CONFIG = TrainConfig(hidden=128, depth=4, steps=12_000, batch=1024, lr=3e-3, seed=1)
XI_BINS = (0.3, 1.5, 3.0, 4.5, 6.0)


def _cache(root: Path) -> Path:
    return root / "data" / "cache"


def surrogate(root: Path) -> tuple[Surrogate, list[float]]:
    """The trained surrogate and its loss history: loaded from the cache, or trained (same
    data, config and seed give the same network)."""
    train = dataset(BOX, TRAIN, 21, _cache(root))
    x = torch.as_tensor(train.params, dtype=DTYPE)
    y = torch.as_tensor(train.vols, dtype=DTYPE)
    key = hashlib.sha256(json.dumps([asdict(BOX), TRAIN, asdict(CONFIG)]).encode()).hexdigest()
    path = _cache(root) / f"heston_surrogate_{key[:16]}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        model = Mlp(x, y, CONFIG)
        model.load_state_dict(saved["state"])
        model.eval()
        return Surrogate(model), list(saved["history"])
    model, history = fit(x, y, CONFIG)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "history": history}, path)
    return Surrogate(model), history


def _rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out: np.ndarray = 100 * np.sqrt(np.mean((a - b) ** 2, axis=-1))
    return out


def _speed(sur: Surrogate, params: np.ndarray) -> dict[str, float]:
    n = 200
    t0 = time.perf_counter()
    for row in params[:n]:
        vol_grid(HestonParams(*row))
    cos_ms = 1e3 * (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for row in params[:n]:
        sur.vols(row)
    one_ms = 1e3 * (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    sur.vols(params)
    batch_us = 1e6 * (time.perf_counter() - t0) / len(params)
    return {"cos_ms": cos_ms, "surrogate_ms": one_ms, "batched_us": batch_us}


def run_all(root: Path) -> dict[str, Any]:
    sur, history = surrogate(root)
    train = dataset(BOX, TRAIN, 21, _cache(root))
    test = dataset(BOX, TEST, 22, _cache(root))
    pred = sur.vols(test.params)
    rmse = _rmse(pred, test.vols)
    grid_err = 100 * np.mean(np.abs(pred - test.vols), axis=0).reshape(len(GRID_T), len(GRID_X))
    xi = test.params[:, 3]
    by_xi = [{"lo": lo, "hi": hi, "median": float(np.median(rmse[(xi >= lo) & (xi < hi)])),
              "p99": float(np.percentile(rmse[(xi >= lo) & (xi < hi)], 99))}
             for lo, hi in zip(XI_BINS[:-1], XI_BINS[1:], strict=True)]  # fmt: skip
    return {
        "data": {"train": int(train.params.shape[0]), "train_no_vol": train.no_vol,
                 "train_cos_refused": train.cos_refused, "test": int(test.params.shape[0])},
        "config": asdict(CONFIG),
        "final_loss": history[-1],
        "rmse": {"median": float(np.median(rmse)), "p90": float(np.percentile(rmse, 90)),
                 "p99": float(np.percentile(rmse, 99)), "max": float(rmse.max())},
        "worst_params": dict(zip(NAMES, test.params[int(rmse.argmax())].tolist(), strict=True)),
        "grid_error": grid_err.tolist(),
        "by_xi": by_xi,
        "speed": _speed(sur, test.params),
    }  # fmt: skip


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    g = np.array(res["grid_error"])
    cmap = LinearSegmentedColormap.from_list("err", [t.div_mid, *t.div_pos])  # errors are >= 0
    im = ax1.imshow(g, aspect="auto", cmap=cmap, vmin=0.0, vmax=g.max(), origin="lower")
    ax1.set_xticks(range(len(GRID_X)), [f"{x:+.1f}" for x in GRID_X], fontsize=8)
    ax1.set_yticks(range(len(GRID_T)), [f"{12 * x:g}m" for x in GRID_T], fontsize=8)
    ax1.set_xlabel("strike: standard deviations at 50% vol")
    ax1.set_ylabel("expiry")
    ax1.grid(False)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            # the colour scale runs from the surface colour to a strong one: switch the text
            # colour halfway so every number stays readable in both themes
            strong = g[i, j] > 0.55 * g.max()
            colour = t.div_mid if strong else t.ink
            if t.name == "dark":
                colour = t.surface if strong else t.ink
            ax1.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=colour)
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    plotting.title(ax1, "Mean absolute error by grid point (vol points)",
                   f"{res['data']['test']:,} unseen parameter sets", t)  # fmt: skip
    bins = res["by_xi"]
    x = np.arange(len(bins))
    ax2.bar(x - 0.18, [b["median"] for b in bins], 0.36, color=t.series[0], label="median")
    ax2.bar(x + 0.18, [b["p99"] for b in bins], 0.36, color=t.series[1], label="99th percentile")
    ax2.set_xticks(x, [f"{b['lo']:g} to {b['hi']:g}" for b in bins], fontsize=8)
    ax2.set_xlabel("vol of vol xi")
    ax2.set_ylabel("surface RMSE (vol points)")
    ax2.set_ylim(top=1.4 * max(b["p99"] for b in bins))  # room for the legend above the bars
    plotting.title(ax2, "Error against vol of vol", f"{res['data']['test']:,} unseen sets", t)
    plotting.legend_top(ax2, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    r, d, sp = res["rmse"], res["data"], res["speed"]
    rows = [["median", f"{r['median']:.3f}"], ["90th percentile", f"{r['p90']:.3f}"],
            ["99th percentile", f"{r['p99']:.3f}"], ["worst", f"{r['max']:.3f}"]]  # fmt: skip
    table = md_table(["unseen parameter sets", "surface RMSE (vol points)"], rows)
    g = np.array(res["grid_error"])
    wi, wj = np.unravel_index(int(g.argmax()), g.shape)
    bins = res["by_xi"]
    worst = res["worst_params"]
    c = res["config"]
    fig = plotting.picture_md("reports/figures/ml_heston.png", "Heston surrogate errors")
    box = ", ".join(f"{n} {getattr(BOX, n)[0]:g} to {getattr(BOX, n)[1]:g}" for n in NAMES)
    return f"""
Generated by `uv run python -m quant_pricing.studies.ml_heston_study` (synthetic, fixed seeds;
same reproducibility note as above). Following Horvath, Muguruza and Tomas (2021), a network
({c["depth"]} hidden layers of {c["hidden"]}) maps the five Heston parameters to Black-76
implied vols on a grid of {len(GRID_T)} expiries (1 month to 2 years) x {len(GRID_X)} strikes
($k = 0.5\\,x\\sqrt{{T}}$, $x \\in [-2, 2]$), so one forward pass gives the whole surface.
Training data: {d["train"]:,} parameter sets drawn uniformly from the box ({box}), priced by
the C++ COS pricer; {d["train_no_vol"] + d["train_cos_refused"]} more were dropped
({d["train_no_vol"]} with a price that has no implied vol, {d["train_cos_refused"]} where COS
would have needed more than 65,536 terms).

{fig}

{table}

- The largest mean error is at the {12 * GRID_T[wi]:g}-month expiry, strike {GRID_X[wj]:+.1f}
  ({g[wi, wj]:.2f} vol points). The worst surface has vol of vol {worst["xi"]:.2f}, kappa
  {worst["kappa"]:.1f} and rho {worst["rho"]:.2f}.
- By vol of vol: median error {bins[0]["median"]:.3f} vol points for xi below
  {bins[0]["hi"]:g}, {bins[-1]["median"]:.3f} for xi from {bins[-1]["lo"]:g} to
  {bins[-1]["hi"]:g} (99th percentiles {bins[0]["p99"]:.3f} and {bins[-1]["p99"]:.3f}).
- Speed (this machine; timings vary from run to run): COS and the implied-vol inversion take
  {sp["cos_ms"]:.2f} ms per surface; the surrogate takes {sp["surrogate_ms"]:.3f} ms one
  surface at a time and {sp["batched_us"]:.1f} microseconds per surface in a batch of
  {d["test"]:,}.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all(root)
    plotting.save_light_dark(lambda t: _figure(res, t),
                             root / "reports" / "figures" / "ml_heston.png")  # fmt: skip
    (root / "reports" / "ml_heston.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "ML_HESTON", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
