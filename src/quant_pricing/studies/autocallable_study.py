"""An autocallable under three models fitted to the same synthetic market:

    uv run python -m quant_pricing.studies.autocallable_study

The market is a known SSVI surface (the one the local-vol study uses: about 50% at-the-money
vol with a negative skew), so the study is deterministic and needs no market data.

The note: 9 months, monthly observations, autocall at 100% of the reference level, coupon
barrier 70% with memory, European knock-in put at 60% (checked at maturity only). Rates are
zero and the forward is flat, so S(t) = S(0) Z(t) with Z the model's martingale.

Models, all fitted to the same surface:
* Black-Scholes at the surface's at-the-money vol for the note's maturity;
* Heston calibrated by COS to the surface's vols (expiries from 30 days, strikes within 1.5
  standard deviations), its fit error reported;
* Dupire local vol on the SSVI surface (repricing the surface by construction).

For each: the fair monthly coupon (price = 1, no fee), how it moves with the knock-in level,
when the note is called, and the chance of a knock-in. Black-Scholes delta by three
estimators, to show why pathwise fails on this payoff.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_pricing import plotting
from quant_pricing.exotics.autocallable import (
    Autocallable,
    bs_deltas,
    bs_normals,
    bs_performance,
    cashflows,
)
from quant_pricing.heston_calibration import VolQuotes, calibrate
from quant_pricing.heston_mc import log_forward_paths
from quant_pricing.local_vol import SsviTimeSurface, log_moneyness_paths
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.studies.local_vol_study import EXPIRIES, SURFACE

MONTHS = 9
NOTE = Autocallable(tuple((i + 1) / 12 for i in range(MONTHS)), autocall=1.0,
                    coupon_barrier=0.7, knock_in=0.6)  # fmt: skip
KNOCK_INS = (0.5, 0.6, 0.7, 0.8)
PATHS, SEED, STEPS_PER_YEAR = 200_000, 31, 150
MODELS = ("Black-Scholes", "Heston", "local vol")


def _heston_quotes() -> VolQuotes:
    """The surface's vols on a grid: expiries from 30 days, strikes within 1.5 sd."""
    z = np.linspace(-1.5, 1.5, 13)
    rows = [i for i, t in enumerate(EXPIRIES) if t >= 30 / 365]
    k = np.concatenate([z * math.sqrt(SURFACE.theta[i]) for i in rows])
    t = np.concatenate([np.full(z.size, EXPIRIES[i]) for i in rows])
    vol = np.concatenate([np.sqrt(SURFACE.total_variance(z * math.sqrt(SURFACE.theta[i]), i)
                                  / EXPIRIES[i]) for i in rows])  # fmt: skip
    return VolQuotes.build(t, np.ones_like(t), np.exp(k), vol)


def _paths() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    lv = SsviTimeSurface(SURFACE)
    times = np.asarray(NOTE.observations)
    growth = np.ones_like(times)  # rates zero, flat forward
    theta_t, _ = lv.theta(NOTE.maturity)
    atm = math.sqrt(theta_t / NOTE.maturity)
    cal = calibrate(_heston_quotes())
    params = cal.params
    z = bs_normals(NOTE, PATHS, SEED)
    perf = {
        "Black-Scholes": bs_performance(NOTE, 1.0, atm, z, growth),
        "Heston": growth
        * np.exp(log_forward_paths(params, times, STEPS_PER_YEAR, PATHS, SEED + 1)),  # fmt: skip
        "local vol": growth
        * np.exp(log_moneyness_paths(lv, times, STEPS_PER_YEAR, PATHS, SEED + 2)),  # fmt: skip
    }
    meta = {
        "atm_vol": atm,
        "heston": dict(zip(("v0", "kappa", "theta", "xi", "rho"), params.as_tuple(), strict=True)),
        "heston_rmse_vol_pts": cal.rmse_vol_pts,
    }
    return perf, meta


def run_all() -> dict[str, Any]:
    perf, meta = _paths()
    out: dict[str, Any] = {"meta": meta, "models": {}}
    for name in MODELS:
        base = cashflows(NOTE, perf[name])
        by_ki = {}
        for ki in KNOCK_INS:
            note = Autocallable(NOTE.observations, NOTE.autocall, NOTE.coupon_barrier, ki)
            by_ki[f"{ki:g}"] = cashflows(note, perf[name]).fair_coupon()
        price, se = base.price(base.fair_coupon())
        out["models"][name] = {
            **base.summary(len(NOTE.observations), NOTE.observations),
            "fair_coupon_by_knock_in": by_ki,
            "price_se_at_fair": se,
            "price_at_fair": price,
        }
    bs_coupon = out["models"]["Black-Scholes"]["fair_coupon"]
    for name in MODELS:
        c = cashflows(NOTE, perf[name])
        out["models"][name]["price_at_bs_coupon"] = c.price(bs_coupon)
    out["deltas"] = bs_deltas(NOTE, bs_coupon, meta["atm_vol"], PATHS, SEED + 3)
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for i, name in enumerate(MODELS):
        m = res["models"][name]
        kis = [100 * float(k) for k in m["fair_coupon_by_knock_in"]]
        ax1.plot(kis, [100 * v for v in m["fair_coupon_by_knock_in"].values()], marker="o",
                 ms=3.5, color=t.series[i], label=name)  # fmt: skip
        months = np.arange(1, MONTHS)
        ax2.plot(months, 100 * np.cumsum(m["call_probability"]), marker="o", ms=3.5,
                 color=t.series[i], label=name)  # fmt: skip
    ax1.set_xlabel("knock-in barrier (% of reference)")
    ax1.set_ylabel("fair monthly coupon (%)")
    plotting.title(ax1, "Same surface, different fair coupons",
                   "synthetic SSVI market, three models fitted to it", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="upper left")
    ax2.set_xlabel("observation (month)")
    ax2.set_ylabel("called by this date (%)")
    plotting.title(ax2, "When the note is called", "autocall at 100% of the reference", t)
    plotting.legend_top(ax2, t=t, loc="lower right")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    meta, ms = res["meta"], res["models"]
    rows = []
    for name in MODELS:
        m = ms[name]
        p, se = m["price_at_bs_coupon"]
        rows.append([
            name, f"{100 * m['fair_coupon']:.3f}", f"{p:.4f} +- {se:.4f}",
            f"{100 * sum(m['call_probability']):.1f}", f"{100 * m['knock_in_probability']:.1f}",
            f"{12 * m['expected_life']:.2f}",
        ])  # fmt: skip
    header = ["model", "fair monthly coupon (%)", "price at the BS fair coupon",
              "called early (%)", "knocked in (%)", "expected life (months)"]  # fmt: skip
    table = md_table(header, rows)
    fair = {n: ms[n]["fair_coupon"] for n in MODELS}
    hi, lo = max(fair, key=fair.get), min(fair, key=fair.get)  # type: ignore[arg-type]
    order = ", ".join(
        f"{ms[n]['price_at_bs_coupon'][0]:.4f} under {n}"
        for n in sorted(MODELS, key=lambda n: -ms[n]["price_at_bs_coupon"][0])
    )
    d = res["deltas"]
    fig = plotting.picture_md("reports/figures/autocallable.png", "Autocallable under three models")
    return f"""
Generated by `uv run python -m quant_pricing.studies.autocallable_study` on a synthetic
market: the known SSVI surface of the local-vol study (no market data, deterministic).
{PATHS:,} paths per model, rates zero.

The note: {MONTHS} months, monthly observations, autocall at 100% of the reference level, coupon
at 70% with memory, knock-in put at 60% checked at maturity. Black-Scholes uses the
{MONTHS}-month at-the-money vol ({100 * meta["atm_vol"]:.1f}%); Heston is calibrated by COS to the
surface's vols (fit error {meta["heston_rmse_vol_pts"]:.2f} vol points, vol of vol
{meta["heston"]["xi"]:.2f}); local vol is the SSVI surface itself. Each path simulator is
checked against its own vanilla prices (static replication of a one-date note) and reduces to
Black-Scholes in the limit (tests).

{fig}

{table}

- The fair coupon is {100 * fair[hi]:.2f}% a month under {hi} and {100 * fair[lo]:.2f}% under
  {lo}: on the same market, the model alone moves it by {100 * (fair[hi] - fair[lo]):.2f} points
  a month, {100 * MONTHS * (fair[hi] - fair[lo]):.1f} points of notional if all {MONTHS} coupons
  are paid.
- At the Black-Scholes fair coupon the note is worth {order}. A lower price means the issuer
  can pay a higher coupon for the same note.
- Delta (Black-Scholes, per unit of the reference level): bump and reprice
  {d["bump"][0]:.3f} +- {d["bump"][1]:.3f}, likelihood ratio {d["likelihood_ratio"][0]:.3f}
  +- {d["likelihood_ratio"][1]:.3f}, pathwise {d["pathwise"][0]:.3f}: pathwise misses the jumps
  at the barriers.
"""


def run(root: Path) -> dict[str, Any]:
    res = run_all()
    plotting.save_light_dark(
        lambda t: _figure(res, t), root / "reports" / "figures" / "autocallable.png"
    )
    (root / "reports" / "autocallable.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(root / "README.md", "AUTOCALLABLE", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
