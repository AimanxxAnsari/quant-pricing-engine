"""The README's headline table, built only from the committed study results (no recomputing):

    uv run python -m quant_pricing.studies.headline

Run it after the studies (``make report`` does), so the summary can never disagree with the
sections below it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quant_pricing.reporting import inject_file, md_table


def _load(root: Path, name: str) -> dict[str, Any]:
    out: dict[str, Any] = json.loads((root / "reports" / f"{name}.json").read_text())
    return out


def headline_block(root: Path) -> str:
    mc, num, hedge = _load(root, "montecarlo"), _load(root, "numerics"), _load(root, "hedging")
    a, c = num["american"], num["convergence"]
    lsm, lsm_se = a["lsm"]
    fair = next(iter(hedge["cases"].values()))
    dk = fair["std"][-1] / hedge["derman_kamal"][-1]
    worst_greek = max(
        abs(v[m][0] - v["analytic"]) / v[m][1]
        for v in mc["greeks"].values()
        for m in ("pathwise", "likelihood ratio")
        if m in v
    )
    slopes = mc["convergence"]["slope"]
    rows = [
        [
            "American put (Longstaff-Schwartz 2001, S = 36, K = 40)",
            "tree, Crank-Nicolson, Longstaff-Schwartz",
            f"{a['tree']:.4f}, {a['crank-nicolson']:.4f}, {lsm:.4f} ± {lsm_se:.4f}",
        ],
        [
            "Crank-Nicolson convergence",
            "theory: order 2",
            f"slope {c['slope']['crank-nicolson']:.2f}",
        ],
        [
            "Monte Carlo error",
            "theory: slope -0.5; Sobol near -1",
            f"{slopes['plain']:.2f}; Sobol {slopes['Sobol (randomised)']:.2f}",
        ],
        [
            "Euler scheme",
            "theory: strong 0.5, weak 1",
            f"{mc['euler']['strong_order']:.2f}, {mc['euler']['weak_order']:.2f}",
        ],
        [
            "Monte Carlo Greeks vs analytic",
            "pathwise and likelihood ratio",
            f"largest gap {worst_greek:.1f} standard errors",
        ],
        [
            "Delta-hedging error at fair vol",
            "Derman-Kamal sqrt(pi/4) sigma vega / sqrt(N)",
            f"{dk:.2f}x the formula at {hedge['steps'][-1]:,} rebalances",
        ],
    ]
    speed_path = root / "reports" / "speed.json"
    if speed_path.exists():
        sp = json.loads(speed_path.read_text())
        by_job = {r["job"]: r for r in sp["rows"]}
        tree = next(r for j, r in by_job.items() if "binomial tree" in j)
        cn = next(r for j, r in by_job.items() if "Crank-Nicolson" in j)
        mc = next(r for j, r in by_job.items() if j.startswith("Monte Carlo"))
        hes = next((r for j, r in by_job.items() if j.startswith("Heston")), None)
        hes_text = "" if hes is None else f", Heston COS {hes['NumPy'] / hes['C++']:.1f}x"
        rows.append(
            [
                f"C++ against NumPy ({sp['machine']['cpu']})",
                "same answers, timed on the same jobs",
                f"tree {tree['NumPy'] / tree['C++']:.0f}x, Crank-Nicolson "
                f"{cn['NumPy'] / cn['C++']:.1f}x, Monte Carlo {mc['NumPy'] / mc['C++']:.1f}x"
                + hes_text,
            ]
        )
    rows += _surface_rows(root)
    rows += _rates_rows(root)
    rows += _exotics_rows(root)
    rows += _xva_rows(root)
    rows += _ml_rows(root)
    return md_table(["check", "methods or theory", "result"], rows)


def _surface_rows(root: Path) -> list[list[str]]:
    """S3 rows: synthetic checks."""
    svi, hes, lv = _load(root, "svi"), _load(root, "heston"), _load(root, "local_vol")
    v = svi["vogt"]
    trap = next(r for r in hes["trap"] if r["original"] is None
                or abs(r["original"] - r["little_trap"]) > 1e-6)  # fmt: skip
    worst_cos = max(r["max_error_adaptive"] for r in hes["cos_vs_lewis"].values())
    finest = lv["repricing"][-1]
    rows = [
        [
            "Static arbitrage in SVI (Vogt's smile)",
            "Gatheral-Jacquier g(k) >= 0",
            f"min g {v['min_g']:.3f}; arbitrage-free refit moves it {v['free_rmse_vol_pts']:.2f}"
            " vol pts",
        ],
        [
            "Heston COS vs Lewis integral; the little trap",
            "two pricers, one characteristic function",
            f"largest gap {worst_cos:.0e}; original formula {trap['original']:.2f} vs"
            f" {trap['little_trap']:.2f} at {trap['expiry']:g} years",
        ],
        [
            "Local vol repriced by the forward Dupire PDE",
            "must give the SSVI surface back",
            f"within {100 * max(finest['max_error']):.3f} vol pts on {finest['points']:,} points",
        ],
    ]
    return rows


def _rates_rows(root: Path) -> list[list[str]]:
    """S4 rows from the rates studies (live data: each row states its date)."""
    rows: list[list[str]] = []
    names = {"log-linear discount": "log-linear", "monotone convex": "monotone convex",
             "linear zero": "linear zero", "cubic zero": "cubic"}  # fmt: skip
    path = root / "reports" / "rates_boe.json"
    if path.exists():
        d = json.loads(path.read_text())
        best = min(d["summary"].items(), key=lambda kv: kv[1]["worst_zero_max_bp"])
        worst = max(d["summary"].items(), key=lambda kv: kv[1]["worst_zero_max_bp"])
        rows.append([
            f"SONIA curve rebuilt from 20 swaps vs the Bank of England's ({d['days']} days to"
            f" {d['latest']['date']})",
            "four interpolations, every swap repriced",
            f"worst zero-rate gap {best[1]['worst_zero_max_bp']:.2f} bp ({names[best[0]]}) to"
            f" {worst[1]['worst_zero_max_bp']:.2f} bp ({names[worst[0]]})",
        ])  # fmt: skip
    path = root / "reports" / "rates_risk.json"
    if path.exists():
        d = json.loads(path.read_text())
        tr = d["Treasury"]["methods"]
        rates = [m["13Y STRIP"]["rate"] for m in tr.values()]
        kink = max(m["13Y receiver"]["asymmetry_share"] for m in d["SONIA"]["methods"].values())
        rows.append([
            f"Off-pillar prices and risk (Treasury and SONIA, {d['Treasury']['date']})",
            "1 bp quote bumps, curve rebuilt",
            f"13Y STRIP zero rate spans {1e4 * (max(rates) - min(rates)):.1f} bp across methods;"
            f" monotone convex up/down deltas up to {100 * kink:.0f}% of DV01 apart (kinks)",
        ])  # fmt: skip
    path = root / "reports" / "rates_hull_white.json"
    if path.exists():
        d = json.loads(path.read_text())
        node = [t["rel_err_node"] * t["steps"] for t in d["tree"]]
        z = max(abs(x["mc"] - x["jamshidian"]) / x["se"] for x in d["mc"])
        rows.append([
            f"Hull-White: Jamshidian vs tree vs Monte Carlo (SONIA, {d['date']})",
            "same swaptions and bond options, three methods",
            f"tree first order (error x steps {min(node):+.2f} to {max(node):+.2f}); Monte Carlo"
            f" within {z:.2f} se; fit to flat 90 bp: {1e4 * min(d['grid'].values()):.0f} to"
            f" {1e4 * max(d['grid'].values()):.0f} bp off the calibration set",
        ])  # fmt: skip
    return rows


def _exotics_rows(root: Path) -> list[list[str]]:
    """S5 exotics: synthetic barriers, Asians and the autocallable."""
    bar, asi = _load(root, "barriers"), _load(root, "asians")
    m = bar["methods"].values()
    pde = max(abs(r["pde"] - r["closed_form"]) for r in m)
    mc = max(abs(r["mc_bridge"] - r["closed_form"]) / r["mc_bridge_se"] for r in m)
    bias = max(100 * (1 - d["continuous"] / r["mc"])
               for d in bar["monitoring"].values() for r in d["rows"])  # fmt: skip
    ratios = [r["ratio"] for rows in asi["control_variate"].values() for r in rows]
    levy = max(abs(r["levy"] / r["mc"] - 1) for rows in asi["levy"].values() for r in rows)
    rows = [
        [
            "Barrier options: Reiner-Rubinstein vs Crank-Nicolson vs bridge Monte Carlo",
            "three methods, continuous monitoring",
            f"PDE within {pde:.0e}; Monte Carlo within {mc:.1f} se; treating 4 dates a year as"
            f" continuous undervalues a knock-out by up to {bias:.0f}%",
        ],
        [
            "Asian calls: geometric control variate and Levy's approximation",
            "Kemna-Vorst exact geometric price as the control",
            f"variance cut {min(ratios):,.0f}x to {max(ratios):,.0f}x; Levy off by up to"
            f" {100 * levy:.1f}%",
        ],
    ]
    path = root / "reports" / "autocallable.json"
    if path.exists():
        d = json.loads(path.read_text())
        fair = {k: v["fair_coupon"] for k, v in d["models"].items()}
        lo, hi = min(fair, key=fair.__getitem__), max(fair, key=fair.__getitem__)
        rows.append([
            "Autocallable on one synthetic surface",
            "Black-Scholes, Heston, local vol; same market",
            f"fair monthly coupon {100 * fair[lo]:.2f}% ({lo}) to {100 * fair[hi]:.2f}% ({hi})",
        ])  # fmt: skip
    return rows


def _xva_rows(root: Path) -> list[list[str]]:
    """S5 counterparty rows (SONIA curve: live data, each row states its date)."""
    rows: list[list[str]] = []
    path = root / "reports" / "exposure.json"
    if path.exists():
        d = json.loads(path.read_text())
        z = max(abs(c["mc"] - c["jamshidian"]) / c["se"] for c in d["checks"])
        rows.append([
            f"Swap exposure under Hull-White (SONIA, {d['meta']['date']})",
            "discounted EE at each reset = Jamshidian swaption",
            f"Monte Carlo within {z:.1f} se at {len(d['checks'])} resets",
        ])  # fmt: skip
    path = root / "reports" / "cva.json"
    if path.exists():
        d = json.loads(path.read_text())
        rc, net = d["reset_check"], d["netted"][0]
        gross = sum(v for v, _ in d["standalone"].values())
        csa = d["csa"]["2 weeks"]["0"]
        saving = 100 * (1 - net / gross)
        rows.append([
            f"CVA with netting and collateral (SONIA, {d['meta']['date']}, synthetic credit)",
            "Monte Carlo vs semi-analytic from swaptions",
            f"{rc['mc']:,.0f} vs {rc['semi_analytic']:,.0f}; netting -{saving:.0f}%;"
            f" zero threshold, 2-week margin period: {100 * csa / net:.0f}% of uncollateralised",
        ])  # fmt: skip
    return rows


def _ml_rows(root: Path) -> list[list[str]]:
    """S7 rows (all synthetic)."""
    rows: list[list[str]] = []
    path = root / "reports" / "ml_black_scholes.json"
    if path.exists():
        n = json.loads(path.read_text())["nets"]
        sp, re = n["softplus"]["inside"], n["relu"]["inside"]
        rows.append([
            "A network learns Black-Scholes (autodiff Greeks)",
            "softplus and ReLU, exact prices on a training box",
            f"price error {1e4 * sp['price_mean']:.1f} bp of spot; ReLU gamma error"
            f" {re['gamma_mean'] / sp['gamma_mean']:.0f}x softplus's",
        ])  # fmt: skip
    path = root / "reports" / "ml_differential.json"
    if path.exists():
        e = json.loads(path.read_text())["errors"]
        plain, diff = e["payoffs only"], e["payoffs and derivatives"]
        small, large = min(plain, key=int), max(plain, key=int)
        rows.append([
            "Differential ML (Huge and Savine) on one path per sample",
            "payoffs alone vs payoffs and pathwise derivatives",
            f"delta error {plain[small]['delta'] / diff[small]['delta']:.1f}x lower at"
            f" {int(small):,} samples, {plain[large]['delta'] / diff[large]['delta']:.1f}x at"
            f" {int(large):,}",
        ])  # fmt: skip
    path = root / "reports" / "ml_heston.json"
    if path.exists():
        h = json.loads(path.read_text())
        rows.append([
            "Heston surrogate: parameters to an 88-point vol grid",
            "trained on the C++ COS pricer; unseen parameter sets",
            f"median {h['rmse']['median']:.3f} vol pts, 99th percentile {h['rmse']['p99']:.2f}",
        ])  # fmt: skip
    path = root / "reports" / "ml_calibration.json"
    if path.exists():
        c = json.loads(path.read_text())
        syn = f"{c['synthetic']['surrogate']['surface_median']:.3f} vol pts at the fit"
        rows.append(["Heston calibrated through the surrogate",
                     "surrogate vs direct COS, scored with COS on unseen parameter sets",
                     f"surrogate {syn}"])  # fmt: skip
    return rows


def run(root: Path) -> None:
    inject_file(root / "README.md", "HEADLINE", headline_block(root))


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
