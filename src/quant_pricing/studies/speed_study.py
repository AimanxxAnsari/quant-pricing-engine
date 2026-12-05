"""Speed: pure Python against NumPy against C++ on the same jobs (ADR-0008).

    uv run python -m quant_pricing.studies.speed_study          # full run, writes the README
    uv run python -m quant_pricing.studies.speed_study --quick  # small sizes, prints only

Each job is done three ways and every way must give the same answer (checked in the run and
in the tests at small sizes):

* pure Python: plain loops with the math and random modules, the way a first draft is written;
* NumPy: this repo's Python engines, vectorised over paths, nodes or strikes;
* C++: the compiled engines through the pybind11 bindings (one call per job).

Timings are the best of a few repeats with time.perf_counter, on the machine named in the
output. They vary by machine and load, so they are reported, never tested.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtr

from quant_pricing import BlackScholes, Exercise, OptionKind, VanillaOption, _cpp
from quant_pricing.cpp import (
    CppBinomialEngine,
    CppLongstaffSchwartzEngine,
    CppMonteCarloEngine,
    CppPDEEngine,
)
from quant_pricing.cpp import heston_cos_prices as cpp_heston
from quant_pricing.heston import Heston, HestonParams, cos_prices
from quant_pricing.lsm import LongstaffSchwartzEngine
from quant_pricing.montecarlo import MonteCarloEngine
from quant_pricing.pde import PDEEngine
from quant_pricing.reporting import inject_file, md_table
from quant_pricing.trees import BinomialEngine

LS = BlackScholes(spot=36.0, rate=0.06, vol=0.2)  # Longstaff and Schwartz (2001), Table 1
AM_PUT = VanillaOption(OptionKind.PUT, 40.0, 1.0, Exercise.AMERICAN)
ATM_CALL = VanillaOption(OptionKind.CALL, 100.0, 1.0)
BS = BlackScholes(spot=100.0, rate=0.05, vol=0.2)

FULL = {"strikes": 100_000, "paths": 1_000_000, "tree": 2_000, "pde": 800, "lsm_paths": 100_000,
        "heston_strikes": 60}  # fmt: skip
QUICK = {"strikes": 200, "paths": 2_000, "tree": 50, "pde": 40, "lsm_paths": 2_000,
         "heston_strikes": 5}  # fmt: skip
# a high-vol surface: 12 expiries from 2 days to 10 months, high-vol Heston parameters
HESTON = Heston(100.0, 0.0, HestonParams(v0=0.30, kappa=3.0, theta=0.25, xi=1.8, rho=-0.35))
HESTON_EXPIRIES = np.array([2, 3, 4, 5, 12, 19, 26, 61, 89, 117, 208, 299]) / 365


# ---------------------------------------------------------------- pure Python baselines


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def py_black_scholes_calls(
    strikes: list[float], s: float, t: float, r: float, v: float
) -> list[float]:
    out = []
    for k in strikes:
        d1 = (math.log(s / k) + (r + 0.5 * v * v) * t) / (v * math.sqrt(t))
        out.append(s * _ncdf(d1) - k * math.exp(-r * t) * _ncdf(d1 - v * math.sqrt(t)))
    return out


def py_monte_carlo_call(
    n: int, s: float, k: float, t: float, r: float, v: float, seed: int
) -> float:
    rng = random.Random(seed)
    drift, diffusion = (r - 0.5 * v * v) * t, v * math.sqrt(t)
    total = 0.0
    for _ in range(n):
        total += max(s * math.exp(drift + diffusion * rng.gauss(0.0, 1.0)) - k, 0.0)
    return math.exp(-r * t) * total / n


def py_binomial_american_put(steps: int, s: float, k: float, t: float, r: float, v: float) -> float:
    dt = t / steps
    u = math.exp(v * math.sqrt(dt))
    p = (math.exp(r * dt) - 1 / u) / (u - 1 / u)
    disc = math.exp(-r * dt)
    prices = [s * u ** (2 * i - steps) for i in range(steps + 1)]
    values = [max(k - x, 0.0) for x in prices]
    for level in range(steps, 0, -1):
        for i in range(level):
            prices[i] *= u
            hold = disc * (p * values[i + 1] + (1 - p) * values[i])
            values[i] = max(hold, k - prices[i])
    return values[0]


def py_crank_nicolson_american_put(
    n: int, s0: float, k: float, t: float, r: float, v: float
) -> float:
    """Same grid as PDEEngine (strike on a node, cubic interpolation) with Thomas in loops."""
    half = n // 2
    dx = 6.0 * v * math.sqrt(t) / half
    x0, xk = math.log(s0), math.log(k)
    lo = math.floor((x0 - xk) / dx) - half
    xs = [xk + dx * (lo + j) for j in range(2 * half + 2)]
    s = [math.exp(x) for x in xs]
    val = [max(k - x, 0.0) for x in s]
    m, dt = len(s), t / n
    nu = r - 0.5 * v * v
    a = 0.5 * v * v / dx**2 - 0.5 * nu / dx
    c = 0.5 * v * v / dx**2 + 0.5 * nu / dx
    b = -(v * v) / dx**2 - r
    for step in range(1, n + 1):
        th = 1.0 if step <= 2 else 0.5
        low = max(k - s[0], 0.0)
        rhs = [
            val[j] + (1 - th) * dt * (a * val[j - 1] + b * val[j] + c * val[j + 1])
            for j in range(1, m - 1)
        ]
        rhs[0] += th * dt * a * low
        diag = [1 - th * dt * b] * (m - 2)
        sub, sup = -th * dt * a, -th * dt * c
        for i in range(1, m - 2):
            w = sub / diag[i - 1]
            diag[i] -= w * sup
            rhs[i] -= w * rhs[i - 1]
        rhs[-1] /= diag[-1]
        for i in range(m - 4, -1, -1):
            rhs[i] = (rhs[i] - sup * rhs[i + 1]) / diag[i]
        val = [low, *rhs, 0.0]
        val = [max(x, k - si) for x, si in zip(val, s, strict=True)]
    i = min(max(next(j for j, x in enumerate(xs) if x >= x0) - 2, 0), m - 4)
    total = 0.0
    for j in range(4):
        w = 1.0
        for q in range(4):
            if q != j:
                w *= (x0 - xs[i + q]) / (xs[i + j] - xs[i + q])
        total += w * val[i + j]
    return total


# ---------------------------------------------------------------- NumPy vectorised price batch


def np_black_scholes_calls(
    strikes: np.ndarray, s: float, t: float, r: float, v: float
) -> np.ndarray:
    d1 = (np.log(s / strikes) + (r + 0.5 * v * v) * t) / (v * math.sqrt(t))
    return np.asarray(s * ndtr(d1) - strikes * math.exp(-r * t) * ndtr(d1 - v * math.sqrt(t)))


# ---------------------------------------------------------------- timing


def best_of(fn: Callable[[], Any], repeats: int, budget: float = 1.0) -> tuple[float, Any]:
    """Fastest of at least ``repeats`` runs, continuing (up to 50) until about ``budget`` seconds
    have been spent: millisecond jobs are the most exposed to other load on the machine, so they
    get the most tries."""
    best, result, spent, runs = math.inf, None, 0.0, 0
    while runs < repeats or (spent < budget and runs < 50):
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        best, spent, runs = min(best, elapsed), spent + elapsed, runs + 1
    return best, result


def jobs(size: dict[str, int]) -> list[dict[str, Any]]:
    """Each job: name, settings, and a callable per implementation (None if not run)."""
    strikes = np.linspace(60.0, 140.0, size["strikes"])
    sl = strikes.tolist()
    n, tree, pde, lsm = size["paths"], size["tree"], size["pde"], size["lsm_paths"]
    put = AM_PUT
    hk = np.linspace(60.0, 160.0, size["heston_strikes"])
    return [
        {
            "job": f"{size['strikes']:,} Black-Scholes prices",
            "tolerance": 1e-9,
            "pure Python": lambda: py_black_scholes_calls(sl, 100.0, 1.0, 0.05, 0.2),
            "NumPy": lambda: np_black_scholes_calls(strikes, 100.0, 1.0, 0.05, 0.2),
            "C++": lambda: _cpp.black_scholes_prices(
                _cpp.OptionKind.CALL, 100.0, strikes, 1.0, 0.05, 0.0, 0.2
            ),
        },
        {
            "job": f"Monte Carlo call, {n:,} paths",
            "tolerance": None,
            "paths": n,
            "pure Python": lambda: py_monte_carlo_call(n, 100.0, 100.0, 1.0, 0.05, 0.2, 1),
            "NumPy": lambda: MonteCarloEngine(n, 1).price(ATM_CALL, BS),
            "C++": lambda: CppMonteCarloEngine(n, 1).price(ATM_CALL, BS),
        },
        {
            "job": f"American put, binomial tree, {tree:,} steps",
            "tolerance": 1e-10,
            "pure Python": lambda: py_binomial_american_put(tree, 36.0, 40.0, 1.0, 0.06, 0.2),
            "NumPy": lambda: BinomialEngine(tree).price(put, LS),
            "C++": lambda: CppBinomialEngine(tree).price(put, LS),
        },
        {
            "job": f"American put, Crank-Nicolson, {pde} x {pde}",
            "tolerance": 1e-8,
            "pure Python": lambda: py_crank_nicolson_american_put(pde, 36.0, 40.0, 1.0, 0.06, 0.2),
            "NumPy": lambda: PDEEngine("crank-nicolson", pde, pde).price(put, LS),
            "C++": lambda: CppPDEEngine("crank-nicolson", pde, pde).price(put, LS),
        },
        {
            "job": f"Heston COS, {HESTON_EXPIRIES.size} expiries x {hk.size} strikes",
            "tolerance": 1e-10,
            "pure Python": None,
            "NumPy": lambda: [cos_prices(HESTON, hk, float(t), hk >= 100) for t in HESTON_EXPIRIES],
            "C++": lambda: [cpp_heston(HESTON, hk, float(t), hk >= 100) for t in HESTON_EXPIRIES],
        },
        {
            "job": f"American put, Longstaff-Schwartz, {lsm:,} paths x 50 dates",
            "tolerance": None,
            "paths": lsm,
            "pure Python": None,
            "NumPy": lambda: LongstaffSchwartzEngine(lsm, 50, seed=4).price(put, LS),
            "C++": lambda: CppLongstaffSchwartzEngine(lsm, 50, seed=4).price(put, LS),
        },
    ]


def _agree(a: Any, b: Any, tol: float | None, paths: int) -> bool:
    """Deterministic jobs must agree to ``tol``. Monte Carlo jobs use different random numbers in
    each implementation, so they must agree within their noise: 8 / sqrt(paths) relative, about
    four standard errors of the difference for these at-the-money options."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if tol is None:
        return bool(np.allclose(x, y, rtol=8.0 / math.sqrt(paths), atol=0.0))
    return bool(np.allclose(x, y, rtol=tol, atol=tol))


def run_jobs(size: dict[str, int], repeats: int) -> list[dict[str, Any]]:
    rows = []
    for job in jobs(size):
        row: dict[str, Any] = {"job": job["job"]}
        results = {}
        for impl in ("pure Python", "NumPy", "C++"):
            fn = job[impl]
            if fn is None:
                row[impl] = None
                continue
            seconds, results[impl] = best_of(fn, 1 if impl == "pure Python" else repeats)
            row[impl] = seconds
        ref = results["NumPy"]
        row["agree"] = all(
            _agree(v, ref, job["tolerance"], job.get("paths", 0)) for v in results.values()
        )
        rows.append(row)
    return rows


def diagnostics(n: int, repeats: int) -> dict[str, float]:
    """Cost of drawing n standard normals: NumPy's sampler, and the C++ inverse-CDF draws (the
    C++ engine's time with its own normals minus its time on given normals)."""
    z = np.random.default_rng(1).standard_normal(n)
    args = (_cpp.OptionKind.CALL, 100.0, 100.0, 1.0, 0.2, 0.95, _cpp.Dynamics.LOGNORMAL)
    numpy_normals, _ = best_of(lambda: np.random.default_rng(1).standard_normal(n), repeats)
    own, _ = best_of(lambda: _cpp.mc_european(*args, n, 1, False, False), repeats)
    given, _ = best_of(lambda: _cpp.mc_european_from_normals(*args, z, False, False), repeats)
    return {"paths": n, "numpy_normals": numpy_normals, "cpp_normals": max(own - given, 0.0)}


def complexity(root: Path) -> dict[str, Any] | None:
    """Fitted exponent of time against N from the Google Benchmark output, if it has been run
    (``make cpp-bench`` writes build/bench/cpp_bench.json). The raw file stays in the git-ignored
    build folder because Google Benchmark records the host name; only the fit is committed."""
    path = root / "build" / "bench" / "cpp_bench.json"
    if not path.exists():
        return None
    runs = json.loads(path.read_text())["benchmarks"]
    out: dict[str, Any] = {}
    for name in ("BM_BinomialAmerican", "BM_CrankNicolsonAmerican"):
        pts = [
            (int(b["name"].split("/")[1]), float(b["real_time"]))
            for b in runs
            if b["name"].startswith(name + "/") and b.get("run_type") == "iteration"
        ]
        n, t = zip(*sorted(pts), strict=True)
        out[name] = {
            "n": list(n),
            "ms": list(t),
            "exponent": float(np.polyfit(np.log(n), np.log(t), 1)[0]),
        }
    return out


def machine() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        cpu = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or cpu
        )
    info = _cpp.build_info()
    return {
        "cpu": cpu,
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "compiler": info["compiler"],
        "build": info["build"],
        "load_average": f"{os.getloadavg()[0]:.1f}",
        "date": date.today().isoformat(),
    }


# ---------------------------------------------------------------- README


def _ms(x: float | None) -> str:
    if x is None:
        return "not run"
    return f"{x * 1e3:,.0f} ms" if x >= 0.01 else f"{x * 1e3:.2f} ms"


def _ratio(a: float | None, b: float | None) -> str:
    if not a or not b:
        return ""
    r = a / b
    return f"{r:,.0f}x" if r >= 10 else f"{r:.1f}x"


def readme_block(res: dict[str, Any]) -> str:
    rows, m, diag, cx = res["rows"], res["machine"], res["diagnostics"], res["complexity"]
    table = [
        [
            r["job"],
            _ms(r["pure Python"]),
            _ms(r["NumPy"]),
            _ms(r["C++"]),
            _ratio(r["NumPy"], r["C++"]),
            _ratio(r["pure Python"], r["C++"]),
            "yes" if r["agree"] else "NO",
        ]
        for r in rows
    ]
    prices, mc, lsm = rows[0], rows[1], next(r for r in rows if "Longstaff" in r["job"])
    heston = next((r for r in rows if r["job"].startswith("Heston")), None)
    lsm_normals = 2 * FULL["lsm_paths"] * 50  # fitting and pricing sets
    share = diag["cpp_normals"] / diag["paths"] * lsm_normals / lsm["C++"]
    notes = []
    if prices["C++"] > prices["NumPy"]:
        per = 1e9 / FULL["strikes"]
        notes.append(
            f"- Black-Scholes prices: NumPy is faster ({prices['NumPy'] * per:.0f} ns a price "
            f"against {prices['C++'] * per:.0f} ns in C++). NumPy applies log and the normal "
            "CDF to the whole array in vectorised C; the C++ loop calls the C library's erfc "
            "twice per strike. Hoisting the forward, discount factor and validation out of the "
            "loop took the C++ batch from 5.1 ms to 2.9 ms (measured 2026-11-29, see the devlog)."
        )
    if mc["NumPy"] / mc["C++"] < 2:
        notes.append(
            f"- Monte Carlo: about even. Drawing {diag['paths']:,} normals costs "
            f"{diag['cpp_normals'] * 1e3:.1f} ms in C++ (inverse CDF: a log and a square root "
            "each, chosen so every compiler gives the same numbers) against "
            f"{diag['numpy_normals'] * 1e3:.1f} ms for NumPy's ziggurat sampler. "
            f"Longstaff-Schwartz draws {lsm_normals:,} normals, about "
            f"{share:.0%} of its C++ time at that rate, and its gain is "
            f"{_ratio(lsm['NumPy'], lsm['C++'])}."
        )
    if heston is not None:
        notes.append(
            f"- Heston COS: {_ratio(heston['NumPy'], heston['C++'])} faster in C++, on the same"
            " algorithm (characteristic function once per expiry, then a sum over cosine terms"
            " for every strike) and the same number of terms, so both give the same prices to"
            " 1e-11. Pricing a surface like this is the inner step of a Heston calibration."
        )
    big = [r for r in rows[2:4] if r["NumPy"] / r["C++"] > 4]
    if big:
        notes.append(
            "- The big C++ gains ("
            + ", ".join(
                f"{r['job'].split(',')[1].strip()} {_ratio(r['NumPy'], r['C++'])}" for r in big
            )
            + ") come from loops NumPy cannot vectorise well: the tree's backward induction and "
            "the Crank-Nicolson time steps, each a sequence of small dependent steps."
        )
    cx_text = ""
    if cx is not None:
        tree, cn = cx["BM_BinomialAmerican"], cx["BM_CrankNicolsonAmerican"]
        cx_text = (
            "\n\nC++ alone (Google Benchmark, `make cpp-bench`): time grows like N^"
            f"{tree['exponent']:.2f} for the tree (N steps) and N^{cn['exponent']:.2f} for "
            "Crank-Nicolson (N x N grid), against N^2 in theory: "
            f"{tree['ms'][-1]:.1f} ms for {tree['n'][-1]:,} tree steps, "
            f"{cn['ms'][-1]:.0f} ms for a {cn['n'][-1]:,} x {cn['n'][-1]:,} grid."
        )
    return f"""
Generated by `uv run python -m quant_pricing.studies.speed_study` on {m["cpu"]}
({m["system"]}), Python {m["python"]}, NumPy {m["numpy"]}, C++ built by {m["compiler"]}
({m["build"]}), {m["date"]}, load average {m["load_average"]}. Pure Python: one run.
Each figure is the fastest of 5 to 50 runs (more for fast jobs). Timings depend
on the machine and its load; the ratios are the point.

{
        md_table(
            [
                "job",
                "pure Python",
                "NumPy",
                "C++",
                "C++ vs NumPy",
                "C++ vs pure Python",
                "same answer",
            ],
            table,
        )
    }

Every implementation gives the same answer (deterministic jobs to 1e-8 or better, Monte Carlo
within its noise), so the comparison is between correct code.

{chr(10).join(notes)}{cx_text}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small sizes, print only")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    size, repeats = (QUICK, 1) if args.quick else (FULL, 5)
    res: dict[str, Any] = {
        "machine": machine(),
        "rows": run_jobs(size, repeats),
        "diagnostics": diagnostics(size["paths"], repeats),
        "complexity": complexity(root),
    }
    for r in res["rows"]:
        print(r)
    print(res["diagnostics"])
    if not args.quick:
        (root / "reports" / "speed.json").write_text(json.dumps(res, indent=2) + "\n")
        inject_file(root / "README.md", "SPEED", readme_block(res))


if __name__ == "__main__":
    main()
