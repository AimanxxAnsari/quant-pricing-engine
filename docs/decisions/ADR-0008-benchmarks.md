# ADR-0008: How speed is measured and reported

- **Date:** 2026-11-29
- **Status:** accepted

## Context
The point of the C++ port (S6) is speed, so it must be measured fairly: the same jobs, correct
answers from every implementation, and numbers a reader can rerun.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Tools | Google Benchmark for C++ alone, plus a Python script timing pure Python, NumPy and C++ through the bindings (chosen, by the user) | Shows both the raw C++ cost and what a Python user actually gets | Two tools |
| Tools | pytest-benchmark only | One tool | No view of C++ without Python call overhead |
| Baseline | Pure Python loops, NumPy engines, C++ engines on the same jobs (chosen) | Separates "compiled" from "vectorised" | Pure Python is slow to run for large jobs (Longstaff-Schwartz not run) |
| Correctness | Each run checks every implementation agrees (chosen) | A fast wrong answer cannot win | |
| Reporting | Generated README table naming machine, compiler, build type, date and load average; ratios emphasised; never asserted in tests (chosen) | Honest about variation | Numbers change between machines |

## Decision
- `benchmarks/cpp_bench.cpp` (Google Benchmark 1.10.0, fetched with a pinned SHA-256; `make
  cpp-bench` writes `build/bench/cpp_bench.json`, kept out of git because it records the host
  name; only the fitted exponents go into `reports/speed.json`), with fitted O(N^2) complexity for the tree and the
  PDE.
- `studies/speed_study.py` (`make speed`): best of five runs (pure Python: one), agreement check,
  diagnostics for where Monte Carlo time goes, complexity exponents fitted from the Google
  Benchmark output, and the README block. A quick-size run is tested in CI.

## Consequences (measured on an Apple M2 Pro, 2026-11-29)
- C++ wins big where NumPy cannot vectorise: the tree (about 30x) and Crank-Nicolson (4 to 5x).
- Monte Carlo is about even: the C++ draws normals by inverting the CDF (about 11 ns each, chosen
  so gcc and clang give the same numbers) against NumPy's ziggurat (about 5 ns).
- 100,000 Black-Scholes prices: NumPy is faster (vectorised log and normal CDF). Measure, then
  optimise: hoisting the strike-independent work out of the C++ batch loop took it from 5.1 ms to
  2.9 ms, still behind NumPy's 1.9 ms. Reported as measured.
- Next optimisation if speed mattered: a ziggurat sampler in C++ (it would change the random
  stream, so Monte Carlo results would change within their noise).
