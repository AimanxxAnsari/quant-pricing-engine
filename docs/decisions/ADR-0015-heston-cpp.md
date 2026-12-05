# ADR-0015: Heston COS in C++

- **Date:** 2026-11-29
- **Status:** accepted

## Context
In the S3 brainstorm the user chose to port the Heston COS pricer to C++ now, with tests and a
speed row. It is the inner step of Heston calibration (ADR-0011).

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Algorithm | Same as Python: little-trap form with the small-xi rewrite, fourth-cumulant range, automatic number of terms (chosen) | Twin test to 1e-11; one design doc | Cumulants by finite differences in both |
| Algorithm | Fixed number of terms in C++ | Simpler, predictable cost | Would differ from Python and is wrong on slowly decaying cases (ADR-0011) |
| Complex arithmetic | std::complex<double> with a hand-written log1p (chosen) | Standard, readable | std::log1p has no complex overload |
| is_call input | std::span<const bool> (chosen) | Matches NumPy bool arrays without copies | std::vector<bool> is not contiguous: the benchmark uses std::make_unique<bool[]> |
| Calibration in C++ | Port the optimiser too | Faster end to end | Not asked for; SciPy's least squares stays, calling C++ prices would be the next step |

## Decision
`cpp/include/qpe/heston.hpp`, `cpp/src/heston.cpp`, GoogleTest `cpp/tests/test_heston.cpp`,
binding `heston_cos_prices`, Python `CppHestonCOSEngine`, a Google Benchmark case and a row in
the speed study. C++ gained `ConvergenceError`, translated to the Python class.

## Consequences
- C++ equals Python to 1e-11 and the Lewis references to 1e-8.
- 12 expiries x 60 strikes: 14 ms NumPy, 3.8 ms C++ (3.8x, Apple M2 Pro, 2026-11-29). Google
  Benchmark: 0.12 ms for 10 strikes, 0.41 ms for 60 on one 3-month expiry.
- The calibration still runs in Python; switching its pricer to C++ is a one-line change left
  for when calibration speed matters.
