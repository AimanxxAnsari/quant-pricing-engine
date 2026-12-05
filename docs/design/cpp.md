# C++ core

Decisions: [ADR-0007](../decisions/ADR-0007-cpp-core-and-bindings.md).

## Layout
| Path | Contents |
|---|---|
| `cpp/include/qpe/errors.hpp` | Exception family mirroring `quant_pricing.errors` |
| `cpp/include/qpe/analytic.hpp`, `cpp/src/analytic.cpp` | Black-Scholes, Black-76, Bachelier prices and Greeks |
| `cpp/include/qpe/random.hpp`, `cpp/src/random.cpp` | PCG64 (NumPy's algorithm), uniforms in (0, 1), inverse normal (AS 241) |
| `cpp/include/qpe/montecarlo.hpp`, `cpp/src/montecarlo.cpp` | European Monte Carlo on a forward: lognormal or normal, antithetic, control variate |
| `cpp/include/qpe/grids.hpp`, `cpp/src/grids.cpp` | CRR tree; theta-scheme PDE (Thomas algorithm, Rannacher start, projection for American) |
| `cpp/include/qpe/lsm.hpp`, `cpp/src/lsm.cpp` | Longstaff-Schwartz with a Householder-QR polynomial fit, fitting and pricing sets independent |
| `cpp/include/qpe/heston.hpp`, `cpp/src/heston.cpp` | Heston characteristic function (little-trap form, stable for small xi), cumulants, COS prices for many strikes (step 3g) |
| `cpp/tests/` | GoogleTest suite (textbook values, parity, the PDE identity, quantiles, generator moments, Monte Carlo against closed forms, errors) |
| `cpp/bindings/module.cpp` | pybind11 module `quant_pricing._cpp`, exception translation |
| `src/quant_pricing/_cpp.pyi` | Type stubs for the module |
| `src/quant_pricing/cpp.py` | `CppAnalyticEngine`, `CppMonteCarloEngine`, `CppBinomialEngine`, `CppPDEEngine`, `CppLongstaffSchwartzEngine`, `CppHestonCOSEngine` and `heston_cos_prices`: the C++ behind the Python engine interface |

## Build
- Python: `uv sync` builds the extension (scikit-build-core, Release, warnings as errors).
- C++ alone: `cmake -B build && cmake --build build && ctest --test-dir build`
  (add `-DQPE_SANITIZE=ON` for AddressSanitizer and UndefinedBehaviorSanitizer).

## Invariants
- Every C++ engine has a Python twin, and a test checks they agree: closed forms and Greeks to
  1e-12 relative on random inputs.
- The same inputs raise the same Python exception class whichever implementation is used.
- The normal CDF uses `erfc`, which keeps relative precision deep in the lower tail.
- PCG64 equals NumPy's PCG64 output for the same state; the inverse normal equals SciPy's to
  1e-14; Monte Carlo on the same normals equals the Python engine to 1e-12 (summation order).
- Tree equals Python to 1e-12, PDE to 1e-10 (different tridiagonal solvers), Longstaff-Schwartz
  on the same normals to 1e-9 (different least-squares solvers).
- Heston COS equals Python to 1e-11 (tested at 2 days, 3 months and 3 years, including xi =
  1e-4) and matches the Lewis-integral reference prices to 1e-8 in GoogleTest. Same range rule
  and same automatic number of terms, so both sum the same series.

## Benchmarks
`benchmarks/cpp_bench.cpp` (Google Benchmark, `make cpp-bench`) and `studies/speed_study.py`
(`make speed`), see [ADR-0008](../decisions/ADR-0008-benchmarks.md).
