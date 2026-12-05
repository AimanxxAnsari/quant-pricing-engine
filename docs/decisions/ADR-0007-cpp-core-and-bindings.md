# ADR-0007: The C++ core, its build and its Python bindings

- **Date:** 2026-11-29
- **Status:** accepted (all engines ported; benchmarks next)

## Context
Plan S6: port the pricing core to C++, match the Python reference, and benchmark Python against
NumPy against C++. The Python code stays the readable reference; the C++ must agree with it.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Python build | scikit-build-core + pybind11 (chosen) | pybind's own current template; works with uv; one CMake file for wheel and tests | The build is no longer pure Python (needs a C++ compiler) |
| Python build | setuptools with pybind11 helpers | Familiar | The older, harder-to-maintain route per pybind11's docs |
| Bindings | pybind11 (chosen, by the user) | Widely known, many examples | Heavier than nanobind |
| Tests | GoogleTest, fetched by CMake with a pinned SHA-256 (chosen) | Industry standard; pairs with Google Benchmark | A download at configure time |
| Tests | Catch2 | Lighter | Less common in bank C++ |
| Random numbers | Own PCG64 and inverse normal (7b), bindings also accept NumPy normals | Same stream on gcc and clang; exact checks against Python on shared inputs | More code |
| Random numbers | std::normal_distribution | Standard | Implementation-defined: gcc and clang differ |
| Scope | Closed forms and Greeks, Monte Carlo, Crank-Nicolson, tree, Longstaff-Schwartz (chosen, by the user) | Every engine has a C++ twin | About 50% more work than the plan's core |

## Decision
- C++20 in `cpp/` (`include/qpe`, `src`, `tests`, `bindings`), one root `CMakeLists.txt`:
  standalone `cmake -B build && cmake --build build && ctest --test-dir build`, or built into
  `quant_pricing._cpp` by scikit-build-core during `uv sync` (uv rebuilds when C++ changes).
- Warnings: `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, errors in CI and in the wheel
  build. `QPE_SANITIZE=ON` adds AddressSanitizer and UndefinedBehaviorSanitizer.
- C++ exceptions mirror `quant_pricing.errors`; the bindings translate each into its Python
  class. `_cpp.pyi` types the module for strict mypy.
- Python wrappers (`quant_pricing.cpp`) give each C++ engine the same interface as its Python
  twin, and tests check they agree (closed forms to 1e-12).
- clang-format (Google style, 100 columns) in pre-commit and CI.

## Consequences
- Found while setting up: scikit-build-core sets `SKBUILD` to "2", which CMake's `option()` reads
  as OFF, so the first build silently skipped the extension; the default is now mapped
  explicitly.
- CI: the Python jobs build the extension with gcc; a separate C++ job runs GoogleTest under gcc,
  clang, and clang with sanitizers.
- Monte Carlo (7b): the C++ PCG64 reproduces NumPy's PCG64 raw output bit for bit from the same
  state (tested on 1,000 outputs); the inverse normal (Wichura's AS 241) matches SciPy's ndtri to
  1e-14 relative. On the same normals, C++ and Python Monte Carlo agree to 1e-12 relative, not
  bit for bit: NumPy sums pairwise and the C++ loop sums in order. The brainstorm promised bit
  for bit; this is the honest version. The C++ engine's own seeding (SplitMix64 into PCG64) is not
  NumPy's SeedSequence, so the two engines with the same seed give different paths.
- Tree, PDE and Longstaff-Schwartz (7c) follow their Python twins step by step. The tree matches
  to 1e-12; the PDE to 1e-10 (the C++ uses the Thomas algorithm, NumPy LAPACK's banded solver);
  Longstaff-Schwartz on the same normals to 1e-9 (Householder QR in C++, NumPy's lstsq in Python).
  Thomas without pivoting is safe here because the implicit matrices are diagonally dominant.
