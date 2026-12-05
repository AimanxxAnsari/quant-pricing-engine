# ADR-0001: Tooling, layout and build order

- **Date:** 2026-11-28
- **Status:** accepted

## Context
This repo covers derivatives pricing and numerical methods (plan Track S: S1, S2, then the C++
library S6). It needs to be reproducible from a clean clone, checked strictly, and laid out so
a C++ core can be added later without moving the Python code.

## Options considered
| Option | For | Against |
|---|---|---|
| Python reference first, then port the core to C++ (chosen) | The Python results become the C++ tests' known answers; methods are easier to explore in Python | The C++ arrives later |
| C++ core from day one | Strong C++ signal early | Nothing independent to check it against; slower to explore |
| Each method in Python then C++ at once | Each method fresh when ported | Build tooling needed on day one |
| Bindings: pybind11 (chosen) | The long-standing standard, many examples, widely known | Heavier builds than nanobind |
| Bindings: nanobind | Smaller binaries, faster compiles | Fewer examples |

## Decision
- uv with a src layout, package `quant_pricing`, built with `uv_build` until the C++ step,
  when the build backend moves to scikit-build-core with pybind11 (a later ADR).
- numpy and scipy for the maths, matplotlib with the shared `plotting.py` style for charts.
- mypy strict on the whole package (it is all pricing maths); ruff for lint and format;
  pre-commit runs hygiene, ruff and mypy; CI on Python 3.12 and 3.13.
- Every method gets a known-answer test: put-call parity, agreement between methods, published
  reference values, and convergence rates matching theory.

## Consequences
- The C++ step will change the build backend and add a C++ CI job (gcc and clang, sanitizers).
- Pricing code depends on numpy and scipy only.
