# Monte Carlo

Decisions: [ADR-0004](../decisions/ADR-0004-monte-carlo-design.md). Notes:
[learning/monte-carlo.md](../learning/monte-carlo.md).

## Interfaces
| Function | What it does |
|---|---|
| `paths.normals(n, dim, seed, sobol=False)` | (n, dim) standard normals, PCG64 or scrambled Sobol |
| `paths.gbm_paths(model, expiry, steps, z, scheme)` | GBM paths, exact or Euler, on given normals |
| `montecarlo.terminal(model, expiry, z)` | exact price at expiry for Black-Scholes, Black-76, Bachelier |
| `MonteCarloEngine(...).estimate(option, model)` | `Estimate(value, std_error)` for a European option |
| `MonteCarloEngine(...).greeks(option, model)` | pathwise and likelihood-ratio Greeks with standard errors (Black-Scholes) |

## Invariants
- Same seed, same answer. Different seeds give different answers.
- The standard error comes from independent units, so it is valid under every combination of
  antithetic, control variate and Sobol.
- American options are refused (`UnsupportedProductError`); Longstaff-Schwartz comes in step 4.

## Test plan
`tests/test_montecarlo.py`: unbiased within 4 standard errors for 3 models x 5 sampling variants
x calls and puts; standard error halves when N quadruples; each variance reduction lowers the
error; Greeks within 4.5 standard errors of analytic, pathwise less noisy than likelihood ratio;
exact paths match the lognormal mean; Euler weak order 1 and strong order 1/2.
`tests/test_reporting_and_studies.py` reruns the README study and compares it with the committed
numbers.
