# Trees, PDEs and American options

Decisions: [ADR-0005](../decisions/ADR-0005-trees-pde-american.md). Notes:
[learning/numerical-methods.md](../learning/numerical-methods.md).

## Interfaces
| Engine | Settings | Prices |
|---|---|---|
| `BinomialEngine` | `steps` | European and American; `exercise_boundary()` for American puts |
| `PDEEngine` | `scheme` (explicit, implicit, crank-nicolson), `space_steps`, `time_steps`, `width`, `rannacher_steps` | European and American |
| `LongstaffSchwartzEngine` | `n_paths`, `steps` (exercise dates), `degree`, `seed` | American (Bermudan on `steps` dates) and European; `estimate()` gives a standard error |

`trees.as_spot_model` maps Black-76 to Black-Scholes on the futures price with q = r.

## Data flow (PDE)
payoff on the grid at tau = 0 -> theta-scheme step (tridiagonal solve with `solve_banded`) ->
Dirichlet boundaries from the asymptotes -> floor at the exercise value if American -> repeat
-> cubic interpolation at today's spot.

## Invariants and edge cases
- Expiry 0: the intrinsic value. Volatility 0: refused (the grid and tree degenerate).
- American call without dividends equals the European call; with a large dividend it is worth
  more.
- American put >= European put and >= intrinsic; deep in the money it equals intrinsic.
- Explicit scheme: refused if sigma^2 dt / dx^2 > 1.

## Test plan
`tests/test_trees_pde_lsm.py`: European prices against closed forms (4 engines x 2 models x
calls and puts x 3 strikes), American agreement across tree, PDE and Longstaff-Schwartz,
American call without dividends, bounds, Crank-Nicolson error ratio 4 and implicit time ratio 2,
the Rannacher start, the tree's slope, the exercise boundary's shape, Longstaff-Schwartz
reproducibility, bad inputs. The README study is re-run in `tests/test_reporting_and_studies.py`.
