# ADR-0005: Trees, PDE schemes and American exercise

- **Date:** 2026-11-29
- **Status:** accepted

## Context
Step 4 (plan S2) adds the grid methods and American options. Done means: tree, PDE and
Longstaff-Schwartz agree on the American put, and convergence rates match theory (Crank-Nicolson
second order).

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Tree | Cox-Ross-Rubinstein (chosen) | The textbook tree; simple to derive | Oscillating error; Leisen-Reimer converges faster |
| PDE variable | x = ln S, uniform grid (chosen) | Constant coefficients; even resolution in returns | Spot generally off the grid |
| Grid placement | Strike on a node, cubic interpolation at the spot (chosen) | Clean second-order convergence | Interpolation step |
| Grid placement | Spot on a node | No interpolation | Error ratios jumped between 0.6 and 20 as the kink moved between nodes (measured) |
| Time stepping | theta-scheme with explicit, implicit, Crank-Nicolson (chosen); Rannacher start of two implicit steps | One solver shows all three; Rannacher removes Crank-Nicolson's ringing | |
| American in the PDE | Projection: floor at the exercise value after each step (chosen) | Simple, works with every scheme | First order in time near the boundary |
| American in the PDE | PSOR or a penalty method | Second order possible | More code; not needed for agreement to 1e-4 |
| Longstaff-Schwartz | Fit on one path set, price on an independent set (chosen) | Biased only low | Twice the paths |
| Longstaff-Schwartz basis | Polynomials of S / K, degree 3, in-the-money paths only (chosen) | Well conditioned, standard | Laguerre polynomials (the paper's choice) give similar results |

## Decision
`BinomialEngine(steps)` (also the exercise boundary), `PDEEngine(scheme, space_steps,
time_steps, width, rannacher_steps)`, `LongstaffSchwartzEngine(n_paths, steps, degree, seed)`.
All take Black-Scholes or Black-76 (as Black-Scholes on the futures price with q = r); Bachelier
is refused. The explicit scheme refuses a grid with sigma^2 dt / dx^2 > 1 (unstable).

## Consequences
- The American put of Longstaff and Schwartz (2001): tree 4.4867 (20,000 steps), Crank-Nicolson
  4.4865 (3,200 x 3,200), Longstaff-Schwartz 4.4872 +- 0.0093 (50 exercise dates).
- European put: Crank-Nicolson slope -2.00, tree about -1 with oscillation.
- With 4 to 64 time steps, the Rannacher start cuts Crank-Nicolson's error about 11x.
