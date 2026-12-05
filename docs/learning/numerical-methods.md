# Trees, finite differences and Longstaff-Schwartz: what to be able to rebuild

## Binomial tree (Cox-Ross-Rubinstein)
- u = e^{sigma sqrt(dt)}, d = 1/u, p = (e^{(r-q) dt} - d) / (u - d). Matching the mean and
  variance of the log-return over dt; the tree recombines because u d = 1.
- Backward induction: V = e^{-r dt} (p V_up + (1 - p) V_down); American: max with exercise.
- Error ~ 1/N, but it oscillates: the strike's position between nodes changes with N.
- Cost ~ N^2 (N steps, up to N nodes).
- Exercise boundary of an American put: highest node where exercise beats holding. It rises
  towards the strike as expiry approaches (just before expiry, exercise as soon as in the money).

## Finite differences
- Change variable to x = ln S and tau = T - t: V_tau = 1/2 sigma^2 V_xx + (r - q - sigma^2/2) V_x
  - r V (constant coefficients).
- Central differences: V_xx ~ (V_{j+1} - 2 V_j + V_{j-1}) / dx^2, V_x ~ (V_{j+1} - V_{j-1}) / 2dx.
  So L V = a V_{j-1} + b V_j + c V_{j+1}, a tridiagonal operator.
- theta-scheme: (I - theta dt L) V^{n+1} = (I + (1 - theta) dt L) V^n.
  - theta = 0, explicit: no solve, but stable only if sigma^2 dt / dx^2 <= 1. Halving dx needs
    four times as many time steps.
  - theta = 1, implicit: always stable, first order in time.
  - theta = 1/2, Crank-Nicolson: second order in time and space, but the payoff's kink excites
    a high-frequency mode that CN damps very slowly, so it "rings". Rannacher: do the first few
    steps fully implicit to smooth the kink.
- Each implicit step is a tridiagonal solve: O(M) with the Thomas algorithm (`solve_banded`).
- Boundaries far from the strike: the option behaves like the forward or like zero.
- Grid placement matters: put the strike on a node and interpolate at the spot, or the error
  jumps around as the kink moves between nodes.
- American: floor V at the payoff after each step (projection), first order near the boundary.
  Better: PSOR or a penalty method (solve the linear complementarity problem).

## Convergence orders, and how to check them
Halve the step and look at the error ratio: 2 means first order, 4 second order. On log-log
axes the slope is the order. Measured here: CN ratio 4.00 at every doubling; implicit ratio 2.36
on the last doubling and falling towards 2.

## Longstaff-Schwartz
- Simulate paths. Go backwards over exercise dates; at each, regress the discounted future cash
  flow of in-the-money paths on polynomials of S: that estimates the continuation value.
  Exercise where the payoff beats it.
- Why only in-the-money paths: they are the only ones with a decision, and fitting where it
  matters gives a better estimate.
- Low bias: any estimated rule is worse than the optimal rule, so pricing on fresh paths gives a
  lower bound (plus noise). Pricing on the fitting paths adds an upward bias (the rule has seen
  the noise). An upper bound needs a dual method (Andersen-Broadie).
- With 50 exercise dates it prices a Bermudan option, a little below the American.

## Things to be able to answer
- Why the American call on a non-dividend stock is never exercised early (the call is worth
  more alive: C >= S - K e^{-rT} > S - K).
- Why the American put can be (exercising gets K now, and interest on it).
- Why Monte Carlo is natural for path dependence and high dimension, and trees and PDEs for
  early exercise in low dimension.
- The explicit scheme's stability condition and why it bites.
