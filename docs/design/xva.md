# Counterparty risk (S5)

## Exposure (`xva/exposure.py`)

- `SimSwap`: a swap in years (period starts, ends, accruals), from a `SwapPosition` with
  `sim_swap`.
- `simulate`: Hull-White x and its integral, sampled exactly on a grid that starts at 0 and
  holds every exposure and swap date (`build_grid`); ln D(0, t) per path.
- `swap_values`: closed-form value per path and date. Floating leg: realised compounding since
  the last reset (D(0, s_j)/D(0, t)) minus P(t, T_n), or P(t, s_0) - P(t, T_n) before the start;
  fixed leg K sum tau_i P(t, T_i). Zero after the last payment; a payment due exactly at t
  counts as paid.
- `profiles`: EE, ENE, PFE (quantile of V), discounted EE and its standard error, E[D V].
- Checks: E[D] = P(0, t); E[D V(t)] = `remaining_value`; discounted EE (ENE) at a reset date =
  Jamshidian payer (receiver) swaption into the remaining swap. ADR-0024.

## CVA, netting and collateral (`xva/cva.py`)

- `Credit`: flat hazard s / (1 - R) from a CDS spread; survival exp(-lambda t).
- `cva`: (1 - R) E[sum_i D(0, t_i) E(t_i) (Q(t_{i-1}) - Q(t_i))] per path, with standard error;
  `cva_from_profile` does the same sum for a deterministic profile (exact swaption values).
- `Csa` and `collateralised`: two-way variation margin, collateral called on V(t - delta) above
  the threshold, exposure (V - C)^+; `with_lags` puts every t - delta on the grid, exposure is
  measured only at the exposure dates.
- Netting is the sum of values before the positive part. ADR-0025.
