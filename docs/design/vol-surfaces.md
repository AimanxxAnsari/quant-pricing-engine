# Volatility surfaces (S3)

Status: chains and implied vols (step 3a), SVI and SSVI (3b), Heston (3c), SABR (3d), Dupire
local vol (3e) and a 30-day variance-swap index (3f) built. Everything runs on synthetic data:
the market-data loaders were removed on 2026-12-05 (ADR-0031).

## Input: an option chain

`option_chain.ChainSnapshot` holds every option on one underlying at one moment:

| Field | Meaning |
|---|---|
| `bid`, `ask`, `mark` | Prices as a fraction of the expiry's forward (an inverse quote), NaN where missing |
| `mark_iv` | A reference implied vol of the mark price, as a decimal |
| `forward` | The forward for that expiry |
| `expiry_ms`, `taken_at_ms` | Unix milliseconds; `expiry` is years from the snapshot, ACT/365 |

An inverse quote is the Black-76 price divided by the forward, with no discounting, so

$$ V = V_{\text{quote}} \cdot F, \qquad \sigma = \text{Black76}^{-1}(V; F, K, T). $$

Chains are built in code: the tests price one from a known smile and check that the builder
gives the smile back.

## From quotes to vols

`vol_surface.build_surface` applies the cleaning rules in order and counts each rejection once
(by the first rule it fails): no two-sided quote, crossed, under a day to expiry, in the money,
spread over half the mid, and no vol inside the no-arbitrage bounds. For the kept quotes it
returns bid, ask and mid vols, log-moneyness $k = \ln(K/F)$ and total variance
$w = \sigma^2 T$, the quantity SVI fits.

Checks on a chain (`vol_surface.parity_forward`, tests):

- our vol from the mark price against `mark_iv`;
- the put-call parity forward against the chain's forward. In coins with no discounting
  $c - p = (F - K)/F$, so $F = K / (1 - (c - p))$; the median over the four strikes nearest
  the forward is used.

## The vectorised implied-vol solver

`implied_vol.black76_implied_vol` works on whole arrays:

1. Turn each price into the price of the out-of-the-money option at the same strike by
   put-call parity. In-the-money prices are mostly intrinsic value, and subtracting it first
   keeps the digits that carry the vol.
2. Solve for $s = \sigma\sqrt{T}$ in $[0, 20\sqrt{T}]$ with Newton steps on
   $\ln V(s) - \ln V_{\text{market}}$, starting at the inflection point $s_0 = \sqrt{2|\ln(F/K)|}$.
   Newton on the log price is the key choice: far from the money the price changes by orders of
   magnitude with $s$, and Newton on the price itself crawls (it failed to converge in testing).
3. Any step that leaves the current bracket is replaced by bisection, so every entry converges.

Prices outside the bounds raise `InvalidParameterError`, or give NaN with `strict=False`, which
is what the cleaning step uses. Accuracy: 1e-13 in vol on random out-of-the-money cases; 20,000
options in about 35 ms.

## SVI per expiry (step 3b)

Raw SVI, total variance against log-moneyness:

$$ w(k) = a + b\left(\rho (k - m) + \sqrt{(k - m)^2 + s^2}\right), \qquad b \ge 0,\ |\rho| < 1,\ s > 0. $$

Wing slopes are $b(1 \mp \rho)$; Lee's moment formula caps them at 2, so $b(1 + |\rho|) \le 2$.
The smallest total variance is $a + b s \sqrt{1 - \rho^2}$, which must be $\ge 0$.

**Fitting** (`svi.fit_svi`):

1. For fixed $(m, s)$, $w = a + d\,y + c\sqrt{y^2 + 1}$ with $y = (k - m)/s$ is linear in
   $(a, c, d)$; a 15 x 15 grid of $(m, s)$ pairs gives starts by plain least squares.
2. The best three starts are polished in all five parameters by bounded least squares in the
   variables $(v, u, \rho, m, s)$ with $b = 2u/(1 + |\rho|)$, $u \in [0, 1]$ and
   $a = v - b s\sqrt{1 - \rho^2}$, $v \ge 0$: Lee's bound and $w \ge 0$ become box bounds.

**Butterfly test.** The density of $k$ is $p(k) = g(k)/\sqrt{2\pi w}\,e^{-d_-^2/2}$ with

$$ g(k) = \left(1 - \frac{k w'}{2w}\right)^2 - \frac{w'^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w''}{2}, $$

so a slice is free of butterfly arbitrage iff $g \ge 0$. It is checked on `check_grid`: the
quoted range plus two log-strikes each side (401 points), with tolerance 1e-10.

**Arbitrage-free refit** (`no_butterfly=True`): SLSQP over the raw parameters with $g \ge 0$ on
the grid, Lee's bound, $w \ge 0$ and, when `floor` is given, $w \ge w_{\text{previous}}$ on
`floor_grid`. Objective scaled by the size of the data, since SLSQP's tolerances are absolute.
Starts: the plain fit, the matching SSVI slice and the previous slice; any start already free of
arbitrage is a valid answer, so the result can only be better than it.

## SSVI (step 3b)

$$ w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\varphi(\theta_t) k + \sqrt{(\varphi(\theta_t)k + \rho)^2 + 1 - \rho^2}\right), \qquad \varphi(\theta) = \frac{\eta}{\theta^\gamma (1+\theta)^{1-\gamma}}. $$

Fitted parameters: $\rho$, $u \in (0, 1]$ with $\eta = 2u/(1 + |\rho|)$, $\gamma \in (0, 1/2]$,
and $\theta_1 > 0$ plus non-negative steps for later $\theta$. These bounds are Gatheral and
Jacquier's Remark 4.4, so every fitted surface is free of static arbitrage. Each SSVI slice is
a raw SVI slice: $a = \tfrac{\theta}{2}(1 - \rho^2)$, $b = \tfrac{\theta\varphi}{2}$,
$m = -\rho/\varphi$, $s = \sqrt{1 - \rho^2}/\varphi$.

## Market fit and scores (`surface_fit.py`)

Three fits per surface: plain SVI, arbitrage-free SVI (expiries in order, each with $g \ge 0$
and no crossing with the previous one over the strikes both quote), and SSVI. Weight per quote
$1/(w_{\text{ask}} - w_{\text{bid}})$. Scores per expiry: RMSE against mid vol, share of fitted
vols inside bid-ask, min g. Calendar crossings are counted on the common strikes and, separately,
on the widened grid ("wings").

## Heston (step 3c)

Dynamics of the forward to expiry, so rates only discount:

$$ \frac{dF_t}{F_t} = \sqrt{v_t}\,dW_1, \qquad dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_2, \qquad d\langle W_1, W_2\rangle = \rho\,dt. $$

**Characteristic function** of $z = \ln(F_T/F)$: $\varphi(u) = e^{C + D v_0}$ with
$\beta = \kappa - \rho\xi iu$, $d = \sqrt{\beta^2 + \xi^2(iu + u^2)}$ and, in Albrecher et al.'s
form, $g = (\beta - d)/(\beta + d)$,
$D = \frac{\beta - d}{\xi^2}\frac{1 - e^{-dT}}{1 - g e^{-dT}}$,
$C = \frac{\kappa\theta}{\xi^2}\left((\beta - d)T - 2\ln\frac{1 - g e^{-dT}}{1 - g}\right)$.
Computed with $\beta - d = -\xi^2(iu + u^2)/(\beta + d)$ and a log1p that is accurate for small
complex arguments, so $\xi \to 0$ keeps its digits (it converges to Black-76, tested).

**COS.** Puts: $P = DK\sum_k{}' \mathrm{Re}[\varphi(u_k)e^{iu_k(x - a)}]V_k$, with $x = \ln(F/K)$,
$u_k = k\pi/(b - a)$, $V_k = \frac{2}{b - a}(\psi_k(a, 0) - \chi_k(a, 0))$; calls by parity.
Range $[x + c_1 \mp L\sqrt{c_2 + \sqrt{|c_4|}}]$, $L = 12$, cumulants from the cumulant
generating function by central differences ($h = 10^{-4}$ for $c_1, c_2$; $0.02$ for $c_4$).
The width is the same for all strikes, so $\varphi$ is evaluated once per expiry. Terms: the
smallest $N \ge 256$ with $\pi N/(b - a)$ past the point where $|\varphi| < 10^{-14}$ (cap 65,536).

**Lewis.** $C = D\left(F - \frac{\sqrt{FK}}{\pi}\int_0^U \mathrm{Re}[e^{iux}\varphi(u - i/2)]\frac{du}{u^2 + 1/4}\right)$,
with $U$ where $|\varphi(U - i/2)| < 10^{-14}$; adaptive quadrature to 1e-12.

**Monte Carlo.** QE (Andersen 2008) for the variance with the trapezoidal log-forward step and
the martingale correction, or full-truncation Euler. One uniform and one normal per path and
step from a seeded Generator.

**Calibration.** Residual per quote $(P_{\text{Heston}} - P_{\text{market}})/\text{vega}_{\text{market}}\cdot w$
on the out-of-the-money side, vega floored at $10^{-6}F\sqrt{T}$. Bounded trust-region least
squares from three starts built from the data ($v_0$ from the shortest expiry's vols, $\theta$
from the longest). Reported error: RMSE in implied vol over quotes whose model price has a vol.

## SABR (step 3d)

$dF = aF^\beta dW_1$, $da = \nu a\,dW_2$, $d\langle W_1, W_2\rangle = \rho\,dt$, $a_0 = \alpha$.
Black-76 vol $\sigma = I_0(K)(1 + I_1 T)$ with

$$ I_1 = \frac{(1-\beta)^2\alpha^2}{24(FK)^{1-\beta}} + \frac{\rho\beta\nu\alpha}{4(FK)^{(1-\beta)/2}} + \frac{2 - 3\rho^2}{24}\nu^2. $$

Hagan's $I_0 = \frac{\alpha}{(FK)^{(1-\beta)/2}(1 + \frac{(1-\beta)^2}{24}L^2 + \frac{(1-\beta)^4}{1920}L^4)}\frac{z}{x(z)}$,
$z = \frac{\nu}{\alpha}(FK)^{(1-\beta)/2}L$, $L = \ln(F/K)$. Obloj's $I_0 = \nu L / x(z)$ with
$z = \nu(F^{1-\beta} - K^{1-\beta})/(\alpha(1-\beta))$ ($\nu L/\alpha$ at $\beta = 1$).
$x(z) = \ln\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}$; for $|z| < 10^{-6}$,
$z/x(z) = 1 - \rho z/2 + (2 - 3\rho^2)z^2/12$.

Density: second differences of undiscounted Black-76 calls from the formula vols on an even
strike grid. Fit: bounded least squares on vol residuals, beta fixed, three starts for
(rho, nu), alpha started from the at-the-money vol times $F^{1-\beta}$.

## Dupire local vol (step 3e)

$\sigma_{loc}^2(k, T) = \partial_T w / g(k, T)$ with $g$ the butterfly function above; NaN where
$\partial_T w < 0$ or $g \le 0$.

- `SsviTimeSurface`: $\theta(T)$ piecewise linear through $(0, 0)$ and the fitted points (last
  slope beyond); $\partial_T w = \partial_\theta w \cdot \theta'(T)$ with
  $\partial_\theta w = w/\theta + \tfrac{\theta}{2}\varphi'(\theta)k\left(\rho + \tfrac{\varphi k + \rho}{R}\right)$,
  $\varphi'(\theta) = \varphi\left(-\tfrac{\gamma}{\theta} - \tfrac{1-\gamma}{1+\theta}\right)$.
- `SviTimeSurface`: $w$ linear in $T$ between slices at fixed $k$; first slice scaled from zero.

Forward PDE for undiscounted calls with $F = 1$: $C_T = \tfrac12\sigma_{loc}^2(y, T)(C_{yy} - C_y)$,
$C(y, 0) = (1 - e^y)^+$; uniform $y$ grid, Crank-Nicolson with local variance at mid-step, the
first steps fully implicit at half size; boundaries $1 - e^{y}$ and $0$; output at each expiry,
cubic interpolation to the strikes.

## A 30-day variance-swap index (step 3f)

`vol_index`: per expiry, $\sigma_{VS}^2 T = 2\int Q(e^k)e^{-k}dk$ on 2,001 log-strike points,
vol linear in $k$ between strikes, wings truncated or flat to 6 standard deviations; the
forward from same-strike call and put prices, $F = K/(1 - (c - p))$ for inverse quotes; two
expiries interpolated to 30 days linearly in total variance. Tested on known answers: a flat
smile gives its own vol, skew raises the swap above at-the-money vol, interpolation is in
total variance.
