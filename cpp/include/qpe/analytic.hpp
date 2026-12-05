// Closed-form prices and Greeks: Black-Scholes, Black-76 and Bachelier (European options).
//
// Same formulas and conventions as quant_pricing.analytic (see docs/design/conventions.md):
// time in years, rates and dividend yields continuously compounded, lognormal vol annualised,
// Bachelier vol in price units per square root of a year. sign = +1 for a call, -1 for a put.
#pragma once

#include <span>
#include <vector>

namespace qpe {

enum class OptionKind { Call, Put };

constexpr int sign_of(OptionKind kind) noexcept { return kind == OptionKind::Call ? 1 : -1; }

struct Greeks {
  double price;
  double delta;  // per unit of spot (Black-Scholes) or forward (Black-76, Bachelier)
  double gamma;
  double vega;   // per 1.00 of volatility
  double theta;  // per year, calendar time moving forward
  double rho;    // per 1.00 of rate; forward held fixed for Black-76 and Bachelier
};

// Standard normal cumulative distribution and density.
double normal_cdf(double x) noexcept;
double normal_pdf(double x) noexcept;

// Discounted lognormal value on a forward: D [s F N(s d1) - s K N(s d2)].
double black76_value(int sign, double forward, double strike, double expiry, double vol,
                     double discount);

// Discounted normal-model value: D [s (F - K) N(s d) + sigma sqrt(T) n(d)].
double bachelier_value(int sign, double forward, double strike, double expiry, double normal_vol,
                       double discount);

double black_scholes_price(OptionKind kind, double spot, double strike, double expiry, double rate,
                           double dividend, double vol);
double black76_price(OptionKind kind, double forward, double strike, double expiry, double rate,
                     double vol);
double bachelier_price(OptionKind kind, double forward, double strike, double expiry, double rate,
                       double normal_vol);

// Many Black-Scholes prices in one call (one per strike), so Python can time the C++ without
// paying the cost of one Python-to-C++ call per price.
std::vector<double> black_scholes_prices(OptionKind kind, double spot,
                                         std::span<const double> strikes, double expiry,
                                         double rate, double dividend, double vol);

// Greeks need expiry > 0 and volatility > 0 (they are not defined otherwise).
Greeks black_scholes_greeks(OptionKind kind, double spot, double strike, double expiry, double rate,
                            double dividend, double vol);
Greeks black76_greeks(OptionKind kind, double forward, double strike, double expiry, double rate,
                      double vol);
Greeks bachelier_greeks(OptionKind kind, double forward, double strike, double expiry, double rate,
                        double normal_vol);

}  // namespace qpe
