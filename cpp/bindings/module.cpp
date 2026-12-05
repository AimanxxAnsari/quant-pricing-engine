// Python bindings for the C++ core: quant_pricing._cpp.
//
// C++ exceptions become the matching Python classes from quant_pricing.errors, so a caller
// catching InvalidVolatilityError catches it whichever implementation raised it.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>
#include <vector>

#include "qpe/analytic.hpp"
#include "qpe/errors.hpp"
#include "qpe/grids.hpp"
#include "qpe/heston.hpp"
#include "qpe/lsm.hpp"
#include "qpe/montecarlo.hpp"
#include "qpe/random.hpp"

namespace py = pybind11;

namespace {

void register_errors() {
  py::register_exception_translator([](std::exception_ptr p) {
    if (!p) return;
    const auto errors = py::module_::import("quant_pricing.errors");
    try {
      std::rethrow_exception(p);
    } catch (const qpe::InvalidVolatilityError& e) {
      PyErr_SetString(errors.attr("InvalidVolatilityError").ptr(), e.what());
    } catch (const qpe::InvalidParameterError& e) {
      PyErr_SetString(errors.attr("InvalidParameterError").ptr(), e.what());
    } catch (const qpe::PricingInputError& e) {
      PyErr_SetString(errors.attr("PricingInputError").ptr(), e.what());
    } catch (const qpe::UnsupportedProductError& e) {
      PyErr_SetString(errors.attr("UnsupportedProductError").ptr(), e.what());
    } catch (const qpe::ConvergenceError& e) {
      PyErr_SetString(errors.attr("ConvergenceError").ptr(), e.what());
    } catch (const qpe::PricingError& e) {
      PyErr_SetString(errors.attr("PricingError").ptr(), e.what());
    }
  });
}

}  // namespace

PYBIND11_MODULE(_cpp, m) {
  m.doc() =
      "C++ core of quant_pricing: closed forms, Monte Carlo, tree, PDE, Longstaff-Schwartz, Heston "
      "COS";
  register_errors();

  py::enum_<qpe::OptionKind>(m, "OptionKind")
      .value("CALL", qpe::OptionKind::Call)
      .value("PUT", qpe::OptionKind::Put);

  py::class_<qpe::Greeks>(m, "Greeks")
      .def_readonly("price", &qpe::Greeks::price)
      .def_readonly("delta", &qpe::Greeks::delta)
      .def_readonly("gamma", &qpe::Greeks::gamma)
      .def_readonly("vega", &qpe::Greeks::vega)
      .def_readonly("theta", &qpe::Greeks::theta)
      .def_readonly("rho", &qpe::Greeks::rho);

  using namespace py::literals;
  m.def("black_scholes_price", &qpe::black_scholes_price, "kind"_a, "spot"_a, "strike"_a,
        "expiry"_a, "rate"_a, "dividend"_a, "vol"_a);
  m.def("black76_price", &qpe::black76_price, "kind"_a, "forward"_a, "strike"_a, "expiry"_a,
        "rate"_a, "vol"_a);
  m.def("bachelier_price", &qpe::bachelier_price, "kind"_a, "forward"_a, "strike"_a, "expiry"_a,
        "rate"_a, "normal_vol"_a);
  m.def("black_scholes_greeks", &qpe::black_scholes_greeks, "kind"_a, "spot"_a, "strike"_a,
        "expiry"_a, "rate"_a, "dividend"_a, "vol"_a);
  m.def("black76_greeks", &qpe::black76_greeks, "kind"_a, "forward"_a, "strike"_a, "expiry"_a,
        "rate"_a, "vol"_a);
  m.def("bachelier_greeks", &qpe::bachelier_greeks, "kind"_a, "forward"_a, "strike"_a, "expiry"_a,
        "rate"_a, "normal_vol"_a);

  py::enum_<qpe::Dynamics>(m, "Dynamics")
      .value("LOGNORMAL", qpe::Dynamics::Lognormal)
      .value("NORMAL", qpe::Dynamics::Normal);

  py::class_<qpe::Estimate>(m, "Estimate")
      .def_readonly("value", &qpe::Estimate::value)
      .def_readonly("std_error", &qpe::Estimate::std_error);

  m.def("inverse_normal_cdf", &qpe::inverse_normal_cdf, "p"_a);

  // Raw PCG64 outputs from an exact 128-bit state and increment, each given as (high, low).
  m.def(
      "pcg64_raw",
      [](std::uint64_t state_hi, std::uint64_t state_lo, std::uint64_t inc_hi, std::uint64_t inc_lo,
         std::size_t n) {
        const auto join = [](std::uint64_t hi, std::uint64_t lo) {
          return (static_cast<qpe::uint128>(hi) << 64) | lo;
        };
        qpe::Pcg64 rng(join(state_hi, state_lo), join(inc_hi, inc_lo));
        std::vector<std::uint64_t> out(n);
        for (auto& v : out) v = rng.next();
        return out;
      },
      "state_hi"_a, "state_lo"_a, "inc_hi"_a, "inc_lo"_a, "n"_a);

  m.def(
      "mc_european",
      [](qpe::OptionKind kind, double forward, double strike, double expiry, double vol,
         double discount, qpe::Dynamics dynamics, std::size_t n_paths, std::uint64_t seed,
         bool antithetic, bool control_variate) {
        return qpe::mc_european({kind, forward, strike, expiry, vol, discount, dynamics},
                                {n_paths, seed, antithetic, control_variate});
      },
      "kind"_a, "forward"_a, "strike"_a, "expiry"_a, "vol"_a, "discount"_a, "dynamics"_a,
      "n_paths"_a, "seed"_a, "antithetic"_a, "control_variate"_a);

  m.def(
      "mc_european_from_normals",
      [](qpe::OptionKind kind, double forward, double strike, double expiry, double vol,
         double discount, qpe::Dynamics dynamics,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& z, bool antithetic,
         bool control_variate) {
        if (z.ndim() != 1) throw qpe::InvalidParameterError("z must be one-dimensional");
        const std::span<const double> zs(z.data(), static_cast<std::size_t>(z.size()));
        return qpe::mc_european_from_normals(
            {kind, forward, strike, expiry, vol, discount, dynamics}, zs, antithetic,
            control_variate);
      },
      "kind"_a, "forward"_a, "strike"_a, "expiry"_a, "vol"_a, "discount"_a, "dynamics"_a, "z"_a,
      "antithetic"_a, "control_variate"_a);

  py::enum_<qpe::Scheme>(m, "Scheme")
      .value("EXPLICIT", qpe::Scheme::Explicit)
      .value("IMPLICIT", qpe::Scheme::Implicit)
      .value("CRANK_NICOLSON", qpe::Scheme::CrankNicolson);

  const auto spot_option = [](qpe::OptionKind kind, bool american, double spot, double strike,
                              double expiry, double rate, double dividend, double vol) {
    return qpe::SpotOption{kind, american, spot, strike, expiry, rate, dividend, vol};
  };

  m.def(
      "binomial_price",
      [spot_option](qpe::OptionKind kind, bool american, double spot, double strike, double expiry,
                    double rate, double dividend, double vol, int steps) {
        return qpe::binomial_price(
            spot_option(kind, american, spot, strike, expiry, rate, dividend, vol), steps);
      },
      "kind"_a, "american"_a, "spot"_a, "strike"_a, "expiry"_a, "rate"_a, "dividend"_a, "vol"_a,
      "steps"_a);

  m.def(
      "pde_price",
      [spot_option](qpe::OptionKind kind, bool american, double spot, double strike, double expiry,
                    double rate, double dividend, double vol, qpe::Scheme scheme, int space_steps,
                    int time_steps, double width, int rannacher_steps) {
        return qpe::pde_price(
            spot_option(kind, american, spot, strike, expiry, rate, dividend, vol),
            {scheme, space_steps, time_steps, width, rannacher_steps});
      },
      "kind"_a, "american"_a, "spot"_a, "strike"_a, "expiry"_a, "rate"_a, "dividend"_a, "vol"_a,
      "scheme"_a, "space_steps"_a, "time_steps"_a, "width"_a, "rannacher_steps"_a);

  m.def(
      "lsm_price",
      [spot_option](qpe::OptionKind kind, bool american, double spot, double strike, double expiry,
                    double rate, double dividend, double vol, std::size_t n_paths, int steps,
                    int degree, std::uint64_t seed) {
        return qpe::lsm_price(
            spot_option(kind, american, spot, strike, expiry, rate, dividend, vol),
            {n_paths, steps, degree, seed});
      },
      "kind"_a, "american"_a, "spot"_a, "strike"_a, "expiry"_a, "rate"_a, "dividend"_a, "vol"_a,
      "n_paths"_a, "steps"_a, "degree"_a, "seed"_a);

  using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
  m.def(
      "lsm_price_from_normals",
      [spot_option](qpe::OptionKind kind, bool american, double spot, double strike, double expiry,
                    double rate, double dividend, double vol, int degree, const Matrix& z_fit,
                    const Matrix& z_price) {
        if (z_fit.ndim() != 2 || z_price.ndim() != 2 || z_fit.shape(1) != z_price.shape(1)) {
          throw qpe::InvalidParameterError("normals must be 2-D with the same number of steps");
        }
        const int steps = static_cast<int>(z_fit.shape(1));
        return qpe::lsm_price_from_normals(
            spot_option(kind, american, spot, strike, expiry, rate, dividend, vol), steps, degree,
            {z_fit.data(), static_cast<std::size_t>(z_fit.size())},
            {z_price.data(), static_cast<std::size_t>(z_price.size())});
      },
      "kind"_a, "american"_a, "spot"_a, "strike"_a, "expiry"_a, "rate"_a, "dividend"_a, "vol"_a,
      "degree"_a, "z_fit"_a, "z_price"_a);

  m.def(
      "black_scholes_prices",
      [](qpe::OptionKind kind, double spot,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& strikes,
         double expiry, double rate, double dividend, double vol) {
        if (strikes.ndim() != 1) throw qpe::InvalidParameterError("strikes must be 1-D");
        const auto out = qpe::black_scholes_prices(
            kind, spot, {strikes.data(), static_cast<std::size_t>(strikes.size())}, expiry, rate,
            dividend, vol);
        return py::array_t<double>(static_cast<py::ssize_t>(out.size()), out.data());
      },
      "kind"_a, "spot"_a, "strikes"_a, "expiry"_a, "rate"_a, "dividend"_a, "vol"_a);

  m.def(
      "heston_cos_prices",
      [](double forward, double rate, double v0, double kappa, double theta, double xi, double rho,
         const py::array_t<double, py::array::c_style | py::array::forcecast>& strikes,
         double expiry, const py::array_t<bool, py::array::c_style | py::array::forcecast>& is_call,
         std::size_t n_terms) {
        if (strikes.ndim() != 1 || is_call.ndim() != 1) {
          throw qpe::InvalidParameterError("strikes and is_call must be one-dimensional");
        }
        const std::span<const double> k(strikes.data(), static_cast<std::size_t>(strikes.size()));
        const std::span<const bool> c(is_call.data(), static_cast<std::size_t>(is_call.size()));
        return qpe::heston_cos_prices(forward, rate, {v0, kappa, theta, xi, rho}, k, expiry, c,
                                      n_terms);
      },
      "forward"_a, "rate"_a, "v0"_a, "kappa"_a, "theta"_a, "xi"_a, "rho"_a, "strikes"_a, "expiry"_a,
      "is_call"_a, "n_terms"_a = 0);

  // How the module was built, for the benchmark table.
  m.def("build_info", []() {
#if defined(__clang__)
    std::string compiler = "clang " __clang_version__;
#elif defined(__GNUC__)
    std::string compiler = "gcc " __VERSION__;
#else
    std::string compiler = "unknown";
#endif
#ifdef NDEBUG
    const char* build = "Release";
#else
    const char* build = "Debug";
#endif
    return py::dict("compiler"_a = compiler, "build"_a = build);
  });
}
