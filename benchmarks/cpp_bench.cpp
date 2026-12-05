// Google Benchmark for the C++ core alone (no Python call overhead).
//   cmake -B build/bench -DCMAKE_BUILD_TYPE=Release -DQPE_BUILD_BENCHMARKS=ON
//   cmake --build build/bench && build/bench/qpe_bench
#include <benchmark/benchmark.h>

#include <memory>
#include <span>
#include <vector>

#include "qpe/analytic.hpp"
#include "qpe/grids.hpp"
#include "qpe/heston.hpp"
#include "qpe/lsm.hpp"
#include "qpe/montecarlo.hpp"

namespace {

using qpe::OptionKind;

// Longstaff and Schwartz (2001), Table 1
const qpe::SpotOption kAmericanPut{OptionKind::Put, true, 36, 40, 1, 0.06, 0, 0.2};

void BM_BlackScholesPrice(benchmark::State& state) {
  double k = 90.0;
  for (auto _ : state) {
    benchmark::DoNotOptimize(qpe::black_scholes_price(OptionKind::Call, 100, k, 1, 0.05, 0, 0.2));
    k = k < 110.0 ? k + 0.001 : 90.0;
  }
}
BENCHMARK(BM_BlackScholesPrice);

void BM_BlackScholesGreeks(benchmark::State& state) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(
        qpe::black_scholes_greeks(OptionKind::Call, 100, 105, 1, 0.05, 0, 0.2));
  }
}
BENCHMARK(BM_BlackScholesGreeks);

void BM_MonteCarlo(benchmark::State& state) {
  const qpe::EuropeanOnForward o{OptionKind::Call,        100, 100, 1, 0.2, 0.95,
                                 qpe::Dynamics::Lognormal};
  const auto n = static_cast<std::size_t>(state.range(0));
  for (auto _ : state) benchmark::DoNotOptimize(qpe::mc_european(o, {n, 1, false, false}));
  state.SetItemsProcessed(state.iterations() * state.range(0));
}
BENCHMARK(BM_MonteCarlo)->Arg(100000)->Arg(1000000)->Unit(benchmark::kMillisecond);

void BM_BinomialAmerican(benchmark::State& state) {
  const auto steps = static_cast<int>(state.range(0));
  for (auto _ : state) benchmark::DoNotOptimize(qpe::binomial_price(kAmericanPut, steps));
  state.SetComplexityN(state.range(0));
}
BENCHMARK(BM_BinomialAmerican)
    ->RangeMultiplier(2)
    ->Range(500, 8000)
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oNSquared);

void BM_CrankNicolsonAmerican(benchmark::State& state) {
  const auto n = static_cast<int>(state.range(0));
  for (auto _ : state) {
    benchmark::DoNotOptimize(
        qpe::pde_price(kAmericanPut, {qpe::Scheme::CrankNicolson, n, n, 6, 2}));
  }
  state.SetComplexityN(state.range(0));
}
BENCHMARK(BM_CrankNicolsonAmerican)
    ->RangeMultiplier(2)
    ->Range(200, 3200)
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oNSquared);

void BM_LongstaffSchwartz(benchmark::State& state) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(qpe::lsm_price(kAmericanPut, {100000, 50, 3, 4}));
  }
}
BENCHMARK(BM_LongstaffSchwartz)->Unit(benchmark::kMillisecond);

}  // namespace

void BM_HestonCos(benchmark::State& state) {
  // crypto-like parameters, one 3-month expiry, strikes from 60 to 160
  const qpe::HestonParams p{0.30, 3.0, 0.25, 1.8, -0.35};
  const auto n = static_cast<std::size_t>(state.range(0));
  std::vector<double> strikes(n);
  auto calls = std::make_unique<bool[]>(n);  // std::vector<bool> is not contiguous
  for (std::size_t i = 0; i < n; ++i) {
    strikes[i] = 60.0 + 100.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    calls[i] = strikes[i] >= 100.0;
  }
  const std::span<const bool> is_call(calls.get(), n);
  for (auto _ : state) {
    benchmark::DoNotOptimize(qpe::heston_cos_prices(100, 0, p, strikes, 0.25, is_call));
  }
}
BENCHMARK(BM_HestonCos)->Arg(10)->Arg(60)->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();
