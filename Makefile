.PHONY: install hooks test lint typecheck report rates cpp-test cpp-bench speed ml

install:
	uv sync --all-groups

hooks:
	uv run pre-commit install

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run mypy

report:
	uv run python -m quant_pricing.studies.montecarlo_study
	uv run python -m quant_pricing.studies.svi_study
	uv run python -m quant_pricing.studies.heston_study
	uv run python -m quant_pricing.studies.sabr_study
	uv run python -m quant_pricing.studies.local_vol_study
	uv run python -m quant_pricing.studies.barrier_study
	uv run python -m quant_pricing.studies.asian_study
	uv run python -m quant_pricing.studies.autocallable_study
	uv run python -m quant_pricing.studies.numerics_study
	uv run python -m quant_pricing.studies.hedging_study
	uv run python -m quant_pricing.studies.headline

rates:
	uv run python -m quant_pricing.studies.rates_curve_study --fetch
	uv run python -m quant_pricing.studies.rates_boe_study
	uv run python -m quant_pricing.studies.rates_risk_study
	uv run python -m quant_pricing.studies.rates_options_study
	uv run python -m quant_pricing.studies.rates_hull_white_study
	uv run python -m quant_pricing.studies.exposure_study
	uv run python -m quant_pricing.studies.cva_study
	uv run python -m quant_pricing.studies.headline

cpp-test:
	uv tool run --from cmake cmake -B build/cpp -DQPE_WERROR=ON
	uv tool run --from cmake cmake --build build/cpp
	uv tool run --from cmake ctest --test-dir build/cpp --output-on-failure

cpp-bench:
	uv tool run --from cmake cmake -B build/bench -DCMAKE_BUILD_TYPE=Release -DQPE_BUILD_BENCHMARKS=ON -DQPE_BUILD_TESTS=OFF
	uv tool run --from cmake cmake --build build/bench
	build/bench/qpe_bench --benchmark_out=build/bench/cpp_bench.json --benchmark_out_format=json

speed: cpp-bench
	uv run python -m quant_pricing.studies.speed_study

ml:
	uv run python -m quant_pricing.studies.ml_bs_study
	uv run python -m quant_pricing.studies.ml_diff_study
	uv run python -m quant_pricing.studies.ml_heston_study
	uv run python -m quant_pricing.studies.ml_calib_study
	uv run python -m quant_pricing.studies.headline
