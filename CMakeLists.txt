# C++ core of quant-pricing-engine.
#
# Standalone (C++ tests):   cmake -B build && cmake --build build && ctest --test-dir build
# Python extension:         built by scikit-build-core during `uv sync` (SKBUILD is set)
cmake_minimum_required(VERSION 3.26)
project(quant_pricing_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# scikit-build-core sets SKBUILD to "2", which option() would read as OFF, so map it to ON/OFF
if(SKBUILD)
  set(qpe_in_wheel ON)
  set(qpe_standalone OFF)
else()
  set(qpe_in_wheel OFF)
  set(qpe_standalone ON)
endif()
option(QPE_BUILD_TESTS "Build the GoogleTest suite" ${qpe_standalone})
option(QPE_BUILD_PYTHON "Build the pybind11 module" ${qpe_in_wheel})
option(QPE_BUILD_BENCHMARKS "Build the Google Benchmark suite (use a Release build)" OFF)
option(QPE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(QPE_WERROR "Treat warnings as errors" OFF)

add_library(qpe_warnings INTERFACE)
target_compile_options(qpe_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                                              $<$<BOOL:${QPE_WERROR}>:-Werror>)
if(QPE_SANITIZE)
  target_compile_options(qpe_warnings INTERFACE -fsanitize=address,undefined
                                                -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(qpe_warnings INTERFACE -fsanitize=address,undefined)
endif()

add_library(qpe STATIC cpp/src/analytic.cpp cpp/src/random.cpp cpp/src/montecarlo.cpp
                       cpp/src/grids.cpp cpp/src/lsm.cpp cpp/src/heston.cpp)
target_include_directories(qpe PUBLIC cpp/include)
target_link_libraries(qpe PRIVATE qpe_warnings)

if(QPE_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(qpe_tests cpp/tests/test_analytic.cpp cpp/tests/test_montecarlo.cpp
                           cpp/tests/test_grids_lsm.cpp cpp/tests/test_heston.cpp)
  target_link_libraries(qpe_tests PRIVATE qpe qpe_warnings GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(qpe_tests)
endif()

if(QPE_BUILD_BENCHMARKS)
  include(FetchContent)
  FetchContent_Declare(
    benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
    URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
  add_executable(qpe_bench benchmarks/cpp_bench.cpp)
  target_link_libraries(qpe_bench PRIVATE qpe benchmark::benchmark)
endif()

if(QPE_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_cpp cpp/bindings/module.cpp)
  target_link_libraries(_cpp PRIVATE qpe)
  install(TARGETS _cpp LIBRARY DESTINATION quant_pricing)
endif()
