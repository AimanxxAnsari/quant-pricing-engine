# S6: the C++ core

## Question
Can every pricing engine be ported to C++ so that it matches the Python reference to rounding
error, builds cleanly under strict warnings and sanitizers, and is honestly faster where it
matters?

## Why it matters
Bank strats and quant developer roles maintain C++ pricing libraries with Python on top. The
everyday skills are exactly these: a clean build, bindings that behave like native Python,
reproducible random numbers across compilers, tests that compare against a reference, and
measuring before optimising.

## Method
- C++20 library in `cpp/`, one CMake build for the library, GoogleTest, Google Benchmark and the
  pybind11 module (ADR-0007); scikit-build-core builds it during `uv sync`.
- Every engine has a C++ twin behind the same Python interface (`quant_pricing.cpp`), and a test
  per engine compares them.
- Own PCG64 and inverse normal, so random numbers are identical on gcc and clang.
- Speed measured two ways (ADR-0008): Google Benchmark for C++ alone, and pure Python vs NumPy vs
  C++ on the same jobs, with an agreement check.

## Results
See the README's Speed section and headline table. Agreement with Python: closed forms 1e-12,
tree 1e-12, PDE 1e-10, Monte Carlo and Longstaff-Schwartz on shared normals 1e-12 and 1e-9; the
C++ PCG64 equals NumPy's bit for bit. Speed (Apple M2 Pro): C++ about 30x NumPy on the tree and
4 to 5x on Crank-Nicolson, about even on Monte Carlo, and slower than NumPy on a large batch of
Black-Scholes prices. Google Benchmark fits N^1.97 and N^2.01 for the tree and the PDE.

## What went wrong and how I found it
- The first scikit-build-core build "succeeded" without the extension: SKBUILD = "2" read as OFF
  by `option()`. Found because importing `_cpp` failed; fixed with an explicit mapping.
- A C++ test passed on macOS and failed on Linux: a tail round trip of the inverse normal was
  3e-14 off against a 1e-14 tolerance (glibc's erfc differs in the last bits, and the tail
  magnifies it). The tolerance now allows for the magnification; accuracy is checked against
  SciPy separately.
- I promised bit-for-bit agreement with Python on shared normals; NumPy's pairwise summation makes
  that impossible with a plain loop. Agreement is 1e-12, recorded in ADR-0007.
- The first speed text explained the Black-Scholes result with the random-number argument (wrong
  job) and printed "0x". Each explanation now appears only when the numbers call for it, with the
  measured cause.

## Limitations
- No prebuilt wheels: installing needs a C++20 compiler (tested on Linux gcc and clang, macOS
  clang; not Windows).
- No SIMD or multithreading; Monte Carlo uses an inverse-CDF sampler for reproducibility, not
  speed.
- Timings are from one machine under some load (the load average is printed with them).

## Next steps
- A ziggurat sampler and threading for Monte Carlo, if speed became the goal.
- S3: volatility surfaces, reusing the implied-vol solver and the C++ closed forms.
