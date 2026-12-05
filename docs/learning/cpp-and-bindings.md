# C++ core and Python bindings: what to be able to explain

## Layout and build
- One `CMakeLists.txt` builds a static library (`qpe`), the GoogleTest suite, Google Benchmark,
  and the pybind11 module. scikit-build-core runs CMake when `uv sync` builds the package.
- Warnings as errors (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror`) keep implicit
  narrowing and shadowing out. AddressSanitizer catches out-of-bounds and use-after-free;
  UndefinedBehaviorSanitizer catches overflow and bad shifts. CI runs the tests under both.
- `option()` in CMake only understands ON/OFF: scikit-build-core's SKBUILD = "2" was read as OFF
  and the module was silently skipped. Map it explicitly.

## Design choices
- Plain functions and small aggregate structs (`SpotOption`, `PdeSettings`, `Greeks`) with value
  semantics; `std::vector` owns memory (RAII); `std::span` passes views without copying.
- Errors are a class family deriving from `std::runtime_error`, mirroring the Python family; the
  bindings translate each to the Python class, so callers catch the same type either way.
- Random numbers: PCG64 (128-bit state, XSL-RR output) plus Wichura's AS 241 inverse normal. Not
  `std::normal_distribution`, whose algorithm the standard leaves to each library, so gcc and clang
  would give different numbers. The C++ PCG64 equals NumPy's PCG64 bit for bit from the same state.
- `unsigned __int128` is a compiler extension; `__extension__` marks it as deliberate.

## Numerics in C++
- Normal CDF via `erfc`: keeps relative precision deep in the lower tail.
- Tridiagonal solve by the Thomas algorithm: O(n), no pivoting, safe because the implicit
  matrices are diagonally dominant.
- Least squares for Longstaff-Schwartz by Householder QR, not the normal equations (which square
  the condition number of a Vandermonde matrix).
- Agreement with Python: tree 1e-12; PDE 1e-10 (different tridiagonal solvers); Monte Carlo on
  the same normals 1e-12 (NumPy sums pairwise); Longstaff-Schwartz 1e-9 (different least squares).

## Speed: what the numbers say
- Compiled code beats NumPy where the work is a chain of small dependent steps (tree backward
  induction, PDE time steps): about 30x and 4 to 5x.
- NumPy is already C for whole-array maths (Black-Scholes over many strikes): C++ does not win
  without SIMD.
- Measure before optimising: hoisting strike-independent work halved the C++ batch, which was
  still slower than NumPy.

## Things to be able to answer
- Why not `std::normal_distribution`? Why PCG64? How do you prove two generators are the same?
- How do Python exceptions come out of C++? (A translator maps each C++ type to a Python class.)
- What does each sanitizer catch, and why run tests under them?
- Why was Monte Carlo not faster in C++, and what would you change?
- Why QR and not the normal equations for regression?
