# portable

A single-header, dependency-free performance-portability layer for C++.
Write your kernels once against a small set of primitives — allocation,
`parallel_for`, reductions, scans, atomics — and get CPU (OpenMP), NVIDIA
(CUDA), or AMD (HIP) execution by flipping one compile-time flag.

```cpp
#include "portable.hpp"

int main() {
    const int N = 1 << 20;
    double* x = portable_alloc<double>(N, DEVICE_MEM);

    parallel_for("fill", N, DEVICE_LAMBDA(int i) { x[i] = (double)i; });
    device_fence();

    double sum = parallel_reduce_sum("sum", N, DEVICE_LAMBDA(int i) { return x[i]; });

    portable_free(x, DEVICE_MEM);
}
```

Compile the exact same file for CPU, CUDA, or HIP:

```sh
g++  -std=c++17 -fopenmp -I. main.cpp -o main                  # CPU
nvcc -std=c++17 --expt-extended-lambda -DBACKEND_CUDA -I. main.cpp -o main -x cu   # CUDA
hipcc -std=c++17 -DBACKEND_HIP -I. main.cpp -o main             # HIP
```

No third-party libraries, no runtime dependency beyond the vendor compiler
and OpenMP. Just drop `portable.hpp` into your include path.

## Why

CFD and FEA solvers spend nearly all their time in a handful of patterns:
sparse matrix-vector products, vector updates (AXPY), dot-product/norm
reductions, and prefix scans for assembly. `portable` gives you exactly those
primitives, nothing else, so a solver written against it runs on CPU today
and on a GPU cluster tomorrow without a rewrite.

## What's in the box

- **`portable.hpp`** — the core layer. See [`docs/api-reference.md`](docs/api-reference.md) for the full primitive list.
- **`prtbl.hpp`** — an optional convenience wrapper (`prtbl::` namespace) with
  automatic memory-space tracking, aimed at teams migrating from a
  similarly-shaped legacy execution-policy API. New projects should generally
  use `portable.hpp` directly.
- **`examples/`** — seven progressively larger, runnable programs covering
  every primitive needed for a CFD/FEA residual evaluation and Krylov solve:

  | Example | Demonstrates |
  |---|---|
  | [`01_vector_add`](examples/01_vector_add) | allocation, `parallel_for`, AXPY |
  | [`02_dot_and_norm`](examples/02_dot_and_norm) | `parallel_reduce_sum/min/max` |
  | [`03_matvec_csr`](examples/03_matvec_csr) | CSR sparse matrix-vector product |
  | [`04_prefix_scan_csr_build`](examples/04_prefix_scan_csr_build) | `exclusive_scan` for sparsity-pattern assembly |
  | [`05_residual_poisson`](examples/05_residual_poisson) | fused SpMV + residual, `r = b - A*x` |
  | [`06_cg_solver`](examples/06_cg_solver) | a complete Conjugate Gradient Krylov solver |
  | [`unstructured_fv_cfd_solver`](examples/unstructured_fv_cfd_solver) | a real Euler mesh solve: Roe-flux residual + matrix-free block-Jacobi implicit update, single- vs double-precision Jacobian storage |

## Building the examples

```sh
cmake -S . -B build -DPORTABLE_BACKEND=CPU        # or CUDA, or HIP
cmake --build build -j
./build/examples/06_cg_solver
```

See [`docs/getting-started.md`](docs/getting-started.md) for CUDA/HIP build
flags (architecture selection, etc.) and for the no-CMake compiler
invocations.

## Documentation

- [Getting Started](docs/getting-started.md)
- [API Reference](docs/api-reference.md)

## Contributing

Issues and PRs welcome — in particular, more examples (e.g. structured-grid
stencils, unstructured FEA assembly, GMRES/BiCGStab) are a great way to
contribute. Please keep new examples self-contained (single `main.cpp`,
CPU-verifiable correctness check, no external dependencies) so they build in
the same CMake/CI setup as the existing ones.

## License

[MIT](LICENSE)
