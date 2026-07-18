# Getting Started

`portable` is a single header (`portable.hpp`) that gives you a small set of
parallel primitives — allocation, `parallel_for`, reductions, scans, atomics —
that compile unmodified against three backends:

| Backend | Enable with          | What runs                     |
|---------|----------------------|--------------------------------|
| CPU     | (default)             | OpenMP                         |
| CUDA    | `-DBACKEND_CUDA`      | NVIDIA GPU, compiled with `nvcc` |
| HIP     | `-DBACKEND_HIP`       | AMD GPU, compiled with `hipcc`   |

There is no runtime dependency beyond the vendor compiler + OpenMP. You only
need `portable.hpp` (optionally `prtbl.hpp`, see [below](#prtbl-an-optional-convenience-layer)) — drop it into your
project's include path and `#include` it.

## Building the examples

### CPU (OpenMP)

```sh
cmake -S . -B build -DPORTABLE_BACKEND=CPU
cmake --build build -j
./build/examples/01_vector_add
```

### CUDA

```sh
cmake -S . -B build -DPORTABLE_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
./build/examples/01_vector_add
```

Adjust `CMAKE_CUDA_ARCHITECTURES` to your GPU's compute capability (e.g. `70`
for V100, `80` for A100, `90` for H100).

### HIP

```sh
cmake -S . -B build -DPORTABLE_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx90a
cmake --build build -j
./build/examples/01_vector_add
```

### Without CMake

Every example is a single `.cpp` file with no other dependencies, so you can
always invoke the compiler directly:

```sh
# CPU
g++ -O2 -std=c++17 -fopenmp -I. examples/01_vector_add/main.cpp -o vector_add

# CUDA
nvcc -O2 -std=c++17 --expt-extended-lambda -DBACKEND_CUDA -I. \
     examples/01_vector_add/main.cpp -o vector_add -x cu

# HIP
hipcc -O2 -std=c++17 -DBACKEND_HIP -I. examples/01_vector_add/main.cpp -o vector_add
```

## The core pattern

Every example follows the same shape:

```cpp
#include "portable.hpp"

int main() {
    double* x = portable_alloc<double>(N, DEVICE_MEM);

    parallel_for("fill", N, DEVICE_LAMBDA(int i) {
        x[i] = (double)i;
    });
    device_fence();

    double sum = parallel_reduce_sum("sum", N, DEVICE_LAMBDA(int i) { return x[i]; });

    portable_free(x, DEVICE_MEM);
}
```

- `portable_alloc<T>(n, space)` / `portable_free(ptr, space)` — allocate/free
  in one of `HOST_MEM`, `UNIFIED_MEM`, `PINNED_MEM`, `DEVICE_MEM`.
- `DEVICE_LAMBDA` expands to `[=] __device__` on CUDA/HIP and `[=]` on CPU —
  write the lambda once, it becomes a device closure only when needed.
- `parallel_for(tag, N, f)` dispatches `f(i)` for `i` in `[0, N)`.
- `device_fence()` synchronizes the device (no-op on CPU) — call it after any
  `parallel_for`/`parallel_fill` whose results you read back immediately.
- `portable_memcpy(dst, src, bytes)` copies between any two spaces (host,
  device, or mixed) with the copy direction inferred automatically.

See [`api-reference.md`](api-reference.md) for the full primitive list and
[`examples/`](../examples) for progressively larger, runnable programs.

## Example index

| Example | Primitives shown |
|---|---|
| [`01_vector_add`](../examples/01_vector_add) | `portable_alloc`, `parallel_for`, AXPY |
| [`02_dot_and_norm`](../examples/02_dot_and_norm) | `parallel_reduce_sum/min/max` |
| [`03_matvec_csr`](../examples/03_matvec_csr) | CSR sparse matrix-vector product |
| [`04_prefix_scan_csr_build`](../examples/04_prefix_scan_csr_build) | `exclusive_scan` for sparsity-pattern assembly |
| [`05_residual_poisson`](../examples/05_residual_poisson) | fused SpMV + residual (`r = b - A*x`) |
| [`06_cg_solver`](../examples/06_cg_solver) | full Conjugate Gradient Krylov solver |

## prtbl: an optional convenience layer

`prtbl.hpp` is a thin wrapper namespace (`prtbl::`) built on top of
`portable.hpp`. It exists for teams migrating a codebase that already used a
similarly-shaped legacy execution-policy API: it adds an allocation registry so `prtbl::deallocate` and
`prtbl::memSpaceMove` don't require the caller to track which memory space a
pointer lives in. New projects should generally just use `portable.hpp`
directly — the examples in this repo do — and reach for `prtbl.hpp` only if
that migration-shim ergonomic is what you need.
