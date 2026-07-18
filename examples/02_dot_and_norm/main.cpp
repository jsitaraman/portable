// 02_dot_and_norm — reductions.
//
// Krylov solvers (CG, GMRES, BiCGStab, ...) are built almost entirely out of
// dot products and norms between the AXPY steps. This example shows both
// reduction call forms:
//   - lambda form:  parallel_reduce_sum(tag, N, [](int i){ return ...; })
//   - array form:   parallel_reduce_sum(tag, N, T* arr)   (sums the array directly)
// plus parallel_reduce_min / parallel_reduce_max.

#include "portable.hpp"
#include <cstdio>
#include <cmath>

int main() {
    const int N = 1 << 20;

    double* x   = portable_alloc<double>(N, DEVICE_MEM);
    double* y   = portable_alloc<double>(N, DEVICE_MEM);
    double* xsq = portable_alloc<double>(N, DEVICE_MEM);

    parallel_for("init", N, DEVICE_LAMBDA(int i) {
        x[i] = (double)(i % 100) - 50.0;
        y[i] = (double)((i + 7) % 100) - 50.0;
    });
    device_fence();

    // dot(x, y) — lambda-form reduction
    double dot = parallel_reduce_sum("dot", N, DEVICE_LAMBDA(int i) { return x[i] * y[i]; });

    // ||x||_2 — build x[i]^2 with parallel_for, then sum the raw array
    parallel_for("square", N, DEVICE_LAMBDA(int i) { xsq[i] = x[i] * x[i]; });
    device_fence();
    double norm2 = std::sqrt(parallel_reduce_sum("normsq", N, xsq));

    double xmin = parallel_reduce_min("min", N, DEVICE_LAMBDA(int i) { return x[i]; });
    double xmax = parallel_reduce_max("max", N, DEVICE_LAMBDA(int i) { return x[i]; });

    std::printf("[dot_and_norm] backend=%s  dot(x,y)=%.3f  ||x||_2=%.3f  min(x)=%.3f  max(x)=%.3f\n",
                on_device() ? "GPU" : "CPU", dot, norm2, xmin, xmax);

    portable_free(x, DEVICE_MEM);
    portable_free(y, DEVICE_MEM);
    portable_free(xsq, DEVICE_MEM);

    // Sanity check: x[i] ranges over -50..49 in a repeating cycle, so min/max are exact.
    bool ok = (xmin == -50.0) && (xmax == 49.0);
    return ok ? 0 : 1;
}
