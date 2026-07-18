// 01_vector_add — the "hello world" of performance-portable code: AXPY.
//
//   y = alpha * x + y
//
// Demonstrates: portable_alloc/portable_free, parallel_for, DEVICE_LAMBDA,
// device_fence, portable_memcpy. The same source compiles unmodified for
// CPU/OpenMP, CUDA, or HIP depending on which macro is defined at build time.

#include "portable.hpp"
#include <cstdio>
#include <cmath>

int main() {
    const int N = 1 << 20;
    const double alpha = 2.0;

    double* x = portable_alloc<double>(N, DEVICE_MEM);
    double* y = portable_alloc<double>(N, DEVICE_MEM);

    parallel_for("init", N, DEVICE_LAMBDA(int i) {
        x[i] = 1.0;
        y[i] = (double)i;
    });
    device_fence();

    // y = alpha * x + y
    parallel_for("axpy", N, DEVICE_LAMBDA(int i) {
        y[i] = alpha * x[i] + y[i];
    });
    device_fence();

    std::vector<double> h_y(N);
    portable_memcpy(h_y.data(), y, N * sizeof(double));

    double max_err = 0.0;
    for (int i = 0; i < N; ++i)
        max_err = std::max(max_err, std::fabs(h_y[i] - (alpha + i)));

    std::printf("[vector_add] backend=%s  N=%d  max_err=%e\n",
                on_device() ? "GPU" : "CPU", N, max_err);

    portable_free(x, DEVICE_MEM);
    portable_free(y, DEVICE_MEM);

    return (max_err < 1e-9) ? 0 : 1;
}
