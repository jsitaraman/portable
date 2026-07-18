// 05_residual_poisson — the per-iteration residual evaluation at the heart
// of any CFD/FEA implicit solver:
//
//   r = b - A*x
//
// This fuses the CSR SpMV and the vector subtraction into a single
// parallel_for so the residual is computed with one kernel launch (rather
// than a matvec followed by a separate AXPY), then reduces ||r||_2. This is
// exactly the kind of kernel that dominates the cost of a nonlinear/implicit
// CFD or FEA time step, and it is the building block 06_cg_solver iterates on.

#include "portable.hpp"
#include <cstdio>
#include <cmath>
#include <vector>

struct CSR {
    std::vector<int>    row_ptr;
    std::vector<int>    col_idx;
    std::vector<double> vals;
};

static CSR build_poisson1d(int N) {
    CSR A;
    A.row_ptr.resize(N + 1);
    A.row_ptr[0] = 0;
    for (int i = 0; i < N; ++i) {
        int nnz = 1 + (i > 0 ? 1 : 0) + (i < N - 1 ? 1 : 0);
        A.row_ptr[i + 1] = A.row_ptr[i] + nnz;
    }
    A.col_idx.resize(A.row_ptr[N]);
    A.vals.resize(A.row_ptr[N]);
    for (int i = 0; i < N; ++i) {
        int k = A.row_ptr[i];
        if (i > 0)     { A.col_idx[k] = i - 1; A.vals[k] = -1.0; ++k; }
                         A.col_idx[k] = i;     A.vals[k] =  2.0; ++k;
        if (i < N - 1) { A.col_idx[k] = i + 1; A.vals[k] = -1.0; ++k; }
    }
    return A;
}

int main() {
    const int N = 1 << 16;
    CSR A = build_poisson1d(N);
    const int nnz = (int)A.vals.size();

    int*    d_row_ptr = portable_alloc<int>(N + 1, DEVICE_MEM);
    int*    d_col_idx = portable_alloc<int>(nnz, DEVICE_MEM);
    double* d_vals    = portable_alloc<double>(nnz, DEVICE_MEM);
    double* d_x       = portable_alloc<double>(N, DEVICE_MEM);
    double* d_b       = portable_alloc<double>(N, DEVICE_MEM);
    double* d_r       = portable_alloc<double>(N, DEVICE_MEM);

    portable_memcpy(d_row_ptr, A.row_ptr.data(), (N + 1) * sizeof(int));
    portable_memcpy(d_col_idx, A.col_idx.data(), nnz * sizeof(int));
    portable_memcpy(d_vals,    A.vals.data(),    nnz * sizeof(double));

    // RHS b = 1 everywhere; initial guess x = 0  ->  r = b - A*0 = b
    parallel_for("init", N, DEVICE_LAMBDA(int i) { d_b[i] = 1.0; d_x[i] = 0.0; });
    device_fence();

    // Fused residual kernel: r_i = b_i - (A*x)_i
    parallel_for("residual", N, DEVICE_LAMBDA(int row) {
        double ax = 0.0;
        for (int k = d_row_ptr[row]; k < d_row_ptr[row + 1]; ++k)
            ax += d_vals[k] * d_x[d_col_idx[k]];
        d_r[row] = d_b[row] - ax;
    });
    device_fence();

    double resid_norm = std::sqrt(parallel_reduce_sum("resid_norm", N,
        DEVICE_LAMBDA(int i) { return d_r[i] * d_r[i]; }));

    double expected = std::sqrt((double)N);   // x=0 so r=b=1 everywhere
    std::printf("[residual_poisson] backend=%s  ||r||_2=%.6f  expected=%.6f\n",
                on_device() ? "GPU" : "CPU", resid_norm, expected);

    portable_free(d_row_ptr, DEVICE_MEM);
    portable_free(d_col_idx, DEVICE_MEM);
    portable_free(d_vals, DEVICE_MEM);
    portable_free(d_x, DEVICE_MEM);
    portable_free(d_b, DEVICE_MEM);
    portable_free(d_r, DEVICE_MEM);

    return (std::fabs(resid_norm - expected) < 1e-6) ? 0 : 1;
}
