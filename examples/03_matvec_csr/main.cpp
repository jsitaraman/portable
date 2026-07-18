// 03_matvec_csr — sparse matrix-vector product (SpMV) in CSR format.
//
// CFD and FEA discretizations produce sparse operators, not dense ones — this
// is the single most important primitive for a solver residual/Krylov loop.
// Because CSR is row-major, one GPU thread (or one CPU loop iteration) per
// row is enough: no atomics or scatter are needed for the matvec itself.
//
// The example matrix is the classic 1D Poisson (finite-difference / linear
// FEA) operator: tridiag(-1, 2, -1), assembled on the host once and uploaded.

#include "portable.hpp"
#include <cstdio>
#include <vector>

struct CSR {
    std::vector<int>    row_ptr;
    std::vector<int>    col_idx;
    std::vector<double> vals;
};

// A = tridiag(-1, 2, -1), size N x N (homogeneous Dirichlet boundary rows).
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
    double* d_y       = portable_alloc<double>(N, DEVICE_MEM);

    portable_memcpy(d_row_ptr, A.row_ptr.data(), (N + 1) * sizeof(int));
    portable_memcpy(d_col_idx, A.col_idx.data(), nnz * sizeof(int));
    portable_memcpy(d_vals,    A.vals.data(),    nnz * sizeof(double));

    parallel_for("init_x", N, DEVICE_LAMBDA(int i) { d_x[i] = 1.0; });
    device_fence();

    // y = A * x — one thread per row, no atomics needed for CSR SpMV.
    parallel_for("spmv", N, DEVICE_LAMBDA(int row) {
        double acc = 0.0;
        for (int k = d_row_ptr[row]; k < d_row_ptr[row + 1]; ++k)
            acc += d_vals[k] * d_x[d_col_idx[k]];
        d_y[row] = acc;
    });
    device_fence();

    std::vector<double> h_y(N);
    portable_memcpy(h_y.data(), d_y, N * sizeof(double));

    // With x == all ones: interior rows of tridiag(-1,2,-1) sum to 0,
    // boundary rows (missing one neighbor) sum to 1.
    double max_err = 0.0;
    for (int i = 0; i < N; ++i) {
        double expect = (i == 0 || i == N - 1) ? 1.0 : 0.0;
        max_err = std::max(max_err, std::fabs(h_y[i] - expect));
    }
    std::printf("[matvec_csr] backend=%s  N=%d  nnz=%d  max_err=%e\n",
                on_device() ? "GPU" : "CPU", N, nnz, max_err);

    portable_free(d_row_ptr, DEVICE_MEM);
    portable_free(d_col_idx, DEVICE_MEM);
    portable_free(d_vals, DEVICE_MEM);
    portable_free(d_x, DEVICE_MEM);
    portable_free(d_y, DEVICE_MEM);

    return (max_err < 1e-9) ? 0 : 1;
}
