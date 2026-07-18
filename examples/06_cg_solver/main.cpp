// 06_cg_solver — a complete Krylov solver (Conjugate Gradient) built entirely
// out of the primitives shown in the previous examples:
//
//   spmv()  — 03_matvec_csr   (CSR sparse matrix-vector product)
//   axpy()  — 01_vector_add   (y = a*x + y)
//   dot()   — 02_dot_and_norm (reduction)
//   the residual pattern from 05_residual_poisson
//
// This solves A*x = b for the SPD 1D Poisson operator tridiag(-1, 2, -1),
// which is representative of the linear systems that show up inside an
// implicit CFD time step or a linear/nonlinear FEA solve. Every vector lives
// in DEVICE_MEM and every operation below is a parallel_for/parallel_reduce —
// the same source runs unmodified on CPU, CUDA, or HIP.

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

// y = A * x
static void spmv(const int* row_ptr, const int* col_idx, const double* vals,
                  const double* x, double* y, int N) {
    parallel_for("spmv", N, DEVICE_LAMBDA(int row) {
        double acc = 0.0;
        for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k)
            acc += vals[k] * x[col_idx[k]];
        y[row] = acc;
    });
    device_fence();
}

// y = a*x + y
static void axpy(double a, const double* x, double* y, int N) {
    parallel_for("axpy", N, DEVICE_LAMBDA(int i) { y[i] = a * x[i] + y[i]; });
    device_fence();
}

static double dot(const double* x, const double* y, int N) {
    return parallel_reduce_sum("dot", N, DEVICE_LAMBDA(int i) { return x[i] * y[i]; });
}

int main() {
    const int N = 256;
    CSR A = build_poisson1d(N);
    const int nnz = (int)A.vals.size();

    int*    d_row_ptr = portable_alloc<int>(N + 1, DEVICE_MEM);
    int*    d_col_idx = portable_alloc<int>(nnz, DEVICE_MEM);
    double* d_vals    = portable_alloc<double>(nnz, DEVICE_MEM);
    portable_memcpy(d_row_ptr, A.row_ptr.data(), (N + 1) * sizeof(int));
    portable_memcpy(d_col_idx, A.col_idx.data(), nnz * sizeof(int));
    portable_memcpy(d_vals,    A.vals.data(),    nnz * sizeof(double));

    double *d_x, *d_b, *d_r, *d_p, *d_Ap;
    d_x  = portable_alloc<double>(N, DEVICE_MEM);
    d_b  = portable_alloc<double>(N, DEVICE_MEM);
    d_r  = portable_alloc<double>(N, DEVICE_MEM);
    d_p  = portable_alloc<double>(N, DEVICE_MEM);
    d_Ap = portable_alloc<double>(N, DEVICE_MEM);

    parallel_for("init", N, DEVICE_LAMBDA(int i) { d_b[i] = 1.0; d_x[i] = 0.0; });
    device_fence();

    // x0 = 0  ->  r0 = b - A*x0 = b ; p0 = r0
    portable_memcpy(d_r, d_b, N * sizeof(double));
    portable_memcpy(d_p, d_r, N * sizeof(double));

    double rr_old = dot(d_r, d_r, N);
    const double rr0 = rr_old;
    const double rel_tol2 = 1e-16 * rr0;
    const int max_iters = 2000;
    int iter = 0;

    for (; iter < max_iters && rr_old > rel_tol2; ++iter) {
        spmv(d_row_ptr, d_col_idx, d_vals, d_p, d_Ap, N);
        double pAp = dot(d_p, d_Ap, N);
        double alpha = rr_old / pAp;

        axpy(alpha, d_p, d_x, N);      // x += alpha * p
        axpy(-alpha, d_Ap, d_r, N);    // r -= alpha * A*p

        double rr_new = dot(d_r, d_r, N);
        double beta = rr_new / rr_old;

        // p = r + beta * p
        parallel_for("update_p", N, DEVICE_LAMBDA(int i) { d_p[i] = d_r[i] + beta * d_p[i]; });
        device_fence();

        rr_old = rr_new;
    }

    std::vector<double> h_x(N);
    portable_memcpy(h_x.data(), d_x, N * sizeof(double));

    std::printf("[cg_solver] backend=%s  N=%d  iters=%d  ||r||_2=%e  x[N/2]=%.4f\n",
                on_device() ? "GPU" : "CPU", N, iter, std::sqrt(rr_old), h_x[N / 2]);

    portable_free(d_row_ptr, DEVICE_MEM);
    portable_free(d_col_idx, DEVICE_MEM);
    portable_free(d_vals, DEVICE_MEM);
    portable_free(d_x, DEVICE_MEM);
    portable_free(d_b, DEVICE_MEM);
    portable_free(d_r, DEVICE_MEM);
    portable_free(d_p, DEVICE_MEM);
    portable_free(d_Ap, DEVICE_MEM);

    return (rr_old <= rel_tol2) ? 0 : 1;
}
