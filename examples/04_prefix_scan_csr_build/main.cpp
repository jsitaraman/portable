// 04_prefix_scan_csr_build — exclusive_scan used to assemble a CSR sparsity
// pattern from per-row nonzero counts.
//
// This is the standard FEA/CFD assembly pattern: first count how many
// nonzeros (mesh neighbors) each row needs, then exclusive-scan those counts
// into offsets (row_ptr) before scattering the actual column indices/values.
// On GPU backends this scan is a Blelloch work-efficient scan; on CPU it is
// a serial prefix sum (scans are inherently sequential-dependent, so there is
// no cross-row parallelism to exploit there).

#include "portable.hpp"
#include <cstdio>
#include <vector>

int main() {
    const int N = 1 << 16;

    int* d_counts = portable_alloc<int>(N, DEVICE_MEM);
    parallel_for("counts", N, DEVICE_LAMBDA(int i) {
        // Interior rows connect to 3 neighbors (tridiagonal stencil);
        // boundary rows connect to 2.
        d_counts[i] = (i == 0 || i == N - 1) ? 2 : 3;
    });
    device_fence();

    // The in-place scan below overwrites d_counts, so save the last count
    // first — we need it to compute the final total nnz.
    int last_count = 0;
    portable_memcpy(&last_count, d_counts + (N - 1), sizeof(int));

    int* d_row_ptr = portable_alloc<int>(N + 1, DEVICE_MEM);
    portable_memcpy(d_row_ptr, d_counts, N * sizeof(int));
    exclusive_scan(d_row_ptr, N);   // d_row_ptr[i] = sum(counts[0..i-1])

    int last_offset = 0;
    portable_memcpy(&last_offset, d_row_ptr + (N - 1), sizeof(int));
    int total_nnz = last_offset + last_count;
    portable_memcpy(d_row_ptr + N, &total_nnz, sizeof(int));

    std::vector<int> h_row_ptr(N + 1);
    portable_memcpy(h_row_ptr.data(), d_row_ptr, (N + 1) * sizeof(int));

    int expected_total = 3 * N - 2;   // two boundary rows have one fewer entry
    std::printf("[prefix_scan_csr_build] backend=%s  row_ptr[0..4]=%d %d %d %d %d  "
                "total_nnz=%d (expected %d)\n",
                on_device() ? "GPU" : "CPU",
                h_row_ptr[0], h_row_ptr[1], h_row_ptr[2], h_row_ptr[3], h_row_ptr[4],
                total_nnz, expected_total);

    portable_free(d_counts, DEVICE_MEM);
    portable_free(d_row_ptr, DEVICE_MEM);

    return (total_nnz == expected_total) ? 0 : 1;
}
