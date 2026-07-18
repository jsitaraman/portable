# API Reference

Everything below lives in `portable.hpp` (global namespace, header-only). The
optional `prtbl::` wrapper is documented at the end.

## Backend macros

| Symbol | Meaning |
|---|---|
| `PORTABLE_FUNCTION` | `__host__ __device__` under `nvcc`/`hipcc`, nothing otherwise. Mark any function callable from both host and device code with this. |
| `PORTABLE_INLINE` | `PORTABLE_FUNCTION inline`. |
| `DEVICE_LAMBDA` | `[=] __device__` under `nvcc`/`hipcc`, `[=]` otherwise. Use as the lambda-introducer for any callable passed to `parallel_for`/reductions/scans. |
| `on_device()` | `constexpr bool`, `true` when compiled with `BACKEND_CUDA`/`BACKEND_HIP`. |
| `PORTABLE_IF_GPU(cond)` | Expands to `if (cond)` on GPU builds, `if (false)` on CPU (so GPU-only branches are compiled out entirely on CPU). |
| `portable_index_t` | `int`. The index type passed into every `parallel_for`/reduction lambda. |

## Memory spaces

```cpp
static constexpr int HOST_MEM    = 0;  // plain host heap
static constexpr int UNIFIED_MEM = 1;  // cudaMallocManaged / hipMallocManaged
static constexpr int PINNED_MEM  = 2;  // page-locked host memory
static constexpr int DEVICE_MEM  = 3;  // device-only memory
```

```cpp
template<typename T> T* portable_alloc(int n, int space = HOST_MEM);
template<typename T> void portable_free(T* ptr, int space = HOST_MEM);
```

Allocate/free `n` elements of `T` in the given space. On CPU builds all four
spaces are backed by ordinary host memory, so the same code compiles and runs
correctly without a GPU.

```cpp
template<typename T>
T* portable_memspace_move(const T* src, int n, int src_space, int dst_space);
```

Allocates a new buffer in `dst_space` and copies `n` elements of `src` into
it. The caller owns both the original and the returned pointer.

```cpp
void portable_memcpy(void* dst, const void* src, size_t bytes);
```

Raw byte copy between any two pointers; the direction (host→device,
device→host, etc.) is inferred automatically, so this is safe to call with
any mix of host and device pointers.

### `DeviceArray<T>` — RAII device buffer

```cpp
DeviceArray<double> a(N);       // allocates N doubles in DEVICE_MEM
a.copy_from_host(host_ptr);     // or copy_from_host(host_ptr, n)
a.copy_to_host(host_ptr);       // or copy_to_host(host_ptr, n)
a.data(); a.size();
a.resize(new_n);                // frees + reallocates
// freed automatically when `a` goes out of scope
```

Move-only (no copy constructor/assignment), so ownership is unambiguous.

## Parallel dispatch

```cpp
template<typename F>
void parallel_for(const char* tag, int N, F f);   // dispatches f(i) for i in [0, N)

template<typename T>
void parallel_fill(T* ptr, T val, int N);         // ptr[i] = val for all i; synchronous
```

`tag` is a human-readable label (currently unused at runtime but reserved for
profiling/NVTX-style annotations — pass a short descriptive string).

`parallel_fill` calls `device_fence()` internally, so the array is safe to
read on the host immediately after it returns.

## Reductions

```cpp
double parallel_reduce_sum(const char* tag, int N, F f);   // f: index -> value
double parallel_reduce_min(const char* tag, int N, F f);
double parallel_reduce_max(const char* tag, int N, F f);

// Array-based overloads — no lambda boilerplate needed:
template<typename T> double parallel_reduce_sum(const char* tag, int N, T* arr);
template<typename T> double parallel_reduce_min(const char* tag, int N, T* arr);
template<typename T> double parallel_reduce_max(const char* tag, int N, T* arr);
```

All reductions return `double` regardless of the input type. `f` maps an
index to a value (equivalent to `arr[i]` for the array-based overloads).

## Scans

```cpp
template<typename T> void inclusive_scan(T* ptr, int N);   // in-place prefix sum
template<typename T> void exclusive_scan(T* ptr, int N);   // in-place, ptr[0] excluded
```

`T` must be `int` or `double`. On GPU backends this is a Blelloch
work-efficient scan (block-level scan + recursive block-sum offsets, entirely
on-device — no CPU round trip). On CPU it's a serial prefix sum, since a scan
has an inherent sequential dependency chain.

Typical use: turn per-row nonzero counts into CSR `row_ptr` offsets during
sparse-matrix assembly (see [`examples/04_prefix_scan_csr_build`](../examples/04_prefix_scan_csr_build)).

## Atomics

Valid **only** inside a `DEVICE_LAMBDA` body (i.e., inside device code on
GPU builds, or inside an OpenMP-parallel region on CPU builds):

```cpp
template<typename T> T portable_atomic_add(T* p, T v);
template<typename T> T portable_atomic_min(T* p, T v);
template<typename T> T portable_atomic_max(T* p, T v);
template<typename T> T portable_atomic_cas(T* p, T compare, T val);
```

All four return the value that was at `*p` *before* the operation applied
(matching `atomicAdd`/`atomicCAS` semantics). `float`/`double` min/max on
CUDA/HIP are implemented as a CAS loop, since there's no native hardware
instruction for floating-point atomic min/max on most architectures.

## Synchronization

```cpp
void device_fence();   // cudaDeviceSynchronize()/hipDeviceSynchronize(); no-op on CPU
```

Call after any `parallel_for` whose output you're about to read (from the
host, or from a dependent kernel that isn't ordered on the same stream).

## `GPU_CHECK`

```cpp
#define GPU_CHECK(call)   // aborts with file:line + error string on CUDA/HIP failure
```

Wrap any raw `cuda*`/`hip*` call you make yourself (outside the primitives
above) for consistent error reporting.

---

## `prtbl::` — optional convenience layer

`prtbl.hpp` sits on top of `portable.hpp` and adds an allocation registry so
you don't have to pass the memory space around by hand:

```cpp
#include "prtbl.hpp"

double* x = prtbl::allocate<double>(N);            // registers {N*sizeof(double), space}
prtbl::for_all<PRTBL_EXEC>("tag", N, DEVICE_LAMBDA(int i) { x[i] = 1.0; });
double s = prtbl::reduce_sum<PRTBL_EXEC>(x, N);
prtbl::deallocate(x);                              // space looked up from the registry, x set to null
```

| `prtbl::` symbol | `portable.hpp` equivalent |
|---|---|
| `allocate<T>(n, space)` / `deallocate(ptr)` | `portable_alloc`/`portable_free`, plus a `{ptr -> {bytes, space}}` registry |
| `memSpaceMove(ptr, dst_space)` | `portable_memspace_move`, space looked up automatically |
| `memCopy(dst, src, bytes)` | `portable_memcpy`, direction resolved via the registry when both pointers are known |
| `for_all<EXEC>(tag, N, f)` | `parallel_for` |
| `fill<T>(ptr, val, N)` | `parallel_fill` |
| `reduce_sum/min/max<EXEC>(arr, N)` | `parallel_reduce_sum/min/max` |
| `inclusive_scan/exclusive_scan<EXEC>(ptr, N)` | `inclusive_scan`/`exclusive_scan` |

`PRTBL_EXEC` is a macro expanding to a dummy execution-policy tag type,
required only because these wrappers are templated on an `EXEC` parameter for
API compatibility with the legacy execution-policy API they were designed to
replace. If you're starting a new project, prefer `portable.hpp` directly — see
[getting-started.md](getting-started.md#prtbl-an-optional-convenience-layer).
