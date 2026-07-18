#pragma once
// ===========================================================================
//  portable.hpp  —  Minimal performance-portability layer
//
//  Compile-time backend selection via preprocessor:
//    -DBACKEND_CUDA     NVIDIA GPU  (compile with nvcc --expt-extended-lambda)
//    -DBACKEND_HIP      AMD GPU     (compile with hipcc)
//    (default)          CPU / OpenMP
//
//  Provides:
//    PORTABLE_FUNCTION               __host__ __device__  or  nothing
//    DEVICE_LAMBDA                   [=] __device__       or  [=]
//    on_device()                     constexpr bool — true when a GPU backend is active
//    PORTABLE_IF_GPU(use_gpu)        if(use_gpu) on GPU builds; optimised-away on CPU
//
//    -- Memory management --
//    HOST_MEM / UNIFIED_MEM / PINNED_MEM / DEVICE_MEM  space-ID constants
//    portable_alloc<T>(n, space)     allocate n elements in given memory space
//    portable_free(ptr, space)       matching deallocation
//    portable_memspace_move(src,n,src_sp,dst_sp)  copy to a different memory space
//    portable_memcpy(dst, src, bytes)             raw byte copy, direction auto-detected
//    DeviceArray<T>                  RAII wrapper (allocates in DEVICE_MEM)
//
//    -- Parallel primitives --
//    parallel_for(tag, N, f)          1-D parallel dispatch over [0,N)
//    parallel_fill(ptr, val, N)       fill array with scalar
//    parallel_reduce_sum(tag, N, f)   → double  (f: index→value lambda)
//    parallel_reduce_sum(tag, N, arr) → double  (arr: raw device pointer)
//    parallel_reduce_min / parallel_reduce_max   (same two overloads each)
//    portable_index_t                 int alias for use inside kernels
//    inclusive_scan(ptr, N)           in-place inclusive prefix sum (int or double)
//    exclusive_scan(ptr, N)           in-place exclusive prefix sum (int or double)
//
//    -- Atomics (for use inside DEVICE_LAMBDA) --
//    portable_atomic_add(ptr, val)
//    portable_atomic_min(ptr, val)
//    portable_atomic_max(ptr, val)
//
//    device_fence()                   synchronise device (no-op on CPU)
//
//  No third-party libraries — only vendor compilers + OpenMP.
// ===========================================================================

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>

// ─── Backend detection ───────────────────────────────────────────────────────
// BACKEND_CUDA / BACKEND_HIP guard host-callable GPU APIs (cudaMalloc etc.)
// and are defined for every translation unit in the project.
//
// __CUDACC__ / __HIPCC__ are only defined when nvcc / hipcc is actually
// compiling a translation unit.  Device code (kernels, <<<>>>, atomics) must
// be guarded by __CUDACC__ / __HIPCC__ so that plain C++ files which happen to
// have BACKEND_CUDA defined do not see syntax that g++ cannot parse.

#if defined(BACKEND_CUDA)
  #include <cuda_runtime.h>
  #define GPU_CHECK(call) do { \
      cudaError_t _e = (call); \
      if (_e != cudaSuccess) { \
          fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__, \
                  cudaGetErrorString(_e)); std::exit(1); } \
  } while(0)
#elif defined(BACKEND_HIP)
  #include <hip/hip_runtime.h>
  #define GPU_CHECK(call) do { \
      hipError_t _e = (call); \
      if (_e != hipSuccess) { \
          fprintf(stderr,"HIP error %s:%d: %s\n",__FILE__,__LINE__, \
                  hipGetErrorString(_e)); std::exit(1); } \
  } while(0)
#else
  #include <omp.h>
#endif

// PORTABLE_FUNCTION / DEVICE_LAMBDA need __host__ __device__ only when nvcc
// or hipcc is doing the compilation.
#if defined(__CUDACC__) || defined(__HIPCC__)
  #define PORTABLE_FUNCTION __host__ __device__
  #define DEVICE_LAMBDA     [=] __device__
#else
  #define PORTABLE_FUNCTION
  #define DEVICE_LAMBDA [=]
#endif

#define PORTABLE_INLINE PORTABLE_FUNCTION inline

// Index type used inside DEVICE_LAMBDA
using portable_index_t = int;

// ─── Runtime device flag ─────────────────────────────────────────────────────
#if defined(BACKEND_CUDA) || defined(BACKEND_HIP)
  inline constexpr bool on_device() { return true; }
  #define PORTABLE_IF_GPU(use_gpu) if (use_gpu)
#else
  inline constexpr bool on_device() { return false; }
  #define PORTABLE_IF_GPU(use_gpu) if (false)
#endif

// ═══════════════════════════════════════════════════════════════════════════════
//  Memory space constants + raw-pointer allocator
// ═══════════════════════════════════════════════════════════════════════════════
static constexpr int HOST_MEM    = 0;
static constexpr int UNIFIED_MEM = 1;
static constexpr int PINNED_MEM  = 2;
static constexpr int DEVICE_MEM  = 3;

// Named accessors, provided as a readable alternative to the raw constants.
inline int host_mem_space()    { return HOST_MEM;    }
inline int unified_mem_space() { return UNIFIED_MEM; }
inline int pinned_mem_space()  { return PINNED_MEM;  }
inline int device_mem_space()  { return DEVICE_MEM;  }

template<typename T>
T* portable_alloc(int n, int space = HOST_MEM) {
    void* ptr = nullptr;
    switch (space) {
        case UNIFIED_MEM:
#if defined(BACKEND_CUDA)
            GPU_CHECK(cudaMallocManaged(&ptr, (size_t)n * sizeof(T)));
#elif defined(BACKEND_HIP)
            GPU_CHECK(hipMallocManaged(&ptr, (size_t)n * sizeof(T)));
#else
            ptr = new T[n]();
#endif
            break;
        case PINNED_MEM:
#if defined(BACKEND_CUDA)
            GPU_CHECK(cudaMallocHost(&ptr, (size_t)n * sizeof(T)));
#elif defined(BACKEND_HIP)
            GPU_CHECK(hipHostMalloc(&ptr, (size_t)n * sizeof(T), hipHostMallocMapped));
#else
            ptr = new T[n]();
#endif
            break;
        case DEVICE_MEM:
#if defined(BACKEND_CUDA)
            // Use a stream-ordered memory pool instead of cudaMalloc.
            // cudaMallocManaged (in external code) can be freed and its VA recycled
            // by cudaMalloc into this pool's device allocations; CUDA's UVM driver
            // retains stale page-table entries for that VA and SIGSEGV on any access
            // (cudaMemcpy or device kernel).  Pool allocations come from
            // cuMemAddressReserve — a completely separate VA range from UVM — so
            // they can never collide with formerly-managed addresses.
            {
                static cudaMemPool_t s_pool = nullptr;
                if (!s_pool) {
                    int dev = 0; GPU_CHECK(cudaGetDevice(&dev));
                    GPU_CHECK(cudaDeviceGetDefaultMemPool(&s_pool, dev));
                }
                GPU_CHECK(cudaMallocFromPoolAsync(&ptr, (size_t)n * sizeof(T),
                                                 s_pool, (cudaStream_t)0));
            }
#elif defined(BACKEND_HIP)
            GPU_CHECK(hipMalloc(&ptr, (size_t)n * sizeof(T)));
#else
            ptr = new T[n]();
#endif
            break;
        default:  // HOST_MEM
            ptr = ::operator new((size_t)n * sizeof(T));
            break;
    }
    return static_cast<T*>(ptr);
}

template<typename T>
void portable_free(T* ptr, int space = HOST_MEM) {
    if (!ptr) return;
    switch (space) {
        case PINNED_MEM:
#if defined(BACKEND_CUDA)
            cudaFreeHost(ptr);
#elif defined(BACKEND_HIP)
            hipHostFree(ptr);
#else
            delete[] ptr;
#endif
            break;
        case UNIFIED_MEM:
#if defined(BACKEND_CUDA)
            GPU_CHECK(cudaFree(ptr));
#elif defined(BACKEND_HIP)
            GPU_CHECK(hipFree(ptr));
#else
            delete[] ptr;
#endif
            break;
        case DEVICE_MEM:
#if defined(BACKEND_CUDA)
            // Synchronize first so any pending kernel errors surface here rather
            // than appearing as a spurious error on the cudaFreeAsync call itself.
            GPU_CHECK(cudaDeviceSynchronize());
            // Must pair with cudaMallocFromPoolAsync in portable_alloc.
            GPU_CHECK(cudaFreeAsync(ptr, (cudaStream_t)0));
#elif defined(BACKEND_HIP)
            hipFree(ptr);
#else
            delete[] ptr;
#endif
            break;
        default:  // HOST_MEM
            ::operator delete(ptr);
            break;
    }
}

// Copy src (n elements) into a freshly allocated buffer in dst_space.
// Caller retains ownership of src and must free the returned pointer when done.
template<typename T>
T* portable_memspace_move(const T* src, int n, int src_space, int dst_space) {
    T* dst = portable_alloc<T>(n, dst_space);
#if defined(BACKEND_CUDA)
    bool d_dev = (dst_space == DEVICE_MEM || dst_space == UNIFIED_MEM);
    bool s_dev = (src_space == DEVICE_MEM || src_space == UNIFIED_MEM);
    cudaMemcpyKind kind = d_dev ? (s_dev ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice)
                                : (s_dev ? cudaMemcpyDeviceToHost   : cudaMemcpyHostToHost);
    GPU_CHECK(cudaMemcpy(dst, src, (size_t)n * sizeof(T), kind));
#elif defined(BACKEND_HIP)
    bool d_dev = (dst_space == DEVICE_MEM || dst_space == UNIFIED_MEM);
    bool s_dev = (src_space == DEVICE_MEM || src_space == UNIFIED_MEM);
    hipMemcpyKind kind = d_dev ? (s_dev ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice)
                               : (s_dev ? hipMemcpyDeviceToHost   : hipMemcpyHostToHost);
    GPU_CHECK(hipMemcpy(dst, src, (size_t)n * sizeof(T), kind));
#else
    std::memcpy(dst, src, (size_t)n * sizeof(T));
#endif
    return dst;
}


// Copy bytes from src to dst; direction auto-detected.
// Safe to use cudaMemcpyDefault here because pool-based device allocation
// (cudaMallocFromPoolAsync) guarantees device pointers allocated here are never at
// virtual addresses that were previously managed memory, so the UVM page table
// is never stale for any pointer we copy.
inline void portable_memcpy(void* dst, const void* src, size_t bytes) {
#if defined(BACKEND_CUDA)
    GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
#elif defined(BACKEND_HIP)
    GPU_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDefault));
#else
    std::memcpy(dst, src, bytes);
#endif
}

// ═══════════════════════════════════════════════════════════════════════════════
//  DeviceArray<T> — RAII wrapper for DEVICE_MEM
// ═══════════════════════════════════════════════════════════════════════════════
template<typename T>
class DeviceArray {
    T*  ptr_  = nullptr;
    int size_ = 0;

    void free_mem() {
        if (!ptr_) return;
        portable_free(ptr_, DEVICE_MEM);
        ptr_ = nullptr;
    }

public:
    DeviceArray() = default;
    explicit DeviceArray(int n) : size_(n) { ptr_ = portable_alloc<T>(n, DEVICE_MEM); }
    ~DeviceArray() { free_mem(); }

    DeviceArray(DeviceArray&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
        o.ptr_ = nullptr; o.size_ = 0;
    }
    DeviceArray& operator=(DeviceArray&& o) noexcept {
        if (this != &o) { free_mem(); ptr_=o.ptr_; size_=o.size_; o.ptr_=nullptr; o.size_=0; }
        return *this;
    }
    DeviceArray(const DeviceArray&)            = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T*       data()       { return ptr_; }
    const T* data() const { return ptr_; }
    int      size() const { return size_; }

    void copy_from_host(const T* h, int n) {
#if defined(BACKEND_CUDA)
        GPU_CHECK(cudaMemcpy(ptr_, h, (size_t)n*sizeof(T), cudaMemcpyHostToDevice));
#elif defined(BACKEND_HIP)
        GPU_CHECK(hipMemcpy(ptr_, h, (size_t)n*sizeof(T), hipMemcpyHostToDevice));
#else
        std::memcpy(ptr_, h, (size_t)n*sizeof(T));
#endif
    }
    void copy_from_host(const T* h) { copy_from_host(h, size_); }

    void copy_to_host(T* h, int n) const {
#if defined(BACKEND_CUDA)
        GPU_CHECK(cudaMemcpy(h, ptr_, (size_t)n*sizeof(T), cudaMemcpyDeviceToHost));
#elif defined(BACKEND_HIP)
        GPU_CHECK(hipMemcpy(h, ptr_, (size_t)n*sizeof(T), hipMemcpyDeviceToHost));
#else
        std::memcpy(h, ptr_, (size_t)n*sizeof(T));
#endif
    }
    void copy_to_host(T* h) const { copy_to_host(h, size_); }

    void resize(int n) {
        if (n == size_) return;
        free_mem();
        size_ = n;
        ptr_ = portable_alloc<T>(n, DEVICE_MEM);
    }
};

// ═══════════════════════════════════════════════════════════════════════════════
//  Device synchronisation
// ═══════════════════════════════════════════════════════════════════════════════
inline void device_fence() {
#if defined(BACKEND_CUDA)
    GPU_CHECK(cudaDeviceSynchronize());
#elif defined(BACKEND_HIP)
    GPU_CHECK(hipDeviceSynchronize());
#endif
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Atomic operations — safe inside DEVICE_LAMBDA
// ═══════════════════════════════════════════════════════════════════════════════
#if defined(__CUDACC__) || defined(__HIPCC__)

  // All GPU atomics are __device__ only — they are only valid inside kernels.
  template<typename T> __device__ inline T portable_atomic_add(T* p, T v) { return atomicAdd(p, v); }
  template<typename T> __device__ inline T portable_atomic_cas(T* p, T compare, T val) { return atomicCAS(p, compare, val); }

  // uint64_t may be 'unsigned long' on Linux — not the same type as 'unsigned long long'
  // even though both are 64-bit.  Cast explicitly so CUDA/HIP resolves the right overload.
  template<> __device__ inline uint64_t portable_atomic_add(uint64_t* p, uint64_t v) {
      return (uint64_t)atomicAdd(reinterpret_cast<unsigned long long*>(p),
                                 (unsigned long long)v);
  }
  template<> __device__ inline uint64_t portable_atomic_cas(uint64_t* p, uint64_t compare, uint64_t val) {
      return (uint64_t)atomicCAS(reinterpret_cast<unsigned long long*>(p),
                                 (unsigned long long)compare,
                                 (unsigned long long)val);
  }

  // min/max: native for integer types; CAS loop for float and double.
  template<typename T> __device__ inline T portable_atomic_min(T* p, T v) { return atomicMin(p, v); }
  template<typename T> __device__ inline T portable_atomic_max(T* p, T v) { return atomicMax(p, v); }

  template<> __device__ inline float portable_atomic_min(float* p, float v) {
      int* addr = reinterpret_cast<int*>(p);
      int v_bits; memcpy(&v_bits, &v, sizeof(float));
      int old = *addr, assumed;
      do {
          assumed = old;
          float cur; memcpy(&cur, &assumed, sizeof(float));
          if (v >= cur) break;
          old = atomicCAS(addr, assumed, v_bits);
      } while (assumed != old);
      float result; memcpy(&result, &old, sizeof(float)); return result;
  }
  template<> __device__ inline float portable_atomic_max(float* p, float v) {
      int* addr = reinterpret_cast<int*>(p);
      int v_bits; memcpy(&v_bits, &v, sizeof(float));
      int old = *addr, assumed;
      do {
          assumed = old;
          float cur; memcpy(&cur, &assumed, sizeof(float));
          if (v <= cur) break;
          old = atomicCAS(addr, assumed, v_bits);
      } while (assumed != old);
      float result; memcpy(&result, &old, sizeof(float)); return result;
  }
  template<> __device__ inline double portable_atomic_min(double* p, double v) {
      using ULL = unsigned long long int;
      ULL* addr = reinterpret_cast<ULL*>(p);
      ULL v_bits; memcpy(&v_bits, &v, sizeof(double));
      ULL old = *addr, assumed;
      do {
          assumed = old;
          double cur; memcpy(&cur, &assumed, sizeof(double));
          if (v >= cur) break;
          old = atomicCAS(addr, assumed, v_bits);
      } while (assumed != old);
      double result; memcpy(&result, &old, sizeof(double)); return result;
  }
  template<> __device__ inline double portable_atomic_max(double* p, double v) {
      using ULL = unsigned long long int;
      ULL* addr = reinterpret_cast<ULL*>(p);
      ULL v_bits; memcpy(&v_bits, &v, sizeof(double));
      ULL old = *addr, assumed;
      do {
          assumed = old;
          double cur; memcpy(&cur, &assumed, sizeof(double));
          if (v <= cur) break;
          old = atomicCAS(addr, assumed, v_bits);
      } while (assumed != old);
      double result; memcpy(&result, &old, sizeof(double)); return result;
  }

#else  // CPU / OpenMP

  template<typename T> inline T portable_atomic_add(T* p, T v) {
      T old;
      #pragma omp atomic capture
      { old = *p; *p += v; }
      return old;
  }
  template<typename T> inline T portable_atomic_min(T* p, T v) {
      T old;
      #pragma omp critical
      { old = *p; if (v < old) *p = v; }
      return old;
  }
  template<typename T> inline T portable_atomic_max(T* p, T v) {
      T old;
      #pragma omp critical
      { old = *p; if (v > old) *p = v; }
      return old;
  }
  template<typename T> inline T portable_atomic_cas(T* p, T compare, T val) {
      return __sync_val_compare_and_swap(p, compare, val);
  }

#endif

// ═══════════════════════════════════════════════════════════════════════════════
//  parallel_for  —  1-D parallel dispatch over [0, N)
//
//  Usage:
//    double* d = arr.data();
//    parallel_for("tag", N, DEVICE_LAMBDA(int i) { d[i] = 3.14; });
// ═══════════════════════════════════════════════════════════════════════════════
#if defined(__CUDACC__) || defined(__HIPCC__)

template<typename F>
__global__ void _pfor_kernel(int N, F f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) f(i);
}

template<typename F>
inline void parallel_for(const char* /*tag*/, int N, F f) {
    if (N <= 0) return;
    constexpr int BLK = 256;
#if defined(BACKEND_CUDA)
    _pfor_kernel<<<(N+BLK-1)/BLK, BLK>>>(N, f);
#else
    hipLaunchKernelGGL(_pfor_kernel<F>, dim3((N+BLK-1)/BLK), dim3(BLK), 0, 0, N, f);
#endif
}

#else // CPU / OpenMP

template<typename F>
inline void parallel_for(const char* /*tag*/, int N, F f) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) f(i);
}

#endif

// ─── parallel_fill ───────────────────────────────────────────────────────────
// Synchronous so callers can read the array on the host immediately after.
template<typename T>
inline void parallel_fill(T* d, T val, int N) {
    parallel_for("fill", N, DEVICE_LAMBDA(int i) { d[i] = val; });
    device_fence();
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Reductions — parallel_reduce_{sum,min,max}
//
//  f maps an index to a double value.
//  Usage:  double s = parallel_reduce_sum("tag", N, DEVICE_LAMBDA(int i) { return d[i]; });
// ═══════════════════════════════════════════════════════════════════════════════
#if defined(__CUDACC__) || defined(__HIPCC__)

template<typename F>
__global__ void _reduce_sum_kernel(int N, F f, double* partial) {
    __shared__ double s[256];
    int tid = threadIdx.x, gid = blockIdx.x * 256 + tid;
    double acc = 0.0;
    for (int i = gid; i < N; i += blockDim.x * gridDim.x) acc += f(i);
    s[tid] = acc;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) s[tid] += s[tid + w];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = s[0];
}

template<typename F>
__global__ void _reduce_min_kernel(int N, F f, double* partial) {
    __shared__ double s[256];
    int tid = threadIdx.x, gid = blockIdx.x * 256 + tid;
    double acc = 1.0e300;
    for (int i = gid; i < N; i += blockDim.x * gridDim.x) acc = min(acc, f(i));
    s[tid] = acc;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) s[tid] = min(s[tid], s[tid + w]);
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = s[0];
}

template<typename F>
__global__ void _reduce_max_kernel(int N, F f, double* partial) {
    __shared__ double s[256];
    int tid = threadIdx.x, gid = blockIdx.x * 256 + tid;
    double acc = -1.0e300;
    for (int i = gid; i < N; i += blockDim.x * gridDim.x) acc = max(acc, f(i));
    s[tid] = acc;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (tid < w) s[tid] = max(s[tid], s[tid + w]);
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = s[0];
}

namespace _portable_detail {
    // Launch a reduction kernel and return the final scalar.
    // nblk capped at 1024 so partial[] fits in a local vector; the kernel
    // uses a grid-stride loop to handle N > 1024*256 correctly.
    template<typename F, typename Kernel>
    double reduce_gpu(int N, F f, Kernel k, double identity) {
        if (N <= 0) return identity;
        constexpr int BLK = 256;
        const int nblk = std::min((N + BLK - 1) / BLK, 1024);
        double* d_part;
#if defined(BACKEND_CUDA)
        GPU_CHECK(cudaMalloc(&d_part, (size_t)nblk * sizeof(double)));
        k<<<nblk, BLK>>>(N, f, d_part);
        GPU_CHECK(cudaDeviceSynchronize());
#else
        GPU_CHECK(hipMalloc(&d_part, (size_t)nblk * sizeof(double)));
        k(nblk, BLK, N, f, d_part);      // called via lambda wrapper below
        GPU_CHECK(hipDeviceSynchronize());
#endif
        std::vector<double> h(nblk);
#if defined(BACKEND_CUDA)
        GPU_CHECK(cudaMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), cudaMemcpyDeviceToHost));
        cudaFree(d_part);
#else
        GPU_CHECK(hipMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), hipMemcpyDeviceToHost));
        hipFree(d_part);
#endif
        // final accumulation on the host
        return h[0];  // placeholder; see per-op wrappers below
    }
}

template<typename F>
double parallel_reduce_sum(const char* /*tag*/, int N, F f) {
    if (N <= 0) return 0.0;
    constexpr int BLK = 256;
    const int nblk = std::min((N + BLK - 1) / BLK, 1024);
    double* d_part;
#if defined(BACKEND_CUDA)
    GPU_CHECK(cudaMalloc(&d_part, (size_t)nblk * sizeof(double)));
    _reduce_sum_kernel<<<nblk, BLK>>>(N, f, d_part);
    GPU_CHECK(cudaDeviceSynchronize());
    std::vector<double> h(nblk);
    GPU_CHECK(cudaMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_part);
#else
    GPU_CHECK(hipMalloc(&d_part, (size_t)nblk * sizeof(double)));
    hipLaunchKernelGGL(_reduce_sum_kernel<F>, dim3(nblk), dim3(BLK), 0, 0, N, f, d_part);
    GPU_CHECK(hipDeviceSynchronize());
    std::vector<double> h(nblk);
    GPU_CHECK(hipMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), hipMemcpyDeviceToHost));
    hipFree(d_part);
#endif
    double r = 0.0; for (auto v : h) r += v; return r;
}

template<typename F>
double parallel_reduce_min(const char* /*tag*/, int N, F f) {
    if (N <= 0) return 1.0e300;
    constexpr int BLK = 256;
    const int nblk = std::min((N + BLK - 1) / BLK, 1024);
    double* d_part;
#if defined(BACKEND_CUDA)
    GPU_CHECK(cudaMalloc(&d_part, (size_t)nblk * sizeof(double)));
    _reduce_min_kernel<<<nblk, BLK>>>(N, f, d_part);
    GPU_CHECK(cudaDeviceSynchronize());
    std::vector<double> h(nblk);
    GPU_CHECK(cudaMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_part);
#else
    GPU_CHECK(hipMalloc(&d_part, (size_t)nblk * sizeof(double)));
    hipLaunchKernelGGL(_reduce_min_kernel<F>, dim3(nblk), dim3(BLK), 0, 0, N, f, d_part);
    GPU_CHECK(hipDeviceSynchronize());
    std::vector<double> h(nblk);
    GPU_CHECK(hipMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), hipMemcpyDeviceToHost));
    hipFree(d_part);
#endif
    double r = 1.0e300; for (auto v : h) r = std::min(r, v); return r;
}

template<typename F>
double parallel_reduce_max(const char* /*tag*/, int N, F f) {
    if (N <= 0) return -1.0e300;
    constexpr int BLK = 256;
    const int nblk = std::min((N + BLK - 1) / BLK, 1024);
    double* d_part;
#if defined(BACKEND_CUDA)
    GPU_CHECK(cudaMalloc(&d_part, (size_t)nblk * sizeof(double)));
    _reduce_max_kernel<<<nblk, BLK>>>(N, f, d_part);
    GPU_CHECK(cudaDeviceSynchronize());
    std::vector<double> h(nblk);
    GPU_CHECK(cudaMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_part);
#else
    GPU_CHECK(hipMalloc(&d_part, (size_t)nblk * sizeof(double)));
    hipLaunchKernelGGL(_reduce_max_kernel<F>, dim3(nblk), dim3(BLK), 0, 0, N, f, d_part);
    GPU_CHECK(hipDeviceSynchronize());
    std::vector<double> h(nblk);
    GPU_CHECK(hipMemcpy(h.data(), d_part, (size_t)nblk*sizeof(double), hipMemcpyDeviceToHost));
    hipFree(d_part);
#endif
    double r = -1.0e300; for (auto v : h) r = std::max(r, v); return r;
}

#else // CPU / OpenMP

template<typename F>
double parallel_reduce_sum(const char* /*tag*/, int N, F f) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (int i = 0; i < N; ++i) s += f(i);
    return s;
}

template<typename F>
double parallel_reduce_min(const char* /*tag*/, int N, F f) {
    double m = 1.0e300;
    #pragma omp parallel for reduction(min:m) schedule(static)
    for (int i = 0; i < N; ++i) m = std::min(m, f(i));
    return m;
}

template<typename F>
double parallel_reduce_max(const char* /*tag*/, int N, F f) {
    double m = -1.0e300;
    #pragma omp parallel for reduction(max:m) schedule(static)
    for (int i = 0; i < N; ++i) m = std::max(m, f(i));
    return m;
}

#endif

// Array-based reduce overloads — sum/min/max over a raw array, no lambda needed.
// These wrap the lambda form so call sites need no lambda boilerplate.
template<typename T>
inline double parallel_reduce_sum(const char* tag, int N, T* arr) {
    T* a = arr;
    return parallel_reduce_sum(tag, N, DEVICE_LAMBDA(int i) { return (double)a[i]; });
}
template<typename T>
inline double parallel_reduce_min(const char* tag, int N, T* arr) {
    T* a = arr;
    return parallel_reduce_min(tag, N, DEVICE_LAMBDA(int i) { return (double)a[i]; });
}
template<typename T>
inline double parallel_reduce_max(const char* tag, int N, T* arr) {
    T* a = arr;
    return parallel_reduce_max(tag, N, DEVICE_LAMBDA(int i) { return (double)a[i]; });
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Prefix scans — inclusive_scan<T>(ptr, N) / exclusive_scan<T>(ptr, N)
//
//  Operate in-place on a raw device pointer (or host pointer on CPU builds).
//  T must be int or double.
//
//  GPU algorithm — Blelloch work-efficient scan (O(N) work, O(log N) depth):
//    Each block runs upsweep + downsweep in shared memory and stores its
//    inclusive block sum.  For multi-block arrays the block sums are
//    recursively exclusive-scanned, then added back as offsets — all on the
//    GPU with no CPU round-trip.  Inclusive and exclusive share one kernel
//    (compile-time INCLUSIVE template parameter).
//
//  Requires modern ROCm (5.x+) for HIP <<<>>> launch syntax.
// ═══════════════════════════════════════════════════════════════════════════════
#if defined(__CUDACC__) || defined(__HIPCC__)

static constexpr int SCAN_TPB = 1024;

// Workspace needed (in elements of T) for an N-element scan.
inline int _scan_wrk_size(int N) {
    int total = 0, n = N;
    do { n = (n + SCAN_TPB - 1) / SCAN_TPB; total += n; } while (n > 1);
    return total;
}

// Blelloch block scan.  Writes inclusive or exclusive result in-place.
// block_sums[blockIdx.x] always receives the inclusive sum of the block.
template<typename T, bool INCLUSIVE>
__global__ void _blelloch_kernel(T* data, int n, T* block_sums) {
    __shared__ T s[SCAN_TPB];
    int tid = threadIdx.x;
    int gid = blockIdx.x * SCAN_TPB + tid;

    T orig = (gid < n) ? data[gid] : T(0);
    s[tid] = orig;
    __syncthreads();

    // Upsweep (reduction tree)
    for (int stride = 1; stride < SCAN_TPB; stride <<= 1) {
        int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < SCAN_TPB) s[idx] += s[idx - stride];
        __syncthreads();
    }

    // Root → 0, then downsweep
    if (tid == SCAN_TPB - 1) s[tid] = T(0);
    __syncthreads();

    for (int stride = SCAN_TPB >> 1; stride >= 1; stride >>= 1) {
        int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < SCAN_TPB) {
            T tmp = s[idx - stride];
            s[idx - stride] = s[idx];
            s[idx] += tmp;
        }
        __syncthreads();
    }

    // Write result; block sum = exclusive[last] + original[last]
    if (gid < n)
        data[gid] = INCLUSIVE ? (s[tid] + orig) : s[tid];
    if (tid == SCAN_TPB - 1)
        block_sums[blockIdx.x] = s[tid] + orig;
}

// Add per-block prefix offset to blocks 1..nblk-1 (block 0 needs no offset).
template<typename T>
__global__ void _add_offsets_kernel(T* data, int n, const T* sums) {
    int blk = blockIdx.x + 1;          // blockIdx 0 → data block 1
    int gid = blk * SCAN_TPB + threadIdx.x;
    if (gid < n) data[gid] += sums[blk];
}

// Internal recursive implementation; d_wrk must have _scan_wrk_size(N) elements.
template<typename T, bool INCLUSIVE>
void _blelloch_impl(T* d_data, int N, T* d_wrk) {
    int nblk = (N + SCAN_TPB - 1) / SCAN_TPB;
    T* d_sums = d_wrk;

    _blelloch_kernel<T, INCLUSIVE><<<nblk, SCAN_TPB>>>(d_data, N, d_sums);

    if (nblk > 1) {
        // Exclusive scan of block sums (recurse), then add offsets
        _blelloch_impl<T, false>(d_sums, nblk, d_wrk + nblk);
        _add_offsets_kernel<T><<<nblk - 1, SCAN_TPB>>>(d_data, N, d_sums);
    }
}

template<typename T>
void inclusive_scan(T* d_data, int N) {
    if (N <= 0) return;
    T* d_wrk = portable_alloc<T>(_scan_wrk_size(N), DEVICE_MEM);
    _blelloch_impl<T, true>(d_data, N, d_wrk);
    device_fence();  // wait for all scan kernels before freeing workspace
    portable_free(d_wrk, DEVICE_MEM);
}

template<typename T>
void exclusive_scan(T* d_data, int N) {
    if (N <= 0) return;
    T* d_wrk = portable_alloc<T>(_scan_wrk_size(N), DEVICE_MEM);
    _blelloch_impl<T, false>(d_data, N, d_wrk);
    device_fence();  // wait for all scan kernels before freeing workspace
    portable_free(d_wrk, DEVICE_MEM);
}

#else // CPU — serial (prefix scan has data dependency, no parallelism)

template<typename T>
void inclusive_scan(T* data, int N) {
    for (int i = 1; i < N; ++i) data[i] += data[i-1];
}

template<typename T>
void exclusive_scan(T* data, int N) {
    T sum = T(0);
    for (int i = 0; i < N; ++i) { T prev = data[i]; data[i] = sum; sum += prev; }
}

#endif
