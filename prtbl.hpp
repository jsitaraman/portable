#pragma once
// =============================================================================
//  prtbl.hpp  —  Portable performance layer ("portable" with vowels removed)
//
//  A migration shim for codebases built against a similarly-shaped legacy
//  execution-policy API: mechanical substitution of that API's namespace/
//  macro prefix for `prtbl`/`PRTBL` (plus swapping the old header include for
//  this one, and removing any EXEC_REDUCE conditional-include blocks) gets
//  existing call sites working against this layer with minimal changes.
//
//  Backend selected at compile time:
//    -DBACKEND_CUDA    NVIDIA GPU
//    -DBACKEND_HIP     AMD GPU
//    (default)         CPU / OpenMP
// =============================================================================

#include "portable.hpp"
#include <unordered_map>
#include <cstddef>
#include <cstdint>

// ─── PRTBL_EXEC_REDUCE: satisfies guards left in migrated source files ────────
#ifndef PRTBL_EXEC_REDUCE
#  define PRTBL_EXEC_REDUCE
#endif

// ─── Execution-policy tag ─────────────────────────────────────────────────────
struct _PrtblExecTag {};
#define PRTBL_EXEC _PrtblExecTag

// ─── Macros ───────────────────────────────────────────────────────────────────
#define PRTBL_HOST_DEVICE PORTABLE_FUNCTION
#define PRTBL_LAMBDA      DEVICE_LAMBDA

// PRTBL_IF_DEVICE_EXEC(use_gpu, ifasync, exec, stmt)
// Executes stmt then synchronises the device, replicating the legacy API's
// synchronous ifasync=false behaviour.  device_fence() is a no-op on CPU builds.
#define PRTBL_IF_DEVICE_EXEC(use_gpu, ifasync, exec, ...) __VA_ARGS__; device_fence()

// ─── Allocation registry ──────────────────────────────────────────────────────
// Tracks {size, space} per pointer so prtbl::deallocate and prtbl::memSpaceMove
// work without requiring callers to supply those arguments.
namespace _prtbl_detail {
    struct AllocInfo { std::size_t bytes; int space; };
    inline std::unordered_map<void*, AllocInfo>& registry() {
        static std::unordered_map<void*, AllocInfo> r;
        return r;
    }
    inline void reg_put(void* p, std::size_t bytes, int space) {
        registry()[p] = {bytes, space};
    }
    inline AllocInfo reg_get(void* p) {
        auto it = registry().find(p);
        return (it != registry().end()) ? it->second : AllocInfo{0, HOST_MEM};
    }
    inline void reg_erase(void* p) { registry().erase(p); }

    // Unified memory is freed directly via portable_free (cudaFree).
    // A VA-collision concern once motivated caching freed unified pointers, but
    // device allocations here now use cudaMallocFromPoolAsync whose VA range
    // (cuMemAddressReserve) is completely disjoint from managed memory VAs, so
    // cudaFree on managed pointers is safe.
}

// ─── prtbl:: namespace ────────────────────────────────────────────────────────
namespace prtbl {

    using index_t = portable_index_t;   // int

    // ── Memory space IDs ──────────────────────────────────────────────────────
    inline int getHostMemorySpace()    { return HOST_MEM;    }
    inline int getUnifiedMemorySpace() { return UNIFIED_MEM; }
    inline int getPinnedMemorySpace()  { return PINNED_MEM;  }
    inline int getDeviceMemorySpace()  { return DEVICE_MEM;  }

    // ── Allocation ────────────────────────────────────────────────────────────
    template<typename T>
    T* allocate(int n, int space = HOST_MEM) {
        std::size_t bytes = (std::size_t)n * sizeof(T);
        T* ptr = portable_alloc<T>(n, space);
        _prtbl_detail::reg_put(ptr, bytes, space);
        return ptr;
    }

    template<typename T>
    void deallocate(T*& ptr) {
        if (!ptr) return;
        auto& reg = _prtbl_detail::registry();
        auto it = reg.find(static_cast<void*>(ptr));
        if (it == reg.end()) { ptr = nullptr; return; }
        auto info = it->second;
        reg.erase(it);
        portable_free(ptr, info.space);
        ptr = nullptr;
    }

    // Allocates a copy of ptr in dst_space; original pointer is NOT freed.
    template<typename T>
    T* memSpaceMove(T* ptr, int dst_space) {
        auto info = _prtbl_detail::reg_get(ptr);
        if (info.bytes == 0) return ptr;
        int n = (int)(info.bytes / sizeof(T));
        T* dst = portable_memspace_move(ptr, n, info.space, dst_space);  // explicit direction; both spaces known
        _prtbl_detail::reg_put(dst, info.bytes, dst_space);
        return dst;
    }

    // ── memCopy ───────────────────────────────────────────────────────────────
    // Explicit-direction overload.  Safe to use cudaMemcpy with explicit kind
    // because pool-based device allocation (cudaMallocFromPoolAsync) ensures
    // device pointers allocated here are never at virtual addresses previously
    // used by managed memory, so CUDA's UVM page table is never stale for our pointers.
    inline void memCopy(void* dst, int dst_space, const void* src, int src_space, std::size_t bytes) {
#if defined(BACKEND_CUDA)
        bool d_dev = (dst_space == DEVICE_MEM || dst_space == UNIFIED_MEM);
        bool s_dev = (src_space == DEVICE_MEM || src_space == UNIFIED_MEM);
        cudaMemcpyKind kind = d_dev ? (s_dev ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice)
                                    : (s_dev ? cudaMemcpyDeviceToHost   : cudaMemcpyHostToHost);
        GPU_CHECK(cudaMemcpy(dst, src, bytes, kind));
#elif defined(BACKEND_HIP)
        bool d_dev = (dst_space == DEVICE_MEM || dst_space == UNIFIED_MEM);
        bool s_dev = (src_space == DEVICE_MEM || src_space == UNIFIED_MEM);
        hipMemcpyKind kind = d_dev ? (s_dev ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice)
                                   : (s_dev ? hipMemcpyDeviceToHost   : hipMemcpyHostToHost);
        GPU_CHECK(hipMemcpy(dst, src, bytes, kind));
#else
        std::memcpy(dst, src, bytes);
#endif
    }

    // Untyped overload: resolves direction from the allocation registry when both
    // pointers are prtbl-managed; falls back to portable_memcpy (attribute-based
    // direction query) for external pointers.  Never uses cudaMemcpyDefault.
    inline void memCopy(void* dst, const void* src, std::size_t bytes) {
        auto di = _prtbl_detail::reg_get(dst);
        auto si = _prtbl_detail::reg_get(const_cast<void*>(src));
        if (di.bytes > 0 && si.bytes > 0) {
            memCopy(dst, di.space, src, si.space, bytes);
        } else {
            portable_memcpy(dst, src, bytes);  // attribute-based fallback for external ptrs
        }
    }

    // ── Atomics (valid inside PRTBL_LAMBDA / device code only) ───────────────
#if defined(BACKEND_CUDA) || defined(BACKEND_HIP)
    template<typename T> __device__ inline T atomic_add(T* p, T v) { return portable_atomic_add(p, v); }
    template<typename T> __device__ inline T atomic_min(T* p, T v) { return portable_atomic_min(p, v); }
    template<typename T> __device__ inline T atomic_max(T* p, T v) { return portable_atomic_max(p, v); }
    template<typename T> __device__ inline T atomic_cas(T* p, T compare, T val) { return portable_atomic_cas(p, compare, val); }
#else
    template<typename T> inline T atomic_add(T* p, T v) { return portable_atomic_add(p, v); }
    template<typename T> inline T atomic_min(T* p, T v) { return portable_atomic_min(p, v); }
    template<typename T> inline T atomic_max(T* p, T v) { return portable_atomic_max(p, v); }
    template<typename T> inline T atomic_cas(T* p, T compare, T val) { return portable_atomic_cas(p, compare, val); }
#endif

    // ── Parallel for ──────────────────────────────────────────────────────────
    template<typename EXEC, typename F>
    void for_all(const char* tag, int N, F f) { parallel_for(tag, N, f); }

    // ── Fill ──────────────────────────────────────────────────────────────────
    template<typename T>
    void fill(T* ptr, T val, int N) { parallel_fill(ptr, val, N); }

    // ── Reductions ────────────────────────────────────────────────────────────
    template<typename EXEC, typename T>
    double reduce_sum(T* arr, int N) { return parallel_reduce_sum("", N, arr); }

    template<typename EXEC, typename T>
    double reduce_min(T* arr, int N) { return parallel_reduce_min("", N, arr); }

    template<typename EXEC, typename T>
    double reduce_max(T* arr, int N) { return parallel_reduce_max("", N, arr); }

    // ── Scans ─────────────────────────────────────────────────────────────────
    template<typename EXEC, typename T>
    void inclusive_scan(T* ptr, int N) { ::inclusive_scan(ptr, N); }

    template<typename EXEC, typename T>
    void exclusive_scan(T* ptr, int N) { ::exclusive_scan(ptr, N); }

    // ── ExecutionPolicy ───────────────────────────────────────────────────────
    template<typename EXEC>
    struct ExecutionPolicy {
        static constexpr bool on_device() { return ::on_device(); }
    };

} // namespace prtbl
