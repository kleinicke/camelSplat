// Copyright 2026 The camelSplat authors. SPDX-License-Identifier: Apache-2.0
//
// CUDA C++ on the CPU, enough of it to compile `kernels/splat/splat.cu` with g++ and run the kernels themselves in the
// tests (tests/host_kernels.py). Every thread of a block is a fiber with a stack of its own. A fiber runs until it
// has to wait for others (`__syncthreads`, a shuffle, a vote), so an exchange between the lanes of a warp happens as
// on the GPU, and a missing barrier shows: the first threads read shared memory that the later ones have not written.
//
// Checked while running, with an abort: the lanes of a warp reach the same shuffle or vote (by source line), every
// wait ends, dynamic shared memory stays inside the size the host asked for (it starts as NaN).
// Not covered: the compiler, `-use_fast_math` (approximate exp, sqrt and division, flushed denormals), registers,
// alignment faults, real concurrency, speed.

#pragma once

#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <functional>
#include <limits>
#include <type_traits>
#include <vector>

// before __CUDACC__ is defined: glm would look for nvcc
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct uint3 { unsigned x, y, z; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

// ------------------------------------------------------------------------------------------------------------ fibers

namespace host {

constexpr int MAX_THREADS = 1024, STACK = 256 * 1024, SMEM = 48 * 1024, GUARD = 64;

struct Group {  // a warp or the whole block
    int alive, arrived, where, votes, last_votes;
    unsigned generation;
    uint64_t value[2][32];  // of a warp's exchanges, the current one and the one before
    unsigned lanes[2];
};

struct Fiber {
    ucontext_t start;
    jmp_buf at;
    bool started, done;
    Group *waits;  // for its generation to pass `generation`
    unsigned generation, exchanges;
};

inline Fiber fibers[MAX_THREADS];
inline char *stacks[MAX_THREADS];
inline Group warps[MAX_THREADS / 32], block;
inline jmp_buf scheduler;
inline int me, threads;
inline dim3 block_dim, block_at;
inline bool reversed;  // start the threads of a block from the last one: the result must not depend on it
inline void (*kernel)(void *);
inline void *kernel_args;

[[noreturn]] inline void die(const char *what, int where = 0) {
    fprintf(stderr, "cuda_on_cpu: %s (thread %d, block %u, line %d)\n", what, me, block_at.x, where);
    abort();
}

inline void release(Group &g) {
    g.arrived = 0;
    g.last_votes = g.votes;
    g.votes = 0;
    ++g.generation;
}

inline void wait(Group &g, int where, int vote = 0) {
    if (g.arrived == 0) g.where = where;
    else if (g.where != where) die("threads wait at different places", where);
    g.votes += vote;
    if (++g.arrived == g.alive) return release(g);
    Fiber &f = fibers[me];
    f.waits = &g;
    f.generation = g.generation;
    if (_setjmp(f.at) == 0) _longjmp(scheduler, 1);
}

inline void leave(Group &g) {  // an exited thread is not waited for
    if (--g.alive > 0 && g.arrived == g.alive) release(g);
}

inline void fiber_main() {
    kernel(kernel_args);
    fibers[me].done = true;
    leave(warps[me / 32]);
    leave(block);
    _longjmp(scheduler, 1);
}

inline void run_block() {
    block = Group{};
    block.alive = threads;
    for (int w = 0; w * 32 < threads; ++w) {
        warps[w] = Group{};
        warps[w].alive = std::min(32, threads - 32 * w);
    }
    for (int i = 0; i < threads; ++i) {
        Fiber &f = fibers[i];
        f.started = f.done = false;
        f.waits = nullptr;
        f.exchanges = 0;
        if (stacks[i] == nullptr) stacks[i] = static_cast<char *>(malloc(STACK));
        getcontext(&f.start);
        f.start.uc_stack.ss_sp = stacks[i];
        f.start.uc_stack.ss_size = STACK;
        f.start.uc_link = nullptr;
        makecontext(&f.start, fiber_main, 0);
    }
    for (int left = threads; left > 0;) {
        bool moved = false;
        for (int k = 0; k < threads; ++k) {
            const int i = reversed ? threads - 1 - k : k;
            Fiber &f = fibers[i];
            if (f.done || (f.waits != nullptr && f.waits->generation == f.generation)) continue;
            me = i;
            moved = true;
            f.waits = nullptr;
            if (_setjmp(scheduler) == 0) {
                if (f.started) _longjmp(f.at, 1);
                f.started = true;
                setcontext(&f.start);
            }
            left -= f.done;
        }
        if (!moved) die("the threads of a block wait for each other", block.where);
    }
}

// What every live lane of the warp gave, by lane; `lanes` has their bits.
template <typename T>
inline const uint64_t *exchange(T v, int where, unsigned &lanes) {
    static_assert(sizeof(T) <= 8);
    Group &w = warps[me / 32];
    const unsigned slot = fibers[me].exchanges++ & 1, lane = me % 32;
    if (w.arrived == 0) w.lanes[slot] = 0;
    w.lanes[slot] |= 1u << lane;
    memcpy(&w.value[slot][lane], &v, sizeof(T));
    wait(w, where);
    lanes = w.lanes[slot];
    return w.value[slot];
}

template <typename T>
inline T from(const uint64_t &slot) {
    T v;
    memcpy(&v, &slot, sizeof(T));
    return v;
}

template <typename T>
inline T read_lane(T v, int source, int where) {
    unsigned lanes;
    const uint64_t *all = exchange(v, where, lanes);
    if (source < 0 || source > 31) return v;
    if (!(lanes >> source & 1u)) die("a shuffle reads from a lane that has exited", where);
    return from<T>(all[source]);
}

inline unsigned ballot(bool predicate, int where, unsigned &lanes) {
    const uint64_t *all = exchange(static_cast<int>(predicate), where, lanes);
    unsigned bits = 0;
    for (int i = 0; i < 32; ++i) bits |= (lanes >> i & 1u && from<int>(all[i])) ? 1u << i : 0u;
    return bits;
}

inline int full(unsigned mask, int where) {  // the kernels only use whole warps
    if (mask != 0xffffffffu) die("a mask that is not the whole warp", where);
    return where;
}

inline uint3 thread_index() { return {me % block_dim.x, me / block_dim.x, 0u}; }

}  // namespace host

// --------------------------------------------------------------------------------------------------- the language

#define __CUDACC__ 1
#define __device__
#define __host__
#define __forceinline__ inline
#define __global__ __attribute__((visibility("default")))
#define __launch_bounds__(...)
#define __constant__ static
#define __shared__ thread_local  // one copy per block: blocks run one after the other on one thread

#define threadIdx (host::thread_index())
#define blockIdx (host::block_at)
#define blockDim (host::block_dim)

#define __syncthreads() host::wait(host::block, __LINE__)
#define __syncthreads_count(p) (host::wait(host::block, __LINE__, (p) ? 1 : 0), host::block.last_votes)
#define __syncwarp() host::wait(host::warps[host::me / 32], __LINE__)
#define __shfl_xor_sync(mask, v, o) host::read_lane(v, (host::me % 32) ^ (o), host::full(mask, __LINE__))
#define __shfl_down_sync(mask, v, o) host::read_lane(v, (host::me % 32) + (o), host::full(mask, __LINE__))
#define __ballot_sync(mask, p) ([&](bool q) { unsigned n; return host::ballot(q, host::full(mask, __LINE__), n); }(p))
#define __any_sync(mask, p) (__ballot_sync(mask, p) != 0u)
#define __all_sync(mask, p) (__ballot_sync(mask, !(p)) == 0u)

template <typename A, typename B>
inline auto min(A a, B b) { using T = std::common_type_t<A, B>; return T(b) < T(a) ? T(b) : T(a); }
template <typename A, typename B>
inline auto max(A a, B b) { using T = std::common_type_t<A, B>; return T(a) < T(b) ? T(b) : T(a); }

template <typename T>
inline T atomicAdd(T *p, T v) { const T old = *p; *p = old + v; return old; }
inline float atomicAdd_system(float *p, float v) { return atomicAdd(p, v); }
inline int atomicMax(int *p, int v) { const int old = *p; *p = std::max(old, v); return old; }

inline float __expf(float x) { return expf(x); }
extern "C" float __nv_expf(float x) { return expf(x); } // not inline: the kernels declare it again in a namespace
inline float __logf(float x) { return logf(x); }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
inline float __fsqrt_rn(float a) { return sqrtf(a); }
inline long long __double2ll_rn(double x) { return llrint(x); }
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline unsigned __umulhi(unsigned a, unsigned b) { return static_cast<unsigned>(static_cast<uint64_t>(a) * b >> 32); }
inline unsigned __float_as_uint(float x) { unsigned u; memcpy(&u, &x, 4); return u; }
inline int __float_as_int(float x) { int i; memcpy(&i, &x, 4); return i; }
inline float __uint_as_float(unsigned u) { float x; memcpy(&x, &u, 4); return x; }
#define asm(...) y = sqrtf(x)  // the one use: `sqrt.approx` in sh_l1plus.cu

namespace cuda { namespace std { using ::std::is_floating_point_v; using ::std::numeric_limits; } }  // <cuda/std/*>

// -------------------------------------------------------------------------------- <cooperative_groups.h>, as used

namespace cooperative_groups {

struct thread_block {
    void sync() const { host::wait(host::block, -1); }
    unsigned thread_rank() const { return host::me; }
    unsigned size() const { return host::threads; }
    dim3 group_index() const { return host::block_at; }
    uint3 thread_index() const { return host::thread_index(); }
};
inline thread_block this_thread_block() { return {}; }

struct grid {
    unsigned long long thread_rank() const { return 1ull * host::block_at.x * host::threads + host::me; }
};
inline grid this_grid() { return {}; }

struct lanes_of_warp {
    unsigned lanes;
    unsigned thread_rank() const { return __popc(lanes & ((1u << host::me % 32) - 1u)); }
    bool any(bool p) const { unsigned n; return (host::ballot(p, -2, n) & lanes) != 0u; }
};
template <int N>
struct thread_block_tile : lanes_of_warp {};
template <int N>
inline thread_block_tile<N> tiled_partition(const thread_block &) {
    static_assert(N == 32);
    return {{0xffffffffu}};
}
template <typename T>
inline lanes_of_warp labeled_partition(const lanes_of_warp &g, T label) {
    unsigned lanes, same = 0;
    const uint64_t *all = host::exchange(label, -3, lanes);
    for (int i = 0; i < 32; ++i) same |= (lanes & g.lanes) >> i & 1u && host::from<T>(all[i]) == label ? 1u << i : 0u;
    return {same};
}

template <typename T>
struct plus { T operator()(T a, T b) const { return a + b; } };
template <typename T>
struct greater { T operator()(T a, T b) const { return a > b ? a : b; } };
template <typename T, typename Op>
inline T reduce(const lanes_of_warp &g, T v, Op op) {
    unsigned lanes;
    const uint64_t *all = host::exchange(v, -4, lanes);
    lanes &= g.lanes;
    T out = v;
    bool first = true;
    for (int i = 0; i < 32; ++i) {
        if (!(lanes >> i & 1u)) continue;
        out = first ? host::from<T>(all[i]) : op(out, host::from<T>(all[i]));
        first = false;
    }
    return out;
}

// "The threads that happen to run together": any grouping is valid, here everyone alone.
struct alone {
    unsigned thread_rank() const { return 0; }
};
inline alone coalesced_threads() { return {}; }
template <typename T>
inline alone labeled_partition(const alone &, T) { return {}; }
template <typename T, typename Op>
inline T reduce(const alone &, T v, Op) { return v; }

}  // namespace cooperative_groups

// ----------------------------------------------------------------------------------------------------------- launch

namespace gsplat {  // `extern __shared__` arrays: all name the block's dynamic shared memory
inline thread_local int s[(host::SMEM + host::GUARD) / 4];
inline thread_local float grad_slab[(host::SMEM + host::GUARD) / 4], lazy_fwd_smem[(host::SMEM + host::GUARD) / 4],
    lazy_smem[(host::SMEM + host::GUARD) / 4];
}  // namespace gsplat

namespace host {

struct Pointer {
    void *p;
    template <typename T>
    operator T *() const { return static_cast<T *>(p); }
};

inline void launch(void (*body)(void *), void *args, int grid_x, int grid_y, int x, int y, int smem, bool backwards) {
    kernel = body;
    kernel_args = args;
    threads = x * y;
    reversed = backwards;
    block_dim = dim3(x, y);
    if (threads > MAX_THREADS || smem > SMEM) die("a block that no GPU takes");
    char *const dynamic[] = {
        reinterpret_cast<char *>(gsplat::s), reinterpret_cast<char *>(gsplat::grad_slab),
        reinterpret_cast<char *>(gsplat::lazy_fwd_smem), reinterpret_cast<char *>(gsplat::lazy_smem)};
    for (int by = 0; by < grid_y; ++by) {
        for (int bx = 0; bx < grid_x; ++bx) {
            block_at = dim3(bx, by, 0);
            for (char *d : dynamic) memset(d, 0xff, smem + GUARD);
            run_block();
            for (char *d : dynamic)
                for (int i = 0; i < GUARD; ++i)
                    if (d[smem + i] != static_cast<char>(0xff)) die("wrote past its dynamic shared memory");
        }
    }
}

}  // namespace host
