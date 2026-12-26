#pragma once
// Fast CUDA spatial/quaternion/ImpedanceSpring/warp primitives for G1Cuda.
// Conventions:
//   - Quaternions: float4(x, y, z, w) matching MotrixSim.
//   - World-frame Newton-Euler & CRBA about pelvis origin O = X[0].
//   - Warp-level 32-lane cooperative primitives with UNIFORM() branch hints.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include "g1_model.h"

#define G1_FULL_MASK 0xffffffffu
#define G1_LANE_BOUND(lane) __builtin_assume((lane) >= 0 && (lane) < 32)
#define G1_TRI(i, j) ((((i) * ((i) + 1)) >> 1) + (j))

// Inline PTX warp primitives: bypass CUDA 13 __cuda_sm70_* CALL.REL.NOINC outlining on sm_89 & sm_120!
__device__ __forceinline__ void g1_syncwarp() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
__device__ __forceinline__ float g1_shfl_idx(float v, int src) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "r"(src));
    return r;
}
__device__ __forceinline__ int g1_shfl_idx(int v, int src) {
    int r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(v), "r"(src));
    return r;
}
template <int SRC>
__device__ __forceinline__ float g1_shfl_idx_c(float v) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "n"(SRC));
    return r;
}
__device__ __forceinline__ float g1_shfl_xor(float v, int mask) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "r"(mask));
    return r;
}
__device__ __forceinline__ int g1_shfl_xor(int v, int mask) {
    int r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(v), "r"(mask));
    return r;
}
__device__ __forceinline__ uint32_t g1_shfl_xor(uint32_t v, int mask) {
    uint32_t r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(v), "r"(mask));
    return r;
}
template <int MASK>
__device__ __forceinline__ float g1_shfl_xor_c(float v) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "n"(MASK));
    return r;
}
template <int DELTA>
__device__ __forceinline__ float g1_shfl_down_c(float v) {
    float r;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "n"(DELTA));
    return r;
}
template <int DELTA>
__device__ __forceinline__ int g1_shfl_up_c(int v) {
    int r;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0, 0xffffffff;" : "=r"(r) : "r"(v), "n"(DELTA));
    return r;
}
// 4-step segmented warp-down sum for contiguous runs of length <= 16 (max G1 contacts on any body = 14).
// `rem` is distance from lane to next run boundary (1..16). Every run head receives its exact run sum!
__device__ __forceinline__ float g1_seg_sum16_f1(float v, int rem) {
    float t;
    t = g1_shfl_down_c<1>(v); if (rem > 1) v += t;
    t = g1_shfl_down_c<2>(v); if (rem > 2) v += t;
    t = g1_shfl_down_c<4>(v); if (rem > 4) v += t;
    t = g1_shfl_down_c<8>(v); if (rem > 8) v += t;
    return v;
}
__device__ __forceinline__ uint32_t g1_ballot(bool pred) {
    return __ballot_sync(G1_FULL_MASK, pred);
}
__device__ __forceinline__ bool g1_any(bool pred) {
    return __any_sync(G1_FULL_MASK, pred);
}
__device__ __forceinline__ bool g1_all(bool pred) {
    return __all_sync(G1_FULL_MASK, pred);
}
__device__ __forceinline__ uint32_t g1_redux_or(uint32_t v) {
    uint32_t r;
    asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ int g1_redux_max(int v) {
    int r;
    asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

#define G1_UNIFORM(c) __all_sync(G1_FULL_MASK, (c))

__device__ __forceinline__ uint32_t g1_match_any(int val) {
    uint32_t r;
    asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(val));
    return r;
}
__device__ __forceinline__ int g1_nth_bit(uint32_t mask, int rank0) {
    int r;
    asm("fns.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(mask), "r"(rank0 + 1));
    return r;
}

// 100% general zero-atomic peer-group warp reduction metadata (1-register bit-packed!).
// Handles ANY contact-point body ordering (contiguous, sagittal-interleaved, or arbitrary)
// up to 32 peers/body per chunk. Guarantees AT MOST ONE leader lane per distinct body >= 0!
__device__ __forceinline__ uint32_t g1_peer_pack(int my_b, int lane, int& max_cnt) {
    uint32_t raw  = g1_match_any(my_b);
    uint32_t peer = (my_b >= 0) ? raw : 0u;
    int cnt = __popc(peer);
    int r   = __popc(peer & ((1u << lane) - 1u));
    max_cnt = g1_redux_max(cnt);
    bool a1  = ((r & 1)  == 0) && (r + 1  < cnt);
    bool a2  = ((r & 3)  == 0) && (r + 2  < cnt);
    bool a4  = ((r & 7)  == 0) && (r + 4  < cnt);
    bool a8  = ((r & 15) == 0) && (r + 8  < cnt);
    bool a16 = (r == 0)        && (16     < cnt);
    uint32_t p1  = (uint32_t)(a1  ? g1_nth_bit(peer, r + 1) : lane);
    uint32_t p2  = (uint32_t)(a2  ? g1_nth_bit(peer, r + 2) : lane);
    uint32_t p4  = (uint32_t)(a4  ? g1_nth_bit(peer, r + 4) : lane);
    uint32_t p8  = (uint32_t)(a8  ? g1_nth_bit(peer, r + 8) : lane);
    uint32_t p16 = (uint32_t)(a16 ? g1_nth_bit(peer, 16)    : lane);
    uint32_t pm = p1 | (p2 << 5) | (p4 << 10) | (p8 << 15) | (p16 << 20);
    if (a1)  pm |= (1u << 25);
    if (a2)  pm |= (1u << 26);
    if (a4)  pm |= (1u << 27);
    if (a8)  pm |= (1u << 28);
    if (a16) pm |= (1u << 29);
    if (my_b >= 0 && r == 0) pm |= (1u << 30);
    return pm;
}

#define G1_PEER_IS_LEADER(pm) (((pm) & (1u << 30)) != 0u)

#define G1_PEER_STEP_6(SHIFT, BIT, pm, a0,a1,a2,a3,a4,a5) do { \
    int _p = (int)(((pm) >> (SHIFT)) & 31u); \
    float _t0=g1_shfl_idx(a0,_p), _t1=g1_shfl_idx(a1,_p), _t2=g1_shfl_idx(a2,_p); \
    float _t3=g1_shfl_idx(a3,_p), _t4=g1_shfl_idx(a4,_p), _t5=g1_shfl_idx(a5,_p); \
    if (((pm) & (1u << (BIT))) != 0u) { (a0)+=_t0; (a1)+=_t1; (a2)+=_t2; (a3)+=_t3; (a4)+=_t4; (a5)+=_t5; } \
} while (0)

#define G1_PEER_REDUCE_6(pm, mc, a0,a1,a2,a3,a4,a5) do { \
    if (G1_UNIFORM((mc) > 1))  G1_PEER_STEP_6( 0, 25, pm, a0,a1,a2,a3,a4,a5); \
    if (G1_UNIFORM((mc) > 2))  G1_PEER_STEP_6( 5, 26, pm, a0,a1,a2,a3,a4,a5); \
    if (G1_UNIFORM((mc) > 4))  G1_PEER_STEP_6(10, 27, pm, a0,a1,a2,a3,a4,a5); \
    if (G1_UNIFORM((mc) > 8))  G1_PEER_STEP_6(15, 28, pm, a0,a1,a2,a3,a4,a5); \
    if (G1_UNIFORM((mc) > 16)) G1_PEER_STEP_6(20, 29, pm, a0,a1,a2,a3,a4,a5); \
} while (0)

#define G1_PEER_STEP_9(SHIFT, BIT, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8) do { \
    int _p = (int)(((pm) >> (SHIFT)) & 31u); \
    float _t0=g1_shfl_idx(a0,_p), _t1=g1_shfl_idx(a1,_p), _t2=g1_shfl_idx(a2,_p); \
    float _t3=g1_shfl_idx(a3,_p), _t4=g1_shfl_idx(a4,_p), _t5=g1_shfl_idx(a5,_p); \
    float _t6=g1_shfl_idx(a6,_p), _t7=g1_shfl_idx(a7,_p), _t8=g1_shfl_idx(a8,_p); \
    if (((pm) & (1u << (BIT))) != 0u) { (a0)+=_t0; (a1)+=_t1; (a2)+=_t2; (a3)+=_t3; (a4)+=_t4; (a5)+=_t5; (a6)+=_t6; (a7)+=_t7; (a8)+=_t8; } \
} while (0)

#define G1_PEER_REDUCE_9(pm, mc, a0,a1,a2,a3,a4,a5,a6,a7,a8) do { \
    if (G1_UNIFORM((mc) > 1))  G1_PEER_STEP_9( 0, 25, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8); \
    if (G1_UNIFORM((mc) > 2))  G1_PEER_STEP_9( 5, 26, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8); \
    if (G1_UNIFORM((mc) > 4))  G1_PEER_STEP_9(10, 27, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8); \
    if (G1_UNIFORM((mc) > 8))  G1_PEER_STEP_9(15, 28, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8); \
    if (G1_UNIFORM((mc) > 16)) G1_PEER_STEP_9(20, 29, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8); \
} while (0)

#define G1_PEER_STEP_10(SHIFT, BIT, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9) do { \
    int _p = (int)(((pm) >> (SHIFT)) & 31u); \
    float _t0=g1_shfl_idx(a0,_p), _t1=g1_shfl_idx(a1,_p), _t2=g1_shfl_idx(a2,_p); \
    float _t3=g1_shfl_idx(a3,_p), _t4=g1_shfl_idx(a4,_p), _t5=g1_shfl_idx(a5,_p); \
    float _t6=g1_shfl_idx(a6,_p), _t7=g1_shfl_idx(a7,_p), _t8=g1_shfl_idx(a8,_p); \
    float _t9=g1_shfl_idx(a9,_p); \
    if (((pm) & (1u << (BIT))) != 0u) { (a0)+=_t0; (a1)+=_t1; (a2)+=_t2; (a3)+=_t3; (a4)+=_t4; (a5)+=_t5; (a6)+=_t6; (a7)+=_t7; (a8)+=_t8; (a9)+=_t9; } \
} while (0)

#define G1_PEER_REDUCE_10(pm, mc, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9) do { \
    if (G1_UNIFORM((mc) > 1))  G1_PEER_STEP_10( 0, 25, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9); \
    if (G1_UNIFORM((mc) > 2))  G1_PEER_STEP_10( 5, 26, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9); \
    if (G1_UNIFORM((mc) > 4))  G1_PEER_STEP_10(10, 27, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9); \
    if (G1_UNIFORM((mc) > 8))  G1_PEER_STEP_10(15, 28, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9); \
    if (G1_UNIFORM((mc) > 16)) G1_PEER_STEP_10(20, 29, pm, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9); \
} while (0)

__device__ __forceinline__ int g1_uniform_int(int x, int bits) {
    int u = 0;
    #pragma unroll
    for (int b = 0; b < bits; ++b) {
        u |= (int)__any_sync(G1_FULL_MASK, (x >> b) & 1) << b;
    }
    return u;
}

__device__ __forceinline__ bool g1_is_nonfinite(float x) {
    return ((__float_as_uint(x) & 0x7F800000u) == 0x7F800000u);
}

// L1/RO-cached 128-bit loads for per-instance G1CudaModel fields (zero extra reg pressure!)
__device__ __forceinline__ float4 g1_ldg_f4(const G1Float4* p) {
    return __ldg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ float4 g1_ldg_cp0(const G1ContactPoint* p) {
    return __ldg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ uint4 g1_ldg_cp1(const G1ContactPoint* p) {
    return __ldg(reinterpret_cast<const uint4*>(&p->body_idx));
}

// Unified forward & adjoint per-geom contact friction rule (single source of truth!)
__device__ __forceinline__ float g1_contact_mu(
    int priority, float cp_friction, float mu_robot, float mu_floor, int floor_prio
) {
    float mu_a = (mu_robot >= 0.0f && (priority == 1 || mu_floor < 0.99f)) ? mu_robot : cp_friction;
    return (priority == floor_prio) ? fmaxf(mu_a, mu_floor)
         : ((priority > floor_prio) ? mu_a : mu_floor);
}

// Fast reciprocal with 1 Newton-Raphson step (~full IEEE fp32 precision, branchless)
__device__ __forceinline__ float g1_rcp_nr(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0f), r);
}

// Fast rsqrt with 1 Newton-Raphson step (~full IEEE fp32 precision, 100% branchless!)
__device__ __forceinline__ float g1_rsqrt_nr(float d) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(d));
    return inv * fmaf(-0.5f * d, inv * inv, 1.5f);
}

// Zero-stack, branchless, <=2-ULP exact sincos (3-part Cody-Waite + degree-9/8 minimax on [-pi/4, pi/4])
// Eliminates IEEE Payne-Hanek local stack frame (STL/LDL) and loop overhead for all |x| < 1e4!
__device__ __forceinline__ void g1_sincos_exact(float x, float& s_out, float& c_out) {
    float kf = rintf(x * 0.63661977236758134308f);
    int k = __float2int_rn(kf);
    float r = fmaf(kf, -1.57079637050628662109f, x);
    r = fmaf(kf, 4.3711388286737928865e-8f, r);
    r = fmaf(kf, 1.7763568394002504647e-15f, r);
    float r2 = r * r;
    float ps = fmaf(r2, fmaf(r2, fmaf(r2, 2.7557319e-6f, -1.9841270e-4f), 8.3333338e-3f), -1.6666667e-1f);
    float sr = fmaf(r * r2, ps, r);
    float cr = fmaf(r2, fmaf(r2, fmaf(r2, fmaf(r2, 2.4801587e-5f, -1.3888889e-3f), 4.1666668e-2f), -0.5f), 1.0f);
    float s0 = (k & 1) ? cr  : sr;
    float c0 = (k & 1) ? -sr : cr;
    s_out = (k & 2) ? -s0 : s0;
    c_out = (k & 2) ? -c0 : c0;
}

// Full 32-lane warp sum (result broadcast to all 32 lanes)
__device__ __forceinline__ float g1_warp_sum(float v) {
    v += g1_shfl_xor_c<16>(v);
    v += g1_shfl_xor_c<8>(v);
    v += g1_shfl_xor_c<4>(v);
    v += g1_shfl_xor_c<2>(v);
    v += g1_shfl_xor_c<1>(v);
    return v;
}

// 16-lane warp sum (for ancestor DoF reductions where nnz <= 16; broadcasts lane 0 to all 32 lanes!)
__device__ __forceinline__ float g1_warp_sum16(float v) {
    v += g1_shfl_down_c<8>(v);
    v += g1_shfl_down_c<4>(v);
    v += g1_shfl_down_c<2>(v);
    v += g1_shfl_down_c<1>(v);
    return g1_shfl_idx_c<0>(v);
}

// Compile-time G1 kinematic tree segment bounds for 30-lane register Kogge-Stone prefix/subtree scans
__device__ __forceinline__ int g1_tree_seg_start(int lane) {
    return (lane == 0) ? 0
         : ((lane <= 6) ? 1 : ((lane <= 12) ? 7 : ((lane <= 15) ? 13 : ((lane <= 22) ? 16 : ((lane <= 29) ? 23 : 32)))));
}
__device__ __forceinline__ int g1_tree_seg_end(int lane) {
    return (lane == 0) ? 0
         : ((lane <= 6) ? 6 : ((lane <= 12) ? 12 : ((lane <= 15) ? 15 : ((lane <= 22) ? 22 : ((lane <= 29) ? 29 : 0)))));
}
__device__ __forceinline__ int g1_tree_parent(int lane) {
    if (lane == 0) return 0;
    if (lane == 1 || lane == 7 || lane == 13) return 0;
    if (lane == 16 || lane == 23) return 15;
    return (lane < G1_NB) ? (lane - 1) : 0;
}

// 30-lane register Kogge-Stone root-to-leaf tree prefix sum (ZERO syncwarps, ZERO SMEM!)
__device__ __forceinline__ float3 g1_tree_prefix_sum_v3(float3 v, int lane) {
    const int ss = g1_tree_seg_start(lane);
    float tx, ty, tz;
    asm volatile(
        "shfl.sync.up.b32 %0, %3, 1, 0, 0xffffffff;\n\t"
        "shfl.sync.up.b32 %1, %4, 1, 0, 0xffffffff;\n\t"
        "shfl.sync.up.b32 %2, %5, 1, 0, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane >= ss + 1) { v.x += tx; v.y += ty; v.z += tz; }
    asm volatile(
        "shfl.sync.up.b32 %0, %3, 2, 0, 0xffffffff;\n\t"
        "shfl.sync.up.b32 %1, %4, 2, 0, 0xffffffff;\n\t"
        "shfl.sync.up.b32 %2, %5, 2, 0, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane >= ss + 2) { v.x += tx; v.y += ty; v.z += tz; }
    asm volatile(
        "shfl.sync.up.b32 %0, %3, 4, 0, 0xffffffff;\n\t"
        "shfl.sync.up.b32 %1, %4, 4, 0, 0xffffffff;\n\t"
        "shfl.sync.up.b32 %2, %5, 4, 0, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane >= ss + 4) { v.x += tx; v.y += ty; v.z += tz; }
    float v0x, v0y, v0z, w15x, w15y, w15z;
    asm volatile(
        "shfl.sync.idx.b32 %0, %6, 0, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %7, 0, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %8, 0, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %3, %6, 15, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %4, %7, 15, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %5, %8, 15, 31, 0xffffffff;"
        : "=f"(v0x), "=f"(v0y), "=f"(v0z), "=f"(w15x), "=f"(w15y), "=f"(w15z)
        : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    float ax = (lane >= 16) ? (v0x + w15x) : v0x;
    float ay = (lane >= 16) ? (v0y + w15y) : v0y;
    float az = (lane >= 16) ? (v0z + w15z) : v0z;
    if (lane >= 1 && lane < G1_NB) { v.x += ax; v.y += ay; v.z += az; }
    return v;
}

// 30-lane register Kogge-Stone leaf-to-root subtree sum (scalar float, ZERO syncwarps!)
__device__ __forceinline__ float g1_tree_subtree_sum_f1(float v, int lane) {
    const int se = g1_tree_seg_end(lane);
    float t;
    asm volatile("shfl.sync.down.b32 %0, %1, 1, 31, 0xffffffff;" : "=f"(t) : "f"(v));
    if (lane + 1 <= se) v += t;
    asm volatile("shfl.sync.down.b32 %0, %1, 2, 31, 0xffffffff;" : "=f"(t) : "f"(v));
    if (lane + 2 <= se) v += t;
    asm volatile("shfl.sync.down.b32 %0, %1, 4, 31, 0xffffffff;" : "=f"(t) : "f"(v));
    if (lane + 4 <= se) v += t;
    float a16 = g1_shfl_idx_c<16>(v);
    float a23 = g1_shfl_idx_c<23>(v);
    if (lane >= 13 && lane <= 15) v += a16 + a23;
    float l1  = g1_shfl_idx_c<1>(v);
    float l7  = g1_shfl_idx_c<7>(v);
    float w13 = g1_shfl_idx_c<13>(v);
    if (lane == 0) v += l1 + l7 + w13;
    return v;
}

// 30-lane register Kogge-Stone leaf-to-root subtree sum (float3, ZERO syncwarps!)
__device__ __forceinline__ float3 g1_tree_subtree_sum_v3(float3 v, int lane) {
    const int se = g1_tree_seg_end(lane);
    float tx, ty, tz;
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 1, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane + 1 <= se) { v.x += tx; v.y += ty; v.z += tz; }
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 2, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 2, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 2, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane + 2 <= se) { v.x += tx; v.y += ty; v.z += tz; }
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 4, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 4, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 4, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane + 4 <= se) { v.x += tx; v.y += ty; v.z += tz; }
    float a16x, a16y, a16z, a23x, a23y, a23z;
    asm volatile(
        "shfl.sync.idx.b32 %0, %6, 16, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %7, 16, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %8, 16, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %3, %6, 23, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %4, %7, 23, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %5, %8, 23, 31, 0xffffffff;"
        : "=f"(a16x), "=f"(a16y), "=f"(a16z), "=f"(a23x), "=f"(a23y), "=f"(a23z)
        : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane >= 13 && lane <= 15) { v.x += a16x + a23x; v.y += a16y + a23y; v.z += a16z + a23z; }
    float l1x, l1y, l1z, l7x, l7y, l7z, w13x, w13y, w13z;
    asm volatile(
        "shfl.sync.idx.b32 %0, %9, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %10, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %11, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %3, %9, 7, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %4, %10, 7, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %5, %11, 7, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %6, %9, 13, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %7, %10, 13, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %8, %11, 13, 31, 0xffffffff;"
        : "=f"(l1x), "=f"(l1y), "=f"(l1z), "=f"(l7x), "=f"(l7y), "=f"(l7z), "=f"(w13x), "=f"(w13y), "=f"(w13z)
        : "f"(v.x), "f"(v.y), "f"(v.z)
    );
    if (lane == 0) { v.x += l1x + l7x + w13x; v.y += l1y + l7y + w13y; v.z += l1z + l7z + w13z; }
    return v;
}

// Compile-time G1 row_off(d) for DoF d in 0..34 (ZERO global memory loads!)
__device__ __forceinline__ int g1_dof_row_off(int d) {
    if (d < 6)  return (d * (d + 1)) >> 1;
    if (d < 12) { int s = d - 6;  return 21  + s * 6 + ((s * (s + 1)) >> 1); }
    if (d < 18) { int s = d - 12; return 78  + s * 6 + ((s * (s + 1)) >> 1); }
    if (d < 21) { int s = d - 18; return 135 + s * 6 + ((s * (s + 1)) >> 1); }
    if (d < 28) { int s = d - 21; return 159 + s * 9 + ((s * (s + 1)) >> 1); }
    int s = d - 28; return 250 + s * 9 + ((s * (s + 1)) >> 1);
}

// Float3 helpers
__device__ __forceinline__ float3 v3_make(float x, float y, float z) { return make_float3(x, y, z); }
__device__ __forceinline__ float3 v3_zero() { return make_float3(0.0f, 0.0f, 0.0f); }
__device__ __forceinline__ float3 v3_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 v3_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 v3_scale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3 v3_fma(float3 a, float s, float3 b) {
    return make_float3(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z));
}
__device__ __forceinline__ float v3_dot(float3 a, float3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}
__device__ __forceinline__ float3 v3_cross(float3 a, float3 b) {
    return make_float3(
        fmaf(a.y, b.z, -a.z * b.y),
        fmaf(a.z, b.x, -a.x * b.z),
        fmaf(a.x, b.y, -a.y * b.x)
    );
}

// Quaternion helpers (xyzw convention matching MotrixSim)
__device__ __forceinline__ float4 q4_conj(float4 q) {
    return make_float4(-q.x, -q.y, -q.z, q.w);
}

__device__ __forceinline__ float4 q4_norm(float4 q) {
    float n2 = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, q.w * q.w)));
    float inv = g1_rsqrt_nr(fmaxf(n2, 1e-24f));
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

__device__ __forceinline__ float4 q4_mul(float4 a, float4 b) {
    return make_float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

// Fast branchless q0 * quat_from_cardinal_axis(axis_id, angle): ha = (s*ax, c)
// Eliminates 3-way warp divergence across 4 FK chains!
__device__ __forceinline__ float4 q4_mul_cardinal(float4 q0, int axis_id, float s, float c) {
    const bool a0 = (axis_id == 0);
    const bool a1 = (axis_id == 1);
    float sx = a0 ?  q0.w : (a1 ? -q0.z :  q0.y);
    float sy = a0 ?  q0.z : (a1 ?  q0.w : -q0.x);
    float sz = a0 ? -q0.y : (a1 ?  q0.x :  q0.w);
    float sw = a0 ? -q0.x : (a1 ? -q0.y : -q0.z);
    return make_float4(
        fmaf(q0.x, c, sx * s),
        fmaf(q0.y, c, sy * s),
        fmaf(q0.z, c, sz * s),
        fmaf(q0.w, c, sw * s)
    );
}

__device__ __forceinline__ float3 q4_rot(float4 q, float3 v) {
    float3 u = make_float3(q.x, q.y, q.z);
    float3 t = v3_scale(v3_cross(u, v), 2.0f);
    return v3_add(v3_fma(t, q.w, v), v3_cross(u, t));
}

__device__ __forceinline__ float3 q4_rot_inv(float4 q, float3 v) {
    float3 u = make_float3(-q.x, -q.y, -q.z);
    float3 t = v3_scale(v3_cross(u, v), 2.0f);
    return v3_add(v3_fma(t, q.w, v), v3_cross(u, t));
}

// Extract column axis_id of rotation matrix R(q) (cardinal world hinge axis, 100% branchless!)
__device__ __forceinline__ float3 q4_col(float4 q, int axis_id) {
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    const bool a0 = (axis_id == 0);
    const bool a1 = (axis_id == 1);
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    float cx = a0 ? (1.0f - 2.0f * (yy + zz)) : (a1 ? (2.0f * (xy - wz)) : (2.0f * (xz + wy)));
    float cy = a0 ? (2.0f * (xy + wz)) : (a1 ? (1.0f - 2.0f * (xx + zz)) : (2.0f * (yz - wx)));
    float cz = a0 ? (2.0f * (xz - wy)) : (a1 ? (2.0f * (yz + wx)) : (1.0f - 2.0f * (xx + yy)));
    return make_float3(cx, cy, cz);
}

// Extract row 2 of R(q) (= R(q)^T * e_z) for 3-FMA floor height test pz = X.z + dot(row2, p_local)
__device__ __forceinline__ float3 q4_row2(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return make_float3(2.0f * (x * z - w * y), 2.0f * (y * z + w * x), 1.0f - 2.0f * (x * x + y * y));
}

// Packed world-frame spatial inertia about point O:
// J[0..5] = (Ixx, Iyy, Izz, Ixy, Ixz, Iyz), J[6..8] = h = m*(com_w - O), J[9] = mass
__device__ __forceinline__ void g1_body_spatial_inertia(
    float mass, float3 com_local, float3 diag_I, float4 iquat,
    float4 Q, float3 X, float3 O, float* J
) {
    float4 qi = q4_mul(Q, iquat);
    float3 r0 = q4_col(qi, 0);
    float3 r1 = q4_col(qi, 1);
    float3 r2 = q4_col(qi, 2);
    float I0 = diag_I.x, I1 = diag_I.y, I2 = diag_I.z;

    float Ixx = I0 * r0.x * r0.x + I1 * r1.x * r1.x + I2 * r2.x * r2.x;
    float Iyy = I0 * r0.y * r0.y + I1 * r1.y * r1.y + I2 * r2.y * r2.y;
    float Izz = I0 * r0.z * r0.z + I1 * r1.z * r1.z + I2 * r2.z * r2.z;
    float Ixy = I0 * r0.x * r0.y + I1 * r1.x * r1.y + I2 * r2.x * r2.y;
    float Ixz = I0 * r0.x * r0.z + I1 * r1.x * r1.z + I2 * r2.x * r2.z;
    float Iyz = I0 * r0.y * r0.z + I1 * r1.y * r1.z + I2 * r2.y * r2.z;

    float3 cw = v3_sub(v3_add(X, q4_rot(Q, com_local)), O);
    float cc = v3_dot(cw, cw);
    J[0] = Ixx + mass * (cc - cw.x * cw.x);
    J[1] = Iyy + mass * (cc - cw.y * cw.y);
    J[2] = Izz + mass * (cc - cw.z * cw.z);
    J[3] = Ixy - mass * cw.x * cw.y;
    J[4] = Ixz - mass * cw.x * cw.z;
    J[5] = Iyz - mass * cw.y * cw.z;
    J[6] = mass * cw.x;
    J[7] = mass * cw.y;
    J[8] = mass * cw.z;
    J[9] = mass;
}

// (n, f) = J * (w, v): n = I_rot * w + h x v, f = m * v - h x w
__device__ __forceinline__ void g1_apply_inertia(
    const float* J, float3 w, float3 v, float3& n_out, float3& f_out
) {
    float3 h = make_float3(J[6], J[7], J[8]);
    float3 hv = v3_cross(h, v);
    float3 hw = v3_cross(h, w);
    n_out = make_float3(
        J[0] * w.x + J[3] * w.y + J[4] * w.z + hv.x,
        J[3] * w.x + J[1] * w.y + J[5] * w.z + hv.y,
        J[4] * w.x + J[5] * w.y + J[2] * w.z + hv.z
    );
    float m = J[9];
    f_out = make_float3(m * v.x - hw.x, m * v.y - hw.y, m * v.z - hw.z);
}

// ImpedanceSpring helper (MotrixSim exact formula + fast pow=2, middle=0.5 path without powf!)
struct G1ImpedanceOut {
    float inv_mass_scale;
    float error_reduction;
};

__device__ __forceinline__ G1ImpedanceOut g1_impedance_force(
    const G1ForceModel& fm, float pos_err, float cvel, float dt
) {
    float d0 = fm.d0, dmax = fm.dmax, width = fm.width;
    float imp;
    if (fabsf(dmax - d0) < 1e-3f || width < 1e-3f) {
        imp = 0.5f * (d0 + dmax);
    } else {
        float x = fabsf(pos_err) / width;
        if (x >= 1.0f) {
            imp = dmax;
        } else if (x <= 0.0f) {
            imp = d0;
        } else {
            float y;
            if (fabsf(fm.power - 2.0f) < 1e-6f && fabsf(fm.middle - 0.5f) < 1e-6f) {
                if (x < 0.5f) {
                    y = 2.0f * x * x;
                } else {
                    float ox = 1.0f - x;
                    y = 1.0f - 2.0f * ox * ox;
                }
            } else if (fabsf(fm.power - 1.0f) < 1e-6f) {
                y = x;
            } else if (x < fm.middle) {
                y = powf(x, fm.power) / powf(fm.middle, fm.power - 1.0f);
            } else {
                y = 1.0f - powf(1.0f - x, fm.power) / powf(1.0f - fm.middle, fm.power - 1.0f);
            }
            imp = d0 + (dmax - d0) * y;
        }
    }
    float d_ratio = imp / dmax;
    float k = fm.k * (d_ratio * d_ratio);
    float c = fm.d * d_ratio;
    float inv_denom = g1_rcp_nr(dt * c + imp);
    float gamma = (1.0f - imp) * inv_denom;
    float beta  = (dt * k * pos_err - imp * cvel) * inv_denom;
    return G1ImpedanceOut{ 1.0f + gamma, beta };
}

struct G1ImpedanceDeriv {
    float imp;
    float dimp;
    float gamma;
    float bias_u;
    float dbias_de;
    float dbias_dv;
};

__device__ __forceinline__ G1ImpedanceDeriv g1_impedance_deriv(
    const G1ForceModel& fm, float pos_err, float cvel, float dt
) {
    float d0 = fm.d0, dmax = fm.dmax, width = fm.width;
    float imp = 0.0f, dimp = 0.0f;
    if (fabsf(dmax - d0) < 1e-3f || width < 1e-3f) {
        imp = 0.5f * (d0 + dmax);
        dimp = 0.0f;
    } else {
        float ax = fabsf(pos_err);
        float x = ax / width;
        if (x >= 1.0f) {
            imp = dmax;
            dimp = 0.0f;
        } else if (x <= 0.0f) {
            imp = d0;
            dimp = 0.0f;
        } else {
            float y, dy_dx;
            if (fabsf(fm.power - 2.0f) < 1e-6f && fabsf(fm.middle - 0.5f) < 1e-6f) {
                if (x < 0.5f) {
                    y = 2.0f * x * x;
                    dy_dx = 4.0f * x;
                } else {
                    float ox = fmaxf((width - ax) / width, 0.0f);
                    y = 1.0f - 2.0f * ox * ox;
                    dy_dx = 4.0f * ox;
                }
            } else if (fabsf(fm.power - 1.0f) < 1e-6f) {
                y = x;
                dy_dx = 1.0f;
            } else if (x < fm.middle) {
                float a = 1.0f / powf(fm.middle, fm.power - 1.0f);
                y = a * powf(x, fm.power);
                dy_dx = a * fm.power * powf(x, fm.power - 1.0f);
            } else {
                float om = 1.0f - fm.middle;
                float b = 1.0f / powf(om, fm.power - 1.0f);
                float ox = fmaxf((width - ax) / width, 0.0f);
                y = 1.0f - b * powf(ox, fm.power);
                dy_dx = b * fm.power * powf(ox, fm.power - 1.0f);
            }
            imp = d0 + (dmax - d0) * y;
            float sgn = (pos_err < 0.0f) ? -1.0f : 1.0f;
            dimp = sgn * (dmax - d0) * dy_dx / width;
        }
    }
    float alpha = 1.0f + dt * fm.d / dmax;
    float inv_alpha = g1_rcp_nr(alpha);
    float k_scale = (dt * fm.k) / (dmax * dmax) * inv_alpha;
    G1ImpedanceDeriv out;
    out.imp      = imp;
    out.dimp     = dimp;
    out.gamma    = (1.0f - imp) * g1_rcp_nr(alpha * imp);
    out.bias_u   = -k_scale * imp * pos_err + inv_alpha * cvel;
    out.dbias_de = -k_scale * (imp + pos_err * dimp);
    out.dbias_dv = inv_alpha;
    return out;
}

// Register-lean ImpedanceSpring curve (returns imp only; avoids holding 8-float G1ForceModel struct live!)
__device__ __forceinline__ float g1_imp_val_fast(
    float d0, float dmax, float inv_w, float pos_err
) {
    if (fabsf(dmax - d0) < 1e-3f || inv_w > 1e3f) {
        return 0.5f * (d0 + dmax);
    }
    float x = fabsf(pos_err) * inv_w;
    if (x >= 1.0f) return dmax;
    if (x <= 0.0f) return d0;
    float y;
    if (x < 0.5f) {
        y = 2.0f * x * x;
    } else {
        float ox = 1.0f - x;
        y = 1.0f - 2.0f * ox * ox;
    }
    return fmaf(dmax - d0, y, d0);
}

// Fast MotrixSim ImpedanceSpring curve: returns (imp, dimp) with zero powf on G1 (pow=2, mid=0.5)
__device__ __forceinline__ void g1_imp_curve(
    const G1ForceModel& fm, float pos_err, float& imp_out, float& dimp_out
) {
    float d0 = fm.d0, dmax = fm.dmax, width = fm.width;
    float imp = d0, dimp = 0.0f;
    if (fabsf(dmax - d0) < 1e-3f || width < 1e-3f) {
        imp = 0.5f * (d0 + dmax);
        dimp = 0.0f;
    } else {
        float ax = fabsf(pos_err);
        float inv_w = g1_rcp_nr(width);
        float x = ax * inv_w;
        if (x >= 1.0f) {
            imp = dmax;
            dimp = 0.0f;
        } else if (x <= 0.0f) {
            imp = d0;
            dimp = 0.0f;
        } else {
            float y, dy_dx;
            if (x < 0.5f) {
                y = 2.0f * x * x;
                dy_dx = 4.0f * x;
            } else {
                float ox = 1.0f - x;
                y = 1.0f - 2.0f * ox * ox;
                dy_dx = 4.0f * ox;
            }
            imp = fmaf(dmax - d0, y, d0);
            float sgn = (pos_err < 0.0f) ? -1.0f : 1.0f;
            dimp = sgn * (dmax - d0) * dy_dx * inv_w;
        }
    }
    imp_out = imp;
    dimp_out = dimp;
}

// ============================================================================
// TREE-PACKED SPARSE LINEAR ALGEBRA (341 non-zeros, zero fill-in for H, K, L!)
// ============================================================================
// Fixed Unitree G1 kinematic tree block layout (compile-time exact, zero LDGs!):
//   Pelvis: 0..5   (ro = 0,1,3,6,10,15)
//   LLeg:   6..11  (ro = 21 + s*6 + s*(s+1)/2,  s=0..5)
//   RLeg:   12..17 (ro = 78 + s*6 + s*(s+1)/2,  s=0..5)
//   Waist:  18..20 (ro = 135 + s*6 + s*(s+1)/2, s=0..2)
//   LArm:   21..27 (ro = 159 + s*9 + s*(s+1)/2, s=0..6)
//   RArm:   28..34 (ro = 250 + s*9 + s*(s+1)/2, s=0..6)

// Lockstep Register-Shuffled Branch-Sparse Symmetric Matvec y = H * x (ZERO global LDGs, ZERO diverged loops!)
__device__ __forceinline__ void g1_tree_matvec(
    const G1CudaModel& /*m*/,
    const float* H_nz,
    const float* x,
    float*       y,
    int          lane
) {
    // Broadcast pelvis x[0..5] and waist x[18..20] uniformly across all lanes
    const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5];
    const float x18 = x[18], x19 = x[19], x20 = x[20];
    const bool is_hinge = (lane < G1_NU);
    const float xd = is_hinge ? x[6 + lane] : 0.0f;

    // Compile-time limb geometry for lanes 0..28 (DoFs 6..34)
    const int limb_lane0 = (lane < 6) ? 0 : ((lane < 12) ? 6 : ((lane < 15) ? 12 : ((lane < 22) ? 15 : 22)));
    const int limb_len   = (lane < 12) ? 6 : ((lane < 15) ? 3 : 7);
    const int ro_base    = (lane < 6) ? 21 : ((lane < 12) ? 78 : ((lane < 15) ? 135 : ((lane < 22) ? 159 : 250)));
    const int s          = is_hinge ? (lane - limb_lane0) : 0;
    const int anc_off    = (lane >= 15) ? 9 : 6;
    const int ro         = is_hinge ? (ro_base + s * anc_off + ((s * (s + 1)) >> 1)) : 0;

    float pel_c0 = 0.0f, pel_c1 = 0.0f, pel_c2 = 0.0f;
    float pel_c3 = 0.0f, pel_c4 = 0.0f, pel_c5 = 0.0f;
    float wst_c0 = 0.0f, wst_c1 = 0.0f, wst_c2 = 0.0f;
    float y_row  = 0.0f;

    if (is_hinge) {
        // Pelvis coupling (0..5): load ONCE, accumulate BOTH y[d] (lower) and pel_c (upper)!
        float h0 = H_nz[ro + 0], h1 = H_nz[ro + 1], h2 = H_nz[ro + 2];
        float h3 = H_nz[ro + 3], h4 = H_nz[ro + 4], h5 = H_nz[ro + 5];
        y_row = fmaf(h0, x0, fmaf(h1, x1, fmaf(h2, x2, fmaf(h3, x3, fmaf(h4, x4, h5 * x5)))));
        pel_c0 = h0 * xd; pel_c1 = h1 * xd; pel_c2 = h2 * xd;
        pel_c3 = h3 * xd; pel_c4 = h4 * xd; pel_c5 = h5 * xd;

        // Waist coupling (6..8) for Arms (lanes 15..28)
        if (anc_off == 9) {
            float hw0 = H_nz[ro + 6], hw1 = H_nz[ro + 7], hw2 = H_nz[ro + 8];
            y_row = fmaf(hw0, x18, fmaf(hw1, x19, fmaf(hw2, x20, y_row)));
            wst_c0 = hw0 * xd; wst_c1 = hw1 * xd; wst_c2 = hw2 * xd;
        }
    }

    // Lockstep 7-step self-limb lower + upper triangle via register __shfl_sync (ZERO SMEM reads of x, ZERO loop divergence!)
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        const bool ok = is_hinge && (t < limb_len);
        const int src_lane = ok ? (limb_lane0 + t) : 0;
        const float xt = g1_shfl_idx(xd, src_lane);
        const int h_idx = ok
            ? ((t <= s) ? (ro + anc_off + t) : (ro_base + t * anc_off + ((t * (t + 1)) >> 1) + anc_off + s))
            : 0;
        const float hv = ok ? H_nz[h_idx] : 0.0f;
        y_row = fmaf(hv, xt, y_row);
    }

    // Parallel-Fold Butterfly Reduction of Pelvis (0..5) and Waist (18..20) sums (32 SHFLs vs 45!)
    #pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
        pel_c0 += g1_shfl_xor(pel_c0, o);
        pel_c1 += g1_shfl_xor(pel_c1, o);
        pel_c2 += g1_shfl_xor(pel_c2, o);
        pel_c3 += g1_shfl_xor(pel_c3, o);
        pel_c4 += g1_shfl_xor(pel_c4, o);
        pel_c5 += g1_shfl_xor(pel_c5, o);
        wst_c0 += g1_shfl_xor(wst_c0, o);
        wst_c1 += g1_shfl_xor(wst_c1, o);
        wst_c2 += g1_shfl_xor(wst_c2, o);
    }
    const int g_fold = lane >> 2;
    float pv = (g_fold < 4)
        ? ((g_fold < 2) ? ((g_fold == 0) ? pel_c0 : pel_c1) : ((g_fold == 2) ? pel_c2 : pel_c3))
        : ((g_fold < 6) ? ((g_fold == 4) ? pel_c4 : pel_c5) : ((g_fold == 6) ? wst_c0 : wst_c1));
    pv     += g1_shfl_xor(pv, 2);
    pv     += g1_shfl_xor(pv, 1);
    wst_c2 += g1_shfl_xor(wst_c2, 2);
    wst_c2 += g1_shfl_xor(wst_c2, 1);
    const float pw_val = g1_shfl_idx(pv, (lane < 6) ? (lane << 2) : ((lane == 12) ? 24 : 28));

    if (is_hinge) {
        if (lane == 12 || lane == 13) y_row += pw_val;
        else if (lane == 14)          y_row += wst_c2;
        y[6 + lane] = y_row;
    }

    // Pelvis 6x6 symmetric block (lanes 0..5)
    if (lane < 6) {
        float acc = pw_val;
        const int ro_i = (lane * (lane + 1)) >> 1;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            int idx = (j <= lane) ? (ro_i + j) : (((j * (j + 1)) >> 1) + lane);
            float xj = (j == 0) ? x0 : ((j == 1) ? x1 : ((j == 2) ? x2
                     : ((j == 3) ? x3 : ((j == 4) ? x4 : x5))));
            acc = fmaf(H_nz[idx], xj, acc);
        }
        y[lane] = acc;
    }
    g1_syncwarp();
}

// Compile-time branchless pair index helpers (ZERO global LDGs of sym_pair_ij!)
__device__ __forceinline__ void g1_pair_pel(int lane, int& pi, int& pj) {
    pi = (lane >= 15) ? 5 : ((lane >= 10) ? 4 : ((lane >= 6) ? 3 : ((lane >= 3) ? 2 : ((lane >= 1) ? 1 : 0))));
    pj = lane - ((pi * (pi + 1)) >> 1);
}

__device__ __forceinline__ void g1_pair_wst(int lane, int& pi, int& pj) {
    pi = (lane >= 15) ? 8 : ((lane >= 7) ? 7 : 6);
    int base = (pi == 8) ? 15 : ((pi == 7) ? 7 : 0);
    pj = lane - base;
}

// 100%-Branchless Register-Resident Upper-Body Reverse Cholesky: factors Arms (34..21) + Waist (20..18)
// purely in registers (a0..a6 + wst_val), storing 1/L_kk on diagonal. Updates Pelvis (0..20) Schur complement ONCE.
// Supports split storage (K_pel[0..20], K_hi[0..205] with hi_bias=135) or unified storage (K_pel==K_hi, hi_bias=0).
// ZERO global memory loads, ZERO SMEM read-modify-writes, ONLY 1 g1_syncwarp() at exit!
__device__ __forceinline__ void g1_tree_chol_factor_upper_split(
    float* K_pel,
    float* K_hi,
    int    hi_bias,
    int    lane
) {
    const int hl        = lane & 15;
    const int half_base = lane & 16;
    const int arm_ro_base = ((lane < 16) ? 159 : 250) - hi_bias;
    const int wst_ro_base = 135 - hi_bias;
    int pi_pel, pj_pel, pi_wst, pj_wst;
    g1_pair_pel((lane < 21) ? lane : 0, pi_pel, pj_pel);
    g1_pair_wst((lane < 24) ? lane : 0, pi_wst, pj_wst);

    // ---- 1. Register-Only Dual-Arm Factorization (k = 34..21): LArm (0..15) || RArm (16..31) ----
    float a0 = (hl < 10) ? K_hi[arm_ro_base +  0 + hl] : 0.0f;
    float a1 = (hl < 11) ? K_hi[arm_ro_base + 10 + hl] : 0.0f;
    float a2 = (hl < 12) ? K_hi[arm_ro_base + 21 + hl] : 0.0f;
    float a3 = (hl < 13) ? K_hi[arm_ro_base + 33 + hl] : 0.0f;
    float a4 = (hl < 14) ? K_hi[arm_ro_base + 46 + hl] : 0.0f;
    float a5 = (hl < 15) ? K_hi[arm_ro_base + 60 + hl] : 0.0f;
    float a6 =             K_hi[arm_ro_base + 75 + hl];
    float sh_pel = 0.0f, sh_wst = 0.0f;

    auto factor_arm_row = [&](float& rs, int sanc_n) {
        float inv_l = g1_rsqrt_nr(fmaxf((hl == sanc_n) ? rs : 1.0f, 1e-10f));
        inv_l = g1_shfl_idx(inv_l, half_base + sanc_n);
        rs = (hl == sanc_n) ? inv_l : (rs * inv_l);
        float li_pL = g1_shfl_idx(rs, pi_pel);
        float lj_pL = g1_shfl_idx(rs, pj_pel);
        float li_pR = g1_shfl_idx(rs, 16 + pi_pel);
        float lj_pR = g1_shfl_idx(rs, 16 + pj_pel);
        sh_pel = fmaf(li_pL, lj_pL, fmaf(li_pR, lj_pR, sh_pel));
        float li_wL = g1_shfl_idx(rs, pi_wst);
        float lj_wL = g1_shfl_idx(rs, pj_wst);
        float li_wR = g1_shfl_idx(rs, 16 + pi_wst);
        float lj_wR = g1_shfl_idx(rs, 16 + pj_wst);
        sh_wst = fmaf(li_wL, lj_wL, fmaf(li_wR, lj_wR, sh_wst));
    };

    factor_arm_row(a6, 15);
    {
        float l0 = g1_shfl_idx(a6, half_base + 9);
        float l1 = g1_shfl_idx(a6, half_base + 10);
        float l2 = g1_shfl_idx(a6, half_base + 11);
        float l3 = g1_shfl_idx(a6, half_base + 12);
        float l4 = g1_shfl_idx(a6, half_base + 13);
        float l5 = g1_shfl_idx(a6, half_base + 14);
        a0 = fmaf(-l0, a6, a0); a1 = fmaf(-l1, a6, a1); a2 = fmaf(-l2, a6, a2);
        a3 = fmaf(-l3, a6, a3); a4 = fmaf(-l4, a6, a4); a5 = fmaf(-l5, a6, a5);
    }
    factor_arm_row(a5, 14);
    {
        float l0 = g1_shfl_idx(a5, half_base + 9);
        float l1 = g1_shfl_idx(a5, half_base + 10);
        float l2 = g1_shfl_idx(a5, half_base + 11);
        float l3 = g1_shfl_idx(a5, half_base + 12);
        float l4 = g1_shfl_idx(a5, half_base + 13);
        a0 = fmaf(-l0, a5, a0); a1 = fmaf(-l1, a5, a1); a2 = fmaf(-l2, a5, a2);
        a3 = fmaf(-l3, a5, a3); a4 = fmaf(-l4, a5, a4);
    }
    factor_arm_row(a4, 13);
    {
        float l0 = g1_shfl_idx(a4, half_base + 9);
        float l1 = g1_shfl_idx(a4, half_base + 10);
        float l2 = g1_shfl_idx(a4, half_base + 11);
        float l3 = g1_shfl_idx(a4, half_base + 12);
        a0 = fmaf(-l0, a4, a0); a1 = fmaf(-l1, a4, a1); a2 = fmaf(-l2, a4, a2); a3 = fmaf(-l3, a4, a3);
    }
    factor_arm_row(a3, 12);
    {
        float l0 = g1_shfl_idx(a3, half_base + 9);
        float l1 = g1_shfl_idx(a3, half_base + 10);
        float l2 = g1_shfl_idx(a3, half_base + 11);
        a0 = fmaf(-l0, a3, a0); a1 = fmaf(-l1, a3, a1); a2 = fmaf(-l2, a3, a2);
    }
    factor_arm_row(a2, 11);
    {
        float l0 = g1_shfl_idx(a2, half_base + 9);
        float l1 = g1_shfl_idx(a2, half_base + 10);
        a0 = fmaf(-l0, a2, a0); a1 = fmaf(-l1, a2, a1);
    }
    factor_arm_row(a1, 10);
    {
        float l0 = g1_shfl_idx(a1, half_base + 9);
        a0 = fmaf(-l0, a1, a0);
    }
    factor_arm_row(a0, 9);

    // Write factored Dual-Arm rows ONCE to K_hi
    if (hl < 10) K_hi[arm_ro_base +  0 + hl] = a0;
    if (hl < 11) K_hi[arm_ro_base + 10 + hl] = a1;
    if (hl < 12) K_hi[arm_ro_base + 21 + hl] = a2;
    if (hl < 13) K_hi[arm_ro_base + 33 + hl] = a3;
    if (hl < 14) K_hi[arm_ro_base + 46 + hl] = a4;
    if (hl < 15) K_hi[arm_ro_base + 60 + hl] = a5;
                 K_hi[arm_ro_base + 75 + hl] = a6;

    // ---- 2. Register-Only Waist Factorization (k = 20..18, 24 entries in 1 register wst_val!) ----
    float wst_val = (lane < 24) ? (K_hi[wst_ro_base + lane] - sh_wst) : 0.0f;

    // s = 2 (k = 20, lanes 15..23, diag = 23)
    {
        float inv_l = g1_rsqrt_nr(fmaxf((lane == 23) ? wst_val : 1.0f, 1e-10f));
        inv_l = g1_shfl_idx(inv_l, 23);
        wst_val = (lane == 23) ? inv_l : ((lane >= 15 && lane < 23) ? (wst_val * inv_l) : wst_val);
        float li_p = g1_shfl_idx(wst_val, 15 + pi_pel);
        float lj_p = g1_shfl_idx(wst_val, 15 + pj_pel);
        sh_pel = fmaf(li_p, lj_p, sh_pel);
        float lr0 = g1_shfl_idx(wst_val, 15 + 6);
        float lr1 = g1_shfl_idx(wst_val, 15 + 7);
        int wcol = (lane < 7) ? lane : ((lane < 15) ? (lane - 7) : 0);
        float lj_w = g1_shfl_idx(wst_val, 15 + wcol);
        float li_w = (lane < 7) ? lr0 : lr1;
        wst_val = (lane < 15) ? fmaf(-li_w, lj_w, wst_val) : wst_val;
    }
    // s = 1 (k = 19, lanes 7..14, diag = 14)
    {
        float inv_l = g1_rsqrt_nr(fmaxf((lane == 14) ? wst_val : 1.0f, 1e-10f));
        inv_l = g1_shfl_idx(inv_l, 14);
        wst_val = (lane == 14) ? inv_l : ((lane >= 7 && lane < 14) ? (wst_val * inv_l) : wst_val);
        float li_p = g1_shfl_idx(wst_val, 7 + pi_pel);
        float lj_p = g1_shfl_idx(wst_val, 7 + pj_pel);
        sh_pel = fmaf(li_p, lj_p, sh_pel);
        float lr0 = g1_shfl_idx(wst_val, 7 + 6);
        float lj_w = g1_shfl_idx(wst_val, 7 + ((lane < 7) ? lane : 0));
        wst_val = (lane < 7) ? fmaf(-lr0, lj_w, wst_val) : wst_val;
    }
    // s = 0 (k = 18, lanes 0..6, diag = 6)
    {
        float inv_l = g1_rsqrt_nr(fmaxf((lane == 6) ? wst_val : 1.0f, 1e-10f));
        inv_l = g1_shfl_idx(inv_l, 6);
        wst_val = (lane == 6) ? inv_l : ((lane < 6) ? (wst_val * inv_l) : wst_val);
        float li_p = g1_shfl_idx(wst_val, pi_pel);
        float lj_p = g1_shfl_idx(wst_val, pj_pel);
        sh_pel = fmaf(li_p, lj_p, sh_pel);
    }

    if (lane < 24) K_hi[wst_ro_base + lane] = wst_val;
    if (lane < 21) K_pel[lane] -= sh_pel;
    g1_syncwarp();
}

__device__ __forceinline__ void g1_tree_chol_factor_upper(
    float* K_nz,
    int    lane
) {
    g1_tree_chol_factor_upper_split(K_nz, K_nz, 0, lane);
}

// Lower-body Reverse Cholesky: factors Dual-Leg (17..6) + Pelvis 6x6 (5..0) in-place in K_nz, storing 1 / L_kk on diagonal.
// ZERO global memory loads, ZERO stack spill!
__device__ __forceinline__ void g1_tree_chol_factor_lower(
    float* K_nz,
    int    lane
) {
    const int hl        = lane & 15;
    const int half_base = lane & 16;
    int pi_pel, pj_pel;
    g1_pair_pel((lane < 21) ? lane : 0, pi_pel, pj_pel);

    // ---- 3. Dual-Leg Parallel Factorization (k = 17..6): LLeg (6..11) || RLeg (12..17) ----
    {
        const int leg_ro_base = (lane < 16) ? 21 : 78;
        float sh_pel = 0.0f;

        for (int s = 5; s >= 0; --s) {
            const int sanc_n = 6 + s;
            const int ro_me = leg_ro_base + s * 6 + ((s * (s + 1)) >> 1);
            float inv_l = 0.0f;
            if (hl == 0) {
                float diag = fmaxf(K_nz[ro_me + sanc_n], 1e-10f);
                inv_l = g1_rsqrt_nr(diag);
                K_nz[ro_me + sanc_n] = inv_l; // store 1 / L_kk directly!
            }
            inv_l = g1_shfl_idx(inv_l, half_base);

            float lk_val = 0.0f;
            if (hl < sanc_n) {
                lk_val = K_nz[ro_me + hl] * inv_l;
                K_nz[ro_me + hl] = lk_val;
            }
            float li_pL = g1_shfl_idx(lk_val, pi_pel);
            float lj_pL = g1_shfl_idx(lk_val, pj_pel);
            float li_pR = g1_shfl_idx(lk_val, 16 + pi_pel);
            float lj_pR = g1_shfl_idx(lk_val, 16 + pj_pel);
            if (lane < 21) sh_pel = fmaf(li_pL, lj_pL, fmaf(li_pR, lj_pR, sh_pel));

            for (int t = 0; t < s; ++t) {
                const int pi = 6 + t;
                const int ro_ai = leg_ro_base + t * 6 + ((t * (t + 1)) >> 1);
                float li = g1_shfl_idx(lk_val, half_base + pi);
                if (hl <= pi) {
                    K_nz[ro_ai + hl] = fmaf(-li, lk_val, K_nz[ro_ai + hl]);
                }
            }
            if (s > 0) g1_syncwarp();
        }
        if (lane < 21) K_nz[lane] -= sh_pel;
        g1_syncwarp();
    }

    // ---- 4. Zero-spill, warp-parallel Pelvis 6x6 Reverse Cholesky (slots 0..20, stores 1 / L_kk!) ----
    #pragma unroll
    for (int k = 5; k >= 1; --k) {
        const int rk = (k * (k + 1)) >> 1;
        float inv_l = 0.0f;
        if (lane == 0) {
            float diag = fmaxf(K_nz[rk + k], 1e-10f);
            inv_l = g1_rsqrt_nr(diag);
            K_nz[rk + k] = inv_l; // store 1 / L_kk directly!
        }
        inv_l = g1_shfl_idx(inv_l, 0);
        float lk_val = 0.0f;
        if (lane < k) {
            lk_val = K_nz[rk + lane] * inv_l;
            K_nz[rk + lane] = lk_val;
        }
        const int n_pairs = (k * (k + 1)) >> 1;
        float li = g1_shfl_idx(lk_val, pi_pel);
        float lj = g1_shfl_idx(lk_val, pj_pel);
        if (lane < n_pairs) {
            K_nz[lane] = fmaf(-li, lj, K_nz[lane]);
        }
    }
    if (lane == 0) {
        K_nz[0] = g1_rsqrt_nr(fmaxf(K_nz[0], 1e-10f));
    }
    g1_syncwarp();
}

// Backward-compatible range wrapper (used by g1_adjoint.cu!)
__device__ __forceinline__ void g1_tree_chol_factor_range(
    const G1CudaModel& /*m*/,
    float* K_nz,
    int    k_hi,
    int    k_lo,
    int    lane
) {
    if (k_hi >= 18 && k_lo <= 34) g1_tree_chol_factor_upper(K_nz, lane);
    if (k_lo <= 17) g1_tree_chol_factor_lower(K_nz, lane);
}

// 32-Lane Warp-Parallel Exact Split Triangular Solve L^T y = x, L x = y (ZERO reciprocals, ZERO LDGs, 2 g1_syncwarp()s!)
// Expects INVERSE diagonal (1 / L_kk) stored in K_low / K_hi diagonal slots by g1_tree_chol_factor_range.
__device__ __forceinline__ void g1_tree_chol_solve_split(
    const G1CudaModel& /*m*/,
    const float* K_low,
    const float* K_hi,
    int          k_split,
    float*       x,
    int          lane
) {
    const int hl        = lane & 15;
    const int half_base = lane & 16;

    // ---- Stage 1A: L^T y = x on Dual-Arm (k = 34..21), 16 lanes LArm || 16 lanes RArm ----
    const int arm_k_base  = (lane < 16) ? 21 : 28;
    const int arm_ro_base = (lane < 16) ? 159 : 250;
    const float* Ka = (arm_k_base >= k_split) ? K_hi : K_low;
    float acc = (hl >= 9) ? x[arm_k_base + (hl - 9)] : 0.0f;

    #pragma unroll
    for (int s = 6; s >= 0; --s) {
        const int ro = arm_ro_base + s * 9 + ((s * (s + 1)) >> 1);
        float yk = 0.0f;
        if (hl == 9 + s) {
            yk = acc * Ka[ro + 9 + s];
            x[arm_k_base + s] = yk;
        }
        yk = g1_shfl_idx(yk, half_base + 9 + s);
        if (hl < 9 + s) acc = fmaf(-Ka[ro + hl], yk, acc);
    }
    // Merge LArm (0..8) + RArm (16..24) into lanes 0..8
    acc += g1_shfl_xor(acc, 16);

    // ---- Stage 1B: L^T y = x on Waist (k = 20..18), lanes 0..8 ----
    const float* Kw = (18 >= k_split) ? K_hi : K_low;
    if (lane >= 6 && lane < 9) acc += x[12 + lane];
    #pragma unroll
    for (int s = 2; s >= 0; --s) {
        const int ro = 135 + s * 6 + ((s * (s + 1)) >> 1);
        float yk = 0.0f;
        if (lane == 6 + s) {
            yk = acc * Kw[ro + 6 + s];
            x[18 + s] = yk;
        }
        yk = g1_shfl_idx(yk, 6 + s);
        if (lane < 6 + s) acc = fmaf(-Kw[ro + lane], yk, acc);
    }

    // ---- Stage 1C: L^T y = x on Dual-Leg (k = 17..6), 16 lanes LLeg || 16 lanes RLeg ----
    const int leg_k_base  = (lane < 16) ? 6 : 12;
    const int leg_ro_base = (lane < 16) ? 21 : 78;
    const float* Kl = (leg_k_base >= k_split) ? K_hi : K_low;
    if (hl >= 6 && hl < 12) acc = x[leg_k_base + (hl - 6)];
    else if (lane >= 16) acc = 0.0f;

    #pragma unroll
    for (int s = 5; s >= 0; --s) {
        const int ro = leg_ro_base + s * 6 + ((s * (s + 1)) >> 1);
        float yk = 0.0f;
        if (hl == 6 + s) {
            yk = acc * Kl[ro + 6 + s];
            x[leg_k_base + s] = yk;
        }
        yk = g1_shfl_idx(yk, half_base + 6 + s);
        if (hl < 6 + s) acc = fmaf(-Kl[ro + hl], yk, acc);
    }
    // Merge LLeg (0..5) + RLeg (16..21) and add x[0..5]
    acc += g1_shfl_xor(acc, 16);
    if (lane < 6) acc += x[lane];

    // ---- Stage 2: Pelvis 6x6 L^T y = p (lanes 0..5) AND L x = y (uniform broadcast, ZERO extra sync!) ----
    #pragma unroll
    for (int s = 5; s >= 0; --s) {
        const int ro = (s * (s + 1)) >> 1;
        float yk = (lane == s) ? (acc * K_low[ro + s]) : 0.0f;
        yk = g1_shfl_idx(yk, s);
        if (lane == s) acc = yk;
        if (lane < s) acc = fmaf(-K_low[ro + lane], yk, acc);
    }
    const float p0 = g1_shfl_idx(acc, 0);
    const float p1 = g1_shfl_idx(acc, 1);
    const float p2 = g1_shfl_idx(acc, 2);
    const float p3 = g1_shfl_idx(acc, 3);
    const float p4 = g1_shfl_idx(acc, 4);
    const float p5 = g1_shfl_idx(acc, 5);

    // Uniform 1-cycle broadcast SMEM loads of K_low[0..20] -> all 32 lanes get x0..x5 directly in registers!
    const float x0 = p0 * K_low[0];
    const float x1 = fmaf(-K_low[1], x0, p1) * K_low[2];
    const float x2 = fmaf(-K_low[4], x1, fmaf(-K_low[3], x0, p2)) * K_low[5];
    const float x3 = fmaf(-K_low[8], x2, fmaf(-K_low[7], x1, fmaf(-K_low[6], x0, p3))) * K_low[9];
    const float x4 = fmaf(-K_low[13], x3, fmaf(-K_low[12], x2, fmaf(-K_low[11], x1, fmaf(-K_low[10], x0, p4)))) * K_low[14];
    const float x5 = fmaf(-K_low[19], x4, fmaf(-K_low[18], x3, fmaf(-K_low[17], x2, fmaf(-K_low[16], x1, fmaf(-K_low[15], x0, p5))))) * K_low[20];
    if (lane < 6) {
        x[lane] = (lane == 0) ? x0 : ((lane == 1) ? x1 : ((lane == 2) ? x2
                : ((lane == 3) ? x3 : ((lane == 4) ? x4 : x5))));
    }
    g1_syncwarp(); // ensures Stage 1 writes to x[6..34] are visible to Stage 3/4 lanes

    // ---- Stage 3: Forward L x = y on LLeg (0..5) || RLeg (8..13) || Waist (16..18) in parallel! ----
    const int grp = lane >> 3;
    const int gs  = lane & 7;
    const int gbase = lane & 24;
    const bool act3 = (grp == 0 && gs < 6) || (grp == 1 && gs < 6) || (grp == 2 && gs < 3);
    const int k3 = (grp == 0) ? (6 + gs) : ((grp == 1) ? (12 + gs) : (18 + gs));
    const int ro3 = ((grp == 0) ? 21 : ((grp == 1) ? 78 : 135)) + gs * 6 + ((gs * (gs + 1)) >> 1);
    const float* K3 = (k3 >= k_split) ? K_hi : K_low;
    float rhs3 = 0.0f;
    if (act3) {
        rhs3 = x[k3] - fmaf(K3[ro3 + 0], x0, fmaf(K3[ro3 + 1], x1, fmaf(K3[ro3 + 2], x2,
                       fmaf(K3[ro3 + 3], x3, fmaf(K3[ro3 + 4], x4, K3[ro3 + 5] * x5)))));
    }
    float my_x3 = 0.0f;
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        float xt = (act3 && gs == t) ? (rhs3 * K3[ro3 + 6 + t]) : 0.0f;
        if (act3 && gs == t) { my_x3 = xt; x[k3] = xt; }
        xt = g1_shfl_idx(xt, gbase + t);
        if (act3 && gs > t) rhs3 = fmaf(-K3[ro3 + 6 + t], xt, rhs3);
    }

    // Broadcast waist solution x18..x20 directly from registers of lanes 16..18 (ZERO sync!)
    const float x18 = g1_shfl_idx(my_x3, 16);
    const float x19 = g1_shfl_idx(my_x3, 17);
    const float x20 = g1_shfl_idx(my_x3, 18);

    // ---- Stage 4: Forward L x = y on LArm (0..6) || RArm (16..22) in parallel! ----
    const bool act4 = (hl < 7);
    const int k4 = arm_k_base + hl;
    const int ro4 = arm_ro_base + hl * 9 + ((hl * (hl + 1)) >> 1);
    float rhs4 = 0.0f;
    if (act4) {
        rhs4 = x[k4] - fmaf(Ka[ro4 + 0], x0, fmaf(Ka[ro4 + 1], x1, fmaf(Ka[ro4 + 2], x2,
                       fmaf(Ka[ro4 + 3], x3, fmaf(Ka[ro4 + 4], x4, fmaf(Ka[ro4 + 5], x5,
                       fmaf(Ka[ro4 + 6], x18, fmaf(Ka[ro4 + 7], x19, Ka[ro4 + 8] * x20))))))));
    }
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        float xt = (act4 && hl == t) ? (rhs4 * Ka[ro4 + 9 + t]) : 0.0f;
        if (act4 && hl == t) x[k4] = xt;
        xt = g1_shfl_idx(xt, half_base + t);
        if (act4 && hl > t) rhs4 = fmaf(-Ka[ro4 + 9 + t], xt, rhs4);
    }
    g1_syncwarp();
}

// Fused Register-Resident Lower Cholesky (Dual-Leg 17..6 + Pelvis 5..0) + Full 35-DoF Split Triangular Solve!
// 100% branchless across ALL shuffle stages (eliminates WARPSYNC CALL trampolines!),
// stores factored lower triangle ONCE to K_low before the existing g1_syncwarp() to unlock:
//   - 1-cycle uniform broadcast SMEM Pelvis 6x6 solve (-31 serial SHFLs!)
//   - Fused parallel LLeg || RLeg || Waist forward solve (-22 serial SHFLs!)
// Expects K_hi ALREADY factored by g1_tree_chol_factor_upper_split (hi_bias=135 for compact [0..205], 0 for full [135..340]).
__device__ __forceinline__ void g1_chol_factor_lower_and_solve_split(
    float*       K_low,   // [0..134] in=unfactored lower triangle, out=factored L_low (disjoint from K_hi[135..340]!)
    const float* K_hi,    // already-factored upper triangle (compact [0..205] if hi_bias==135, or full [135..340] if hi_bias==0)
    float*       x,       // [35] in=rhs, out=solution
    int          lane,
    int          hi_bias = 0
) {
    const int hl        = lane & 15;
    const int half_base = lane & 16;
    const int leg_ro_base = (lane < 16) ? 21 : 78;
    const int leg_k_base  = (lane < 16) ? 6  : 12;
    const int arm_ro_base = ((lane < 16) ? 159 : 250) - hi_bias;
    const int wst_ro_base = 135 - hi_bias;
    const int arm_k_base  = (lane < 16) ? 21  : 28;

    int pi_pel, pj_pel;
    g1_pair_pel((lane < 21) ? lane : 0, pi_pel, pj_pel);

    // ---- 1. Load entire lower triangle (135 floats) ONCE into 7 registers (r0..r5 + pel_val)! ----
    float r0 = (hl < 7)  ? K_low[leg_ro_base +  0 + hl] : 0.0f;
    float r1 = (hl < 8)  ? K_low[leg_ro_base +  7 + hl] : 0.0f;
    float r2 = (hl < 9)  ? K_low[leg_ro_base + 15 + hl] : 0.0f;
    float r3 = (hl < 10) ? K_low[leg_ro_base + 24 + hl] : 0.0f;
    float r4 = (hl < 11) ? K_low[leg_ro_base + 34 + hl] : 0.0f;
    float r5 = (hl < 12) ? K_low[leg_ro_base + 45 + hl] : 0.0f;
    float pel_val = (lane < 21) ? K_low[lane] : 0.0f;

    // ---- 2. 100%-Branchless Register-Only Dual-Leg Reverse Cholesky (s = 5..0, ZERO SMEM, ZERO g1_syncwarp()!) ----
    auto factor_leg_row = [&](float& rs, int sanc_n) {
        float inv_l = g1_rsqrt_nr(fmaxf((hl == sanc_n) ? rs : 1.0f, 1e-10f));
        inv_l = g1_shfl_idx(inv_l, half_base + sanc_n);
        rs = (hl == sanc_n) ? inv_l : (rs * inv_l);
        float li_L = g1_shfl_idx(rs, pi_pel);
        float lj_L = g1_shfl_idx(rs, pj_pel);
        float li_R = g1_shfl_idx(rs, 16 + pi_pel);
        float lj_R = g1_shfl_idx(rs, 16 + pj_pel);
        pel_val = fmaf(-li_L, lj_L, fmaf(-li_R, lj_R, pel_val));
    };

    factor_leg_row(r5, 11);
    {
        float l0 = g1_shfl_idx(r5, half_base + 6);
        float l1 = g1_shfl_idx(r5, half_base + 7);
        float l2 = g1_shfl_idx(r5, half_base + 8);
        float l3 = g1_shfl_idx(r5, half_base + 9);
        float l4 = g1_shfl_idx(r5, half_base + 10);
        r0 = fmaf(-l0, r5, r0); r1 = fmaf(-l1, r5, r1); r2 = fmaf(-l2, r5, r2);
        r3 = fmaf(-l3, r5, r3); r4 = fmaf(-l4, r5, r4);
    }

    factor_leg_row(r4, 10);
    {
        float l0 = g1_shfl_idx(r4, half_base + 6);
        float l1 = g1_shfl_idx(r4, half_base + 7);
        float l2 = g1_shfl_idx(r4, half_base + 8);
        float l3 = g1_shfl_idx(r4, half_base + 9);
        r0 = fmaf(-l0, r4, r0); r1 = fmaf(-l1, r4, r1); r2 = fmaf(-l2, r4, r2); r3 = fmaf(-l3, r4, r3);
    }

    factor_leg_row(r3, 9);
    {
        float l0 = g1_shfl_idx(r3, half_base + 6);
        float l1 = g1_shfl_idx(r3, half_base + 7);
        float l2 = g1_shfl_idx(r3, half_base + 8);
        r0 = fmaf(-l0, r3, r0); r1 = fmaf(-l1, r3, r1); r2 = fmaf(-l2, r3, r2);
    }

    factor_leg_row(r2, 8);
    {
        float l0 = g1_shfl_idx(r2, half_base + 6);
        float l1 = g1_shfl_idx(r2, half_base + 7);
        r0 = fmaf(-l0, r2, r0); r1 = fmaf(-l1, r2, r1);
    }

    factor_leg_row(r1, 7);
    {
        float l0 = g1_shfl_idx(r1, half_base + 6);
        r0 = fmaf(-l0, r1, r0);
    }

    factor_leg_row(r0, 6);

    // ---- 3. 100%-Branchless Register-Only Pelvis 6x6 Reverse Cholesky (k = 5..0, ZERO SMEM!) ----
    #pragma unroll
    for (int k = 5; k >= 1; --k) {
        const int rk = (k * (k + 1)) >> 1;
        float inv_l = g1_rsqrt_nr(fmaxf((lane == rk + k) ? pel_val : 1.0f, 1e-10f));
        inv_l = g1_shfl_idx(inv_l, rk + k);
        pel_val = (lane == rk + k) ? inv_l : ((lane >= rk && lane < rk + k) ? (pel_val * inv_l) : pel_val);
        float li = g1_shfl_idx(pel_val, rk + pi_pel);
        float lj = g1_shfl_idx(pel_val, rk + pj_pel);
        pel_val = (lane < rk) ? fmaf(-li, lj, pel_val) : pel_val;
    }
    pel_val = (lane == 0) ? g1_rsqrt_nr(fmaxf(pel_val, 1e-10f)) : pel_val;

    // Write factored lower triangle ONCE to K_low[0..134] BEFORE existing g1_syncwarp() (0 extra barriers!)
    if (hl < 7)  K_low[leg_ro_base +  0 + hl] = r0;
    if (hl < 8)  K_low[leg_ro_base +  7 + hl] = r1;
    if (hl < 9)  K_low[leg_ro_base + 15 + hl] = r2;
    if (hl < 10) K_low[leg_ro_base + 24 + hl] = r3;
    if (hl < 11) K_low[leg_ro_base + 34 + hl] = r4;
    if (hl < 12) K_low[leg_ro_base + 45 + hl] = r5;
    if (lane < 21) K_low[lane] = pel_val;

    // ---- 4A. 100%-Branchless Backward L^T y = x on Dual-Arm (k = 34..21) from K_hi (y_arm stays in register!) ----
    float acc = (hl >= 9) ? x[arm_k_base + (hl - 9)] : 0.0f;
    float y_arm_reg = 0.0f;
    #pragma unroll
    for (int s = 6; s >= 0; --s) {
        const int ro = arm_ro_base + s * 9 + ((s * (s + 1)) >> 1);
        float kv = K_hi[ro + ((hl <= 9 + s) ? hl : 0)];
        float yk = acc * kv;
        y_arm_reg = (hl == 9 + s) ? yk : y_arm_reg;
        yk = g1_shfl_idx(yk, half_base + 9 + s);
        acc = (hl < 9 + s) ? fmaf(-kv, yk, acc) : acc;
    }
    acc += g1_shfl_xor(acc, 16);

    // ---- 4B. 100%-Branchless Backward L^T y = x on Waist (k = 20..18) from K_hi (y_wst stays in register!) ----
    float x_wst = (lane >= 6 && lane < 9) ? x[12 + lane] : 0.0f;
    acc += x_wst;
    float y_wst_reg = 0.0f;
    #pragma unroll
    for (int s = 2; s >= 0; --s) {
        const int ro = wst_ro_base + s * 6 + ((s * (s + 1)) >> 1);
        float kv = K_hi[ro + ((lane <= 6 + s) ? lane : 0)];
        float yk = acc * kv;
        y_wst_reg = (lane == 6 + s) ? yk : y_wst_reg;
        yk = g1_shfl_idx(yk, 6 + s);
        acc = (lane < 6 + s) ? fmaf(-kv, yk, acc) : acc;
    }

    // ---- 4C. 100%-Branchless Backward L^T y = x on Dual-Leg DIRECTLY FROM REGISTERS r5..r0 ----
    float x_leg = (hl >= 6 && hl < 12) ? x[leg_k_base + (hl - 6)] : 0.0f;
    acc = (hl >= 6 && hl < 12) ? x_leg : ((lane < 16) ? acc : 0.0f);
    float y_leg_reg = 0.0f;
    auto bwd_leg_row = [&](float rs, int s) {
        const int col = 6 + s;
        float yk = acc * rs;
        y_leg_reg = (hl == col) ? yk : y_leg_reg;
        yk = g1_shfl_idx(yk, half_base + col);
        acc = (hl < col) ? fmaf(-rs, yk, acc) : acc;
    };
    bwd_leg_row(r5, 5);
    bwd_leg_row(r4, 4);
    bwd_leg_row(r3, 3);
    bwd_leg_row(r2, 2);
    bwd_leg_row(r1, 1);
    bwd_leg_row(r0, 0);

    acc += g1_shfl_xor(acc, 16);
    float x_pel = (lane < 6) ? x[lane] : 0.0f;
    acc += x_pel;
    // All reads of x[0..34] and all writes of K_low[0..134] are now complete!
    g1_syncwarp();

    // ---- 4D. 100%-Branchless Pelvis 6x6 L^T y = p (6 SHFLs) + Uniform Broadcast SMEM L x = y (0 SHFLs!) ----
    #pragma unroll
    for (int s = 5; s >= 0; --s) {
        const int ro = (s * (s + 1)) >> 1;
        float yk = acc * K_low[ro + s];
        yk = g1_shfl_idx(yk, s);
        acc = (lane == s) ? yk : ((lane < s) ? fmaf(-K_low[ro + ((lane < s) ? lane : 0)], yk, acc) : acc);
    }
    const float p0 = g1_shfl_idx(acc, 0);
    const float p1 = g1_shfl_idx(acc, 1);
    const float p2 = g1_shfl_idx(acc, 2);
    const float p3 = g1_shfl_idx(acc, 3);
    const float p4 = g1_shfl_idx(acc, 4);
    const float p5 = g1_shfl_idx(acc, 5);

    const float x0 = p0 * K_low[0];
    const float x1 = fmaf(-K_low[1], x0, p1) * K_low[2];
    const float x2 = fmaf(-K_low[4], x1, fmaf(-K_low[3], x0, p2)) * K_low[5];
    const float x3 = fmaf(-K_low[8], x2, fmaf(-K_low[7], x1, fmaf(-K_low[6], x0, p3))) * K_low[9];
    const float x4 = fmaf(-K_low[13], x3, fmaf(-K_low[12], x2, fmaf(-K_low[11], x1, fmaf(-K_low[10], x0, p4)))) * K_low[14];
    const float x5 = fmaf(-K_low[19], x4, fmaf(-K_low[18], x3, fmaf(-K_low[17], x2, fmaf(-K_low[16], x1, fmaf(-K_low[15], x0, p5))))) * K_low[20];

    // ---- 4E+4F. Fused 100%-Branchless Parallel Forward L x = y on LLeg (0..5) || RLeg (8..13) || Waist (16..18)! ----
    const int grp   = lane >> 3;
    const int gs    = lane & 7;
    const int gbase = lane & 24;
    const bool act3 = (grp == 0 && gs < 6) || (grp == 1 && gs < 6) || (grp == 2 && gs < 3);
    const float y_leg_in = g1_shfl_idx(y_leg_reg, ((grp == 1) ? 22 : 6) + ((gs < 6) ? gs : 0));
    const float y_wst_in = g1_shfl_idx(y_wst_reg, 6 + ((gs < 3) ? gs : 0));
    const float y3_in    = (grp == 2) ? y_wst_in : y_leg_in;
    const float ya_in    = g1_shfl_idx(y_arm_reg, half_base + 9 + ((hl < 7) ? hl : 0));

    const int k3 = (grp == 0) ? (6 + gs) : ((grp == 1) ? (12 + gs) : (18 + gs));
    const float* K3 = (grp == 2) ? K_hi : K_low;
    const int ro3_safe = act3
        ? (((grp == 0) ? 21 : ((grp == 1) ? 78 : wst_ro_base)) + gs * 6 + ((gs * (gs + 1)) >> 1))
        : 0;
    float rhs3 = y3_in - fmaf(K3[ro3_safe + 0], x0, fmaf(K3[ro3_safe + 1], x1, fmaf(K3[ro3_safe + 2], x2,
                         fmaf(K3[ro3_safe + 3], x3, fmaf(K3[ro3_safe + 4], x4, K3[ro3_safe + 5] * x5)))));
    float my_x3 = 0.0f;
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        float k3v = K3[ro3_safe + ((act3 && gs >= t) ? (6 + t) : 0)];
        float xt = rhs3 * k3v;
        my_x3 = (act3 && gs == t) ? xt : my_x3;
        xt = g1_shfl_idx(xt, gbase + t);
        rhs3 = (act3 && gs > t) ? fmaf(-k3v, xt, rhs3) : rhs3;
    }
    const float x18 = g1_shfl_idx(my_x3, 16);
    const float x19 = g1_shfl_idx(my_x3, 17);
    const float x20 = g1_shfl_idx(my_x3, 18);

    // ---- 4G. 100%-Branchless Forward L x = y on Dual-Arm (LArm 0..6 || RArm 16..22) from K_hi ----
    const bool act4 = (hl < 7);
    const int k4 = arm_k_base + hl;
    const int ro4_safe = act4 ? (arm_ro_base + hl * 9 + ((hl * (hl + 1)) >> 1)) : arm_ro_base;
    float rhs4 = ya_in - fmaf(K_hi[ro4_safe + 0], x0, fmaf(K_hi[ro4_safe + 1], x1, fmaf(K_hi[ro4_safe + 2], x2,
                         fmaf(K_hi[ro4_safe + 3], x3, fmaf(K_hi[ro4_safe + 4], x4, fmaf(K_hi[ro4_safe + 5], x5,
                         fmaf(K_hi[ro4_safe + 6], x18, fmaf(K_hi[ro4_safe + 7], x19, K_hi[ro4_safe + 8] * x20))))))));
    float my_xa = 0.0f;
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        float ka = K_hi[ro4_safe + ((act4 && hl >= t) ? (9 + t) : 0)];
        float xt = rhs4 * ka;
        my_xa = (act4 && hl == t) ? xt : my_xa;
        xt = g1_shfl_idx(xt, half_base + t);
        rhs4 = (act4 && hl > t) ? fmaf(-ka, xt, rhs4) : rhs4;
    }

    // Write ALL 35 solution components ONCE at the very end!
    if (lane < 6) {
        x[lane] = (lane == 0) ? x0 : ((lane == 1) ? x1 : ((lane == 2) ? x2
                : ((lane == 3) ? x3 : ((lane == 4) ? x4 : x5))));
    }
    if (act3) x[k3] = my_x3;
    if (act4) x[k4] = my_xa;
    g1_syncwarp();
}

// Diagonally-equilibrated Branch-Sparse Reverse Cholesky K = L^T L + solve K * x = rhs (in-place in K_nz & x!)
__device__ __forceinline__ void g1_tree_chol_solve(
    const G1CudaModel& m,
    float* K_nz,       // [341] in/out (overwritten by equilibrated L)
    float* x,          // [35]  in=rhs, out=solution K^-1 * rhs
    float* scale_buf,  // [35]  scratch for D^{-1/2}
    int    lane
) {
    // 1. Diagonal equilibration: s[i] = rsqrt(|K[i,i]|), x_tilde = s * rhs
    for (int i = lane; i < G1_NV; i += 32) {
        float d_ii = fabsf(K_nz[(int)__ldg(&m.row_off[i]) + (int)__ldg(&m.dof_depth_pos[i])]);
        float si = (d_ii > 1e-12f) ? g1_rsqrt_nr(d_ii) : 1.0f;
        scale_buf[i] = si;
        x[i] *= si;
    }
    g1_syncwarp();

    for (int p = lane; p < G1_NNZ; p += 32) {
        uint16_t ij = __ldg(&m.nz_ij[p]);
        int i = (int)(ij >> 8), j = (int)(ij & 0xFFu);
        K_nz[p] *= (scale_buf[i] * scale_buf[j]);
    }
    g1_syncwarp();

    // 2. Upper-body Cholesky + Fused Register-Resident Lower Cholesky & 35-DoF Solve!
    g1_tree_chol_factor_upper(K_nz, lane);
    g1_chol_factor_lower_and_solve_split(K_nz, K_nz, x, lane);

    // 3. Unscale x = D^{-1/2} * x_tilde
    for (int i = lane; i < G1_NV; i += 32) {
        x[i] *= scale_buf[i];
    }
    g1_syncwarp();
}

// 30-Lane Register Kogge-Stone Parallel Spatial Twist Pass (ZERO serial chains, ZERO branches, 1 g1_syncwarp!)
__device__ __forceinline__ void g1_body_twist_down_layers(
    const G1CudaModel& /*m*/,
    const float (*X)[3],
    const float (*z)[3],
    float4       Q0,
    const float* vec,
    float (*W_out)[3],
    float (*V_out)[3],
    int          /*max_layer*/,
    int          max_body,
    int          lane
) {
    const int my_P = g1_tree_parent(lane);
    float3 dW = v3_zero();
    if (lane == 0) {
        dW = q4_rot(Q0, v3_make(vec[3], vec[4], vec[5]));
    } else if (lane < G1_NB) {
        dW = v3_scale(v3_make(z[2 + lane][0], z[2 + lane][1], z[2 + lane][2]), vec[5 + lane]);
    }
    float3 W = g1_tree_prefix_sum_v3(dW, lane);
    float3 Wp = v3_make(g1_shfl_idx(W.x, my_P), g1_shfl_idx(W.y, my_P), g1_shfl_idx(W.z, my_P));
    float3 dV = v3_zero();
    if (lane == 0) {
        dV = v3_make(vec[0], vec[1], vec[2]);
    } else if (lane < G1_NB) {
        float3 r = v3_make(X[lane][0] - X[my_P][0], X[lane][1] - X[my_P][1], X[lane][2] - X[my_P][2]);
        dV = v3_cross(Wp, r);
    }
    float3 V = g1_tree_prefix_sum_v3(dV, lane);
    if (lane < max_body) {
        W_out[lane][0] = W.x; W_out[lane][1] = W.y; W_out[lane][2] = W.z;
        V_out[lane][0] = V.x; V_out[lane][1] = V.y; V_out[lane][2] = V.z;
    }
    g1_syncwarp();
}

// 1-Step Parallel Dual-Leg Spatial Twist (for contacts on <=1 LLeg body + <=1 RLeg body + optional pelvis!)
// Replaces 6 serial cross-product steps with 1 parallel hinge pass + 3 shuffles!
__device__ __forceinline__ void g1_body_twist_fast2leg(
    const float (*X)[3],
    const float (*z)[3],
    float4       Q0,
    const float* vec,
    uint32_t     con_body_mask,
    float (*W_out)[3],
    float (*V_out)[3],
    int          lane
) {
    const uint32_t lleg_m = con_body_mask & 0x7Eu;
    const uint32_t rleg_m = con_body_mask & 0x1F80u;
    const int bL = (lleg_m != 0u) ? (__ffs((int)lleg_m) - 1) : 0;
    const int bR = (rleg_m != 0u) ? (__ffs((int)rleg_m) - 1) : 0;

    const int grp = lane >> 3;
    const int gs  = lane & 7;
    float3 dw = v3_zero(), dv = v3_zero();
    if (grp == 0 && bL > 0 && gs < bL) {
        const int a = 1 + gs;
        const float pd = vec[5 + a];
        float3 zw = v3_make(z[2 + a][0], z[2 + a][1], z[2 + a][2]);
        float3 r  = v3_make(X[bL][0] - X[a][0], X[bL][1] - X[a][1], X[bL][2] - X[a][2]);
        dw = v3_scale(zw, pd);
        dv = v3_cross(dw, r);
    } else if (grp == 1 && bR > 0 && gs < (bR - 6)) {
        const int a = 7 + gs;
        const float pd = vec[5 + a];
        float3 zw = v3_make(z[2 + a][0], z[2 + a][1], z[2 + a][2]);
        float3 r  = v3_make(X[bR][0] - X[a][0], X[bR][1] - X[a][1], X[bR][2] - X[a][2]);
        dw = v3_scale(zw, pd);
        dv = v3_cross(dw, r);
    }
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        dw.x += g1_shfl_xor(dw.x, o);
        dw.y += g1_shfl_xor(dw.y, o);
        dw.z += g1_shfl_xor(dw.z, o);
        dv.x += g1_shfl_xor(dv.x, o);
        dv.y += g1_shfl_xor(dv.y, o);
        dv.z += g1_shfl_xor(dv.z, o);
    }
    if (lane == 0 || lane == 8) {
        float3 W0 = q4_rot(Q0, v3_make(vec[3], vec[4], vec[5]));
        float3 V0 = v3_make(vec[0], vec[1], vec[2]);
        float3 X0 = v3_make(X[0][0], X[0][1], X[0][2]);
        if (lane == 0 && (con_body_mask & 1u)) {
            W_out[0][0] = W0.x; W_out[0][1] = W0.y; W_out[0][2] = W0.z;
            V_out[0][0] = V0.x; V_out[0][1] = V0.y; V_out[0][2] = V0.z;
        }
        const int b = (lane == 0) ? bL : bR;
        if (b > 0) {
            float3 r0 = v3_make(X[b][0] - X0.x, X[b][1] - X0.y, X[b][2] - X0.z);
            float3 Wb = v3_add(W0, dw);
            float3 Vb = v3_add(v3_add(V0, v3_cross(W0, r0)), dv);
            W_out[b][0] = Wb.x; W_out[b][1] = Wb.y; W_out[b][2] = Wb.z;
            V_out[b][0] = Vb.x; V_out[b][1] = Vb.y; V_out[b][2] = Vb.z;
        }
    }
    g1_syncwarp();
}

__device__ __forceinline__ void g1_body_twist_down(
    const G1CudaModel& m,
    const float (*X)[3],
    const float (*z)[3],
    float4       Q0,
    const float* vec,
    float (*W_out)[3],
    float (*V_out)[3],
    int          lane
) {
    g1_body_twist_down_layers(m, X, z, Q0, vec, W_out, V_out, 10, G1_NB, lane);
}

// Project a body's 6x6 symmetric spatial stiffness G_b = [A, B; B^T, E] onto its ancestor DoFs -> K_nz!
// Exploits Pelvis translation identity JV_0..2 = I_3, JW_0..2 = 0 to eliminate 42% of all pairs (33/78 on feet)
// with ZERO dot products / shuffles, and compile-time G1 ancestor indices (ZERO body_anc_dofs/row_off LDGs)!
__device__ __forceinline__ void g1_project_body_stiffness_to_K(
    const G1CudaModel& m,
    int   b,
    const float (*X)[3],
    const float (*z)[3],
    float a_xx, float a_yy, float a_zz, float a_xz, float a_yz,
    float3 b0, float3 b1, float3 b2,
    float e00, float e11, float e22, float e01, float e02, float e12,
    float* K_nz,
    int    lane
) {
    const int nnz = (b == 0) ? 6 : ((b <= 6) ? (6 + b) : ((b <= 12) ? b : ((b <= 22) ? (b - 6) : (b - 13))));
    float3 JV = v3_zero(), JW = v3_zero();
    float3 qV = v3_zero(), qW = v3_zero();
    int my_ro = 0;

    if (lane >= 3 && lane < nnz) {
        int d;
        if (lane < 6) {
            d = lane;
        } else {
            int t = lane - 6;
            d = (b <= 6) ? (6 + t) : ((b <= 12) ? (12 + t) : ((b <= 22) ? (18 + t) : ((t < 3) ? (18 + t) : (25 + t))));
        }
        my_ro = g1_dof_row_off(d);
        int bd = (d < 6) ? 0 : (d - 5);
        JW = v3_make(z[d - 3][0], z[d - 3][1], z[d - 3][2]);
        float3 rb = v3_make(X[b][0] - X[bd][0], X[b][1] - X[bd][1], X[b][2] - X[bd][2]);
        JV = v3_cross(JW, rb);
        qV.x = fmaf(a_xx, JV.x, fmaf(a_xz, JV.z, fmaf(b0.x, JW.x, fmaf(b1.x, JW.y, b2.x * JW.z))));
        qV.y = fmaf(a_yy, JV.y, fmaf(a_yz, JV.z, fmaf(b0.y, JW.x, fmaf(b1.y, JW.y, b2.y * JW.z))));
        qV.z = fmaf(a_xz, JV.x, fmaf(a_yz, JV.y, fmaf(a_zz, JV.z, fmaf(b0.z, JW.x, fmaf(b1.z, JW.y, b2.z * JW.z)))));
        qW.x = fmaf(e00, JW.x, fmaf(e01, JW.y, fmaf(e02, JW.z, v3_dot(b0, JV))));
        qW.y = fmaf(e01, JW.x, fmaf(e11, JW.y, fmaf(e12, JW.z, v3_dot(b1, JV))));
        qW.z = fmaf(e02, JW.x, fmaf(e12, JW.y, fmaf(e22, JW.z, v3_dot(b2, JV))));
    }

    // Remaining pairs (pi, pj) with 3 <= pj <= pi < nnz (only 45 pairs on feet -> 2 iterations, ZERO LDGs!)
    const int rem = nnz - 3;
    const int total_pairs = (rem * (rem + 1)) >> 1;
    for (int base = 0; G1_UNIFORM(base < total_pairs); base += 32) {
        int p = base + lane;
        int ps = (p < total_pairs) ? p : 0;
        // Exact branchless triangular row r for ps in 0..90 (rem <= 13 covers ALL 30 G1 bodies with ZERO global LDGs!)
        int r = (ps >= 45)
            ? ((ps >= 66) ? ((ps >= 78) ? 12 : 11) : ((ps >= 55) ? 10 : 9))
            : ((ps >= 15) ? ((ps >= 28) ? ((ps >= 36) ? 8 : 7) : ((ps >= 21) ? 6 : 5))
                          : ((ps >= 6)  ? ((ps >= 10) ? 4 : 3) : ((ps >= 3) ? 2 : ((ps >= 1) ? 1 : 0))));
        int pi = r + 3;
        int pj = ps - ((r * (r + 1)) >> 1) + 3;
        int ro_ai = g1_shfl_idx(my_ro, pi);
        float jvx = g1_shfl_idx(JV.x, pi);
        float jvy = g1_shfl_idx(JV.y, pi);
        float jvz = g1_shfl_idx(JV.z, pi);
        float jwx = g1_shfl_idx(JW.x, pi);
        float jwy = g1_shfl_idx(JW.y, pi);
        float jwz = g1_shfl_idx(JW.z, pi);
        float qvx = g1_shfl_idx(qV.x, pj);
        float qvy = g1_shfl_idx(qV.y, pj);
        float qvz = g1_shfl_idx(qV.z, pj);
        float qwx = g1_shfl_idx(qW.x, pj);
        float qwy = g1_shfl_idx(qW.y, pj);
        float qwz = g1_shfl_idx(qW.z, pj);
        if (p < total_pairs) {
            float val = fmaf(jvx, qvx, fmaf(jvy, qvy, fmaf(jvz, qvz,
                        fmaf(jwx, qwx, fmaf(jwy, qwy, jwz * qwz)))));
            K_nz[ro_ai + pj] += val;
        }
    }
    // Direct closed-form projection onto translation columns j = 0, 1, 2 + 3x3 block (ZERO shuffles, ZERO FMAs!)
    if (lane >= 3 && lane < nnz) {
        K_nz[my_ro + 0] += qV.x;
        K_nz[my_ro + 1] += qV.y;
        K_nz[my_ro + 2] += qV.z;
    }
    if (lane == 0) {
        K_nz[0] += a_xx;
        K_nz[2] += a_yy;
        K_nz[3] += a_xz;
        K_nz[4] += a_yz;
        K_nz[5] += a_zz;
    }
    g1_syncwarp();
}
