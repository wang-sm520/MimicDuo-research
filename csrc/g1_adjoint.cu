#include <type_traits>
// G1Cuda Exact SPD Tree-Packed Analytical IFT Adjoint (B0-B5) & Differentiable 32-Link Kinematics VJP.
// Architecture: 1 World = 1 Warp (32 lanes), ultra-compact 544 B L2-resident substep tape,
// World-Frame CRBA into 341-NNZ tree-packed K_nz (1,376 B!) + 6x6 Per-Body Spatial Stiffness Reduction +
// Diagonally-Equilibrated Branch-Sparse Reverse Cholesky (100% EXACT SPD even during fast sliding!) +
// O(1) H*mu identity + Unified 72-pt Pyramidal Contact Geometry VJP.

#include "g1_math.cuh"
#include <atomic>

// Inline PTX warp primitives: bypass CUDA 13 sm_89 __cuda_sm70_* CALL.REL.NOINC outlining!
__device__ __forceinline__ void adj_syncwarp() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
template <int MASK>
__device__ __forceinline__ float adj_shfl_xor_c(float v) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "n"(MASK));
    return r;
}
template <int MASK>
__device__ __forceinline__ float3 adj_shfl_xor_v3_c(float3 v) {
    float rx, ry, rz;
    asm volatile(
        "shfl.sync.bfly.b32 %0, %3, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.bfly.b32 %1, %4, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.bfly.b32 %2, %5, %6, 31, 0xffffffff;"
        : "=f"(rx), "=f"(ry), "=f"(rz)
        : "f"(v.x), "f"(v.y), "f"(v.z), "n"(MASK)
    );
    return make_float3(rx, ry, rz);
}
template <int SRC>
__device__ __forceinline__ float adj_shfl_idx16_c(float v) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x101f, 0xffffffff;" : "=f"(r) : "f"(v), "n"(SRC));
    return r;
}
template <int SRC>
__device__ __forceinline__ float3 adj_shfl_idx_v3_c(float3 v) {
    float rx, ry, rz;
    asm volatile(
        "shfl.sync.idx.b32 %0, %3, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %4, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %5, %6, 31, 0xffffffff;"
        : "=f"(rx), "=f"(ry), "=f"(rz)
        : "f"(v.x), "f"(v.y), "f"(v.z), "n"(SRC)
    );
    return make_float3(rx, ry, rz);
}
__device__ __forceinline__ uint32_t adj_redux_or_u32(uint32_t v) {
    uint32_t r;
    asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ float3 adj_shfl_idx_v3(float3 v, int src) {
    float rx, ry, rz;
    asm volatile(
        "shfl.sync.idx.b32 %0, %3, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %4, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %5, %6, 31, 0xffffffff;"
        : "=f"(rx), "=f"(ry), "=f"(rz)
        : "f"(v.x), "f"(v.y), "f"(v.z), "r"(src)
    );
    return make_float3(rx, ry, rz);
}

// 1-instruction MUFU.RSQ (for positive diagonal equilibration where exact scaling isn't needed!)
__device__ __forceinline__ float adj_rsqrt_approx(float d) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(d));
    return inv;
}

// Denormal-free 4-instruction MUFU.RSQ + 1 Newton-Raphson step (full 23-bit IEEE fp32 precision for d >= 1e-24!)
__device__ __forceinline__ float adj_rsqrt_nr(float d) {
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(d));
    return inv * fmaf(-0.5f * d, inv * inv, 1.5f);
}

__device__ __constant__ uint8_t kAdjSegStart[32] = {
    0,
    1, 1, 1, 1, 1, 1,
    7, 7, 7, 7, 7, 7,
    13, 13, 13,
    16, 16, 16, 16, 16, 16, 16,
    23, 23, 23, 23, 23, 23, 23,
    32, 32
};

// 30-lane register Kogge-Stone root-to-leaf tree prefix sum (ZERO syncwarps, ZERO SMEM, packed inline SHFL!)
// Input: lane 0 holds root value v[0]; lanes 1..29 hold per-body delta d[b].
// Output: lane b (0..29) holds v[0] + sum_{anc in path(0->b)} d[anc].
__device__ __forceinline__ float3 adj_tree_prefix_sum_v3(float3 v, int lane) {
    const int ss = (int)kAdjSegStart[lane];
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

__device__ __constant__ uint8_t kAdjSegEnd[32] = {
    0,
    6, 6, 6, 6, 6, 6,
    12, 12, 12, 12, 12, 12,
    15, 15, 15,
    22, 22, 22, 22, 22, 22, 22,
    29, 29, 29, 29, 29, 29, 29,
    0, 0
};

// 30-lane register Kogge-Stone leaf-to-root subtree sum (ZERO syncwarps, ZERO SMEM, packed inline SHFL!)
// Input: lane b (0..29) holds per-body vector v[b]. Output: lane b holds sum_{k in subtree(b)} v[k].
template <bool NEED_ROOT = true>
__device__ __forceinline__ float3 adj_tree_subtree_sum_v3(float3 v, int lane) {
    const int se = (int)kAdjSegEnd[lane];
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
    if constexpr (NEED_ROOT) {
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
    }
    return v;
}

// Zero-cancellation fused subtree sum with strict-descendant child shift s:
// Output: out[b] = v[b] + sum_{strict desc k of b} (v[k] + s[k]) (27 SHFLs vs 42 SHFLs!)
__device__ __forceinline__ float3 adj_tree_subtree_sum_strict_v3(float3 v, float3 s, int lane) {
    const int se = (int)kAdjSegEnd[lane];
    float3 u = (lane >= 1) ? v3_add(v, s) : v;
    float tx, ty, tz;
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 1, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(u.x), "f"(u.y), "f"(u.z)
    );
    if (lane + 1 <= se) { u.x += tx; u.y += ty; u.z += tz; }
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 2, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 2, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 2, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(u.x), "f"(u.y), "f"(u.z)
    );
    if (lane + 2 <= se) { u.x += tx; u.y += ty; u.z += tz; }
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 4, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 4, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 4, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(u.x), "f"(u.y), "f"(u.z)
    );
    if (lane + 4 <= se) { u.x += tx; u.y += ty; u.z += tz; }
    float a16x, a16y, a16z, a23x, a23y, a23z;
    asm volatile(
        "shfl.sync.idx.b32 %0, %6, 16, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %7, 16, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %8, 16, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %3, %6, 23, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %4, %7, 23, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %5, %8, 23, 31, 0xffffffff;"
        : "=f"(a16x), "=f"(a16y), "=f"(a16z), "=f"(a23x), "=f"(a23y), "=f"(a23z)
        : "f"(u.x), "f"(u.y), "f"(u.z)
    );
    float arm_x = a16x + a23x, arm_y = a16y + a23y, arm_z = a16z + a23z;
    if (lane >= 13 && lane <= 15) { u.x += arm_x; u.y += arm_y; u.z += arm_z; }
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
        : "f"(u.x), "f"(u.y), "f"(u.z)
    );
    asm volatile(
        "shfl.sync.down.b32 %0, %3, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %1, %4, 1, 31, 0xffffffff;\n\t"
        "shfl.sync.down.b32 %2, %5, 1, 31, 0xffffffff;"
        : "=f"(tx), "=f"(ty), "=f"(tz) : "f"(u.x), "f"(u.y), "f"(u.z)
    );
    if (lane == 0)       return v3_make(v.x + l1x + l7x + w13x, v.y + l1y + l7y + w13y, v.z + l1z + l7z + w13z);
    if (lane == 15)      return v3_make(v.x + arm_x, v.y + arm_y, v.z + arm_z);
    if (lane + 1 <= se)  return v3_make(v.x + tx, v.y + ty, v.z + tz);
    return v;
}

__device__ __constant__ uint16_t kAdjRowOff[36] = {
    0, 1, 3, 6, 10, 15,
    21, 28, 36, 45, 55, 66,
    78, 85, 93, 102, 112, 123,
    135, 142, 150,
    159, 169, 180, 192, 205, 219, 234,
    250, 260, 271, 283, 296, 310, 325, 341
};

__device__ __constant__ uint8_t kAdjBodyAncNnz[30] = {
    6, 7, 8, 9, 10, 11, 12, 7, 8, 9, 10, 11, 12, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 13, 14, 15, 16
};

__device__ __constant__ uint8_t kAdjBodyAncDofs[30][16] = {
    { 0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,12, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,12,13, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,12,13,14, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,12,13,14,15, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,12,13,14,15,16, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,12,13,14,15,16,17, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19, 0, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20, 0, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21,22, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21,22,23, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21,22,23,24, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21,22,23,24,25, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21,22,23,24,25,26, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,21,22,23,24,25,26,27},
    { 0, 1, 2, 3, 4, 5,18,19,20,28, 0, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,28,29, 0, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,28,29,30, 0, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,28,29,30,31, 0, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,28,29,30,31,32, 0, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,28,29,30,31,32,33, 0},
    { 0, 1, 2, 3, 4, 5,18,19,20,28,29,30,31,32,33,34},
};

__device__ __constant__ uint8_t kAdjSymPairPi136[136] = {
    0,1,1,2,2,2,3,3,3,3,4,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,
    8,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,10,10,10,
    11,11,11,11,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,12,12,12,12,12,
    13,13,13,13,13,13,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
};
__device__ __constant__ uint8_t kAdjSymPairPj136[136] = {
    0,0,1,0,1,2,0,1,2,3,0,1,2,3,4,0,1,2,3,4,5,0,1,2,3,4,5,6,0,1,2,3,4,5,6,7,
    0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5,6,7,8,9,10,
    0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,3,4,5,6,7,8,9,10,11,12,
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
};

// Unified per-geom friction uses g1_contact_mu(...) from g1_math.cuh (exact forward/backward parity!)

// Zero-shuffle, zero-GMEM-load body 6x6 stiffness projection into K_nz!
// Directly emits all Pelvis-translation columns (pj=0..2) from registers (0 FMAs, 0 SMEM traffic),
// cutting pair projections from 78 -> 45 (3 -> 2 iters on feet) with odd-stride-13 bank-conflict-free SMEM!
__device__ __forceinline__ void adj_project_body_stiffness_to_K(
    int b,
    const float (*X)[3],
    const float (*z)[3],   // [32][3]: z[0..2]=pelvis R cols, z[3..31]=hinge axes b=1..29
    const float* st,       // [20] in SMEM (s.mu)
    float*       jq_smem,  // [169] scratch (s.u.b2.js.J: 13 x 13 odd stride!)
    float*       K_nz,
    int          lane
) {
    const int nnz = (int)kAdjBodyAncNnz[b];
    if (lane == 0) {
        K_nz[0] += st[0]; // a_xx
        K_nz[2] += st[1]; // a_yy
        K_nz[3] += st[3]; // a_xz
        K_nz[4] += st[4]; // a_yz
        K_nz[5] += st[2]; // a_zz
    } else if (lane >= 3 && lane < nnz) {
        int d  = (int)kAdjBodyAncDofs[b][lane];
        int bd = (d < 6) ? 0 : (d - 5);
        float3 JW = v3_make(z[d - 3][0], z[d - 3][1], z[d - 3][2]);
        float3 rb = v3_make(X[b][0] - X[bd][0], X[b][1] - X[bd][1], X[b][2] - X[bd][2]);
        float3 JV = v3_cross(JW, rb);

        float a_xx = st[0], a_yy = st[1], a_zz = st[2], a_xz = st[3], a_yz = st[4];
        float3 b0 = v3_make(st[5], st[6], st[7]);
        float3 b1 = v3_make(st[8], st[9], st[10]);
        float3 b2 = v3_make(st[11], st[12], st[13]);
        float e00 = st[14], e11 = st[15], e22 = st[16], e01 = st[17], e02 = st[18], e12 = st[19];

        float3 qV, qW;
        qV.x = a_xx * JV.x + a_xz * JV.z + b0.x * JW.x + b1.x * JW.y + b2.x * JW.z;
        qV.y = a_yy * JV.y + a_yz * JV.z + b0.y * JW.x + b1.y * JW.y + b2.y * JW.z;
        qV.z = a_xz * JV.x + a_yz * JV.y + a_zz * JV.z + b0.z * JW.x + b1.z * JW.y + b2.z * JW.z;
        qW.x = v3_dot(b0, JV) + e00 * JW.x + e01 * JW.y + e02 * JW.z;
        qW.y = v3_dot(b1, JV) + e01 * JW.x + e11 * JW.y + e12 * JW.z;
        qW.z = v3_dot(b2, JV) + e02 * JW.x + e12 * JW.y + e22 * JW.z;

        // Direct register write of Pelvis translation columns (pj = 0, 1, 2) -> 0 FMAs, 0 SMEM reads!
        int ro = (int)kAdjRowOff[d];
        K_nz[ro + 0] += qV.x;
        K_nz[ro + 1] += qV.y;
        K_nz[ro + 2] += qV.z;

        float* row = jq_smem + (lane - 3) * 13;
        row[0] = JV.x; row[1] = JV.y; row[2] = JV.z;
        row[3] = JW.x; row[4] = JW.y; row[5] = JW.z;
        row[6] = qV.x; row[7] = qV.y; row[8] = qV.z;
        row[9] = qW.x; row[10] = qW.y; row[11] = qW.z;
    }
    adj_syncwarp();

    const int m = nnz - 3;
    const int total_pairs = (m * (m + 1)) >> 1;
    for (int base = 0; base < total_pairs; base += 32) {
        int p = base + lane;
        if (p < total_pairs) {
            int pi = (int)kAdjSymPairPi136[p];
            int pj = (int)kAdjSymPairPj136[p];
            const float* ri = jq_smem + pi * 13;
            const float* rj = jq_smem + pj * 13;
            float val = fmaf(ri[0], rj[6], fmaf(ri[1], rj[7], fmaf(ri[2], rj[8],
                        fmaf(ri[3], rj[9], fmaf(ri[4], rj[10], ri[5] * rj[11])))));
            int ai = (int)kAdjBodyAncDofs[b][pi + 3];
            K_nz[(int)kAdjRowOff[ai] + (pj + 3)] += val;
        }
    }
    adj_syncwarp();
}

// Hit-compacted zero-shuffle batched reduction of 20 floats into out[20] using buf[260] (20 x 13, odd stride = 0 bank conflicts!)
__device__ __forceinline__ void adj_reduce20_hits(
    uint32_t hit_mask,
    bool hit,
    const float v[20],
    float* buf,
    float* out,
    int lane
) {
    int n_hit = __popc(hit_mask);
    if (n_hit == 1) {
        if (hit) {
            #pragma unroll
            for (int k = 0; k < 20; ++k) out[k] = v[k];
        }
        adj_syncwarp();
        return;
    }
    int my_slot = __popc(hit_mask & ((1u << lane) - 1u));
    for (int off = 0; off < n_hit; off += 13) {
        int c_len = min(n_hit - off, 13);
        if (hit && my_slot >= off && my_slot < off + 13) {
            int sl = my_slot - off;
            #pragma unroll
            for (int k = 0; k < 20; ++k) buf[k * 13 + sl] = v[k];
        }
        adj_syncwarp();
        if (lane < 20) {
            float acc = (off == 0) ? 0.0f : out[lane];
            for (int i = 0; i < c_len; ++i) acc += buf[lane * 13 + i];
            out[lane] = acc;
        }
        adj_syncwarp();
    }
}

// Hit-compacted zero-shuffle batched SMEM reduction for B3b (18 floats, or 24 with impulse_clip)
// Reuses dead s.u.b4.cr.red_scratch[270]: scratch[0..245] + out[246..269]!
__device__ __forceinline__ void adj_reduce_b3b_hits(
    uint32_t hit_mask,
    bool hit,
    bool has_clip,
    float imp_scale,
    float3 F_beta, float3 N_beta,
    float3 W_lam,  float3 T_lam,
    float3 fb_acc, float3 tb_acc,
    float* scratch,
    int lane
) {
    float* out = scratch + 246;
    const int n_hit = __popc(hit_mask);
    if (n_hit == 1) {
        if (hit) {
            out[0]  = F_beta.x; out[1]  = F_beta.y; out[2]  = F_beta.z;
            out[3]  = N_beta.x; out[4]  = N_beta.y; out[5]  = N_beta.z;
            out[6]  = W_lam.x;  out[7]  = W_lam.y;  out[8]  = W_lam.z;
            out[9]  = T_lam.x;  out[10] = T_lam.y;  out[11] = T_lam.z;
            out[12] = fb_acc.x; out[13] = fb_acc.y; out[14] = fb_acc.z;
            out[15] = tb_acc.x; out[16] = tb_acc.y; out[17] = tb_acc.z;
            if (has_clip) {
                out[18] = F_beta.x * imp_scale; out[19] = F_beta.y * imp_scale; out[20] = F_beta.z * imp_scale;
                out[21] = N_beta.x * imp_scale; out[22] = N_beta.y * imp_scale; out[23] = N_beta.z * imp_scale;
            }
        }
        adj_syncwarp();
        return;
    }
    const int my_slot = __popc(hit_mask & ((1u << lane) - 1u));
    const int CHUNK   = has_clip ? 9 : 13; // 24*9=216 <= 246, 18*13=234 <= 246 (odd stride -> 0 bank conflicts!)
    const int n_ch    = has_clip ? 24 : 18;
    for (int off = 0; off < n_hit; off += CHUNK) {
        int c_len = min(n_hit - off, CHUNK);
        if (hit && my_slot >= off && my_slot < off + CHUNK) {
            int sl = my_slot - off;
            scratch[ 0 * CHUNK + sl] = F_beta.x; scratch[ 1 * CHUNK + sl] = F_beta.y; scratch[ 2 * CHUNK + sl] = F_beta.z;
            scratch[ 3 * CHUNK + sl] = N_beta.x; scratch[ 4 * CHUNK + sl] = N_beta.y; scratch[ 5 * CHUNK + sl] = N_beta.z;
            scratch[ 6 * CHUNK + sl] = W_lam.x;  scratch[ 7 * CHUNK + sl] = W_lam.y;  scratch[ 8 * CHUNK + sl] = W_lam.z;
            scratch[ 9 * CHUNK + sl] = T_lam.x;  scratch[10 * CHUNK + sl] = T_lam.y;  scratch[11 * CHUNK + sl] = T_lam.z;
            scratch[12 * CHUNK + sl] = fb_acc.x; scratch[13 * CHUNK + sl] = fb_acc.y; scratch[14 * CHUNK + sl] = fb_acc.z;
            scratch[15 * CHUNK + sl] = tb_acc.x; scratch[16 * CHUNK + sl] = tb_acc.y; scratch[17 * CHUNK + sl] = tb_acc.z;
            if (has_clip) {
                scratch[18 * CHUNK + sl] = F_beta.x * imp_scale; scratch[19 * CHUNK + sl] = F_beta.y * imp_scale; scratch[20 * CHUNK + sl] = F_beta.z * imp_scale;
                scratch[21 * CHUNK + sl] = N_beta.x * imp_scale; scratch[22 * CHUNK + sl] = N_beta.y * imp_scale; scratch[23 * CHUNK + sl] = N_beta.z * imp_scale;
            }
        }
        adj_syncwarp();
        if (lane < n_ch) {
            float acc = (off == 0) ? 0.0f : out[lane];
            const float* row = scratch + lane * CHUNK;
            for (int i = 0; i < c_len; ++i) acc += row[i];
            out[lane] = acc;
        }
        adj_syncwarp();
    }
}

namespace {

// Phase-aliased zero-spill ultra-compact shared memory (5,376 B/warp EXACT!):
//   - 5,376 B + 1,024 B HW reserved = 6,400 B -> 16 blocks/SM EXACT on BOTH Ada sm_89 & Blackwell sm_120!
//   - Keeps AL[30][3], A_bA[30][3], z[32][3] (incl. Pelvis R cols!), v[0..2,6..34] & vstar[35] in SMEM!
//   - Stride-4 Q_bWl[30][4] at offset 0 (16B-aligned LDS.128, zero-sync in-place Q -> bWl overwrite in B4b!)
//   - Pelvis CRBA J[0] staged in dead s.mu[0..9] -> J[29][10] + K_nz[341] fits 5,376 B EXACT!
struct alignas(16) AdjSmem {
    // Persistent across substep phases (2,852 B)
    float Q_bWl[G1_NB][4];      // 480 B (offset 0, 16B-aligned!): Q[0..29] in B2a..B4b, bWl[0..29][0..2] in B4c!
    float X[G1_NB][3];          // 360 B
    float z[32][3];             // 384 B: [0..2]=pelvis R cols, [3..31]=hinge axes b=1..29
    float W[G1_NB][3];          // 360 B
    float AL[G1_NB][3];         // 360 B (computed in B2a -> ZERO B4a2 pass!)
    float A_bA[G1_NB][3];       // 360 B (holds A in B2a..B4b, overwritten in-place by bA in B4b..B4c!)
    float v_pack[32];           // 128 B: [0..2]=v[0..2], [3..31]=v[6..34] (v[3..5] read once on lane 0!)
    float vstar[G1_NV];         // 140 B
    float vbar[G1_NV];          // 140 B
    float mu[G1_NV];            // 140 B (also holds Pelvis J[0][0..9] in B2b..B2c & B2d st[0..19]!)

    union {
        // Phase B0..B2e (2,524 B -> 5,376 B EXACT!)
        struct {
            union {
                float J[G1_NB - 1][10]; // 1,160 B: bodies 1..29 (J[0] in s.mu[0..9]!); B2d scratch 290 floats!
                float scale[G1_NV];     //   140 B: B2e Cholesky equilibration (J is DEAD!)
            } js;
            float K_nz[G1_NNZ];         // 1,364 B: exact 341 floats (stages q_in & qbar in B0..B2a!)
        } b2;

        // Phase B3..B5 (2,520 B -> 5,372 B <= 5,376 B!)
        struct {
            float Wl[G1_NB][3];      // 360 B
            float Vl_bVl[G1_NB][3];  // 360 B (Vl in B4a..B4b, overwritten in-place by bVl at end of B4b!)
            float fb[G1_NB][3];      // 360 B
            float tb[G1_NB][3];      // 360 B
            union {
                // Contact scratch (ONLY live during B3b!)
                struct {
                    float V0[G1_NB][3]; // 360 B
                    float Ws[G1_NB][3]; // 360 B
                    float Vs[G1_NB][3]; // 360 B
                } c;                    // 1,080 B
                float red_scratch[270]; // 1,080 B (reuses dead V0/Ws/Vs on final B3b chunk for zero-shuffle SMEM reduction!)
                // Post-B3b RNE/Limit Pq + Q0_save (ONLY live AFTER B3b: B4b..B5! bW/bAL stay 100% in registers!)
                struct {
                    float Pq[G1_NV];    // 140 B
                    float Q0_save[4];   //  16 B (saved on lane 0 in B4b!)
                } r;                    // 156 B <= 1,080 B!
            } cr;
        } b4;
    } u;
};
static_assert(sizeof(AdjSmem) <= 5376, "AdjSmem must fit <= 5376 B for 16 blk/SM on sm_89 & sm_120!");

// Compile-time Unitree G1 symmetric pair table (0..44) & axis IDs
__device__ __constant__ uint8_t kAdjSymPairPi[45] = {
    0, 1,1, 2,2,2, 3,3,3,3, 4,4,4,4,4, 5,5,5,5,5,5,
    6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7, 8,8,8,8,8,8,8,8,8
};
__device__ __constant__ uint8_t kAdjSymPairPj[45] = {
    0, 0,1, 0,1,2, 0,1,2,3, 0,1,2,3,4, 0,1,2,3,4,5,
    0,1,2,3,4,5,6, 0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7,8
};
__device__ __constant__ uint8_t kAdjAxisId[30] = {
    0,
    1, 0, 2, 1, 1, 0,
    1, 0, 2, 1, 1, 0,
    2, 0, 1,
    1, 0, 2, 1, 0, 1, 2,
    1, 0, 2, 1, 0, 1, 2
};

__device__ __constant__ int8_t kAdjParent[30] = {
    -1,
    0, 1, 2, 3, 4, 5,
    0, 7, 8, 9, 10, 11,
    0, 13, 14,
    15, 16, 17, 18, 19, 20, 21,
    15, 23, 24, 25, 26, 27, 28
};

// Fused Equilibrated Register-Column Reverse Cholesky Factor + Fused L^T y = rhs + Zero-Div L x = y!
// Stores inv_l = 1/L_kk directly on diagonal of K_nz (eliminating all 70 serial g1_rcp_nr calls),
// eliminates the 341-element equilibration SMEM sweep, eliminates Pelvis stack STL/LDL, and runs all
// 4 limbs in parallel in downward L x = y!
__device__ __forceinline__ void adj_tree_chol_solve(
    float* __restrict__ K_nz,       // [341] in/out
    const float* __restrict__ rhs,  // [35]  in=rhs (s.vbar)
    float* __restrict__ x,          // [35]  out=K^-1 * rhs (s.mu)
    float* __restrict__ scale_buf,  // [35]  scratch for D^{-1/2}
    int lane
) {
    // 0. Compute diagonal equilibration scales D^{-1/2} (1-instr MUFU.RSQ!) and scale RHS directly into x
    for (int i = lane; i < G1_NV; i += 32) {
        float d_ii = fabsf(K_nz[(int)kAdjRowOff[i + 1] - 1]);
        float si = (d_ii > 1e-12f) ? adj_rsqrt_approx(d_ii) : 1.0f;
        scale_buf[i] = si;
        x[i] = rhs[i] * si;
    }
    adj_syncwarp();

    const int hl = lane & 15;

    // ------------------------------------------------------------------------
    // 1. Dual-Arm Parallel Register-Column Factor (LArm 21..27 || RArm 28..34)
    //    + Fused L^T y = x + Immediate SMEM Broadcast (cuts 35 SHFL -> 10 SHFL!)
    // ------------------------------------------------------------------------
    {
        const int k_base  = (lane < 16) ? 21 : 28;
        const int ro_base = (lane < 16) ? 159 : 250;
        const int col_dof = (hl < 6) ? hl : ((hl < 9) ? (12 + hl) : (k_base + hl - 9));
        const float s_col = scale_buf[col_dof];

        float a0 = (hl <=  9) ? K_nz[ro_base +  0 + hl] * (scale_buf[k_base + 0] * s_col) : 0.0f;
        float a1 = (hl <= 10) ? K_nz[ro_base + 10 + hl] * (scale_buf[k_base + 1] * s_col) : 0.0f;
        float a2 = (hl <= 11) ? K_nz[ro_base + 21 + hl] * (scale_buf[k_base + 2] * s_col) : 0.0f;
        float a3 = (hl <= 12) ? K_nz[ro_base + 33 + hl] * (scale_buf[k_base + 3] * s_col) : 0.0f;
        float a4 = (hl <= 13) ? K_nz[ro_base + 46 + hl] * (scale_buf[k_base + 4] * s_col) : 0.0f;
        float a5 = (hl <= 14) ? K_nz[ro_base + 60 + hl] * (scale_buf[k_base + 5] * s_col) : 0.0f;
        float a6 =              K_nz[ro_base + 75 + hl] * (scale_buf[k_base + 6] * s_col);
        float x_col = (hl >= 9) ? x[col_dof] : 0.0f;

        // s = 6 (diag at hl=15) -> packed inline 16-lane SHFL block, ZERO syncwarps, ZERO LDS!
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<15>(a6), 1e-10f));
            a6 = (hl < 15) ? (a6 * inv_l) : inv_l;
            K_nz[ro_base + 75 + hl] = a6;
            float ys_r, k14, k13, k12, k11, k10, k9;
            asm volatile(
                "shfl.sync.idx.b32 %0, %7, 15, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %8, 14, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %8, 13, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %8, 12, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %4, %8, 11, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %5, %8, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %6, %8,  9, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k14), "=f"(k13), "=f"(k12), "=f"(k11), "=f"(k10), "=f"(k9)
                : "f"(x_col), "f"(a6)
            );
            float ys = ys_r * inv_l;
            if (hl == 15) x[col_dof] = ys;
            if (hl < 15) x_col = fmaf(-a6, ys, x_col);
            a5 = fmaf(-k14, a6, a5); a4 = fmaf(-k13, a6, a4); a3 = fmaf(-k12, a6, a3);
            a2 = fmaf(-k11, a6, a2); a1 = fmaf(-k10, a6, a1); a0 = fmaf(-k9,  a6, a0);
        }
        // s = 5 (diag at hl=14)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<14>(a5), 1e-10f));
            a5 = (hl < 14) ? (a5 * inv_l) : ((hl == 14) ? inv_l : 0.0f);
            if (hl <= 14) K_nz[ro_base + 60 + hl] = a5;
            float ys_r, k13, k12, k11, k10, k9;
            asm volatile(
                "shfl.sync.idx.b32 %0, %6, 14, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %7, 13, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %7, 12, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %7, 11, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %4, %7, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %5, %7,  9, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k13), "=f"(k12), "=f"(k11), "=f"(k10), "=f"(k9)
                : "f"(x_col), "f"(a5)
            );
            float ys = ys_r * inv_l;
            if (hl == 14) x[col_dof] = ys;
            if (hl < 14) x_col = fmaf(-a5, ys, x_col);
            a4 = fmaf(-k13, a5, a4); a3 = fmaf(-k12, a5, a3); a2 = fmaf(-k11, a5, a2);
            a1 = fmaf(-k10, a5, a1); a0 = fmaf(-k9,  a5, a0);
        }
        // s = 4 (diag at hl=13)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<13>(a4), 1e-10f));
            a4 = (hl < 13) ? (a4 * inv_l) : ((hl == 13) ? inv_l : 0.0f);
            if (hl <= 13) K_nz[ro_base + 46 + hl] = a4;
            float ys_r, k12, k11, k10, k9;
            asm volatile(
                "shfl.sync.idx.b32 %0, %5, 13, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %6, 12, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %6, 11, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %6, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %4, %6,  9, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k12), "=f"(k11), "=f"(k10), "=f"(k9)
                : "f"(x_col), "f"(a4)
            );
            float ys = ys_r * inv_l;
            if (hl == 13) x[col_dof] = ys;
            if (hl < 13) x_col = fmaf(-a4, ys, x_col);
            a3 = fmaf(-k12, a4, a3); a2 = fmaf(-k11, a4, a2); a1 = fmaf(-k10, a4, a1); a0 = fmaf(-k9, a4, a0);
        }
        // s = 3 (diag at hl=12)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<12>(a3), 1e-10f));
            a3 = (hl < 12) ? (a3 * inv_l) : ((hl == 12) ? inv_l : 0.0f);
            if (hl <= 12) K_nz[ro_base + 33 + hl] = a3;
            float ys_r, k11, k10, k9;
            asm volatile(
                "shfl.sync.idx.b32 %0, %4, 12, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %5, 11, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %5, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %5,  9, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k11), "=f"(k10), "=f"(k9)
                : "f"(x_col), "f"(a3)
            );
            float ys = ys_r * inv_l;
            if (hl == 12) x[col_dof] = ys;
            if (hl < 12) x_col = fmaf(-a3, ys, x_col);
            a2 = fmaf(-k11, a3, a2); a1 = fmaf(-k10, a3, a1); a0 = fmaf(-k9, a3, a0);
        }
        // s = 2 (diag at hl=11)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<11>(a2), 1e-10f));
            a2 = (hl < 11) ? (a2 * inv_l) : ((hl == 11) ? inv_l : 0.0f);
            if (hl <= 11) K_nz[ro_base + 21 + hl] = a2;
            float ys_r, k10, k9;
            asm volatile(
                "shfl.sync.idx.b32 %0, %3, 11, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %4, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %4,  9, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k10), "=f"(k9)
                : "f"(x_col), "f"(a2)
            );
            float ys = ys_r * inv_l;
            if (hl == 11) x[col_dof] = ys;
            if (hl < 11) x_col = fmaf(-a2, ys, x_col);
            a1 = fmaf(-k10, a2, a1); a0 = fmaf(-k9, a2, a0);
        }
        // s = 1 (diag at hl=10) -> tiny step, SHFL beats syncwarp
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<10>(a1), 1e-10f));
            a1 = (hl < 10) ? (a1 * inv_l) : ((hl == 10) ? inv_l : 0.0f);
            float ys = adj_shfl_idx16_c<10>(x_col) * inv_l;
            if (hl == 10) x[col_dof] = ys;
            if (hl < 10) x_col = fmaf(-a1, ys, x_col);
            a0 = fmaf(-adj_shfl_idx16_c<9>(a1), a1, a0);
        }
        // s = 0 (diag at hl=9)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<9>(a0), 1e-10f));
            a0 = (hl <  9) ? (a0 * inv_l) : ((hl ==  9) ? inv_l : 0.0f);
            float ys = adj_shfl_idx16_c<9>(x_col) * inv_l;
            if (hl ==  9) x[col_dof] = ys;
            if (hl <  9) x_col = fmaf(-a0, ys, x_col);
        }

        // Write remaining a0, a1 (a2..a6 already written to K_nz!)
        if (hl <=  9) K_nz[ro_base +  0 + hl] = a0;
        if (hl <= 10) K_nz[ro_base + 10 + hl] = a1;

        // Combine LArm + RArm RHS contributions into Pelvis (0..5) and Waist (18..20)
        float dx_arm = x_col + adj_shfl_xor_c<16>(x_col);
        if (lane < 6) x[lane] += dx_arm;
        else if (lane < 9) x[12 + lane] += dx_arm;
    }
    adj_syncwarp();

    // Flush Dual-Arm Schur complement into equilibrated Waist K_nz[135..158] (ZERO shuffles!)
    if (lane < 24) {
        int pi = (int)kAdjSymPairPi[21 + lane]; // 6..8
        int pj = (int)kAdjSymPairPj[21 + lane]; // 0..pi
        int di = 12 + pi;
        int dj = (pj < 6) ? pj : (12 + pj);
        float kv = K_nz[135 + lane] * (scale_buf[di] * scale_buf[dj]);
        kv = fmaf(-K_nz[159 + pi], K_nz[159 + pj], fmaf(-K_nz[250 + pi], K_nz[250 + pj], kv));
        kv = fmaf(-K_nz[169 + pi], K_nz[169 + pj], fmaf(-K_nz[260 + pi], K_nz[260 + pj], kv));
        kv = fmaf(-K_nz[180 + pi], K_nz[180 + pj], fmaf(-K_nz[271 + pi], K_nz[271 + pj], kv));
        kv = fmaf(-K_nz[192 + pi], K_nz[192 + pj], fmaf(-K_nz[283 + pi], K_nz[283 + pj], kv));
        kv = fmaf(-K_nz[205 + pi], K_nz[205 + pj], fmaf(-K_nz[296 + pi], K_nz[296 + pj], kv));
        kv = fmaf(-K_nz[219 + pi], K_nz[219 + pj], fmaf(-K_nz[310 + pi], K_nz[310 + pj], kv));
        kv = fmaf(-K_nz[234 + pi], K_nz[234 + pj], fmaf(-K_nz[325 + pi], K_nz[325 + pj], kv));
        K_nz[135 + lane] = kv;
    }
    adj_syncwarp();

    // ------------------------------------------------------------------------
    // 2. Unrolled Register Lane-0 Waist 3x3 Factor (18..20) + Fused L^T y = x
    //    (ZERO SHFLs! Replaces 9-SHFL 1496-cyc waist stage with ~350-cyc register math!)
    // ------------------------------------------------------------------------
    if (lane == 0) {
        float w00 = K_nz[135], w01 = K_nz[136], w02 = K_nz[137], w03 = K_nz[138], w04 = K_nz[139], w05 = K_nz[140], w06 = K_nz[141];
        float w10 = K_nz[142], w11 = K_nz[143], w12 = K_nz[144], w13 = K_nz[145], w14 = K_nz[146], w15 = K_nz[147], w16 = K_nz[148], w17 = K_nz[149];
        float w20 = K_nz[150], w21 = K_nz[151], w22 = K_nz[152], w23 = K_nz[153], w24 = K_nz[154], w25 = K_nz[155], w26 = K_nz[156], w27 = K_nz[157], w28 = K_nz[158];
        float y18 = x[18], y19 = x[19], y20 = x[20];

        // s = 2 (k = 20)
        float inv2 = adj_rsqrt_nr(fmaxf(w28, 1e-10f));
        w20 *= inv2; w21 *= inv2; w22 *= inv2; w23 *= inv2; w24 *= inv2; w25 *= inv2; w26 *= inv2; w27 *= inv2;
        y20 *= inv2;
        y19 = fmaf(-w27, y20, y19); y18 = fmaf(-w26, y20, y18);
        w10 = fmaf(-w27, w20, w10); w11 = fmaf(-w27, w21, w11); w12 = fmaf(-w27, w22, w12); w13 = fmaf(-w27, w23, w13);
        w14 = fmaf(-w27, w24, w14); w15 = fmaf(-w27, w25, w15); w16 = fmaf(-w27, w26, w16); w17 = fmaf(-w27, w27, w17);
        w00 = fmaf(-w26, w20, w00); w01 = fmaf(-w26, w21, w01); w02 = fmaf(-w26, w22, w02); w03 = fmaf(-w26, w23, w03);
        w04 = fmaf(-w26, w24, w04); w05 = fmaf(-w26, w25, w05); w06 = fmaf(-w26, w26, w06);

        // s = 1 (k = 19)
        float inv1 = adj_rsqrt_nr(fmaxf(w17, 1e-10f));
        w10 *= inv1; w11 *= inv1; w12 *= inv1; w13 *= inv1; w14 *= inv1; w15 *= inv1; w16 *= inv1;
        y19 *= inv1;
        y18 = fmaf(-w16, y19, y18);
        w00 = fmaf(-w16, w10, w00); w01 = fmaf(-w16, w11, w01); w02 = fmaf(-w16, w12, w02); w03 = fmaf(-w16, w13, w03);
        w04 = fmaf(-w16, w14, w04); w05 = fmaf(-w16, w15, w05); w06 = fmaf(-w16, w16, w06);

        // s = 0 (k = 18)
        float inv0 = adj_rsqrt_nr(fmaxf(w06, 1e-10f));
        w00 *= inv0; w01 *= inv0; w02 *= inv0; w03 *= inv0; w04 *= inv0; w05 *= inv0;
        y18 *= inv0;

        K_nz[135] = w00; K_nz[136] = w01; K_nz[137] = w02; K_nz[138] = w03; K_nz[139] = w04; K_nz[140] = w05; K_nz[141] = inv0;
        K_nz[142] = w10; K_nz[143] = w11; K_nz[144] = w12; K_nz[145] = w13; K_nz[146] = w14; K_nz[147] = w15; K_nz[148] = w16; K_nz[149] = inv1;
        K_nz[150] = w20; K_nz[151] = w21; K_nz[152] = w22; K_nz[153] = w23; K_nz[154] = w24; K_nz[155] = w25; K_nz[156] = w26; K_nz[157] = w27; K_nz[158] = inv2;
        x[18] = y18; x[19] = y19; x[20] = y20;
        x[0] -= fmaf(w20, y20, fmaf(w10, y19, w00 * y18));
        x[1] -= fmaf(w21, y20, fmaf(w11, y19, w01 * y18));
        x[2] -= fmaf(w22, y20, fmaf(w12, y19, w02 * y18));
        x[3] -= fmaf(w23, y20, fmaf(w13, y19, w03 * y18));
        x[4] -= fmaf(w24, y20, fmaf(w14, y19, w04 * y18));
        x[5] -= fmaf(w25, y20, fmaf(w15, y19, w05 * y18));
    }
    adj_syncwarp();

    // ------------------------------------------------------------------------
    // 3. Dual-Leg Parallel Register-Column Factor (LLeg 6..11 || RLeg 12..17)
    //    + Fused L^T y = x + Immediate SMEM Broadcast (cuts 27 SHFL -> 9 SHFL!)
    // ------------------------------------------------------------------------
    {
        const int k_base  = (lane < 16) ? 6 : 12;
        const int ro_base = (lane < 16) ? 21 : 78;
        const int col_dof = (hl < 6) ? hl : (k_base + hl - 6);
        const float s_col = (hl <= 11) ? scale_buf[col_dof] : 0.0f;

        float b0 = (hl <=  6) ? K_nz[ro_base +  0 + hl] * (scale_buf[k_base + 0] * s_col) : 0.0f;
        float b1 = (hl <=  7) ? K_nz[ro_base +  7 + hl] * (scale_buf[k_base + 1] * s_col) : 0.0f;
        float b2 = (hl <=  8) ? K_nz[ro_base + 15 + hl] * (scale_buf[k_base + 2] * s_col) : 0.0f;
        float b3 = (hl <=  9) ? K_nz[ro_base + 24 + hl] * (scale_buf[k_base + 3] * s_col) : 0.0f;
        float b4 = (hl <= 10) ? K_nz[ro_base + 34 + hl] * (scale_buf[k_base + 4] * s_col) : 0.0f;
        float b5 = (hl <= 11) ? K_nz[ro_base + 45 + hl] * (scale_buf[k_base + 5] * s_col) : 0.0f;
        float x_col = (hl >= 6 && hl <= 11) ? x[col_dof] : 0.0f;

        // s = 5 (diag at hl=11) -> packed inline 16-lane SHFL block, ZERO syncwarps, ZERO LDS!
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<11>(b5), 1e-10f));
            b5 = (hl < 11) ? (b5 * inv_l) : ((hl == 11) ? inv_l : 0.0f);
            if (hl <= 11) K_nz[ro_base + 45 + hl] = b5;
            float ys_r, k10, k9, k8, k7, k6;
            asm volatile(
                "shfl.sync.idx.b32 %0, %6, 11, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %7, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %7,  9, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %7,  8, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %4, %7,  7, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %5, %7,  6, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k10), "=f"(k9), "=f"(k8), "=f"(k7), "=f"(k6)
                : "f"(x_col), "f"(b5)
            );
            float ys = ys_r * inv_l;
            if (hl == 11) x[col_dof] = ys;
            if (hl < 11) x_col = fmaf(-b5, ys, x_col);
            b4 = fmaf(-k10, b5, b4); b3 = fmaf(-k9, b5, b3); b2 = fmaf(-k8, b5, b2);
            b1 = fmaf(-k7,  b5, b1); b0 = fmaf(-k6, b5, b0);
        }
        // s = 4 (diag at hl=10)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<10>(b4), 1e-10f));
            b4 = (hl < 10) ? (b4 * inv_l) : ((hl == 10) ? inv_l : 0.0f);
            if (hl <= 10) K_nz[ro_base + 34 + hl] = b4;
            float ys_r, k9, k8, k7, k6;
            asm volatile(
                "shfl.sync.idx.b32 %0, %5, 10, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %6,  9, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %6,  8, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %6,  7, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %4, %6,  6, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k9), "=f"(k8), "=f"(k7), "=f"(k6)
                : "f"(x_col), "f"(b4)
            );
            float ys = ys_r * inv_l;
            if (hl == 10) x[col_dof] = ys;
            if (hl < 10) x_col = fmaf(-b4, ys, x_col);
            b3 = fmaf(-k9, b4, b3); b2 = fmaf(-k8, b4, b2); b1 = fmaf(-k7, b4, b1); b0 = fmaf(-k6, b4, b0);
        }
        // s = 3 (diag at hl=9)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<9>(b3), 1e-10f));
            b3 = (hl <  9) ? (b3 * inv_l) : ((hl ==  9) ? inv_l : 0.0f);
            if (hl <=  9) K_nz[ro_base + 24 + hl] = b3;
            float ys_r, k8, k7, k6;
            asm volatile(
                "shfl.sync.idx.b32 %0, %4, 9, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %5, 8, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %5, 7, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %3, %5, 6, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k8), "=f"(k7), "=f"(k6)
                : "f"(x_col), "f"(b3)
            );
            float ys = ys_r * inv_l;
            if (hl ==  9) x[col_dof] = ys;
            if (hl <  9) x_col = fmaf(-b3, ys, x_col);
            b2 = fmaf(-k8, b3, b2); b1 = fmaf(-k7, b3, b1); b0 = fmaf(-k6, b3, b0);
        }
        // s = 2 (diag at hl=8)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<8>(b2), 1e-10f));
            b2 = (hl <  8) ? (b2 * inv_l) : ((hl ==  8) ? inv_l : 0.0f);
            if (hl <=  8) K_nz[ro_base + 15 + hl] = b2;
            float ys_r, k7, k6;
            asm volatile(
                "shfl.sync.idx.b32 %0, %3, 8, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %1, %4, 7, 0x101f, 0xffffffff;\n\t"
                "shfl.sync.idx.b32 %2, %4, 6, 0x101f, 0xffffffff;"
                : "=f"(ys_r), "=f"(k7), "=f"(k6)
                : "f"(x_col), "f"(b2)
            );
            float ys = ys_r * inv_l;
            if (hl ==  8) x[col_dof] = ys;
            if (hl <  8) x_col = fmaf(-b2, ys, x_col);
            b1 = fmaf(-k7, b2, b1); b0 = fmaf(-k6, b2, b0);
        }
        // s = 1 (diag at hl=7) -> tiny step, SHFL beats syncwarp
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<7>(b1), 1e-10f));
            b1 = (hl <  7) ? (b1 * inv_l) : ((hl ==  7) ? inv_l : 0.0f);
            float ys = adj_shfl_idx16_c<7>(x_col) * inv_l;
            if (hl ==  7) x[col_dof] = ys;
            if (hl <  7) x_col = fmaf(-b1, ys, x_col);
            b0 = fmaf(-adj_shfl_idx16_c<6>(b1), b1, b0);
        }
        // s = 0 (diag at hl=6)
        {
            float inv_l = adj_rsqrt_nr(fmaxf(adj_shfl_idx16_c<6>(b0), 1e-10f));
            b0 = (hl <  6) ? (b0 * inv_l) : ((hl ==  6) ? inv_l : 0.0f);
            float ys = adj_shfl_idx16_c<6>(x_col) * inv_l;
            if (hl ==  6) x[col_dof] = ys;
            if (hl <  6) x_col = fmaf(-b0, ys, x_col);
        }

        if (hl <=  6) K_nz[ro_base +  0 + hl] = b0;
        if (hl <=  7) K_nz[ro_base +  7 + hl] = b1;

        float dx_leg = x_col + adj_shfl_xor_c<16>(x_col);
        if (lane < 6) x[lane] += dx_leg;
    }
    adj_syncwarp();

    // ------------------------------------------------------------------------
    // 4. Single 21-lane Pelvis Schur Flush (Arms + Waist + Legs -> K_nz[0..20])
    // ------------------------------------------------------------------------
    if (lane < 21) {
        int pi = (int)kAdjSymPairPi[lane];
        int pj = (int)kAdjSymPairPj[lane];
        float kv = K_nz[lane] * (scale_buf[pi] * scale_buf[pj]);
        // LArm + RArm (14 rows)
        kv = fmaf(-K_nz[159 + pi], K_nz[159 + pj], fmaf(-K_nz[250 + pi], K_nz[250 + pj], kv));
        kv = fmaf(-K_nz[169 + pi], K_nz[169 + pj], fmaf(-K_nz[260 + pi], K_nz[260 + pj], kv));
        kv = fmaf(-K_nz[180 + pi], K_nz[180 + pj], fmaf(-K_nz[271 + pi], K_nz[271 + pj], kv));
        kv = fmaf(-K_nz[192 + pi], K_nz[192 + pj], fmaf(-K_nz[283 + pi], K_nz[283 + pj], kv));
        kv = fmaf(-K_nz[205 + pi], K_nz[205 + pj], fmaf(-K_nz[296 + pi], K_nz[296 + pj], kv));
        kv = fmaf(-K_nz[219 + pi], K_nz[219 + pj], fmaf(-K_nz[310 + pi], K_nz[310 + pj], kv));
        kv = fmaf(-K_nz[234 + pi], K_nz[234 + pj], fmaf(-K_nz[325 + pi], K_nz[325 + pj], kv));
        // Waist (3 rows)
        kv = fmaf(-K_nz[135 + pi], K_nz[135 + pj], kv);
        kv = fmaf(-K_nz[142 + pi], K_nz[142 + pj], kv);
        kv = fmaf(-K_nz[150 + pi], K_nz[150 + pj], kv);
        // LLeg + RLeg (12 rows)
        kv = fmaf(-K_nz[ 21 + pi], K_nz[ 21 + pj], fmaf(-K_nz[ 78 + pi], K_nz[ 78 + pj], kv));
        kv = fmaf(-K_nz[ 28 + pi], K_nz[ 28 + pj], fmaf(-K_nz[ 85 + pi], K_nz[ 85 + pj], kv));
        kv = fmaf(-K_nz[ 36 + pi], K_nz[ 36 + pj], fmaf(-K_nz[ 93 + pi], K_nz[ 93 + pj], kv));
        kv = fmaf(-K_nz[ 45 + pi], K_nz[ 45 + pj], fmaf(-K_nz[102 + pi], K_nz[102 + pj], kv));
        kv = fmaf(-K_nz[ 55 + pi], K_nz[ 55 + pj], fmaf(-K_nz[112 + pi], K_nz[112 + pj], kv));
        kv = fmaf(-K_nz[ 66 + pi], K_nz[ 66 + pj], fmaf(-K_nz[123 + pi], K_nz[123 + pj], kv));
        K_nz[lane] = kv;
    }
    adj_syncwarp();

    // ------------------------------------------------------------------------
    // 5. Unrolled Register Pelvis 6x6 Factor + L^T y + L x = y + Waist L x = y
    //    (ZERO stack STL/LDL, ZERO g1_rcp_nr, ZERO writeback to K_nz[0..20]!)
    // ------------------------------------------------------------------------
    if (lane == 0) {
        float p00 = K_nz[0];
        float p10 = K_nz[1],  p11 = K_nz[2];
        float p20 = K_nz[3],  p21 = K_nz[4],  p22 = K_nz[5];
        float p30 = K_nz[6],  p31 = K_nz[7],  p32 = K_nz[8],  p33 = K_nz[9];
        float p40 = K_nz[10], p41 = K_nz[11], p42 = K_nz[12], p43 = K_nz[13], p44 = K_nz[14];
        float p50 = K_nz[15], p51 = K_nz[16], p52 = K_nz[17], p53 = K_nz[18], p54 = K_nz[19], p55 = K_nz[20];
        float r0 = x[0], r1 = x[1], r2 = x[2], r3 = x[3], r4 = x[4], r5 = x[5];

        // k = 5
        float inv5 = adj_rsqrt_nr(fmaxf(p55, 1e-10f));
        p50 *= inv5; p51 *= inv5; p52 *= inv5; p53 *= inv5; p54 *= inv5;
        p44 = fmaf(-p54, p54, p44); p43 = fmaf(-p54, p53, p43); p42 = fmaf(-p54, p52, p42); p41 = fmaf(-p54, p51, p41); p40 = fmaf(-p54, p50, p40);
        p33 = fmaf(-p53, p53, p33); p32 = fmaf(-p53, p52, p32); p31 = fmaf(-p53, p51, p31); p30 = fmaf(-p53, p50, p30);
        p22 = fmaf(-p52, p52, p22); p21 = fmaf(-p52, p51, p21); p20 = fmaf(-p52, p50, p20);
        p11 = fmaf(-p51, p51, p11); p10 = fmaf(-p51, p50, p10);
        p00 = fmaf(-p50, p50, p00);
        r5 *= inv5;
        r4 = fmaf(-p54, r5, r4); r3 = fmaf(-p53, r5, r3); r2 = fmaf(-p52, r5, r2); r1 = fmaf(-p51, r5, r1); r0 = fmaf(-p50, r5, r0);

        // k = 4
        float inv4 = adj_rsqrt_nr(fmaxf(p44, 1e-10f));
        p40 *= inv4; p41 *= inv4; p42 *= inv4; p43 *= inv4;
        p33 = fmaf(-p43, p43, p33); p32 = fmaf(-p43, p42, p32); p31 = fmaf(-p43, p41, p31); p30 = fmaf(-p43, p40, p30);
        p22 = fmaf(-p42, p42, p22); p21 = fmaf(-p42, p41, p21); p20 = fmaf(-p42, p40, p20);
        p11 = fmaf(-p41, p41, p11); p10 = fmaf(-p41, p40, p10);
        p00 = fmaf(-p40, p40, p00);
        r4 *= inv4;
        r3 = fmaf(-p43, r4, r3); r2 = fmaf(-p42, r4, r2); r1 = fmaf(-p41, r4, r1); r0 = fmaf(-p40, r4, r0);

        // k = 3
        float inv3 = adj_rsqrt_nr(fmaxf(p33, 1e-10f));
        p30 *= inv3; p31 *= inv3; p32 *= inv3;
        p22 = fmaf(-p32, p32, p22); p21 = fmaf(-p32, p31, p21); p20 = fmaf(-p32, p30, p20);
        p11 = fmaf(-p31, p31, p11); p10 = fmaf(-p31, p30, p10);
        p00 = fmaf(-p30, p30, p00);
        r3 *= inv3;
        r2 = fmaf(-p32, r3, r2); r1 = fmaf(-p31, r3, r1); r0 = fmaf(-p30, r3, r0);

        // k = 2
        float inv2 = adj_rsqrt_nr(fmaxf(p22, 1e-10f));
        p20 *= inv2; p21 *= inv2;
        p11 = fmaf(-p21, p21, p11); p10 = fmaf(-p21, p20, p10);
        p00 = fmaf(-p20, p20, p00);
        r2 *= inv2;
        r1 = fmaf(-p21, r2, r1); r0 = fmaf(-p20, r2, r0);

        // k = 1
        float inv1 = adj_rsqrt_nr(fmaxf(p11, 1e-10f));
        p10 *= inv1;
        p00 = fmaf(-p10, p10, p00);
        r1 *= inv1;
        r0 = fmaf(-p10, r1, r0);

        // k = 0
        float inv0 = adj_rsqrt_nr(fmaxf(p00, 1e-10f));
        r0 *= inv0;

        // Forward L x = y for Pelvis (0..5) -> write final unscaled x[0..5], stage raw x0..x5 in dead K_nz[0..5]!
        float x0 = r0 * inv0;
        float x1 = fmaf(-p10, x0, r1) * inv1;
        float x2 = fmaf(-p21, x1, fmaf(-p20, x0, r2)) * inv2;
        float x3 = fmaf(-p32, x2, fmaf(-p31, x1, fmaf(-p30, x0, r3))) * inv3;
        float x4 = fmaf(-p43, x3, fmaf(-p42, x2, fmaf(-p41, x1, fmaf(-p40, x0, r4)))) * inv4;
        float x5 = fmaf(-p54, x4, fmaf(-p53, x3, fmaf(-p52, x2, fmaf(-p51, x1, fmaf(-p50, x0, r5))))) * inv5;
        K_nz[0] = x0; K_nz[1] = x1; K_nz[2] = x2; K_nz[3] = x3; K_nz[4] = x4; K_nz[5] = x5;
        x[0] = x0 * scale_buf[0]; x[1] = x1 * scale_buf[1]; x[2] = x2 * scale_buf[2];
        x[3] = x3 * scale_buf[3]; x[4] = x4 * scale_buf[4]; x[5] = x5 * scale_buf[5];

        // Forward L x = y for Waist (18..20) -> write final unscaled x[18..20], stage raw in dead K_nz[6..8]!
        float x18 = (x[18] - fmaf(K_nz[135], x0, fmaf(K_nz[136], x1, fmaf(K_nz[137], x2,
                             fmaf(K_nz[138], x3, fmaf(K_nz[139], x4, K_nz[140] * x5)))))) * K_nz[141];
        float x19 = (x[19] - fmaf(K_nz[142], x0, fmaf(K_nz[143], x1, fmaf(K_nz[144], x2,
                             fmaf(K_nz[145], x3, fmaf(K_nz[146], x4, fmaf(K_nz[147], x5, K_nz[148] * x18))))))) * K_nz[149];
        float x20 = (x[20] - fmaf(K_nz[150], x0, fmaf(K_nz[151], x1, fmaf(K_nz[152], x2,
                             fmaf(K_nz[153], x3, fmaf(K_nz[154], x4, fmaf(K_nz[155], x5,
                             fmaf(K_nz[156], x18, K_nz[157] * x19)))))))) * K_nz[158];
        K_nz[6] = x18; K_nz[7] = x19; K_nz[8] = x20;
        x[18] = x18 * scale_buf[18]; x[19] = x19 * scale_buf[19]; x[20] = x20 * scale_buf[20];
    }
    adj_syncwarp();

    // ------------------------------------------------------------------------
    // 6. 26-Lane Parallel Downward L x = y + Fused Unscale (4 x 8-lane sub-segments!)
    //    Lane map: 0..6=LArm(21..27), 8..14=RArm(28..34), 16..21=LLeg(6..11), 24..29=RLeg(12..17)
    //    Uses PTX width-8 segmask 0x181f -> compile-time immediate SHFL.IDX (ZERO base_lane math!)
    // ------------------------------------------------------------------------
    {
        const int ls   = lane & 7;
        const int limb = lane >> 3; // 0=LArm, 1=RArm, 2=LLeg, 3=RLeg
        const bool is_arm = (limb < 2);
        const bool active = is_arm ? (ls < 7) : (ls < 6);
        const int d    = is_arm ? ((limb == 0 ? 21 : 28) + ls) : ((limb == 2 ? 6 : 12) + ls);
        const int col0 = is_arm ? 9 : 6;
        const int ro   = active ? (int)kAdjRowOff[d] : 0;

        float r = 0.0f;
        float inv_diag = 0.0f;
        if (active) {
            float acc = fmaf(K_nz[ro + 0], K_nz[0], fmaf(K_nz[ro + 1], K_nz[1], fmaf(K_nz[ro + 2], K_nz[2],
                        fmaf(K_nz[ro + 3], K_nz[3], fmaf(K_nz[ro + 4], K_nz[4], K_nz[ro + 5] * K_nz[5])))));
            if (is_arm) {
                acc = fmaf(K_nz[ro + 6], K_nz[6], fmaf(K_nz[ro + 7], K_nz[7], fmaf(K_nz[ro + 8], K_nz[8], acc)));
            }
            r = x[d] - acc;
            inv_diag = K_nz[ro + col0 + ls];
        }
        #define CHOL6_STEP(S) do { \
            float cur = (ls == (S)) ? (r * inv_diag) : r; \
            if (ls == (S)) r = cur; \
            float vs; \
            asm volatile("shfl.sync.idx.b32 %0, %1, " #S ", 0x181f, 0xffffffff;" : "=f"(vs) : "f"(cur)); \
            if (active && ls > (S)) r = fmaf(-K_nz[ro + col0 + (S)], vs, r); \
        } while (0)
        CHOL6_STEP(0);
        CHOL6_STEP(1);
        CHOL6_STEP(2);
        CHOL6_STEP(3);
        CHOL6_STEP(4);
        CHOL6_STEP(5);
        #undef CHOL6_STEP
        if (is_arm && ls == 6) r *= inv_diag;
        if (active) x[d] = r * scale_buf[d];
    }
    adj_syncwarp();
}

template <int WPB>
__global__ void __launch_bounds__(32 * WPB, (WPB == 1) ? 16 : ((WPB == 2) ? 8 : 4))
k_g1_adjoint_t(
    G1AdjConfig                       acfg,
    const G1SubstepTape* __restrict__ tape_buf,       // [substeps, W]
    const float*         __restrict__ ctrl_buf,       // [W, 29]
    const float*         __restrict__ mu_robot_buf,   // [W] or nullptr
    const float*         __restrict__ com_off_buf,    // [W, 3] or nullptr
    const float*         __restrict__ gq_out_buf,     // [W, 36]
    const float*         __restrict__ gv_out_buf,     // [W, 35]
    float*               __restrict__ gq_in_buf,      // [W, 36]
    float*               __restrict__ gv_in_buf,      // [W, 35]
    float*               __restrict__ gctrl_out_buf,  // [W, 29]
    uint8_t*             __restrict__ adj_failed_buf  // [W] or nullptr
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = (WPB > 1) ? (threadIdx.x >> 5) : 0;
    const int world = blockIdx.x * WPB + warp_in_blk;
    if (world >= acfg.num_worlds) return;

    const G1CudaModel* __restrict__ model = acfg.model;
    AdjSmem& s = *(reinterpret_cast<AdjSmem*>(smem_raw) + warp_in_blk);

    const size_t q_base = (size_t)world * G1_NQ;
    const size_t v_base = (size_t)world * G1_NV;
    const size_t u_base = (size_t)world * G1_NU;
    const float h = acfg.dt;
    const float inv_h = g1_rcp_nr(h);
    const float3 neg_g = (acfg.enable_gravity != 0)
        ? v3_make(-__ldg(&model->gravity_x), -__ldg(&model->gravity_y), -__ldg(&model->gravity_z))
        : v3_zero();
    const float mu_floor = acfg.floor_friction;
    const int floor_prio = __ldg(&model->floor_priority);
    // Opt-in backward-only contact-substep velocity damping packed in acfg._pad0 (0 == 0.0f -> 100% exact!)
    const float adj_vel_damp = (acfg._pad0 != 0) ? __int_as_float(acfg._pad0) : 0.0f;
    // Fail-closed on bit-8 non-convergence + bit-9 failure (opt-out only when acfg.allow_nonconv != 0)
    const uint32_t fail_mask = (acfg.allow_nonconv != 0) ? G1_FLAG_FAILED : (G1_FLAG_NONCONV | G1_FLAG_FAILED);

    const G1ForceModel cfm = model->contact_fm;
    const float c_v_con = g1_rcp_nr(1.0f + h * cfm.d * g1_rcp_nr(cfm.dmax));
    const float c_p_con = c_v_con * (h * cfm.k) * g1_rcp_nr(cfm.dmax * cfm.dmax);

    const G1ForceModel lfm = model->limit_fm;
    const float c_v_lim = g1_rcp_nr(1.0f + h * lfm.d * g1_rcp_nr(lfm.dmax));
    const float c_p_lim = c_v_lim * (h * lfm.k) * g1_rcp_nr(lfm.dmax * lfm.dmax);

    // Defer gq_out_buf/gv_out_buf load + B1 to right before B2e (on sub==substeps-1) so B0..B2d overlaps vjp via PDL!
    float my_qbar0 = 0.0f;
    float my_qbar1 = 0.0f;
    float my_ubar = 0.0f;

    float my_ctrl = (lane < G1_NU && ctrl_buf != nullptr) ? ctrl_buf[u_base + lane] : 0.0f;
    const float3 com_off_reg = (com_off_buf != nullptr && lane == __ldg(&model->torso_body_idx))
        ? v3_make(com_off_buf[(size_t)world * 3 + 0], com_off_buf[(size_t)world * 3 + 1], com_off_buf[(size_t)world * 3 + 2])
        : v3_zero();
    const float mu_robot = (mu_robot_buf != nullptr) ? mu_robot_buf[world] : -1.0f;

    const float mass_add_reg = (acfg.mass_add_buf != nullptr && lane == __ldg(&model->torso_body_idx))
        ? acfg.mass_add_buf[world]
        : 0.0f;

    // Preload actuator constants into registers (lanes 0..28)
    float my_kp = 0.0f, my_ceff = 0.0f, my_fmax = 1.0f;
    if (lane < G1_NU) {
        my_kp   = __ldg(&model->act_kp[lane]);
        float my_kv = __ldg(&model->act_kv[lane]);
        if (acfg.kp_scale_buf != nullptr) my_kp *= acfg.kp_scale_buf[u_base + lane];
        if (acfg.kd_scale_buf != nullptr) my_kv *= acfg.kd_scale_buf[u_base + lane];
        my_ceff = fmaxf(my_kv + ((acfg.use_implicit_stiffness != 0) ? (h * my_kp) : 0.0f), 1e-6f);
        my_fmax = fmaxf(fabsf(__ldg(&model->act_fmax[lane])), 1e-6f);
    }
    adj_syncwarp();

    bool any_failed = false;

    // ========================================================================
    // REVERSE LOOP OVER SUBSTEPS: sub = substeps - 1 down to 0
    // ========================================================================
    for (int sub = acfg.substeps - 1; sub >= 0; --sub) {
        const G1SubstepTape& tp = tape_buf[(size_t)sub * (size_t)acfg.num_worlds + world];
        uint32_t ncf = tp.n_contacts_flags;
        if (G1_UNIFORM((ncf & fail_mask) != 0u)) {
            any_failed = true;
            break;
        }
        const int      n_contacts     = g1_uniform_int((int)(ncf & 255u), 7);
        const uint32_t act_clamp_mask = tp.act_clamp_mask;
        const uint32_t lim_act_mask   = tp.lim_active_mask;
        const uint32_t lim_sgn_mask   = tp.lim_sign_mask;

        // B0: Aligned coalesced warp load of tape state into SMEM (q_in staged in dead K_nz[0..35]!)
        float* q_tmp = s.u.b2.K_nz;
        q_tmp[lane] = tp.q_in[lane];
        if (lane + 32 < G1_NQ) q_tmp[lane + 32] = tp.q_in[lane + 32];
        float v_in_reg = tp.v_in[lane];
        if (lane < 3) s.v_pack[lane] = v_in_reg;
        else if (lane >= 6) s.v_pack[lane - 3] = v_in_reg;
        if (lane < 3) s.v_pack[29 + lane] = tp.v_in[32 + lane];
        s.vstar[lane] = tp.v_star[lane];
        if (lane < 3) s.vstar[lane + 32] = tp.v_star[lane + 32];
        adj_syncwarp();

        // B2a: Exact left-to-right Q+X + 30-Lane Kogge-Stone Register Prefix (W, AL, A)
        float v3_in, v4_in, v5_in;
        asm volatile(
            "shfl.sync.idx.b32 %0, %3, 3, 31, 0xffffffff;\n\t"
            "shfl.sync.idx.b32 %1, %3, 4, 31, 0xffffffff;\n\t"
            "shfl.sync.idx.b32 %2, %3, 5, 31, 0xffffffff;"
            : "=f"(v3_in), "=f"(v4_in), "=f"(v5_in) : "f"(v_in_reg)
        );
        float4 my_Q = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        float3 my_p2jp = v3_zero();
        int my_ax = 0;
        if (lane == 0) {
            float4 q = make_float4(q_tmp[3], q_tmp[4], q_tmp[5], q_tmp[6]);
            my_Q = q4_norm(q);
            *reinterpret_cast<float4*>(s.Q_bWl[0]) = my_Q;
            s.X[0][0] = q_tmp[0]; s.X[0][1] = q_tmp[1]; s.X[0][2] = q_tmp[2];
            float3 r0 = q4_col(my_Q, 0), r1 = q4_col(my_Q, 1), r2 = q4_col(my_Q, 2);
            s.z[0][0] = r0.x; s.z[0][1] = r0.y; s.z[0][2] = r0.z;
            s.z[1][0] = r1.x; s.z[1][1] = r1.y; s.z[1][2] = r1.z;
            s.z[2][0] = r2.x; s.z[2][1] = r2.y; s.z[2][2] = r2.z;
        }
        if (lane >= 1 && lane < G1_NB) {
            float sa, ca;
            g1_sincos_exact(0.5f * q_tmp[6 + lane], sa, ca);
            float4 p2jq = g1_ldg_f4(&model->p2j_quat[lane]);
            float4 p2jp = g1_ldg_f4(&model->p2j_pos[lane]);
            my_ax = (int)kAdjAxisId[lane];
            s.u.b2.js.J[lane - 1][0] = sa;
            s.u.b2.js.J[lane - 1][1] = ca;
            s.u.b2.js.J[lane - 1][2] = p2jq.x;
            s.u.b2.js.J[lane - 1][3] = p2jq.y;
            s.u.b2.js.J[lane - 1][4] = p2jq.z;
            s.u.b2.js.J[lane - 1][5] = p2jq.w;
            my_p2jp = v3_make(p2jp.x, p2jp.y, p2jp.z);
        }
        adj_syncwarp();

        // 1. Exact left-to-right Q[0..29]-ONLY chain (NO q4_rot or X inside serial chain!)
        if (lane < 3) {
            const int b0 = (lane == 0) ? 13 : ((lane == 1) ? 1 : 7);
            float4 Qp = *reinterpret_cast<const float4*>(s.Q_bWl[0]);
            auto q_step = [&](int b, int ax) {
                float4 p2jq = make_float4(s.u.b2.js.J[b - 1][2], s.u.b2.js.J[b - 1][3], s.u.b2.js.J[b - 1][4], s.u.b2.js.J[b - 1][5]);
                float4 Qb = q4_mul_cardinal(q4_mul(Qp, p2jq), ax, s.u.b2.js.J[b - 1][0], s.u.b2.js.J[b - 1][1]);
                *reinterpret_cast<float4*>(s.Q_bWl[b]) = Qb;
                Qp = Qb;
            };
            // Waist 13..15: ax=2,0,1; LLeg 1..3 & RLeg 7..9: ax=1,0,2 (st=1 compile-time ax=0!)
            q_step(b0 + 0, (lane == 0) ? 2 : 1);
            q_step(b0 + 1, 0);
            q_step(b0 + 2, (lane == 0) ? 1 : 2);
        }
        adj_syncwarp();
        if (lane < 4) {
            const int b0 = (lane == 0) ? 16 : ((lane == 1) ? 4 : ((lane == 2) ? 10 : 23));
            const int P0 = (lane == 0 || lane == 3) ? 15 : ((lane == 1) ? 3 : 9);
            float4 Qp = *reinterpret_cast<const float4*>(s.Q_bWl[P0]);
            auto q_step = [&](int b, int ax) {
                float4 p2jq = make_float4(s.u.b2.js.J[b - 1][2], s.u.b2.js.J[b - 1][3], s.u.b2.js.J[b - 1][4], s.u.b2.js.J[b - 1][5]);
                float4 Qb = q4_mul_cardinal(q4_mul(Qp, p2jq), ax, s.u.b2.js.J[b - 1][0], s.u.b2.js.J[b - 1][1]);
                *reinterpret_cast<float4*>(s.Q_bWl[b]) = Qb;
                Qp = Qb;
            };
            q_step(b0 + 0, 1);
            q_step(b0 + 1, (lane == 0 || lane == 3) ? 0 : 1);
            q_step(b0 + 2, (lane == 0 || lane == 3) ? 2 : 0);
            if (lane == 0 || lane == 3) {
                q_step(b0 + 3, 1);
                q_step(b0 + 4, 0);
                q_step(b0 + 5, 1);
                q_step(b0 + 6, 2);
            }
        }
        adj_syncwarp();

        // 2. All 29 bodies in parallel: q4_rot(Qp, my_p2jp) & q4_col(Qb, ax) -> exact left-to-right X prefix!
        const int my_P = (lane < G1_NB) ? (int)kAdjParent[lane] : 0;
        if (lane < G1_NB) my_Q = *reinterpret_cast<const float4*>(s.Q_bWl[lane]);
        float3 my_r = v3_zero(), my_zw = v3_zero();
        if (lane >= 1 && lane < G1_NB) {
            float4 my_Qp = *reinterpret_cast<const float4*>(s.Q_bWl[my_P]);
            my_r  = q4_rot(my_Qp, my_p2jp);
            my_zw = q4_col(my_Q, my_ax);
            s.X[lane][0] = my_r.x; s.X[lane][1] = my_r.y; s.X[lane][2] = my_r.z;
            s.z[2 + lane][0] = my_zw.x; s.z[2 + lane][1] = my_zw.y; s.z[2 + lane][2] = my_zw.z;
        }
        adj_syncwarp();
        if (lane < 9) {
            const int grp = (lane < 3) ? 0 : ((lane < 6) ? 1 : 2);
            const int c   = lane - grp * 3;
            const int b0  = (grp == 0) ? 13 : ((grp == 1) ? 1 : 7);
            float acc = s.X[0][c];
            acc += s.X[b0    ][c]; s.X[b0    ][c] = acc;
            acc += s.X[b0 + 1][c]; s.X[b0 + 1][c] = acc;
            acc += s.X[b0 + 2][c]; s.X[b0 + 2][c] = acc;
        }
        adj_syncwarp();
        if (lane < 12) {
            const int grp = (lane < 3) ? 0 : ((lane < 6) ? 1 : ((lane < 9) ? 2 : 3));
            const int c   = lane - grp * 3;
            const int b0  = (grp == 0) ? 16 : ((grp == 1) ? 4 : ((grp == 2) ? 10 : 23));
            const int P0  = (grp == 0 || grp == 3) ? 15 : ((grp == 1) ? 3 : 9);
            float acc = s.X[P0][c];
            acc += s.X[b0    ][c]; s.X[b0    ][c] = acc;
            acc += s.X[b0 + 1][c]; s.X[b0 + 1][c] = acc;
            acc += s.X[b0 + 2][c]; s.X[b0 + 2][c] = acc;
            if (grp == 0 || grp == 3) {
                acc += s.X[b0 + 3][c]; s.X[b0 + 3][c] = acc;
                acc += s.X[b0 + 4][c]; s.X[b0 + 4][c] = acc;
                acc += s.X[b0 + 5][c]; s.X[b0 + 5][c] = acc;
                acc += s.X[b0 + 6][c]; s.X[b0 + 6][c] = acc;
            }
        }
        adj_syncwarp();
        float3 my_X = (lane < G1_NB) ? v3_make(s.X[lane][0], s.X[lane][1], s.X[lane][2]) : v3_zero();
        float3 O_loc_b2 = adj_shfl_idx_v3_c<0>(my_X);

        // 3. All 30 body angular velocities W[0..29] in 5 parallel SHFLs!
        float my_qd = (lane >= 1 && lane < G1_NB) ? s.v_pack[2 + lane] : 0.0f;
        float3 my_dW = (lane == 0) ? q4_rot(my_Q, v3_make(v3_in, v4_in, v5_in)) : v3_scale(my_zw, my_qd);
        float3 my_W = adj_tree_prefix_sum_v3(my_dW, lane);
        if (lane < G1_NB) {
            s.W[lane][0] = my_W.x; s.W[lane][1] = my_W.y; s.W[lane][2] = my_W.z;
        }
        float3 my_Wp = adj_shfl_idx_v3(my_W, my_P);

        // 4. All 30 body angular accelerations AL[0..29] in 5 parallel SHFLs!
        float my_qdd = (lane >= 1 && lane < G1_NB) ? ((s.vstar[5 + lane] - my_qd) * inv_h) : 0.0f;
        float3 my_dAL = (lane == 0)
            ? q4_rot(my_Q, v3_make((s.vstar[3] - v3_in) * inv_h, (s.vstar[4] - v4_in) * inv_h, (s.vstar[5] - v5_in) * inv_h))
            : ((lane < G1_NB) ? v3_add(v3_scale(my_zw, my_qdd), v3_cross(my_Wp, my_dW)) : v3_zero());
        float3 my_AL = adj_tree_prefix_sum_v3(my_dAL, lane);
        if (lane < G1_NB) {
            s.AL[lane][0] = my_AL.x; s.AL[lane][1] = my_AL.y; s.AL[lane][2] = my_AL.z;
        }
        float3 my_ALp = adj_shfl_idx_v3(my_AL, my_P);

        // 5. All 30 body linear accelerations A[0..29] in 5 parallel SHFLs!
        float3 my_dA = (lane == 0)
            ? v3_make((s.vstar[0] - s.v_pack[0]) * inv_h + neg_g.x,
                      (s.vstar[1] - s.v_pack[1]) * inv_h + neg_g.y,
                      (s.vstar[2] - s.v_pack[2]) * inv_h + neg_g.z)
            : ((lane < G1_NB) ? v3_add(v3_cross(my_ALp, my_r), v3_cross(my_Wp, v3_cross(my_Wp, my_r))) : v3_zero());
        float3 my_A = adj_tree_prefix_sum_v3(my_dA, lane);
        if (lane < G1_NB) {
            s.A_bA[lane][0] = my_A.x; s.A_bA[lane][1] = my_A.y; s.A_bA[lane][2] = my_A.z;
        }

        // B2b: World-Frame CRBA Spatial Inertia -> exact 341-nnz tree-packed s.u.b2.K_nz!
        // (ZERO syncwarp between B2a & B2b: consumes my_Q, my_X, O_loc_b2 directly from registers!)
        if (lane < G1_NB) {
            float m0 = __ldg(&model->mass[lane]);
            float m = (mass_add_reg != 0.0f) ? fmaxf(m0 + mass_add_reg, 0.5f) : m0;
            float4 cl = g1_ldg_f4(&model->com_local[lane]);
            float3 com_b = v3_add(v3_make(cl.x, cl.y, cl.z), com_off_reg);
            float4 dI = g1_ldg_f4(&model->diag_inertia[lane]);
            if (mass_add_reg != 0.0f) {
                float isc = m / m0;
                dI.x *= isc; dI.y *= isc; dI.z *= isc;
            }
            float4 iq = g1_ldg_f4(&model->iquat[lane]);
            float* J_dst = (lane == 0) ? s.mu : s.u.b2.js.J[lane - 1];
            g1_body_spatial_inertia(
                m, com_b, v3_make(dI.x, dI.y, dI.z), iq,
                my_Q, my_X, O_loc_b2, J_dst
            );
        }
        adj_syncwarp();

        // 30-Lane Parallel CRBA Up-Sweep (3 groups x 10 components: ZERO GMEM loads, ONLY 3 adj_syncwarp()s!)
        if (lane < 30) {
            const int grp = (lane < 10) ? 0 : ((lane < 20) ? 1 : 2);
            const int k   = lane - grp * 10;
            const int b_leaf = (grp == 0) ? 22 : ((grp == 1) ? 29 : 6);
            const int steps  = (grp < 2) ? 6 : 5;
            float acc = s.u.b2.js.J[b_leaf - 1][k];
            #pragma unroll 1
            for (int st = 1; st <= steps; ++st) {
                int b = b_leaf - st;
                acc += s.u.b2.js.J[b - 1][k];
                s.u.b2.js.J[b - 1][k] = acc;
            }
        }
        adj_syncwarp();
        if (lane < 20) {
            const int grp = (lane < 10) ? 0 : 1;
            const int k   = lane - grp * 10;
            if (grp == 0) {
                float acc = s.u.b2.js.J[14][k] + s.u.b2.js.J[15][k] + s.u.b2.js.J[22][k];
                s.u.b2.js.J[14][k] = acc;
                acc += s.u.b2.js.J[13][k];
                s.u.b2.js.J[13][k] = acc;
                acc += s.u.b2.js.J[12][k];
                s.u.b2.js.J[12][k] = acc;
            } else {
                float acc = s.u.b2.js.J[11][k];
                #pragma unroll 1
                for (int b = 11; b >= 7; --b) {
                    acc += s.u.b2.js.J[b - 1][k];
                    s.u.b2.js.J[b - 1][k] = acc;
                }
            }
        }
        adj_syncwarp();
        if (lane < 10) {
            s.mu[lane] += s.u.b2.js.J[0][lane] + s.u.b2.js.J[6][lane] + s.u.b2.js.J[12][lane];
        }
        adj_syncwarp();

        // B2c: Fill H(q) directly into s.u.b2.K_nz (compile-time tree chains, cached vi in dead J[b-1][0..2])
        float3 h_ni = v3_zero(), h_fi = v3_zero(), h_vi = v3_zero();
        if (lane >= 1 && lane < G1_NB) {
            int b = lane;
            int di = 5 + b;
            int ro = (int)kAdjRowOff[di];
            float3 O_loc = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
            float4 Q0_loc = *reinterpret_cast<const float4*>(s.Q_bWl[0]);
            float3 wi = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
            h_vi = v3_cross(wi, v3_sub(O_loc, v3_make(s.X[b][0], s.X[b][1], s.X[b][2])));
            g1_apply_inertia(s.u.b2.js.J[b - 1], wi, h_vi, h_ni, h_fi);

            s.u.b2.K_nz[(int)kAdjRowOff[di + 1] - 1] = v3_dot(wi, h_ni) + v3_dot(h_vi, h_fi) + __ldg(&model->dof_armature[di]);
            s.u.b2.K_nz[ro + 0] = h_fi.x;
            s.u.b2.K_nz[ro + 1] = h_fi.y;
            s.u.b2.K_nz[ro + 2] = h_fi.z;
            float3 ni_loc = q4_rot_inv(Q0_loc, h_ni);
            s.u.b2.K_nz[ro + 3] = ni_loc.x;
            s.u.b2.K_nz[ro + 4] = ni_loc.y;
            s.u.b2.K_nz[ro + 5] = ni_loc.z;
        }
        if (lane < 6) {
            float3 wi = (lane < 3) ? v3_zero() : v3_make(s.z[lane - 3][0], s.z[lane - 3][1], s.z[lane - 3][2]);
            float3 vi = (lane == 0) ? v3_make(1.0f, 0.0f, 0.0f)
                      : (lane == 1) ? v3_make(0.0f, 1.0f, 0.0f)
                      : (lane == 2) ? v3_make(0.0f, 0.0f, 1.0f) : v3_zero();
            float3 ni, fi;
            g1_apply_inertia(s.mu, wi, vi, ni, fi);
            int ro = (int)kAdjRowOff[lane];
            if (lane >= 0) s.u.b2.K_nz[ro + 0] = fi.x;
            if (lane >= 1) s.u.b2.K_nz[ro + 1] = fi.y;
            if (lane >= 2) s.u.b2.K_nz[ro + 2] = fi.z;
            if (lane >= 3) {
                float4 Q0_loc = *reinterpret_cast<const float4*>(s.Q_bWl[0]);
                float3 ni_loc = q4_rot_inv(Q0_loc, ni);
                s.u.b2.K_nz[ro + 3] = ni_loc.x;
                if (lane >= 4) s.u.b2.K_nz[ro + 4] = ni_loc.y;
                if (lane >= 5) s.u.b2.K_nz[ro + 5] = ni_loc.z;
            }
            s.u.b2.K_nz[ro + lane] += __ldg(&model->dof_armature[lane]);
        }
        adj_syncwarp();
        if (lane >= 1 && lane < G1_NB) {
            s.u.b2.js.J[lane - 1][0] = h_vi.x; s.u.b2.js.J[lane - 1][1] = h_vi.y; s.u.b2.js.J[lane - 1][2] = h_vi.z;
        }
        adj_syncwarp();
        if (lane >= 1 && lane < G1_NB) {
            int b = lane;
            int ro = (int)kAdjRowOff[5 + b];
            int p = 6;
            if (b >= 16) {
                #pragma unroll
                for (int curr = 13; curr <= 15; ++curr) {
                    float3 wj = v3_make(s.z[2 + curr][0], s.z[2 + curr][1], s.z[2 + curr][2]);
                    float3 vj = v3_make(s.u.b2.js.J[curr - 1][0], s.u.b2.js.J[curr - 1][1], s.u.b2.js.J[curr - 1][2]);
                    s.u.b2.K_nz[ro + p] = v3_dot(wj, h_ni) + v3_dot(vj, h_fi);
                    ++p;
                }
            }
            int c0 = (b <= 6) ? 1 : ((b <= 12) ? 7 : ((b <= 15) ? 13 : ((b <= 22) ? 16 : 23)));
            for (int curr = c0; curr < b; ++curr) {
                float3 wj = v3_make(s.z[2 + curr][0], s.z[2 + curr][1], s.z[2 + curr][2]);
                float3 vj = v3_make(s.u.b2.js.J[curr - 1][0], s.u.b2.js.J[curr - 1][1], s.u.b2.js.J[curr - 1][2]);
                s.u.b2.K_nz[ro + p] = v3_dot(wj, h_ni) + v3_dot(vj, h_fi);
                ++p;
            }
        }
        adj_syncwarp();

        // B2d: Add Actuators + Active Joint Limits to diagonal of K_nz (keep weights in 2 regs for O(1) H*mu!)
        float my_act_kdiag = 0.0f;
        if (lane < G1_NU) {
            bool clamped = ((act_clamp_mask >> lane) & 1u) != 0u;
            float w_act = 1.0f;
            if (clamped) {
                if (acfg.clamp_mode == 1) {
                    w_act = 0.0f;
                } else if (acfg.clamp_mode == 2 && acfg.clamp_soft > 0.0f) {
                    float f_raw = my_kp * (my_ctrl - __ldg(&tp.q_in[7 + lane])) - my_ceff * s.vstar[6 + lane];
                    float over = fmaxf((fabsf(f_raw) - my_fmax) * g1_rcp_nr(my_fmax), 0.0f);
                    w_act = expf(-over * g1_rcp_nr(acfg.clamp_soft));
                } else {
                    w_act = 1.0f;
                }
            }
            if (w_act > 0.0f) {
                my_act_kdiag = w_act * (h * my_ceff);
                s.u.b2.K_nz[(int)kAdjRowOff[7 + lane] - 1] += my_act_kdiag;
            }
        }
        float my_lim_D = 0.0f;
        if (lane < G1_NLIM && ((lim_act_mask >> lane) & 1u) != 0u) {
            int d = 6 + lane;
            bool is_lo = ((lim_sgn_mask >> lane) & 1u) != 0u;
            float qj = __ldg(&tp.q_in[7 + lane]);
            float pos_err = is_lo ? (qj - __ldg(&model->lim_lo[lane])) : (qj - __ldg(&model->lim_hi[lane]));
            float imp, dimp;
            g1_imp_curve(lfm, pos_err, imp, dimp);
            float gamma = (1.0f - imp) * c_v_lim * g1_rcp_nr(fmaxf(imp, 1e-6f));
            my_lim_D = g1_rcp_nr(fmaxf(__ldg(&model->dof_invweight0[d]) * gamma, 1e-12f));
            s.u.b2.K_nz[(int)kAdjRowOff[d + 1] - 1] += my_lim_D;
        }
        adj_syncwarp();

        // Add Active Pyramidal Contacts into K_nz!
        //   - <= 2 active bodies (standing / 1-2 feet): exact fast per-body loop.
        //   - >= 3 active bodies (fallen / multi-limb): O(1) Zero-Atomic Pipelined CSTA about Pelvis origin O!
        uint32_t active_con_bmask = 0u;
        if (G1_UNIFORM(n_contacts > 0)) {
            for (int c_base = 0; G1_UNIFORM(c_base < n_contacts); c_base += 32) {
                int ci = c_base + lane;
                uint32_t bit = 0u;
                if (ci < n_contacts) {
                    uint16_t meta = tp.con_meta[ci];
                    if (((meta >> 7) & 0xFu) != 0u) {
                        int b = (int)__ldg(&model->pts[meta & 127u].body_idx);
                        bit = (1u << (uint32_t)b);
                    }
                }
                active_con_bmask |= adj_redux_or_u32(bit);
            }
            if (G1_UNIFORM(__popc(active_con_bmask) >= 3)) {
                const float3 O_c = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
                const float4 Q0_c = *reinterpret_cast<const float4*>(s.Q_bWl[0]);
                float* Jbuf = &s.u.b2.js.J[0][0]; // 290 floats: bodies 1..29; body 0 uses s.mu[0..9]!

                // Pass 1: Batch 1 (10 floats/body: axx, ayy, azz, axz, ayz, e00, e11, e22, e01, e02)
                for (int base = 0; base < 290; base += 32) {
                    int idx = base + lane;
                    if (idx < 290) Jbuf[idx] = 0.0f;
                }
                if (lane < 10) s.mu[lane] = 0.0f;
                adj_syncwarp();

                for (int c_base = 0; G1_UNIFORM(c_base < n_contacts); c_base += 32) {
                    int ci = c_base + lane;
                    int my_b = -1;
                    float axx=0.0f, ayy=0.0f, azz=0.0f, axz=0.0f, ayz=0.0f;
                    float e00=0.0f, e11=0.0f, e22=0.0f, e01=0.0f, e02=0.0f;
                    if (ci < n_contacts) {
                        uint16_t meta = tp.con_meta[ci];
                        int pt_idx = (int)(meta & 127u);
                        uint4 cp1 = g1_ldg_cp1(&model->pts[pt_idx]);
                        my_b = (int)cp1.x;
                        uint32_t fm_bits = (meta >> 7) & 0xFu;
                        if (fm_bits != 0u) {
                            float4 cp0 = g1_ldg_cp0(&model->pts[pt_idx]);
                            float4 Qb = *reinterpret_cast<const float4*>(s.Q_bWl[my_b]);
                            float  w0 = __ldg(&model->body_invweight0[my_b]);
                            float3 p_rel_w = q4_rot(Qb, v3_make(cp0.x, cp0.y, cp0.z));
                            float  pos_err = s.X[my_b][2] + p_rel_w.z - cp0.w;
                            float3 r_O = v3_make(s.X[my_b][0] - O_c.x + p_rel_w.x,
                                                 s.X[my_b][1] - O_c.y + p_rel_w.y,
                                                 s.X[my_b][2] - O_c.z + p_rel_w.z - cp0.w);
                            float imp, dimp;
                            g1_imp_curve(cfm, pos_err, imp, dimp);
                            float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                            float mu    = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
                            float De    = 0.5f * g1_rcp_nr(fmaxf(w0 * (1.0f + mu * mu) * gamma, 1e-12f));
                            float a0 = (fm_bits & 1u) ? 1.0f : 0.0f, a1 = (fm_bits & 2u) ? 1.0f : 0.0f;
                            float a2 = (fm_bits & 4u) ? 1.0f : 0.0f, a3 = (fm_bits & 8u) ? 1.0f : 0.0f;
                            float Dmu = De * mu, Dmu2 = Dmu * mu;
                            axx = Dmu2 * (a2 + a3); ayy = Dmu2 * (a0 + a1); azz = De * (a0 + a1 + a2 + a3);
                            ayz = Dmu * (a0 - a1);  axz = -Dmu * (a2 - a3);
                            float3 cb0 = v3_make(axz * r_O.y, fmaf(-ayy, r_O.z, ayz * r_O.y), fmaf(-ayz, r_O.z, azz * r_O.y));
                            float3 cb1 = v3_make(fmaf(axx, r_O.z, -axz * r_O.x), -ayz * r_O.x, fmaf(axz, r_O.z, -azz * r_O.x));
                            float cb2x = -axx * r_O.y, cb2y = ayy * r_O.x, cb2z = -(cb0.x + cb1.y);
                            e00 = fmaf(-r_O.z, cb0.y, r_O.y * cb0.z);
                            e11 = fmaf( r_O.z, cb1.x, -r_O.x * cb1.z);
                            e22 = fmaf(-r_O.y, cb2x,  r_O.x * cb2y);
                            e01 = fmaf(-r_O.z, cb1.y, r_O.y * cb1.z);
                            e02 = fmaf(-r_O.z, cb2y,  r_O.y * cb2z);
                        }
                    }
                    int mc;
                    uint32_t pm = g1_peer_pack(my_b, lane, mc);
                    G1_PEER_REDUCE_10(pm, mc, axx, ayy, azz, axz, ayz, e00, e11, e22, e01, e02);
                    if (G1_PEER_IS_LEADER(pm)) {
                        float* dst = (my_b == 0) ? s.mu : (Jbuf + (my_b - 1) * 10);
                        dst[0]+=axx; dst[1]+=ayy; dst[2]+=azz; dst[3]+=axz; dst[4]+=ayz;
                        dst[5]+=e00; dst[6]+=e11; dst[7]+=e22; dst[8]+=e01; dst[9]+=e02;
                    }
                    adj_syncwarp();
                }
                const float* r1 = (lane == 0) ? s.mu : (Jbuf + (lane - 1) * 10);
                float a_xx = (lane < G1_NB) ? r1[0] : 0.0f, a_yy = (lane < G1_NB) ? r1[1] : 0.0f;
                float a_zz = (lane < G1_NB) ? r1[2] : 0.0f, a_xz = (lane < G1_NB) ? r1[3] : 0.0f;
                float a_yz = (lane < G1_NB) ? r1[4] : 0.0f, e00  = (lane < G1_NB) ? r1[5] : 0.0f;
                float e11  = (lane < G1_NB) ? r1[6] : 0.0f, e22  = (lane < G1_NB) ? r1[7] : 0.0f;
                float e01  = (lane < G1_NB) ? r1[8] : 0.0f, e02  = (lane < G1_NB) ? r1[9] : 0.0f;
                adj_syncwarp();

                // Pass 2: Batch 2 (9 floats/body: e12, b0(3), b1(3), b2.xy(2))
                for (int base = 0; base < 261; base += 32) {
                    int idx = base + lane;
                    if (idx < 261) Jbuf[idx] = 0.0f;
                }
                if (lane < 9) s.mu[lane] = 0.0f;
                adj_syncwarp();

                for (int c_base = 0; G1_UNIFORM(c_base < n_contacts); c_base += 32) {
                    int ci = c_base + lane;
                    int my_b = -1;
                    float e12=0.0f, b0x=0.0f, b0y=0.0f, b0z=0.0f, b1x=0.0f, b1y=0.0f, b1z=0.0f, b2x=0.0f, b2y=0.0f;
                    if (ci < n_contacts) {
                        uint16_t meta = tp.con_meta[ci];
                        int pt_idx = (int)(meta & 127u);
                        uint4 cp1 = g1_ldg_cp1(&model->pts[pt_idx]);
                        my_b = (int)cp1.x;
                        uint32_t fm_bits = (meta >> 7) & 0xFu;
                        if (fm_bits != 0u) {
                            float4 cp0 = g1_ldg_cp0(&model->pts[pt_idx]);
                            float4 Qb = *reinterpret_cast<const float4*>(s.Q_bWl[my_b]);
                            float  w0 = __ldg(&model->body_invweight0[my_b]);
                            float3 p_rel_w = q4_rot(Qb, v3_make(cp0.x, cp0.y, cp0.z));
                            float  pos_err = s.X[my_b][2] + p_rel_w.z - cp0.w;
                            float3 r_O = v3_make(s.X[my_b][0] - O_c.x + p_rel_w.x,
                                                 s.X[my_b][1] - O_c.y + p_rel_w.y,
                                                 s.X[my_b][2] - O_c.z + p_rel_w.z - cp0.w);
                            float imp, dimp;
                            g1_imp_curve(cfm, pos_err, imp, dimp);
                            float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                            float mu    = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
                            float De    = 0.5f * g1_rcp_nr(fmaxf(w0 * (1.0f + mu * mu) * gamma, 1e-12f));
                            float a0 = (fm_bits & 1u) ? 1.0f : 0.0f, a1 = (fm_bits & 2u) ? 1.0f : 0.0f;
                            float a2 = (fm_bits & 4u) ? 1.0f : 0.0f, a3 = (fm_bits & 8u) ? 1.0f : 0.0f;
                            float Dmu = De * mu, Dmu2 = Dmu * mu;
                            float axx = Dmu2 * (a2 + a3), ayy = Dmu2 * (a0 + a1), azz = De * (a0 + a1 + a2 + a3);
                            float ayz = Dmu * (a0 - a1),  axz = -Dmu * (a2 - a3);
                            b0x = axz * r_O.y; b0y = fmaf(-ayy, r_O.z, ayz * r_O.y); b0z = fmaf(-ayz, r_O.z, azz * r_O.y);
                            b1x = fmaf(axx, r_O.z, -axz * r_O.x); b1y = -ayz * r_O.x; b1z = fmaf(axz, r_O.z, -azz * r_O.x);
                            b2x = -axx * r_O.y; b2y = ayy * r_O.x;
                            float b2z = -(b0x + b1y);
                            e12 = fmaf(r_O.z, b2x, -r_O.x * b2z);
                        }
                    }
                    int mc;
                    uint32_t pm = g1_peer_pack(my_b, lane, mc);
                    G1_PEER_REDUCE_9(pm, mc, e12, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y);
                    if (G1_PEER_IS_LEADER(pm)) {
                        float* dst = (my_b == 0) ? s.mu : (Jbuf + (my_b - 1) * 9);
                        dst[0]+=e12; dst[1]+=b0x; dst[2]+=b0y; dst[3]+=b0z;
                        dst[4]+=b1x; dst[5]+=b1y; dst[6]+=b1z; dst[7]+=b2x; dst[8]+=b2y;
                    }
                    adj_syncwarp();
                }
                const float* r2 = (lane == 0) ? s.mu : (Jbuf + (lane - 1) * 9);
                float e12 = (lane < G1_NB) ? r2[0] : 0.0f;
                float b0x = (lane < G1_NB) ? r2[1] : 0.0f, b0y = (lane < G1_NB) ? r2[2] : 0.0f, b0z = (lane < G1_NB) ? r2[3] : 0.0f;
                float b1x = (lane < G1_NB) ? r2[4] : 0.0f, b1y = (lane < G1_NB) ? r2[5] : 0.0f, b1z = (lane < G1_NB) ? r2[6] : 0.0f;
                float b2x = (lane < G1_NB) ? r2[7] : 0.0f, b2y = (lane < G1_NB) ? r2[8] : 0.0f;
                adj_syncwarp();

                // Pipelined 30-lane register Kogge-Stone subtree sum!
                const int _se = (int)kAdjSegEnd[lane];
                #define ADJ_TD10(D) do { \
                    float _t0=g1_shfl_down_c<D>(a_xx), _t1=g1_shfl_down_c<D>(a_yy), _t2=g1_shfl_down_c<D>(a_zz), _t3=g1_shfl_down_c<D>(a_xz), _t4=g1_shfl_down_c<D>(a_yz); \
                    float _t5=g1_shfl_down_c<D>(e00),  _t6=g1_shfl_down_c<D>(e11),  _t7=g1_shfl_down_c<D>(e22),  _t8=g1_shfl_down_c<D>(e01),  _t9=g1_shfl_down_c<D>(e02); \
                    if (lane+(D) <= _se) { a_xx+=_t0; a_yy+=_t1; a_zz+=_t2; a_xz+=_t3; a_yz+=_t4; e00+=_t5; e11+=_t6; e22+=_t7; e01+=_t8; e02+=_t9; } \
                } while (0)
                ADJ_TD10(1); ADJ_TD10(2); ADJ_TD10(4);
                #undef ADJ_TD10
                {
                    float u0=g1_shfl_idx_c<16>(a_xx)+g1_shfl_idx_c<23>(a_xx), u1=g1_shfl_idx_c<16>(a_yy)+g1_shfl_idx_c<23>(a_yy);
                    float u2=g1_shfl_idx_c<16>(a_zz)+g1_shfl_idx_c<23>(a_zz), u3=g1_shfl_idx_c<16>(a_xz)+g1_shfl_idx_c<23>(a_xz);
                    float u4=g1_shfl_idx_c<16>(a_yz)+g1_shfl_idx_c<23>(a_yz), u5=g1_shfl_idx_c<16>(e00)+g1_shfl_idx_c<23>(e00);
                    float u6=g1_shfl_idx_c<16>(e11)+g1_shfl_idx_c<23>(e11),   u7=g1_shfl_idx_c<16>(e22)+g1_shfl_idx_c<23>(e22);
                    float u8=g1_shfl_idx_c<16>(e01)+g1_shfl_idx_c<23>(e01),   u9=g1_shfl_idx_c<16>(e02)+g1_shfl_idx_c<23>(e02);
                    if (lane >= 13 && lane <= 15) { a_xx+=u0; a_yy+=u1; a_zz+=u2; a_xz+=u3; a_yz+=u4; e00+=u5; e11+=u6; e22+=u7; e01+=u8; e02+=u9; }
                    float v0=g1_shfl_idx_c<1>(a_xx)+g1_shfl_idx_c<7>(a_xx)+g1_shfl_idx_c<13>(a_xx);
                    float v1=g1_shfl_idx_c<1>(a_yy)+g1_shfl_idx_c<7>(a_yy)+g1_shfl_idx_c<13>(a_yy);
                    float v2=g1_shfl_idx_c<1>(a_zz)+g1_shfl_idx_c<7>(a_zz)+g1_shfl_idx_c<13>(a_zz);
                    float v3=g1_shfl_idx_c<1>(a_xz)+g1_shfl_idx_c<7>(a_xz)+g1_shfl_idx_c<13>(a_xz);
                    float v4=g1_shfl_idx_c<1>(a_yz)+g1_shfl_idx_c<7>(a_yz)+g1_shfl_idx_c<13>(a_yz);
                    float v5=g1_shfl_idx_c<1>(e00)+g1_shfl_idx_c<7>(e00)+g1_shfl_idx_c<13>(e00);
                    float v6=g1_shfl_idx_c<1>(e11)+g1_shfl_idx_c<7>(e11)+g1_shfl_idx_c<13>(e11);
                    float v7=g1_shfl_idx_c<1>(e22)+g1_shfl_idx_c<7>(e22)+g1_shfl_idx_c<13>(e22);
                    float v8=g1_shfl_idx_c<1>(e01)+g1_shfl_idx_c<7>(e01)+g1_shfl_idx_c<13>(e01);
                    float v9=g1_shfl_idx_c<1>(e02)+g1_shfl_idx_c<7>(e02)+g1_shfl_idx_c<13>(e02);
                    if (lane == 0) { a_xx+=v0; a_yy+=v1; a_zz+=v2; a_xz+=v3; a_yz+=v4; e00+=v5; e11+=v6; e22+=v7; e01+=v8; e02+=v9; }
                }
                #define ADJ_TD9(D) do { \
                    float _t0=g1_shfl_down_c<D>(e12), _t1=g1_shfl_down_c<D>(b0x), _t2=g1_shfl_down_c<D>(b0y), _t3=g1_shfl_down_c<D>(b0z); \
                    float _t4=g1_shfl_down_c<D>(b1x), _t5=g1_shfl_down_c<D>(b1y), _t6=g1_shfl_down_c<D>(b1z), _t7=g1_shfl_down_c<D>(b2x), _t8=g1_shfl_down_c<D>(b2y); \
                    if (lane+(D) <= _se) { e12+=_t0; b0x+=_t1; b0y+=_t2; b0z+=_t3; b1x+=_t4; b1y+=_t5; b1z+=_t6; b2x+=_t7; b2y+=_t8; } \
                } while (0)
                ADJ_TD9(1); ADJ_TD9(2); ADJ_TD9(4);
                #undef ADJ_TD9
                {
                    float u0=g1_shfl_idx_c<16>(e12)+g1_shfl_idx_c<23>(e12), u1=g1_shfl_idx_c<16>(b0x)+g1_shfl_idx_c<23>(b0x);
                    float u2=g1_shfl_idx_c<16>(b0y)+g1_shfl_idx_c<23>(b0y), u3=g1_shfl_idx_c<16>(b0z)+g1_shfl_idx_c<23>(b0z);
                    float u4=g1_shfl_idx_c<16>(b1x)+g1_shfl_idx_c<23>(b1x), u5=g1_shfl_idx_c<16>(b1y)+g1_shfl_idx_c<23>(b1y);
                    float u6=g1_shfl_idx_c<16>(b1z)+g1_shfl_idx_c<23>(b1z), u7=g1_shfl_idx_c<16>(b2x)+g1_shfl_idx_c<23>(b2x);
                    float u8=g1_shfl_idx_c<16>(b2y)+g1_shfl_idx_c<23>(b2y);
                    if (lane >= 13 && lane <= 15) { e12+=u0; b0x+=u1; b0y+=u2; b0z+=u3; b1x+=u4; b1y+=u5; b1z+=u6; b2x+=u7; b2y+=u8; }
                    float v0=g1_shfl_idx_c<1>(e12)+g1_shfl_idx_c<7>(e12)+g1_shfl_idx_c<13>(e12);
                    float v1=g1_shfl_idx_c<1>(b0x)+g1_shfl_idx_c<7>(b0x)+g1_shfl_idx_c<13>(b0x);
                    float v2=g1_shfl_idx_c<1>(b0y)+g1_shfl_idx_c<7>(b0y)+g1_shfl_idx_c<13>(b0y);
                    float v3=g1_shfl_idx_c<1>(b0z)+g1_shfl_idx_c<7>(b0z)+g1_shfl_idx_c<13>(b0z);
                    float v4=g1_shfl_idx_c<1>(b1x)+g1_shfl_idx_c<7>(b1x)+g1_shfl_idx_c<13>(b1x);
                    float v5=g1_shfl_idx_c<1>(b1y)+g1_shfl_idx_c<7>(b1y)+g1_shfl_idx_c<13>(b1y);
                    float v6=g1_shfl_idx_c<1>(b1z)+g1_shfl_idx_c<7>(b1z)+g1_shfl_idx_c<13>(b1z);
                    float v7=g1_shfl_idx_c<1>(b2x)+g1_shfl_idx_c<7>(b2x)+g1_shfl_idx_c<13>(b2x);
                    float v8=g1_shfl_idx_c<1>(b2y)+g1_shfl_idx_c<7>(b2y)+g1_shfl_idx_c<13>(b2y);
                    if (lane == 0) { e12+=v0; b0x+=v1; b0y+=v2; b0z+=v3; b1x+=v4; b1y+=v5; b1z+=v6; b2x+=v7; b2y+=v8; }
                }
                const float3 b0 = v3_make(b0x, b0y, b0z);
                const float3 b1 = v3_make(b1x, b1y, b1z);
                const float3 b2 = v3_make(b2x, b2y, -(b0x + b1y));

                // Single CRBA-style projection of ALL hinges (1..29) + Pelvis (0..5) into s.u.b2.K_nz!
                const bool is_h = (lane >= 1 && lane < G1_NB);
                float3 wi = v3_zero(), vi = v3_zero(), fi = v3_zero(), ni = v3_zero();
                int ro = 0, nnz = 0;
                if (is_h) {
                    int b = lane;
                    int di = 5 + b;
                    ro  = (int)kAdjRowOff[di];
                    nnz = (int)kAdjBodyAncNnz[b];
                    wi  = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
                    vi  = v3_cross(wi, v3_make(O_c.x - s.X[b][0], O_c.y - s.X[b][1], O_c.z - s.X[b][2]));
                    fi.x = fmaf(a_xx, vi.x, fmaf(a_xz, vi.z, fmaf(b0.x, wi.x, fmaf(b1.x, wi.y, b2.x * wi.z))));
                    fi.y = fmaf(a_yy, vi.y, fmaf(a_yz, vi.z, fmaf(b0.y, wi.x, fmaf(b1.y, wi.y, b2.y * wi.z))));
                    fi.z = fmaf(a_xz, vi.x, fmaf(a_yz, vi.y, fmaf(a_zz, vi.z, fmaf(b0.z, wi.x, fmaf(b1.z, wi.y, b2.z * wi.z)))));
                    ni.x = fmaf(e00, wi.x, fmaf(e01, wi.y, fmaf(e02, wi.z, v3_dot(b0, vi))));
                    ni.y = fmaf(e01, wi.x, fmaf(e11, wi.y, fmaf(e12, wi.z, v3_dot(b1, vi))));
                    ni.z = fmaf(e02, wi.x, fmaf(e12, wi.y, fmaf(e22, wi.z, v3_dot(b2, vi))));

                    s.u.b2.K_nz[ro + nnz - 1] += fmaf(vi.x, fi.x, fmaf(vi.y, fi.y, fmaf(vi.z, fi.z,
                                                 fmaf(wi.x, ni.x, fmaf(wi.y, ni.y, wi.z * ni.z)))));
                    s.u.b2.K_nz[ro + 0] += fi.x;
                    s.u.b2.K_nz[ro + 1] += fi.y;
                    s.u.b2.K_nz[ro + 2] += fi.z;
                    float3 ni_loc = q4_rot_inv(Q0_c, ni);
                    s.u.b2.K_nz[ro + 3] += ni_loc.x;
                    s.u.b2.K_nz[ro + 4] += ni_loc.y;
                    s.u.b2.K_nz[ro + 5] += ni_loc.z;
                }
                #pragma unroll
                for (int t = 0; t < 9; ++t) {
                    const bool valid = is_h && ((6 + t) < (nnz - 1));
                    const int anc = valid
                        ? ((lane <= 6) ? (1 + t) : ((lane <= 12) ? (7 + t) : ((lane <= 22) ? (13 + t) : ((t < 3) ? (13 + t) : (20 + t)))))
                        : 0;
                    float wjx = g1_shfl_idx(wi.x, anc), wjy = g1_shfl_idx(wi.y, anc), wjz = g1_shfl_idx(wi.z, anc);
                    float vjx = g1_shfl_idx(vi.x, anc), vjy = g1_shfl_idx(vi.y, anc), vjz = g1_shfl_idx(vi.z, anc);
                    if (valid) {
                        s.u.b2.K_nz[ro + 6 + t] += fmaf(wjx, ni.x, fmaf(wjy, ni.y, fmaf(wjz, ni.z,
                                                   fmaf(vjx, fi.x, fmaf(vjy, fi.y, vjz * fi.z)))));
                    }
                }
                if (lane == 0) {
                    s.u.b2.K_nz[0] += a_xx; s.u.b2.K_nz[2] += a_yy;
                    s.u.b2.K_nz[3] += a_xz; s.u.b2.K_nz[4] += a_yz; s.u.b2.K_nz[5] += a_zz;
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        float3 wc = v3_make(s.z[c][0], s.z[c][1], s.z[c][2]);
                        float3 fc = v3_make(
                            fmaf(b0.x, wc.x, fmaf(b1.x, wc.y, b2.x * wc.z)),
                            fmaf(b0.y, wc.x, fmaf(b1.y, wc.y, b2.y * wc.z)),
                            fmaf(b0.z, wc.x, fmaf(b1.z, wc.y, b2.z * wc.z))
                        );
                        float3 nc = v3_make(
                            fmaf(e00, wc.x, fmaf(e01, wc.y, e02 * wc.z)),
                            fmaf(e01, wc.x, fmaf(e11, wc.y, e12 * wc.z)),
                            fmaf(e02, wc.x, fmaf(e12, wc.y, e22 * wc.z))
                        );
                        float3 nc_loc = q4_rot_inv(Q0_c, nc);
                        int i_p = 3 + c;
                        int ro_p = (i_p * (i_p + 1)) >> 1;
                        s.u.b2.K_nz[ro_p + 0] += fc.x; s.u.b2.K_nz[ro_p + 1] += fc.y; s.u.b2.K_nz[ro_p + 2] += fc.z;
                        s.u.b2.K_nz[ro_p + 3] += nc_loc.x;
                        if (c >= 1) s.u.b2.K_nz[ro_p + 4] += nc_loc.y;
                        if (c >= 2) s.u.b2.K_nz[ro_p + 5] += nc_loc.z;
                    }
                }
                adj_syncwarp();
            } else if (G1_UNIFORM(active_con_bmask != 0u)) {
                for (int c_base = 0; G1_UNIFORM(c_base < n_contacts); c_base += 32) {
                    int ci = c_base + lane;
                    int my_b = -1;
                    float st[20];
                    if (ci < n_contacts) {
                        uint16_t meta = tp.con_meta[ci];
                        uint32_t fm_bits = (meta >> 7) & 0xFu;
                        if (fm_bits != 0u) {
                            int pt_idx = (int)(meta & 127u);
                            float4 cp0 = g1_ldg_cp0(&model->pts[pt_idx]);
                            uint4  cp1 = g1_ldg_cp1(&model->pts[pt_idx]);
                            int b = (int)cp1.x;
                            my_b = b;

                            float4 Qb = *reinterpret_cast<const float4*>(s.Q_bWl[b]);
                            float  w0 = __ldg(&model->body_invweight0[b]);
                            float3 p_rel_w = q4_rot(Qb, v3_make(cp0.x, cp0.y, cp0.z));
                            float  pos_err = s.X[b][2] + p_rel_w.z - cp0.w;
                            float3 r_c     = v3_make(p_rel_w.x, p_rel_w.y, p_rel_w.z - cp0.w);

                            float imp, dimp;
                            g1_imp_curve(cfm, pos_err, imp, dimp);
                            float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                            float mu    = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
                            float De    = 0.5f * g1_rcp_nr(fmaxf(w0 * (1.0f + mu * mu) * gamma, 1e-12f));

                            float a0 = (fm_bits & 1u) ? 1.0f : 0.0f;
                            float a1 = (fm_bits & 2u) ? 1.0f : 0.0f;
                            float a2 = (fm_bits & 4u) ? 1.0f : 0.0f;
                            float a3 = (fm_bits & 8u) ? 1.0f : 0.0f;

                            float cxx = De * mu * mu * (a2 + a3);
                            float cyy = De * mu * mu * (a0 + a1);
                            float czz = De * (a0 + a1 + a2 + a3);
                            float cyz = De * mu * (a0 - a1);
                            float cxz = -De * mu * (a2 - a3);

                            st[0] = cxx; st[1] = cyy; st[2] = czz; st[3] = cxz; st[4] = cyz;
                            float3 cb0 = v3_make(cxz * r_c.y, -cyy * r_c.z + cyz * r_c.y, -cyz * r_c.z + czz * r_c.y);
                            float3 cb1 = v3_make(cxx * r_c.z - cxz * r_c.x, -cyz * r_c.x, cxz * r_c.z - czz * r_c.x);
                            float3 cb2 = v3_make(-cxx * r_c.y, cyy * r_c.x, -cxz * r_c.y + cyz * r_c.x);
                            st[5]  = cb0.x; st[6]  = cb0.y; st[7]  = cb0.z;
                            st[8]  = cb1.x; st[9]  = cb1.y; st[10] = cb1.z;
                            st[11] = cb2.x; st[12] = cb2.y; st[13] = cb2.z;
                            st[14] = -r_c.z * cb0.y + r_c.y * cb0.z;
                            st[15] =  r_c.z * cb1.x - r_c.x * cb1.z;
                            st[16] = -r_c.y * cb2.x + r_c.x * cb2.y;
                            st[17] = -r_c.z * cb1.y + r_c.y * cb1.z;
                            st[18] = -r_c.z * cb2.y + r_c.y * cb2.z;
                            st[19] =  r_c.z * cb2.x - r_c.x * cb2.z;
                        }
                    }
                    uint32_t my_bit = (my_b >= 0) ? (1u << (uint32_t)my_b) : 0u;
                    my_bit = adj_redux_or_u32(my_bit);
                    uint32_t bmask = my_bit;
                    while (G1_UNIFORM(bmask != 0u)) {
                        int b = __ffs((int)bmask) - 1;
                        bmask &= (bmask - 1u);
                        bool hit = (my_b == b);
                        uint32_t hit_mask = __ballot_sync(G1_FULL_MASK, hit);
                        adj_reduce20_hits(hit_mask, hit, st, &s.u.b2.js.J[0][0], s.mu, lane);
                        adj_project_body_stiffness_to_K(b, s.X, s.z, s.mu, &s.u.b2.js.J[0][0], s.u.b2.K_nz, lane);
                    }
                }
            }
        }

        // B1 (deferred for PDL overlap of B0..B2d with vjp!): load gq/gv on first substep, then Euler VJP
        {
            if (sub == acfg.substeps - 1) {
#if __CUDA_ARCH__ >= 900
                cudaGridDependencySynchronize();
#endif
                my_qbar0 = gq_out_buf[q_base + lane];
                my_qbar1 = (lane + 32 < G1_NQ) ? gq_out_buf[q_base + lane + 32] : 0.0f;
                s.vbar[lane] = gv_out_buf[v_base + lane];
                if (lane < 3) s.vbar[lane + 32] = gv_out_buf[v_base + lane + 32];
            }
            float* qbar_tmp = &s.u.b2.js.J[0][0]; // J is DEAD after B2d; scale overwrites it in B2e!
            qbar_tmp[lane] = my_qbar0;
            if (lane + 32 < G1_NQ) qbar_tmp[lane + 32] = my_qbar1;
            adj_syncwarp();

            if (lane < 3) s.vbar[lane] += h * qbar_tmp[lane];
            else if (lane >= 6) s.vbar[lane] += h * qbar_tmp[lane + 1];
            if (lane < 3) s.vbar[lane + 32] += h * qbar_tmp[lane + 33];
            if (lane == 0) {
                float4 q = make_float4(tp.q_in[3], tp.q_in[4], tp.q_in[5], tp.q_in[6]);
                float3 w_star = v3_make(s.vstar[3], s.vstar[4], s.vstar[5]);
                float4 wq = make_float4(w_star.x, w_star.y, w_star.z, 0.0f);
                float4 dq = q4_mul(q, wq);
                float4 u = make_float4(
                    fmaf(dq.x, 0.5f * h, q.x), fmaf(dq.y, 0.5f * h, q.y),
                    fmaf(dq.z, 0.5f * h, q.z), fmaf(dq.w, 0.5f * h, q.w)
                );
                float u2 = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, u.w * u.w)));
                float inv_nu = g1_rsqrt_nr(fmaxf(u2, 1e-24f));
                float4 u_hat = make_float4(u.x * inv_nu, u.y * inv_nu, u.z * inv_nu, u.w * inv_nu);
                float4 gq = make_float4(qbar_tmp[3], qbar_tmp[4], qbar_tmp[5], qbar_tmp[6]);
                float dot_ug = fmaf(u_hat.x, gq.x, fmaf(u_hat.y, gq.y, fmaf(u_hat.z, gq.z, u_hat.w * gq.w)));
                float4 gu = make_float4(
                    (gq.x - u_hat.x * dot_ug) * inv_nu,
                    (gq.y - u_hat.y * dot_ug) * inv_nu,
                    (gq.z - u_hat.z * dot_ug) * inv_nu,
                    (gq.w - u_hat.w * dot_ug) * inv_nu
                );
                float4 gu_nw = q4_mul(gu, make_float4(-w_star.x, -w_star.y, -w_star.z, 0.0f));
                qbar_tmp[3] = fmaf(gu_nw.x, 0.5f * h, gu.x);
                qbar_tmp[4] = fmaf(gu_nw.y, 0.5f * h, gu.y);
                qbar_tmp[5] = fmaf(gu_nw.z, 0.5f * h, gu.z);
                qbar_tmp[6] = fmaf(gu_nw.w, 0.5f * h, gu.w);
                float4 gw = q4_mul(q4_conj(q), gu);
                s.vbar[3] += 0.5f * h * gw.x;
                s.vbar[4] += 0.5f * h * gw.y;
                s.vbar[5] += 0.5f * h * gw.z;
            }
            adj_syncwarp();
            if (lane >= 3 && lane <= 6) my_qbar0 = qbar_tmp[lane];
        }

        // B2e: Exact SPD Equilibrated Tree-Packed Cholesky Solve: K * mu = s.vbar -> s.mu!
        adj_tree_chol_solve(s.u.b2.K_nz, s.vbar, s.mu, s.u.b2.js.scale, lane);

        // ====================================================================
        // TRANSITION UNION: s.u.b2 -> s.u.b4 (J, K_nz, scale are now DEAD!)
        // Fused B2f (H*mu) + fb/tb zeroing (B3a runs right after B3b so Pq aliases dead Vs!)
        // ====================================================================
        if (lane < G1_NU) {
            float ksum = my_act_kdiag + my_lim_D;
            if (ksum > 0.0f) s.vbar[6 + lane] -= ksum * s.mu[6 + lane];
        }
        if (lane < G1_NB) {
            s.u.b4.fb[lane][0] = 0.0f; s.u.b4.fb[lane][1] = 0.0f; s.u.b4.fb[lane][2] = 0.0f;
            s.u.b4.tb[lane][0] = 0.0f; s.u.b4.tb[lane][1] = 0.0f; s.u.b4.tb[lane][2] = 0.0f;
        }

        // B4a: 30-Lane Register Kogge-Stone Tree Prefix Sum for (Wl, Vl_bVl) (ZERO serial chains, ZERO syncwarps!)
        float3 my_X_b4  = (lane < G1_NB) ? v3_make(s.X[lane][0], s.X[lane][1], s.X[lane][2]) : v3_zero();
        float3 my_Xp_b4 = adj_shfl_idx_v3(my_X_b4, my_P);
        float3 my_r_b4  = v3_sub(my_X_b4, my_Xp_b4);
        float3 my_z_b4  = (lane >= 1 && lane < G1_NB) ? v3_make(s.z[2 + lane][0], s.z[2 + lane][1], s.z[2 + lane][2]) : v3_zero();
        {
            float3 dWl = (lane == 0)
                ? q4_rot(*reinterpret_cast<const float4*>(s.Q_bWl[0]), v3_make(s.mu[3], s.mu[4], s.mu[5]))
                : ((lane < G1_NB) ? v3_scale(my_z_b4, s.mu[5 + lane]) : v3_zero());
            float3 Wl = adj_tree_prefix_sum_v3(dWl, lane);
            if (lane < G1_NB) { s.u.b4.Wl[lane][0] = Wl.x; s.u.b4.Wl[lane][1] = Wl.y; s.u.b4.Wl[lane][2] = Wl.z; }
            float3 Wlp = adj_shfl_idx_v3(Wl, my_P);
            float3 dVl = (lane == 0)
                ? v3_make(s.mu[0], s.mu[1], s.mu[2])
                : ((lane < G1_NB) ? v3_cross(Wlp, my_r_b4) : v3_zero());
            float3 Vl = adj_tree_prefix_sum_v3(dVl, lane);
            if (lane < G1_NB) { s.u.b4.Vl_bVl[lane][0] = Vl.x; s.u.b4.Vl_bVl[lane][1] = Vl.y; s.u.b4.Vl_bVl[lane][2] = Vl.z; }
        }

        // B3b: Per-Body Parallel 72-Point Pyramidal Contact VJP (uses cr.c.{V0,Ws,Vs} as scratch!)
        if (active_con_bmask != 0u) {
            float (*V0_tmp)[3] = s.u.b4.cr.c.V0;
            float (*Ws_tmp)[3] = s.u.b4.cr.c.Ws;
            float (*Vs_tmp)[3] = s.u.b4.cr.c.Vs;
            {
                float3 W0p = (lane >= 1 && lane < G1_NB) ? v3_make(s.W[my_P][0], s.W[my_P][1], s.W[my_P][2]) : v3_zero();
                float3 dV0 = (lane == 0) ? v3_make(s.v_pack[0], s.v_pack[1], s.v_pack[2])
                           : ((lane < G1_NB) ? v3_cross(W0p, my_r_b4) : v3_zero());
                float3 V0b = adj_tree_prefix_sum_v3(dV0, lane);
                if (lane < G1_NB) { V0_tmp[lane][0] = V0b.x; V0_tmp[lane][1] = V0b.y; V0_tmp[lane][2] = V0b.z; }

                float3 dWs = (lane == 0)
                    ? q4_rot(*reinterpret_cast<const float4*>(s.Q_bWl[0]), v3_make(s.vstar[3], s.vstar[4], s.vstar[5]))
                    : ((lane < G1_NB) ? v3_scale(my_z_b4, s.vstar[5 + lane]) : v3_zero());
                float3 Wsb = adj_tree_prefix_sum_v3(dWs, lane);
                if (lane < G1_NB) { Ws_tmp[lane][0] = Wsb.x; Ws_tmp[lane][1] = Wsb.y; Ws_tmp[lane][2] = Wsb.z; }

                float3 Wsp = adj_shfl_idx_v3(Wsb, my_P);
                float3 dVs = (lane == 0) ? v3_make(s.vstar[0], s.vstar[1], s.vstar[2])
                           : ((lane < G1_NB) ? v3_cross(Wsp, my_r_b4) : v3_zero());
                float3 Vsb = adj_tree_prefix_sum_v3(dVs, lane);
                if (lane < G1_NB) { Vs_tmp[lane][0] = Vsb.x; Vs_tmp[lane][1] = Vsb.y; Vs_tmp[lane][2] = Vsb.z; }
            }
            adj_syncwarp();

            const float3 Wl0 = v3_make(s.u.b4.Wl[0][0], s.u.b4.Wl[0][1], s.u.b4.Wl[0][2]);
            const float3 dW0 = v3_sub(
                v3_make(Ws_tmp[0][0], Ws_tmp[0][1], Ws_tmp[0][2]),
                v3_scale(v3_make(s.W[0][0], s.W[0][1], s.W[0][2]), c_v_con)
            );
            const float3 X0 = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
            const float one_m_cv = 1.0f - c_v_con;

            // Chunk-32 All-Body-Parallel Contact VJP: evaluates ALL active contacts ONCE across all bodies in parallel!
            for (int c_base = 0; c_base < n_contacts; c_base += 32) {
                int ci = c_base + lane;
                int my_b = -1;
                float my_imp_scale = 1.0f;
                float3 my_F_beta = v3_zero(), my_N_beta = v3_zero();
                float3 my_W_lam  = v3_zero(), my_T_lam  = v3_zero();
                float3 my_fb_acc = v3_zero(), my_tb_acc = v3_zero();

                if (ci < n_contacts) {
                    uint16_t meta = tp.con_meta[ci];
                    uint32_t fm_bits = (meta >> 7) & 0xFu;
                    if (fm_bits != 0u) {
                        int pt_idx = (int)(meta & 127u);
                        float4 cp0 = g1_ldg_cp0(&model->pts[pt_idx]);
                        uint4  cp1 = g1_ldg_cp1(&model->pts[pt_idx]);
                        int b = (int)cp1.x;
                        my_b = b;

                        float4 Qb   = *reinterpret_cast<const float4*>(s.Q_bWl[b]);
                        float  w0_b = __ldg(&model->body_invweight0[b]);
                        float3 W0_b = v3_make(s.W[b][0], s.W[b][1], s.W[b][2]);
                        float3 V0_b = v3_make(V0_tmp[b][0], V0_tmp[b][1], V0_tmp[b][2]);
                        float3 Ws_b = v3_make(Ws_tmp[b][0], Ws_tmp[b][1], Ws_tmp[b][2]);
                        float3 Vs_b = v3_make(Vs_tmp[b][0], Vs_tmp[b][1], Vs_tmp[b][2]);
                        float3 Wl_b = v3_make(s.u.b4.Wl[b][0], s.u.b4.Wl[b][1], s.u.b4.Wl[b][2]);
                        float3 Vl_b = v3_make(s.u.b4.Vl_bVl[b][0], s.u.b4.Vl_bVl[b][1], s.u.b4.Vl_bVl[b][2]);
                        float3 dW_b = v3_sub(Ws_b, v3_scale(W0_b, c_v_con));

                        float3 p_rel_w = q4_rot(Qb, v3_make(cp0.x, cp0.y, cp0.z));
                        float3 r_c     = v3_make(p_rel_w.x, p_rel_w.y, p_rel_w.z - cp0.w);
                        float  pos_err = s.X[b][2] + p_rel_w.z - cp0.w;

                        float3 v0_pt  = v3_add(V0_b, v3_cross(W0_b, r_c));
                        float3 vs_pt  = v3_add(Vs_b, v3_cross(Ws_b, r_c));
                        float3 vmu_pt = v3_add(Vl_b, v3_cross(Wl_b, r_c));

                        float vn0 = v0_pt.z,  vt00 = v0_pt.y,  vt10 = -v0_pt.x;
                        float vns = vs_pt.z,  vt0s = vs_pt.y,  vt1s = -vs_pt.x;
                        float mun = vmu_pt.z, mut0 = vmu_pt.y, mut1 = -vmu_pt.x;

                        float imp, dimp;
                        g1_imp_curve(cfm, pos_err, imp, dimp);
                        float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                        float mu    = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
                        float De    = 0.5f * g1_rcp_nr(fmaxf(w0_b * (1.0f + mu * mu) * gamma, 1e-12f));

                        float bn0 = fmaf(c_v_con, vn0, -c_p_con * imp * pos_err);
                        float bt0 = c_v_con * mu * vt00;
                        float bt1 = c_v_con * mu * vt10;

                        float l0   = (fm_bits & 1u) ? (De * ((bn0 + bt0) - (vns + mu * vt0s))) : 0.0f;
                        float l1   = (fm_bits & 2u) ? (De * ((bn0 - bt0) - (vns - mu * vt0s))) : 0.0f;
                        float l2   = (fm_bits & 4u) ? (De * ((bn0 + bt1) - (vns + mu * vt1s))) : 0.0f;
                        float l3   = (fm_bits & 8u) ? (De * ((bn0 - bt1) - (vns - mu * vt1s))) : 0.0f;

                        float b0_f = (fm_bits & 1u) ? (De * (mun + mu * mut0)) : 0.0f;
                        float b1_f = (fm_bits & 2u) ? (De * (mun - mu * mut0)) : 0.0f;
                        float b2_f = (fm_bits & 4u) ? (De * (mun + mu * mut1)) : 0.0f;
                        float b3_f = (fm_bits & 8u) ? (De * (mun - mu * mut1)) : 0.0f;

                        float lam_n   = l0 + l1 + l2 + l3;
                        float lam_t0  = mu * (l0 - l1);
                        float lam_t1  = mu * (l2 - l3);
                        float beta_n  = b0_f + b1_f + b2_f + b3_f;
                        float beta_t0 = mu * (b0_f - b1_f);
                        float beta_t1 = mu * (b2_f - b3_f);

                        float3 F_beta = v3_make(-beta_t1, beta_t0, beta_n);
                        my_F_beta = F_beta;
                        my_N_beta = v3_cross(r_c, F_beta);

                        float imp_scale = 1.0f;
                        if (acfg.impulse_clip > 0.0f && lam_n > acfg.impulse_clip) {
                            imp_scale = acfg.impulse_clip * g1_rcp_nr(lam_n);
                        }
                        my_imp_scale = imp_scale;
                        float3 W_lam  = v3_scale(v3_make(-lam_t1, lam_t0, lam_n), imp_scale);
                        float3 W_beta = v3_scale(F_beta, imp_scale);
                        my_W_lam = W_lam;
                        my_T_lam = v3_cross(r_c, W_lam);

                        float dbias_de   = -c_p_con * (imp + pos_err * dimp);
                        float dD_over_D  = dimp * g1_rcp_nr(fmaxf(imp * (1.0f - imp), 1e-12f));
                        float mu_dot_lam = mun * lam_n + mut0 * lam_t0 + mut1 * lam_t1;
                        float e_bar      = -imp_scale * (beta_n * dbias_de + dD_over_D * mu_dot_lam);
                        float3 pbar      = v3_sub(v3_cross(Wl_b, W_lam), v3_cross(dW_b, W_beta));
                        float3 p_end_bar = v3_make(pbar.x, pbar.y, pbar.z + e_bar);
                        my_fb_acc = p_end_bar;
                        my_tb_acc = v3_cross(p_rel_w, p_end_bar);
                    }
                }
                uint32_t my_bit = (my_b >= 0) ? (1u << (uint32_t)my_b) : 0u;
                my_bit = adj_redux_or_u32(my_bit);

                const bool last_chunk = (c_base + 32 >= n_contacts);
                const bool has_clip   = (acfg.impulse_clip > 0.0f);
                uint32_t bmask = my_bit;
                while (bmask != 0u) {
                    int b = __ffs((int)bmask) - 1;
                    bmask &= (bmask - 1u);
                    bool hit = (my_b == b);
                    uint32_t hit_mask = __ballot_sync(G1_FULL_MASK, hit);
                    int nnz = (int)kAdjBodyAncNnz[b];
                    float3 Xb = v3_make(s.X[b][0], s.X[b][1], s.X[b][2]);

                    if (last_chunk) {
                        // Fast path (99.99% of frames: n_contacts <= 32): ZERO-SHUFFLE SMEM reduction reusing dead V0/Ws/Vs!
                        adj_reduce_b3b_hits(
                            hit_mask, hit, has_clip, my_imp_scale,
                            my_F_beta, my_N_beta, my_W_lam, my_T_lam, my_fb_acc, my_tb_acc,
                            s.u.b4.cr.red_scratch, lane
                        );
                        const float* out = s.u.b4.cr.red_scratch + 246;
                        float3 Fb_beta  = v3_make(out[0],  out[1],  out[2]);
                        float3 Nb_beta  = v3_make(out[3],  out[4],  out[5]);
                        float3 WL_sum   = v3_make(out[6],  out[7],  out[8]);
                        float3 TL_sum   = v3_make(out[9],  out[10], out[11]);
                        float3 WB_sum   = has_clip ? v3_make(out[18], out[19], out[20]) : Fb_beta;
                        float3 TB_sum   = has_clip ? v3_make(out[21], out[22], out[23]) : Nb_beta;

                        int owner = (b == 0) ? 0 : (nnz - 1);
                        if (lane == owner) {
                            s.u.b4.fb[b][0] += out[12]; s.u.b4.fb[b][1] += out[13]; s.u.b4.fb[b][2] += out[14];
                            s.u.b4.tb[b][0] += out[15]; s.u.b4.tb[b][1] += out[16]; s.u.b4.tb[b][2] += out[17];
                        }
                        if (lane < nnz) {
                            int d = (int)kAdjBodyAncDofs[b][lane];
                            float jb;
                            if (lane < 3) {
                                jb = (lane == 0) ? Fb_beta.x : ((lane == 1) ? Fb_beta.y : Fb_beta.z);
                            } else {
                                int bd = (d < 6) ? 0 : (d - 5);
                                float3 zd = v3_make(s.z[d - 3][0], s.z[d - 3][1], s.z[d - 3][2]);
                                float3 rb = v3_make(Xb.x - s.X[bd][0], Xb.y - s.X[bd][1], Xb.z - s.X[bd][2]);
                                jb = v3_dot(v3_cross(zd, rb), Fb_beta) + v3_dot(zd, Nb_beta);
                                if (d >= 6) {
                                    float mud = s.mu[d];
                                    float dsv = fmaf(-c_v_con, s.v_pack[d - 3], s.vstar[d]);
                                    float3 G_F = v3_fma(WB_sum, dsv, v3_scale(WL_sum, -mud));
                                    float3 G_T = v3_fma(TB_sum, dsv, v3_scale(TL_sum, -mud));
                                    float3 fb_d = v3_cross(zd, G_F);
                                    float3 tb_d = v3_cross(zd, v3_add(v3_cross(rb, G_F), G_T));
                                    s.u.b4.fb[bd][0] += fb_d.x; s.u.b4.fb[bd][1] += fb_d.y; s.u.b4.fb[bd][2] += fb_d.z;
                                    s.u.b4.tb[bd][0] += tb_d.x; s.u.b4.tb[bd][1] += tb_d.y; s.u.b4.tb[bd][2] += tb_d.z;
                                }
                            }
                            s.vbar[d] -= one_m_cv * jb;
                        }
                        if (lane == 0) {
                            float3 rb0    = v3_sub(Xb, X0);
                            float3 pel_fb = v3_add(v3_cross(v3_scale(Wl0, -1.0f), WL_sum), v3_cross(dW0, WB_sum));
                            float3 pel_tb = v3_add(
                                v3_cross(v3_scale(Wl0, -1.0f), v3_add(v3_cross(rb0, WL_sum), TL_sum)),
                                v3_cross(dW0,                  v3_add(v3_cross(rb0, WB_sum), TB_sum))
                            );
                            s.u.b4.fb[0][0] += pel_fb.x; s.u.b4.fb[0][1] += pel_fb.y; s.u.b4.fb[0][2] += pel_fb.z;
                            s.u.b4.tb[0][0] += pel_tb.x; s.u.b4.tb[0][1] += pel_tb.y; s.u.b4.tb[0][2] += pel_tb.z;
                        }
                        adj_syncwarp();
                    } else {
                        // Rare fallback for chunk 0 when n_contacts > 32 (preserves V0, Ws, Vs for chunk 1!)
                        const bool need_xor16 = (hit_mask > 0xFFFFu);
                        auto red_v3 = [&](float3 a) -> float3 {
                            if (need_xor16) a = v3_add(a, adj_shfl_xor_v3_c<16>(a));
                            a = v3_add(a, adj_shfl_xor_v3_c<8>(a));
                            a = v3_add(a, adj_shfl_xor_v3_c<4>(a));
                            a = v3_add(a, adj_shfl_xor_v3_c<2>(a));
                            a = v3_add(a, adj_shfl_xor_v3_c<1>(a));
                            return a;
                        };
                        {
                            float3 fb_b_acc = red_v3(hit ? my_fb_acc : v3_zero());
                            float3 tb_b_acc = red_v3(hit ? my_tb_acc : v3_zero());
                            int owner = (b == 0) ? 0 : (nnz - 1);
                            if (lane == owner) {
                                s.u.b4.fb[b][0] += fb_b_acc.x; s.u.b4.fb[b][1] += fb_b_acc.y; s.u.b4.fb[b][2] += fb_b_acc.z;
                                s.u.b4.tb[b][0] += tb_b_acc.x; s.u.b4.tb[b][1] += tb_b_acc.y; s.u.b4.tb[b][2] += tb_b_acc.z;
                            }
                        }
                        float3 Fb_beta = red_v3(hit ? my_F_beta : v3_zero());
                        float3 Nb_beta = red_v3(hit ? my_N_beta : v3_zero());
                        int my_d = -1, my_bd = -1;
                        float3 my_zd = v3_zero(), my_rb = v3_zero();
                        if (lane < nnz) {
                            my_d = (int)kAdjBodyAncDofs[b][lane];
                            float jb;
                            if (lane < 3) {
                                jb = (lane == 0) ? Fb_beta.x : ((lane == 1) ? Fb_beta.y : Fb_beta.z);
                            } else {
                                my_bd = (my_d < 6) ? 0 : (my_d - 5);
                                my_zd = v3_make(s.z[my_d - 3][0], s.z[my_d - 3][1], s.z[my_d - 3][2]);
                                my_rb = v3_make(Xb.x - s.X[my_bd][0], Xb.y - s.X[my_bd][1], Xb.z - s.X[my_bd][2]);
                                jb = v3_dot(v3_cross(my_zd, my_rb), Fb_beta) + v3_dot(my_zd, Nb_beta);
                            }
                            s.vbar[my_d] -= one_m_cv * jb;
                        }
                        float3 WB_sum = Fb_beta, TB_sum = Nb_beta;
                        if (has_clip) {
                            WB_sum = red_v3(hit ? v3_scale(my_F_beta, my_imp_scale) : v3_zero());
                            TB_sum = red_v3(hit ? v3_scale(my_N_beta, my_imp_scale) : v3_zero());
                        }
                        float3 WL_sum = red_v3(hit ? my_W_lam : v3_zero());
                        float3 TL_sum = red_v3(hit ? my_T_lam : v3_zero());
                        if (my_d >= 6) {
                            float mud = s.mu[my_d];
                            float dsv = fmaf(-c_v_con, s.v_pack[my_d - 3], s.vstar[my_d]);
                            float3 G_F = v3_fma(WB_sum, dsv, v3_scale(WL_sum, -mud));
                            float3 G_T = v3_fma(TB_sum, dsv, v3_scale(TL_sum, -mud));
                            float3 fb_d = v3_cross(my_zd, G_F);
                            float3 tb_d = v3_cross(my_zd, v3_add(v3_cross(my_rb, G_F), G_T));
                            s.u.b4.fb[my_bd][0] += fb_d.x; s.u.b4.fb[my_bd][1] += fb_d.y; s.u.b4.fb[my_bd][2] += fb_d.z;
                            s.u.b4.tb[my_bd][0] += tb_d.x; s.u.b4.tb[my_bd][1] += tb_d.y; s.u.b4.tb[my_bd][2] += tb_d.z;
                        }
                        if (lane == 0) {
                            float3 rb0    = v3_sub(Xb, X0);
                            float3 pel_fb = v3_add(v3_cross(v3_scale(Wl0, -1.0f), WL_sum), v3_cross(dW0, WB_sum));
                            float3 pel_tb = v3_add(
                                v3_cross(v3_scale(Wl0, -1.0f), v3_add(v3_cross(rb0, WL_sum), TL_sum)),
                                v3_cross(dW0,                  v3_add(v3_cross(rb0, WB_sum), TB_sum))
                            );
                            s.u.b4.fb[0][0] += pel_fb.x; s.u.b4.fb[0][1] += pel_fb.y; s.u.b4.fb[0][2] += pel_fb.z;
                            s.u.b4.tb[0][0] += pel_tb.x; s.u.b4.tb[0][1] += pel_tb.y; s.u.b4.tb[0][2] += pel_tb.z;
                        }
                        adj_syncwarp();
                    }
                }
            }
        }

        // B4b + B4c: Register-Resident body_local_vjp + 30-Lane Kogge-Stone Leaf-to-Root VJP Sweep!
        // (ZERO adj_syncwarp()s from B4b through Pq write; ZERO SMEM traffic for bA/bAL/bVl/bWl/d_bW/n_shift/bW/tb!)
        float3 b4_g = v3_zero(), b4_mAL = v3_zero(), b4_bVl = v3_zero(), b4_mWl = v3_zero();
        float3 b4_bW = v3_zero(), b4_tb = v3_zero(), b4_dX = v3_zero();
        float4 b4_Q0 = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        if (lane < G1_NB) {
            float m0 = __ldg(&model->mass[lane]);
            float m = (mass_add_reg != 0.0f) ? fmaxf(m0 + mass_add_reg, 0.5f) : m0;
            float4 cl = g1_ldg_f4(&model->com_local[lane]);
            float3 com_b = v3_add(v3_make(cl.x, cl.y, cl.z), com_off_reg);
            float4 dI = g1_ldg_f4(&model->diag_inertia[lane]);
            if (mass_add_reg != 0.0f) {
                float isc = m / m0;
                dI.x *= isc; dI.y *= isc; dI.z *= isc;
            }
            float4 iq = g1_ldg_f4(&model->iquat[lane]);
            float3 diag_I = v3_make(dI.x, dI.y, dI.z);
            float4 Qb = *reinterpret_cast<const float4*>(s.Q_bWl[lane]);
            if (lane == 0) {
                b4_Q0 = Qb;
                s.u.b4.cr.r.Q0_save[0] = Qb.x; s.u.b4.cr.r.Q0_save[1] = Qb.y;
                s.u.b4.cr.r.Q0_save[2] = Qb.z; s.u.b4.cr.r.Q0_save[3] = Qb.w;
            }
            float4 qi = q4_mul(Qb, iq);

            auto apply_Iw = [&](float3 vec) -> float3 {
                float3 loc = q4_rot_inv(qi, vec);
                return q4_rot(qi, v3_make(loc.x * diag_I.x, loc.y * diag_I.y, loc.z * diag_I.z));
            };

            float3 c   = q4_rot(Qb, com_b);
            float3 W   = v3_make(s.W[lane][0],         s.W[lane][1],         s.W[lane][2]);
            float3 AL  = v3_make(s.AL[lane][0],        s.AL[lane][1],        s.AL[lane][2]);
            float3 A   = v3_make(s.A_bA[lane][0],      s.A_bA[lane][1],      s.A_bA[lane][2]);
            float3 Wl  = v3_scale(v3_make(s.u.b4.Wl[lane][0],     s.u.b4.Wl[lane][1],     s.u.b4.Wl[lane][2]), h);
            float3 Vl  = v3_scale(v3_make(s.u.b4.Vl_bVl[lane][0], s.u.b4.Vl_bVl[lane][1], s.u.b4.Vl_bVl[lane][2]), h);

            float3 IW  = apply_Iw(W);
            float3 IL  = apply_Iw(AL);
            float3 IWl = apply_Iw(Wl);
            float3 Xw  = v3_cross(Wl, W);
            float3 IXw = apply_Iw(Xw);

            float3 wc  = v3_cross(W, c);
            float3 wwc = v3_cross(W, wc);
            float3 F1  = v3_scale(v3_add(v3_add(A, v3_cross(AL, c)), wwc), m);
            float3 N1  = v3_add(v3_add(IL, v3_cross(W, IW)), v3_cross(c, F1));

            b4_bVl = v3_scale(F1, h);
            float3 bWl = v3_scale(N1, h);
            b4_g   = v3_scale(v3_add(Vl, v3_cross(Wl, c)), m);
            float3 bAL = v3_add(v3_cross(c, b4_g), IWl);
            float3 gw  = v3_cross(b4_g, W);
            b4_bW  = v3_add(v3_add(v3_cross(wc, b4_g), v3_cross(c, gw)), v3_add(v3_cross(IW, Wl), IXw));

            float3 cb  = v3_add(v3_add(v3_cross(F1, Wl), v3_cross(b4_g, AL)), v3_cross(gw, W));
            float3 tau = v3_add(
                v3_add(v3_sub(v3_cross(IL, Wl), v3_cross(AL, IWl)), v3_sub(v3_cross(IW, Xw), v3_cross(W, IXw))),
                v3_cross(c, cb)
            );

            float3 O_loc = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
            b4_dX  = v3_sub(v3_make(s.X[lane][0], s.X[lane][1], s.X[lane][2]), O_loc);
            b4_mAL = v3_add(bAL, v3_cross(b4_dX, b4_g));
            b4_mWl = v3_add(bWl, v3_cross(b4_dX, b4_bVl));
            b4_tb  = v3_add(v3_make(s.u.b4.tb[lane][0], s.u.b4.tb[lane][1], s.u.b4.tb[lane][2]), tau);
        }

        // B4c Step 1: 5 register Kogge-Stone subtree sums + Pelvis-origin unshift (ZERO SMEM, ZERO syncwarp!)
        float3 bA   = adj_tree_subtree_sum_v3<false>(b4_g, lane);
        float3 bAL  = v3_sub(adj_tree_subtree_sum_v3<true>(b4_mAL, lane), v3_cross(b4_dX, bA));
        float3 bVl  = adj_tree_subtree_sum_v3<false>(b4_bVl, lane);
        float3 bWl  = v3_sub(adj_tree_subtree_sum_v3<true>(b4_mWl, lane), v3_cross(b4_dX, bVl));
        float3 F_no = adj_tree_subtree_sum_v3<true>(
            (lane < G1_NB) ? v3_make(s.u.b4.fb[lane][0], s.u.b4.fb[lane][1], s.u.b4.fb[lane][2]) : v3_zero(), lane);

        // B4c Step 2: Parent increments (d_bW, n_shift) on all 29 non-root bodies in parallel!
        float3 Wl_self = (lane < G1_NB) ? v3_make(s.u.b4.Wl[lane][0], s.u.b4.Wl[lane][1], s.u.b4.Wl[lane][2]) : v3_zero();
        float3 Wlp     = adj_shfl_idx_v3(Wl_self, my_P);
        float3 Wp_b4   = (lane >= 1 && lane < G1_NB) ? v3_make(s.W[my_P][0], s.W[my_P][1], s.W[my_P][2]) : v3_zero();
        float3 ALp_b4  = (lane >= 1 && lane < G1_NB) ? v3_make(s.AL[my_P][0], s.AL[my_P][1], s.AL[my_P][2]) : v3_zero();
        float3 my_z_c  = (lane >= 1 && lane < G1_NB) ? v3_make(s.z[2 + lane][0], s.z[2 + lane][1], s.z[2 + lane][2]) : v3_zero();
        float3 d_bW = v3_zero(), n_shift = v3_zero();
        if (lane >= 1 && lane < G1_NB) {
            float3 zv  = v3_scale(my_z_c, s.v_pack[2 + lane]);
            float3 rb  = v3_add(v3_add(v3_cross(bA, ALp_b4), v3_cross(v3_cross(bA, Wp_b4), Wp_b4)), v3_cross(bVl, Wlp));
            float3 F_b = v3_add(F_no, rb);
            n_shift    = v3_cross(my_r_b4, F_b);
            d_bW       = v3_add(v3_cross(zv, bAL), v3_add(v3_cross(v3_cross(Wp_b4, my_r_b4), bA), v3_cross(my_r_b4, v3_cross(bA, Wp_b4))));
        }

        // B4c Step 3: Zero-cancellation fused child-shift + subtree-sum bW in registers!
        b4_bW = adj_tree_subtree_sum_strict_v3(b4_bW, d_bW, lane);

        // B4c Step 4: vbar, zb, z x zb -> tb, absorb children's n_shift -> tb, subtree-sum tb (= N) & write Pq!
        if (lane >= 1 && lane < G1_NB) {
            int v0 = 5 + lane;
            float qd = s.v_pack[2 + lane];
            float aeff_v0 = (s.vstar[v0] - qd) * inv_h;
            s.vbar[v0] -= (v3_dot(my_z_c, b4_bW) + v3_dot(bAL, v3_cross(Wp_b4, my_z_c)));
            float3 zb = v3_add(
                v3_add(v3_scale(v3_add(b4_bW, v3_cross(bAL, Wp_b4)), qd), v3_scale(bAL, aeff_v0)),
                v3_scale(bWl, s.mu[v0])
            );
            b4_tb = v3_add(b4_tb, v3_cross(my_z_c, zb));
        }
        if (lane == 0) {
            float3 gw = q4_rot_inv(b4_Q0, b4_bW);
            s.vbar[3] -= gw.x; s.vbar[4] -= gw.y; s.vbar[5] -= gw.z;
            float3 addN = v3_add(v3_add(
                v3_cross(v3_make(s.W[0][0], s.W[0][1], s.W[0][2]), b4_bW),
                v3_cross(v3_make(s.AL[0][0], s.AL[0][1], s.AL[0][2]), bAL)),
                v3_cross(Wl_self, bWl)
            );
            b4_tb = v3_add(b4_tb, addN);
        }
        float3 N_tot = adj_tree_subtree_sum_strict_v3(b4_tb, n_shift, lane);

        if (lane >= 1 && lane < G1_NB) {
            s.u.b4.cr.r.Pq[5 + lane] = v3_dot(my_z_c, N_tot);
        }
        if (lane == 0) {
            s.u.b4.cr.r.Pq[0] = F_no.x;
            s.u.b4.cr.r.Pq[1] = F_no.y;
            s.u.b4.cr.r.Pq[2] = F_no.z;
            float3 tau_loc = q4_rot_inv(b4_Q0, N_tot);
            s.u.b4.cr.r.Pq[3] = tau_loc.x;
            s.u.b4.cr.r.Pq[4] = tau_loc.y;
            s.u.b4.cr.r.Pq[5] = tau_loc.z;
        }
        adj_syncwarp();

        // Fused B3a + B5: Active Joint Limit VJPs + Actuator gradients -> Pq[6..34], s.vbar, my_ubar!
        if (lane < G1_NU) {
            int d = 6 + lane;
            float pq_add = 0.0f;
            if (((lim_act_mask >> lane) & 1u) != 0u) {
                bool is_lo = ((lim_sgn_mask >> lane) & 1u) != 0u;
                float qj = __ldg(&tp.q_in[7 + lane]);
                float pos_err = is_lo ? (qj - __ldg(&model->lim_lo[lane])) : (qj - __ldg(&model->lim_hi[lane]));
                float imp, dimp;
                g1_imp_curve(lfm, pos_err, imp, dimp);
                float bu = fmaf(c_v_lim, s.v_pack[3 + lane], -c_p_lim * imp * pos_err);
                float lam_r = my_lim_D * (bu - s.vstar[d]);
                float dbias_de = -c_p_lim * (imp + pos_err * dimp);
                float dD_over_D = dimp * g1_rcp_nr(fmaxf(imp * (1.0f - imp), 1e-12f));
                float dlam_de = my_lim_D * dbias_de + dD_over_D * lam_r;
                float dlam_dv = my_lim_D * c_v_lim;
                float mu_d = s.mu[d];
                pq_add = -mu_d * dlam_de;
                s.vbar[d] += mu_d * dlam_dv;
            }
            bool clamped = ((act_clamp_mask >> lane) & 1u) != 0u;
            float w_act = 1.0f;
            if (clamped) {
                if (acfg.clamp_mode == 2 && acfg.clamp_soft > 0.0f) {
                    float f_raw = my_kp * (my_ctrl - __ldg(&tp.q_in[7 + lane])) - my_ceff * s.vstar[d];
                    float over = fmaxf((fabsf(f_raw) - my_fmax) * g1_rcp_nr(my_fmax), 0.0f);
                    w_act = expf(-over * g1_rcp_nr(acfg.clamp_soft));
                } else {
                    w_act = 0.0f;
                }
            }
            float kl = h * my_kp * (w_act * s.mu[d]);
            my_ubar += kl;
            s.u.b4.cr.r.Pq[d] += pq_add + kl;
        }
        adj_syncwarp();

        if (lane < 3) my_qbar0 -= s.u.b4.cr.r.Pq[lane];
        else if (lane >= 7) my_qbar0 -= s.u.b4.cr.r.Pq[lane - 1];
        if (lane < 4) my_qbar1 -= s.u.b4.cr.r.Pq[31 + lane];
        if (lane == 0) {
            float4 q_raw = make_float4(__ldg(&tp.q_in[3]), __ldg(&tp.q_in[4]), __ldg(&tp.q_in[5]), __ldg(&tp.q_in[6]));
            float inv_n = g1_rsqrt_nr(fmaxf(fmaf(q_raw.x, q_raw.x, fmaf(q_raw.y, q_raw.y, fmaf(q_raw.z, q_raw.z, q_raw.w * q_raw.w))), 1e-24f));
            float4 Q0_loc = make_float4(s.u.b4.cr.r.Q0_save[0], s.u.b4.cr.r.Q0_save[1], s.u.b4.cr.r.Q0_save[2], s.u.b4.cr.r.Q0_save[3]);
            float4 g_loc = make_float4(s.u.b4.cr.r.Pq[3], s.u.b4.cr.r.Pq[4], s.u.b4.cr.r.Pq[5], 0.0f);
            float4 dq_pel = q4_mul(Q0_loc, g_loc);
            float sc = 2.0f * inv_n;
            s.u.b4.cr.r.Pq[0] = sc * dq_pel.x;
            s.u.b4.cr.r.Pq[1] = sc * dq_pel.y;
            s.u.b4.cr.r.Pq[2] = sc * dq_pel.z;
            s.u.b4.cr.r.Pq[3] = sc * dq_pel.w;
        }
        adj_syncwarp();
        if (lane >= 3 && lane <= 6) my_qbar0 -= s.u.b4.cr.r.Pq[lane - 3];

        // Opt-in backward-only contact-substep spectral velocity damping (default 0.0f = exact!)
        if (adj_vel_damp > 0.0f && active_con_bmask != 0u) {
            const float v_keep = fmaxf(1.0f - adj_vel_damp, 0.0f);
            s.vbar[lane] *= v_keep;
            if (lane < 3) s.vbar[lane + 32] *= v_keep;
        }
    } // end reverse substeps

    if (any_failed) {
#if __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
#endif
    }
    // Per-control-step grad_decay + bit-level IEEE non-finite guard
    float gd = acfg.grad_decay;
    float q0 = my_qbar0 * gd;
    float q1 = (lane + 32 < G1_NQ) ? (my_qbar1 * gd) : 0.0f;
    float v0 = s.vbar[lane] * gd;
    float v1 = (lane < 3) ? (s.vbar[lane + 32] * gd) : 0.0f;
    float u0 = (lane < G1_NU) ? my_ubar : 0.0f;

    bool is_bad_lane = any_failed
        || g1_is_nonfinite(q0)
        || (lane + 32 < G1_NQ && g1_is_nonfinite(q1))
        || g1_is_nonfinite(v0)
        || (lane < 3 && g1_is_nonfinite(v1))
        || (lane < G1_NU && g1_is_nonfinite(u0));

    uint8_t* af_out = (adj_failed_buf != nullptr) ? adj_failed_buf : acfg.adj_failed_out;
    bool is_bad = __any_sync(G1_FULL_MASK, is_bad_lane);
    if (is_bad) {
        q0 = q1 = v0 = v1 = u0 = 0.0f;
        if (af_out && lane == 0) af_out[world] = 1;
    } else {
        if (af_out && lane == 0) af_out[world] = 0;
    }

    gq_in_buf[q_base + lane] = q0;
    if (lane + 32 < G1_NQ) gq_in_buf[q_base + lane + 32] = q1;
    gv_in_buf[v_base + lane] = v0;
    if (lane < 3) gv_in_buf[v_base + lane + 32] = v1;
    if (lane < G1_NU) gctrl_out_buf[u_base + lane] = u0;
}

// ============================================================================
// KERNEL: Differentiable 32-Link Kinematics VJP (k_g1_kin_vjp)
// Maps (g_xpos, g_xquat_wxyz, g_cvel, g_subtree_com) -> accumulates into (gq_buf, gv_buf)
// ============================================================================
__global__ void __launch_bounds__(64)
k_g1_kin_vjp(
    const G1CudaModel* __restrict__ model,
    int32_t num_worlds,
    const float* __restrict__ q_buf,          // [W, 36]
    const float* __restrict__ v_buf,          // [W, 35]
    const float* __restrict__ com_off_buf,    // [W, 3] or nullptr
    const float* __restrict__ g_xpos,         // [W, 32, 3]
    const float* __restrict__ g_xquat_wxyz,   // [W, 32, 4]
    const float* __restrict__ g_cvel,         // [W, 32, 6]
    const float* __restrict__ g_subtree_com,  // [W, 32, 3]
    float*       __restrict__ gq_buf,         // [W, 36] in/out (+=)
    float*       __restrict__ gv_buf          // [W, 35] in/out (+=)
) {
    constexpr int WPB = 2;
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int world = blockIdx.x * WPB + warp_in_blk;
    if (world >= num_worlds) return;

    __shared__ float s_q[WPB][G1_NQ];
    __shared__ float s_v[WPB][G1_NV];
    __shared__ float s_Q[WPB][G1_NB][4];
    __shared__ float s_X[WPB][G1_NB][3];
    __shared__ float s_W[WPB][G1_NB][3];
    __shared__ float s_z[WPB][G1_NB][3];
    __shared__ float s_M[WPB][G1_NB];
    __shared__ float s_G[WPB][G1_NB][3];
    __shared__ float s_bW[WPB][G1_NB][3];
    __shared__ float s_bV[WPB][G1_NB][3];
    __shared__ float s_F[WPB][G1_NB][3];
    __shared__ float s_N[WPB][G1_NB][3];
    __shared__ float s_gq[WPB][G1_NQ];
    __shared__ float s_gv[WPB][G1_NV];

    const size_t qb = (size_t)world * G1_NQ;
    const size_t vb = (size_t)world * G1_NV;
    s_q[warp_in_blk][lane] = q_buf[qb + lane];
    if (lane + 32 < G1_NQ) s_q[warp_in_blk][lane + 32] = q_buf[qb + lane + 32];
    s_v[warp_in_blk][lane] = v_buf[vb + lane];
    if (lane < 3) s_v[warp_in_blk][lane + 32] = v_buf[vb + lane + 32];
    s_gq[warp_in_blk][lane] = 0.0f;
    if (lane + 32 < G1_NQ) s_gq[warp_in_blk][lane + 32] = 0.0f;
    s_gv[warp_in_blk][lane] = 0.0f;
    if (lane < 3) s_gv[warp_in_blk][lane + 32] = 0.0f;
    __syncwarp();

    float s_ang = 0.0f, c_ang = 1.0f;
    if (lane >= 1 && lane < G1_NB) sincosf(0.5f * s_q[warp_in_blk][6 + lane], &s_ang, &c_ang);
    if (lane == 0) {
        float4 Q0 = q4_norm(make_float4(s_q[warp_in_blk][3], s_q[warp_in_blk][4], s_q[warp_in_blk][5], s_q[warp_in_blk][6]));
        s_Q[warp_in_blk][0][0] = Q0.x; s_Q[warp_in_blk][0][1] = Q0.y;
        s_Q[warp_in_blk][0][2] = Q0.z; s_Q[warp_in_blk][0][3] = Q0.w;
        s_X[warp_in_blk][0][0] = s_q[warp_in_blk][0];
        s_X[warp_in_blk][0][1] = s_q[warp_in_blk][1];
        s_X[warp_in_blk][0][2] = s_q[warp_in_blk][2];
        float3 W0 = q4_rot(Q0, v3_make(s_v[warp_in_blk][3], s_v[warp_in_blk][4], s_v[warp_in_blk][5]));
        s_W[warp_in_blk][0][0] = W0.x; s_W[warp_in_blk][0][1] = W0.y; s_W[warp_in_blk][0][2] = W0.z;
    }
    __syncwarp();

    const int num_layers = __ldg(&model->num_layers);
    for (int layer = 1; layer < num_layers; ++layer) {
        int start = __ldg(&model->layer_offsets[layer]);
        int end   = __ldg(&model->layer_offsets[layer + 1]);
        int idx   = start + lane;
        int b = (idx < end) ? __ldg(&model->layer_bodies[idx]) : 0;
        float sb = __shfl_sync(G1_FULL_MASK, s_ang, b);
        float cb = __shfl_sync(G1_FULL_MASK, c_ang, b);
        if (idx < end) {
            int P = __ldg(&model->parent[b]);
            float4 Qp = make_float4(s_Q[warp_in_blk][P][0], s_Q[warp_in_blk][P][1], s_Q[warp_in_blk][P][2], s_Q[warp_in_blk][P][3]);
            float3 Xp = v3_make(s_X[warp_in_blk][P][0], s_X[warp_in_blk][P][1], s_X[warp_in_blk][P][2]);
            float3 Wp = v3_make(s_W[warp_in_blk][P][0], s_W[warp_in_blk][P][1], s_W[warp_in_blk][P][2]);
            float4 p2jq = g1_ldg_f4(&model->p2j_quat[b]);
            float4 p2jp = g1_ldg_f4(&model->p2j_pos[b]);
            int ax = __ldg(&model->axis_id[b]);
            float4 Qb = q4_mul_cardinal(q4_mul(Qp, p2jq), ax, sb, cb);
            float3 Xb = v3_add(Xp, q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z)));
            float3 zw = q4_col(Qb, ax);
            float3 Wb = v3_fma(zw, s_v[warp_in_blk][5 + b], Wp);
            s_Q[warp_in_blk][b][0] = Qb.x; s_Q[warp_in_blk][b][1] = Qb.y;
            s_Q[warp_in_blk][b][2] = Qb.z; s_Q[warp_in_blk][b][3] = Qb.w;
            s_X[warp_in_blk][b][0] = Xb.x; s_X[warp_in_blk][b][1] = Xb.y; s_X[warp_in_blk][b][2] = Xb.z;
            s_W[warp_in_blk][b][0] = Wb.x; s_W[warp_in_blk][b][1] = Wb.y; s_W[warp_in_blk][b][2] = Wb.z;
            s_z[warp_in_blk][b][0] = zw.x; s_z[warp_in_blk][b][1] = zw.y; s_z[warp_in_blk][b][2] = zw.z;
        }
        __syncwarp();
    }

    if (lane < G1_NB) s_M[warp_in_blk][lane] = __ldg(&model->mass[lane]);
    __syncwarp();
    for (int layer = num_layers - 2; layer >= 0; --layer) {
        int start = __ldg(&model->layer_offsets[layer]);
        int end   = __ldg(&model->layer_offsets[layer + 1]);
        int idx   = start + lane;
        if (idx < end) {
            int b = __ldg(&model->layer_bodies[idx]);
            int cs = __ldg(&model->child_start[b]), cc = __ldg(&model->child_count[b]);
            float ms = s_M[warp_in_blk][b];
            for (int k = 0; k < cc; ++k) ms += s_M[warp_in_blk][__ldg(&model->children[cs + k])];
            s_M[warp_in_blk][b] = ms;
        }
        __syncwarp();
    }

    if (lane < G1_NB) {
        size_t l3 = ((size_t)world * G1_NUM_LINKS + (lane + 2)) * 3;
        float3 gc = v3_make(g_subtree_com[l3 + 0], g_subtree_com[l3 + 1], g_subtree_com[l3 + 2]);
        if (lane == 0) {
            size_t l3_0 = ((size_t)world * G1_NUM_LINKS + 0) * 3;
            size_t l3_1 = ((size_t)world * G1_NUM_LINKS + 1) * 3;
            gc.x += g_subtree_com[l3_0 + 0] + g_subtree_com[l3_1 + 0];
            gc.y += g_subtree_com[l3_0 + 1] + g_subtree_com[l3_1 + 1];
            gc.z += g_subtree_com[l3_0 + 2] + g_subtree_com[l3_1 + 2];
        }
        float invM = (s_M[warp_in_blk][lane] > 1e-12f) ? g1_rcp_nr(s_M[warp_in_blk][lane]) : 0.0f;
        s_G[warp_in_blk][lane][0] = gc.x * invM;
        s_G[warp_in_blk][lane][1] = gc.y * invM;
        s_G[warp_in_blk][lane][2] = gc.z * invM;
    }
    __syncwarp();

    for (int layer = 1; layer < num_layers; ++layer) {
        int start = __ldg(&model->layer_offsets[layer]);
        int end   = __ldg(&model->layer_offsets[layer + 1]);
        int idx   = start + lane;
        if (idx < end) {
            int b = __ldg(&model->layer_bodies[idx]);
            int P = __ldg(&model->parent[b]);
            s_G[warp_in_blk][b][0] += s_G[warp_in_blk][P][0];
            s_G[warp_in_blk][b][1] += s_G[warp_in_blk][P][1];
            s_G[warp_in_blk][b][2] += s_G[warp_in_blk][P][2];
        }
        __syncwarp();
    }

    if (lane < G1_NB) {
        int L = lane + 2;
        size_t l3 = ((size_t)world * G1_NUM_LINKS + L) * 3;
        size_t l4 = ((size_t)world * G1_NUM_LINKS + L) * 4;
        size_t l6 = ((size_t)world * G1_NUM_LINKS + L) * 6;
        float m = __ldg(&model->mass[lane]);
        float4 cl = g1_ldg_f4(&model->com_local[lane]);
        float3 com_b = v3_make(cl.x, cl.y, cl.z);
        if (lane == __ldg(&model->torso_body_idx) && com_off_buf != nullptr) {
            com_b.x += com_off_buf[(size_t)world * 3 + 0];
            com_b.y += com_off_buf[(size_t)world * 3 + 1];
            com_b.z += com_off_buf[(size_t)world * 3 + 2];
        }
        float3 gC = v3_make(s_G[warp_in_blk][lane][0], s_G[warp_in_blk][lane][1], s_G[warp_in_blk][lane][2]);
        float3 F = v3_fma(gC, m, v3_make(g_xpos[l3 + 0], g_xpos[l3 + 1], g_xpos[l3 + 2]));
        float3 bV = v3_make(g_cvel[l6 + 3], g_cvel[l6 + 4], g_cvel[l6 + 5]);
        if (lane == 0) {
            size_t l3_1 = ((size_t)world * G1_NUM_LINKS + 1) * 3;
            size_t l6_1 = ((size_t)world * G1_NUM_LINKS + 1) * 6;
            F  = v3_add(F,  v3_make(g_xpos[l3_1 + 0], g_xpos[l3_1 + 1], g_xpos[l3_1 + 2]));
            bV = v3_add(bV, v3_make(g_cvel[l6_1 + 3], g_cvel[l6_1 + 4], g_cvel[l6_1 + 5]));
        }
        float4 Qb = make_float4(s_Q[warp_in_blk][lane][0], s_Q[warp_in_blk][lane][1], s_Q[warp_in_blk][lane][2], s_Q[warp_in_blk][lane][3]);
        float4 gQ = make_float4(g_xquat_wxyz[l4 + 1], g_xquat_wxyz[l4 + 2], g_xquat_wxyz[l4 + 3], g_xquat_wxyz[l4 + 0]);
        float4 gQc = q4_mul(gQ, q4_conj(Qb));
        float3 N = v3_add(v3_make(0.5f * gQc.x, 0.5f * gQc.y, 0.5f * gQc.z), v3_cross(v3_scale(q4_rot(Qb, com_b), m), gC));

        s_F[warp_in_blk][lane][0]  = F.x;  s_F[warp_in_blk][lane][1]  = F.y;  s_F[warp_in_blk][lane][2]  = F.z;
        s_N[warp_in_blk][lane][0]  = N.x;  s_N[warp_in_blk][lane][1]  = N.y;  s_N[warp_in_blk][lane][2]  = N.z;
        s_bW[warp_in_blk][lane][0] = g_cvel[l6 + 0]; s_bW[warp_in_blk][lane][1] = g_cvel[l6 + 1]; s_bW[warp_in_blk][lane][2] = g_cvel[l6 + 2];
        s_bV[warp_in_blk][lane][0] = bV.x; s_bV[warp_in_blk][lane][1] = bV.y; s_bV[warp_in_blk][lane][2] = bV.z;
    }
    __syncwarp();

    for (int layer = num_layers - 1; layer >= 0; --layer) {
        int start = __ldg(&model->layer_offsets[layer]);
        int end   = __ldg(&model->layer_offsets[layer + 1]);
        int idx   = start + lane;
        if (idx < end) {
            int b = __ldg(&model->layer_bodies[idx]);
            float3 bW = v3_make(s_bW[warp_in_blk][b][0], s_bW[warp_in_blk][b][1], s_bW[warp_in_blk][b][2]);
            float3 bV = v3_make(s_bV[warp_in_blk][b][0], s_bV[warp_in_blk][b][1], s_bV[warp_in_blk][b][2]);
            float3 F  = v3_make(s_F[warp_in_blk][b][0],  s_F[warp_in_blk][b][1],  s_F[warp_in_blk][b][2]);
            float3 N  = v3_make(s_N[warp_in_blk][b][0],  s_N[warp_in_blk][b][1],  s_N[warp_in_blk][b][2]);
            float3 Xb = v3_make(s_X[warp_in_blk][b][0],  s_X[warp_in_blk][b][1],  s_X[warp_in_blk][b][2]);
            float3 Wb = v3_make(s_W[warp_in_blk][b][0],  s_W[warp_in_blk][b][1],  s_W[warp_in_blk][b][2]);

            int cs = __ldg(&model->child_start[b]), cc = __ldg(&model->child_count[b]);
            for (int k = 0; k < cc; ++k) {
                int ch = __ldg(&model->children[cs + k]);
                float3 r   = v3_sub(v3_make(s_X[warp_in_blk][ch][0], s_X[warp_in_blk][ch][1], s_X[warp_in_blk][ch][2]), Xb);
                float3 cbV = v3_make(s_bV[warp_in_blk][ch][0], s_bV[warp_in_blk][ch][1], s_bV[warp_in_blk][ch][2]);
                float3 cbW = v3_make(s_bW[warp_in_blk][ch][0], s_bW[warp_in_blk][ch][1], s_bW[warp_in_blk][ch][2]);
                float3 cF  = v3_make(s_F[warp_in_blk][ch][0],  s_F[warp_in_blk][ch][1],  s_F[warp_in_blk][ch][2]);
                float3 cN  = v3_make(s_N[warp_in_blk][ch][0],  s_N[warp_in_blk][ch][1],  s_N[warp_in_blk][ch][2]);
                bW = v3_add(bW, v3_add(v3_cross(r, cbV), cbW));
                bV = v3_add(bV, cbV);
                float3 rb = v3_cross(cbV, Wb);
                F  = v3_add(F, cF);
                N  = v3_add(N, v3_add(cN, v3_cross(r, v3_add(cF, rb))));
            }

            if (b >= 1) {
                float3 z = v3_make(s_z[warp_in_blk][b][0], s_z[warp_in_blk][b][1], s_z[warp_in_blk][b][2]);
                float qd = s_v[warp_in_blk][5 + b];
                s_gv[warp_in_blk][5 + b] = v3_dot(z, bW);
                N = v3_add(N, v3_cross(z, v3_scale(bW, qd)));
                s_gq[warp_in_blk][6 + b] = v3_dot(z, N);
            } else {
                float4 Q0 = make_float4(s_Q[warp_in_blk][0][0], s_Q[warp_in_blk][0][1], s_Q[warp_in_blk][0][2], s_Q[warp_in_blk][0][3]);
                float3 gw_loc = q4_rot_inv(Q0, bW);
                s_gv[warp_in_blk][0] = bV.x; s_gv[warp_in_blk][1] = bV.y; s_gv[warp_in_blk][2] = bV.z;
                s_gv[warp_in_blk][3] = gw_loc.x; s_gv[warp_in_blk][4] = gw_loc.y; s_gv[warp_in_blk][5] = gw_loc.z;
                N = v3_add(N, v3_cross(Wb, bW));
                float3 tau_loc = q4_rot_inv(Q0, N);
                float4 gQ0 = q4_mul(Q0, make_float4(tau_loc.x, tau_loc.y, tau_loc.z, 0.0f));
                gQ0 = make_float4(2.0f * gQ0.x, 2.0f * gQ0.y, 2.0f * gQ0.z, 2.0f * gQ0.w);
                float4 qraw = make_float4(s_q[warp_in_blk][3], s_q[warp_in_blk][4], s_q[warp_in_blk][5], s_q[warp_in_blk][6]);
                float inv_n = g1_rsqrt_nr(fmaxf(qraw.x*qraw.x + qraw.y*qraw.y + qraw.z*qraw.z + qraw.w*qraw.w, 1e-24f));
                float dqg = Q0.x*gQ0.x + Q0.y*gQ0.y + Q0.z*gQ0.z + Q0.w*gQ0.w;
                s_gq[warp_in_blk][0] = F.x; s_gq[warp_in_blk][1] = F.y; s_gq[warp_in_blk][2] = F.z;
                s_gq[warp_in_blk][3] = (gQ0.x - Q0.x * dqg) * inv_n;
                s_gq[warp_in_blk][4] = (gQ0.y - Q0.y * dqg) * inv_n;
                s_gq[warp_in_blk][5] = (gQ0.z - Q0.z * dqg) * inv_n;
                s_gq[warp_in_blk][6] = (gQ0.w - Q0.w * dqg) * inv_n;
            }
            s_bW[warp_in_blk][b][0] = bW.x; s_bW[warp_in_blk][b][1] = bW.y; s_bW[warp_in_blk][b][2] = bW.z;
            s_bV[warp_in_blk][b][0] = bV.x; s_bV[warp_in_blk][b][1] = bV.y; s_bV[warp_in_blk][b][2] = bV.z;
            s_F[warp_in_blk][b][0]  = F.x;  s_F[warp_in_blk][b][1]  = F.y;  s_F[warp_in_blk][b][2]  = F.z;
            s_N[warp_in_blk][b][0]  = N.x;  s_N[warp_in_blk][b][1]  = N.y;  s_N[warp_in_blk][b][2]  = N.z;
        }
        __syncwarp();
    }

    gq_buf[qb + lane] += s_gq[warp_in_blk][lane];
    if (lane + 32 < G1_NQ) gq_buf[qb + lane + 32] += s_gq[warp_in_blk][lane + 32];
    gv_buf[vb + lane] += s_gv[warp_in_blk][lane];
    if (lane < 3) gv_buf[vb + lane + 32] += s_gv[warp_in_blk][lane + 32];
}

static std::atomic<uint64_t> g_adj_cfg_mask_1{0};
static std::atomic<uint64_t> g_adj_cfg_mask_2{0};
static std::atomic<uint64_t> g_adj_cfg_mask_4{0};

template <int WPB>
static inline void g1_ensure_adj_smem_configured(std::atomic<uint64_t>& mask, int dev) {
    if (dev < 0 || dev >= 64) {
        size_t smem = sizeof(AdjSmem) * WPB;
        cudaFuncSetAttribute(k_g1_adjoint_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        return;
    }
    const uint64_t bit = 1ULL << (uint64_t)dev;
    if ((mask.load(std::memory_order_acquire) & bit) == 0ULL) {
        size_t smem = sizeof(AdjSmem) * WPB;
        cudaFuncSetAttribute(k_g1_adjoint_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        mask.fetch_or(bit, std::memory_order_release);
    }
}

} // anonymous namespace

extern "C" void g1_configure_adj_smem_for_device(int device_id) {
    g1_ensure_adj_smem_configured<1>(g_adj_cfg_mask_1, device_id);
    g1_ensure_adj_smem_configured<2>(g_adj_cfg_mask_2, device_id);
    g1_ensure_adj_smem_configured<4>(g_adj_cfg_mask_4, device_id);
}

extern "C" int g1_launch_adjoint(
    const G1AdjConfig* acfg,
    const G1SubstepTape* tape_buf,
    const float* ctrl_buf,
    const float* mu_robot_buf,
    const float* com_off_buf,
    const float* gq_out_buf,
    const float* gv_out_buf,
    float* gq_in_buf,
    float* gv_in_buf,
    float* gctrl_out_buf,
    uint8_t* adj_failed_buf,
    int32_t wpb_mode,
    cudaStream_t stream
) {
    if (acfg == nullptr || acfg->model == nullptr) return (int)cudaErrorInvalidValue;
    if (acfg->num_worlds <= 0) return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    auto launch_adj_pdl = [&](auto wpb_tag, std::atomic<uint64_t>& mask) -> cudaError_t {
        constexpr int WPB = decltype(wpb_tag)::value;
        size_t smem = sizeof(AdjSmem) * WPB;
        g1_ensure_adj_smem_configured<WPB>(mask, dev);
        int grid = (acfg->num_worlds + WPB - 1) / WPB;
        cudaLaunchConfig_t lcfg = {};
        lcfg.gridDim = dim3((unsigned)grid, 1u, 1u);
        lcfg.blockDim = dim3((unsigned)(32 * WPB), 1u, 1u);
        lcfg.dynamicSmemBytes = smem;
        lcfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        lcfg.attrs = attr;
        lcfg.numAttrs = 1;
        return cudaLaunchKernelEx(
            &lcfg, k_g1_adjoint_t<WPB>,
            *acfg, tape_buf, ctrl_buf, mu_robot_buf, com_off_buf,
            gq_out_buf, gv_out_buf, gq_in_buf, gv_in_buf, gctrl_out_buf, adj_failed_buf
        );
    };
    cudaError_t lerr = cudaSuccess;
    if (wpb_mode == 1) {
        lerr = launch_adj_pdl(std::integral_constant<int, 1>{}, g_adj_cfg_mask_1);
    } else if (wpb_mode == 4) {
        lerr = launch_adj_pdl(std::integral_constant<int, 4>{}, g_adj_cfg_mask_4);
    } else {
        lerr = launch_adj_pdl(std::integral_constant<int, 2>{}, g_adj_cfg_mask_2);
    }
    if (lerr != cudaSuccess) return (int)lerr;
    return (int)cudaGetLastError();
}

extern "C" size_t g1_adj_smem_bytes() {
    return sizeof(AdjSmem);
}

extern "C" size_t g1_tape_bytes_per_substep() {
    return sizeof(G1SubstepTape);
}

extern "C" int g1_launch_kin_vjp(
    const G1CudaModel* model,
    int32_t num_worlds,
    const float* q_buf, const float* v_buf, const float* com_off_buf,
    const float* g_xpos, const float* g_xquat_wxyz, const float* g_cvel, const float* g_subtree_com,
    float* gq_buf, float* gv_buf,
    cudaStream_t stream
) {
    if (model == nullptr) return (int)cudaErrorInvalidValue;
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    k_g1_kin_vjp<<<grid, 32 * WPB, 0, stream>>>(
        model, num_worlds, q_buf, v_buf, com_off_buf,
        g_xpos, g_xquat_wxyz, g_cvel, g_subtree_com, gq_buf, gv_buf
    );
    return (int)cudaGetLastError();
}
