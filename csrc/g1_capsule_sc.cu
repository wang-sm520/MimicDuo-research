// Self-contained Native CUDA Analytic Capsule-Capsule Self-Collision & Exact VJP Engine.
// Zero dependencies on external MLPs or other G1CUDA source files.
// Round 5 (v5):
//   - Parallel Pre-Multiplied Quaternion Chain FK: all 30 bodies compute q_loc_jnt = lq * qj(q)
//     in parallel (1 warp step!), cutting the 10-step serial chain loop in HALF (31 vs 62 FMAs/body)!
//   - Parallel World Hinge Axis extraction (all 30 bodies in 1 warp step, outside serial chain!).
//   - General Staged Register-Chain Reverse-Tree Adjoint (1 barrier for G1, 0 barriers for P_init!).
//   - Out-of-line cold fallbacks (>32 chains & exact symmetry ties) -> lean registers & 0 spills!
//   - Symmetric [-1, +1] midpoint/half-vector capsule representation + warp bounding-sphere culling.

#include "g1_capsule_sc.h"

#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

static_assert(offsetof(CapsuleBodyTree, nodes) == 4480, "CapsuleBodyTree.nodes ABI offset mismatch");
static_assert(sizeof(CapsuleBodyTree) == 8320, "CapsuleBodyTree ABI size mismatch");
static_assert(sizeof(CapsuleSCModel) == 49312, "CapsuleSCModel ABI size mismatch");

#define CAP_FULL_MASK 0xffffffffu
#define CAP_UNIFORM(c) __all_sync(CAP_FULL_MASK, (c))

// Inline PTX warp primitives: bypass CUDA 13 sm_89 __cuda_sm70_* CALL.REL.NOINC outlining!
__device__ __forceinline__ void cap_syncwarp() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
template <int MASK>
__device__ __forceinline__ float cap_shfl_xor_c(float v) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(r) : "f"(v), "n"(MASK));
    return r;
}
template <int MASK>
__device__ __forceinline__ int cap_shfl_xor_i_c(int v) {
    int r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(v), "n"(MASK));
    return r;
}

// ============================================================================
// Device Math Primitives (100% self-contained, FP32, ZERO slow-path CALLs!)
// ============================================================================

__device__ __forceinline__ float cap_clamp11(float x) {
    return fminf(fmaxf(x, -1.0f), 1.0f);
}

__device__ __forceinline__ float cap_rsqrt_nr(float d) {
    float inv = rsqrtf(d);
    return inv * fmaf(-0.5f * d * inv, inv, 1.5f);
}

__device__ __forceinline__ float cap_rcp_nr(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0f), r);
}

__device__ __forceinline__ float3 v3_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 v3_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 v3_scale(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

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

// Branchless quaternion helpers (xyzw convention)
__device__ __forceinline__ float4 q4_mul(float4 a, float4 b) {
    return make_float4(
        fmaf(a.w, b.x, fmaf(a.x, b.w, fmaf(a.y, b.z, -a.z * b.y))),
        fmaf(a.w, b.y, fmaf(-a.x, b.z, fmaf(a.y, b.w, a.z * b.x))),
        fmaf(a.w, b.z, fmaf(a.x, b.y, fmaf(-a.y, b.x, a.z * b.w))),
        fmaf(a.w, b.w, fmaf(-a.x, b.x, fmaf(-a.y, b.y, -a.z * b.z)))
    );
}

__device__ __forceinline__ float3 q4_rot(float4 q, float3 v) {
    float3 u = make_float3(q.x, q.y, q.z);
    float3 t = v3_scale(v3_cross(u, v), 2.0f);
    return v3_add(v3_fma(t, q.w, v), v3_cross(u, t));
}

// Warp reductions (broadcast to all 32 lanes, inline PTX -> ZERO CALL.REL.NOINC!)
__device__ __forceinline__ float cap_warp_sum(float v) {
    v += cap_shfl_xor_c<16>(v);
    v += cap_shfl_xor_c<8>(v);
    v += cap_shfl_xor_c<4>(v);
    v += cap_shfl_xor_c<2>(v);
    v += cap_shfl_xor_c<1>(v);
    return v;
}

__device__ __forceinline__ int cap_warp_sum_int(int v) {
    v += cap_shfl_xor_i_c<16>(v);
    v += cap_shfl_xor_i_c<8>(v);
    v += cap_shfl_xor_i_c<4>(v);
    v += cap_shfl_xor_i_c<2>(v);
    v += cap_shfl_xor_i_c<1>(v);
    return v;
}

__device__ __forceinline__ float cap_warp_min(float v) {
    v = fminf(v, cap_shfl_xor_c<16>(v));
    v = fminf(v, cap_shfl_xor_c<8>(v));
    v = fminf(v, cap_shfl_xor_c<4>(v));
    v = fminf(v, cap_shfl_xor_c<2>(v));
    v = fminf(v, cap_shfl_xor_c<1>(v));
    return v;
}

// ============================================================================
// Exact Analytic Symmetric [-1, +1] Capsule-Capsule Closest Points & Distance
// ============================================================================

struct CapClosestResult {
    float  dist;       // surface gap = dist_c - r_sum [m]
    float  inv_dist_c; // 1 / dist_c if dist_c > 1e-8f else 0.0f
    float  xi;         // closest parameter on A in [-1, 1]
    float  eta;        // closest parameter on B in [-1, 1]
    float3 diff;       // c_a - c_b
};

__device__ __forceinline__ void cap_qp_sym_solve(
    float3 w,
    float4 ha_il2,
    float4 hb_il2,
    float& xi_out,
    float& eta_out
) {
    const float3 ha    = make_float3(ha_il2.x, ha_il2.y, ha_il2.z);
    const float  inv_a = ha_il2.w;
    const float3 hb    = make_float3(hb_il2.x, hb_il2.y, hb_il2.z);
    const float  inv_c = hb_il2.w;

    float xi = 0.0f;
    float eta = 0.0f;

    if (inv_a == 0.0f && inv_c == 0.0f) {
        xi = 0.0f;
        eta = 0.0f;
    } else if (inv_a == 0.0f) {
        xi = 0.0f;
        eta = cap_clamp11(v3_dot(hb, w) * inv_c);
    } else if (inv_c == 0.0f) {
        eta = 0.0f;
        xi = cap_clamp11(-v3_dot(ha, w) * inv_a);
    } else {
        const float a = v3_dot(ha, ha);
        const float c = v3_dot(hb, hb);
        const float b = v3_dot(ha, hb);
        const float d = v3_dot(ha, w);
        const float e = v3_dot(hb, w);

        const float3 cr = v3_cross(ha, hb);
        const float denom = v3_dot(cr, cr);
        if (denom > 1e-12f * a * c) {
            const float xi_num = -v3_dot(cr, v3_cross(w, hb));
            xi = cap_clamp11(xi_num * cap_rcp_nr(denom));
        } else {
            const float xi_m  = (-b - d) * inv_a;
            const float xi_p  = ( b - d) * inv_a;
            const float xi_lo = fmaxf(-1.0f, fminf(xi_m, xi_p));
            const float xi_hi = fminf( 1.0f, fmaxf(xi_m, xi_p));
            xi = (xi_lo <= xi_hi) ? (0.5f * (xi_lo + xi_hi)) : cap_clamp11(-d * inv_a);
        }

        const float tnom = fmaf(b, xi, e);
        if (tnom <= -c) {
            eta = -1.0f;
            xi = cap_clamp11((-b - d) * inv_a);
        } else if (tnom >= c) {
            eta = 1.0f;
            xi = cap_clamp11((b - d) * inv_a);
        } else {
            eta = tnom * inv_c;
        }
    }
    xi_out = xi;
    eta_out = eta;
}

__device__ __forceinline__ float cap_seg_seg_dist2_w(
    float3 w, float4 ha_il2, float4 hb_il2
) {
    float xi, eta;
    cap_qp_sym_solve(w, ha_il2, hb_il2, xi, eta);
    const float3 ha = make_float3(ha_il2.x, ha_il2.y, ha_il2.z);
    const float3 hb = make_float3(hb_il2.x, hb_il2.y, hb_il2.z);
    const float3 diff = v3_fma(hb, -eta, v3_fma(ha, xi, w));
    return v3_dot(diff, diff);
}

__device__ __forceinline__ CapClosestResult cap_seg_seg_eval(
    float4 ma_R, float4 ha_il2,
    float4 mb_R, float4 hb_il2,
    float  r_sum
) {
    const float3 w = make_float3(ma_R.x - mb_R.x, ma_R.y - mb_R.y, ma_R.z - mb_R.z);
    float xi, eta;
    cap_qp_sym_solve(w, ha_il2, hb_il2, xi, eta);
    const float3 ha = make_float3(ha_il2.x, ha_il2.y, ha_il2.z);
    const float3 hb = make_float3(hb_il2.x, hb_il2.y, hb_il2.z);
    const float3 diff = v3_fma(hb, -eta, v3_fma(ha, xi, w));
    const float d2 = v3_dot(diff, diff);
    float dist_c = 0.0f;
    float inv_dc = 0.0f;
    if (d2 > 1e-16f) {
        inv_dc = cap_rsqrt_nr(d2);
        dist_c = d2 * inv_dc;
    } else if (d2 > 0.0f) {
        dist_c = d2 * rsqrtf(d2);
    }
    return CapClosestResult{ dist_c - r_sum, inv_dc, xi, eta, diff };
}

__device__ __forceinline__ float cap_dist_from_d2(float d2, float r_sum) {
    const float dist_c = (d2 > 1e-30f) ? (d2 * cap_rsqrt_nr(d2)) : 0.0f;
    return dist_c - r_sum;
}

__device__ __forceinline__ void cap_store_single_wrench(
    int     ba,
    int     bb,
    float4  ma_R,
    float4  ha_il2,
    float4  mb_R,
    float4  hb_il2,
    const CapClosestResult& res,
    float   g_d,
    float3  fallback_n,
    float4* s_F,
    float4* s_TauO
) {
    const float3 n = (res.inv_dist_c > 0.0f) ? v3_scale(res.diff, res.inv_dist_c) : fallback_n;
    const float3 f = v3_scale(n, g_d);
    const float3 ca = v3_fma(make_float3(ha_il2.x, ha_il2.y, ha_il2.z), res.xi,  make_float3(ma_R.x, ma_R.y, ma_R.z));
    const float3 cb = v3_fma(make_float3(hb_il2.x, hb_il2.y, hb_il2.z), res.eta, make_float3(mb_R.x, mb_R.y, mb_R.z));
    const float3 ta = v3_cross(ca, f);
    const float3 tb = v3_cross(cb, f);

    s_F[ba]    = make_float4( f.x,  f.y,  f.z, 0.0f);
    s_TauO[ba] = make_float4( ta.x, ta.y, ta.z, 0.0f);
    s_F[bb]    = make_float4(-f.x, -f.y, -f.z, 0.0f);
    s_TauO[bb] = make_float4(-tb.x, -tb.y, -tb.z, 0.0f);
}

__device__ __forceinline__ void cap_accum_pair_wrench(
    int     ba,
    int     bb,
    float4  ma_R,
    float4  ha_il2,
    float4  mb_R,
    float4  hb_il2,
    const CapClosestResult& res,
    float   g_d,
    float3  fallback_n,
    float4* s_F,
    float4* s_TauO
) {
    const float3 n = (res.inv_dist_c > 0.0f) ? v3_scale(res.diff, res.inv_dist_c) : fallback_n;
    const float3 f = v3_scale(n, g_d);
    const float3 ca = v3_fma(make_float3(ha_il2.x, ha_il2.y, ha_il2.z), res.xi,  make_float3(ma_R.x, ma_R.y, ma_R.z));
    const float3 cb = v3_fma(make_float3(hb_il2.x, hb_il2.y, hb_il2.z), res.eta, make_float3(mb_R.x, mb_R.y, mb_R.z));
    const float3 ta = v3_cross(ca, f);
    const float3 tb = v3_cross(cb, f);

    atomicAdd(&s_F[ba].x,    f.x);
    atomicAdd(&s_F[ba].y,    f.y);
    atomicAdd(&s_F[ba].z,    f.z);
    atomicAdd(&s_TauO[ba].x, ta.x);
    atomicAdd(&s_TauO[ba].y, ta.y);
    atomicAdd(&s_TauO[ba].z, ta.z);

    atomicAdd(&s_F[bb].x,    -f.x);
    atomicAdd(&s_F[bb].y,    -f.y);
    atomicAdd(&s_F[bb].z,    -f.z);
    atomicAdd(&s_TauO[bb].x, -tb.x);
    atomicAdd(&s_TauO[bb].y, -tb.y);
    atomicAdd(&s_TauO[bb].z, -tb.z);
}

// Cold-path exact symmetry-tie splitter kept __noinline__
__device__ __noinline__ void cap_accum_leg_ties_cold(
    const CapsuleSCModel* __restrict__ model,
    const float4* s_mid_R,
    const float4* s_h_il2,
    int           n_leg_pairs,
    float         g_leg,
    float         g_d_scale,
    bool          use_pinit_fallback,
    float4*       s_F,
    float4*       s_TauO,
    int           lane
) {
    int my_ties = 0;
    uint32_t tie_mask = 0u;
    int iter = 0;
    for (int p_base = 0; p_base < n_leg_pairs; p_base += 32, ++iter) {
        const int p = p_base + lane;
        bool maybe = false;
        float3 w = make_float3(0.0f, 0.0f, 0.0f);
        CapsulePair cp;
        if (p < n_leg_pairs) {
            cp = model->pairs[p];
            const float4 ma = s_mid_R[cp.cap_a];
            const float4 mb = s_mid_R[cp.cap_b];
            w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
            const float br = ma.w + mb.w + g_leg + 1e-4f;
            maybe = (br > 0.0f) ? (v3_dot(w, w) < br * br) : true;
        }
        if (__any_sync(CAP_FULL_MASK, maybe)) {
            if (maybe) {
                const float d = cap_dist_from_d2(
                    cap_seg_seg_dist2_w(w, s_h_il2[cp.cap_a], s_h_il2[cp.cap_b]),
                    cp.r_sum
                );
                if (d <= g_leg + 1e-7f) {
                    ++my_ties;
                    tie_mask |= (1u << iter);
                }
            }
        }
    }
    const int total_ties = cap_warp_sum_int(my_ties);
    const float g_d = g_d_scale * cap_rcp_nr((float)max(total_ties, 1));
    while (tie_mask != 0u) {
        const int bit = __ffs((int)tie_mask) - 1;
        tie_mask &= (tie_mask - 1u);
        const int p = lane + (bit << 5);
        const CapsulePair cp = model->pairs[p];
        const CapClosestResult r = cap_seg_seg_eval(
            s_mid_R[cp.cap_a], s_h_il2[cp.cap_a],
            s_mid_R[cp.cap_b], s_h_il2[cp.cap_b],
            cp.r_sum
        );
        float3 fb = make_float3(0.0f, 0.0f, 0.0f);
        if (use_pinit_fallback) {
            fb.y = (model->capsules[cp.cap_a].group_id == CAP_GROUP_LEFT_LEG) ? 1.0f : -1.0f;
        }
        cap_accum_pair_wrench(
            model->capsules[cp.cap_a].body_idx,
            model->capsules[cp.cap_b].body_idx,
            s_mid_R[cp.cap_a], s_h_il2[cp.cap_a],
            s_mid_R[cp.cap_b], s_h_il2[cp.cap_b],
            r, g_d, fb, s_F, s_TauO
        );
    }
}

__device__ __forceinline__ void cap_accum_leg_min_wrenches(
    const CapsuleSCModel* __restrict__ model,
    const float4* s_mid_R,
    const float4* s_h_il2,
    int           n_leg_pairs,
    float         g_leg,
    float         my_min,
    float         my_min2,
    int           my_min_p,
    float         g_d_scale,
    bool          use_pinit_fallback,
    float4*       s_F,
    float4*       s_TauO,
    int           lane
) {
    const bool lane_wins = (my_min <= g_leg + 1e-7f) && (my_min_p >= 0);
    const uint32_t win_mask = __ballot_sync(CAP_FULL_MASK, lane_wins);
    const bool intra_tie = __any_sync(CAP_FULL_MASK, my_min2 <= g_leg + 1e-7f);

    if (!intra_tie && __popc(win_mask) == 1) {
        if (lane_wins) {
            const CapsulePair cp = model->pairs[my_min_p];
            const CapClosestResult r = cap_seg_seg_eval(
                s_mid_R[cp.cap_a], s_h_il2[cp.cap_a],
                s_mid_R[cp.cap_b], s_h_il2[cp.cap_b],
                cp.r_sum
            );
            float3 fb = make_float3(0.0f, 0.0f, 0.0f);
            if (use_pinit_fallback) {
                fb.y = (model->capsules[cp.cap_a].group_id == CAP_GROUP_LEFT_LEG) ? 1.0f : -1.0f;
            }
            cap_store_single_wrench(
                model->capsules[cp.cap_a].body_idx,
                model->capsules[cp.cap_b].body_idx,
                s_mid_R[cp.cap_a], s_h_il2[cp.cap_a],
                s_mid_R[cp.cap_b], s_h_il2[cp.cap_b],
                r, g_d_scale, fb, s_F, s_TauO
            );
        }
    } else {
        cap_accum_leg_ties_cold(
            model, s_mid_R, s_h_il2, n_leg_pairs, g_leg, g_d_scale, use_pinit_fallback, s_F, s_TauO, lane
        );
    }
}

// ============================================================================
// Parallel Pre-Multiplied Quaternion Chain FK & Staged Register Adjoint!
// ============================================================================

// Cold depth-layer fallback for giant trees (>32 leaf chains) kept __noinline__!
__device__ __noinline__ void cap_fk_layers_cold(
    const CapsuleBodyTree& tree,
    const float4* s_qlocj,
    float4*       s_xpos,
    float4*       s_xquat,
    int           lane
) {
    const int n_layers = tree.num_layers;
    for (int L = 1; L < n_layers; ++L) {
        const int off = tree.layer_offsets[L];
        const int cnt = tree.layer_offsets[L + 1] - off;
        for (int k = lane; k < cnt; k += 32) {
            const int b = tree.layer_bodies[off + k];
            const int p = tree.parent[b];
            const float4 xp4 = s_xpos[p];
            const float4 qp  = s_xquat[p];
            const float4 lp4 = *reinterpret_cast<const float4*>(tree.nodes[b].local_pos);
            const float3 xb  = v3_add(make_float3(xp4.x, xp4.y, xp4.z), q4_rot(qp, make_float3(lp4.x, lp4.y, lp4.z)));
            const float4 qb  = q4_mul(qp, s_qlocj[b]);
            s_xpos[b]  = make_float4(xb.x, xb.y, xb.z, 0.0f);
            s_xquat[b] = qb;
        }
        cap_syncwarp();
    }
}

// Parallel pre-multiplied full-tree FK:
//   Stage 1 (all 30 lanes in parallel!): compute q_loc_jnt[b] = local_quat[b] * quat(axis[b], q[dof]) -> s_qlocj[b]
//   Stage 2 (4 chains in parallel, 0 barriers, ONLY 1 q4_rot + 1 q4_mul per body!): walk chains in registers!
// (s_axis_w is computed lazily ONLY for active colliding states via cap_compute_axis_w_warp!)
__device__ __forceinline__ void cap_fk_full_warp(
    const CapsuleBodyTree& tree,
    const float* __restrict__ q_row,
    float4* s_qlocj,   // temp buffer [nb_pad] (read-only during chain walk!)
    float4* s_xpos,    // output [nb_pad]
    float4* s_xquat,   // output [nb_pad]
    int     lane
) {
    const int nb = tree.num_bodies;
    // Stage 1: ALL bodies pre-multiply local_quat * joint_quat IN PARALLEL (1 warp step!)
    for (int b = lane; b < nb; b += 32) {
        if (b == 0) {
            s_xpos[0]  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_xquat[0] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            const float4 lq4 = *reinterpret_cast<const float4*>(tree.nodes[b].local_quat);
            const int dof = tree.joint_dof[b];
            float4 qlj = lq4;
            if (dof >= 0) {
                float sv, cv;
                __sincosf(0.5f * q_row[dof], &sv, &cv);
                const float4 ax4 = *reinterpret_cast<const float4*>(tree.nodes[b].joint_axis);
                qlj = q4_mul(lq4, make_float4(ax4.x * sv, ax4.y * sv, ax4.z * sv, cv));
            }
            s_qlocj[b] = qlj;
        }
    }
    cap_syncwarp();

    // Stage 2: Ultra-lean register-chain FK (ONLY 1 LDG.128 + 1 LDS.128 + 31 FMAs per step!)
    const int n_chains = tree.num_fk_chains;
    if (n_chains > 0) {
        if (lane < n_chains) {
            const int c_beg   = tree.fk_chain_off[lane];
            const int c_end   = tree.fk_chain_off[lane + 1];
            const int w_start = c_beg + tree.fk_chain_write[lane];
            float3 xp = make_float3(0.0f, 0.0f, 0.0f);
            float4 qp = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
            for (int idx = c_beg; idx < c_end; ++idx) {
                const int b = (int)tree.fk_chain_bodies[idx];
                const float4 lp4 = *reinterpret_cast<const float4*>(tree.nodes[b].local_pos);
                xp = v3_add(xp, q4_rot(qp, make_float3(lp4.x, lp4.y, lp4.z)));
                qp = q4_mul(qp, s_qlocj[b]);
                if (idx >= w_start) {
                    s_xpos[b]  = make_float4(xp.x, xp.y, xp.z, 0.0f);
                    s_xquat[b] = qp;
                }
            }
        }
        cap_syncwarp();
    } else {
        cap_fk_layers_cold(tree, s_qlocj, s_xpos, s_xquat, lane);
    }
}

// Lazy parallel world hinge-axis computation (1 single warp step, ONLY for active colliding states!)
__device__ __forceinline__ void cap_compute_axis_w_warp(
    const CapsuleBodyTree& tree,
    const float4* s_xquat,
    float4* s_axis_w,
    int     lane
) {
    const int nb = tree.num_bodies;
    for (int b = lane; b < nb; b += 32) {
        if (b == 0) {
            s_axis_w[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            const float4 ax4 = *reinterpret_cast<const float4*>(tree.nodes[b].joint_axis);
            const float3 aw = q4_rot(s_xquat[b], make_float3(ax4.x, ax4.y, ax4.z));
            s_axis_w[b] = make_float4(aw.x, aw.y, aw.z, 0.0f);
        }
    }
    cap_syncwarp();
}

__device__ __forceinline__ void cap_transform_capsules_warp(
    const CapsuleGeom* __restrict__ caps,
    int     n_caps,
    const float4* s_xpos,
    const float4* s_xquat,
    float4* s_mid_R,
    float4* s_h_il2,
    int     lane
) {
    for (int c = lane; c < n_caps; c += 32) {
        const CapsuleGeom cg = caps[c];
        const int b = cg.body_idx;
        const float4 xb = s_xpos[b];
        const float4 qb = s_xquat[b];
        const float3 mid_l = make_float3(
            0.5f * (cg.p0_local[0] + cg.p1_local[0]),
            0.5f * (cg.p0_local[1] + cg.p1_local[1]),
            0.5f * (cg.p0_local[2] + cg.p1_local[2])
        );
        const float3 mid_w = v3_add(make_float3(xb.x, xb.y, xb.z), q4_rot(qb, mid_l));
        float3 h_w = make_float3(0.0f, 0.0f, 0.0f);
        float inv_h2 = 0.0f;
        float r_bound = cg.radius;
        if (cg.len2 > 1e-12f) {
            const float3 h_l = make_float3(0.5f * cg.u_local[0], 0.5f * cg.u_local[1], 0.5f * cg.u_local[2]);
            h_w = q4_rot(qb, h_l);
            inv_h2 = 4.0f * cg.inv_len2;
            r_bound = 0.5f * (cg.len2 * cap_rsqrt_nr(cg.len2)) + cg.radius;
        }
        s_mid_R[c] = make_float4(mid_w.x, mid_w.y, mid_w.z, r_bound);
        s_h_il2[c] = make_float4(h_w.x,   h_w.y,   h_w.z,   inv_h2);
    }
    cap_syncwarp();
}

__device__ __forceinline__ void cap_transform_one(
    const CapsuleGeom& cg,
    const float4* s_xpos,
    const float4* s_xquat,
    float4& out_mid_R,
    float4& out_h_il2
) {
    const int b = cg.body_idx;
    const float4 xb = s_xpos[b];
    const float4 qb = s_xquat[b];
    const float3 mid_l = make_float3(
        0.5f * (cg.p0_local[0] + cg.p1_local[0]),
        0.5f * (cg.p0_local[1] + cg.p1_local[1]),
        0.5f * (cg.p0_local[2] + cg.p1_local[2])
    );
    const float3 mid_w = v3_add(make_float3(xb.x, xb.y, xb.z), q4_rot(qb, mid_l));
    float3 h_w = make_float3(0.0f, 0.0f, 0.0f);
    float inv_h2 = 0.0f;
    if (cg.len2 > 1e-12f) {
        h_w = q4_rot(qb, make_float3(0.5f * cg.u_local[0], 0.5f * cg.u_local[1], 0.5f * cg.u_local[2]));
        inv_h2 = 4.0f * cg.inv_len2;
    }
    out_mid_R = make_float4(mid_w.x, mid_w.y, mid_w.z, cg.radius);
    out_h_il2 = make_float4(h_w.x,   h_w.y,   h_w.z,   inv_h2);
}

// Cold depth-layer adjoint fallback kept __noinline__
__device__ __noinline__ void cap_reverse_adjoint_layers_cold(
    const CapsuleBodyTree& tree,
    const float4* s_xpos,
    const float4* s_axis_w,
    float4*       s_F,
    float4*       s_TauO,
    float* __restrict__ dq_row,
    int           lane
) {
    const int n_layers = tree.num_layers;
    for (int L = n_layers - 1; L >= 1; --L) {
        const int off = tree.layer_offsets[L];
        const int cnt = tree.layer_offsets[L + 1] - off;
        for (int k = lane; k < cnt; k += 32) {
            const int b = tree.layer_bodies[off + k];
            float4 fb = s_F[b];
            float4 tb = s_TauO[b];
            const int cs = tree.child_start[b];
            const int cc = tree.child_count[b];
            for (int ci = 0; ci < cc; ++ci) {
                const int ch = tree.children[cs + ci];
                const float4 fc = s_F[ch];
                const float4 tc = s_TauO[ch];
                fb.x += fc.x; fb.y += fc.y; fb.z += fc.z;
                tb.x += tc.x; tb.y += tc.y; tb.z += tc.z;
            }
            s_F[b] = fb;
            s_TauO[b] = tb;
            const int dof = tree.joint_dof[b];
            if (dof >= 0) {
                const float4 xb = s_xpos[b];
                const float4 aw = s_axis_w[b];
                const float3 tau_j = v3_sub(
                    make_float3(tb.x, tb.y, tb.z),
                    v3_cross(make_float3(xb.x, xb.y, xb.z), make_float3(fb.x, fb.y, fb.z))
                );
                dq_row[dof] = v3_dot(make_float3(aw.x, aw.y, aw.z), tau_j);
            }
        }
        cap_syncwarp();
    }
}

// Staged register-chain reverse-tree adjoint (ONLY 1 __syncwarp() for G1!)
__device__ __forceinline__ void cap_reverse_adjoint_full_warp(
    const CapsuleBodyTree& tree,
    const float4* s_xpos,
    const float4* s_axis_w,
    float4*       s_F,
    float4*       s_TauO,
    float* __restrict__ dq_row,
    int           lane
) {
    const int nd = tree.num_dofs;
    for (int d = lane; d < nd; d += 32) {
        dq_row[d] = 0.0f;
    }

    const int n_stages = tree.num_adj_stages;
    if (n_stages > 0) {
        for (int st = 0; st < n_stages; ++st) {
            const int s_beg = tree.adj_stage_off[st];
            const int s_cnt = tree.adj_stage_off[st + 1] - s_beg;
            if (lane < s_cnt) {
                const int seg_id = s_beg + lane;
                const int b_beg = tree.adj_seg_off[seg_id];
                const int b_end = tree.adj_seg_off[seg_id + 1];

                const int b0 = (int)tree.adj_seg_bodies[b_beg];
                float4 fb = s_F[b0];
                float4 tb = s_TauO[b0];
                const int cs0 = tree.child_start[b0];
                const int cc0 = tree.child_count[b0];
                for (int ci = 0; ci < cc0; ++ci) {
                    const int ch = tree.children[cs0 + ci];
                    const float4 fc = s_F[ch];
                    const float4 tc = s_TauO[ch];
                    fb.x += fc.x; fb.y += fc.y; fb.z += fc.z;
                    tb.x += tc.x; tb.y += tc.y; tb.z += tc.z;
                }
                {
                    const int dof = tree.joint_dof[b0];
                    if (dof >= 0) {
                        const float4 xb = s_xpos[b0];
                        const float4 aw = s_axis_w[b0];
                        const float3 tau_j = v3_sub(
                            make_float3(tb.x, tb.y, tb.z),
                            v3_cross(make_float3(xb.x, xb.y, xb.z), make_float3(fb.x, fb.y, fb.z))
                        );
                        dq_row[dof] = v3_dot(make_float3(aw.x, aw.y, aw.z), tau_j);
                    }
                }

                int b_top = b0;
                for (int idx = b_beg + 1; idx < b_end; ++idx) {
                    const int b = (int)tree.adj_seg_bodies[idx];
                    b_top = b;
                    const float4 f_own = s_F[b];
                    const float4 t_own = s_TauO[b];
                    fb.x += f_own.x; fb.y += f_own.y; fb.z += f_own.z;
                    tb.x += t_own.x; tb.y += t_own.y; tb.z += t_own.z;
                    const int dof = tree.joint_dof[b];
                    if (dof >= 0) {
                        const float4 xb = s_xpos[b];
                        const float4 aw = s_axis_w[b];
                        const float3 tau_j = v3_sub(
                            make_float3(tb.x, tb.y, tb.z),
                            v3_cross(make_float3(xb.x, xb.y, xb.z), make_float3(fb.x, fb.y, fb.z))
                        );
                        dq_row[dof] = v3_dot(make_float3(aw.x, aw.y, aw.z), tau_j);
                    }
                }
                if (st + 1 < n_stages) {
                    s_F[b_top]    = fb;
                    s_TauO[b_top] = tb;
                }
            }
            if (st + 1 < n_stages) cap_syncwarp();
        }
    } else {
        cap_reverse_adjoint_layers_cold(tree, s_xpos, s_axis_w, s_F, s_TauO, dq_row, lane);
    }
}

// Parallel pre-multiplied leg-only FK (IN-PLACE in s_xquat since leg chains are disjoint!)
__device__ __forceinline__ void cap_fk_leg_warp(
    const CapsuleBodyTree& tree,
    const float* s_q,
    float4* s_xpos,
    float4* s_xquat,
    float4* s_axis_w,
    int     lane
) {
    const int n_lch = tree.num_leg_chains;
    const int n_lb  = tree.leg_body_count;

    // Stage 1: ALL leg bodies pre-multiply local_quat * joint_quat IN PARALLEL!
    for (int k = lane; k < n_lb; k += 32) {
        const int b = tree.leg_layer_bodies[k];
        if (b == 0) {
            s_xpos[0]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_xquat[0]  = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
            s_axis_w[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            const float4 lq4 = *reinterpret_cast<const float4*>(tree.nodes[b].local_quat);
            const int dof = tree.joint_dof[b];
            float4 qlj = lq4;
            if (dof >= 0) {
                float sv, cv;
                __sincosf(0.5f * s_q[dof], &sv, &cv);
                const float4 ax4 = *reinterpret_cast<const float4*>(tree.nodes[b].joint_axis);
                qlj = q4_mul(lq4, make_float4(ax4.x * sv, ax4.y * sv, ax4.z * sv, cv));
            }
            // Disjoint leg chains: store qlj directly in s_xquat[b] (zero extra SMEM!)
            s_xquat[b] = qlj;
        }
    }
    cap_syncwarp();

    // Stage 2: Disjoint leg register chains (0 barriers inside chain!)
    if (n_lch > 0) {
        if (lane < n_lch) {
            const int c_beg = tree.leg_chain_off[lane];
            const int c_end = tree.leg_chain_off[lane + 1];
            float3 xp = make_float3(0.0f, 0.0f, 0.0f);
            float4 qp = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
            for (int idx = c_beg; idx < c_end; ++idx) {
                const int b = (int)tree.leg_chain_bodies[idx];
                const float4 lp4 = *reinterpret_cast<const float4*>(tree.nodes[b].local_pos);
                xp = v3_add(xp, q4_rot(qp, make_float3(lp4.x, lp4.y, lp4.z)));
                qp = q4_mul(qp, s_xquat[b]);
                s_xpos[b]  = make_float4(xp.x, xp.y, xp.z, 0.0f);
                s_xquat[b] = qp;
            }
        }
        cap_syncwarp();
    } else {
        const int n_layers = tree.leg_num_layers;
        for (int L = 1; L < n_layers; ++L) {
            const int off = tree.leg_layer_offsets[L];
            const int cnt = tree.leg_layer_offsets[L + 1] - off;
            for (int k = lane; k < cnt; k += 32) {
                const int b = tree.leg_layer_bodies[off + k];
                const int p = tree.parent[b];
                const float4 xp4 = s_xpos[p];
                const float4 qp  = s_xquat[p];
                const float4 lp4 = *reinterpret_cast<const float4*>(tree.nodes[b].local_pos);
                const float3 xb  = v3_add(make_float3(xp4.x, xp4.y, xp4.z), q4_rot(qp, make_float3(lp4.x, lp4.y, lp4.z)));
                const float4 qb  = q4_mul(qp, s_xquat[b]);
                s_xpos[b]  = make_float4(xb.x, xb.y, xb.z, 0.0f);
                s_xquat[b] = qb;
            }
            cap_syncwarp();
        }
    }

    // Stage 3: All leg world axes in parallel (1 single warp step!)
    for (int k = lane; k < n_lb; k += 32) {
        const int b = tree.leg_layer_bodies[k];
        if (b > 0) {
            const float4 ax4 = *reinterpret_cast<const float4*>(tree.nodes[b].joint_axis);
            const float3 aw = q4_rot(s_xquat[b], make_float3(ax4.x, ax4.y, ax4.z));
            s_axis_w[b] = make_float4(aw.x, aw.y, aw.z, 0.0f);
        }
    }
    cap_syncwarp();
}

// Zero-barrier leg-only register-chain reverse-tree adjoint!
__device__ __forceinline__ void cap_reverse_adjoint_leg_warp(
    const CapsuleBodyTree& tree,
    const float4* s_xpos,
    const float4* s_axis_w,
    float4*       s_F,
    float4*       s_TauO,
    float*        s_dg,
    int           lane
) {
    const int n_lch = tree.num_leg_chains;
    if (n_lch > 0) {
        if (lane < n_lch) {
            const int c_beg = tree.leg_chain_off[lane];
            const int c_end = tree.leg_chain_off[lane + 1];
            float3 fb = make_float3(0.0f, 0.0f, 0.0f);
            float3 tb = make_float3(0.0f, 0.0f, 0.0f);
            for (int idx = c_end - 1; idx >= c_beg; --idx) {
                const int b = (int)tree.leg_chain_bodies[idx];
                const float4 fo = s_F[b];
                const float4 to = s_TauO[b];
                fb.x += fo.x; fb.y += fo.y; fb.z += fo.z;
                tb.x += to.x; tb.y += to.y; tb.z += to.z;
                const int dof = tree.joint_dof[b];
                if (dof >= 0) {
                    const float4 xb = s_xpos[b];
                    const float4 aw = s_axis_w[b];
                    const float3 tau_j = v3_sub(tb, v3_cross(make_float3(xb.x, xb.y, xb.z), fb));
                    s_dg[dof] = v3_dot(make_float3(aw.x, aw.y, aw.z), tau_j);
                }
            }
        }
        cap_syncwarp();
    } else {
        const int n_ld = tree.leg_dof_count;
        for (int k = lane; k < n_ld; k += 32) s_dg[tree.leg_dofs[k]] = 0.0f;
        const int n_layers = tree.leg_num_layers;
        for (int L = n_layers - 1; L >= 1; --L) {
            const int off = tree.leg_layer_offsets[L];
            const int cnt = tree.leg_layer_offsets[L + 1] - off;
            for (int k = lane; k < cnt; k += 32) {
                const int b = tree.leg_layer_bodies[off + k];
                float4 fb = s_F[b], tb = s_TauO[b];
                const int cs = tree.leg_child_start[b], cc = tree.leg_child_count[b];
                for (int ci = 0; ci < cc; ++ci) {
                    const int ch = tree.leg_children[cs + ci];
                    const float4 fc = s_F[ch], tc = s_TauO[ch];
                    fb.x += fc.x; fb.y += fc.y; fb.z += fc.z;
                    tb.x += tc.x; tb.y += tc.y; tb.z += tc.z;
                }
                s_F[b] = fb; s_TauO[b] = tb;
                const int dof = tree.joint_dof[b];
                if (dof >= 0) {
                    const float4 xb = s_xpos[b], aw = s_axis_w[b];
                    const float3 tau_j = v3_sub(make_float3(tb.x, tb.y, tb.z), v3_cross(make_float3(xb.x, xb.y, xb.z), make_float3(fb.x, fb.y, fb.z)));
                    s_dg[dof] = v3_dot(make_float3(aw.x, aw.y, aw.z), tau_j);
                }
            }
            cap_syncwarp();
        }
    }
}

// ============================================================================
// Dynamic SMEM Slice Helper (per warp — NO sin_buf / cos_buf needed!)
// ============================================================================

struct WarpSmemQ {
    float4* xpos;      // nb_pad
    float4* axis_w;    // nb_pad
    float4* mid_R;     // nc_pad (.xyz = midpoint, .w = half_len + radius)
    float4* h_il2;     // nc_pad (.xyz = half_vec, .w = inv(||half_vec||^2))
    float4* scratchA;  // nb_pad (xquat -> ref_xquat -> F)
    float4* scratchB;  // nb_pad (qlocj_q -> ref_xpos -> TauO)
    float4* scratchC;  // nb_pad (qlocj_ref; allocated ONLY when need_ref_smem != 0!)
};

__host__ __device__ __forceinline__ size_t smem_bytes_per_warp_q(int nb_pad, int nc_pad, bool need_ref_smem) {
    return (size_t)((need_ref_smem ? 5 : 4) * nb_pad + 2 * nc_pad) * sizeof(float4);
}

__device__ __forceinline__ WarpSmemQ slice_warp_smem_q(char* base, int warp_id, int nb_pad, int nc_pad, bool need_ref_smem) {
    char* p = base + (size_t)warp_id * smem_bytes_per_warp_q(nb_pad, nc_pad, need_ref_smem);
    WarpSmemQ w;
    w.xpos     = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.axis_w   = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.mid_R    = (float4*)p; p += (size_t)nc_pad * sizeof(float4);
    w.h_il2    = (float4*)p; p += (size_t)nc_pad * sizeof(float4);
    w.scratchA = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.scratchB = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.scratchC = need_ref_smem ? (float4*)p : nullptr;
    return w;
}

// ============================================================================
// KERNEL 1: Joint-space Forward + Exact Analytical Reverse-Tree VJP
// ============================================================================

template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
k_capsule_sc_q_fwd_bwd(
    const CapsuleSCModel* __restrict__ model,
    int             batch_size,
    int             nb_pad,
    int             nc_pad,
    int             need_ref_smem,
    const float*    __restrict__ q,
    int             q_stride,
    int             q_offset,
    const float*    __restrict__ q_ref,
    int             qr_stride,
    int             qr_offset,
    const int32_t*  __restrict__ qr_idx_i32,
    CapsuleSCConfig cfg,
    float*          __restrict__ out_cost,
    float*          __restrict__ out_dq
) {
    extern __shared__ char smem_raw[];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= batch_size) return;

    const CapsuleBodyTree& tree = model->tree;
    const int nb = tree.num_bodies;
    const int nd = tree.num_dofs;
    const int nc = model->num_capsules;
    const int n_leg_pairs = model->num_leg_pairs;
    const int n_pairs     = model->num_pairs;

    const bool need_ref = (need_ref_smem != 0);
    WarpSmemQ s = slice_warp_smem_q(smem_raw, warp_id, nb_pad, nc_pad, need_ref);

    const float* q_row = q + (size_t)row * (size_t)q_stride + q_offset;
    const bool need_grad = (out_dq != nullptr);
    bool axis_w_ready = false;

    // 1. Parallel pre-multiplied register-chain pelvis-frame FK for q (s.axis_w computed lazily!)
    cap_fk_full_warp(tree, q_row, s.scratchB, s.xpos, s.scratchA, lane);
    cap_transform_capsules_warp(model->capsules, nc, s.xpos, s.scratchA, s.mid_R, s.h_il2, lane);

    // 2. LegClearance evaluation with exact warp-level bounding-sphere cull
    float c_leg = 0.0f;
    float g_leg = 1e9f;
    float u_leg_c = 0.0f;
    float my_leg_min = 1e9f;
    float my_leg_min2 = 1e9f;
    int   my_leg_min_p = -1;
    bool  leg_active = false;
    const float leg_scale = cfg.leg_weight * cfg.max_step_reward;
    const float inv_leg_m = (cfg.leg_margin > 0.0f) ? cap_rcp_nr(cfg.leg_margin) : 0.0f;

    if (cfg.leg_weight > 0.0f && n_leg_pairs > 0) {
        const float leg_pad = cfg.leg_margin + 1e-4f;
        for (int p_base = 0; p_base < n_leg_pairs; p_base += 32) {
            const int p = p_base + lane;
            bool maybe = false;
            float3 w = make_float3(0.0f, 0.0f, 0.0f);
            CapsulePair cp;
            if (p < n_leg_pairs) {
                cp = model->pairs[p];
                const float4 ma = s.mid_R[cp.cap_a];
                const float4 mb = s.mid_R[cp.cap_b];
                w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                const float br = ma.w + mb.w + leg_pad;
                maybe = (v3_dot(w, w) < br * br);
            }
            if (__any_sync(CAP_FULL_MASK, maybe)) {
                if (maybe) {
                    const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                    const float r_lim = cp.r_sum + cfg.leg_margin;
                    if (d2 < r_lim * r_lim) {
                        const float d = cap_dist_from_d2(d2, cp.r_sum);
                        if (d < my_leg_min) {
                            my_leg_min2 = my_leg_min;
                            my_leg_min  = d;
                            my_leg_min_p = p;
                        } else if (d < my_leg_min2) {
                            my_leg_min2 = d;
                        }
                    }
                }
            }
        }
        g_leg = cap_warp_min(my_leg_min);
        const float u_leg = (cfg.leg_margin - g_leg) * inv_leg_m;
        u_leg_c = fminf(fmaxf(u_leg, 0.0f), cfg.cap_clamp);
        c_leg = leg_scale * (cfg.quad_barrier ? (u_leg_c * u_leg_c) : u_leg_c);
        leg_active = (u_leg > 0.0f) && (u_leg < cfg.cap_clamp);
    }

    // 3. BodyAdmissibility evaluation with exact warp-level bounding-sphere cull + q_ref short-circuit
    float c_body = 0.0f;
    float s_body_c = 0.0f;
    bool body_grad_active = false;
    uint64_t viol_mask = 0ULL;
    const int p_start = cfg.skip_leg_pairs ? n_leg_pairs : 0;
    const float body_scale = cfg.body_weight * cfg.max_step_reward;
    const float inv_body_m = (cfg.body_margin > 0.0f) ? cap_rcp_nr(cfg.body_margin) : 0.0f;

    if (cfg.body_weight > 0.0f && p_start < n_pairs) {
        const float body_pad = cfg.body_margin + 1e-4f;
        if (!need_ref) {
            const float target = cfg.body_margin;
            float my_viol = 0.0f;
            int iter = 0;
            for (int p_base = p_start; p_base < n_pairs; p_base += 32, ++iter) {
                const int p = p_base + lane;
                bool maybe = false;
                float3 w = make_float3(0.0f, 0.0f, 0.0f);
                CapsulePair cp;
                if (p < n_pairs) {
                    cp = model->pairs[p];
                    const float4 ma = s.mid_R[cp.cap_a];
                    const float4 mb = s.mid_R[cp.cap_b];
                    w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                    const float br = ma.w + mb.w + body_pad;
                    maybe = (v3_dot(w, w) < br * br);
                }
                if (__any_sync(CAP_FULL_MASK, maybe)) {
                    if (maybe) {
                        const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                        const float r_lim = cp.r_sum + target;
                        if (d2 < r_lim * r_lim) {
                            const float d = cap_dist_from_d2(d2, cp.r_sum);
                            if (d < target) {
                                my_viol += (target - d) * inv_body_m;
                                viol_mask |= (1ULL << iter);
                            }
                        }
                    }
                }
            }
            const float s_body = cap_warp_sum(my_viol);
            s_body_c = fminf(s_body, cfg.cap_clamp);
            c_body = body_scale * (cfg.quad_barrier ? (s_body_c * s_body_c) : s_body_c);
            body_grad_active = (s_body > 0.0f) && (s_body < cfg.cap_clamp);
        } else {
            uint64_t cand_mask = 0ULL;
            int iter = 0;
            for (int p_base = p_start; p_base < n_pairs; p_base += 32, ++iter) {
                const int p = p_base + lane;
                bool maybe = false;
                float3 w = make_float3(0.0f, 0.0f, 0.0f);
                CapsulePair cp;
                if (p < n_pairs) {
                    cp = model->pairs[p];
                    const float4 ma = s.mid_R[cp.cap_a];
                    const float4 mb = s.mid_R[cp.cap_b];
                    w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                    const float br = ma.w + mb.w + body_pad;
                    maybe = (v3_dot(w, w) < br * br);
                }
                if (__any_sync(CAP_FULL_MASK, maybe)) {
                    if (maybe) {
                        const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                        const float r_lim = cp.r_sum + cfg.body_margin;
                        if (d2 < r_lim * r_lim) {
                            cand_mask |= (1ULL << iter);
                        }
                    }
                }
            }
            if (__any_sync(CAP_FULL_MASK, cand_mask != 0ULL)) {
                if (need_grad) {
                    cap_compute_axis_w_warp(tree, s.scratchA, s.axis_w, lane);
                    axis_w_ready = true;
                }
                const size_t r_row = (qr_idx_i32 != nullptr) ? (size_t)qr_idx_i32[row] : (size_t)row;
                const float* q_ref_row = q_ref + r_row * (size_t)qr_stride + qr_offset;
                cap_fk_full_warp(tree, q_ref_row, s.scratchC, s.scratchB, s.scratchA, lane);

                float my_viol = 0.0f;
                uint64_t cm = cand_mask;
                while (cm != 0ULL) {
                    const int bit = __ffsll((long long)cm) - 1;
                    cm &= (cm - 1ULL);
                    const int p = p_start + lane + (bit << 5);
                    const CapsulePair cp = model->pairs[p];
                    const float4 ma = s.mid_R[cp.cap_a];
                    const float4 mb = s.mid_R[cp.cap_b];
                    const float3 wq = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                    const float d_q = cap_dist_from_d2(
                        cap_seg_seg_dist2_w(wq, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]),
                        cp.r_sum
                    );
                    float4 rma, rha, rmb, rhb;
                    cap_transform_one(model->capsules[cp.cap_a], s.scratchB, s.scratchA, rma, rha);
                    cap_transform_one(model->capsules[cp.cap_b], s.scratchB, s.scratchA, rmb, rhb);
                    const float3 wr = make_float3(rma.x - rmb.x, rma.y - rmb.y, rma.z - rmb.z);
                    const float d_ref = cap_dist_from_d2(cap_seg_seg_dist2_w(wr, rha, rhb), cp.r_sum);
                    const float target = fminf(fmaxf(d_ref, cfg.body_floor), cfg.body_margin);
                    if (d_q < target) {
                        my_viol += (target - d_q) * inv_body_m;
                        viol_mask |= (1ULL << bit);
                    }
                }
                const float s_body = cap_warp_sum(my_viol);
                s_body_c = fminf(s_body, cfg.cap_clamp);
                c_body = body_scale * (cfg.quad_barrier ? (s_body_c * s_body_c) : s_body_c);
                body_grad_active = (s_body > 0.0f) && (s_body < cfg.cap_clamp);
            }
        }
    }

    if (lane == 0) {
        out_cost[row] = c_leg + c_body;
    }

    if (!need_grad) return;

    float* dq_row = out_dq + (size_t)row * nd;
    if (!leg_active && !body_grad_active) {
        for (int d = lane; d < nd; d += 32) {
            dq_row[d] = 0.0f;
        }
        return;
    }

    if (!axis_w_ready) {
        cap_compute_axis_w_warp(tree, s.scratchA, s.axis_w, lane);
    }

    float4* s_F    = s.scratchA;
    float4* s_TauO = s.scratchB;
    for (int b = lane; b < nb; b += 32) {
        s_F[b]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_TauO[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    cap_syncwarp();

    if (leg_active) {
        const float g_d_leg = -(leg_scale * inv_leg_m) * (cfg.quad_barrier ? (2.0f * u_leg_c) : 1.0f);
        cap_accum_leg_min_wrenches(
            model, s.mid_R, s.h_il2, n_leg_pairs,
            g_leg, my_leg_min, my_leg_min2, my_leg_min_p,
            g_d_leg, false, s_F, s_TauO, lane
        );
    }

    if (body_grad_active) {
        const float g_d_body = -(body_scale * inv_body_m) * (cfg.quad_barrier ? (2.0f * s_body_c) : 1.0f);
        uint64_t vm = viol_mask;
        while (vm != 0ULL) {
            const int bit = __ffsll((long long)vm) - 1;
            vm &= (vm - 1ULL);
            const int p = p_start + lane + (bit << 5);
            const CapsulePair cp = model->pairs[p];
            const CapClosestResult r = cap_seg_seg_eval(
                s.mid_R[cp.cap_a], s.h_il2[cp.cap_a],
                s.mid_R[cp.cap_b], s.h_il2[cp.cap_b],
                cp.r_sum
            );
            cap_accum_pair_wrench(
                model->capsules[cp.cap_a].body_idx,
                model->capsules[cp.cap_b].body_idx,
                s.mid_R[cp.cap_a], s.h_il2[cp.cap_a],
                s.mid_R[cp.cap_b], s.h_il2[cp.cap_b],
                r, g_d_body, make_float3(0.0f, 0.0f, 0.0f),
                s_F, s_TauO
            );
        }
    }
    cap_syncwarp();

    cap_reverse_adjoint_full_warp(tree, s.xpos, s.axis_w, s_F, s_TauO, dq_row, lane);

    // Optional inward soft-joint-limit gradient projection (C^1 smoothstep over 0.03 rad inner buffer):
    // Descent moves in -dq, so attenuate dq < 0 near/above soft_hi and dq > 0 near/below soft_lo.
    if (cfg.project_soft_limits != 0) {
        cap_syncwarp();
        const float ratio = (cfg.soft_limit_ratio > 0.0f) ? cfg.soft_limit_ratio : 0.90f;
        constexpr float inv_buf = 1.0f / 0.03f;
        for (int d = lane; d < nd; d += 32) {
            const float g = dq_row[d];
            if (g != 0.0f) {
                const float lo = tree.joint_lo[d];
                const float hi = tree.joint_hi[d];
                const float mid = 0.5f * (lo + hi);
                const float half = 0.5f * (hi - lo) * ratio;
                const float soft_lo = mid - half;
                const float soft_hi = mid + half;
                const float qj = q_row[d];
                const float dist_in = (g < 0.0f) ? (soft_hi - qj) : (qj - soft_lo);
                const float t = fminf(fmaxf(dist_in * inv_buf, 0.0f), 1.0f);
                dq_row[d] = (t > 0.0f) ? (g * (t * t * fmaf(-2.0f, t, 3.0f))) : 0.0f;
            }
        }
    }
}

// ============================================================================
// KERNEL 2: Precomputed Body-Pose Forward + Exact Analytical (gxpos, gxquat) VJP
// ============================================================================

struct WarpSmemXpose {
    float4* xpos;      // nb_pad (.xyz = xpos, .w = inv_qnorm)
    float4* xquat;     // nb_pad (normalized xyzw)
    float4* mid_R;     // nc_pad
    float4* h_il2;     // nc_pad
    float4* F;         // nb_pad
    float4* TauO;      // nb_pad
};

__host__ __device__ __forceinline__ size_t smem_bytes_per_warp_xpose(int nb_pad, int nc_pad) {
    return (size_t)(4 * nb_pad + 2 * nc_pad) * sizeof(float4);
}

__device__ __forceinline__ WarpSmemXpose slice_warp_smem_xpose(char* base, int warp_id, int nb_pad, int nc_pad) {
    char* p = base + (size_t)warp_id * smem_bytes_per_warp_xpose(nb_pad, nc_pad);
    WarpSmemXpose w;
    w.xpos  = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.xquat = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.mid_R = (float4*)p; p += (size_t)nc_pad * sizeof(float4);
    w.h_il2 = (float4*)p; p += (size_t)nc_pad * sizeof(float4);
    w.F     = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.TauO  = (float4*)p;
    return w;
}

__device__ __forceinline__ float4 load_and_norm_quat(const float* src, int xquat_wxyz, float& inv_norm_out) {
    float x, y, z, w;
    if (xquat_wxyz) {
        w = src[0]; x = src[1]; y = src[2]; z = src[3];
    } else {
        x = src[0]; y = src[1]; z = src[2]; w = src[3];
    }
    const float n2 = fmaf(x, x, fmaf(y, y, fmaf(z, z, w * w)));
    const float inv_n = cap_rsqrt_nr(fmaxf(n2, 1e-24f));
    inv_norm_out = inv_n;
    return make_float4(x * inv_n, y * inv_n, z * inv_n, w * inv_n);
}

template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
k_capsule_sc_xpose_fwd_bwd(
    const CapsuleSCModel* __restrict__ model,
    int             batch_size,
    int             nb_pad,
    int             nc_pad,
    int             body_stride,
    int             body_offset,
    int             xquat_wxyz,
    const float*    __restrict__ xpos,
    const float*    __restrict__ xquat,
    const float*    __restrict__ ref_xpos,
    const float*    __restrict__ ref_xquat,
    CapsuleSCConfig cfg,
    float*          __restrict__ out_cost,
    float*          __restrict__ out_gxpos,
    float*          __restrict__ out_gxquat
) {
    extern __shared__ char smem_raw[];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= batch_size) return;

    const int nb = model->tree.num_bodies;
    const int nc = model->num_capsules;
    const int n_leg_pairs = model->num_leg_pairs;
    const int n_pairs     = model->num_pairs;

    WarpSmemXpose s = slice_warp_smem_xpose(smem_raw, warp_id, nb_pad, nc_pad);

    const float* xp_row = xpos  + (size_t)row * body_stride * 3;
    const float* xq_row = xquat + (size_t)row * body_stride * 4;

    for (int b = lane; b < nb; b += 32) {
        const int idx = body_offset + b;
        float inv_n = 1.0f;
        const float4 qh = load_and_norm_quat(xq_row + idx * 4, xquat_wxyz, inv_n);
        s.xpos[b]  = make_float4(xp_row[idx * 3 + 0], xp_row[idx * 3 + 1], xp_row[idx * 3 + 2], inv_n);
        s.xquat[b] = qh;
    }
    cap_syncwarp();

    cap_transform_capsules_warp(model->capsules, nc, s.xpos, s.xquat, s.mid_R, s.h_il2, lane);

    float c_leg = 0.0f;
    float g_leg = 1e9f;
    float u_leg_c = 0.0f;
    float my_leg_min = 1e9f;
    float my_leg_min2 = 1e9f;
    int   my_leg_min_p = -1;
    bool  leg_active = false;
    const float leg_scale = cfg.leg_weight * cfg.max_step_reward;
    const float inv_leg_m = (cfg.leg_margin > 0.0f) ? cap_rcp_nr(cfg.leg_margin) : 0.0f;

    if (cfg.leg_weight > 0.0f && n_leg_pairs > 0) {
        const float leg_pad = cfg.leg_margin + 1e-4f;
        for (int p_base = 0; p_base < n_leg_pairs; p_base += 32) {
            const int p = p_base + lane;
            bool maybe = false;
            float3 w = make_float3(0.0f, 0.0f, 0.0f);
            CapsulePair cp;
            if (p < n_leg_pairs) {
                cp = model->pairs[p];
                const float4 ma = s.mid_R[cp.cap_a];
                const float4 mb = s.mid_R[cp.cap_b];
                w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                const float br = ma.w + mb.w + leg_pad;
                maybe = (v3_dot(w, w) < br * br);
            }
            if (__any_sync(CAP_FULL_MASK, maybe)) {
                if (maybe) {
                    const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                    const float r_lim = cp.r_sum + cfg.leg_margin;
                    if (d2 < r_lim * r_lim) {
                        const float d = cap_dist_from_d2(d2, cp.r_sum);
                        if (d < my_leg_min) {
                            my_leg_min2 = my_leg_min;
                            my_leg_min  = d;
                            my_leg_min_p = p;
                        } else if (d < my_leg_min2) {
                            my_leg_min2 = d;
                        }
                    }
                }
            }
        }
        g_leg = cap_warp_min(my_leg_min);
        const float u_leg = (cfg.leg_margin - g_leg) * inv_leg_m;
        u_leg_c = fminf(fmaxf(u_leg, 0.0f), cfg.cap_clamp);
        c_leg = leg_scale * (cfg.quad_barrier ? (u_leg_c * u_leg_c) : u_leg_c);
        leg_active = (u_leg > 0.0f) && (u_leg < cfg.cap_clamp);
    }

    float c_body = 0.0f;
    float s_body_c = 0.0f;
    bool body_grad_active = false;
    uint64_t viol_mask = 0ULL;
    const int p_start = cfg.skip_leg_pairs ? n_leg_pairs : 0;
    const float body_scale = cfg.body_weight * cfg.max_step_reward;
    const float inv_body_m = (cfg.body_margin > 0.0f) ? cap_rcp_nr(cfg.body_margin) : 0.0f;

    if (cfg.body_weight > 0.0f && p_start < n_pairs) {
        const float body_pad = cfg.body_margin + 1e-4f;
        const bool need_ref = (ref_xpos != nullptr) && (ref_xquat != nullptr) && (cfg.body_floor < cfg.body_margin);
        if (!need_ref) {
            const float target = cfg.body_margin;
            float my_viol = 0.0f;
            int iter = 0;
            for (int p_base = p_start; p_base < n_pairs; p_base += 32, ++iter) {
                const int p = p_base + lane;
                bool maybe = false;
                float3 w = make_float3(0.0f, 0.0f, 0.0f);
                CapsulePair cp;
                if (p < n_pairs) {
                    cp = model->pairs[p];
                    const float4 ma = s.mid_R[cp.cap_a];
                    const float4 mb = s.mid_R[cp.cap_b];
                    w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                    const float br = ma.w + mb.w + body_pad;
                    maybe = (v3_dot(w, w) < br * br);
                }
                if (__any_sync(CAP_FULL_MASK, maybe)) {
                    if (maybe) {
                        const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                        const float r_lim = cp.r_sum + target;
                        if (d2 < r_lim * r_lim) {
                            const float d = cap_dist_from_d2(d2, cp.r_sum);
                            if (d < target) {
                                my_viol += (target - d) * inv_body_m;
                                viol_mask |= (1ULL << iter);
                            }
                        }
                    }
                }
            }
            const float s_body = cap_warp_sum(my_viol);
            s_body_c = fminf(s_body, cfg.cap_clamp);
            c_body = body_scale * (cfg.quad_barrier ? (s_body_c * s_body_c) : s_body_c);
            body_grad_active = (s_body > 0.0f) && (s_body < cfg.cap_clamp);
        } else {
            uint64_t cand_mask = 0ULL;
            int iter = 0;
            for (int p_base = p_start; p_base < n_pairs; p_base += 32, ++iter) {
                const int p = p_base + lane;
                bool maybe = false;
                float3 w = make_float3(0.0f, 0.0f, 0.0f);
                CapsulePair cp;
                if (p < n_pairs) {
                    cp = model->pairs[p];
                    const float4 ma = s.mid_R[cp.cap_a];
                    const float4 mb = s.mid_R[cp.cap_b];
                    w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                    const float br = ma.w + mb.w + body_pad;
                    maybe = (v3_dot(w, w) < br * br);
                }
                if (__any_sync(CAP_FULL_MASK, maybe)) {
                    if (maybe) {
                        const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                        const float r_lim = cp.r_sum + cfg.body_margin;
                        if (d2 < r_lim * r_lim) {
                            cand_mask |= (1ULL << iter);
                        }
                    }
                }
            }
            if (__any_sync(CAP_FULL_MASK, cand_mask != 0ULL)) {
                const float* rxp_row = ref_xpos  + (size_t)row * body_stride * 3;
                const float* rxq_row = ref_xquat + (size_t)row * body_stride * 4;
                for (int b = lane; b < nb; b += 32) {
                    const int idx = body_offset + b;
                    float dummy_inv = 1.0f;
                    s.F[b]    = make_float4(rxp_row[idx * 3 + 0], rxp_row[idx * 3 + 1], rxp_row[idx * 3 + 2], 0.0f);
                    s.TauO[b] = load_and_norm_quat(rxq_row + idx * 4, xquat_wxyz, dummy_inv);
                }
                cap_syncwarp();

                float my_viol = 0.0f;
                uint64_t cm = cand_mask;
                while (cm != 0ULL) {
                    const int bit = __ffsll((long long)cm) - 1;
                    cm &= (cm - 1ULL);
                    const int p = p_start + lane + (bit << 5);
                    const CapsulePair cp = model->pairs[p];
                    const float4 ma = s.mid_R[cp.cap_a];
                    const float4 mb = s.mid_R[cp.cap_b];
                    const float3 wq = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                    const float d_q = cap_dist_from_d2(
                        cap_seg_seg_dist2_w(wq, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]),
                        cp.r_sum
                    );
                    float4 rma, rha, rmb, rhb;
                    cap_transform_one(model->capsules[cp.cap_a], s.F, s.TauO, rma, rha);
                    cap_transform_one(model->capsules[cp.cap_b], s.F, s.TauO, rmb, rhb);
                    const float3 wr = make_float3(rma.x - rmb.x, rma.y - rmb.y, rma.z - rmb.z);
                    const float d_ref = cap_dist_from_d2(cap_seg_seg_dist2_w(wr, rha, rhb), cp.r_sum);
                    const float target = fminf(fmaxf(d_ref, cfg.body_floor), cfg.body_margin);
                    if (d_q < target) {
                        my_viol += (target - d_q) * inv_body_m;
                        viol_mask |= (1ULL << bit);
                    }
                }
                const float s_body = cap_warp_sum(my_viol);
                s_body_c = fminf(s_body, cfg.cap_clamp);
                c_body = body_scale * (cfg.quad_barrier ? (s_body_c * s_body_c) : s_body_c);
                body_grad_active = (s_body > 0.0f) && (s_body < cfg.cap_clamp);
            }
        }
    }

    if (lane == 0) {
        out_cost[row] = c_leg + c_body;
    }

    const bool need_grad = (out_gxpos != nullptr) || (out_gxquat != nullptr);
    if (!need_grad) return;

    float* gxp_row = out_gxpos  ? (out_gxpos  + (size_t)row * body_stride * 3) : nullptr;
    float* gxq_row = out_gxquat ? (out_gxquat + (size_t)row * body_stride * 4) : nullptr;

    if (!leg_active && !body_grad_active) {
        for (int i = lane; i < body_stride; i += 32) {
            if (gxp_row) { gxp_row[i * 3 + 0] = 0.0f; gxp_row[i * 3 + 1] = 0.0f; gxp_row[i * 3 + 2] = 0.0f; }
            if (gxq_row) { gxq_row[i * 4 + 0] = 0.0f; gxq_row[i * 4 + 1] = 0.0f; gxq_row[i * 4 + 2] = 0.0f; gxq_row[i * 4 + 3] = 0.0f; }
        }
        return;
    }

    for (int b = lane; b < nb; b += 32) {
        s.F[b]    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s.TauO[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    cap_syncwarp();

    if (leg_active) {
        const float g_d_leg = -(leg_scale * inv_leg_m) * (cfg.quad_barrier ? (2.0f * u_leg_c) : 1.0f);
        cap_accum_leg_min_wrenches(
            model, s.mid_R, s.h_il2, n_leg_pairs,
            g_leg, my_leg_min, my_leg_min2, my_leg_min_p,
            g_d_leg, false, s.F, s.TauO, lane
        );
    }

    if (body_grad_active) {
        const float g_d_body = -(body_scale * inv_body_m) * (cfg.quad_barrier ? (2.0f * s_body_c) : 1.0f);
        uint64_t vm = viol_mask;
        while (vm != 0ULL) {
            const int bit = __ffsll((long long)vm) - 1;
            vm &= (vm - 1ULL);
            const int p = p_start + lane + (bit << 5);
            const CapsulePair cp = model->pairs[p];
            const CapClosestResult r = cap_seg_seg_eval(
                s.mid_R[cp.cap_a], s.h_il2[cp.cap_a],
                s.mid_R[cp.cap_b], s.h_il2[cp.cap_b],
                cp.r_sum
            );
            cap_accum_pair_wrench(
                model->capsules[cp.cap_a].body_idx,
                model->capsules[cp.cap_b].body_idx,
                s.mid_R[cp.cap_a], s.h_il2[cp.cap_a],
                s.mid_R[cp.cap_b], s.h_il2[cp.cap_b],
                r, g_d_body, make_float3(0.0f, 0.0f, 0.0f),
                s.F, s.TauO
            );
        }
    }
    cap_syncwarp();

    for (int i = lane; i < body_stride; i += 32) {
        const int b = i - body_offset;
        if (b < 0 || b >= nb) {
            if (gxp_row) { gxp_row[i * 3 + 0] = 0.0f; gxp_row[i * 3 + 1] = 0.0f; gxp_row[i * 3 + 2] = 0.0f; }
            if (gxq_row) { gxq_row[i * 4 + 0] = 0.0f; gxq_row[i * 4 + 1] = 0.0f; gxq_row[i * 4 + 2] = 0.0f; gxq_row[i * 4 + 3] = 0.0f; }
        } else {
            const float4 fb = s.F[b];
            if (gxp_row) {
                gxp_row[i * 3 + 0] = fb.x;
                gxp_row[i * 3 + 1] = fb.y;
                gxp_row[i * 3 + 2] = fb.z;
            }
            if (gxq_row) {
                const float4 xb = s.xpos[b];
                const float4 qh = s.xquat[b];
                const float4 tb = s.TauO[b];
                const float3 tau = v3_sub(
                    make_float3(tb.x, tb.y, tb.z),
                    v3_cross(make_float3(xb.x, xb.y, xb.z), make_float3(fb.x, fb.y, fb.z))
                );
                const float sc = 2.0f * xb.w;
                const float gx = sc * ( tau.x * qh.w + tau.y * qh.z - tau.z * qh.y);
                const float gy = sc * (-tau.x * qh.z + tau.y * qh.w + tau.z * qh.x);
                const float gz = sc * ( tau.x * qh.y - tau.y * qh.x + tau.z * qh.w);
                const float gw = sc * (-tau.x * qh.x - tau.y * qh.y - tau.z * qh.z);
                if (xquat_wxyz) {
                    gxq_row[i * 4 + 0] = gw;
                    gxq_row[i * 4 + 1] = gx;
                    gxq_row[i * 4 + 2] = gy;
                    gxq_row[i * 4 + 3] = gz;
                } else {
                    gxq_row[i * 4 + 0] = gx;
                    gxq_row[i * 4 + 1] = gy;
                    gxq_row[i * 4 + 2] = gz;
                    gxq_row[i * 4 + 3] = gw;
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 3: P_init Fixed-Shape Gauss-Newton Leg Separation (0-Barrier Chains, 0 Spills!)
// ============================================================================

struct WarpSmemPinit {
    float4* xpos;      // nb_pad
    float4* axis_w;    // nb_pad
    float4* mid_R;     // nc_leg_pad
    float4* h_il2;     // nc_leg_pad
    float4* scratchA;  // nb_pad (xquat -> F)
    float4* scratchB;  // nb_pad (TauO)
    float*  q_buf;     // nd_pad
    float*  dg_buf;    // nd_pad
};

__host__ __device__ __forceinline__ size_t smem_bytes_per_warp_pinit(int nb_pad, int nc_leg_pad, int nd_pad) {
    return (size_t)(4 * nb_pad + 2 * nc_leg_pad) * sizeof(float4) + (size_t)(2 * nd_pad) * sizeof(float);
}

__device__ __forceinline__ WarpSmemPinit slice_warp_smem_pinit(char* base, int warp_id, int nb_pad, int nc_leg_pad, int nd_pad) {
    char* p = base + (size_t)warp_id * smem_bytes_per_warp_pinit(nb_pad, nc_leg_pad, nd_pad);
    WarpSmemPinit w;
    w.xpos     = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.axis_w   = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.mid_R    = (float4*)p; p += (size_t)nc_leg_pad * sizeof(float4);
    w.h_il2    = (float4*)p; p += (size_t)nc_leg_pad * sizeof(float4);
    w.scratchA = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.scratchB = (float4*)p; p += (size_t)nb_pad * sizeof(float4);
    w.q_buf    = (float*)p;  p += (size_t)nd_pad * sizeof(float);
    w.dg_buf   = (float*)p;
    return w;
}

template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
k_capsule_pinit_separate(
    const CapsuleSCModel* __restrict__ model,
    int            batch_size,
    int            nb_pad,
    int            nc_leg_pad,
    int            nd_pad,
    int            q_stride,
    int            q_offset,
    float*         __restrict__ q_global,
    const uint8_t* __restrict__ active_mask,
    float          gap,
    float          margin_eps,
    int            iters,
    uint8_t*       __restrict__ out_moved
) {
    extern __shared__ char smem_raw[];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= batch_size) return;

    if (active_mask != nullptr && active_mask[row] == 0u) {
        if (lane == 0 && out_moved != nullptr) out_moved[row] = 0u;
        return;
    }

    const CapsuleBodyTree& tree = model->tree;
    const int n_leg_caps  = model->num_leg_capsules;
    const int n_leg_pairs = model->num_leg_pairs;
    const int n_leg_dofs  = tree.leg_dof_count;
    const int nb          = tree.num_bodies;
    if (n_leg_pairs == 0 || n_leg_dofs == 0) {
        if (lane == 0 && out_moved != nullptr) out_moved[row] = 0u;
        return;
    }

    WarpSmemPinit s = slice_warp_smem_pinit(smem_raw, warp_id, nb_pad, nc_leg_pad, nd_pad);
    float* q_row = q_global + (size_t)row * q_stride + q_offset;

    for (int k = lane; k < n_leg_dofs; k += 32) {
        const int d = tree.leg_dofs[k];
        s.q_buf[d] = q_row[d];
    }
    cap_syncwarp();

    const float target_gap = gap + margin_eps;
    bool moved = false;

    for (int it = 0; it < iters; ++it) {
        cap_fk_leg_warp(tree, s.q_buf, s.xpos, s.scratchA, s.axis_w, lane);
        cap_transform_capsules_warp(model->capsules, n_leg_caps, s.xpos, s.scratchA, s.mid_R, s.h_il2, lane);

        float my_min = 1e9f;
        float my_min2 = 1e9f;
        int   my_min_p = -1;
        const float thresh = (it == 0) ? gap : target_gap;
        const float thresh_pad = thresh + 1e-4f;
        for (int p_base = 0; p_base < n_leg_pairs; p_base += 32) {
            const int p = p_base + lane;
            bool maybe = false;
            float3 w = make_float3(0.0f, 0.0f, 0.0f);
            CapsulePair cp;
            if (p < n_leg_pairs) {
                cp = model->pairs[p];
                const float4 ma = s.mid_R[cp.cap_a];
                const float4 mb = s.mid_R[cp.cap_b];
                w = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
                const float br = ma.w + mb.w + thresh_pad;
                maybe = (v3_dot(w, w) < br * br);
            }
            if (__any_sync(CAP_FULL_MASK, maybe)) {
                if (maybe) {
                    const float d2 = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
                    const float r_lim = cp.r_sum + thresh;
                    if (d2 < r_lim * r_lim) {
                        const float d = cap_dist_from_d2(d2, cp.r_sum);
                        if (d < my_min) {
                            my_min2 = my_min;
                            my_min  = d;
                            my_min_p = p;
                        } else if (d < my_min2) {
                            my_min2 = d;
                        }
                    }
                }
            }
        }
        const float g_cur = cap_warp_min(my_min);

        if (it == 0) {
            if (g_cur >= gap) {
                if (lane == 0 && out_moved != nullptr) out_moved[row] = 0u;
                return;
            }
            moved = true;
        }
        const float need = target_gap - g_cur;
        if (need <= 0.0f) break;

        for (int b = lane; b < nb; b += 32) {
            s.scratchA[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s.scratchB[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        cap_syncwarp();

        cap_accum_leg_min_wrenches(
            model, s.mid_R, s.h_il2, n_leg_pairs,
            g_cur, my_min, my_min2, my_min_p,
            1.0f, true, s.scratchA, s.scratchB, lane
        );
        cap_syncwarp();

        cap_reverse_adjoint_leg_warp(tree, s.xpos, s.axis_w, s.scratchA, s.scratchB, s.dg_buf, lane);

        float my_n2 = 0.0f;
        for (int k = lane; k < n_leg_dofs; k += 32) {
            const float g_k = s.dg_buf[tree.leg_dofs[k]];
            my_n2 += g_k * g_k;
        }
        const float n2 = cap_warp_sum(my_n2);
        const float alpha = need * cap_rcp_nr(fmaxf(n2, 1e-6f));

        for (int k = lane; k < n_leg_dofs; k += 32) {
            const int d = tree.leg_dofs[k];
            const float q_new = fmaf(alpha, s.dg_buf[d], s.q_buf[d]);
            s.q_buf[d] = fminf(fmaxf(q_new, tree.joint_lo[d]), tree.joint_hi[d]);
        }
        cap_syncwarp();
    }

    if (lane == 0 && out_moved != nullptr) out_moved[row] = moved ? 1u : 0u;
    if (moved) {
        for (int k = lane; k < n_leg_dofs; k += 32) {
            const int d = tree.leg_dofs[k];
            q_row[d] = s.q_buf[d];
        }
    }
}

// ============================================================================
// KERNEL 4 & 5: Diagnostic / Verification Kernels (Pair Dists & Leg Gap+Grad)
// ============================================================================

template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
k_capsule_sc_pair_dists(
    const CapsuleSCModel* __restrict__ model,
    int          batch_size,
    int          nb_pad,
    int          nc_pad,
    const float* __restrict__ q,
    float*       __restrict__ out_dists
) {
    extern __shared__ char smem_raw[];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= batch_size) return;

    const CapsuleBodyTree& tree = model->tree;
    const int nd = tree.num_dofs;
    const int nc = model->num_capsules;
    const int n_pairs = model->num_pairs;

    WarpSmemQ s = slice_warp_smem_q(smem_raw, warp_id, nb_pad, nc_pad, false);
    cap_fk_full_warp(tree, q + (size_t)row * nd, s.scratchB, s.xpos, s.scratchA, lane);
    cap_transform_capsules_warp(model->capsules, nc, s.xpos, s.scratchA, s.mid_R, s.h_il2, lane);

    float* d_row = out_dists + (size_t)row * n_pairs;
    for (int p = lane; p < n_pairs; p += 32) {
        const CapsulePair cp = model->pairs[p];
        const float4 ma = s.mid_R[cp.cap_a];
        const float4 mb = s.mid_R[cp.cap_b];
        const float3 w  = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
        const float d2  = cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]);
        d_row[p] = cap_dist_from_d2(d2, cp.r_sum);
    }
}

template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
k_capsule_sc_leg_gap_grad(
    const CapsuleSCModel* __restrict__ model,
    int          batch_size,
    int          nb_pad,
    int          nc_leg_pad,
    int          nd_pad,
    const float* __restrict__ q,
    float*       __restrict__ out_gap,
    float*       __restrict__ out_dg_dq
) {
    extern __shared__ char smem_raw[];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= batch_size) return;

    const CapsuleBodyTree& tree = model->tree;
    const int nb          = tree.num_bodies;
    const int nd          = tree.num_dofs;
    const int n_leg_caps  = model->num_leg_capsules;
    const int n_leg_pairs = model->num_leg_pairs;
    const int n_leg_dofs  = tree.leg_dof_count;

    WarpSmemPinit s = slice_warp_smem_pinit(smem_raw, warp_id, nb_pad, nc_leg_pad, nd_pad);
    const float* q_row = q + (size_t)row * nd;
    for (int k = lane; k < n_leg_dofs; k += 32) {
        const int d = tree.leg_dofs[k];
        s.q_buf[d] = q_row[d];
    }
    cap_syncwarp();

    cap_fk_leg_warp(tree, s.q_buf, s.xpos, s.scratchA, s.axis_w, lane);
    cap_transform_capsules_warp(model->capsules, n_leg_caps, s.xpos, s.scratchA, s.mid_R, s.h_il2, lane);

    float my_min = 1e9f;
    float my_min2 = 1e9f;
    int   my_min_p = -1;
    for (int p = lane; p < n_leg_pairs; p += 32) {
        const CapsulePair cp = model->pairs[p];
        const float4 ma = s.mid_R[cp.cap_a];
        const float4 mb = s.mid_R[cp.cap_b];
        const float3 w  = make_float3(ma.x - mb.x, ma.y - mb.y, ma.z - mb.z);
        const float d = cap_dist_from_d2(cap_seg_seg_dist2_w(w, s.h_il2[cp.cap_a], s.h_il2[cp.cap_b]), cp.r_sum);
        if (d < my_min) {
            my_min2 = my_min;
            my_min  = d;
            my_min_p = p;
        } else if (d < my_min2) {
            my_min2 = d;
        }
    }
    const float g_leg = cap_warp_min(my_min);
    if (lane == 0) out_gap[row] = g_leg;

    if (out_dg_dq == nullptr) return;

    for (int b = lane; b < nb; b += 32) {
        s.scratchA[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s.scratchB[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    cap_syncwarp();

    cap_accum_leg_min_wrenches(
        model, s.mid_R, s.h_il2, n_leg_pairs,
        g_leg, my_min, my_min2, my_min_p,
        1.0f, false, s.scratchA, s.scratchB, lane
    );
    cap_syncwarp();

    cap_reverse_adjoint_leg_warp(tree, s.xpos, s.axis_w, s.scratchA, s.scratchB, s.dg_buf, lane);

    float* dg_row = out_dg_dq + (size_t)row * nd;
    for (int d = lane; d < nd; d += 32) {
        dg_row[d] = 0.0f;
    }
    cap_syncwarp();
    for (int k = lane; k < n_leg_dofs; k += 32) {
        const int d = tree.leg_dofs[k];
        dg_row[d] = s.dg_buf[d];
    }
}

// ============================================================================
// Host Handle Management & C API Entry Points
// ============================================================================

struct CapsuleSCHandle {
    int             device_id;
    CapsuleSCModel* d_model;
    int             num_bodies;
    int             num_dofs;
    int             num_capsules;
    int             num_leg_capsules;
    int             num_pairs;
    int             num_leg_pairs;
    int             num_body_pairs;
    int             leg_dof_count;
};

static constexpr int CAP_SC_WPB = 2;

// Explicit handle required — ZERO mutable process-wide default handle fallback!
static inline const CapsuleSCHandle* resolve_handle(const void* h) {
    return static_cast<const CapsuleSCHandle*>(h);
}

static inline int pad4(int n) { return (n + 3) & ~3; }

static std::atomic<uint64_t> g_cap_sc_carveout_mask{0};

static void configure_kernel_smem_carveout(int dev) {
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = 1ULL << (uint64_t)dev;
        if ((g_cap_sc_carveout_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
            return;
        }
        cudaFuncSetAttribute(k_capsule_sc_q_fwd_bwd<CAP_SC_WPB>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_sc_xpose_fwd_bwd<CAP_SC_WPB>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_pinit_separate<CAP_SC_WPB>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_sc_pair_dists<CAP_SC_WPB>,    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_sc_leg_gap_grad<CAP_SC_WPB>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaGetLastError(); // clear any benign error on older archs
        g_cap_sc_carveout_mask.fetch_or(bit, std::memory_order_release);
    } else {
        cudaFuncSetAttribute(k_capsule_sc_q_fwd_bwd<CAP_SC_WPB>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_sc_xpose_fwd_bwd<CAP_SC_WPB>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_pinit_separate<CAP_SC_WPB>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_sc_pair_dists<CAP_SC_WPB>,    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_capsule_sc_leg_gap_grad<CAP_SC_WPB>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaGetLastError();
    }
}

extern "C" {

void* g1_capsule_sc_load_from_memory(const void* data, size_t nbytes, int device_id) {
    if (!data || nbytes != sizeof(CapsuleSCModel)) {
        fprintf(stderr, "[g1_capsule_sc] Invalid binary size: got %zu, expected %zu\n",
                nbytes, sizeof(CapsuleSCModel));
        return nullptr;
    }
    const auto* h_model = static_cast<const CapsuleSCModel*>(data);
    if (h_model->magic != CAP_SC_MAGIC || h_model->version != CAP_SC_VERSION) {
        fprintf(stderr, "[g1_capsule_sc] Invalid magic/version: 0x%x / %u\n",
                h_model->magic, h_model->version);
        return nullptr;
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (device_id >= 0 && cudaSetDevice(device_id) != cudaSuccess) {
        return nullptr;
    }
    int actual_dev = 0;
    cudaGetDevice(&actual_dev);

    CapsuleSCModel* d_model = nullptr;
    if (cudaMalloc(&d_model, sizeof(CapsuleSCModel)) != cudaSuccess) {
        cudaSetDevice(prev_dev);
        return nullptr;
    }
    if (cudaMemcpy(d_model, h_model, sizeof(CapsuleSCModel), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_model);
        cudaSetDevice(prev_dev);
        return nullptr;
    }
    configure_kernel_smem_carveout(actual_dev);
    cudaSetDevice(prev_dev);

    auto* h = new CapsuleSCHandle();
    h->device_id        = actual_dev;
    h->d_model          = d_model;
    h->num_bodies       = h_model->tree.num_bodies;
    h->num_dofs         = h_model->tree.num_dofs;
    h->num_capsules     = h_model->num_capsules;
    h->num_leg_capsules = h_model->num_leg_capsules;
    h->num_pairs        = h_model->num_pairs;
    h->num_leg_pairs    = h_model->num_leg_pairs;
    h->num_body_pairs   = h_model->num_body_pairs;
    h->leg_dof_count    = h_model->tree.leg_dof_count;
    return static_cast<void*>(h);
}

void* g1_capsule_sc_load(const char* bin_path, int device_id) {
    if (!bin_path) return nullptr;
    FILE* fp = fopen(bin_path, "rb");
    if (!fp) {
        fprintf(stderr, "[g1_capsule_sc] Failed to open %s\n", bin_path);
        return nullptr;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(fp);
        return nullptr;
    }
    std::vector<uint8_t> buf((size_t)sz);
    size_t nr = fread(buf.data(), 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) return nullptr;
    return g1_capsule_sc_load_from_memory(buf.data(), buf.size(), device_id);
}

void g1_capsule_sc_free(void* handle) {
    if (!handle) return;
    auto* h = static_cast<CapsuleSCHandle*>(handle);
    if (h->d_model) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(h->device_id);
        cudaFree(h->d_model);
        cudaSetDevice(prev_dev);
    }
    delete h;
}

int g1_capsule_sc_get_info(
    const void* handle,
    int* out_num_bodies,
    int* out_num_dofs,
    int* out_num_capsules,
    int* out_num_pairs,
    int* out_num_leg_pairs,
    int* out_num_body_pairs,
    int* out_num_leg_dofs
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h) return -1;
    if (out_num_bodies)     *out_num_bodies     = h->num_bodies;
    if (out_num_dofs)       *out_num_dofs       = h->num_dofs;
    if (out_num_capsules)   *out_num_capsules   = h->num_capsules;
    if (out_num_pairs)      *out_num_pairs      = h->num_pairs;
    if (out_num_leg_pairs)  *out_num_leg_pairs  = h->num_leg_pairs;
    if (out_num_body_pairs) *out_num_body_pairs = h->num_body_pairs;
    if (out_num_leg_dofs)   *out_num_leg_dofs   = h->leg_dof_count;
    return 0;
}

int g1_launch_capsule_sc_q_strided_fwd_bwd(
    const void*            handle,
    int                    batch_size,
    const float*           q,
    int                    q_stride,
    int                    q_offset,
    const float*           q_ref,
    int                    qr_stride,
    int                    qr_offset,
    const int32_t*         qr_idx_i32,
    const CapsuleSCConfig* cfg,
    float*                 out_cost,
    float*                 out_dq,
    void*                  stream
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h || !cfg || batch_size <= 0) return (batch_size == 0) ? 0 : -1;

    constexpr int WPB = CAP_SC_WPB;
    const int nb_pad = pad4(h->num_bodies);
    const int nc_pad = pad4(h->num_capsules);
    const bool need_ref_smem = (q_ref != nullptr) && (cfg->body_weight > 0.0f) && (cfg->body_floor < cfg->body_margin);
    const size_t smem = (size_t)WPB * smem_bytes_per_warp_q(nb_pad, nc_pad, need_ref_smem);
    const int grid = (batch_size + WPB - 1) / WPB;

    k_capsule_sc_q_fwd_bwd<WPB><<<grid, WPB * 32, smem, static_cast<cudaStream_t>(stream)>>>(
        h->d_model, batch_size, nb_pad, nc_pad, need_ref_smem ? 1 : 0,
        q, q_stride, q_offset, q_ref, qr_stride, qr_offset, qr_idx_i32,
        *cfg, out_cost, out_dq
    );
    return (int)cudaGetLastError();
}

int g1_launch_capsule_sc_q_fwd_bwd(
    const void*            handle,
    int                    batch_size,
    const float*           q,
    const float*           q_ref,
    const CapsuleSCConfig* cfg,
    float*                 out_cost,
    float*                 out_dq,
    void*                  stream
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h || !cfg || batch_size <= 0) return (batch_size == 0) ? 0 : -1;
    const int nd = h->num_dofs;
    return g1_launch_capsule_sc_q_strided_fwd_bwd(
        handle, batch_size, q, nd, 0, q_ref, nd, 0, nullptr, cfg, out_cost, out_dq, stream
    );
}

int g1_launch_capsule_sc_xpose_fwd_bwd(
    const void*            handle,
    int                    batch_size,
    int                    body_stride,
    int                    body_offset,
    int                    xquat_wxyz,
    const float*           xpos,
    const float*           xquat,
    const float*           ref_xpos,
    const float*           ref_xquat,
    const CapsuleSCConfig* cfg,
    float*                 out_cost,
    float*                 out_gxpos,
    float*                 out_gxquat,
    void*                  stream
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h || !cfg || batch_size <= 0) return (batch_size == 0) ? 0 : -1;

    constexpr int WPB = CAP_SC_WPB;
    const int nb_pad = pad4(h->num_bodies);
    const int nc_pad = pad4(h->num_capsules);
    const size_t smem = (size_t)WPB * smem_bytes_per_warp_xpose(nb_pad, nc_pad);
    const int grid = (batch_size + WPB - 1) / WPB;

    k_capsule_sc_xpose_fwd_bwd<WPB><<<grid, WPB * 32, smem, static_cast<cudaStream_t>(stream)>>>(
        h->d_model, batch_size, nb_pad, nc_pad, body_stride, body_offset, xquat_wxyz,
        xpos, xquat, ref_xpos, ref_xquat, *cfg, out_cost, out_gxpos, out_gxquat
    );
    return (int)cudaGetLastError();
}

int g1_launch_capsule_pinit_separate(
    const void*    handle,
    int            batch_size,
    int            q_stride,
    int            q_offset,
    float*         q_buf,
    const uint8_t* active_mask,
    float          gap,
    float          margin_eps,
    int            iters,
    uint8_t*       out_moved,
    void*          stream
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h || batch_size <= 0) return (batch_size == 0) ? 0 : -1;

    constexpr int WPB = CAP_SC_WPB;
    const int nb_pad     = pad4(h->num_bodies);
    const int nc_leg_pad = pad4(h->num_leg_capsules > 0 ? h->num_leg_capsules : 1);
    const int nd_pad     = pad4(h->num_dofs);
    const size_t smem = (size_t)WPB * smem_bytes_per_warp_pinit(nb_pad, nc_leg_pad, nd_pad);
    const int grid = (batch_size + WPB - 1) / WPB;

    k_capsule_pinit_separate<WPB><<<grid, WPB * 32, smem, static_cast<cudaStream_t>(stream)>>>(
        h->d_model, batch_size, nb_pad, nc_leg_pad, nd_pad, q_stride, q_offset,
        q_buf, active_mask, gap, margin_eps, iters, out_moved
    );
    return (int)cudaGetLastError();
}

int g1_launch_capsule_sc_pair_dists(
    const void*  handle,
    int          batch_size,
    const float* q,
    float*       out_dists,
    void*        stream
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h || batch_size <= 0) return (batch_size == 0) ? 0 : -1;

    constexpr int WPB = CAP_SC_WPB;
    const int nb_pad = pad4(h->num_bodies);
    const int nc_pad = pad4(h->num_capsules);
    const size_t smem = (size_t)WPB * smem_bytes_per_warp_q(nb_pad, nc_pad, false);
    const int grid = (batch_size + WPB - 1) / WPB;

    k_capsule_sc_pair_dists<WPB><<<grid, WPB * 32, smem, static_cast<cudaStream_t>(stream)>>>(
        h->d_model, batch_size, nb_pad, nc_pad, q, out_dists
    );
    return (int)cudaGetLastError();
}

int g1_launch_capsule_sc_leg_gap_grad(
    const void*  handle,
    int          batch_size,
    const float* q,
    float*       out_gap,
    float*       out_dg_dq,
    void*        stream
) {
    const CapsuleSCHandle* h = resolve_handle(handle);
    if (!h || batch_size <= 0) return (batch_size == 0) ? 0 : -1;

    constexpr int WPB = CAP_SC_WPB;
    const int nb_pad     = pad4(h->num_bodies);
    const int nc_leg_pad = pad4(h->num_leg_capsules > 0 ? h->num_leg_capsules : 1);
    const int nd_pad     = pad4(h->num_dofs);
    const size_t smem = (size_t)WPB * smem_bytes_per_warp_pinit(nb_pad, nc_leg_pad, nd_pad);
    const int grid = (batch_size + WPB - 1) / WPB;

    k_capsule_sc_leg_gap_grad<WPB><<<grid, WPB * 32, smem, static_cast<cudaStream_t>(stream)>>>(
        h->d_model, batch_size, nb_pad, nc_leg_pad, nd_pad, q, out_gap, out_dg_dq
    );
    return (int)cudaGetLastError();
}

} // extern "C"
