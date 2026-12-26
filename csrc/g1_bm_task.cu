// G1Cuda Ultra-Fast CUDA-Graph-Safe BeyondMimic / NablaMimic Task Kernels.
// Operates natively on G1Cuda's layout:
//   - q:          [W, 36]  = [pos3, quat_xyzw4, qj29]
//   - v:          [W, 35]  = [lin_world3, ang_local3, vj29]
//   - xpos:       [W, 32, 3]
//   - xquat_wxyz: [W, 32, 4] (already wxyz!)
//   - cvel:       [W, 32, 6] ([ang_world3, lin_origin_world3])
//   - ref_qpos_*: [W, 36]  = [pos3, quat_xyzw4, qj29] (consistently xyzw across GPU!)
//   - 14 BM_BODIES link indices: {2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31}
//     (pelvis=2, torso=17, anchor_k=7).
//
// Zero host synchronizations, zero dynamic allocations, 100% CUDA Graph capturable.

#pragma once

#include "g1_math.cuh"
#include <cmath>
#include <cstdint>

static constexpr int BM_NUM_BODIES    = 14;
static constexpr int BM_ANCHOR_K      = 7;   // torso_link inside BM_BODIES
static constexpr int BM_TORSO_LID     = 17;  // G1Cuda 32-link index of torso_link
static constexpr int BM_PELVIS_LID    = 2;   // G1Cuda 32-link index of pelvis
static constexpr int BM_PROPRIO_DIM   = 93;
static constexpr int BM_ANCHOR_DIM    = 9;
static constexpr int BM_ROOT_ERR_DIM  = 4;
static constexpr int BM_MBERR_DIM     = 239;
static constexpr int BM_HIST_LEN      = 10;
static constexpr int BM_NUM_TERMS     = 8;

// Resident G1 robot task vectors (L1-cached __device__ memory, uploaded once)
struct alignas(16) BMTaskConsts {
    float q0[32];
    float action_scale[32];
    float soft_lo[32];
    float soft_hi[32];
    float ctrl_lo[32];
    float ctrl_hi[32];
};

// Runtime task hyperparameters
struct alignas(16) BMTaskCfg {
    float   dt;                   // 0.02f
    float   term_height;          // 0.25f
    float   term_tilt;            // 0.80f
    float   tp_w;                 // 2.0f
    float   tp_dz0;               // 0.08f
    float   tp_dtilt0;            // 0.10f
    int32_t residual_action;      // 1 = residual around next ref frame, 0 = absolute around q0
    int32_t action_rate_setpoint; // 1 = setpoint space (NablaMimic default), 0 = raw action space
};

__device__ __align__(16) BMTaskConsts d_bm_consts;

__device__ __constant__ int32_t k_bm_link_ids[BM_NUM_BODIES] = {
    2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31
};

extern "C" int g1_upload_bm_consts(const BMTaskConsts* host_consts, cudaStream_t stream) {
    cudaError_t err = cudaMemcpyToSymbolAsync(
        d_bm_consts, host_consts, sizeof(BMTaskConsts), 0, cudaMemcpyHostToDevice, stream
    );
    return (int)err;
}

namespace bm_task {

// ============================================================================
// EXPLICIT WXYZ QUATERNION PRIMITIVES + EXACT ANALYTICAL VJPs
// ============================================================================
struct QuatW {
    float w, x, y, z;
};

__device__ __forceinline__ QuatW qw_make(float w, float x, float y, float z) {
    return QuatW{w, x, y, z};
}
__device__ __forceinline__ QuatW qw_zero() {
    return QuatW{0.0f, 0.0f, 0.0f, 0.0f};
}
__device__ __forceinline__ QuatW qw_add(QuatW a, QuatW b) {
    return QuatW{a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ __forceinline__ QuatW qw_from_xyzw(const float* p) {
    return QuatW{p[3], p[0], p[1], p[2]};
}
__device__ __forceinline__ QuatW qw_from_wxyz(const float* p) {
    return QuatW{p[0], p[1], p[2], p[3]};
}
__device__ __forceinline__ QuatW qw_inv(QuatW q) {
    return QuatW{q.w, -q.x, -q.y, -q.z};
}

__device__ __forceinline__ QuatW qw_mul(QuatW a, QuatW b) {
    return QuatW{
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__device__ __forceinline__ float3 qw_rot(QuatW q, float3 v) {
    float3 u = v3_make(q.x, q.y, q.z);
    float3 t = v3_scale(v3_cross(u, v), 2.0f);
    return v3_add(v3_fma(t, q.w, v), v3_cross(u, t));
}

__device__ __forceinline__ void qw_rot_vjp(
    QuatW q, float3 v, float3 g_out, QuatW& g_q, float3& g_v
) {
    float3 u  = v3_make(q.x, q.y, q.z);
    float3 t  = v3_scale(v3_cross(u, v), 2.0f);
    float  gw = v3_dot(g_out, t);
    float3 gt = v3_add(v3_scale(g_out, q.w), v3_cross(g_out, u));
    float3 gu = v3_add(v3_cross(t, g_out), v3_scale(v3_cross(v, gt), 2.0f));
    g_q.w += gw;
    g_q.x += gu.x;
    g_q.y += gu.y;
    g_q.z += gu.z;
    g_v = v3_add(g_v, v3_add(g_out, v3_scale(v3_cross(gt, u), 2.0f)));
}

__device__ __forceinline__ float3 qw_rot_inv(QuatW q, float3 v) {
    return qw_rot(qw_inv(q), v);
}

__device__ __forceinline__ void qw_rot_inv_vjp(
    QuatW q, float3 v, float3 g_out, QuatW& g_q, float3& g_v
) {
    QuatW gqi = qw_zero();
    qw_rot_vjp(qw_inv(q), v, g_out, gqi, g_v);
    g_q.w += gqi.w;
    g_q.x -= gqi.x;
    g_q.y -= gqi.y;
    g_q.z -= gqi.z;
}

__device__ __forceinline__ QuatW qw_yaw(QuatW q) {
    float a = 2.0f * (q.w * q.z + q.x * q.y);
    float b = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
    float h = 0.5f * atan2f(a, b);
    float sh, ch;
    sincosf(h, &sh, &ch);
    return QuatW{ch, 0.0f, 0.0f, sh};
}

__device__ __forceinline__ QuatW qw_yaw_vjp(QuatW q, QuatW g_out) {
    float a = 2.0f * (q.w * q.z + q.x * q.y);
    float b = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
    float h = 0.5f * atan2f(a, b);
    float sh, ch;
    sincosf(h, &sh, &ch);
    float gh   = -sh * g_out.w + ch * g_out.z;
    float gyaw = 0.5f * gh;
    float r2   = fmaxf(a * a + b * b, 1e-12f);
    float inv_r2 = 1.0f / r2;
    float ga   =  gyaw * b * inv_r2;
    float gb   = -gyaw * a * inv_r2;
    return QuatW{
        2.0f * q.z * ga,
        2.0f * q.y * ga,
        2.0f * q.x * ga - 4.0f * q.y * gb,
        2.0f * q.w * ga - 4.0f * q.z * gb
    };
}

// _gravity_b(q) = rotate([0, 0, -1], inv(q))
__device__ __forceinline__ float3 qw_grav_b(QuatW q) {
    return v3_make(
        -2.0f * (q.x * q.z - q.w * q.y),
        -2.0f * (q.y * q.z + q.w * q.x),
         2.0f * (q.x * q.x + q.y * q.y) - 1.0f
    );
}

__device__ __forceinline__ QuatW qw_grav_b_vjp(QuatW q, float3 gg) {
    return QuatW{
         2.0f * q.y * gg.x - 2.0f * q.x * gg.y,
        -2.0f * q.z * gg.x - 2.0f * q.w * gg.y + 4.0f * q.x * gg.z,
         2.0f * q.w * gg.x - 2.0f * q.z * gg.y + 4.0f * q.y * gg.z,
        -2.0f * q.x * gg.x - 2.0f * q.y * gg.y
    };
}

// First two columns of rotation matrix R(q)
__device__ __forceinline__ void qw_rot6d(QuatW q, float out6[6]) {
    out6[0] = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
    out6[1] = 2.0f * (q.x * q.y + q.w * q.z);
    out6[2] = 2.0f * (q.x * q.z - q.w * q.y);
    out6[3] = 2.0f * (q.x * q.y - q.w * q.z);
    out6[4] = 1.0f - 2.0f * (q.x * q.x + q.z * q.z);
    out6[5] = 2.0f * (q.y * q.z + q.w * q.x);
}

__device__ __forceinline__ QuatW qw_rot6d_vjp(
    QuatW q, float g0, float g1, float g2, float g3, float g4, float g5
) {
    return QuatW{
        2.0f * ( q.z * g1 - q.y * g2 - q.z * g3 + q.x * g5),
        2.0f * ( q.y * g1 + q.z * g2 + q.y * g3 - 2.0f * q.x * g4 + q.w * g5),
        2.0f * (-2.0f * q.y * g0 + q.x * g1 - q.w * g2 + q.x * g3 + q.z * g5),
        2.0f * (-2.0f * q.z * g0 + q.w * g1 + q.x * g2 - q.w * g3 - 2.0f * q.z * g4 + q.y * g5)
    };
}

// Matches env.py _quat_angle_sq: e = q1 * inv(q2), vn = sqrt(||e_vec||^2 + 1e-12), (2 * atan2(vn, |e_w|))^2
__device__ __forceinline__ float qw_angle_sq(QuatW q1, QuatW q2) {
    QuatW e = qw_mul(q1, qw_inv(q2));
    float v2 = e.x * e.x + e.y * e.y + e.z * e.z;
    float sin_h = sqrtf(v2 + 1e-12f);
    float cos_h = fabsf(e.w);
    float ang = 2.0f * atan2f(sin_h, cos_h);
    return ang * ang;
}

__device__ __forceinline__ void qw_angle_sq_vjp(
    QuatW q1, QuatW q2, float g_out, QuatW& g_q1, QuatW& g_q2
) {
    QuatW e = qw_mul(q1, qw_inv(q2));
    float v2 = e.x * e.x + e.y * e.y + e.z * e.z;
    float sin_h = sqrtf(v2 + 1e-12f);
    float cos_h = fabsf(e.w);
    float ang = 2.0f * atan2f(sin_h, cos_h);
    float denom = fmaxf(v2 + 1e-12f + e.w * e.w, 1e-12f);
    float scale = 4.0f * g_out * ang / denom;
    float g_s =  scale * cos_h;
    float g_c = -scale * sin_h;
    float sgn = (e.w > 0.0f) ? 1.0f : ((e.w < 0.0f) ? -1.0f : 0.0f);
    float inv_s = g_s / sin_h;
    QuatW ge = QuatW{g_c * sgn, inv_s * e.x, inv_s * e.y, inv_s * e.z};
    // e = q1 * inv(q2) -> g_q1 += ge * q2, g_q2 += inv(inv(q1) * ge) = inv(ge) * q1
    g_q1 = qw_add(g_q1, qw_mul(ge, q2));
    g_q2 = qw_add(g_q2, qw_mul(qw_inv(ge), q1));
}

// ============================================================================
// STATELESS COUNTER PRNG (UniLab 1.8.0 bijective hash + Box-Muller)
// ============================================================================
__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x045D9F3Bu;
    x = ((x >> 16) ^ x) * 0x27D4EB2Du;
    x = (x >> 16) ^ x;
    return x;
}

__device__ __forceinline__ uint32_t rng_u32(uint32_t seed, uint32_t step, uint32_t world, uint32_t idx) {
    uint32_t h = seed ^ (step * 0x9E3779B9u);
    h = hash_u32(h ^ (world * 0x85EBCA6Bu));
    h = hash_u32(h ^ (idx * 0xC2B2AE35u));
    return h;
}

// Uniform in [-1, 1)
__device__ __forceinline__ float rng_unif_pm1(uint32_t h) {
    float u = (float)(h >> 8) * (1.0f / 16777216.0f);
    return fmaf(2.0f, u, -1.0f);
}

// Standard normal pair via Box-Muller
__device__ __forceinline__ float2 rng_normal2(uint32_t h0, uint32_t h1) {
    float u1 = ((float)(h0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = (float)(h1 >> 8) * (1.0f / 16777216.0f);
    float r  = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(6.2831853071795864769f * u2, &s, &c);
    return make_float2(r * c, r * s);
}

// Table A.1 proprioception uniform noise half-width per feature index j in [0, 93)
__device__ __forceinline__ float proprio_noise_lim(int j) {
    if (j < 29) return 0.01f;       // joint_pos
    if (j < 58) return 0.10f;       // joint_vel (0.5 * 0.2)
    if (j < 61) return 0.10f;       // ang_vel   (0.2 * 0.5)
    if (j < 64) return 0.05f;       // gravity
    return 0.0f;                    // prev_a [64..92]
}

// ============================================================================
// KERNEL 1: k_bm_obs_rew_fwd (1 warp = 1 world, 100% coalesced, 0 B SMEM!)
// ============================================================================
__global__ void __launch_bounds__(128)
k_bm_obs_rew_fwd(
    BMTaskCfg cfg,
    int32_t   num_worlds,
    const float*   __restrict__ q_next,              // [W, 36] xyzw
    const float*   __restrict__ v_next,              // [W, 35]
    const float*   __restrict__ xpos,                // [W, 32, 3]
    const float*   __restrict__ xquat_wxyz,          // [W, 32, 4] wxyz
    const float*   __restrict__ cvel,                // [W, 32, 6] [ang_w, lin_orig_w]
    const float*   __restrict__ action,              // [W, 29]
    const float*   __restrict__ prev_action,         // [W, 29]
    const float*   __restrict__ enc_bias,            // [W, 29] or nullptr
    const float*   __restrict__ ref_qpos_cur,        // [W, 36] xyzw
    const float*   __restrict__ ref_qpos_prev,       // [W, 36] xyzw
    const float*   __restrict__ ref_qpos_next_base,  // [W, 29] or nullptr
    const float*   __restrict__ ref_body_pos,        // [W, 14, 3]
    const float*   __restrict__ ref_body_quat_wxyz,  // [W, 14, 4] wxyz
    const float*   __restrict__ ref_body_lin,        // [W, 14, 3]
    const float*   __restrict__ ref_body_ang,        // [W, 14, 3]
    const uint8_t* __restrict__ is_fresh,            // [W] or nullptr
    const float*   __restrict__ q0_override,         // [29] or nullptr -> d_bm_consts.q0
    const float*   __restrict__ scale_override,      // [29] or nullptr -> d_bm_consts.action_scale
    const float*   __restrict__ soft_lo_override,    // [29] or nullptr -> d_bm_consts.soft_lo
    const float*   __restrict__ soft_hi_override,    // [29] or nullptr -> d_bm_consts.soft_hi
    float*         __restrict__ out_reward,          // [W]
    float*         __restrict__ out_term_pen,        // [W]
    float*         __restrict__ out_terminated,      // [W] (0.0f or 1.0f)
    float*         __restrict__ out_proprio,         // [W, 93]
    float*         __restrict__ out_anchor_rel,      // [W, 9]
    float*         __restrict__ out_root_err,        // [W, 4]
    float*         __restrict__ out_terms,           // [W, 8] or nullptr
    const int32_t* __restrict__ ref_idx_cur  = nullptr, // [W] or nullptr (indexes into ref_qpos_cur/ref_body_*)
    const int32_t* __restrict__ ref_idx_prev = nullptr, // [W] or nullptr (indexes into ref_qpos_prev)
    float*         __restrict__ out_terms_sum = nullptr // [9] or nullptr (accumulates mean of 8 terms + term_pen)
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;
    __shared__ float s_tsum[WPB][9];
    if (out_terms_sum != nullptr && lane < 9) {
        s_tsum[warp][lane] = 0.0f;
    }
    if (w >= num_worlds) {
        if (out_terms_sum != nullptr) {
            __syncthreads();
            if (warp == 0 && lane < 9) {
                float s = s_tsum[0][lane] + s_tsum[1][lane] + s_tsum[2][lane] + s_tsum[3][lane];
                atomicAdd(out_terms_sum + lane, s);
            }
        }
        return;
    }

    const float* q0_p      = q0_override      ? q0_override      : d_bm_consts.q0;
    const float* scale_p   = scale_override   ? scale_override   : d_bm_consts.action_scale;
    const float* soft_lo_p = soft_lo_override ? soft_lo_override : d_bm_consts.soft_lo;
    const float* soft_hi_p = soft_hi_override ? soft_hi_override : d_bm_consts.soft_hi;

    const size_t rc_idx   = (ref_idx_cur  != nullptr) ? (size_t)ref_idx_cur[w]  : (size_t)w;
    const size_t rp_idx   = (ref_idx_prev != nullptr) ? (size_t)ref_idx_prev[w] : (size_t)w;
    const size_t qb       = (size_t)w * G1_NQ;
    const size_t rqc_base = rc_idx * G1_NQ;
    const size_t rqp_base = rp_idx * G1_NQ;
    const size_t vb       = (size_t)w * G1_NV;
    const size_t ab       = (size_t)w * G1_NU;
    const size_t xp_base  = (size_t)w * G1_NUM_LINKS * 3;
    const size_t xq_base  = (size_t)w * G1_NUM_LINKS * 4;
    const size_t cv_base  = (size_t)w * G1_NUM_LINKS * 6;
    const size_t rbp_base = rc_idx * BM_NUM_BODIES * 3;
    const size_t rbq_base = rc_idx * BM_NUM_BODIES * 4;
    const size_t pb       = (size_t)w * BM_PROPRIO_DIM;

    // 1. Coalesced non-finite check across ALL 36 q_next and 35 v_next
    float q_l = q_next[qb + lane];
    float q_h = (lane < 4) ? q_next[qb + 32 + lane] : 0.0f;
    float v_l = v_next[vb + lane];
    float v_h = (lane < 3) ? v_next[vb + 32 + lane] : 0.0f;
    bool bad_qv = __any_sync(
        G1_FULL_MASK,
        g1_is_nonfinite(q_l) || (lane < 4 && g1_is_nonfinite(q_h)) ||
        g1_is_nonfinite(v_l) || (lane < 3 && g1_is_nonfinite(v_h))
    );

    // 2. Anchor pose & re-anchor frame (uniform across warp -> L1 broadcast)
    float3 ra_p = v3_make(
        xpos[xp_base + BM_TORSO_LID * 3 + 0],
        xpos[xp_base + BM_TORSO_LID * 3 + 1],
        xpos[xp_base + BM_TORSO_LID * 3 + 2]
    );
    QuatW  ra_q = qw_from_wxyz(xquat_wxyz + xq_base + BM_TORSO_LID * 4);
    float3 ma_p = v3_make(
        ref_body_pos[rbp_base + BM_ANCHOR_K * 3 + 0],
        ref_body_pos[rbp_base + BM_ANCHOR_K * 3 + 1],
        ref_body_pos[rbp_base + BM_ANCHOR_K * 3 + 2]
    );
    QuatW  ma_q = qw_from_wxyz(ref_body_quat_wxyz + rbq_base + BM_ANCHOR_K * 4);

    float3 d_pos = v3_make(ra_p.x, ra_p.y, ma_p.z);
    QuatW  d_ori = qw_yaw(qw_mul(ra_q, qw_inv(ma_q)));

    // 3. 14-body tracking errors in parallel (lanes 0..13)
    float my_bpos = 0.0f, my_bori = 0.0f, my_blin = 0.0f, my_bang = 0.0f;
    if (lane < BM_NUM_BODIES) {
        int lid = k_bm_link_ids[lane];
        float3 bp = v3_make(xpos[xp_base + lid * 3 + 0], xpos[xp_base + lid * 3 + 1], xpos[xp_base + lid * 3 + 2]);
        QuatW  bq = qw_from_wxyz(xquat_wxyz + xq_base + lid * 4);
        float3 ba = v3_make(cvel[cv_base + lid * 6 + 0], cvel[cv_base + lid * 6 + 1], cvel[cv_base + lid * 6 + 2]);
        float3 bl = v3_make(cvel[cv_base + lid * 6 + 3], cvel[cv_base + lid * 6 + 4], cvel[cv_base + lid * 6 + 5]);

        float3 rp = v3_make(ref_body_pos[rbp_base + lane * 3 + 0], ref_body_pos[rbp_base + lane * 3 + 1], ref_body_pos[rbp_base + lane * 3 + 2]);
        QuatW  rq = qw_from_wxyz(ref_body_quat_wxyz + rbq_base + lane * 4);
        float3 rl = v3_make(ref_body_lin[rbp_base + lane * 3 + 0], ref_body_lin[rbp_base + lane * 3 + 1], ref_body_lin[rbp_base + lane * 3 + 2]);
        float3 ra = v3_make(ref_body_ang[rbp_base + lane * 3 + 0], ref_body_ang[rbp_base + lane * 3 + 1], ref_body_ang[rbp_base + lane * 3 + 2]);

        float3 rel_p = v3_add(d_pos, qw_rot(d_ori, v3_sub(rp, ma_p)));
        QuatW  rel_q = qw_mul(d_ori, rq);
        float3 dp = v3_sub(rel_p, bp);
        float3 dl = v3_sub(rl, bl);
        float3 da = v3_sub(ra, ba);
        my_bpos = v3_dot(dp, dp);
        my_bori = qw_angle_sq(rel_q, bq);
        my_blin = v3_dot(dl, dl);
        my_bang = v3_dot(da, da);
    }
    float sum_bpos = g1_warp_sum16(my_bpos);
    float sum_bori = g1_warp_sum16(my_bori);
    float sum_blin = g1_warp_sum16(my_blin);
    float sum_bang = g1_warp_sum16(my_bang);

    // 4. 29-joint action_rate + joint_limit + proprio in parallel (lanes 0..28)
    const bool fresh = (is_fresh != nullptr) ? (is_fresh[w] != 0u) : false;
    const bool use_sp_rate = (cfg.residual_action != 0) && (cfg.action_rate_setpoint != 0);
    float my_act_sq = 0.0f;
    float my_jlim   = 0.0f;
    if (lane < G1_NU) {
        float a_j  = action[ab + lane];
        float pa_j = prev_action[ab + lane];
        float q0_j = q0_p[lane];
        float sc_j = scale_p[lane];
        float chg;
        if (!use_sp_rate) {
            chg = a_j - pa_j;
        } else {
            float b_next = (ref_qpos_next_base != nullptr)
                ? ref_qpos_next_base[ab + lane]
                : ref_qpos_cur[rqc_base + 7 + lane];
            if (fresh) {
                chg = a_j + (b_next - q0_j) / sc_j;
            } else {
                float b_prev = ref_qpos_prev[rqp_base + 7 + lane];
                chg = (a_j - pa_j) + (b_next - b_prev) / sc_j;
            }
        }
        my_act_sq = chg * chg;

        float qj  = q_next[qb + 7 + lane];
        float slo = soft_lo_p[lane];
        float shi = soft_hi_p[lane];
        if (qj > shi) my_jlim += (qj - shi);
        if (qj < slo) my_jlim += (slo - qj);

        float eb = (enc_bias != nullptr) ? enc_bias[ab + lane] : 0.0f;
        out_proprio[pb + lane]      = qj - q0_j + eb;
        out_proprio[pb + 29 + lane] = v_next[vb + 6 + lane] * 0.2f;
        out_proprio[pb + 64 + lane] = a_j;
    }
    float act_sq   = g1_warp_sum(my_act_sq);
    float jlim_pen = g1_warp_sum(my_jlim);

    // 5. Final scalar reward, term_pen, terminated, root proprio, anchor_rel, root_err
    if (lane == 0) {
        constexpr float inv14 = 1.0f / 14.0f;
        const float dt = cfg.dt;
        float3 drp = v3_sub(ma_p, ra_p);
        float e_rpos = v3_dot(drp, drp);
        float e_rori = qw_angle_sq(ma_q, ra_q);

        float t_rpos = dt * 0.5f * expf(-e_rpos / (0.3f * 0.3f));
        float t_rori = dt * 0.5f * expf(-e_rori / (0.4f * 0.4f));
        float t_bpos = dt * 1.0f * expf(-(sum_bpos * inv14) / (0.3f * 0.3f));
        float t_bori = dt * 1.0f * expf(-(sum_bori * inv14) / (0.4f * 0.4f));
        float t_blin = dt * 1.0f * expf(-(sum_blin * inv14) / (1.0f * 1.0f));
        float t_bang = dt * 1.0f * expf(-(sum_bang * inv14) / (3.14f * 3.14f));
        float t_arat = dt * (-0.1f) * act_sq;
        float t_jlim = dt * (-2.0f) * jlim_pen;

        float rew = t_rpos + t_rori + t_bpos + t_bori + t_blin + t_bang + t_arat + t_jlim;
        out_reward[w] = g1_is_nonfinite(rew) ? 0.0f : rew;

        if (out_terms != nullptr) {
            size_t tb = (size_t)w * BM_NUM_TERMS;
            out_terms[tb + 0] = t_rpos;
            out_terms[tb + 1] = t_rori;
            out_terms[tb + 2] = t_bpos;
            out_terms[tb + 3] = t_bori;
            out_terms[tb + 4] = t_blin;
            out_terms[tb + 5] = t_bang;
            out_terms[tb + 6] = t_arat;
            out_terms[tb + 7] = t_jlim;
        }

        QuatW q_root  = qw_from_xyzw(q_next + qb + 3);
        QuatW rq_root = qw_from_xyzw(ref_qpos_cur + rqc_base + 3);
        float3 grav_b = qw_grav_b(q_root);
        float  ref_gz = qw_grav_b(rq_root).z;
        float  diff_z = q_next[qb + 2] - ref_qpos_cur[rqc_base + 2];
        float  dz     = fabsf(diff_z);
        float  dtilt  = fabsf(grav_b.z - ref_gz);

        float inv_hz = 1.0f / fmaxf(cfg.term_height - cfg.tp_dz0, 1e-6f);
        float inv_ht = 1.0f / fmaxf(cfg.term_tilt   - cfg.tp_dtilt0, 1e-6f);
        float ez = fmaxf(dz    - cfg.tp_dz0,    0.0f) * inv_hz;
        float et = fmaxf(dtilt - cfg.tp_dtilt0, 0.0f) * inv_ht;
        float tp = -cfg.tp_w * dt * (ez * ez + et * et);
        float tp_safe = g1_is_nonfinite(tp) ? 0.0f : tp;
        out_term_pen[w]   = tp_safe;
        out_terminated[w] = (dz > cfg.term_height || dtilt > cfg.term_tilt || bad_qv) ? 1.0f : 0.0f;

        if (out_terms_sum != nullptr) {
            const float invW = 1.0f / (float)num_worlds;
            s_tsum[warp][0] = t_rpos * invW;
            s_tsum[warp][1] = t_rori * invW;
            s_tsum[warp][2] = t_bpos * invW;
            s_tsum[warp][3] = t_bori * invW;
            s_tsum[warp][4] = t_blin * invW;
            s_tsum[warp][5] = t_bang * invW;
            s_tsum[warp][6] = t_arat * invW;
            s_tsum[warp][7] = t_jlim * invW;
            s_tsum[warp][8] = tp_safe * invW;
        }

        // Proprio [58..63]
        out_proprio[pb + 58] = v_next[vb + 3] * 0.5f;
        out_proprio[pb + 59] = v_next[vb + 4] * 0.5f;
        out_proprio[pb + 60] = v_next[vb + 5] * 0.5f;
        out_proprio[pb + 61] = grav_b.x;
        out_proprio[pb + 62] = grav_b.y;
        out_proprio[pb + 63] = grav_b.z;

        // Anchor relative [9]
        float3 anc_pos = qw_rot_inv(ra_q, drp);
        QuatW  anc_q   = qw_mul(qw_inv(ra_q), ma_q);
        float  anc_r6[6];
        qw_rot6d(anc_q, anc_r6);
        size_t anb = (size_t)w * BM_ANCHOR_DIM;
        out_anchor_rel[anb + 0] = anc_pos.x;
        out_anchor_rel[anb + 1] = anc_pos.y;
        out_anchor_rel[anb + 2] = anc_pos.z;
        #pragma unroll
        for (int k = 0; k < 6; ++k) out_anchor_rel[anb + 3 + k] = anc_r6[k];

        // Root error [4]
        QuatW  qy_inv = qw_inv(qw_yaw(q_root));
        float3 v_lin  = v3_make(v_next[vb + 0], v_next[vb + 1], v_next[vb + 2]);
        float3 v_loc  = qw_rot(qy_inv, v_lin);
        size_t reb = (size_t)w * BM_ROOT_ERR_DIM;
        out_root_err[reb + 0] = diff_z;
        out_root_err[reb + 1] = v_loc.x;
        out_root_err[reb + 2] = v_loc.y;
        out_root_err[reb + 3] = v_loc.z;
    }
    if (out_terms_sum != nullptr) {
        __syncthreads();
        if (warp == 0 && lane < 9) {
            float s = s_tsum[0][lane] + s_tsum[1][lane] + s_tsum[2][lane] + s_tsum[3][lane];
            atomicAdd(out_terms_sum + lane, s);
        }
    }
}

// ============================================================================
// KERNEL 2: k_bm_obs_rew_vjp (1 warp = 1 world, single-pass 14-body VJP!)
// ============================================================================
__global__ void __launch_bounds__(128)
k_bm_obs_rew_vjp(
    BMTaskCfg cfg,
    int32_t   num_worlds,
    const float*   __restrict__ q_next,              // [W, 36] xyzw
    const float*   __restrict__ v_next,              // [W, 35]
    const float*   __restrict__ xpos,                // [W, 32, 3]
    const float*   __restrict__ xquat_wxyz,          // [W, 32, 4] wxyz
    const float*   __restrict__ cvel,                // [W, 32, 6]
    const float*   __restrict__ action,              // [W, 29]
    const float*   __restrict__ prev_action,         // [W, 29]
    const float*   __restrict__ ref_qpos_cur,        // [W, 36] xyzw
    const float*   __restrict__ ref_qpos_prev,       // [W, 36] xyzw
    const float*   __restrict__ ref_qpos_next_base,  // [W, 29] or nullptr
    const float*   __restrict__ ref_body_pos,        // [W, 14, 3]
    const float*   __restrict__ ref_body_quat_wxyz,  // [W, 14, 4] wxyz
    const float*   __restrict__ ref_body_lin,        // [W, 14, 3]
    const float*   __restrict__ ref_body_ang,        // [W, 14, 3]
    const uint8_t* __restrict__ is_fresh,            // [W] or nullptr
    const float*   __restrict__ q0_override,         // [29] or nullptr
    const float*   __restrict__ scale_override,      // [29] or nullptr
    const float*   __restrict__ soft_lo_override,    // [29] or nullptr
    const float*   __restrict__ soft_hi_override,    // [29] or nullptr
    // Upstream cotangents (any may be nullptr)
    const float*   __restrict__ g_reward,            // [W] or nullptr
    const float*   __restrict__ g_term_pen,          // [W] or nullptr
    const float*   __restrict__ g_proprio,           // [W, 93] or nullptr
    const float*   __restrict__ g_anchor_rel,        // [W, 9] or nullptr
    const float*   __restrict__ g_root_err,          // [W, 4] or nullptr
    // Output gradients (any may be nullptr; non-null buffers are completely overwritten!)
    float*         __restrict__ gq_next,             // [W, 36] or nullptr
    float*         __restrict__ gv_next,             // [W, 35] or nullptr
    float*         __restrict__ gxpos,               // [W, 32, 3] or nullptr
    float*         __restrict__ gxquat_wxyz,         // [W, 32, 4] or nullptr
    float*         __restrict__ gcvel,               // [W, 32, 6] or nullptr
    float*         __restrict__ gaction,             // [W, 29] or nullptr
    float*         __restrict__ gprev_action,        // [W, 29] or nullptr
    const int32_t* __restrict__ ref_idx_cur  = nullptr,
    const int32_t* __restrict__ ref_idx_prev = nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= num_worlds) return;

    const float* q0_p      = q0_override      ? q0_override      : d_bm_consts.q0;
    const float* scale_p   = scale_override   ? scale_override   : d_bm_consts.action_scale;
    const float* soft_lo_p = soft_lo_override ? soft_lo_override : d_bm_consts.soft_lo;
    const float* soft_hi_p = soft_hi_override ? soft_hi_override : d_bm_consts.soft_hi;

    const size_t rc_idx   = (ref_idx_cur  != nullptr) ? (size_t)ref_idx_cur[w]  : (size_t)w;
    const size_t rp_idx   = (ref_idx_prev != nullptr) ? (size_t)ref_idx_prev[w] : (size_t)w;
    const size_t qb       = (size_t)w * G1_NQ;
    const size_t rqc_base = rc_idx * G1_NQ;
    const size_t rqp_base = rp_idx * G1_NQ;
    const size_t vb       = (size_t)w * G1_NV;
    const size_t ab       = (size_t)w * G1_NU;
    const size_t xp_base  = (size_t)w * G1_NUM_LINKS * 3;
    const size_t xq_base  = (size_t)w * G1_NUM_LINKS * 4;
    const size_t cv_base  = (size_t)w * G1_NUM_LINKS * 6;
    const size_t rbp_base = rc_idx * BM_NUM_BODIES * 3;
    const size_t rbq_base = rc_idx * BM_NUM_BODIES * 4;
    const size_t pb       = (size_t)w * BM_PROPRIO_DIM;
    const size_t anb      = (size_t)w * BM_ANCHOR_DIM;
    const size_t reb      = (size_t)w * BM_ROOT_ERR_DIM;

    // 1. Coalesced zero of 32-link kinematics gradient outputs + non-finite guard
    if (gxpos != nullptr) {
        gxpos[xp_base + lane * 3 + 0] = 0.0f;
        gxpos[xp_base + lane * 3 + 1] = 0.0f;
        gxpos[xp_base + lane * 3 + 2] = 0.0f;
    }
    if (gxquat_wxyz != nullptr) {
        gxquat_wxyz[xq_base + lane * 4 + 0] = 0.0f;
        gxquat_wxyz[xq_base + lane * 4 + 1] = 0.0f;
        gxquat_wxyz[xq_base + lane * 4 + 2] = 0.0f;
        gxquat_wxyz[xq_base + lane * 4 + 3] = 0.0f;
    }
    if (gcvel != nullptr) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) gcvel[cv_base + lane * 6 + c] = 0.0f;
    }
    bool bad_in = g1_is_nonfinite(q_next[qb + lane])
               || (lane < 4 && g1_is_nonfinite(q_next[qb + 32 + lane]))
               || g1_is_nonfinite(v_next[vb + lane])
               || (lane < 3 && g1_is_nonfinite(v_next[vb + 32 + lane]))
               || (lane < G1_NU && (g1_is_nonfinite(action[ab + lane]) || g1_is_nonfinite(prev_action[ab + lane])));
    if (__any_sync(G1_FULL_MASK, bad_in)) {
        if (gq_next != nullptr) {
            gq_next[qb + lane] = 0.0f;
            if (lane < 4) gq_next[qb + 32 + lane] = 0.0f;
        }
        if (gv_next != nullptr) {
            gv_next[vb + lane] = 0.0f;
            if (lane < 3) gv_next[vb + 32 + lane] = 0.0f;
        }
        if (lane < G1_NU) {
            if (gaction != nullptr)      gaction[ab + lane]      = 0.0f;
            if (gprev_action != nullptr) gprev_action[ab + lane] = 0.0f;
        }
        return;
    }
    __syncwarp();

    // 2. Anchor pose & re-anchor frame
    float3 ra_p = v3_make(
        xpos[xp_base + BM_TORSO_LID * 3 + 0],
        xpos[xp_base + BM_TORSO_LID * 3 + 1],
        xpos[xp_base + BM_TORSO_LID * 3 + 2]
    );
    QuatW  ra_q = qw_from_wxyz(xquat_wxyz + xq_base + BM_TORSO_LID * 4);
    float3 ma_p = v3_make(
        ref_body_pos[rbp_base + BM_ANCHOR_K * 3 + 0],
        ref_body_pos[rbp_base + BM_ANCHOR_K * 3 + 1],
        ref_body_pos[rbp_base + BM_ANCHOR_K * 3 + 2]
    );
    QuatW  ma_q = qw_from_wxyz(ref_body_quat_wxyz + rbq_base + BM_ANCHOR_K * 4);

    QuatW  q_rel_anc = qw_mul(ra_q, qw_inv(ma_q));
    float3 d_pos     = v3_make(ra_p.x, ra_p.y, ma_p.z);
    QuatW  d_ori     = qw_yaw(q_rel_anc);
    QuatW  q_yaw_rob = qw_yaw(ra_q);

    // 3. Single-pass 14-body forward (kept in registers per lane 0..13!)
    int    lid = 0;
    QuatW  bq = qw_zero(), rq = qw_zero(), rel_q = qw_zero();
    float3 r_off = v3_zero(), dp = v3_zero(), dl = v3_zero(), da = v3_zero();
    float  my_bpos = 0.0f, my_bori = 0.0f, my_blin = 0.0f, my_bang = 0.0f;
    if (lane < BM_NUM_BODIES) {
        lid = k_bm_link_ids[lane];
        float3 bp = v3_make(xpos[xp_base + lid * 3 + 0], xpos[xp_base + lid * 3 + 1], xpos[xp_base + lid * 3 + 2]);
        bq        = qw_from_wxyz(xquat_wxyz + xq_base + lid * 4);
        float3 ba = v3_make(cvel[cv_base + lid * 6 + 0], cvel[cv_base + lid * 6 + 1], cvel[cv_base + lid * 6 + 2]);
        float3 bl = v3_make(cvel[cv_base + lid * 6 + 3], cvel[cv_base + lid * 6 + 4], cvel[cv_base + lid * 6 + 5]);

        float3 rp = v3_make(ref_body_pos[rbp_base + lane * 3 + 0], ref_body_pos[rbp_base + lane * 3 + 1], ref_body_pos[rbp_base + lane * 3 + 2]);
        rq        = qw_from_wxyz(ref_body_quat_wxyz + rbq_base + lane * 4);
        float3 rl = v3_make(ref_body_lin[rbp_base + lane * 3 + 0], ref_body_lin[rbp_base + lane * 3 + 1], ref_body_lin[rbp_base + lane * 3 + 2]);
        float3 ra = v3_make(ref_body_ang[rbp_base + lane * 3 + 0], ref_body_ang[rbp_base + lane * 3 + 1], ref_body_ang[rbp_base + lane * 3 + 2]);

        r_off        = v3_sub(rp, ma_p);
        float3 rel_p = v3_add(d_pos, qw_rot(d_ori, r_off));
        rel_q        = qw_mul(d_ori, rq);
        dp           = v3_sub(rel_p, bp);
        dl           = v3_sub(rl, bl);
        da           = v3_sub(ra, ba);
        my_bpos      = v3_dot(dp, dp);
        my_bori      = qw_angle_sq(rel_q, bq);
        my_blin      = v3_dot(dl, dl);
        my_bang      = v3_dot(da, da);
    }
    float sum_bpos = g1_warp_sum16(my_bpos);
    float sum_bori = g1_warp_sum16(my_bori);
    float sum_blin = g1_warp_sum16(my_blin);
    float sum_bang = g1_warp_sum16(my_bang);

    float3 drp    = v3_sub(ma_p, ra_p);
    float  e_rpos = v3_dot(drp, drp);
    float  e_rori = qw_angle_sq(ma_q, ra_q);

    float gr = (g_reward != nullptr) ? g_reward[w] : 0.0f;
    if (g1_is_nonfinite(sum_bpos + sum_bori + sum_blin + sum_bang + e_rpos + e_rori) || g1_is_nonfinite(gr)) {
        gr = 0.0f;
    }

    constexpr float inv14 = 1.0f / 14.0f;
    const float dt = cfg.dt;
    float c_bpos = gr * dt * (-1.0f / (0.3f * 0.3f))   * inv14 * expf(-(sum_bpos * inv14) / (0.3f * 0.3f));
    float c_bori = gr * dt * (-1.0f / (0.4f * 0.4f))   * inv14 * expf(-(sum_bori * inv14) / (0.4f * 0.4f));
    float c_blin = gr * dt * (-1.0f / (1.0f * 1.0f))   * inv14 * expf(-(sum_blin * inv14) / (1.0f * 1.0f));
    float c_bang = gr * dt * (-1.0f / (3.14f * 3.14f)) * inv14 * expf(-(sum_bang * inv14) / (3.14f * 3.14f));
    float c_rpos = gr * dt * (-0.5f / (0.3f * 0.3f))   * expf(-e_rpos / (0.3f * 0.3f));
    float c_rori = gr * dt * (-0.5f / (0.4f * 0.4f))   * expf(-e_rori / (0.4f * 0.4f));

    // 4. Parallel 14-body backward (from registers!)
    float3 my_gdpos = v3_zero();
    QuatW  my_gdori = qw_zero();
    if (lane < BM_NUM_BODIES) {
        // bpos: c_bpos * ||rel_p - bp||^2
        float3 g_rel_p = v3_scale(dp, 2.0f * c_bpos);
        if (gxpos != nullptr) {
            gxpos[xp_base + lid * 3 + 0] = -g_rel_p.x;
            gxpos[xp_base + lid * 3 + 1] = -g_rel_p.y;
            gxpos[xp_base + lid * 3 + 2] = -g_rel_p.z;
        }
        my_gdpos = g_rel_p;
        float3 dummy_v = v3_zero();
        qw_rot_vjp(d_ori, r_off, g_rel_p, my_gdori, dummy_v);

        // bori: c_bori * angle_sq(rel_q, bq)
        QuatW g_rel_q = qw_zero(), g_bq = qw_zero();
        qw_angle_sq_vjp(rel_q, bq, c_bori, g_rel_q, g_bq);
        if (gxquat_wxyz != nullptr) {
            gxquat_wxyz[xq_base + lid * 4 + 0] = g_bq.w;
            gxquat_wxyz[xq_base + lid * 4 + 1] = g_bq.x;
            gxquat_wxyz[xq_base + lid * 4 + 2] = g_bq.y;
            gxquat_wxyz[xq_base + lid * 4 + 3] = g_bq.z;
        }
        my_gdori = qw_add(my_gdori, qw_mul(g_rel_q, qw_inv(rq)));

        // blin & bang
        if (gcvel != nullptr) {
            float3 g_ba = v3_scale(da, -2.0f * c_bang);
            float3 g_bl = v3_scale(dl, -2.0f * c_blin);
            gcvel[cv_base + lid * 6 + 0] = g_ba.x;
            gcvel[cv_base + lid * 6 + 1] = g_ba.y;
            gcvel[cv_base + lid * 6 + 2] = g_ba.z;
            gcvel[cv_base + lid * 6 + 3] = g_bl.x;
            gcvel[cv_base + lid * 6 + 4] = g_bl.y;
            gcvel[cv_base + lid * 6 + 5] = g_bl.z;
        }
    }
    float3 g_dpos = v3_make(
        g1_warp_sum16(my_gdpos.x), g1_warp_sum16(my_gdpos.y), g1_warp_sum16(my_gdpos.z)
    );
    QuatW g_dori = qw_make(
        g1_warp_sum16(my_gdori.w), g1_warp_sum16(my_gdori.x),
        g1_warp_sum16(my_gdori.y), g1_warp_sum16(my_gdori.z)
    );
    __syncwarp(); // ensure lane 7 finished writing link 17 before lane 0 accumulates

    // 5. Anchor torso gradients (re-anchoring + root tracking + anchor_rel)
    if (lane == 0) {
        float3 g_rap = v3_sub(v3_make(g_dpos.x, g_dpos.y, 0.0f), v3_scale(drp, 2.0f * c_rpos));
        QuatW  g_raq = qw_zero();

        // d_ori = qw_yaw(ra_q * inv(ma_q))
        QuatW g_qrel_anc = qw_yaw_vjp(q_rel_anc, g_dori);
        g_raq = qw_add(g_raq, qw_mul(g_qrel_anc, ma_q));

        // e_rori = angle_sq(ma_q, ra_q)
        QuatW dummy_ma = qw_zero();
        qw_angle_sq_vjp(ma_q, ra_q, c_rori, dummy_ma, g_raq);

        // anchor_rel [9]
        if (g_anchor_rel != nullptr) {
            float3 g_anc_p = v3_make(g_anchor_rel[anb + 0], g_anchor_rel[anb + 1], g_anchor_rel[anb + 2]);
            float3 g_diff_p = v3_zero();
            qw_rot_inv_vjp(ra_q, drp, g_anc_p, g_raq, g_diff_p);
            g_rap = v3_sub(g_rap, g_diff_p);

            QuatW anc_q = qw_mul(qw_inv(ra_q), ma_q);
            QuatW g_anc_q = qw_rot6d_vjp(
                anc_q,
                g_anchor_rel[anb + 3], g_anchor_rel[anb + 4], g_anchor_rel[anb + 5],
                g_anchor_rel[anb + 6], g_anchor_rel[anb + 7], g_anchor_rel[anb + 8]
            );
            QuatW g_raqi = qw_mul(g_anc_q, qw_inv(ma_q));
            g_raq = qw_add(g_raq, qw_inv(g_raqi));
        }

        if (gxpos != nullptr) {
            gxpos[xp_base + BM_TORSO_LID * 3 + 0] += g_rap.x;
            gxpos[xp_base + BM_TORSO_LID * 3 + 1] += g_rap.y;
            gxpos[xp_base + BM_TORSO_LID * 3 + 2] += g_rap.z;
        }
        if (gxquat_wxyz != nullptr) {
            gxquat_wxyz[xq_base + BM_TORSO_LID * 4 + 0] += g_raq.w;
            gxquat_wxyz[xq_base + BM_TORSO_LID * 4 + 1] += g_raq.x;
            gxquat_wxyz[xq_base + BM_TORSO_LID * 4 + 2] += g_raq.y;
            gxquat_wxyz[xq_base + BM_TORSO_LID * 4 + 3] += g_raq.z;
        }
    }

    // 6. 29-joint gradients in parallel (lanes 0..28)
    const bool fresh = (is_fresh != nullptr) ? (is_fresh[w] != 0u) : false;
    const bool use_sp_rate = (cfg.residual_action != 0) && (cfg.action_rate_setpoint != 0);
    if (lane < G1_NU) {
        float a_j  = action[ab + lane];
        float pa_j = prev_action[ab + lane];
        float q0_j = q0_p[lane];
        float sc_j = scale_p[lane];
        float chg;
        bool has_pa = true;
        if (!use_sp_rate) {
            chg = a_j - pa_j;
        } else {
            float b_next = (ref_qpos_next_base != nullptr)
                ? ref_qpos_next_base[ab + lane]
                : ref_qpos_cur[rqc_base + 7 + lane];
            if (fresh) {
                chg = a_j + (b_next - q0_j) / sc_j;
                has_pa = false;
            } else {
                float b_prev = ref_qpos_prev[rqp_base + 7 + lane];
                chg = (a_j - pa_j) + (b_next - b_prev) / sc_j;
            }
        }
        float g_act_rew = gr * dt * (-0.2f) * chg;

        float gp_q = (g_proprio != nullptr) ? g_proprio[pb + lane]      : 0.0f;
        float gp_v = (g_proprio != nullptr) ? g_proprio[pb + 29 + lane] : 0.0f;
        float gp_a = (g_proprio != nullptr) ? g_proprio[pb + 64 + lane] : 0.0f;

        float g_qj = gp_q;
        float qj = q_next[qb + 7 + lane];
        if (qj > soft_hi_p[lane]) g_qj += gr * dt * (-2.0f);
        if (qj < soft_lo_p[lane]) g_qj -= gr * dt * (-2.0f);

        if (gq_next != nullptr)      gq_next[qb + 7 + lane]  = g_qj;
        if (gv_next != nullptr)      gv_next[vb + 6 + lane]  = gp_v * 0.2f;
        if (gaction != nullptr)      gaction[ab + lane]      = g_act_rew + gp_a;
        if (gprev_action != nullptr) gprev_action[ab + lane] = has_pa ? (-g_act_rew) : 0.0f;
    }

    // 7. Root z, root quat (grav_b + term_pen + root_err yaw), and root lin/ang vel
    if (lane == 0) {
        float g_qz = (g_root_err != nullptr) ? g_root_err[reb + 0] : 0.0f;
        float3 g_grav = (g_proprio != nullptr)
            ? v3_make(g_proprio[pb + 61], g_proprio[pb + 62], g_proprio[pb + 63])
            : v3_zero();

        QuatW q_root  = qw_from_xyzw(q_next + qb + 3);
        QuatW rq_root = qw_from_xyzw(ref_qpos_cur + rqc_base + 3);
        float3 grav_b = qw_grav_b(q_root);
        float  ref_gz = qw_grav_b(rq_root).z;

        float g_tp = (g_term_pen != nullptr) ? g_term_pen[w] : 0.0f;
        if (g1_is_nonfinite(g_tp)) g_tp = 0.0f;
        if (g_tp != 0.0f && cfg.tp_w != 0.0f) {
            float diff_z = q_next[qb + 2] - ref_qpos_cur[rqc_base + 2];
            float dz = fabsf(diff_z);
            if (dz > cfg.tp_dz0) {
                float inv_hz = 1.0f / fmaxf(cfg.term_height - cfg.tp_dz0, 1e-6f);
                float sgn_z  = (diff_z > 0.0f) ? 1.0f : ((diff_z < 0.0f) ? -1.0f : 0.0f);
                g_qz += g_tp * (-2.0f * cfg.tp_w * dt * inv_hz * inv_hz) * (dz - cfg.tp_dz0) * sgn_z;
            }
            float diff_t = grav_b.z - ref_gz;
            float dtilt = fabsf(diff_t);
            if (dtilt > cfg.tp_dtilt0) {
                float inv_ht = 1.0f / fmaxf(cfg.term_tilt - cfg.tp_dtilt0, 1e-6f);
                float sgn_t  = (diff_t > 0.0f) ? 1.0f : ((diff_t < 0.0f) ? -1.0f : 0.0f);
                g_grav.z += g_tp * (-2.0f * cfg.tp_w * dt * inv_ht * inv_ht) * (dtilt - cfg.tp_dtilt0) * sgn_t;
            }
        }

        QuatW g_qroot = qw_grav_b_vjp(q_root, g_grav);

        float3 g_vlin = v3_zero();
        if (g_root_err != nullptr) {
            QuatW  qy     = qw_yaw(q_root);
            QuatW  qy_inv = qw_inv(qy);
            float3 v_lin  = v3_make(v_next[vb + 0], v_next[vb + 1], v_next[vb + 2]);
            float3 g_vloc = v3_make(g_root_err[reb + 1], g_root_err[reb + 2], g_root_err[reb + 3]);
            QuatW  g_qyi  = qw_zero();
            qw_rot_vjp(qy_inv, v_lin, g_vloc, g_qyi, g_vlin);
            g_qroot = qw_add(g_qroot, qw_yaw_vjp(q_root, qw_inv(g_qyi)));
        }

        if (gq_next != nullptr) {
            gq_next[qb + 0] = 0.0f;
            gq_next[qb + 1] = 0.0f;
            gq_next[qb + 2] = g_qz;
            // wxyz -> xyzw root quat slot in q_next[3..6]
            gq_next[qb + 3] = g_qroot.x;
            gq_next[qb + 4] = g_qroot.y;
            gq_next[qb + 5] = g_qroot.z;
            gq_next[qb + 6] = g_qroot.w;
        }
        if (gv_next != nullptr) {
            gv_next[vb + 0] = g_vlin.x;
            gv_next[vb + 1] = g_vlin.y;
            gv_next[vb + 2] = g_vlin.z;
            gv_next[vb + 3] = (g_proprio != nullptr) ? (g_proprio[pb + 58] * 0.5f) : 0.0f;
            gv_next[vb + 4] = (g_proprio != nullptr) ? (g_proprio[pb + 59] * 0.5f) : 0.0f;
            gv_next[vb + 5] = (g_proprio != nullptr) ? (g_proprio[pb + 60] * 0.5f) : 0.0f;
        }
    }
}

// ============================================================================
// KERNEL 3: EXACT ZERO-SYNC GPU MEDIAN-RELATIVE ROW CLIPPING (3-Pass Radix Select)
// ============================================================================
// Scratch layout (100% fixed-size, zero dynamic alloc, 100% CUDA-Graph-safe):
//   [0 .. 63]            MedianClipState (64 B)
//   [64 .. 16447]        hist[4096] uint32_t (16,384 B; used when N > MCLIP_SMALL_N)
//   [16448 .. +4*N]      nrm_u32[N] uint32_t (IEEE-754 order-preserving positive float bits)
static constexpr int32_t MCLIP_SMALL_N   = 16384;
static constexpr size_t  MCLIP_HIST_OFF  = 64;
static constexpr size_t  MCLIP_KEYS_OFF  = 64 + 4096 * sizeof(uint32_t); // 16,448 B

struct alignas(16) MedianClipState {
    uint32_t live_count;
    uint32_t pref_lo;
    uint32_t rem_lo;
    uint32_t pref_hi;
    uint32_t rem_hi;
    float    thr;
    float    sum_nrm;
    float    sum_removed;
    uint32_t clipped_count;
    uint32_t _pad[7];
};
static_assert(sizeof(MedianClipState) == 64, "MedianClipState must be 64 bytes");

// Parallel block scan + exact rank bucket search on 512 threads for M in {1024, 2048} bins
template <int M>
__device__ __forceinline__ void block_hist_search(
    const uint32_t* hist,
    uint32_t        rem_lo,
    uint32_t        rem_hi,
    bool            check_hi,
    uint32_t*       s_warp_tot,   // [16]
    uint32_t*       s_warp_off,   // [16]
    uint32_t*       s_found,      // [4]: b_lo, p_lo, b_hi, p_hi
    int             tid
) {
    static_assert(M == 1024 || M == 2048, "M must be 1024 or 2048");
    constexpr int E = M / 512;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;

    uint32_t c[E];
    uint32_t lsum = 0u;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        c[e] = hist[tid * E + e];
        lsum += c[e];
    }

    uint32_t winc = lsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t v = __shfl_up_sync(G1_FULL_MASK, winc, off);
        if (lane >= off) winc += v;
    }
    uint32_t wexcl = winc - lsum;
    if (lane == 31) s_warp_tot[warp_id] = winc;
    __syncthreads();

    if (warp_id == 0) {
        uint32_t wt = (lane < 16) ? s_warp_tot[lane] : 0u;
        uint32_t wt_inc = wt;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t v = __shfl_up_sync(G1_FULL_MASK, wt_inc, off);
            if (lane >= off) wt_inc += v;
        }
        if (lane < 16) s_warp_off[lane] = wt_inc - wt;
    }
    __syncthreads();

    uint32_t cur = s_warp_off[warp_id] + wexcl;
    #pragma unroll
    for (int e = 0; e < E; ++e) {
        uint32_t cnt = c[e];
        uint32_t bin = (uint32_t)(tid * E + e);
        if (cnt > 0u) {
            if (rem_lo >= cur && rem_lo < cur + cnt) {
                s_found[0] = bin;
                s_found[1] = cur;
            }
            if (check_hi && rem_hi >= cur && rem_hi < cur + cnt) {
                s_found[2] = bin;
                s_found[3] = cur;
            }
        }
        cur += cnt;
    }
    __syncthreads();
}

// Fast norm pass (1 warp per row -> 100% coalesced for D=29 or arbitrary D)
__global__ void __launch_bounds__(128)
k_mclip_norm_small(
    int32_t   N,
    int32_t   D,
    float*    __restrict__ g,
    uint32_t* __restrict__ nrm_u32
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    float* row_p = g + (size_t)row * (size_t)D;
    float sq = 0.0f;
    for (int j = lane; j < D; j += 32) {
        float v = row_p[j];
        if (g1_is_nonfinite(v)) {
            v = 0.0f;
            row_p[j] = 0.0f;
        }
        sq = fmaf(v, v, sq);
    }
    sq = g1_warp_sum(sq);
    float nrm = sqrtf(sq);
    if (g1_is_nonfinite(nrm)) {
        for (int j = lane; j < D; j += 32) row_p[j] = 0.0f;
        nrm = 0.0f;
    }
    if (lane == 0) {
        nrm_u32[row] = (nrm > 0.0f) ? __float_as_uint(nrm) : 0u;
    }
}

// 1-block exact 3-pass SMEM radix select for N <= 16384 (~4 us for N=4096!)
__global__ void __launch_bounds__(512)
k_mclip_select_small(
    int32_t          N,
    float            kappa,
    int32_t          avg_even,
    const uint32_t*  __restrict__ nrm_u32,
    MedianClipState* __restrict__ state
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_off[16];
    __shared__ float    s_warp_f[16];
    __shared__ uint32_t s_found[4];
    __shared__ uint32_t s_meta[6]; // K, pref_lo, rem_lo, pref_hi, rem_hi, same

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;

    // Pass 0: 11-bit top histogram [bits 30..20] + live_count + sum_nrm
    #pragma unroll
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    __syncthreads();

    uint32_t my_live = 0u;
    float    my_sum  = 0.0f;
    for (int i = tid; i < N; i += 512) {
        uint32_t u = nrm_u32[i];
        if (u > 0u) {
            atomicAdd(&s_hist[u >> 20], 1u);
            my_live += 1u;
            my_sum  += __uint_as_float(u);
        }
    }
    // Block reduction for live_count and sum_nrm
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_live += __shfl_xor_sync(G1_FULL_MASK, my_live, o);
        my_sum  += __shfl_xor_sync(G1_FULL_MASK, my_sum,  o);
    }
    if (lane == 0) {
        s_warp_tot[warp_id] = my_live;
        s_warp_f[warp_id]   = my_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        uint32_t wl = (lane < 16) ? s_warp_tot[lane] : 0u;
        float    wf = (lane < 16) ? s_warp_f[lane]   : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            wl += __shfl_xor_sync(G1_FULL_MASK, wl, o);
            wf += __shfl_xor_sync(G1_FULL_MASK, wf, o);
        }
        if (lane == 0) {
            s_meta[0] = wl;
            state->live_count    = wl;
            state->sum_nrm       = wf;
            state->sum_removed   = 0.0f;
            state->clipped_count = 0u;
            if (wl == 0u) {
                state->thr = INFINITY;
            }
        }
    }
    __syncthreads();

    uint32_t K = s_meta[0];
    if (K == 0u) return;

    uint32_t rem_lo = (K - 1u) >> 1;
    uint32_t rem_hi = (avg_even != 0) ? (K >> 1) : rem_lo;

    block_hist_search<2048>(s_hist, rem_lo, rem_hi, true, s_warp_tot, s_warp_off, s_found, tid);
    if (tid == 0) {
        uint32_t plo = s_found[0] << 20;
        uint32_t phi = s_found[2] << 20;
        s_meta[1] = plo;
        s_meta[2] = rem_lo - s_found[1];
        s_meta[3] = phi;
        s_meta[4] = rem_hi - s_found[3];
        s_meta[5] = (plo == phi) ? 1u : 0u;
    }
    __syncthreads();

    // Pass 1: 10-bit middle histogram [bits 19..10]
    uint32_t pref_lo = s_meta[1];
    rem_lo           = s_meta[2];
    uint32_t pref_hi = s_meta[3];
    rem_hi           = s_meta[4];
    bool     same    = (s_meta[5] != 0u);

    #pragma unroll
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += 512) {
        uint32_t u = nrm_u32[i];
        if (u > 0u) {
            uint32_t top = u & 0xFFF00000u;
            if (top == pref_lo) atomicAdd(&s_hist[(u >> 10) & 0x3FFu], 1u);
            if (!same && top == pref_hi) atomicAdd(&s_hist[1024u + ((u >> 10) & 0x3FFu)], 1u);
        }
    }
    __syncthreads();

    block_hist_search<1024>(s_hist, rem_lo, rem_hi, same, s_warp_tot, s_warp_off, s_found, tid);
    if (tid == 0) {
        s_meta[1] = pref_lo | (s_found[0] << 10);
        s_meta[2] = rem_lo - s_found[1];
        if (same) {
            s_meta[3] = pref_hi | (s_found[2] << 10);
            s_meta[4] = rem_hi - s_found[3];
        }
    }
    __syncthreads();

    if (!same) {
        block_hist_search<1024>(s_hist + 1024, rem_hi, rem_hi, false, s_warp_tot, s_warp_off, s_found, tid);
        if (tid == 0) {
            s_meta[3] = pref_hi | (s_found[0] << 10);
            s_meta[4] = rem_hi - s_found[1];
        }
        __syncthreads();
    }
    if (tid == 0) s_meta[5] = (s_meta[1] == s_meta[3]) ? 1u : 0u;
    __syncthreads();

    // Pass 2: 10-bit low histogram [bits 9..0]
    pref_lo = s_meta[1];
    rem_lo  = s_meta[2];
    pref_hi = s_meta[3];
    rem_hi  = s_meta[4];
    same    = (s_meta[5] != 0u);

    #pragma unroll
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += 512) {
        uint32_t u = nrm_u32[i];
        if (u > 0u) {
            uint32_t top = u & 0xFFFFFC00u;
            if (top == pref_lo) atomicAdd(&s_hist[u & 0x3FFu], 1u);
            if (!same && top == pref_hi) atomicAdd(&s_hist[1024u + (u & 0x3FFu)], 1u);
        }
    }
    __syncthreads();

    block_hist_search<1024>(s_hist, rem_lo, rem_hi, same, s_warp_tot, s_warp_off, s_found, tid);
    if (tid == 0) {
        s_meta[1] = pref_lo | s_found[0];
        if (same) s_meta[3] = pref_hi | s_found[2];
    }
    __syncthreads();

    if (!same) {
        block_hist_search<1024>(s_hist + 1024, rem_hi, rem_hi, false, s_warp_tot, s_warp_off, s_found, tid);
        if (tid == 0) s_meta[3] = pref_hi | s_found[0];
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t u_lo = s_meta[1];
        uint32_t u_hi = s_meta[3];
        float med = (u_lo == u_hi)
            ? __uint_as_float(u_lo)
            : 0.5f * (__uint_as_float(u_lo) + __uint_as_float(u_hi));
        float thr = kappa * med;
        state->thr = g1_is_nonfinite(thr) ? INFINITY : thr;
    }
}

// ---- Multi-block large-N path (N > 16384, e.g. 64*4096 = 262144) ----
__global__ void __launch_bounds__(256)
k_mclip_norm_hist0_large(
    int32_t          N,
    int32_t          D,
    float*           __restrict__ g,
    uint32_t*        __restrict__ nrm_u32,
    uint32_t*        __restrict__ g_hist0,  // [2048]
    MedianClipState* __restrict__ state
) {
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_live;
    __shared__ float    s_sum;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wib  = tid >> 5;
    constexpr int WPB = 8;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    if (tid == 0) { s_live = 0u; s_sum = 0.0f; }
    __syncthreads();

    const int stride = gridDim.x * WPB;
    uint32_t my_live = 0u;
    float    my_sum  = 0.0f;
    for (int row = blockIdx.x * WPB + wib; row < N; row += stride) {
        float* row_p = g + (size_t)row * (size_t)D;
        float sq = 0.0f;
        for (int j = lane; j < D; j += 32) {
            float v = row_p[j];
            if (g1_is_nonfinite(v)) {
                v = 0.0f;
                row_p[j] = 0.0f;
            }
            sq = fmaf(v, v, sq);
        }
        sq = g1_warp_sum(sq);
        float nrm = sqrtf(sq);
        if (g1_is_nonfinite(nrm)) {
            for (int j = lane; j < D; j += 32) row_p[j] = 0.0f;
            nrm = 0.0f;
        }
        if (lane == 0) {
            uint32_t u = (nrm > 0.0f) ? __float_as_uint(nrm) : 0u;
            nrm_u32[row] = u;
            if (u > 0u) {
                atomicAdd(&s_hist[u >> 20], 1u);
                my_live += 1u;
                my_sum  += nrm;
            }
        }
    }
    if (lane == 0 && my_live > 0u) {
        atomicAdd(&s_live, my_live);
        atomicAdd(&s_sum,  my_sum);
    }
    __syncthreads();

    for (int b = tid; b < 2048; b += 256) {
        uint32_t v = s_hist[b];
        if (v > 0u) atomicAdd(&g_hist0[b], v);
    }
    if (tid == 0 && s_live > 0u) {
        atomicAdd(&state->live_count, s_live);
        atomicAdd(&state->sum_nrm,    s_sum);
    }
}

__global__ void __launch_bounds__(512)
k_mclip_select_pass0_large(
    int32_t          avg_even,
    const uint32_t*  __restrict__ g_hist0,  // [2048]
    uint32_t*        __restrict__ g_hist1,  // [2048] (zeroed for pass 1)
    MedianClipState* __restrict__ state
) {
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_off[16];
    __shared__ uint32_t s_found[4];

    const int tid = threadIdx.x;
    #pragma unroll
    for (int b = tid; b < 2048; b += 512) g_hist1[b] = 0u;

    uint32_t K = state->live_count;
    if (K == 0u) {
        if (tid == 0) state->thr = INFINITY;
        return;
    }
    uint32_t rem_lo = (K - 1u) >> 1;
    uint32_t rem_hi = (avg_even != 0) ? (K >> 1) : rem_lo;

    block_hist_search<2048>(g_hist0, rem_lo, rem_hi, true, s_warp_tot, s_warp_off, s_found, tid);
    if (tid == 0) {
        state->pref_lo = s_found[0] << 20;
        state->rem_lo  = rem_lo - s_found[1];
        state->pref_hi = s_found[2] << 20;
        state->rem_hi  = rem_hi - s_found[3];
    }
}

template <int PASS>
__global__ void __launch_bounds__(256)
k_mclip_hist_pass12_large(
    int32_t                N,
    const uint32_t*        __restrict__ nrm_u32,
    const MedianClipState* __restrict__ state,
    uint32_t*              __restrict__ g_hist_out // [2048]: lo[0..1023], hi[1024..2047]
) {
    if (state->live_count == 0u) return;
    __shared__ uint32_t s_hist[2048];
    const int tid = threadIdx.x;
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const uint32_t pref_lo = state->pref_lo;
    const uint32_t pref_hi = state->pref_hi;
    const bool     same    = (pref_lo == pref_hi);
    constexpr uint32_t MASK  = (PASS == 1) ? 0xFFF00000u : 0xFFFFFC00u;
    constexpr int      SHIFT = (PASS == 1) ? 10 : 0;

    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < N; i += stride) {
        uint32_t u = nrm_u32[i];
        if (u > 0u) {
            uint32_t top = u & MASK;
            if (top == pref_lo) atomicAdd(&s_hist[(u >> SHIFT) & 0x3FFu], 1u);
            if (!same && top == pref_hi) atomicAdd(&s_hist[1024u + ((u >> SHIFT) & 0x3FFu)], 1u);
        }
    }
    __syncthreads();

    const int lim = same ? 1024 : 2048;
    for (int b = tid; b < lim; b += 256) {
        uint32_t v = s_hist[b];
        if (v > 0u) atomicAdd(&g_hist_out[b], v);
    }
}

__global__ void __launch_bounds__(512)
k_mclip_select_pass1_large(
    const uint32_t*  __restrict__ g_hist1, // [2048]
    uint32_t*        __restrict__ g_hist2, // [2048] (zeroed for pass 2)
    MedianClipState* __restrict__ state
) {
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_off[16];
    __shared__ uint32_t s_found[4];

    const int tid = threadIdx.x;
    #pragma unroll
    for (int b = tid; b < 2048; b += 512) g_hist2[b] = 0u;
    if (state->live_count == 0u) return;

    uint32_t pref_lo = state->pref_lo, rem_lo = state->rem_lo;
    uint32_t pref_hi = state->pref_hi, rem_hi = state->rem_hi;
    bool same = (pref_lo == pref_hi);

    block_hist_search<1024>(g_hist1, rem_lo, rem_hi, same, s_warp_tot, s_warp_off, s_found, tid);
    if (tid == 0) {
        state->pref_lo = pref_lo | (s_found[0] << 10);
        state->rem_lo  = rem_lo - s_found[1];
        if (same) {
            state->pref_hi = pref_hi | (s_found[2] << 10);
            state->rem_hi  = rem_hi - s_found[3];
        }
    }
    __syncthreads();

    if (!same) {
        block_hist_search<1024>(g_hist1 + 1024, rem_hi, rem_hi, false, s_warp_tot, s_warp_off, s_found, tid);
        if (tid == 0) {
            state->pref_hi = pref_hi | (s_found[0] << 10);
            state->rem_hi  = rem_hi - s_found[1];
        }
    }
}

__global__ void __launch_bounds__(512)
k_mclip_select_pass2_large(
    float            kappa,
    const uint32_t*  __restrict__ g_hist2, // [2048]
    MedianClipState* __restrict__ state
) {
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_off[16];
    __shared__ uint32_t s_found[4];
    __shared__ uint32_t s_u[2];

    const int tid = threadIdx.x;
    if (state->live_count == 0u) return;

    uint32_t pref_lo = state->pref_lo, rem_lo = state->rem_lo;
    uint32_t pref_hi = state->pref_hi, rem_hi = state->rem_hi;
    bool same = (pref_lo == pref_hi);

    block_hist_search<1024>(g_hist2, rem_lo, rem_hi, same, s_warp_tot, s_warp_off, s_found, tid);
    if (tid == 0) {
        s_u[0] = pref_lo | s_found[0];
        if (same) s_u[1] = pref_hi | s_found[2];
    }
    __syncthreads();

    if (!same) {
        block_hist_search<1024>(g_hist2 + 1024, rem_hi, rem_hi, false, s_warp_tot, s_warp_off, s_found, tid);
        if (tid == 0) s_u[1] = pref_hi | s_found[0];
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t u_lo = s_u[0], u_hi = s_u[1];
        float med = (u_lo == u_hi)
            ? __uint_as_float(u_lo)
            : 0.5f * (__uint_as_float(u_lo) + __uint_as_float(u_hi));
        float thr = kappa * med;
        state->thr = g1_is_nonfinite(thr) ? INFINITY : thr;
    }
}

// In-place row scaling + optional probe accumulation (shared by small & large paths)
__global__ void __launch_bounds__(128)
k_mclip_scale_rows(
    int32_t          N,
    int32_t          D,
    int32_t          record_probe,
    const uint32_t*  __restrict__ nrm_u32,
    MedianClipState* __restrict__ state,
    float*           __restrict__ g
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int wib  = threadIdx.x >> 5;
    const int row  = blockIdx.x * WPB + wib;
    const float thr = state->thr;

    uint32_t clipped = 0u;
    float    removed = 0.0f;

    if (row < N) {
        uint32_t u = nrm_u32[row];
        if (u > 0u) {
            float nrm = __uint_as_float(u);
            float s = fminf(1.0f, thr / (nrm + 1e-30f));
            if (s < 1.0f) {
                float* row_p = g + (size_t)row * (size_t)D;
                for (int j = lane; j < D; j += 32) {
                    row_p[j] *= s;
                }
                if (lane == 0) {
                    clipped = 1u;
                    removed = nrm * (1.0f - s);
                }
            }
        }
    }

    if (record_probe != 0) {
        __shared__ uint32_t s_cl[WPB];
        __shared__ float    s_rm[WPB];
        if (lane == 0) {
            s_cl[wib] = clipped;
            s_rm[wib] = removed;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t b_cl = 0u;
            float    b_rm = 0.0f;
            #pragma unroll
            for (int k = 0; k < WPB; ++k) {
                b_cl += s_cl[k];
                b_rm += s_rm[k];
            }
            if (b_cl > 0u) atomicAdd(&state->clipped_count, b_cl);
            if (b_rm > 0.0f) atomicAdd(&state->sum_removed, b_rm);
        }
    }
}

__global__ void __launch_bounds__(32)
k_mclip_finalize_probe(
    const MedianClipState* __restrict__ state,
    float*                 __restrict__ probe_out,
    int32_t                accumulate
) {
    if (threadIdx.x != 0) return;
    uint32_t K = state->live_count;
    float frac_cl = (K > 0u) ? ((float)state->clipped_count / (float)K) : 0.0f;
    float sum_nrm = state->sum_nrm;
    float frac_rm = (sum_nrm > 0.0f) ? (state->sum_removed / (sum_nrm + 1e-30f)) : 0.0f;
    if (accumulate != 0) {
        probe_out[0] += frac_cl;
        probe_out[1] += frac_rm;
    } else {
        probe_out[0] = frac_cl;
        probe_out[1] = frac_rm;
    }
}

// ============================================================================
// KERNEL 4: k_ctrl_of_fwd / k_ctrl_of_vjp (Clipped Setpoints + Exact Masked VJP)
// ============================================================================
__global__ void __launch_bounds__(256)
k_ctrl_of_fwd(
    int32_t      num_worlds,
    int32_t      base_is_batched,
    const float* __restrict__ action,        // [W, 29]
    const float* __restrict__ base,          // [W, 29] or [29]
    const float* __restrict__ action_scale,  // [29] or nullptr
    const float* __restrict__ ctrl_lo,       // [29] or nullptr
    const float* __restrict__ ctrl_hi,       // [29] or nullptr
    float*       __restrict__ out_ctrl       // [W, 29]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_worlds * G1_NU;
    if (idx >= total) return;
    const int j = idx % G1_NU;
    const float* sc = action_scale ? action_scale : d_bm_consts.action_scale;
    const float* lo = ctrl_lo      ? ctrl_lo      : d_bm_consts.ctrl_lo;
    const float* hi = ctrl_hi      ? ctrl_hi      : d_bm_consts.ctrl_hi;
    const float  b  = base_is_batched ? base[idx] : base[j];
    const float raw = fmaf(sc[j], action[idx], b);
    out_ctrl[idx] = fminf(fmaxf(raw, lo[j]), hi[j]);
}

__global__ void __launch_bounds__(256)
k_ctrl_of_vjp(
    int32_t      num_worlds,
    int32_t      base_is_batched,
    const float* __restrict__ action,        // [W, 29]
    const float* __restrict__ base,          // [W, 29] or [29]
    const float* __restrict__ action_scale,  // [29] or nullptr
    const float* __restrict__ ctrl_lo,       // [29] or nullptr
    const float* __restrict__ ctrl_hi,       // [29] or nullptr
    const float* __restrict__ g_ctrl,        // [W, 29]
    float*       __restrict__ g_action,      // [W, 29] or nullptr
    float*       __restrict__ g_base         // [W, 29] or nullptr (only if base_is_batched)
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_worlds * G1_NU;
    if (idx >= total) return;
    const int j = idx % G1_NU;
    const float* sc = action_scale ? action_scale : d_bm_consts.action_scale;
    const float* lo = ctrl_lo      ? ctrl_lo      : d_bm_consts.ctrl_lo;
    const float* hi = ctrl_hi      ? ctrl_hi      : d_bm_consts.ctrl_hi;
    const float  b  = base_is_batched ? base[idx] : base[j];
    const float raw = fmaf(sc[j], action[idx], b);
    const bool  in_range = (raw >= lo[j]) && (raw <= hi[j]);
    const float gc = g_ctrl[idx];
    if (g_action != nullptr) g_action[idx] = in_range ? (gc * sc[j]) : 0.0f;
    if (g_base != nullptr && base_is_batched) g_base[idx] = in_range ? gc : 0.0f;
}

__global__ void __launch_bounds__(256)
k_ctrl_of_indexed_fwd(
    int32_t        num_worlds,
    int32_t        residual_action,
    const float*   __restrict__ action,        // [W, 29]
    const int32_t* __restrict__ frame_cur,     // [W]
    const int32_t* __restrict__ ref_last,      // [F]
    const float*   __restrict__ ref_qpos,      // [F, 36]
    float*         __restrict__ out_ctrl,      // [W, 29]
    int32_t*       __restrict__ out_f_next     // [W] or nullptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_worlds * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    const int32_t fc = frame_cur[w];
    const int32_t fl = ref_last[fc];
    const int32_t fn = (fc + 1 < fl) ? (fc + 1) : fl;
    if (j == 0 && out_f_next != nullptr) out_f_next[w] = fn;
    const float b = residual_action ? ref_qpos[(size_t)fn * G1_NQ + 7 + j] : d_bm_consts.q0[j];
    const float raw = fmaf(d_bm_consts.action_scale[j], action[idx], b);
    out_ctrl[idx] = fminf(fmaxf(raw, d_bm_consts.ctrl_lo[j]), d_bm_consts.ctrl_hi[j]);
}

__global__ void __launch_bounds__(256)
k_ctrl_of_indexed_vjp(
    int32_t        num_worlds,
    int32_t        residual_action,
    const float*   __restrict__ action,        // [W, 29]
    const int32_t* __restrict__ f_next,        // [W]
    const float*   __restrict__ ref_qpos,      // [F, 36]
    const float*   __restrict__ g_ctrl,        // [W, 29]
    float*         __restrict__ g_action       // [W, 29]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_worlds * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    const float b = residual_action ? ref_qpos[(size_t)f_next[w] * G1_NQ + 7 + j] : d_bm_consts.q0[j];
    const float raw = fmaf(d_bm_consts.action_scale[j], action[idx], b);
    const bool in_range = (raw >= d_bm_consts.ctrl_lo[j]) && (raw <= d_bm_consts.ctrl_hi[j]);
    g_action[idx] = in_range ? (g_ctrl[idx] * d_bm_consts.action_scale[j]) : 0.0f;
}

// ============================================================================
// KERNEL 5: FUSED NON-DIFF POST-STEP GLUE & RESET (Collector / Eval)
// ============================================================================
__global__ void __launch_bounds__(32)
k_inc_i32(int32_t* counter) {
    if (threadIdx.x == 0) counter[0] += 1;
}

// 1 warp per world, 100% coalesced, supports in-place aliasing (out_* == *_step / *_in)!
__global__ void __launch_bounds__(128)
k_post_step_reset(
    int32_t         num_worlds,
    int32_t         max_ep,
    int32_t         enable_noise,
    uint32_t        seed,
    const int32_t*  __restrict__ step_counter_dev,    // [1] device counter (read-only here)
    const int32_t*  __restrict__ ref_last,            // [N_frames]
    const float*    __restrict__ terminated,          // [W] (>0.5f means terminated)
    const int32_t*  __restrict__ frame_in,            // [W] pre-step frame
    const int32_t*  __restrict__ ep_in,               // [W] pre-step ep
    const float*    __restrict__ q_step,              // [W, 36]
    const float*    __restrict__ v_step,              // [W, 35]
    const float*    __restrict__ ws_step,             // [W, 35] or nullptr
    const float*    __restrict__ action,              // [W, 29]
    const float*    __restrict__ proprio,             // [W, 93]
    const float*    __restrict__ anchor_rel,          // [W, 9] or nullptr
    const float*    __restrict__ hist_in,             // [W, 10, 93]
    const float*    __restrict__ friction_cur,        // [W] or nullptr
    const float*    __restrict__ enc_bias_cur,        // [W, 29] or nullptr
    const float*    __restrict__ com_cur,             // [W, 3] or nullptr
    // Reset sources
    const float*    __restrict__ rst_q,               // [W, 36]
    const float*    __restrict__ rst_v,               // [W, 35]
    const int32_t*  __restrict__ rst_frame,           // [W]
    const int32_t*  __restrict__ rst_ep,              // [W]
    const float*    __restrict__ rst_prev_a,          // [W, 29] or nullptr (defaults to 0)
    const float*    __restrict__ rst_hist,            // [W, 10, 93]
    const float*    __restrict__ rst_friction,        // [W] or nullptr
    const float*    __restrict__ rst_enc_bias,        // [W, 29] or nullptr
    const float*    __restrict__ rst_com,             // [W, 3] or nullptr
    // Outputs (may safely alias *_step / *_in / *_cur!)
    float*          __restrict__ out_done,            // [W] (0.0f or 1.0f)
    float*          __restrict__ out_clip_ended,      // [W] or nullptr
    float*          __restrict__ out_q,               // [W, 36]
    float*          __restrict__ out_v,               // [W, 35]
    float*          __restrict__ out_ws,              // [W, 35] or nullptr
    int32_t*        __restrict__ out_frame,           // [W]
    int32_t*        __restrict__ out_ep,              // [W]
    float*          __restrict__ out_prev_a,          // [W, 29]
    float*          __restrict__ out_hist,            // [W, 10, 93]
    float*          __restrict__ out_friction,        // [W] or nullptr
    float*          __restrict__ out_enc_bias,        // [W, 29] or nullptr
    float*          __restrict__ out_com,             // [W, 3] or nullptr
    float*          __restrict__ out_anchor_ori_noisy // [W, 6] or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= num_worlds) return;

    const uint32_t step = (step_counter_dev != nullptr) ? (uint32_t)step_counter_dev[0] : 0u;
    const int32_t f_in  = frame_in[w];
    const int32_t flast = ref_last[f_in];
    const int32_t f2    = (f_in + 1 < flast) ? (f_in + 1) : flast;
    const int32_t ep2   = ep_in[w] + 1;
    const bool    term  = (terminated[w] > 0.5f);
    const bool    cend  = (f2 >= flast);
    const bool    done  = term || cend || (ep2 >= max_ep);

    if (lane == 0) {
        if (out_done != nullptr)       out_done[w]       = done ? 1.0f : 0.0f;
        if (out_clip_ended != nullptr) out_clip_ended[w] = cend ? 1.0f : 0.0f;
        out_frame[w] = done ? rst_frame[w] : f2;
        out_ep[w]    = done ? rst_ep[w]    : ep2;
        if (out_friction != nullptr && friction_cur != nullptr && rst_friction != nullptr) {
            out_friction[w] = done ? rst_friction[w] : friction_cur[w];
        }
    }

    const size_t qb = (size_t)w * G1_NQ;
    const size_t vb = (size_t)w * G1_NV;
    const size_t ab = (size_t)w * G1_NU;
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t hb = (size_t)w * BM_HIST_LEN * BM_PROPRIO_DIM;

    // Select q [36], v [35], ws [35] (ws=0 on reset!), prev_a [29], enc_bias [29], com [3]
    out_q[qb + lane] = done ? rst_q[qb + lane] : q_step[qb + lane];
    if (lane < 4) out_q[qb + 32 + lane] = done ? rst_q[qb + 32 + lane] : q_step[qb + 32 + lane];

    out_v[vb + lane] = done ? rst_v[vb + lane] : v_step[vb + lane];
    if (lane < 3) out_v[vb + 32 + lane] = done ? rst_v[vb + 32 + lane] : v_step[vb + 32 + lane];

    if (out_ws != nullptr) {
        float w0 = (ws_step != nullptr) ? ws_step[vb + lane] : 0.0f;
        out_ws[vb + lane] = done ? 0.0f : w0;
        if (lane < 3) {
            float w1 = (ws_step != nullptr) ? ws_step[vb + 32 + lane] : 0.0f;
            out_ws[vb + 32 + lane] = done ? 0.0f : w1;
        }
    }

    if (lane < G1_NU) {
        float ra = (rst_prev_a != nullptr) ? rst_prev_a[ab + lane] : 0.0f;
        out_prev_a[ab + lane] = done ? ra : action[ab + lane];
        if (out_enc_bias != nullptr && enc_bias_cur != nullptr && rst_enc_bias != nullptr) {
            out_enc_bias[ab + lane] = done ? rst_enc_bias[ab + lane] : enc_bias_cur[ab + lane];
        }
    }

    if (lane < 3 && out_com != nullptr && com_cur != nullptr && rst_com != nullptr) {
        size_t cb = (size_t)w * 3 + lane;
        out_com[cb] = done ? rst_com[cb] : com_cur[cb];
    }

    // Shift hist[w, 10, 93] left & append noisy proprio (or copy rst_hist if done).
    // Safe even when out_hist == hist_in because each thread handles fixed j strictly t = 0..8!
    for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
        if (done) {
            #pragma unroll
            for (int t = 0; t < BM_HIST_LEN; ++t) {
                out_hist[hb + t * BM_PROPRIO_DIM + j] = rst_hist[hb + t * BM_PROPRIO_DIM + j];
            }
        } else {
            #pragma unroll
            for (int t = 0; t < BM_HIST_LEN - 1; ++t) {
                out_hist[hb + t * BM_PROPRIO_DIM + j] = hist_in[hb + (t + 1) * BM_PROPRIO_DIM + j];
            }
            float p_val = proprio[pb + j];
            if (enable_noise != 0) {
                float lim = proprio_noise_lim(j);
                if (lim > 0.0f) {
                    p_val += lim * rng_unif_pm1(rng_u32(seed, step, (uint32_t)w, (uint32_t)j));
                }
            }
            out_hist[hb + (BM_HIST_LEN - 1) * BM_PROPRIO_DIM + j] = p_val;
        }
    }

    // Optional noisy anchor orientation [6] (anchor_rel[3..8] +- 0.05)
    if (out_anchor_ori_noisy != nullptr && anchor_rel != nullptr && lane < 6) {
        float val = anchor_rel[(size_t)w * BM_ANCHOR_DIM + 3 + lane];
        if (enable_noise != 0) {
            val += 0.05f * rng_unif_pm1(rng_u32(seed, step, (uint32_t)w, (uint32_t)(100 + lane)));
        }
        out_anchor_ori_noisy[(size_t)w * 6 + lane] = val;
    }
}

// ============================================================================
// KERNEL 6: DIFFERENTIABLE BPTT HIST UPDATE (Gradients flow through continuing
//           envs' hist & proprio and zero cleanly across episode resets!)
// ============================================================================
__global__ void __launch_bounds__(128)
k_hist_update_fwd(
    int32_t        num_worlds,
    int32_t        enable_noise,
    uint32_t       seed,
    const int32_t* __restrict__ step_counter_dev, // [1] or nullptr
    const float*   __restrict__ hist_in,          // [W, 10, 93]
    const float*   __restrict__ proprio,          // [W, 93]
    const float*   __restrict__ rst_hist,         // [W, 10, 93]
    const float*   __restrict__ done_mask,        // [W] (>0.5f means reset)
    float*         __restrict__ hist_out          // [W, 10, 93] (must not alias hist_in for autograd)
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= num_worlds) return;

    const uint32_t step = (step_counter_dev != nullptr) ? (uint32_t)step_counter_dev[0] : 0u;
    const bool done = (done_mask != nullptr) ? (done_mask[w] > 0.5f) : false;
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t hb = (size_t)w * BM_HIST_LEN * BM_PROPRIO_DIM;

    for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
        if (done) {
            #pragma unroll
            for (int t = 0; t < BM_HIST_LEN; ++t) {
                hist_out[hb + t * BM_PROPRIO_DIM + j] = rst_hist[hb + t * BM_PROPRIO_DIM + j];
            }
        } else {
            #pragma unroll
            for (int t = 0; t < BM_HIST_LEN - 1; ++t) {
                hist_out[hb + t * BM_PROPRIO_DIM + j] = hist_in[hb + (t + 1) * BM_PROPRIO_DIM + j];
            }
            float p_val = proprio[pb + j];
            if (enable_noise != 0) {
                float lim = proprio_noise_lim(j);
                if (lim > 0.0f) {
                    p_val += lim * rng_unif_pm1(rng_u32(seed, step, (uint32_t)w, (uint32_t)j));
                }
            }
            hist_out[hb + (BM_HIST_LEN - 1) * BM_PROPRIO_DIM + j] = p_val;
        }
    }
}

__global__ void __launch_bounds__(128)
k_hist_update_vjp(
    int32_t      num_worlds,
    const float* __restrict__ g_hist_out, // [W, 10, 93]
    const float* __restrict__ done_mask,  // [W] (>0.5f means reset)
    float*       __restrict__ g_hist_in,  // [W, 10, 93] or nullptr
    float*       __restrict__ g_proprio   // [W, 93] or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= num_worlds) return;

    const float keep = (done_mask != nullptr && done_mask[w] > 0.5f) ? 0.0f : 1.0f;
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t hb = (size_t)w * BM_HIST_LEN * BM_PROPRIO_DIM;

    for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
        if (g_hist_in != nullptr) {
            g_hist_in[hb + j] = 0.0f; // frame 0 was shifted out
            #pragma unroll
            for (int t = 0; t < BM_HIST_LEN - 1; ++t) {
                g_hist_in[hb + (t + 1) * BM_PROPRIO_DIM + j] = keep * g_hist_out[hb + t * BM_PROPRIO_DIM + j];
            }
        }
        if (g_proprio != nullptr) {
            g_proprio[pb + j] = keep * g_hist_out[hb + (BM_HIST_LEN - 1) * BM_PROPRIO_DIM + j];
        }
    }
}

} // namespace bm_task

// ============================================================================
// EXTERN "C" LAUNCH WRAPPERS (Zero host sync, zero host malloc, CUDA-Graph-safe)
// ============================================================================

extern "C" int g1_launch_bm_obs_rew_fwd(
    const BMTaskCfg* cfg,
    int32_t num_worlds,
    const float* q_next,
    const float* v_next,
    const float* xpos,
    const float* xquat_wxyz,
    const float* cvel,
    const float* action,
    const float* prev_action,
    const float* enc_bias,
    const float* ref_qpos_cur,
    const float* ref_qpos_prev,
    const float* ref_qpos_next_base,
    const float* ref_body_pos,
    const float* ref_body_quat_wxyz,
    const float* ref_body_lin,
    const float* ref_body_ang,
    const uint8_t* is_fresh,
    const float* q0_override,
    const float* scale_override,
    const float* soft_lo_override,
    const float* soft_hi_override,
    float* out_reward,
    float* out_term_pen,
    float* out_terminated,
    float* out_proprio,
    float* out_anchor_rel,
    float* out_root_err,
    float* out_terms,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_bm_obs_rew_fwd<<<grid, 32 * WPB, 0, stream>>>(
        *cfg, num_worlds,
        q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action, enc_bias,
        ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
        ref_body_pos, ref_body_quat_wxyz, ref_body_lin, ref_body_ang, is_fresh,
        q0_override, scale_override, soft_lo_override, soft_hi_override,
        out_reward, out_term_pen, out_terminated,
        out_proprio, out_anchor_rel, out_root_err, out_terms
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bm_obs_rew_vjp(
    const BMTaskCfg* cfg,
    int32_t num_worlds,
    const float* q_next,
    const float* v_next,
    const float* xpos,
    const float* xquat_wxyz,
    const float* cvel,
    const float* action,
    const float* prev_action,
    const float* ref_qpos_cur,
    const float* ref_qpos_prev,
    const float* ref_qpos_next_base,
    const float* ref_body_pos,
    const float* ref_body_quat_wxyz,
    const float* ref_body_lin,
    const float* ref_body_ang,
    const uint8_t* is_fresh,
    const float* q0_override,
    const float* scale_override,
    const float* soft_lo_override,
    const float* soft_hi_override,
    const float* g_reward,
    const float* g_term_pen,
    const float* g_proprio,
    const float* g_anchor_rel,
    const float* g_root_err,
    float* gq_next,
    float* gv_next,
    float* gxpos,
    float* gxquat_wxyz,
    float* gcvel,
    float* gaction,
    float* gprev_action,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_bm_obs_rew_vjp<<<grid, 32 * WPB, 0, stream>>>(
        *cfg, num_worlds,
        q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action,
        ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
        ref_body_pos, ref_body_quat_wxyz, ref_body_lin, ref_body_ang, is_fresh,
        q0_override, scale_override, soft_lo_override, soft_hi_override,
        g_reward, g_term_pen, g_proprio, g_anchor_rel, g_root_err,
        gq_next, gv_next, gxpos, gxquat_wxyz, gcvel, gaction, gprev_action
    );
    return (int)cudaGetLastError();
}

extern "C" size_t g1_median_clip_scratch_bytes(int32_t max_rows) {
    size_t n_pad = ((size_t)(max_rows > 0 ? max_rows : 1) + 3u) & ~size_t(3u);
    return bm_task::MCLIP_KEYS_OFF + n_pad * sizeof(uint32_t);
}

extern "C" int g1_launch_median_clip_rows(
    int32_t      num_rows,
    int32_t      dim,
    float        kappa,
    int32_t      avg_even,
    float*       g,
    uint8_t*     scratch_buf,
    float*       probe_out,
    int32_t      accumulate_probe,
    cudaStream_t stream
) {
    if (num_rows <= 0 || dim <= 0) return 0;
    auto* state   = reinterpret_cast<bm_task::MedianClipState*>(scratch_buf);
    auto* hist0   = reinterpret_cast<uint32_t*>(scratch_buf + bm_task::MCLIP_HIST_OFF);
    auto* hist1   = hist0 + 2048;
    auto* nrm_u32 = reinterpret_cast<uint32_t*>(scratch_buf + bm_task::MCLIP_KEYS_OFF);

    if (num_rows <= bm_task::MCLIP_SMALL_N) {
        constexpr int WPB = 4;
        int grid = (num_rows + WPB - 1) / WPB;
        bm_task::k_mclip_norm_small<<<grid, 32 * WPB, 0, stream>>>(num_rows, dim, g, nrm_u32);
        bm_task::k_mclip_select_small<<<1, 512, 0, stream>>>(num_rows, kappa, avg_even, nrm_u32, state);
        bm_task::k_mclip_scale_rows<<<grid, 32 * WPB, 0, stream>>>(
            num_rows, dim, (probe_out != nullptr) ? 1 : 0, nrm_u32, state, g
        );
    } else {
        // Zero state + hist0 in one async memset (CUDA-Graph-capturable!)
        cudaError_t ce = cudaMemsetAsync(
            scratch_buf, 0, bm_task::MCLIP_HIST_OFF + 2048 * sizeof(uint32_t), stream
        );
        if (ce != cudaSuccess) return (int)ce;

        int blocks_norm = (num_rows + 7) / 8;
        if (blocks_norm > 512) blocks_norm = 512;
        bm_task::k_mclip_norm_hist0_large<<<blocks_norm, 256, 0, stream>>>(
            num_rows, dim, g, nrm_u32, hist0, state
        );
        bm_task::k_mclip_select_pass0_large<<<1, 512, 0, stream>>>(avg_even, hist0, hist1, state);

        int blocks_hist = (num_rows + 255) / 256;
        if (blocks_hist > 512) blocks_hist = 512;
        bm_task::k_mclip_hist_pass12_large<1><<<blocks_hist, 256, 0, stream>>>(
            num_rows, nrm_u32, state, hist1
        );
        bm_task::k_mclip_select_pass1_large<<<1, 512, 0, stream>>>(hist1, hist0, state);
        bm_task::k_mclip_hist_pass12_large<2><<<blocks_hist, 256, 0, stream>>>(
            num_rows, nrm_u32, state, hist0
        );
        bm_task::k_mclip_select_pass2_large<<<1, 512, 0, stream>>>(kappa, hist0, state);

        constexpr int WPB = 4;
        int grid_scale = (num_rows + WPB - 1) / WPB;
        bm_task::k_mclip_scale_rows<<<grid_scale, 32 * WPB, 0, stream>>>(
            num_rows, dim, (probe_out != nullptr) ? 1 : 0, nrm_u32, state, g
        );
    }

    if (probe_out != nullptr) {
        bm_task::k_mclip_finalize_probe<<<1, 32, 0, stream>>>(state, probe_out, accumulate_probe);
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_ctrl_of_fwd(
    int32_t      num_worlds,
    int32_t      base_is_batched,
    const float* action,
    const float* base,
    const float* action_scale,
    const float* ctrl_lo,
    const float* ctrl_hi,
    float*       out_ctrl,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    int total = num_worlds * G1_NU;
    int grid  = (total + 255) / 256;
    bm_task::k_ctrl_of_fwd<<<grid, 256, 0, stream>>>(
        num_worlds, base_is_batched, action, base, action_scale, ctrl_lo, ctrl_hi, out_ctrl
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_ctrl_of_vjp(
    int32_t      num_worlds,
    int32_t      base_is_batched,
    const float* action,
    const float* base,
    const float* action_scale,
    const float* ctrl_lo,
    const float* ctrl_hi,
    const float* g_ctrl,
    float*       g_action,
    float*       g_base,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    int total = num_worlds * G1_NU;
    int grid  = (total + 255) / 256;
    bm_task::k_ctrl_of_vjp<<<grid, 256, 0, stream>>>(
        num_worlds, base_is_batched, action, base, action_scale, ctrl_lo, ctrl_hi, g_ctrl, g_action, g_base
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_post_step_reset(
    int32_t        num_worlds,
    int32_t        max_ep,
    int32_t        enable_noise,
    uint32_t       seed,
    int32_t*       step_counter_dev,
    const int32_t* ref_last,
    const float*   terminated,
    const int32_t* frame_in,
    const int32_t* ep_in,
    const float*   q_step,
    const float*   v_step,
    const float*   ws_step,
    const float*   action,
    const float*   proprio,
    const float*   anchor_rel,
    const float*   hist_in,
    const float*   friction_cur,
    const float*   enc_bias_cur,
    const float*   com_cur,
    const float*   rst_q,
    const float*   rst_v,
    const int32_t* rst_frame,
    const int32_t* rst_ep,
    const float*   rst_prev_a,
    const float*   rst_hist,
    const float*   rst_friction,
    const float*   rst_enc_bias,
    const float*   rst_com,
    float*         out_done,
    float*         out_clip_ended,
    float*         out_q,
    float*         out_v,
    float*         out_ws,
    int32_t*       out_frame,
    int32_t*       out_ep,
    float*         out_prev_a,
    float*         out_hist,
    float*         out_friction,
    float*         out_enc_bias,
    float*         out_com,
    float*         out_anchor_ori_noisy,
    cudaStream_t   stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_post_step_reset<<<grid, 32 * WPB, 0, stream>>>(
        num_worlds, max_ep, enable_noise, seed, step_counter_dev,
        ref_last, terminated, frame_in, ep_in,
        q_step, v_step, ws_step, action, proprio, anchor_rel, hist_in,
        friction_cur, enc_bias_cur, com_cur,
        rst_q, rst_v, rst_frame, rst_ep, rst_prev_a, rst_hist,
        rst_friction, rst_enc_bias, rst_com,
        out_done, out_clip_ended, out_q, out_v, out_ws, out_frame, out_ep, out_prev_a, out_hist,
        out_friction, out_enc_bias, out_com, out_anchor_ori_noisy
    );
    if (step_counter_dev != nullptr) {
        bm_task::k_inc_i32<<<1, 32, 0, stream>>>(step_counter_dev);
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_hist_update_fwd(
    int32_t      num_worlds,
    int32_t      enable_noise,
    uint32_t     seed,
    int32_t*     step_counter_dev,
    const float* hist_in,
    const float* proprio,
    const float* rst_hist,
    const float* done_mask,
    float*       hist_out,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_hist_update_fwd<<<grid, 32 * WPB, 0, stream>>>(
        num_worlds, enable_noise, seed, step_counter_dev,
        hist_in, proprio, rst_hist, done_mask, hist_out
    );
    if (step_counter_dev != nullptr) {
        bm_task::k_inc_i32<<<1, 32, 0, stream>>>(step_counter_dev);
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bm_obs_rew_indexed_fwd(
    const BMTaskCfg* cfg,
    int32_t num_worlds,
    const float* q_next,
    const float* v_next,
    const float* xpos,
    const float* xquat_wxyz,
    const float* cvel,
    const float* action,
    const float* prev_action,
    const float* enc_bias,
    const float* ref_qpos_table,
    const float* ref_body_pos_table,
    const float* ref_body_quat_table,
    const float* ref_body_lin_table,
    const float* ref_body_ang_table,
    const int32_t* ref_idx_cur,
    const int32_t* ref_idx_prev,
    const uint8_t* is_fresh,
    float* out_reward,
    float* out_term_pen,
    float* out_terminated,
    float* out_proprio,
    float* out_anchor_rel,
    float* out_root_err,
    float* out_terms,
    float* out_terms_sum,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_bm_obs_rew_fwd<<<grid, 32 * WPB, 0, stream>>>(
        *cfg, num_worlds,
        q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action, enc_bias,
        ref_qpos_table, ref_qpos_table, nullptr,
        ref_body_pos_table, ref_body_quat_table, ref_body_lin_table, ref_body_ang_table, is_fresh,
        nullptr, nullptr, nullptr, nullptr,
        out_reward, out_term_pen, out_terminated,
        out_proprio, out_anchor_rel, out_root_err, out_terms,
        ref_idx_cur, ref_idx_prev, out_terms_sum
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bm_obs_rew_indexed_vjp(
    const BMTaskCfg* cfg,
    int32_t num_worlds,
    const float* q_next,
    const float* v_next,
    const float* xpos,
    const float* xquat_wxyz,
    const float* cvel,
    const float* action,
    const float* prev_action,
    const float* ref_qpos_table,
    const float* ref_body_pos_table,
    const float* ref_body_quat_table,
    const float* ref_body_lin_table,
    const float* ref_body_ang_table,
    const int32_t* ref_idx_cur,
    const int32_t* ref_idx_prev,
    const uint8_t* is_fresh,
    const float* g_reward,
    const float* g_term_pen,
    const float* g_proprio,
    const float* g_anchor_rel,
    const float* g_root_err,
    float* gq_next,
    float* gv_next,
    float* gxpos,
    float* gxquat_wxyz,
    float* gcvel,
    float* gaction,
    float* gprev_action,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_bm_obs_rew_vjp<<<grid, 32 * WPB, 0, stream>>>(
        *cfg, num_worlds,
        q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action,
        ref_qpos_table, ref_qpos_table, nullptr,
        ref_body_pos_table, ref_body_quat_table, ref_body_lin_table, ref_body_ang_table, is_fresh,
        nullptr, nullptr, nullptr, nullptr,
        g_reward, g_term_pen, g_proprio, g_anchor_rel, g_root_err,
        gq_next, gv_next, gxpos, gxquat_wxyz, gcvel, gaction, gprev_action,
        ref_idx_cur, ref_idx_prev
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_ctrl_of_indexed_fwd(
    int32_t        num_worlds,
    int32_t        residual_action,
    const float*   action,
    const int32_t* frame_cur,
    const int32_t* ref_last,
    const float*   ref_qpos,
    float*         out_ctrl,
    int32_t*       out_f_next,
    cudaStream_t   stream
) {
    if (num_worlds <= 0) return 0;
    int total = num_worlds * G1_NU;
    int grid  = (total + 255) / 256;
    bm_task::k_ctrl_of_indexed_fwd<<<grid, 256, 0, stream>>>(
        num_worlds, residual_action, action, frame_cur, ref_last, ref_qpos, out_ctrl, out_f_next
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_ctrl_of_indexed_vjp(
    int32_t        num_worlds,
    int32_t        residual_action,
    const float*   action,
    const int32_t* f_next,
    const float*   ref_qpos,
    const float*   g_ctrl,
    float*         g_action,
    cudaStream_t   stream
) {
    if (num_worlds <= 0) return 0;
    int total = num_worlds * G1_NU;
    int grid  = (total + 255) / 256;
    bm_task::k_ctrl_of_indexed_vjp<<<grid, 256, 0, stream>>>(
        num_worlds, residual_action, action, f_next, ref_qpos, g_ctrl, g_action
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_hist_update_vjp(
    int32_t      num_worlds,
    const float* g_hist_out,
    const float* done_mask,
    float*       g_hist_in,
    float*       g_proprio,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_hist_update_vjp<<<grid, 32 * WPB, 0, stream>>>(
        num_worlds, g_hist_out, done_mask, g_hist_in, g_proprio
    );
    return (int)cudaGetLastError();
}

// ============================================================================
// V3 FUSED KINEMATICS + INDEXED BEYOND-MIMIC OBS/REW (ZERO xpos/xquat/cvel HBM!)
// ============================================================================
namespace bm_task {

__global__ void __launch_bounds__(128)
k_kin_bm_obs_rew_indexed_fwd(
    BMTaskCfg cfg,
    int32_t   num_worlds,
    int32_t   with_term_penalty,
    const float*   __restrict__ q_next,              // [W, 36] xyzw
    const float*   __restrict__ v_next,              // [W, 35]
    const float*   __restrict__ action,              // [W, 29]
    const float*   __restrict__ prev_action,         // [W, 29]
    const float*   __restrict__ enc_bias,            // [W, 29] or nullptr
    const float*   __restrict__ ref_qpos_table,      // [F, 36]
    const float*   __restrict__ ref_body_pos_table,  // [F, 14, 3]
    const float*   __restrict__ ref_body_quat_table, // [F, 14, 4] wxyz
    const float*   __restrict__ ref_body_lin_table,  // [F, 14, 3]
    const float*   __restrict__ ref_body_ang_table,  // [F, 14, 3]
    const int32_t* __restrict__ ref_idx_cur,         // [W]
    const int32_t* __restrict__ ref_idx_prev,        // [W]
    const uint8_t* __restrict__ is_fresh,            // [W] or nullptr
    float*         __restrict__ out_reward,          // [W] (includes tp when with_term_penalty!=0)
    float*         __restrict__ out_terminated,      // [W]
    float*         __restrict__ out_proprio,         // [W, 93]
    float*         __restrict__ out_anchor_rel,      // [W, 9]
    float*         __restrict__ out_root_err,        // [W, 4]
    float*         __restrict__ out_terms_sum,       // [9] or nullptr
    float*         __restrict__ out_mberr = nullptr  // [W, 239] or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w    = blockIdx.x * WPB + warp;

    __shared__ float s_q[WPB][G1_NQ];
    __shared__ float s_v[WPB][G1_NV];
    __shared__ float s_Q[WPB][G1_NB][4];
    __shared__ float s_X[WPB][G1_NB][3];
    __shared__ float s_W[WPB][G1_NB][3];
    __shared__ float s_V[WPB][G1_NB][3];
    __shared__ float s_tsum[WPB][9];

    if (out_terms_sum != nullptr && lane < 9) {
        s_tsum[warp][lane] = 0.0f;
    }
    if (w >= num_worlds) {
        if (out_terms_sum != nullptr) {
            __syncthreads();
            if (warp == 0 && lane < 9) {
                float s = s_tsum[0][lane] + s_tsum[1][lane] + s_tsum[2][lane] + s_tsum[3][lane];
                atomicAdd(out_terms_sum + lane, s);
            }
        }
        return;
    }

    const size_t qb = (size_t)w * G1_NQ;
    const size_t vb = (size_t)w * G1_NV;
    float q_l = q_next[qb + lane];
    float q_h = (lane < 4) ? q_next[qb + 32 + lane] : 0.0f;
    float v_l = v_next[vb + lane];
    float v_h = (lane < 3) ? v_next[vb + 32 + lane] : 0.0f;
    s_q[warp][lane] = q_l;
    if (lane < 4) s_q[warp][32 + lane] = q_h;
    s_v[warp][lane] = v_l;
    if (lane < 3) s_v[warp][32 + lane] = v_h;
    __syncwarp();

    bool bad_qv = __any_sync(
        G1_FULL_MASK,
        g1_is_nonfinite(q_l) || (lane < 4 && g1_is_nonfinite(q_h)) ||
        g1_is_nonfinite(v_l) || (lane < 3 && g1_is_nonfinite(v_h))
    );

    // 1. Forward kinematics in shared memory (NO subtree_com, NO xpos/xquat/cvel HBM!)
    float s_ang = 0.0f, c_ang = 1.0f;
    if (lane >= 1 && lane < G1_NB) {
        sincosf(0.5f * s_q[warp][6 + lane], &s_ang, &c_ang);
    }
    if (lane == 0) {
        float4 Q0 = q4_norm(make_float4(s_q[warp][3], s_q[warp][4], s_q[warp][5], s_q[warp][6]));
        s_Q[warp][0][0] = Q0.x; s_Q[warp][0][1] = Q0.y;
        s_Q[warp][0][2] = Q0.z; s_Q[warp][0][3] = Q0.w;
        s_X[warp][0][0] = s_q[warp][0];
        s_X[warp][0][1] = s_q[warp][1];
        s_X[warp][0][2] = s_q[warp][2];
        float3 W0 = q4_rot(Q0, v3_make(s_v[warp][3], s_v[warp][4], s_v[warp][5]));
        s_W[warp][0][0] = W0.x; s_W[warp][0][1] = W0.y; s_W[warp][0][2] = W0.z;
        s_V[warp][0][0] = s_v[warp][0];
        s_V[warp][0][1] = s_v[warp][1];
        s_V[warp][0][2] = s_v[warp][2];
    }
    __syncwarp();

    const int num_layers = d_g1_model.num_layers;
    for (int layer = 1; layer < num_layers; ++layer) {
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        int b = (idx < end) ? d_g1_model.layer_bodies[idx] : 0;
        float sb = __shfl_sync(G1_FULL_MASK, s_ang, b);
        float cb = __shfl_sync(G1_FULL_MASK, c_ang, b);
        if (idx < end) {
            int P = d_g1_model.parent[b];
            float4 Qp = make_float4(s_Q[warp][P][0], s_Q[warp][P][1], s_Q[warp][P][2], s_Q[warp][P][3]);
            float3 Xp = v3_make(s_X[warp][P][0], s_X[warp][P][1], s_X[warp][P][2]);
            float3 Wp = v3_make(s_W[warp][P][0], s_W[warp][P][1], s_W[warp][P][2]);
            float3 Vp = v3_make(s_V[warp][P][0], s_V[warp][P][1], s_V[warp][P][2]);
            G1Float4 p2jq = d_g1_model.p2j_quat[b];
            G1Float4 p2jp = d_g1_model.p2j_pos[b];
            int ax = d_g1_model.axis_id[b];
            float4 Qb = q4_mul_cardinal(q4_mul(Qp, make_float4(p2jq.x, p2jq.y, p2jq.z, p2jq.w)), ax, sb, cb);
            float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
            float3 Xb = v3_add(Xp, r);
            float3 zw = q4_col(Qb, ax);
            float3 Wb = v3_fma(zw, s_v[warp][5 + b], Wp);
            float3 Vb = v3_add(Vp, v3_cross(Wp, r));
            s_Q[warp][b][0] = Qb.x; s_Q[warp][b][1] = Qb.y;
            s_Q[warp][b][2] = Qb.z; s_Q[warp][b][3] = Qb.w;
            s_X[warp][b][0] = Xb.x; s_X[warp][b][1] = Xb.y; s_X[warp][b][2] = Xb.z;
            s_W[warp][b][0] = Wb.x; s_W[warp][b][1] = Wb.y; s_W[warp][b][2] = Wb.z;
            s_V[warp][b][0] = Vb.x; s_V[warp][b][1] = Vb.y; s_V[warp][b][2] = Vb.z;
        }
        __syncwarp();
    }

    // 2. BeyondMimic obs + reward directly from shared memory!
    const size_t rc_idx   = (size_t)ref_idx_cur[w];
    const size_t rp_idx   = (size_t)ref_idx_prev[w];
    const size_t rqc_base = rc_idx * G1_NQ;
    const size_t rqp_base = rp_idx * G1_NQ;
    const size_t ab       = (size_t)w * G1_NU;
    const size_t rbp_base = rc_idx * BM_NUM_BODIES * 3;
    const size_t rbq_base = rc_idx * BM_NUM_BODIES * 4;
    const size_t pb       = (size_t)w * BM_PROPRIO_DIM;

    constexpr int B_TORSO = BM_TORSO_LID - 2;
    float3 ra_p = v3_make(s_X[warp][B_TORSO][0], s_X[warp][B_TORSO][1], s_X[warp][B_TORSO][2]);
    QuatW  ra_q = qw_make(s_Q[warp][B_TORSO][3], s_Q[warp][B_TORSO][0], s_Q[warp][B_TORSO][1], s_Q[warp][B_TORSO][2]);
    float3 ma_p = v3_make(
        ref_body_pos_table[rbp_base + BM_ANCHOR_K * 3 + 0],
        ref_body_pos_table[rbp_base + BM_ANCHOR_K * 3 + 1],
        ref_body_pos_table[rbp_base + BM_ANCHOR_K * 3 + 2]
    );
    QuatW  ma_q = qw_from_wxyz(ref_body_quat_table + rbq_base + BM_ANCHOR_K * 4);

    float3 d_pos = v3_make(ra_p.x, ra_p.y, ma_p.z);
    QuatW  d_ori = qw_yaw(qw_mul(ra_q, qw_inv(ma_q)));
    QuatW  q_yaw_rob = qw_yaw(ra_q);

    float my_bpos = 0.0f, my_bori = 0.0f, my_blin = 0.0f, my_bang = 0.0f;
    if (lane < BM_NUM_BODIES) {
        int b = k_bm_link_ids[lane] - 2;
        float3 bp = v3_make(s_X[warp][b][0], s_X[warp][b][1], s_X[warp][b][2]);
        QuatW  bq = qw_make(s_Q[warp][b][3], s_Q[warp][b][0], s_Q[warp][b][1], s_Q[warp][b][2]);
        float3 ba = v3_make(s_W[warp][b][0], s_W[warp][b][1], s_W[warp][b][2]);
        float3 bl = v3_make(s_V[warp][b][0], s_V[warp][b][1], s_V[warp][b][2]);

        float3 rp = v3_make(ref_body_pos_table[rbp_base + lane * 3 + 0], ref_body_pos_table[rbp_base + lane * 3 + 1], ref_body_pos_table[rbp_base + lane * 3 + 2]);
        QuatW  rq = qw_from_wxyz(ref_body_quat_table + rbq_base + lane * 4);
        float3 rl = v3_make(ref_body_lin_table[rbp_base + lane * 3 + 0], ref_body_lin_table[rbp_base + lane * 3 + 1], ref_body_lin_table[rbp_base + lane * 3 + 2]);
        float3 ra = v3_make(ref_body_ang_table[rbp_base + lane * 3 + 0], ref_body_ang_table[rbp_base + lane * 3 + 1], ref_body_ang_table[rbp_base + lane * 3 + 2]);

        float3 rel_p = v3_add(d_pos, qw_rot(d_ori, v3_sub(rp, ma_p)));
        QuatW  rel_q = qw_mul(d_ori, rq);
        float3 dp = v3_sub(rel_p, bp);
        float3 dl = v3_sub(rl, bl);
        float3 da = v3_sub(ra, ba);
        my_bpos = v3_dot(dp, dp);
        my_bori = qw_angle_sq(rel_q, bq);
        my_blin = v3_dot(dl, dl);
        my_bang = v3_dot(da, da);

        if (out_mberr != nullptr) {
            const size_t mbb = (size_t)w * BM_MBERR_DIM;
            float3 eb_pos = qw_rot_inv(q_yaw_rob, dp);
            out_mberr[mbb + lane * 3 + 0] = eb_pos.x;
            out_mberr[mbb + lane * 3 + 1] = eb_pos.y;
            out_mberr[mbb + lane * 3 + 2] = eb_pos.z;

            QuatW q_eb = qw_mul(qw_inv(bq), rel_q);
            float eb_r6[6];
            qw_rot6d(q_eb, eb_r6);
            #pragma unroll
            for (int c = 0; c < 6; ++c) out_mberr[mbb + 42 + lane * 6 + c] = eb_r6[c];

            float3 eb_lin = qw_rot_inv(q_yaw_rob, dl);
            out_mberr[mbb + 126 + lane * 3 + 0] = eb_lin.x;
            out_mberr[mbb + 126 + lane * 3 + 1] = eb_lin.y;
            out_mberr[mbb + 126 + lane * 3 + 2] = eb_lin.z;

            float3 eb_ang = qw_rot_inv(q_yaw_rob, da);
            out_mberr[mbb + 168 + lane * 3 + 0] = eb_ang.x;
            out_mberr[mbb + 168 + lane * 3 + 1] = eb_ang.y;
            out_mberr[mbb + 168 + lane * 3 + 2] = eb_ang.z;
        }
    }
    float sum_bpos = g1_warp_sum16(my_bpos);
    float sum_bori = g1_warp_sum16(my_bori);
    float sum_blin = g1_warp_sum16(my_blin);
    float sum_bang = g1_warp_sum16(my_bang);

    const bool fresh = (is_fresh != nullptr) ? (is_fresh[w] != 0u) : false;
    const bool use_sp_rate = (cfg.residual_action != 0) && (cfg.action_rate_setpoint != 0);
    float my_act_sq = 0.0f;
    float my_jlim   = 0.0f;
    if (lane < G1_NU) {
        float a_j  = action[ab + lane];
        float pa_j = prev_action[ab + lane];
        float q0_j = d_bm_consts.q0[lane];
        float sc_j = d_bm_consts.action_scale[lane];
        float chg;
        if (!use_sp_rate) {
            chg = a_j - pa_j;
        } else {
            float b_next = ref_qpos_table[rqc_base + 7 + lane];
            if (fresh) {
                chg = a_j + (b_next - q0_j) / sc_j;
            } else {
                float b_prev = ref_qpos_table[rqp_base + 7 + lane];
                chg = (a_j - pa_j) + (b_next - b_prev) / sc_j;
            }
        }
        my_act_sq = chg * chg;

        float qj  = s_q[warp][7 + lane];
        float slo = d_bm_consts.soft_lo[lane];
        float shi = d_bm_consts.soft_hi[lane];
        if (qj > shi) my_jlim += (qj - shi);
        if (qj < slo) my_jlim += (slo - qj);

        float eb = (enc_bias != nullptr) ? enc_bias[ab + lane] : 0.0f;
        out_proprio[pb + lane]      = qj - q0_j + eb;
        out_proprio[pb + 29 + lane] = s_v[warp][6 + lane] * 0.2f;
        out_proprio[pb + 64 + lane] = a_j;
        if (out_mberr != nullptr) {
            out_mberr[(size_t)w * BM_MBERR_DIM + 210 + lane] = ref_qpos_table[rqc_base + 7 + lane] - qj;
        }
    }
    float act_sq   = g1_warp_sum(my_act_sq);
    float jlim_pen = g1_warp_sum(my_jlim);

    if (lane == 0) {
        constexpr float inv14 = 1.0f / 14.0f;
        const float dt = cfg.dt;
        float3 drp = v3_sub(ma_p, ra_p);
        float e_rpos = v3_dot(drp, drp);
        float e_rori = qw_angle_sq(ma_q, ra_q);

        float t_rpos = dt * 0.5f * expf(-e_rpos / (0.3f * 0.3f));
        float t_rori = dt * 0.5f * expf(-e_rori / (0.4f * 0.4f));
        float t_bpos = dt * 1.0f * expf(-(sum_bpos * inv14) / (0.3f * 0.3f));
        float t_bori = dt * 1.0f * expf(-(sum_bori * inv14) / (0.4f * 0.4f));
        float t_blin = dt * 1.0f * expf(-(sum_blin * inv14) / (1.0f * 1.0f));
        float t_bang = dt * 1.0f * expf(-(sum_bang * inv14) / (3.14f * 3.14f));
        float t_arat = dt * (-0.1f) * act_sq;
        float t_jlim = dt * (-2.0f) * jlim_pen;

        float rew = t_rpos + t_rori + t_bpos + t_bori + t_blin + t_bang + t_arat + t_jlim;
        float r_safe = g1_is_nonfinite(rew) ? 0.0f : rew;

        QuatW q_root  = qw_make(s_q[warp][6], s_q[warp][3], s_q[warp][4], s_q[warp][5]);
        QuatW rq_root = qw_from_xyzw(ref_qpos_table + rqc_base + 3);
        float3 grav_b = qw_grav_b(q_root);
        float  ref_gz = qw_grav_b(rq_root).z;
        float  diff_z = s_q[warp][2] - ref_qpos_table[rqc_base + 2];
        float  dz     = fabsf(diff_z);
        float  dtilt  = fabsf(grav_b.z - ref_gz);

        float inv_hz = 1.0f / fmaxf(cfg.term_height - cfg.tp_dz0, 1e-6f);
        float inv_ht = 1.0f / fmaxf(cfg.term_tilt   - cfg.tp_dtilt0, 1e-6f);
        float ez = fmaxf(dz    - cfg.tp_dz0,    0.0f) * inv_hz;
        float et = fmaxf(dtilt - cfg.tp_dtilt0, 0.0f) * inv_ht;
        float tp = -cfg.tp_w * dt * (ez * ez + et * et);
        float tp_safe = g1_is_nonfinite(tp) ? 0.0f : tp;

        out_reward[w]     = (with_term_penalty != 0) ? (r_safe + tp_safe) : r_safe;
        out_terminated[w] = (dz > cfg.term_height || dtilt > cfg.term_tilt || bad_qv) ? 1.0f : 0.0f;

        if (out_terms_sum != nullptr) {
            const float invW = 1.0f / (float)num_worlds;
            s_tsum[warp][0] = t_rpos * invW;
            s_tsum[warp][1] = t_rori * invW;
            s_tsum[warp][2] = t_bpos * invW;
            s_tsum[warp][3] = t_bori * invW;
            s_tsum[warp][4] = t_blin * invW;
            s_tsum[warp][5] = t_bang * invW;
            s_tsum[warp][6] = t_arat * invW;
            s_tsum[warp][7] = t_jlim * invW;
            s_tsum[warp][8] = tp_safe * invW;
        }

        out_proprio[pb + 58] = s_v[warp][3] * 0.5f;
        out_proprio[pb + 59] = s_v[warp][4] * 0.5f;
        out_proprio[pb + 60] = s_v[warp][5] * 0.5f;
        out_proprio[pb + 61] = grav_b.x;
        out_proprio[pb + 62] = grav_b.y;
        out_proprio[pb + 63] = grav_b.z;

        float3 anc_pos = qw_rot_inv(ra_q, drp);
        QuatW  anc_q   = qw_mul(qw_inv(ra_q), ma_q);
        float  anc_r6[6];
        qw_rot6d(anc_q, anc_r6);
        size_t anb = (size_t)w * BM_ANCHOR_DIM;
        out_anchor_rel[anb + 0] = anc_pos.x;
        out_anchor_rel[anb + 1] = anc_pos.y;
        out_anchor_rel[anb + 2] = anc_pos.z;
        #pragma unroll
        for (int k = 0; k < 6; ++k) out_anchor_rel[anb + 3 + k] = anc_r6[k];

        QuatW  qy_inv = qw_inv(qw_yaw(q_root));
        float3 v_lin  = v3_make(s_v[warp][0], s_v[warp][1], s_v[warp][2]);
        float3 v_loc  = qw_rot(qy_inv, v_lin);
        size_t reb = (size_t)w * BM_ROOT_ERR_DIM;
        out_root_err[reb + 0] = diff_z;
        out_root_err[reb + 1] = v_loc.x;
        out_root_err[reb + 2] = v_loc.y;
        out_root_err[reb + 3] = v_loc.z;
    }
    if (out_terms_sum != nullptr) {
        __syncthreads();
        if (warp == 0 && lane < 9) {
            float s = s_tsum[0][lane] + s_tsum[1][lane] + s_tsum[2][lane] + s_tsum[3][lane];
            atomicAdd(out_terms_sum + lane, s);
        }
    }
}

__global__ void __launch_bounds__(64)
k_kin_bm_obs_rew_indexed_vjp(
    BMTaskCfg cfg,
    int32_t   num_worlds,
    int32_t   with_term_penalty,
    const float*   __restrict__ q_next,              // [W, 36]
    const float*   __restrict__ v_next,              // [W, 35]
    const float*   __restrict__ action,              // [W, 29]
    const float*   __restrict__ prev_action,         // [W, 29]
    const float*   __restrict__ ref_qpos_table,      // [F, 36]
    const float*   __restrict__ ref_body_pos_table,  // [F, 14, 3]
    const float*   __restrict__ ref_body_quat_table, // [F, 14, 4] wxyz
    const float*   __restrict__ ref_body_lin_table,  // [F, 14, 3]
    const float*   __restrict__ ref_body_ang_table,  // [F, 14, 3]
    const int32_t* __restrict__ ref_idx_cur,         // [W]
    const int32_t* __restrict__ ref_idx_prev,        // [W]
    const uint8_t* __restrict__ is_fresh,            // [W] or nullptr
    // Upstream cotangents (any may be nullptr)
    const float*   __restrict__ g_q_in,              // [W, 36] or nullptr (from next step!)
    const float*   __restrict__ g_v_in,              // [W, 35] or nullptr (from next step!)
    const float*   __restrict__ g_reward,            // [W] or nullptr
    const float*   __restrict__ g_proprio,           // [W, 93] or nullptr
    const float*   __restrict__ g_anchor_rel,        // [W, 9] or nullptr
    const float*   __restrict__ g_root_err,          // [W, 4] or nullptr
    // Outputs (completely overwritten!)
    float*         __restrict__ gq_tot,              // [W, 36] (= g_q_in + g_q_bm + g_q_kin)
    float*         __restrict__ gv_tot,              // [W, 35] (= g_v_in + g_v_bm + g_v_kin)
    float*         __restrict__ gaction,             // [W, 29] or nullptr
    float*         __restrict__ gprev_action,        // [W, 29] or nullptr
    const float*   __restrict__ g_mberr = nullptr    // [W, 239] or nullptr
) {
    constexpr int WPB = 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w    = blockIdx.x * WPB + warp;
    if (w >= num_worlds) return;

    __shared__ float s_q[WPB][G1_NQ];
    __shared__ float s_v[WPB][G1_NV];
    __shared__ float s_Q[WPB][G1_NB][4];
    __shared__ float s_X[WPB][G1_NB][3];
    __shared__ float s_W[WPB][G1_NB][3];
    __shared__ float s_z[WPB][G1_NB][3];
    __shared__ float s_bW[WPB][G1_NB][3];
    __shared__ float s_bV[WPB][G1_NB][3]; // Phase 1: holds s_V; Phase 2: holds reverse bV!
    __shared__ float s_F[WPB][G1_NB][3];
    __shared__ float s_N[WPB][G1_NB][3];
    __shared__ float s_gq[WPB][G1_NQ];
    __shared__ float s_gv[WPB][G1_NV];

    const size_t qb = (size_t)w * G1_NQ;
    const size_t vb = (size_t)w * G1_NV;
    const size_t ab = (size_t)w * G1_NU;

    float q_l = q_next[qb + lane];
    float q_h = (lane < 4) ? q_next[qb + 32 + lane] : 0.0f;
    float v_l = v_next[vb + lane];
    float v_h = (lane < 3) ? v_next[vb + 32 + lane] : 0.0f;

    bool bad_in = g1_is_nonfinite(q_l) || (lane < 4 && g1_is_nonfinite(q_h))
               || g1_is_nonfinite(v_l) || (lane < 3 && g1_is_nonfinite(v_h))
               || (lane < G1_NU && (g1_is_nonfinite(action[ab + lane]) || g1_is_nonfinite(prev_action[ab + lane])));
    if (__any_sync(G1_FULL_MASK, bad_in)) {
        gq_tot[qb + lane] = (g_q_in != nullptr) ? g_q_in[qb + lane] : 0.0f;
        if (lane < 4) gq_tot[qb + 32 + lane] = (g_q_in != nullptr) ? g_q_in[qb + 32 + lane] : 0.0f;
        gv_tot[vb + lane] = (g_v_in != nullptr) ? g_v_in[vb + lane] : 0.0f;
        if (lane < 3) gv_tot[vb + 32 + lane] = (g_v_in != nullptr) ? g_v_in[vb + 32 + lane] : 0.0f;
        if (lane < G1_NU) {
            if (gaction != nullptr)      gaction[ab + lane]      = 0.0f;
            if (gprev_action != nullptr) gprev_action[ab + lane] = 0.0f;
        }
        return;
    }

    s_q[warp][lane] = q_l;
    if (lane < 4) s_q[warp][32 + lane] = q_h;
    s_v[warp][lane] = v_l;
    if (lane < 3) s_v[warp][32 + lane] = v_h;
    s_gq[warp][lane] = 0.0f;
    if (lane < 4) s_gq[warp][32 + lane] = 0.0f;
    s_gv[warp][lane] = 0.0f;
    if (lane < 3) s_gv[warp][32 + lane] = 0.0f;
    __syncwarp();

    // 1. Recompute forward kinematics (s_Q, s_X, s_W, s_bV=s_V, s_z) in shared memory
    float s_ang = 0.0f, c_ang = 1.0f;
    if (lane >= 1 && lane < G1_NB) sincosf(0.5f * s_q[warp][6 + lane], &s_ang, &c_ang);
    if (lane == 0) {
        float4 Q0 = q4_norm(make_float4(s_q[warp][3], s_q[warp][4], s_q[warp][5], s_q[warp][6]));
        s_Q[warp][0][0] = Q0.x; s_Q[warp][0][1] = Q0.y;
        s_Q[warp][0][2] = Q0.z; s_Q[warp][0][3] = Q0.w;
        s_X[warp][0][0] = s_q[warp][0];
        s_X[warp][0][1] = s_q[warp][1];
        s_X[warp][0][2] = s_q[warp][2];
        float3 W0 = q4_rot(Q0, v3_make(s_v[warp][3], s_v[warp][4], s_v[warp][5]));
        s_W[warp][0][0] = W0.x; s_W[warp][0][1] = W0.y; s_W[warp][0][2] = W0.z;
        s_bV[warp][0][0] = s_v[warp][0];
        s_bV[warp][0][1] = s_v[warp][1];
        s_bV[warp][0][2] = s_v[warp][2];
    }
    __syncwarp();

    const int num_layers = d_g1_model.num_layers;
    for (int layer = 1; layer < num_layers; ++layer) {
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        int b = (idx < end) ? d_g1_model.layer_bodies[idx] : 0;
        float sb = __shfl_sync(G1_FULL_MASK, s_ang, b);
        float cb = __shfl_sync(G1_FULL_MASK, c_ang, b);
        if (idx < end) {
            int P = d_g1_model.parent[b];
            float4 Qp = make_float4(s_Q[warp][P][0], s_Q[warp][P][1], s_Q[warp][P][2], s_Q[warp][P][3]);
            float3 Xp = v3_make(s_X[warp][P][0], s_X[warp][P][1], s_X[warp][P][2]);
            float3 Wp = v3_make(s_W[warp][P][0], s_W[warp][P][1], s_W[warp][P][2]);
            float3 Vp = v3_make(s_bV[warp][P][0], s_bV[warp][P][1], s_bV[warp][P][2]);
            G1Float4 p2jq = d_g1_model.p2j_quat[b];
            G1Float4 p2jp = d_g1_model.p2j_pos[b];
            int ax = d_g1_model.axis_id[b];
            float4 Qb = q4_mul_cardinal(q4_mul(Qp, make_float4(p2jq.x, p2jq.y, p2jq.z, p2jq.w)), ax, sb, cb);
            float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
            float3 Xb = v3_add(Xp, r);
            float3 zw = q4_col(Qb, ax);
            float3 Wb = v3_fma(zw, s_v[warp][5 + b], Wp);
            float3 Vb = v3_add(Vp, v3_cross(Wp, r));
            s_Q[warp][b][0] = Qb.x; s_Q[warp][b][1] = Qb.y;
            s_Q[warp][b][2] = Qb.z; s_Q[warp][b][3] = Qb.w;
            s_X[warp][b][0] = Xb.x; s_X[warp][b][1] = Xb.y; s_X[warp][b][2] = Xb.z;
            s_W[warp][b][0] = Wb.x; s_W[warp][b][1] = Wb.y; s_W[warp][b][2] = Wb.z;
            s_bV[warp][b][0] = Vb.x; s_bV[warp][b][1] = Vb.y; s_bV[warp][b][2] = Vb.z;
            s_z[warp][b][0] = zw.x; s_z[warp][b][1] = zw.y; s_z[warp][b][2] = zw.z;
        }
        __syncwarp();
    }

    // 2. 14-body BM forward terms in registers (before repurposing s_bV!)
    const size_t rc_idx   = (size_t)ref_idx_cur[w];
    const size_t rp_idx   = (size_t)ref_idx_prev[w];
    const size_t rqc_base = rc_idx * G1_NQ;
    const size_t rqp_base = rp_idx * G1_NQ;
    const size_t rbp_base = rc_idx * BM_NUM_BODIES * 3;
    const size_t rbq_base = rc_idx * BM_NUM_BODIES * 4;
    const size_t pb       = (size_t)w * BM_PROPRIO_DIM;
    const size_t anb      = (size_t)w * BM_ANCHOR_DIM;
    const size_t reb      = (size_t)w * BM_ROOT_ERR_DIM;

    constexpr int B_TORSO = BM_TORSO_LID - 2;
    float3 ra_p = v3_make(s_X[warp][B_TORSO][0], s_X[warp][B_TORSO][1], s_X[warp][B_TORSO][2]);
    QuatW  ra_q = qw_make(s_Q[warp][B_TORSO][3], s_Q[warp][B_TORSO][0], s_Q[warp][B_TORSO][1], s_Q[warp][B_TORSO][2]);
    float3 ma_p = v3_make(
        ref_body_pos_table[rbp_base + BM_ANCHOR_K * 3 + 0],
        ref_body_pos_table[rbp_base + BM_ANCHOR_K * 3 + 1],
        ref_body_pos_table[rbp_base + BM_ANCHOR_K * 3 + 2]
    );
    QuatW  ma_q = qw_from_wxyz(ref_body_quat_table + rbq_base + BM_ANCHOR_K * 4);

    QuatW  q_rel_anc = qw_mul(ra_q, qw_inv(ma_q));
    float3 d_pos     = v3_make(ra_p.x, ra_p.y, ma_p.z);
    QuatW  d_ori     = qw_yaw(q_rel_anc);
    QuatW  q_yaw_rob = qw_yaw(ra_q);

    int    bm_b = 0;
    QuatW  bq = qw_zero(), rq = qw_zero(), rel_q = qw_zero();
    float3 r_off = v3_zero(), dp = v3_zero(), dl = v3_zero(), da = v3_zero();
    float  my_bpos = 0.0f, my_bori = 0.0f, my_blin = 0.0f, my_bang = 0.0f;
    if (lane < BM_NUM_BODIES) {
        bm_b = k_bm_link_ids[lane] - 2;
        float3 bp = v3_make(s_X[warp][bm_b][0], s_X[warp][bm_b][1], s_X[warp][bm_b][2]);
        bq        = qw_make(s_Q[warp][bm_b][3], s_Q[warp][bm_b][0], s_Q[warp][bm_b][1], s_Q[warp][bm_b][2]);
        float3 ba = v3_make(s_W[warp][bm_b][0], s_W[warp][bm_b][1], s_W[warp][bm_b][2]);
        float3 bl = v3_make(s_bV[warp][bm_b][0], s_bV[warp][bm_b][1], s_bV[warp][bm_b][2]);

        float3 rp = v3_make(ref_body_pos_table[rbp_base + lane * 3 + 0], ref_body_pos_table[rbp_base + lane * 3 + 1], ref_body_pos_table[rbp_base + lane * 3 + 2]);
        rq        = qw_from_wxyz(ref_body_quat_table + rbq_base + lane * 4);
        float3 rl = v3_make(ref_body_lin_table[rbp_base + lane * 3 + 0], ref_body_lin_table[rbp_base + lane * 3 + 1], ref_body_lin_table[rbp_base + lane * 3 + 2]);
        float3 ra = v3_make(ref_body_ang_table[rbp_base + lane * 3 + 0], ref_body_ang_table[rbp_base + lane * 3 + 1], ref_body_ang_table[rbp_base + lane * 3 + 2]);

        r_off        = v3_sub(rp, ma_p);
        float3 rel_p = v3_add(d_pos, qw_rot(d_ori, r_off));
        rel_q        = qw_mul(d_ori, rq);
        dp           = v3_sub(rel_p, bp);
        dl           = v3_sub(rl, bl);
        da           = v3_sub(ra, ba);
        my_bpos      = v3_dot(dp, dp);
        my_bori      = qw_angle_sq(rel_q, bq);
        my_blin      = v3_dot(dl, dl);
        my_bang      = v3_dot(da, da);
    }
    float sum_bpos = g1_warp_sum16(my_bpos);
    float sum_bori = g1_warp_sum16(my_bori);
    float sum_blin = g1_warp_sum16(my_blin);
    float sum_bang = g1_warp_sum16(my_bang);

    // Clear s_F, s_N, s_bW, s_bV for all 30 bodies (all lanes finished reading s_V from s_bV!)
    __syncwarp();
    if (lane < G1_NB) {
        s_F[warp][lane][0]  = 0.0f; s_F[warp][lane][1]  = 0.0f; s_F[warp][lane][2]  = 0.0f;
        s_N[warp][lane][0]  = 0.0f; s_N[warp][lane][1]  = 0.0f; s_N[warp][lane][2]  = 0.0f;
        s_bW[warp][lane][0] = 0.0f; s_bW[warp][lane][1] = 0.0f; s_bW[warp][lane][2] = 0.0f;
        s_bV[warp][lane][0] = 0.0f; s_bV[warp][lane][1] = 0.0f; s_bV[warp][lane][2] = 0.0f;
    }
    __syncwarp();

    float3 drp    = v3_sub(ma_p, ra_p);
    float  e_rpos = v3_dot(drp, drp);
    float  e_rori = qw_angle_sq(ma_q, ra_q);

    float gr = (g_reward != nullptr) ? g_reward[w] : 0.0f;
    if (g1_is_nonfinite(sum_bpos + sum_bori + sum_blin + sum_bang + e_rpos + e_rori) || g1_is_nonfinite(gr)) {
        gr = 0.0f;
    }

    constexpr float inv14 = 1.0f / 14.0f;
    const float dt = cfg.dt;
    float c_bpos = gr * dt * (-1.0f / (0.3f * 0.3f))   * inv14 * expf(-(sum_bpos * inv14) / (0.3f * 0.3f));
    float c_bori = gr * dt * (-1.0f / (0.4f * 0.4f))   * inv14 * expf(-(sum_bori * inv14) / (0.4f * 0.4f));
    float c_blin = gr * dt * (-1.0f / (1.0f * 1.0f))   * inv14 * expf(-(sum_blin * inv14) / (1.0f * 1.0f));
    float c_bang = gr * dt * (-1.0f / (3.14f * 3.14f)) * inv14 * expf(-(sum_bang * inv14) / (3.14f * 3.14f));
    float c_rpos = gr * dt * (-0.5f / (0.3f * 0.3f))   * expf(-e_rpos / (0.3f * 0.3f));
    float c_rori = gr * dt * (-0.5f / (0.4f * 0.4f))   * expf(-e_rori / (0.4f * 0.4f));

    // 3. Populate body cotangents directly into s_F, s_N, s_bW, s_bV (ZERO HBM writes!)
    float3 my_gdpos = v3_zero();
    QuatW  my_gdori = qw_zero();
    QuatW  my_gqyaw_rob = qw_zero();
    if (lane < BM_NUM_BODIES) {
        float3 g_rel_p = v3_scale(dp, 2.0f * c_bpos);
        if (g_mberr != nullptr) {
            const size_t mbb = (size_t)w * BM_MBERR_DIM;
            float3 g_ebpos = v3_make(
                g_mberr[mbb + lane * 3 + 0],
                g_mberr[mbb + lane * 3 + 1],
                g_mberr[mbb + lane * 3 + 2]
            );
            float3 g_dp_mb = v3_zero();
            qw_rot_inv_vjp(q_yaw_rob, dp, g_ebpos, my_gqyaw_rob, g_dp_mb);
            g_rel_p = v3_add(g_rel_p, g_dp_mb);
        }
        s_F[warp][bm_b][0] = -g_rel_p.x;
        s_F[warp][bm_b][1] = -g_rel_p.y;
        s_F[warp][bm_b][2] = -g_rel_p.z;
        my_gdpos = g_rel_p;
        float3 dummy_v = v3_zero();
        qw_rot_vjp(d_ori, r_off, g_rel_p, my_gdori, dummy_v);

        QuatW g_rel_q = qw_zero(), g_bq = qw_zero();
        qw_angle_sq_vjp(rel_q, bq, c_bori, g_rel_q, g_bq);
        if (g_mberr != nullptr) {
            const size_t mbb = (size_t)w * BM_MBERR_DIM;
            QuatW q_eb = qw_mul(qw_inv(bq), rel_q);
            QuatW g_qeb = qw_rot6d_vjp(
                q_eb,
                g_mberr[mbb + 42 + lane * 6 + 0],
                g_mberr[mbb + 42 + lane * 6 + 1],
                g_mberr[mbb + 42 + lane * 6 + 2],
                g_mberr[mbb + 42 + lane * 6 + 3],
                g_mberr[mbb + 42 + lane * 6 + 4],
                g_mberr[mbb + 42 + lane * 6 + 5]
            );
            g_rel_q = qw_add(g_rel_q, qw_mul(bq, g_qeb));
            g_bq    = qw_add(g_bq, qw_inv(qw_mul(g_qeb, qw_inv(rel_q))));
        }
        float4 Qb_xyzw = make_float4(s_Q[warp][bm_b][0], s_Q[warp][bm_b][1], s_Q[warp][bm_b][2], s_Q[warp][bm_b][3]);
        float4 gQ_xyzw = make_float4(g_bq.x, g_bq.y, g_bq.z, g_bq.w);
        float4 gQc = q4_mul(gQ_xyzw, q4_conj(Qb_xyzw));
        s_N[warp][bm_b][0] = 0.5f * gQc.x;
        s_N[warp][bm_b][1] = 0.5f * gQc.y;
        s_N[warp][bm_b][2] = 0.5f * gQc.z;
        my_gdori = qw_add(my_gdori, qw_mul(g_rel_q, qw_inv(rq)));

        float3 g_ba = v3_scale(da, -2.0f * c_bang);
        float3 g_bl = v3_scale(dl, -2.0f * c_blin);
        if (g_mberr != nullptr) {
            const size_t mbb = (size_t)w * BM_MBERR_DIM;
            float3 g_eblin = v3_make(
                g_mberr[mbb + 126 + lane * 3 + 0],
                g_mberr[mbb + 126 + lane * 3 + 1],
                g_mberr[mbb + 126 + lane * 3 + 2]
            );
            float3 g_dl_mb = v3_zero();
            qw_rot_inv_vjp(q_yaw_rob, dl, g_eblin, my_gqyaw_rob, g_dl_mb);
            g_bl = v3_sub(g_bl, g_dl_mb);

            float3 g_ebang = v3_make(
                g_mberr[mbb + 168 + lane * 3 + 0],
                g_mberr[mbb + 168 + lane * 3 + 1],
                g_mberr[mbb + 168 + lane * 3 + 2]
            );
            float3 g_da_mb = v3_zero();
            qw_rot_inv_vjp(q_yaw_rob, da, g_ebang, my_gqyaw_rob, g_da_mb);
            g_ba = v3_sub(g_ba, g_da_mb);
        }
        s_bW[warp][bm_b][0] = g_ba.x; s_bW[warp][bm_b][1] = g_ba.y; s_bW[warp][bm_b][2] = g_ba.z;
        s_bV[warp][bm_b][0] = g_bl.x; s_bV[warp][bm_b][1] = g_bl.y; s_bV[warp][bm_b][2] = g_bl.z;
    }
    float3 g_dpos = v3_make(
        g1_warp_sum16(my_gdpos.x), g1_warp_sum16(my_gdpos.y), g1_warp_sum16(my_gdpos.z)
    );
    QuatW g_dori = qw_make(
        g1_warp_sum16(my_gdori.w), g1_warp_sum16(my_gdori.x),
        g1_warp_sum16(my_gdori.y), g1_warp_sum16(my_gdori.z)
    );
    QuatW g_qyaw_rob = qw_make(
        g1_warp_sum16(my_gqyaw_rob.w), g1_warp_sum16(my_gqyaw_rob.x),
        g1_warp_sum16(my_gqyaw_rob.y), g1_warp_sum16(my_gqyaw_rob.z)
    );
    __syncwarp();

    if (lane == 0) {
        float3 g_rap = v3_sub(v3_make(g_dpos.x, g_dpos.y, 0.0f), v3_scale(drp, 2.0f * c_rpos));
        QuatW  g_raq = qw_zero();

        QuatW g_qrel_anc = qw_yaw_vjp(q_rel_anc, g_dori);
        g_raq = qw_add(g_raq, qw_mul(g_qrel_anc, ma_q));
        if (g_mberr != nullptr) {
            g_raq = qw_add(g_raq, qw_yaw_vjp(ra_q, g_qyaw_rob));
        }

        QuatW dummy_ma = qw_zero();
        qw_angle_sq_vjp(ma_q, ra_q, c_rori, dummy_ma, g_raq);

        if (g_anchor_rel != nullptr) {
            float3 g_anc_p = v3_make(g_anchor_rel[anb + 0], g_anchor_rel[anb + 1], g_anchor_rel[anb + 2]);
            float3 g_diff_p = v3_zero();
            qw_rot_inv_vjp(ra_q, drp, g_anc_p, g_raq, g_diff_p);
            g_rap = v3_sub(g_rap, g_diff_p);

            QuatW anc_q = qw_mul(qw_inv(ra_q), ma_q);
            QuatW g_anc_q = qw_rot6d_vjp(
                anc_q,
                g_anchor_rel[anb + 3], g_anchor_rel[anb + 4], g_anchor_rel[anb + 5],
                g_anchor_rel[anb + 6], g_anchor_rel[anb + 7], g_anchor_rel[anb + 8]
            );
            QuatW g_raqi = qw_mul(g_anc_q, qw_inv(ma_q));
            g_raq = qw_add(g_raq, qw_inv(g_raqi));
        }

        s_F[warp][B_TORSO][0] += g_rap.x;
        s_F[warp][B_TORSO][1] += g_rap.y;
        s_F[warp][B_TORSO][2] += g_rap.z;

        float4 Qt_xyzw = make_float4(s_Q[warp][B_TORSO][0], s_Q[warp][B_TORSO][1], s_Q[warp][B_TORSO][2], s_Q[warp][B_TORSO][3]);
        float4 gQt_xyzw = make_float4(g_raq.x, g_raq.y, g_raq.z, g_raq.w);
        float4 gQtc = q4_mul(gQt_xyzw, q4_conj(Qt_xyzw));
        s_N[warp][B_TORSO][0] += 0.5f * gQtc.x;
        s_N[warp][B_TORSO][1] += 0.5f * gQtc.y;
        s_N[warp][B_TORSO][2] += 0.5f * gQtc.z;
    }
    __syncwarp();

    // 4. Reverse kinematic tree pass -> populates s_gq, s_gv (NO subtree_com pass!)
    for (int layer = num_layers - 1; layer >= 0; --layer) {
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        if (idx < end) {
            int b = d_g1_model.layer_bodies[idx];
            float3 bW = v3_make(s_bW[warp][b][0], s_bW[warp][b][1], s_bW[warp][b][2]);
            float3 bV = v3_make(s_bV[warp][b][0], s_bV[warp][b][1], s_bV[warp][b][2]);
            float3 F  = v3_make(s_F[warp][b][0],  s_F[warp][b][1],  s_F[warp][b][2]);
            float3 N  = v3_make(s_N[warp][b][0],  s_N[warp][b][1],  s_N[warp][b][2]);
            float3 Xb = v3_make(s_X[warp][b][0],  s_X[warp][b][1],  s_X[warp][b][2]);
            float3 Wb = v3_make(s_W[warp][b][0],  s_W[warp][b][1],  s_W[warp][b][2]);

            int cs = d_g1_model.child_start[b], cc = d_g1_model.child_count[b];
            for (int k = 0; k < cc; ++k) {
                int ch = d_g1_model.children[cs + k];
                float3 r   = v3_sub(v3_make(s_X[warp][ch][0], s_X[warp][ch][1], s_X[warp][ch][2]), Xb);
                float3 cbV = v3_make(s_bV[warp][ch][0], s_bV[warp][ch][1], s_bV[warp][ch][2]);
                float3 cbW = v3_make(s_bW[warp][ch][0], s_bW[warp][ch][1], s_bW[warp][ch][2]);
                float3 cF  = v3_make(s_F[warp][ch][0],  s_F[warp][ch][1],  s_F[warp][ch][2]);
                float3 cN  = v3_make(s_N[warp][ch][0],  s_N[warp][ch][1],  s_N[warp][ch][2]);
                bW = v3_add(bW, v3_add(v3_cross(r, cbV), cbW));
                bV = v3_add(bV, cbV);
                float3 rb = v3_cross(cbV, Wb);
                F  = v3_add(F, cF);
                N  = v3_add(N, v3_add(cN, v3_cross(r, v3_add(cF, rb))));
            }

            if (b >= 1) {
                float3 z = v3_make(s_z[warp][b][0], s_z[warp][b][1], s_z[warp][b][2]);
                float qd = s_v[warp][5 + b];
                s_gv[warp][5 + b] = v3_dot(z, bW);
                N = v3_add(N, v3_cross(z, v3_scale(bW, qd)));
                s_gq[warp][6 + b] = v3_dot(z, N);
            } else {
                float4 Q0 = make_float4(s_Q[warp][0][0], s_Q[warp][0][1], s_Q[warp][0][2], s_Q[warp][0][3]);
                float3 gw_loc = q4_rot_inv(Q0, bW);
                s_gv[warp][0] = bV.x; s_gv[warp][1] = bV.y; s_gv[warp][2] = bV.z;
                s_gv[warp][3] = gw_loc.x; s_gv[warp][4] = gw_loc.y; s_gv[warp][5] = gw_loc.z;
                N = v3_add(N, v3_cross(Wb, bW));
                float3 tau_loc = q4_rot_inv(Q0, N);
                float4 gQ0 = q4_mul(Q0, make_float4(tau_loc.x, tau_loc.y, tau_loc.z, 0.0f));
                gQ0 = make_float4(2.0f * gQ0.x, 2.0f * gQ0.y, 2.0f * gQ0.z, 2.0f * gQ0.w);
                float4 qraw = make_float4(s_q[warp][3], s_q[warp][4], s_q[warp][5], s_q[warp][6]);
                float inv_n = g1_rsqrt_nr(fmaxf(qraw.x*qraw.x + qraw.y*qraw.y + qraw.z*qraw.z + qraw.w*qraw.w, 1e-24f));
                float dqg = Q0.x*gQ0.x + Q0.y*gQ0.y + Q0.z*gQ0.z + Q0.w*gQ0.w;
                s_gq[warp][0] = F.x; s_gq[warp][1] = F.y; s_gq[warp][2] = F.z;
                s_gq[warp][3] = (gQ0.x - Q0.x * dqg) * inv_n;
                s_gq[warp][4] = (gQ0.y - Q0.y * dqg) * inv_n;
                s_gq[warp][5] = (gQ0.z - Q0.z * dqg) * inv_n;
                s_gq[warp][6] = (gQ0.w - Q0.w * dqg) * inv_n;
            }
            s_bW[warp][b][0] = bW.x; s_bW[warp][b][1] = bW.y; s_bW[warp][b][2] = bW.z;
            s_bV[warp][b][0] = bV.x; s_bV[warp][b][1] = bV.y; s_bV[warp][b][2] = bV.z;
            s_F[warp][b][0]  = F.x;  s_F[warp][b][1]  = F.y;  s_F[warp][b][2]  = F.z;
            s_N[warp][b][0]  = N.x;  s_N[warp][b][1]  = N.y;  s_N[warp][b][2]  = N.z;
        }
        __syncwarp();
    }

    // 5. Direct joint & action gradients (+ accumulate into s_gq[7..35], s_gv[6..34])
    const bool fresh = (is_fresh != nullptr) ? (is_fresh[w] != 0u) : false;
    const bool use_sp_rate = (cfg.residual_action != 0) && (cfg.action_rate_setpoint != 0);
    if (lane < G1_NU) {
        float a_j  = action[ab + lane];
        float pa_j = prev_action[ab + lane];
        float q0_j = d_bm_consts.q0[lane];
        float sc_j = d_bm_consts.action_scale[lane];
        float chg;
        bool has_pa = true;
        if (!use_sp_rate) {
            chg = a_j - pa_j;
        } else {
            float b_next = ref_qpos_table[rqc_base + 7 + lane];
            if (fresh) {
                chg = a_j + (b_next - q0_j) / sc_j;
                has_pa = false;
            } else {
                float b_prev = ref_qpos_table[rqp_base + 7 + lane];
                chg = (a_j - pa_j) + (b_next - b_prev) / sc_j;
            }
        }
        float g_act_rew = gr * dt * (-0.2f) * chg;

        float gp_q = (g_proprio != nullptr) ? g_proprio[pb + lane]      : 0.0f;
        float gp_v = (g_proprio != nullptr) ? g_proprio[pb + 29 + lane] : 0.0f;
        float gp_a = (g_proprio != nullptr) ? g_proprio[pb + 64 + lane] : 0.0f;

        float g_qj = gp_q;
        float qj = s_q[warp][7 + lane];
        if (qj > d_bm_consts.soft_hi[lane]) g_qj += gr * dt * (-2.0f);
        if (qj < d_bm_consts.soft_lo[lane]) g_qj -= gr * dt * (-2.0f);
        if (g_mberr != nullptr) g_qj -= g_mberr[(size_t)w * BM_MBERR_DIM + 210 + lane];

        s_gq[warp][7 + lane] += g_qj;
        s_gv[warp][6 + lane] += gp_v * 0.2f;
        if (gaction != nullptr)      gaction[ab + lane]      = g_act_rew + gp_a;
        if (gprev_action != nullptr) gprev_action[ab + lane] = has_pa ? (-g_act_rew) : 0.0f;
    }

    // 6. Direct root gradients (grav_b + term_pen + root_err yaw + root ang/lin vel)
    if (lane == 0) {
        float g_qz = (g_root_err != nullptr) ? g_root_err[reb + 0] : 0.0f;
        float3 g_grav = (g_proprio != nullptr)
            ? v3_make(g_proprio[pb + 61], g_proprio[pb + 62], g_proprio[pb + 63])
            : v3_zero();

        QuatW q_root  = qw_make(s_q[warp][6], s_q[warp][3], s_q[warp][4], s_q[warp][5]);
        QuatW rq_root = qw_from_xyzw(ref_qpos_table + rqc_base + 3);
        float3 grav_b = qw_grav_b(q_root);
        float  ref_gz = qw_grav_b(rq_root).z;

        float g_tp = (with_term_penalty != 0 && g_reward != nullptr) ? g_reward[w] : 0.0f;
        if (g1_is_nonfinite(g_tp)) g_tp = 0.0f;
        if (g_tp != 0.0f && cfg.tp_w != 0.0f) {
            float diff_z = s_q[warp][2] - ref_qpos_table[rqc_base + 2];
            float dz = fabsf(diff_z);
            if (dz > cfg.tp_dz0) {
                float inv_hz = 1.0f / fmaxf(cfg.term_height - cfg.tp_dz0, 1e-6f);
                float sgn_z  = (diff_z > 0.0f) ? 1.0f : ((diff_z < 0.0f) ? -1.0f : 0.0f);
                g_qz += g_tp * (-2.0f * cfg.tp_w * dt * inv_hz * inv_hz) * (dz - cfg.tp_dz0) * sgn_z;
            }
            float diff_t = grav_b.z - ref_gz;
            float dtilt = fabsf(diff_t);
            if (dtilt > cfg.tp_dtilt0) {
                float inv_ht = 1.0f / fmaxf(cfg.term_tilt - cfg.tp_dtilt0, 1e-6f);
                float sgn_t  = (diff_t > 0.0f) ? 1.0f : ((diff_t < 0.0f) ? -1.0f : 0.0f);
                g_grav.z += g_tp * (-2.0f * cfg.tp_w * dt * inv_ht * inv_ht) * (dtilt - cfg.tp_dtilt0) * sgn_t;
            }
        }

        QuatW g_qroot = qw_grav_b_vjp(q_root, g_grav);

        float3 g_vlin = v3_zero();
        if (g_root_err != nullptr) {
            QuatW  qy     = qw_yaw(q_root);
            QuatW  qy_inv = qw_inv(qy);
            float3 v_lin  = v3_make(s_v[warp][0], s_v[warp][1], s_v[warp][2]);
            float3 g_vloc = v3_make(g_root_err[reb + 1], g_root_err[reb + 2], g_root_err[reb + 3]);
            QuatW  g_qyi  = qw_zero();
            qw_rot_vjp(qy_inv, v_lin, g_vloc, g_qyi, g_vlin);
            g_qroot = qw_add(g_qroot, qw_yaw_vjp(q_root, qw_inv(g_qyi)));
        }

        s_gq[warp][2] += g_qz;
        s_gq[warp][3] += g_qroot.x;
        s_gq[warp][4] += g_qroot.y;
        s_gq[warp][5] += g_qroot.z;
        s_gq[warp][6] += g_qroot.w;
        s_gv[warp][0] += g_vlin.x;
        s_gv[warp][1] += g_vlin.y;
        s_gv[warp][2] += g_vlin.z;
        if (g_proprio != nullptr) {
            s_gv[warp][3] += g_proprio[pb + 58] * 0.5f;
            s_gv[warp][4] += g_proprio[pb + 59] * 0.5f;
            s_gv[warp][5] += g_proprio[pb + 60] * 0.5f;
        }
    }
    __syncwarp();

    // 7. Coalesced final write: gq_tot = g_q_in + s_gq, gv_tot = g_v_in + s_gv!
    gq_tot[qb + lane] = ((g_q_in != nullptr) ? g_q_in[qb + lane] : 0.0f) + s_gq[warp][lane];
    if (lane < 4) {
        gq_tot[qb + 32 + lane] = ((g_q_in != nullptr) ? g_q_in[qb + 32 + lane] : 0.0f) + s_gq[warp][32 + lane];
    }
    gv_tot[vb + lane] = ((g_v_in != nullptr) ? g_v_in[vb + lane] : 0.0f) + s_gv[warp][lane];
    if (lane < 3) {
        gv_tot[vb + 32 + lane] = ((g_v_in != nullptr) ? g_v_in[vb + 32 + lane] : 0.0f) + s_gv[warp][32 + lane];
    }
}

} // namespace bm_task
