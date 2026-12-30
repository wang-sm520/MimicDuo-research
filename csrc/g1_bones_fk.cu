// ============================================================================
// G1Cuda Ultra-Low-VRAM fp16/fp32 BONES-SEED On-the-Fly FK & Goal-Feature Kernels
// ============================================================================
// Decodes Uni-SuperMimic compact 71-col motion library directly on GPU:
//   ref[f, 0:3]   = root_p      (world pos)
//   ref[f, 3:7]   = root_quat   (wxyz; renormalized on load!)
//   ref[f, 7:36]  = q           (29 joints in exact Unitree SDK / G1Cuda order)
//   ref[f, 36:39] = root_v      (world linear velocity of pelvis origin)
//   ref[f, 39:42] = root_w      (WORLD angular velocity -> converted to body frame R^T @ root_w for qvel[3:6]!)
//   ref[f, 42:71] = qd          (29 joint velocities)
//
// Zero dynamic allocations, zero host syncs, 100% CUDA-Graph capturable, sm_89 & sm_120 compatible.
// ============================================================================

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static constexpr int BONES_REF_STRIDE = 71;

namespace bones_fk {

template <typename RefT>
__device__ __forceinline__ float ref_load(const RefT* __restrict__ row, int col);

template <>
__device__ __forceinline__ float ref_load<__half>(const __half* __restrict__ row, int col) {
    return __half2float(row[col]);
}

template <>
__device__ __forceinline__ float ref_load<float>(const float* __restrict__ row, int col) {
    return row[col];
}

template <typename RefT>
__device__ __forceinline__ bm_task::QuatW load_root_quat_unit(const RefT* __restrict__ row) {
    float w = ref_load(row, 3);
    float x = ref_load(row, 4);
    float y = ref_load(row, 5);
    float z = ref_load(row, 6);
    float inv_n = rsqrtf(fmaxf(w * w + x * x + y * y + z * z, 1e-12f));
    return bm_task::qw_make(w * inv_n, x * inv_n, y * inv_n, z * inv_n);
}

// Single-lane evaluation of the 10 root-derived goal tail features (cols 58..67) into dst[10].
template <typename RefT>
__device__ __forceinline__ void fill_goal_tail_single(
    const RefT* __restrict__ row,
    float dst[10]
) {
    bm_task::QuatW q = load_root_quat_unit(row);
    float3 grav = bm_task::qw_grav_b(q);
    float3 rv = v3_make(ref_load(row, 36), ref_load(row, 37), ref_load(row, 38));
    float3 rw = v3_make(ref_load(row, 39), ref_load(row, 40), ref_load(row, 41));
    float3 wb = bm_task::qw_rot_inv(q, rw);
    float3 lh = bm_task::qw_rot_inv(bm_task::qw_yaw(q), rv);
    dst[0] = grav.x;
    dst[1] = grav.y;
    dst[2] = grav.z;
    dst[3] = wb.x * 0.5f;
    dst[4] = wb.y * 0.5f;
    dst[5] = wb.z * 0.5f;
    dst[6] = lh.x;
    dst[7] = lh.y;
    dst[8] = lh.z;
    dst[9] = ref_load(row, 2);
}

// Lane 0 computes the 10 root-derived goal tail features (cols 58..67) into s_tail[10].
template <typename RefT>
__device__ __forceinline__ void fill_goal_tail_warp(
    const RefT* __restrict__ row,
    int lane,
    float s_tail[10]
) {
    if (lane == 0) fill_goal_tail_single(row, s_tail);
    __syncwarp();
}

template <typename RefT>
__device__ __forceinline__ float goal_feat_elem_warp(
    const BMTaskConsts* __restrict__ bm,
    const RefT* __restrict__ row,
    const float s_tail[10],
    int d
) {
    if (d < 29) return ref_load(row, 7 + d) - __ldg(&bm->q0[d]);
    if (d < 58) return ref_load(row, 42 + (d - 29)) * 0.2f;
    return s_tail[d - 58];
}

// Single-thread scalar evaluation of goal_feat[d] (for column-strided moment reduction).
template <typename RefT>
__device__ __forceinline__ float goal_feat_elem_scalar(
    const BMTaskConsts* __restrict__ bm,
    const RefT* __restrict__ row,
    int d
) {
    if (d < 29) return ref_load(row, 7 + d) - __ldg(&bm->q0[d]);
    if (d < 58) return ref_load(row, 42 + (d - 29)) * 0.2f;
    if (d == 67) return ref_load(row, 2);
    bm_task::QuatW q = load_root_quat_unit(row);
    if (d < 61) {
        float3 grav = bm_task::qw_grav_b(q);
        return (d == 58) ? grav.x : ((d == 59) ? grav.y : grav.z);
    }
    if (d < 64) {
        float3 rw = v3_make(ref_load(row, 39), ref_load(row, 40), ref_load(row, 41));
        float3 wb = bm_task::qw_rot_inv(q, rw);
        return ((d == 61) ? wb.x : ((d == 62) ? wb.y : wb.z)) * 0.5f;
    }
    float3 rv = v3_make(ref_load(row, 36), ref_load(row, 37), ref_load(row, 38));
    float3 lh = bm_task::qw_rot_inv(bm_task::qw_yaw(q), rv);
    return (d == 64) ? lh.x : ((d == 65) ? lh.y : lh.z);
}

// ============================================================================
// 1. GENERAL BATCHED MATERIALIZER (qpos, qvel, 14-body FK, goal_ref, ref_grav_z)
// ============================================================================
template <typename RefT>
__global__ void __launch_bounds__(64)
k_bones_materialize_ref(
    const G1CudaModel*  __restrict__ model,
    const BMTaskConsts* __restrict__ bm,
    int32_t        num_worlds,
    int32_t        goal_steps,
    int32_t        goal_out_dim,
    int32_t        use_link_origin_vel,
    const RefT*    __restrict__ ref_table,          // [F, 71]
    const int32_t* __restrict__ ref_last,           // [F] or nullptr
    const int32_t* __restrict__ frames,             // [W]
    const int32_t* __restrict__ prev_frames,        // [W] or nullptr
    float*         __restrict__ out_qpos_xyzw,      // [W or 2*W, 36] or nullptr
    float*         __restrict__ out_qvel,           // [W, 35] or nullptr
    float*         __restrict__ out_body_pos,       // [W, 14, 3] or nullptr
    float*         __restrict__ out_body_quat_wxyz, // [W, 14, 4] or nullptr
    float*         __restrict__ out_body_lin_vel,   // [W, 14, 3] or nullptr
    float*         __restrict__ out_body_ang_vel,   // [W, 14, 3] or nullptr
    float*         __restrict__ out_goal_ref_f32,   // [W, goal_out_dim] or nullptr
    __nv_bfloat16* __restrict__ out_goal_ref_bf16,  // [W, goal_out_dim] or nullptr
    float*         __restrict__ out_ref_grav_z      // [W] or nullptr
) {
    constexpr int WPB = 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;
    if (w >= num_worlds) return;

    __shared__ float s_Q[WPB][G1_NB][4];
    __shared__ float s_X[WPB][G1_NB][3];
    __shared__ float s_W[WPB][G1_NB][3];
    __shared__ float s_V[WPB][G1_NB][3];
    __shared__ float s_sc[WPB][G1_NB][2];
    __shared__ float s_qd[WPB][G1_NB];
    __shared__ float s_tail[WPB][10];

    const int32_t f0 = frames[w];
    const RefT* row = ref_table + (size_t)f0 * BONES_REF_STRIDE;

    const bool need_fk = (out_body_pos != nullptr) || (out_body_quat_wxyz != nullptr)
                      || (out_body_lin_vel != nullptr) || (out_body_ang_vel != nullptr);
    const bool need_qpos = (out_qpos_xyzw != nullptr);
    const bool need_qvel = (out_qvel != nullptr);
    const bool need_gz   = (out_ref_grav_z != nullptr);
    const bool need_goal = (out_goal_ref_f32 != nullptr) || (out_goal_ref_bf16 != nullptr);

    // 1. Root decode (qpos_xyzw, qvel with body-frame ang vel, ref_grav_z, and FK root)
    if (need_fk || need_qpos || need_qvel || need_gz) {
        if (lane == 0) {
            bm_task::QuatW q = load_root_quat_unit(row);
            float3 rp = v3_make(ref_load(row, 0), ref_load(row, 1), ref_load(row, 2));
            float3 rv = v3_make(ref_load(row, 36), ref_load(row, 37), ref_load(row, 38));
            float3 rw = v3_make(ref_load(row, 39), ref_load(row, 40), ref_load(row, 41));

            if (need_qpos) {
                float* qp = out_qpos_xyzw + (size_t)w * G1_NQ;
                qp[0] = rp.x; qp[1] = rp.y; qp[2] = rp.z;
                qp[3] = q.x;  qp[4] = q.y;  qp[5] = q.z;  qp[6] = q.w;
            }
            if (need_qvel) {
                float3 wb = bm_task::qw_rot_inv(q, rw);
                float* qv = out_qvel + (size_t)w * G1_NV;
                qv[0] = rv.x; qv[1] = rv.y; qv[2] = rv.z;
                qv[3] = wb.x; qv[4] = wb.y; qv[5] = wb.z;
            }
            if (need_gz) {
                out_ref_grav_z[w] = bm_task::qw_grav_b(q).z;
            }
            if (need_fk) {
                s_Q[warp][0][0] = q.x;  s_Q[warp][0][1] = q.y;
                s_Q[warp][0][2] = q.z;  s_Q[warp][0][3] = q.w;
                s_X[warp][0][0] = rp.x; s_X[warp][0][1] = rp.y; s_X[warp][0][2] = rp.z;
                s_W[warp][0][0] = rw.x; s_W[warp][0][1] = rw.y; s_W[warp][0][2] = rw.z;
                s_V[warp][0][0] = rv.x; s_V[warp][0][1] = rv.y; s_V[warp][0][2] = rv.z;
                s_qd[warp][0]   = 0.0f;
            }
        }
        if (lane < G1_NU) {
            float qj = ref_load(row, 7 + lane);
            if (need_qpos) {
                out_qpos_xyzw[(size_t)w * G1_NQ + 7 + lane] = qj;
            }
            if (need_qvel || need_fk) {
                float qdj = ref_load(row, 42 + lane);
                if (need_qvel) {
                    out_qvel[(size_t)w * G1_NV + 6 + lane] = qdj;
                }
                if (need_fk) {
                    s_qd[warp][lane + 1] = qdj;
                }
            }
        }
        // Optional prev_frames qpos -> rows [num_worlds .. 2*num_worlds-1] of out_qpos_xyzw
        if (need_qpos && prev_frames != nullptr) {
            const int32_t fp = prev_frames[w];
            const RefT* prow = ref_table + (size_t)fp * BONES_REF_STRIDE;
            float* pqp = out_qpos_xyzw + (size_t)(num_worlds + w) * G1_NQ;
            if (lane == 0) {
                bm_task::QuatW pq = load_root_quat_unit(prow);
                pqp[0] = ref_load(prow, 0);
                pqp[1] = ref_load(prow, 1);
                pqp[2] = ref_load(prow, 2);
                pqp[3] = pq.x; pqp[4] = pq.y; pqp[5] = pq.z; pqp[6] = pq.w;
            }
            if (lane < G1_NU) {
                pqp[7 + lane] = ref_load(prow, 7 + lane);
            }
        }
    }

    // 2. 4-Chain Lockstep Register-Resident 30-body FK -> 14 BM_BODIES (1 __syncwarp(), 0 parent SMEM loads!)
    if (need_fk) {
        if (lane >= 1 && lane < G1_NB) {
            float s_ang, c_ang;
            g1_sincos_exact(0.5f * ref_load(row, 6 + lane), s_ang, c_ang);
            s_sc[warp][lane][0] = s_ang;
            s_sc[warp][lane][1] = c_ang;
        }
        __syncwarp();

        if (lane < 4) {
            float4 Qp = make_float4(s_Q[warp][0][0], s_Q[warp][0][1], s_Q[warp][0][2], s_Q[warp][0][3]);
            float3 Xp = v3_make(s_X[warp][0][0], s_X[warp][0][1], s_X[warp][0][2]);
            float3 Wp = v3_make(s_W[warp][0][0], s_W[warp][0][1], s_W[warp][0][2]);
            float3 Vp = v3_make(s_V[warp][0][0], s_V[warp][0][1], s_V[warp][0][2]);
            const int chain_len = (lane < 2) ? 6 : 10;
            for (int k = 0; k < chain_len; ++k) {
                int b = (lane == 0) ? (1 + k)
                      : ((lane == 1) ? (7 + k)
                      : ((lane == 2) ? (13 + k)
                      : ((k < 3) ? (13 + k) : (20 + k))));
                bool do_write = !(lane == 3 && k < 3);

                float4 p2jq = g1_ldg_f4(&model->p2j_quat[b]);
                float4 p2jp = g1_ldg_f4(&model->p2j_pos[b]);
                int ax = __ldg(&model->axis_id[b]);
                float sb = s_sc[warp][b][0];
                float cb = s_sc[warp][b][1];
                float4 Qj = (p2jq.w == 1.0f) ? Qp : q4_mul(Qp, p2jq);
                float4 Qb = q4_mul_cardinal(Qj, ax, sb, cb);
                float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
                float3 Xb = v3_add(Xp, r);
                float3 zw = q4_col(Qb, ax);
                float3 Wb = v3_fma(zw, s_qd[warp][b], Wp);
                float3 Vb = v3_add(Vp, v3_cross(Wp, r));
                if (do_write) {
                    s_Q[warp][b][0] = Qb.x; s_Q[warp][b][1] = Qb.y;
                    s_Q[warp][b][2] = Qb.z; s_Q[warp][b][3] = Qb.w;
                    s_X[warp][b][0] = Xb.x; s_X[warp][b][1] = Xb.y; s_X[warp][b][2] = Xb.z;
                    s_W[warp][b][0] = Wb.x; s_W[warp][b][1] = Wb.y; s_W[warp][b][2] = Wb.z;
                    s_V[warp][b][0] = Vb.x; s_V[warp][b][1] = Vb.y; s_V[warp][b][2] = Vb.z;
                }
                Qp = Qb; Xp = Xb; Wp = Wb; Vp = Vb;
            }
        }
        __syncwarp();

        if (lane < BM_NUM_BODIES) {
            int b = k_bm_link_ids[lane] - 2;
            const size_t b3 = ((size_t)w * BM_NUM_BODIES + lane) * 3;
            const size_t b4 = ((size_t)w * BM_NUM_BODIES + lane) * 4;
            float4 Qb = make_float4(s_Q[warp][b][0], s_Q[warp][b][1], s_Q[warp][b][2], s_Q[warp][b][3]);
            if (out_body_pos != nullptr) {
                out_body_pos[b3 + 0] = s_X[warp][b][0];
                out_body_pos[b3 + 1] = s_X[warp][b][1];
                out_body_pos[b3 + 2] = s_X[warp][b][2];
            }
            if (out_body_quat_wxyz != nullptr) {
                out_body_quat_wxyz[b4 + 0] = Qb.w;
                out_body_quat_wxyz[b4 + 1] = Qb.x;
                out_body_quat_wxyz[b4 + 2] = Qb.y;
                out_body_quat_wxyz[b4 + 3] = Qb.z;
            }
            float3 Wb = v3_make(s_W[warp][b][0], s_W[warp][b][1], s_W[warp][b][2]);
            if (out_body_ang_vel != nullptr) {
                out_body_ang_vel[b3 + 0] = Wb.x;
                out_body_ang_vel[b3 + 1] = Wb.y;
                out_body_ang_vel[b3 + 2] = Wb.z;
            }
            if (out_body_lin_vel != nullptr) {
                float3 Vb = v3_make(s_V[warp][b][0], s_V[warp][b][1], s_V[warp][b][2]);
                if (use_link_origin_vel != 0) {
                    // Link-origin linear velocity Vb matching g1_bm_task.cu / unisupermimic_g1 / xmimic!
                    out_body_lin_vel[b3 + 0] = Vb.x;
                    out_body_lin_vel[b3 + 1] = Vb.y;
                    out_body_lin_vel[b3 + 2] = Vb.z;
                } else {
                    // Legacy MuJoCo mjOBJ_BODY (body COM) linear velocity: v_origin + w x (R_b @ com_local[b])
                    float4 cl = g1_ldg_f4(&model->com_local[b]);
                    float3 r_com = q4_rot(Qb, v3_make(cl.x, cl.y, cl.z));
                    float3 Vcom = v3_add(Vb, v3_cross(Wb, r_com));
                    out_body_lin_vel[b3 + 0] = Vcom.x;
                    out_body_lin_vel[b3 + 1] = Vcom.y;
                    out_body_lin_vel[b3 + 2] = Vcom.z;
                }
            }
        }
    }

    // 3. On-the-fly future goal_ref [goal_steps * 68] -> f32 and/or bf16 (with optional zero-padding!)
    if (need_goal) {
        const int32_t flast = ref_last[f0];
        const int active_dim = goal_steps * FAST_GOAL_FRAME_DIM;
        const int odim = (goal_out_dim > 0) ? goal_out_dim : active_dim;
        float* df = (out_goal_ref_f32 != nullptr) ? (out_goal_ref_f32 + (size_t)w * odim) : nullptr;
        __nv_bfloat16* db = (out_goal_ref_bf16 != nullptr) ? (out_goal_ref_bf16 + (size_t)w * odim) : nullptr;

        for (int g = 0; g < goal_steps; ++g) {
            const int32_t fk = (f0 + g < flast) ? (f0 + g) : flast;
            const RefT* grow = ref_table + (size_t)fk * BONES_REF_STRIDE;
            fill_goal_tail_warp(grow, lane, s_tail[warp]);
            const int base = g * FAST_GOAL_FRAME_DIM;
            for (int d = lane; d < FAST_GOAL_FRAME_DIM; d += 32) {
                float gv = goal_feat_elem_warp(bm, grow, s_tail[warp], d);
                if (df != nullptr) df[base + d] = gv;
                if (db != nullptr) db[base + d] = __float2bfloat16(gv);
            }
            __syncwarp();
        }
        if (odim > active_dim && lane < (odim - active_dim)) {
            if (df != nullptr) df[active_dim + lane] = 0.0f;
            if (db != nullptr) db[active_dim + lane] = __float2bfloat16(0.0f);
        }
    }
}

// ============================================================================
// 2. DIRECT BONES HOT-PATH KERNELS (ZERO EXTRA VRAM, 2x LESS HBM BANDWIDTH!)
// ============================================================================

template <typename RefT>
__global__ void __launch_bounds__(256)
k_bones_ctrl_of_indexed_fwd(
    const BMTaskConsts* __restrict__ bm,
    int32_t        W,
    int32_t        residual_action,
    const float*   __restrict__ action,
    const int32_t* __restrict__ frame_cur,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    float*         __restrict__ out_ctrl,
    int32_t*       __restrict__ out_f_next
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    const int32_t fc = frame_cur[w];
    const int32_t fl = ref_last[fc];
    const int32_t fn = (fc + 1 < fl) ? (fc + 1) : fl;
    if (j == 0 && out_f_next != nullptr) out_f_next[w] = fn;
    const float b = residual_action
        ? ref_load(ref_table + (size_t)fn * BONES_REF_STRIDE, 7 + j)
        : __ldg(&bm->q0[j]);
    const float raw = fmaf(__ldg(&bm->action_scale[j]), action[idx], b);
    out_ctrl[idx] = fminf(fmaxf(raw, __ldg(&bm->ctrl_lo[j])), __ldg(&bm->ctrl_hi[j]));
}

template <typename RefT>
__global__ void __launch_bounds__(256)
k_bones_ctrl_of_indexed_vjp(
    const BMTaskConsts* __restrict__ bm,
    int32_t        W,
    int32_t        residual_action,
    const float*   __restrict__ action,
    const int32_t* __restrict__ f_next,
    const RefT*    __restrict__ ref_table,
    const float*   __restrict__ g_ctrl,
    float*         __restrict__ g_action
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    const float b = residual_action
        ? ref_load(ref_table + (size_t)f_next[w] * BONES_REF_STRIDE, 7 + j)
        : __ldg(&bm->q0[j]);
    const float sc = __ldg(&bm->action_scale[j]);
    const float raw = fmaf(sc, action[idx], b);
    const bool in_rng = (raw >= __ldg(&bm->ctrl_lo[j])) && (raw <= __ldg(&bm->ctrl_hi[j]));
    g_action[idx] = in_rng ? (g_ctrl[idx] * sc) : 0.0f;
}

template <typename RefT>
__global__ void __launch_bounds__(256)
k_bones_act_to_ctrl_indexed_fwd(
    const BMTaskConsts* __restrict__ bm,
    int32_t        W,
    int32_t        residual_action,
    float          action_range,
    const float*   __restrict__ act_raw,
    const int32_t* __restrict__ frame_in,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    float*         __restrict__ out_a_nm,
    float*         __restrict__ out_ctrl,
    int32_t*       __restrict__ out_f_next
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    const int32_t f0 = frame_in[w];
    const int32_t fl = ref_last[f0];
    const int32_t fn = (f0 + 1 < fl) ? (f0 + 1) : fl;
    if (j == 0 && out_f_next != nullptr) out_f_next[w] = fn;
    const float a_nm = act_raw[idx] * action_range;
    out_a_nm[idx] = a_nm;
    const float b = (residual_action != 0)
        ? ref_load(ref_table + (size_t)fn * BONES_REF_STRIDE, 7 + j)
        : __ldg(&bm->q0[j]);
    const float raw = fmaf(__ldg(&bm->action_scale[j]), a_nm, b);
    out_ctrl[idx] = fminf(fmaxf(raw, __ldg(&bm->ctrl_lo[j])), __ldg(&bm->ctrl_hi[j]));
}

// Fused act_to_ctrl + ref_materialize (qpos_2w + 14-body FK) for BONES-SEED rollout step!
template <typename RefT, int WPB = 2>
__global__ void __launch_bounds__(32 * WPB)
k_bones_step_prep_v5(
    const G1CudaModel*  __restrict__ model,
    const BMTaskConsts* __restrict__ bm,
    int32_t        num_worlds,
    int32_t        residual_action,
    float          action_range,
    int32_t        use_link_origin_vel,
    const float*   __restrict__ act_raw,
    const int32_t* __restrict__ frame_in,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    float*         __restrict__ out_a_nm,
    float*         __restrict__ out_ctrl,
    int32_t*       __restrict__ out_f_next,
    float*         __restrict__ step_qpos_2w,
    float*         __restrict__ step_bpos,
    float*         __restrict__ step_bquat,
    float*         __restrict__ step_blin,
    float*         __restrict__ step_bang,
    float*         __restrict__ ctrl_delay_prev,
    const float*   __restrict__ ctrl_delay_d
) {
    const int lane = threadIdx.x & 31;
    const int warp = (WPB > 1) ? (threadIdx.x >> 5) : 0;
    const int w = blockIdx.x * WPB + warp;
    if (w >= num_worlds) return;

    __shared__ float s_Q[WPB][G1_NB][4];
    __shared__ float s_X[WPB][G1_NB][3];
    __shared__ float s_W[WPB][G1_NB][3];
    __shared__ float s_V[WPB][G1_NB][3];
    __shared__ float s_sc[WPB][G1_NB][2];
    __shared__ float s_qd[WPB][G1_NB];

    const int32_t f0 = __ldg(&frame_in[w]);
    const int32_t fl = __ldg(&ref_last[f0]);
    const int32_t fn = (f0 + 1 < fl) ? (f0 + 1) : fl;
    const RefT* row  = ref_table + (size_t)fn * BONES_REF_STRIDE;
    const RefT* prow = ref_table + (size_t)f0 * BONES_REF_STRIDE;

    if (lane == 0) {
        if (out_f_next != nullptr) out_f_next[w] = fn;
        bm_task::QuatW q = load_root_quat_unit(row);
        float3 rp = v3_make(ref_load(row, 0), ref_load(row, 1), ref_load(row, 2));
        float3 rv = v3_make(ref_load(row, 36), ref_load(row, 37), ref_load(row, 38));
        float3 rw = v3_make(ref_load(row, 39), ref_load(row, 40), ref_load(row, 41));
        float* qp = step_qpos_2w + (size_t)w * G1_NQ;
        qp[0] = rp.x; qp[1] = rp.y; qp[2] = rp.z;
        qp[3] = q.x;  qp[4] = q.y;  qp[5] = q.z;  qp[6] = q.w;
        s_Q[warp][0][0] = q.x;  s_Q[warp][0][1] = q.y;
        s_Q[warp][0][2] = q.z;  s_Q[warp][0][3] = q.w;
        s_X[warp][0][0] = rp.x; s_X[warp][0][1] = rp.y; s_X[warp][0][2] = rp.z;
        s_W[warp][0][0] = rw.x; s_W[warp][0][1] = rw.y; s_W[warp][0][2] = rw.z;
        s_V[warp][0][0] = rv.x; s_V[warp][0][1] = rv.y; s_V[warp][0][2] = rv.z;
        s_qd[warp][0]   = 0.0f;
    } else if (lane == 1) {
        bm_task::QuatW pq = load_root_quat_unit(prow);
        float* pqp = step_qpos_2w + (size_t)(num_worlds + w) * G1_NQ;
        pqp[0] = ref_load(prow, 0);
        pqp[1] = ref_load(prow, 1);
        pqp[2] = ref_load(prow, 2);
        pqp[3] = pq.x; pqp[4] = pq.y; pqp[5] = pq.z; pqp[6] = pq.w;
    }

    if (lane < G1_NU) {
        const float qj = ref_load(row, 7 + lane);
        const size_t ab = (size_t)w * G1_NU + lane;
        const float a_nm = __ldg(&act_raw[ab]) * action_range;
        out_a_nm[ab] = a_nm;
        const float b = (residual_action != 0) ? qj : __ldg(&bm->q0[lane]);
        const float raw = fmaf(__ldg(&bm->action_scale[lane]), a_nm, b);
        const float ctrl_cmd = fminf(fmaxf(raw, __ldg(&bm->ctrl_lo[lane])), __ldg(&bm->ctrl_hi[lane]));
        if (ctrl_delay_prev != nullptr && ctrl_delay_d != nullptr) {
            const float d = __ldg(&ctrl_delay_d[w]);
            const float c_prev = ctrl_delay_prev[ab];
            out_ctrl[ab] = fmaf(d, c_prev - ctrl_cmd, ctrl_cmd);
            ctrl_delay_prev[ab] = ctrl_cmd;
        } else {
            out_ctrl[ab] = ctrl_cmd;
        }

        step_qpos_2w[(size_t)w * G1_NQ + 7 + lane] = qj;
        step_qpos_2w[(size_t)(num_worlds + w) * G1_NQ + 7 + lane] = ref_load(prow, 7 + lane);
        s_qd[warp][lane + 1] = ref_load(row, 42 + lane);
        float s_ang, c_ang;
        g1_sincos_exact(0.5f * qj, s_ang, c_ang);
        s_sc[warp][lane + 1][0] = s_ang;
        s_sc[warp][lane + 1][1] = c_ang;
    }
    __syncwarp();

    if (lane < 4) {
        float4 Qp = make_float4(s_Q[warp][0][0], s_Q[warp][0][1], s_Q[warp][0][2], s_Q[warp][0][3]);
        float3 Xp = v3_make(s_X[warp][0][0], s_X[warp][0][1], s_X[warp][0][2]);
        float3 Wp = v3_make(s_W[warp][0][0], s_W[warp][0][1], s_W[warp][0][2]);
        float3 Vp = v3_make(s_V[warp][0][0], s_V[warp][0][1], s_V[warp][0][2]);
        const int chain_len = (lane < 2) ? 6 : 10;
        for (int k = 0; k < chain_len; ++k) {
            int b = (lane == 0) ? (1 + k)
                  : ((lane == 1) ? (7 + k)
                  : ((lane == 2) ? (13 + k)
                  : ((k < 3) ? (13 + k) : (20 + k))));
            bool do_write = !(lane == 3 && k < 3);

            float4 p2jq = g1_ldg_f4(&model->p2j_quat[b]);
            float4 p2jp = g1_ldg_f4(&model->p2j_pos[b]);
            int ax = __ldg(&model->axis_id[b]);
            float sb = s_sc[warp][b][0];
            float cb = s_sc[warp][b][1];
            float4 Qj = (p2jq.w == 1.0f) ? Qp : q4_mul(Qp, p2jq);
            float4 Qb = q4_mul_cardinal(Qj, ax, sb, cb);
            float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
            float3 Xb = v3_add(Xp, r);
            float3 zw = q4_col(Qb, ax);
            float3 Wb = v3_fma(zw, s_qd[warp][b], Wp);
            float3 Vb = v3_add(Vp, v3_cross(Wp, r));
            if (do_write) {
                s_Q[warp][b][0] = Qb.x; s_Q[warp][b][1] = Qb.y;
                s_Q[warp][b][2] = Qb.z; s_Q[warp][b][3] = Qb.w;
                s_X[warp][b][0] = Xb.x; s_X[warp][b][1] = Xb.y; s_X[warp][b][2] = Xb.z;
                s_W[warp][b][0] = Wb.x; s_W[warp][b][1] = Wb.y; s_W[warp][b][2] = Wb.z;
                s_V[warp][b][0] = Vb.x; s_V[warp][b][1] = Vb.y; s_V[warp][b][2] = Vb.z;
            }
            Qp = Qb; Xp = Xb; Wp = Wb; Vp = Vb;
        }
    }
    __syncwarp();

    if (lane < BM_NUM_BODIES) {
        int b = k_bm_link_ids[lane] - 2;
        const size_t b3 = ((size_t)w * BM_NUM_BODIES + lane) * 3;
        const size_t b4 = ((size_t)w * BM_NUM_BODIES + lane) * 4;
        float4 Qb = make_float4(s_Q[warp][b][0], s_Q[warp][b][1], s_Q[warp][b][2], s_Q[warp][b][3]);
        step_bpos[b3 + 0] = s_X[warp][b][0];
        step_bpos[b3 + 1] = s_X[warp][b][1];
        step_bpos[b3 + 2] = s_X[warp][b][2];
        step_bquat[b4 + 0] = Qb.w;
        step_bquat[b4 + 1] = Qb.x;
        step_bquat[b4 + 2] = Qb.y;
        step_bquat[b4 + 3] = Qb.z;
        float3 Wb = v3_make(s_W[warp][b][0], s_W[warp][b][1], s_W[warp][b][2]);
        step_bang[b3 + 0] = Wb.x;
        step_bang[b3 + 1] = Wb.y;
        step_bang[b3 + 2] = Wb.z;
        float3 Vb = v3_make(s_V[warp][b][0], s_V[warp][b][1], s_V[warp][b][2]);
        if (use_link_origin_vel != 0) {
            step_blin[b3 + 0] = Vb.x;
            step_blin[b3 + 1] = Vb.y;
            step_blin[b3 + 2] = Vb.z;
        } else {
            float4 cl = g1_ldg_f4(&model->com_local[b]);
            float3 r_com = q4_rot(Qb, v3_make(cl.x, cl.y, cl.z));
            float3 Vcom = v3_add(Vb, v3_cross(Wb, r_com));
            step_blin[b3 + 0] = Vcom.x;
            step_blin[b3 + 1] = Vcom.y;
            step_blin[b3 + 2] = Vcom.z;
        }
    }
}

template <typename RefT>
__global__ void __launch_bounds__(256)
k_bones_action_to_ctrl_fwd(
    const BMTaskConsts* __restrict__ bm,
    int32_t              W,
    int32_t              residual_action,
    const __nv_bfloat16* __restrict__ a_pi_bf16,
    const float*         __restrict__ act_noise,
    const float*         __restrict__ delta_t,
    const int32_t*       __restrict__ frame_cur,
    const int32_t*       __restrict__ ref_last,
    const RefT*          __restrict__ ref_table,
    float*               __restrict__ out_api_buf,
    float*               __restrict__ out_a_exec,
    float*               __restrict__ out_ctrl,
    int32_t*             __restrict__ out_f_next
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    const int32_t fc = frame_cur[w];
    const int32_t fl = ref_last[fc];
    const int32_t fn = (fc + 1 < fl) ? (fc + 1) : fl;
    if (j == 0) out_f_next[w] = fn;
    const float api = __bfloat162float(a_pi_bf16[idx]);
    out_api_buf[idx] = api;
    float ae = api;
    if (act_noise != nullptr) ae += act_noise[idx];
    if (delta_t   != nullptr) ae += delta_t[idx];
    out_a_exec[idx] = ae;
    const float b = residual_action
        ? ref_load(ref_table + (size_t)fn * BONES_REF_STRIDE, 7 + j)
        : __ldg(&bm->q0[j]);
    const float raw = fmaf(__ldg(&bm->action_scale[j]), ae, b);
    out_ctrl[idx] = fminf(fmaxf(raw, __ldg(&bm->ctrl_lo[j])), __ldg(&bm->ctrl_hi[j]));
}

template <typename RefT>
__global__ void __launch_bounds__(256)
k_bones_action_to_ctrl_bwd_combine(
    const BMTaskConsts* __restrict__ bm,
    int32_t        W,
    int32_t        residual_action,
    const float*   __restrict__ a_exec,
    const int32_t* __restrict__ f_next,
    const RefT*    __restrict__ ref_table,
    const float*   __restrict__ g_ctrl,
    const float*   __restrict__ g_a_exec,
    float*         __restrict__ out_delta_grad_t,
    float*         __restrict__ out_g_work
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;
    float gt = (g_a_exec != nullptr) ? g_a_exec[idx] : 0.0f;
    if (g_ctrl != nullptr) {
        const float b = residual_action
            ? ref_load(ref_table + (size_t)f_next[w] * BONES_REF_STRIDE, 7 + j)
            : __ldg(&bm->q0[j]);
        const float sc = __ldg(&bm->action_scale[j]);
        const float raw = fmaf(sc, a_exec[idx], b);
        if (raw >= __ldg(&bm->ctrl_lo[j]) && raw <= __ldg(&bm->ctrl_hi[j])) {
            gt += g_ctrl[idx] * sc;
        }
    }
    out_delta_grad_t[idx] = gt;
    out_g_work[idx] = gt;
}

template <typename RefT>
__global__ void __launch_bounds__(128)
k_bones_gather_goal_ref_bf16(
    const BMTaskConsts* __restrict__ bm,
    int32_t        N,
    int32_t        out_dim,
    const int32_t* __restrict__ frames,
    const int32_t* __restrict__ idx,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    __nv_bfloat16* __restrict__ out
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    if (row >= N) return;

    __shared__ float s_tail[WPB][10];
    const int32_t src_row = (idx != nullptr) ? idx[row] : row;
    const int32_t f0 = frames[src_row];
    const int32_t flast = ref_last[f0];
    __nv_bfloat16* dst = out + (size_t)row * out_dim;

    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const RefT* r = ref_table + (size_t)fk * BONES_REF_STRIDE;
        fill_goal_tail_warp(r, lane, s_tail[warp]);
        __nv_bfloat16* d = dst + k * FAST_GOAL_FRAME_DIM;
        for (int c = lane; c < FAST_GOAL_FRAME_DIM; c += 32) {
            d[c] = __float2bfloat16(goal_feat_elem_warp(bm, r, s_tail[warp], c));
        }
        __syncwarp();
    }
    if (out_dim > FAST_GOAL_REF_DIM && lane < (out_dim - FAST_GOAL_REF_DIM)) {
        dst[FAST_GOAL_REF_DIM + lane] = __float2bfloat16(0.0f);
    }
}

template <typename RefT>
__global__ void __launch_bounds__(128)
k_bones_pods_gather_batch_bf16(
    const BMTaskConsts* __restrict__ bm,
    int32_t              bs,
    int32_t              gref_out_dim,
    int32_t              h_anc_out_dim,
    const int32_t*       __restrict__ idx,
    const int32_t*       __restrict__ frame_pre,
    const int32_t*       __restrict__ ref_last,
    const RefT*          __restrict__ ref_table,
    const __nv_bfloat16* __restrict__ hist_buf,
    const __nv_bfloat16* __restrict__ anc6_buf,
    const float*         __restrict__ a_tgt_all,
    const float*         __restrict__ live_all,
    __nv_bfloat16*       __restrict__ out_gref,
    __nv_bfloat16*       __restrict__ out_h_anc,
    float*               __restrict__ out_y,
    float*               __restrict__ out_w
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    if (row >= bs) return;

    __shared__ float s_tail[WPB][10];
    const int32_t s = idx[row];
    const int32_t f0 = frame_pre[s];
    const int32_t flast = ref_last[f0];

    __nv_bfloat16* dg = out_gref + (size_t)row * gref_out_dim;
    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const RefT* r = ref_table + (size_t)fk * BONES_REF_STRIDE;
        fill_goal_tail_warp(r, lane, s_tail[warp]);
        __nv_bfloat16* dk = dg + k * FAST_GOAL_FRAME_DIM;
        for (int c = lane; c < FAST_GOAL_FRAME_DIM; c += 32) {
            dk[c] = __float2bfloat16(goal_feat_elem_warp(bm, r, s_tail[warp], c));
        }
        __syncwarp();
    }
    if (gref_out_dim > FAST_GOAL_REF_DIM && lane < (gref_out_dim - FAST_GOAL_REF_DIM)) {
        dg[FAST_GOAL_REF_DIM + lane] = __float2bfloat16(0.0f);
    }

    const int h_col_off = (h_anc_out_dim >= (FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM)) ? FAST_LATENT_DIM : 0;
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(hist_buf + (size_t)s * FAST_HIST_DIM);
    const __nv_bfloat16*  sa  = anc6_buf + (size_t)s * FAST_GOAL_ANC_DIM;
    __nv_bfloat16* dh = out_h_anc + (size_t)row * h_anc_out_dim + h_col_off;
    __nv_bfloat162* dh2 = reinterpret_cast<__nv_bfloat162*>(dh);
    constexpr int HIST_PAIRS = FAST_HIST_DIM / 2;
    for (int j = lane; j < HIST_PAIRS; j += 32) {
        dh2[j] = sh2[j];
    }
    if (lane < FAST_GOAL_ANC_DIM) {
        dh[FAST_HIST_DIM + lane] = sa[lane];
    }
    const int rem_dim = h_anc_out_dim - h_col_off;
    if (rem_dim > (FAST_HIST_DIM + FAST_GOAL_ANC_DIM)) {
        int pad = rem_dim - (FAST_HIST_DIM + FAST_GOAL_ANC_DIM);
        if (lane < pad) {
            dh[FAST_HIST_DIM + FAST_GOAL_ANC_DIM + lane] = __float2bfloat16(0.0f);
        }
    }
    if (lane < G1_NU) {
        out_y[(size_t)row * G1_NU + lane] = a_tgt_all[(size_t)s * G1_NU + lane];
    }
    if (lane == 0) {
        out_w[row] = live_all[s];
    }
}

template <typename RefT>
__global__ void __launch_bounds__(128)
k_bones_pack_cobs_norm_bf16_fwd(
    const BMTaskConsts* __restrict__ bm,
    int32_t        N,
    int32_t        out_dim,
    const float*   __restrict__ prop,
    const float*   __restrict__ anc,
    const float*   __restrict__ rerr,
    const float*   __restrict__ xi_n,
    const int32_t* __restrict__ frames,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    const float*   __restrict__ cnorm_mean,
    const float*   __restrict__ cnorm_var,
    __nv_bfloat16* __restrict__ out_xnorm,
    uint32_t*      __restrict__ out_mask
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    if (row >= N) return;

    __shared__ float s_tail[WPB][10];
    __nv_bfloat16* dst = out_xnorm + (size_t)row * out_dim;
    const float* p_row = prop + (size_t)row * BM_PROPRIO_DIM;
    const float* a_row = anc  + (size_t)row * BM_ANCHOR_DIM;
    const float* r_row = rerr + (size_t)row * BM_ROOT_ERR_DIM;
    const float* x_row = xi_n + (size_t)row * FAST_XI_DIM;

    #pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        int j = ch * 32 + lane;
        bool unclipped = false;
        if (j < BM_PROPRIO_DIM) {
            float v = (p_row[j] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            unclipped = (v >= -10.0f) && (v <= 10.0f);
            dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
        }
        uint32_t bmask = __ballot_sync(0xFFFFFFFFu, unclipped);
        if (out_mask != nullptr && lane == 0) {
            out_mask[(size_t)row * 4 + ch] = bmask;
        }
    }

    const int32_t f0 = frames[row];
    const int32_t flast = ref_last[f0];
    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const RefT* r = ref_table + (size_t)fk * BONES_REF_STRIDE;
        fill_goal_tail_warp(r, lane, s_tail[warp]);
        const int base = BM_PROPRIO_DIM + k * FAST_GOAL_FRAME_DIM;
        for (int c = lane; c < FAST_GOAL_FRAME_DIM; c += 32) {
            int j = base + c;
            float gv = goal_feat_elem_warp(bm, r, s_tail[warp], c);
            float v = (gv - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
        }
        __syncwarp();
    }

    {
        bool unclipped = false;
        if (lane < 19) {
            float raw;
            if (lane < 6)       raw = a_row[3 + lane];
            else if (lane < 10) raw = r_row[lane - 6];
            else                raw = a_row[lane - 10];
            int j = 773 + lane;
            float v = (raw - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            unclipped = (v >= -10.0f) && (v <= 10.0f);
            dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
        }
        uint32_t bmask = __ballot_sync(0xFFFFFFFFu, unclipped);
        if (out_mask != nullptr && lane == 0) {
            out_mask[(size_t)row * 4 + 3] = bmask;
        }
    }

    for (int c = lane; c < FAST_XI_DIM; c += 32) {
        int j = 792 + c;
        float v = (x_row[c] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }
    if (out_dim > FAST_CRITIC_DIM && lane < (out_dim - FAST_CRITIC_DIM)) {
        dst[FAST_CRITIC_DIM + lane] = __float2bfloat16(0.0f);
    }
}

template <typename RefT>
__global__ void __launch_bounds__(128)
k_bones_build_critic_xnorm_bf16(
    const BMTaskConsts* __restrict__ bm,
    int32_t        H,
    int32_t        W,
    int32_t        out_dim,
    int32_t        critic_pre_state,
    const float*   __restrict__ cobs_dyn_init,
    const float*   __restrict__ cobs_dyn_rst,
    const float*   __restrict__ cobs_dyn_post,
    const uint8_t* __restrict__ done_seq,
    const int32_t* __restrict__ frame_pre_seq,
    const int32_t* __restrict__ frame_post_seq,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    const float*   __restrict__ cnorm_mean,
    const float*   __restrict__ cnorm_var,
    __nv_bfloat16* __restrict__ out_xnorm
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WPB + warp;
    const int N = H * W;
    if (row >= N) return;

    __shared__ float s_tail[WPB][10];
    const int t = row / W;
    const int w = row - t * W;

    const float* dyn;
    int32_t f0;
    if (critic_pre_state != 0) {
        if (t == 0) {
            dyn = cobs_dyn_init + (size_t)w * FAST_COBS_DYN_DIM;
        } else {
            const size_t prev_idx = (size_t)(t - 1) * W + w;
            dyn = (done_seq[prev_idx] != 0u)
                ? (cobs_dyn_rst + (size_t)w * FAST_COBS_DYN_DIM)
                : (cobs_dyn_post + prev_idx * FAST_COBS_DYN_DIM);
        }
        f0 = frame_pre_seq[row];
    } else {
        dyn = cobs_dyn_post + (size_t)row * FAST_COBS_DYN_DIM;
        f0  = frame_post_seq[row];
    }

    __nv_bfloat16* dst = out_xnorm + (size_t)row * out_dim;
    for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
        float v = (dyn[j] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }

    const int32_t flast = ref_last[f0];
    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const RefT* r = ref_table + (size_t)fk * BONES_REF_STRIDE;
        fill_goal_tail_warp(r, lane, s_tail[warp]);
        const int base = BM_PROPRIO_DIM + k * FAST_GOAL_FRAME_DIM;
        for (int c = lane; c < FAST_GOAL_FRAME_DIM; c += 32) {
            int j = base + c;
            float gv = goal_feat_elem_warp(bm, r, s_tail[warp], c);
            float v = (gv - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
        }
        __syncwarp();
    }

    if (lane < 19) {
        float raw;
        if (lane < 6)       raw = dyn[96 + lane];
        else if (lane < 10) raw = dyn[102 + (lane - 6)];
        else                raw = dyn[93 + (lane - 10)];
        int j = 773 + lane;
        float v = (raw - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }
    for (int c = lane; c < FAST_XI_DIM; c += 32) {
        int j = 792 + c;
        float v = (dyn[106 + c] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }
    if (out_dim > FAST_CRITIC_DIM && lane < (out_dim - FAST_CRITIC_DIM)) {
        dst[FAST_CRITIC_DIM + lane] = __float2bfloat16(0.0f);
    }
}

template <typename RefT>
__global__ void __launch_bounds__(256)
k_bones_accum_cobs_post_moments(
    const BMTaskConsts* __restrict__ bm,
    int32_t        N,
    const float*   __restrict__ cobs_dyn_post,
    const int32_t* __restrict__ frame_post_seq,
    const int32_t* __restrict__ ref_last,
    const RefT*    __restrict__ ref_table,
    float*         __restrict__ out_sum,
    float*         __restrict__ out_sq_sum
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int r_per_blk = (N + nblocks - 1) / nblocks;
    const int r0 = bid * r_per_blk;
    const int r1 = min(r0 + r_per_blk, N);

    int cols[4], kind[4], arg0[4], arg1[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int j = tid + m * 256;
        cols[m] = j;
        if (j >= FAST_CRITIC_DIM) {
            kind[m] = -1; arg0[m] = 0; arg1[m] = 0;
        } else if (j < 93) {
            kind[m] = 0; arg0[m] = j; arg1[m] = 0;
        } else if (j < 773) {
            int g = j - 93;
            kind[m] = 1; arg0[m] = g / FAST_GOAL_FRAME_DIM; arg1[m] = g % FAST_GOAL_FRAME_DIM;
        } else if (j < 779) {
            kind[m] = 2; arg0[m] = 96 + (j - 773); arg1[m] = 0;
        } else if (j < 783) {
            kind[m] = 3; arg0[m] = 102 + (j - 779); arg1[m] = 0;
        } else if (j < 792) {
            kind[m] = 4; arg0[m] = 93 + (j - 783); arg1[m] = 0;
        } else {
            kind[m] = 5; arg0[m] = 106 + (j - 792); arg1[m] = 0;
        }
    }

    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __shared__ int32_t s_f0[64];
    __shared__ int32_t s_fl[64];

    for (int rb = r0; rb < r1; rb += 64) {
        int cnt = min(64, r1 - rb);
        if (tid < cnt) {
            int32_t f = frame_post_seq[rb + tid];
            s_f0[tid] = f;
            s_fl[tid] = ref_last[f];
        }
        __syncthreads();
        for (int i = 0; i < cnt; ++i) {
            const int row = rb + i;
            const int32_t f0 = s_f0[i];
            const int32_t fl = s_fl[i];
            const float* dyn = cobs_dyn_post + (size_t)row * FAST_COBS_DYN_DIM;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int kd = kind[m];
                if (kd < 0) continue;
                float val;
                if (kd == 1) {
                    int32_t fk = (f0 + arg0[m] < fl) ? (f0 + arg0[m]) : fl;
                    val = goal_feat_elem_scalar(bm, ref_table + (size_t)fk * BONES_REF_STRIDE, arg1[m]);
                } else {
                    val = dyn[arg0[m]];
                }
                s[m] += val;
                sq[m] = fmaf(val, val, sq[m]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (kind[m] >= 0) {
            atomicAdd(out_sum + cols[m], s[m]);
            atomicAdd(out_sq_sum + cols[m], sq[m]);
        }
    }
}

} // namespace bones_fk

// ============================================================================
// C ABI Launch Wrappers
// ============================================================================

extern "C" int g1_launch_bones_materialize_ref(
    const G1CudaModel*  model,
    const BMTaskConsts* bm,
    int32_t        num_worlds,
    int32_t        is_fp16,
    int32_t        goal_steps,
    int32_t        goal_out_dim,
    int32_t        use_link_origin_vel,
    const void*    ref_table,
    const int32_t* ref_last,
    const int32_t* frames,
    const int32_t* prev_frames,
    float*         out_qpos_xyzw,
    float*         out_qvel,
    float*         out_body_pos,
    float*         out_body_quat_wxyz,
    float*         out_body_lin_vel,
    float*         out_body_ang_vel,
    float*         out_goal_ref_f32,
    void*          out_goal_ref_bf16,
    float*         out_ref_grav_z,
    cudaStream_t   stream
) {
    const bool need_fk   = (out_body_pos != nullptr) || (out_body_quat_wxyz != nullptr)
                        || (out_body_lin_vel != nullptr) || (out_body_ang_vel != nullptr);
    const bool need_goal = (out_goal_ref_f32 != nullptr) || (out_goal_ref_bf16 != nullptr);
    if ((need_fk && model == nullptr) || (need_goal && bm == nullptr)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    if (is_fp16 != 0) {
        bones_fk::k_bones_materialize_ref<__half><<<grid, 32 * WPB, 0, stream>>>(
            model, bm, num_worlds, goal_steps, goal_out_dim, use_link_origin_vel,
            reinterpret_cast<const __half*>(ref_table),
            ref_last, frames, prev_frames,
            out_qpos_xyzw, out_qvel,
            out_body_pos, out_body_quat_wxyz, out_body_lin_vel, out_body_ang_vel,
            out_goal_ref_f32, reinterpret_cast<__nv_bfloat16*>(out_goal_ref_bf16),
            out_ref_grav_z
        );
    } else {
        bones_fk::k_bones_materialize_ref<float><<<grid, 32 * WPB, 0, stream>>>(
            model, bm, num_worlds, goal_steps, goal_out_dim, use_link_origin_vel,
            reinterpret_cast<const float*>(ref_table),
            ref_last, frames, prev_frames,
            out_qpos_xyzw, out_qvel,
            out_body_pos, out_body_quat_wxyz, out_body_lin_vel, out_body_ang_vel,
            out_goal_ref_f32, reinterpret_cast<__nv_bfloat16*>(out_goal_ref_bf16),
            out_ref_grav_z
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_ctrl_of_indexed_fwd(
    const BMTaskConsts* bm,
    int32_t        W,
    int32_t        residual_action,
    int32_t        is_fp16,
    const float*   action,
    const int32_t* frame_cur,
    const int32_t* ref_last,
    const void*    ref_table,
    float*         out_ctrl,
    int32_t*       out_f_next,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (W <= 0) return 0;
    int grid = (W * G1_NU + 255) / 256;
    if (is_fp16 != 0) {
        bones_fk::k_bones_ctrl_of_indexed_fwd<__half><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, action, frame_cur, ref_last,
            reinterpret_cast<const __half*>(ref_table), out_ctrl, out_f_next
        );
    } else {
        bones_fk::k_bones_ctrl_of_indexed_fwd<float><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, action, frame_cur, ref_last,
            reinterpret_cast<const float*>(ref_table), out_ctrl, out_f_next
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_ctrl_of_indexed_vjp(
    const BMTaskConsts* bm,
    int32_t        W,
    int32_t        residual_action,
    int32_t        is_fp16,
    const float*   action,
    const int32_t* f_next,
    const void*    ref_table,
    const float*   g_ctrl,
    float*         g_action,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (W <= 0) return 0;
    int grid = (W * G1_NU + 255) / 256;
    if (is_fp16 != 0) {
        bones_fk::k_bones_ctrl_of_indexed_vjp<__half><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, action, f_next,
            reinterpret_cast<const __half*>(ref_table), g_ctrl, g_action
        );
    } else {
        bones_fk::k_bones_ctrl_of_indexed_vjp<float><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, action, f_next,
            reinterpret_cast<const float*>(ref_table), g_ctrl, g_action
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_action_to_ctrl_fwd(
    const BMTaskConsts* bm,
    int32_t        W,
    int32_t        residual_action,
    int32_t        is_fp16,
    const void*    a_pi_bf16,
    const float*   act_noise,
    const float*   delta_t,
    const int32_t* frame_cur,
    const int32_t* ref_last,
    const void*    ref_table,
    float*         out_api_buf,
    float*         out_a_exec,
    float*         out_ctrl,
    int32_t*       out_f_next,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (W <= 0) return 0;
    int grid = (W * G1_NU + 255) / 256;
    if (is_fp16 != 0) {
        bones_fk::k_bones_action_to_ctrl_fwd<__half><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, reinterpret_cast<const __nv_bfloat16*>(a_pi_bf16),
            act_noise, delta_t, frame_cur, ref_last,
            reinterpret_cast<const __half*>(ref_table),
            out_api_buf, out_a_exec, out_ctrl, out_f_next
        );
    } else {
        bones_fk::k_bones_action_to_ctrl_fwd<float><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, reinterpret_cast<const __nv_bfloat16*>(a_pi_bf16),
            act_noise, delta_t, frame_cur, ref_last,
            reinterpret_cast<const float*>(ref_table),
            out_api_buf, out_a_exec, out_ctrl, out_f_next
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_action_to_ctrl_vjp(
    const BMTaskConsts* bm,
    int32_t        W,
    int32_t        residual_action,
    int32_t        is_fp16,
    float          kappa,
    const float*   a_exec,
    const int32_t* f_next,
    const void*    ref_table,
    const float*   g_ctrl,
    const float*   g_a_exec,
    float*         out_delta_grad_t,
    float*         g_work_tmp,
    uint8_t*       mclip_scratch,
    float*         probe_acc,
    void*          out_g_a_pi_bf16,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (W <= 0) return 0;
    int total = W * G1_NU;
    int grid = (total + 255) / 256;
    if (is_fp16 != 0) {
        bones_fk::k_bones_action_to_ctrl_bwd_combine<__half><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, a_exec, f_next,
            reinterpret_cast<const __half*>(ref_table),
            g_ctrl, g_a_exec, out_delta_grad_t, g_work_tmp
        );
    } else {
        bones_fk::k_bones_action_to_ctrl_bwd_combine<float><<<grid, 256, 0, stream>>>(
            bm, W, residual_action, a_exec, f_next,
            reinterpret_cast<const float*>(ref_table),
            g_ctrl, g_a_exec, out_delta_grad_t, g_work_tmp
        );
    }
    if (kappa > 0.0f) {
        int rc = g1_launch_median_clip_rows(
            W, G1_NU, kappa, 1, g_work_tmp, mclip_scratch, probe_acc, 1, stream
        );
        if (rc != 0) return rc;
    }
    fast_ops::k_f32_to_bf16<<<grid, 256, 0, stream>>>(
        total, g_work_tmp, reinterpret_cast<__nv_bfloat16*>(out_g_a_pi_bf16)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_gather_goal_ref_bf16(
    const BMTaskConsts* bm,
    int32_t        N,
    int32_t        out_dim,
    int32_t        is_fp16,
    const int32_t* frames,
    const int32_t* idx,
    const int32_t* ref_last,
    const void*    ref_table,
    void*          out,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    if (is_fp16 != 0) {
        bones_fk::k_bones_gather_goal_ref_bf16<__half><<<grid, 32 * WPB, 0, stream>>>(
            bm, N, out_dim, frames, idx, ref_last,
            reinterpret_cast<const __half*>(ref_table),
            reinterpret_cast<__nv_bfloat16*>(out)
        );
    } else {
        bones_fk::k_bones_gather_goal_ref_bf16<float><<<grid, 32 * WPB, 0, stream>>>(
            bm, N, out_dim, frames, idx, ref_last,
            reinterpret_cast<const float*>(ref_table),
            reinterpret_cast<__nv_bfloat16*>(out)
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_pods_gather_batch_bf16(
    const BMTaskConsts* bm,
    int32_t        bs,
    int32_t        gref_out_dim,
    int32_t        h_anc_out_dim,
    int32_t        is_fp16,
    const int32_t* idx,
    const int32_t* frame_pre,
    const int32_t* ref_last,
    const void*    ref_table,
    const void*    hist_buf,
    const void*    anc6_buf,
    const float*   a_tgt_all,
    const float*   live_all,
    void*          out_gref,
    void*          out_h_anc,
    float*         out_y,
    float*         out_w,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (bs <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (bs + WPB - 1) / WPB;
    if (is_fp16 != 0) {
        bones_fk::k_bones_pods_gather_batch_bf16<__half><<<grid, 32 * WPB, 0, stream>>>(
            bm, bs, gref_out_dim, h_anc_out_dim, idx, frame_pre, ref_last,
            reinterpret_cast<const __half*>(ref_table),
            reinterpret_cast<const __nv_bfloat16*>(hist_buf),
            reinterpret_cast<const __nv_bfloat16*>(anc6_buf),
            a_tgt_all, live_all,
            reinterpret_cast<__nv_bfloat16*>(out_gref),
            reinterpret_cast<__nv_bfloat16*>(out_h_anc),
            out_y, out_w
        );
    } else {
        bones_fk::k_bones_pods_gather_batch_bf16<float><<<grid, 32 * WPB, 0, stream>>>(
            bm, bs, gref_out_dim, h_anc_out_dim, idx, frame_pre, ref_last,
            reinterpret_cast<const float*>(ref_table),
            reinterpret_cast<const __nv_bfloat16*>(hist_buf),
            reinterpret_cast<const __nv_bfloat16*>(anc6_buf),
            a_tgt_all, live_all,
            reinterpret_cast<__nv_bfloat16*>(out_gref),
            reinterpret_cast<__nv_bfloat16*>(out_h_anc),
            out_y, out_w
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_pack_cobs_norm_bf16_fwd(
    const BMTaskConsts* bm,
    int32_t        N,
    int32_t        out_dim,
    int32_t        is_fp16,
    const float*   prop,
    const float*   anc,
    const float*   rerr,
    const float*   xi_n,
    const int32_t* frames,
    const int32_t* ref_last,
    const void*    ref_table,
    const float*   cnorm_mean,
    const float*   cnorm_var,
    void*          out_xnorm,
    uint32_t*      out_mask,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    if (is_fp16 != 0) {
        bones_fk::k_bones_pack_cobs_norm_bf16_fwd<__half><<<grid, 32 * WPB, 0, stream>>>(
            bm, N, out_dim, prop, anc, rerr, xi_n, frames, ref_last,
            reinterpret_cast<const __half*>(ref_table),
            cnorm_mean, cnorm_var,
            reinterpret_cast<__nv_bfloat16*>(out_xnorm), out_mask
        );
    } else {
        bones_fk::k_bones_pack_cobs_norm_bf16_fwd<float><<<grid, 32 * WPB, 0, stream>>>(
            bm, N, out_dim, prop, anc, rerr, xi_n, frames, ref_last,
            reinterpret_cast<const float*>(ref_table),
            cnorm_mean, cnorm_var,
            reinterpret_cast<__nv_bfloat16*>(out_xnorm), out_mask
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_build_critic_xnorm_bf16(
    const BMTaskConsts* bm,
    int32_t        H,
    int32_t        W,
    int32_t        out_dim,
    int32_t        critic_pre_state,
    int32_t        is_fp16,
    const float*   cobs_dyn_init,
    const float*   cobs_dyn_rst,
    const float*   cobs_dyn_post,
    const uint8_t* done_seq,
    const int32_t* frame_pre_seq,
    const int32_t* frame_post_seq,
    const int32_t* ref_last,
    const void*    ref_table,
    const float*   cnorm_mean,
    const float*   cnorm_var,
    void*          out_xnorm,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    int32_t N = H * W;
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    if (is_fp16 != 0) {
        bones_fk::k_bones_build_critic_xnorm_bf16<__half><<<grid, 32 * WPB, 0, stream>>>(
            bm, H, W, out_dim, critic_pre_state,
            cobs_dyn_init, cobs_dyn_rst, cobs_dyn_post, done_seq,
            frame_pre_seq, frame_post_seq, ref_last,
            reinterpret_cast<const __half*>(ref_table),
            cnorm_mean, cnorm_var,
            reinterpret_cast<__nv_bfloat16*>(out_xnorm)
        );
    } else {
        bones_fk::k_bones_build_critic_xnorm_bf16<float><<<grid, 32 * WPB, 0, stream>>>(
            bm, H, W, out_dim, critic_pre_state,
            cobs_dyn_init, cobs_dyn_rst, cobs_dyn_post, done_seq,
            frame_pre_seq, frame_post_seq, ref_last,
            reinterpret_cast<const float*>(ref_table),
            cnorm_mean, cnorm_var,
            reinterpret_cast<__nv_bfloat16*>(out_xnorm)
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bones_update_cnorm_from_post(
    const BMTaskConsts* bm,
    int32_t        N,
    int32_t        is_fp16,
    const float*   cobs_dyn_post,
    const int32_t* frame_post_seq,
    const int32_t* ref_last,
    const void*    ref_table,
    float*         scratch_sum,
    float*         scratch_sq_sum,
    float*         cnorm_mean,
    float*         cnorm_var,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (N <= 0) return 0;
    cudaError_t ce = cudaMemsetAsync(scratch_sum, 0, FAST_CRITIC_DIM * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemsetAsync(scratch_sq_sum, 0, FAST_CRITIC_DIM * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;

    int grid = (N < 4096) ? 32 : 256;
    if (is_fp16 != 0) {
        bones_fk::k_bones_accum_cobs_post_moments<__half><<<grid, 256, 0, stream>>>(
            bm, N, cobs_dyn_post, frame_post_seq, ref_last,
            reinterpret_cast<const __half*>(ref_table),
            scratch_sum, scratch_sq_sum
        );
    } else {
        bones_fk::k_bones_accum_cobs_post_moments<float><<<grid, 256, 0, stream>>>(
            bm, N, cobs_dyn_post, frame_post_seq, ref_last,
            reinterpret_cast<const float*>(ref_table),
            scratch_sum, scratch_sq_sum
        );
    }
    fast_ops::k_finalize_cnorm_ema<<<(FAST_CRITIC_DIM + 255) / 256, 256, 0, stream>>>(
        N, scratch_sum, scratch_sq_sum, cnorm_mean, cnorm_var
    );
    return (int)cudaGetLastError();
}

// Chained V5 Forward Step for BONES-SEED (ONE C ABI call, ~12 us overhead over precomputed LAFAN1!)
// Materializes step ref buffers [2*W, 36] & [W, 14, ...] directly from fp16 ref_table so
// existing k_kin_bm_obs_rew_indexed_fwd AND backward v4_bwd / bwd_ctrl_rms_v5 work UNCHANGED!
extern "C" int g1_launch_bones_step_kin_bm_v5_fwd(
    const G1SimConfig* scfg,
    const BMTaskCfg*   tcfg,
    int32_t            with_term_penalty,
    int32_t            residual_action,
    float              action_range,
    int32_t            is_fp16,
    const float*       act_raw,
    const float*       q_in,
    const float*       v_in,
    const float*       ws_in,
    const float*       prev_action,
    const float*       mu_robot,
    const float*       com_off,
    const float*       enc_bias,
    const void*        bones_ref_table,    // [F, 71] half or float
    const int32_t*     ref_last,           // [F]
    const int32_t*     frame_in,           // [W]
    const uint8_t*     is_fresh,           // [W]
    const int32_t*     idx_0_W,            // [W] = [0..W-1]
    const int32_t*     idx_W_2W,           // [W] = [W..2W-1]
    float*             step_qpos_2w,       // [2*W, 36] out (rows 0..W-1 = f_next, W..2W-1 = frame_in)
    float*             step_bpos,          // [W, 14, 3] out
    float*             step_bquat,         // [W, 14, 4] out
    float*             step_blin,          // [W, 14, 3] out
    float*             step_bang,          // [W, 14, 3] out
    int32_t            clear_ws,
    G1SubstepTape*     tape_buf,
    int32_t            wpb_mode,
    float*             out_a_nm,
    float*             out_ctrl,
    int32_t*           out_f_next,
    float*             q_out,
    float*             v_out,
    float*             ws_out,
    float*             out_reward,
    float*             out_terminated,
    float*             out_proprio,
    float*             out_anchor_rel,
    float*             out_root_err,
    float*             out_mberr,
    cudaStream_t       stream
) {
    if (scfg == nullptr || scfg->model == nullptr || tcfg == nullptr || tcfg->model == nullptr || tcfg->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = scfg->num_worlds;
    if (W <= 0) return 0;

    constexpr int PREP_WPB = 2;
    const int prep_grid = (W + PREP_WPB - 1) / PREP_WPB;
    if (is_fp16 != 0) {
        bones_fk::k_bones_step_prep_v5<__half, PREP_WPB><<<prep_grid, 32 * PREP_WPB, 0, stream>>>(
            scfg->model, tcfg->bm, W, residual_action, action_range, tcfg->anchor_pelvis,
            act_raw, frame_in, ref_last, reinterpret_cast<const __half*>(bones_ref_table),
            out_a_nm, out_ctrl, out_f_next,
            step_qpos_2w, step_bpos, step_bquat, step_blin, step_bang,
            tcfg->ctrl_delay_prev, tcfg->ctrl_delay_d
        );
    } else {
        bones_fk::k_bones_step_prep_v5<float, PREP_WPB><<<prep_grid, 32 * PREP_WPB, 0, stream>>>(
            scfg->model, tcfg->bm, W, residual_action, action_range, tcfg->anchor_pelvis,
            act_raw, frame_in, ref_last, reinterpret_cast<const float*>(bones_ref_table),
            out_a_nm, out_ctrl, out_f_next,
            step_qpos_2w, step_bpos, step_bquat, step_blin, step_bang,
            tcfg->ctrl_delay_prev, tcfg->ctrl_delay_d
        );
    }
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return (int)ce;

    int rc = g1_launch_forward_pure(
        scfg, q_in, v_in, out_ctrl,
        mu_robot, com_off, nullptr,
        q_out, v_out, ws_in, ws_out,
        clear_ws, tape_buf, nullptr, wpb_mode,
        nullptr, nullptr, nullptr, stream
    );
    if (rc != 0) return rc;

    constexpr int FWD_WPB = 2;
    const int grid = (W + FWD_WPB - 1) / FWD_WPB;
    bm_task::k_kin_bm_obs_rew_indexed_fwd_t<FWD_WPB><<<grid, 32 * FWD_WPB, 0, stream>>>(
        *tcfg, W, with_term_penalty,
        q_out, v_out, out_a_nm, prev_action, enc_bias,
        step_qpos_2w, step_bpos, step_bquat, step_blin, step_bang,
        idx_0_W, idx_W_2W, is_fresh,
        out_reward, out_terminated, out_proprio, out_anchor_rel, out_root_err, nullptr, out_mberr
    );
    return (int)cudaGetLastError();
}
