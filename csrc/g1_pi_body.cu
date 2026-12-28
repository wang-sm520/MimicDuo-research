// ============================================================================
// G1Cuda Deployable Actor-Decoder Local-Pelvis 14-Body FK Features (Tier-1 #2)
// ============================================================================
// Exact PyTorch/CUDA mirror of XMimic v6 `--pi_body 3` (decoder-only) on G1's
// 14 BM_BODIES links, computed STRICTLY from deployable proprioception:
//   - q_j   = prop[0:29]  + q0
//   - qd_j  = prop[29:58] * 5.0
//   - w_loc = prop[58:61] * 2.0
//   - up    = -prop[61:64]  (-grav_b)
// and next reference frame f1 = min(f + 1, clip_end).
//
// Output layout (224 floats / BF16 written at aobs[w, pi_off : pi_off + 224]):
//   [  0.. 42): e_pos[14, 3]     = clamp((x_rob - x_ref) / 0.1, -5, 5)
//   [ 42.. 84): e_vel[14, 3]     = clamp(v_rob - v_ref, -5, 5)
//   [ 84.. 98): h_rob[14]        = (h_r - min_b h_r) / 0.3
//   [ 98..112): close_rob[14]    = exp(-(h_r - min_b h_r) / 0.03)
//   [112..154): x_ref[14, 3]     / 0.3
//   [154..196): v_ref[14, 3]
//   [196..210): h_ref[14]        = (h_f - min_b h_f) / 0.3
//   [210..224): close_ref[14]    = exp(-(h_f - min_b h_f) / 0.03)
//
// Backward kernel `g1_launch_pi_body_bwd`:
//   Exact analytical reverse-mode VJP via 30-lane register Kogge-Stone subtree
//   reductions (`g1_tree_subtree_sum_v3`) — ZERO loops, ZERO quaternion backward,
//   accumulating `gamma * dL/dprop[0..64]` directly into `g_prop[w, 0..64]`.
// ============================================================================

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

static constexpr int PI_BODY_DIM = 16 * BM_NUM_BODIES; // 224

namespace pi_body_cu {

template <typename AobsT>
__device__ __forceinline__ float load_aobs(const AobsT* __restrict__ ptr, size_t idx);

template <>
__device__ __forceinline__ float load_aobs<__nv_bfloat16>(const __nv_bfloat16* __restrict__ ptr, size_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_aobs<float>(const float* __restrict__ ptr, size_t idx) {
    return ptr[idx];
}

template <typename AobsT>
__device__ __forceinline__ void store_aobs(AobsT* __restrict__ ptr, size_t idx, float v);

template <>
__device__ __forceinline__ void store_aobs<__nv_bfloat16>(__nv_bfloat16* __restrict__ ptr, size_t idx, float v) {
    ptr[idx] = __float2bfloat16(v);
}

template <>
__device__ __forceinline__ void store_aobs<float>(float* __restrict__ ptr, size_t idx, float v) {
    ptr[idx] = v;
}

// Execute 4-chain lockstep local-pelvis-frame 30-body FK for a single chain_id in 0..3.
// Root body 0 is fixed at X=(0,0,0), Q=(0,0,0,1), V=(0,0,0), W=w_root.
__device__ __forceinline__ void run_local_chain_4(
    const G1CudaModel* __restrict__ model,
    int chain_id,
    float3 w_root,
    const float s_sc[G1_NB][2],
    const float s_qd[G1_NB],
    float s_X[G1_NB][3],
    float s_V[G1_NB][3],
    float s_W[G1_NB][3],
    float s_Z[G1_NB][3]
) {
    float4 Qp = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    float3 Xp = v3_zero();
    float3 Wp = w_root;
    float3 Vp = v3_zero();
    const int chain_len = (chain_id < 2) ? 6 : 10;
    for (int k = 0; k < chain_len; ++k) {
        int b = (chain_id == 0) ? (1 + k)
              : ((chain_id == 1) ? (7 + k)
              : ((chain_id == 2) ? (13 + k)
              : ((k < 3) ? (13 + k) : (20 + k))));
        bool do_write = !(chain_id == 3 && k < 3);

        float4 p2jq = g1_ldg_f4(&model->p2j_quat[b]);
        float4 p2jp = g1_ldg_f4(&model->p2j_pos[b]);
        int ax = __ldg(&model->axis_id[b]);
        float sb = s_sc[b][0];
        float cb = s_sc[b][1];
        float4 Qj = (p2jq.w == 1.0f) ? Qp : q4_mul(Qp, p2jq);
        float4 Qb = q4_mul_cardinal(Qj, ax, sb, cb);
        float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
        float3 Xb = v3_add(Xp, r);
        float3 zw = q4_col(Qb, ax);
        float3 Wb = v3_fma(zw, s_qd[b], Wp);
        float3 Vb = v3_add(Vp, v3_cross(Wp, r));
        if (do_write) {
            s_X[b][0] = Xb.x; s_X[b][1] = Xb.y; s_X[b][2] = Xb.z;
            s_V[b][0] = Vb.x; s_V[b][1] = Vb.y; s_V[b][2] = Vb.z;
            if (s_W != nullptr) { s_W[b][0] = Wb.x; s_W[b][1] = Wb.y; s_W[b][2] = Wb.z; }
            if (s_Z != nullptr) { s_Z[b][0] = zw.x; s_Z[b][1] = zw.y; s_Z[b][2] = zw.z; }
        }
        Qp = Qb; Xp = Xb; Wp = Wb; Vp = Vb;
    }
}

// Helper: load reference frame f1=(min(f+1, ref_last[f])) local (q_j, qd_j, w_loc, up_ref)
template <int REF_MODE>
__device__ __forceinline__ void load_ref_local_lane(
    const void*  __restrict__ ref_primary,   // bones_ref [F,71] (fp16/fp32) or ref_qpos_xyzw [F,36]
    const float* __restrict__ ref_qvel_opt,  // ref_qvel [F,35] (only when REF_MODE == 2)
    int32_t f1,
    int lane,
    float s_sc_ref[G1_NB][2],
    float s_qd_ref[G1_NB],
    float3& w_ref_out,
    float3& up_ref_out
) {
    if constexpr (REF_MODE == 0 || REF_MODE == 1) {
        using RefT = typename std::conditional<REF_MODE == 1, __half, float>::type;
        const RefT* row = reinterpret_cast<const RefT*>(ref_primary) + (size_t)f1 * BONES_REF_STRIDE;
        if (lane >= 1 && lane < G1_NB) {
            float qj = bones_fk::ref_load(row, 6 + lane);
            float s_a, c_a;
            g1_sincos_exact(0.5f * qj, s_a, c_a);
            s_sc_ref[lane][0] = s_a;
            s_sc_ref[lane][1] = c_a;
            s_qd_ref[lane] = bones_fk::ref_load(row, 41 + lane);
        }
        if (lane == 0) {
            bm_task::QuatW q = bones_fk::load_root_quat_unit(row);
            float3 rw = v3_make(bones_fk::ref_load(row, 39), bones_fk::ref_load(row, 40), bones_fk::ref_load(row, 41));
            w_ref_out = bm_task::qw_rot_inv(q, rw);
            float3 grav = bm_task::qw_grav_b(q);
            up_ref_out = v3_make(-grav.x, -grav.y, -grav.z);
            s_qd_ref[0] = 0.0f;
        }
    } else {
        const float* qp = reinterpret_cast<const float*>(ref_primary) + (size_t)f1 * G1_NQ;
        const float* qv = ref_qvel_opt + (size_t)f1 * G1_NV;
        if (lane >= 1 && lane < G1_NB) {
            float qj = qp[6 + lane];
            float s_a, c_a;
            g1_sincos_exact(0.5f * qj, s_a, c_a);
            s_sc_ref[lane][0] = s_a;
            s_sc_ref[lane][1] = c_a;
            s_qd_ref[lane] = qv[5 + lane];
        }
        if (lane == 0) {
            bm_task::QuatW q = bm_task::qw_from_xyzw(qp + 3);
            float inv_n = rsqrtf(fmaxf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z, 1e-12f));
            q.w *= inv_n; q.x *= inv_n; q.y *= inv_n; q.z *= inv_n;
            w_ref_out = v3_make(qv[3], qv[4], qv[5]);
            float3 grav = bm_task::qw_grav_b(q);
            up_ref_out = v3_make(-grav.x, -grav.y, -grav.z);
            s_qd_ref[0] = 0.0f;
        }
    }
    w_ref_out.x  = g1_shfl_idx_c<0>(w_ref_out.x);
    w_ref_out.y  = g1_shfl_idx_c<0>(w_ref_out.y);
    w_ref_out.z  = g1_shfl_idx_c<0>(w_ref_out.z);
    up_ref_out.x = g1_shfl_idx_c<0>(up_ref_out.x);
    up_ref_out.y = g1_shfl_idx_c<0>(up_ref_out.y);
    up_ref_out.z = g1_shfl_idx_c<0>(up_ref_out.z);
}

// ----------------------------------------------------------------------------
// 1. FORWARD KERNEL: 1 warp per world, 4 chains robot + 4 chains ref in parallel!
// ----------------------------------------------------------------------------
template <typename AobsT, int REF_MODE>
__global__ void __launch_bounds__(64)
k_pi_body_fwd(
    const G1CudaModel*  __restrict__ model,
    const BMTaskConsts* __restrict__ bm,
    int32_t        num_worlds,
    int32_t        aobs_stride,
    int32_t        prop_off,      // offset in aobs of newest 93D proprio slice
    int32_t        pi_off,        // offset in aobs where 224D pi_body is written
    const int32_t* __restrict__ frames,       // [W] current frame f
    const int32_t* __restrict__ ref_last,     // [F] last frame per clip
    const void*    __restrict__ ref_primary,  // bones_ref [F,71] or ref_qpos_xyzw [F,36]
    const float*   __restrict__ ref_qvel_opt, // [F,35] or nullptr
    const uint8_t* __restrict__ skip_mask,    // [W] optional: if != 0, skip (e.g., done_k already muxed from rst_aobs)
    AobsT*         __restrict__ aobs          // [W, aobs_stride] in/out
) {
    constexpr int WPB = 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;
    if (w >= num_worlds) return;
    if (skip_mask != nullptr && skip_mask[w] != 0u) return;

    __shared__ float s_sc_rob[WPB][G1_NB][2];
    __shared__ float s_qd_rob[WPB][G1_NB];
    __shared__ float s_X_rob[WPB][G1_NB][3];
    __shared__ float s_V_rob[WPB][G1_NB][3];

    __shared__ float s_sc_ref[WPB][G1_NB][2];
    __shared__ float s_qd_ref[WPB][G1_NB];
    __shared__ float s_X_ref[WPB][G1_NB][3];
    __shared__ float s_V_ref[WPB][G1_NB][3];

    const size_t a_base = (size_t)w * (size_t)aobs_stride;
    const size_t p_base = a_base + (size_t)prop_off;

    // 1a. Load robot deployable proprioception from aobs[w, prop_off : prop_off + 64]
    if (lane >= 1 && lane < G1_NB) {
        int j = lane - 1;
        float qj = load_aobs(aobs, p_base + j) + __ldg(&bm->q0[j]);
        float s_a, c_a;
        g1_sincos_exact(0.5f * qj, s_a, c_a);
        s_sc_rob[warp][lane][0] = s_a;
        s_sc_rob[warp][lane][1] = c_a;
        s_qd_rob[warp][lane] = load_aobs(aobs, p_base + 29 + j) * 5.0f;
    }
    float3 w_rob = v3_zero();
    float3 up_rob = v3_zero();
    if (lane == 0) {
        w_rob = v3_make(
            load_aobs(aobs, p_base + 58) * 2.0f,
            load_aobs(aobs, p_base + 59) * 2.0f,
            load_aobs(aobs, p_base + 60) * 2.0f
        );
        up_rob = v3_make(
            -load_aobs(aobs, p_base + 61),
            -load_aobs(aobs, p_base + 62),
            -load_aobs(aobs, p_base + 63)
        );
        s_qd_rob[warp][0] = 0.0f;
        s_X_rob[warp][0][0] = 0.0f; s_X_rob[warp][0][1] = 0.0f; s_X_rob[warp][0][2] = 0.0f;
        s_V_rob[warp][0][0] = 0.0f; s_V_rob[warp][0][1] = 0.0f; s_V_rob[warp][0][2] = 0.0f;
        s_X_ref[warp][0][0] = 0.0f; s_X_ref[warp][0][1] = 0.0f; s_X_ref[warp][0][2] = 0.0f;
        s_V_ref[warp][0][0] = 0.0f; s_V_ref[warp][0][1] = 0.0f; s_V_ref[warp][0][2] = 0.0f;
    }
    w_rob.x  = g1_shfl_idx_c<0>(w_rob.x);
    w_rob.y  = g1_shfl_idx_c<0>(w_rob.y);
    w_rob.z  = g1_shfl_idx_c<0>(w_rob.z);
    up_rob.x = g1_shfl_idx_c<0>(up_rob.x);
    up_rob.y = g1_shfl_idx_c<0>(up_rob.y);
    up_rob.z = g1_shfl_idx_c<0>(up_rob.z);

    // 1b. Load next reference frame f1 = min(f + 1, ref_last[f])
    const int32_t f0 = frames[w];
    const int32_t fl = ref_last[f0];
    const int32_t f1 = (f0 + 1 < fl) ? (f0 + 1) : fl;
    float3 w_ref = v3_zero();
    float3 up_ref = v3_zero();
    load_ref_local_lane<REF_MODE>(
        ref_primary, ref_qvel_opt, f1, lane,
        s_sc_ref[warp], s_qd_ref[warp], w_ref, up_ref
    );
    __syncwarp();

    // 2. Run 4 robot chains (lanes 0..3) and 4 ref chains (lanes 4..7) in parallel!
    if (lane < 4) {
        run_local_chain_4(model, lane, w_rob, s_sc_rob[warp], s_qd_rob[warp],
                          s_X_rob[warp], s_V_rob[warp], nullptr, nullptr);
    } else if (lane < 8) {
        run_local_chain_4(model, lane - 4, w_ref, s_sc_ref[warp], s_qd_ref[warp],
                          s_X_ref[warp], s_V_ref[warp], nullptr, nullptr);
    }
    __syncwarp();

    // 3. Extract 14 BM_BODIES, reduce min height, compute 224D features & store!
    float xr_x = 0.0f, xr_y = 0.0f, xr_z = 0.0f;
    float vr_x = 0.0f, vr_y = 0.0f, vr_z = 0.0f;
    float xf_x = 0.0f, xf_y = 0.0f, xf_z = 0.0f;
    float vf_x = 0.0f, vf_y = 0.0f, vf_z = 0.0f;
    float hr = 1e30f;
    float hf = 1e30f;
    if (lane < BM_NUM_BODIES) {
        int b = k_bm_link_ids[lane] - 2;
        xr_x = s_X_rob[warp][b][0]; xr_y = s_X_rob[warp][b][1]; xr_z = s_X_rob[warp][b][2];
        vr_x = s_V_rob[warp][b][0]; vr_y = s_V_rob[warp][b][1]; vr_z = s_V_rob[warp][b][2];
        xf_x = s_X_ref[warp][b][0]; xf_y = s_X_ref[warp][b][1]; xf_z = s_X_ref[warp][b][2];
        vf_x = s_V_ref[warp][b][0]; vf_y = s_V_ref[warp][b][1]; vf_z = s_V_ref[warp][b][2];
        hr = fmaf(xr_x, up_rob.x, fmaf(xr_y, up_rob.y, xr_z * up_rob.z));
        hf = fmaf(xf_x, up_ref.x, fmaf(xf_y, up_ref.y, xf_z * up_ref.z));
    }

    // 16-lane warp min reduction (exact over lanes 0..13)
    float min_hr = hr;
    float min_hf = hf;
    min_hr = fminf(min_hr, g1_shfl_xor_c<8>(min_hr));
    min_hr = fminf(min_hr, g1_shfl_xor_c<4>(min_hr));
    min_hr = fminf(min_hr, g1_shfl_xor_c<2>(min_hr));
    min_hr = fminf(min_hr, g1_shfl_xor_c<1>(min_hr));
    min_hf = fminf(min_hf, g1_shfl_xor_c<8>(min_hf));
    min_hf = fminf(min_hf, g1_shfl_xor_c<4>(min_hf));
    min_hf = fminf(min_hf, g1_shfl_xor_c<2>(min_hf));
    min_hf = fminf(min_hf, g1_shfl_xor_c<1>(min_hf));

    if (lane < BM_NUM_BODIES) {
        const size_t dst = a_base + (size_t)pi_off;
        const float inv03 = 1.0f / 0.3f;
        const float inv003 = 1.0f / 0.03f;

        float ex = fminf(fmaxf((xr_x - xf_x) * 10.0f, -5.0f), 5.0f);
        float ey = fminf(fmaxf((xr_y - xf_y) * 10.0f, -5.0f), 5.0f);
        float ez = fminf(fmaxf((xr_z - xf_z) * 10.0f, -5.0f), 5.0f);
        store_aobs(aobs, dst + 0  + lane * 3 + 0, ex);
        store_aobs(aobs, dst + 0  + lane * 3 + 1, ey);
        store_aobs(aobs, dst + 0  + lane * 3 + 2, ez);

        float evx = fminf(fmaxf(vr_x - vf_x, -5.0f), 5.0f);
        float evy = fminf(fmaxf(vr_y - vf_y, -5.0f), 5.0f);
        float evz = fminf(fmaxf(vr_z - vf_z, -5.0f), 5.0f);
        store_aobs(aobs, dst + 42 + lane * 3 + 0, evx);
        store_aobs(aobs, dst + 42 + lane * 3 + 1, evy);
        store_aobs(aobs, dst + 42 + lane * 3 + 2, evz);

        float dh_r = fmaxf(hr - min_hr, 0.0f);
        store_aobs(aobs, dst + 84 + lane, dh_r * inv03);
        store_aobs(aobs, dst + 98 + lane, __expf(-dh_r * inv003));

        store_aobs(aobs, dst + 112 + lane * 3 + 0, xf_x * inv03);
        store_aobs(aobs, dst + 112 + lane * 3 + 1, xf_y * inv03);
        store_aobs(aobs, dst + 112 + lane * 3 + 2, xf_z * inv03);

        store_aobs(aobs, dst + 154 + lane * 3 + 0, vf_x);
        store_aobs(aobs, dst + 154 + lane * 3 + 1, vf_y);
        store_aobs(aobs, dst + 154 + lane * 3 + 2, vf_z);

        float dh_f = fmaxf(hf - min_hf, 0.0f);
        store_aobs(aobs, dst + 196 + lane, dh_f * inv03);
        store_aobs(aobs, dst + 210 + lane, __expf(-dh_f * inv003));
    }
}

// ----------------------------------------------------------------------------
// 2. BACKWARD KERNEL: Exact analytical reverse-mode VJP -> g_prop[w, 0..64]
//    Uses 30-lane register Kogge-Stone g1_tree_subtree_sum_v3 (ZERO loops!).
// ----------------------------------------------------------------------------
template <typename AobsT>
__global__ void __launch_bounds__(64)
k_pi_body_bwd(
    const G1CudaModel*  __restrict__ model,
    const BMTaskConsts* __restrict__ bm,
    int32_t        num_worlds,
    int32_t        aobs_stride,
    int32_t        prop_off,
    int32_t        pi_off,
    float          gamma,
    const uint8_t* __restrict__ done_prev, // [W] optional: skip if != 0
    const AobsT*   __restrict__ aobs,      // [W, aobs_stride]
    const float*   __restrict__ d_aobs,    // [W, aobs_stride] FP32
    float*         __restrict__ g_prop     // [W, 93] FP32 (in/out +=)
) {
    constexpr int WPB = 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;
    if (w >= num_worlds) return;
    if (done_prev != nullptr && done_prev[w] != 0u) return;

    __shared__ float s_sc[WPB][G1_NB][2];
    __shared__ float s_qd[WPB][G1_NB];
    __shared__ float s_X[WPB][G1_NB][3];
    __shared__ float s_V[WPB][G1_NB][3];
    __shared__ float s_W[WPB][G1_NB][3];
    __shared__ float s_Z[WPB][G1_NB][3];
    __shared__ float s_gX[WPB][G1_NB][3];
    __shared__ float s_gV[WPB][G1_NB][3];

    const size_t a_base = (size_t)w * (size_t)aobs_stride;
    const size_t p_base = a_base + (size_t)prop_off;
    const size_t pi_base = a_base + (size_t)pi_off;

    // 1. Recompute robot local FK (with W and Z axes) from aobs[w, prop_off : prop_off + 64]
    if (lane >= 1 && lane < G1_NB) {
        int j = lane - 1;
        float qj = load_aobs(aobs, p_base + j) + __ldg(&bm->q0[j]);
        float s_a, c_a;
        g1_sincos_exact(0.5f * qj, s_a, c_a);
        s_sc[warp][lane][0] = s_a;
        s_sc[warp][lane][1] = c_a;
        s_qd[warp][lane] = load_aobs(aobs, p_base + 29 + j) * 5.0f;
    }
    if (lane < G1_NB) {
        s_gX[warp][lane][0] = 0.0f; s_gX[warp][lane][1] = 0.0f; s_gX[warp][lane][2] = 0.0f;
        s_gV[warp][lane][0] = 0.0f; s_gV[warp][lane][1] = 0.0f; s_gV[warp][lane][2] = 0.0f;
    }
    float3 w_rob = v3_zero();
    float3 up_rob = v3_zero();
    if (lane == 0) {
        w_rob = v3_make(
            load_aobs(aobs, p_base + 58) * 2.0f,
            load_aobs(aobs, p_base + 59) * 2.0f,
            load_aobs(aobs, p_base + 60) * 2.0f
        );
        up_rob = v3_make(
            -load_aobs(aobs, p_base + 61),
            -load_aobs(aobs, p_base + 62),
            -load_aobs(aobs, p_base + 63)
        );
        s_qd[warp][0] = 0.0f;
        s_X[warp][0][0] = 0.0f; s_X[warp][0][1] = 0.0f; s_X[warp][0][2] = 0.0f;
        s_V[warp][0][0] = 0.0f; s_V[warp][0][1] = 0.0f; s_V[warp][0][2] = 0.0f;
        s_W[warp][0][0] = w_rob.x; s_W[warp][0][1] = w_rob.y; s_W[warp][0][2] = w_rob.z;
        s_Z[warp][0][0] = 0.0f; s_Z[warp][0][1] = 0.0f; s_Z[warp][0][2] = 0.0f;
    }
    w_rob.x  = g1_shfl_idx_c<0>(w_rob.x);
    w_rob.y  = g1_shfl_idx_c<0>(w_rob.y);
    w_rob.z  = g1_shfl_idx_c<0>(w_rob.z);
    up_rob.x = g1_shfl_idx_c<0>(up_rob.x);
    up_rob.y = g1_shfl_idx_c<0>(up_rob.y);
    up_rob.z = g1_shfl_idx_c<0>(up_rob.z);
    __syncwarp();

    if (lane < 4) {
        run_local_chain_4(model, lane, w_rob, s_sc[warp], s_qd[warp],
                          s_X[warp], s_V[warp], s_W[warp], s_Z[warp]);
    }
    __syncwarp();

    // 2. Compute per-BM-body cotangents (gX, gV) and argmin height gradient + g_up
    float hr = 1e30f;
    int bm_b = -1;
    float3 xr = v3_zero();
    float3 vr = v3_zero();
    if (lane < BM_NUM_BODIES) {
        bm_b = k_bm_link_ids[lane] - 2;
        xr = v3_make(s_X[warp][bm_b][0], s_X[warp][bm_b][1], s_X[warp][bm_b][2]);
        vr = v3_make(s_V[warp][bm_b][0], s_V[warp][bm_b][1], s_V[warp][bm_b][2]);
        hr = v3_dot(xr, up_rob);
    }

    // Exact min height & lowest-index argmin across lanes 0..13
    float min_hr = hr;
    int min_idx = (lane < BM_NUM_BODIES) ? lane : 99;
    #pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        float o_hr = g1_shfl_xor(min_hr, mask);
        int o_idx  = g1_shfl_xor(min_idx, mask);
        if (o_hr < min_hr || (o_hr == min_hr && o_idx < min_idx)) {
            min_hr = o_hr;
            min_idx = o_idx;
        }
    }

    float dh_i = 0.0f;
    if (lane < BM_NUM_BODIES) {
        const float inv03 = 1.0f / 0.3f;
        const float inv003 = 1.0f / 0.03f;
        float dh_r = fmaxf(hr - min_hr, 0.0f);
        float close_r = __expf(-dh_r * inv003);
        float g_h = d_aobs[pi_base + 84 + lane];
        float g_c = d_aobs[pi_base + 98 + lane];
        dh_i = g_h * inv03 - g_c * close_r * inv003;
    }
    // Sum dh_i across lanes 0..13
    float dh_sum = dh_i;
    dh_sum += g1_shfl_xor_c<8>(dh_sum);
    dh_sum += g1_shfl_xor_c<4>(dh_sum);
    dh_sum += g1_shfl_xor_c<2>(dh_sum);
    dh_sum += g1_shfl_xor_c<1>(dh_sum);

    float3 g_up_part = v3_zero();
    if (lane < BM_NUM_BODIES) {
        float d_raw_h = dh_i - ((lane == min_idx) ? dh_sum : 0.0f);
        g_up_part = v3_scale(xr, d_raw_h);

        // Read reference x_ref, v_ref from stored aobs[pi_base + 112..196] for exact clamp mask!
        float xf_x = load_aobs(aobs, pi_base + 112 + lane * 3 + 0) * 0.3f;
        float xf_y = load_aobs(aobs, pi_base + 112 + lane * 3 + 1) * 0.3f;
        float xf_z = load_aobs(aobs, pi_base + 112 + lane * 3 + 2) * 0.3f;
        float vf_x = load_aobs(aobs, pi_base + 154 + lane * 3 + 0);
        float vf_y = load_aobs(aobs, pi_base + 154 + lane * 3 + 1);
        float vf_z = load_aobs(aobs, pi_base + 154 + lane * 3 + 2);

        float rx = (xr.x - xf_x) * 10.0f;
        float ry = (xr.y - xf_y) * 10.0f;
        float rz = (xr.z - xf_z) * 10.0f;
        float gex = (fabsf(rx) < 5.0f) ? (d_aobs[pi_base + 0 + lane * 3 + 0] * 10.0f) : 0.0f;
        float gey = (fabsf(ry) < 5.0f) ? (d_aobs[pi_base + 0 + lane * 3 + 1] * 10.0f) : 0.0f;
        float gez = (fabsf(rz) < 5.0f) ? (d_aobs[pi_base + 0 + lane * 3 + 2] * 10.0f) : 0.0f;

        float dvx = vr.x - vf_x;
        float dvy = vr.y - vf_y;
        float dvz = vr.z - vf_z;
        float gvx = (fabsf(dvx) < 5.0f) ? d_aobs[pi_base + 42 + lane * 3 + 0] : 0.0f;
        float gvy = (fabsf(dvy) < 5.0f) ? d_aobs[pi_base + 42 + lane * 3 + 1] : 0.0f;
        float gvz = (fabsf(dvz) < 5.0f) ? d_aobs[pi_base + 42 + lane * 3 + 2] : 0.0f;

        s_gX[warp][bm_b][0] = fmaf(d_raw_h, up_rob.x, gex);
        s_gX[warp][bm_b][1] = fmaf(d_raw_h, up_rob.y, gey);
        s_gX[warp][bm_b][2] = fmaf(d_raw_h, up_rob.z, gez);
        s_gV[warp][bm_b][0] = gvx;
        s_gV[warp][bm_b][1] = gvy;
        s_gV[warp][bm_b][2] = gvz;
    }

    // Reduce g_up across lanes 0..13
    float gup_x = g_up_part.x, gup_y = g_up_part.y, gup_z = g_up_part.z;
    gup_x += g1_shfl_xor_c<8>(gup_x); gup_x += g1_shfl_xor_c<4>(gup_x); gup_x += g1_shfl_xor_c<2>(gup_x); gup_x += g1_shfl_xor_c<1>(gup_x);
    gup_y += g1_shfl_xor_c<8>(gup_y); gup_y += g1_shfl_xor_c<4>(gup_y); gup_y += g1_shfl_xor_c<2>(gup_y); gup_y += g1_shfl_xor_c<1>(gup_y);
    gup_z += g1_shfl_xor_c<8>(gup_z); gup_z += g1_shfl_xor_c<4>(gup_z); gup_z += g1_shfl_xor_c<2>(gup_z); gup_z += g1_shfl_xor_c<1>(gup_z);
    __syncwarp();

    // 3. Exact 30-lane register Kogge-Stone subtree reductions (ZERO loops, ZERO SMEM!)
    float3 Xb  = v3_zero();
    float3 Vb  = v3_zero();
    float3 Wb  = v3_zero();
    float3 Zb  = v3_zero();
    float3 gXb = v3_zero();
    float3 gVb = v3_zero();
    if (lane < G1_NB) {
        Xb  = v3_make(s_X[warp][lane][0],  s_X[warp][lane][1],  s_X[warp][lane][2]);
        Vb  = v3_make(s_V[warp][lane][0],  s_V[warp][lane][1],  s_V[warp][lane][2]);
        Wb  = v3_make(s_W[warp][lane][0],  s_W[warp][lane][1],  s_W[warp][lane][2]);
        Zb  = v3_make(s_Z[warp][lane][0],  s_Z[warp][lane][1],  s_Z[warp][lane][2]);
        gXb = v3_make(s_gX[warp][lane][0], s_gX[warp][lane][1], s_gX[warp][lane][2]);
        gVb = v3_make(s_gV[warp][lane][0], s_gV[warp][lane][1], s_gV[warp][lane][2]);
    }

    float3 S_gX  = g1_tree_subtree_sum_v3(gXb, lane);
    float3 S_XgX = g1_tree_subtree_sum_v3(v3_cross(Xb, gXb), lane);
    float3 S_gV  = g1_tree_subtree_sum_v3(gVb, lane);
    float3 S_XgV = g1_tree_subtree_sum_v3(v3_cross(Xb, gVb), lane);
    float3 S_VgV = g1_tree_subtree_sum_v3(v3_cross(Vb, gVb), lane);

    // 4. Accumulate exact scaled gradients directly into g_prop[w, 0..64]
    const size_t gp_base = (size_t)w * BM_PROPRIO_DIM;
    if (lane >= 1 && lane < G1_NB) {
        int j = lane - 1;
        float3 M_pos = v3_sub(S_XgX, v3_cross(Xb, S_gX));
        float3 M_vel = v3_sub(S_XgV, v3_cross(Xb, S_gV));
        float3 M_vv  = v3_sub(S_VgV, v3_cross(Vb, S_gV));

        float g_qdj = v3_dot(Zb, M_vel);
        float g_qj  = v3_dot(Zb, v3_add(M_pos, M_vv)) + v3_dot(v3_cross(Wb, Zb), M_vel);

        g_prop[gp_base + j]      += gamma * g_qj;
        g_prop[gp_base + 29 + j] += gamma * 5.0f * g_qdj;
    } else if (lane == 0) {
        // w_loc = 2 * prop[58..61], up = -prop[61..64]
        g_prop[gp_base + 58] += gamma * 2.0f * S_XgV.x;
        g_prop[gp_base + 59] += gamma * 2.0f * S_XgV.y;
        g_prop[gp_base + 60] += gamma * 2.0f * S_XgV.z;
        g_prop[gp_base + 61] -= gamma * gup_x;
        g_prop[gp_base + 62] -= gamma * gup_y;
        g_prop[gp_base + 63] -= gamma * gup_z;
    }
}

} // namespace pi_body_cu

extern "C" int g1_launch_pi_body_fwd(
    const G1CudaModel*  model,
    const BMTaskConsts* bm,
    int32_t        num_worlds,
    int32_t        aobs_stride,
    int32_t        prop_off,
    int32_t        pi_off,
    int32_t        aobs_is_bf16,
    int32_t        ref_mode,      // 0=bones_fp32, 1=bones_fp16, 2=lafan_qpos_qvel
    const int32_t* frames,
    const int32_t* ref_last,
    const void*    ref_primary,
    const float*   ref_qvel_opt,
    const uint8_t* skip_mask,
    void*          aobs,
    cudaStream_t   stream
) {
    if (model == nullptr || bm == nullptr || frames == nullptr || ref_last == nullptr || ref_primary == nullptr || aobs == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    if (aobs_is_bf16 != 0) {
        auto* ao = reinterpret_cast<__nv_bfloat16*>(aobs);
        if (ref_mode == 1) {
            pi_body_cu::k_pi_body_fwd<__nv_bfloat16, 1><<<grid, 32 * WPB, 0, stream>>>(
                model, bm, num_worlds, aobs_stride, prop_off, pi_off,
                frames, ref_last, ref_primary, ref_qvel_opt, skip_mask, ao);
        } else if (ref_mode == 0) {
            pi_body_cu::k_pi_body_fwd<__nv_bfloat16, 0><<<grid, 32 * WPB, 0, stream>>>(
                model, bm, num_worlds, aobs_stride, prop_off, pi_off,
                frames, ref_last, ref_primary, ref_qvel_opt, skip_mask, ao);
        } else {
            pi_body_cu::k_pi_body_fwd<__nv_bfloat16, 2><<<grid, 32 * WPB, 0, stream>>>(
                model, bm, num_worlds, aobs_stride, prop_off, pi_off,
                frames, ref_last, ref_primary, ref_qvel_opt, skip_mask, ao);
        }
    } else {
        auto* ao = reinterpret_cast<float*>(aobs);
        if (ref_mode == 1) {
            pi_body_cu::k_pi_body_fwd<float, 1><<<grid, 32 * WPB, 0, stream>>>(
                model, bm, num_worlds, aobs_stride, prop_off, pi_off,
                frames, ref_last, ref_primary, ref_qvel_opt, skip_mask, ao);
        } else if (ref_mode == 0) {
            pi_body_cu::k_pi_body_fwd<float, 0><<<grid, 32 * WPB, 0, stream>>>(
                model, bm, num_worlds, aobs_stride, prop_off, pi_off,
                frames, ref_last, ref_primary, ref_qvel_opt, skip_mask, ao);
        } else {
            pi_body_cu::k_pi_body_fwd<float, 2><<<grid, 32 * WPB, 0, stream>>>(
                model, bm, num_worlds, aobs_stride, prop_off, pi_off,
                frames, ref_last, ref_primary, ref_qvel_opt, skip_mask, ao);
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pi_body_bwd(
    const G1CudaModel*  model,
    const BMTaskConsts* bm,
    int32_t        num_worlds,
    int32_t        aobs_stride,
    int32_t        prop_off,
    int32_t        pi_off,
    int32_t        aobs_is_bf16,
    float          gamma,
    const uint8_t* done_prev,
    const void*    aobs,
    const float*   d_aobs,
    float*         g_prop,
    cudaStream_t   stream
) {
    if (model == nullptr || bm == nullptr || aobs == nullptr || d_aobs == nullptr || g_prop == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    if (aobs_is_bf16 != 0) {
        pi_body_cu::k_pi_body_bwd<__nv_bfloat16><<<grid, 32 * WPB, 0, stream>>>(
            model, bm, num_worlds, aobs_stride, prop_off, pi_off, gamma,
            done_prev, reinterpret_cast<const __nv_bfloat16*>(aobs), d_aobs, g_prop);
    } else {
        pi_body_cu::k_pi_body_bwd<float><<<grid, 32 * WPB, 0, stream>>>(
            model, bm, num_worlds, aobs_stride, prop_off, pi_off, gamma,
            done_prev, reinterpret_cast<const float*>(aobs), d_aobs, g_prop);
    }
    return (int)cudaGetLastError();
}
