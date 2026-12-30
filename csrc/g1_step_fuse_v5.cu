// ============================================================================
// G1Cuda V5 Deep Step-Level Fused Kernels (Shared by SymSAPO & GSAC V6)
// ============================================================================
// Eliminates ~85 tiny Python/Triton kernel launches per rollout step (forward + backward):
//   1. g1_launch_act_to_ctrl_indexed_fwd: act * action_range -> a_nm -> ctrl_of (+ f_next)
//   2. g1_launch_step_kin_bm_indexed_v5_fwd: chains (1) + forward_pure + kin_bm_obs_rew_v4
//   3. g1_launch_pack_post_and_mux_v5: bad/rew/term/done/trunc + cobs BF16 + stateless RNG obs noise
//                                      + vectorized hist shift + aobs BF16 + 15-buffer reset mux
//                                      + nullable out_aobs_post/out_cobs_post dead-write elimination!
//   4. g1_launch_bwd_ctrl_rms_v5: ctrl_of_vjp + ga combine + *action_range + ok_phys/ok_suffix
//                                 + exact O(W) RMS clip + d_logp + phys_w_sum in 1 cooperative kernel
//                                 (ZERO cudaMemsetAsync, ZERO ga_out readback, ZERO atomicAdd!)
//   5. g1_launch_bwd_prop_cotangents_v5: 96-thread/world coalesced register-buffered d_hist shift
//                                        + gq/gv/gpa handoff + g_anc/rerr/mberr + cg==0 fast path!
// ============================================================================

#pragma once

#include <atomic>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace step_v5 {

__device__ __forceinline__ float rng_u_sym(uint32_t step, uint32_t salt, uint32_t w, uint32_t d) {
    // Fast, high-quality stateless SplitMix32 hash -> uniform float in [-1.0f, 1.0f]
    uint32_t x = step * 0x9E3779B9u ^ (salt * 0x85EBCA6Bu) ^ (w * 0xC2B2AE35u) ^ (d * 0x27D4EB2Fu);
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x = x ^ (x >> 16);
    float u = (float)(x >> 8) * (1.0f / 16777216.0f);
    return u * 2.0f - 1.0f;
}

__device__ __forceinline__ __nv_bfloat16 f2bf(float x) {
    return __float2bfloat16(x);
}

// ----------------------------------------------------------------------------
// 1. Fused act_raw * action_range -> a_nm -> ctrl_of_indexed
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_act_to_ctrl_indexed_fwd(
    const BMTaskConsts* __restrict__ bm,
    int32_t        num_worlds,
    int32_t        residual_action,
    float          action_range,
    const float*   __restrict__ act_raw,        // [W, 29]
    const int32_t* __restrict__ frame_in,       // [W]
    const int32_t* __restrict__ ref_last,       // [F]
    const float*   __restrict__ ref_qpos_table, // [F, 36]
    float*         __restrict__ out_a_nm,       // [W, 29]
    float*         __restrict__ out_ctrl,       // [W, 29]
    int32_t*       __restrict__ out_f_next,     // [W]
    float*         __restrict__ ctrl_delay_prev = nullptr,
    const float*   __restrict__ ctrl_delay_d    = nullptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_worlds * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;

    const int32_t f0 = frame_in[w];
    const int32_t fl = ref_last[f0];
    const int32_t fn = (f0 + 1 < fl) ? (f0 + 1) : fl;
    if (j == 0 && out_f_next != nullptr) {
        out_f_next[w] = fn;
    }

    const float a_nm = act_raw[idx] * action_range;
    out_a_nm[idx] = a_nm;

    const float b = (residual_action != 0)
        ? ref_qpos_table[(size_t)fn * G1_NQ + 7 + j]
        : __ldg(&bm->q0[j]);
    const float raw = fmaf(__ldg(&bm->action_scale[j]), a_nm, b);
    const float ctrl_cmd = fminf(fmaxf(raw, __ldg(&bm->ctrl_lo[j])), __ldg(&bm->ctrl_hi[j]));
    if (ctrl_delay_prev != nullptr && ctrl_delay_d != nullptr) {
        const float d = __ldg(&ctrl_delay_d[w]);
        const float c_prev = ctrl_delay_prev[idx];
        out_ctrl[idx] = fmaf(d, c_prev - ctrl_cmd, ctrl_cmd);
        ctrl_delay_prev[idx] = ctrl_cmd;
    } else {
        out_ctrl[idx] = ctrl_cmd;
    }
}

// ----------------------------------------------------------------------------
// 2. Fused Post-Step Check + Pack (cobs/aobs BF16 + obs noise + hist shift) + 15-Buffer Reset Mux
// ----------------------------------------------------------------------------
struct StepPackMuxArgs {
    int32_t num_worlds;
    int32_t obs_hist;
    int32_t goal_steps;
    int32_t aobs_dim;
    int32_t cobs_dim;
    int32_t anc_a_dim;
    int32_t deployable;
    int32_t use_mberr;
    int32_t obs_noise;
    uint32_t step_salt;

    const uint32_t* rng_counter;   // [1] device counter
    const float* prop_noise_lim;   // [93] or nullptr
    const float* anc_noise_lim;    // [anc_a_dim] or nullptr

    // Current step inputs (read-only)
    const float* q_post;           // [W, 36]
    const float* v_post;           // [W, 35]
    const float* ws_post;          // [W, 35]
    const float* a_nm;             // [W, 29]
    const float* rew_raw;          // [W]
    const float* term_f;           // [W]
    const float* prop_post;        // [W, 93]
    const float* anc_post;         // [W, 9]
    const float* rerr_post;        // [W, 4]
    const float* mberr_post;       // [W, 239] or nullptr

    const int32_t* frame_post;     // [W]
    const int32_t* ep_k;           // [W]
    const int32_t* max_ep_per_env; // [W]
    const int32_t* ref_last;       // [F]
    const float*   goal_feat;      // [F, 68]
    const float*   fric_k;         // [W]
    const float*   enc_k;          // [W, 29]
    const float*   com_k;          // [W, 3]
    const __nv_bfloat16* hist_k;   // [W, H_obs, 93]

    // Reset pool inputs (read-only)
    const float*   rst_q;          // [W, 36]
    const float*   rst_v;          // [W, 35]
    const float*   rst_pa;         // [W, 29]
    const int32_t* rst_frame;      // [W]
    const int32_t* rst_ep;         // [W]
    const uint8_t* rst_fresh;      // [W]
    const float*   rst_fric;       // [W]
    const float*   rst_enc;        // [W, 29]
    const float*   rst_com;        // [W, 3]
    const __nv_bfloat16* rst_prop_noisy; // [W, 93] or nullptr
    const __nv_bfloat16* rst_anc_noisy;  // [W, anc_a_dim] or nullptr
    const __nv_bfloat16* rst_hist;       // [W, H_obs, 93]
    const __nv_bfloat16* rst_aobs;       // [W, aobs_dim]
    const __nv_bfloat16* rst_cobs;       // [W, cobs_dim]

    // Pre-reset outputs for step k (for replay / terminal bootstrap / logging)
    float*   out_rew;              // [W]
    float*   out_rew_pure;         // [W]
    uint8_t* out_term;             // [W] (bool)
    uint8_t* out_done;             // [W] (bool)
    uint8_t* out_trunc;            // [W] (bool)
    uint8_t* out_bad;              // [W] (bool)
    __nv_bfloat16* out_cobs_post;       // [W, cobs_dim] or nullptr!
    __nv_bfloat16* out_aobs_post;       // [W, aobs_dim] or nullptr!
    __nv_bfloat16* out_prop_noisy_post; // [W, 93] or nullptr
    __nv_bfloat16* out_anc_noisy_post;  // [W, anc_a_dim] or nullptr

    // Post-mux next-step buffers [k+1]
    float*   next_q;               // [W, 36]
    float*   next_v;               // [W, 35]
    float*   next_ws;              // [W, 35]
    float*   next_pa;              // [W, 29]
    int32_t* next_frame;           // [W]
    int32_t* next_ep;              // [W]
    uint8_t* next_fresh;           // [W]
    float*   next_fric;            // [W]
    float*   next_enc;             // [W, 29]
    float*   next_com;             // [W, 3]
    __nv_bfloat16* next_prop_noisy; // [W, 93] or nullptr
    __nv_bfloat16* next_anc_noisy;  // [W, anc_a_dim] or nullptr
    __nv_bfloat16* next_hist;       // [W, H_obs, 93]
    __nv_bfloat16* next_aobs;       // [W, aobs_dim]
    __nv_bfloat16* next_cobs;       // [W, cobs_dim]

    // Optional BONES-SEED compact ref [F, 71] fp16/fp32 (nullptr -> use goal_feat [F, 68])
    const void* bones_ref;
    int32_t     bones_is_fp16;
    int32_t     obs_noise_start_env;

    // --- K2.4 Additive Optional Fields (append-only, default 0/nullptr -> 100% backward compatible!) ---
    const int32_t* goal_offsets_i32;
    const float*   ref_q_post;
    float*         out_risk;
    float          risk_z_dead;
    float          risk_inv_z_span;
    float          risk_g_dead;
    float          risk_inv_g_span;
    const BMTaskConsts* bm;
};

// Alignment-safe vectorized BF16 bulk copy (16B uint4 / 8B uint2 / 4B uint32_t / scalar fallback)
__device__ __forceinline__ void copy_bf16_vec(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n,
    int lane
) {
    const uintptr_t bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((bits & 15u) == 0u) {
        const int n8 = n >> 3;
        uint4* __restrict__ d8 = reinterpret_cast<uint4*>(dst);
        const uint4* __restrict__ s8 = reinterpret_cast<const uint4*>(src);
        for (int i = lane; i < n8; i += 32) {
            d8[i] = __ldg(&s8[i]);
        }
        const int tail = n8 << 3;
        if (tail + lane < n) {
            dst[tail + lane] = __ldg(&src[tail + lane]);
        }
    } else if ((bits & 7u) == 0u) {
        const int n4 = n >> 2;
        uint2* __restrict__ d4 = reinterpret_cast<uint2*>(dst);
        const uint2* __restrict__ s4 = reinterpret_cast<const uint2*>(src);
        for (int i = lane; i < n4; i += 32) {
            d4[i] = __ldg(&s4[i]);
        }
        const int tail = n4 << 2;
        if (tail + lane < n) {
            dst[tail + lane] = __ldg(&src[tail + lane]);
        }
    } else if ((bits & 3u) == 0u) {
        const int n2 = n >> 1;
        uint32_t* __restrict__ d2 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* __restrict__ s2 = reinterpret_cast<const uint32_t*>(src);
        for (int i = lane; i < n2; i += 32) {
            d2[i] = __ldg(&s2[i]);
        }
        const int tail = n2 << 1;
        if (tail + lane < n) {
            dst[tail + lane] = __ldg(&src[tail + lane]);
        }
    } else {
        for (int i = lane; i < n; i += 32) {
            dst[i] = __ldg(&src[i]);
        }
    }
}

// Vectorized BF16 fan-out copy where hsrc is 2-byte offset from 4B boundary (hsrc = hist_k + h_base + 93)
// so (hsrc - 1) is guaranteed 4-byte aligned and in-bounds!
template <bool WRITE_APOST, bool WRITE_NEXT>
__device__ __forceinline__ void shift_hist_bf16_vec(
    const __nv_bfloat16* __restrict__ hsrc,
    __nv_bfloat16* __restrict__ ao_dst,
    __nv_bfloat16* __restrict__ nh_dst,
    __nv_bfloat16* __restrict__ na_dst,
    int total_hist,
    int lane
) {
    if (total_hist <= 0) return;
    uintptr_t dst_bits = 0u;
    if constexpr (WRITE_APOST) dst_bits |= reinterpret_cast<uintptr_t>(ao_dst);
    if constexpr (WRITE_NEXT)  dst_bits |= reinterpret_cast<uintptr_t>(nh_dst) | reinterpret_cast<uintptr_t>(na_dst);
    const uintptr_t src_mod = reinterpret_cast<uintptr_t>(hsrc) & 3u;

    if (src_mod == 2u && (dst_bits & 3u) == 0u && total_hist >= 66) {
        const uint32_t* __restrict__ s32 = reinterpret_cast<const uint32_t*>(hsrc - 1);
        uint32_t* __restrict__ ao32 = WRITE_APOST ? reinterpret_cast<uint32_t*>(ao_dst) : nullptr;
        uint32_t* __restrict__ nh32 = WRITE_NEXT  ? reinterpret_cast<uint32_t*>(nh_dst) : nullptr;
        uint32_t* __restrict__ na32 = WRITE_NEXT  ? reinterpret_cast<uint32_t*>(na_dst) : nullptr;
        const int n2 = total_hist >> 1;
        int base = 0;
        for (; base + 64 < n2; base += 64) {
            uint32_t w0 = __ldg(&s32[base + lane]);
            uint32_t w1 = __ldg(&s32[base + 32 + lane]);
            uint32_t w0_hi = __shfl_down_sync(G1_FULL_MASK, w0, 1);
            uint32_t w1_0  = __shfl_sync(G1_FULL_MASK, w1, 0);
            if (lane == 31) w0_hi = w1_0;
            uint32_t w1_hi = __shfl_down_sync(G1_FULL_MASK, w1, 1);
            if (lane == 31) w1_hi = __ldg(&s32[base + 64]);
            uint32_t p0 = __funnelshift_r(w0, w0_hi, 16);
            uint32_t p1 = __funnelshift_r(w1, w1_hi, 16);
            if constexpr (WRITE_APOST) { ao32[base + lane] = p0; ao32[base + 32 + lane] = p1; }
            if constexpr (WRITE_NEXT) {
                nh32[base + lane] = p0; nh32[base + 32 + lane] = p1;
                na32[base + lane] = p0; na32[base + 32 + lane] = p1;
            }
        }
        if (base + 32 < n2) {
            uint32_t w0 = __ldg(&s32[base + lane]);
            uint32_t w0_hi = __shfl_down_sync(G1_FULL_MASK, w0, 1);
            if (lane == 31) w0_hi = __ldg(&s32[base + 32]);
            uint32_t p0 = __funnelshift_r(w0, w0_hi, 16);
            if constexpr (WRITE_APOST) ao32[base + lane] = p0;
            if constexpr (WRITE_NEXT)  { nh32[base + lane] = p0; na32[base + lane] = p0; }
            base += 32;
        }
        for (int idx = (base << 1) + lane; idx < total_hist; idx += 32) {
            __nv_bfloat16 hv = __ldg(&hsrc[idx]);
            if constexpr (WRITE_APOST) ao_dst[idx] = hv;
            if constexpr (WRITE_NEXT)  { nh_dst[idx] = hv; na_dst[idx] = hv; }
        }
    } else {
        int idx = lane;
        for (; idx + 32 < total_hist; idx += 64) {
            __nv_bfloat16 hv0 = __ldg(&hsrc[idx]);
            __nv_bfloat16 hv1 = __ldg(&hsrc[idx + 32]);
            if constexpr (WRITE_APOST) { ao_dst[idx] = hv0; ao_dst[idx + 32] = hv1; }
            if constexpr (WRITE_NEXT) {
                nh_dst[idx] = hv0; nh_dst[idx + 32] = hv1;
                na_dst[idx] = hv0; na_dst[idx + 32] = hv1;
            }
        }
        if (idx < total_hist) {
            __nv_bfloat16 hv0 = __ldg(&hsrc[idx]);
            if constexpr (WRITE_APOST) ao_dst[idx] = hv0;
            if constexpr (WRITE_NEXT)  { nh_dst[idx] = hv0; na_dst[idx] = hv0; }
        }
    }
}

template <typename RefT, bool WRITE_APOST, bool WRITE_CPOST>
__device__ __forceinline__ void emit_bones_goal_row(
    const RefT* __restrict__ row,
    const float* __restrict__ gt,
    float q0_lane,
    __nv_bfloat16* __restrict__ out_cobs_post,
    __nv_bfloat16* __restrict__ out_aobs_post,
    __nv_bfloat16* __restrict__ next_cobs,
    __nv_bfloat16* __restrict__ next_aobs,
    size_t cdst,
    size_t adst,
    bool done_k,
    int lane
) {
    const float f0 = (lane < G1_NU)
        ? (bones_fk::ref_load(row, 7 + lane) - q0_lane)
        : (bones_fk::ref_load(row, 42 + (lane - G1_NU)) * 0.2f);
    const float f1 = (lane < 26)
        ? (bones_fk::ref_load(row, 45 + lane) * 0.2f)
        : gt[lane - 26];
    const __nv_bfloat16 v0 = f2bf(f0);
    const __nv_bfloat16 v1 = f2bf(f1);

    if constexpr (WRITE_CPOST) {
        out_cobs_post[cdst + lane]      = v0;
        out_cobs_post[cdst + 32 + lane] = v1;
    }
    if constexpr (WRITE_APOST) {
        out_aobs_post[adst + lane]      = v0;
        out_aobs_post[adst + 32 + lane] = v1;
    }
    if (!done_k) {
        next_cobs[cdst + lane]      = v0;
        next_cobs[cdst + 32 + lane] = v1;
        next_aobs[adst + lane]      = v0;
        next_aobs[adst + 32 + lane] = v1;
    }
    if (lane < 4) {
        const __nv_bfloat16 v2 = f2bf(gt[6 + lane]);
        if constexpr (WRITE_CPOST) out_cobs_post[cdst + 64 + lane] = v2;
        if constexpr (WRITE_APOST) out_aobs_post[adst + 64 + lane] = v2;
        if (!done_k) {
            next_cobs[cdst + 64 + lane] = v2;
            next_aobs[adst + 64 + lane] = v2;
        }
    }
}

template <int WPB, bool WRITE_APOST, bool WRITE_CPOST>
__global__ void __launch_bounds__(32 * WPB, (WPB == 1) ? 20 : (24 / WPB))
k_pack_post_and_mux_v5_t(const __grid_constant__ StepPackMuxArgs a) {
    const int lane = threadIdx.x & 31;
    const int warp = (WPB > 1) ? (threadIdx.x >> 5) : 0;
    const int w = blockIdx.x * WPB + warp;
    if (w >= a.num_worlds) return;

    const int32_t f_post = a.frame_post[w];
    const int32_t flast  = a.ref_last[f_post];
    const int32_t ep_nxt = a.ep_k[w] + 1;

    // 1. Finite check over q_post[36] & v_post[35] + Section 1b risk + Section 2 state mux
    bool done_k;
    {
        const size_t qb = (size_t)w * G1_NQ;
        const size_t vb = (size_t)w * G1_NV;
        const size_t ab = (size_t)w * G1_NU;

        const float q0 = a.q_post[qb + lane];
        const float q1 = (lane < 4) ? a.q_post[qb + 32 + lane] : 0.0f;
        const float v0 = a.v_post[vb + lane];
        const float v1 = (lane < 3) ? a.v_post[vb + 32 + lane] : 0.0f;
        const bool bad_lane = g1_is_nonfinite(q0) || (lane < 4 && g1_is_nonfinite(q1)) ||
                              g1_is_nonfinite(v0) || (lane < 3 && g1_is_nonfinite(v1));
        const bool bad_k = __any_sync(G1_FULL_MASK, bad_lane);

        const bool term_k  = (a.term_f[w] > 0.5f) || bad_k;
        const bool cend_k  = (f_post >= flast);
        const bool tout_k  = (ep_nxt >= a.max_ep_per_env[w]);
        done_k             = term_k || cend_k || tout_k;
        const bool trunc_k = (cend_k || tout_k) && (!term_k);

        if (lane == 0) {
            float rw = a.rew_raw[w];
            float rs = (bad_k || g1_is_nonfinite(rw)) ? 0.0f : rw;
            a.out_rew[w] = rs;
            if (a.out_rew_pure != nullptr) a.out_rew_pure[w] = rs;
            a.out_term[w]  = term_k  ? 1u : 0u;
            a.out_done[w]  = done_k  ? 1u : 0u;
            a.out_trunc[w] = trunc_k ? 1u : 0u;
            a.out_bad[w]   = bad_k   ? 1u : 0u;

            a.next_frame[w] = done_k ? a.rst_frame[w] : f_post;
            a.next_ep[w]    = done_k ? a.rst_ep[w]    : ep_nxt;
            a.next_fresh[w] = done_k ? a.rst_fresh[w] : 0u;
            a.next_fric[w]  = done_k ? a.rst_fric[w]  : a.fric_k[w];
        }

        // 1b. Optional Fused Failure Proximity (reuses q0 registers -> ZERO extra q_post reads!)
        if (a.out_risk != nullptr) {
            float qz_s = g1_shfl_idx_c<2>(q0);
            float qx_s = g1_shfl_idx_c<3>(q0);
            float qy_s = g1_shfl_idx_c<4>(q0);
            if (lane == 0) {
                float qz_r = 0.0f, qx_r = 0.0f, qy_r = 0.0f;
                if (a.ref_q_post != nullptr) {
                    qz_r = __ldg(&a.ref_q_post[qb + 2]);
                    qx_r = __ldg(&a.ref_q_post[qb + 3]);
                    qy_r = __ldg(&a.ref_q_post[qb + 4]);
                } else if (a.bones_ref != nullptr) {
                    const size_t rb = (size_t)f_post * BONES_REF_STRIDE;
                    if (a.bones_is_fp16 != 0) {
                        const __half* br = reinterpret_cast<const __half*>(a.bones_ref) + rb;
                        qz_r = __half2float(__ldg(&br[2]));
                        qx_r = __half2float(__ldg(&br[4]));
                        qy_r = __half2float(__ldg(&br[5]));
                    } else {
                        const float* br = reinterpret_cast<const float*>(a.bones_ref) + rb;
                        qz_r = __ldg(&br[2]);
                        qx_r = __ldg(&br[4]);
                        qy_r = __ldg(&br[5]);
                    }
                }
                float z_diff = fabsf(qz_s - qz_r);
                float g_sim  = 2.0f * fmaf(qx_s, qx_s, qy_s * qy_s) - 1.0f;
                float g_ref  = 2.0f * fmaf(qx_r, qx_r, qy_r * qy_r) - 1.0f;
                float g_diff = fabsf(g_sim - g_ref);
                float uz = fmaxf((z_diff - a.risk_z_dead) * a.risk_inv_z_span, 0.0f);
                float ug = fmaxf((g_diff - a.risk_g_dead) * a.risk_inv_g_span, 0.0f);
                a.out_risk[w] = fmaxf(uz, ug);
            }
        }

        // 2. Mux q, v, ws, pa, enc, com
        a.next_q[qb + lane] = done_k ? __ldg(&a.rst_q[qb + lane]) : q0;
        if (lane < 4) a.next_q[qb + 32 + lane] = done_k ? __ldg(&a.rst_q[qb + 32 + lane]) : q1;
        a.next_v[vb + lane] = done_k ? __ldg(&a.rst_v[vb + lane]) : v0;
        if (lane < 3) a.next_v[vb + 32 + lane] = done_k ? __ldg(&a.rst_v[vb + 32 + lane]) : v1;
        a.next_ws[vb + lane] = done_k ? 0.0f : __ldg(&a.ws_post[vb + lane]);
        if (lane < 3) a.next_ws[vb + 32 + lane] = done_k ? 0.0f : __ldg(&a.ws_post[vb + 32 + lane]);
        if (lane < G1_NU) {
            a.next_pa[ab + lane]  = done_k ? __ldg(&a.rst_pa[ab + lane])  : __ldg(&a.a_nm[ab + lane]);
            a.next_enc[ab + lane] = done_k ? __ldg(&a.rst_enc[ab + lane]) : __ldg(&a.enc_k[ab + lane]);
        }
        if (lane < 3) {
            size_t cb = (size_t)w * 3 + lane;
            a.next_com[cb] = done_k ? __ldg(&a.rst_com[cb]) : __ldg(&a.com_k[cb]);
        }
    }

    const int H_obs = a.obs_hist;
    const int h_off = H_obs * BM_PROPRIO_DIM;
    const size_t c_base = (size_t)w * (size_t)a.cobs_dim;
    const size_t a_base = (size_t)w * (size_t)a.aobs_dim;
    const size_t h_base = (size_t)w * (size_t)h_off;

    // Fast early-exit for reset envs when no post-obs buffers are requested!
    // Skips RNG, proprio/anc/rerr/mberr packing, history shift, AND all 8 BONES goal frames!
    if constexpr (!WRITE_APOST && !WRITE_CPOST) {
        if (done_k && a.out_prop_noisy_post == nullptr && a.next_prop_noisy == nullptr
                   && a.out_anc_noisy_post == nullptr  && a.next_anc_noisy == nullptr) {
            copy_bf16_vec(a.next_hist + h_base, a.rst_hist + h_base, h_off, lane);
            copy_bf16_vec(a.next_aobs + a_base, a.rst_aobs + a_base, a.aobs_dim, lane);
            copy_bf16_vec(a.next_cobs + c_base, a.rst_cobs + c_base, a.cobs_dim, lane);
            return;
        }
    }

    const uint32_t rcnt = (a.rng_counter != nullptr) ? __ldg(a.rng_counter) : 0u;
    const bool need_a_obs = WRITE_APOST || (!done_k) || (a.out_prop_noisy_post != nullptr) || (a.next_prop_noisy != nullptr);
    const bool need_c_obs = WRITE_CPOST || (!done_k);

    // 3. Proprio (93D) -> cobs_post[0..93), noisy p_post -> hist_next & aobs_post last slot
    if (need_a_obs || need_c_obs) {
        const size_t pb = (size_t)w * BM_PROPRIO_DIM;
        const bool do_noise = (a.obs_noise != 0 && w >= a.obs_noise_start_env && a.prop_noise_lim != nullptr);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int d = k * 32 + lane;
            if (d < BM_PROPRIO_DIM) {
                float pv = __ldg(&a.prop_post[pb + d]);
                if (need_c_obs) {
                    __nv_bfloat16 pv_bf = f2bf(pv);
                    if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + d] = pv_bf;
                    if (!done_k) a.next_cobs[c_base + d] = pv_bf;
                }
                if (need_a_obs) {
                    float pn = pv;
                    if (do_noise) {
                        pn += rng_u_sym(rcnt, a.step_salt, (uint32_t)w, (uint32_t)d) * __ldg(&a.prop_noise_lim[d]);
                    }
                    __nv_bfloat16 pn_bf = f2bf(pn);
                    if (a.out_prop_noisy_post != nullptr) a.out_prop_noisy_post[pb + d] = pn_bf;
                    if (a.next_prop_noisy != nullptr) {
                        a.next_prop_noisy[pb + d] = done_k ? a.rst_prop_noisy[pb + d] : pn_bf;
                    }
                    if constexpr (WRITE_APOST) {
                        a.out_aobs_post[a_base + (H_obs - 1) * BM_PROPRIO_DIM + d] = pn_bf;
                    }
                    if (!done_k) {
                        a.next_hist[h_base + (H_obs - 1) * BM_PROPRIO_DIM + d] = pn_bf;
                        a.next_aobs[a_base + (H_obs - 1) * BM_PROPRIO_DIM + d] = pn_bf;
                    }
                }
            }
        }
    }

    // 4. Vectorized coalesced shift of older history frames (0 .. H_obs-2)
    {
        const int total_hist = (H_obs - 1) * BM_PROPRIO_DIM;
        const __nv_bfloat16* __restrict__ hsrc = a.hist_k + h_base + BM_PROPRIO_DIM;
        if (!done_k) {
            shift_hist_bf16_vec<WRITE_APOST, true>(
                hsrc,
                WRITE_APOST ? (a.out_aobs_post + a_base) : nullptr,
                a.next_hist + h_base,
                a.next_aobs + a_base,
                total_hist, lane
            );
        } else if constexpr (WRITE_APOST) {
            shift_hist_bf16_vec<true, false>(
                hsrc, a.out_aobs_post + a_base, nullptr, nullptr, total_hist, lane
            );
        }
    }

    // 5. Anchor (9D) + RootErr (4D) -> cobs_post[93..106) and noisy anc_a -> aobs_post[h_off..]
    {
        const size_t anb = (size_t)w * BM_ANCHOR_DIM;
        const size_t reb = (size_t)w * BM_ROOT_ERR_DIM;
        if (need_c_obs) {
            if (lane < BM_ANCHOR_DIM) {
                __nv_bfloat16 av = f2bf(__ldg(&a.anc_post[anb + lane]));
                if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + 93 + lane] = av;
                if (!done_k) a.next_cobs[c_base + 93 + lane] = av;
            }
            if (lane < BM_ROOT_ERR_DIM) {
                __nv_bfloat16 rv = f2bf(__ldg(&a.rerr_post[reb + lane]));
                if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + 102 + lane] = rv;
                if (!done_k) a.next_cobs[c_base + 102 + lane] = rv;
            }
        }
        const bool need_anc_a = WRITE_APOST || (!done_k) || (a.out_anc_noisy_post != nullptr) || (a.next_anc_noisy != nullptr);
        if (need_anc_a && lane < a.anc_a_dim) {
            float bv = (a.deployable != 0)
                ? __ldg(&a.anc_post[anb + 3 + lane])
                : ((lane < BM_ANCHOR_DIM) ? __ldg(&a.anc_post[anb + lane]) : __ldg(&a.rerr_post[reb + (lane - BM_ANCHOR_DIM)]));
            if (a.obs_noise != 0 && w >= a.obs_noise_start_env && a.anc_noise_lim != nullptr) {
                bv += rng_u_sym(rcnt, a.step_salt + 131u, (uint32_t)w, (uint32_t)(93 + lane)) * __ldg(&a.anc_noise_lim[lane]);
            }
            __nv_bfloat16 bv_bf = f2bf(bv);
            size_t aab = (size_t)w * (size_t)a.anc_a_dim + lane;
            if (a.out_anc_noisy_post != nullptr) a.out_anc_noisy_post[aab] = bv_bf;
            if (a.next_anc_noisy != nullptr) {
                a.next_anc_noisy[aab] = done_k ? a.rst_anc_noisy[aab] : bv_bf;
            }
            if constexpr (WRITE_APOST) a.out_aobs_post[a_base + h_off + lane] = bv_bf;
            if (!done_k) a.next_aobs[a_base + h_off + lane] = bv_bf;
        }
    }

    // 6. Optional MB-Err (239D) -> cobs_post[106..345)
    const int c_gref_off = (a.use_mberr != 0 && a.mberr_post != nullptr) ? (106 + BM_MBERR_DIM) : 106;
    if (need_c_obs && a.use_mberr != 0 && a.mberr_post != nullptr) {
        const size_t mbb = (size_t)w * BM_MBERR_DIM;
        int d = lane;
        for (; d + 32 < BM_MBERR_DIM; d += 64) {
            __nv_bfloat16 m0 = f2bf(__ldg(&a.mberr_post[mbb + d]));
            __nv_bfloat16 m1 = f2bf(__ldg(&a.mberr_post[mbb + d + 32]));
            if constexpr (WRITE_CPOST) {
                a.out_cobs_post[c_base + 106 + d]      = m0;
                a.out_cobs_post[c_base + 106 + d + 32] = m1;
            }
            if (!done_k) {
                a.next_cobs[c_base + 106 + d]      = m0;
                a.next_cobs[c_base + 106 + d + 32] = m1;
            }
        }
        if (d < BM_MBERR_DIM) {
            __nv_bfloat16 m0 = f2bf(__ldg(&a.mberr_post[mbb + d]));
            if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + 106 + d] = m0;
            if (!done_k) a.next_cobs[c_base + 106 + d] = m0;
        }
    }

    // 7. Goal ref (goal_steps * 68) -> cobs & aobs (skip completely if done_k && !WRITE_APOST && !WRITE_CPOST!)
    // Use a.aobs_dim - a.goal_steps * 68 so optional decoder-side pi_body (224D) sits cleanly before goal_ref!
    __shared__ float s_gtail[WPB][16][10];
    const int a_gref_off = a.aobs_dim - a.goal_steps * 68;
    if (WRITE_APOST || WRITE_CPOST || !done_k) {
        if (a.bones_ref != nullptr) {
            const float q0_lane = (lane < G1_NU) ? __ldg(&a.bm->q0[lane]) : 0.0f;
            if (a.goal_steps <= 16) {
                int32_t my_fg = f_post;
                if (lane < a.goal_steps) {
                    const int32_t off_g = (a.goal_offsets_i32 != nullptr) ? __ldg(&a.goal_offsets_i32[lane]) : lane;
                    my_fg = (f_post + off_g < flast) ? (f_post + off_g) : flast;
                    if (a.bones_is_fp16 != 0) {
                        const __half* row = reinterpret_cast<const __half*>(a.bones_ref) + (size_t)my_fg * BONES_REF_STRIDE;
                        bones_fk::fill_goal_tail_single(row, s_gtail[warp][lane]);
                    } else {
                        const float* row = reinterpret_cast<const float*>(a.bones_ref) + (size_t)my_fg * BONES_REF_STRIDE;
                        bones_fk::fill_goal_tail_single(row, s_gtail[warp][lane]);
                    }
                }
                __syncwarp();
                if (a.bones_is_fp16 != 0) {
                    const __half* bref = reinterpret_cast<const __half*>(a.bones_ref);
                    for (int g = 0; g < a.goal_steps; ++g) {
                        const int32_t fg = __shfl_sync(G1_FULL_MASK, my_fg, g);
                        const __half* row = bref + (size_t)fg * BONES_REF_STRIDE;
                        emit_bones_goal_row<__half, WRITE_APOST, WRITE_CPOST>(
                            row, s_gtail[warp][g], q0_lane,
                            a.out_cobs_post, a.out_aobs_post, a.next_cobs, a.next_aobs,
                            c_base + c_gref_off + g * 68, a_base + a_gref_off + g * 68,
                            done_k, lane
                        );
                    }
                } else {
                    const float* bref = reinterpret_cast<const float*>(a.bones_ref);
                    for (int g = 0; g < a.goal_steps; ++g) {
                        const int32_t fg = __shfl_sync(G1_FULL_MASK, my_fg, g);
                        const float* row = bref + (size_t)fg * BONES_REF_STRIDE;
                        emit_bones_goal_row<float, WRITE_APOST, WRITE_CPOST>(
                            row, s_gtail[warp][g], q0_lane,
                            a.out_cobs_post, a.out_aobs_post, a.next_cobs, a.next_aobs,
                            c_base + c_gref_off + g * 68, a_base + a_gref_off + g * 68,
                            done_k, lane
                        );
                    }
                }
            } else {
                for (int g = 0; g < a.goal_steps; ++g) {
                    const int32_t off_g = (a.goal_offsets_i32 != nullptr) ? __ldg(&a.goal_offsets_i32[g]) : g;
                    const int32_t fg = (f_post + off_g < flast) ? (f_post + off_g) : flast;
                    if (a.bones_is_fp16 != 0) {
                        const __half* row = reinterpret_cast<const __half*>(a.bones_ref) + (size_t)fg * BONES_REF_STRIDE;
                        bones_fk::fill_goal_tail_warp(row, lane, s_gtail[warp][0]);
                        emit_bones_goal_row<__half, WRITE_APOST, WRITE_CPOST>(
                            row, s_gtail[warp][0], q0_lane,
                            a.out_cobs_post, a.out_aobs_post, a.next_cobs, a.next_aobs,
                            c_base + c_gref_off + g * 68, a_base + a_gref_off + g * 68,
                            done_k, lane
                        );
                    } else {
                        const float* row = reinterpret_cast<const float*>(a.bones_ref) + (size_t)fg * BONES_REF_STRIDE;
                        bones_fk::fill_goal_tail_warp(row, lane, s_gtail[warp][0]);
                        emit_bones_goal_row<float, WRITE_APOST, WRITE_CPOST>(
                            row, s_gtail[warp][0], q0_lane,
                            a.out_cobs_post, a.out_aobs_post, a.next_cobs, a.next_aobs,
                            c_base + c_gref_off + g * 68, a_base + a_gref_off + g * 68,
                            done_k, lane
                        );
                    }
                    __syncwarp();
                }
            }
        } else {
            for (int g = 0; g < a.goal_steps; ++g) {
                const int32_t off_g = (a.goal_offsets_i32 != nullptr) ? __ldg(&a.goal_offsets_i32[g]) : g;
                const int32_t fg = (f_post + off_g < flast) ? (f_post + off_g) : flast;
                const float* gf_row = a.goal_feat + (size_t)fg * 68;
                const size_t cdst = c_base + c_gref_off + g * 68;
                const size_t adst = a_base + a_gref_off + g * 68;
                __nv_bfloat16 v0 = f2bf(__ldg(&gf_row[lane]));
                __nv_bfloat16 v1 = f2bf(__ldg(&gf_row[lane + 32]));
                if constexpr (WRITE_CPOST) { a.out_cobs_post[cdst + lane] = v0; a.out_cobs_post[cdst + lane + 32] = v1; }
                if constexpr (WRITE_APOST) { a.out_aobs_post[adst + lane] = v0; a.out_aobs_post[adst + lane + 32] = v1; }
                if (!done_k) {
                    a.next_cobs[cdst + lane] = v0; a.next_cobs[cdst + lane + 32] = v1;
                    a.next_aobs[adst + lane] = v0; a.next_aobs[adst + lane + 32] = v1;
                }
                if (lane < 4) {
                    __nv_bfloat16 v2 = f2bf(__ldg(&gf_row[lane + 64]));
                    if constexpr (WRITE_CPOST) a.out_cobs_post[cdst + lane + 64] = v2;
                    if constexpr (WRITE_APOST) a.out_aobs_post[adst + lane + 64] = v2;
                    if (!done_k) {
                        a.next_cobs[cdst + lane + 64] = v2;
                        a.next_aobs[adst + lane + 64] = v2;
                    }
                }
            }
        }
    }

    // 8. Normalized DR xi_n (33D) -> cobs_post tail
    if (need_c_obs) {
        const int xi_off = c_gref_off + a.goal_steps * 68;
        const size_t ab = (size_t)w * G1_NU;
        if (lane == 0) {
            __nv_bfloat16 fn = f2bf((a.fric_k[w] - 0.75f) / 0.45f);
            if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + xi_off] = fn;
            if (!done_k) a.next_cobs[c_base + xi_off] = fn;
        }
        if (lane < G1_NU) {
            __nv_bfloat16 en = f2bf(a.enc_k[ab + lane] * 100.0f);
            if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + xi_off + 1 + lane] = en;
            if (!done_k) a.next_cobs[c_base + xi_off + 1 + lane] = en;
        }
        if (lane < 3) {
            __nv_bfloat16 cn = f2bf(a.com_k[(size_t)w * 3 + lane] * 20.0f);
            if constexpr (WRITE_CPOST) a.out_cobs_post[c_base + xi_off + 30 + lane] = cn;
            if (!done_k) a.next_cobs[c_base + xi_off + 30 + lane] = cn;
        }
    }

    // 9. When done_k is true, copy reset pool into next_hist / next_aobs / next_cobs (vectorized)!
    if (done_k) {
        copy_bf16_vec(a.next_hist + h_base, a.rst_hist + h_base, h_off, lane);
        copy_bf16_vec(a.next_aobs + a_base, a.rst_aobs + a_base, a.aobs_dim, lane);
        copy_bf16_vec(a.next_cobs + c_base, a.rst_cobs + c_base, a.cobs_dim, lane);
    }
}

// ----------------------------------------------------------------------------
// 3. Fused Backward Post-Adjoint: ctrl_of_vjp + ga combine + *action_range + ok masks + Exact RMS clip
// ----------------------------------------------------------------------------
struct BwdCtrlRmsArgs {
    int32_t num_worlds;
    int32_t residual_action;
    int32_t has_gpa_next;
    int32_t is_last_step;
    int32_t do_sob_out;
    int32_t do_phys_out;
    int32_t write_clip_stats;
    float   action_range;
    float   kappa;
    float   gamma;

    const float*   a_nm;           // [W, 29]
    const int32_t* frame_post;     // [W]
    const float*   ref_qpos_table; // [F, 36]
    const float*   gctrl;          // [W, 29]
    const float*   ga_bm;          // [W, 29]
    const float*   gpa_next;       // [W, 29] or nullptr

    const uint8_t* term_k;         // [W]
    const uint8_t* done_k;         // [W]
    const uint8_t* trunc_k;        // [W]
    const uint8_t* bad_k;          // [W]
    const float*   alpha_ptr;      // [1] or nullptr

    uint8_t* ok_phys;              // [W] in/out
    uint8_t* ok_suffix;            // [W] in/out (or nullptr)

    float*   ga_out;               // [W, 29] unclipped -> then clipped in-place!
    float*   ga_phys_out;          // [W, 29] or nullptr (masked by fin_phys)
    float*   sob_ga_out;           // [W, 29] or nullptr (masked by fin_sob & clipped)
    uint8_t* sob_valid_out;        // [W] or nullptr
    float*   d_logp_out;           // [W] or nullptr
    float*   phys_w_sum;           // [1] or nullptr
    float*   clip_stats;           // [2] or nullptr

    // Scratch buffers (allocated once):
    float*   row_sq;               // [W]
    uint8_t* row_fin_all;          // [W]
    uint8_t* row_fin_phys;         // [W]
    float*   accum;                // [6]

    const BMTaskConsts* bm;
    const uint8_t*      adj_failed;
};

// 1-Kernel Cooperative Fused Ctrl-Combine + Exact RMS-Clip:
// - ZERO cudaMemsetAsync (eliminates 24 CE-sync barriers = ~168 us/iter!)
// - ZERO atomicAdd contention (deterministic block-tree reduction via row_sq scratch!)
// - ZERO ga_out unclipped write + readback, ZERO row_fin_all / row_fin_phys traffic!
// - Holds unclipped `my_g` in registers across cg::this_grid().sync()!
__global__ void __launch_bounds__(512)
k_bwd_ctrl_rms_coop_v5(BwdCtrlRmsArgs a) {
    constexpr int WPB = 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;

    __shared__ float s_acc[WPB][5];
    __shared__ float s_tot[5];

    float my_g = 0.0f;
    float nsq  = 0.0f;
    bool fin_all = false;
    bool fin_p   = false;
    bool fin_s   = false;
    bool bk_any  = false;

    if (w < a.num_worlds) {
        const size_t ab = (size_t)w * G1_NU;
        const int32_t fn = a.frame_post[w];
        float g_val = 0.0f;
        bool bad_lane = false;
        if (lane < G1_NU) {
            const float anm = a.a_nm[ab + lane];
            const float b = (a.residual_action != 0)
                ? __ldg(&a.ref_qpos_table[(size_t)fn * G1_NQ + 7 + lane])
                : __ldg(&a.bm->q0[lane]);
            const float sc = __ldg(&a.bm->action_scale[lane]);
            const float raw = fmaf(sc, anm, b);
            const bool in_rng = (raw >= __ldg(&a.bm->ctrl_lo[lane])) && (raw <= __ldg(&a.bm->ctrl_hi[lane]));
            const float ga_c = in_rng ? (a.gctrl[ab + lane] * sc) : 0.0f;
            float g = ga_c + a.ga_bm[ab + lane];
            if (a.has_gpa_next != 0 && a.gpa_next != nullptr) {
                g += a.gpa_next[ab + lane];
            }
            g *= a.action_range;
            my_g = g;
            bad_lane = g1_is_nonfinite(g);
            g_val = bad_lane ? 0.0f : (g * g);
        }
        const bool all_fin = !__any_sync(G1_FULL_MASK, bad_lane);
        nsq = g1_warp_sum(g_val);
        const bool af  = (a.adj_failed != nullptr && a.adj_failed[w] != 0u);
        const bool bk  = (a.bad_k[w] != 0u) || af;
        const bool tk  = (a.term_k[w] != 0u);
        const bool dk  = (a.done_k[w] != 0u);
        const bool trk = (a.trunc_k[w] != 0u);
        bk_any  = bk;
        fin_all = all_fin && (!af);

        const bool ok_p = (a.is_last_step != 0)
            ? (!bk)
            : ((!bk) && (!trk) && (tk || (a.ok_phys[w] != 0u)));
        bool ok_s = false;
        if (a.ok_suffix != nullptr) {
            ok_s = (a.is_last_step != 0)
                ? ((!tk) && (!bk))
                : ((a.ok_suffix[w] != 0u) && (!dk) && (!bk));
        }
        fin_p = ok_p && all_fin;
        fin_s = ok_s && all_fin;

        if (lane == 0) {
            a.ok_phys[w] = ok_p ? 1u : 0u;
            if (a.ok_suffix != nullptr) a.ok_suffix[w] = ok_s ? 1u : 0u;
            if (a.do_sob_out != 0 && a.sob_valid_out != nullptr) {
                a.sob_valid_out[w] = fin_s ? 1u : 0u;
            }
            s_acc[warp][0] = fin_all ? nsq : 0.0f;
            s_acc[warp][1] = fin_all ? 1.0f : 0.0f;
            s_acc[warp][2] = (a.do_sob_out != 0 && fin_s) ? nsq : 0.0f;
            s_acc[warp][3] = (a.do_sob_out != 0) ? 1.0f : 0.0f;
            s_acc[warp][4] = fin_p ? 1.0f : 0.0f;
        }
    } else {
        if (lane < 5) s_acc[warp][lane] = 0.0f;
    }
    __syncthreads();

    // Reduce 16 warps -> 5 block sums (warps 0..4 each handle one channel!)
    if (warp < 5) {
        float v = (lane < WPB) ? s_acc[lane][warp] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(G1_FULL_MASK, v, o);
        if (lane == 0) {
            if (gridDim.x == 1) {
                s_tot[warp] = v;
            } else {
                a.row_sq[(size_t)blockIdx.x * 5 + warp] = v;
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && a.write_clip_stats != 0 && a.clip_stats != nullptr) {
        a.clip_stats[0] = 0.0f;
    }

    if (gridDim.x > 1) {
        cooperative_groups::this_grid().sync();
        if (warp < 5) {
            float part = 0.0f;
            for (int b = lane; b < (int)gridDim.x; b += 32) {
                part += a.row_sq[(size_t)b * 5 + warp];
            }
            part = g1_warp_sum(part);
            if (lane == 0) s_tot[warp] = part;
        }
    }
    __syncthreads();

    const float sumsq_all = s_tot[0];
    const float cnt_all   = fmaxf(s_tot[1], 1.0f);
    const float sumsq_sob = s_tot[2];
    const float cnt_sob   = fmaxf(s_tot[3], 1.0f);
    const float cnt_fin_p = s_tot[4];

    const float rms_all = sqrtf(sumsq_all / cnt_all + 1e-12f);
    const float cap_all = rms_all * a.kappa;
    const float rms_sob = sqrtf(sumsq_sob / cnt_sob + 1e-12f);
    const float cap_sob = rms_sob * a.kappa;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (a.phys_w_sum != nullptr && a.do_phys_out != 0) {
            a.phys_w_sum[0] = a.phys_w_sum[0] * a.gamma + cnt_fin_p;
        }
        if (a.write_clip_stats != 0 && a.clip_stats != nullptr) {
            a.clip_stats[1] = (a.do_sob_out != 0) ? rms_sob : rms_all;
        }
    }
    if (w >= a.num_worlds) return;

    const size_t ab = (size_t)w * G1_NU;
    const float nrm = sqrtf((fin_all ? nsq : 0.0f) + 1e-12f);
    const float s_all = fin_all
        ? ((a.kappa > 0.0f && nrm > cap_all) ? (cap_all / nrm) : 1.0f)
        : 0.0f;
    const float s_sob = fin_s
        ? ((a.kappa > 0.0f && nrm > cap_sob) ? (cap_sob / nrm) : 1.0f)
        : 0.0f;

    if (lane < G1_NU) {
        const float g_clipped = fin_all ? (my_g * s_all) : 0.0f;
        a.ga_out[ab + lane] = g_clipped;
        if (a.do_phys_out != 0 && a.ga_phys_out != nullptr) {
            a.ga_phys_out[ab + lane] = fin_p ? g_clipped : 0.0f;
        }
        if (a.do_sob_out != 0 && a.sob_ga_out != nullptr) {
            a.sob_ga_out[ab + lane] = fin_s ? (my_g * s_sob) : 0.0f;
        }
    }
    if (lane == 0) {
        if (a.d_logp_out != nullptr && a.alpha_ptr != nullptr) {
            const float neg_alpha = -(a.alpha_ptr[0]);
            if (a.do_phys_out != 0) {
                a.d_logp_out[w] = fin_p ? neg_alpha : 0.0f;
            } else {
                a.d_logp_out[w] = (!bk_any) ? neg_alpha : 0.0f;
            }
        }
        if (a.write_clip_stats != 0 && a.clip_stats != nullptr && a.kappa > 0.0f) {
            bool clipped = (a.do_sob_out != 0) ? (fin_s && nrm > cap_sob) : (fin_all && nrm > cap_all);
            if (clipped) atomicAdd(a.clip_stats + 0, 1.0f / (float)a.num_worlds);
        }
    }
}

// 2-kernel fallback for arbitrarily large W > max_coop_blocks * 16
__global__ void __launch_bounds__(128)
k_bwd_ctrl_combine_and_rms_accum_v5(BwdCtrlRmsArgs a) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;

    __shared__ float s_acc[WPB][5];
    if (lane < 5) s_acc[warp][lane] = 0.0f;
    __syncthreads();

    if (w < a.num_worlds) {
        const size_t ab = (size_t)w * G1_NU;
        const int32_t fn = a.frame_post[w];
        float g_val = 0.0f;
        bool bad_lane = false;
        if (lane < G1_NU) {
            const float anm = a.a_nm[ab + lane];
            const float b = (a.residual_action != 0)
                ? a.ref_qpos_table[(size_t)fn * G1_NQ + 7 + lane]
                : __ldg(&a.bm->q0[lane]);
            const float sc = __ldg(&a.bm->action_scale[lane]);
            const float raw = fmaf(sc, anm, b);
            const bool in_rng = (raw >= __ldg(&a.bm->ctrl_lo[lane])) && (raw <= __ldg(&a.bm->ctrl_hi[lane]));
            const float ga_c = in_rng ? (a.gctrl[ab + lane] * sc) : 0.0f;
            float g = ga_c + a.ga_bm[ab + lane];
            if (a.has_gpa_next != 0 && a.gpa_next != nullptr) {
                g += a.gpa_next[ab + lane];
            }
            g *= a.action_range;
            a.ga_out[ab + lane] = g;
            bad_lane = g1_is_nonfinite(g);
            g_val = bad_lane ? 0.0f : (g * g);
        }
        const bool all_fin = !__any_sync(G1_FULL_MASK, bad_lane);
        const float nsq = g1_warp_sum(g_val);
        const bool af = (a.adj_failed != nullptr && a.adj_failed[w] != 0u);
        const bool bk = (a.bad_k[w] != 0u) || af;
        const bool tk = (a.term_k[w] != 0u);
        const bool dk = (a.done_k[w] != 0u);
        const bool trk = (a.trunc_k[w] != 0u);
        const bool fin_all = all_fin && (!af);

        bool ok_p = (a.is_last_step != 0)
            ? (!bk)
            : ((!bk) && (!trk) && (tk || (a.ok_phys[w] != 0u)));
        bool ok_s = false;
        if (a.ok_suffix != nullptr) {
            ok_s = (a.is_last_step != 0)
                ? ((!tk) && (!bk))
                : ((a.ok_suffix[w] != 0u) && (!dk) && (!bk));
        }

        if (lane == 0) {
            a.ok_phys[w] = ok_p ? 1u : 0u;
            if (a.ok_suffix != nullptr) a.ok_suffix[w] = ok_s ? 1u : 0u;
            const bool fin_p = ok_p && all_fin;
            const bool fin_s = ok_s && all_fin;
            a.row_sq[w] = fin_all ? nsq : 0.0f;
            a.row_fin_all[w] = fin_all ? 1u : 0u;
            a.row_fin_phys[w] = fin_p ? 1u : 0u;
            if (a.do_sob_out != 0 && a.sob_valid_out != nullptr) {
                a.sob_valid_out[w] = fin_s ? 1u : 0u;
            }
            s_acc[warp][0] = fin_all ? nsq : 0.0f;
            s_acc[warp][1] = fin_all ? 1.0f : 0.0f;
            s_acc[warp][2] = (a.do_sob_out != 0 && fin_s) ? nsq : 0.0f;
            s_acc[warp][3] = (a.do_sob_out != 0) ? 1.0f : 0.0f;
            s_acc[warp][4] = fin_p ? 1.0f : 0.0f;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 5) {
        float sum = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane];
        if (sum != 0.0f) atomicAdd(a.accum + lane, sum);
    }
}

__global__ void __launch_bounds__(128)
k_bwd_apply_rms_clip_v5(BwdCtrlRmsArgs a) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = blockIdx.x * WPB + warp;

    const float sumsq_all = a.accum[0];
    const float cnt_all   = fmaxf(a.accum[1], 1.0f);
    const float sumsq_sob = a.accum[2];
    const float cnt_sob   = fmaxf(a.accum[3], 1.0f);
    const float cnt_fin_p = a.accum[4];

    const float rms_all = sqrtf(sumsq_all / cnt_all + 1e-12f);
    const float cap_all = rms_all * a.kappa;
    const float rms_sob = sqrtf(sumsq_sob / cnt_sob + 1e-12f);
    const float cap_sob = rms_sob * a.kappa;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (a.phys_w_sum != nullptr && a.do_phys_out != 0) {
            a.phys_w_sum[0] = a.phys_w_sum[0] * a.gamma + cnt_fin_p;
        }
        if (a.write_clip_stats != 0 && a.clip_stats != nullptr) {
            a.clip_stats[0] = 0.0f;
            a.clip_stats[1] = (a.do_sob_out != 0) ? rms_sob : rms_all;
        }
    }
    if (w >= a.num_worlds) return;

    const size_t ab = (size_t)w * G1_NU;
    const float nsq = a.row_sq[w];
    const float nrm = sqrtf(nsq + 1e-12f);
    const bool fin_all = (a.row_fin_all[w] != 0u);
    const bool fin_p   = (a.row_fin_phys[w] != 0u);
    const bool fin_s   = (a.do_sob_out != 0 && a.sob_valid_out != nullptr) ? (a.sob_valid_out[w] != 0u) : false;

    const float s_all = fin_all
        ? ((a.kappa > 0.0f && nrm > cap_all) ? (cap_all / nrm) : 1.0f)
        : 0.0f;
    const float s_sob = fin_s
        ? ((a.kappa > 0.0f && nrm > cap_sob) ? (cap_sob / nrm) : 1.0f)
        : 0.0f;

    if (lane < G1_NU) {
        const float g_raw = a.ga_out[ab + lane];
        const float g_clipped = fin_all ? (g_raw * s_all) : 0.0f;
        a.ga_out[ab + lane] = g_clipped;
        if (a.do_phys_out != 0 && a.ga_phys_out != nullptr) {
            a.ga_phys_out[ab + lane] = fin_p ? g_clipped : 0.0f;
        }
        if (a.do_sob_out != 0 && a.sob_ga_out != nullptr) {
            a.sob_ga_out[ab + lane] = fin_s ? (g_raw * s_sob) : 0.0f;
        }
    }
    if (lane == 0) {
        if (a.d_logp_out != nullptr && a.alpha_ptr != nullptr) {
            const float neg_alpha = -(a.alpha_ptr[0]);
            if (a.do_phys_out != 0) {
                a.d_logp_out[w] = fin_p ? neg_alpha : 0.0f;
            } else {
                const bool bk_any = (a.bad_k[w] != 0u) || (a.adj_failed != nullptr && a.adj_failed[w] != 0u);
                a.d_logp_out[w] = (!bk_any) ? neg_alpha : 0.0f;
            }
        }
        if (a.write_clip_stats != 0 && a.clip_stats != nullptr && a.kappa > 0.0f) {
            bool clipped = (a.do_sob_out != 0) ? (fin_s && nrm > cap_sob) : (fin_all && nrm > cap_all);
            if (clipped) atomicAdd(a.clip_stats + 0, 1.0f / (float)a.num_worlds);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Fused Backward Cotangent Handoff + In-Place d_hist Shift + cont_g=(~done)*gamma Discount
//    96 threads (3 warps) per world -> 36-39 warps/SM on RTX 5090 (1 single wave, 3x occupancy!),
//    100% unit-stride coalesced 10-register read pass -> 1 __syncthreads() -> 10-register write pass!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(96, 16)
k_bwd_prop_cotangents_v5(
    int32_t        num_worlds,
    int32_t        obs_hist,
    int32_t        aobs_dim,
    int32_t        deployable,
    int32_t        use_mberr,
    float          gamma,
    const uint8_t* __restrict__ done_prev, // [W] done_all[k-1]
    const float*   __restrict__ gq_in,     // [W, 36]
    const float*   __restrict__ gv_in,     // [W, 35]
    const float*   __restrict__ gpa_bm,    // [W, 29]
    const float*   __restrict__ d_aobs_k,  // [W, aobs_dim]
    float*         __restrict__ gq,        // [W, 36]
    float*         __restrict__ gv,        // [W, 35]
    float*         __restrict__ gpa_next,  // [W, 29]
    float*         __restrict__ d_hist,    // [W, H_obs, 93] or nullptr
    float*         __restrict__ g_prop,    // [W, 93]
    float*         __restrict__ g_anc,     // [W, 9]
    float*         __restrict__ g_rerr,    // [W, 4]
    float*         __restrict__ g_mberr    // [W, 239] or nullptr
) {
    const int w = blockIdx.x;
    if (w >= num_worlds) return;
    const int tid = threadIdx.x; // 0..95

    const size_t qb = (size_t)w * G1_NQ;
    const size_t vb = (size_t)w * G1_NV;
    const size_t ab = (size_t)w * G1_NU;
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t anb = (size_t)w * BM_ANCHOR_DIM;
    const size_t reb = (size_t)w * BM_ROOT_ERR_DIM;
    const int h_off = obs_hist * BM_PROPRIO_DIM;

    const bool is_done = (done_prev[w] != 0u);
    if (is_done) {
        // Fast pure-zero path: zero reads of gq_in/gv_in/gpa_bm/d_hist/d_aobs_k!
        if (tid < G1_NQ) gq[qb + tid] = 0.0f;
        if (tid < G1_NV) gv[vb + tid] = 0.0f;
        if (tid < G1_NU) gpa_next[ab + tid] = 0.0f;
        if (tid < BM_PROPRIO_DIM) g_prop[pb + tid] = 0.0f;
        if (tid < BM_ANCHOR_DIM)  g_anc[anb + tid] = 0.0f;
        if (tid < BM_ROOT_ERR_DIM) g_rerr[reb + tid] = 0.0f;
        if (obs_hist > 1 && d_hist != nullptr) {
            const size_t hb = (size_t)w * (size_t)h_off;
            for (int i = tid; i < h_off; i += 96) {
                d_hist[hb + i] = 0.0f;
            }
        }
        if (use_mberr != 0 && g_mberr != nullptr) {
            const size_t mbb = (size_t)w * BM_MBERR_DIM;
            g_mberr[mbb + tid]      = 0.0f;
            g_mberr[mbb + tid + 96] = 0.0f;
            if (tid < BM_MBERR_DIM - 192) g_mberr[mbb + tid + 192] = 0.0f;
        }
        return;
    }

    const float cg = gamma;
    const size_t ao_base = (size_t)w * (size_t)aobs_dim;

    // 1. Warp-aligned parallel handoff of gq[36], gv[35], gpa_next[29], g_anc[9], g_rerr[4]
    if (tid < 32) {
        gq[qb + tid] = __ldg(&gq_in[qb + tid]) * cg;
        if (tid < 4) gq[qb + 32 + tid] = __ldg(&gq_in[qb + 32 + tid]) * cg;
    } else if (tid < 64) {
        const int j = tid - 32;
        gv[vb + j] = __ldg(&gv_in[vb + j]) * cg;
        if (j < 3) gv[vb + 32 + j] = __ldg(&gv_in[vb + 32 + j]) * cg;
    } else {
        const int j = tid - 64;
        if (j < G1_NU) gpa_next[ab + j] = __ldg(&gpa_bm[ab + j]) * cg;
        if (deployable != 0) {
            if (j < BM_ANCHOR_DIM) {
                g_anc[anb + j] = (j >= 3) ? (__ldg(&d_aobs_k[ao_base + h_off + (j - 3)]) * cg) : 0.0f;
            }
            if (j < BM_ROOT_ERR_DIM) g_rerr[reb + j] = 0.0f;
        } else {
            if (j < BM_ANCHOR_DIM)   g_anc[anb + j]  = __ldg(&d_aobs_k[ao_base + h_off + j]) * cg;
            if (j < BM_ROOT_ERR_DIM) g_rerr[reb + j] = __ldg(&d_aobs_k[ao_base + h_off + BM_ANCHOR_DIM + j]) * cg;
        }
    }

    // 2. Zero g_mberr[239] (3 coalesced stores, zero loop)
    if (use_mberr != 0 && g_mberr != nullptr) {
        const size_t mbb = (size_t)w * BM_MBERR_DIM;
        g_mberr[mbb + tid]      = 0.0f;
        g_mberr[mbb + tid + 96] = 0.0f;
        if (tid < BM_MBERR_DIM - 192) g_mberr[mbb + tid + 192] = 0.0f;
    }

    // 3. History shift & g_prop: 8-byte float2 coalesced read -> 1 __syncthreads() -> 8-byte float2 shifted write!
    if (obs_hist == 10 && d_hist != nullptr) {
        const size_t hb = (size_t)w * 930u;
        float* __restrict__ dh = d_hist + hb;
        const float* __restrict__ da = d_aobs_k + ao_base;
        const bool aligned8 = (((reinterpret_cast<uintptr_t>(dh) | reinterpret_cast<uintptr_t>(da)) & 7u) == 0u);
        if (aligned8) {
            __shared__ float s_first[5][3];
            float2* __restrict__ dh2 = reinterpret_cast<float2*>(dh);
            const float2* __restrict__ da2 = reinterpret_cast<const float2*>(da);
            const int lane = tid & 31;
            const int warp = tid >> 5;

            auto load_pair = [&](int j2) -> float2 {
                float2 h2 = dh2[j2];
                float2 a2 = __ldg(&da2[j2]);
                return make_float2((h2.x + a2.x) * cg, (h2.y + a2.y) * cg);
            };

            float2 v0 = load_pair(tid +   0);
            float2 v1 = load_pair(tid +  96);
            float2 v2 = load_pair(tid + 192);
            float2 v3 = load_pair(tid + 288);
            float2 v4 = (tid < 81) ? load_pair(tid + 384) : make_float2(0.0f, 0.0f);

            if (lane == 0) {
                s_first[0][warp] = v0.x;
                s_first[1][warp] = v1.x;
                s_first[2][warp] = v2.x;
                s_first[3][warp] = v3.x;
                s_first[4][warp] = v4.x;
            }
            __syncthreads();

            auto get_nx = [&](int k, float vx) -> float {
                float nx = __shfl_down_sync(G1_FULL_MASK, vx, 1);
                if (lane == 31) {
                    nx = (warp < 2) ? s_first[k][warp + 1] : ((k < 4) ? s_first[k + 1][0] : 0.0f);
                }
                return nx;
            };

            float nx0 = get_nx(0, v0.x);
            float nx1 = get_nx(1, v1.x);
            float nx2 = get_nx(2, v2.x);
            float nx3 = get_nx(3, v3.x);
            float nx4 = get_nx(4, v4.x);

            // k=0..3: idx2 in 0..383 -> idx2+47 in 47..430 < 465 (100% in dh2!)
            dh2[tid +  47] = make_float2(v0.y, nx0);
            dh2[tid + 143] = make_float2(v1.y, nx1);
            dh2[tid + 239] = make_float2(v2.y, nx2);
            dh2[tid + 335] = make_float2(v3.y, nx3);

            // k=4: idx2 = tid + 384 (384..464 for tid < 81)
            //   tid < 34 (idx2 in 384..417 -> idx2+47 in 431..464): dh2[idx2+47] = (v4.y, nx4) -> floats 862..929!
            //   tid == 34 (idx2 == 418): v4.x = float 836 -> already written by tid==33 as nx4 -> dh[929]!
            //                            v4.y = float 837 -> g_prop[0]!
            //   tid in 35..80 (idx2 in 419..464): floats 838..929 -> g_prop[2*(tid-35)+1 .. +2]!
            if (tid < 34) {
                dh2[tid + 431] = make_float2(v4.y, nx4);
            } else if (tid == 34) {
                g_prop[pb + 0] = v4.y;
            } else if (tid < 81) {
                const int gp_off = (tid - 35) * 2 + 1;
                g_prop[pb + gp_off]     = v4.x;
                g_prop[pb + gp_off + 1] = v4.y;
            }

            if (tid == 0) {
                dh[93] = v0.x;
                dh[92] = 0.0f;
            }
            if (tid < 46) {
                dh2[tid] = make_float2(0.0f, 0.0f);
            }
        } else {
            float v0 = (dh[tid +   0] + __ldg(&da[tid +   0])) * cg;
            float v1 = (dh[tid +  96] + __ldg(&da[tid +  96])) * cg;
            float v2 = (dh[tid + 192] + __ldg(&da[tid + 192])) * cg;
            float v3 = (dh[tid + 288] + __ldg(&da[tid + 288])) * cg;
            float v4 = (dh[tid + 384] + __ldg(&da[tid + 384])) * cg;
            float v5 = (dh[tid + 480] + __ldg(&da[tid + 480])) * cg;
            float v6 = (dh[tid + 576] + __ldg(&da[tid + 576])) * cg;
            float v7 = (dh[tid + 672] + __ldg(&da[tid + 672])) * cg;
            float v8 = (dh[tid + 768] + __ldg(&da[tid + 768])) * cg;
            float v9 = (tid < 66) ? ((dh[tid + 864] + __ldg(&da[tid + 864])) * cg) : 0.0f;
            __syncthreads();
            dh[tid +  93] = v0; dh[tid + 189] = v1; dh[tid + 285] = v2; dh[tid + 381] = v3;
            dh[tid + 477] = v4; dh[tid + 573] = v5; dh[tid + 669] = v6; dh[tid + 765] = v7;
            if (tid < 69) dh[tid + 861] = v8; else g_prop[pb + (tid - 69)] = v8;
            if (tid < 66) g_prop[pb + (tid + 27)] = v9;
            if (tid < BM_PROPRIO_DIM) dh[tid] = 0.0f;
        }
    } else if (obs_hist > 1 && d_hist != nullptr) {
        const size_t hb = (size_t)w * (size_t)h_off;
        if (tid < BM_PROPRIO_DIM) {
            const int d = tid;
            float last_v = d_hist[hb + (obs_hist - 1) * BM_PROPRIO_DIM + d]
                         + __ldg(&d_aobs_k[ao_base + (obs_hist - 1) * BM_PROPRIO_DIM + d]);
            g_prop[pb + d] = last_v * cg;
            for (int hi = obs_hist - 1; hi >= 1; --hi) {
                float prev_v = d_hist[hb + (hi - 1) * BM_PROPRIO_DIM + d]
                             + __ldg(&d_aobs_k[ao_base + (hi - 1) * BM_PROPRIO_DIM + d]);
                d_hist[hb + hi * BM_PROPRIO_DIM + d] = prev_v * cg;
            }
            d_hist[hb + d] = 0.0f;
        }
    } else {
        if (tid < BM_PROPRIO_DIM) {
            g_prop[pb + tid] = __ldg(&d_aobs_k[ao_base + tid]) * cg;
        }
    }
}

static std::atomic<int> g_bwd_ctrl_coop_max_grid[64];

static inline int g1_get_bwd_ctrl_coop_max_grid(int dev) {
    if (dev < 0 || dev >= 64) return 0;
    int cached = g_bwd_ctrl_coop_max_grid[dev].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    int bpsm = 0;
    int sms = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, k_bwd_ctrl_rms_coop_v5, 512, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        return 0;
    }
    int mg = bpsm * sms;
    if (mg > 0) g_bwd_ctrl_coop_max_grid[dev].store(mg, std::memory_order_release);
    return mg;
}

} // namespace step_v5

// ============================================================================
// C ABI Launch Wrappers
// ============================================================================

extern "C" int g1_launch_act_to_ctrl_indexed_fwd(
    const BMTaskConsts* bm,
    int32_t        num_worlds,
    int32_t        residual_action,
    float          action_range,
    const float*   act_raw,
    const int32_t* frame_in,
    const int32_t* ref_last,
    const float*   ref_qpos_table,
    float*         out_a_nm,
    float*         out_ctrl,
    int32_t*       out_f_next,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (num_worlds <= 0) return 0;
    int total = num_worlds * G1_NU;
    int grid = (total + 255) / 256;
    step_v5::k_act_to_ctrl_indexed_fwd<<<grid, 256, 0, stream>>>(
        bm, num_worlds, residual_action, action_range,
        act_raw, frame_in, ref_last, ref_qpos_table,
        out_a_nm, out_ctrl, out_f_next
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_step_kin_bm_indexed_v5_fwd(
    const G1SimConfig* scfg,
    const BMTaskCfg*   tcfg,
    int32_t            with_term_penalty,
    int32_t            residual_action,
    float              action_range,
    const float*       act_raw,
    const float*       q_in,
    const float*       v_in,
    const float*       ws_in,
    const float*       prev_action,
    const float*       mu_robot,
    const float*       com_off,
    const float*       enc_bias,
    const float*       ref_qpos_table,
    const float*       ref_body_pos_table,
    const float*       ref_body_quat_table,
    const float*       ref_body_lin_table,
    const float*       ref_body_ang_table,
    const int32_t*     ref_last,
    const int32_t*     frame_in,
    const uint8_t*     is_fresh,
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
    int rc = 0;
    {
        const int total = W * G1_NU;
        const int grid = (total + 255) / 256;
        step_v5::k_act_to_ctrl_indexed_fwd<<<grid, 256, 0, stream>>>(
            tcfg->bm, W, residual_action, action_range,
            act_raw, frame_in, ref_last, ref_qpos_table,
            out_a_nm, out_ctrl, out_f_next,
            tcfg->ctrl_delay_prev, tcfg->ctrl_delay_d
        );
        rc = (int)cudaGetLastError();
    }
    if (rc != 0) return rc;

    rc = g1_launch_forward_pure(
        scfg, q_in, v_in, out_ctrl,
        mu_robot, com_off, nullptr,
        q_out, v_out, ws_in, ws_out,
        clear_ws, tape_buf, nullptr, wpb_mode,
        nullptr, nullptr, nullptr, stream
    );
    if (rc != 0) return rc;

    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    bm_task::k_kin_bm_obs_rew_indexed_fwd<<<grid, 32 * WPB, 0, stream>>>(
        *tcfg, W, with_term_penalty,
        q_out, v_out, out_a_nm, prev_action, enc_bias,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        out_f_next, frame_in, is_fresh,
        out_reward, out_terminated, out_proprio, out_anchor_rel, out_root_err, nullptr, out_mberr
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_post_and_mux_v5(
    const step_v5::StepPackMuxArgs* args,
    cudaStream_t stream
) {
    if (args == nullptr || (args->bones_ref != nullptr && args->bm == nullptr)) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = args->num_worlds;
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    const int grid = (W + WPB - 1) / WPB;
    const bool wa = (args->out_aobs_post != nullptr);
    const bool wc = (args->out_cobs_post != nullptr);
    if (!wa && !wc) {
        step_v5::k_pack_post_and_mux_v5_t<WPB, false, false><<<grid, 32 * WPB, 0, stream>>>(*args);
    } else if (!wa && wc) {
        step_v5::k_pack_post_and_mux_v5_t<WPB, false, true><<<grid, 32 * WPB, 0, stream>>>(*args);
    } else if (wa && wc) {
        step_v5::k_pack_post_and_mux_v5_t<WPB, true, true><<<grid, 32 * WPB, 0, stream>>>(*args);
    } else {
        step_v5::k_pack_post_and_mux_v5_t<WPB, true, false><<<grid, 32 * WPB, 0, stream>>>(*args);
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bwd_ctrl_rms_v5(
    const step_v5::BwdCtrlRmsArgs* args,
    cudaStream_t stream
) {
    if (args == nullptr || args->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = args->num_worlds;
    if (W <= 0) return 0;

    constexpr int COOP_WPB = 16;
    const int coop_grid = (W + COOP_WPB - 1) / COOP_WPB;
    if (coop_grid == 1) {
        step_v5::k_bwd_ctrl_rms_coop_v5<<<1, 32 * COOP_WPB, 0, stream>>>(*args);
        return (int)cudaGetLastError();
    }
    int dev = 0;
    cudaGetDevice(&dev);
    const int max_coop = step_v5::g1_get_bwd_ctrl_coop_max_grid(dev);
    if (coop_grid <= max_coop && (5 * coop_grid <= W) && args->row_sq != nullptr) {
        step_v5::BwdCtrlRmsArgs a_copy = *args;
        void* kargs[1] = { (void*)&a_copy };
        cudaError_t ce = cudaLaunchCooperativeKernel(
            (const void*)step_v5::k_bwd_ctrl_rms_coop_v5,
            dim3(coop_grid), dim3(32 * COOP_WPB),
            kargs, 0, stream
        );
        return (int)ce;
    }

    // Fallback for huge W > max_coop * 16
    cudaError_t ce = cudaMemsetAsync(args->accum, 0, 5 * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    step_v5::k_bwd_ctrl_combine_and_rms_accum_v5<<<grid, 32 * WPB, 0, stream>>>(*args);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return (int)ce;
    step_v5::k_bwd_apply_rms_clip_v5<<<grid, 32 * WPB, 0, stream>>>(*args);
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_bwd_prop_cotangents_v5(
    int32_t        num_worlds,
    int32_t        obs_hist,
    int32_t        aobs_dim,
    int32_t        deployable,
    int32_t        use_mberr,
    float          gamma,
    const uint8_t* done_prev,
    const float*   gq_in,
    const float*   gv_in,
    const float*   gpa_bm,
    const float*   d_aobs_k,
    float*         gq,
    float*         gv,
    float*         gpa_next,
    float*         d_hist,
    float*         g_prop,
    float*         g_anc,
    float*         g_rerr,
    float*         g_mberr,
    cudaStream_t   stream
) {
    if (num_worlds <= 0) return 0;
    step_v5::k_bwd_prop_cotangents_v5<<<num_worlds, 96, 0, stream>>>(
        num_worlds, obs_hist, aobs_dim, deployable, use_mberr, gamma,
        done_prev, gq_in, gv_in, gpa_bm, d_aobs_k,
        gq, gv, gpa_next, d_hist, g_prop, g_anc, g_rerr, g_mberr
    );
    return (int)cudaGetLastError();
}
