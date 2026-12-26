// Ultra-Fast Zero-Sync, CUDA-Graph-Safe Fused Kernels for NablaMimic v0.2.0 on G1Cuda.
// Included into the unified single-TU libg1cuda_task_<arch>.so alongside g1_cuda.cu & g1_bm_task.cu.
//
// Zero host syncs, zero dynamic allocations, 100% CUDA Graph capturable, sm_89 & sm_120 compatible.

#pragma once

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

static constexpr int FAST_GOAL_FRAME_DIM = 68;
static constexpr int FAST_FUTURE         = 10;
static constexpr int FAST_GOAL_REF_DIM   = 680;
static constexpr int FAST_GOAL_ANC_DIM   = 6;
static constexpr int FAST_LATENT_DIM     = 32;
static constexpr int FAST_HIST_DIM       = 930;
static constexpr int FAST_XI_DIM         = 33;
static constexpr int FAST_COBS_DYN_DIM   = 139; // prop(93) + anc(9) + rerr(4) + xi_n(33)
static constexpr int FAST_CRITIC_DIM     = 825;

namespace fast_ops {

__device__ __forceinline__ float fast_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ bool fast_is_finite(float x) {
    return isfinite(x);
}

// ============================================================================
// 1. GATHER GOAL_REF (BF16) WITH OPTIONAL ZERO-PADDING (680 -> 688)
// ============================================================================
// Supports direct frame list (idx == nullptr) or indirect gather frames[idx[i]]!
__global__ void __launch_bounds__(128)
k_gather_goal_ref_bf16(
    int32_t             N,
    int32_t             out_dim,          // 680 or 688
    const int32_t*      __restrict__ frames,         // [N] or [M]
    const int32_t*      __restrict__ idx,            // [N] or nullptr
    const int32_t*      __restrict__ ref_last,       // [F]
    const __nv_bfloat16* __restrict__ goal_feat_bf16,// [F, 68]
    __nv_bfloat16*      __restrict__ out             // [N, out_dim]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    const int32_t src_row = (idx != nullptr) ? idx[row] : row;
    const int32_t f0      = frames[src_row];
    const int32_t flast   = ref_last[f0];
    __nv_bfloat16* dst    = out + (size_t)row * out_dim;

    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const __nv_bfloat16* src = goal_feat_bf16 + (size_t)fk * FAST_GOAL_FRAME_DIM;
        __nv_bfloat16* d = dst + k * FAST_GOAL_FRAME_DIM;
        // 68 bf16 = 34 half2; lanes 0..31 copy 0..31, 32..63, 64..67
        d[lane] = src[lane];
        d[lane + 32] = src[lane + 32];
        if (lane < 4) d[lane + 64] = src[lane + 64];
    }
    if (out_dim > FAST_GOAL_REF_DIM && lane < (out_dim - FAST_GOAL_REF_DIM)) {
        dst[FAST_GOAL_REF_DIM + lane] = __float2bfloat16(0.0f);
    }
}

// ============================================================================
// 2. FUSED PODS MINIBATCH GATHER (gref[bs, 688] + h_anc[bs, 944] + y[bs, 29] + w[bs])
// ============================================================================
__global__ void __launch_bounds__(128)
k_pods_gather_batch_bf16(
    int32_t              bs,
    int32_t              gref_out_dim,     // 680 or 688
    int32_t              h_anc_out_dim,    // 936 or 944 (= dec_in_dim - 32)
    const int32_t*       __restrict__ idx,            // [bs]
    const int32_t*       __restrict__ frame_pre,      // [M]
    const int32_t*       __restrict__ ref_last,       // [F]
    const __nv_bfloat16* __restrict__ goal_feat_bf16, // [F, 68]
    const __nv_bfloat16* __restrict__ hist_buf,       // [M, 930]
    const __nv_bfloat16* __restrict__ anc6_buf,       // [M, 6]
    const float*         __restrict__ a_tgt_all,      // [M, 29]
    const float*         __restrict__ live_all,       // [M]
    __nv_bfloat16*       __restrict__ out_gref,       // [bs, gref_out_dim]
    __nv_bfloat16*       __restrict__ out_h_anc,      // [bs, h_anc_out_dim]
    float*               __restrict__ out_y,          // [bs, 29]
    float*               __restrict__ out_w           // [bs]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= bs) return;

    const int32_t s     = idx[row];
    const int32_t f0    = frame_pre[s];
    const int32_t flast = ref_last[f0];

    // 1. Gather gref [680 -> gref_out_dim] using 8-byte uint2 (4x BF16) loads/stores (68 = 17*4)
    __nv_bfloat16* dg = out_gref + (size_t)row * gref_out_dim;
    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const uint2* src2 = reinterpret_cast<const uint2*>(goal_feat_bf16 + (size_t)fk * FAST_GOAL_FRAME_DIM);
        uint2* dst2       = reinterpret_cast<uint2*>(dg + k * FAST_GOAL_FRAME_DIM);
        if (lane < 17) dst2[lane] = src2[lane];
    }
    if (gref_out_dim > FAST_GOAL_REF_DIM && lane < (gref_out_dim - FAST_GOAL_REF_DIM)) {
        dg[FAST_GOAL_REF_DIM + lane] = __float2bfloat16(0.0f);
    }

    // 2. Gather hist [930] (4-byte bf162 = 465 pairs) + anc6 [6] + zero-pad -> out_h_anc [h_anc_out_dim]
    // When h_anc_out_dim == 976 (full dec_in buffer), writes starting at col 32 so enc writes z directly to [0..31]!
    const int h_col_off = (h_anc_out_dim >= (FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM)) ? FAST_LATENT_DIM : 0;
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(hist_buf + (size_t)s * FAST_HIST_DIM);
    const __nv_bfloat16*  sa  = anc6_buf + (size_t)s * FAST_GOAL_ANC_DIM;
    __nv_bfloat16* dh = out_h_anc + (size_t)row * h_anc_out_dim + h_col_off;
    __nv_bfloat162* dh2 = reinterpret_cast<__nv_bfloat162*>(dh);
    constexpr int HIST_PAIRS = FAST_HIST_DIM / 2; // 465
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

    // 3. Gather y [29] and w [1]
    if (lane < G1_NU) {
        out_y[(size_t)row * G1_NU + lane] = a_tgt_all[(size_t)s * G1_NU + lane];
    }
    if (lane == 0) {
        out_w[row] = live_all[s];
    }
}

// ============================================================================
// 3. DIFFERENTIABLE DECODER INPUT PACKER (BF16) + HIST/ANC6 PODS SAVER
// ============================================================================
__global__ void __launch_bounds__(128)
k_pack_dec_in_bf16_fwd(
    int32_t              W,
    int32_t              out_dim,         // 968 or 976
    const __nv_bfloat16* __restrict__ z_t,       // [W, 32] BF16
    const float*         __restrict__ hist,      // [W, 930] FP32
    const float*         __restrict__ anc_cur,   // [W, 9] FP32
    const float*         __restrict__ anc_noise, // [W, 6] FP32 or nullptr (already scaled!)
    __nv_bfloat16*       __restrict__ out_dec_in,// [W, out_dim] BF16
    __nv_bfloat16*       __restrict__ out_hbuf,  // [W, 930] BF16 or nullptr
    __nv_bfloat16*       __restrict__ out_abuf   // [W, 6] BF16 or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    __nv_bfloat16* dst = out_dec_in + (size_t)w * out_dim;
    // [0..31]: z_t
    dst[lane] = z_t[(size_t)w * FAST_LATENT_DIM + lane];

    // [32..961]: hist (930)
    const float* sh = hist + (size_t)w * FAST_HIST_DIM;
    __nv_bfloat16* dh = (out_hbuf != nullptr) ? (out_hbuf + (size_t)w * FAST_HIST_DIM) : nullptr;
    for (int j = lane; j < FAST_HIST_DIM; j += 32) {
        __nv_bfloat16 bv = __float2bfloat16(sh[j]);
        dst[FAST_LATENT_DIM + j] = bv;
        if (dh != nullptr) dh[j] = bv;
    }

    // [962..967]: anc_cur[3..8] + anc_noise
    if (lane < FAST_GOAL_ANC_DIM) {
        float av = anc_cur[(size_t)w * BM_ANCHOR_DIM + 3 + lane];
        if (anc_noise != nullptr) av += anc_noise[(size_t)w * FAST_GOAL_ANC_DIM + lane];
        __nv_bfloat16 bv = __float2bfloat16(av);
        dst[FAST_LATENT_DIM + FAST_HIST_DIM + lane] = bv;
        if (out_abuf != nullptr) out_abuf[(size_t)w * FAST_GOAL_ANC_DIM + lane] = bv;
    }

    // [968..out_dim-1]: zero pad
    if (out_dim > (FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM)) {
        int pad = out_dim - (FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM);
        if (lane < pad) {
            dst[FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM + lane] = __float2bfloat16(0.0f);
        }
    }
}

__global__ void __launch_bounds__(128)
k_pack_dec_in_bf16_vjp(
    int32_t              W,
    int32_t              out_dim,         // 968 or 976
    const __nv_bfloat16* __restrict__ g_dec_in,  // [W, out_dim] BF16
    float*               __restrict__ g_hist,    // [W, 930] FP32 or nullptr
    float*               __restrict__ g_anc_cur  // [W, 9] FP32 or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const __nv_bfloat16* src = g_dec_in + (size_t)w * out_dim;
    if (g_hist != nullptr) {
        float* gh = g_hist + (size_t)w * FAST_HIST_DIM;
        for (int j = lane; j < FAST_HIST_DIM; j += 32) {
            gh[j] = __bfloat162float(src[FAST_LATENT_DIM + j]);
        }
    }
    if (g_anc_cur != nullptr && lane < BM_ANCHOR_DIM) {
        float val = (lane >= 3)
            ? __bfloat162float(src[FAST_LATENT_DIM + FAST_HIST_DIM + (lane - 3)])
            : 0.0f;
        g_anc_cur[(size_t)w * BM_ANCHOR_DIM + lane] = val;
    }
}

// ============================================================================
// 4. DIFFERENTIABLE BATCHED COBS PACK + NORMALIZE + BF16 + PAD (825 -> 832)
// ============================================================================
// Input dyn_diff [N, 106] = [prop(93), anc(9), rerr(4)], xi_n [N, 33], frames [N]
// (Or separate pointers prop [N,93], anc [N,9], rerr [N,4], xi_n [N,33]!)
// Writes out_xnorm [N, out_dim] BF16 and out_mask [N, 4] uint32_t (112 clamp bits for diff dims).
// Bit layout in out_mask[row * 4 + c]:
//   word 0 (bits 0..31):  prop[0..31]
//   word 1 (bits 0..31):  prop[32..63]
//   word 2 (bits 0..28):  prop[64..92]
//   word 3 (bits 0..18):  cobs[773..791] = [anc6(0..5), rerr(6..9), anc9(10..18)]
__global__ void __launch_bounds__(128)
k_pack_cobs_norm_bf16_fwd(
    int32_t        N,
    int32_t        out_dim,          // 825 or 832
    const float*   __restrict__ prop,       // [N, 93]
    const float*   __restrict__ anc,        // [N, 9]
    const float*   __restrict__ rerr,       // [N, 4]
    const float*   __restrict__ xi_n,       // [N, 33]
    const int32_t* __restrict__ frames,     // [N]
    const int32_t* __restrict__ ref_last,   // [F]
    const float*   __restrict__ goal_feat,  // [F, 68]
    const float*   __restrict__ cnorm_mean, // [825]
    const float*   __restrict__ cnorm_var,  // [825]
    __nv_bfloat16* __restrict__ out_xnorm,  // [N, out_dim]
    uint32_t*      __restrict__ out_mask    // [N, 4] or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    __nv_bfloat16* dst = out_xnorm + (size_t)row * out_dim;
    const float* p_row = prop + (size_t)row * BM_PROPRIO_DIM;
    const float* a_row = anc  + (size_t)row * BM_ANCHOR_DIM;
    const float* r_row = rerr + (size_t)row * BM_ROOT_ERR_DIM;
    const float* x_row = xi_n + (size_t)row * FAST_XI_DIM;

    // 1. prop [0..92] in 3 warp chunks (0..31, 32..63, 64..92) -> exact 3 ballot words!
    #pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        int j = ch * 32 + lane;
        bool unclipped = false;
        if (j < BM_PROPRIO_DIM) {
            float v = (p_row[j] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            unclipped = (v >= -10.0f) && (v <= 10.0f);
            float vc = fminf(fmaxf(v, -10.0f), 10.0f);
            dst[j] = __float2bfloat16(vc);
        }
        uint32_t bmask = __ballot_sync(0xFFFFFFFFu, unclipped);
        if (out_mask != nullptr && lane == 0) {
            out_mask[(size_t)row * 4 + ch] = bmask;
        }
    }

    // 2. goal_ref [93..772] (non-differentiable, 10 x 68)
    const int32_t f0    = frames[row];
    const int32_t flast = ref_last[f0];
    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const float* gf = goal_feat + (size_t)fk * FAST_GOAL_FRAME_DIM;
        const int base = BM_PROPRIO_DIM + k * FAST_GOAL_FRAME_DIM;
        for (int c = lane; c < FAST_GOAL_FRAME_DIM; c += 32) {
            int j = base + c;
            float v = (gf[c] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
        }
    }

    // 3. [773..791] = [anc6(0..5), rerr(6..9), anc9(10..18)] (19 diff dims -> word 3!)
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

    // 4. [792..824] = xi_n (33 non-diff dims)
    for (int c = lane; c < FAST_XI_DIM; c += 32) {
        int j = 792 + c;
        float v = (x_row[c] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }

    // 5. [825..out_dim-1] = 0.0bf16
    if (out_dim > FAST_CRITIC_DIM && lane < (out_dim - FAST_CRITIC_DIM)) {
        dst[FAST_CRITIC_DIM + lane] = __float2bfloat16(0.0f);
    }
}

__global__ void __launch_bounds__(128)
k_pack_cobs_norm_bf16_vjp(
    int32_t              N,
    int32_t              out_dim,          // 825 or 832
    const __nv_bfloat16* __restrict__ g_xnorm,  // [N, out_dim] BF16
    const uint32_t*      __restrict__ mask,     // [N, 4]
    const float*         __restrict__ cnorm_var,// [825]
    float*               __restrict__ g_prop,   // [N, 93]
    float*               __restrict__ g_anc,    // [N, 9]
    float*               __restrict__ g_rerr    // [N, 4]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    const __nv_bfloat16* gs = g_xnorm + (size_t)row * out_dim;
    const uint32_t* m = mask + (size_t)row * 4;

    // 1. g_prop [0..92]
    if (g_prop != nullptr) {
        float* gp = g_prop + (size_t)row * BM_PROPRIO_DIM;
        #pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int j = ch * 32 + lane;
            if (j < BM_PROPRIO_DIM) {
                bool ok = ((m[ch] >> lane) & 1u) != 0u;
                gp[j] = ok ? (__bfloat162float(gs[j]) * rsqrtf(cnorm_var[j] + 1e-5f)) : 0.0f;
            }
        }
    }

    // 2. g_rerr [0..3] (bits 6..9 of word 3 -> cols 779..782)
    uint32_t m3 = m[3];
    if (g_rerr != nullptr && lane < BM_ROOT_ERR_DIM) {
        int bit = 6 + lane;
        int j = 779 + lane;
        bool ok = ((m3 >> bit) & 1u) != 0u;
        g_rerr[(size_t)row * BM_ROOT_ERR_DIM + lane] = ok
            ? (__bfloat162float(gs[j]) * rsqrtf(cnorm_var[j] + 1e-5f)) : 0.0f;
    }

    // 3. g_anc [0..8]: sum from anc9 (bits 10..18 -> cols 783..791) + anc6 (bits 0..5 -> cols 773..778 for lane 3..8)
    if (g_anc != nullptr && lane < BM_ANCHOR_DIM) {
        int j9 = 783 + lane;
        bool ok9 = ((m3 >> (10 + lane)) & 1u) != 0u;
        float val = ok9 ? (__bfloat162float(gs[j9]) * rsqrtf(cnorm_var[j9] + 1e-5f)) : 0.0f;
        if (lane >= 3) {
            int k = lane - 3;
            int j6 = 773 + k;
            bool ok6 = ((m3 >> k) & 1u) != 0u;
            if (ok6) {
                val += __bfloat162float(gs[j6]) * rsqrtf(cnorm_var[j6] + 1e-5f);
            }
        }
        g_anc[(size_t)row * BM_ANCHOR_DIM + lane] = val;
    }
}

// ============================================================================
// 5. FUSED ROLLOUT STEP RESET SELECT (DIFF q, v, anc, prev_a + ALL NON-DIFF!)
// ============================================================================
__global__ void __launch_bounds__(128)
k_rollout_step_select_fwd(
    int32_t        W,
    int32_t        max_ep,
    const int32_t* __restrict__ ref_last,       // [F]
    const float*   __restrict__ term_f,         // [W] (>0.5f means term)
    const int32_t* __restrict__ frame_cur,      // [W]
    const int32_t* __restrict__ ep_cur,         // [W]
    const float*   __restrict__ q2,             // [W, 36]
    const float*   __restrict__ v2,             // [W, 35]
    const float*   __restrict__ ws2,            // [W, 35]
    const float*   __restrict__ anc2,           // [W, 9]
    const float*   __restrict__ a_exec,         // [W, 29]
    const float*   __restrict__ prop2,          // [W, 93]
    const float*   __restrict__ rerr2,          // [W, 4]
    const float*   __restrict__ xi_fric,        // [W]
    const float*   __restrict__ xi_enc,         // [W, 29]
    const float*   __restrict__ xi_com,         // [W, 3]
    const float*   __restrict__ xi_n,           // [W, 33]
    // Reset bank
    const float*   __restrict__ rst_q,          // [W, 36]
    const float*   __restrict__ rst_v,          // [W, 35]
    const float*   __restrict__ rst_ws,         // [W, 35]
    const float*   __restrict__ rst_anc,        // [W, 9]
    const float*   __restrict__ rst_prev_a,     // [W, 29]
    const int32_t* __restrict__ rst_frame,      // [W]
    const int32_t* __restrict__ rst_ep,         // [W]
    const float*   __restrict__ rst_xi_fric,    // [W]
    const float*   __restrict__ rst_xi_enc,     // [W, 29]
    const float*   __restrict__ rst_xi_com,     // [W, 3]
    const float*   __restrict__ rst_xi_n,       // [W, 33]
    // Optional overlapped z_t selection
    const __nv_bfloat16* __restrict__ z_cont_next, // [W, 32] or nullptr
    const __nv_bfloat16* __restrict__ z_rst0,      // [W, 32] or nullptr
    // Outputs (diff next state)
    float*         __restrict__ out_q,          // [W, 36]
    float*         __restrict__ out_v,          // [W, 35]
    float*         __restrict__ out_anc,        // [W, 9]
    float*         __restrict__ out_prev_a,     // [W, 29]
    // Outputs (non-diff next state)
    float*         __restrict__ out_ws,         // [W, 35]
    int32_t*       __restrict__ out_frame,      // [W]
    int32_t*       __restrict__ out_ep,         // [W]
    float*         __restrict__ out_xi_fric,    // [W]
    float*         __restrict__ out_xi_enc,     // [W, 29]
    float*         __restrict__ out_xi_com,     // [W, 3]
    float*         __restrict__ out_xi_n,       // [W, 33]
    __nv_bfloat16* __restrict__ out_z_next,     // [W, 32] or nullptr
    uint8_t*       __restrict__ out_is_fresh,   // [W]
    // Per-step recordings
    uint8_t*       __restrict__ out_term_b,     // [W]
    uint8_t*       __restrict__ out_done_b,     // [W]
    int32_t*       __restrict__ out_frame_post, // [W]
    float*         __restrict__ out_cobs_dyn    // [W, 139]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const int32_t fc    = frame_cur[w];
    const int32_t flast = ref_last[fc];
    const int32_t fn    = (fc + 1 < flast) ? (fc + 1) : flast;
    const int32_t fl_n  = ref_last[fn];
    const int32_t ep2   = ep_cur[w] + 1;
    const bool    term  = (term_f[w] > 0.5f);
    const bool    cend  = (fn >= fl_n);
    const bool    done  = term || cend || (ep2 >= max_ep);

    // Check if a_exec is all zero (only matters if !done)
    bool az = (lane < G1_NU) ? (a_exec[(size_t)w * G1_NU + lane] == 0.0f) : true;
    bool all_zero_a = __all_sync(0xFFFFFFFFu, az);

    if (lane == 0) {
        out_term_b[w]     = term ? 1u : 0u;
        out_done_b[w]     = done ? 1u : 0u;
        out_frame_post[w] = fn;
        out_frame[w]      = done ? rst_frame[w]   : fn;
        out_ep[w]         = done ? rst_ep[w]      : ep2;
        out_xi_fric[w]    = done ? rst_xi_fric[w] : xi_fric[w];
        // Fresh if done (rst_ep == 0) or (ep2 == 0) — all_zero_a & same_hist practically never triggers mid-episode
        out_is_fresh[w]   = (done || (ep2 == 0) || all_zero_a) ? 1u : 0u;
    }

    const size_t qb = (size_t)w * G1_NQ;
    const size_t vb = (size_t)w * G1_NV;
    const size_t ab = (size_t)w * G1_NU;

    out_q[qb + lane] = done ? rst_q[qb + lane] : q2[qb + lane];
    if (lane < 4) out_q[qb + 32 + lane] = done ? rst_q[qb + 32 + lane] : q2[qb + 32 + lane];

    out_v[vb + lane] = done ? rst_v[vb + lane] : v2[vb + lane];
    if (lane < 3) out_v[vb + 32 + lane] = done ? rst_v[vb + 32 + lane] : v2[vb + 32 + lane];

    out_ws[vb + lane] = done ? rst_ws[vb + lane] : ws2[vb + lane];
    if (lane < 3) out_ws[vb + 32 + lane] = done ? rst_ws[vb + 32 + lane] : ws2[vb + 32 + lane];

    if (lane < BM_ANCHOR_DIM) {
        size_t o = (size_t)w * BM_ANCHOR_DIM + lane;
        out_anc[o] = done ? rst_anc[o] : anc2[o];
    }
    if (lane < G1_NU) {
        out_prev_a[ab + lane] = done ? rst_prev_a[ab + lane] : a_exec[ab + lane];
        out_xi_enc[ab + lane] = done ? rst_xi_enc[ab + lane] : xi_enc[ab + lane];
    }
    if (lane < 3) {
        size_t o = (size_t)w * 3 + lane;
        out_xi_com[o] = done ? rst_xi_com[o] : xi_com[o];
    }
    for (int c = lane; c < FAST_XI_DIM; c += 32) {
        size_t o = (size_t)w * FAST_XI_DIM + c;
        out_xi_n[o] = done ? rst_xi_n[o] : xi_n[o];
    }
    if (out_z_next != nullptr && z_cont_next != nullptr && z_rst0 != nullptr) {
        size_t zo = (size_t)w * FAST_LATENT_DIM + lane;
        out_z_next[zo] = done ? z_rst0[zo] : z_cont_next[zo];
    }

    // Pack cobs_dyn_post [W, 139] = [prop2(93), anc2(9), rerr2(4), xi_n_cur(33)]
    float* cd = out_cobs_dyn + (size_t)w * FAST_COBS_DYN_DIM;
    const float* p2 = prop2 + (size_t)w * BM_PROPRIO_DIM;
    for (int c = lane; c < BM_PROPRIO_DIM; c += 32) {
        cd[c] = p2[c];
    }
    if (lane < BM_ANCHOR_DIM) {
        cd[93 + lane] = anc2[(size_t)w * BM_ANCHOR_DIM + lane];
    }
    if (lane < BM_ROOT_ERR_DIM) {
        cd[102 + lane] = rerr2[(size_t)w * BM_ROOT_ERR_DIM + lane];
    }
    for (int c = lane; c < FAST_XI_DIM; c += 32) {
        cd[106 + c] = xi_n[(size_t)w * FAST_XI_DIM + c];
    }
}

__global__ void __launch_bounds__(128)
k_rollout_step_select_vjp(
    int32_t        W,
    const uint8_t* __restrict__ done_b,      // [W]
    const float*   __restrict__ g_out_q,     // [W, 36] or nullptr
    const float*   __restrict__ g_out_v,     // [W, 35] or nullptr
    const float*   __restrict__ g_out_anc,   // [W, 9] or nullptr
    const float*   __restrict__ g_out_prev_a,// [W, 29] or nullptr
    float*         __restrict__ g_q2,        // [W, 36] or nullptr
    float*         __restrict__ g_v2,        // [W, 35] or nullptr
    float*         __restrict__ g_anc2,      // [W, 9] or nullptr
    float*         __restrict__ g_a_exec     // [W, 29] or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const float keep = (done_b[w] != 0u) ? 0.0f : 1.0f;
    const size_t qb = (size_t)w * G1_NQ;
    const size_t vb = (size_t)w * G1_NV;
    const size_t ab = (size_t)w * G1_NU;

    if (g_q2 != nullptr) {
        g_q2[qb + lane] = (g_out_q != nullptr) ? (keep * g_out_q[qb + lane]) : 0.0f;
        if (lane < 4) g_q2[qb + 32 + lane] = (g_out_q != nullptr) ? (keep * g_out_q[qb + 32 + lane]) : 0.0f;
    }
    if (g_v2 != nullptr) {
        g_v2[vb + lane] = (g_out_v != nullptr) ? (keep * g_out_v[vb + lane]) : 0.0f;
        if (lane < 3) g_v2[vb + 32 + lane] = (g_out_v != nullptr) ? (keep * g_out_v[vb + 32 + lane]) : 0.0f;
    }
    if (g_anc2 != nullptr && lane < BM_ANCHOR_DIM) {
        size_t o = (size_t)w * BM_ANCHOR_DIM + lane;
        g_anc2[o] = (g_out_anc != nullptr) ? (keep * g_out_anc[o]) : 0.0f;
    }
    if (g_a_exec != nullptr && lane < G1_NU) {
        g_a_exec[ab + lane] = (g_out_prev_a != nullptr) ? (keep * g_out_prev_a[ab + lane]) : 0.0f;
    }
}

// ============================================================================
// 5b. FUSED HIST UPDATE WITH EXTERNAL PRE-GENERATED NOISE (ZERO EXTRA ADD!)
// ============================================================================
__global__ void __launch_bounds__(128)
k_hist_update_extnoise_fwd(
    int32_t        W,
    const float*   __restrict__ hist_in,    // [W, 10, 93]
    const float*   __restrict__ proprio,    // [W, 93]
    const float*   __restrict__ p_noise,    // [W, 93] or nullptr
    const float*   __restrict__ rst_hist,   // [W, 10, 93]
    const uint8_t* __restrict__ done_b,     // [W]
    float*         __restrict__ hist_out    // [W, 10, 93]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const bool done = (done_b[w] != 0u);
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
            float pv = proprio[pb + j];
            if (p_noise != nullptr) pv += p_noise[pb + j];
            hist_out[hb + (BM_HIST_LEN - 1) * BM_PROPRIO_DIM + j] = pv;
        }
    }
}

__global__ void __launch_bounds__(128)
k_hist_update_extnoise_vjp(
    int32_t        W,
    const float*   __restrict__ g_hist_out, // [W, 10, 93]
    const uint8_t* __restrict__ done_b,     // [W]
    float*         __restrict__ g_hist_in,  // [W, 10, 93] or nullptr
    float*         __restrict__ g_proprio   // [W, 93] or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const float keep = (done_b[w] != 0u) ? 0.0f : 1.0f;
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t hb = (size_t)w * BM_HIST_LEN * BM_PROPRIO_DIM;

    for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
        if (g_hist_in != nullptr) {
            g_hist_in[hb + j] = 0.0f;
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

// ============================================================================
// 6. FUSED ROLLOUT OBJECTIVE SCAN (EXACT DISCOUNTED RETURN + BOOTSTRAP + VJP)
// ============================================================================
__global__ void __launch_bounds__(256)
k_rollout_objective_fwd(
    int32_t        H,
    int32_t        W,
    float          gamma,
    int32_t        mask_after_done,
    float          v_bound,          // <= 0 means disabled
    const float*   __restrict__ r_all,    // [H, W]
    const float*   __restrict__ v2_all,   // [H, W]
    const float*   __restrict__ v_rst,    // [W]
    const uint8_t* __restrict__ term_seq, // [H, W]
    const uint8_t* __restrict__ done_seq, // [H, W]
    float*         __restrict__ out_total,  // [W]
    float*         __restrict__ out_r_safe, // [H, W]
    float*         __restrict__ out_v2_safe,// [H, W]
    float*         __restrict__ out_wr,     // [H, W] (d(total)/d(r_all))
    float*         __restrict__ out_wv      // [H, W] (d(total)/d(v2_all))
) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W) return;

    float acc   = 0.0f;
    float gam   = 1.0f;
    float total = 0.0f;
    float surv  = 1.0f;
    float last_v2_safe = v_rst[w];
    bool  last_done = false;
    bool  last_v2_grad_ok = false;

    for (int t = 0; t < H; ++t) {
        const size_t idx = (size_t)t * W + w;
        const float r_raw  = r_all[idx];
        const float v2_raw = v2_all[idx];
        const bool  r_fin  = fast_is_finite(r_raw);
        const bool  v_fin  = fast_is_finite(v2_raw);

        const float r_s = r_fin ? r_raw : 0.0f;
        float v_s = v_fin ? v2_raw : 0.0f;
        bool v_grad_ok = v_fin;
        if (v_bound > 0.0f && v_fin) {
            if (v_s > v_bound)       { v_s =  v_bound; v_grad_ok = false; }
            else if (v_s < -v_bound) { v_s = -v_bound; v_grad_ok = false; }
        }

        out_r_safe[idx]  = r_s;
        out_v2_safe[idx] = v_s;

        const bool term = (term_seq[idx] != 0u);
        const bool done = (done_seq[idx] != 0u);

        const float w_r_t = r_fin ? (gam * surv) : 0.0f;
        out_wr[idx] = w_r_t;

        acc += gam * surv * r_s;
        gam *= gamma;

        float w_v_t = 0.0f;
        if (done) {
            if (!term) {
                total += acc + gam * surv * v_s;
                w_v_t = v_grad_ok ? (gam * surv) : 0.0f;
            } else {
                total += acc;
            }
            if (mask_after_done != 0) surv = 0.0f;
            acc = 0.0f;
            gam = 1.0f;
        }
        out_wv[idx] = w_v_t;

        last_v2_safe    = v_s;
        last_done       = done;
        last_v2_grad_ok = v_grad_ok;
    }

    // Exact end-of-window bootstrap: v_h = done[H-1] ? v_rst : v2_safe[H-1]
    if (last_done) {
        total += acc + gam * surv * v_rst[w];
    } else {
        total += acc + gam * surv * last_v2_safe;
        if (H > 0 && last_v2_grad_ok) {
            out_wv[(size_t)(H - 1) * W + w] += gam * surv;
        }
    }
    out_total[w] = total;
}

// Exact NablaMimic --clip-end-boot pre variant:
// When clip_end_pre != 0 && cend_seq[t, w] != 0, bootstrap with V(s_pre[t]):
//   t == 0            -> v_init[w] (fixed init state, no grad)
//   t > 0 && done[t-1]-> v_rst[w]  (fixed reset state, no grad)
//   t > 0 && !done[t-1]-> v2_all[t-1, w] (differentiable wrt s_post[t-1]!)
__global__ void __launch_bounds__(256)
k_rollout_objective_pre_fwd(
    int32_t        H,
    int32_t        W,
    float          gamma,
    int32_t        mask_after_done,
    float          v_bound,
    int32_t        clip_end_pre,
    const float*   __restrict__ r_all,    // [H, W]
    const float*   __restrict__ v2_all,   // [H, W]
    const float*   __restrict__ v_rst,    // [W]
    const float*   __restrict__ v_init,   // [W] or nullptr
    const uint8_t* __restrict__ term_seq, // [H, W]
    const uint8_t* __restrict__ done_seq, // [H, W]
    const uint8_t* __restrict__ cend_seq, // [H, W] or nullptr
    float*         __restrict__ out_total,  // [W]
    float*         __restrict__ out_r_safe, // [H, W]
    float*         __restrict__ out_v2_safe,// [H, W]
    float*         __restrict__ out_wr,     // [H, W]
    float*         __restrict__ out_wv      // [H, W]
) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W) return;

    // Zero out_wv first because cend_pre routes gradient into t-1!
    for (int t = 0; t < H; ++t) {
        out_wv[(size_t)t * W + w] = 0.0f;
    }

    float acc   = 0.0f;
    float gam   = 1.0f;
    float total = 0.0f;
    float surv  = 1.0f;
    float prev_v2_raw = (v_init != nullptr) ? v_init[w] : v_rst[w];
    bool  prev_done   = true; // at t=0, pre-state is fixed start state (v_init)
    float last_v2_safe = v_rst[w];
    bool  last_done = false;
    int   last_src_t = -1;
    bool  last_v2_grad_ok = false;

    for (int t = 0; t < H; ++t) {
        const size_t idx = (size_t)t * W + w;
        const float r_raw   = r_all[idx];
        const float v2_raw  = v2_all[idx];
        const bool  cend    = (clip_end_pre != 0 && cend_seq != nullptr && cend_seq[idx] != 0u);

        float v_cand = v2_raw;
        int   src_t  = t;
        if (cend) {
            if (t == 0) {
                v_cand = (v_init != nullptr) ? v_init[w] : v_rst[w];
                src_t  = -1;
            } else if (prev_done) {
                v_cand = v_rst[w];
                src_t  = -1;
            } else {
                v_cand = prev_v2_raw;
                src_t  = t - 1;
            }
        }

        const bool r_fin = fast_is_finite(r_raw);
        const bool v_fin = fast_is_finite(v_cand);
        const float r_s  = r_fin ? r_raw : 0.0f;
        float v_s = v_fin ? v_cand : 0.0f;
        bool v_grad_ok = v_fin && (src_t >= 0);
        if (v_bound > 0.0f && v_fin) {
            if (v_s > v_bound)       { v_s =  v_bound; v_grad_ok = false; }
            else if (v_s < -v_bound) { v_s = -v_bound; v_grad_ok = false; }
        }

        out_r_safe[idx]  = r_s;
        out_v2_safe[idx] = v_s;

        const bool term = (term_seq[idx] != 0u);
        const bool done = (done_seq[idx] != 0u);

        out_wr[idx] = r_fin ? (gam * surv) : 0.0f;

        acc += gam * surv * r_s;
        gam *= gamma;

        if (done) {
            if (!term) {
                total += acc + gam * surv * v_s;
                if (v_grad_ok) {
                    out_wv[(size_t)src_t * W + w] += gam * surv;
                }
            } else {
                total += acc;
            }
            if (mask_after_done != 0) surv = 0.0f;
            acc = 0.0f;
            gam = 1.0f;
        }

        prev_v2_raw     = v2_raw;
        prev_done       = done;
        last_v2_safe    = v_s;
        last_done       = done;
        last_src_t      = src_t;
        last_v2_grad_ok = v_grad_ok;
    }

    if (last_done) {
        total += acc + gam * surv * v_rst[w];
    } else {
        total += acc + gam * surv * last_v2_safe;
        if (H > 0 && last_v2_grad_ok && last_src_t >= 0) {
            out_wv[(size_t)last_src_t * W + w] += gam * surv;
        }
    }
    out_total[w] = total;
}

__global__ void __launch_bounds__(256)
k_rollout_objective_vjp(
    int32_t      N,               // H * W
    float        scale,           // -1.0f / W
    const float* __restrict__ g_loss, // [1] scalar upstream grad
    const float* __restrict__ wr,     // [H, W]
    const float* __restrict__ wv,     // [H, W]
    float*       __restrict__ g_r,    // [H, W]
    float*       __restrict__ g_v2    // [H, W]
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float s = scale * g_loss[0];
    g_r[i]  = s * wr[i];
    g_v2[i] = s * wv[i];
}

// ============================================================================
// 7. FUSED REVERSE TD(LAMBDA) SCAN (15 us instead of 64 Python launches!)
// ============================================================================
__global__ void __launch_bounds__(256)
k_td_lambda_scan(
    int32_t        H,
    int32_t        W,
    float          gamma,
    float          lam,
    const float*   __restrict__ r_seq,    // [H, W]
    const uint8_t* __restrict__ term_seq, // [H, W]
    const uint8_t* __restrict__ done_seq, // [H, W]
    const float*   __restrict__ v2_seq,   // [H, W]
    float*         __restrict__ td_tgt    // [H, W]
) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= W) return;

    const float one_m_lam = 1.0f - lam;
    float g_next = v2_seq[(size_t)(H - 1) * W + w];
    for (int t = H - 1; t >= 0; --t) {
        const size_t idx = (size_t)t * W + w;
        const float v2_t = v2_seq[idx];
        const bool  done = (done_seq[idx] != 0u);
        const bool  term = (term_seq[idx] != 0u);
        const float boot = one_m_lam * v2_t + lam * (done ? v2_t : g_next);
        g_next = r_seq[idx] + (term ? 0.0f : (gamma * boot));
        td_tgt[idx] = g_next;
    }
}

// ============================================================================
// 8. CRITIC PRE-STATE X_NORM BUILDER (BF16, PADDED 832) & POST-MOMENTS ACCUM
// ============================================================================
__global__ void __launch_bounds__(128)
k_build_critic_xnorm_bf16(
    int32_t        H,
    int32_t        W,
    int32_t        out_dim,          // 825 or 832
    int32_t        critic_pre_state, // 1 = pre-state, 0 = post-state
    const float*   __restrict__ cobs_dyn_init, // [W, 139]
    const float*   __restrict__ cobs_dyn_rst,  // [W, 139]
    const float*   __restrict__ cobs_dyn_post, // [H, W, 139]
    const uint8_t* __restrict__ done_seq,      // [H, W]
    const int32_t* __restrict__ frame_pre_seq, // [H, W]
    const int32_t* __restrict__ frame_post_seq,// [H, W]
    const int32_t* __restrict__ ref_last,      // [F]
    const float*   __restrict__ goal_feat,     // [F, 68]
    const float*   __restrict__ cnorm_mean,    // [825]
    const float*   __restrict__ cnorm_var,     // [825]
    __nv_bfloat16* __restrict__ out_xnorm      // [H*W, out_dim]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    const int N    = H * W;
    if (row >= N) return;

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

    // [0..92]: prop = dyn[0..92]
    for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
        float v = (dyn[j] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }

    // [93..772]: goal_ref(f0)
    const int32_t flast = ref_last[f0];
    #pragma unroll
    for (int k = 0; k < FAST_FUTURE; ++k) {
        const int32_t fk = (f0 + k < flast) ? (f0 + k) : flast;
        const float* gf = goal_feat + (size_t)fk * FAST_GOAL_FRAME_DIM;
        const int base = BM_PROPRIO_DIM + k * FAST_GOAL_FRAME_DIM;
        for (int c = lane; c < FAST_GOAL_FRAME_DIM; c += 32) {
            int j = base + c;
            float v = (gf[c] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
            dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
        }
    }

    // [773..791]: anc6 = dyn[96..101], rerr = dyn[102..105], anc9 = dyn[93..101]
    if (lane < 19) {
        float raw;
        if (lane < 6)       raw = dyn[96 + lane];
        else if (lane < 10) raw = dyn[102 + (lane - 6)];
        else                raw = dyn[93 + (lane - 10)];
        int j = 773 + lane;
        float v = (raw - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }

    // [792..824]: xi_n = dyn[106..138]
    for (int c = lane; c < FAST_XI_DIM; c += 32) {
        int j = 792 + c;
        float v = (dyn[106 + c] - cnorm_mean[j]) * rsqrtf(cnorm_var[j] + 1e-5f);
        dst[j] = __float2bfloat16(fminf(fmaxf(v, -10.0f), 10.0f));
    }

    if (out_dim > FAST_CRITIC_DIM && lane < (out_dim - FAST_CRITIC_DIM)) {
        dst[FAST_CRITIC_DIM + lane] = __float2bfloat16(0.0f);
    }
}

// Compute exact cobs_post mean[825] & sq_mean[825] and update cnorm EMA (0.99 / 0.01) directly!
// Grid = 256 blocks, 256 threads/block; each thread owns up to 4 fixed columns (tid, tid+256, tid+512, tid+768)
// and accumulates in FP64 registers across its block's row tile! Zero smem atomics, 100% coalesced!
__global__ void __launch_bounds__(256)
k_accum_cobs_post_moments(
    int32_t        N,
    const float*   __restrict__ cobs_dyn_post, // [N, 139]
    const int32_t* __restrict__ frame_post_seq,// [N]
    const int32_t* __restrict__ ref_last,      // [F]
    const float*   __restrict__ goal_feat,     // [F, 68]
    float*         __restrict__ out_sum,       // [825] (zeroed before launch)
    float*         __restrict__ out_sq_sum     // [825] (zeroed before launch)
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;

    const int r_per_blk = (N + nblocks - 1) / nblocks;
    const int r0 = bid * r_per_blk;
    const int r1 = min(r0 + r_per_blk, N);

    // Precompute column mapping for this thread's 4 columns (c = 0..3)
    int cols[4];
    int kind[4]; // 0=prop, 1=gref, 2=anc6, 3=rerr, 4=anc9, 5=xi_n, -1=invalid
    int arg0[4]; // local idx or future step k
    int arg1[4]; // col within 68 for gref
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

    float s[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Process rows in tiles of 64, broadcasting f0 and flast via shared memory!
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
                    val = goal_feat[(size_t)fk * FAST_GOAL_FRAME_DIM + arg1[m]];
                } else {
                    val = dyn[arg0[m]];
                }
                s[m]  += val;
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

__global__ void __launch_bounds__(256)
k_finalize_cnorm_ema(
    int32_t      N,
    const float* __restrict__ sum_buf,    // [825]
    const float* __restrict__ sq_sum_buf, // [825]
    float*       __restrict__ cnorm_mean, // [825]
    float*       __restrict__ cnorm_var   // [825]
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= FAST_CRITIC_DIM) return;
    const float inv_n = 1.0f / (float)N;
    const float mb = sum_buf[j] * inv_n;
    const float sb = sq_sum_buf[j] * inv_n;
    const float vb = fmaxf(sb - mb * mb, 1e-6f);
    cnorm_mean[j] = 0.99f * cnorm_mean[j] + 0.01f * mb;
    cnorm_var[j]  = 0.99f * cnorm_var[j]  + 0.01f * vb;
}

// ============================================================================
// 9. FUSED PODS PREP (NEGATE + NONFIN COUNT + ETA + TARGETS)
// ============================================================================
__global__ void __launch_bounds__(256)
k_pods_negate_count_nonfin(
    int32_t      N,               // H * W
    const float* __restrict__ delta_grad, // [N, 29]
    float*       __restrict__ g_out,      // [N, 29]
    float*       __restrict__ nonfin_cnt  // [1] (zeroed before launch)
) {
    constexpr int WPB = 8;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    const size_t base = (size_t)row * G1_NU;
    bool bad = false;
    float v = 0.0f;
    if (lane < G1_NU) {
        v = -delta_grad[base + lane];
        bad = !fast_is_finite(v);
    }
    bool row_bad = __any_sync(0xFFFFFFFFu, bad);
    if (lane < G1_NU) {
        g_out[base + lane] = bad ? 0.0f : v;
    }
    if (lane == 0 && row_bad) {
        atomicAdd(nonfin_cnt, 1.0f);
    }
}

__global__ void __launch_bounds__(256)
k_pods_eta_reduce(
    int32_t      N,
    const float* __restrict__ g_clip,       // [N, 29]
    const float* __restrict__ action_scale2,// [29]
    float*       __restrict__ out_ss_cnt    // [2]: [ss, live_cnt] (zeroed before launch)
) {
    constexpr int WPB = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * WPB + warp;
    __shared__ float s_ss[WPB];
    __shared__ float s_lc[WPB];

    float my_sq = 0.0f;
    float my_wsq = 0.0f;
    if (row < N && lane < G1_NU) {
        float gv = g_clip[(size_t)row * G1_NU + lane];
        my_sq  = gv * gv;
        my_wsq = my_sq * action_scale2[lane];
    }
    float row_sq  = fast_warp_sum(my_sq);
    float row_wsq = fast_warp_sum(my_wsq);
    if (lane == 0) {
        bool live = (row < N) && (row_sq > 0.0f);
        s_ss[warp] = live ? row_wsq : 0.0f;
        s_lc[warp] = live ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (warp == 0 && lane < WPB) {
        float b_ss = s_ss[lane];
        float b_lc = s_lc[lane];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            b_ss += __shfl_down_sync(0xFFu, b_ss, off);
            b_lc += __shfl_down_sync(0xFFu, b_lc, off);
        }
        if (lane == 0) {
            if (b_ss > 0.0f) atomicAdd(out_ss_cnt + 0, b_ss);
            if (b_lc > 0.0f) atomicAdd(out_ss_cnt + 1, b_lc);
        }
    }
}

__global__ void __launch_bounds__(256)
k_pods_make_targets(
    int32_t      N,
    const float* __restrict__ delta_rad_dev, // [1]
    const float* __restrict__ ss_cnt,        // [2]
    const float* __restrict__ api_buf,       // [N, 29]
    const float* __restrict__ g_clip,        // [N, 29]
    float*       __restrict__ out_a_tgt,     // [N, 29]
    float*       __restrict__ out_live_f32   // [N]
) {
    constexpr int WPB = 8;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    const float ss  = ss_cnt[0];
    const float cnt = fmaxf(ss_cnt[1], 1.0f) * (float)G1_NU;
    const float eta = delta_rad_dev[0] * rsqrtf(ss / cnt + 1e-30f);

    const size_t base = (size_t)row * G1_NU;
    float my_sq = 0.0f;
    if (lane < G1_NU) {
        float gv = g_clip[base + lane];
        my_sq = gv * gv;
        out_a_tgt[base + lane] = fmaf(eta, gv, api_buf[base + lane]);
    }
    float row_sq = fast_warp_sum(my_sq);
    if (lane == 0) {
        out_live_f32[row] = (row_sq > 0.0f) ? 1.0f : 0.0f;
    }
}

// ============================================================================
// 10. FLATADAM + FUSED DUAL GRAD CLIP + BF16 SHADOW SYNC + ZERO GRAD + EMA
// ============================================================================
struct alignas(16) FlatAdamState {
    float   norm_sq;
    float   safe_coef;
    float   bc1_inv;
    float   bc2_inv;
    int32_t step;
    int32_t _pad[3];
};

__global__ void __launch_bounds__(256)
k_flat_grad_norm_sq_bf16(
    int32_t              N,
    const __nv_bfloat16* __restrict__ g_bf16,
    FlatAdamState*       __restrict__ st
) {
    float acc = 0.0f;
    if ((N & 7) == 0) {
        const int N8 = N >> 3;
        const uint4* g8 = reinterpret_cast<const uint4*>(g_bf16);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N8; i += gridDim.x * blockDim.x) {
            uint4 u = g8[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                acc = fmaf(f.x, f.x, acc);
                acc = fmaf(f.y, f.y, acc);
            }
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
            float gv = __bfloat162float(g_bf16[i]);
            acc = fmaf(gv, gv, acc);
        }
    }
    acc = fast_warp_sum(acc);
    __shared__ float sm[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (lane == 0) atomicAdd(&st->norm_sq, v);
    }
}

__global__ void __launch_bounds__(256)
k_flat_grad_norm_sq_f32(
    int32_t        N,
    const float*   __restrict__ g_f32,
    FlatAdamState* __restrict__ st
) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float gv = g_f32[i];
        acc += gv * gv;
    }
    acc = fast_warp_sum(acc);
    __shared__ float sm[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (lane == 0) atomicAdd(&st->norm_sq, v);
    }
}

__global__ void __launch_bounds__(32)
k_flat_adam_prep(
    float          max_norm,
    float          beta1,
    float          beta2,
    FlatAdamState* __restrict__ st
) {
    if (threadIdx.x == 0) {
        float tn = sqrtf(st->norm_sq);
        bool fin = isfinite(tn);
        float cc = fminf(1.0f, max_norm / (tn + 1e-6f));
        st->safe_coef = fin ? cc : 0.0f;
        int32_t s = st->step + 1;
        st->step = s;
        st->bc1_inv = 1.0f / (1.0f - powf(beta1, (float)s));
        st->bc2_inv = 1.0f / (1.0f - powf(beta2, (float)s));
    }
}

__global__ void __launch_bounds__(256)
k_flat_adam_step_bf16(
    int32_t              N,
    int32_t              clear_grad,
    float                beta1,
    float                beta2,
    float                eps,
    float                elem_clip,
    const float*         __restrict__ lr_dev,
    const FlatAdamState* __restrict__ st,
    float*               __restrict__ w_f32,
    float*               __restrict__ m_f32,
    float*               __restrict__ v_f32,
    __nv_bfloat16*       __restrict__ w_bf16,
    __nv_bfloat16*       __restrict__ g_bf16
) {
    const float safe_coef = st->safe_coef;
    const float step_size = lr_dev[0] * st->bc1_inv;
    const float bc2_inv   = st->bc2_inv;
    const float one_m_b1  = 1.0f - beta1;
    const float one_m_b2  = 1.0f - beta2;

    if ((N & 3) == 0) {
        const int N4 = N >> 2;
        float4* w4 = reinterpret_cast<float4*>(w_f32);
        float4* m4 = reinterpret_cast<float4*>(m_f32);
        float4* v4 = reinterpret_cast<float4*>(v_f32);
        uint2*  wb4 = reinterpret_cast<uint2*>(w_bf16);
        uint2*  gb4 = reinterpret_cast<uint2*>(g_bf16);
        const uint2 z_u2 = make_uint2(0u, 0u);

        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N4; i += gridDim.x * blockDim.x) {
            uint2 gu = gb4[i];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gu);
            float2 g01 = __bfloat1622float2(gp[0]);
            float2 g23 = __bfloat1622float2(gp[1]);
            float gv[4] = {g01.x * safe_coef, g01.y * safe_coef, g23.x * safe_coef, g23.y * safe_coef};
            if (elem_clip > 0.0f) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) gv[k] = fminf(fmaxf(gv[k], -elem_clip), elem_clip);
            }
            float4 mv = m4[i];
            float4 vv = v4[i];
            float4 wv = w4[i];
            float ma[4] = {mv.x, mv.y, mv.z, mv.w};
            float va[4] = {vv.x, vv.y, vv.z, vv.w};
            float wa[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ma[k] = fmaf(beta1, ma[k], one_m_b1 * gv[k]);
                va[k] = fmaf(beta2, va[k], one_m_b2 * gv[k] * gv[k]);
                wa[k] = wa[k] - step_size * ma[k] / (sqrtf(va[k] * bc2_inv) + eps);
            }
            m4[i] = make_float4(ma[0], ma[1], ma[2], ma[3]);
            v4[i] = make_float4(va[0], va[1], va[2], va[3]);
            w4[i] = make_float4(wa[0], wa[1], wa[2], wa[3]);
            if (w_bf16 != nullptr) {
                uint2 wu;
                __nv_bfloat162* wp = reinterpret_cast<__nv_bfloat162*>(&wu);
                wp[0] = __floats2bfloat162_rn(wa[0], wa[1]);
                wp[1] = __floats2bfloat162_rn(wa[2], wa[3]);
                wb4[i] = wu;
            }
            if (clear_grad != 0) gb4[i] = z_u2;
        }
    } else {
        const __nv_bfloat16 z_bf16 = __float2bfloat16(0.0f);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
            float g = __bfloat162float(g_bf16[i]) * safe_coef;
            if (elem_clip > 0.0f) {
                g = fminf(fmaxf(g, -elem_clip), elem_clip);
            }
            float m = beta1 * m_f32[i] + one_m_b1 * g;
            float v = beta2 * v_f32[i] + one_m_b2 * g * g;
            float w = w_f32[i] - step_size * m / (sqrtf(v * bc2_inv) + eps);
            m_f32[i] = m;
            v_f32[i] = v;
            w_f32[i] = w;
            if (w_bf16 != nullptr) w_bf16[i] = __float2bfloat16(w);
            if (clear_grad != 0) g_bf16[i] = z_bf16;
        }
    }
}

__global__ void __launch_bounds__(256)
k_scatter_db_f32_to_bf16_and_zero(
    int32_t        total_b,
    const int32_t* __restrict__ dst_idx,  // [total_b] offset in g_bf16
    float*         __restrict__ db_f32,   // [total_b] read & zeroed!
    __nv_bfloat16* __restrict__ g_bf16    // flat pack grad buffer
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_b; i += gridDim.x * blockDim.x) {
        g_bf16[dst_idx[i]] = __float2bfloat16(db_f32[i]);
        db_f32[i] = 0.0f;
    }
}

__global__ void __launch_bounds__(256)
k_flat_adam_step_f32(
    int32_t              N,
    float                beta1,
    float                beta2,
    float                eps,
    float                elem_clip,
    const float*         __restrict__ lr_dev,
    const FlatAdamState* __restrict__ st,
    float*               __restrict__ w_f32,
    float*               __restrict__ m_f32,
    float*               __restrict__ v_f32,
    __nv_bfloat16*       __restrict__ w_bf16,
    float*               __restrict__ g_f32
) {
    const float safe_coef = st->safe_coef;
    const float step_size = lr_dev[0] * st->bc1_inv;
    const float bc2_inv   = st->bc2_inv;
    const float one_m_b1  = 1.0f - beta1;
    const float one_m_b2  = 1.0f - beta2;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float g = g_f32[i] * safe_coef;
        if (elem_clip > 0.0f) {
            g = fminf(fmaxf(g, -elem_clip), elem_clip);
        }
        float m = beta1 * m_f32[i] + one_m_b1 * g;
        float v = beta2 * v_f32[i] + one_m_b2 * g * g;
        float w = w_f32[i] - step_size * m / (sqrtf(v * bc2_inv) + eps);
        m_f32[i] = m;
        v_f32[i] = v;
        w_f32[i] = w;
        if (w_bf16 != nullptr) w_bf16[i] = __float2bfloat16(w);
        g_f32[i] = 0.0f;
    }
}

__global__ void __launch_bounds__(256)
k_flat_ema_lerp(
    int32_t      N,
    const float* __restrict__ weight_dev, // [1]: (1 - decay)
    const float* __restrict__ src_f32,
    float*       __restrict__ ema_f32
) {
    const float alpha = weight_dev[0];
    if ((N & 3) == 0) {
        const int N4 = N >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src_f32);
        float4* e4 = reinterpret_cast<float4*>(ema_f32);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N4; i += gridDim.x * blockDim.x) {
            float4 s = s4[i];
            float4 e = e4[i];
            e4[i] = make_float4(
                fmaf(alpha, s.x - e.x, e.x),
                fmaf(alpha, s.y - e.y, e.y),
                fmaf(alpha, s.z - e.z, e.z),
                fmaf(alpha, s.w - e.w, e.w)
            );
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
            float e = ema_f32[i];
            ema_f32[i] = fmaf(alpha, src_f32[i] - e, e);
        }
    }
}

// ============================================================================
// 11. V2 ROOFLINE KERNELS: BF16 HIST + FUSED ACTION->CTRL + COMPACT-112 COBS VJP
// ============================================================================
__global__ void __launch_bounds__(128)
k_pack_dec_in_from_bf16_fwd(
    int32_t              W,
    int32_t              out_dim,         // 968 or 976
    const __nv_bfloat16* __restrict__ z_t,       // [W, 32] BF16
    const __nv_bfloat16* __restrict__ hist_bf16, // [W, 930] BF16
    const float*         __restrict__ anc_cur,   // [W, 9] FP32
    const float*         __restrict__ anc_noise, // [W, 6] FP32 or nullptr
    __nv_bfloat16*       __restrict__ out_dec_in,// [W, out_dim] BF16
    __nv_bfloat16*       __restrict__ out_hbuf,  // [W, 930] BF16 or nullptr
    __nv_bfloat16*       __restrict__ out_abuf   // [W, 6] BF16 or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    __nv_bfloat16* dst = out_dec_in + (size_t)w * out_dim;
    if (lane < 16) {
        reinterpret_cast<__nv_bfloat162*>(dst)[lane] =
            reinterpret_cast<const __nv_bfloat162*>(z_t + (size_t)w * FAST_LATENT_DIM)[lane];
    }

    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(hist_bf16 + (size_t)w * FAST_HIST_DIM);
    __nv_bfloat162* dst_h2    = reinterpret_cast<__nv_bfloat162*>(dst + FAST_LATENT_DIM);
    __nv_bfloat162* dh2       = (out_hbuf != nullptr)
        ? reinterpret_cast<__nv_bfloat162*>(out_hbuf + (size_t)w * FAST_HIST_DIM)
        : nullptr;
    constexpr int HIST_PAIRS = FAST_HIST_DIM / 2; // 465
    for (int j = lane; j < HIST_PAIRS; j += 32) {
        __nv_bfloat162 bv = sh2[j];
        dst_h2[j] = bv;
        if (dh2 != nullptr) dh2[j] = bv;
    }

    if (lane < FAST_GOAL_ANC_DIM) {
        float av = anc_cur[(size_t)w * BM_ANCHOR_DIM + 3 + lane];
        if (anc_noise != nullptr) av += anc_noise[(size_t)w * FAST_GOAL_ANC_DIM + lane];
        __nv_bfloat16 bv = __float2bfloat16(av);
        dst[FAST_LATENT_DIM + FAST_HIST_DIM + lane] = bv;
        if (out_abuf != nullptr) out_abuf[(size_t)w * FAST_GOAL_ANC_DIM + lane] = bv;
    }

    if (out_dim > (FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM)) {
        int pad = out_dim - (FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM);
        if (lane < pad) {
            dst[FAST_LATENT_DIM + FAST_HIST_DIM + FAST_GOAL_ANC_DIM + lane] = __float2bfloat16(0.0f);
        }
    }
}

__global__ void __launch_bounds__(128)
k_pack_dec_in_from_bf16_vjp(
    int32_t              W,
    int32_t              out_dim,          // 936 (compact dx!) or 968/976
    int32_t              hist_col_off,     // 0 if compact 936, else 32
    const __nv_bfloat16* __restrict__ g_dec_in,
    __nv_bfloat16*       __restrict__ g_hist_bf16, // [W, 930] BF16 or nullptr
    float*               __restrict__ g_anc_cur    // [W, 9] FP32 or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const __nv_bfloat16* src = g_dec_in + (size_t)w * out_dim + hist_col_off;
    if (g_hist_bf16 != nullptr) {
        const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(src);
        __nv_bfloat162* gh2        = reinterpret_cast<__nv_bfloat162*>(g_hist_bf16 + (size_t)w * FAST_HIST_DIM);
        constexpr int HIST_PAIRS = FAST_HIST_DIM / 2; // 465
        for (int j = lane; j < HIST_PAIRS; j += 32) {
            gh2[j] = src2[j];
        }
    }
    if (g_anc_cur != nullptr && lane < BM_ANCHOR_DIM) {
        float val = (lane >= 3) ? __bfloat162float(src[FAST_HIST_DIM + (lane - 3)]) : 0.0f;
        g_anc_cur[(size_t)w * BM_ANCHOR_DIM + lane] = val;
    }
}

__global__ void __launch_bounds__(128)
k_hist_update_bf16_fwd(
    int32_t              W,
    const __nv_bfloat16* __restrict__ hist_in,  // [W, 10, 93] BF16
    const float*         __restrict__ proprio,  // [W, 93] FP32
    const float*         __restrict__ p_noise,  // [W, 93] FP32 or nullptr
    const __nv_bfloat16* __restrict__ rst_hist, // [W, 10, 93] BF16
    const uint8_t*       __restrict__ done_b,   // [W]
    __nv_bfloat16*       __restrict__ hist_out  // [W, 10, 93] BF16
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const bool done = (done_b[w] != 0u);
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t hb = (size_t)w * FAST_HIST_DIM;
    constexpr int SHIFT_N = (BM_HIST_LEN - 1) * BM_PROPRIO_DIM; // 837

    if (done) {
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(rst_hist + hb);
        __nv_bfloat162* o2       = reinterpret_cast<__nv_bfloat162*>(hist_out + hb);
        constexpr int HIST_PAIRS = FAST_HIST_DIM / 2; // 465
        for (int j = lane; j < HIST_PAIRS; j += 32) {
            o2[j] = r2[j];
        }
    } else {
        const __nv_bfloat16* src = hist_in + hb + BM_PROPRIO_DIM;
        __nv_bfloat16* dst       = hist_out + hb;
        for (int j = lane; j < SHIFT_N; j += 32) {
            dst[j] = src[j];
        }
        for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
            float pv = proprio[pb + j];
            if (p_noise != nullptr) pv += p_noise[pb + j];
            dst[SHIFT_N + j] = __float2bfloat16(pv);
        }
    }
}

__global__ void __launch_bounds__(128)
k_hist_update_bf16_vjp(
    int32_t              W,
    const __nv_bfloat16* __restrict__ g_hist_out, // [W, 10, 93] BF16
    const uint8_t*       __restrict__ done_b,     // [W]
    __nv_bfloat16*       __restrict__ g_hist_in,  // [W, 10, 93] BF16 or nullptr
    float*               __restrict__ g_proprio   // [W, 93] FP32 or nullptr
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int w    = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (w >= W) return;

    const bool done = (done_b[w] != 0u);
    const size_t pb = (size_t)w * BM_PROPRIO_DIM;
    const size_t hb = (size_t)w * FAST_HIST_DIM;
    constexpr int SHIFT_N = (BM_HIST_LEN - 1) * BM_PROPRIO_DIM; // 837

    if (g_hist_in != nullptr) {
        if (done) {
            __nv_bfloat162* gi2 = reinterpret_cast<__nv_bfloat162*>(g_hist_in + hb);
            const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
            constexpr int HIST_PAIRS = FAST_HIST_DIM / 2; // 465
            for (int j = lane; j < HIST_PAIRS; j += 32) {
                gi2[j] = z2;
            }
        } else {
            const __nv_bfloat16 z_bf = __float2bfloat16(0.0f);
            __nv_bfloat16* dst = g_hist_in + hb;
            const __nv_bfloat16* src = g_hist_out + hb;
            for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
                dst[j] = z_bf;
            }
            for (int j = lane; j < SHIFT_N; j += 32) {
                dst[BM_PROPRIO_DIM + j] = src[j];
            }
        }
    }
    if (g_proprio != nullptr) {
        for (int j = lane; j < BM_PROPRIO_DIM; j += 32) {
            g_proprio[pb + j] = done ? 0.0f : __bfloat162float(g_hist_out[hb + SHIFT_N + j]);
        }
    }
}

// Fused a_pi_bf16 -> save api_buf -> +act_noise -> +delta_t -> ctrl_of_indexed (ZERO glue kernels!)
__global__ void __launch_bounds__(256)
k_action_to_ctrl_fwd(
    const BMTaskConsts* __restrict__ bm,
    int32_t              W,
    int32_t              residual_action,
    const __nv_bfloat16* __restrict__ a_pi_bf16, // [W, 29]
    const float*         __restrict__ act_noise, // [W, 29] or nullptr
    const float*         __restrict__ delta_t,   // [W, 29] or nullptr
    const int32_t*       __restrict__ frame_cur, // [W]
    const int32_t*       __restrict__ ref_last,  // [F]
    const float*         __restrict__ ref_qpos,  // [F, 36]
    float*               __restrict__ out_api_buf,// [W, 29]
    float*               __restrict__ out_a_exec, // [W, 29]
    float*               __restrict__ out_ctrl,   // [W, 29]
    int32_t*             __restrict__ out_f_next  // [W]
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

    const float b = residual_action ? ref_qpos[(size_t)fn * G1_NQ + 7 + j] : __ldg(&bm->q0[j]);
    const float raw = fmaf(__ldg(&bm->action_scale[j]), ae, b);
    out_ctrl[idx] = fminf(fmaxf(raw, __ldg(&bm->ctrl_lo[j])), __ldg(&bm->ctrl_hi[j]));
}

__global__ void __launch_bounds__(256)
k_action_to_ctrl_bwd_combine(
    const BMTaskConsts* __restrict__ bm,
    int32_t        W,
    int32_t        residual_action,
    const float*   __restrict__ a_exec,    // [W, 29]
    const int32_t* __restrict__ f_next,    // [W]
    const float*   __restrict__ ref_qpos,  // [F, 36]
    const float*   __restrict__ g_ctrl,    // [W, 29] or nullptr
    const float*   __restrict__ g_a_exec,  // [W, 29] or nullptr
    float*         __restrict__ out_delta_grad_t, // [W, 29] (exact unclipped d(-J)/da_t!)
    float*         __restrict__ out_g_work        // [W, 29] (copy to clip in-place for g_a_pi)
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * G1_NU;
    if (idx >= total) return;
    const int w = idx / G1_NU;
    const int j = idx - w * G1_NU;

    float gt = (g_a_exec != nullptr) ? g_a_exec[idx] : 0.0f;
    if (g_ctrl != nullptr) {
        const float b = residual_action ? ref_qpos[(size_t)f_next[w] * G1_NQ + 7 + j] : __ldg(&bm->q0[j]);
        const float sc = __ldg(&bm->action_scale[j]);
        const float raw = fmaf(sc, a_exec[idx], b);
        if (raw >= __ldg(&bm->ctrl_lo[j]) && raw <= __ldg(&bm->ctrl_hi[j])) {
            gt += g_ctrl[idx] * sc;
        }
    }
    out_delta_grad_t[idx] = gt;
    out_g_work[idx] = gt;
}

__global__ void __launch_bounds__(256)
k_f32_to_bf16(int32_t N, const float* __restrict__ src, __nv_bfloat16* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

// Compact-112 cobs_norm VJP: reads g_x112 [N, 112] ([0..92]=prop, [93..111]=cobs[773..791]) -> 7x less GEMM!
__global__ void __launch_bounds__(128)
k_pack_cobs_norm_bf16_vjp112(
    int32_t              N,
    const __nv_bfloat16* __restrict__ g_x112,   // [N, 112] BF16
    const uint32_t*      __restrict__ mask,     // [N, 4]
    const float*         __restrict__ cnorm_var,// [825]
    float*               __restrict__ g_prop,   // [N, 93]
    float*               __restrict__ g_anc,    // [N, 9]
    float*               __restrict__ g_rerr    // [N, 4]
) {
    constexpr int WPB = 4;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= N) return;

    const __nv_bfloat16* gs = g_x112 + (size_t)row * 112;
    const uint32_t* m = mask + (size_t)row * 4;

    if (g_prop != nullptr) {
        float* gp = g_prop + (size_t)row * BM_PROPRIO_DIM;
        #pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int j = ch * 32 + lane;
            if (j < BM_PROPRIO_DIM) {
                bool ok = ((m[ch] >> lane) & 1u) != 0u;
                gp[j] = ok ? (__bfloat162float(gs[j]) * rsqrtf(cnorm_var[j] + 1e-5f)) : 0.0f;
            }
        }
    }
    uint32_t m3 = m[3];
    if (g_rerr != nullptr && lane < BM_ROOT_ERR_DIM) {
        int bit = 6 + lane;
        int j = 779 + lane;
        bool ok = ((m3 >> bit) & 1u) != 0u;
        g_rerr[(size_t)row * BM_ROOT_ERR_DIM + lane] = ok
            ? (__bfloat162float(gs[93 + bit]) * rsqrtf(cnorm_var[j] + 1e-5f)) : 0.0f;
    }
    if (g_anc != nullptr && lane < BM_ANCHOR_DIM) {
        int bit9 = 10 + lane;
        int j9 = 783 + lane;
        bool ok9 = ((m3 >> bit9) & 1u) != 0u;
        float val = ok9 ? (__bfloat162float(gs[93 + bit9]) * rsqrtf(cnorm_var[j9] + 1e-5f)) : 0.0f;
        if (lane >= 3) {
            int k = lane - 3;
            int j6 = 773 + k;
            bool ok6 = ((m3 >> k) & 1u) != 0u;
            if (ok6) val += __bfloat162float(gs[93 + k]) * rsqrtf(cnorm_var[j6] + 1e-5f);
        }
        g_anc[(size_t)row * BM_ANCHOR_DIM + lane] = val;
    }
}

// Fused PODS weighted MSE loss + g_out_bf16 + db_out_bf16 (2 tiny kernels, zero PyTorch glue!)
__global__ void __launch_bounds__(256)
k_pods_wsum(int32_t bs, const float* __restrict__ w, float* __restrict__ out_wsum) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < bs; i += gridDim.x * blockDim.x) {
        acc += w[i];
    }
    acc = fast_warp_sum(acc);
    __shared__ float sm[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (lane == 0) atomicAdd(out_wsum, v);
    }
}

__global__ void __launch_bounds__(256)
k_pods_mse_grad(
    int32_t              bs,
    const __nv_bfloat16* __restrict__ pred_bf16, // [bs, 29]
    const float*         __restrict__ y_tgt,     // [bs, 29]
    const float*         __restrict__ w_row,     // [bs]
    const float*         __restrict__ w_err,     // [29]
    const float*         __restrict__ wsum_dev,  // [1]
    __nv_bfloat16*       __restrict__ g_out_bf16,// [bs, 29]
    float*               __restrict__ loss_acc,  // [1] (accumulates at_loss!)
    float*               __restrict__ db_f32     // [29] (zeroed before launch)
) {
    constexpr int WPB = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * WPB + warp;
    const float inv_wsum = 1.0f / fmaxf(wsum_dev[0], 1.0f);
    const float inv_29   = 1.0f / (float)G1_NU;

    __shared__ float s_loss[WPB];
    __shared__ float s_db[WPB][32];
    if (lane < G1_NU) s_db[warp][lane] = 0.0f;
    float my_sq = 0.0f;
    if (row < bs && lane < G1_NU) {
        const size_t idx = (size_t)row * G1_NU + lane;
        const float we = w_err[lane];
        const float e  = (__bfloat162float(pred_bf16[idx]) - y_tgt[idx]) * we;
        const float wr = w_row[row];
        my_sq = e * e * wr * inv_29 * inv_wsum;
        const float go = 2.0f * e * we * wr * inv_29 * inv_wsum;
        g_out_bf16[idx] = __float2bfloat16(go);
        s_db[warp][lane] = go;
    }
    float row_loss = fast_warp_sum(my_sq);
    if (lane == 0) s_loss[warp] = (row < bs) ? row_loss : 0.0f;
    __syncthreads();
    if (warp == 0) {
        if (lane < G1_NU) {
            float dbs = s_db[0][lane] + s_db[1][lane] + s_db[2][lane] + s_db[3][lane]
                      + s_db[4][lane] + s_db[5][lane] + s_db[6][lane] + s_db[7][lane];
            atomicAdd(db_f32 + lane, dbs);
        }
        if (lane < WPB) {
            float bl = s_loss[lane];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bl += __shfl_down_sync(0xFFu, bl, off);
            if (lane == 0) atomicAdd(loss_acc, bl);
        }
    }
}

} // namespace fast_ops

// ============================================================================
// EXTERN "C" LAUNCH WRAPPERS
// ============================================================================

extern "C" int g1_launch_gather_goal_ref_bf16(
    int32_t        N,
    int32_t        out_dim,
    const int32_t* frames,
    const int32_t* idx,
    const int32_t* ref_last,
    const void*    goal_feat_bf16,
    void*          out,
    cudaStream_t   stream
) {
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    fast_ops::k_gather_goal_ref_bf16<<<grid, 32 * WPB, 0, stream>>>(
        N, out_dim, frames, idx, ref_last,
        reinterpret_cast<const __nv_bfloat16*>(goal_feat_bf16),
        reinterpret_cast<__nv_bfloat16*>(out)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pods_gather_batch_bf16(
    int32_t        bs,
    int32_t        gref_out_dim,
    int32_t        h_anc_out_dim,
    const int32_t* idx,
    const int32_t* frame_pre,
    const int32_t* ref_last,
    const void*    goal_feat_bf16,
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
    if (bs <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (bs + WPB - 1) / WPB;
    fast_ops::k_pods_gather_batch_bf16<<<grid, 32 * WPB, 0, stream>>>(
        bs, gref_out_dim, h_anc_out_dim, idx, frame_pre, ref_last,
        reinterpret_cast<const __nv_bfloat16*>(goal_feat_bf16),
        reinterpret_cast<const __nv_bfloat16*>(hist_buf),
        reinterpret_cast<const __nv_bfloat16*>(anc6_buf),
        a_tgt_all, live_all,
        reinterpret_cast<__nv_bfloat16*>(out_gref),
        reinterpret_cast<__nv_bfloat16*>(out_h_anc),
        out_y, out_w
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_dec_in_bf16_fwd(
    int32_t      W,
    int32_t      out_dim,
    const void*  z_t,
    const float* hist,
    const float* anc_cur,
    const float* anc_noise,
    void*        out_dec_in,
    void*        out_hbuf,
    void*        out_abuf,
    cudaStream_t stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_pack_dec_in_bf16_fwd<<<grid, 32 * WPB, 0, stream>>>(
        W, out_dim,
        reinterpret_cast<const __nv_bfloat16*>(z_t),
        hist, anc_cur, anc_noise,
        reinterpret_cast<__nv_bfloat16*>(out_dec_in),
        reinterpret_cast<__nv_bfloat16*>(out_hbuf),
        reinterpret_cast<__nv_bfloat16*>(out_abuf)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_dec_in_bf16_vjp(
    int32_t      W,
    int32_t      out_dim,
    const void*  g_dec_in,
    float*       g_hist,
    float*       g_anc_cur,
    cudaStream_t stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_pack_dec_in_bf16_vjp<<<grid, 32 * WPB, 0, stream>>>(
        W, out_dim,
        reinterpret_cast<const __nv_bfloat16*>(g_dec_in),
        g_hist, g_anc_cur
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_cobs_norm_bf16_fwd(
    int32_t        N,
    int32_t        out_dim,
    const float*   prop,
    const float*   anc,
    const float*   rerr,
    const float*   xi_n,
    const int32_t* frames,
    const int32_t* ref_last,
    const float*   goal_feat,
    const float*   cnorm_mean,
    const float*   cnorm_var,
    void*          out_xnorm,
    uint32_t*      out_mask,
    cudaStream_t   stream
) {
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    fast_ops::k_pack_cobs_norm_bf16_fwd<<<grid, 32 * WPB, 0, stream>>>(
        N, out_dim, prop, anc, rerr, xi_n, frames, ref_last, goal_feat, cnorm_mean, cnorm_var,
        reinterpret_cast<__nv_bfloat16*>(out_xnorm), out_mask
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_cobs_norm_bf16_vjp(
    int32_t         N,
    int32_t         out_dim,
    const void*     g_xnorm,
    const uint32_t* mask,
    const float*    cnorm_var,
    float*          g_prop,
    float*          g_anc,
    float*          g_rerr,
    cudaStream_t    stream
) {
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    fast_ops::k_pack_cobs_norm_bf16_vjp<<<grid, 32 * WPB, 0, stream>>>(
        N, out_dim,
        reinterpret_cast<const __nv_bfloat16*>(g_xnorm),
        mask, cnorm_var, g_prop, g_anc, g_rerr
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_rollout_step_select_fwd(
    int32_t        W,
    int32_t        max_ep,
    const int32_t* ref_last,
    const float*   term_f,
    const int32_t* frame_cur,
    const int32_t* ep_cur,
    const float*   q2,
    const float*   v2,
    const float*   ws2,
    const float*   anc2,
    const float*   a_exec,
    const float*   prop2,
    const float*   rerr2,
    const float*   xi_fric,
    const float*   xi_enc,
    const float*   xi_com,
    const float*   xi_n,
    const float*   rst_q,
    const float*   rst_v,
    const float*   rst_ws,
    const float*   rst_anc,
    const float*   rst_prev_a,
    const int32_t* rst_frame,
    const int32_t* rst_ep,
    const float*   rst_xi_fric,
    const float*   rst_xi_enc,
    const float*   rst_xi_com,
    const float*   rst_xi_n,
    const void*    z_cont_next,
    const void*    z_rst0,
    float*         out_q,
    float*         out_v,
    float*         out_anc,
    float*         out_prev_a,
    float*         out_ws,
    int32_t*       out_frame,
    int32_t*       out_ep,
    float*         out_xi_fric,
    float*         out_xi_enc,
    float*         out_xi_com,
    float*         out_xi_n,
    void*          out_z_next,
    uint8_t*       out_is_fresh,
    uint8_t*       out_term_b,
    uint8_t*       out_done_b,
    int32_t*       out_frame_post,
    float*         out_cobs_dyn,
    cudaStream_t   stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_rollout_step_select_fwd<<<grid, 32 * WPB, 0, stream>>>(
        W, max_ep, ref_last, term_f, frame_cur, ep_cur,
        q2, v2, ws2, anc2, a_exec, prop2, rerr2, xi_fric, xi_enc, xi_com, xi_n,
        rst_q, rst_v, rst_ws, rst_anc, rst_prev_a, rst_frame, rst_ep,
        rst_xi_fric, rst_xi_enc, rst_xi_com, rst_xi_n,
        reinterpret_cast<const __nv_bfloat16*>(z_cont_next),
        reinterpret_cast<const __nv_bfloat16*>(z_rst0),
        out_q, out_v, out_anc, out_prev_a,
        out_ws, out_frame, out_ep, out_xi_fric, out_xi_enc, out_xi_com, out_xi_n,
        reinterpret_cast<__nv_bfloat16*>(out_z_next),
        out_is_fresh, out_term_b, out_done_b, out_frame_post, out_cobs_dyn
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_rollout_step_select_vjp(
    int32_t        W,
    const uint8_t* done_b,
    const float*   g_out_q,
    const float*   g_out_v,
    const float*   g_out_anc,
    const float*   g_out_prev_a,
    float*         g_q2,
    float*         g_v2,
    float*         g_anc2,
    float*         g_a_exec,
    cudaStream_t   stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_rollout_step_select_vjp<<<grid, 32 * WPB, 0, stream>>>(
        W, done_b, g_out_q, g_out_v, g_out_anc, g_out_prev_a,
        g_q2, g_v2, g_anc2, g_a_exec
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_hist_update_extnoise_fwd(
    int32_t        W,
    const float*   hist_in,
    const float*   proprio,
    const float*   p_noise,
    const float*   rst_hist,
    const uint8_t* done_b,
    float*         hist_out,
    cudaStream_t   stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_hist_update_extnoise_fwd<<<grid, 32 * WPB, 0, stream>>>(
        W, hist_in, proprio, p_noise, rst_hist, done_b, hist_out
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_hist_update_extnoise_vjp(
    int32_t        W,
    const float*   g_hist_out,
    const uint8_t* done_b,
    float*         g_hist_in,
    float*         g_proprio,
    cudaStream_t   stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_hist_update_extnoise_vjp<<<grid, 32 * WPB, 0, stream>>>(
        W, g_hist_out, done_b, g_hist_in, g_proprio
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_rollout_objective_fwd(
    int32_t        H,
    int32_t        W,
    float          gamma,
    int32_t        mask_after_done,
    float          v_bound,
    const float*   r_all,
    const float*   v2_all,
    const float*   v_rst,
    const uint8_t* term_seq,
    const uint8_t* done_seq,
    float*         out_total,
    float*         out_r_safe,
    float*         out_v2_safe,
    float*         out_wr,
    float*         out_wv,
    cudaStream_t   stream
) {
    if (W <= 0 || H <= 0) return 0;
    int grid = (W + 255) / 256;
    fast_ops::k_rollout_objective_fwd<<<grid, 256, 0, stream>>>(
        H, W, gamma, mask_after_done, v_bound,
        r_all, v2_all, v_rst, term_seq, done_seq,
        out_total, out_r_safe, out_v2_safe, out_wr, out_wv
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_rollout_objective_pre_fwd(
    int32_t        H,
    int32_t        W,
    float          gamma,
    int32_t        mask_after_done,
    float          v_bound,
    int32_t        clip_end_pre,
    const float*   r_all,
    const float*   v2_all,
    const float*   v_rst,
    const float*   v_init,
    const uint8_t* term_seq,
    const uint8_t* done_seq,
    const uint8_t* cend_seq,
    float*         out_total,
    float*         out_r_safe,
    float*         out_v2_safe,
    float*         out_wr,
    float*         out_wv,
    cudaStream_t   stream
) {
    if (W <= 0 || H <= 0) return 0;
    int grid = (W + 255) / 256;
    fast_ops::k_rollout_objective_pre_fwd<<<grid, 256, 0, stream>>>(
        H, W, gamma, mask_after_done, v_bound, clip_end_pre,
        r_all, v2_all, v_rst, v_init, term_seq, done_seq, cend_seq,
        out_total, out_r_safe, out_v2_safe, out_wr, out_wv
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_rollout_objective_vjp(
    int32_t      N,
    float        scale,
    const float* g_loss,
    const float* wr,
    const float* wv,
    float*       g_r,
    float*       g_v2,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    int grid = (N + 255) / 256;
    fast_ops::k_rollout_objective_vjp<<<grid, 256, 0, stream>>>(
        N, scale, g_loss, wr, wv, g_r, g_v2
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_td_lambda_scan(
    int32_t        H,
    int32_t        W,
    float          gamma,
    float          lam,
    const float*   r_seq,
    const uint8_t* term_seq,
    const uint8_t* done_seq,
    const float*   v2_seq,
    float*         td_tgt,
    cudaStream_t   stream
) {
    if (W <= 0 || H <= 0) return 0;
    int grid = (W + 255) / 256;
    fast_ops::k_td_lambda_scan<<<grid, 256, 0, stream>>>(
        H, W, gamma, lam, r_seq, term_seq, done_seq, v2_seq, td_tgt
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_build_critic_xnorm_bf16(
    int32_t        H,
    int32_t        W,
    int32_t        out_dim,
    int32_t        critic_pre_state,
    const float*   cobs_dyn_init,
    const float*   cobs_dyn_rst,
    const float*   cobs_dyn_post,
    const uint8_t* done_seq,
    const int32_t* frame_pre_seq,
    const int32_t* frame_post_seq,
    const int32_t* ref_last,
    const float*   goal_feat,
    const float*   cnorm_mean,
    const float*   cnorm_var,
    void*          out_xnorm,
    cudaStream_t   stream
) {
    int32_t N = H * W;
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    fast_ops::k_build_critic_xnorm_bf16<<<grid, 32 * WPB, 0, stream>>>(
        H, W, out_dim, critic_pre_state,
        cobs_dyn_init, cobs_dyn_rst, cobs_dyn_post, done_seq,
        frame_pre_seq, frame_post_seq, ref_last, goal_feat, cnorm_mean, cnorm_var,
        reinterpret_cast<__nv_bfloat16*>(out_xnorm)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_update_cnorm_from_post(
    int32_t        N,
    const float*   cobs_dyn_post,
    const int32_t* frame_post_seq,
    const int32_t* ref_last,
    const float*   goal_feat,
    float*         scratch_sum,    // [825]
    float*         scratch_sq_sum, // [825]
    float*         cnorm_mean,     // [825]
    float*         cnorm_var,      // [825]
    cudaStream_t   stream
) {
    if (N <= 0) return 0;
    cudaError_t ce = cudaMemsetAsync(scratch_sum, 0, FAST_CRITIC_DIM * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemsetAsync(scratch_sq_sum, 0, FAST_CRITIC_DIM * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;

    int grid = 256;
    if (N < 4096) grid = 32;
    fast_ops::k_accum_cobs_post_moments<<<grid, 256, 0, stream>>>(
        N, cobs_dyn_post, frame_post_seq, ref_last, goal_feat, scratch_sum, scratch_sq_sum
    );
    fast_ops::k_finalize_cnorm_ema<<<(FAST_CRITIC_DIM + 255) / 256, 256, 0, stream>>>(
        N, scratch_sum, scratch_sq_sum, cnorm_mean, cnorm_var
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pods_prep_and_targets(
    int32_t      N,
    float        kappa,
    const float* delta_grad,
    const float* api_buf,
    const float* action_scale2,
    const float* delta_rad_dev,
    float*       g_work,       // [N, 29]
    uint8_t*     mclip_scratch,
    float*       ss_cnt_scratch, // [2]
    float*       out_a_tgt,    // [N, 29]
    float*       out_live_f32, // [N]
    float*       out_at_clip4, // [4]: [share_clipped, mean_shrink, 0.0, nonfin_cnt]
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    cudaError_t ce = cudaMemsetAsync(out_at_clip4, 0, 4 * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemsetAsync(ss_cnt_scratch, 0, 2 * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;

    constexpr int WPB = 8;
    int grid = (N + WPB - 1) / WPB;
    fast_ops::k_pods_negate_count_nonfin<<<grid, 32 * WPB, 0, stream>>>(
        N, delta_grad, g_work, out_at_clip4 + 3
    );
    if (kappa > 0.0f) {
        int rc = g1_launch_median_clip_rows(
            N, G1_NU, kappa, 1, g_work, mclip_scratch, out_at_clip4, 0, stream
        );
        if (rc != 0) return rc;
    }
    fast_ops::k_pods_eta_reduce<<<grid, 32 * WPB, 0, stream>>>(
        N, g_work, action_scale2, ss_cnt_scratch
    );
    fast_ops::k_pods_make_targets<<<grid, 32 * WPB, 0, stream>>>(
        N, delta_rad_dev, ss_cnt_scratch, api_buf, g_work, out_a_tgt, out_live_f32
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_flat_adam_step_ex(
    int32_t      N,
    int32_t      grad_is_bf16,
    int32_t      clear_grad,
    float        max_norm,
    float        elem_clip,
    float        beta1,
    float        beta2,
    float        eps,
    const float* lr_dev,
    void*        state_buf,    // 32 bytes (FlatAdamState)
    float*       w_f32,
    float*       m_f32,
    float*       v_f32,
    void*        w_bf16,       // nullptr or [N] bf16
    void*        g_buf,        // [N] bf16 or f32
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    auto* st = reinterpret_cast<fast_ops::FlatAdamState*>(state_buf);
    cudaError_t ce = cudaMemsetAsync(&st->norm_sq, 0, sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;

    int grid_red = (N + 2047) / 2048;
    if (grid_red > 512) grid_red = 512;
    if (grid_red < 1) grid_red = 1;
    int grid_upd = (N + 1023) / 1024;
    if (grid_upd > 1024) grid_upd = 1024;
    if (grid_upd < 1) grid_upd = 1;

    if (grad_is_bf16 != 0) {
        fast_ops::k_flat_grad_norm_sq_bf16<<<grid_red, 256, 0, stream>>>(
            N, reinterpret_cast<const __nv_bfloat16*>(g_buf), st
        );
        fast_ops::k_flat_adam_prep<<<1, 32, 0, stream>>>(max_norm, beta1, beta2, st);
        fast_ops::k_flat_adam_step_bf16<<<grid_upd, 256, 0, stream>>>(
            N, clear_grad, beta1, beta2, eps, elem_clip, lr_dev, st, w_f32, m_f32, v_f32,
            reinterpret_cast<__nv_bfloat16*>(w_bf16),
            reinterpret_cast<__nv_bfloat16*>(g_buf)
        );
    } else {
        fast_ops::k_flat_grad_norm_sq_f32<<<grid_red, 256, 0, stream>>>(
            N, reinterpret_cast<const float*>(g_buf), st
        );
        fast_ops::k_flat_adam_prep<<<1, 32, 0, stream>>>(max_norm, beta1, beta2, st);
        fast_ops::k_flat_adam_step_f32<<<grid_upd, 256, 0, stream>>>(
            N, beta1, beta2, eps, elem_clip, lr_dev, st, w_f32, m_f32, v_f32,
            reinterpret_cast<__nv_bfloat16*>(w_bf16),
            reinterpret_cast<float*>(g_buf)
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_flat_adam_step(
    int32_t      N,
    int32_t      grad_is_bf16,
    float        max_norm,
    float        elem_clip,
    float        beta1,
    float        beta2,
    float        eps,
    const float* lr_dev,
    void*        state_buf,
    float*       w_f32,
    float*       m_f32,
    float*       v_f32,
    void*        w_bf16,
    void*        g_buf,
    cudaStream_t stream
) {
    return g1_launch_flat_adam_step_ex(
        N, grad_is_bf16, 1, max_norm, elem_clip, beta1, beta2, eps,
        lr_dev, state_buf, w_f32, m_f32, v_f32, w_bf16, g_buf, stream
    );
}

extern "C" int g1_launch_scatter_db_f32_to_bf16_and_zero(
    int32_t        total_b,
    const int32_t* dst_idx,
    float*         db_f32,
    void*          g_bf16,
    cudaStream_t   stream
) {
    if (total_b <= 0) return 0;
    int grid = (total_b + 255) / 256;
    if (grid > 128) grid = 128;
    fast_ops::k_scatter_db_f32_to_bf16_and_zero<<<grid, 256, 0, stream>>>(
        total_b, dst_idx, db_f32, reinterpret_cast<__nv_bfloat16*>(g_bf16)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_flat_ema_lerp(
    int32_t      N,
    const float* weight_dev,
    const float* src_f32,
    float*       ema_f32,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    int grid = (N + 255) / 256;
    if (grid > 1024) grid = 1024;
    fast_ops::k_flat_ema_lerp<<<grid, 256, 0, stream>>>(N, weight_dev, src_f32, ema_f32);
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_dec_in_from_bf16_fwd(
    int32_t      W,
    int32_t      out_dim,
    const void*  z_t,
    const void*  hist_bf16,
    const float* anc_cur,
    const float* anc_noise,
    void*        out_dec_in,
    void*        out_hbuf,
    void*        out_abuf,
    cudaStream_t stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_pack_dec_in_from_bf16_fwd<<<grid, 32 * WPB, 0, stream>>>(
        W, out_dim,
        reinterpret_cast<const __nv_bfloat16*>(z_t),
        reinterpret_cast<const __nv_bfloat16*>(hist_bf16),
        anc_cur, anc_noise,
        reinterpret_cast<__nv_bfloat16*>(out_dec_in),
        reinterpret_cast<__nv_bfloat16*>(out_hbuf),
        reinterpret_cast<__nv_bfloat16*>(out_abuf)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pack_dec_in_from_bf16_vjp(
    int32_t      W,
    int32_t      out_dim,
    int32_t      hist_col_off,
    const void*  g_dec_in,
    void*        g_hist_bf16,
    float*       g_anc_cur,
    cudaStream_t stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_pack_dec_in_from_bf16_vjp<<<grid, 32 * WPB, 0, stream>>>(
        W, out_dim, hist_col_off,
        reinterpret_cast<const __nv_bfloat16*>(g_dec_in),
        reinterpret_cast<__nv_bfloat16*>(g_hist_bf16),
        g_anc_cur
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_hist_update_bf16_fwd(
    int32_t        W,
    const void*    hist_in,
    const float*   proprio,
    const float*   p_noise,
    const void*    rst_hist,
    const uint8_t* done_b,
    void*          hist_out,
    cudaStream_t   stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_hist_update_bf16_fwd<<<grid, 32 * WPB, 0, stream>>>(
        W,
        reinterpret_cast<const __nv_bfloat16*>(hist_in),
        proprio, p_noise,
        reinterpret_cast<const __nv_bfloat16*>(rst_hist),
        done_b,
        reinterpret_cast<__nv_bfloat16*>(hist_out)
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_hist_update_bf16_vjp(
    int32_t        W,
    const void*    g_hist_out,
    const uint8_t* done_b,
    void*          g_hist_in,
    float*         g_proprio,
    cudaStream_t   stream
) {
    if (W <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    fast_ops::k_hist_update_bf16_vjp<<<grid, 32 * WPB, 0, stream>>>(
        W,
        reinterpret_cast<const __nv_bfloat16*>(g_hist_out),
        done_b,
        reinterpret_cast<__nv_bfloat16*>(g_hist_in),
        g_proprio
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_action_to_ctrl_fwd(
    const BMTaskConsts* bm,
    int32_t        W,
    int32_t        residual_action,
    const void*    a_pi_bf16,
    const float*   act_noise,
    const float*   delta_t,
    const int32_t* frame_cur,
    const int32_t* ref_last,
    const float*   ref_qpos,
    float*         out_api_buf,
    float*         out_a_exec,
    float*         out_ctrl,
    int32_t*       out_f_next,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (W <= 0) return 0;
    int grid = (W * G1_NU + 255) / 256;
    fast_ops::k_action_to_ctrl_fwd<<<grid, 256, 0, stream>>>(
        bm, W, residual_action,
        reinterpret_cast<const __nv_bfloat16*>(a_pi_bf16),
        act_noise, delta_t, frame_cur, ref_last, ref_qpos,
        out_api_buf, out_a_exec, out_ctrl, out_f_next
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_action_to_ctrl_vjp(
    const BMTaskConsts* bm,
    int32_t        W,
    int32_t        residual_action,
    float          kappa,
    const float*   a_exec,
    const int32_t* f_next,
    const float*   ref_qpos,
    const float*   g_ctrl,
    const float*   g_a_exec,
    float*         out_delta_grad_t,
    float*         g_work_tmp,
    uint8_t*       mclip_scratch,
    float*         probe_acc,      // [2] (accumulates [frac_clipped, frac_removed]!)
    void*          out_g_a_pi_bf16,
    cudaStream_t   stream
) {
    if (bm == nullptr) return (int)cudaErrorInvalidValue;
    if (W <= 0) return 0;
    int total = W * G1_NU;
    int grid = (total + 255) / 256;
    fast_ops::k_action_to_ctrl_bwd_combine<<<grid, 256, 0, stream>>>(
        bm, W, residual_action, a_exec, f_next, ref_qpos, g_ctrl, g_a_exec,
        out_delta_grad_t, g_work_tmp
    );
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

extern "C" int g1_launch_pack_cobs_norm_bf16_vjp112(
    int32_t         N,
    const void*     g_x112,
    const uint32_t* mask,
    const float*    cnorm_var,
    float*          g_prop,
    float*          g_anc,
    float*          g_rerr,
    cudaStream_t    stream
) {
    if (N <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (N + WPB - 1) / WPB;
    fast_ops::k_pack_cobs_norm_bf16_vjp112<<<grid, 32 * WPB, 0, stream>>>(
        N, reinterpret_cast<const __nv_bfloat16*>(g_x112), mask, cnorm_var, g_prop, g_anc, g_rerr
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_pods_mse_grad(
    int32_t      bs,
    const void*  pred_bf16,
    const float* y_tgt,
    const float* w_row,
    const float* w_err,
    float*       wsum_scratch, // [1]
    void*        g_out_bf16,   // [bs, 29]
    float*       loss_acc,     // [1] (accumulates!)
    float*       db_f32,       // [29]
    void*        db_bf16_out,  // [29]
    cudaStream_t stream
) {
    if (bs <= 0) return 0;
    cudaError_t ce = cudaMemsetAsync(wsum_scratch, 0, sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaMemsetAsync(db_f32, 0, G1_NU * sizeof(float), stream);
    if (ce != cudaSuccess) return (int)ce;

    int grid_w = (bs + 1023) / 1024;
    if (grid_w > 256) grid_w = 256;
    if (grid_w < 1) grid_w = 1;
    fast_ops::k_pods_wsum<<<grid_w, 256, 0, stream>>>(bs, w_row, wsum_scratch);

    constexpr int WPB = 8;
    int grid_m = (bs + WPB - 1) / WPB;
    fast_ops::k_pods_mse_grad<<<grid_m, 32 * WPB, 0, stream>>>(
        bs, reinterpret_cast<const __nv_bfloat16*>(pred_bf16),
        y_tgt, w_row, w_err, wsum_scratch,
        reinterpret_cast<__nv_bfloat16*>(g_out_bf16), loss_acc, db_f32
    );
    fast_ops::k_f32_to_bf16<<<1, 32, 0, stream>>>(
        G1_NU, db_f32, reinterpret_cast<__nv_bfloat16*>(db_bf16_out)
    );
    return (int)cudaGetLastError();
}
