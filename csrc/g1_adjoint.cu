// G1Cuda Exact SPD Tree-Packed Analytical IFT Adjoint (B0-B5) & Differentiable 32-Link Kinematics VJP.
// Architecture: 1 World = 1 Warp (32 lanes), ultra-compact 544 B L2-resident substep tape,
// World-Frame CRBA into 341-NNZ tree-packed K_nz (1,376 B!) + 6x6 Per-Body Spatial Stiffness Reduction +
// Diagonally-Equilibrated Branch-Sparse Reverse Cholesky (100% EXACT SPD even during fast sliding!) +
// O(1) H*mu identity + Unified 72-pt Pyramidal Contact Geometry VJP.

#include "g1_math.cuh"

#ifndef G1_SINGLE_TU
extern __device__ __align__(16) G1CudaModel d_g1_model;
#endif

namespace {

// Phase-aliased shared memory for exact SPD Analytical IFT Adjoint (6,176 B/warp -> 16 blocks/SM = 2 exact full waves!)
struct alignas(16) AdjSmem {
    // Persistent across substep phases (3,152 B)
    float q[G1_NQ];           // 144 B
    float v[G1_NV];           // 140 B
    float vstar[G1_NV];       // 140 B
    float qbar[G1_NQ];        // 144 B
    float vbar[G1_NV];        // 140 B (holds incoming vbar, then Hmu - Pv during B2f-B5!)
    float mu[G1_NV];          // 140 B

    union {
        float Q[G1_NB][4];    // 480 B (live B2a..B4b; dead before B4c!)
        float rb[G1_NB][3];   // 360 B (only live in B4c!)
    } Q_rb;
    float X[G1_NB][3];        // 360 B
    float z[32][3];           // 384 B: [0..2]=pelvis R cols, [3..31]=hinge axes b=1..29
    float W[G1_NB][3];        // 360 B
    float AL[G1_NB][3];       // 360 B
    float A_bA[G1_NB][3];     // 360 B (holds A in B2a..B4b, overwritten in-place by bA in B4b..B4c!)

    union {
        // Phase B2: World-Frame CRBA + Tree-Packed K_nz Assembly & Equilibrated Cholesky Solve (2,716 B)
        struct {
            float J[G1_NB][10];     // 1,200 B
            float K_nz[G1_NNZ_PAD]; // 1,376 B
            float scale[G1_NV];     // 140 B
        } b2;

        // Phase B3 & B4: RNE Twist + Parallel Per-Body Contact VJP + Body Local VJP + Leaf-to-Root Sweep (3,020 B)
        struct {
            float Wl[G1_NB][3];   // 360 B
            float Vl[G1_NB][3];   // 360 B
            float bW[G1_NB][3];   // 360 B (temporarily holds V0 during B3b!)
            float bAL[G1_NB][3];  // 360 B (temporarily holds Ws during B3b!)
            float bWl[G1_NB][3];  // 360 B (temporarily holds Vs during B3b!)
            float bVl[G1_NB][3];  // 360 B
            float fb[G1_NB][3];   // 360 B
            float tb[G1_NB][3];   // 360 B
            float Pq[G1_NV];      // 140 B
        } b4;
    } u;
};
static_assert(sizeof(AdjSmem) <= 6272, "AdjSmem must fit 16 blocks/SM on RTX 4090!");

__device__ __forceinline__ float adj_get_mu(int pt_idx, float mu_robot, float mu_floor, int floor_prio) {
    G1ContactPoint cp = d_g1_model.pts[pt_idx];
    float mu_a = (mu_robot >= 0.0f && cp.priority == 1) ? mu_robot : cp.friction;
    return (cp.priority == floor_prio) ? fmaxf(mu_a, mu_floor)
         : ((cp.priority > floor_prio) ? mu_a : mu_floor);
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

    AdjSmem& s = *(reinterpret_cast<AdjSmem*>(smem_raw) + warp_in_blk);

    const size_t q_base = (size_t)world * G1_NQ;
    const size_t v_base = (size_t)world * G1_NV;
    const size_t u_base = (size_t)world * G1_NU;
    const float h = acfg.dt;
    const float inv_h = g1_rcp_nr(h);
    const float3 neg_g = (acfg.enable_gravity != 0)
        ? v3_make(-d_g1_model.gravity_x, -d_g1_model.gravity_y, -d_g1_model.gravity_z)
        : v3_zero();
    const float mu_floor = acfg.floor_friction;
    const int floor_prio = d_g1_model.floor_priority;

    const G1ForceModel cfm = d_g1_model.contact_fm;
    const float c_v_con = g1_rcp_nr(1.0f + h * cfm.d * g1_rcp_nr(cfm.dmax));
    const float c_p_con = c_v_con * (h * cfm.k) * g1_rcp_nr(cfm.dmax * cfm.dmax);

    const G1ForceModel lfm = d_g1_model.limit_fm;
    const float c_v_lim = g1_rcp_nr(1.0f + h * lfm.d * g1_rcp_nr(lfm.dmax));
    const float c_p_lim = c_v_lim * (h * lfm.k) * g1_rcp_nr(lfm.dmax * lfm.dmax);

    // Load incoming cotangents & DR params (ubar, com_off, mu_robot kept purely in registers!)
    s.qbar[lane] = gq_out_buf[q_base + lane];
    if (lane + 32 < G1_NQ) s.qbar[lane + 32] = gq_out_buf[q_base + lane + 32];
    s.vbar[lane] = gv_out_buf[v_base + lane];
    if (lane < 3) s.vbar[lane + 32] = gv_out_buf[v_base + lane + 32];
    float my_ubar = 0.0f;

    float my_ctrl = (lane < G1_NU && ctrl_buf != nullptr) ? ctrl_buf[u_base + lane] : 0.0f;
    const float3 com_off_reg = (com_off_buf != nullptr && lane == d_g1_model.torso_body_idx)
        ? v3_make(com_off_buf[(size_t)world * 3 + 0], com_off_buf[(size_t)world * 3 + 1], com_off_buf[(size_t)world * 3 + 2])
        : v3_zero();
    const float mu_robot = (mu_robot_buf != nullptr) ? mu_robot_buf[world] : -1.0f;

    // Preload actuator constants into registers (lanes 0..28)
    float my_kp = 0.0f, my_ceff = 0.0f, my_fmax = 1.0f;
    if (lane < G1_NU) {
        my_kp   = d_g1_model.act_kp[lane];
        my_ceff = fmaxf(d_g1_model.act_kv[lane] + ((acfg.use_implicit_stiffness != 0) ? (h * my_kp) : 0.0f), 1e-6f);
        my_fmax = fmaxf(fabsf(d_g1_model.act_fmax[lane]), 1e-6f);
    }
    __syncwarp();

    bool any_failed = false;
    const int num_layers = d_g1_model.num_layers;

    // ========================================================================
    // REVERSE LOOP OVER SUBSTEPS: sub = substeps - 1 down to 0
    // ========================================================================
    for (int sub = acfg.substeps - 1; sub >= 0; --sub) {
        const G1SubstepTape& tp = tape_buf[(size_t)sub * (size_t)acfg.num_worlds + world];
        uint32_t ncf = tp.n_contacts_flags;
        if (G1_UNIFORM((ncf & (1u << 9)) != 0u)) {
            any_failed = true;
            break;
        }
        const int      n_contacts     = g1_uniform_int((int)(ncf & 255u), 7);
        const uint32_t act_clamp_mask = tp.act_clamp_mask;
        const uint32_t lim_act_mask   = tp.lim_active_mask;
        const uint32_t lim_sgn_mask   = tp.lim_sign_mask;

        // B0: Load substep state from 544 B L2-resident tape
        s.q[lane] = tp.q_in[lane];
        if (lane + 32 < G1_NQ) s.q[lane + 32] = tp.q_in[lane + 32];
        s.v[lane] = tp.v_in[lane];
        s.vstar[lane] = tp.v_star[lane];
        if (lane < 3) {
            s.v[lane + 32] = tp.v_in[lane + 32];
            s.vstar[lane + 32] = tp.v_star[lane + 32];
        }
        __syncwarp();

        // B1: Semi-Implicit Euler Integrator VJP -> vbar_tot in s.vbar, qbar_dir in s.qbar
        if (lane < 3) s.vbar[lane] += h * s.qbar[lane];
        else if (lane >= 6) s.vbar[lane] += h * s.qbar[lane + 1];
        if (lane < 3) s.vbar[lane + 32] += h * s.qbar[lane + 33];
        if (lane == 0) {
            float4 q = make_float4(s.q[3], s.q[4], s.q[5], s.q[6]);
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
            float4 gq = make_float4(s.qbar[3], s.qbar[4], s.qbar[5], s.qbar[6]);
            float dot_ug = fmaf(u_hat.x, gq.x, fmaf(u_hat.y, gq.y, fmaf(u_hat.z, gq.z, u_hat.w * gq.w)));
            float4 gu = make_float4(
                (gq.x - u_hat.x * dot_ug) * inv_nu,
                (gq.y - u_hat.y * dot_ug) * inv_nu,
                (gq.z - u_hat.z * dot_ug) * inv_nu,
                (gq.w - u_hat.w * dot_ug) * inv_nu
            );
            float4 gu_nw = q4_mul(gu, make_float4(-w_star.x, -w_star.y, -w_star.z, 0.0f));
            s.qbar[3] = fmaf(gu_nw.x, 0.5f * h, gu.x);
            s.qbar[4] = fmaf(gu_nw.y, 0.5f * h, gu.y);
            s.qbar[5] = fmaf(gu_nw.z, 0.5f * h, gu.z);
            s.qbar[6] = fmaf(gu_nw.w, 0.5f * h, gu.w);
            float4 gw = q4_mul(q4_conj(q), gu);
            s.vbar[3] += 0.5f * h * gw.x;
            s.vbar[4] += 0.5f * h * gw.y;
            s.vbar[5] += 0.5f * h * gw.z;
        }
        __syncwarp();

        // B2a: World-Frame FK at (q, v, a_eff = (vstar - v) / h) — parallel sincosf + 10 depth layers!
        float s_ang = 0.0f, c_ang = 1.0f;
        if (lane >= 1 && lane < G1_NB) {
            sincosf(0.5f * s.q[6 + lane], &s_ang, &c_ang);
        }
        float4 Q0 = q4_norm(make_float4(s.q[3], s.q[4], s.q[5], s.q[6]));
        if (lane == 0) {
            s.Q_rb.Q[0][0] = Q0.x; s.Q_rb.Q[0][1] = Q0.y; s.Q_rb.Q[0][2] = Q0.z; s.Q_rb.Q[0][3] = Q0.w;
            s.X[0][0] = s.q[0]; s.X[0][1] = s.q[1]; s.X[0][2] = s.q[2];
            float3 W0  = q4_rot(Q0, v3_make(s.v[3], s.v[4], s.v[5]));
            float3 AL0 = q4_rot(Q0, v3_make((s.vstar[3] - s.v[3]) * inv_h, (s.vstar[4] - s.v[4]) * inv_h, (s.vstar[5] - s.v[5]) * inv_h));
            s.W[0][0]  = W0.x;  s.W[0][1]  = W0.y;  s.W[0][2]  = W0.z;
            s.AL[0][0] = AL0.x; s.AL[0][1] = AL0.y; s.AL[0][2] = AL0.z;
            s.A_bA[0][0] = (s.vstar[0] - s.v[0]) * inv_h + neg_g.x;
            s.A_bA[0][1] = (s.vstar[1] - s.v[1]) * inv_h + neg_g.y;
            s.A_bA[0][2] = (s.vstar[2] - s.v[2]) * inv_h + neg_g.z;

            float3 r0 = q4_col(Q0, 0), r1 = q4_col(Q0, 1), r2 = q4_col(Q0, 2);
            s.z[0][0] = r0.x; s.z[0][1] = r0.y; s.z[0][2] = r0.z;
            s.z[1][0] = r1.x; s.z[1][1] = r1.y; s.z[1][2] = r1.z;
            s.z[2][0] = r2.x; s.z[2][1] = r2.y; s.z[2][2] = r2.z;
        }
        __syncwarp();

        for (int layer = 1; layer < num_layers; ++layer) {
            int start = d_g1_model.layer_offsets[layer];
            int end   = d_g1_model.layer_offsets[layer + 1];
            int idx   = start + lane;
            int b = (idx < end) ? d_g1_model.layer_bodies[idx] : 0;
            float sb = __shfl_sync(G1_FULL_MASK, s_ang, b);
            float cb = __shfl_sync(G1_FULL_MASK, c_ang, b);
            if (idx < end) {
                int P = d_g1_model.parent[b];
                float4 Qp  = make_float4(s.Q_rb.Q[P][0], s.Q_rb.Q[P][1], s.Q_rb.Q[P][2], s.Q_rb.Q[P][3]);
                float3 Xp  = v3_make(s.X[P][0], s.X[P][1], s.X[P][2]);
                float3 Wp  = v3_make(s.W[P][0], s.W[P][1], s.W[P][2]);
                float3 ALp = v3_make(s.AL[P][0], s.AL[P][1], s.AL[P][2]);
                float3 Ap  = v3_make(s.A_bA[P][0], s.A_bA[P][1], s.A_bA[P][2]);

                G1Float4 p2jq = d_g1_model.p2j_quat[b];
                G1Float4 p2jp = d_g1_model.p2j_pos[b];
                int ax = d_g1_model.axis_id[b];

                float4 Qb = q4_mul_cardinal(q4_mul(Qp, make_float4(p2jq.x, p2jq.y, p2jq.z, p2jq.w)), ax, sb, cb);
                float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
                float3 Xb = v3_add(Xp, r);
                float3 zw = q4_col(Qb, ax);
                float qd  = s.v[5 + b];
                float qdd = (s.vstar[5 + b] - qd) * inv_h;
                float3 zqd = v3_scale(zw, qd);
                float3 Wb  = v3_add(Wp, zqd);
                float3 ALb = v3_add(v3_fma(zw, qdd, ALp), v3_cross(Wp, zqd));
                float3 Ab  = v3_add(v3_add(Ap, v3_cross(ALp, r)), v3_cross(Wp, v3_cross(Wp, r)));

                s.Q_rb.Q[b][0] = Qb.x; s.Q_rb.Q[b][1] = Qb.y; s.Q_rb.Q[b][2] = Qb.z; s.Q_rb.Q[b][3] = Qb.w;
                s.X[b][0] = Xb.x; s.X[b][1] = Xb.y; s.X[b][2] = Xb.z;
                s.z[2 + b][0] = zw.x; s.z[2 + b][1] = zw.y; s.z[2 + b][2] = zw.z;
                s.W[b][0]  = Wb.x;  s.W[b][1]  = Wb.y;  s.W[b][2]  = Wb.z;
                s.AL[b][0] = ALb.x; s.AL[b][1] = ALb.y; s.AL[b][2] = ALb.z;
                s.A_bA[b][0] = Ab.x; s.A_bA[b][1] = Ab.y; s.A_bA[b][2] = Ab.z;
            }
            __syncwarp();
        }

        // B2b: World-Frame CRBA Spatial Inertia -> exact 341-nnz tree-packed s.u.b2.K_nz!
        const float3 O = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
        if (lane < G1_NB) {
            float m = d_g1_model.mass[lane];
            G1Float4 cl = d_g1_model.com_local[lane];
            float3 com_b = v3_add(v3_make(cl.x, cl.y, cl.z), com_off_reg);
            G1Float4 dI = d_g1_model.diag_inertia[lane];
            G1Float4 iq = d_g1_model.iquat[lane];
            float4 Qb = make_float4(s.Q_rb.Q[lane][0], s.Q_rb.Q[lane][1], s.Q_rb.Q[lane][2], s.Q_rb.Q[lane][3]);
            float3 Xb = v3_make(s.X[lane][0], s.X[lane][1], s.X[lane][2]);
            g1_body_spatial_inertia(
                m, com_b, v3_make(dI.x, dI.y, dI.z), make_float4(iq.x, iq.y, iq.z, iq.w),
                Qb, Xb, O, s.u.b2.J[lane]
            );
        }
        __syncwarp();

        for (int layer = num_layers - 1; layer >= 1; --layer) {
            int start = d_g1_model.layer_offsets[layer];
            int end   = d_g1_model.layer_offsets[layer + 1];
            int idx   = start + lane;
            int has_branch = 0;
            if (idx < end) {
                int b = d_g1_model.layer_bodies[idx];
                int P = d_g1_model.parent[b];
                if (d_g1_model.child_count[P] == 1) {
                    #pragma unroll
                    for (int k = 0; k < 10; ++k) s.u.b2.J[P][k] += s.u.b2.J[b][k];
                } else {
                    has_branch = 1;
                }
            }
            bool any_branch = __any_sync(G1_FULL_MASK, has_branch != 0);
            __syncwarp();
            if (any_branch) {
                int p_start = d_g1_model.layer_offsets[layer - 1];
                int p_end   = d_g1_model.layer_offsets[layer];
                int p_idx   = p_start + lane;
                if (p_idx < p_end) {
                    int P = d_g1_model.layer_bodies[p_idx];
                    int cc = d_g1_model.child_count[P];
                    if (cc > 1) {
                        int cs = d_g1_model.child_start[P];
                        for (int c = 0; c < cc; ++c) {
                            int ch = d_g1_model.children[cs + c];
                            #pragma unroll
                            for (int k = 0; k < 10; ++k) s.u.b2.J[P][k] += s.u.b2.J[ch][k];
                        }
                    }
                }
                __syncwarp();
            }
        }

        // Fill H(q) directly into s.u.b2.K_nz (ZERO zeroing needed!)
        if (lane >= 1 && lane < G1_NB) {
            int b = lane;
            int di = 5 + b;
            int ro = (int)d_g1_model.row_off[di];
            int nnz = d_g1_model.body_anc_nnz[b];
            float3 wi = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
            float3 vi = v3_cross(wi, v3_sub(O, v3_make(s.X[b][0], s.X[b][1], s.X[b][2])));
            float3 ni, fi;
            g1_apply_inertia(s.u.b2.J[b], wi, vi, ni, fi);

            s.u.b2.K_nz[ro + nnz - 1] = v3_dot(wi, ni) + v3_dot(vi, fi) + d_g1_model.dof_armature[di];
            for (int p = 6; p < nnz - 1; ++p) {
                int curr = (int)d_g1_model.body_anc_dofs[b * 16 + p] - 5;
                float3 wj = v3_make(s.z[2 + curr][0], s.z[2 + curr][1], s.z[2 + curr][2]);
                float3 vj = v3_cross(wj, v3_sub(O, v3_make(s.X[curr][0], s.X[curr][1], s.X[curr][2])));
                s.u.b2.K_nz[ro + p] = v3_dot(wj, ni) + v3_dot(vj, fi);
            }
            s.u.b2.K_nz[ro + 0] = fi.x;
            s.u.b2.K_nz[ro + 1] = fi.y;
            s.u.b2.K_nz[ro + 2] = fi.z;
            float3 ni_loc = q4_rot_inv(Q0, ni);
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
            g1_apply_inertia(s.u.b2.J[0], wi, vi, ni, fi);
            int ro = (int)d_g1_model.row_off[lane];
            if (lane >= 0) s.u.b2.K_nz[ro + 0] = fi.x;
            if (lane >= 1) s.u.b2.K_nz[ro + 1] = fi.y;
            if (lane >= 2) s.u.b2.K_nz[ro + 2] = fi.z;
            if (lane >= 3) {
                float3 ni_loc = q4_rot_inv(Q0, ni);
                s.u.b2.K_nz[ro + 3] = ni_loc.x;
                if (lane >= 4) s.u.b2.K_nz[ro + 4] = ni_loc.y;
                if (lane >= 5) s.u.b2.K_nz[ro + 5] = ni_loc.z;
            }
            s.u.b2.K_nz[ro + lane] += d_g1_model.dof_armature[lane];
        }
        __syncwarp();

        // B2d: Add Actuators + Active Joint Limits to diagonal of K_nz (keep weights in regs for O(1) H*mu!)
        float my_act_kdiag = 0.0f;
        int   my_act_dof   = -1;
        if (lane < G1_NU) {
            bool clamped = ((act_clamp_mask >> lane) & 1u) != 0u;
            float w_act = 1.0f;
            if (clamped) {
                if (acfg.clamp_mode == 1) {
                    w_act = 0.0f;
                } else if (acfg.clamp_mode == 2 && acfg.clamp_soft > 0.0f) {
                    float f_raw = my_kp * (my_ctrl - s.q[7 + lane]) - my_ceff * s.vstar[6 + lane];
                    float over = fmaxf((fabsf(f_raw) - my_fmax) * g1_rcp_nr(my_fmax), 0.0f);
                    w_act = expf(-over * g1_rcp_nr(acfg.clamp_soft));
                } else {
                    w_act = 1.0f;
                }
            }
            if (w_act > 0.0f) {
                my_act_dof = 6 + lane;
                my_act_kdiag = w_act * (h * my_ceff);
                s.u.b2.K_nz[(int)d_g1_model.row_off[my_act_dof] + (int)d_g1_model.dof_depth_pos[my_act_dof]] += my_act_kdiag;
            }
        }
        float my_lim_D = 0.0f;
        int   my_lim_dof = -1;
        if (lane < G1_NLIM && ((lim_act_mask >> lane) & 1u) != 0u) {
            int d = 6 + lane;
            bool is_lo = ((lim_sgn_mask >> lane) & 1u) != 0u;
            float qp = s.q[7 + lane];
            float pos_err = is_lo ? (qp - d_g1_model.lim_lo[lane]) : (qp - d_g1_model.lim_hi[lane]);
            float imp, dimp;
            g1_imp_curve(lfm, pos_err, imp, dimp);
            float gamma = (1.0f - imp) * c_v_lim * g1_rcp_nr(fmaxf(imp, 1e-6f));
            my_lim_D = g1_rcp_nr(fmaxf(d_g1_model.dof_invweight0[d] * gamma, 1e-12f));
            my_lim_dof = d;
            s.u.b2.K_nz[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_lim_D;
        }
        __syncwarp();

        // Add Active Pyramidal Contacts into K_nz via 6x6 Per-Body Spatial Stiffness Reduction!
        uint32_t active_con_bmask = 0u;
        int active_max_layer = 0;
        if (n_contacts > 0) {
            uint32_t my_bmask = 0u;
            int my_ml = 0;
            for (int ci = lane; ci < n_contacts; ci += 32) {
                uint16_t meta = tp.con_meta[ci];
                if ((meta & (0xFu << 7)) != 0u) {
                    int b = d_g1_model.pts[meta & 127u].body_idx;
                    my_bmask |= (1u << (uint32_t)b);
                    int depth_b = (b == 0) ? 0 : ((int)d_g1_model.dof_depth_pos[5 + b] - 5);
                    if (depth_b > my_ml) my_ml = depth_b;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                my_bmask |= __shfl_xor_sync(G1_FULL_MASK, my_bmask, o);
                my_ml = max(my_ml, __shfl_xor_sync(G1_FULL_MASK, my_ml, o));
            }
            active_con_bmask = my_bmask;
            active_max_layer = g1_uniform_int(my_ml, 7);

            uint32_t bmask = active_con_bmask;
            while (bmask != 0u) {
                int b = __ffs((int)bmask) - 1;
                bmask &= (bmask - 1u);

                float a_xx = 0.0f, a_yy = 0.0f, a_zz = 0.0f, a_xz = 0.0f, a_yz = 0.0f;
                float3 b0 = v3_zero(), b1 = v3_zero(), b2 = v3_zero();
                float e00 = 0.0f, e11 = 0.0f, e22 = 0.0f, e01 = 0.0f, e02 = 0.0f, e12 = 0.0f;
                float4 Qb = make_float4(s.Q_rb.Q[b][0], s.Q_rb.Q[b][1], s.Q_rb.Q[b][2], s.Q_rb.Q[b][3]);
                float w0 = d_g1_model.body_invweight0[b];

                for (int ci = lane; ci < n_contacts; ci += 32) {
                    uint16_t meta = tp.con_meta[ci];
                    uint32_t fm_bits = (meta >> 7) & 0xFu;
                    if (fm_bits == 0u) continue;
                    int pt_idx = (int)(meta & 127u);
                    G1ContactPoint cp = d_g1_model.pts[pt_idx];
                    if (cp.body_idx != b) continue;

                    float3 p_rel_w = q4_rot(Qb, v3_make(cp.local_x, cp.local_y, cp.local_z));
                    float pos_err = s.X[b][2] + p_rel_w.z - cp.radius;
                    float3 r_c = v3_make(p_rel_w.x, p_rel_w.y, p_rel_w.z - cp.radius);
                    float imp, dimp;
                    g1_imp_curve(cfm, pos_err, imp, dimp);
                    float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                    float mu = adj_get_mu(pt_idx, mu_robot, mu_floor, floor_prio);
                    float De = 0.5f * g1_rcp_nr(fmaxf(w0 * (1.0f + mu * mu) * gamma, 1e-12f));

                    float a0 = (fm_bits & 1u) ? 1.0f : 0.0f;
                    float a1 = (fm_bits & 2u) ? 1.0f : 0.0f;
                    float a2 = (fm_bits & 4u) ? 1.0f : 0.0f;
                    float a3 = (fm_bits & 8u) ? 1.0f : 0.0f;

                    float cxx = De * mu * mu * (a2 + a3);
                    float cyy = De * mu * mu * (a0 + a1);
                    float czz = De * (a0 + a1 + a2 + a3);
                    float cyz = De * mu * (a0 - a1);
                    float cxz = -De * mu * (a2 - a3);

                    a_xx += cxx; a_yy += cyy; a_zz += czz; a_xz += cxz; a_yz += cyz;
                    float3 cb0 = v3_make(cxz * r_c.y, -cyy * r_c.z + cyz * r_c.y, -cyz * r_c.z + czz * r_c.y);
                    float3 cb1 = v3_make(cxx * r_c.z - cxz * r_c.x, -cyz * r_c.x, cxz * r_c.z - czz * r_c.x);
                    float3 cb2 = v3_make(-cxx * r_c.y, cyy * r_c.x, -cxz * r_c.y + cyz * r_c.x);
                    b0 = v3_add(b0, cb0); b1 = v3_add(b1, cb1); b2 = v3_add(b2, cb2);
                    e00 += -r_c.z * cb0.y + r_c.y * cb0.z;
                    e11 +=  r_c.z * cb1.x - r_c.x * cb1.z;
                    e22 += -r_c.y * cb2.x + r_c.x * cb2.y;
                    e01 += -r_c.z * cb1.y + r_c.y * cb1.z;
                    e02 += -r_c.z * cb2.y + r_c.y * cb2.z;
                    e12 +=  r_c.z * cb2.x - r_c.x * cb2.z;
                }
                a_xx = g1_warp_sum(a_xx); a_yy = g1_warp_sum(a_yy); a_zz = g1_warp_sum(a_zz);
                a_xz = g1_warp_sum(a_xz); a_yz = g1_warp_sum(a_yz);
                b0.x = g1_warp_sum(b0.x); b0.y = g1_warp_sum(b0.y); b0.z = g1_warp_sum(b0.z);
                b1.x = g1_warp_sum(b1.x); b1.y = g1_warp_sum(b1.y); b1.z = g1_warp_sum(b1.z);
                b2.x = g1_warp_sum(b2.x); b2.y = g1_warp_sum(b2.y); b2.z = g1_warp_sum(b2.z);
                e00 = g1_warp_sum(e00); e11 = g1_warp_sum(e11); e22 = g1_warp_sum(e22);
                e01 = g1_warp_sum(e01); e02 = g1_warp_sum(e02); e12 = g1_warp_sum(e12);

                g1_project_body_stiffness_to_K(
                    d_g1_model, b, s.X, s.z,
                    a_xx, a_yy, a_zz, a_xz, a_yz,
                    b0, b1, b2, e00, e11, e22, e01, e02, e12,
                    s.u.b2.K_nz, lane
                );
            }
        }

        // B2e: Exact SPD Equilibrated Tree-Packed Cholesky Solve: K * mu = s.vbar -> s.mu!
        for (int i = lane; i < G1_NV; i += 32) s.mu[i] = s.vbar[i];
        __syncwarp();
        g1_tree_chol_solve(d_g1_model, s.u.b2.K_nz, s.mu, s.u.b2.scale, lane);

        // B2f: O(1) exact H * mu stored in s.vbar (= vbar - (act + lim + con) * mu)!
        if (my_act_dof >= 0) s.vbar[my_act_dof] -= my_act_kdiag * s.mu[my_act_dof];
        __syncwarp();
        if (my_lim_dof >= 0) s.vbar[my_lim_dof] -= my_lim_D * s.mu[my_lim_dof];
        __syncwarp();

        // ====================================================================
        // TRANSITION UNION: s.u.b2 -> s.u.b4 (J, K_nz, scale are now DEAD!)
        // ====================================================================
        for (int i = lane; i < G1_NV; i += 32) s.u.b4.Pq[i] = 0.0f;
        if (lane < G1_NB) {
            s.u.b4.fb[lane][0] = 0.0f; s.u.b4.fb[lane][1] = 0.0f; s.u.b4.fb[lane][2] = 0.0f;
            s.u.b4.tb[lane][0] = 0.0f; s.u.b4.tb[lane][1] = 0.0f; s.u.b4.tb[lane][2] = 0.0f;
        }

        // B4a: Down-sweep twist of mu -> (Wl, Vl) for world-frame RNE-VJP & parallel B3b!
        g1_body_twist_down(d_g1_model, s.X, s.z, Q0, s.mu, s.u.b4.Wl, s.u.b4.Vl, lane);

        // B3a: Active Joint Limit VJPs (exact zero d(invweight0)/dq; Pv folded directly into -s.vbar!)
        if (lane < G1_NLIM && ((lim_act_mask >> lane) & 1u) != 0u) {
            int d = 6 + lane;
            bool is_lo = ((lim_sgn_mask >> lane) & 1u) != 0u;
            float qp = s.q[7 + lane];
            float pos_err = is_lo ? (qp - d_g1_model.lim_lo[lane]) : (qp - d_g1_model.lim_hi[lane]);
            float imp, dimp;
            g1_imp_curve(lfm, pos_err, imp, dimp);
            float bu = fmaf(c_v_lim, s.v[d], -c_p_lim * imp * pos_err);
            float lam_r = my_lim_D * (bu - s.vstar[d]);
            float dbias_de = -c_p_lim * (imp + pos_err * dimp);
            float dD_over_D = dimp * g1_rcp_nr(fmaxf(imp * (1.0f - imp), 1e-12f));
            float dlam_de = my_lim_D * dbias_de + dD_over_D * lam_r;
            float dlam_dv = my_lim_D * c_v_lim;
            float mu_d = s.mu[d];
            s.u.b4.Pq[d] -= mu_d * dlam_de;
            s.vbar[d]    += mu_d * dlam_dv;
        }
        __syncwarp();

        // B3b: Per-Body Parallel 72-Point Pyramidal Contact VJP (runs BEFORE B4b using bW=V0, bAL=Ws, bWl=Vs as scratch!)
        // Collapses 36 serial foot contacts (540 reductions + 36 syncs) into ONLY 2 parallel body projections!
        if (active_con_bmask != 0u) {
            float (*V0_tmp)[3] = s.u.b4.bW;
            float (*Ws_tmp)[3] = s.u.b4.bAL;
            float (*Vs_tmp)[3] = s.u.b4.bWl;

            // Compute V0 (linear vel at v_in, reusing already-computed s.W!) up to active_max_layer
            if (lane == 0) {
                V0_tmp[0][0] = s.v[0]; V0_tmp[0][1] = s.v[1]; V0_tmp[0][2] = s.v[2];
            }
            __syncwarp();
            for (int layer = 1; layer <= active_max_layer; ++layer) {
                int start = d_g1_model.layer_offsets[layer];
                int end   = d_g1_model.layer_offsets[layer + 1];
                int idx   = start + lane;
                if (idx < end) {
                    int b = d_g1_model.layer_bodies[idx];
                    int P = d_g1_model.parent[b];
                    float3 Vp = v3_make(V0_tmp[P][0], V0_tmp[P][1], V0_tmp[P][2]);
                    float3 Wp = v3_make(s.W[P][0], s.W[P][1], s.W[P][2]);
                    float3 r  = v3_make(s.X[b][0] - s.X[P][0], s.X[b][1] - s.X[P][1], s.X[b][2] - s.X[P][2]);
                    float3 Vb = v3_add(Vp, v3_cross(Wp, r));
                    V0_tmp[b][0] = Vb.x; V0_tmp[b][1] = Vb.y; V0_tmp[b][2] = Vb.z;
                }
                __syncwarp();
            }
            // Compute (Ws, Vs) at v_star up to active_max_layer
            g1_body_twist_down_layers(d_g1_model, s.X, s.z, Q0, s.vstar, Ws_tmp, Vs_tmp, active_max_layer, G1_NB, lane);

            const float3 Wl0 = v3_make(s.u.b4.Wl[0][0], s.u.b4.Wl[0][1], s.u.b4.Wl[0][2]);
            const float3 dW0 = v3_sub(
                v3_make(Ws_tmp[0][0], Ws_tmp[0][1], Ws_tmp[0][2]),
                v3_scale(v3_make(s.W[0][0], s.W[0][1], s.W[0][2]), c_v_con)
            );
            const float3 X0 = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
            const float one_m_cv = 1.0f - c_v_con;

            uint32_t bmask = active_con_bmask;
            while (bmask != 0u) {
                int b = __ffs((int)bmask) - 1;
                bmask &= (bmask - 1u);

                float4 Qb   = make_float4(s.Q_rb.Q[b][0], s.Q_rb.Q[b][1], s.Q_rb.Q[b][2], s.Q_rb.Q[b][3]);
                float3 Xb   = v3_make(s.X[b][0], s.X[b][1], s.X[b][2]);
                float  w0_b = d_g1_model.body_invweight0[b];
                float3 W0_b = v3_make(s.W[b][0], s.W[b][1], s.W[b][2]);
                float3 V0_b = v3_make(V0_tmp[b][0], V0_tmp[b][1], V0_tmp[b][2]);
                float3 Ws_b = v3_make(Ws_tmp[b][0], Ws_tmp[b][1], Ws_tmp[b][2]);
                float3 Vs_b = v3_make(Vs_tmp[b][0], Vs_tmp[b][1], Vs_tmp[b][2]);
                float3 Wl_b = v3_make(s.u.b4.Wl[b][0], s.u.b4.Wl[b][1], s.u.b4.Wl[b][2]);
                float3 Vl_b = v3_make(s.u.b4.Vl[b][0], s.u.b4.Vl[b][1], s.u.b4.Vl[b][2]);
                float3 dW_b = v3_sub(Ws_b, v3_scale(W0_b, c_v_con));

                float3 Fb_beta = v3_zero(), Nb_beta = v3_zero();
                float3 WL_sum  = v3_zero(), TL_sum  = v3_zero();
                float3 WB_sum  = v3_zero(), TB_sum  = v3_zero();
                float3 fb_b_acc = v3_zero(), tb_b_acc = v3_zero();

                for (int ci = lane; ci < n_contacts; ci += 32) {
                    uint16_t meta = tp.con_meta[ci];
                    uint32_t fm_bits = (meta >> 7) & 0xFu;
                    if (fm_bits == 0u) continue;
                    int pt_idx = (int)(meta & 127u);
                    G1ContactPoint cp = d_g1_model.pts[pt_idx];
                    if (cp.body_idx != b) continue;

                    float3 p_rel_w = q4_rot(Qb, v3_make(cp.local_x, cp.local_y, cp.local_z));
                    float3 r_c     = v3_make(p_rel_w.x, p_rel_w.y, p_rel_w.z - cp.radius);
                    float  pos_err = Xb.z + p_rel_w.z - cp.radius;

                    float3 v0_pt  = v3_add(V0_b, v3_cross(W0_b, r_c));
                    float3 vs_pt  = v3_add(Vs_b, v3_cross(Ws_b, r_c));
                    float3 vmu_pt = v3_add(Vl_b, v3_cross(Wl_b, r_c));

                    float vn0 = v0_pt.z,  vt00 = v0_pt.y,  vt10 = -v0_pt.x;
                    float vns = vs_pt.z,  vt0s = vs_pt.y,  vt1s = -vs_pt.x;
                    float mun = vmu_pt.z, mut0 = vmu_pt.y, mut1 = -vmu_pt.x;

                    float imp, dimp;
                    g1_imp_curve(cfm, pos_err, imp, dimp);
                    float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                    float mu    = adj_get_mu(pt_idx, mu_robot, mu_floor, floor_prio);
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
                    Fb_beta = v3_add(Fb_beta, F_beta);
                    Nb_beta = v3_add(Nb_beta, v3_cross(r_c, F_beta));

                    float imp_scale = 1.0f;
                    if (acfg.impulse_clip > 0.0f && lam_n > acfg.impulse_clip) {
                        imp_scale = acfg.impulse_clip * g1_rcp_nr(lam_n);
                    }
                    float3 W_lam  = v3_scale(v3_make(-lam_t1, lam_t0, lam_n), imp_scale);
                    float3 W_beta = v3_scale(F_beta, imp_scale);
                    WL_sum = v3_add(WL_sum, W_lam);
                    TL_sum = v3_add(TL_sum, v3_cross(r_c, W_lam));
                    WB_sum = v3_add(WB_sum, W_beta);
                    TB_sum = v3_add(TB_sum, v3_cross(r_c, W_beta));

                    // Closed-form contact-point geometric gradient (ZERO warp reductions!)
                    float dbias_de   = -c_p_con * (imp + pos_err * dimp);
                    float dD_over_D  = dimp * g1_rcp_nr(fmaxf(imp * (1.0f - imp), 1e-12f));
                    float mu_dot_lam = mun * lam_n + mut0 * lam_t0 + mut1 * lam_t1;
                    float e_bar      = -imp_scale * (beta_n * dbias_de + dD_over_D * mu_dot_lam);
                    float3 pbar      = v3_sub(v3_cross(Wl_b, W_lam), v3_cross(dW_b, W_beta));
                    float3 p_end_bar = v3_make(pbar.x, pbar.y, pbar.z + e_bar);
                    fb_b_acc = v3_add(fb_b_acc, p_end_bar);
                    tb_b_acc = v3_add(tb_b_acc, v3_cross(p_rel_w, p_end_bar));
                }

                // Reduce per-body wrenches ONCE across the warp!
                Fb_beta.x = g1_warp_sum(Fb_beta.x); Fb_beta.y = g1_warp_sum(Fb_beta.y); Fb_beta.z = g1_warp_sum(Fb_beta.z);
                Nb_beta.x = g1_warp_sum(Nb_beta.x); Nb_beta.y = g1_warp_sum(Nb_beta.y); Nb_beta.z = g1_warp_sum(Nb_beta.z);
                WL_sum.x  = g1_warp_sum(WL_sum.x);  WL_sum.y  = g1_warp_sum(WL_sum.y);  WL_sum.z  = g1_warp_sum(WL_sum.z);
                TL_sum.x  = g1_warp_sum(TL_sum.x);  TL_sum.y  = g1_warp_sum(TL_sum.y);  TL_sum.z  = g1_warp_sum(TL_sum.z);
                if (acfg.impulse_clip > 0.0f) {
                    WB_sum.x = g1_warp_sum(WB_sum.x); WB_sum.y = g1_warp_sum(WB_sum.y); WB_sum.z = g1_warp_sum(WB_sum.z);
                    TB_sum.x = g1_warp_sum(TB_sum.x); TB_sum.y = g1_warp_sum(TB_sum.y); TB_sum.z = g1_warp_sum(TB_sum.z);
                } else {
                    WB_sum = Fb_beta;
                    TB_sum = Nb_beta;
                }
                fb_b_acc.x = g1_warp_sum(fb_b_acc.x); fb_b_acc.y = g1_warp_sum(fb_b_acc.y); fb_b_acc.z = g1_warp_sum(fb_b_acc.z);
                tb_b_acc.x = g1_warp_sum(tb_b_acc.x); tb_b_acc.y = g1_warp_sum(tb_b_acc.y); tb_b_acc.z = g1_warp_sum(tb_b_acc.z);

                // Single parallel ancestor pass (100% race-free: lane 0 owns bd=0, lane 6..nnz-1 own distinct bd>=1!)
                int nnz = d_g1_model.body_anc_nnz[b];
                if (lane < nnz) {
                    int d = (int)d_g1_model.body_anc_dofs[b * 16 + lane];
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
                            float dsv = fmaf(-c_v_con, s.v[d], s.vstar[d]);
                            float3 G_F = v3_fma(WB_sum, dsv, v3_scale(WL_sum, -mud));
                            float3 G_T = v3_fma(TB_sum, dsv, v3_scale(TL_sum, -mud));
                            float3 fb_d = v3_cross(zd, G_F);
                            float3 tb_d = v3_cross(zd, v3_add(v3_cross(rb, G_F), G_T));
                            if (bd == b) {
                                fb_d = v3_add(fb_d, fb_b_acc);
                                tb_d = v3_add(tb_d, tb_b_acc);
                            }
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
                    if (b == 0) {
                        pel_fb = v3_add(pel_fb, fb_b_acc);
                        pel_tb = v3_add(pel_tb, tb_b_acc);
                    }
                    s.u.b4.fb[0][0] += pel_fb.x; s.u.b4.fb[0][1] += pel_fb.y; s.u.b4.fb[0][2] += pel_fb.z;
                    s.u.b4.tb[0][0] += pel_tb.x; s.u.b4.tb[0][1] += pel_tb.y; s.u.b4.tb[0][2] += pel_tb.z;
                }
                __syncwarp();
            }
        }

        // B4b: Single-channel body_local_vjp for h * mu^T * RNE(q, v, a_eff, g)
        // (Overwrites A_bA in-place with bA, overwrites bW/bAL/bWl, and adds tau into tb!)
        if (lane < G1_NB) {
            float m = d_g1_model.mass[lane];
            G1Float4 cl = d_g1_model.com_local[lane];
            float3 com_b = v3_add(v3_make(cl.x, cl.y, cl.z), com_off_reg);
            G1Float4 dI = d_g1_model.diag_inertia[lane];
            G1Float4 iq = d_g1_model.iquat[lane];
            float3 diag_I = v3_make(dI.x, dI.y, dI.z);
            float4 Qb = make_float4(s.Q_rb.Q[lane][0], s.Q_rb.Q[lane][1], s.Q_rb.Q[lane][2], s.Q_rb.Q[lane][3]);
            float4 qi = q4_mul(Qb, make_float4(iq.x, iq.y, iq.z, iq.w));

            auto apply_Iw = [&](float3 vec) -> float3 {
                float3 loc = q4_rot_inv(qi, vec);
                return q4_rot(qi, v3_make(loc.x * diag_I.x, loc.y * diag_I.y, loc.z * diag_I.z));
            };

            float3 c   = q4_rot(Qb, com_b);
            float3 W   = v3_make(s.W[lane][0],    s.W[lane][1],    s.W[lane][2]);
            float3 AL  = v3_make(s.AL[lane][0],   s.AL[lane][1],   s.AL[lane][2]);
            float3 A   = v3_make(s.A_bA[lane][0], s.A_bA[lane][1], s.A_bA[lane][2]);
            float3 Wl  = v3_scale(v3_make(s.u.b4.Wl[lane][0], s.u.b4.Wl[lane][1], s.u.b4.Wl[lane][2]), h);
            float3 Vl  = v3_scale(v3_make(s.u.b4.Vl[lane][0], s.u.b4.Vl[lane][1], s.u.b4.Vl[lane][2]), h);

            float3 IW  = apply_Iw(W);
            float3 IL  = apply_Iw(AL);
            float3 IWl = apply_Iw(Wl);
            float3 Xw  = v3_cross(Wl, W);
            float3 IXw = apply_Iw(Xw);

            float3 wc  = v3_cross(W, c);
            float3 wwc = v3_cross(W, wc);
            float3 F1  = v3_scale(v3_add(v3_add(A, v3_cross(AL, c)), wwc), m);
            float3 N1  = v3_add(v3_add(IL, v3_cross(W, IW)), v3_cross(c, F1));

            float3 bVl = v3_scale(F1, h);
            float3 bWl = v3_scale(N1, h);
            float3 g   = v3_scale(v3_add(Vl, v3_cross(Wl, c)), m);
            float3 bAL = v3_add(v3_cross(c, g), IWl);
            float3 gw  = v3_cross(g, W);
            float3 bW  = v3_add(v3_add(v3_cross(wc, g), v3_cross(c, gw)), v3_add(v3_cross(IW, Wl), IXw));

            float3 cb  = v3_add(v3_add(v3_cross(F1, Wl), v3_cross(g, AL)), v3_cross(gw, W));
            float3 tau = v3_add(
                v3_add(v3_sub(v3_cross(IL, Wl), v3_cross(AL, IWl)), v3_sub(v3_cross(IW, Xw), v3_cross(W, IXw))),
                v3_cross(c, cb)
            );

            s.u.b4.bVl[lane][0] = bVl.x; s.u.b4.bVl[lane][1] = bVl.y; s.u.b4.bVl[lane][2] = bVl.z;
            s.u.b4.bWl[lane][0] = bWl.x; s.u.b4.bWl[lane][1] = bWl.y; s.u.b4.bWl[lane][2] = bWl.z;
            s.A_bA[lane][0]     = g.x;   s.A_bA[lane][1]     = g.y;   s.A_bA[lane][2]     = g.z;
            s.u.b4.bAL[lane][0] = bAL.x; s.u.b4.bAL[lane][1] = bAL.y; s.u.b4.bAL[lane][2] = bAL.z;
            s.u.b4.bW[lane][0]  = bW.x;  s.u.b4.bW[lane][1]  = bW.y;  s.u.b4.bW[lane][2]  = bW.z;
            s.u.b4.tb[lane][0] += tau.x; s.u.b4.tb[lane][1] += tau.y; s.u.b4.tb[lane][2] += tau.z;
        }
        __syncwarp();
        // <--- s.Q_rb.Q is now DEAD! Safe to write s.Q_rb.rb during B4c!

        // B4c: Leaf-to-root VJP sweep (layers 10 down to 0)
        for (int layer = num_layers - 1; layer >= 0; --layer) {
            int start = d_g1_model.layer_offsets[layer];
            int end   = d_g1_model.layer_offsets[layer + 1];
            int idx   = start + lane;
            if (idx < end) {
                int b = d_g1_model.layer_bodies[idx];
                float3 bW  = v3_make(s.u.b4.bW[b][0],  s.u.b4.bW[b][1],  s.u.b4.bW[b][2]);
                float3 bAL = v3_make(s.u.b4.bAL[b][0], s.u.b4.bAL[b][1], s.u.b4.bAL[b][2]);
                float3 bA  = v3_make(s.A_bA[b][0],     s.A_bA[b][1],     s.A_bA[b][2]);
                float3 bWl = v3_make(s.u.b4.bWl[b][0], s.u.b4.bWl[b][1], s.u.b4.bWl[b][2]);
                float3 bVl = v3_make(s.u.b4.bVl[b][0], s.u.b4.bVl[b][1], s.u.b4.bVl[b][2]);
                float3 F   = v3_make(s.u.b4.fb[b][0],  s.u.b4.fb[b][1],  s.u.b4.fb[b][2]);
                float3 N   = v3_make(s.u.b4.tb[b][0],  s.u.b4.tb[b][1],  s.u.b4.tb[b][2]);

                float3 Wb = v3_make(s.W[b][0], s.W[b][1], s.W[b][2]);
                float3 Xb = v3_make(s.X[b][0], s.X[b][1], s.X[b][2]);
                int cs = d_g1_model.child_start[b];
                int cc = d_g1_model.child_count[b];
                for (int k = 0; k < cc; ++k) {
                    int ch = d_g1_model.children[cs + k];
                    float3 r   = v3_sub(v3_make(s.X[ch][0], s.X[ch][1], s.X[ch][2]), Xb);
                    float3 cW  = v3_make(s.u.b4.bW[ch][0],  s.u.b4.bW[ch][1],  s.u.b4.bW[ch][2]);
                    float3 cAL = v3_make(s.u.b4.bAL[ch][0], s.u.b4.bAL[ch][1], s.u.b4.bAL[ch][2]);
                    float3 cA  = v3_make(s.A_bA[ch][0],     s.A_bA[ch][1],     s.A_bA[ch][2]);
                    float3 cWl = v3_make(s.u.b4.bWl[ch][0], s.u.b4.bWl[ch][1], s.u.b4.bWl[ch][2]);
                    float3 cVl = v3_make(s.u.b4.bVl[ch][0], s.u.b4.bVl[ch][1], s.u.b4.bVl[ch][2]);
                    float3 zv  = v3_scale(v3_make(s.z[2 + ch][0], s.z[2 + ch][1], s.z[2 + ch][2]), s.v[5 + ch]);

                    bW  = v3_add(bW, v3_add(v3_add(cW, v3_cross(zv, cAL)), v3_add(v3_cross(v3_cross(Wb, r), cA), v3_cross(r, v3_cross(cA, Wb)))));
                    bAL = v3_add(bAL, v3_add(cAL, v3_cross(r, cA)));
                    bA  = v3_add(bA, cA);
                    bWl = v3_add(bWl, v3_add(cWl, v3_cross(r, cVl)));
                    bVl = v3_add(bVl, cVl);
                    float3 cF = v3_make(s.u.b4.fb[ch][0], s.u.b4.fb[ch][1], s.u.b4.fb[ch][2]);
                    float3 cN = v3_make(s.u.b4.tb[ch][0], s.u.b4.tb[ch][1], s.u.b4.tb[ch][2]);
                    float3 cR = v3_make(s.Q_rb.rb[ch][0], s.Q_rb.rb[ch][1], s.Q_rb.rb[ch][2]);
                    F   = v3_add(F, v3_sub(cF, cR));
                    N   = v3_add(N, v3_add(cN, v3_cross(r, cF)));
                }

                if (b >= 1) {
                    int P = d_g1_model.parent[b];
                    int v0 = 5 + b;
                    float3 z   = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
                    float3 Wp  = v3_make(s.W[P][0],  s.W[P][1],  s.W[P][2]);
                    float3 ALp = v3_make(s.AL[P][0], s.AL[P][1], s.AL[P][2]);
                    float3 Wlp = v3_make(s.u.b4.Wl[P][0], s.u.b4.Wl[P][1], s.u.b4.Wl[P][2]);
                    float qd   = s.v[v0];
                    float aeff_v0 = (s.vstar[v0] - qd) * inv_h;
                    s.vbar[v0] -= (v3_dot(z, bW) + v3_dot(bAL, v3_cross(Wp, z)));
                    float3 zb = v3_add(
                        v3_add(v3_scale(v3_add(bW, v3_cross(bAL, Wp)), qd), v3_scale(bAL, aeff_v0)),
                        v3_scale(bWl, s.mu[v0])
                    );
                    float3 rb = v3_add(
                        v3_add(v3_cross(bA, ALp), v3_cross(v3_cross(bA, Wp), Wp)),
                        v3_cross(bVl, Wlp)
                    );
                    N = v3_add(N, v3_cross(z, zb));
                    F = v3_add(F, rb);
                    s.Q_rb.rb[b][0] = rb.x; s.Q_rb.rb[b][1] = rb.y; s.Q_rb.rb[b][2] = rb.z;
                    s.u.b4.Pq[v0] += v3_dot(z, N);
                } else {
                    float3 gw = q4_rot_inv(Q0, bW);
                    s.vbar[3] -= gw.x; s.vbar[4] -= gw.y; s.vbar[5] -= gw.z;
                    N = v3_add(N, v3_add(v3_add(
                        v3_cross(Wb, bW),
                        v3_cross(v3_make(s.AL[0][0], s.AL[0][1], s.AL[0][2]), bAL)),
                        v3_cross(v3_make(s.u.b4.Wl[0][0], s.u.b4.Wl[0][1], s.u.b4.Wl[0][2]), bWl)
                    ));
                    float3 tau_loc = q4_rot_inv(Q0, N);
                    s.u.b4.Pq[0] += F.x; s.u.b4.Pq[1] += F.y; s.u.b4.Pq[2] += F.z;
                    s.u.b4.Pq[3] += tau_loc.x; s.u.b4.Pq[4] += tau_loc.y; s.u.b4.Pq[5] += tau_loc.z;
                }

                s.u.b4.bW[b][0]  = bW.x;  s.u.b4.bW[b][1]  = bW.y;  s.u.b4.bW[b][2]  = bW.z;
                s.u.b4.bAL[b][0] = bAL.x; s.u.b4.bAL[b][1] = bAL.y; s.u.b4.bAL[b][2] = bAL.z;
                s.A_bA[b][0]     = bA.x;  s.A_bA[b][1]     = bA.y;  s.A_bA[b][2]     = bA.z;
                s.u.b4.bWl[b][0] = bWl.x; s.u.b4.bWl[b][1] = bWl.y; s.u.b4.bWl[b][2] = bWl.z;
                s.u.b4.bVl[b][0] = bVl.x; s.u.b4.bVl[b][1] = bVl.y; s.u.b4.bVl[b][2] = bVl.z;
                s.u.b4.fb[b][0]  = F.x;   s.u.b4.fb[b][1]  = F.y;   s.u.b4.fb[b][2]  = F.z;
                s.u.b4.tb[b][0]  = N.x;   s.u.b4.tb[b][1]  = N.y;   s.u.b4.tb[b][2]  = N.z;
            }
            __syncwarp();
        }

        // B5: Actuator gradients + Compose substep input cotangents (s.qbar, s.vbar already final!)
        if (lane < G1_NU) {
            bool clamped = ((act_clamp_mask >> lane) & 1u) != 0u;
            float w_act = 1.0f;
            if (clamped) {
                if (acfg.clamp_mode == 2 && acfg.clamp_soft > 0.0f) {
                    float f_raw = my_kp * (my_ctrl - s.q[7 + lane]) - my_ceff * s.vstar[6 + lane];
                    float over = fmaxf((fabsf(f_raw) - my_fmax) * g1_rcp_nr(my_fmax), 0.0f);
                    w_act = expf(-over * g1_rcp_nr(acfg.clamp_soft));
                } else {
                    w_act = 0.0f;
                }
            }
            float kl = h * my_kp * (w_act * s.mu[6 + lane]);
            my_ubar += kl;
            s.u.b4.Pq[6 + lane] += kl;
        }
        __syncwarp();

        for (int i = lane; i < G1_NV; i += 32) {
            if (i < 3) s.qbar[i] -= s.u.b4.Pq[i];
            else if (i >= 6) s.qbar[i + 1] -= s.u.b4.Pq[i];
        }
        if (lane == 0) {
            float4 q_raw = make_float4(s.q[3], s.q[4], s.q[5], s.q[6]);
            float inv_n = g1_rsqrt_nr(fmaxf(q_raw.x*q_raw.x + q_raw.y*q_raw.y + q_raw.z*q_raw.z + q_raw.w*q_raw.w, 1e-24f));
            float4 g_loc = make_float4(s.u.b4.Pq[3], s.u.b4.Pq[4], s.u.b4.Pq[5], 0.0f);
            float4 dq_pel = q4_mul(Q0, g_loc);
            float sc = 2.0f * inv_n;
            s.qbar[3] -= sc * dq_pel.x;
            s.qbar[4] -= sc * dq_pel.y;
            s.qbar[5] -= sc * dq_pel.z;
            s.qbar[6] -= sc * dq_pel.w;
        }
        __syncwarp();
    } // end reverse substeps

    // Per-control-step grad_decay + bit-level IEEE non-finite guard
    float gd = acfg.grad_decay;
    float q0 = s.qbar[lane] * gd;
    float q1 = (lane + 32 < G1_NQ) ? (s.qbar[lane + 32] * gd) : 0.0f;
    float v0 = s.vbar[lane] * gd;
    float v1 = (lane < 3) ? (s.vbar[lane + 32] * gd) : 0.0f;
    float u0 = (lane < G1_NU) ? my_ubar : 0.0f;

    bool is_bad_lane = any_failed
        || g1_is_nonfinite(q0)
        || (lane + 32 < G1_NQ && g1_is_nonfinite(q1))
        || g1_is_nonfinite(v0)
        || (lane < 3 && g1_is_nonfinite(v1))
        || (lane < G1_NU && g1_is_nonfinite(u0));

    bool is_bad = __any_sync(G1_FULL_MASK, is_bad_lane);
    if (is_bad) {
        q0 = q1 = v0 = v1 = u0 = 0.0f;
        if (adj_failed_buf && lane == 0) adj_failed_buf[world] = 1;
    } else {
        if (adj_failed_buf && lane == 0) adj_failed_buf[world] = 0;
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
            float4 Qp = make_float4(s_Q[warp_in_blk][P][0], s_Q[warp_in_blk][P][1], s_Q[warp_in_blk][P][2], s_Q[warp_in_blk][P][3]);
            float3 Xp = v3_make(s_X[warp_in_blk][P][0], s_X[warp_in_blk][P][1], s_X[warp_in_blk][P][2]);
            float3 Wp = v3_make(s_W[warp_in_blk][P][0], s_W[warp_in_blk][P][1], s_W[warp_in_blk][P][2]);
            G1Float4 p2jq = d_g1_model.p2j_quat[b];
            G1Float4 p2jp = d_g1_model.p2j_pos[b];
            int ax = d_g1_model.axis_id[b];
            float4 Qb = q4_mul_cardinal(q4_mul(Qp, make_float4(p2jq.x, p2jq.y, p2jq.z, p2jq.w)), ax, sb, cb);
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

    if (lane < G1_NB) s_M[warp_in_blk][lane] = d_g1_model.mass[lane];
    __syncwarp();
    for (int layer = num_layers - 2; layer >= 0; --layer) {
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        if (idx < end) {
            int b = d_g1_model.layer_bodies[idx];
            int cs = d_g1_model.child_start[b], cc = d_g1_model.child_count[b];
            float ms = s_M[warp_in_blk][b];
            for (int k = 0; k < cc; ++k) ms += s_M[warp_in_blk][d_g1_model.children[cs + k]];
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
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        if (idx < end) {
            int b = d_g1_model.layer_bodies[idx];
            int P = d_g1_model.parent[b];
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
        float m = d_g1_model.mass[lane];
        G1Float4 cl = d_g1_model.com_local[lane];
        float3 com_b = v3_make(cl.x, cl.y, cl.z);
        if (lane == d_g1_model.torso_body_idx && com_off_buf != nullptr) {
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
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        if (idx < end) {
            int b = d_g1_model.layer_bodies[idx];
            float3 bW = v3_make(s_bW[warp_in_blk][b][0], s_bW[warp_in_blk][b][1], s_bW[warp_in_blk][b][2]);
            float3 bV = v3_make(s_bV[warp_in_blk][b][0], s_bV[warp_in_blk][b][1], s_bV[warp_in_blk][b][2]);
            float3 F  = v3_make(s_F[warp_in_blk][b][0],  s_F[warp_in_blk][b][1],  s_F[warp_in_blk][b][2]);
            float3 N  = v3_make(s_N[warp_in_blk][b][0],  s_N[warp_in_blk][b][1],  s_N[warp_in_blk][b][2]);
            float3 Xb = v3_make(s_X[warp_in_blk][b][0],  s_X[warp_in_blk][b][1],  s_X[warp_in_blk][b][2]);
            float3 Wb = v3_make(s_W[warp_in_blk][b][0],  s_W[warp_in_blk][b][1],  s_W[warp_in_blk][b][2]);

            int cs = d_g1_model.child_start[b], cc = d_g1_model.child_count[b];
            for (int k = 0; k < cc; ++k) {
                int ch = d_g1_model.children[cs + k];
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

} // anonymous namespace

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
    if (acfg->num_worlds <= 0) return 0;
    if (wpb_mode == 1) {
        constexpr int WPB = 1;
        static bool configured = false;
        size_t smem = sizeof(AdjSmem) * WPB;
        if (!configured) {
            cudaFuncSetAttribute(k_g1_adjoint_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        int grid = (acfg->num_worlds + WPB - 1) / WPB;
        k_g1_adjoint_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *acfg, tape_buf, ctrl_buf, mu_robot_buf, com_off_buf,
            gq_out_buf, gv_out_buf, gq_in_buf, gv_in_buf, gctrl_out_buf, adj_failed_buf
        );
    } else if (wpb_mode == 4) {
        constexpr int WPB = 4;
        static bool configured = false;
        size_t smem = sizeof(AdjSmem) * WPB;
        if (!configured) {
            cudaFuncSetAttribute(k_g1_adjoint_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        int grid = (acfg->num_worlds + WPB - 1) / WPB;
        k_g1_adjoint_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *acfg, tape_buf, ctrl_buf, mu_robot_buf, com_off_buf,
            gq_out_buf, gv_out_buf, gq_in_buf, gv_in_buf, gctrl_out_buf, adj_failed_buf
        );
    } else {
        constexpr int WPB = 2;
        static bool configured = false;
        size_t smem = sizeof(AdjSmem) * WPB;
        if (!configured) {
            cudaFuncSetAttribute(k_g1_adjoint_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        int grid = (acfg->num_worlds + WPB - 1) / WPB;
        k_g1_adjoint_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *acfg, tape_buf, ctrl_buf, mu_robot_buf, com_off_buf,
            gq_out_buf, gv_out_buf, gq_in_buf, gv_in_buf, gctrl_out_buf, adj_failed_buf
        );
    }
    return (int)cudaGetLastError();
}

extern "C" size_t g1_adj_smem_bytes() {
    return sizeof(AdjSmem);
}

extern "C" size_t g1_tape_bytes_per_substep() {
    return sizeof(G1SubstepTape);
}

extern "C" int g1_launch_kin_vjp(
    int32_t num_worlds,
    const float* q_buf, const float* v_buf, const float* com_off_buf,
    const float* g_xpos, const float* g_xquat_wxyz, const float* g_cvel, const float* g_subtree_com,
    float* gq_buf, float* gv_buf,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    k_g1_kin_vjp<<<grid, 32 * WPB, 0, stream>>>(
        num_worlds, q_buf, v_buf, com_off_buf,
        g_xpos, g_xquat_wxyz, g_cvel, g_subtree_com, gq_buf, gv_buf
    );
    return (int)cudaGetLastError();
}
