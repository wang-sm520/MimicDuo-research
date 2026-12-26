// G1Cuda Fused Multi-Substep Primal-Newton Forward Physics & Kinematics Kernels.
// Architecture: 1 World = 1 Warp (32 lanes), fused World-Frame FK + 72-pt Floor Narrowphase +
// World-Frame RNE/CRBA into Exact 341-NNZ Tree-Packed Lower Triangle + MotrixSim ImpedanceSpring
// Convex 4-Facet Pyramidal-Cone Primal Newton + 6x6 Per-Body Spatial Stiffness Reduction +
// Exact Scalar 1D Newton Line Search + Semi-Implicit Euler Integration — ALL across `substeps`
// inside ONE single kernel launch with ZERO global spill memory!

#include "g1_math.cuh"
#include <cstdio>

// Model constant data in L1-cached global memory (avoids __constant__ serialization on per-lane indexing!)
__device__ __align__(16) G1CudaModel d_g1_model;

extern "C" int g1_upload_model(const G1CudaModel* host_model, cudaStream_t stream) {
    cudaError_t err = cudaMemcpyToSymbolAsync(d_g1_model, host_model, sizeof(G1CudaModel), 0, cudaMemcpyHostToDevice, stream);
    return (int)err;
}

namespace {

// Compact 32-byte per-contact record in SMEM (48 contacts = 1,536 B, ZERO global spill!)
struct alignas(16) NewtonContact {
    float    rx, ry, rz;  // anchor - X[b]
    float    De;          // pyramidal facet stiffness: 0.5 / (body_invweight0[b] * (1 + mu^2) * gamma)
    float    bn0;         // c_v * vn0 - c_p * imp * pos_err
    float    bt0;         // c_v * mu * vt0_0
    float    bt1;         // c_v * mu * vt1_0
    uint32_t pt_body;     // bits 0..7 = pt_idx, bits 8..15 = body_idx
};
static_assert(sizeof(NewtonContact) == 32, "NewtonContact must be 32 bytes");

constexpr int FWD_MAX_CON = 36; // fits all 36 G1 foot points (6,240 B/warp -> 16 blocks/SM = 2 exact full waves at W=4096!)

// Phase-aliased per-world shared memory for Fused Multi-Substep Primal Newton (6,240 B/warp -> 16 blocks/SM!)
struct alignas(16) FwdNewtonSmem {
    // Persistent across substep phases (3,836 B -> 3,840 B aligned)
    float q[G1_NQ];                   // 144 B
    float v[G1_NV];                   // 140 B
    float v_cur[G1_NV];               // 140 B
    float bias[G1_NV];                // 140 B (holds h*bias, overwritten by incremental g_dyn during Newton!)
    float X[G1_NB][3];                // 360 B
    float z[32][3];                   // 384 B: [0..2]=pelvis R cols, [3..31]=hinge axes b=1..29
    float H_nz[G1_NNZ_PAD];           // 1,376 B: exact 341-nnz tree-packed CRBA mass matrix
    NewtonContact cons[FWD_MAX_CON];  // 1,152 B (36 contacts x 32 B; pt_body bit 16 = priority==1 for exact mu!)

    // Phase-aliased scratch union (max 2,400 B -> total 6,240 B!)
    union {
        // Phase 1: FK + Narrowphase + RNE + CRBA (2,400 B)
        struct {
            float Q[G1_NB][4];        // 480 B
            float F[G1_NB][3];        // 360 B (holds V0 during FK+Narrowphase, then RNE F!)
            float N[G1_NB][3];        // 360 B
            union {
                struct {
                    float W[G1_NB][3];  // 360 B
                    float AL[G1_NB][3]; // 360 B
                    float A[G1_NB][3];  // 360 B
                } kin;                  // 1,080 B
                float J[G1_NB][10];     // 1,200 B (written after kin dies!)
            } sub;
        } p1; // 2,400 B

        // Phase 2: Primal Convex Newton Solver (2,372 B <= 2,400 B!)
        struct {
            float p[G1_NV];           // 140 B (holds g during 2a-2b, then search direction p during 2d-2e!)
            union {
                // Fast layout when contacts are only on pelvis+legs (bodies 0..12, 99% of states): 2,232 B
                struct {
                    float H_upper[G1_NNZ_PAD]; // 1,376 B: pre-factored L_upper[135..340] + Schur S_lower[0..134]
                    float Wc[13][3];           // 156 B
                    float Vc[13][3];           // 156 B
                    union {
                        float K_lower[136];    // 544 B
                        struct {
                            float Wp[13][3];   // 156 B
                            float Vp[13][3];   // 156 B
                            float Hp[G1_NV];   // 140 B
                        } ls;                  // 452 B
                    } sub;
                } fast; // 2,232 B

                // General layout when upper body (bodies 13..29) has contacts/limits: 2,096 B
                struct {
                    float Wc[G1_NB][3];        // 360 B
                    float Vc[G1_NB][3];        // 360 B
                    union {
                        float K_full[G1_NNZ_PAD]; // 1,376 B
                        struct {
                            float Wp[G1_NB][3]; // 360 B
                            float Vp[G1_NB][3]; // 360 B
                            float Hp[G1_NV];    // 140 B
                        } ls;                   // 860 B
                    } sub;
                } full; // 2,096 B
            } mat;
        } p2; // 2,372 B
    } u;
};
static_assert(sizeof(FwdNewtonSmem) <= 6272, "FwdNewtonSmem must fit 16 blocks/SM on RTX 4090!");

__device__ __forceinline__ float get_contact_mu(int pt_idx, float mu_robot, float mu_floor, int floor_prio) {
    G1ContactPoint cp = d_g1_model.pts[pt_idx];
    float mu_a = (mu_robot >= 0.0f) ? mu_robot : cp.friction;
    return (cp.priority == floor_prio) ? fmaxf(mu_a, mu_floor)
         : ((cp.priority > floor_prio) ? mu_a : mu_floor);
}

// ============================================================================
// CORE FUSED MULTI-SUBSTEP PRIMAL-NEWTON FORWARD KERNEL (1 warp = 1 world)
// ============================================================================
template <int WPB>
__global__ void __launch_bounds__(32 * WPB)
k_g1_forward_t(
    G1SimConfig           cfg,
    const float* __restrict__ q_in_buf,        // [W, 36]
    const float* __restrict__ v_in_buf,        // [W, 35]
    const float* __restrict__ ctrl_buf,        // [W, 29]
    const float* __restrict__ mu_robot_buf,    // [W] or nullptr
    const float* __restrict__ com_off_buf,     // [W, 3] or nullptr
    uint8_t*     __restrict__ failed_buf,      // [W] in/out
    float*       __restrict__ q_out_buf,       // [W, 36] (may alias q_in_buf!)
    float*       __restrict__ v_out_buf,       // [W, 35] (may alias v_in_buf!)
    const float* __restrict__ ws_v_in_buf,     // [W, 35] input warm-start velocity or nullptr
    float*       __restrict__ ws_v_out_buf,    // [W, 35] output warm-start velocity (may alias ws_v_in_buf) or nullptr
    int32_t                   clear_ws,
    G1SubstepTape* __restrict__ tape_buf,      // [substeps, W] or nullptr
    int32_t*     __restrict__ iter_out_buf,    // [W] or nullptr
    // Optional debug outputs (nullptr in production!)
    float*       __restrict__ dbg_H_buf,       // [W, 35*35] or nullptr
    float*       __restrict__ dbg_bias_buf,    // [W, 35] or nullptr
    float*       __restrict__ dbg_pos_buf      // [W, 30*3] or nullptr
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = (WPB > 1) ? (threadIdx.x >> 5) : 0;
    const int world = blockIdx.x * WPB + warp_in_blk;
    if (world >= cfg.num_worlds) return;

    if (failed_buf && failed_buf[world] != 0) {
        if (cfg.record_tape && tape_buf && lane == 0) {
            for (int sub = 0; sub < cfg.substeps; ++sub) {
                tape_buf[(size_t)sub * (size_t)cfg.num_worlds + world].n_contacts_flags = (1u << 9);
            }
        }
        return;
    }

    FwdNewtonSmem& s = *(reinterpret_cast<FwdNewtonSmem*>(smem_raw) + warp_in_blk);
    const size_t q_base = (size_t)world * G1_NQ;
    const size_t v_base = (size_t)world * G1_NV;
    const size_t u_base = (size_t)world * G1_NU;

    // Load initial state (q, v), per-world DR (com_off, mu_robot), and ctrl into registers!
    s.q[lane] = q_in_buf[q_base + lane];
    if (lane + 32 < G1_NQ) s.q[lane + 32] = q_in_buf[q_base + lane + 32];
    s.v[lane] = v_in_buf[v_base + lane];
    if (lane < 3) s.v[lane + 32] = v_in_buf[v_base + lane + 32];

    float my_ctrl = (lane < G1_NU) ? ctrl_buf[u_base + lane] : 0.0f;
    if (__any_sync(G1_FULL_MASK, lane < G1_NU && g1_is_nonfinite(my_ctrl))) {
        q_out_buf[q_base + lane] = NAN;
        if (lane + 32 < G1_NQ) q_out_buf[q_base + lane + 32] = NAN;
        v_out_buf[v_base + lane] = NAN;
        if (lane < 3) v_out_buf[v_base + lane + 32] = NAN;
        if (ws_v_out_buf != nullptr) {
            ws_v_out_buf[v_base + lane] = 0.0f;
            if (lane < 3) ws_v_out_buf[v_base + lane + 32] = 0.0f;
        }
        if (lane == 0) {
            if (failed_buf) failed_buf[world] = 1;
            if (cfg.record_tape && tape_buf) {
                for (int sub = 0; sub < cfg.substeps; ++sub) {
                    tape_buf[(size_t)sub * (size_t)cfg.num_worlds + world].n_contacts_flags = (1u << 9);
                }
            }
        }
        return;
    }

    // Keep per-world DR (com_off, mu_p0, mu_p1) purely in registers (ZERO SMEM!)
    const float3 com_off_reg = (com_off_buf != nullptr && lane == d_g1_model.torso_body_idx)
        ? v3_make(com_off_buf[(size_t)world * 3 + 0], com_off_buf[(size_t)world * 3 + 1], com_off_buf[(size_t)world * 3 + 2])
        : v3_zero();
    const float mu_robot = (mu_robot_buf != nullptr) ? mu_robot_buf[world] : -1.0f;

    // Precompute constant ImpedanceSpring & actuator parameters in registers across ALL substeps!
    const float h = cfg.dt;
    float my_kp = 0.0f, my_ceff = 0.0f, my_alpha = 0.0f, my_lo = 0.0f, my_hi = 0.0f;
    if (lane < G1_NU) {
        my_kp    = d_g1_model.act_kp[lane];
        my_ceff  = fmaxf(d_g1_model.act_kv[lane] + ((cfg.use_implicit_stiffness != 0) ? (h * my_kp) : 0.0f), 1e-6f);
        my_alpha = h * my_ceff;
        my_lo    = h * d_g1_model.act_fmin[lane];
        my_hi    = h * d_g1_model.act_fmax[lane];
    }

    const G1ForceModel cfm = d_g1_model.contact_fm;
    const float c_v_con = g1_rcp_nr(1.0f + h * cfm.d * g1_rcp_nr(cfm.dmax));
    const float c_p_con = c_v_con * (h * cfm.k) * g1_rcp_nr(cfm.dmax * cfm.dmax);

    const G1ForceModel lfm = d_g1_model.limit_fm;
    const float c_v_lim = g1_rcp_nr(1.0f + h * lfm.d * g1_rcp_nr(lfm.dmax));
    const float c_p_lim = c_v_lim * (h * lfm.k) * g1_rcp_nr(lfm.dmax * lfm.dmax);

    const float3 neg_g = (cfg.enable_gravity != 0)
        ? v3_make(-d_g1_model.gravity_x, -d_g1_model.gravity_y, -d_g1_model.gravity_z)
        : v3_zero();
    const float mu_floor = cfg.floor_friction;
    const int floor_prio = d_g1_model.floor_priority;
    // Exact FP32 per-priority friction for G1:
    //   prio 0 (non-foot body geoms) -> fixed 1.0f; prio 1 (foot geoms) -> per-world mu_robot (or 0.6f default)
    const float mu_a0 = 1.0f;
    const float mu_a1 = (mu_robot >= 0.0f) ? mu_robot : 0.6f;
    const float mu_p0 = (0 == floor_prio) ? fmaxf(mu_a0, mu_floor) : ((0 > floor_prio) ? mu_a0 : mu_floor);
    const float mu_p1 = (1 == floor_prio) ? fmaxf(mu_a1, mu_floor) : ((1 > floor_prio) ? mu_a1 : mu_floor);
    const int num_layers = d_g1_model.num_layers;
    const int num_pts = d_g1_model.num_pts;
    const float tol = fmaxf(cfg.solver_tol, 1e-7f);

    bool use_ws_cur = (cfg.warm_start != 0 && ws_v_in_buf != nullptr && !clear_ws);
    if (use_ws_cur) {
        float w0 = ws_v_in_buf[v_base + lane];
        float w1 = (lane < 3) ? ws_v_in_buf[v_base + lane + 32] : 0.0f;
        bool has_nz = __any_sync(G1_FULL_MASK, (w0 != 0.0f) || (w1 != 0.0f));
        if (has_nz) {
            s.v_cur[lane] = w0;
            if (lane < 3) s.v_cur[lane + 32] = w1;
        } else {
            use_ws_cur = false;
        }
    }
    int last_iters = 0;
    __syncwarp();

    // ========================================================================
    // MULTI-SUBSTEP LOOP (ZERO global memory round-trips between substeps!)
    // ========================================================================
    for (int sub = 0; sub < cfg.substeps; ++sub) {
        // --------------------------------------------------------------------
        // PHASE 1A: Parallel sincosf + 10-Layer World-Frame FK + V0 + 72-pt Narrowphase
        // --------------------------------------------------------------------
        float s_ang = 0.0f, c_ang = 1.0f;
        if (lane >= 1 && lane < G1_NB) {
            sincosf(0.5f * s.q[6 + lane], &s_ang, &c_ang);
        }
        float4 Q0_reg = q4_norm(make_float4(s.q[3], s.q[4], s.q[5], s.q[6]));
        if (lane == 0) {
            s.u.p1.Q[0][0] = Q0_reg.x; s.u.p1.Q[0][1] = Q0_reg.y;
            s.u.p1.Q[0][2] = Q0_reg.z; s.u.p1.Q[0][3] = Q0_reg.w;
            s.X[0][0] = s.q[0]; s.X[0][1] = s.q[1]; s.X[0][2] = s.q[2];

            float3 W0 = q4_rot(Q0_reg, v3_make(s.v[3], s.v[4], s.v[5]));
            s.u.p1.sub.kin.W[0][0]  = W0.x; s.u.p1.sub.kin.W[0][1]  = W0.y; s.u.p1.sub.kin.W[0][2]  = W0.z;
            s.u.p1.sub.kin.AL[0][0] = 0.0f; s.u.p1.sub.kin.AL[0][1] = 0.0f; s.u.p1.sub.kin.AL[0][2] = 0.0f;
            s.u.p1.sub.kin.A[0][0]  = neg_g.x; s.u.p1.sub.kin.A[0][1] = neg_g.y; s.u.p1.sub.kin.A[0][2] = neg_g.z;
            // F[b] temporarily stores V0[b] for narrowphase contact velocity!
            s.u.p1.F[0][0] = s.v[0]; s.u.p1.F[0][1] = s.v[1]; s.u.p1.F[0][2] = s.v[2];

            float3 r0 = q4_col(Q0_reg, 0);
            float3 r1 = q4_col(Q0_reg, 1);
            float3 r2 = q4_col(Q0_reg, 2);
            s.z[0][0] = r0.x; s.z[0][1] = r0.y; s.z[0][2] = r0.z;
            s.z[1][0] = r1.x; s.z[1][1] = r1.y; s.z[1][2] = r1.z;
            s.z[2][0] = r2.x; s.z[2][1] = r2.y; s.z[2][2] = r2.z;
        }
        __syncwarp();

        for (int layer = 1; layer < num_layers; ++layer) {
            const int start = d_g1_model.layer_offsets[layer];
            const int end   = d_g1_model.layer_offsets[layer + 1];
            const int idx   = start + lane;
            int b = (idx < end) ? d_g1_model.layer_bodies[idx] : 0;
            float sb = __shfl_sync(G1_FULL_MASK, s_ang, b);
            float cb = __shfl_sync(G1_FULL_MASK, c_ang, b);
            if (idx < end) {
                int P = d_g1_model.parent[b];
                float4 Qp  = make_float4(s.u.p1.Q[P][0], s.u.p1.Q[P][1], s.u.p1.Q[P][2], s.u.p1.Q[P][3]);
                float3 Xp  = v3_make(s.X[P][0], s.X[P][1], s.X[P][2]);
                float3 Wp  = v3_make(s.u.p1.sub.kin.W[P][0], s.u.p1.sub.kin.W[P][1], s.u.p1.sub.kin.W[P][2]);
                float3 ALp = v3_make(s.u.p1.sub.kin.AL[P][0], s.u.p1.sub.kin.AL[P][1], s.u.p1.sub.kin.AL[P][2]);
                float3 Ap  = v3_make(s.u.p1.sub.kin.A[P][0], s.u.p1.sub.kin.A[P][1], s.u.p1.sub.kin.A[P][2]);
                float3 Vp  = v3_make(s.u.p1.F[P][0], s.u.p1.F[P][1], s.u.p1.F[P][2]);

                G1Float4 p2jq = d_g1_model.p2j_quat[b];
                G1Float4 p2jp = d_g1_model.p2j_pos[b];
                int ax = d_g1_model.axis_id[b];

                float4 Qb = q4_mul_cardinal(q4_mul(Qp, make_float4(p2jq.x, p2jq.y, p2jq.z, p2jq.w)), ax, sb, cb);
                float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
                float3 Xb = v3_add(Xp, r);
                float3 zw = q4_col(Qb, ax);

                float qd = s.v[5 + b];
                float3 zqd = v3_scale(zw, qd);
                float3 Wb  = v3_add(Wp, zqd);
                float3 ALb = v3_add(ALp, v3_cross(Wp, zqd));
                float3 Ab  = v3_add(v3_add(Ap, v3_cross(ALp, r)), v3_cross(Wp, v3_cross(Wp, r)));
                float3 Vb  = v3_add(Vp, v3_cross(Wp, r));

                s.u.p1.Q[b][0] = Qb.x; s.u.p1.Q[b][1] = Qb.y; s.u.p1.Q[b][2] = Qb.z; s.u.p1.Q[b][3] = Qb.w;
                s.X[b][0] = Xb.x; s.X[b][1] = Xb.y; s.X[b][2] = Xb.z;
                s.z[2 + b][0] = zw.x; s.z[2 + b][1] = zw.y; s.z[2 + b][2] = zw.z;
                s.u.p1.sub.kin.W[b][0]  = Wb.x;  s.u.p1.sub.kin.W[b][1]  = Wb.y;  s.u.p1.sub.kin.W[b][2]  = Wb.z;
                s.u.p1.sub.kin.AL[b][0] = ALb.x; s.u.p1.sub.kin.AL[b][1] = ALb.y; s.u.p1.sub.kin.AL[b][2] = ALb.z;
                s.u.p1.sub.kin.A[b][0]  = Ab.x;  s.u.p1.sub.kin.A[b][1]  = Ab.y;  s.u.p1.sub.kin.A[b][2]  = Ab.z;
                s.u.p1.F[b][0] = Vb.x; s.u.p1.F[b][1] = Vb.y; s.u.p1.F[b][2] = Vb.z;
            }
            __syncwarp();
        }

        if (dbg_pos_buf && sub == 0 && lane < G1_NB) {
            size_t pb = ((size_t)world * G1_NB + lane) * 3;
            dbg_pos_buf[pb + 0] = s.X[lane][0];
            dbg_pos_buf[pb + 1] = s.X[lane][1];
            dbg_pos_buf[pb + 2] = s.X[lane][2];
        }

        // Fused 72-point Analytical Floor Narrowphase (fast q4_row2 height early-out + Pyramidal Impedance Precompute!)
        uint32_t con_body_mask = 0u;
        int n_contacts = 0;
        int max_con_layer = 0;
        {
            int n_con = 0;
            int my_max_layer = 0;
            uint32_t my_cbmask = 0u;
            for (int base = 0; base < num_pts; base += 32) {
                int pt_idx = base + lane;
                bool hit = false;
                float3 r_c = v3_zero();
                float pen = 0.0f;
                int b = 0;
                int prio = 0;
                if (pt_idx < num_pts) {
                    G1ContactPoint cp = d_g1_model.pts[pt_idx];
                    b = cp.body_idx;
                    float4 Qb = make_float4(s.u.p1.Q[b][0], s.u.p1.Q[b][1], s.u.p1.Q[b][2], s.u.p1.Q[b][3]);
                    float3 pl = v3_make(cp.local_x, cp.local_y, cp.local_z);
                    pen = s.X[b][2] + v3_dot(q4_row2(Qb), pl) - cp.radius;
                    if (pen < 0.0f) {
                        hit = true;
                        prio = cp.priority;
                        float3 p_rel_w = q4_rot(Qb, pl);
                        r_c = v3_make(p_rel_w.x, p_rel_w.y, p_rel_w.z - cp.radius);
                    }
                }
                unsigned mask = __ballot_sync(G1_FULL_MASK, hit);
                if (hit) {
                    int rank = __popc(mask & ((1u << lane) - 1u));
                    int out_idx = n_con + rank;
                    if (out_idx < FWD_MAX_CON) {
                        my_cbmask |= (1u << (uint32_t)b);
                        int depth_b = (b == 0) ? 0 : ((int)d_g1_model.dof_depth_pos[5 + b] - 5);
                        if (depth_b > my_max_layer) my_max_layer = depth_b;

                        float3 Vb = v3_make(s.u.p1.F[b][0], s.u.p1.F[b][1], s.u.p1.F[b][2]);
                        float3 Wb = v3_make(s.u.p1.sub.kin.W[b][0], s.u.p1.sub.kin.W[b][1], s.u.p1.sub.kin.W[b][2]);
                        float3 v0_pt = v3_add(Vb, v3_cross(Wb, r_c));
                        float imp, dimp;
                        g1_imp_curve(cfm, pen, imp, dimp);
                        float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                        float mu = (prio == 1) ? mu_p1 : mu_p0;
                        float w0 = d_g1_model.body_invweight0[b];
                        float De = 0.5f * g1_rcp_nr(fmaxf(w0 * (1.0f + mu * mu) * gamma, 1e-12f));

                        NewtonContact nc;
                        nc.rx = r_c.x; nc.ry = r_c.y; nc.rz = r_c.z;
                        nc.De = De;
                        nc.bn0 = fmaf(c_v_con, v0_pt.z, -c_p_con * imp * pen);
                        nc.bt0 = c_v_con * mu * v0_pt.y;
                        nc.bt1 = c_v_con * mu * (-v0_pt.x);
                        nc.pt_body = (uint32_t)pt_idx | ((uint32_t)b << 8) | ((prio == 1) ? (1u << 16) : 0u);
                        s.cons[out_idx] = nc;
                    }
                }
                n_con = min(n_con + __popc(mask), FWD_MAX_CON);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                my_cbmask |= __shfl_xor_sync(G1_FULL_MASK, my_cbmask, o);
                my_max_layer = max(my_max_layer, __shfl_xor_sync(G1_FULL_MASK, my_max_layer, o));
            }
            con_body_mask = my_cbmask;
            n_contacts    = g1_uniform_int(n_con, 7);
            max_con_layer = g1_uniform_int(my_max_layer, 7);
        }
        __syncwarp();

        // --------------------------------------------------------------------
        // PHASE 1B: World-Frame RNE Local Forces (F, N), then Spatial Inertia J (aliases kin!)
        // --------------------------------------------------------------------
        if (lane < G1_NB) {
            float m = d_g1_model.mass[lane];
            G1Float4 cl = d_g1_model.com_local[lane];
            float3 com_b = v3_add(v3_make(cl.x, cl.y, cl.z), com_off_reg);
            G1Float4 dI = d_g1_model.diag_inertia[lane];
            G1Float4 iq = d_g1_model.iquat[lane];
            float4 Qb = make_float4(s.u.p1.Q[lane][0], s.u.p1.Q[lane][1], s.u.p1.Q[lane][2], s.u.p1.Q[lane][3]);
            float3 Wb  = v3_make(s.u.p1.sub.kin.W[lane][0], s.u.p1.sub.kin.W[lane][1], s.u.p1.sub.kin.W[lane][2]);
            float3 ALb = v3_make(s.u.p1.sub.kin.AL[lane][0], s.u.p1.sub.kin.AL[lane][1], s.u.p1.sub.kin.AL[lane][2]);
            float3 Ab  = v3_make(s.u.p1.sub.kin.A[lane][0], s.u.p1.sub.kin.A[lane][1], s.u.p1.sub.kin.A[lane][2]);

            float3 cw = q4_rot(Qb, com_b);
            float3 ac = v3_add(v3_add(Ab, v3_cross(ALb, cw)), v3_cross(Wb, v3_cross(Wb, cw)));
            float3 Fb = v3_scale(ac, m);

            float4 qi = q4_mul(Qb, make_float4(iq.x, iq.y, iq.z, iq.w));
            float3 w_i  = q4_rot_inv(qi, Wb);
            float3 al_i = q4_rot_inv(qi, ALb);
            float3 Iw_i = v3_make(dI.x * w_i.x, dI.y * w_i.y, dI.z * w_i.z);
            float3 tau_i = v3_add(v3_make(dI.x * al_i.x, dI.y * al_i.y, dI.z * al_i.z), v3_cross(w_i, Iw_i));
            float3 Nb = v3_add(q4_rot(qi, tau_i), v3_cross(cw, Fb));

            s.u.p1.F[lane][0] = Fb.x; s.u.p1.F[lane][1] = Fb.y; s.u.p1.F[lane][2] = Fb.z;
            s.u.p1.N[lane][0] = Nb.x; s.u.p1.N[lane][1] = Nb.y; s.u.p1.N[lane][2] = Nb.z;
        }
        __syncwarp();
        // <--- s.u.p1.sub.kin (W, AL, A) is now DEAD! Safe to write s.u.p1.sub.J!

        const float3 O = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
        if (lane < G1_NB) {
            float m = d_g1_model.mass[lane];
            G1Float4 cl = d_g1_model.com_local[lane];
            float3 com_b = v3_add(v3_make(cl.x, cl.y, cl.z), com_off_reg);
            G1Float4 dI = d_g1_model.diag_inertia[lane];
            G1Float4 iq = d_g1_model.iquat[lane];
            float4 Qb = make_float4(s.u.p1.Q[lane][0], s.u.p1.Q[lane][1], s.u.p1.Q[lane][2], s.u.p1.Q[lane][3]);
            float3 Xb = v3_make(s.X[lane][0], s.X[lane][1], s.X[lane][2]);
            g1_body_spatial_inertia(
                m, com_b, v3_make(dI.x, dI.y, dI.z), make_float4(iq.x, iq.y, iq.z, iq.w),
                Qb, Xb, O, s.u.p1.sub.J[lane]
            );
        }
        __syncwarp();

        // Reverse-layer parallel RNE + CRBA upward accumulation (layers 10 down to 1)
        for (int layer = num_layers - 1; layer >= 1; --layer) {
            const int start = d_g1_model.layer_offsets[layer];
            const int end   = d_g1_model.layer_offsets[layer + 1];
            const int idx   = start + lane;
            int has_branch = 0;
            if (idx < end) {
                int b = d_g1_model.layer_bodies[idx];
                int P = d_g1_model.parent[b];
                float3 Fb = v3_make(s.u.p1.F[b][0], s.u.p1.F[b][1], s.u.p1.F[b][2]);
                float3 Nb = v3_make(s.u.p1.N[b][0], s.u.p1.N[b][1], s.u.p1.N[b][2]);
                float3 zw = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
                s.bias[5 + b] = v3_dot(zw, Nb);

                if (d_g1_model.child_count[P] == 1) {
                    float3 r = v3_make(s.X[b][0] - s.X[P][0], s.X[b][1] - s.X[P][1], s.X[b][2] - s.X[P][2]);
                    float3 rF = v3_cross(r, Fb);
                    s.u.p1.F[P][0] += Fb.x; s.u.p1.F[P][1] += Fb.y; s.u.p1.F[P][2] += Fb.z;
                    s.u.p1.N[P][0] += Nb.x + rF.x; s.u.p1.N[P][1] += Nb.y + rF.y; s.u.p1.N[P][2] += Nb.z + rF.z;
                    #pragma unroll
                    for (int k = 0; k < 10; ++k) s.u.p1.sub.J[P][k] += s.u.p1.sub.J[b][k];
                } else {
                    has_branch = 1;
                }
            }
            bool any_branch = __any_sync(G1_FULL_MASK, has_branch != 0);
            __syncwarp();
            if (any_branch) {
                const int p_start = d_g1_model.layer_offsets[layer - 1];
                const int p_end   = d_g1_model.layer_offsets[layer];
                const int p_idx   = p_start + lane;
                if (p_idx < p_end) {
                    int P = d_g1_model.layer_bodies[p_idx];
                    int cc = d_g1_model.child_count[P];
                    if (cc > 1) {
                        int cs = d_g1_model.child_start[P];
                        float3 FP = v3_make(s.u.p1.F[P][0], s.u.p1.F[P][1], s.u.p1.F[P][2]);
                        float3 NP = v3_make(s.u.p1.N[P][0], s.u.p1.N[P][1], s.u.p1.N[P][2]);
                        float3 XP = v3_make(s.X[P][0], s.X[P][1], s.X[P][2]);
                        for (int c = 0; c < cc; ++c) {
                            int ch = d_g1_model.children[cs + c];
                            float3 Fch = v3_make(s.u.p1.F[ch][0], s.u.p1.F[ch][1], s.u.p1.F[ch][2]);
                            float3 Nch = v3_make(s.u.p1.N[ch][0], s.u.p1.N[ch][1], s.u.p1.N[ch][2]);
                            float3 r = v3_sub(v3_make(s.X[ch][0], s.X[ch][1], s.X[ch][2]), XP);
                            FP = v3_add(FP, Fch);
                            NP = v3_add(NP, v3_add(Nch, v3_cross(r, Fch)));
                            #pragma unroll
                            for (int k = 0; k < 10; ++k) s.u.p1.sub.J[P][k] += s.u.p1.sub.J[ch][k];
                        }
                        s.u.p1.F[P][0] = FP.x; s.u.p1.F[P][1] = FP.y; s.u.p1.F[P][2] = FP.z;
                        s.u.p1.N[P][0] = NP.x; s.u.p1.N[P][1] = NP.y; s.u.p1.N[P][2] = NP.z;
                    }
                }
                __syncwarp();
            }
        }

        if (lane == 0) {
            s.bias[0] = s.u.p1.F[0][0];
            s.bias[1] = s.u.p1.F[0][1];
            s.bias[2] = s.u.p1.F[0][2];
            float3 N0_loc = q4_rot_inv(Q0_reg, v3_make(s.u.p1.N[0][0], s.u.p1.N[0][1], s.u.p1.N[0][2]));
            s.bias[3] = N0_loc.x;
            s.bias[4] = N0_loc.y;
            s.bias[5] = N0_loc.z;
        }

        // Fill H(q) directly into exact 341-nnz tree-packed s.H_nz (ZERO zeroing needed!)
        if (lane >= 1 && lane < G1_NB) {
            int b = lane;
            int di = 5 + b;
            int ro = (int)d_g1_model.row_off[di];
            int nnz = d_g1_model.body_anc_nnz[b];
            float3 wi = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
            float3 vi = v3_cross(wi, v3_sub(O, v3_make(s.X[b][0], s.X[b][1], s.X[b][2])));
            float3 ni, fi;
            g1_apply_inertia(s.u.p1.sub.J[b], wi, vi, ni, fi);

            // Diagonal at last slot (nnz - 1)
            s.H_nz[ro + nnz - 1] = v3_dot(wi, ni) + v3_dot(vi, fi) + d_g1_model.dof_armature[di];
            // Ancestor hinge bodies (slots 6 .. nnz - 2)
            for (int p = 6; p < nnz - 1; ++p) {
                int curr = (int)d_g1_model.body_anc_dofs[b * 16 + p] - 5;
                float3 wj = v3_make(s.z[2 + curr][0], s.z[2 + curr][1], s.z[2 + curr][2]);
                float3 vj = v3_cross(wj, v3_sub(O, v3_make(s.X[curr][0], s.X[curr][1], s.X[curr][2])));
                s.H_nz[ro + p] = v3_dot(wj, ni) + v3_dot(vj, fi);
            }
            // Pelvis coupling (slots 0..5)
            s.H_nz[ro + 0] = fi.x;
            s.H_nz[ro + 1] = fi.y;
            s.H_nz[ro + 2] = fi.z;
            float3 ni_loc = q4_rot_inv(Q0_reg, ni);
            s.H_nz[ro + 3] = ni_loc.x;
            s.H_nz[ro + 4] = ni_loc.y;
            s.H_nz[ro + 5] = ni_loc.z;
        }
        if (lane < 6) {
            float3 wi = (lane < 3) ? v3_zero() : v3_make(s.z[lane - 3][0], s.z[lane - 3][1], s.z[lane - 3][2]);
            float3 vi = (lane == 0) ? v3_make(1.0f, 0.0f, 0.0f)
                      : (lane == 1) ? v3_make(0.0f, 1.0f, 0.0f)
                      : (lane == 2) ? v3_make(0.0f, 0.0f, 1.0f) : v3_zero();
            float3 ni, fi;
            g1_apply_inertia(s.u.p1.sub.J[0], wi, vi, ni, fi);
            int ro = (int)d_g1_model.row_off[lane];
            if (lane >= 0) s.H_nz[ro + 0] = fi.x;
            if (lane >= 1) s.H_nz[ro + 1] = fi.y;
            if (lane >= 2) s.H_nz[ro + 2] = fi.z;
            if (lane >= 3) {
                float3 ni_loc = q4_rot_inv(Q0_reg, ni);
                s.H_nz[ro + 3] = ni_loc.x;
                if (lane >= 4) s.H_nz[ro + 4] = ni_loc.y;
                if (lane >= 5) s.H_nz[ro + 5] = ni_loc.z;
            }
            s.H_nz[ro + lane] += d_g1_model.dof_armature[lane];
        }
        __syncwarp();
        // <--- PHASE 1 ENDS! s.u.p1 is DEAD!

        // Optional debug export of dense H and bias
        if (dbg_H_buf && sub == 0) {
            size_t hb = (size_t)world * G1_NV * G1_NV;
            for (int k = lane; k < G1_NV * G1_NV; k += 32) dbg_H_buf[hb + k] = 0.0f;
            __syncwarp();
            for (int p = lane; p < G1_NNZ; p += 32) {
                uint16_t ij = d_g1_model.nz_ij[p];
                int i = (int)(ij >> 8), j = (int)(ij & 0xFFu);
                float val = s.H_nz[p];
                dbg_H_buf[hb + i * G1_NV + j] = val;
                dbg_H_buf[hb + j * G1_NV + i] = val;
            }
        }
        if (dbg_bias_buf && sub == 0) {
            size_t bb = (size_t)world * G1_NV;
            dbg_bias_buf[bb + lane] = s.bias[lane];
            if (lane < 3) dbg_bias_buf[bb + lane + 32] = s.bias[lane + 32];
        }

        // --------------------------------------------------------------------
        // PHASE 2: Primal Convex Newton Solver (Upper-Body Pre-Eliminated + Atomic-Free Contacts)
        // --------------------------------------------------------------------
        float my_f0 = 0.0f;
        if (lane < G1_NU) {
            my_f0 = h * my_kp * (my_ctrl - s.q[7 + lane]);
        }

        // Evaluate violated joint limits (kept in registers -> ZERO SMEM!)
        bool has_lim = false, lim_is_lo = false;
        float my_lim_Dl = 0.0f, my_lim_bu = 0.0f;
        if (lane < G1_NLIM) {
            float qp = s.q[7 + lane];
            float lo = d_g1_model.lim_lo[lane];
            float hi = d_g1_model.lim_hi[lane];
            float pos_err = 0.0f;
            if (qp < lo)      { pos_err = qp - lo; has_lim = true; lim_is_lo = true; }
            else if (qp > hi) { pos_err = qp - hi; has_lim = true; lim_is_lo = false; }
            if (has_lim) {
                float imp, dimp;
                g1_imp_curve(lfm, pos_err, imp, dimp);
                float gamma = (1.0f - imp) * c_v_lim * g1_rcp_nr(fmaxf(imp, 1e-6f));
                int d = 6 + lane;
                my_lim_Dl = g1_rcp_nr(fmaxf(d_g1_model.dof_invweight0[d] * gamma, 1e-12f));
                my_lim_bu = fmaf(c_v_lim, s.v[d], -c_p_lim * imp * pos_err);
            }
        }
        const uint32_t lim_viol_mask = __ballot_sync(G1_FULL_MASK, has_lim);
        const uint32_t lim_lo_mask   = __ballot_sync(G1_FULL_MASK, has_lim && lim_is_lo);

        // Lazy upper-body Schur pre-elimination (k = 34 down to 18: arms + waist = 69.2% of Cholesky flops!)
        constexpr int UPPER_SPLIT = 18;
        const int upper_row_off = (int)d_g1_model.row_off[UPPER_SPLIT]; // 135 floats (pelvis + both legs!)
        const bool upper_clean_geom = ((con_body_mask >> 13) == 0u) && ((lim_viol_mask >> 12) == 0u);
        bool upper_cache_valid = upper_clean_geom;
        bool upper_factored = false;

        // Pointers into compact aliased layout (fast: 13 bodies, full: 30 bodies)
        float (*Wc_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.Wc : s.u.p2.mat.full.Wc;
        float (*Vc_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.Vc : s.u.p2.mat.full.Vc;
        float (*Wp_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.sub.ls.Wp : s.u.p2.mat.full.sub.ls.Wp;
        float (*Vp_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.sub.ls.Vp : s.u.p2.mat.full.sub.ls.Vp;
        float* Hp_p      = upper_clean_geom ? s.u.p2.mat.fast.sub.ls.Hp : s.u.p2.mat.full.sub.ls.Hp;
        const int n_twist_bodies = upper_clean_geom ? 13 : G1_NB;

        // Initial guess v_cur: warm-start from previous v_star OR fast unconstrained clamped-actuator solve!
        if (!use_ws_cur) {
            if (upper_clean_geom) {
                for (int p = lane; p < G1_NNZ; p += 32) s.u.p2.mat.fast.H_upper[p] = s.H_nz[p];
                __syncwarp();
                if (lane >= 12 && lane < G1_NU) {
                    int d = 6 + lane;
                    s.u.p2.mat.fast.H_upper[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_alpha;
                }
                __syncwarp();
                g1_tree_chol_factor_range(d_g1_model, s.u.p2.mat.fast.H_upper, G1_NV - 1, UPPER_SPLIT, lane);
                upper_factored = true;
            }
            for (int i = lane; i < G1_NV; i += 32) s.u.p2.p[i] = -h * s.bias[i];
            __syncwarp();
            if (lane < G1_NU) {
                float htau0 = fminf(fmaxf(fmaf(-my_alpha, s.v[6 + lane], my_f0), my_lo), my_hi);
                s.u.p2.p[6 + lane] += htau0;
            }
            if (upper_clean_geom) {
                float* K_lo = s.u.p2.mat.fast.sub.K_lower;
                for (int p = lane; p < upper_row_off; p += 32) K_lo[p] = s.u.p2.mat.fast.H_upper[p];
                __syncwarp();
                if (lane < 12) {
                    int d = 6 + lane;
                    K_lo[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_alpha;
                }
                __syncwarp();
                g1_tree_chol_factor_range(d_g1_model, K_lo, UPPER_SPLIT - 1, 0, lane);
                g1_tree_chol_solve_split(d_g1_model, K_lo, s.u.p2.mat.fast.H_upper, UPPER_SPLIT, s.u.p2.p, lane);
            } else {
                float* K_fl = s.u.p2.mat.full.sub.K_full;
                for (int p = lane; p < G1_NNZ; p += 32) K_fl[p] = s.H_nz[p];
                __syncwarp();
                if (lane < G1_NU) {
                    int d = 6 + lane;
                    K_fl[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_alpha;
                }
                __syncwarp();
                g1_tree_chol_factor_range(d_g1_model, K_fl, G1_NV - 1, 0, lane);
                g1_tree_chol_solve_split(d_g1_model, K_fl, K_fl, G1_NV, s.u.p2.p, lane);
            }
            for (int i = lane; i < G1_NV; i += 32) s.v_cur[i] = s.v[i] + s.u.p2.p[i];
            __syncwarp();
        }

        // Initialize incremental g_dyn = H * (v_cur - v) + h * bias IN-PLACE inside s.bias (updated via 1 FMA on iter > 0!)
        for (int i = lane; i < G1_NV; i += 32) s.u.p2.p[i] = s.v_cur[i] - s.v[i];
        __syncwarp();
        g1_tree_matvec(d_g1_model, s.H_nz, s.u.p2.p, Hp_p, lane);
        for (int i = lane; i < G1_NV; i += 32) s.bias[i] = fmaf(h, s.bias[i], Hp_p[i]); // s.bias is now g_dyn!
        __syncwarp();

        // Initialize incremental body twists (Wc, Vc) ONCE (updated via 1 FMA Wc += step*Wp on iter > 0!)
        if (n_contacts > 0) {
            g1_body_twist_down_layers(d_g1_model, s.X, s.z, Q0_reg, s.v_cur, Wc_p, Vc_p, max_con_layer, n_twist_bodies, lane);
        }

        int actual_iters = cfg.max_iterations;
        bool converged = false;

        for (int iter = 0; iter < cfg.max_iterations; ++iter) {
            // 2a. Gradient g = g_dyn - lam_act - lam_lim - J_con^T lam_con stored IN-PLACE in s.u.p2.p!
            for (int i = lane; i < G1_NV; i += 32) s.u.p2.p[i] = s.bias[i];
            __syncwarp();

            // Actuators & active joint limits (29 lanes in parallel)
            bool act_unclamped = false;
            bool lim_active_now = false;
            if (lane < G1_NU) {
                int d = 6 + lane;
                float vd = s.v_cur[d];
                float raw = fmaf(-my_alpha, vd, my_f0);
                float lam = fminf(fmaxf(raw, my_lo), my_hi);
                s.u.p2.p[d] -= lam;
                act_unclamped = (raw > my_lo && raw < my_hi);
                if (has_lim) {
                    float diff = lim_is_lo ? (my_lim_bu - vd) : (vd - my_lim_bu);
                    if (diff > 0.0f) {
                        lim_active_now = true;
                        float f_lim = my_lim_Dl * diff;
                        s.u.p2.p[d] += lim_is_lo ? (-f_lim) : f_lim;
                    }
                }
            }
            const bool upper_act_all_unclamped = (__ballot_sync(G1_FULL_MASK, lane >= 12 && lane < G1_NU && !act_unclamped) == 0u);
            __syncwarp();

            // Atomic-free per-body contact wrench projection (ZERO SMEM atomics, ZERO 10-layer sweep!)
            uint32_t active_body_mask = 0u;
            if (n_contacts > 0) {
                uint32_t bmask = con_body_mask;
                while (bmask != 0u) {
                    int b = __ffs((int)bmask) - 1;
                    bmask &= (bmask - 1u);
                    float3 Wb = v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]);
                    float3 Vb = v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]);
                    float3 Fb = v3_zero(), Nb = v3_zero();
                    bool any_act_b = false;

                    for (int ci = lane; ci < n_contacts; ci += 32) {
                        NewtonContact nc = s.cons[ci];
                        if ((int)((nc.pt_body >> 8) & 255u) != b) continue;
                        float mu = ((nc.pt_body >> 16) & 1u) ? mu_p1 : mu_p0;
                        float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                        float3 vp  = v3_add(Vb, v3_cross(Wb, r_c));
                        float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);
                        float d0 = (nc.bn0 + nc.bt0) - (vn + mvt0);
                        float d1 = (nc.bn0 - nc.bt0) - (vn - mvt0);
                        float d2 = (nc.bn0 + nc.bt1) - (vn + mvt1);
                        float d3 = (nc.bn0 - nc.bt1) - (vn - mvt1);
                        if (d0 > 0.0f || d1 > 0.0f || d2 > 0.0f || d3 > 0.0f) {
                            any_act_b = true;
                            float De = nc.De;
                            float l0 = (d0 > 0.0f) ? (De * d0) : 0.0f;
                            float l1 = (d1 > 0.0f) ? (De * d1) : 0.0f;
                            float l2 = (d2 > 0.0f) ? (De * d2) : 0.0f;
                            float l3 = (d3 > 0.0f) ? (De * d3) : 0.0f;
                            float3 Fc = v3_make(-mu * (l2 - l3), mu * (l0 - l1), l0 + l1 + l2 + l3);
                            Fb = v3_add(Fb, Fc);
                            Nb = v3_add(Nb, v3_cross(r_c, Fc));
                        }
                    }
                    if (__any_sync(G1_FULL_MASK, any_act_b)) {
                        active_body_mask |= (1u << (uint32_t)b);
                        Fb.x = g1_warp_sum(Fb.x); Fb.y = g1_warp_sum(Fb.y); Fb.z = g1_warp_sum(Fb.z);
                        Nb.x = g1_warp_sum(Nb.x); Nb.y = g1_warp_sum(Nb.y); Nb.z = g1_warp_sum(Nb.z);
                        int nnz = d_g1_model.body_anc_nnz[b];
                        if (lane < nnz) {
                            int d = (int)d_g1_model.body_anc_dofs[b * 16 + lane];
                            float proj;
                            if (lane < 3) {
                                proj = (lane == 0) ? Fb.x : ((lane == 1) ? Fb.y : Fb.z);
                            } else {
                                int bd = (d < 6) ? 0 : (d - 5);
                                float3 JW = v3_make(s.z[d - 3][0], s.z[d - 3][1], s.z[d - 3][2]);
                                float3 rb = v3_make(s.X[b][0] - s.X[bd][0], s.X[b][1] - s.X[bd][1], s.X[b][2] - s.X[bd][2]);
                                proj = v3_dot(v3_cross(JW, rb), Fb) + v3_dot(JW, Nb);
                            }
                            s.u.p2.p[d] -= proj;
                        }
                        __syncwarp();
                    }
                }
            }

            // 2b. Check convergence: max|g| <= tol! (Hold g in 2 registers so s.u.p2.p can be overwritten by p!)
            float my_g0 = s.u.p2.p[lane];
            float my_g1 = (lane < 3) ? s.u.p2.p[lane + 32] : 0.0f;
            float g_abs = fmaxf(fabsf(my_g0), fabsf(my_g1));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) g_abs = fmaxf(g_abs, __shfl_xor_sync(G1_FULL_MASK, g_abs, o));
            if (G1_UNIFORM(g_abs <= tol)) {
                actual_iters = iter + 1;
                converged = true;
                break;
            }

            // 2c. Assemble exact SPD Hessian K_nz (lazily pre-eliminate upper body ONCE if clean!)
            const bool use_upper_cache = upper_cache_valid && upper_act_all_unclamped;
            float* K_dst;
            if (use_upper_cache) {
                if (!upper_factored) {
                    for (int p = lane; p < G1_NNZ; p += 32) s.u.p2.mat.fast.H_upper[p] = s.H_nz[p];
                    __syncwarp();
                    if (lane >= 12 && lane < G1_NU) {
                        int d = 6 + lane;
                        s.u.p2.mat.fast.H_upper[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_alpha;
                    }
                    __syncwarp();
                    g1_tree_chol_factor_range(d_g1_model, s.u.p2.mat.fast.H_upper, G1_NV - 1, UPPER_SPLIT, lane);
                    upper_factored = true;
                }
                K_dst = s.u.p2.mat.fast.sub.K_lower;
                for (int p = lane; p < upper_row_off; p += 32) K_dst[p] = s.u.p2.mat.fast.H_upper[p];
                __syncwarp();
                if (lane < 12 && act_unclamped) {
                    int d = 6 + lane;
                    K_dst[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_alpha;
                }
                if (lane < 12 && lim_active_now) {
                    int d = 6 + lane;
                    K_dst[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_lim_Dl;
                }
            } else {
                upper_cache_valid = false;
                K_dst = upper_clean_geom ? s.u.p2.mat.fast.H_upper : s.u.p2.mat.full.sub.K_full;
                for (int p = lane; p < G1_NNZ; p += 32) K_dst[p] = s.H_nz[p];
                __syncwarp();
                if (act_unclamped) {
                    int d = 6 + lane;
                    K_dst[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_alpha;
                }
                if (lim_active_now) {
                    int d = 6 + lane;
                    K_dst[(int)d_g1_model.row_off[d] + (int)d_g1_model.dof_depth_pos[d]] += my_lim_Dl;
                }
            }
            __syncwarp();

            // 6x6 per-body spatial stiffness reduction: collapses 36 foot contacts into ONLY 2 body projections!
            uint32_t bmask = active_body_mask;
            while (bmask != 0u) {
                int b = __ffs((int)bmask) - 1;
                bmask &= (bmask - 1u);

                float a_xx = 0.0f, a_yy = 0.0f, a_zz = 0.0f, a_xz = 0.0f, a_yz = 0.0f;
                float3 b0 = v3_zero(), b1 = v3_zero(), b2 = v3_zero();
                float e00 = 0.0f, e11 = 0.0f, e22 = 0.0f, e01 = 0.0f, e02 = 0.0f, e12 = 0.0f;
                float3 Wb = v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]);
                float3 Vb = v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]);

                for (int ci = lane; ci < n_contacts; ci += 32) {
                    NewtonContact nc = s.cons[ci];
                    if ((int)((nc.pt_body >> 8) & 255u) != b) continue;
                    float mu   = ((nc.pt_body >> 16) & 1u) ? mu_p1 : mu_p0;
                    float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                    float3 vp  = v3_add(Vb, v3_cross(Wb, r_c));
                    float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);

                    float a0 = ((nc.bn0 + nc.bt0) > (vn + mvt0)) ? 1.0f : 0.0f;
                    float a1 = ((nc.bn0 - nc.bt0) > (vn - mvt0)) ? 1.0f : 0.0f;
                    float a2 = ((nc.bn0 + nc.bt1) > (vn + mvt1)) ? 1.0f : 0.0f;
                    float a3 = ((nc.bn0 - nc.bt1) > (vn - mvt1)) ? 1.0f : 0.0f;
                    float s_all = a0 + a1 + a2 + a3;
                    if (s_all == 0.0f) continue;

                    float De = nc.De;
                    float cxx = De * mu * mu * (a2 + a3);
                    float cyy = De * mu * mu * (a0 + a1);
                    float czz = De * s_all;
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
                    K_dst, lane
                );
            }

            // 2d. Fast Dual-Limb Cholesky + 4-Limb Parallel Solve: K * p = -g!
            s.u.p2.p[lane] = -my_g0;
            if (lane < 3) s.u.p2.p[lane + 32] = -my_g1;
            __syncwarp();
            if (use_upper_cache) {
                g1_tree_chol_factor_range(d_g1_model, K_dst, UPPER_SPLIT - 1, 0, lane);
                g1_tree_chol_solve_split(d_g1_model, K_dst, s.u.p2.mat.fast.H_upper, UPPER_SPLIT, s.u.p2.p, lane);
            } else {
                g1_tree_chol_factor_range(d_g1_model, K_dst, G1_NV - 1, 0, lane);
                g1_tree_chol_solve_split(d_g1_model, K_dst, K_dst, G1_NV, s.u.p2.p, lane);
            }
            // <--- K_lower / K_full is now DEAD! Safe to write ls (Wp, Vp, Hp)!

            // 2e. Hoisted Exact Scalar 1D Newton Line Search (vc & vp precomputed ONCE outside ls loop!)
            float g_dot_p = my_g0 * s.u.p2.p[lane]
                          + ((lane < 3) ? (my_g1 * s.u.p2.p[lane + 32]) : 0.0f);
            g_dot_p = g1_warp_sum(g_dot_p);
            if (G1_UNIFORM(g_dot_p >= -1e-12f)) {
                actual_iters = iter + 1;
                converged = true;
                break;
            }

            g1_tree_matvec(d_g1_model, s.H_nz, s.u.p2.p, Hp_p, lane);
            // g_base_p = g_dyn . p directly (s.bias holds g_dyn)!
            float gbp_part = s.bias[lane] * s.u.p2.p[lane];
            float hpp_part = s.u.p2.p[lane] * Hp_p[lane];
            if (lane < 3) {
                int i1 = lane + 32;
                gbp_part += s.bias[i1] * s.u.p2.p[i1];
                hpp_part += s.u.p2.p[i1] * Hp_p[i1];
            }
            const float g_base_p = g1_warp_sum(gbp_part);
            const float Hpp      = g1_warp_sum(hpp_part);

            float c0_bn0 = 0.0f, c0_bt0 = 0.0f, c0_bt1 = 0.0f, c0_De = 0.0f;
            float c0_vn = 0.0f, c0_mt0 = 0.0f, c0_mt1 = 0.0f, c0_vpn = 0.0f, c0_mpt0 = 0.0f, c0_mpt1 = 0.0f;
            float c1_bn0 = 0.0f, c1_bt0 = 0.0f, c1_bt1 = 0.0f, c1_De = 0.0f;
            float c1_vn = 0.0f, c1_mt0 = 0.0f, c1_mt1 = 0.0f, c1_vpn = 0.0f, c1_mpt0 = 0.0f, c1_mpt1 = 0.0f;
            const bool has_c0 = (lane < n_contacts);
            const bool has_c1 = (lane + 32 < n_contacts);
            const bool any_c1 = (n_contacts > 32);

            if (n_contacts > 0) {
                g1_body_twist_down_layers(d_g1_model, s.X, s.z, Q0_reg, s.u.p2.p, Wp_p, Vp_p, max_con_layer, n_twist_bodies, lane);
                if (has_c0) {
                    NewtonContact nc = s.cons[lane];
                    int b = (int)((nc.pt_body >> 8) & 255u);
                    float mu = ((nc.pt_body >> 16) & 1u) ? mu_p1 : mu_p0;
                    float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                    float3 vc = v3_add(v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]),
                                       v3_cross(v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]), r_c));
                    float3 vp = v3_add(v3_make(Vp_p[b][0], Vp_p[b][1], Vp_p[b][2]),
                                       v3_cross(v3_make(Wp_p[b][0], Wp_p[b][1], Wp_p[b][2]), r_c));
                    c0_bn0 = nc.bn0; c0_bt0 = nc.bt0; c0_bt1 = nc.bt1; c0_De = nc.De;
                    c0_vn = vc.z; c0_mt0 = mu * vc.y; c0_mt1 = mu * (-vc.x);
                    c0_vpn = vp.z; c0_mpt0 = mu * vp.y; c0_mpt1 = mu * (-vp.x);
                }
                if (has_c1) {
                    int ci1 = lane + 32;
                    NewtonContact nc = s.cons[ci1];
                    int b = (int)((nc.pt_body >> 8) & 255u);
                    float mu = ((nc.pt_body >> 16) & 1u) ? mu_p1 : mu_p0;
                    float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                    float3 vc = v3_add(v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]),
                                       v3_cross(v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]), r_c));
                    float3 vp = v3_add(v3_make(Vp_p[b][0], Vp_p[b][1], Vp_p[b][2]),
                                       v3_cross(v3_make(Wp_p[b][0], Wp_p[b][1], Wp_p[b][2]), r_c));
                    c1_bn0 = nc.bn0; c1_bt0 = nc.bt0; c1_bt1 = nc.bt1; c1_De = nc.De;
                    c1_vn = vc.z; c1_mt0 = mu * vc.y; c1_mt1 = mu * (-vc.x);
                    c1_vpn = vp.z; c1_mpt0 = mu * vp.y; c1_mpt1 = mu * (-vp.x);
                }
            }

            float step = 1.0f;
            const float ls_tol = 1e-6f * fabsf(g_dot_p) + 1e-9f;
            const float my_vc_d = (lane < G1_NU) ? s.v_cur[6 + lane] : 0.0f;
            const float my_p_d  = (lane < G1_NU) ? s.u.p2.p[6 + lane] : 0.0f;

            for (int ls = 0; ls < 5; ++ls) {
                float d1_part = (lane == 0) ? fmaf(step, Hpp, g_base_p) : 0.0f;
                float d2_part = (lane == 0) ? Hpp : 0.0f;

                if (lane < G1_NU) {
                    float va = fmaf(step, my_p_d, my_vc_d);
                    float raw = fmaf(-my_alpha, va, my_f0);
                    float lam = fminf(fmaxf(raw, my_lo), my_hi);
                    d1_part = fmaf(-lam, my_p_d, d1_part);
                    if (raw > my_lo && raw < my_hi) {
                        d2_part = fmaf(my_alpha, my_p_d * my_p_d, d2_part);
                    }
                    if (has_lim) {
                        float diff = lim_is_lo ? (my_lim_bu - va) : (va - my_lim_bu);
                        if (diff > 0.0f) {
                            float fl = my_lim_Dl * diff;
                            d1_part += (lim_is_lo ? (-fl) : fl) * my_p_d;
                            d2_part = fmaf(my_lim_Dl, my_p_d * my_p_d, d2_part);
                        }
                    }
                }

                if (has_c0) {
                    float vn  = fmaf(step, c0_vpn,  c0_vn);
                    float mt0 = fmaf(step, c0_mpt0, c0_mt0);
                    float mt1 = fmaf(step, c0_mpt1, c0_mt1);
                    float df0 = (c0_bn0 + c0_bt0) - (vn + mt0);
                    if (df0 > 0.0f) { float e0 = c0_vpn + c0_mpt0; d1_part = fmaf(-c0_De * df0, e0, d1_part); d2_part = fmaf(c0_De, e0 * e0, d2_part); }
                    float df1 = (c0_bn0 - c0_bt0) - (vn - mt0);
                    if (df1 > 0.0f) { float e1 = c0_vpn - c0_mpt0; d1_part = fmaf(-c0_De * df1, e1, d1_part); d2_part = fmaf(c0_De, e1 * e1, d2_part); }
                    float df2 = (c0_bn0 + c0_bt1) - (vn + mt1);
                    if (df2 > 0.0f) { float e2 = c0_vpn + c0_mpt1; d1_part = fmaf(-c0_De * df2, e2, d1_part); d2_part = fmaf(c0_De, e2 * e2, d2_part); }
                    float df3 = (c0_bn0 - c0_bt1) - (vn - mt1);
                    if (df3 > 0.0f) { float e3 = c0_vpn - c0_mpt1; d1_part = fmaf(-c0_De * df3, e3, d1_part); d2_part = fmaf(c0_De, e3 * e3, d2_part); }
                }
                if (any_c1 && has_c1) {
                    float vn  = fmaf(step, c1_vpn,  c1_vn);
                    float mt0 = fmaf(step, c1_mpt0, c1_mt0);
                    float mt1 = fmaf(step, c1_mpt1, c1_mt1);
                    float df0 = (c1_bn0 + c1_bt0) - (vn + mt0);
                    if (df0 > 0.0f) { float e0 = c1_vpn + c1_mpt0; d1_part = fmaf(-c1_De * df0, e0, d1_part); d2_part = fmaf(c1_De, e0 * e0, d2_part); }
                    float df1 = (c1_bn0 - c1_bt0) - (vn - mt0);
                    if (df1 > 0.0f) { float e1 = c1_vpn - c1_mpt0; d1_part = fmaf(-c1_De * df1, e1, d1_part); d2_part = fmaf(c1_De, e1 * e1, d2_part); }
                    float df2 = (c1_bn0 + c1_bt1) - (vn + mt1);
                    if (df2 > 0.0f) { float e2 = c1_vpn + c1_mpt1; d1_part = fmaf(-c1_De * df2, e2, d1_part); d2_part = fmaf(c1_De, e2 * e2, d2_part); }
                    float df3 = (c1_bn0 - c1_bt1) - (vn - mt1);
                    if (df3 > 0.0f) { float e3 = c1_vpn - c1_mpt1; d1_part = fmaf(-c1_De * df3, e3, d1_part); d2_part = fmaf(c1_De, e3 * e3, d2_part); }
                }

                float d1 = g1_warp_sum(d1_part);
                float d2 = g1_warp_sum(d2_part);
                if (G1_UNIFORM(fabsf(d1) <= ls_tol || d2 <= 1e-12f)) break;
                step = fmaxf(0.0f, step - d1 * g1_rcp_nr(d2));
            }

            // Incremental O(1) update of v_cur, g_dyn (s.bias), AND (Wc, Vc) — ZERO matvec / twist recompute next iter!
            for (int i = lane; i < G1_NV; i += 32) {
                s.v_cur[i] = fmaf(step, s.u.p2.p[i], s.v_cur[i]);
                s.bias[i]  = fmaf(step, Hp_p[i],     s.bias[i]);
            }
            if (n_contacts > 0 && lane < n_twist_bodies) {
                Wc_p[lane][0] = fmaf(step, Wp_p[lane][0], Wc_p[lane][0]);
                Wc_p[lane][1] = fmaf(step, Wp_p[lane][1], Wc_p[lane][1]);
                Wc_p[lane][2] = fmaf(step, Wp_p[lane][2], Wc_p[lane][2]);
                Vc_p[lane][0] = fmaf(step, Vp_p[lane][0], Vc_p[lane][0]);
                Vc_p[lane][1] = fmaf(step, Vp_p[lane][1], Vc_p[lane][1]);
                Vc_p[lane][2] = fmaf(step, Vp_p[lane][2], Vc_p[lane][2]);
            }
            __syncwarp();
        }
        last_iters = actual_iters;

        // --------------------------------------------------------------------
        // NaN/Inf fail-closed validation
        // --------------------------------------------------------------------
        float vc0 = s.v_cur[lane];
        float vc1 = (lane < 3) ? s.v_cur[lane + 32] : 0.0f;
        bool bad_v = g1_is_nonfinite(vc0) || fabsf(vc0) > 1.0e6f
                  || (lane < 3 && (g1_is_nonfinite(vc1) || fabsf(vc1) > 1.0e6f))
                  || g1_is_nonfinite(s.q[lane])
                  || (lane + 32 < G1_NQ && g1_is_nonfinite(s.q[lane + 32]));
        if (__any_sync(G1_FULL_MASK, bad_v)) {
            q_out_buf[q_base + lane] = NAN;
            if (lane + 32 < G1_NQ) q_out_buf[q_base + lane + 32] = NAN;
            v_out_buf[v_base + lane] = NAN;
            if (lane < 3) v_out_buf[v_base + lane + 32] = NAN;
            if (ws_v_out_buf != nullptr) {
                ws_v_out_buf[v_base + lane] = 0.0f;
                if (lane < 3) ws_v_out_buf[v_base + lane + 32] = 0.0f;
            }
            if (lane == 0) {
                if (failed_buf) failed_buf[world] = 1;
                if (cfg.record_tape && tape_buf) {
                    for (int s2 = sub; s2 < cfg.substeps; ++s2) {
                        tape_buf[(size_t)s2 * (size_t)cfg.num_worlds + world].n_contacts_flags = (1u << 9);
                    }
                }
            }
            return;
        }

        // --------------------------------------------------------------------
        // Ultra-Compact 544 B Substep Tape Write (L2-resident, BEFORE integration!)
        // --------------------------------------------------------------------
        if (cfg.record_tape != 0 && tape_buf != nullptr) {
            // Note: Wc_p, Vc_p are ALREADY exact at final v_cur thanks to incremental FMA update!
            G1SubstepTape& tp = tape_buf[(size_t)sub * (size_t)cfg.num_worlds + world];
            tp.q_in[lane] = s.q[lane];
            if (lane + 32 < G1_NQ) tp.q_in[lane + 32] = s.q[lane + 32];
            tp.v_in[lane] = s.v[lane];
            if (lane < 3) tp.v_in[lane + 32] = s.v[lane + 32];
            tp.v_star[lane] = vc0;
            if (lane < 3) tp.v_star[lane + 32] = vc1;

            bool act_clamped = false;
            bool lim_act_now = false;
            if (lane < G1_NU) {
                float raw = fmaf(-my_alpha, s.v_cur[6 + lane], my_f0);
                act_clamped = (raw <= my_lo + 1e-7f || raw >= my_hi - 1e-7f);
                if (has_lim) {
                    float diff = lim_is_lo ? (my_lim_bu - s.v_cur[6 + lane])
                                           : (s.v_cur[6 + lane] - my_lim_bu);
                    lim_act_now = (diff > 0.0f);
                }
            }
            uint32_t act_mask = __ballot_sync(G1_FULL_MASK, act_clamped);
            uint32_t lim_act_mask = __ballot_sync(G1_FULL_MASK, lim_act_now);
            uint32_t lim_sgn_mask = lim_lo_mask & lim_act_mask;

            for (int ci = lane; ci < n_contacts; ci += 32) {
                NewtonContact nc = s.cons[ci];
                int pt_idx = (int)(nc.pt_body & 255u);
                int b      = (int)((nc.pt_body >> 8) & 255u);
                float mu   = ((nc.pt_body >> 16) & 1u) ? mu_p1 : mu_p0;
                float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                float3 Wb  = v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]);
                float3 Vb  = v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]);
                float3 vp  = v3_add(Vb, v3_cross(Wb, r_c));
                float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);

                uint16_t fm_bits = (((nc.bn0 + nc.bt0) > (vn + mvt0)) ? (1u << 7) : 0u)
                                 | (((nc.bn0 - nc.bt0) > (vn - mvt0)) ? (1u << 8) : 0u)
                                 | (((nc.bn0 + nc.bt1) > (vn + mvt1)) ? (1u << 9) : 0u)
                                 | (((nc.bn0 - nc.bt1) > (vn - mvt1)) ? (1u << 10) : 0u);
                tp.con_meta[ci] = (uint16_t)(pt_idx & 127u) | fm_bits;
            }
            if (lane == 0) {
                tp.act_clamp_mask   = act_mask;
                tp.lim_active_mask  = lim_act_mask;
                tp.lim_sign_mask    = lim_sgn_mask;
                uint32_t nonconv = (!converged) ? (1u << 8) : 0u;
                tp.n_contacts_flags = (uint32_t)(n_contacts & 255) | nonconv;
            }
        }

        // --------------------------------------------------------------------
        // Semi-Implicit Euler Integration (directly into s.q, s.v for next substep!)
        // --------------------------------------------------------------------
        s.v[lane] = vc0;
        if (lane < 3) s.v[lane + 32] = vc1;
        if (lane < 3) {
            s.q[lane] = fmaf(h, vc0, s.q[lane]);
        } else if (lane >= 6) {
            s.q[lane + 1] = fmaf(h, vc0, s.q[lane + 1]);
        }
        if (lane < 3) {
            s.q[lane + 33] = fmaf(h, vc1, s.q[lane + 33]);
        }
        if (lane == 0) {
            float4 q_cur = make_float4(s.q[3], s.q[4], s.q[5], s.q[6]);
            float4 wq    = make_float4(s.v_cur[3], s.v_cur[4], s.v_cur[5], 0.0f);
            float4 dq    = q4_mul(q_cur, wq);
            float4 q_nxt = q4_norm(make_float4(
                fmaf(dq.x, 0.5f * h, q_cur.x),
                fmaf(dq.y, 0.5f * h, q_cur.y),
                fmaf(dq.z, 0.5f * h, q_cur.z),
                fmaf(dq.w, 0.5f * h, q_cur.w)
            ));
            s.q[3] = q_nxt.x; s.q[4] = q_nxt.y; s.q[5] = q_nxt.z; s.q[6] = q_nxt.w;
        }
        use_ws_cur = (cfg.warm_start != 0); // warm-start next substep from s.v_cur!
        __syncwarp();
    } // end substeps loop

    // Final write-back to global memory ONCE after all substeps!
    q_out_buf[q_base + lane] = s.q[lane];
    if (lane + 32 < G1_NQ) q_out_buf[q_base + lane + 32] = s.q[lane + 32];
    v_out_buf[v_base + lane] = s.v[lane];
    if (lane < 3) v_out_buf[v_base + lane + 32] = s.v[lane + 32];

    if (ws_v_out_buf != nullptr) {
        ws_v_out_buf[v_base + lane] = (cfg.warm_start != 0) ? s.v[lane] : 0.0f;
        if (lane < 3) ws_v_out_buf[v_base + lane + 32] = (cfg.warm_start != 0) ? s.v[lane + 32] : 0.0f;
    }
    if (iter_out_buf && lane == 0) {
        iter_out_buf[world] = last_iters;
    }
}

// ============================================================================
// KERNEL: Differentiable 32-Link Forward Kinematics (k_g1_kin_fwd)
// Outputs: xpos[W,32,3], xquat_wxyz[W,32,4], cvel[W,32,6] ([ang_w, lin_origin_w]), subtree_com[W,32,3]
// ============================================================================
__global__ void __launch_bounds__(64)
k_g1_kin_fwd(
    int32_t num_worlds,
    const float* __restrict__ q_buf,           // [W, 36]
    const float* __restrict__ v_buf,           // [W, 35]
    const float* __restrict__ com_off_buf,     // [W, 3] or nullptr
    float*       __restrict__ out_xpos,        // [W, 32, 3]
    float*       __restrict__ out_xquat_wxyz,  // [W, 32, 4]
    float*       __restrict__ out_cvel,        // [W, 32, 6]
    float*       __restrict__ out_subtree_com  // [W, 32, 3]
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
    __shared__ float s_V[WPB][G1_NB][3];
    __shared__ float s_C[WPB][G1_NB][3];
    __shared__ float s_M[WPB][G1_NB];

    const size_t qb = (size_t)world * G1_NQ;
    const size_t vb = (size_t)world * G1_NV;
    s_q[warp_in_blk][lane] = q_buf[qb + lane];
    if (lane + 32 < G1_NQ) s_q[warp_in_blk][lane + 32] = q_buf[qb + lane + 32];
    s_v[warp_in_blk][lane] = v_buf[vb + lane];
    if (lane < 3) s_v[warp_in_blk][lane + 32] = v_buf[vb + lane + 32];
    __syncwarp();

    float s_ang = 0.0f, c_ang = 1.0f;
    if (lane >= 1 && lane < G1_NB) {
        sincosf(0.5f * s_q[warp_in_blk][6 + lane], &s_ang, &c_ang);
    }
    if (lane == 0) {
        float4 Q0 = q4_norm(make_float4(s_q[warp_in_blk][3], s_q[warp_in_blk][4], s_q[warp_in_blk][5], s_q[warp_in_blk][6]));
        s_Q[warp_in_blk][0][0] = Q0.x; s_Q[warp_in_blk][0][1] = Q0.y;
        s_Q[warp_in_blk][0][2] = Q0.z; s_Q[warp_in_blk][0][3] = Q0.w;
        s_X[warp_in_blk][0][0] = s_q[warp_in_blk][0];
        s_X[warp_in_blk][0][1] = s_q[warp_in_blk][1];
        s_X[warp_in_blk][0][2] = s_q[warp_in_blk][2];
        float3 W0 = q4_rot(Q0, v3_make(s_v[warp_in_blk][3], s_v[warp_in_blk][4], s_v[warp_in_blk][5]));
        s_W[warp_in_blk][0][0] = W0.x; s_W[warp_in_blk][0][1] = W0.y; s_W[warp_in_blk][0][2] = W0.z;
        s_V[warp_in_blk][0][0] = s_v[warp_in_blk][0];
        s_V[warp_in_blk][0][1] = s_v[warp_in_blk][1];
        s_V[warp_in_blk][0][2] = s_v[warp_in_blk][2];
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
            float3 Vp = v3_make(s_V[warp_in_blk][P][0], s_V[warp_in_blk][P][1], s_V[warp_in_blk][P][2]);
            G1Float4 p2jq = d_g1_model.p2j_quat[b];
            G1Float4 p2jp = d_g1_model.p2j_pos[b];
            int ax = d_g1_model.axis_id[b];
            float4 Qb = q4_mul_cardinal(q4_mul(Qp, make_float4(p2jq.x, p2jq.y, p2jq.z, p2jq.w)), ax, sb, cb);
            float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
            float3 Xb = v3_add(Xp, r);
            float3 zw = q4_col(Qb, ax);
            float3 Wb = v3_fma(zw, s_v[warp_in_blk][5 + b], Wp);
            float3 Vb = v3_add(Vp, v3_cross(Wp, r));
            s_Q[warp_in_blk][b][0] = Qb.x; s_Q[warp_in_blk][b][1] = Qb.y;
            s_Q[warp_in_blk][b][2] = Qb.z; s_Q[warp_in_blk][b][3] = Qb.w;
            s_X[warp_in_blk][b][0] = Xb.x; s_X[warp_in_blk][b][1] = Xb.y; s_X[warp_in_blk][b][2] = Xb.z;
            s_W[warp_in_blk][b][0] = Wb.x; s_W[warp_in_blk][b][1] = Wb.y; s_W[warp_in_blk][b][2] = Wb.z;
            s_V[warp_in_blk][b][0] = Vb.x; s_V[warp_in_blk][b][1] = Vb.y; s_V[warp_in_blk][b][2] = Vb.z;
        }
        __syncwarp();
    }

    if (lane < G1_NB) {
        float m = d_g1_model.mass[lane];
        G1Float4 cl = d_g1_model.com_local[lane];
        float3 com_b = v3_make(cl.x, cl.y, cl.z);
        if (lane == d_g1_model.torso_body_idx && com_off_buf != nullptr) {
            com_b.x += com_off_buf[(size_t)world * 3 + 0];
            com_b.y += com_off_buf[(size_t)world * 3 + 1];
            com_b.z += com_off_buf[(size_t)world * 3 + 2];
        }
        float4 Qb = make_float4(s_Q[warp_in_blk][lane][0], s_Q[warp_in_blk][lane][1], s_Q[warp_in_blk][lane][2], s_Q[warp_in_blk][lane][3]);
        float3 Xb = v3_make(s_X[warp_in_blk][lane][0], s_X[warp_in_blk][lane][1], s_X[warp_in_blk][lane][2]);
        float3 mcw = v3_scale(v3_add(Xb, q4_rot(Qb, com_b)), m);
        s_C[warp_in_blk][lane][0] = mcw.x; s_C[warp_in_blk][lane][1] = mcw.y; s_C[warp_in_blk][lane][2] = mcw.z;
        s_M[warp_in_blk][lane] = m;
    }
    __syncwarp();

    for (int layer = num_layers - 2; layer >= 0; --layer) {
        int start = d_g1_model.layer_offsets[layer];
        int end   = d_g1_model.layer_offsets[layer + 1];
        int idx   = start + lane;
        if (idx < end) {
            int b = d_g1_model.layer_bodies[idx];
            int cs = d_g1_model.child_start[b];
            int cc = d_g1_model.child_count[b];
            float cx = s_C[warp_in_blk][b][0], cy = s_C[warp_in_blk][b][1], cz = s_C[warp_in_blk][b][2];
            float ms = s_M[warp_in_blk][b];
            for (int k = 0; k < cc; ++k) {
                int ch = d_g1_model.children[cs + k];
                cx += s_C[warp_in_blk][ch][0]; cy += s_C[warp_in_blk][ch][1]; cz += s_C[warp_in_blk][ch][2];
                ms += s_M[warp_in_blk][ch];
            }
            s_C[warp_in_blk][b][0] = cx; s_C[warp_in_blk][b][1] = cy; s_C[warp_in_blk][b][2] = cz;
            s_M[warp_in_blk][b] = ms;
        }
        __syncwarp();
    }

    size_t b3 = ((size_t)world * G1_NUM_LINKS + lane) * 3;
    size_t b4 = ((size_t)world * G1_NUM_LINKS + lane) * 4;
    size_t b6 = ((size_t)world * G1_NUM_LINKS + lane) * 6;
    if (lane == 0) {
        out_xpos[b3 + 0] = 0.0f; out_xpos[b3 + 1] = 0.0f; out_xpos[b3 + 2] = 0.0f;
        out_xquat_wxyz[b4 + 0] = 1.0f; out_xquat_wxyz[b4 + 1] = 0.0f;
        out_xquat_wxyz[b4 + 2] = 0.0f; out_xquat_wxyz[b4 + 3] = 0.0f;
        for (int k = 0; k < 6; ++k) out_cvel[b6 + k] = 0.0f;
        float invM = (s_M[warp_in_blk][0] > 1e-12f) ? g1_rcp_nr(s_M[warp_in_blk][0]) : 0.0f;
        out_subtree_com[b3 + 0] = s_C[warp_in_blk][0][0] * invM;
        out_subtree_com[b3 + 1] = s_C[warp_in_blk][0][1] * invM;
        out_subtree_com[b3 + 2] = s_C[warp_in_blk][0][2] * invM;
    } else if (lane == 1) {
        out_xpos[b3 + 0] = s_X[warp_in_blk][0][0]; out_xpos[b3 + 1] = s_X[warp_in_blk][0][1]; out_xpos[b3 + 2] = s_X[warp_in_blk][0][2];
        out_xquat_wxyz[b4 + 0] = 1.0f; out_xquat_wxyz[b4 + 1] = 0.0f;
        out_xquat_wxyz[b4 + 2] = 0.0f; out_xquat_wxyz[b4 + 3] = 0.0f;
        out_cvel[b6 + 0] = 0.0f; out_cvel[b6 + 1] = 0.0f; out_cvel[b6 + 2] = 0.0f;
        out_cvel[b6 + 3] = s_V[warp_in_blk][0][0]; out_cvel[b6 + 4] = s_V[warp_in_blk][0][1]; out_cvel[b6 + 5] = s_V[warp_in_blk][0][2];
        float invM = (s_M[warp_in_blk][0] > 1e-12f) ? g1_rcp_nr(s_M[warp_in_blk][0]) : 0.0f;
        out_subtree_com[b3 + 0] = s_C[warp_in_blk][0][0] * invM;
        out_subtree_com[b3 + 1] = s_C[warp_in_blk][0][1] * invM;
        out_subtree_com[b3 + 2] = s_C[warp_in_blk][0][2] * invM;
    } else {
        int b = lane - 2;
        out_xpos[b3 + 0] = s_X[warp_in_blk][b][0]; out_xpos[b3 + 1] = s_X[warp_in_blk][b][1]; out_xpos[b3 + 2] = s_X[warp_in_blk][b][2];
        out_xquat_wxyz[b4 + 0] = s_Q[warp_in_blk][b][3];
        out_xquat_wxyz[b4 + 1] = s_Q[warp_in_blk][b][0];
        out_xquat_wxyz[b4 + 2] = s_Q[warp_in_blk][b][1];
        out_xquat_wxyz[b4 + 3] = s_Q[warp_in_blk][b][2];
        out_cvel[b6 + 0] = s_W[warp_in_blk][b][0]; out_cvel[b6 + 1] = s_W[warp_in_blk][b][1]; out_cvel[b6 + 2] = s_W[warp_in_blk][b][2];
        out_cvel[b6 + 3] = s_V[warp_in_blk][b][0]; out_cvel[b6 + 4] = s_V[warp_in_blk][b][1]; out_cvel[b6 + 5] = s_V[warp_in_blk][b][2];
        float invM = (s_M[warp_in_blk][b] > 1e-12f) ? g1_rcp_nr(s_M[warp_in_blk][b]) : 0.0f;
        out_subtree_com[b3 + 0] = s_C[warp_in_blk][b][0] * invM;
        out_subtree_com[b3 + 1] = s_C[warp_in_blk][b][1] * invM;
        out_subtree_com[b3 + 2] = s_C[warp_in_blk][b][2] * invM;
    }
}

} // anonymous namespace

// Functional pure host launch wrapper (separate read-only ws_v_in and write-only ws_v_out for XLA/JAX FFI!)
extern "C" int g1_launch_forward_pure(
    const G1SimConfig* cfg,
    const float* q_in, const float* v_in, const float* ctrl,
    const float* mu_robot, const float* com_off,
    uint8_t* failed,
    float* q_out, float* v_out,
    const float* ws_v_in,
    float* ws_v_out,
    int32_t clear_ws,
    G1SubstepTape* tape_buf,
    int32_t* iter_out,
    int32_t wpb_mode,
    float* dbg_H, float* dbg_bias, float* dbg_pos,
    cudaStream_t stream
) {
    if (cfg->num_worlds <= 0) return 0;
    if (wpb_mode == 1) {
        constexpr int WPB = 1;
        static bool configured = false;
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        if (!configured) {
            cudaFuncSetAttribute(k_g1_forward_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        int grid = (cfg->num_worlds + WPB - 1) / WPB;
        k_g1_forward_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *cfg, q_in, v_in, ctrl, mu_robot, com_off, failed, q_out, v_out,
            ws_v_in, ws_v_out, clear_ws, tape_buf, iter_out, dbg_H, dbg_bias, dbg_pos
        );
    } else if (wpb_mode == 4) {
        constexpr int WPB = 4;
        static bool configured = false;
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        if (!configured) {
            cudaFuncSetAttribute(k_g1_forward_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        int grid = (cfg->num_worlds + WPB - 1) / WPB;
        k_g1_forward_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *cfg, q_in, v_in, ctrl, mu_robot, com_off, failed, q_out, v_out,
            ws_v_in, ws_v_out, clear_ws, tape_buf, iter_out, dbg_H, dbg_bias, dbg_pos
        );
    } else {
        constexpr int WPB = 2;
        static bool configured = false;
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        if (!configured) {
            cudaFuncSetAttribute(k_g1_forward_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            configured = true;
        }
        int grid = (cfg->num_worlds + WPB - 1) / WPB;
        k_g1_forward_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *cfg, q_in, v_in, ctrl, mu_robot, com_off, failed, q_out, v_out,
            ws_v_in, ws_v_out, clear_ws, tape_buf, iter_out, dbg_H, dbg_bias, dbg_pos
        );
    }
    return (int)cudaGetLastError();
}

// Host launch wrapper (selectable WPB = 1, 2, 4 for tuning on RTX 4090!)
extern "C" int g1_launch_forward(
    const G1SimConfig* cfg,
    const float* q_in, const float* v_in, const float* ctrl,
    const float* mu_robot, const float* com_off,
    uint8_t* failed,
    float* q_out, float* v_out,
    float* ws_v_buf,
    int32_t clear_ws,
    G1SubstepTape* tape_buf,
    int32_t* iter_out,
    int32_t wpb_mode,
    float* dbg_H, float* dbg_bias, float* dbg_pos,
    cudaStream_t stream
) {
    return g1_launch_forward_pure(
        cfg, q_in, v_in, ctrl, mu_robot, com_off, failed, q_out, v_out,
        ws_v_buf, ws_v_buf, clear_ws, tape_buf, iter_out, wpb_mode,
        dbg_H, dbg_bias, dbg_pos, stream
    );
}

extern "C" size_t g1_fwd_smem_bytes() {
    return sizeof(FwdNewtonSmem);
}

extern "C" int g1_launch_kin_fwd(
    int32_t num_worlds,
    const float* q_buf, const float* v_buf, const float* com_off_buf,
    float* out_xpos, float* out_xquat_wxyz, float* out_cvel, float* out_subtree_com,
    cudaStream_t stream
) {
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    k_g1_kin_fwd<<<grid, 32 * WPB, 0, stream>>>(
        num_worlds, q_buf, v_buf, com_off_buf,
        out_xpos, out_xquat_wxyz, out_cvel, out_subtree_com
    );
    return (int)cudaGetLastError();
}
