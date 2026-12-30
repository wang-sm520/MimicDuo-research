// G1Cuda Fused Multi-Substep Primal-Newton Forward Physics & Kinematics Kernels.
// Architecture: 1 World = 1 Warp (32 lanes), fused World-Frame FK + 72-pt Floor Narrowphase +
// World-Frame RNE/CRBA into Exact 341-NNZ Tree-Packed Lower Triangle + MotrixSim ImpedanceSpring
// Convex 4-Facet Pyramidal-Cone Primal Newton + 6x6 Per-Body Spatial Stiffness Reduction +
// Exact Scalar 1D Newton Line Search + Semi-Implicit Euler Integration — ALL across `substeps`
// inside ONE single kernel launch with ZERO global spill memory!

#include "g1_math.cuh"
#include <algorithm>
#include <atomic>
#include <cstdio>

namespace {

// Compact 32-byte per-contact record in SMEM (64 contacts = 2,048 B, ZERO global spill!)
struct alignas(16) NewtonContact {
    float    rx, ry, rz;  // anchor - X[b]
    float    De;          // pyramidal facet stiffness: 0.5 / (body_invweight0[b] * (1 + mu^2) * gamma)
    float    bn0;         // c_v * vn0 - c_p * imp * pos_err
    float    bt0;         // c_v * mu * vt0_0
    float    bt1;         // c_v * mu * vt1_0
    uint32_t pt_body;     // bits 0..7 = pt_idx, bits 8..15 = body_idx
};
static_assert(sizeof(NewtonContact) == 32, "NewtonContact must be 32 bytes");

constexpr int FWD_MAX_CON = G1_MAX_CONTACTS; // 64 contacts = 2 full 32-lane chunks (zero truncation!)

// Ultra-compact phase-aliased per-world shared memory for Fused Multi-Substep Primal Newton:
// 6,528 B/warp (<= 6,656 B!) -> unlocks 13 blk/SM @ WPB=1 (2,210 worlds) & 7 blk/SM = 14 warps/SM @ WPB=2 (2,380 worlds)
// on Blackwell sm_120 (100 KB SMEM, 1 KB reserved/block, 170 SMs) -> ELIMINATES the 8-world Wave-2 spill at W=2048!
// q[36], v[35], and bias[35] stay register-resident (2 regs each) across Phase 2; RNE F/N/bias alias dead hm.kin/H_nz!
struct alignas(16) FwdNewtonSmem {
    // Persistent across substep phases (4,296 B, cons at offset 0 -> ZERO alignment padding!)
    NewtonContact cons[FWD_MAX_CON];  // 2,048 B (64 contacts x 32 B, 16B-aligned at offset 0)
    float v_cur[G1_NV];               //   140 B
    float X[G1_NB][3];                //   360 B
    float z[32][3];                   //   384 B: [0..2]=pelvis R cols, [3..31]=hinge axes b=1..29
    union {
        // Phase 1A: FK kinematics (1,080 B, DEAD after Phase 1B local RNE+J!)
        struct {
            float W[G1_NB][3];        // 360 B
            float AL[G1_NB][3];       // 360 B
            float A[G1_NB][3];        // 360 B
        } kin;
        // Phase 1B upward RNE sweep (860 B <= 1,364 B, DEAD before Phase 1C writes H_nz!)
        struct {
            float F[G1_NB][3];        // 360 B
            float N[G1_NB][3];        // 360 B
            float bias[G1_NV];        // 140 B (copied into my_bias0/1 regs before Phase 1C!)
        } rne;
        // Phase 1C + Phase 2: exact 341-nnz tree-packed CRBA mass matrix (1,364 B)
        float H_nz[G1_NNZ];           // 1,364 B
    } hm;                             // 1,364 B

    // Phase-aliased scratch union (2,224 B -> total 6,520 -> 6,528 B aligned <= 6,656 B!)
    union {
        // Phase 1: fk (1,364 B) in 1A-1B, then J (1,200 B) in 1B-1C — BOTH strictly < 1,588 B offset of fast.Wc!
        union {
            struct {
                float V0[G1_NB][3];   // 360 B (FK+Narrowphase body linear velocity)
                float sc[G1_NB][2];   // 240 B (sin, cos)
                float Q[G1_NB][4];    // 480 B (body quats, DEAD after Phase 1B!)
                float q[G1_NQ];       // 144 B (staged from my_q0/1 for Phase 1A!)
                float v[G1_NV];       // 140 B (staged from my_v0/1 for Phase 1A!)
            } fk;                     // 1,364 B
            float J[G1_NB][10];       // 1,200 B (written after fk & hm.kin die!)
        } p1;                         // 1,364 B

        // Phase 2: Primal Convex Newton Solver (2,224 B)
        struct {
            float p[G1_NV];           // 140 B (holds g during 2a-2b, search direction p during 2d-2e!)
            union {
                // Fast layout when contacts are only on pelvis+legs (bodies 0..12, 99.5% of states): 1,760 B
                struct {
                    float H_upper_hi[206];  // 824 B: pre-factored L_upper[135..340]
                    float H_upper_pel[21];  //  84 B: Pelvis 6x6 Schur complement S_pel[0..20]
                    union {
                        float K_lower[135]; // 540 B
                        struct {
                            float Wp[13][3]; // 156 B
                            float Vp[13][3]; // 156 B
                            float Hp[G1_NV]; // 140 B
                        } ls;               // 452 B
                    } sub;                  // 540 B (cumulative 140+824+84+540 = 1,588 B >= 1,364 B p1!)
                    float Wc[13][3];        // 156 B (pre-populated directly during Phase 1A FK!)
                    float Vc[13][3];        // 156 B (pre-populated directly during Phase 1A FK!)
                } fast;                     // 1,760 B

                // General layout when upper body (bodies 13..29) has contacts: 2,084 B
                struct {
                    float Wc[G1_NB][3];        // 360 B
                    float Vc[G1_NB][3];        // 360 B
                    union {
                        float K_full[G1_NNZ];  // 1,364 B
                        struct {
                            float Wp[G1_NB][3]; // 360 B
                            float Vp[G1_NB][3]; // 360 B
                            float Hp[G1_NV];    // 140 B
                        } ls;                   // 860 B
                    } sub;
                } full;                        // 2,084 B
            } mat;
        } p2;                                  // 2,224 B
    } u;
};
static_assert(sizeof(FwdNewtonSmem) <= 6656, "FwdNewtonSmem must be <= 6656 B (13/14 warps/SM on sm_120 -> 1 wave at W=2048)!");
static_assert(offsetof(FwdNewtonSmem, u.p2.mat.fast.Wc) >= offsetof(FwdNewtonSmem, u.p1) + sizeof(FwdNewtonSmem::u.p1),
              "fast.Wc/Vc MUST NOT overlap u.p1 so Phase 1A FK can pre-populate them!");

// Peer-group warp reductions use g1_peer_pack / G1_PEER_REDUCE_{6,9,10} from g1_math.cuh
// (100% general for ANY contact-point ordering: contiguous, sagittal-interleaved, or arbitrary!).

// Pipelined 30-lane Register Kogge-Stone Subtree Sum for 6 / 9 / 10 floats simultaneously!
// Issues all N SHFLs per tree level back-to-back -> 100% hides 24-cycle SHFL latency with ZERO SMEM round-trips!
#define G1_TREE_DOWN_6(D, a0,a1,a2,a3,a4,a5, lane, se) do { \
    float _t0=g1_shfl_down_c<D>(a0), _t1=g1_shfl_down_c<D>(a1), _t2=g1_shfl_down_c<D>(a2); \
    float _t3=g1_shfl_down_c<D>(a3), _t4=g1_shfl_down_c<D>(a4), _t5=g1_shfl_down_c<D>(a5); \
    if ((lane)+(D) <= (se)) { (a0)+=_t0; (a1)+=_t1; (a2)+=_t2; (a3)+=_t3; (a4)+=_t4; (a5)+=_t5; } \
} while (0)

#define G1_TREE_MERGE_6(a0,a1,a2,a3,a4,a5, lane) do { \
    const int _se = g1_tree_seg_end(lane); \
    G1_TREE_DOWN_6(1, a0,a1,a2,a3,a4,a5, lane, _se); \
    G1_TREE_DOWN_6(2, a0,a1,a2,a3,a4,a5, lane, _se); \
    G1_TREE_DOWN_6(4, a0,a1,a2,a3,a4,a5, lane, _se); \
    { \
        float _u0=g1_shfl_idx_c<16>(a0), _u1=g1_shfl_idx_c<16>(a1), _u2=g1_shfl_idx_c<16>(a2); \
        float _u3=g1_shfl_idx_c<16>(a3), _u4=g1_shfl_idx_c<16>(a4), _u5=g1_shfl_idx_c<16>(a5); \
        float _v0=g1_shfl_idx_c<23>(a0), _v1=g1_shfl_idx_c<23>(a1), _v2=g1_shfl_idx_c<23>(a2); \
        float _v3=g1_shfl_idx_c<23>(a3), _v4=g1_shfl_idx_c<23>(a4), _v5=g1_shfl_idx_c<23>(a5); \
        if ((lane)>=13 && (lane)<=15) { (a0)+=_u0+_v0; (a1)+=_u1+_v1; (a2)+=_u2+_v2; (a3)+=_u3+_v3; (a4)+=_u4+_v4; (a5)+=_u5+_v5; } \
    } \
    { \
        float _u0=g1_shfl_idx_c<1>(a0),  _u1=g1_shfl_idx_c<1>(a1),  _u2=g1_shfl_idx_c<1>(a2); \
        float _u3=g1_shfl_idx_c<1>(a3),  _u4=g1_shfl_idx_c<1>(a4),  _u5=g1_shfl_idx_c<1>(a5); \
        float _v0=g1_shfl_idx_c<7>(a0),  _v1=g1_shfl_idx_c<7>(a1),  _v2=g1_shfl_idx_c<7>(a2); \
        float _v3=g1_shfl_idx_c<7>(a3),  _v4=g1_shfl_idx_c<7>(a4),  _v5=g1_shfl_idx_c<7>(a5); \
        float _w0=g1_shfl_idx_c<13>(a0), _w1=g1_shfl_idx_c<13>(a1), _w2=g1_shfl_idx_c<13>(a2); \
        float _w3=g1_shfl_idx_c<13>(a3), _w4=g1_shfl_idx_c<13>(a4), _w5=g1_shfl_idx_c<13>(a5); \
        if ((lane)==0) { (a0)+=_u0+_v0+_w0; (a1)+=_u1+_v1+_w1; (a2)+=_u2+_v2+_w2; (a3)+=_u3+_v3+_w3; (a4)+=_u4+_v4+_w4; (a5)+=_u5+_v5+_w5; } \
    } \
} while (0)

#define G1_TREE_DOWN_10(D, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9, lane, se) do { \
    float _t0=g1_shfl_down_c<D>(a0), _t1=g1_shfl_down_c<D>(a1), _t2=g1_shfl_down_c<D>(a2); \
    float _t3=g1_shfl_down_c<D>(a3), _t4=g1_shfl_down_c<D>(a4), _t5=g1_shfl_down_c<D>(a5); \
    float _t6=g1_shfl_down_c<D>(a6), _t7=g1_shfl_down_c<D>(a7), _t8=g1_shfl_down_c<D>(a8), _t9=g1_shfl_down_c<D>(a9); \
    if ((lane)+(D) <= (se)) { (a0)+=_t0; (a1)+=_t1; (a2)+=_t2; (a3)+=_t3; (a4)+=_t4; (a5)+=_t5; (a6)+=_t6; (a7)+=_t7; (a8)+=_t8; (a9)+=_t9; } \
} while (0)

#define G1_TREE_MERGE_10(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9, lane) do { \
    const int _se = g1_tree_seg_end(lane); \
    G1_TREE_DOWN_10(1, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9, lane, _se); \
    G1_TREE_DOWN_10(2, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9, lane, _se); \
    G1_TREE_DOWN_10(4, a0,a1,a2,a3,a4,a5,a6,a7,a8,a9, lane, _se); \
    { \
        float _u0=g1_shfl_idx_c<16>(a0)+g1_shfl_idx_c<23>(a0), _u1=g1_shfl_idx_c<16>(a1)+g1_shfl_idx_c<23>(a1); \
        float _u2=g1_shfl_idx_c<16>(a2)+g1_shfl_idx_c<23>(a2), _u3=g1_shfl_idx_c<16>(a3)+g1_shfl_idx_c<23>(a3); \
        float _u4=g1_shfl_idx_c<16>(a4)+g1_shfl_idx_c<23>(a4), _u5=g1_shfl_idx_c<16>(a5)+g1_shfl_idx_c<23>(a5); \
        float _u6=g1_shfl_idx_c<16>(a6)+g1_shfl_idx_c<23>(a6), _u7=g1_shfl_idx_c<16>(a7)+g1_shfl_idx_c<23>(a7); \
        float _u8=g1_shfl_idx_c<16>(a8)+g1_shfl_idx_c<23>(a8), _u9=g1_shfl_idx_c<16>(a9)+g1_shfl_idx_c<23>(a9); \
        if ((lane)>=13 && (lane)<=15) { (a0)+=_u0;(a1)+=_u1;(a2)+=_u2;(a3)+=_u3;(a4)+=_u4;(a5)+=_u5;(a6)+=_u6;(a7)+=_u7;(a8)+=_u8;(a9)+=_u9; } \
    } \
    { \
        float _u0=g1_shfl_idx_c<1>(a0)+g1_shfl_idx_c<7>(a0)+g1_shfl_idx_c<13>(a0); \
        float _u1=g1_shfl_idx_c<1>(a1)+g1_shfl_idx_c<7>(a1)+g1_shfl_idx_c<13>(a1); \
        float _u2=g1_shfl_idx_c<1>(a2)+g1_shfl_idx_c<7>(a2)+g1_shfl_idx_c<13>(a2); \
        float _u3=g1_shfl_idx_c<1>(a3)+g1_shfl_idx_c<7>(a3)+g1_shfl_idx_c<13>(a3); \
        float _u4=g1_shfl_idx_c<1>(a4)+g1_shfl_idx_c<7>(a4)+g1_shfl_idx_c<13>(a4); \
        float _u5=g1_shfl_idx_c<1>(a5)+g1_shfl_idx_c<7>(a5)+g1_shfl_idx_c<13>(a5); \
        float _u6=g1_shfl_idx_c<1>(a6)+g1_shfl_idx_c<7>(a6)+g1_shfl_idx_c<13>(a6); \
        float _u7=g1_shfl_idx_c<1>(a7)+g1_shfl_idx_c<7>(a7)+g1_shfl_idx_c<13>(a7); \
        float _u8=g1_shfl_idx_c<1>(a8)+g1_shfl_idx_c<7>(a8)+g1_shfl_idx_c<13>(a8); \
        float _u9=g1_shfl_idx_c<1>(a9)+g1_shfl_idx_c<7>(a9)+g1_shfl_idx_c<13>(a9); \
        if ((lane)==0) { (a0)+=_u0;(a1)+=_u1;(a2)+=_u2;(a3)+=_u3;(a4)+=_u4;(a5)+=_u5;(a6)+=_u6;(a7)+=_u7;(a8)+=_u8;(a9)+=_u9; } \
    } \
} while (0)

#define G1_TREE_DOWN_9(D, a0,a1,a2,a3,a4,a5,a6,a7,a8, lane, se) do { \
    float _t0=g1_shfl_down_c<D>(a0), _t1=g1_shfl_down_c<D>(a1), _t2=g1_shfl_down_c<D>(a2); \
    float _t3=g1_shfl_down_c<D>(a3), _t4=g1_shfl_down_c<D>(a4), _t5=g1_shfl_down_c<D>(a5); \
    float _t6=g1_shfl_down_c<D>(a6), _t7=g1_shfl_down_c<D>(a7), _t8=g1_shfl_down_c<D>(a8); \
    if ((lane)+(D) <= (se)) { (a0)+=_t0; (a1)+=_t1; (a2)+=_t2; (a3)+=_t3; (a4)+=_t4; (a5)+=_t5; (a6)+=_t6; (a7)+=_t7; (a8)+=_t8; } \
} while (0)

#define G1_TREE_MERGE_9(a0,a1,a2,a3,a4,a5,a6,a7,a8, lane) do { \
    const int _se = g1_tree_seg_end(lane); \
    G1_TREE_DOWN_9(1, a0,a1,a2,a3,a4,a5,a6,a7,a8, lane, _se); \
    G1_TREE_DOWN_9(2, a0,a1,a2,a3,a4,a5,a6,a7,a8, lane, _se); \
    G1_TREE_DOWN_9(4, a0,a1,a2,a3,a4,a5,a6,a7,a8, lane, _se); \
    { \
        float _u0=g1_shfl_idx_c<16>(a0)+g1_shfl_idx_c<23>(a0), _u1=g1_shfl_idx_c<16>(a1)+g1_shfl_idx_c<23>(a1); \
        float _u2=g1_shfl_idx_c<16>(a2)+g1_shfl_idx_c<23>(a2), _u3=g1_shfl_idx_c<16>(a3)+g1_shfl_idx_c<23>(a3); \
        float _u4=g1_shfl_idx_c<16>(a4)+g1_shfl_idx_c<23>(a4), _u5=g1_shfl_idx_c<16>(a5)+g1_shfl_idx_c<23>(a5); \
        float _u6=g1_shfl_idx_c<16>(a6)+g1_shfl_idx_c<23>(a6), _u7=g1_shfl_idx_c<16>(a7)+g1_shfl_idx_c<23>(a7); \
        float _u8=g1_shfl_idx_c<16>(a8)+g1_shfl_idx_c<23>(a8); \
        if ((lane)>=13 && (lane)<=15) { (a0)+=_u0;(a1)+=_u1;(a2)+=_u2;(a3)+=_u3;(a4)+=_u4;(a5)+=_u5;(a6)+=_u6;(a7)+=_u7;(a8)+=_u8; } \
    } \
    { \
        float _u0=g1_shfl_idx_c<1>(a0)+g1_shfl_idx_c<7>(a0)+g1_shfl_idx_c<13>(a0); \
        float _u1=g1_shfl_idx_c<1>(a1)+g1_shfl_idx_c<7>(a1)+g1_shfl_idx_c<13>(a1); \
        float _u2=g1_shfl_idx_c<1>(a2)+g1_shfl_idx_c<7>(a2)+g1_shfl_idx_c<13>(a2); \
        float _u3=g1_shfl_idx_c<1>(a3)+g1_shfl_idx_c<7>(a3)+g1_shfl_idx_c<13>(a3); \
        float _u4=g1_shfl_idx_c<1>(a4)+g1_shfl_idx_c<7>(a4)+g1_shfl_idx_c<13>(a4); \
        float _u5=g1_shfl_idx_c<1>(a5)+g1_shfl_idx_c<7>(a5)+g1_shfl_idx_c<13>(a5); \
        float _u6=g1_shfl_idx_c<1>(a6)+g1_shfl_idx_c<7>(a6)+g1_shfl_idx_c<13>(a6); \
        float _u7=g1_shfl_idx_c<1>(a7)+g1_shfl_idx_c<7>(a7)+g1_shfl_idx_c<13>(a7); \
        float _u8=g1_shfl_idx_c<1>(a8)+g1_shfl_idx_c<7>(a8)+g1_shfl_idx_c<13>(a8); \
        if ((lane)==0) { (a0)+=_u0;(a1)+=_u1;(a2)+=_u2;(a3)+=_u3;(a4)+=_u4;(a5)+=_u5;(a6)+=_u6;(a7)+=_u7;(a8)+=_u8; } \
    } \
} while (0)

// O(1) Zero-Atomic Pipelined-Register Subtree Contact Gradient for n_contacts > 32.
// Also caches chunk-0 (0..31) active facet masks & body metadata into my_c_meta_fm for CSTA!
__device__ __forceinline__ uint32_t g1_contacts_grad_tree_ni(
    const G1CudaModel* __restrict__ model,
    FwdNewtonSmem& s, int n_contacts, bool upper_clean_geom,
    float (*Wc_p)[3], float (*Vc_p)[3], float mu_robot, float mu_floor, int floor_prio,
    float3 O, float4 Q0_reg, uint32_t& my_c_meta_fm,
    int lane
) {
    float* tmp = upper_clean_geom ? s.u.p2.mat.fast.sub.K_lower : s.u.p2.mat.full.sub.K_full;
    const int nb = upper_clean_geom ? 13 : G1_NB;
    const int zlim = upper_clean_geom ? (13 * 6) : (G1_NB * 6);
    for (int base = 0; G1_UNIFORM(base < zlim); base += 32) {
        int i = base + lane;
        if (i < zlim) tmp[i] = 0.0f;
    }
    g1_syncwarp();

    uint32_t my_act_bit = 0u;
    for (int c_base = 0; G1_UNIFORM(c_base < n_contacts); c_base += 32) {
        int ci = c_base + lane;
        int my_b = -1;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        if (ci < n_contacts) {
            NewtonContact nc = s.cons[ci];
            int pt_idx = (int)(nc.pt_body & 127u);
            my_b = (int)((nc.pt_body >> 8) & 255u);
            uint4 cp1 = g1_ldg_cp1(&model->pts[pt_idx]);
            float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
            float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
            float3 Wb = v3_make(Wc_p[my_b][0], Wc_p[my_b][1], Wc_p[my_b][2]);
            float3 Vb = v3_make(Vc_p[my_b][0], Vc_p[my_b][1], Vc_p[my_b][2]);
            float3 vp = v3_add(Vb, v3_cross(Wb, r_c));
            float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);
            float d0 = (nc.bn0 + nc.bt0) - (vn + mvt0);
            float d1 = (nc.bn0 - nc.bt0) - (vn - mvt0);
            float d2 = (nc.bn0 + nc.bt1) - (vn + mvt1);
            float d3 = (nc.bn0 - nc.bt1) - (vn - mvt1);
            uint32_t fm = ((d0 > 0.0f) ? 1u : 0u) | ((d1 > 0.0f) ? 2u : 0u)
                        | ((d2 > 0.0f) ? 4u : 0u) | ((d3 > 0.0f) ? 8u : 0u);
            if (c_base == 0) {
                my_c_meta_fm |= fm | (nc.pt_body & 0xFF00u);
            }
            if (fm != 0u) {
                my_act_bit |= (1u << (uint32_t)my_b);
                float De = nc.De;
                float l0 = (d0 > 0.0f) ? (De * d0) : 0.0f;
                float l1 = (d1 > 0.0f) ? (De * d1) : 0.0f;
                float l2 = (d2 > 0.0f) ? (De * d2) : 0.0f;
                float l3 = (d3 > 0.0f) ? (De * d3) : 0.0f;
                float3 Fc = v3_make(-mu * (l2 - l3), mu * (l0 - l1), l0 + l1 + l2 + l3);
                float3 r_O = v3_make(s.X[my_b][0] - O.x + r_c.x, s.X[my_b][1] - O.y + r_c.y, s.X[my_b][2] - O.z + r_c.z);
                float3 NO_c = v3_cross(r_O, Fc);
                fx = Fc.x; fy = Fc.y; fz = Fc.z;
                nx = NO_c.x; ny = NO_c.y; nz = NO_c.z;
            }
        }
        int mc;
        uint32_t pm = g1_peer_pack(my_b, lane, mc);
        G1_PEER_REDUCE_6(pm, mc, fx, fy, fz, nx, ny, nz);
        if (G1_UNIFORM(c_base == 0)) {
            if (G1_PEER_IS_LEADER(pm)) {
                float* d = tmp + my_b * 6;
                d[0] = fx; d[1] = fy; d[2] = fz;
                d[3] = nx; d[4] = ny; d[5] = nz;
            }
            g1_syncwarp();
        } else {
            if (G1_PEER_IS_LEADER(pm)) {
                float* d = tmp + my_b * 6;
                d[0] += fx; d[1] += fy; d[2] += fz;
                d[3] += nx; d[4] += ny; d[5] += nz;
            }
            g1_syncwarp();
        }
    }
    uint32_t active_body_mask = g1_redux_or(my_act_bit);

    if (G1_UNIFORM(active_body_mask != 0u)) {
        float fx = (lane < nb) ? tmp[lane * 6 + 0] : 0.0f;
        float fy = (lane < nb) ? tmp[lane * 6 + 1] : 0.0f;
        float fz = (lane < nb) ? tmp[lane * 6 + 2] : 0.0f;
        float nx = (lane < nb) ? tmp[lane * 6 + 3] : 0.0f;
        float ny = (lane < nb) ? tmp[lane * 6 + 4] : 0.0f;
        float nz = (lane < nb) ? tmp[lane * 6 + 5] : 0.0f;
        G1_TREE_MERGE_6(fx, fy, fz, nx, ny, nz, lane);
        if (lane >= 1 && lane < nb) {
            float3 XmO = v3_make(s.X[lane][0] - O.x, s.X[lane][1] - O.y, s.X[lane][2] - O.z);
            float3 N_at_b = v3_sub(v3_make(nx, ny, nz), v3_cross(XmO, v3_make(fx, fy, fz)));
            float proj = v3_dot(v3_make(s.z[2 + lane][0], s.z[2 + lane][1], s.z[2 + lane][2]), N_at_b);
            s.u.p2.p[5 + lane] -= proj;
        }
        if (lane == 0) {
            s.u.p2.p[0] -= fx;
            s.u.p2.p[1] -= fy;
            s.u.p2.p[2] -= fz;
            float3 N0_loc = q4_rot_inv(Q0_reg, v3_make(nx, ny, nz));
            s.u.p2.p[3] -= N0_loc.x;
            s.u.p2.p[4] -= N0_loc.y;
            s.u.p2.p[5] -= N0_loc.z;
        }
        g1_syncwarp();
    }
    return active_body_mask;
}

// O(1) Zero-Atomic Pipelined-Register CSTA for multi-body contact Hessian assembly!
__device__ __forceinline__ void g1_contacts_hess_csta_ni(
    const G1CudaModel* __restrict__ model,
    FwdNewtonSmem& s, int n_contacts, bool upper_clean_geom,
    float (*Wc_p)[3], float (*Vc_p)[3], float mu_robot, float mu_floor, int floor_prio,
    uint32_t my_c_meta_fm, float my_add_d, int my_diag_slot,
    float3 O, float4 Q0_reg,
    float* K_dst, int lane
) {
    constexpr int UPPER_ROW_OFF = 135;
    const int nb = upper_clean_geom ? 13 : G1_NB;

    int my_b = (lane < n_contacts) ? (int)((my_c_meta_fm >> 8) & 255u) : -1;
    float c_axx = 0.0f, c_ayy = 0.0f, c_azz = 0.0f, c_axz = 0.0f, c_ayz = 0.0f;
    float c_b0x = 0.0f, c_b0y = 0.0f, c_b0z = 0.0f;
    float c_b1x = 0.0f, c_b1y = 0.0f, c_b1z = 0.0f;
    float c_b2x = 0.0f, c_b2y = 0.0f;
    float c_e00 = 0.0f, c_e11 = 0.0f, c_e22 = 0.0f, c_e01 = 0.0f, c_e02 = 0.0f, c_e12 = 0.0f;

    {
        uint32_t fm = my_c_meta_fm & 0xFu;
        if (my_b >= 0 && fm != 0u) {
            float a0 = (fm & 1u) ? 1.0f : 0.0f;
            float a1 = (fm & 2u) ? 1.0f : 0.0f;
            float a2 = (fm & 4u) ? 1.0f : 0.0f;
            float a3 = (fm & 8u) ? 1.0f : 0.0f;
            NewtonContact nc = s.cons[lane];
            uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
            float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
            float3 r_O = v3_make(s.X[my_b][0] - O.x + nc.rx, s.X[my_b][1] - O.y + nc.ry, s.X[my_b][2] - O.z + nc.rz);
            float De = nc.De;
            float Dmu = De * mu;
            float Dmu2 = Dmu * mu;
            c_axx = Dmu2 * (a2 + a3);
            c_ayy = Dmu2 * (a0 + a1);
            c_azz = De * (a0 + a1 + a2 + a3);
            c_ayz = Dmu * (a0 - a1);
            c_axz = -Dmu * (a2 - a3);
            c_b0x = c_axz * r_O.y;
            c_b0y = fmaf(-c_ayy, r_O.z, c_ayz * r_O.y);
            c_b0z = fmaf(-c_ayz, r_O.z, c_azz * r_O.y);
            c_b1x = fmaf(c_axx, r_O.z, -c_axz * r_O.x);
            c_b1y = -c_ayz * r_O.x;
            c_b1z = fmaf(c_axz, r_O.z, -c_azz * r_O.x);
            c_b2x = -c_axx * r_O.y;
            c_b2y =  c_ayy * r_O.x;
            float c_b2z = -(c_b0x + c_b1y);
            c_e00 = fmaf(-r_O.z, c_b0y,  r_O.y * c_b0z);
            c_e11 = fmaf( r_O.z, c_b1x, -r_O.x * c_b1z);
            c_e22 = fmaf(-r_O.y, c_b2x,  r_O.x * c_b2y);
            c_e01 = fmaf(-r_O.z, c_b1y,  r_O.y * c_b1z);
            c_e02 = fmaf(-r_O.z, c_b2y,  r_O.y * c_b2z);
            c_e12 = fmaf( r_O.z, c_b2x, -r_O.x * c_b2z);
        }
    }

    int mc;
    uint32_t pm = g1_peer_pack(my_b, lane, mc);

    // Batch 1 (10 floats/body): general zero-atomic peer-tree reduction!
    G1_PEER_REDUCE_10(pm, mc, c_axx, c_ayy, c_azz, c_axz, c_ayz, c_e00, c_e11, c_e22, c_e01, c_e02);

    const int zlim1 = upper_clean_geom ? (13 * 10) : (G1_NB * 10);
    for (int base = 0; G1_UNIFORM(base < zlim1); base += 32) {
        int i = base + lane;
        if (i < zlim1) K_dst[i] = 0.0f;
    }
    g1_syncwarp();
    if (G1_PEER_IS_LEADER(pm)) {
        float* dst = K_dst + my_b * 10;
        dst[0] = c_axx; dst[1] = c_ayy; dst[2] = c_azz; dst[3] = c_axz; dst[4] = c_ayz;
        dst[5] = c_e00; dst[6] = c_e11; dst[7] = c_e22; dst[8] = c_e01; dst[9] = c_e02;
    }
    g1_syncwarp();

    if (G1_UNIFORM(n_contacts > 32)) {
        int ci = 32 + lane;
        int b1 = -1;
        float t_axx = 0.0f, t_ayy = 0.0f, t_azz = 0.0f, t_axz = 0.0f, t_ayz = 0.0f;
        float t_e00 = 0.0f, t_e11 = 0.0f, t_e22 = 0.0f, t_e01 = 0.0f, t_e02 = 0.0f;
        if (ci < n_contacts) {
            NewtonContact nc = s.cons[ci];
            b1 = (int)((nc.pt_body >> 8) & 255u);
            uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
            float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
            float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
            float3 vp = v3_add(v3_make(Vc_p[b1][0], Vc_p[b1][1], Vc_p[b1][2]),
                               v3_cross(v3_make(Wc_p[b1][0], Wc_p[b1][1], Wc_p[b1][2]), r_c));
            float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);
            float a0 = ((nc.bn0 + nc.bt0) > (vn + mvt0)) ? 1.0f : 0.0f;
            float a1 = ((nc.bn0 - nc.bt0) > (vn - mvt0)) ? 1.0f : 0.0f;
            float a2 = ((nc.bn0 + nc.bt1) > (vn + mvt1)) ? 1.0f : 0.0f;
            float a3 = ((nc.bn0 - nc.bt1) > (vn - mvt1)) ? 1.0f : 0.0f;
            float s_all = a0 + a1 + a2 + a3;
            if (s_all > 0.0f) {
                float3 r_O = v3_make(s.X[b1][0] - O.x + r_c.x, s.X[b1][1] - O.y + r_c.y, s.X[b1][2] - O.z + r_c.z);
                float De = nc.De, Dmu = De * mu, Dmu2 = Dmu * mu;
                t_axx = Dmu2 * (a2 + a3); t_ayy = Dmu2 * (a0 + a1); t_azz = De * s_all;
                t_ayz = Dmu * (a0 - a1);  t_axz = -Dmu * (a2 - a3);
                float3 b0 = v3_make(t_axz * r_O.y, fmaf(-t_ayy, r_O.z, t_ayz * r_O.y), fmaf(-t_ayz, r_O.z, t_azz * r_O.y));
                float3 rb1 = v3_make(fmaf(t_axx, r_O.z, -t_axz * r_O.x), -t_ayz * r_O.x, fmaf(t_axz, r_O.z, -t_azz * r_O.x));
                float b2x = -t_axx * r_O.y, b2y = t_ayy * r_O.x, b2z = -(b0.x + rb1.y);
                t_e00 = fmaf(-r_O.z, b0.y,  r_O.y * b0.z);
                t_e11 = fmaf( r_O.z, rb1.x, -r_O.x * rb1.z);
                t_e22 = fmaf(-r_O.y, b2x,   r_O.x * b2y);
                t_e01 = fmaf(-r_O.z, rb1.y, r_O.y * rb1.z);
                t_e02 = fmaf(-r_O.z, b2y,   r_O.y * b2z);
            }
        }
        int mc1;
        uint32_t pm1 = g1_peer_pack(b1, lane, mc1);
        G1_PEER_REDUCE_10(pm1, mc1, t_axx, t_ayy, t_azz, t_axz, t_ayz, t_e00, t_e11, t_e22, t_e01, t_e02);
        if (G1_PEER_IS_LEADER(pm1)) {
            float* dst = K_dst + b1 * 10;
            dst[0] += t_axx; dst[1] += t_ayy; dst[2] += t_azz; dst[3] += t_axz; dst[4] += t_ayz;
            dst[5] += t_e00; dst[6] += t_e11; dst[7] += t_e22; dst[8] += t_e01; dst[9] += t_e02;
        }
        g1_syncwarp();
    }

    float a_xx = (lane < nb) ? K_dst[lane * 10 + 0] : 0.0f;
    float a_yy = (lane < nb) ? K_dst[lane * 10 + 1] : 0.0f;
    float a_zz = (lane < nb) ? K_dst[lane * 10 + 2] : 0.0f;
    float a_xz = (lane < nb) ? K_dst[lane * 10 + 3] : 0.0f;
    float a_yz = (lane < nb) ? K_dst[lane * 10 + 4] : 0.0f;
    float e00  = (lane < nb) ? K_dst[lane * 10 + 5] : 0.0f;
    float e11  = (lane < nb) ? K_dst[lane * 10 + 6] : 0.0f;
    float e22  = (lane < nb) ? K_dst[lane * 10 + 7] : 0.0f;
    float e01  = (lane < nb) ? K_dst[lane * 10 + 8] : 0.0f;
    float e02  = (lane < nb) ? K_dst[lane * 10 + 9] : 0.0f;
    g1_syncwarp();

    // Batch 2 (9 floats/body): reuse packed `pm` & `mc`!
    G1_PEER_REDUCE_9(pm, mc, c_e12, c_b0x, c_b0y, c_b0z, c_b1x, c_b1y, c_b1z, c_b2x, c_b2y);

    const int zlim2 = upper_clean_geom ? (13 * 9) : (G1_NB * 9);
    for (int base = 0; G1_UNIFORM(base < zlim2); base += 32) {
        int i = base + lane;
        if (i < zlim2) K_dst[i] = 0.0f;
    }
    g1_syncwarp();
    if (G1_PEER_IS_LEADER(pm)) {
        float* dst = K_dst + my_b * 9;
        dst[0] = c_e12;
        dst[1] = c_b0x; dst[2] = c_b0y; dst[3] = c_b0z;
        dst[4] = c_b1x; dst[5] = c_b1y; dst[6] = c_b1z;
        dst[7] = c_b2x; dst[8] = c_b2y;
    }
    g1_syncwarp();

    if (G1_UNIFORM(n_contacts > 32)) {
        int ci = 32 + lane;
        int b1 = -1;
        float t_e12 = 0.0f, t_b0x = 0.0f, t_b0y = 0.0f, t_b0z = 0.0f;
        float t_b1x = 0.0f, t_b1y = 0.0f, t_b1z = 0.0f, t_b2x = 0.0f, t_b2y = 0.0f;
        if (ci < n_contacts) {
            NewtonContact nc = s.cons[ci];
            b1 = (int)((nc.pt_body >> 8) & 255u);
            uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
            float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, mu_floor, floor_prio);
            float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
            float3 vp = v3_add(v3_make(Vc_p[b1][0], Vc_p[b1][1], Vc_p[b1][2]),
                               v3_cross(v3_make(Wc_p[b1][0], Wc_p[b1][1], Wc_p[b1][2]), r_c));
            float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);
            float a0 = ((nc.bn0 + nc.bt0) > (vn + mvt0)) ? 1.0f : 0.0f;
            float a1 = ((nc.bn0 - nc.bt0) > (vn - mvt0)) ? 1.0f : 0.0f;
            float a2 = ((nc.bn0 + nc.bt1) > (vn + mvt1)) ? 1.0f : 0.0f;
            float a3 = ((nc.bn0 - nc.bt1) > (vn - mvt1)) ? 1.0f : 0.0f;
            float s_all = a0 + a1 + a2 + a3;
            if (s_all > 0.0f) {
                float3 r_O = v3_make(s.X[b1][0] - O.x + r_c.x, s.X[b1][1] - O.y + r_c.y, s.X[b1][2] - O.z + r_c.z);
                float De = nc.De, Dmu = De * mu, Dmu2 = Dmu * mu;
                float axx = Dmu2 * (a2 + a3), ayy = Dmu2 * (a0 + a1), azz = De * s_all;
                float ayz = Dmu * (a0 - a1), axz = -Dmu * (a2 - a3);
                t_b0x = axz * r_O.y; t_b0y = fmaf(-ayy, r_O.z, ayz * r_O.y); t_b0z = fmaf(-ayz, r_O.z, azz * r_O.y);
                t_b1x = fmaf(axx, r_O.z, -axz * r_O.x); t_b1y = -ayz * r_O.x; t_b1z = fmaf(axz, r_O.z, -azz * r_O.x);
                t_b2x = -axx * r_O.y; t_b2y = ayy * r_O.x;
                float b2z = -(t_b0x + t_b1y);
                t_e12 = fmaf(r_O.z, t_b2x, -r_O.x * b2z);
            }
        }
        int mc1;
        uint32_t pm1 = g1_peer_pack(b1, lane, mc1);
        G1_PEER_REDUCE_9(pm1, mc1, t_e12, t_b0x, t_b0y, t_b0z, t_b1x, t_b1y, t_b1z, t_b2x, t_b2y);
        if (G1_PEER_IS_LEADER(pm1)) {
            float* dst = K_dst + b1 * 9;
            dst[0] += t_e12;
            dst[1] += t_b0x; dst[2] += t_b0y; dst[3] += t_b0z;
            dst[4] += t_b1x; dst[5] += t_b1y; dst[6] += t_b1z;
            dst[7] += t_b2x; dst[8] += t_b2y;
        }
        g1_syncwarp();
    }

    float e12  = (lane < nb) ? K_dst[lane * 9 + 0] : 0.0f;
    float b0x  = (lane < nb) ? K_dst[lane * 9 + 1] : 0.0f;
    float b0y  = (lane < nb) ? K_dst[lane * 9 + 2] : 0.0f;
    float b0z  = (lane < nb) ? K_dst[lane * 9 + 3] : 0.0f;
    float b1x  = (lane < nb) ? K_dst[lane * 9 + 4] : 0.0f;
    float b1y  = (lane < nb) ? K_dst[lane * 9 + 5] : 0.0f;
    float b1z  = (lane < nb) ? K_dst[lane * 9 + 6] : 0.0f;
    float b2x  = (lane < nb) ? K_dst[lane * 9 + 7] : 0.0f;
    float b2y  = (lane < nb) ? K_dst[lane * 9 + 8] : 0.0f;
    g1_syncwarp();

    // Now K_dst is FREE: initialize K_dst = H_nz (+ upper Schur if fast) + actuator/limit diagonals!
    if (G1_UNIFORM(upper_clean_geom)) {
        for (int p = lane; p < UPPER_ROW_OFF; p += 32) {
            K_dst[p] = (p < 21) ? s.u.p2.mat.fast.H_upper_pel[p] : s.hm.H_nz[p];
        }
        g1_syncwarp();
        if (lane < 12 && my_add_d != 0.0f) K_dst[my_diag_slot] += my_add_d;
    } else {
        for (int p = lane; p < G1_NNZ; p += 32) K_dst[p] = s.hm.H_nz[p];
        g1_syncwarp();
        if (lane < G1_NU && my_add_d != 0.0f) K_dst[my_diag_slot] += my_add_d;
    }

    // Pipelined 30-lane register Kogge-Stone subtree sum (10 + 9 back-to-back -> 0 stalls, 0 SMEM!)
    G1_TREE_MERGE_10(a_xx, a_yy, a_zz, a_xz, a_yz, e00, e11, e22, e01, e02, lane);
    G1_TREE_MERGE_9(e12, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, lane);
    const float3 b0 = v3_make(b0x, b0y, b0z);
    const float3 b1 = v3_make(b1x, b1y, b1z);
    const float3 b2 = v3_make(b2x, b2y, -(b0x + b1y));
    g1_syncwarp(); // ensure K_dst diagonal writes complete before contact projection

    // Single CRBA-style parallel projection of ALL hinges (1..nb-1) into K_dst!
    const bool is_hinge = (lane >= 1 && lane < nb);
    float3 wi = v3_zero(), vi = v3_zero(), fi = v3_zero(), ni = v3_zero();
    int ro = 0, nnz = 0;
    if (is_hinge) {
        int b = lane;
        int di = 5 + b;
        ro  = g1_dof_row_off(di);
        nnz = (b <= 6) ? (6 + b) : ((b <= 12) ? b : ((b <= 22) ? (b - 6) : (b - 13)));
        wi  = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
        vi  = v3_cross(wi, v3_make(O.x - s.X[b][0], O.y - s.X[b][1], O.z - s.X[b][2]));
        fi.x = fmaf(a_xx, vi.x, fmaf(a_xz, vi.z, fmaf(b0.x, wi.x, fmaf(b1.x, wi.y, b2.x * wi.z))));
        fi.y = fmaf(a_yy, vi.y, fmaf(a_yz, vi.z, fmaf(b0.y, wi.x, fmaf(b1.y, wi.y, b2.y * wi.z))));
        fi.z = fmaf(a_xz, vi.x, fmaf(a_yz, vi.y, fmaf(a_zz, vi.z, fmaf(b0.z, wi.x, fmaf(b1.z, wi.y, b2.z * wi.z)))));
        ni.x = fmaf(e00, wi.x, fmaf(e01, wi.y, fmaf(e02, wi.z, v3_dot(b0, vi))));
        ni.y = fmaf(e01, wi.x, fmaf(e11, wi.y, fmaf(e12, wi.z, v3_dot(b1, vi))));
        ni.z = fmaf(e02, wi.x, fmaf(e12, wi.y, fmaf(e22, wi.z, v3_dot(b2, vi))));

        K_dst[ro + nnz - 1] += fmaf(vi.x, fi.x, fmaf(vi.y, fi.y, fmaf(vi.z, fi.z,
                               fmaf(wi.x, ni.x, fmaf(wi.y, ni.y, wi.z * ni.z)))));
        K_dst[ro + 0] += fi.x;
        K_dst[ro + 1] += fi.y;
        K_dst[ro + 2] += fi.z;
        float3 ni_loc = q4_rot_inv(Q0_reg, ni);
        K_dst[ro + 3] += ni_loc.x;
        K_dst[ro + 4] += ni_loc.y;
        K_dst[ro + 5] += ni_loc.z;
    }
    // 9 lockstep shuffles project ALL ancestor hinge pairs for ALL 29 hinges simultaneously!
    #pragma unroll
    for (int t = 0; t < 9; ++t) {
        const bool valid = is_hinge && ((6 + t) < (nnz - 1));
        const int anc = valid
            ? ((lane <= 6) ? (1 + t) : ((lane <= 12) ? (7 + t) : ((lane <= 22) ? (13 + t) : ((t < 3) ? (13 + t) : (20 + t)))))
            : 0;
        float wjx = g1_shfl_idx(wi.x, anc);
        float wjy = g1_shfl_idx(wi.y, anc);
        float wjz = g1_shfl_idx(wi.z, anc);
        float vjx = g1_shfl_idx(vi.x, anc);
        float vjy = g1_shfl_idx(vi.y, anc);
        float vjz = g1_shfl_idx(vi.z, anc);
        if (valid) {
            K_dst[ro + 6 + t] += fmaf(wjx, ni.x, fmaf(wjy, ni.y, fmaf(wjz, ni.z,
                                 fmaf(vjx, fi.x, fmaf(vjy, fi.y, vjz * fi.z)))));
        }
    }

    // Pelvis 6x6 block directly from lane 0's G_sub^O[0] (zero extra shuffles!)
    if (lane == 0) {
        K_dst[0] += a_xx;
        K_dst[2] += a_yy;
        K_dst[3] += a_xz;
        K_dst[4] += a_yz;
        K_dst[5] += a_zz;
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
            float3 nc_loc = q4_rot_inv(Q0_reg, nc);
            int i_p = 3 + c;
            int ro_p = (i_p * (i_p + 1)) >> 1;
            K_dst[ro_p + 0] += fc.x;
            K_dst[ro_p + 1] += fc.y;
            K_dst[ro_p + 2] += fc.z;
            K_dst[ro_p + 3] += nc_loc.x;
            if (c >= 1) K_dst[ro_p + 4] += nc_loc.y;
            if (c >= 2) K_dst[ro_p + 5] += nc_loc.z;
        }
    }
    g1_syncwarp();
}

// O(1) Zero-Atomic Pipelined-Register Subtree Contact Gradient from already-evaluated per-lane (my_b, my_Fc, my_Nc) for n_contacts <= 32
__device__ __forceinline__ void g1_contacts_grad_scatter_tree_ni(
    FwdNewtonSmem& s, bool upper_clean_geom,
    int my_b, float3 my_Fc, float3 my_Nc,
    float3 O, float4 Q0_reg, int lane
) {
    float* tmp = upper_clean_geom ? s.u.p2.mat.fast.sub.K_lower : s.u.p2.mat.full.sub.K_full;
    const int nb = upper_clean_geom ? 13 : G1_NB;
    const int zlim = upper_clean_geom ? (13 * 6) : (G1_NB * 6);
    for (int base = 0; G1_UNIFORM(base < zlim); base += 32) {
        int i = base + lane;
        if (i < zlim) tmp[i] = 0.0f;
    }

    float fx = my_Fc.x, fy = my_Fc.y, fz = my_Fc.z;
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    if (my_b >= 0) {
        float3 XmO = v3_make(s.X[my_b][0] - O.x, s.X[my_b][1] - O.y, s.X[my_b][2] - O.z);
        float3 NO_c = v3_add(my_Nc, v3_cross(XmO, my_Fc));
        nx = NO_c.x; ny = NO_c.y; nz = NO_c.z;
    }
    int mc;
    uint32_t pm = g1_peer_pack(my_b, lane, mc);
    G1_PEER_REDUCE_6(pm, mc, fx, fy, fz, nx, ny, nz);
    g1_syncwarp();
    if (G1_PEER_IS_LEADER(pm)) {
        float* d = tmp + my_b * 6;
        d[0] = fx; d[1] = fy; d[2] = fz;
        d[3] = nx; d[4] = ny; d[5] = nz;
    }
    g1_syncwarp();

    fx = (lane < nb) ? tmp[lane * 6 + 0] : 0.0f;
    fy = (lane < nb) ? tmp[lane * 6 + 1] : 0.0f;
    fz = (lane < nb) ? tmp[lane * 6 + 2] : 0.0f;
    nx = (lane < nb) ? tmp[lane * 6 + 3] : 0.0f;
    ny = (lane < nb) ? tmp[lane * 6 + 4] : 0.0f;
    nz = (lane < nb) ? tmp[lane * 6 + 5] : 0.0f;
    G1_TREE_MERGE_6(fx, fy, fz, nx, ny, nz, lane);
    if (lane >= 1 && lane < nb) {
        float3 XmO = v3_make(s.X[lane][0] - O.x, s.X[lane][1] - O.y, s.X[lane][2] - O.z);
        float3 N_at_b = v3_sub(v3_make(nx, ny, nz), v3_cross(XmO, v3_make(fx, fy, fz)));
        float proj = v3_dot(v3_make(s.z[2 + lane][0], s.z[2 + lane][1], s.z[2 + lane][2]), N_at_b);
        s.u.p2.p[5 + lane] -= proj;
    }
    if (lane == 0) {
        s.u.p2.p[0] -= fx;
        s.u.p2.p[1] -= fy;
        s.u.p2.p[2] -= fz;
        float3 N0_loc = q4_rot_inv(Q0_reg, v3_make(nx, ny, nz));
        s.u.p2.p[3] -= N0_loc.x;
        s.u.p2.p[4] -= N0_loc.y;
        s.u.p2.p[5] -= N0_loc.z;
    }
    g1_syncwarp();
}

// Out-of-line helpers for cold paths (keeps hot Newton loop compact inside L1 I-cache with zero spills!)
__device__ __forceinline__ void g1_chol_factor_upper_ni(float* K_pel, float* K_hi, int hi_bias, int lane) {
    g1_tree_chol_factor_upper_split(K_pel, K_hi, hi_bias, lane);
}

__device__ __forceinline__ void g1_cold_init_solve_ni(
    FwdNewtonSmem& s,
    bool   upper_clean_geom,
    float  h,
    float  my_bias0,
    float  my_bias1,
    float  my_v0,
    float  my_v1,
    float  my_vj,
    float  my_alpha,
    float  my_f0,
    float  my_lo,
    float  my_hi,
    int    my_diag_slot,
    int    lane
) {
    constexpr int UPPER_ROW_OFF = 135;
    s.u.p2.p[lane] = -h * my_bias0;
    if (lane < 3) s.u.p2.p[lane + 32] = -h * my_bias1;
    g1_syncwarp();
    if (lane < G1_NU) {
        float htau0 = fminf(fmaxf(fmaf(-my_alpha, my_vj, my_f0), my_lo), my_hi);
        s.u.p2.p[6 + lane] += htau0;
    }
    if (G1_UNIFORM(upper_clean_geom)) {
        if (lane < 21) s.u.p2.mat.fast.H_upper_pel[lane] = s.hm.H_nz[lane];
        for (int p = lane; p < G1_NNZ - UPPER_ROW_OFF; p += 32) {
            s.u.p2.mat.fast.H_upper_hi[p] = s.hm.H_nz[UPPER_ROW_OFF + p];
        }
        g1_syncwarp();
        if (lane >= 12 && lane < G1_NU) s.u.p2.mat.fast.H_upper_hi[my_diag_slot - UPPER_ROW_OFF] += my_alpha;
        g1_syncwarp();
        g1_tree_chol_factor_upper_split(s.u.p2.mat.fast.H_upper_pel, s.u.p2.mat.fast.H_upper_hi, UPPER_ROW_OFF, lane);

        float* K_lo = s.u.p2.mat.fast.sub.K_lower;
        for (int p = lane; p < UPPER_ROW_OFF; p += 32) {
            K_lo[p] = (p < 21) ? s.u.p2.mat.fast.H_upper_pel[p] : s.hm.H_nz[p];
        }
        g1_syncwarp();
        if (lane < 12) K_lo[my_diag_slot] += my_alpha;
        g1_syncwarp();
        g1_chol_factor_lower_and_solve_split(K_lo, s.u.p2.mat.fast.H_upper_hi, s.u.p2.p, lane, UPPER_ROW_OFF);
    } else {
        float* K_fl = s.u.p2.mat.full.sub.K_full;
        for (int p = lane; p < G1_NNZ; p += 32) K_fl[p] = s.hm.H_nz[p];
        g1_syncwarp();
        if (lane < G1_NU) K_fl[my_diag_slot] += my_alpha;
        g1_syncwarp();
        g1_tree_chol_factor_upper_split(K_fl, K_fl, 0, lane);
        g1_chol_factor_lower_and_solve_split(K_fl, K_fl, s.u.p2.p, lane, 0);
    }
    s.v_cur[lane] = my_v0 + s.u.p2.p[lane];
    if (lane < 3) s.v_cur[lane + 32] = my_v1 + s.u.p2.p[lane + 32];
    g1_syncwarp();
}

// ============================================================================
// CORE FUSED MULTI-SUBSTEP PRIMAL-NEWTON FORWARD KERNEL (1 warp = 1 world)
// ============================================================================
template <int WPB>
__global__ void __launch_bounds__(32 * WPB, (WPB == 1) ? 16 : ((WPB == 2) ? 8 : 4))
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

    const G1CudaModel* __restrict__ model = cfg.model;
    FwdNewtonSmem& s = *(reinterpret_cast<FwdNewtonSmem*>(smem_raw) + warp_in_blk);
    const size_t q_base = (size_t)world * G1_NQ;
    const size_t v_base = (size_t)world * G1_NV;
    const size_t u_base = (size_t)world * G1_NU;

    // Failed-row contract:
    //  - clear_ws != 0 resets failed_buf[world] = 0 (aligned with clear_warm_start() / clear_failed()).
    //  - clear_ws == 0 with failed_buf[world] != 0 stays latched failed and deterministically writes
    //    NAN to q_out/v_out, 0 to ws_v_out/iter_out, and G1_FLAG_FAILED to tape_buf (no uninitialized output).
    if (failed_buf != nullptr) {
        if (G1_UNIFORM(clear_ws != 0)) {
            if (lane == 0) failed_buf[world] = 0;
        } else if (G1_UNIFORM(failed_buf[world] != 0)) {
            q_out_buf[q_base + lane] = NAN;
            if (lane + 32 < G1_NQ) q_out_buf[q_base + lane + 32] = NAN;
            v_out_buf[v_base + lane] = NAN;
            if (lane < 3) v_out_buf[v_base + lane + 32] = NAN;
            if (ws_v_out_buf != nullptr) {
                ws_v_out_buf[v_base + lane] = 0.0f;
                if (lane < 3) ws_v_out_buf[v_base + lane + 32] = 0.0f;
            }
            if (lane == 0) {
                if (iter_out_buf != nullptr) iter_out_buf[world] = 0;
                if (cfg.record_tape && tape_buf) {
                    for (int sub = 0; sub < cfg.substeps; ++sub) {
                        tape_buf[(size_t)sub * (size_t)cfg.num_worlds + world].n_contacts_flags = G1_FLAG_FAILED;
                    }
                }
                if (cfg.stats_counters != nullptr) atomicAdd(cfg.stats_counters + 1, 1u);
            }
            return;
        }
    }

    // Load initial state (q, v) into warp registers (my_q0/1, my_v0/1)!
    float my_q0 = q_in_buf[q_base + lane];
    float my_q1 = (lane + 32 < G1_NQ) ? q_in_buf[q_base + lane + 32] : 0.0f;
    float my_v0 = v_in_buf[v_base + lane];
    float my_v1 = (lane < 3) ? v_in_buf[v_base + lane + 32] : 0.0f;

    // Validate ctrl_buf finiteness (re-read L1-cached ctrl_buf in Phase 2 to save live regs -> 0 B stack!)
    {
        float c_chk = (lane < G1_NU) ? ctrl_buf[u_base + lane] : 0.0f;
        if (g1_any(lane < G1_NU && g1_is_nonfinite(c_chk))) {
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
                if (iter_out_buf != nullptr) iter_out_buf[world] = 0;
                if (cfg.record_tape && tape_buf) {
                    for (int sub = 0; sub < cfg.substeps; ++sub) {
                        tape_buf[(size_t)sub * (size_t)cfg.num_worlds + world].n_contacts_flags = G1_FLAG_FAILED;
                    }
                }
                if (cfg.stats_counters != nullptr) atomicAdd(cfg.stats_counters + 1, 1u);
            }
            return;
        }
    }

    // Keep only h and mu_robot live across Phase 1; read cfg.* from cmem[0] & model scalars on demand (0 B stack!)
    const float mu_robot = (mu_robot_buf != nullptr) ? mu_robot_buf[world] : -1.0f;
    const float h = cfg.dt;

    bool use_ws_cur = (cfg.warm_start != 0 && ws_v_in_buf != nullptr && !clear_ws);
    if (G1_UNIFORM(use_ws_cur)) {
        float w0 = ws_v_in_buf[v_base + lane];
        float w1 = (lane < 3) ? ws_v_in_buf[v_base + lane + 32] : 0.0f;
        bool has_nz = g1_any((w0 != 0.0f) || (w1 != 0.0f));
        if (G1_UNIFORM(has_nz)) {
            s.v_cur[lane] = w0;
            if (lane < 3) s.v_cur[lane + 32] = w1;
        } else {
            use_ws_cur = false;
        }
    }
    int last_iters = 0;
    bool any_bad = false;
    int bad_sub = 0;
    g1_syncwarp();

    // ========================================================================
    // MULTI-SUBSTEP LOOP (ZERO global memory round-trips between substeps!)
    // ========================================================================
    for (int sub = 0; sub < cfg.substeps; ++sub) {
        // --------------------------------------------------------------------
        // PHASE 1A: Parallel sincosf + 4-Chain Register-Resident World-Frame FK + 72-pt Narrowphase
        // --------------------------------------------------------------------
        s.u.p1.fk.q[lane] = my_q0;
        if (lane + 32 < G1_NQ) s.u.p1.fk.q[lane + 32] = my_q1;
        s.u.p1.fk.v[lane] = my_v0;
        if (lane < 3) s.u.p1.fk.v[lane + 32] = my_v1;
        g1_syncwarp();

        float4 Q0_reg = q4_norm(make_float4(s.u.p1.fk.q[3], s.u.p1.fk.q[4], s.u.p1.fk.q[5], s.u.p1.fk.q[6]));
        if (lane >= 1 && lane < G1_NB) {
            float s_ang, c_ang;
            g1_sincos_exact(0.5f * s.u.p1.fk.q[6 + lane], s_ang, c_ang);
            s.u.p1.fk.sc[lane][0] = s_ang;
            s.u.p1.fk.sc[lane][1] = c_ang;
        }
        if (lane == 0) {
            const float3 neg_g = (cfg.enable_gravity != 0)
                ? v3_make(-__ldg(&model->gravity_x), -__ldg(&model->gravity_y), -__ldg(&model->gravity_z))
                : v3_zero();
            s.u.p1.fk.Q[0][0] = Q0_reg.x; s.u.p1.fk.Q[0][1] = Q0_reg.y;
            s.u.p1.fk.Q[0][2] = Q0_reg.z; s.u.p1.fk.Q[0][3] = Q0_reg.w;
            s.X[0][0] = s.u.p1.fk.q[0]; s.X[0][1] = s.u.p1.fk.q[1]; s.X[0][2] = s.u.p1.fk.q[2];

            float3 W0 = q4_rot(Q0_reg, v3_make(s.u.p1.fk.v[3], s.u.p1.fk.v[4], s.u.p1.fk.v[5]));
            s.hm.kin.W[0][0]  = W0.x; s.hm.kin.W[0][1]  = W0.y; s.hm.kin.W[0][2]  = W0.z;
            s.hm.kin.AL[0][0] = 0.0f; s.hm.kin.AL[0][1] = 0.0f; s.hm.kin.AL[0][2] = 0.0f;
            s.hm.kin.A[0][0]  = neg_g.x; s.hm.kin.A[0][1] = neg_g.y; s.hm.kin.A[0][2] = neg_g.z;
            s.u.p1.fk.V0[0][0] = s.u.p1.fk.v[0]; s.u.p1.fk.V0[0][1] = s.u.p1.fk.v[1]; s.u.p1.fk.V0[0][2] = s.u.p1.fk.v[2];
            // Pre-populate persistent fast.Wc[0]/Vc[0] (non-overlapping with p1!) for zero-cost warm-start init!
            s.u.p2.mat.fast.Wc[0][0] = W0.x; s.u.p2.mat.fast.Wc[0][1] = W0.y; s.u.p2.mat.fast.Wc[0][2] = W0.z;
            s.u.p2.mat.fast.Vc[0][0] = s.u.p1.fk.v[0]; s.u.p2.mat.fast.Vc[0][1] = s.u.p1.fk.v[1]; s.u.p2.mat.fast.Vc[0][2] = s.u.p1.fk.v[2];

            float3 r0 = q4_col(Q0_reg, 0);
            float3 r1 = q4_col(Q0_reg, 1);
            float3 r2 = q4_col(Q0_reg, 2);
            s.z[0][0] = r0.x; s.z[0][1] = r0.y; s.z[0][2] = r0.z;
            s.z[1][0] = r1.x; s.z[1][1] = r1.y; s.z[1][2] = r1.z;
            s.z[2][0] = r2.x; s.z[2][1] = r2.y; s.z[2][2] = r2.z;
        }
        g1_syncwarp();

        // 4-Chain Lockstep Register-Resident FK (ZERO inner g1_syncwarp()s, ZERO parent SMEM loads!):
        //   lane 0: LLeg  (1..6, 6 bodies) -> also pre-populates persistent fast.Wc/Vc[1..6]!
        //   lane 1: RLeg  (7..12, 6 bodies) -> also pre-populates persistent fast.Wc/Vc[7..12]!
        //   lane 2: Waist (13..15, write) + LArm (16..22, write) (10 bodies)
        //   lane 3: Waist (13..15, regs)  + RArm (23..29, write) (10 bodies)
        if (lane < 4) {
            const float3 neg_g = (cfg.enable_gravity != 0)
                ? v3_make(-__ldg(&model->gravity_x), -__ldg(&model->gravity_y), -__ldg(&model->gravity_z))
                : v3_zero();
            float4 Qp  = Q0_reg;
            float3 Xp  = v3_make(s.u.p1.fk.q[0], s.u.p1.fk.q[1], s.u.p1.fk.q[2]);
            float3 Wp  = q4_rot(Q0_reg, v3_make(s.u.p1.fk.v[3], s.u.p1.fk.v[4], s.u.p1.fk.v[5]));
            float3 ALp = v3_zero();
            float3 Ap  = neg_g;
            float3 Vp  = v3_make(s.u.p1.fk.v[0], s.u.p1.fk.v[1], s.u.p1.fk.v[2]);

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
                float sb = s.u.p1.fk.sc[b][0];
                float cb = s.u.p1.fk.sc[b][1];

                float4 Qj = (p2jq.w == 1.0f) ? Qp : q4_mul(Qp, p2jq);
                float4 Qb = q4_mul_cardinal(Qj, ax, sb, cb);
                float3 r  = q4_rot(Qp, v3_make(p2jp.x, p2jp.y, p2jp.z));
                float3 Xb = v3_add(Xp, r);
                float3 zw = q4_col(Qb, ax);

                float qd = s.u.p1.fk.v[5 + b];
                float3 zqd = v3_scale(zw, qd);
                float3 Wb  = v3_add(Wp, zqd);
                float3 ALb = v3_add(ALp, v3_cross(Wp, zqd));
                float3 w_x_r = v3_cross(Wp, r);
                float3 Ab  = v3_add(v3_add(Ap, v3_cross(ALp, r)), v3_cross(Wp, w_x_r));
                float3 Vb  = v3_add(Vp, w_x_r);

                if (do_write) {
                    s.u.p1.fk.Q[b][0] = Qb.x; s.u.p1.fk.Q[b][1] = Qb.y; s.u.p1.fk.Q[b][2] = Qb.z; s.u.p1.fk.Q[b][3] = Qb.w;
                    s.X[b][0] = Xb.x; s.X[b][1] = Xb.y; s.X[b][2] = Xb.z;
                    s.z[2 + b][0] = zw.x; s.z[2 + b][1] = zw.y; s.z[2 + b][2] = zw.z;
                    s.hm.kin.W[b][0]  = Wb.x;  s.hm.kin.W[b][1]  = Wb.y;  s.hm.kin.W[b][2]  = Wb.z;
                    s.hm.kin.AL[b][0] = ALb.x; s.hm.kin.AL[b][1] = ALb.y; s.hm.kin.AL[b][2] = ALb.z;
                    s.hm.kin.A[b][0]  = Ab.x;  s.hm.kin.A[b][1]  = Ab.y;  s.hm.kin.A[b][2]  = Ab.z;
                    s.u.p1.fk.V0[b][0] = Vb.x; s.u.p1.fk.V0[b][1] = Vb.y; s.u.p1.fk.V0[b][2] = Vb.z;
                    if (lane < 2) {
                        s.u.p2.mat.fast.Wc[b][0] = Wb.x; s.u.p2.mat.fast.Wc[b][1] = Wb.y; s.u.p2.mat.fast.Wc[b][2] = Wb.z;
                        s.u.p2.mat.fast.Vc[b][0] = Vb.x; s.u.p2.mat.fast.Vc[b][1] = Vb.y; s.u.p2.mat.fast.Vc[b][2] = Vb.z;
                    }
                }
                Qp = Qb; Xp = Xb; Wp = Wb; ALp = ALb; Ap = Ab; Vp = Vb;
            }
        }
        g1_syncwarp();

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
        bool con_overflow = false;
        {
            const int   num_pts    = __ldg(&model->num_pts);
            const int   floor_prio = __ldg(&model->floor_priority);
            const float cfm_d0    = __ldg(&model->contact_fm.d0);
            const float cfm_dmax  = __ldg(&model->contact_fm.dmax);
            const float cfm_inv_w = g1_rcp_nr(fmaxf(__ldg(&model->contact_fm.width), 1e-12f));
            const float c_v_con   = g1_rcp_nr(1.0f + h * __ldg(&model->contact_fm.d) * g1_rcp_nr(cfm_dmax));
            const float c_p_con   = c_v_con * (h * __ldg(&model->contact_fm.k)) * g1_rcp_nr(cfm_dmax * cfm_dmax);
            int raw_n_con = 0;
            int my_max_layer = 0;
            uint32_t my_cbmask = 0u;
            for (int base = 0; G1_UNIFORM(base < num_pts); base += 32) {
                int pt_idx = base + lane;
                bool hit = false;
                float3 r_c = v3_zero();
                float pen = 0.0f;
                int b = 0;
                int prio = 0;
                float cp_fric = 0.0f;
                if (pt_idx < num_pts) {
                    float4 cp0 = g1_ldg_cp0(&model->pts[pt_idx]);
                    uint4  cp1 = g1_ldg_cp1(&model->pts[pt_idx]);
                    b = (int)cp1.x;
                    float4 Qb = make_float4(s.u.p1.fk.Q[b][0], s.u.p1.fk.Q[b][1], s.u.p1.fk.Q[b][2], s.u.p1.fk.Q[b][3]);
                    float3 pl = v3_make(cp0.x, cp0.y, cp0.z);
                    pen = s.X[b][2] + v3_dot(q4_row2(Qb), pl) - cp0.w;
                    if (pen < 0.0f) {
                        hit = true;
                        prio = (int)cp1.y;
                        cp_fric = __uint_as_float(cp1.z);
                        float3 p_rel_w = q4_rot(Qb, pl);
                        r_c = v3_make(p_rel_w.x, p_rel_w.y, p_rel_w.z - cp0.w);
                    }
                }
                unsigned mask = g1_ballot(hit);
                if (hit) {
                    int rank = __popc(mask & ((1u << lane) - 1u));
                    int out_idx = raw_n_con + rank;
                    if (out_idx < FWD_MAX_CON) {
                        my_cbmask |= (1u << (uint32_t)b);
                        int depth_b = (b == 0) ? 0 : ((int)__ldg(&model->dof_depth_pos[5 + b]) - 5);
                        if (depth_b > my_max_layer) my_max_layer = depth_b;

                        float3 Vb = v3_make(s.u.p1.fk.V0[b][0], s.u.p1.fk.V0[b][1], s.u.p1.fk.V0[b][2]);
                        float3 Wb = v3_make(s.hm.kin.W[b][0], s.hm.kin.W[b][1], s.hm.kin.W[b][2]);
                        float3 v0_pt = v3_add(Vb, v3_cross(Wb, r_c));
                        float imp = g1_imp_val_fast(cfm_d0, cfm_dmax, cfm_inv_w, pen);
                        float gamma = (1.0f - imp) * c_v_con * g1_rcp_nr(fmaxf(imp, 1e-6f));
                        float mu = g1_contact_mu(prio, cp_fric, mu_robot, cfg.floor_friction, floor_prio);
                        float w0 = __ldg(&model->body_invweight0[b]);
                        float De = 0.5f * g1_rcp_nr(fmaxf(w0 * (1.0f + mu * mu) * gamma, 1e-12f));

                        NewtonContact nc;
                        nc.rx = r_c.x; nc.ry = r_c.y; nc.rz = r_c.z;
                        nc.De = De;
                        nc.bn0 = fmaf(c_v_con, v0_pt.z, -c_p_con * imp * pen);
                        nc.bt0 = c_v_con * mu * v0_pt.y;
                        nc.bt1 = c_v_con * mu * (-v0_pt.x);
                        nc.pt_body = (uint32_t)(pt_idx & 127) | ((uint32_t)b << 8);
                        s.cons[out_idx] = nc;
                    }
                }
                raw_n_con += __popc(mask);
            }
            con_body_mask = g1_redux_or(my_cbmask);
            con_overflow  = G1_UNIFORM(raw_n_con > FWD_MAX_CON);
            int n_con_clamped = (raw_n_con < FWD_MAX_CON) ? raw_n_con : FWD_MAX_CON;
            n_contacts    = g1_uniform_int(n_con_clamped, 7);
            max_con_layer = g1_redux_max(my_max_layer);
        }
        g1_syncwarp();

        // --------------------------------------------------------------------
        // PHASE 1B: Merged World-Frame RNE Local Forces (F, N) + Spatial Inertia J (single pass!)
        // --------------------------------------------------------------------
        const float3 O = v3_make(s.X[0][0], s.X[0][1], s.X[0][2]);
        float J_reg[10];
        float3 Fb_reg = v3_zero(), Nb_reg = v3_zero();
        if (lane < G1_NB) {
            float m0 = __ldg(&model->mass[lane]);
            float m = m0;
            float4 cl = g1_ldg_f4(&model->com_local[lane]);
            float3 com_b = v3_make(cl.x, cl.y, cl.z);
            float4 dI = g1_ldg_f4(&model->diag_inertia[lane]);
            if (lane == __ldg(&model->torso_body_idx)) {
                if (com_off_buf != nullptr) {
                    com_b.x += com_off_buf[(size_t)world * 3 + 0];
                    com_b.y += com_off_buf[(size_t)world * 3 + 1];
                    com_b.z += com_off_buf[(size_t)world * 3 + 2];
                }
                if (cfg.mass_add_buf != nullptr) {
                    float dm = cfg.mass_add_buf[world];
                    if (dm != 0.0f) {
                        m = fmaxf(m0 + dm, 0.5f);
                        float isc = m / m0;
                        dI.x *= isc; dI.y *= isc; dI.z *= isc;
                    }
                }
            }
            float4 iq = g1_ldg_f4(&model->iquat[lane]);
            float4 Qb = make_float4(s.u.p1.fk.Q[lane][0], s.u.p1.fk.Q[lane][1], s.u.p1.fk.Q[lane][2], s.u.p1.fk.Q[lane][3]);
            float3 Xb = v3_make(s.X[lane][0], s.X[lane][1], s.X[lane][2]);
            float3 Wb  = v3_make(s.hm.kin.W[lane][0], s.hm.kin.W[lane][1], s.hm.kin.W[lane][2]);
            float3 ALb = v3_make(s.hm.kin.AL[lane][0], s.hm.kin.AL[lane][1], s.hm.kin.AL[lane][2]);
            float3 Ab  = v3_make(s.hm.kin.A[lane][0], s.hm.kin.A[lane][1], s.hm.kin.A[lane][2]);

            float3 cw = q4_rot(Qb, com_b);
            float3 ac = v3_add(v3_add(Ab, v3_cross(ALb, cw)), v3_cross(Wb, v3_cross(Wb, cw)));
            float3 Fb = v3_scale(ac, m);

            float4 qi = q4_mul(Qb, make_float4(iq.x, iq.y, iq.z, iq.w));
            float3 r0 = q4_col(qi, 0);
            float3 r1 = q4_col(qi, 1);
            float3 r2 = q4_col(qi, 2);

            float3 w_i  = v3_make(v3_dot(r0, Wb),  v3_dot(r1, Wb),  v3_dot(r2, Wb));
            float3 al_i = v3_make(v3_dot(r0, ALb), v3_dot(r1, ALb), v3_dot(r2, ALb));
            float3 Iw_i = v3_make(dI.x * w_i.x, dI.y * w_i.y, dI.z * w_i.z);
            float3 tau_i = v3_add(v3_make(dI.x * al_i.x, dI.y * al_i.y, dI.z * al_i.z), v3_cross(w_i, Iw_i));
            float3 tau_w = v3_fma(r2, tau_i.z, v3_fma(r1, tau_i.y, v3_scale(r0, tau_i.x)));
            float3 Nb = v3_add(tau_w, v3_cross(cw, Fb));

            Fb_reg = Fb;
            Nb_reg = Nb;

            float3 c = v3_sub(v3_add(Xb, cw), O);
            float I00 = dI.x * r0.x * r0.x + dI.y * r1.x * r1.x + dI.z * r2.x * r2.x;
            float I11 = dI.x * r0.y * r0.y + dI.y * r1.y * r1.y + dI.z * r2.y * r2.y;
            float I22 = dI.x * r0.z * r0.z + dI.y * r1.z * r1.z + dI.z * r2.z * r2.z;
            float I01 = dI.x * r0.x * r0.y + dI.y * r1.x * r1.y + dI.z * r2.x * r2.y;
            float I02 = dI.x * r0.x * r0.z + dI.y * r1.x * r1.z + dI.z * r2.x * r2.z;
            float I12 = dI.x * r0.y * r0.z + dI.y * r1.y * r1.z + dI.z * r2.y * r2.z;

            J_reg[0] = I00 + m * (c.y * c.y + c.z * c.z);
            J_reg[1] = I11 + m * (c.x * c.x + c.z * c.z);
            J_reg[2] = I22 + m * (c.x * c.x + c.y * c.y);
            J_reg[3] = I01 - m * c.x * c.y;
            J_reg[4] = I02 - m * c.x * c.z;
            J_reg[5] = I12 - m * c.y * c.z;
            J_reg[6] = m * c.x;
            J_reg[7] = m * c.y;
            J_reg[8] = m * c.z;
            J_reg[9] = m;
        }
        g1_syncwarp();
        // <--- s.u.p1.fk and s.hm.kin (W, AL, A) are now DEAD! Write s.hm.rne.{F,N} and s.u.p1.J!
        if (lane < G1_NB) {
            s.hm.rne.F[lane][0] = Fb_reg.x; s.hm.rne.F[lane][1] = Fb_reg.y; s.hm.rne.F[lane][2] = Fb_reg.z;
            s.hm.rne.N[lane][0] = Nb_reg.x; s.hm.rne.N[lane][1] = Nb_reg.y; s.hm.rne.N[lane][2] = Nb_reg.z;
            #pragma unroll
            for (int k = 0; k < 10; ++k) s.u.p1.J[lane][k] = J_reg[k];
        }
        g1_syncwarp();

        // Reverse-layer parallel RNE + CRBA upward accumulation (4-Chain Register-Resident Sweep, 2 g1_syncwarp()s!)
        if (lane < 4) {
            const int b_leaf = (lane == 0) ? 6 : ((lane == 1) ? 12 : ((lane == 2) ? 22 : 29));
            const int len    = (lane < 2) ? 6 : 7;
            float3 Facc = v3_make(s.hm.rne.F[b_leaf][0], s.hm.rne.F[b_leaf][1], s.hm.rne.F[b_leaf][2]);
            float3 Nacc = v3_make(s.hm.rne.N[b_leaf][0], s.hm.rne.N[b_leaf][1], s.hm.rne.N[b_leaf][2]);
            float3 Xch  = v3_make(s.X[b_leaf][0], s.X[b_leaf][1], s.X[b_leaf][2]);
            float Jacc[10];
            #pragma unroll
            for (int k = 0; k < 10; ++k) Jacc[k] = s.u.p1.J[b_leaf][k];
            s.hm.rne.bias[5 + b_leaf] = v3_dot(v3_make(s.z[2 + b_leaf][0], s.z[2 + b_leaf][1], s.z[2 + b_leaf][2]), Nacc);

            for (int step = 1; step < len; ++step) {
                int b = b_leaf - step;
                float3 Xb = v3_make(s.X[b][0], s.X[b][1], s.X[b][2]);
                float3 r  = v3_sub(Xch, Xb);
                Nacc = v3_add(v3_make(s.hm.rne.N[b][0], s.hm.rne.N[b][1], s.hm.rne.N[b][2]),
                              v3_add(Nacc, v3_cross(r, Facc)));
                Facc = v3_add(v3_make(s.hm.rne.F[b][0], s.hm.rne.F[b][1], s.hm.rne.F[b][2]), Facc);
                #pragma unroll
                for (int k = 0; k < 10; ++k) {
                    Jacc[k] += s.u.p1.J[b][k];
                    s.u.p1.J[b][k] = Jacc[k];
                }
                s.hm.rne.bias[5 + b] = v3_dot(v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]), Nacc);
                Xch = Xb;
            }
            const int b_root = b_leaf - (len - 1);
            s.hm.rne.F[b_root][0] = Facc.x; s.hm.rne.F[b_root][1] = Facc.y; s.hm.rne.F[b_root][2] = Facc.z;
            s.hm.rne.N[b_root][0] = Nacc.x; s.hm.rne.N[b_root][1] = Nacc.y; s.hm.rne.N[b_root][2] = Nacc.z;
        }
        g1_syncwarp();

        if (lane == 0) {
            // Torso b=15: merge LArm root (16) + RArm root (23), then sweep Waist 15 -> 14 -> 13 -> Pelvis 0!
            float3 X15 = v3_make(s.X[15][0], s.X[15][1], s.X[15][2]);
            float3 Facc = v3_make(s.hm.rne.F[15][0], s.hm.rne.F[15][1], s.hm.rne.F[15][2]);
            float3 Nacc = v3_make(s.hm.rne.N[15][0], s.hm.rne.N[15][1], s.hm.rne.N[15][2]);
            float Jacc[10];
            #pragma unroll
            for (int k = 0; k < 10; ++k) Jacc[k] = s.u.p1.J[15][k];

            auto add_child = [&](int ch, float3 Xparent) {
                float3 Fch = v3_make(s.hm.rne.F[ch][0], s.hm.rne.F[ch][1], s.hm.rne.F[ch][2]);
                float3 Nch = v3_make(s.hm.rne.N[ch][0], s.hm.rne.N[ch][1], s.hm.rne.N[ch][2]);
                float3 r   = v3_sub(v3_make(s.X[ch][0], s.X[ch][1], s.X[ch][2]), Xparent);
                Facc = v3_add(Facc, Fch);
                Nacc = v3_add(Nacc, v3_add(Nch, v3_cross(r, Fch)));
                #pragma unroll
                for (int k = 0; k < 10; ++k) Jacc[k] += s.u.p1.J[ch][k];
            };
            add_child(16, X15);
            add_child(23, X15);
            #pragma unroll
            for (int k = 0; k < 10; ++k) s.u.p1.J[15][k] = Jacc[k];
            s.hm.rne.bias[20] = v3_dot(v3_make(s.z[17][0], s.z[17][1], s.z[17][2]), Nacc);

            float3 Xch = X15;
            #pragma unroll
            for (int b = 14; b >= 13; --b) {
                float3 Xb = v3_make(s.X[b][0], s.X[b][1], s.X[b][2]);
                float3 r  = v3_sub(Xch, Xb);
                Nacc = v3_add(v3_make(s.hm.rne.N[b][0], s.hm.rne.N[b][1], s.hm.rne.N[b][2]),
                              v3_add(Nacc, v3_cross(r, Facc)));
                Facc = v3_add(v3_make(s.hm.rne.F[b][0], s.hm.rne.F[b][1], s.hm.rne.F[b][2]), Facc);
                #pragma unroll
                for (int k = 0; k < 10; ++k) {
                    Jacc[k] += s.u.p1.J[b][k];
                    s.u.p1.J[b][k] = Jacc[k];
                }
                s.hm.rne.bias[5 + b] = v3_dot(v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]), Nacc);
                Xch = Xb;
            }

            // Pelvis b=0: merge Waist (13, already in Facc/Nacc/Jacc) + LLeg (1) + RLeg (7)
            float3 r13 = v3_sub(Xch, O);
            Nacc = v3_add(v3_make(s.hm.rne.N[0][0], s.hm.rne.N[0][1], s.hm.rne.N[0][2]),
                          v3_add(Nacc, v3_cross(r13, Facc)));
            Facc = v3_add(v3_make(s.hm.rne.F[0][0], s.hm.rne.F[0][1], s.hm.rne.F[0][2]), Facc);
            #pragma unroll
            for (int k = 0; k < 10; ++k) Jacc[k] += s.u.p1.J[0][k];
            add_child(1, O);
            add_child(7, O);
            #pragma unroll
            for (int k = 0; k < 10; ++k) s.u.p1.J[0][k] = Jacc[k];

            s.hm.rne.bias[0] = Facc.x;
            s.hm.rne.bias[1] = Facc.y;
            s.hm.rne.bias[2] = Facc.z;
            float3 N0_loc = q4_rot_inv(Q0_reg, Nacc);
            s.hm.rne.bias[3] = N0_loc.x;
            s.hm.rne.bias[4] = N0_loc.y;
            s.hm.rne.bias[5] = N0_loc.z;
        }
        g1_syncwarp();

                float my_bias0 = s.hm.rne.bias[lane];
        float my_bias1 = (lane < 3) ? s.hm.rne.bias[lane + 32] : 0.0f;
        g1_syncwarp();
        // Fill H(q) directly into exact 341-nnz tree-packed s.hm.H_nz (register-shuffled ancestors, ZERO LDGs!)
        {
            const bool is_hinge = (lane >= 1 && lane < G1_NB);
            float3 wi = v3_zero(), vi = v3_zero(), ni = v3_zero(), fi = v3_zero();
            int ro = 0, nnz = 0;
            if (is_hinge) {
                int b = lane;
                int di = 5 + b;
                ro  = g1_dof_row_off(di);
                nnz = (b <= 6) ? (6 + b) : ((b <= 12) ? b : ((b <= 22) ? (b - 6) : (b - 13)));
                wi  = v3_make(s.z[2 + b][0], s.z[2 + b][1], s.z[2 + b][2]);
                vi  = v3_cross(wi, v3_sub(O, v3_make(s.X[b][0], s.X[b][1], s.X[b][2])));
                g1_apply_inertia(s.u.p1.J[b], wi, vi, ni, fi);

                s.hm.H_nz[ro + nnz - 1] = v3_dot(wi, ni) + v3_dot(vi, fi) + __ldg(&model->dof_armature[di]);
                s.hm.H_nz[ro + 0] = fi.x;
                s.hm.H_nz[ro + 1] = fi.y;
                s.hm.H_nz[ro + 2] = fi.z;
                float3 ni_loc = q4_rot_inv(Q0_reg, ni);
                s.hm.H_nz[ro + 3] = ni_loc.x;
                s.hm.H_nz[ro + 4] = ni_loc.y;
                s.hm.H_nz[ro + 5] = ni_loc.z;
            }
            // Share (wi, vi) across lanes via __shfl_sync for all ancestor hinge slots 6 .. nnz-2 (max 9)!
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                const bool valid = is_hinge && ((6 + t) < (nnz - 1));
                const int anc = valid
                    ? ((lane <= 6) ? (1 + t) : ((lane <= 12) ? (7 + t) : ((lane <= 22) ? (13 + t) : ((t < 3) ? (13 + t) : (20 + t)))))
                    : 0;
                float wjx = g1_shfl_idx(wi.x, anc);
                float wjy = g1_shfl_idx(wi.y, anc);
                float wjz = g1_shfl_idx(wi.z, anc);
                float vjx = g1_shfl_idx(vi.x, anc);
                float vjy = g1_shfl_idx(vi.y, anc);
                float vjz = g1_shfl_idx(vi.z, anc);
                if (valid) {
                    s.hm.H_nz[ro + 6 + t] = fmaf(wjx, ni.x, fmaf(wjy, ni.y, fmaf(wjz, ni.z,
                                            fmaf(vjx, fi.x, fmaf(vjy, fi.y, vjz * fi.z)))));
                }
            }
        }
        if (lane < 6) {
            float3 wi = (lane < 3) ? v3_zero() : v3_make(s.z[lane - 3][0], s.z[lane - 3][1], s.z[lane - 3][2]);
            float3 vi = (lane == 0) ? v3_make(1.0f, 0.0f, 0.0f)
                      : (lane == 1) ? v3_make(0.0f, 1.0f, 0.0f)
                      : (lane == 2) ? v3_make(0.0f, 0.0f, 1.0f) : v3_zero();
            float3 ni, fi;
            g1_apply_inertia(s.u.p1.J[0], wi, vi, ni, fi);
            int ro = (lane * (lane + 1)) >> 1;
            if (lane >= 0) s.hm.H_nz[ro + 0] = fi.x;
            if (lane >= 1) s.hm.H_nz[ro + 1] = fi.y;
            if (lane >= 2) s.hm.H_nz[ro + 2] = fi.z;
            if (lane >= 3) {
                float3 ni_loc = q4_rot_inv(Q0_reg, ni);
                s.hm.H_nz[ro + 3] = ni_loc.x;
                if (lane >= 4) s.hm.H_nz[ro + 4] = ni_loc.y;
                if (lane >= 5) s.hm.H_nz[ro + 5] = ni_loc.z;
            }
            s.hm.H_nz[ro + lane] += __ldg(&model->dof_armature[lane]);
        }
        g1_syncwarp();
        // <--- PHASE 1 ENDS! s.u.p1 is DEAD!

        // Optional debug export of dense H and bias
        if (G1_UNIFORM(dbg_H_buf && sub == 0)) {
            size_t hb = (size_t)world * G1_NV * G1_NV;
            for (int k = lane; k < G1_NV * G1_NV; k += 32) dbg_H_buf[hb + k] = 0.0f;
            g1_syncwarp();
            for (int p = lane; p < G1_NNZ; p += 32) {
                uint16_t ij = __ldg(&model->nz_ij[p]);
                int i = (int)(ij >> 8), j = (int)(ij & 0xFFu);
                float val = s.hm.H_nz[p];
                dbg_H_buf[hb + i * G1_NV + j] = val;
                dbg_H_buf[hb + j * G1_NV + i] = val;
            }
        }
        if (dbg_bias_buf && sub == 0) {
            size_t bb = (size_t)world * G1_NV;
            dbg_bias_buf[bb + lane] = my_bias0;
            if (lane < 3) dbg_bias_buf[bb + lane + 32] = my_bias1;
        }

        // --------------------------------------------------------------------
        // PHASE 2: Primal Convex Newton Solver (Upper-Body Pre-Eliminated + Atomic-Free Contacts)
        // --------------------------------------------------------------------
        const float my_qj_lo = g1_shfl_idx(my_q0, (lane < 25) ? (lane + 7) : 0);
        const float my_qj_hi = g1_shfl_idx(my_q1, (lane >= 25 && lane < 29) ? (lane - 25) : 0);
        const float my_qj    = (lane < 25) ? my_qj_lo : my_qj_hi;
        const float my_vj_lo = g1_shfl_idx(my_v0, (lane < 26) ? (lane + 6) : 0);
        const float my_vj_hi = g1_shfl_idx(my_v1, (lane >= 26 && lane < 29) ? (lane - 26) : 0);
        const float my_vj    = (lane < 26) ? my_vj_lo : my_vj_hi;

        float my_f0 = 0.0f, my_alpha = 0.0f, my_lo = 0.0f, my_hi = 0.0f;
        int my_diag_slot = 0;
        if (lane < G1_NU) {
            float kp = __ldg(&model->act_kp[lane]);
            float kv = __ldg(&model->act_kv[lane]);
            if (cfg.kp_scale_buf != nullptr) kp *= cfg.kp_scale_buf[u_base + lane];
            if (cfg.kd_scale_buf != nullptr) kv *= cfg.kd_scale_buf[u_base + lane];
            float ce = fmaxf(kv + ((cfg.use_implicit_stiffness != 0) ? (h * kp) : 0.0f), 1e-6f);
            my_alpha = h * ce;
            my_lo    = h * __ldg(&model->act_fmin[lane]);
            my_hi    = h * __ldg(&model->act_fmax[lane]);
            my_f0    = h * kp * (ctrl_buf[u_base + lane] - my_qj);
            int d = 6 + lane;
            int nnz_d = (lane < 6) ? (7 + lane) : ((lane < 12) ? (1 + lane) : ((lane < 22) ? (lane - 5) : (lane - 12)));
            my_diag_slot = g1_dof_row_off(d) + nnz_d - 1;
        }

        // Evaluate violated joint limits (kept in registers -> ZERO SMEM!)
        bool has_lim = false, lim_is_lo = false;
        float my_lim_Dl = 0.0f, my_lim_bu = 0.0f;
        if (lane < G1_NLIM) {
            float qp = my_qj;
            float lo = __ldg(&model->lim_lo[lane]);
            float hi = __ldg(&model->lim_hi[lane]);
            float pos_err = 0.0f;
            if (qp < lo)      { pos_err = qp - lo; has_lim = true; lim_is_lo = true; }
            else if (qp > hi) { pos_err = qp - hi; has_lim = true; lim_is_lo = false; }
            if (has_lim) {
                const float lfm_d0    = __ldg(&model->limit_fm.d0);
                const float lfm_dmax  = __ldg(&model->limit_fm.dmax);
                const float lfm_inv_w = g1_rcp_nr(fmaxf(__ldg(&model->limit_fm.width), 1e-12f));
                const float c_v_lim   = g1_rcp_nr(1.0f + h * __ldg(&model->limit_fm.d) * g1_rcp_nr(lfm_dmax));
                const float c_p_lim   = c_v_lim * (h * __ldg(&model->limit_fm.k)) * g1_rcp_nr(lfm_dmax * lfm_dmax);
                float imp = g1_imp_val_fast(lfm_d0, lfm_dmax, lfm_inv_w, pos_err);
                float gamma = (1.0f - imp) * c_v_lim * g1_rcp_nr(fmaxf(imp, 1e-6f));
                int d = 6 + lane;
                my_lim_Dl = g1_rcp_nr(fmaxf(__ldg(&model->dof_invweight0[d]) * gamma, 1e-12f));
                my_lim_bu = fmaf(c_v_lim, my_vj, -c_p_lim * imp * pos_err);
            }
        }
        const uint32_t lim_lo_mask   = g1_ballot(has_lim && lim_is_lo);

        // Generalized upper-body Schur pre-elimination (k = 34..18: arms + waist = 69.2% of Cholesky flops!)
        // Handles ALL upper-body joint limits (waist_roll/pitch!) & actuator clamps via 2-mask exact caching!
        constexpr int UPPER_ROW_OFF = 135;
        const bool upper_clean_geom = G1_UNIFORM((con_body_mask >> 13) == 0u);
        const uint32_t lleg_con_m = con_body_mask & 0x7Eu;
        const uint32_t rleg_con_m = con_body_mask & 0x1F80u;
        const bool fast_2foot = G1_UNIFORM(upper_clean_geom
                             && ((lleg_con_m & (lleg_con_m - 1u)) == 0u)
                             && ((rleg_con_m & (rleg_con_m - 1u)) == 0u));
        uint32_t cached_u_act = 0xFFFFFFFFu;
        uint32_t cached_u_lim = 0xFFFFFFFFu;

        // Pointers into compact aliased layout (fast: 13 bodies, full: 30 bodies)
        float (*Wc_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.Wc : s.u.p2.mat.full.Wc;
        float (*Vc_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.Vc : s.u.p2.mat.full.Vc;
        float (*Wp_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.sub.ls.Wp : s.u.p2.mat.full.sub.ls.Wp;
        float (*Vp_p)[3] = upper_clean_geom ? s.u.p2.mat.fast.sub.ls.Vp : s.u.p2.mat.full.sub.ls.Vp;
        float* Hp_p      = upper_clean_geom ? s.u.p2.mat.fast.sub.ls.Hp : s.u.p2.mat.full.sub.ls.Hp;
        const int n_twist_bodies = upper_clean_geom ? 13 : G1_NB;

        // Initial guess v_cur: warm-start from previous v_star OR out-of-line cold-start solve!
        if (G1_UNIFORM(!use_ws_cur)) {
            g1_cold_init_solve_ni(s, upper_clean_geom, h, my_bias0, my_bias1, my_v0, my_v1, my_vj, my_alpha, my_f0, my_lo, my_hi, my_diag_slot, lane);
            if (G1_UNIFORM(upper_clean_geom)) { cached_u_act = 0x1FFFFu; cached_u_lim = 0u; }
        }

        // Initialize incremental g_dyn = H * (v_cur - v) + h * bias in (my_bias0, my_bias1) registers!
        bool v_unchanged;
        {
            float dv0 = s.v_cur[lane] - my_v0;
            float dv1 = (lane < 3) ? (s.v_cur[lane + 32] - my_v1) : 0.0f;
            v_unchanged = g1_all(dv0 == 0.0f && dv1 == 0.0f);
            if (G1_UNIFORM(v_unchanged)) {
                my_bias0 *= h;
                if (lane < 3) my_bias1 *= h;
            } else {
                s.u.p2.p[lane] = dv0;
                if (lane < 3) s.u.p2.p[lane + 32] = dv1;
                g1_syncwarp();
                g1_tree_matvec(*model, s.hm.H_nz, s.u.p2.p, Hp_p, lane);
                my_bias0 = fmaf(h, my_bias0, Hp_p[lane]);
                if (lane < 3) my_bias1 = fmaf(h, my_bias1, Hp_p[lane + 32]);
            }
            g1_syncwarp();
        }

        // Only compute initial (Wc, Vc) if NOT already pre-populated by Phase 1A FK!
        if (G1_UNIFORM(n_contacts > 0 && !(v_unchanged && upper_clean_geom))) {
            if (G1_UNIFORM(fast_2foot)) {
                g1_body_twist_fast2leg(s.X, s.z, Q0_reg, s.v_cur, con_body_mask, Wc_p, Vc_p, lane);
            } else {
                g1_body_twist_down_layers(*model, s.X, s.z, Q0_reg, s.v_cur, Wc_p, Vc_p, max_con_layer, n_twist_bodies, lane);
            }
        }

        int actual_iters = cfg.max_iterations;
        bool converged = false;

        for (int iter = 0; iter < cfg.max_iterations; ++iter) {
            // 2a. Gradient g = g_dyn - lam_act - lam_lim - J_con^T lam_con stored IN-PLACE in s.u.p2.p!
            s.u.p2.p[lane] = my_bias0;
            if (lane < 3) s.u.p2.p[lane + 32] = my_bias1;
            g1_syncwarp();

            // Actuators & active joint limits (29 lanes in parallel)
            bool act_unclamped = false;
            bool lim_active_now = false;
            uint32_t my_as_bits = 0u; // bits 24..25 = act clamp state (0=free,1=lo,2=hi), bit 26 = lim_active_now
            if (lane < G1_NU) {
                int d = 6 + lane;
                float vd = s.v_cur[d];
                float raw = fmaf(-my_alpha, vd, my_f0);
                float lam = fminf(fmaxf(raw, my_lo), my_hi);
                s.u.p2.p[d] -= lam;
                act_unclamped = (raw > my_lo && raw < my_hi);
                uint32_t astate = (raw <= my_lo) ? 1u : ((raw >= my_hi) ? 2u : 0u);
                my_as_bits = (astate << 24);
                if (has_lim) {
                    float diff = lim_is_lo ? (my_lim_bu - vd) : (vd - my_lim_bu);
                    if (diff > 0.0f) {
                        lim_active_now = true;
                        my_as_bits |= (1u << 26);
                        float f_lim = my_lim_Dl * diff;
                        s.u.p2.p[d] += lim_is_lo ? (-f_lim) : f_lim;
                    }
                }
            }
            const uint32_t cur_u_act = g1_ballot(lane >= 12 && lane < G1_NU && act_unclamped) >> 12;
            const uint32_t cur_u_lim = g1_ballot(lane >= 12 && lane < G1_NU && lim_active_now) >> 12;
            g1_syncwarp();

            // Atomic-free per-body contact wrench projection (single-pass load for n_contacts <= 32 + cached facet mask!)
            uint32_t active_body_mask = 0u;
            uint32_t my_c_meta_fm = my_as_bits; // bits 0..3=fm, 8..15=body, 24..25=act_state, 26=lim_act
            if (G1_UNIFORM(n_contacts > 0)) {
                if (G1_UNIFORM(n_contacts <= 32)) {
                    float3 my_Fc = v3_zero(), my_Nc = v3_zero();
                    int my_b = -1;
                    if (lane < n_contacts) {
                        NewtonContact nc = s.cons[lane];
                        int b = (int)((nc.pt_body >> 8) & 255u);
                        my_b = b;
                        uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
                        float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, cfg.floor_friction, __ldg(&model->floor_priority));
                        float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                        float3 Wb = v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]);
                        float3 Vb = v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]);
                        float3 vp = v3_add(Vb, v3_cross(Wb, r_c));
                        float vn = vp.z, mvt0 = mu * vp.y, mvt1 = mu * (-vp.x);
                        float d0 = (nc.bn0 + nc.bt0) - (vn + mvt0);
                        float d1 = (nc.bn0 - nc.bt0) - (vn - mvt0);
                        float d2 = (nc.bn0 + nc.bt1) - (vn + mvt1);
                        float d3 = (nc.bn0 - nc.bt1) - (vn - mvt1);
                        uint32_t fm = ((d0 > 0.0f) ? 1u : 0u) | ((d1 > 0.0f) ? 2u : 0u)
                                    | ((d2 > 0.0f) ? 4u : 0u) | ((d3 > 0.0f) ? 8u : 0u);
                        my_c_meta_fm |= fm | (nc.pt_body & 0xFF00u);
                        if (fm != 0u) {
                            float De = nc.De;
                            float l0 = (d0 > 0.0f) ? (De * d0) : 0.0f;
                            float l1 = (d1 > 0.0f) ? (De * d1) : 0.0f;
                            float l2 = (d2 > 0.0f) ? (De * d2) : 0.0f;
                            float l3 = (d3 > 0.0f) ? (De * d3) : 0.0f;
                            my_Fc = v3_make(-mu * (l2 - l3), mu * (l0 - l1), l0 + l1 + l2 + l3);
                            my_Nc = v3_cross(r_c, my_Fc);
                        }
                    }
                    active_body_mask = g1_redux_or((my_b >= 0 && (my_c_meta_fm & 0xFu) != 0u) ? (1u << (uint32_t)my_b) : 0u);
                    if (G1_UNIFORM(active_body_mask != 0u)) {
                        if (G1_UNIFORM(__popc(active_body_mask) <= 2)) {
                            uint32_t bmask = active_body_mask;
                            while (G1_UNIFORM(bmask != 0u)) {
                                int b = __ffs((int)bmask) - 1;
                                bmask &= (bmask - 1u);
                                bool hit_b = (my_b == b) && ((my_c_meta_fm & 0xFu) != 0u);
                                float fx = g1_warp_sum(hit_b ? my_Fc.x : 0.0f);
                                float fy = g1_warp_sum(hit_b ? my_Fc.y : 0.0f);
                                float fz = g1_warp_sum(hit_b ? my_Fc.z : 0.0f);
                                float nx = g1_warp_sum(hit_b ? my_Nc.x : 0.0f);
                                float ny = g1_warp_sum(hit_b ? my_Nc.y : 0.0f);
                                float nz = g1_warp_sum(hit_b ? my_Nc.z : 0.0f);
                                // ZERO global LDGs via compile-time G1 ancestor indices!
                                const int nnz = (b == 0) ? 6 : ((b <= 6) ? (6 + b) : ((b <= 12) ? b : ((b <= 22) ? (b - 6) : (b - 13))));
                                if (lane < nnz) {
                                    int d;
                                    float proj;
                                    if (lane < 3) {
                                        d = lane;
                                        proj = (lane == 0) ? fx : ((lane == 1) ? fy : fz);
                                    } else {
                                        if (lane < 6) {
                                            d = lane;
                                        } else {
                                            int t = lane - 6;
                                            d = (b <= 6) ? (6 + t) : ((b <= 12) ? (12 + t) : ((b <= 22) ? (18 + t) : ((t < 3) ? (18 + t) : (25 + t))));
                                        }
                                        int bd = (d < 6) ? 0 : (d - 5);
                                        float3 JW = v3_make(s.z[d - 3][0], s.z[d - 3][1], s.z[d - 3][2]);
                                        float3 rb = v3_make(s.X[b][0] - s.X[bd][0], s.X[b][1] - s.X[bd][1], s.X[b][2] - s.X[bd][2]);
                                        proj = v3_dot(v3_cross(JW, rb), v3_make(fx, fy, fz)) + v3_dot(JW, v3_make(nx, ny, nz));
                                    }
                                    s.u.p2.p[d] -= proj;
                                }
                                g1_syncwarp();
                            }
                        } else {
                            g1_contacts_grad_scatter_tree_ni(
                                s, upper_clean_geom,
                                my_b,
                                my_Fc, my_Nc, O, Q0_reg, lane
                            );
                        }
                    }
                } else {
                    active_body_mask = g1_contacts_grad_tree_ni(
                        model, s, n_contacts, upper_clean_geom, Wc_p, Vc_p, mu_robot, cfg.floor_friction, __ldg(&model->floor_priority), O, Q0_reg, my_c_meta_fm, lane
                    );
                }
            }

            // 2b. Check convergence: max|g| <= tol! (Hold g in 2 registers so s.u.p2.p can be overwritten by p!)
            float my_g0 = s.u.p2.p[lane];
            float my_g1 = (lane < 3) ? s.u.p2.p[lane + 32] : 0.0f;
            float g_abs = fmaxf(fabsf(my_g0), fabsf(my_g1));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) g_abs = fmaxf(g_abs, g1_shfl_xor(g_abs, o));
            if (G1_UNIFORM(g_abs <= fmaxf(cfg.solver_tol, 1e-7f))) {
                actual_iters = iter + 1;
                converged = true;
                break;
            }

            // 2c. Assemble exact SPD Hessian K_nz (compact upper-body Schur cache + O(1) CSTA for >=3 bodies!)
            const float my_add_d = (lane < G1_NU)
                ? ((act_unclamped ? my_alpha : 0.0f) + (lim_active_now ? my_lim_Dl : 0.0f))
                : 0.0f;
            if (G1_UNIFORM(upper_clean_geom && (cur_u_act != cached_u_act || cur_u_lim != cached_u_lim))) {
                if (lane < 21) s.u.p2.mat.fast.H_upper_pel[lane] = s.hm.H_nz[lane];
                for (int p = lane; p < G1_NNZ - UPPER_ROW_OFF; p += 32) {
                    s.u.p2.mat.fast.H_upper_hi[p] = s.hm.H_nz[UPPER_ROW_OFF + p];
                }
                g1_syncwarp();
                if (lane >= 12 && lane < G1_NU && my_add_d != 0.0f) {
                    s.u.p2.mat.fast.H_upper_hi[my_diag_slot - UPPER_ROW_OFF] += my_add_d;
                }
                g1_syncwarp();
                g1_chol_factor_upper_ni(s.u.p2.mat.fast.H_upper_pel, s.u.p2.mat.fast.H_upper_hi, UPPER_ROW_OFF, lane);
                cached_u_act = cur_u_act;
                cached_u_lim = cur_u_lim;
            }
            float* K_dst = upper_clean_geom ? s.u.p2.mat.fast.sub.K_lower : s.u.p2.mat.full.sub.K_full;
            const bool use_csta = G1_UNIFORM((active_body_mask != 0u) && ((__popc(active_body_mask) >= 3) || (n_contacts > 32)));
            if (use_csta) {
                g1_contacts_hess_csta_ni(
                    model, s, n_contacts, upper_clean_geom, Wc_p, Vc_p, mu_robot, cfg.floor_friction, __ldg(&model->floor_priority),
                    my_c_meta_fm, my_add_d, my_diag_slot, O, Q0_reg, K_dst, lane
                );
            } else {
                if (G1_UNIFORM(upper_clean_geom)) {
                    for (int p = lane; p < UPPER_ROW_OFF; p += 32) {
                        K_dst[p] = (p < 21) ? s.u.p2.mat.fast.H_upper_pel[p] : s.hm.H_nz[p];
                    }
                    g1_syncwarp();
                    if (lane < 12 && my_add_d != 0.0f) K_dst[my_diag_slot] += my_add_d;
                } else {
                    for (int p = lane; p < G1_NNZ; p += 32) K_dst[p] = s.hm.H_nz[p];
                    g1_syncwarp();
                    if (lane < G1_NU && my_add_d != 0.0f) K_dst[my_diag_slot] += my_add_d;
                }
                g1_syncwarp();

                // 1-2 body inline fast path (standing / 1-2 feet)
                if (G1_UNIFORM(active_body_mask != 0u)) {
                    uint32_t bmask = active_body_mask;
                    while (G1_UNIFORM(bmask != 0u)) {
                        int b = __ffs((int)bmask) - 1;
                        bmask &= (bmask - 1u);

                        float a_xx = 0.0f, a_yy = 0.0f, a_zz = 0.0f, a_xz = 0.0f, a_yz = 0.0f;
                        float3 b0 = v3_zero(), b1 = v3_zero(), b2 = v3_zero();
                        float e00 = 0.0f, e11 = 0.0f, e22 = 0.0f, e01 = 0.0f, e02 = 0.0f, e12 = 0.0f;

                        uint32_t fm = my_c_meta_fm & 0xFu;
                        if (lane < n_contacts && fm != 0u && (int)((my_c_meta_fm >> 8) & 255u) == b) {
                            float a0 = (fm & 1u) ? 1.0f : 0.0f;
                            float a1 = (fm & 2u) ? 1.0f : 0.0f;
                            float a2 = (fm & 4u) ? 1.0f : 0.0f;
                            float a3 = (fm & 8u) ? 1.0f : 0.0f;
                            NewtonContact nc = s.cons[lane];
                            uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
                            float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, cfg.floor_friction, __ldg(&model->floor_priority));
                            float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                            float De = nc.De;
                            float Dmu = De * mu;
                            float Dmu2 = Dmu * mu;
                            a_xx = Dmu2 * (a2 + a3);
                            a_yy = Dmu2 * (a0 + a1);
                            a_zz = De * (a0 + a1 + a2 + a3);
                            a_yz = Dmu * (a0 - a1);
                            a_xz = -Dmu * (a2 - a3);
                            b0 = v3_make(a_xz * r_c.y, fmaf(-a_yy, r_c.z, a_yz * r_c.y), fmaf(-a_yz, r_c.z, a_zz * r_c.y));
                            b1 = v3_make(fmaf(a_xx, r_c.z, -a_xz * r_c.x), -a_yz * r_c.x, fmaf(a_xz, r_c.z, -a_zz * r_c.x));
                            float b2z = -(b0.x + b1.y);
                            b2 = v3_make(-a_xx * r_c.y, a_yy * r_c.x, b2z);
                            e00 = fmaf(-r_c.z, b0.y,  r_c.y * b0.z);
                            e11 = fmaf( r_c.z, b1.x, -r_c.x * b1.z);
                            e22 = fmaf(-r_c.y, b2.x,  r_c.x * b2.y);
                            e01 = fmaf(-r_c.z, b1.y,  r_c.y * b1.z);
                            e02 = fmaf(-r_c.z, b2.y,  r_c.y * b2z);
                            e12 = fmaf( r_c.z, b2.x, -r_c.x * b2z);
                        }
                        a_xx = g1_warp_sum(a_xx); a_yy = g1_warp_sum(a_yy); a_zz = g1_warp_sum(a_zz);
                        a_xz = g1_warp_sum(a_xz); a_yz = g1_warp_sum(a_yz);
                        b0.x = g1_warp_sum(b0.x); b0.y = g1_warp_sum(b0.y); b0.z = g1_warp_sum(b0.z);
                        b1.x = g1_warp_sum(b1.x); b1.y = g1_warp_sum(b1.y); b1.z = g1_warp_sum(b1.z);
                        b2.x = g1_warp_sum(b2.x); b2.y = g1_warp_sum(b2.y); b2.z = -(b0.x + b1.y);
                        e00 = g1_warp_sum(e00); e11 = g1_warp_sum(e11); e22 = g1_warp_sum(e22);
                        e01 = g1_warp_sum(e01); e02 = g1_warp_sum(e02); e12 = g1_warp_sum(e12);

                        g1_project_body_stiffness_to_K(
                            *model, b, s.X, s.z,
                            a_xx, a_yy, a_zz, a_xz, a_yz,
                            b0, b1, b2, e00, e11, e22, e01, e02, e12,
                            K_dst, lane
                        );
                    }
                }
            }

            // 2d. Fused Register-Resident Lower Cholesky + 35-DoF Parallel Solve: K * p = -g!
            s.u.p2.p[lane] = -my_g0;
            if (lane < 3) s.u.p2.p[lane + 32] = -my_g1;
            g1_syncwarp();
            if (G1_UNIFORM(!upper_clean_geom)) {
                g1_chol_factor_upper_ni(K_dst, K_dst, 0, lane);
            }
            g1_chol_factor_lower_and_solve_split(
                K_dst,
                upper_clean_geom ? s.u.p2.mat.fast.H_upper_hi : K_dst,
                s.u.p2.p, lane,
                upper_clean_geom ? UPPER_ROW_OFF : 0
            );
            // <--- K_lower / K_full is now DEAD! Safe to write ls (Wp, Vp, Hp)!

            // 2e. Exact Piecewise-Quadratic Active-Set Early-Exit + Hoisted 1D Newton Line Search!
            float g_dot_p = my_g0 * s.u.p2.p[lane]
                          + ((lane < 3) ? (my_g1 * s.u.p2.p[lane + 32]) : 0.0f);
            g_dot_p = g1_warp_sum(g_dot_p);
            if (G1_UNIFORM(g_dot_p >= -1e-12f)) {
                actual_iters = iter + 1;
                converged = true;
                break;
            }

            float c0_r0 = 0.0f, c0_r1 = 0.0f, c0_r2 = 0.0f, c0_r3 = 0.0f;
            float c0_e0 = 0.0f, c0_e1 = 0.0f, c0_e2 = 0.0f, c0_e3 = 0.0f, c0_De = 0.0f;
            const bool has_c0 = (lane < n_contacts);
            const bool has_c1 = (lane + 32 < n_contacts);
            const bool any_c1 = (n_contacts > 32);

            bool c1_same_as = true;
            if (G1_UNIFORM(n_contacts > 0)) {
                if (G1_UNIFORM(fast_2foot)) {
                    g1_body_twist_fast2leg(s.X, s.z, Q0_reg, s.u.p2.p, con_body_mask, Wp_p, Vp_p, lane);
                } else {
                    g1_body_twist_down_layers(*model, s.X, s.z, Q0_reg, s.u.p2.p, Wp_p, Vp_p, max_con_layer, n_twist_bodies, lane);
                }
                if (has_c0) {
                    NewtonContact nc = s.cons[lane];
                    int b = (int)((nc.pt_body >> 8) & 255u);
                    uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
                    float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, cfg.floor_friction, __ldg(&model->floor_priority));
                    float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                    float3 vc = v3_add(v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]),
                                       v3_cross(v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]), r_c));
                    float3 vp = v3_add(v3_make(Vp_p[b][0], Vp_p[b][1], Vp_p[b][2]),
                                       v3_cross(v3_make(Wp_p[b][0], Wp_p[b][1], Wp_p[b][2]), r_c));
                    float vn = vc.z, mt0 = mu * vc.y, mt1 = mu * (-vc.x);
                    float vpn = vp.z, mpt0 = mu * vp.y, mpt1 = mu * (-vp.x);
                    c0_De = nc.De;
                    c0_r0 = (nc.bn0 + nc.bt0) - (vn + mt0); c0_e0 = vpn + mpt0;
                    c0_r1 = (nc.bn0 - nc.bt0) - (vn - mt0); c0_e1 = vpn - mpt0;
                    c0_r2 = (nc.bn0 + nc.bt1) - (vn + mt1); c0_e2 = vpn + mpt1;
                    c0_r3 = (nc.bn0 - nc.bt1) - (vn - mt1); c0_e3 = vpn - mpt1;
                }
                if (G1_UNIFORM(any_c1) && has_c1) {
                    NewtonContact nc = s.cons[lane + 32];
                    int b = (int)((nc.pt_body >> 8) & 255u);
                    uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
                    float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, cfg.floor_friction, __ldg(&model->floor_priority));
                    float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                    float3 vc = v3_add(v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]),
                                       v3_cross(v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]), r_c));
                    float3 vp = v3_add(v3_make(Vp_p[b][0], Vp_p[b][1], Vp_p[b][2]),
                                       v3_cross(v3_make(Wp_p[b][0], Wp_p[b][1], Wp_p[b][2]), r_c));
                    float vn = vc.z, mt0 = mu * vc.y, mt1 = mu * (-vc.x);
                    float vpn = vp.z, mpt0 = mu * vp.y, mpt1 = mu * (-vp.x);
                    float r0 = (nc.bn0 + nc.bt0) - (vn + mt0), e0 = vpn + mpt0;
                    float r1 = (nc.bn0 - nc.bt0) - (vn - mt0), e1 = vpn - mpt0;
                    float r2 = (nc.bn0 + nc.bt1) - (vn + mt1), e2 = vpn + mpt1;
                    float r3 = (nc.bn0 - nc.bt1) - (vn - mt1), e3 = vpn - mpt1;
                    uint32_t fm0 = ((r0 > 0.0f) ? 1u : 0u) | ((r1 > 0.0f) ? 2u : 0u)
                                 | ((r2 > 0.0f) ? 4u : 0u) | ((r3 > 0.0f) ? 8u : 0u);
                    uint32_t fm1 = ((r0 > e0) ? 1u : 0u) | ((r1 > e1) ? 2u : 0u)
                                 | ((r2 > e2) ? 4u : 0u) | ((r3 > e3) ? 8u : 0u);
                    if (fm1 != fm0) c1_same_as = false;
                }
            }

            const float my_vc_d = (lane < G1_NU) ? s.v_cur[6 + lane] : 0.0f;
            const float my_p_d  = (lane < G1_NU) ? s.u.p2.p[6 + lane] : 0.0f;

            // Check exact piecewise-quadratic active-set invariance at full Newton step = 1.0!
            bool lane_same_as = c1_same_as;
            if (lane < G1_NU) {
                float va1 = my_vc_d + my_p_d;
                float raw1 = fmaf(-my_alpha, va1, my_f0);
                uint32_t as1 = (raw1 <= my_lo) ? 1u : ((raw1 >= my_hi) ? 2u : 0u);
                if (as1 != ((my_c_meta_fm >> 24) & 3u)) lane_same_as = false;
                if (has_lim) {
                    float diff1 = lim_is_lo ? (my_lim_bu - va1) : (va1 - my_lim_bu);
                    if ((diff1 > 0.0f) != (((my_c_meta_fm >> 26) & 1u) != 0u)) lane_same_as = false;
                }
            }
            if (has_c0) {
                uint32_t fm1 = ((c0_r0 > c0_e0) ? 1u : 0u)
                             | ((c0_r1 > c0_e1) ? 2u : 0u)
                             | ((c0_r2 > c0_e2) ? 4u : 0u)
                             | ((c0_r3 > c0_e3) ? 8u : 0u);
                if (fm1 != (my_c_meta_fm & 0xFu)) lane_same_as = false;
            }
            const bool same_as = G1_UNIFORM(g1_all(lane_same_as));

            // Tier 1: Exact quadratic piece + small residual -> v_cur + p IS the exact minimizer!
            // Skips H*p matvec, 1D line search, AND next iteration's gradient verification!
            if (G1_UNIFORM(same_as && (g_abs * 1e-4f <= fmaxf(cfg.solver_tol, 1e-7f)))) {
                for (int i = lane; i < G1_NV; i += 32) s.v_cur[i] += s.u.p2.p[i];
                if (n_contacts > 0 && lane < n_twist_bodies && ((con_body_mask >> lane) & 1u)) {
                    Wc_p[lane][0] += Wp_p[lane][0];
                    Wc_p[lane][1] += Wp_p[lane][1];
                    Wc_p[lane][2] += Wp_p[lane][2];
                    Vc_p[lane][0] += Vp_p[lane][0];
                    Vc_p[lane][1] += Vp_p[lane][1];
                    Vc_p[lane][2] += Vp_p[lane][2];
                }
                g1_syncwarp();
                actual_iters = iter + 1;
                converged = true;
                break;
            }

            g1_tree_matvec(*model, s.hm.H_nz, s.u.p2.p, Hp_p, lane);
            float step = 1.0f;
            if (G1_UNIFORM(!same_as)) {
                // g_base_p = g_dyn . p directly (s.bias holds g_dyn)!
                float gbp_part = my_bias0 * s.u.p2.p[lane];
                float hpp_part = s.u.p2.p[lane] * Hp_p[lane];
                if (lane < 3) {
                    int i1 = lane + 32;
                    gbp_part += my_bias1 * s.u.p2.p[i1];
                    hpp_part += s.u.p2.p[i1] * Hp_p[i1];
                }
                const float g_base_p = g1_warp_sum(gbp_part);
                const float Hpp      = g1_warp_sum(hpp_part);
                const float ls_tol  = 1e-6f * fabsf(g_dot_p) + 1e-9f;
                const float my_p_d2 = my_p_d * my_p_d;
                const float my_raw0 = fmaf(-my_alpha, my_vc_d, my_f0);
                const float my_draw = -my_alpha * my_p_d;

                for (int ls = 0; ls < 5; ++ls) {
                    float d1_part = (lane == 0) ? fmaf(step, Hpp, g_base_p) : 0.0f;
                    float d2_part = (lane == 0) ? Hpp : 0.0f;

                    if (lane < G1_NU) {
                        float raw = fmaf(step, my_draw, my_raw0);
                        float lam = fminf(fmaxf(raw, my_lo), my_hi);
                        d1_part = fmaf(-lam, my_p_d, d1_part);
                        if (raw > my_lo && raw < my_hi) {
                            d2_part = fmaf(my_alpha, my_p_d2, d2_part);
                        }
                        if (has_lim) {
                            float va = fmaf(step, my_p_d, my_vc_d);
                            float diff = lim_is_lo ? (my_lim_bu - va) : (va - my_lim_bu);
                            if (diff > 0.0f) {
                                float fl = my_lim_Dl * diff;
                                d1_part += (lim_is_lo ? (-fl) : fl) * my_p_d;
                                d2_part = fmaf(my_lim_Dl, my_p_d2, d2_part);
                            }
                        }
                    }

                    if (has_c0) {
                        float df0 = fmaf(-step, c0_e0, c0_r0);
                        if (df0 > 0.0f) { float t0 = c0_De * c0_e0; d1_part = fmaf(-df0, t0, d1_part); d2_part = fmaf(t0, c0_e0, d2_part); }
                        float df1 = fmaf(-step, c0_e1, c0_r1);
                        if (df1 > 0.0f) { float t1 = c0_De * c0_e1; d1_part = fmaf(-df1, t1, d1_part); d2_part = fmaf(t1, c0_e1, d2_part); }
                        float df2 = fmaf(-step, c0_e2, c0_r2);
                        if (df2 > 0.0f) { float t2 = c0_De * c0_e2; d1_part = fmaf(-df2, t2, d1_part); d2_part = fmaf(t2, c0_e2, d2_part); }
                        float df3 = fmaf(-step, c0_e3, c0_r3);
                        if (df3 > 0.0f) { float t3 = c0_De * c0_e3; d1_part = fmaf(-df3, t3, d1_part); d2_part = fmaf(t3, c0_e3, d2_part); }
                    }
                    if (G1_UNIFORM(any_c1) && has_c1) {
                        NewtonContact nc = s.cons[lane + 32];
                        int b = (int)((nc.pt_body >> 8) & 255u);
                        uint4 cp1 = g1_ldg_cp1(&model->pts[nc.pt_body & 127u]);
                        float mu = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, cfg.floor_friction, __ldg(&model->floor_priority));
                        float3 r_c = v3_make(nc.rx, nc.ry, nc.rz);
                        float3 vc = v3_add(v3_make(Vc_p[b][0], Vc_p[b][1], Vc_p[b][2]),
                                           v3_cross(v3_make(Wc_p[b][0], Wc_p[b][1], Wc_p[b][2]), r_c));
                        float3 vp = v3_add(v3_make(Vp_p[b][0], Vp_p[b][1], Vp_p[b][2]),
                                           v3_cross(v3_make(Wp_p[b][0], Wp_p[b][1], Wp_p[b][2]), r_c));
                        float vpn = vp.z, mpt0 = mu * vp.y, mpt1 = mu * (-vp.x);
                        float vn  = fmaf(step, vpn,  vc.z);
                        float mt0 = fmaf(step, mpt0, mu * vc.y);
                        float mt1 = fmaf(step, mpt1, mu * (-vc.x));
                        float df0 = (nc.bn0 + nc.bt0) - (vn + mt0);
                        if (df0 > 0.0f) { float e0 = vpn + mpt0; d1_part = fmaf(-nc.De * df0, e0, d1_part); d2_part = fmaf(nc.De, e0 * e0, d2_part); }
                        float df1 = (nc.bn0 - nc.bt0) - (vn - mt0);
                        if (df1 > 0.0f) { float e1 = vpn - mpt0; d1_part = fmaf(-nc.De * df1, e1, d1_part); d2_part = fmaf(nc.De, e1 * e1, d2_part); }
                        float df2 = (nc.bn0 + nc.bt1) - (vn + mt1);
                        if (df2 > 0.0f) { float e2 = vpn + mpt1; d1_part = fmaf(-nc.De * df2, e2, d1_part); d2_part = fmaf(nc.De, e2 * e2, d2_part); }
                        float df3 = (nc.bn0 - nc.bt1) - (vn - mt1);
                        if (df3 > 0.0f) { float e3 = vpn - mpt1; d1_part = fmaf(-nc.De * df3, e3, d1_part); d2_part = fmaf(nc.De, e3 * e3, d2_part); }
                    }

                    float d1 = g1_warp_sum(d1_part);
                    float d2 = g1_warp_sum(d2_part);
                    if (G1_UNIFORM(fabsf(d1) <= ls_tol || d2 <= 1e-12f)) break;
                    step = fmaxf(0.0f, step - d1 * g1_rcp_nr(d2));
                }
            }

            // Incremental O(1) update of v_cur, g_dyn (s.bias), AND (Wc, Vc) — ZERO matvec / twist recompute next iter!
            s.v_cur[lane] = fmaf(step, s.u.p2.p[lane], s.v_cur[lane]);
            my_bias0 = fmaf(step, Hp_p[lane], my_bias0);
            if (lane < 3) {
                s.v_cur[lane + 32] = fmaf(step, s.u.p2.p[lane + 32], s.v_cur[lane + 32]);
                my_bias1 = fmaf(step, Hp_p[lane + 32], my_bias1);
            }
            if (n_contacts > 0 && lane < n_twist_bodies && ((con_body_mask >> lane) & 1u)) {
                Wc_p[lane][0] = fmaf(step, Wp_p[lane][0], Wc_p[lane][0]);
                Wc_p[lane][1] = fmaf(step, Wp_p[lane][1], Wc_p[lane][1]);
                Wc_p[lane][2] = fmaf(step, Wp_p[lane][2], Wc_p[lane][2]);
                Vc_p[lane][0] = fmaf(step, Vp_p[lane][0], Vc_p[lane][0]);
                Vc_p[lane][1] = fmaf(step, Vp_p[lane][1], Vc_p[lane][1]);
                Vc_p[lane][2] = fmaf(step, Vp_p[lane][2], Vc_p[lane][2]);
            }
            g1_syncwarp();
        }
        last_iters = actual_iters;

        // --------------------------------------------------------------------
        // NaN/Inf fail-closed validation
        // --------------------------------------------------------------------
        float vc0 = s.v_cur[lane];
        float vc1 = (lane < 3) ? s.v_cur[lane + 32] : 0.0f;
        bool bad_v = g1_is_nonfinite(vc0) || fabsf(vc0) > 1.0e6f
                  || (lane < 3 && (g1_is_nonfinite(vc1) || fabsf(vc1) > 1.0e6f))
                  || g1_is_nonfinite(my_q0)
                  || (lane + 32 < G1_NQ && g1_is_nonfinite(my_q1));
        if (G1_UNIFORM(g1_any(bad_v))) {
            any_bad = true;
            bad_sub = sub;
            break;
        }

        // Optional per-substep diagnostic counters (zero overhead when nullptr!)
        if (cfg.stats_counters != nullptr && lane == 0) {
            if (!converged)   atomicAdd(cfg.stats_counters + 0, 1u);
            if (con_overflow) atomicAdd(cfg.stats_counters + 2, 1u);
            atomicAdd(cfg.stats_counters + 3, 1u);
        }

        // --------------------------------------------------------------------
        // Ultra-Compact 576 B Substep Tape Write (L2-resident, BEFORE integration!)
        // --------------------------------------------------------------------
        if (G1_UNIFORM(cfg.record_tape != 0 && tape_buf != nullptr)) {
            // Note: Wc_p, Vc_p are ALREADY exact at final v_cur thanks to incremental FMA update!
            G1SubstepTape& tp = tape_buf[(size_t)sub * (size_t)cfg.num_worlds + world];
            tp.q_in[lane] = my_q0;
            if (lane + 32 < G1_NQ) tp.q_in[lane + 32] = my_q1;
            tp.v_in[lane] = my_v0;
            if (lane < 3) tp.v_in[lane + 32] = my_v1;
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
            uint32_t act_mask = g1_ballot(act_clamped);
            uint32_t lim_act_mask = g1_ballot(lim_act_now);
            uint32_t lim_sgn_mask = lim_lo_mask & lim_act_mask;

            for (int c_base = 0; G1_UNIFORM(c_base < n_contacts); c_base += 32) {
                int ci = c_base + lane;
                if (ci < n_contacts) {
                    NewtonContact nc = s.cons[ci];
                    int pt_idx = (int)(nc.pt_body & 127u);
                    int b      = (int)((nc.pt_body >> 8) & 255u);
                    uint4 cp1  = g1_ldg_cp1(&model->pts[pt_idx]);
                    float mu   = g1_contact_mu((int)cp1.y, __uint_as_float(cp1.z), mu_robot, cfg.floor_friction, __ldg(&model->floor_priority));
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
            }
            if (lane == 0) {
                tp.act_clamp_mask   = act_mask;
                tp.lim_active_mask  = lim_act_mask;
                tp.lim_sign_mask    = lim_sgn_mask;
                uint32_t flags = (!converged ? G1_FLAG_NONCONV : 0u)
                               | (con_overflow ? G1_FLAG_CON_OVERFLOW : 0u);
                tp.n_contacts_flags = (uint32_t)(n_contacts & 255) | flags;
            }
        }

        // --------------------------------------------------------------------
        // Semi-Implicit Euler Integration (directly into my_q0/1, my_v0/1 registers!)
        // --------------------------------------------------------------------
        my_v0 = vc0;
        my_v1 = vc1;
        {
            float4 q_cur = make_float4(
                g1_shfl_idx_c<3>(my_q0), g1_shfl_idx_c<4>(my_q0),
                g1_shfl_idx_c<5>(my_q0), g1_shfl_idx_c<6>(my_q0)
            );
            float4 wq = make_float4(
                g1_shfl_idx_c<3>(vc0), g1_shfl_idx_c<4>(vc0),
                g1_shfl_idx_c<5>(vc0), 0.0f
            );
            float4 dq = q4_mul(q_cur, wq);
            float4 q_nxt = q4_norm(make_float4(
                fmaf(dq.x, 0.5f * h, q_cur.x),
                fmaf(dq.y, 0.5f * h, q_cur.y),
                fmaf(dq.z, 0.5f * h, q_cur.z),
                fmaf(dq.w, 0.5f * h, q_cur.w)
            ));
            float vc_prev  = __shfl_up_sync(G1_FULL_MASK, vc0, 1);
            float vc_31    = g1_shfl_idx_c<31>(vc0);
            float vc1_prev = __shfl_up_sync(G1_FULL_MASK, vc1, 1);
            if (lane < 3) {
                my_q0 = fmaf(h, vc0, my_q0);
            } else if (lane == 3) {
                my_q0 = q_nxt.x;
            } else if (lane == 4) {
                my_q0 = q_nxt.y;
            } else if (lane == 5) {
                my_q0 = q_nxt.z;
            } else if (lane == 6) {
                my_q0 = q_nxt.w;
            } else {
                my_q0 = fmaf(h, vc_prev, my_q0);
            }
            if (lane == 0) {
                my_q1 = fmaf(h, vc_31, my_q1);
            } else if (lane < 4) {
                my_q1 = fmaf(h, vc1_prev, my_q1);
            }
        }
        use_ws_cur = (cfg.warm_start != 0); // warm-start next substep from s.v_cur!
        g1_syncwarp();
    } // end substeps loop

    // Final write-back to global memory ONCE after all substeps!
    if (G1_UNIFORM(any_bad)) {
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
            if (iter_out_buf != nullptr) iter_out_buf[world] = 0;
            if (cfg.record_tape && tape_buf) {
                for (int s2 = bad_sub; s2 < cfg.substeps; ++s2) {
                    tape_buf[(size_t)s2 * (size_t)cfg.num_worlds + world].n_contacts_flags = G1_FLAG_FAILED;
                }
            }
            if (cfg.stats_counters != nullptr) atomicAdd(cfg.stats_counters + 1, 1u);
        }
        return;
    }
    q_out_buf[q_base + lane] = my_q0;
    if (lane + 32 < G1_NQ) q_out_buf[q_base + lane + 32] = my_q1;
    v_out_buf[v_base + lane] = my_v0;
    if (lane < 3) v_out_buf[v_base + lane + 32] = my_v1;

    if (ws_v_out_buf != nullptr) {
        ws_v_out_buf[v_base + lane] = (cfg.warm_start != 0) ? my_v0 : 0.0f;
        if (lane < 3) ws_v_out_buf[v_base + lane + 32] = (cfg.warm_start != 0) ? my_v1 : 0.0f;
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
    const G1CudaModel* __restrict__ model,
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
    g1_syncwarp();

    float s_ang = 0.0f, c_ang = 1.0f;
    if (lane >= 1 && lane < G1_NB) {
        g1_sincos_exact(0.5f * s_q[warp_in_blk][6 + lane], s_ang, c_ang);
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
    g1_syncwarp();

    const int num_layers = __ldg(&model->num_layers);
    for (int layer = 1; layer < num_layers; ++layer) {
        int start = __ldg(&model->layer_offsets[layer]);
        int end   = __ldg(&model->layer_offsets[layer + 1]);
        int idx   = start + lane;
        int b = (idx < end) ? __ldg(&model->layer_bodies[idx]) : 0;
        float sb = g1_shfl_idx(s_ang, b);
        float cb = g1_shfl_idx(c_ang, b);
        if (idx < end) {
            int P = __ldg(&model->parent[b]);
            float4 Qp = make_float4(s_Q[warp_in_blk][P][0], s_Q[warp_in_blk][P][1], s_Q[warp_in_blk][P][2], s_Q[warp_in_blk][P][3]);
            float3 Xp = v3_make(s_X[warp_in_blk][P][0], s_X[warp_in_blk][P][1], s_X[warp_in_blk][P][2]);
            float3 Wp = v3_make(s_W[warp_in_blk][P][0], s_W[warp_in_blk][P][1], s_W[warp_in_blk][P][2]);
            float3 Vp = v3_make(s_V[warp_in_blk][P][0], s_V[warp_in_blk][P][1], s_V[warp_in_blk][P][2]);
            float4 p2jq = g1_ldg_f4(&model->p2j_quat[b]);
            float4 p2jp = g1_ldg_f4(&model->p2j_pos[b]);
            int ax = __ldg(&model->axis_id[b]);
            float4 Qb = q4_mul_cardinal(q4_mul(Qp, p2jq), ax, sb, cb);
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
        g1_syncwarp();
    }

    if (lane < G1_NB) {
        float m = __ldg(&model->mass[lane]);
        float4 cl = g1_ldg_f4(&model->com_local[lane]);
        float3 com_b = v3_make(cl.x, cl.y, cl.z);
        if (lane == __ldg(&model->torso_body_idx) && com_off_buf != nullptr) {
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
    g1_syncwarp();

    for (int layer = num_layers - 2; layer >= 0; --layer) {
        int start = __ldg(&model->layer_offsets[layer]);
        int end   = __ldg(&model->layer_offsets[layer + 1]);
        int idx   = start + lane;
        if (idx < end) {
            int b = __ldg(&model->layer_bodies[idx]);
            int cs = __ldg(&model->child_start[b]);
            int cc = __ldg(&model->child_count[b]);
            float cx = s_C[warp_in_blk][b][0], cy = s_C[warp_in_blk][b][1], cz = s_C[warp_in_blk][b][2];
            float ms = s_M[warp_in_blk][b];
            for (int k = 0; k < cc; ++k) {
                int ch = __ldg(&model->children[cs + k]);
                cx += s_C[warp_in_blk][ch][0]; cy += s_C[warp_in_blk][ch][1]; cz += s_C[warp_in_blk][ch][2];
                ms += s_M[warp_in_blk][ch];
            }
            s_C[warp_in_blk][b][0] = cx; s_C[warp_in_blk][b][1] = cy; s_C[warp_in_blk][b][2] = cz;
            s_M[warp_in_blk][b] = ms;
        }
        g1_syncwarp();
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

static std::atomic<uint64_t> g_fwd_cfg_mask_1{0};
static std::atomic<uint64_t> g_fwd_cfg_mask_2{0};
static std::atomic<uint64_t> g_fwd_cfg_mask_4{0};

template <int WPB>
static inline void g1_ensure_fwd_smem_configured(std::atomic<uint64_t>& mask, int dev) {
    if (dev < 0 || dev >= 64) {
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        cudaFuncSetAttribute(k_g1_forward_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        return;
    }
    const uint64_t bit = 1ULL << (uint64_t)dev;
    if ((mask.load(std::memory_order_acquire) & bit) == 0ULL) {
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        cudaFuncSetAttribute(k_g1_forward_t<WPB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        mask.fetch_or(bit, std::memory_order_release);
    }
}

static inline uint64_t g1_fnv1a_update(uint64_t h, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // anonymous namespace

extern "C" void g1_configure_adj_smem_for_device(int device_id);

extern "C" void* g1_engine_create(
    const G1CudaModel* h_model,
    const BMTaskConsts* h_bm,
    int device_id
) {
    if (h_model == nullptr) return nullptr;
    int prev_dev = 0;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) prev_dev = 0;
    const int actual_dev = (device_id >= 0) ? device_id : prev_dev;
    if (actual_dev != prev_dev) {
        if (cudaSetDevice(actual_dev) != cudaSuccess) return nullptr;
    }

    // Stably sort pts[0..num_pts-1] by body_idx so every model has contiguous per-body contact points!
    G1CudaModel sorted_model = *h_model;
    int npts = sorted_model.num_pts;
    if (npts < 0) npts = 0;
    if (npts > G1_NPTS) npts = G1_NPTS;
    sorted_model.num_pts = npts;
    if (npts > 1) {
        std::stable_sort(
            sorted_model.pts,
            sorted_model.pts + npts,
            [](const G1ContactPoint& a, const G1ContactPoint& b) {
                return a.body_idx < b.body_idx;
            }
        );
    }

    G1CudaModel* d_model = nullptr;
    BMTaskConsts* d_bm = nullptr;
    cudaError_t err = cudaMalloc(&d_model, sizeof(G1CudaModel));
    if (err != cudaSuccess) {
        if (actual_dev != prev_dev) cudaSetDevice(prev_dev);
        return nullptr;
    }
    err = cudaMemcpy(d_model, &sorted_model, sizeof(G1CudaModel), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_model);
        if (actual_dev != prev_dev) cudaSetDevice(prev_dev);
        return nullptr;
    }
    if (h_bm != nullptr) {
        err = cudaMalloc(&d_bm, sizeof(BMTaskConsts));
        if (err != cudaSuccess) {
            cudaFree(d_model);
            if (actual_dev != prev_dev) cudaSetDevice(prev_dev);
            return nullptr;
        }
        err = cudaMemcpy(d_bm, h_bm, sizeof(BMTaskConsts), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cudaFree(d_bm);
            cudaFree(d_model);
            if (actual_dev != prev_dev) cudaSetDevice(prev_dev);
            return nullptr;
        }
    }

    // Pre-configure dynamic SMEM attributes on actual_dev BEFORE any CUDA Graph capture!
    g1_ensure_fwd_smem_configured<1>(g_fwd_cfg_mask_1, actual_dev);
    g1_ensure_fwd_smem_configured<2>(g_fwd_cfg_mask_2, actual_dev);
    g1_ensure_fwd_smem_configured<4>(g_fwd_cfg_mask_4, actual_dev);
    g1_configure_adj_smem_for_device(actual_dev);

    uint64_t hash = 14695981039346656037ULL;
    hash = g1_fnv1a_update(hash, &sorted_model, sizeof(G1CudaModel));
    if (h_bm != nullptr) {
        hash = g1_fnv1a_update(hash, h_bm, sizeof(BMTaskConsts));
    }

    if (actual_dev != prev_dev) cudaSetDevice(prev_dev);

    G1EngineHandle* handle = new G1EngineHandle();
    handle->device_id  = actual_dev;
    handle->d_model    = d_model;
    handle->d_bm       = d_bm;
    handle->model_hash = hash;
    return static_cast<void*>(handle);
}

extern "C" void g1_engine_destroy(void* handle_void) {
    if (handle_void == nullptr) return;
    G1EngineHandle* h = static_cast<G1EngineHandle*>(handle_void);
    int prev_dev = 0;
    bool restore = false;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != h->device_id) {
        if (cudaSetDevice(h->device_id) == cudaSuccess) restore = true;
    }
    if (h->d_bm != nullptr)    cudaFree(h->d_bm);
    if (h->d_model != nullptr) cudaFree(h->d_model);
    if (restore) cudaSetDevice(prev_dev);
    delete h;
}

extern "C" const void* g1_engine_model_ptr(const void* handle_void) {
    if (handle_void == nullptr) return nullptr;
    return static_cast<const G1EngineHandle*>(handle_void)->d_model;
}

extern "C" const void* g1_engine_bm_ptr(const void* handle_void) {
    if (handle_void == nullptr) return nullptr;
    return static_cast<const G1EngineHandle*>(handle_void)->d_bm;
}

extern "C" uint64_t g1_engine_model_hash(const void* handle_void) {
    if (handle_void == nullptr) return 0ULL;
    return static_cast<const G1EngineHandle*>(handle_void)->model_hash;
}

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
    if (cfg == nullptr || cfg->model == nullptr) return (int)cudaErrorInvalidValue;
    if (cfg->num_worlds <= 0) return 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (wpb_mode == 1) {
        constexpr int WPB = 1;
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        g1_ensure_fwd_smem_configured<WPB>(g_fwd_cfg_mask_1, dev);
        int grid = (cfg->num_worlds + WPB - 1) / WPB;
        k_g1_forward_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *cfg, q_in, v_in, ctrl, mu_robot, com_off, failed, q_out, v_out,
            ws_v_in, ws_v_out, clear_ws, tape_buf, iter_out, dbg_H, dbg_bias, dbg_pos
        );
    } else if (wpb_mode == 4) {
        constexpr int WPB = 4;
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        g1_ensure_fwd_smem_configured<WPB>(g_fwd_cfg_mask_4, dev);
        int grid = (cfg->num_worlds + WPB - 1) / WPB;
        k_g1_forward_t<WPB><<<grid, 32 * WPB, smem, stream>>>(
            *cfg, q_in, v_in, ctrl, mu_robot, com_off, failed, q_out, v_out,
            ws_v_in, ws_v_out, clear_ws, tape_buf, iter_out, dbg_H, dbg_bias, dbg_pos
        );
    } else {
        constexpr int WPB = 2;
        size_t smem = sizeof(FwdNewtonSmem) * WPB;
        g1_ensure_fwd_smem_configured<WPB>(g_fwd_cfg_mask_2, dev);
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
    const G1CudaModel* model,
    int32_t num_worlds,
    const float* q_buf, const float* v_buf, const float* com_off_buf,
    float* out_xpos, float* out_xquat_wxyz, float* out_cvel, float* out_subtree_com,
    cudaStream_t stream
) {
    if (model == nullptr) return (int)cudaErrorInvalidValue;
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 2;
    int grid = (num_worlds + WPB - 1) / WPB;
    k_g1_kin_fwd<<<grid, 32 * WPB, 0, stream>>>(
        model, num_worlds, q_buf, v_buf, com_off_buf,
        out_xpos, out_xquat_wxyz, out_cvel, out_subtree_com
    );
    return (int)cudaGetLastError();
}
