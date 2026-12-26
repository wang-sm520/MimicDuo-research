#pragma once
// Fast CUDA spatial/quaternion/ImpedanceSpring/warp primitives for G1Cuda.
// Conventions:
//   - Quaternions: float4(x, y, z, w) matching MotrixSim.
//   - World-frame Newton-Euler & CRBA about pelvis origin O = X[0].
//   - Warp-level 32-lane cooperative primitives with UNIFORM() branch hints.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include "g1_model.h"

#define G1_FULL_MASK 0xffffffffu
#define G1_UNIFORM(c) __all_sync(G1_FULL_MASK, (c))
#define G1_LANE_BOUND(lane) __builtin_assume((lane) >= 0 && (lane) < 32)
#define G1_TRI(i, j) ((((i) * ((i) + 1)) >> 1) + (j))

__device__ __forceinline__ int g1_uniform_int(int x, int bits) {
    int u = 0;
    #pragma unroll
    for (int b = 0; b < bits; ++b) {
        u |= (int)__any_sync(G1_FULL_MASK, (x >> b) & 1) << b;
    }
    return u;
}

__device__ __forceinline__ bool g1_is_nonfinite(float x) {
    return ((__float_as_uint(x) & 0x7F800000u) == 0x7F800000u);
}

// Fast reciprocal with 1 Newton-Raphson step (~full IEEE fp32 precision, branchless)
__device__ __forceinline__ float g1_rcp_nr(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0f), r);
}

// Fast rsqrt with 1 Newton-Raphson step (~full IEEE fp32 precision, branchless)
__device__ __forceinline__ float g1_rsqrt_nr(float d) {
    float inv = rsqrtf(d);
    return inv * (1.5f - 0.5f * d * inv * inv);
}

// Full 32-lane warp sum (result broadcast to all 32 lanes)
__device__ __forceinline__ float g1_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(G1_FULL_MASK, v, o);
    }
    return v;
}

// 16-lane warp sum (for ancestor DoF reductions where nnz <= 16; broadcasts lane 0 to all 32 lanes!)
__device__ __forceinline__ float g1_warp_sum16(float v) {
    v += __shfl_down_sync(G1_FULL_MASK, v, 8);
    v += __shfl_down_sync(G1_FULL_MASK, v, 4);
    v += __shfl_down_sync(G1_FULL_MASK, v, 2);
    v += __shfl_down_sync(G1_FULL_MASK, v, 1);
    return __shfl_sync(G1_FULL_MASK, v, 0);
}

// Float3 helpers
__device__ __forceinline__ float3 v3_make(float x, float y, float z) { return make_float3(x, y, z); }
__device__ __forceinline__ float3 v3_zero() { return make_float3(0.0f, 0.0f, 0.0f); }
__device__ __forceinline__ float3 v3_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 v3_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 v3_scale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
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

// Quaternion helpers (xyzw convention matching MotrixSim)
__device__ __forceinline__ float4 q4_conj(float4 q) {
    return make_float4(-q.x, -q.y, -q.z, q.w);
}

__device__ __forceinline__ float4 q4_norm(float4 q) {
    float n2 = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, q.w * q.w)));
    float inv = g1_rsqrt_nr(fmaxf(n2, 1e-24f));
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

__device__ __forceinline__ float4 q4_mul(float4 a, float4 b) {
    return make_float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

// Fast q0 * quat_from_cardinal_axis(axis_id, angle): ha = (s*ax, c), only 8 ops!
__device__ __forceinline__ float4 q4_mul_cardinal(float4 q0, int axis_id, float s, float c) {
    if (axis_id == 0) {
        return make_float4(
            fmaf(q0.x, c,  q0.w * s),
            fmaf(q0.y, c,  q0.z * s),
            fmaf(q0.z, c, -q0.y * s),
            fmaf(q0.w, c, -q0.x * s)
        );
    } else if (axis_id == 1) {
        return make_float4(
            fmaf(q0.x, c, -q0.z * s),
            fmaf(q0.y, c,  q0.w * s),
            fmaf(q0.z, c,  q0.x * s),
            fmaf(q0.w, c, -q0.y * s)
        );
    } else {
        return make_float4(
            fmaf(q0.x, c,  q0.y * s),
            fmaf(q0.y, c, -q0.x * s),
            fmaf(q0.z, c,  q0.w * s),
            fmaf(q0.w, c, -q0.z * s)
        );
    }
}

__device__ __forceinline__ float3 q4_rot(float4 q, float3 v) {
    float3 u = make_float3(q.x, q.y, q.z);
    float3 t = v3_scale(v3_cross(u, v), 2.0f);
    return v3_add(v3_fma(t, q.w, v), v3_cross(u, t));
}

__device__ __forceinline__ float3 q4_rot_inv(float4 q, float3 v) {
    float3 u = make_float3(-q.x, -q.y, -q.z);
    float3 t = v3_scale(v3_cross(u, v), 2.0f);
    return v3_add(v3_fma(t, q.w, v), v3_cross(u, t));
}

// Extract column axis_id of rotation matrix R(q) (cardinal world hinge axis)
__device__ __forceinline__ float3 q4_col(float4 q, int axis_id) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    if (axis_id == 0) {
        return make_float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y));
    } else if (axis_id == 1) {
        return make_float3(2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
    } else {
        return make_float3(2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y));
    }
}

// Extract row 2 of R(q) (= R(q)^T * e_z) for 3-FMA floor height test pz = X.z + dot(row2, p_local)
__device__ __forceinline__ float3 q4_row2(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return make_float3(2.0f * (x * z - w * y), 2.0f * (y * z + w * x), 1.0f - 2.0f * (x * x + y * y));
}

// Packed world-frame spatial inertia about point O:
// J[0..5] = (Ixx, Iyy, Izz, Ixy, Ixz, Iyz), J[6..8] = h = m*(com_w - O), J[9] = mass
__device__ __forceinline__ void g1_body_spatial_inertia(
    float mass, float3 com_local, float3 diag_I, float4 iquat,
    float4 Q, float3 X, float3 O, float* J
) {
    float4 qi = q4_mul(Q, iquat);
    float3 r0 = q4_col(qi, 0);
    float3 r1 = q4_col(qi, 1);
    float3 r2 = q4_col(qi, 2);
    float I0 = diag_I.x, I1 = diag_I.y, I2 = diag_I.z;

    float Ixx = I0 * r0.x * r0.x + I1 * r1.x * r1.x + I2 * r2.x * r2.x;
    float Iyy = I0 * r0.y * r0.y + I1 * r1.y * r1.y + I2 * r2.y * r2.y;
    float Izz = I0 * r0.z * r0.z + I1 * r1.z * r1.z + I2 * r2.z * r2.z;
    float Ixy = I0 * r0.x * r0.y + I1 * r1.x * r1.y + I2 * r2.x * r2.y;
    float Ixz = I0 * r0.x * r0.z + I1 * r1.x * r1.z + I2 * r2.x * r2.z;
    float Iyz = I0 * r0.y * r0.z + I1 * r1.y * r1.z + I2 * r2.y * r2.z;

    float3 cw = v3_sub(v3_add(X, q4_rot(Q, com_local)), O);
    float cc = v3_dot(cw, cw);
    J[0] = Ixx + mass * (cc - cw.x * cw.x);
    J[1] = Iyy + mass * (cc - cw.y * cw.y);
    J[2] = Izz + mass * (cc - cw.z * cw.z);
    J[3] = Ixy - mass * cw.x * cw.y;
    J[4] = Ixz - mass * cw.x * cw.z;
    J[5] = Iyz - mass * cw.y * cw.z;
    J[6] = mass * cw.x;
    J[7] = mass * cw.y;
    J[8] = mass * cw.z;
    J[9] = mass;
}

// (n, f) = J * (w, v): n = I_rot * w + h x v, f = m * v - h x w
__device__ __forceinline__ void g1_apply_inertia(
    const float* J, float3 w, float3 v, float3& n_out, float3& f_out
) {
    float3 h = make_float3(J[6], J[7], J[8]);
    float3 hv = v3_cross(h, v);
    float3 hw = v3_cross(h, w);
    n_out = make_float3(
        J[0] * w.x + J[3] * w.y + J[4] * w.z + hv.x,
        J[3] * w.x + J[1] * w.y + J[5] * w.z + hv.y,
        J[4] * w.x + J[5] * w.y + J[2] * w.z + hv.z
    );
    float m = J[9];
    f_out = make_float3(m * v.x - hw.x, m * v.y - hw.y, m * v.z - hw.z);
}

// ImpedanceSpring helper (MotrixSim exact formula + fast pow=2, middle=0.5 path without powf!)
struct G1ImpedanceOut {
    float inv_mass_scale;
    float error_reduction;
};

__device__ __forceinline__ G1ImpedanceOut g1_impedance_force(
    const G1ForceModel& fm, float pos_err, float cvel, float dt
) {
    float d0 = fm.d0, dmax = fm.dmax, width = fm.width;
    float imp;
    if (fabsf(dmax - d0) < 1e-3f || width < 1e-3f) {
        imp = 0.5f * (d0 + dmax);
    } else {
        float x = fabsf(pos_err) / width;
        if (x >= 1.0f) {
            imp = dmax;
        } else if (x <= 0.0f) {
            imp = d0;
        } else {
            float y;
            if (fabsf(fm.power - 2.0f) < 1e-6f && fabsf(fm.middle - 0.5f) < 1e-6f) {
                if (x < 0.5f) {
                    y = 2.0f * x * x;
                } else {
                    float ox = 1.0f - x;
                    y = 1.0f - 2.0f * ox * ox;
                }
            } else if (fabsf(fm.power - 1.0f) < 1e-6f) {
                y = x;
            } else if (x < fm.middle) {
                y = powf(x, fm.power) / powf(fm.middle, fm.power - 1.0f);
            } else {
                y = 1.0f - powf(1.0f - x, fm.power) / powf(1.0f - fm.middle, fm.power - 1.0f);
            }
            imp = d0 + (dmax - d0) * y;
        }
    }
    float d_ratio = imp / dmax;
    float k = fm.k * (d_ratio * d_ratio);
    float c = fm.d * d_ratio;
    float inv_denom = g1_rcp_nr(dt * c + imp);
    float gamma = (1.0f - imp) * inv_denom;
    float beta  = (dt * k * pos_err - imp * cvel) * inv_denom;
    return G1ImpedanceOut{ 1.0f + gamma, beta };
}

struct G1ImpedanceDeriv {
    float imp;
    float dimp;
    float gamma;
    float bias_u;
    float dbias_de;
    float dbias_dv;
};

__device__ __forceinline__ G1ImpedanceDeriv g1_impedance_deriv(
    const G1ForceModel& fm, float pos_err, float cvel, float dt
) {
    float d0 = fm.d0, dmax = fm.dmax, width = fm.width;
    float imp = 0.0f, dimp = 0.0f;
    if (fabsf(dmax - d0) < 1e-3f || width < 1e-3f) {
        imp = 0.5f * (d0 + dmax);
        dimp = 0.0f;
    } else {
        float ax = fabsf(pos_err);
        float x = ax / width;
        if (x >= 1.0f) {
            imp = dmax;
            dimp = 0.0f;
        } else if (x <= 0.0f) {
            imp = d0;
            dimp = 0.0f;
        } else {
            float y, dy_dx;
            if (fabsf(fm.power - 2.0f) < 1e-6f && fabsf(fm.middle - 0.5f) < 1e-6f) {
                if (x < 0.5f) {
                    y = 2.0f * x * x;
                    dy_dx = 4.0f * x;
                } else {
                    float ox = fmaxf((width - ax) / width, 0.0f);
                    y = 1.0f - 2.0f * ox * ox;
                    dy_dx = 4.0f * ox;
                }
            } else if (fabsf(fm.power - 1.0f) < 1e-6f) {
                y = x;
                dy_dx = 1.0f;
            } else if (x < fm.middle) {
                float a = 1.0f / powf(fm.middle, fm.power - 1.0f);
                y = a * powf(x, fm.power);
                dy_dx = a * fm.power * powf(x, fm.power - 1.0f);
            } else {
                float om = 1.0f - fm.middle;
                float b = 1.0f / powf(om, fm.power - 1.0f);
                float ox = fmaxf((width - ax) / width, 0.0f);
                y = 1.0f - b * powf(ox, fm.power);
                dy_dx = b * fm.power * powf(ox, fm.power - 1.0f);
            }
            imp = d0 + (dmax - d0) * y;
            float sgn = (pos_err < 0.0f) ? -1.0f : 1.0f;
            dimp = sgn * (dmax - d0) * dy_dx / width;
        }
    }
    float alpha = 1.0f + dt * fm.d / dmax;
    float inv_alpha = g1_rcp_nr(alpha);
    float k_scale = (dt * fm.k) / (dmax * dmax) * inv_alpha;
    G1ImpedanceDeriv out;
    out.imp      = imp;
    out.dimp     = dimp;
    out.gamma    = (1.0f - imp) * g1_rcp_nr(alpha * imp);
    out.bias_u   = -k_scale * imp * pos_err + inv_alpha * cvel;
    out.dbias_de = -k_scale * (imp + pos_err * dimp);
    out.dbias_dv = inv_alpha;
    return out;
}

// Fast MotrixSim ImpedanceSpring curve: returns (imp, dimp) with zero powf on G1 (pow=2, mid=0.5)
__device__ __forceinline__ void g1_imp_curve(
    const G1ForceModel& fm, float pos_err, float& imp_out, float& dimp_out
) {
    float d0 = fm.d0, dmax = fm.dmax, width = fm.width;
    float imp = d0, dimp = 0.0f;
    if (fabsf(dmax - d0) < 1e-3f || width < 1e-3f) {
        imp = 0.5f * (d0 + dmax);
        dimp = 0.0f;
    } else {
        float ax = fabsf(pos_err);
        float inv_w = g1_rcp_nr(width);
        float x = ax * inv_w;
        if (x >= 1.0f) {
            imp = dmax;
            dimp = 0.0f;
        } else if (x <= 0.0f) {
            imp = d0;
            dimp = 0.0f;
        } else {
            float y, dy_dx;
            if (x < 0.5f) {
                y = 2.0f * x * x;
                dy_dx = 4.0f * x;
            } else {
                float ox = 1.0f - x;
                y = 1.0f - 2.0f * ox * ox;
                dy_dx = 4.0f * ox;
            }
            imp = fmaf(dmax - d0, y, d0);
            float sgn = (pos_err < 0.0f) ? -1.0f : 1.0f;
            dimp = sgn * (dmax - d0) * dy_dx * inv_w;
        }
    }
    imp_out = imp;
    dimp_out = dimp;
}

// ============================================================================
// TREE-PACKED SPARSE LINEAR ALGEBRA (341 non-zeros, zero fill-in for H, K, L!)
// ============================================================================

// Compute y = H * x using exact 341-nnz tree lower triangle + 306 strict descendants (~18 FMAs/lane!)
__device__ __forceinline__ void g1_tree_matvec(
    const G1CudaModel& m,
    const float* H_nz,
    const float* x,
    float*       y,
    int          lane
) {
    for (int i = lane; i < G1_NV; i += 32) {
        int b = m.dof_body[i];
        int ro = (int)m.row_off[i];
        int n_anc = (int)m.dof_depth_pos[i] + 1;
        float acc = 0.0f;
        // Lower triangle: j <= i (ancestors + diagonal)
        for (int p = 0; p < n_anc; ++p) {
            int j = (int)m.body_anc_dofs[b * 16 + p];
            acc = fmaf(H_nz[ro + p], x[j], acc);
        }
        // Upper triangle: strict descendants j > i (direct index row_off[j] + pos_i!)
        int pos_i = (int)m.dof_depth_pos[i];
        int ds = (int)m.desc_start[i];
        int dc = (int)m.desc_count[i];
        for (int k = 0; k < dc; ++k) {
            int j = (int)m.desc_dofs[ds + k];
            acc = fmaf(H_nz[(int)m.row_off[j] + pos_i], x[j], acc);
        }
        y[i] = acc;
    }
    __syncwarp();
}

// Dual-Limb Parallel Branch-Sparse Reverse Cholesky: factors k = k_hi down to k_lo in-place in K_nz (ZERO fill-in!)
// Exploits G1 tree independence:
//   - LArm (21..27) || RArm (28..34) simultaneously in 2 half-warps + register-accumulated Pelvis/Waist flush!
//   - Waist (20..18) in 3 warp steps
//   - LLeg (6..11)  || RLeg (12..17) simultaneously in 2 half-warps + register-accumulated Pelvis flush!
//   - Pelvis (5..0) in zero-barrier lane-0 registers!
__device__ __forceinline__ void g1_tree_chol_factor_range(
    const G1CudaModel& m,
    float* K_nz,
    int    k_hi,
    int    k_lo,
    int    lane
) {
    const int hl        = lane & 15;
    const int half_base = lane & 16;
    uint16_t pair_pel = (lane < 21) ? m.sym_pair_ij[lane] : 0u;
    const int pi_pel = (int)(pair_pel >> 8), pj_pel = (int)(pair_pel & 0xFFu);

    // ---- 1. Dual-Arm Parallel Factorization (k = 34..21): LArm (21..27) || RArm (28..34) ----
    if (k_hi >= 34 && k_lo <= 21) {
        uint16_t pair_wst = (lane < 24) ? m.sym_pair_ij[21 + lane] : 0u;
        const int pi_wst = (int)(pair_wst >> 8), pj_wst = (int)(pair_wst & 0xFFu);
        const int k_base = (lane < 16) ? 21 : 28;
        float sh_pel = 0.0f, sh_wst = 0.0f;

        for (int s = 6; s >= 0; --s) {
            int sanc_n = 9 + s;
            int ro_me = (int)m.row_off[k_base + s];
            float inv_l = 0.0f;
            if (hl == 0) {
                float diag = fmaxf(K_nz[ro_me + sanc_n], 1e-10f);
                inv_l = g1_rsqrt_nr(diag);
                K_nz[ro_me + sanc_n] = diag * inv_l;
            }
            inv_l = __shfl_sync(G1_FULL_MASK, inv_l, half_base);

            float lk_val = 0.0f;
            if (hl < sanc_n) {
                lk_val = K_nz[ro_me + hl] * inv_l;
                K_nz[ro_me + hl] = lk_val;
            }
            // Accumulate shared Pelvis (0..20) and Waist (135..158) updates in registers!
            float li_pL = __shfl_sync(G1_FULL_MASK, lk_val, pi_pel);
            float lj_pL = __shfl_sync(G1_FULL_MASK, lk_val, pj_pel);
            float li_pR = __shfl_sync(G1_FULL_MASK, lk_val, 16 + pi_pel);
            float lj_pR = __shfl_sync(G1_FULL_MASK, lk_val, 16 + pj_pel);
            if (lane < 21) sh_pel = fmaf(li_pL, lj_pL, fmaf(li_pR, lj_pR, sh_pel));

            float li_wL = __shfl_sync(G1_FULL_MASK, lk_val, pi_wst);
            float lj_wL = __shfl_sync(G1_FULL_MASK, lk_val, pj_wst);
            float li_wR = __shfl_sync(G1_FULL_MASK, lk_val, 16 + pi_wst);
            float lj_wR = __shfl_sync(G1_FULL_MASK, lk_val, 16 + pj_wst);
            if (lane < 24) sh_wst = fmaf(li_wL, lj_wL, fmaf(li_wR, lj_wR, sh_wst));

            // Disjoint arm-only outer products (p >= 45, pi >= 9)
            int total_pairs = (sanc_n * (sanc_n + 1)) >> 1;
            for (int base = 45; base < total_pairs; base += 16) {
                int p = base + hl;
                uint16_t pair = (p < total_pairs) ? m.sym_pair_ij[p] : 0u;
                int pi = (int)(pair >> 8), pj = (int)(pair & 0xFFu);
                float li = __shfl_sync(G1_FULL_MASK, lk_val, half_base + pi);
                float lj = __shfl_sync(G1_FULL_MASK, lk_val, half_base + pj);
                if (p < total_pairs) {
                    int ai = k_base + (pi - 9);
                    int slot = (int)m.row_off[ai] + pj;
                    K_nz[slot] = fmaf(-li, lj, K_nz[slot]);
                }
            }
            if (s > 0) __syncwarp();
        }
        if (lane < 21) K_nz[lane] -= sh_pel;
        if (lane < 24) K_nz[135 + lane] -= sh_wst;
        __syncwarp();
        k_hi = 20;
    }

    // ---- 2. Waist Factorization (k = 20..18) ----
    if (k_hi >= 18 && k_lo <= 20) {
        int w_hi = (k_hi < 20) ? k_hi : 20;
        int w_lo = (k_lo > 18) ? k_lo : 18;
        for (int k = w_hi; k >= w_lo; --k) {
            int b = m.dof_body[k];
            int row_k = (int)m.row_off[k];
            int sanc_n = (int)m.dof_depth_pos[k];
            float inv_lkk = 0.0f;
            if (lane == 0) {
                float diag = fmaxf(K_nz[row_k + sanc_n], 1e-10f);
                inv_lkk = g1_rsqrt_nr(diag);
                K_nz[row_k + sanc_n] = diag * inv_lkk;
            }
            inv_lkk = __shfl_sync(G1_FULL_MASK, inv_lkk, 0);
            float lk_val = 0.0f;
            if (lane < sanc_n) {
                lk_val = K_nz[row_k + lane] * inv_lkk;
                K_nz[row_k + lane] = lk_val;
            }
            int total_pairs = (sanc_n * (sanc_n + 1)) >> 1;
            for (int base = 0; base < total_pairs; base += 32) {
                int p = base + lane;
                uint16_t pair = (p < total_pairs) ? m.sym_pair_ij[p] : 0u;
                int pi = (int)(pair >> 8), pj = (int)(pair & 0xFFu);
                float li = __shfl_sync(G1_FULL_MASK, lk_val, pi);
                float lj = __shfl_sync(G1_FULL_MASK, lk_val, pj);
                if (p < total_pairs) {
                    int ai = (int)m.body_anc_dofs[b * 16 + pi];
                    int slot = (int)m.row_off[ai] + pj;
                    K_nz[slot] = fmaf(-li, lj, K_nz[slot]);
                }
            }
            __syncwarp();
        }
        k_hi = 17;
    }

    // ---- 3. Dual-Leg Parallel Factorization (k = 17..6): LLeg (6..11) || RLeg (12..17) ----
    if (k_hi >= 17 && k_lo <= 6) {
        const int k_base = (lane < 16) ? 6 : 12;
        float sh_pel = 0.0f;

        for (int s = 5; s >= 0; --s) {
            int sanc_n = 6 + s;
            int ro_me = (int)m.row_off[k_base + s];
            float inv_l = 0.0f;
            if (hl == 0) {
                float diag = fmaxf(K_nz[ro_me + sanc_n], 1e-10f);
                inv_l = g1_rsqrt_nr(diag);
                K_nz[ro_me + sanc_n] = diag * inv_l;
            }
            inv_l = __shfl_sync(G1_FULL_MASK, inv_l, half_base);

            float lk_val = 0.0f;
            if (hl < sanc_n) {
                lk_val = K_nz[ro_me + hl] * inv_l;
                K_nz[ro_me + hl] = lk_val;
            }
            // Accumulate shared Pelvis (0..20) updates in registers (ZERO SMEM traffic!)
            float li_pL = __shfl_sync(G1_FULL_MASK, lk_val, pi_pel);
            float lj_pL = __shfl_sync(G1_FULL_MASK, lk_val, pj_pel);
            float li_pR = __shfl_sync(G1_FULL_MASK, lk_val, 16 + pi_pel);
            float lj_pR = __shfl_sync(G1_FULL_MASK, lk_val, 16 + pj_pel);
            if (lane < 21) sh_pel = fmaf(li_pL, lj_pL, fmaf(li_pR, lj_pR, sh_pel));

            // Disjoint leg-only outer products (p >= 21, pi >= 6)
            int total_pairs = (sanc_n * (sanc_n + 1)) >> 1;
            for (int base = 21; base < total_pairs; base += 16) {
                int p = base + hl;
                uint16_t pair = (p < total_pairs) ? m.sym_pair_ij[p] : 0u;
                int pi = (int)(pair >> 8), pj = (int)(pair & 0xFFu);
                float li = __shfl_sync(G1_FULL_MASK, lk_val, half_base + pi);
                float lj = __shfl_sync(G1_FULL_MASK, lk_val, half_base + pj);
                if (p < total_pairs) {
                    int ai = k_base + (pi - 6);
                    int slot = (int)m.row_off[ai] + pj;
                    K_nz[slot] = fmaf(-li, lj, K_nz[slot]);
                }
            }
            if (s > 0) __syncwarp();
        }
        if (lane < 21) K_nz[lane] -= sh_pel;
        __syncwarp();
    }

    // ---- 4. Zero-barrier lane-0 Reverse Cholesky on Pelvis 6x6 (slots 0..20) ----
    if (k_lo <= 5) {
        if (lane == 0) {
            const int pel_ro[6] = { 0, 1, 3, 6, 10, 15 };
            #pragma unroll
            for (int k = 5; k >= 0; --k) {
                int rk = pel_ro[k];
                float diag = fmaxf(K_nz[rk + k], 1e-10f);
                float inv_l = g1_rsqrt_nr(diag);
                K_nz[rk + k] = diag * inv_l;
                float lv[5];
                for (int j = 0; j < k; ++j) {
                    lv[j] = K_nz[rk + j] * inv_l;
                    K_nz[rk + j] = lv[j];
                }
                for (int i = 0; i < k; ++i) {
                    int ri = pel_ro[i];
                    float li = lv[i];
                    for (int j = 0; j <= i; ++j) {
                        K_nz[ri + j] = fmaf(-li, lv[j], K_nz[ri + j]);
                    }
                }
            }
        }
        __syncwarp();
    }
}

// 4-Limb Parallel Exact Split Triangular Solve L^T y = x, L x = y (ONLY 3 __syncwarp()s total vs 70!)
// Exploits G1 topology: Pelvis(0..5), LLeg(6..11), RLeg(12..17), Waist(18..20), LArm(21..27), RArm(28..34).
__device__ __forceinline__ void g1_tree_chol_solve_split(
    const G1CudaModel& m,
    const float* K_low,
    const float* K_hi,
    int          k_split,
    float*       x,
    int          lane
) {
    // ---- Stage 1: L^T y = x across all 4 limbs simultaneously on lanes 0..3 (ZERO barriers!) ----
    float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f, dp4 = 0.0f, dp5 = 0.0f;
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f;

    if (lane < 4) {
        // lane 0: LArm (21..27), lane 1: RArm (28..34), lane 2: LLeg (6..11), lane 3: RLeg (12..17)
        const bool is_arm = (lane < 2);
        const int k_base = (lane == 0) ? 21 : ((lane == 1) ? 28 : ((lane == 2) ? 6 : 12));
        const int k_len  = is_arm ? 7 : 6;
        const int p_self_off = is_arm ? 9 : 6;
        const float* Ksrc = (k_base >= k_split) ? K_hi : K_low;

        for (int s = k_len - 1; s >= 0; --s) {
            int k = k_base + s;
            int ro = (int)m.row_off[k];
            float yk = x[k] * g1_rcp_nr(Ksrc[ro + p_self_off + s]);
            x[k] = yk;
            dp0 = fmaf(Ksrc[ro + 0], yk, dp0);
            dp1 = fmaf(Ksrc[ro + 1], yk, dp1);
            dp2 = fmaf(Ksrc[ro + 2], yk, dp2);
            dp3 = fmaf(Ksrc[ro + 3], yk, dp3);
            dp4 = fmaf(Ksrc[ro + 4], yk, dp4);
            dp5 = fmaf(Ksrc[ro + 5], yk, dp5);
            if (is_arm) {
                dw0 = fmaf(Ksrc[ro + 6], yk, dw0);
                dw1 = fmaf(Ksrc[ro + 7], yk, dw1);
                dw2 = fmaf(Ksrc[ro + 8], yk, dw2);
            }
            for (int t = 0; t < s; ++t) {
                x[k_base + t] = fmaf(-Ksrc[ro + p_self_off + t], yk, x[k_base + t]);
            }
        }
    }

    // Merge arms -> waist on lane 0 (1 xor shuffle!)
    dw0 += __shfl_xor_sync(G1_FULL_MASK, dw0, 1);
    dw1 += __shfl_xor_sync(G1_FULL_MASK, dw1, 1);
    dw2 += __shfl_xor_sync(G1_FULL_MASK, dw2, 1);

    if (lane == 0) {
        const float* Kw = (18 >= k_split) ? K_hi : K_low;
        float w0 = x[18] - dw0;
        float w1 = x[19] - dw1;
        float w2 = x[20] - dw2;
        // k = 20 (ro = 150, pos = 8: 0..5, 18, 19, 20)
        float y20 = w2 * g1_rcp_nr(Kw[158]); x[20] = y20;
        dp0 = fmaf(Kw[150], y20, dp0); dp1 = fmaf(Kw[151], y20, dp1); dp2 = fmaf(Kw[152], y20, dp2);
        dp3 = fmaf(Kw[153], y20, dp3); dp4 = fmaf(Kw[154], y20, dp4); dp5 = fmaf(Kw[155], y20, dp5);
        w0 = fmaf(-Kw[156], y20, w0); w1 = fmaf(-Kw[157], y20, w1);
        // k = 19 (ro = 142, pos = 7: 0..5, 18, 19)
        float y19 = w1 * g1_rcp_nr(Kw[149]); x[19] = y19;
        dp0 = fmaf(Kw[142], y19, dp0); dp1 = fmaf(Kw[143], y19, dp1); dp2 = fmaf(Kw[144], y19, dp2);
        dp3 = fmaf(Kw[145], y19, dp3); dp4 = fmaf(Kw[146], y19, dp4); dp5 = fmaf(Kw[147], y19, dp5);
        w0 = fmaf(-Kw[148], y19, w0);
        // k = 18 (ro = 135, pos = 6: 0..5, 18)
        float y18 = w0 * g1_rcp_nr(Kw[141]); x[18] = y18;
        dp0 = fmaf(Kw[135], y18, dp0); dp1 = fmaf(Kw[136], y18, dp1); dp2 = fmaf(Kw[137], y18, dp2);
        dp3 = fmaf(Kw[138], y18, dp3); dp4 = fmaf(Kw[139], y18, dp4); dp5 = fmaf(Kw[140], y18, dp5);
    }

    // Merge all 4 limbs (+ waist on lane 0) -> pelvis on lane 0 (2 xor shuffles!)
    dp0 += __shfl_xor_sync(G1_FULL_MASK, dp0, 1); dp0 += __shfl_xor_sync(G1_FULL_MASK, dp0, 2);
    dp1 += __shfl_xor_sync(G1_FULL_MASK, dp1, 1); dp1 += __shfl_xor_sync(G1_FULL_MASK, dp1, 2);
    dp2 += __shfl_xor_sync(G1_FULL_MASK, dp2, 1); dp2 += __shfl_xor_sync(G1_FULL_MASK, dp2, 2);
    dp3 += __shfl_xor_sync(G1_FULL_MASK, dp3, 1); dp3 += __shfl_xor_sync(G1_FULL_MASK, dp3, 2);
    dp4 += __shfl_xor_sync(G1_FULL_MASK, dp4, 1); dp4 += __shfl_xor_sync(G1_FULL_MASK, dp4, 2);
    dp5 += __shfl_xor_sync(G1_FULL_MASK, dp5, 1); dp5 += __shfl_xor_sync(G1_FULL_MASK, dp5, 2);

    // ---- Stage 2: Pelvis L^T y = x (k=5..0) AND L x = y (k=0..5) back-to-back in lane-0 registers! ----
    if (lane == 0) {
        float p0 = x[0] - dp0, p1 = x[1] - dp1, p2 = x[2] - dp2;
        float p3 = x[3] - dp3, p4 = x[4] - dp4, p5 = x[5] - dp5;
        // L^T y = p (k = 5 down to 0)
        p5 *= g1_rcp_nr(K_low[20]);
        p0 = fmaf(-K_low[15], p5, p0); p1 = fmaf(-K_low[16], p5, p1); p2 = fmaf(-K_low[17], p5, p2);
        p3 = fmaf(-K_low[18], p5, p3); p4 = fmaf(-K_low[19], p5, p4);
        p4 *= g1_rcp_nr(K_low[14]);
        p0 = fmaf(-K_low[10], p4, p0); p1 = fmaf(-K_low[11], p4, p1); p2 = fmaf(-K_low[12], p4, p2); p3 = fmaf(-K_low[13], p4, p3);
        p3 *= g1_rcp_nr(K_low[9]);
        p0 = fmaf(-K_low[6],  p3, p0); p1 = fmaf(-K_low[7],  p3, p1); p2 = fmaf(-K_low[8],  p3, p2);
        p2 *= g1_rcp_nr(K_low[5]);
        p0 = fmaf(-K_low[3],  p2, p0); p1 = fmaf(-K_low[4],  p2, p1);
        p1 *= g1_rcp_nr(K_low[2]);
        p0 = fmaf(-K_low[1],  p1, p0);
        p0 *= g1_rcp_nr(K_low[0]);

        // L x = y (k = 0 to 5)
        float x0 = p0 * g1_rcp_nr(K_low[0]); x[0] = x0;
        float x1 = (p1 - K_low[1] * x0) * g1_rcp_nr(K_low[2]); x[1] = x1;
        float x2 = (p2 - K_low[3] * x0 - K_low[4] * x1) * g1_rcp_nr(K_low[5]); x[2] = x2;
        float x3 = (p3 - K_low[6] * x0 - K_low[7] * x1 - K_low[8] * x2) * g1_rcp_nr(K_low[9]); x[3] = x3;
        float x4 = (p4 - K_low[10]* x0 - K_low[11]* x1 - K_low[12]* x2 - K_low[13]* x3) * g1_rcp_nr(K_low[14]); x[4] = x4;
        float x5 = (p5 - K_low[15]* x0 - K_low[16]* x1 - K_low[17]* x2 - K_low[18]* x3 - K_low[19]* x4) * g1_rcp_nr(K_low[20]); x[5] = x5;
    }
    __syncwarp();

    // ---- Stage 3: Waist (lane 0) + LLeg (lane 2) + RLeg (lane 3) L x = y in parallel! ----
    float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5];
    if (lane == 0 || lane == 2 || lane == 3) {
        const int k_base = (lane == 0) ? 18 : ((lane == 2) ? 6 : 12);
        const int k_len  = (lane == 0) ? 3 : 6;
        const float* Ksrc = (k_base >= k_split) ? K_hi : K_low;
        for (int s = 0; s < k_len; ++s) {
            int k = k_base + s;
            int ro = (int)m.row_off[k];
            float acc = fmaf(Ksrc[ro + 0], x0, fmaf(Ksrc[ro + 1], x1, fmaf(Ksrc[ro + 2], x2,
                        fmaf(Ksrc[ro + 3], x3, fmaf(Ksrc[ro + 4], x4, Ksrc[ro + 5] * x5)))));
            for (int t = 0; t < s; ++t) {
                acc = fmaf(Ksrc[ro + 6 + t], x[k_base + t], acc);
            }
            x[k] = (x[k] - acc) * g1_rcp_nr(Ksrc[ro + 6 + s]);
        }
    }
    __syncwarp();

    // ---- Stage 4: LArm (lane 0) + RArm (lane 1) L x = y in parallel! ----
    if (lane < 2) {
        float x18 = x[18], x19 = x[19], x20 = x[20];
        const int k_base = (lane == 0) ? 21 : 28;
        const float* Ksrc = (k_base >= k_split) ? K_hi : K_low;
        for (int s = 0; s < 7; ++s) {
            int k = k_base + s;
            int ro = (int)m.row_off[k];
            float acc = fmaf(Ksrc[ro + 0], x0, fmaf(Ksrc[ro + 1], x1, fmaf(Ksrc[ro + 2], x2,
                        fmaf(Ksrc[ro + 3], x3, fmaf(Ksrc[ro + 4], x4, fmaf(Ksrc[ro + 5], x5,
                        fmaf(Ksrc[ro + 6], x18, fmaf(Ksrc[ro + 7], x19, Ksrc[ro + 8] * x20))))))));
            for (int t = 0; t < s; ++t) {
                acc = fmaf(Ksrc[ro + 9 + t], x[k_base + t], acc);
            }
            x[k] = (x[k] - acc) * g1_rcp_nr(Ksrc[ro + 9 + s]);
        }
    }
    __syncwarp();
}

// Diagonally-equilibrated Branch-Sparse Reverse Cholesky K = L^T L + solve K * x = rhs (in-place in K_nz & x!)
__device__ __forceinline__ void g1_tree_chol_solve(
    const G1CudaModel& m,
    float* K_nz,       // [341] in/out (overwritten by equilibrated L)
    float* x,          // [35]  in=rhs, out=solution K^-1 * rhs
    float* scale_buf,  // [35]  scratch for D^{-1/2}
    int    lane
) {
    // 1. Diagonal equilibration: s[i] = rsqrt(|K[i,i]|), x_tilde = s * rhs
    for (int i = lane; i < G1_NV; i += 32) {
        float d_ii = fabsf(K_nz[(int)m.row_off[i] + (int)m.dof_depth_pos[i]]);
        float si = (d_ii > 1e-12f) ? g1_rsqrt_nr(d_ii) : 1.0f;
        scale_buf[i] = si;
        x[i] *= si;
    }
    __syncwarp();

    for (int p = lane; p < G1_NNZ; p += 32) {
        uint16_t ij = m.nz_ij[p];
        int i = (int)(ij >> 8), j = (int)(ij & 0xFFu);
        K_nz[p] *= (scale_buf[i] * scale_buf[j]);
    }
    __syncwarp();

    // 2. Branch-Sparse Reverse Cholesky + 4-Limb Parallel Exact Solve!
    g1_tree_chol_factor_range(m, K_nz, G1_NV - 1, 0, lane);
    g1_tree_chol_solve_split(m, K_nz, K_nz, G1_NV, x, lane);

    // 3. Unscale x = D^{-1/2} * x_tilde
    for (int i = lane; i < G1_NV; i += 32) {
        x[i] *= scale_buf[i];
    }
    __syncwarp();
}

// Forward spatial twist pass up to max_layer and body < max_body (skips untouched upper body!)
__device__ __forceinline__ void g1_body_twist_down_layers(
    const G1CudaModel& m,
    const float (*X)[3],
    const float (*z)[3],
    float4       Q0,
    const float* vec,
    float (*W_out)[3],
    float (*V_out)[3],
    int          max_layer,
    int          max_body,
    int          lane
) {
    if (lane == 0) {
        float3 W0 = q4_rot(Q0, v3_make(vec[3], vec[4], vec[5]));
        W_out[0][0] = W0.x;   W_out[0][1] = W0.y;   W_out[0][2] = W0.z;
        V_out[0][0] = vec[0]; V_out[0][1] = vec[1]; V_out[0][2] = vec[2];
    }
    __syncwarp();
    for (int layer = 1; layer <= max_layer; ++layer) {
        int start = m.layer_offsets[layer];
        int end   = m.layer_offsets[layer + 1];
        int idx   = start + lane;
        if (idx < end) {
            int b = m.layer_bodies[idx];
            if (b < max_body) {
                int P = m.parent[b];
                float3 Wp = v3_make(W_out[P][0], W_out[P][1], W_out[P][2]);
                float3 Vp = v3_make(V_out[P][0], V_out[P][1], V_out[P][2]);
                float3 r  = v3_make(X[b][0] - X[P][0], X[b][1] - X[P][1], X[b][2] - X[P][2]);
                float3 zw = v3_make(z[2 + b][0], z[2 + b][1], z[2 + b][2]);
                float3 Wb = v3_fma(zw, vec[5 + b], Wp);
                float3 Vb = v3_add(Vp, v3_cross(Wp, r));
                W_out[b][0] = Wb.x; W_out[b][1] = Wb.y; W_out[b][2] = Wb.z;
                V_out[b][0] = Vb.x; V_out[b][1] = Vb.y; V_out[b][2] = Vb.z;
            }
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void g1_body_twist_down(
    const G1CudaModel& m,
    const float (*X)[3],
    const float (*z)[3],
    float4       Q0,
    const float* vec,
    float (*W_out)[3],
    float (*V_out)[3],
    int          lane
) {
    g1_body_twist_down_layers(m, X, z, Q0, vec, W_out, V_out, m.num_layers - 1, G1_NB, lane);
}

// Project a body's 6x6 symmetric spatial stiffness G_b = [A, B; B^T, E] onto its ancestor DoFs -> K_nz!
// A: symmetric 3x3 (a_xx, a_yy, a_zz, a_xz, a_yz; a_xy == 0)
// B: 3x3 stored as columns (b0, b1, b2)
// E: symmetric 3x3 (e00, e11, e22, e01, e02, e12)
__device__ __forceinline__ void g1_project_body_stiffness_to_K(
    const G1CudaModel& m,
    int   b,
    const float (*X)[3],
    const float (*z)[3],
    float a_xx, float a_yy, float a_zz, float a_xz, float a_yz,
    float3 b0, float3 b1, float3 b2,
    float e00, float e11, float e22, float e01, float e02, float e12,
    float* K_nz,
    int    lane
) {
    int nnz = m.body_anc_nnz[b];
    float3 JV = v3_zero(), JW = v3_zero();
    float3 qV = v3_zero(), qW = v3_zero();
    if (lane < nnz) {
        int d = (int)m.body_anc_dofs[b * 16 + lane];
        if (lane < 3) {
            JV = (lane == 0) ? v3_make(1.0f, 0.0f, 0.0f)
               : (lane == 1) ? v3_make(0.0f, 1.0f, 0.0f)
                             : v3_make(0.0f, 0.0f, 1.0f);
        } else {
            int bd = (d < 6) ? 0 : (d - 5);
            JW = v3_make(z[d - 3][0], z[d - 3][1], z[d - 3][2]);
            float3 rb = v3_make(X[b][0] - X[bd][0], X[b][1] - X[bd][1], X[b][2] - X[bd][2]);
            JV = v3_cross(JW, rb);
        }
        // qV = A * JV + B * JW
        qV.x = a_xx * JV.x + a_xz * JV.z + b0.x * JW.x + b1.x * JW.y + b2.x * JW.z;
        qV.y = a_yy * JV.y + a_yz * JV.z + b0.y * JW.x + b1.y * JW.y + b2.y * JW.z;
        qV.z = a_xz * JV.x + a_yz * JV.y + a_zz * JV.z + b0.z * JW.x + b1.z * JW.y + b2.z * JW.z;
        // qW = B^T * JV + E * JW
        qW.x = v3_dot(b0, JV) + e00 * JW.x + e01 * JW.y + e02 * JW.z;
        qW.y = v3_dot(b1, JV) + e01 * JW.x + e11 * JW.y + e12 * JW.z;
        qW.z = v3_dot(b2, JV) + e02 * JW.x + e12 * JW.y + e22 * JW.z;
    }

    int total_pairs = (nnz * (nnz + 1)) >> 1;
    for (int base = 0; base < total_pairs; base += 32) {
        int p = base + lane;
        uint16_t pair = (p < total_pairs) ? m.sym_pair_ij[p] : 0u;
        int pi = (int)(pair >> 8), pj = (int)(pair & 0xFFu);
        float jvx = __shfl_sync(G1_FULL_MASK, JV.x, pi);
        float jvy = __shfl_sync(G1_FULL_MASK, JV.y, pi);
        float jvz = __shfl_sync(G1_FULL_MASK, JV.z, pi);
        float jwx = __shfl_sync(G1_FULL_MASK, JW.x, pi);
        float jwy = __shfl_sync(G1_FULL_MASK, JW.y, pi);
        float jwz = __shfl_sync(G1_FULL_MASK, JW.z, pi);
        float qvx = __shfl_sync(G1_FULL_MASK, qV.x, pj);
        float qvy = __shfl_sync(G1_FULL_MASK, qV.y, pj);
        float qvz = __shfl_sync(G1_FULL_MASK, qV.z, pj);
        float qwx = __shfl_sync(G1_FULL_MASK, qW.x, pj);
        float qwy = __shfl_sync(G1_FULL_MASK, qW.y, pj);
        float qwz = __shfl_sync(G1_FULL_MASK, qW.z, pj);
        if (p < total_pairs) {
            float val = fmaf(jvx, qvx, fmaf(jvy, qvy, fmaf(jvz, qvz,
                        fmaf(jwx, qwx, fmaf(jwy, qwy, jwz * qwz)))));
            int ai = (int)m.body_anc_dofs[b * 16 + pi];
            K_nz[(int)m.row_off[ai] + pj] += val;
        }
    }
    __syncwarp();
}
