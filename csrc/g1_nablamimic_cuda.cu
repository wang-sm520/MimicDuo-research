// Single-TU unified shared library for G1Cuda Physics + Kinematics + BeyondMimic/NablaMimic Task Kernels.
// Per-instance G1EngineHandle owns immutable device copies of G1CudaModel & BMTaskConsts (zero mutable globals,
// zero -rdc=true overhead, zero host syncs, zero host mallocs, 100% multi-instance & CUDA Graph safe).

#include "g1_cuda.cu"
#include "g1_bm_task.cu"
#include "g1_fast_ops.cu"
#include "g1_bones_fk.cu"
#include "g1_step_fuse_v5.cu"
#include "g1_pi_body.cu"

// Chained forward physics + 32-link kinematics in ONE C ABI call (zero host sync, CUDA-Graph-safe)
extern "C" int g1_launch_step_kin_fwd(
    const G1SimConfig* cfg,
    const float*       q_in,
    const float*       v_in,
    const float*       ws_in,
    const float*       ctrl,
    const float*       mu_robot,
    const float*       com_off,
    uint8_t*           failed,
    float*             q_out,
    float*             v_out,
    float*             ws_out,
    int32_t            clear_ws,
    G1SubstepTape*     tape_buf,
    int32_t*           iter_out,
    int32_t            wpb_mode,
    float*             out_xpos,
    float*             out_xquat_wxyz,
    float*             out_cvel,
    float*             out_subtree_com,
    cudaStream_t       stream
) {
    if (cfg == nullptr || cfg->model == nullptr) return (int)cudaErrorInvalidValue;
    if (cfg->num_worlds <= 0) return 0;
    int rc = g1_launch_forward_pure(
        cfg,
        q_in, v_in, ctrl,
        mu_robot, com_off,
        failed,
        q_out, v_out,
        ws_in, ws_out,
        clear_ws, tape_buf, iter_out, wpb_mode,
        nullptr, nullptr, nullptr,
        stream
    );
    if (rc != 0) return rc;

    return g1_launch_kin_fwd(
        cfg->model,
        cfg->num_worlds,
        q_out, v_out, com_off,
        out_xpos, out_xquat_wxyz, out_cvel, out_subtree_com,
        stream
    );
}

// Chained kinematics VJP + SPD IFT adjoint in ONE C ABI call (zero host sync, zero malloc, CUDA-Graph-safe).
// Copies incoming (gq_out, gv_out) into resident scratch (gq_tot, gv_tot), accumulates kin_vjp directly
// into (gq_tot, gv_tot) avoiding an extra add kernel, then runs g1_launch_adjoint.
extern "C" int g1_launch_step_kin_bwd(
    const G1AdjConfig*   acfg,
    const G1SubstepTape* tape_buf,
    const float*         q_out,
    const float*         v_out,
    const float*         ctrl,
    const float*         mu_robot,
    const float*         com_off,
    const float*         gq_out,          // [W, 36] or nullptr
    const float*         gv_out,          // [W, 35] or nullptr
    const float*         g_xpos,          // [W, 32, 3] (all 4 non-null if run_kin_vjp != 0)
    const float*         g_xquat_wxyz,    // [W, 32, 4]
    const float*         g_cvel,          // [W, 32, 6]
    const float*         g_subtree_com,   // [W, 32, 3]
    int32_t              run_kin_vjp,     // 1 = accumulate kin_vjp, 0 = skip
    float*               gq_tot_scratch,  // [W, 36] resident device scratch
    float*               gv_tot_scratch,  // [W, 35] resident device scratch
    float*               gq_in,           // [W, 36]
    float*               gv_in,           // [W, 35]
    float*               gctrl_out,       // [W, 29]
    uint8_t*             adj_failed,      // [W] or nullptr
    int32_t              wpb_mode,
    cudaStream_t         stream
) {
    if (acfg == nullptr || acfg->model == nullptr) return (int)cudaErrorInvalidValue;
    const int32_t W = acfg->num_worlds;
    if (W <= 0) return 0;

    const size_t q_bytes = (size_t)W * G1_NQ * sizeof(float);
    const size_t v_bytes = (size_t)W * G1_NV * sizeof(float);

    cudaError_t ce;
    if (gq_out != nullptr) {
        ce = cudaMemcpyAsync(gq_tot_scratch, gq_out, q_bytes, cudaMemcpyDeviceToDevice, stream);
    } else {
        ce = cudaMemsetAsync(gq_tot_scratch, 0, q_bytes, stream);
    }
    if (ce != cudaSuccess) return (int)ce;

    if (gv_out != nullptr) {
        ce = cudaMemcpyAsync(gv_tot_scratch, gv_out, v_bytes, cudaMemcpyDeviceToDevice, stream);
    } else {
        ce = cudaMemsetAsync(gv_tot_scratch, 0, v_bytes, stream);
    }
    if (ce != cudaSuccess) return (int)ce;

    if (run_kin_vjp != 0) {
        int rc = g1_launch_kin_vjp(
            acfg->model,
            W,
            q_out, v_out, com_off,
            g_xpos, g_xquat_wxyz, g_cvel, g_subtree_com,
            gq_tot_scratch, gv_tot_scratch,
            stream
        );
        if (rc != 0) return rc;
    }

    return g1_launch_adjoint(
        acfg,
        tape_buf,
        ctrl, mu_robot, com_off,
        gq_tot_scratch, gv_tot_scratch,
        gq_in, gv_in, gctrl_out,
        (adj_failed != nullptr) ? adj_failed : acfg->adj_failed_out,
        wpb_mode,
        stream
    );
}

// ============================================================================
// V3 FUSED STEP + KINEMATICS + BEYOND-MIMIC OBS/REW (ZERO xpos/xquat/cvel HBM!)
// ============================================================================
extern "C" int g1_launch_step_kin_bm_indexed_fwd(
    const G1SimConfig* scfg,
    const BMTaskCfg*   tcfg,
    int32_t            with_term_penalty,
    const float*       q_in,
    const float*       v_in,
    const float*       ws_in,
    const float*       ctrl,
    const float*       action,
    const float*       prev_action,
    const float*       mu_robot,
    const float*       com_off,
    const float*       enc_bias,
    const float*       ref_qpos_table,
    const float*       ref_body_pos_table,
    const float*       ref_body_quat_table,
    const float*       ref_body_lin_table,
    const float*       ref_body_ang_table,
    const int32_t*     ref_idx_cur,
    const int32_t*     ref_idx_prev,
    const uint8_t*     is_fresh,
    int32_t            clear_ws,
    G1SubstepTape*     tape_buf,
    int32_t            wpb_mode,
    float*             q_out,
    float*             v_out,
    float*             ws_out,
    float*             out_reward,
    float*             out_terminated,
    float*             out_proprio,
    float*             out_anchor_rel,
    float*             out_root_err,
    float*             out_terms_sum,
    cudaStream_t       stream
) {
    if (scfg == nullptr || scfg->model == nullptr || tcfg == nullptr || tcfg->model == nullptr || tcfg->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = scfg->num_worlds;
    if (W <= 0) return 0;
    int rc = g1_launch_forward_pure(
        scfg,
        q_in, v_in, ctrl,
        mu_robot, com_off,
        nullptr,
        q_out, v_out,
        ws_in, ws_out,
        clear_ws, tape_buf, nullptr, wpb_mode,
        nullptr, nullptr, nullptr,
        stream
    );
    if (rc != 0) return rc;

    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    bm_task::k_kin_bm_obs_rew_indexed_fwd<<<grid, 32 * WPB, 0, stream>>>(
        *tcfg, W, with_term_penalty,
        q_out, v_out, action, prev_action, enc_bias,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        ref_idx_cur, ref_idx_prev, is_fresh,
        out_reward, out_terminated, out_proprio, out_anchor_rel, out_root_err, out_terms_sum
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_step_kin_bm_indexed_bwd(
    const G1AdjConfig*   acfg,
    const BMTaskCfg*     tcfg,
    int32_t              with_term_penalty,
    const G1SubstepTape* tape_buf,
    const float*         q_out,
    const float*         v_out,
    const float*         ctrl,
    const float*         action,
    const float*         prev_action,
    const float*         mu_robot,
    const float*         com_off,
    const float*         ref_qpos_table,
    const float*         ref_body_pos_table,
    const float*         ref_body_quat_table,
    const float*         ref_body_lin_table,
    const float*         ref_body_ang_table,
    const int32_t*       ref_idx_cur,
    const int32_t*       ref_idx_prev,
    const uint8_t*       is_fresh,
    const float*         gq_out,
    const float*         gv_out,
    const float*         g_reward,
    const float*         g_proprio,
    const float*         g_anchor_rel,
    const float*         g_root_err,
    float*               gq_tot_scratch,
    float*               gv_tot_scratch,
    float*               gq_in,
    float*               gv_in,
    float*               gctrl_out,
    float*               gaction_out,
    float*               gprev_action_out,
    int32_t              wpb_mode,
    cudaStream_t         stream
) {
    if (acfg == nullptr || acfg->model == nullptr || tcfg == nullptr || tcfg->model == nullptr || tcfg->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = acfg->num_worlds;
    if (W <= 0) return 0;

    constexpr int WPB = 2;
    int grid = (W + WPB - 1) / WPB;
    bm_task::k_kin_bm_obs_rew_indexed_vjp<<<grid, 32 * WPB, 0, stream>>>(
        *tcfg, W, with_term_penalty,
        q_out, v_out, action, prev_action,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        ref_idx_cur, ref_idx_prev, is_fresh,
        gq_out, gv_out, g_reward, g_proprio, g_anchor_rel, g_root_err,
        gq_tot_scratch, gv_tot_scratch, gaction_out, gprev_action_out
    );
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return (int)ce;

    return g1_launch_adjoint(
        acfg,
        tape_buf,
        ctrl, mu_robot, com_off,
        gq_tot_scratch, gv_tot_scratch,
        gq_in, gv_in, gctrl_out,
        acfg->adj_failed_out,
        wpb_mode,
        stream
    );
}

// ============================================================================
// V4 FUSED STEP + KINEMATICS + BEYOND-MIMIC OBS/REW + 239D MULTI-BODY ERROR
// ============================================================================
extern "C" int g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
    const BMTaskCfg*   tcfg,
    int32_t            num_worlds,
    int32_t            with_term_penalty,
    const float*       q_out,
    const float*       v_out,
    const float*       action,
    const float*       prev_action,
    const float*       enc_bias,
    const float*       ref_qpos_table,
    const float*       ref_body_pos_table,
    const float*       ref_body_quat_table,
    const float*       ref_body_lin_table,
    const float*       ref_body_ang_table,
    const int32_t*     ref_idx_cur,
    const int32_t*     ref_idx_prev,
    const uint8_t*     is_fresh,
    float*             out_reward,
    float*             out_terminated,
    float*             out_proprio,
    float*             out_anchor_rel,
    float*             out_root_err,
    float*             out_terms_sum,
    float*             out_mberr,
    cudaStream_t       stream
) {
    if (tcfg == nullptr || tcfg->model == nullptr || tcfg->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_worlds <= 0) return 0;
    constexpr int WPB = 4;
    int grid = (num_worlds + WPB - 1) / WPB;
    bm_task::k_kin_bm_obs_rew_indexed_fwd<<<grid, 32 * WPB, 0, stream>>>(
        *tcfg, num_worlds, with_term_penalty,
        q_out, v_out, action, prev_action, enc_bias,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        ref_idx_cur, ref_idx_prev, is_fresh,
        out_reward, out_terminated, out_proprio, out_anchor_rel, out_root_err, out_terms_sum, out_mberr
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_step_kin_bm_indexed_v4_fwd(
    const G1SimConfig* scfg,
    const BMTaskCfg*   tcfg,
    int32_t            with_term_penalty,
    const float*       q_in,
    const float*       v_in,
    const float*       ws_in,
    const float*       ctrl,
    const float*       action,
    const float*       prev_action,
    const float*       mu_robot,
    const float*       com_off,
    const float*       enc_bias,
    const float*       ref_qpos_table,
    const float*       ref_body_pos_table,
    const float*       ref_body_quat_table,
    const float*       ref_body_lin_table,
    const float*       ref_body_ang_table,
    const int32_t*     ref_idx_cur,
    const int32_t*     ref_idx_prev,
    const uint8_t*     is_fresh,
    int32_t            clear_ws,
    G1SubstepTape*     tape_buf,
    int32_t            wpb_mode,
    float*             q_out,
    float*             v_out,
    float*             ws_out,
    float*             out_reward,
    float*             out_terminated,
    float*             out_proprio,
    float*             out_anchor_rel,
    float*             out_root_err,
    float*             out_terms_sum,
    float*             out_mberr,
    cudaStream_t       stream
) {
    if (scfg == nullptr || scfg->model == nullptr || tcfg == nullptr || tcfg->model == nullptr || tcfg->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = scfg->num_worlds;
    if (W <= 0) return 0;
    int rc = g1_launch_forward_pure(
        scfg,
        q_in, v_in, ctrl,
        mu_robot, com_off,
        nullptr,
        q_out, v_out,
        ws_in, ws_out,
        clear_ws, tape_buf, nullptr, wpb_mode,
        nullptr, nullptr, nullptr,
        stream
    );
    if (rc != 0) return rc;

    constexpr int WPB = 4;
    int grid = (W + WPB - 1) / WPB;
    bm_task::k_kin_bm_obs_rew_indexed_fwd<<<grid, 32 * WPB, 0, stream>>>(
        *tcfg, W, with_term_penalty,
        q_out, v_out, action, prev_action, enc_bias,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        ref_idx_cur, ref_idx_prev, is_fresh,
        out_reward, out_terminated, out_proprio, out_anchor_rel, out_root_err, out_terms_sum, out_mberr
    );
    return (int)cudaGetLastError();
}

extern "C" int g1_launch_step_kin_bm_indexed_v4_bwd_ex(
    const G1AdjConfig*   acfg,
    const BMTaskCfg*     tcfg,
    int32_t              with_term_penalty,
    const G1SubstepTape* tape_buf,
    const float*         q_out,
    const float*         v_out,
    const float*         ctrl,
    const float*         action,
    const float*         prev_action,
    const float*         mu_robot,
    const float*         com_off,
    const float*         ref_qpos_table,
    const float*         ref_body_pos_table,
    const float*         ref_body_quat_table,
    const float*         ref_body_lin_table,
    const float*         ref_body_ang_table,
    const int32_t*       ref_idx_cur,
    const int32_t*       ref_idx_prev,
    const uint8_t*       is_fresh,
    const float*         gq_out,
    const float*         gv_out,
    const float*         g_reward,
    const float*         g_proprio,
    const float*         g_anchor_rel,
    const float*         g_root_err,
    const float*         g_mberr,
    float*               gq_tot_scratch,
    float*               gv_tot_scratch,
    float*               gq_in,
    float*               gv_in,
    float*               gctrl_out,
    float*               gaction_out,
    float*               gprev_action_out,
    uint8_t*             adj_failed,
    int32_t              wpb_mode,
    cudaStream_t         stream
) {
    if (acfg == nullptr || acfg->model == nullptr || tcfg == nullptr || tcfg->model == nullptr || tcfg->bm == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int32_t W = acfg->num_worlds;
    if (W <= 0) return 0;

    constexpr int WPB = 2;
    int grid = (W + WPB - 1) / WPB;
    bm_task::k_kin_bm_obs_rew_indexed_vjp<<<grid, 32 * WPB, 0, stream>>>(
        *tcfg, W, with_term_penalty,
        q_out, v_out, action, prev_action,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        ref_idx_cur, ref_idx_prev, is_fresh,
        gq_out, gv_out, g_reward, g_proprio, g_anchor_rel, g_root_err,
        gq_tot_scratch, gv_tot_scratch, gaction_out, gprev_action_out, g_mberr
    );
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return (int)ce;

    return g1_launch_adjoint(
        acfg,
        tape_buf,
        ctrl, mu_robot, com_off,
        gq_tot_scratch, gv_tot_scratch,
        gq_in, gv_in, gctrl_out,
        (adj_failed != nullptr) ? adj_failed : acfg->adj_failed_out,
        wpb_mode,
        stream
    );
}

extern "C" int g1_launch_step_kin_bm_indexed_v4_bwd(
    const G1AdjConfig*   acfg,
    const BMTaskCfg*     tcfg,
    int32_t              with_term_penalty,
    const G1SubstepTape* tape_buf,
    const float*         q_out,
    const float*         v_out,
    const float*         ctrl,
    const float*         action,
    const float*         prev_action,
    const float*         mu_robot,
    const float*         com_off,
    const float*         ref_qpos_table,
    const float*         ref_body_pos_table,
    const float*         ref_body_quat_table,
    const float*         ref_body_lin_table,
    const float*         ref_body_ang_table,
    const int32_t*       ref_idx_cur,
    const int32_t*       ref_idx_prev,
    const uint8_t*       is_fresh,
    const float*         gq_out,
    const float*         gv_out,
    const float*         g_reward,
    const float*         g_proprio,
    const float*         g_anchor_rel,
    const float*         g_root_err,
    const float*         g_mberr,
    float*               gq_tot_scratch,
    float*               gv_tot_scratch,
    float*               gq_in,
    float*               gv_in,
    float*               gctrl_out,
    float*               gaction_out,
    float*               gprev_action_out,
    int32_t              wpb_mode,
    cudaStream_t         stream
) {
    return g1_launch_step_kin_bm_indexed_v4_bwd_ex(
        acfg, tcfg, with_term_penalty, tape_buf,
        q_out, v_out, ctrl, action, prev_action, mu_robot, com_off,
        ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
        ref_body_lin_table, ref_body_ang_table,
        ref_idx_cur, ref_idx_prev, is_fresh,
        gq_out, gv_out, g_reward, g_proprio, g_anchor_rel, g_root_err, g_mberr,
        gq_tot_scratch, gv_tot_scratch, gq_in, gv_in, gctrl_out,
        gaction_out, gprev_action_out,
        (acfg != nullptr) ? acfg->adj_failed_out : nullptr,
        wpb_mode, stream
    );
}
