"""GSAC V5 Unified Rollout-as-Collect + All-Step Sobolev + Multi-Step Soft-TD(lambda) Engine.

Pure Off-Policy GSAC Paradigm (ZERO NablaMimic BPTT-to-Actor, ZERO PODS regression!):
  - Single unified W x H differentiable G1Cuda rollout eliminates duplicate physics simulation
    between collection and Sobolev gradient computation.
  - Simultaneously produces in ONE forward+backward pass (100% zero-sync, CUDA-Graph-safe):
      1. W x H transitions pushed directly into HistRingReplay (store_phys=False -> 2x less VRAM!)
      2. W x H exact Truncated Soft-TD(lambda) multi-step scalar Critic targets G_k^(lambda)
      3. W x H_keep exact analytical Sobolev action gradient targets nabla_{a_k} Q^(H-k)(s_k, a_k)
         for ALL steps k = 0 .. H_keep-1 (reclaiming 8-12x wasted exact physics gradients!)
  - Actor ALWAYS updates exclusively via GSAC SAC policy gradient max_pi E[Q(s, pi(s)) - alpha log pi].
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_NUM_BODIES,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
    _BwdCtrlRmsArgs,
    _StepPackMuxArgs,
)

from .fast_kernels import FastRunningNorm
from .fast_nets import FastActor, FastDoubleCritic
from .fast_sobolev import (
    dense_track_bonus_bwd_add,
    dense_track_bonus_fwd,
    pack_gsac_obs_bf16,
    rms_clip_inplace,
)
from .hist_replay import HistRingReplay
from .networks import G1TrackingTask


class FastRolloutCollector:
    """Unified W x H Rollout-as-Collect + Soft-TD(lambda) + All-Step Sobolev Engine."""

    def __init__(
        self,
        *,
        num_envs: int,
        horizon: int,
        sob_keep: int,
        sim: G1TaskEngine,
        task: G1TrackingTask,
        fast_actor: FastActor,
        fast_critic: FastDoubleCritic,
        replay: HistRingReplay,
        sampler: Any,
        reward_normalizer: Any | None,
        actor_obs_norm: FastRunningNorm | None = None,
        critic_obs_norm: FastRunningNorm | None = None,
        gamma: float = 0.98,
        td_lambda: float = 0.95,
        kappa: float = 2.0,
        sob_clip: str = "rms",
        grad_q_agg: str = "mean",
        dr: bool = True,
        obs_noise: bool = True,
        reset_noise: bool = True,
        with_term_penalty: bool = True,
        max_episode_steps: int = 500,
        short_long_ep: bool = True,
        dense_w_t: torch.Tensor | None = None,
        norm_stride: int = 4,
        enable_actor_phys: bool = False,
        phys_grad_clip: float = 10.0,
        phys_use_entropy: bool = True,
        max_horizon: int | None = None,
        v_bound: float | None = None,
        clip_end_boot: str = "next",
    ):
        assert horizon >= 1
        assert 1 <= sob_keep <= horizon
        assert int(num_envs) <= int(sim.num_envs)
        h_max = max(int(horizon), int(max_horizon or horizon))
        assert h_max <= int(sim.max_horizon)
        assert grad_q_agg in ("mean", "min")
        assert sob_clip in ("median", "rms")

        self.w = int(num_envs)
        self.h = int(horizon)
        self.h_max = h_max
        self.h_keep = int(sob_keep)
        self.sim = sim
        self.task = task
        self.fast_actor = fast_actor
        self.fast_critic = fast_critic
        self.replay = replay
        self.sampler = sampler
        self.reward_normalizer = reward_normalizer
        self.actor_obs_norm = actor_obs_norm
        self.critic_obs_norm = critic_obs_norm
        self.gamma = float(gamma)
        self.td_lambda = float(td_lambda)
        self.kappa = float(kappa)
        self.sob_clip = str(sob_clip)
        self.grad_q_agg = str(grad_q_agg)
        self.dr = bool(dr)
        self.obs_noise = bool(obs_noise)
        self.reset_noise = bool(reset_noise)
        self.with_term_penalty = bool(with_term_penalty)
        self.max_ep = int(max_episode_steps)
        self.dense_w_t = dense_w_t
        self.norm_stride = max(int(norm_stride), 1)
        self.enable_actor_phys = bool(enable_actor_phys)
        self.phys_grad_clip = float(phys_grad_clip)
        self.phys_use_entropy = bool(phys_use_entropy)
        self.v_bound = None if v_bound is None else float(v_bound)
        assert clip_end_boot in ("next", "pre"), clip_end_boot
        self.clip_end_pre = (str(clip_end_boot) == "pre")
        self.is_bones = bool(getattr(task, "is_bones", False))
        self.bones_lib = getattr(task, "bones_lib", None)
        if self.is_bones and self.bones_lib is not None:
            self.bones_lib.bind_engine(sim)
        self.deployable = (task.actor_obs_mode == "deployable")
        self.obs_hist = int(getattr(task, "obs_hist", 1))
        self.use_mberr = bool(getattr(task, "use_mberr", False))
        self.ori_mode = str(getattr(task, "ori_mode", "full6d"))
        self.need_mberr = self.use_mberr or (self.dense_w_t is not None)
        self.anc_a_dim = 6 if self.deployable else 13
        self.action_range = float(task.action_range)
        self.dev = task.device

        dev = self.dev
        w, h, hmax, hk = self.w, self.h, self.h_max, self.h_keep

        # Short/long episode mix (75% short 125 steps, 25% full 500 steps)
        if short_long_ep and self.max_ep > 125:
            short_cut = (3 * w) // 4
            mep = torch.full((w,), self.max_ep, dtype=torch.int32, device=dev)
            mep[:short_cut] = 125
            self.max_ep_per_env = mep
        else:
            self.max_ep_per_env = torch.full((w,), self.max_ep, dtype=torch.int32, device=dev)

        # Contiguous static reference tables (or compact BONES-SEED step materialization buffers!)
        self.ref_last_i32 = task.ref_last_i32.contiguous()
        if self.is_bones:
            assert self.bones_lib is not None
            self.ref_qpos_xyzw = None
            self.ref_body_pos = None
            self.ref_body_quat = None
            self.ref_body_lin = None
            self.ref_body_ang = None
            self.goal_feat = self.bones_lib.ref
            self._bones_qpos = torch.empty((hmax, 2 * w, G1_NQ), dtype=torch.float32, device=dev)
            self._bones_bpos = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_bquat = torch.empty((hmax, w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
            self._bones_blin = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_bang = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_rst_qpos = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
            self._bones_rst_bpos = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_rst_bquat = torch.empty((w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
            self._bones_rst_blin = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_rst_bang = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_idx_cur = torch.arange(w, dtype=torch.int32, device=dev)
            self._bones_idx_prev = torch.arange(w, 2 * w, dtype=torch.int32, device=dev)
        else:
            self.ref_qpos_xyzw = task.ref_qpos_xyzw.contiguous()
            self.ref_body_pos = task.ref_body_pos.contiguous()
            self.ref_body_quat = task.ref_body_quat.contiguous()
            self.ref_body_lin = task.ref_body_lin.contiguous()
            self.ref_body_ang = task.ref_body_ang.contiguous()
            self.goal_feat = task.goal_feat.contiguous()
            self._bones_qpos = None
            self._bones_bpos = None
            self._bones_bquat = None
            self._bones_blin = None
            self._bones_bang = None
            self._bones_rst_qpos = None
            self._bones_rst_bpos = None
            self._bones_rst_bquat = None
            self._bones_rst_blin = None
            self._bones_rst_bang = None
            self._bones_idx_cur = None
            self._bones_idx_prev = None

        # Obs noise limits
        self._prop_noise_lim = task._proprio_noise_lim.contiguous()
        if self.deployable:
            self._anc_a_noise_lim = task._anchor_noise_lim[3:9].contiguous()
        else:
            self._anc_a_noise_lim = torch.cat(
                (task._anchor_noise_lim, task._root_err_noise_lim), dim=0
            ).contiguous()

        # Preallocated per-step start states (index 0..hmax; supports seamless progressive horizon expansion!)
        self.q_buf = [torch.empty((w, G1_NQ), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.v_buf = [torch.empty((w, G1_NV), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.ws_buf = [torch.empty((w, G1_NV), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.pa_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.fresh_buf = [torch.empty((w,), dtype=torch.uint8, device=dev) for _ in range(hmax + 1)]
        self.fric_buf = [torch.empty((w,), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.enc_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.com_buf = [torch.empty((w, 3), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.prop_noisy_all = torch.empty((hmax + 1, w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.anc_a_noisy_all = torch.empty((hmax + 1, w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.prop_noisy_post_all = torch.empty((hmax, w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.anc_a_noisy_post_all = torch.empty((hmax, w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_post_all = torch.empty((hmax, w, task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.frame_all = torch.empty((hmax + 1, w), dtype=torch.int32, device=dev)
        self.frame_post_all = torch.empty((hmax, w), dtype=torch.int32, device=dev)
        self.ep_all = torch.empty((hmax + 1, w), dtype=torch.int32, device=dev)
        self._arange_h_max = torch.arange(hmax, dtype=torch.int64, device=dev)
        self._arange_h = self._arange_h_max[:h]

        self.prop_noisy_buf = [self.prop_noisy_all[k] for k in range(hmax + 1)]
        self.anc_a_noisy_buf = [self.anc_a_noisy_all[k] for k in range(hmax + 1)]
        self.frame_buf = [self.frame_all[k] for k in range(hmax + 1)]
        self.ep_buf = [self.ep_all[k] for k in range(hmax + 1)]
        self.hist_buf = [
            torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
            for _ in range(hmax + 1)
        ]

        # Contiguous [hmax, W, ...] views for zero-copy flat slicing into Critic/Sobolev updates!
        self.aobs_all = torch.empty((hmax + 1, w, task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_all = torch.empty((hmax + 1, w, task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.act_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
        self.logp_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.term_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.done_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.trunc_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.bad_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.cend_all = torch.empty((hmax, w), dtype=torch.bool, device=dev) if self.clip_end_pre else None

        # Pre-reset post-step states needed for exact v4_bwd & terminal bootstrap
        self.q_post = [torch.empty((w, G1_NQ), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.v_post = [torch.empty((w, G1_NV), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.ws_post = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.ctrl_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.a_nm_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.frame_post = [self.frame_post_all[k] for k in range(hmax)]
        self.rew_raw = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rew_pure_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.term_f = torch.empty((w,), dtype=torch.float32, device=dev)
        self.prop_post = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.anc_post = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rerr_post = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.mberr_post = (
            [torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) for _ in range(hmax)]
            if self.need_mberr
            else None
        )
        self.hist_post = torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.aobs_post = torch.empty((w, task.actor_obs_dim), dtype=torch.bfloat16, device=dev)

        # Terminal pre-reset state H (exact bootstrap even if step H-1 truncated/reset!)
        self.aobs_H_raw = torch.empty((w, task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_H_raw = self.cobs_post_all[h - 1]

        # Reset scratch
        self.rst_frames = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_rew = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_term = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.rst_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rst_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.rst_mberr = (
            torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.need_mberr else None
        )
        self.rst_prop_noisy = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.rst_anc_a_noisy = torch.empty((w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.rst_hist_prop = torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.rst_aobs = torch.empty((w, task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.rst_cobs = torch.empty((w, task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self._zero_u8 = torch.zeros((w,), dtype=torch.uint8, device=dev)

        # Noise & Actor/Critic workspaces (dedicated slots 40..40+hmax, zero aliasing with stream_nn!)
        self.eps_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.actor_ws = [fast_actor.get_workspace(w, slot=40 + k) for k in range(hmax + 1)]
        self.crit_ws_H = fast_critic.get_workspace(w, slot=40)
        self.crit_ws_tdlam = (
            fast_critic.get_workspace((h - 1) * w, slot=41) if h > 1 else None
        )
        self.crit_ws_pre = (
            fast_critic.get_workspace(h * w, slot=42) if self.clip_end_pre else None
        )

        # Outputs for Critic Multi-Step Soft-TD(lambda) ([hmax, W] flat-viewable!)
        self.td_target_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.td_valid_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_next_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)

        # Outputs for All-Step Sobolev ([H_keep, W, A] & [H_keep, W], flat-viewable!)
        self.sob_ga_all = torch.empty((hk, w, G1_NU), dtype=torch.float32, device=dev)
        self.sob_valid_all = torch.empty((hk, w), dtype=torch.bool, device=dev)

        # Preallocated reverse adjoint scratch
        self.gq = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.gv = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.gq_in = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.gv_in = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.gctrl = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_bm = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_bm = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_next = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_ctrl = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_clean = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gr_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_logp_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_aobs_k = torch.empty((w, task.actor_obs_dim), dtype=torch.float32, device=dev)
        self.g_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.g_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.g_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.g_mberr = (
            torch.zeros((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.need_mberr else None
        )
        self.d_hist = (
            torch.zeros((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.d_hist_tmp = (
            torch.zeros((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.boot_scale = torch.empty((2, w), dtype=torch.float32, device=dev)
        self.ok_suffix = torch.empty((w,), dtype=torch.bool, device=dev)
        self.ok_phys = torch.empty((w,), dtype=torch.bool, device=dev)
        self.ga_phys_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.d_logp_phys_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.phys_w_sum = torch.zeros((), dtype=torch.float32, device=dev)
        self.phys_valid_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.phys_gnorm_out = torch.zeros((), dtype=torch.float32, device=dev)
        if self.enable_actor_phys:
            self.phys_g_flat, self.phys_g_views = fast_actor.alloc_grad_buffer()
        else:
            self.phys_g_flat = None
            self.phys_g_views = None

        # Scalar log outputs (zero host sync!)
        self.rew_mean_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.term_rate_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.done_rate_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.clip_stats = torch.zeros((2,), dtype=torch.float32, device=dev)
        self.clip_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.nonfin_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.valid_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.targ_norm_out = torch.zeros((), dtype=torch.float32, device=dev)

        # V5 deep step-level CUDA fusion scratch & counter (100% CUDA-Graph-safe)
        self._v5_rng_counter = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._v5_row_sq = torch.empty((w,), dtype=torch.float32, device=dev)
        self._v5_row_fin_all = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_row_fin_phys = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_accum = torch.zeros((6,), dtype=torch.float32, device=dev)
        self.use_v5_fuse = (
            (self.ori_mode == "full6d")
            and (self.dense_w_t is None)
            and (self.sob_clip == "rms")
            and hasattr(sim._lib, "g1_launch_pack_post_and_mux_v5")
        )

        # Ensure physics tapes & adjoint scratch are allocated BEFORE CUDA Graph capture
        for k in range(hmax):
            sim._get_tape_buf(w, k, dev)
        sim._get_adj_tot_scratch(w, dev)
        if self.reward_normalizer is not None:
            self.reward_normalizer._ensure_g_r_shape(w)

        self.reset_all()

    @torch.no_grad()
    def set_horizon(self, new_h: int) -> None:
        """Seamlessly switch rollout horizon (preserving live state [old_h] -> [new_h])."""
        new_h = int(new_h)
        assert 1 <= new_h <= self.h_max, f"new_h={new_h} > h_max={self.h_max}"
        old_h = self.h
        if new_h == old_h:
            return
        self.q_buf[new_h].copy_(self.q_buf[old_h])
        self.v_buf[new_h].copy_(self.v_buf[old_h])
        self.ws_buf[new_h].copy_(self.ws_buf[old_h])
        self.pa_buf[new_h].copy_(self.pa_buf[old_h])
        self.frame_buf[new_h].copy_(self.frame_buf[old_h])
        self.ep_buf[new_h].copy_(self.ep_buf[old_h])
        self.fresh_buf[new_h].copy_(self.fresh_buf[old_h])
        self.fric_buf[new_h].copy_(self.fric_buf[old_h])
        self.enc_buf[new_h].copy_(self.enc_buf[old_h])
        self.com_buf[new_h].copy_(self.com_buf[old_h])
        self.prop_noisy_buf[new_h].copy_(self.prop_noisy_buf[old_h])
        self.anc_a_noisy_buf[new_h].copy_(self.anc_a_noisy_buf[old_h])
        self.hist_buf[new_h].copy_(self.hist_buf[old_h])
        self.aobs_all[new_h].copy_(self.aobs_all[old_h])
        self.cobs_all[new_h].copy_(self.cobs_all[old_h])
        self.h = new_h
        self._arange_h = self._arange_h_max[:new_h]
        self.cobs_H_raw = self.cobs_post_all[new_h - 1]
        self.crit_ws_tdlam = self.fast_critic.get_workspace((new_h - 1) * self.w, slot=41) if new_h > 1 else None
        if self.clip_end_pre:
            self.crit_ws_pre = self.fast_critic.get_workspace(new_h * self.w, slot=42)

    @torch.no_grad()
    def _build_noisy_parts(
        self,
        q_t: torch.Tensor,
        fr_i32: torch.Tensor,
        prop_clean: torch.Tensor,
        anc_clean: torch.Tensor,
        rerr_clean: torch.Tensor,
        out_prop_noisy: torch.Tensor,
        out_anc_a_noisy: torch.Tensor,
    ) -> None:
        if self.obs_noise:
            p_n = (torch.rand((self.w, BM_PROPRIO_DIM), device=self.dev) * 2.0 - 1.0) * self._prop_noise_lim
            out_prop_noisy.copy_((prop_clean + p_n).to(torch.bfloat16))
        else:
            out_prop_noisy.copy_(prop_clean.to(torch.bfloat16))

        if self.deployable:
            base_a = (
                self.task.compute_tilt_ori6d(q_t, fr_i32.long())
                if self.ori_mode == "tilt_only"
                else anc_clean[:, 3:9]
            )
        else:
            base_a = torch.cat((anc_clean, rerr_clean), dim=-1)

        if self.obs_noise:
            a_n = (torch.rand((self.w, self.anc_a_dim), device=self.dev) * 2.0 - 1.0) * self._anc_a_noise_lim
            out_anc_a_noisy.copy_((base_a + a_n).to(torch.bfloat16))
        else:
            out_anc_a_noisy.copy_(base_a.to(torch.bfloat16))

    @torch.no_grad()
    def _assemble_aobs_from_hist(
        self,
        hist_bf16: torch.Tensor,
        anc_a_bf16: torch.Tensor,
        fr_i32: torch.Tensor,
        aobs_out: torch.Tensor,
    ) -> None:
        h_off = self.obs_hist * BM_PROPRIO_DIM
        aobs_out[:, :h_off].copy_(hist_bf16.view(self.w, h_off))
        aobs_out[:, h_off : h_off + self.anc_a_dim].copy_(anc_a_bf16)
        g_off = h_off + self.anc_a_dim
        aobs_out[:, g_off:].copy_(self.task.goal_ref(fr_i32.long()).to(torch.bfloat16))

    @torch.no_grad()
    def _obs_from_reset(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        pa: torch.Tensor,
        fr_i32: torch.Tensor,
        fric: torch.Tensor,
        eb: torch.Tensor,
        com: torch.Tensor,
        out_prop_noisy: torch.Tensor,
        out_anc_a_noisy: torch.Tensor,
        out_hist: torch.Tensor,
        aobs_out: torch.Tensor,
        cobs_out: torch.Tensor,
    ) -> None:
        tcfg = self.sim._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)
        mb_ptr = _ptr(self.rst_mberr) if self.rst_mberr is not None else ctypes.c_void_p(0)
        if self.is_bones:
            assert (
                self.bones_lib is not None
                and self._bones_rst_qpos is not None
                and self._bones_rst_bpos is not None
                and self._bones_rst_bquat is not None
                and self._bones_rst_blin is not None
                and self._bones_rst_bang is not None
                and self._bones_idx_cur is not None
            )
            self.sim.bones_materialize_ref(
                self.bones_lib.ref,
                fr_i32,
                out_qpos_xyzw=self._bones_rst_qpos,
                out_body_pos=self._bones_rst_bpos,
                out_body_quat_wxyz=self._bones_rst_bquat,
                out_body_lin_vel=self._bones_rst_blin,
                out_body_ang_vel=self._bones_rst_bang,
            )
            rqp_p, rbp_p, rbq_p, rbl_p, rba_p = (
                _ptr(self._bones_rst_qpos),
                _ptr(self._bones_rst_bpos),
                _ptr(self._bones_rst_bquat),
                _ptr(self._bones_rst_blin),
                _ptr(self._bones_rst_bang),
            )
            idx_c_p = _ptr(self._bones_idx_cur)
            idx_p_p = _ptr(self._bones_idx_cur)
        else:
            rqp_p, rbp_p, rbq_p, rbl_p, rba_p = (
                _ptr(self.ref_qpos_xyzw),
                _ptr(self.ref_body_pos),
                _ptr(self.ref_body_quat),
                _ptr(self.ref_body_lin),
                _ptr(self.ref_body_ang),
            )
            idx_c_p = _ptr(fr_i32)
            idx_p_p = _ptr(fr_i32)
        rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg),
            self.w,
            0,
            _ptr(q),
            _ptr(v),
            _ptr(pa),
            _ptr(pa),
            _ptr(eb),
            rqp_p,
            rbp_p,
            rbq_p,
            rbl_p,
            rba_p,
            idx_c_p,
            idx_p_p,
            _ptr(self._zero_u8),
            _ptr(self.rst_rew),
            _ptr(self.rst_term),
            _ptr(self.rst_prop),
            _ptr(self.rst_anc),
            _ptr(self.rst_rerr),
            ctypes.c_void_p(0),
            mb_ptr,
            st,
        )
        if rc != 0:
            raise RuntimeError(f"reset kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")

        pack_gsac_obs_bf16(
            self.rst_prop,
            self.rst_anc,
            self.rst_rerr,
            fr_i32,
            self.ref_last_i32,
            self.goal_feat,
            fric,
            eb,
            com,
            None,
            cobs_out,
            goal_steps=self.task.goal_steps,
            deployable=self.deployable,
            mberr=self.rst_mberr if self.use_mberr else None,
        )
        self._build_noisy_parts(
            q, fr_i32, self.rst_prop, self.rst_anc, self.rst_rerr, out_prop_noisy, out_anc_a_noisy
        )
        out_hist.copy_(out_prop_noisy.unsqueeze(1).expand(self.w, self.obs_hist, BM_PROPRIO_DIM))
        self._assemble_aobs_from_hist(out_hist, out_anc_a_noisy, fr_i32, aobs_out)

    @torch.no_grad()
    def reset_all(self) -> None:
        self.sampler.sample_frames_into(self.rst_frames)
        st = self.task.sample_reset_states(self.rst_frames.long(), dr=self.dr, reset_noise=self.reset_noise)
        self.q_buf[0].copy_(st["q"])
        self.v_buf[0].copy_(st["v"])
        self.ws_buf[0].zero_()
        self.pa_buf[0].copy_(st["prev_a"])
        self.frame_buf[0].copy_(st["frame"].to(torch.int32))
        self.ep_buf[0].copy_(st["ep"].to(torch.int32))
        self.fresh_buf[0].copy_(st["is_fresh"].to(torch.uint8))
        self.fric_buf[0].copy_(st["friction"])
        self.enc_buf[0].copy_(st["enc_bias"])
        self.com_buf[0].copy_(st["com"])
        self._obs_from_reset(
            self.q_buf[0],
            self.v_buf[0],
            self.pa_buf[0],
            self.frame_buf[0],
            self.fric_buf[0],
            self.enc_buf[0],
            self.com_buf[0],
            self.prop_noisy_buf[0],
            self.anc_a_noisy_buf[0],
            self.hist_buf[0],
            self.aobs_all[0],
            self.cobs_all[0],
        )
        # Mirror initial live state into slot [h] because rollout_collect_and_bwd
        # advances [h] -> [0] at the START of each rollout (preserving [0..h-1] intact after!).
        h = self.h
        self.q_buf[h].copy_(self.q_buf[0])
        self.v_buf[h].copy_(self.v_buf[0])
        self.ws_buf[h].copy_(self.ws_buf[0])
        self.pa_buf[h].copy_(self.pa_buf[0])
        self.frame_buf[h].copy_(self.frame_buf[0])
        self.ep_buf[h].copy_(self.ep_buf[0])
        self.fresh_buf[h].copy_(self.fresh_buf[0])
        self.fric_buf[h].copy_(self.fric_buf[0])
        self.enc_buf[h].copy_(self.enc_buf[0])
        self.com_buf[h].copy_(self.com_buf[0])
        self.prop_noisy_buf[h].copy_(self.prop_noisy_buf[0])
        self.anc_a_noisy_buf[h].copy_(self.anc_a_noisy_buf[0])
        self.hist_buf[h].copy_(self.hist_buf[0])
        self.aobs_all[h].copy_(self.aobs_all[0])
        self.cobs_all[h].copy_(self.cobs_all[0])

    @torch.no_grad()
    def _tilt_ori_vjp_into_gq(self, q_step: torch.Tensor, frame_i32: torch.Tensor, g_ori6: torch.Tensor) -> None:
        with torch.enable_grad():
            q_req = q_step.detach().requires_grad_(True)
            ori6 = self.task.compute_tilt_ori6d(q_req, frame_i32.long())
            (gq_tilt,) = torch.autograd.grad(ori6, q_req, grad_outputs=g_ori6)
        self.gq.add_(gq_tilt)

    @torch.no_grad()
    def commit_to_replay_and_norms(self, *, push_replay: bool = True) -> None:
        """Commit completed rollout buffers on main_stream (race-free before dual-stream fork!)."""
        h = self.h
        # 1. Update running obs normalizers (strided across rollout frames)
        for k in range(0, h, self.norm_stride):
            if self.actor_obs_norm is not None:
                self.actor_obs_norm.update(self.aobs_all[k])
            if self.critic_obs_norm is not None:
                self.critic_obs_norm.update(self.cobs_all[k])

        # 2. Update reward normalizer & reset curriculum sampler
        if self.reward_normalizer is not None:
            for k in range(h):
                self.reward_normalizer.update_from_transitions(self.rew_all[k], self.done_all[k])
        if self.is_bones:
            scores_h = (self.rew_pure_all[:h] / self.task.max_reward) * (~self.term_all[:h]).float()
            self.sampler.update(self.frame_post_all[:h], scores_h, self.term_all[:h])
        else:
            for k in range(h):
                step_score = (self.rew_pure_all[k] / self.task.max_reward) * (~self.term_all[k]).float()
                self.sampler.update(self.frame_post_all[k], step_score, self.term_all[k])

        # 3. Single batched chunk write into HistRingReplay (exact n-step + hard-prio!)
        if push_replay:
            if self.clip_end_pre and self.cend_all is not None:
                c_mask = self.cend_all[:h] & (~self.term_all[:h])
                cm2 = c_mask.unsqueeze(-1)
                np_in = torch.where(cm2, self.prop_noisy_all[:h], self.prop_noisy_post_all[:h])
                na_in = torch.where(cm2, self.anc_a_noisy_all[:h], self.anc_a_noisy_post_all[:h])
                nc_in = torch.where(cm2, self.cobs_all[:h], self.cobs_post_all[:h])
                nf_in = torch.where(c_mask, self.frame_all[:h], self.frame_post_all[:h])
            else:
                np_in = self.prop_noisy_post_all[:h]
                na_in = self.anc_a_noisy_post_all[:h]
                nc_in = self.cobs_post_all[:h]
                nf_in = self.frame_post_all[:h]
            self.replay.add_chunk(
                prop_noisy=self.prop_noisy_all[:h],
                next_prop_noisy=np_in,
                anc_noisy=self.anc_a_noisy_all[:h],
                next_anc_noisy=na_in,
                cobs=self.cobs_all[:h],
                next_cobs=nc_in,
                action=self.act_all[:h],
                reward=self.rew_all[:h],
                done=self.done_all[:h],
                trunc_boot=self.trunc_all[:h],
                frame_t=self.frame_all[:h],
                next_frame_t=nf_in,
                ep_t=self.ep_all[:h],
                arange_h=self._arange_h,
                term=self.term_all[:h],
                rew_norm=self.rew_pure_all[:h] / self.task.max_reward,
            )

    @torch.no_grad()
    def rollout_collect_and_bwd(
        self,
        alpha: torch.Tensor,
        reward_scale: torch.Tensor,
        *,
        do_sobolev: bool = True,
        do_td_lam: bool = True,
        do_actor_phys: bool = False,
        use_snapshot: bool = False,
        deterministic: bool = False,
        eps_override: list[torch.Tensor] | None = None,
        push_replay: bool = True,
        defer_commit: bool = False,
    ) -> None:
        """Run unified W x H rollout: collect -> replay -> Soft-TD(lambda) -> All-Step Sobolev + V6 Direct Phys Grad."""
        w, h, hk = self.w, self.h, self.h_keep
        need_bwd = bool(do_sobolev or do_actor_phys)
        if do_actor_phys:
            assert self.phys_g_flat is not None and self.phys_g_views is not None
        sim = self.sim
        dev = self.dev
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        scfg = sim._make_sim_cfg(w, record_tape=need_bwd)
        acfg = sim._make_adj_cfg(w)
        tcfg = sim._make_task_cfg()
        with_tp = int(self.with_term_penalty)

        # ---- 0a. ADVANCE LIVE ENV STATE FROM PREVIOUS ROLLOUT: [H] -> [0] ----
        # MUST happen at the START of the next rollout (never the end!), so that
        # slots [0..H-1] of the completed rollout stay 100% intact for replay
        # commit_to_replay_and_norms, inbox copy, Soft-TD(lambda), and All-Step Sobolev k=0!
        self.q_buf[0].copy_(self.q_buf[h])
        self.v_buf[0].copy_(self.v_buf[h])
        self.ws_buf[0].copy_(self.ws_buf[h])
        self.pa_buf[0].copy_(self.pa_buf[h])
        self.frame_buf[0].copy_(self.frame_buf[h])
        self.ep_buf[0].copy_(self.ep_buf[h])
        self.fresh_buf[0].copy_(self.fresh_buf[h])
        self.fric_buf[0].copy_(self.fric_buf[h])
        self.enc_buf[0].copy_(self.enc_buf[h])
        self.com_buf[0].copy_(self.com_buf[h])
        self.prop_noisy_buf[0].copy_(self.prop_noisy_buf[h])
        self.anc_a_noisy_buf[0].copy_(self.anc_a_noisy_buf[h])
        self.hist_buf[0].copy_(self.hist_buf[h])
        self.aobs_all[0].copy_(self.aobs_all[h])
        self.cobs_all[0].copy_(self.cobs_all[h])

        # ---- 0b. PRE-SAMPLE 1 RESET POOL PER ROLLOUT (16x fewer reset FKs!) ----
        self.sampler.sample_frames_into(self.rst_frames)
        rst = self.task.sample_reset_states(
            self.rst_frames.long(), dr=self.dr, reset_noise=self.reset_noise
        )
        self._obs_from_reset(
            rst["q"],
            rst["v"],
            rst["prev_a"],
            self.rst_frames,
            rst["friction"],
            rst["enc_bias"],
            rst["com"],
            self.rst_prop_noisy,
            self.rst_anc_a_noisy,
            self.rst_hist_prop,
            self.rst_aobs,
            self.rst_cobs,
        )
        rst_q = rst["q"]
        rst_v = rst["v"]
        rst_pa = rst["prev_a"]
        rst_ep_i32 = rst["ep"].to(torch.int32)
        rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
        rst_fric = rst["friction"]
        rst_enc = rst["enc_bias"]
        rst_com = rst["com"]

        # ---- 1. FORWARD ROLLOUT-AS-COLLECT: k = 0 .. H-1 ----
        use_fuse = bool(self.use_v5_fuse)
        if use_fuse:
            self._v5_rng_counter.add_(1)
        for k in range(h):
            if (not defer_commit) and (k % self.norm_stride) == 0:
                if self.actor_obs_norm is not None:
                    self.actor_obs_norm.update(self.aobs_all[k])
                if self.critic_obs_norm is not None:
                    self.critic_obs_norm.update(self.cobs_all[k])

            if eps_override is not None:
                self.eps_buf[k].copy_(eps_override[k])
            elif not deterministic:
                self.eps_buf[k].normal_()

            act_k, logp_k = self.fast_actor.sample_fwd(
                self.aobs_all[k],
                self.eps_buf[k],
                self.actor_ws[k],
                deterministic=deterministic,
                use_snapshot=use_snapshot,
            )
            self.act_all[k].copy_(act_k)
            self.logp_all[k].copy_(logp_k)

            tape_k = sim._get_tape_buf(w, k, dev) if need_bwd else None
            mb_out_ptr = (
                _ptr(self.mberr_post[k]) if self.mberr_post is not None else ctypes.c_void_p(0)
            )
            if use_fuse:
                if self.is_bones:
                    assert (
                        self.bones_lib is not None
                        and self._bones_qpos is not None
                        and self._bones_bpos is not None
                        and self._bones_bquat is not None
                        and self._bones_blin is not None
                        and self._bones_bang is not None
                        and self._bones_idx_cur is not None
                        and self._bones_idx_prev is not None
                    )
                    rc = sim._lib.g1_launch_bones_step_kin_bm_v5_fwd(
                        ctypes.byref(scfg),
                        ctypes.byref(tcfg),
                        with_tp,
                        int(sim.residual_action),
                        float(self.action_range),
                        int(self.bones_lib.is_fp16),
                        _ptr(act_k),
                        _ptr(self.q_buf[k]),
                        _ptr(self.v_buf[k]),
                        _ptr(self.ws_buf[k]),
                        _ptr(self.pa_buf[k]),
                        _ptr(self.fric_buf[k]),
                        _ptr(self.com_buf[k]),
                        _ptr(self.enc_buf[k]),
                        _ptr(self.bones_lib.ref),
                        _ptr(self.ref_last_i32),
                        _ptr(self.frame_buf[k]),
                        _ptr(self.fresh_buf[k]),
                        _ptr(self._bones_idx_cur),
                        _ptr(self._bones_idx_prev),
                        _ptr(self._bones_qpos[k]),
                        _ptr(self._bones_bpos[k]),
                        _ptr(self._bones_bquat[k]),
                        _ptr(self._bones_blin[k]),
                        _ptr(self._bones_bang[k]),
                        0,
                        _ptr(tape_k) if tape_k is not None else ctypes.c_void_p(0),
                        int(sim.fwd_wpb),
                        _ptr(self.a_nm_buf[k]),
                        _ptr(self.ctrl_buf[k]),
                        _ptr(self.frame_post[k]),
                        _ptr(self.q_post[k]),
                        _ptr(self.v_post[k]),
                        _ptr(self.ws_post),
                        _ptr(self.rew_raw),
                        _ptr(self.term_f),
                        _ptr(self.prop_post),
                        _ptr(self.anc_post),
                        _ptr(self.rerr_post),
                        mb_out_ptr,
                        st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"v5 bones_step_kin_bm_v5_fwd failed ({rc})")
                else:
                    rc = sim._lib.g1_launch_step_kin_bm_indexed_v5_fwd(
                        ctypes.byref(scfg),
                        ctypes.byref(tcfg),
                        with_tp,
                        int(sim.residual_action),
                        float(self.action_range),
                        _ptr(act_k),
                        _ptr(self.q_buf[k]),
                        _ptr(self.v_buf[k]),
                        _ptr(self.ws_buf[k]),
                        _ptr(self.pa_buf[k]),
                        _ptr(self.fric_buf[k]),
                        _ptr(self.com_buf[k]),
                        _ptr(self.enc_buf[k]),
                        _ptr(self.ref_qpos_xyzw),
                        _ptr(self.ref_body_pos),
                        _ptr(self.ref_body_quat),
                        _ptr(self.ref_body_lin),
                        _ptr(self.ref_body_ang),
                        _ptr(self.ref_last_i32),
                        _ptr(self.frame_buf[k]),
                        _ptr(self.fresh_buf[k]),
                        0,
                        _ptr(tape_k) if tape_k is not None else ctypes.c_void_p(0),
                        int(sim.fwd_wpb),
                        _ptr(self.a_nm_buf[k]),
                        _ptr(self.ctrl_buf[k]),
                        _ptr(self.frame_post[k]),
                        _ptr(self.q_post[k]),
                        _ptr(self.v_post[k]),
                        _ptr(self.ws_post),
                        _ptr(self.rew_raw),
                        _ptr(self.term_f),
                        _ptr(self.prop_post),
                        _ptr(self.anc_post),
                        _ptr(self.rerr_post),
                        mb_out_ptr,
                        st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"v5 step_kin_bm_indexed_v5_fwd failed ({rc})")

                pargs = _StepPackMuxArgs(
                    num_worlds=w,
                    obs_hist=self.obs_hist,
                    goal_steps=self.task.goal_steps,
                    aobs_dim=self.task.actor_obs_dim,
                    cobs_dim=self.task.critic_obs_dim,
                    anc_a_dim=self.anc_a_dim,
                    deployable=int(self.deployable),
                    use_mberr=int(self.use_mberr and self.mberr_post is not None),
                    obs_noise=int(self.obs_noise),
                    step_salt=int(k * 7919 + 17),
                    rng_counter=_ptr(self._v5_rng_counter),
                    prop_noise_lim=_ptr(self._prop_noise_lim),
                    anc_noise_lim=_ptr(self._anc_a_noise_lim),
                    q_post=_ptr(self.q_post[k]),
                    v_post=_ptr(self.v_post[k]),
                    ws_post=_ptr(self.ws_post),
                    a_nm=_ptr(self.a_nm_buf[k]),
                    rew_raw=_ptr(self.rew_raw),
                    term_f=_ptr(self.term_f),
                    prop_post=_ptr(self.prop_post),
                    anc_post=_ptr(self.anc_post),
                    rerr_post=_ptr(self.rerr_post),
                    mberr_post=mb_out_ptr,
                    frame_post=_ptr(self.frame_post[k]),
                    ep_k=_ptr(self.ep_buf[k]),
                    max_ep_per_env=_ptr(self.max_ep_per_env),
                    ref_last=_ptr(self.ref_last_i32),
                    goal_feat=_ptr(self.goal_feat) if not self.is_bones else ctypes.c_void_p(0),
                    fric_k=_ptr(self.fric_buf[k]),
                    enc_k=_ptr(self.enc_buf[k]),
                    com_k=_ptr(self.com_buf[k]),
                    hist_k=_ptr(self.hist_buf[k]),
                    rst_q=_ptr(rst_q),
                    rst_v=_ptr(rst_v),
                    rst_pa=_ptr(rst_pa),
                    rst_frame=_ptr(self.rst_frames),
                    rst_ep=_ptr(rst_ep_i32),
                    rst_fresh=_ptr(rst_fresh_u8),
                    rst_fric=_ptr(rst_fric),
                    rst_enc=_ptr(rst_enc),
                    rst_com=_ptr(rst_com),
                    rst_prop_noisy=_ptr(self.rst_prop_noisy),
                    rst_anc_noisy=_ptr(self.rst_anc_a_noisy),
                    rst_hist=_ptr(self.rst_hist_prop),
                    rst_aobs=_ptr(self.rst_aobs),
                    rst_cobs=_ptr(self.rst_cobs),
                    out_rew=_ptr(self.rew_all[k]),
                    out_rew_pure=_ptr(self.rew_pure_all[k]),
                    out_term=_ptr(self.term_all[k]),
                    out_done=_ptr(self.done_all[k]),
                    out_trunc=_ptr(self.trunc_all[k]),
                    out_bad=_ptr(self.bad_all[k]),
                    out_cobs_post=_ptr(self.cobs_post_all[k]),
                    out_aobs_post=_ptr(self.aobs_H_raw if k == h - 1 else self.aobs_post),
                    out_prop_noisy_post=_ptr(self.prop_noisy_post_all[k]),
                    out_anc_noisy_post=_ptr(self.anc_a_noisy_post_all[k]),
                    next_q=_ptr(self.q_buf[k + 1]),
                    next_v=_ptr(self.v_buf[k + 1]),
                    next_ws=_ptr(self.ws_buf[k + 1]),
                    next_pa=_ptr(self.pa_buf[k + 1]),
                    next_frame=_ptr(self.frame_buf[k + 1]),
                    next_ep=_ptr(self.ep_buf[k + 1]),
                    next_fresh=_ptr(self.fresh_buf[k + 1]),
                    next_fric=_ptr(self.fric_buf[k + 1]),
                    next_enc=_ptr(self.enc_buf[k + 1]),
                    next_com=_ptr(self.com_buf[k + 1]),
                    next_prop_noisy=_ptr(self.prop_noisy_buf[k + 1]),
                    next_anc_noisy=_ptr(self.anc_a_noisy_buf[k + 1]),
                    next_hist=_ptr(self.hist_buf[k + 1]),
                    next_aobs=_ptr(self.aobs_all[k + 1]),
                    next_cobs=_ptr(self.cobs_all[k + 1]),
                    bones_ref=_ptr(self.bones_lib.ref) if self.is_bones else ctypes.c_void_p(0),
                    bones_is_fp16=int(self.bones_lib.is_fp16) if self.is_bones else 0,
                    _bones_pad=0,
                )
                rc = sim._lib.g1_launch_pack_post_and_mux_v5(ctypes.byref(pargs), st)
                if rc != 0:
                    raise RuntimeError(f"v5 pack_post_and_mux_v5 failed ({rc})")

                if not defer_commit:
                    if self.reward_normalizer is not None:
                        self.reward_normalizer.update_from_transitions(self.rew_all[k], self.done_all[k])
                    if not self.is_bones:
                        step_score = (self.rew_pure_all[k] / self.task.max_reward) * (~self.term_all[k]).float()
                        self.sampler.update(self.frame_post[k], step_score, self.term_all[k])
                continue

            torch.mul(act_k, self.action_range, out=self.a_nm_buf[k])

            if self.is_bones:
                assert (
                    self.bones_lib is not None
                    and self._bones_qpos is not None
                    and self._bones_bpos is not None
                    and self._bones_bquat is not None
                    and self._bones_blin is not None
                    and self._bones_bang is not None
                    and self._bones_idx_cur is not None
                    and self._bones_idx_prev is not None
                )
                rc = sim._lib.g1_launch_bones_ctrl_of_indexed_fwd(
                    w,
                    int(sim.residual_action),
                    int(self.bones_lib.is_fp16),
                    _ptr(self.a_nm_buf[k]),
                    _ptr(self.frame_buf[k]),
                    _ptr(self.ref_last_i32),
                    _ptr(self.bones_lib.ref),
                    _ptr(self.ctrl_buf[k]),
                    _ptr(self.frame_post[k]),
                    st,
                )
                if rc != 0:
                    raise RuntimeError(f"v5 bones ctrl_of_indexed_fwd failed ({rc})")
                sim.bones_materialize_ref(
                    self.bones_lib.ref,
                    self.frame_post[k],
                    prev_frames_i32=self.frame_buf[k],
                    out_qpos_xyzw=self._bones_qpos[k],
                    out_body_pos=self._bones_bpos[k],
                    out_body_quat_wxyz=self._bones_bquat[k],
                    out_body_lin_vel=self._bones_blin[k],
                    out_body_ang_vel=self._bones_bang[k],
                )
                rqp_p, rbp_p, rbq_p, rbl_p, rba_p = (
                    _ptr(self._bones_qpos[k]),
                    _ptr(self._bones_bpos[k]),
                    _ptr(self._bones_bquat[k]),
                    _ptr(self._bones_blin[k]),
                    _ptr(self._bones_bang[k]),
                )
                ic_p, ip_p = _ptr(self._bones_idx_cur), _ptr(self._bones_idx_prev)
            else:
                rc = sim._lib.g1_launch_ctrl_of_indexed_fwd(
                    w,
                    int(sim.residual_action),
                    _ptr(self.a_nm_buf[k]),
                    _ptr(self.frame_buf[k]),
                    _ptr(self.ref_last_i32),
                    _ptr(self.ref_qpos_xyzw),
                    _ptr(self.ctrl_buf[k]),
                    _ptr(self.frame_post[k]),
                    st,
                )
                if rc != 0:
                    raise RuntimeError(f"v5 ctrl_of_indexed_fwd failed ({rc})")
                rqp_p, rbp_p, rbq_p, rbl_p, rba_p = (
                    _ptr(self.ref_qpos_xyzw),
                    _ptr(self.ref_body_pos),
                    _ptr(self.ref_body_quat),
                    _ptr(self.ref_body_lin),
                    _ptr(self.ref_body_ang),
                )
                ic_p, ip_p = _ptr(self.frame_post[k]), _ptr(self.frame_buf[k])

            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
                ctypes.byref(scfg),
                ctypes.byref(tcfg),
                with_tp,
                _ptr(self.q_buf[k]),
                _ptr(self.v_buf[k]),
                _ptr(self.ws_buf[k]),
                _ptr(self.ctrl_buf[k]),
                _ptr(self.a_nm_buf[k]),
                _ptr(self.pa_buf[k]),
                _ptr(self.fric_buf[k]),
                _ptr(self.com_buf[k]),
                _ptr(self.enc_buf[k]),
                rqp_p,
                rbp_p,
                rbq_p,
                rbl_p,
                rba_p,
                ic_p,
                ip_p,
                _ptr(self.fresh_buf[k]),
                0,
                _ptr(tape_k) if tape_k is not None else ctypes.c_void_p(0),
                int(sim.fwd_wpb),
                _ptr(self.q_post[k]),
                _ptr(self.v_post[k]),
                _ptr(self.ws_post),
                _ptr(self.rew_raw),
                _ptr(self.term_f),
                _ptr(self.prop_post),
                _ptr(self.anc_post),
                _ptr(self.rerr_post),
                ctypes.c_void_p(0),
                mb_out_ptr,
                st,
            )
            if rc != 0:
                raise RuntimeError(f"v5 step_kin_bm_indexed_v4_fwd failed ({rc})")

            bad_k = (~torch.isfinite(self.q_post[k]).all(dim=-1)) | (
                ~torch.isfinite(self.v_post[k]).all(dim=-1)
            )
            rew_total = self.rew_raw
            if self.dense_w_t is not None and self.mberr_post is not None:
                rew_total = rew_total + dense_track_bonus_fwd(self.mberr_post[k], self.dense_w_t)
            rew_safe = torch.where(
                bad_k | (~torch.isfinite(rew_total)), torch.zeros_like(self.rew_raw), rew_total
            )
            rew_pure = torch.where(
                bad_k | (~torch.isfinite(self.rew_raw)), torch.zeros_like(self.rew_raw), self.rew_raw
            )
            term_k = (self.term_f > 0.5) | bad_k
            ep_next = self.ep_buf[k] + 1
            cend_k = self.frame_post[k] >= self.ref_last_i32[self.frame_post[k]]
            tout_k = ep_next >= self.max_ep_per_env
            done_k = term_k | cend_k | tout_k
            trunc_k = (cend_k | tout_k) & (~term_k)

            self.rew_all[k].copy_(rew_safe)
            self.rew_pure_all[k].copy_(rew_pure)
            self.term_all[k].copy_(term_k)
            self.done_all[k].copy_(done_k)
            self.trunc_all[k].copy_(trunc_k)
            self.bad_all[k].copy_(bad_k)

            # Pack pre-reset next_cobs & next_aobs directly into contiguous chunk buffers
            cobs_post_k = self.cobs_post_all[k]
            p_noisy_k = self.prop_noisy_post_all[k]
            a_noisy_k = self.anc_a_noisy_post_all[k]
            pack_gsac_obs_bf16(
                self.prop_post,
                self.anc_post,
                self.rerr_post,
                self.frame_post[k],
                self.ref_last_i32,
                self.goal_feat,
                self.fric_buf[k],
                self.enc_buf[k],
                self.com_buf[k],
                None,
                cobs_post_k,
                goal_steps=self.task.goal_steps,
                deployable=self.deployable,
                mberr=self.mberr_post[k] if (self.use_mberr and self.mberr_post is not None) else None,
            )
            self._build_noisy_parts(
                self.q_post[k],
                self.frame_post[k],
                self.prop_post,
                self.anc_post,
                self.rerr_post,
                p_noisy_k,
                a_noisy_k,
            )
            if self.obs_hist > 1:
                self.hist_post[:, :-1, :].copy_(self.hist_buf[k][:, 1:, :])
                self.hist_post[:, -1, :].copy_(p_noisy_k)
            else:
                self.hist_post[:, 0, :].copy_(p_noisy_k)
            self._assemble_aobs_from_hist(
                self.hist_post, a_noisy_k, self.frame_post[k], self.aobs_post
            )

            if k == h - 1:
                self.aobs_H_raw.copy_(self.aobs_post)

            if not defer_commit:
                if self.reward_normalizer is not None:
                    self.reward_normalizer.update_from_transitions(rew_safe, done_k)

                if not self.is_bones:
                    step_score = (rew_pure / self.task.max_reward) * (~term_k).float()
                    self.sampler.update(self.frame_post[k], step_score, term_k)

            d1 = done_k
            d2 = done_k.unsqueeze(-1)
            d3 = d2.unsqueeze(-1)
            torch.where(d2, rst_q, self.q_post[k], out=self.q_buf[k + 1])
            torch.where(d2, rst_v, self.v_post[k], out=self.v_buf[k + 1])
            torch.where(d2, torch.zeros_like(self.ws_post), self.ws_post, out=self.ws_buf[k + 1])
            torch.where(d2, rst_pa, self.a_nm_buf[k], out=self.pa_buf[k + 1])
            torch.where(d1, self.rst_frames, self.frame_post[k], out=self.frame_buf[k + 1])
            torch.where(d1, rst_ep_i32, ep_next, out=self.ep_buf[k + 1])
            torch.where(d1, rst_fresh_u8, self._zero_u8, out=self.fresh_buf[k + 1])
            torch.where(d1, rst_fric, self.fric_buf[k], out=self.fric_buf[k + 1])
            torch.where(d2, rst_enc, self.enc_buf[k], out=self.enc_buf[k + 1])
            torch.where(d2, rst_com, self.com_buf[k], out=self.com_buf[k + 1])
            torch.where(d2, self.rst_prop_noisy, p_noisy_k, out=self.prop_noisy_buf[k + 1])
            torch.where(d2, self.rst_anc_a_noisy, a_noisy_k, out=self.anc_a_noisy_buf[k + 1])
            torch.where(d3, self.rst_hist_prop, self.hist_post, out=self.hist_buf[k + 1])
            torch.where(d2, self.rst_aobs, self.aobs_post, out=self.aobs_all[k + 1])
            torch.where(d2, self.rst_cobs, cobs_post_k, out=self.cobs_all[k + 1])

        if self.clip_end_pre and self.cend_all is not None:
            self.cend_all[:h].copy_(
                self.frame_post_all[:h] >= self.ref_last_i32[self.frame_post_all[:h].long()]
            )

        if (not defer_commit) and self.is_bones:
            scores_h = (self.rew_pure_all[:h] / self.task.max_reward) * (~self.term_all[:h]).float()
            self.sampler.update(self.frame_post_all[:h], scores_h, self.term_all[:h])

        # Single batched chunk write into HistRingReplay (exact n-step + hard-prio!)
        if push_replay and (not defer_commit):
            if self.clip_end_pre and self.cend_all is not None:
                c_mask = self.cend_all[:h] & (~self.term_all[:h])
                cm2 = c_mask.unsqueeze(-1)
                np_in = torch.where(cm2, self.prop_noisy_all[:h], self.prop_noisy_post_all[:h])
                na_in = torch.where(cm2, self.anc_a_noisy_all[:h], self.anc_a_noisy_post_all[:h])
                nc_in = torch.where(cm2, self.cobs_all[:h], self.cobs_post_all[:h])
                nf_in = torch.where(c_mask, self.frame_all[:h], self.frame_post_all[:h])
            else:
                np_in = self.prop_noisy_post_all[:h]
                na_in = self.anc_a_noisy_post_all[:h]
                nc_in = self.cobs_post_all[:h]
                nf_in = self.frame_post_all[:h]
            self.replay.add_chunk(
                prop_noisy=self.prop_noisy_all[:h],
                next_prop_noisy=np_in,
                anc_noisy=self.anc_a_noisy_all[:h],
                next_anc_noisy=na_in,
                cobs=self.cobs_all[:h],
                next_cobs=nc_in,
                action=self.act_all[:h],
                reward=self.rew_all[:h],
                done=self.done_all[:h],
                trunc_boot=self.trunc_all[:h],
                frame_t=self.frame_all[:h],
                next_frame_t=nf_in,
                ep_t=self.ep_all[:h],
                arange_h=self._arange_h,
                term=self.term_all[:h],
                rew_norm=self.rew_pure_all[:h] / self.task.max_reward,
            )

        self.rew_mean_out.copy_(self.rew_pure_all[:h].mean() / self.task.max_reward)
        self.term_rate_out.copy_(self.term_all[:h].float().mean())
        self.done_rate_out.copy_(self.done_all[:h].float().mean())

        alpha_f = alpha.reshape(())
        rscale_f = reward_scale.reshape(())

        # ---- 2. TERMINAL STEP H ACTION + VALUE (+ GRADIENT FOR SOBOLEV / V6 PHYS) ----
        if need_bwd or do_td_lam:
            if eps_override is not None:
                self.eps_buf[h].copy_(eps_override[h])
            elif not deterministic:
                self.eps_buf[h].normal_()
            a_H, logp_H = self.fast_actor.sample_fwd(
                self.aobs_H_raw,
                self.eps_buf[h],
                self.actor_ws[h],
                deterministic=deterministic,
                use_snapshot=use_snapshot,
            )

        if need_bwd:
            boot_H = (~self.term_all[h - 1]) & (~self.bad_all[h - 1])
            if self.clip_end_pre and self.cend_all is not None:
                boot_H = boot_H & (~self.cend_all[h - 1])
            if self.grad_q_agg == "mean":
                w_b = boot_H.float() * 0.5
                self.boot_scale[0].copy_(w_b)
                self.boot_scale[1].copy_(w_b)
                v_H_pair, d_cobs_H, d_a_H = self.fast_critic.value_and_grad_input(
                    self.cobs_H_raw,
                    a_H,
                    self.crit_ws_H,
                    use_target=True,
                    use_snapshot=use_snapshot,
                    scale=self.boot_scale,
                )
            else:
                v_H_pair = self.fast_critic.forward_values(
                    self.cobs_H_raw, a_H, self.crit_ws_H, use_target=True, use_snapshot=use_snapshot
                )
                m0 = (v_H_pair[0] <= v_H_pair[1]).float() * boot_H.float()
                m1 = (v_H_pair[0] > v_H_pair[1]).float() * boot_H.float()
                self.boot_scale[0].copy_(m0)
                self.boot_scale[1].copy_(m1)
                v_H_pair, d_cobs_H, d_a_H = self.fast_critic.value_and_grad_input(
                    self.cobs_H_raw,
                    a_H,
                    self.crit_ws_H,
                    use_target=True,
                    use_snapshot=use_snapshot,
                    scale=self.boot_scale,
                )
            v_H_min = torch.minimum(v_H_pair[0], v_H_pair[1]) - alpha_f * logp_H
        elif do_td_lam:
            v_H_pair = self.fast_critic.forward_values(
                self.cobs_H_raw, a_H, self.crit_ws_H, use_target=True, use_snapshot=use_snapshot
            )
            v_H_min = torch.minimum(v_H_pair[0], v_H_pair[1]) - alpha_f * logp_H

        # ---- 3. MULTI-STEP TRUNCATED SOFT-TD(LAMBDA) TARGETS ([H, W]) ----
        if do_td_lam:
            if self.v_bound is not None:
                v_H_min = v_H_min.clamp(-self.v_bound, self.v_bound)
            self.v_next_all[h - 1].copy_(v_H_min)
            if self.clip_end_pre and self.cend_all is not None and self.crit_ws_pre is not None:
                cobs_pre_all = self.cobs_all[:h].reshape(h * w, -1)
                act_pre_all = self.act_all[:h].reshape(h * w, -1)
                v_pre_pair = self.fast_critic.forward_values(
                    cobs_pre_all, act_pre_all, self.crit_ws_pre, use_target=True, use_snapshot=use_snapshot
                )
                v_pre_min = torch.minimum(v_pre_pair[0], v_pre_pair[1]).view(h, w) - alpha_f * self.logp_all[:h]
                if self.v_bound is not None:
                    v_pre_min = v_pre_min.clamp(-self.v_bound, self.v_bound)
                if h > 1:
                    self.v_next_all[: h - 1].copy_(v_pre_min[1:h])
                # On clip-end transitions, substitute in-distribution pre-state V(s_pre) for unseen f_last!
                self.v_next_all[:h].copy_(
                    torch.where(self.cend_all[:h], v_pre_min, self.v_next_all[:h])
                )
            elif h > 1 and self.crit_ws_tdlam is not None:
                cobs_mid = self.cobs_all[1:h].reshape((h - 1) * w, -1)
                act_mid = self.act_all[1:h].reshape((h - 1) * w, -1)
                v_mid_pair = self.fast_critic.forward_values(
                    cobs_mid, act_mid, self.crit_ws_tdlam, use_target=True, use_snapshot=use_snapshot
                )
                v_mid_min = torch.minimum(v_mid_pair[0], v_mid_pair[1]).view(h - 1, w) - alpha_f * self.logp_all[1:h]
                if self.v_bound is not None:
                    v_mid_min = v_mid_min.clamp(-self.v_bound, self.v_bound)
                self.v_next_all[: h - 1].copy_(v_mid_min)

            # Backward Soft-TD(lambda) scan (valid wherever no mid-horizon trunc broke continuity)
            g_next = self.v_next_all[h - 1]
            td_ok = torch.ones((w,), dtype=torch.bool, device=dev)
            lam = self.td_lambda
            gam = self.gamma
            for k in range(h - 1, -1, -1):
                r_n = self.rew_all[k] * rscale_f
                not_term = (~self.term_all[k]).float()
                not_done = (~self.done_all[k]).float()
                if k == h - 1:
                    g_k = r_n + gam * not_term * self.v_next_all[k]
                    ok_k = ~self.bad_all[k]
                elif self.clip_end_pre and self.cend_all is not None:
                    # Exact clip-end-boot=pre: on cend (and !term), bootstrap with v_next_all[k] (= v_pre[k])!
                    v_boot = self.v_next_all[k]
                    v_lam_next = g_next - alpha_f * self.logp_all[k + 1]
                    cont_boot = (1.0 - lam) * v_boot + lam * v_lam_next
                    boot_term = torch.where(self.done_all[k], v_boot, cont_boot)
                    g_k = r_n + gam * not_term * boot_term
                    ok_k = (~self.bad_all[k]) & (self.term_all[k] | self.cend_all[k] | ((~self.trunc_all[k]) & td_ok))
                else:
                    # Exact Soft-TD(lambda): V_{k+1}^{(lambda)} = G_{k+1}^{(lambda)} - alpha * logp_{k+1}!
                    v_boot = self.v_next_all[k]
                    v_lam_next = g_next - alpha_f * self.logp_all[k + 1]
                    g_k = r_n + gam * not_term * not_done * ((1.0 - lam) * v_boot + lam * v_lam_next)
                    ok_k = (~self.bad_all[k]) & (~self.trunc_all[k]) & (self.term_all[k] | td_ok)
                if self.v_bound is not None:
                    g_k = g_k.clamp(-self.v_bound, self.v_bound)
                self.td_target_all[k].copy_(g_k)
                self.td_valid_all[k].copy_(ok_k.float())
                g_next = g_k
                td_ok = ok_k

        # ---- 4. ALL-STEP DIFFERENTIABLE SOBOLEV + V6 DIRECT FIRST-ORDER ACTOR GRAD (k = H-1 .. 0) ----
        if need_bwd:
            if do_actor_phys:
                assert self.phys_g_flat is not None and self.phys_g_views is not None
                self.phys_g_flat.zero_()
                self.phys_w_sum.zero_()
            use_ent_bwd = (not deterministic) and (self.phys_use_entropy if do_actor_phys else True)
            if use_ent_bwd:
                torch.mul(boot_H.float(), -alpha_f, out=self.d_logp_k)
            self.fast_actor.sample_bwd(
                d_a_H.sum(dim=0),
                self.d_logp_k if use_ent_bwd else None,
                self.eps_buf[h],
                self.actor_ws[h],
                deterministic=deterministic,
                do_dw=do_actor_phys,
                d_obs_out=self.d_aobs_k,
                use_snapshot=use_snapshot,
                grad_views=self.phys_g_views if do_actor_phys else None,
            )

            self.gq.zero_()
            self.gv.zero_()
            self.gpa_next.zero_()
            dc_sum = d_cobs_H.sum(dim=0)
            h_off = self.obs_hist * 93

            if self.d_hist is not None and self.d_hist_tmp is not None:
                self.d_hist.copy_(self.d_aobs_k[:, :h_off].view(w, self.obs_hist, 93))
                torch.add(dc_sum[:, :93], self.d_hist[:, -1, :], out=self.g_prop)
                self.d_hist_tmp[:, 1:, :].copy_(self.d_hist[:, :-1, :])
                self.d_hist_tmp[:, 0, :].zero_()
                self.d_hist, self.d_hist_tmp = self.d_hist_tmp, self.d_hist
            else:
                torch.add(dc_sum[:, :93], self.d_aobs_k[:, :93], out=self.g_prop)

            if self.deployable:
                self.g_anc.copy_(dc_sum[:, 93:102])
                if self.ori_mode == "tilt_only":
                    self._tilt_ori_vjp_into_gq(
                        self.q_post[h - 1], self.frame_post[h - 1], self.d_aobs_k[:, h_off : h_off + 6]
                    )
                else:
                    self.g_anc[:, 3:9].add_(self.d_aobs_k[:, h_off : h_off + 6])
                self.g_rerr.copy_(dc_sum[:, 102:106])
            else:
                torch.add(dc_sum[:, 93:102], self.d_aobs_k[:, h_off : h_off + 9], out=self.g_anc)
                torch.add(dc_sum[:, 102:106], self.d_aobs_k[:, h_off + 9 : h_off + 13], out=self.g_rerr)

            if self.g_mberr is not None:
                if self.use_mberr:
                    self.g_mberr.copy_(dc_sum[:, 106 : 106 + BM_MBERR_DIM])
                else:
                    self.g_mberr.zero_()

            # Multiply terminal H cotangents by gamma (unit-scale step-by-step recursion!)
            gam = self.gamma
            self.gq.mul_(gam)
            self.g_prop.mul_(gam)
            self.g_anc.mul_(gam)
            self.g_rerr.mul_(gam)
            if self.g_mberr is not None:
                self.g_mberr.mul_(gam)
            if self.d_hist is not None:
                self.d_hist.mul_(gam)

            gq_tot, gv_tot = sim._get_adj_tot_scratch(w, dev)
            self.ok_suffix.fill_(True)

            for k in range(h - 1, -1, -1):
                if (not use_fuse) and k < h - 1:
                    # Mask across reset boundary done_k & discount by gamma
                    cont_g = (~self.done_all[k]).float() * gam
                    c2 = cont_g.unsqueeze(-1)
                    self.gq.mul_(c2)
                    self.gv.mul_(c2)
                    self.gpa_next.mul_(c2)
                    self.g_prop.mul_(c2)
                    self.g_anc.mul_(c2)
                    self.g_rerr.mul_(c2)
                    if self.g_mberr is not None:
                        self.g_mberr.mul_(c2)
                    if self.d_hist is not None:
                        self.d_hist.mul_(c2.unsqueeze(-1))

                torch.mul((~self.bad_all[k]).float(), rscale_f, out=self.gr_k)
                if self.dense_w_t is not None and self.mberr_post is not None and self.g_mberr is not None:
                    dense_track_bonus_bwd_add(self.mberr_post[k], self.gr_k, self.dense_w_t, self.g_mberr)

                tape_k = sim._get_tape_buf(w, k, dev)
                gmb_ptr = _ptr(self.g_mberr) if self.g_mberr is not None else ctypes.c_void_p(0)
                if self.is_bones:
                    assert (
                        self._bones_qpos is not None
                        and self._bones_bpos is not None
                        and self._bones_bquat is not None
                        and self._bones_blin is not None
                        and self._bones_bang is not None
                        and self._bones_idx_cur is not None
                        and self._bones_idx_prev is not None
                    )
                    rqp_p, rbp_p, rbq_p, rbl_p, rba_p = (
                        _ptr(self._bones_qpos[k]),
                        _ptr(self._bones_bpos[k]),
                        _ptr(self._bones_bquat[k]),
                        _ptr(self._bones_blin[k]),
                        _ptr(self._bones_bang[k]),
                    )
                    ic_p, ip_p = _ptr(self._bones_idx_cur), _ptr(self._bones_idx_prev)
                else:
                    rqp_p, rbp_p, rbq_p, rbl_p, rba_p = (
                        _ptr(self.ref_qpos_xyzw),
                        _ptr(self.ref_body_pos),
                        _ptr(self.ref_body_quat),
                        _ptr(self.ref_body_lin),
                        _ptr(self.ref_body_ang),
                    )
                    ic_p, ip_p = _ptr(self.frame_post[k]), _ptr(self.frame_buf[k])
                rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                    ctypes.byref(acfg),
                    ctypes.byref(tcfg),
                    with_tp,
                    _ptr(tape_k),
                    _ptr(self.q_post[k]),
                    _ptr(self.v_post[k]),
                    _ptr(self.ctrl_buf[k]),
                    _ptr(self.a_nm_buf[k]),
                    _ptr(self.pa_buf[k]),
                    _ptr(self.fric_buf[k]),
                    _ptr(self.com_buf[k]),
                    rqp_p,
                    rbp_p,
                    rbq_p,
                    rbl_p,
                    rba_p,
                    ic_p,
                    ip_p,
                    _ptr(self.fresh_buf[k]),
                    _ptr(self.gq),
                    _ptr(self.gv),
                    _ptr(self.gr_k),
                    _ptr(self.g_prop),
                    _ptr(self.g_anc),
                    _ptr(self.g_rerr),
                    gmb_ptr,
                    _ptr(gq_tot),
                    _ptr(gv_tot),
                    _ptr(self.gq_in),
                    _ptr(self.gv_in),
                    _ptr(self.gctrl),
                    _ptr(self.ga_bm),
                    _ptr(self.gpa_bm),
                    int(sim.adj_wpb),
                    st,
                )
                if rc != 0:
                    raise RuntimeError(f"v5 step_kin_bm_indexed_v4_bwd failed ({rc})")

                if use_fuse:
                    do_sob_k = int(do_sobolev and (k < hk))
                    bargs = _BwdCtrlRmsArgs(
                        num_worlds=w,
                        residual_action=int(sim.residual_action),
                        has_gpa_next=int(k < h - 1),
                        is_last_step=int(k == h - 1),
                        do_sob_out=do_sob_k,
                        do_phys_out=int(do_actor_phys),
                        write_clip_stats=int(do_sob_k and (k == 0)),
                        action_range=float(self.action_range),
                        kappa=float(self.kappa),
                        gamma=float(gam),
                        a_nm=_ptr(self.a_nm_buf[k]),
                        frame_post=ic_p,
                        ref_qpos_table=rqp_p,
                        gctrl=_ptr(self.gctrl),
                        ga_bm=_ptr(self.ga_bm),
                        gpa_next=_ptr(self.gpa_next) if (k < h - 1) else ctypes.c_void_p(0),
                        term_k=_ptr(self.term_all[k]),
                        done_k=_ptr(self.done_all[k]),
                        trunc_k=_ptr(self.trunc_all[k]),
                        bad_k=_ptr(self.bad_all[k]),
                        alpha_ptr=_ptr(alpha_f) if (use_ent_bwd if do_actor_phys else (not deterministic)) else ctypes.c_void_p(0),
                        ok_phys=_ptr(self.ok_phys),
                        ok_suffix=_ptr(self.ok_suffix),
                        ga_out=_ptr(self.ga_k),
                        ga_phys_out=_ptr(self.ga_phys_k) if do_actor_phys else ctypes.c_void_p(0),
                        sob_ga_out=_ptr(self.sob_ga_all[k]) if do_sob_k else ctypes.c_void_p(0),
                        sob_valid_out=_ptr(self.sob_valid_all[k]) if do_sob_k else ctypes.c_void_p(0),
                        d_logp_out=(
                            _ptr(self.d_logp_phys_k) if (do_actor_phys and use_ent_bwd)
                            else (_ptr(self.d_logp_k) if ((not do_actor_phys) and (not deterministic) and k > 0) else ctypes.c_void_p(0))
                        ),
                        phys_w_sum=_ptr(self.phys_w_sum) if do_actor_phys else ctypes.c_void_p(0),
                        clip_stats=_ptr(self.clip_stats) if (do_sob_k and k == 0) else ctypes.c_void_p(0),
                        row_sq=_ptr(self._v5_row_sq),
                        row_fin_all=_ptr(self._v5_row_fin_all),
                        row_fin_phys=_ptr(self._v5_row_fin_phys),
                        accum=_ptr(self._v5_accum),
                    )
                    rc = sim._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
                    if rc != 0:
                        raise RuntimeError(f"v5 bwd_ctrl_rms_v5 failed ({rc})")

                    if do_actor_phys:
                        assert self.phys_g_flat is not None and self.phys_g_views is not None
                        self.phys_g_flat.mul_(gam)
                        self.fast_actor.sample_bwd(
                            self.ga_phys_k,
                            self.d_logp_phys_k if use_ent_bwd else None,
                            self.eps_buf[k],
                            self.actor_ws[k],
                            deterministic=deterministic,
                            do_dw=True,
                            d_obs_out=(self.d_aobs_k if k > 0 else None),
                            use_snapshot=use_snapshot,
                            grad_views=self.phys_g_views,
                        )
                    elif k > 0:
                        self.fast_actor.sample_bwd(
                            self.ga_k,
                            None if deterministic else self.d_logp_k,
                            self.eps_buf[k],
                            self.actor_ws[k],
                            deterministic=deterministic,
                            do_dw=False,
                            d_obs_out=self.d_aobs_k,
                            use_snapshot=use_snapshot,
                        )

                    if k > 0:
                        rc = sim._lib.g1_launch_bwd_prop_cotangents_v5(
                            w,
                            self.obs_hist,
                            self.task.actor_obs_dim,
                            int(self.deployable),
                            int(self.g_mberr is not None),
                            float(gam),
                            _ptr(self.done_all[k - 1]),
                            _ptr(self.gq_in),
                            _ptr(self.gv_in),
                            _ptr(self.gpa_bm),
                            _ptr(self.d_aobs_k),
                            _ptr(self.gq),
                            _ptr(self.gv),
                            _ptr(self.gpa_next),
                            _ptr(self.d_hist) if self.d_hist is not None else ctypes.c_void_p(0),
                            _ptr(self.g_prop),
                            _ptr(self.g_anc),
                            _ptr(self.g_rerr),
                            _ptr(self.g_mberr) if self.g_mberr is not None else ctypes.c_void_p(0),
                            st,
                        )
                        if rc != 0:
                            raise RuntimeError(f"v5 bwd_prop_cotangents_v5 failed ({rc})")
                    continue

                rc = sim._lib.g1_launch_ctrl_of_indexed_vjp(
                    w,
                    int(sim.residual_action),
                    _ptr(self.a_nm_buf[k]),
                    ic_p,
                    rqp_p,
                    _ptr(self.gctrl),
                    _ptr(self.ga_ctrl),
                    st,
                )
                if rc != 0:
                    raise RuntimeError(f"v5 ctrl_of_indexed_vjp failed ({rc})")

                torch.add(self.ga_ctrl, self.ga_bm, out=self.ga_k)
                if k < h - 1:
                    self.ga_k.add_(self.gpa_next)
                self.ga_k.mul_(self.action_range)

                # Update reverse smoothness validity masks
                if k == h - 1:
                    self.ok_suffix.copy_((~self.term_all[k]) & (~self.bad_all[k]))
                    self.ok_phys.copy_(~self.bad_all[k])
                else:
                    self.ok_suffix.logical_and_((~self.done_all[k]) & (~self.bad_all[k]))
                    self.ok_phys.copy_(
                        (~self.bad_all[k]) & (~self.trunc_all[k]) & (self.term_all[k] | self.ok_phys)
                    )

                # Reclaim ALL-STEP Sobolev target gradient for k = 0 .. H_keep - 1!
                if do_sobolev and k < hk:
                    fin_k = torch.isfinite(self.ga_k).all(dim=-1)
                    vk = self.ok_suffix & fin_k
                    self.sob_valid_all[k].copy_(vk)
                    torch.where(vk.unsqueeze(-1), self.ga_k, torch.zeros_like(self.ga_k), out=self.ga_clean)
                    if self.kappa > 0.0:
                        if self.sob_clip == "rms":
                            rms_clip_inplace(
                                self.ga_clean,
                                kappa=self.kappa,
                                stats_out=self.clip_stats if k == 0 else None,
                            )
                        else:
                            sim.median_clip_inplace(
                                self.ga_clean,
                                kappa=self.kappa,
                                stats_out=self.clip_stats if k == 0 else None,
                            )
                    self.sob_ga_all[k].copy_(self.ga_clean)

                # Propagate adjoint backward into step k-1 AND (if V6) accumulate exact Horner-discounted Actor phys grad!
                if do_actor_phys:
                    assert self.phys_g_flat is not None and self.phys_g_views is not None
                    if self.kappa > 0.0:
                        if self.sob_clip == "rms":
                            rms_clip_inplace(self.ga_k, kappa=self.kappa)
                        else:
                            sim.median_clip_inplace(self.ga_k, kappa=self.kappa)
                    fin_pk = self.ok_phys & torch.isfinite(self.ga_k).all(dim=-1)
                    torch.where(fin_pk.unsqueeze(-1), self.ga_k, torch.zeros_like(self.ga_k), out=self.ga_phys_k)
                    self.phys_g_flat.mul_(gam)
                    self.phys_w_sum.mul_(gam).add_(fin_pk.float().sum())
                    if use_ent_bwd:
                        torch.mul(fin_pk.float(), -alpha_f, out=self.d_logp_phys_k)
                    self.fast_actor.sample_bwd(
                        self.ga_phys_k,
                        self.d_logp_phys_k if use_ent_bwd else None,
                        self.eps_buf[k],
                        self.actor_ws[k],
                        deterministic=deterministic,
                        do_dw=True,
                        d_obs_out=(self.d_aobs_k if k > 0 else None),
                        use_snapshot=use_snapshot,
                        grad_views=self.phys_g_views,
                    )
                elif k > 0:
                    if self.kappa > 0.0:
                        if self.sob_clip == "rms":
                            rms_clip_inplace(self.ga_k, kappa=self.kappa)
                        else:
                            sim.median_clip_inplace(self.ga_k, kappa=self.kappa)
                    if not deterministic:
                        torch.mul((~self.bad_all[k]).float(), -alpha_f, out=self.d_logp_k)
                    self.fast_actor.sample_bwd(
                        self.ga_k,
                        None if deterministic else self.d_logp_k,
                        self.eps_buf[k],
                        self.actor_ws[k],
                        deterministic=deterministic,
                        do_dw=False,
                        d_obs_out=self.d_aobs_k,
                        use_snapshot=use_snapshot,
                    )

                if k > 0:
                    self.gq.copy_(self.gq_in)
                    self.gv.copy_(self.gv_in)
                    self.gpa_next.copy_(self.gpa_bm)

                    if self.d_hist is not None and self.d_hist_tmp is not None:
                        self.d_hist.add_(self.d_aobs_k[:, :h_off].view(w, self.obs_hist, 93))
                        self.g_prop.copy_(self.d_hist[:, -1, :])
                        self.d_hist_tmp[:, 1:, :].copy_(self.d_hist[:, :-1, :])
                        self.d_hist_tmp[:, 0, :].zero_()
                        self.d_hist, self.d_hist_tmp = self.d_hist_tmp, self.d_hist
                    else:
                        self.g_prop.copy_(self.d_aobs_k[:, :93])

                    if self.deployable:
                        self.g_anc.zero_()
                        if self.ori_mode == "tilt_only":
                            self._tilt_ori_vjp_into_gq(
                                self.q_buf[k], self.frame_buf[k], self.d_aobs_k[:, h_off : h_off + 6]
                            )
                        else:
                            self.g_anc[:, 3:9].copy_(self.d_aobs_k[:, h_off : h_off + 6])
                        self.g_rerr.zero_()
                    else:
                        self.g_anc.copy_(self.d_aobs_k[:, h_off : h_off + 9])
                        self.g_rerr.copy_(self.d_aobs_k[:, h_off + 9 : h_off + 13])

                    if self.g_mberr is not None:
                        self.g_mberr.zero_()

            # Finalize V6 direct first-order Actor parameter gradient: negate (+J -> -J) & normalize by eff_w!
            if do_actor_phys:
                assert self.phys_g_flat is not None
                w_norm_const = (1.0 - (gam ** h)) / max(1.0 - gam, 1e-8) if gam < 0.999999 else float(h)
                eff_w = (self.phys_w_sum / w_norm_const).clamp_min(1.0)
                self.phys_valid_frac_out.copy_(self.phys_w_sum / (w_norm_const * float(w)))
                self.phys_g_flat.mul_(-1.0 / eff_w)
                gn_raw = torch.linalg.norm(self.phys_g_flat)
                self.phys_gnorm_out.copy_(gn_raw)
                if self.phys_grad_clip > 0.0:
                    bad_p = (~torch.isfinite(gn_raw)) | (self.phys_w_sum < 0.5)
                    clip_s = torch.clamp(self.phys_grad_clip / (gn_raw + 1e-8), max=1.0)
                    self.phys_g_flat.mul_(torch.where(bad_p, torch.zeros_like(clip_s), clip_s))

            # Summary Sobolev metrics across all H_keep * W samples
            if do_sobolev:
                self.clip_frac_out.copy_(self.clip_stats[0])
                self.valid_frac_out.copy_(self.sob_valid_all.float().mean())
                self.nonfin_frac_out.copy_((~torch.isfinite(self.sob_ga_all).all(dim=-1)).float().mean())
                tn = torch.linalg.norm(self.sob_ga_all, dim=-1)
                vf = self.sob_valid_all.float()
                self.targ_norm_out.copy_((tn * vf).sum() / vf.sum().clamp_min(1.0))
