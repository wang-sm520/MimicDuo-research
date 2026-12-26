#!/usr/bin/env python3
"""SAPO-Style Pure First-Order Max-Entropy Actor-Critic (NO PODS, NO Q(s,a), NO 2nd-Order Sobolev).

Establishes the honest pure first-order Max-Ent Pareto frontier on G1Cuda under 100% identical
experimental conditions to GSAC:
  - Strictly deployable Actor (`obs_hist=5`, `full6d`, `aobs=743`, `--sym`, `FastRunningNorm`,
    `Polar-3 NorMuon`, `RowRenorm`, `EMA`).
  - Privileged Double Distributional `HLG-32` State-Value Critic `V_1(s), V_2(s)` (`cobs=650`
    with `mb_err(239)`, NO action input, exact sagittal invariance, `Polar-3 NorMuon`).
  - Long-horizon differentiable physics rollout (`W=2048..4096, H=24..32`), `rms`/`median`
    cotangent clipping, direct 1st-order Horner-discounted Max-Ent policy gradient into Actor
    (ZERO PODS two-stage action-target MSE regression!), auto-tuned entropy temperature `alpha`,
    and Soft-TD(lambda) `HLG-32` updates for `V(s)`.
  - 100% CUDA-Graph captured (< 0.5s cold capture), supports both pure `5msx4` and 2-stage
    `10msx2 -> 5msx4` with strict `5msx4` 40-clip evaluation.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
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
from gsac.bones_curriculum import BonesFailureCurriculum, G1CudaFullLibraryExam, KD_OVER_KP_G1
from gsac.bones_sampler import ScalableBonesSampler
from gsac.fast_kernels import FastRunningNorm
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.fast_sobolev import pack_gsac_obs_bf16, rms_clip_inplace
from gsac.self_collision import G1LegSeparator, G1SelfCollisionCost
from gsac.fast_train import (
    DEFAULT_BAKED_NABLA,
    DEFAULT_NABLA_DIR,
    FastResetSampler,
    _temp_adam_step_kernel,
    evaluate_40_clips,
)
from gsac.algo import resolve_target_entropy
from gsac.layers import RewardNormalizer
from gsac.networks import (
    FlashSACActor,
    FlashSACDoubleCritic,
    G1TrackingTask,
)
from gsac.sym import build_aobs_map, build_cobs_map


def _parse_float_list(vals: list[str] | None) -> list[float]:
    if not vals:
        return []
    out: list[float] = []
    for item in vals:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(float(tok))
    return out


def _fmt_wall_tag(sec: float, *, is_mins: bool) -> str:
    if is_mins:
        m = sec / 60.0
        if abs(m - round(m)) < 1e-6:
            return f"wall_{int(round(m))}m"
        return f"wall_{m:g}m"
    return f"wall_{int(round(sec))}s"


class SAPOTrainer:
    """100% CUDA-Graph-captured SAPO-style pure 1st-order Max-Ent FOAC trainer (V(s), zero PODS)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        dev = self.device
        self.term_pen = None if args.no_term_penalty else tuple(args.term_penalty)

        self.task = G1TrackingTask(
            device=dev,
            clips=args.clips,
            goal_steps=args.goal_steps,
            action_range=args.action_range,
            residual_action=args.residual_action,
            term_penalty=self.term_pen,
            nablamimic_dir=args.nablamimic_dir,
            bones_pt=args.bones_pt,
            max_episode_steps=args.max_episode_steps,
            actor_obs_mode=args.actor_obs_mode,
            obs_hist=args.obs_hist,
            use_mberr=args.use_mberr,
            ori_mode=args.ori_mode,
        )
        self.is_bones = bool(self.task.is_bones)
        self.bones_lib = self.task.bones_lib

        tp_w, tp_dz0, tp_dg0 = self.term_pen if self.term_pen is not None else (0.0, 0.08, 0.10)
        task_kw = dict(
            substeps=args.g1_substeps,
            dt=args.g1_dt,
            max_iterations=args.g1_max_iters,
            solver_tol=1e-4,
            floor_friction=1.0,
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=dev,
            model_path=args.g1_model,
            residual_action=args.residual_action,
            action_rate_setpoint=True,
            tp_w=tp_w,
            tp_dz0=tp_dz0,
            tp_dtilt0=tp_dg0,
        )
        self._task_kw_base = dict(task_kw)
        self.w = int(args.num_envs)
        self.h = int(args.horizon)
        self.h_max = max(self.h, int(getattr(args, "stage2_horizon", 0) or self.h))
        self.sim = G1TaskEngine(self.w, max_horizon=self.h_max, **task_kw)
        self.sim.warmup()
        if self.is_bones and self.bones_lib is not None:
            self.bones_lib.bind_engine(self.sim)

        eval_kw = dict(task_kw)
        if bool(args.eval_strict_5ms) or float(args.stage2_wall_s) > 0.0:
            eval_kw["dt"] = 0.005
            eval_kw["substeps"] = 4
            eval_kw["max_iterations"] = 12
        self.sim_eval = None if self.is_bones else G1TaskEngine(self.task.n_clips, max_horizon=0, **eval_kw)

        aobs_sym = build_aobs_map(args.actor_obs_mode, args.obs_hist, args.goal_steps) if args.sym else None
        cobs_sym = build_cobs_map(args.goal_steps, args.use_mberr) if args.sym else None
        emb_norm = "rms" if args.sym else "ln"

        self.actor_obs_norm = (
            FastRunningNorm(self.task.actor_obs_dim, device=dev, eps=args.obs_norm_eps, sym_map=aobs_sym)
            if args.obs_norm
            else None
        )
        self.critic_obs_norm = (
            FastRunningNorm(self.task.critic_obs_dim, device=dev, eps=args.obs_norm_eps, sym_map=cobs_sym)
            if args.obs_norm
            else None
        )

        self.actor_mod = FlashSACActor(
            num_blocks=args.actor_blocks,
            input_dim=self.task.actor_obs_dim,
            hidden_dim=args.actor_hidden,
            action_dim=self.task.action_dim,
            norm_type="ln",
            emb_norm_type=emb_norm,
            act="silu",
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
            mean_scale=args.actor_mean_scale,
            std_bias_init=args.std_bias_init,
            device=dev,
        ).to(dev)
        has_ema = (float(args.actor_ema_tau) > 0.0) or (args.ema_tau_start is not None)
        self.eval_actor_mod = copy.deepcopy(self.actor_mod).to(dev) if has_ema else None
        if self.eval_actor_mod is not None:
            self.eval_actor_mod.eval()
            for p in self.eval_actor_mod.parameters():
                p.requires_grad_(False)

        # Pure State-Value Double HLG-32 Critic V_1(s), V_2(s) (input_dim = cobs_dim ONLY, action_dim = 0!)
        self.v_mod = FlashSACDoubleCritic(
            num_blocks=args.critic_blocks,
            input_dim=self.task.critic_obs_dim,
            hidden_dim=args.critic_hidden,
            num_bins=args.num_atoms,
            min_v=args.critic_min_v,
            max_v=args.critic_max_v,
            num_qs=2,
            norm_type="ln",
            emb_norm_type=emb_norm,
            act="silu",
            critic_type="c51",
            critic_dist="hlg",
            zero_init_head=args.zero_init_critic_head,
            device=dev,
        ).to(dev)
        self.target_v_mod = copy.deepcopy(self.v_mod).to(dev)
        self.target_v_mod.eval()
        for p in self.target_v_mod.parameters():
            p.requires_grad_(False)

        self.v_updates = max(int(args.v_updates), 1)
        self.is_pods = str(getattr(args, "actor_update_mode", "sapo")) == "pods"
        self.pods_steps = max(int(getattr(args, "pods_steps", 8)), 1)
        self.pods_act_noise = float(getattr(args, "pods_act_noise", 0.05))
        actor_step_mult = self.pods_steps if self.is_pods else 1
        self.fast_actor = FastActor(
            self.actor_mod,
            eval_actor=self.eval_actor_mod,
            lr_init=args.lr_actor,
            lr_peak=args.lr_actor,
            lr_end=args.lr_actor_end,
            warmup_steps=args.lr_warmup_iters * actor_step_mult,
            decay_steps=max(args.lr_decay_iters * actor_step_mult, 1),
            max_norm=float(args.actor_grad_clip) if self.is_pods else 0.0,
            ema_tau=args.actor_ema_tau,
            ema_tau_start=args.ema_tau_start,
            ema_ramp_steps=args.ema_ramp_steps,
            opt_type=args.opt,
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=args.muon_steps,
            obs_norm=self.actor_obs_norm,
            sym_in_map=aobs_sym,
        )
        self.fast_v = FastDoubleCritic(
            self.v_mod,
            self.target_v_mod,
            lr_init=args.lr_critic,
            lr_peak=args.lr_critic,
            lr_end=args.lr_critic_end,
            warmup_steps=args.lr_warmup_iters * self.v_updates,
            decay_steps=max(args.lr_decay_iters * self.v_updates, 1),
            max_norm=args.critic_grad_clip,
            tau=args.tau,
            cobs_dim=self.task.critic_obs_dim,
            action_dim=0,
            critic_dist="hlg",
            hlg_sigma_ratio=args.hlg_sigma_ratio,
            opt_type=args.opt,
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=args.muon_steps,
            obs_norm=self.critic_obs_norm,
            sym_cobs_map=cobs_sym,
        )
        if getattr(args, "v_tau_start", None) is not None and float(args.v_tau_start) > 0.0:
            self.fast_v.pack.tau_start = float(args.v_tau_start)
            self.fast_v.pack.ema_ramp_steps = max(int(getattr(args, "v_tau_ramp_steps", 20000)), 1)
            self.fast_v.pack.anneal_ema = True

        # Auto-tuned SAC entropy temperature
        self.target_entropy = resolve_target_entropy(self.task.action_dim, args.target_sigma)
        self.log_temp_t = torch.tensor([math.log(max(args.temp_init, 1e-6))], dtype=torch.float32, device=dev)
        self.alpha_t = torch.tensor([max(args.temp_init, 1e-6)], dtype=torch.float32, device=dev)
        self.temp_m_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_v_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_step_t = torch.zeros((1,), dtype=torch.int32, device=dev)

        self.reward_normalizer = RewardNormalizer(gamma=args.gamma, g_max=5.0, device=dev)
        self.reward_normalizer._ensure_g_r_shape(self.w)
        self.failure_curr: BonesFailureCurriculum | None = None
        if self.is_bones:
            assert self.bones_lib is not None
            if args.reset_sampling == "failure_curriculum":
                self.failure_curr = BonesFailureCurriculum(
                    self.bones_lib,
                    self.w,
                    args.max_episode_steps,
                    review_share=float(args.review_share),
                    reverse_share=float(args.reverse_share),
                    start_iters=int(args.review_start_iters),
                    review_capacity=int(args.review_capacity),
                    review_levels=int(args.review_levels),
                    review_recent=int(args.review_recent),
                    reverse_max_lead=int(args.reverse_max_lead),
                    reverse_top_k=int(args.reverse_top_k),
                    use_carried_states=bool(args.use_carried_states),
                    seed=int(args.seed),
                )
                self.sampler = self.failure_curr
            else:
                self.sampler = ScalableBonesSampler(
                    self.bones_lib,
                    self.w,
                    mode=args.reset_sampling,
                    def_share=args.def_share,
                    fail_reset=args.fail_reset,
                )
        else:
            self.sampler = FastResetSampler(
                self.task,
                self.w,
                mode=args.reset_sampling,
                def_share=args.def_share,
                fail_reset=args.fail_reset,
            )

        # Pillar 1: Differentiable Self-Collision Clearance & Feasible Start States (P_init)
        self.sc_cost: G1SelfCollisionCost | None = (
            G1SelfCollisionCost(
                dev,
                leg_weight=float(args.sc_leg_weight),
                leg_margin=float(args.sc_leg_margin),
                body_weight=float(args.sc_body_weight),
                body_margin=float(args.sc_body_margin),
                body_floor=float(args.sc_body_floor),
                use_bf16=True,
            )
            if (float(args.sc_leg_weight) > 0.0 or float(args.sc_body_weight) > 0.0)
            else None
        )
        self.leg_sep: G1LegSeparator | None = (
            G1LegSeparator(self.task.ctrl_lo, self.task.ctrl_hi, dev, gap=float(args.sc_pinit_gap))
            if float(args.sc_pinit_gap) > 0.0
            else None
        )

        # Pillar 3: ReferenceActionPrior velocity feedforward & 50% Noise-Free Collection
        self.action_prior_rho = float(args.action_prior_rho)
        self._prior_vel_coeff_act = (
            (self.action_prior_rho * KD_OVER_KP_G1)
            / (self.task.action_scale.to(dev).float() * float(self.task.action_range))
        ).contiguous()
        self._act_exec_buf = torch.empty((self.w, G1_NU), dtype=torch.float32, device=dev)

        self.clean_n = max(0, min(self.w, int(round(self.w * float(args.clean_env_share)))))
        self._clean_mask_1d = torch.arange(self.w, device=dev) < self.clean_n
        self._clean_mask_2d = self._clean_mask_1d.unsqueeze(-1)

        # Pillar 2: G1CUDA Full-Library Real-Physics Exam
        self.exam_runner: G1CudaFullLibraryExam | None = (
            G1CudaFullLibraryExam(
                self.bones_lib,
                self.task,
                width=int(args.exam_width),
                dt=0.005,
                substeps=4,
                max_iters=12,
                model_path=args.g1_model,
                residual_action=bool(args.residual_action),
                action_range=float(self.task.action_range),
                action_prior_rho=self.action_prior_rho,
                obs_hist=int(self.task.obs_hist),
                goal_steps=int(self.task.goal_steps),
                segment=int(args.exam_segment),
                runup=int(args.exam_runup),
                leg_separator=self.leg_sep,
            )
            if (self.is_bones and float(args.exam_every_s) > 0.0)
            else None
        )

        # Static config & references
        w, h, hmax = self.w, self.h, self.h_max
        self.gamma = float(args.gamma)
        self.td_lambda = float(args.td_lambda)
        self.kappa = float(args.sob_kappa)
        self.sob_clip = str(args.sob_clip)
        self.actor_grad_clip = float(args.actor_grad_clip)
        self.v_bound: float | None = (
            max(abs(float(args.critic_min_v)), abs(float(args.critic_max_v)))
            if bool(getattr(args, "v_bound", False))
            else None
        )
        self.clip_end_pre = (str(getattr(args, "clip_end_boot", "next")) == "pre")
        self.dr = not args.no_dr
        self.obs_noise = not args.no_obs_noise
        self.reset_noise = not args.no_reset_noise
        self.with_term_penalty = self.term_pen is not None
        self.deployable = (self.task.actor_obs_mode == "deployable")
        self.obs_hist = int(self.task.obs_hist)
        self.use_mberr = bool(self.task.use_mberr)
        self.ori_mode = str(self.task.ori_mode)
        self.anc_a_dim = 6 if self.deployable else 13
        self.action_range = float(self.task.action_range)
        self.norm_stride = max(h // 4, 1)

        if args.short_long_ep and args.max_episode_steps > 125:
            mep = torch.full((w,), args.max_episode_steps, dtype=torch.int32, device=dev)
            mep[: (3 * w) // 4] = 125
            self.max_ep_per_env = mep
        else:
            self.max_ep_per_env = torch.full((w,), args.max_episode_steps, dtype=torch.int32, device=dev)

        self.ref_last_i32 = self.task.ref_last_i32.contiguous()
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
            self.ref_qpos_xyzw = self.task.ref_qpos_xyzw.contiguous()
            self.ref_body_pos = self.task.ref_body_pos.contiguous()
            self.ref_body_quat = self.task.ref_body_quat.contiguous()
            self.ref_body_lin = self.task.ref_body_lin.contiguous()
            self.ref_body_ang = self.task.ref_body_ang.contiguous()
            self.goal_feat = self.task.goal_feat.contiguous()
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
        self._prop_noise_lim = self.task._proprio_noise_lim.contiguous()
        self._anc_a_noise_lim = (
            self.task._anchor_noise_lim[3:9].contiguous()
            if self.deployable
            else torch.cat((self.task._anchor_noise_lim, self.task._root_err_noise_lim), dim=0).contiguous()
        )

        # Rollout trajectory buffers (index 0..hmax; supports seamless progressive horizon expansion!)
        self.q_buf = [torch.empty((w, G1_NQ), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.v_buf = [torch.empty((w, G1_NV), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.ws_buf = [torch.empty((w, G1_NV), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.pa_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.frame_buf = [torch.empty((w,), dtype=torch.int32, device=dev) for _ in range(hmax + 1)]
        self.ep_buf = [torch.empty((w,), dtype=torch.int32, device=dev) for _ in range(hmax + 1)]
        self.fresh_buf = [torch.empty((w,), dtype=torch.uint8, device=dev) for _ in range(hmax + 1)]
        self.fric_buf = [torch.empty((w,), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.enc_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.com_buf = [torch.empty((w, 3), dtype=torch.float32, device=dev) for _ in range(hmax + 1)]
        self.hist_buf = [
            torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
            for _ in range(hmax + 1)
        ]

        self.aobs_all = torch.empty((hmax + 1, w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_all = torch.empty((hmax + 1, w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.logp_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_pure_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.term_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.done_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.trunc_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.bad_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.cend_all = torch.empty((hmax, w), dtype=torch.bool, device=dev) if self.clip_end_pre else None

        self.q_post = [torch.empty((w, G1_NQ), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.v_post = [torch.empty((w, G1_NV), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.ws_post = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.ctrl_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.a_nm_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.frame_post_all = torch.empty((hmax, w), dtype=torch.int32, device=dev)
        self.frame_post = [self.frame_post_all[k] for k in range(hmax)]
        self.rew_raw = torch.empty((w,), dtype=torch.float32, device=dev)
        self.term_f = torch.empty((w,), dtype=torch.float32, device=dev)
        self.prop_post = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.anc_post = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rerr_post = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.mberr_post = torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.use_mberr else None
        self.p_noisy_post = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.a_noisy_post = torch.empty((w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.hist_post = torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.aobs_post = torch.empty((w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_post = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_H_raw = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)

        # Reset pool scratch
        self.rst_frames = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_bins = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_max_ep = torch.full((w,), int(args.max_episode_steps), dtype=torch.int32, device=dev)
        self.rst_at_start = torch.ones((w,), dtype=torch.bool, device=dev)
        self.rst_from_start = torch.ones((w,), dtype=torch.bool, device=dev)
        self.rst_rv_target = torch.full((w,), -1, dtype=torch.int32, device=dev)
        self.rst_rev_target = torch.full((w,), -1, dtype=torch.int32, device=dev)
        self.rst_rev_lead = torch.zeros((w,), dtype=torch.int32, device=dev)
        self.frame_pre_all = torch.empty((hmax, w), dtype=torch.int32, device=dev)
        self._sc_q_stack = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_qr_stack = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_cost_all = torch.empty((hmax, w), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_dq_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self.sc_cost_mean_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.rst_rew = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_term = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.rst_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rst_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.rst_mberr = torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.use_mberr else None
        self.rst_prop_noisy = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.rst_anc_a_noisy = torch.empty((w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.rst_hist_prop = torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.rst_aobs = torch.empty((w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.rst_cobs = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self._zero_u8 = torch.zeros((w,), dtype=torch.uint8, device=dev)

        # Noise & workspaces
        self.eps_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.actor_ws = [self.fast_actor.get_workspace(w, slot=40 + k) for k in range(hmax)]
        self.v_ws_H = self.fast_v.get_workspace(w, slot=40)
        self.v_ws_mid = self.fast_v.get_workspace(max((h - 1) * w, 1), slot=41) if h > 1 else None
        self.v_ws_pre = self.fast_v.get_workspace(h * w, slot=42) if self.clip_end_pre else None
        self.v_batch = min(int(args.v_batch_size), h * w)
        self.v_ws_train = self.fast_v.get_workspace(self.v_batch, slot=0)
        self.v_cobs_all_mb = torch.empty((self.v_updates, self.v_batch, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.v_targ_all_mb = torch.empty((self.v_updates, self.v_batch), dtype=torch.float32, device=dev)
        self.v_valid_all_mb = torch.empty((self.v_updates, self.v_batch), dtype=torch.float32, device=dev)

        # PODS two-stage action-target MSE regression buffers (Same-Base 1v1 Ablation!)
        self.pods_batch = min(int(getattr(args, "pods_batch_size", 4096)), h * w)
        self.pods_delta_act_t = torch.tensor(
            float(getattr(args, "pods_delta_rad", 0.04)) / max(self.action_range, 1e-6),
            dtype=torch.float32,
            device=dev,
        )
        self.pods_mse_out = torch.zeros((), dtype=torch.float32, device=dev)
        if self.is_pods:
            self.pods_api_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
            self.pods_ga_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
            self.pods_valid_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
            self.pods_act_exec = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
            self.pods_ws = self.fast_actor.get_workspace(self.pods_batch, slot=0)
            self.pods_aobs_mb = torch.empty((self.pods_steps, self.pods_batch, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
            self.pods_y_mb = torch.empty((self.pods_steps, self.pods_batch, G1_NU), dtype=torch.float32, device=dev)
            self.pods_w_mb = torch.empty((self.pods_steps, self.pods_batch), dtype=torch.float32, device=dev)
            self.pods_eps_zero = torch.zeros((self.pods_batch, G1_NU), dtype=torch.float32, device=dev)
            self.pods_dlogp_zero = torch.zeros((self.pods_batch,), dtype=torch.float32, device=dev)
            self.pods_dact_mb = torch.empty((self.pods_batch, G1_NU), dtype=torch.float32, device=dev)
        else:
            self.pods_api_all = None
            self.pods_ga_all = None
            self.pods_valid_all = None
            self.pods_act_exec = None
            self.pods_ws = None

        # Value Soft-TD(lambda) targets & multi-iter state-value ring buffer
        self.v_next_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_targ_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_valid_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_buf_iters = max(int(args.v_buf_iters), 2 if args.mode == "graph_overlap" else 1)
        if self.v_buf_iters > 1 or args.mode == "graph_overlap":
            self._init_v_ring(h)
        else:
            self.v_ring_cobs = None

        # Dual-stream async Critic hiding resources
        self.stream_crit = torch.cuda.Stream(device=dev)
        self.ev_fork = torch.cuda.Event()
        self.ev_crit_done = torch.cuda.Event()

        # Adjoint scratch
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
        self.ga_phys_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gr_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_logp_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_aobs_k = torch.empty((w, self.task.actor_obs_dim), dtype=torch.float32, device=dev)
        self.g_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.g_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.g_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.g_mberr = torch.zeros((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.use_mberr else None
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
        self.ok_phys = torch.empty((w,), dtype=torch.bool, device=dev)
        self.phys_w_sum = torch.zeros((), dtype=torch.float32, device=dev)

        # Fixed scalar metrics
        self.rew_mean_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.term_rate_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.v_loss_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.v_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.ent_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.phys_gnorm_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.phys_valid_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.found_inf_a = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.found_inf_v = torch.zeros((1,), dtype=torch.float32, device=dev)

        # V5 deep step-level CUDA fusion scratch & counter
        self._v5_rng_counter = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._v5_row_sq = torch.empty((w,), dtype=torch.float32, device=dev)
        self._v5_row_fin_all = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_row_fin_phys = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_accum = torch.zeros((6,), dtype=torch.float32, device=dev)
        self.use_v5_fuse = (
            (self.ori_mode == "full6d")
            and (self.sob_clip == "rms")
            and hasattr(self.sim._lib, "g1_launch_pack_post_and_mux_v5")
        )

        # Pre-allocate physics tape & adjoint scratch BEFORE graph capture
        for k in range(self.h_max):
            self.sim._get_tape_buf(w, k, dev)
        self.sim._get_adj_tot_scratch(w, dev)

        self._graph: torch.cuda.CUDAGraph | None = None
        self.env_steps = 0
        self.actor_updates = 0
        self.critic_updates = 0
        self.reset_all()

    def _init_v_ring(self, h_cur: int) -> None:
        hw = h_cur * self.w
        dev = self.device
        self.v_ring_cobs = torch.empty((self.v_buf_iters, hw, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.v_ring_targ = torch.empty((self.v_buf_iters, hw), dtype=torch.float32, device=dev)
        self.v_ring_valid = torch.empty((self.v_buf_iters, hw), dtype=torch.float32, device=dev)
        self.v_ring_ptr = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.v_ring_fill = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._v_ring_n_tot = self.v_buf_iters * hw

    @torch.no_grad()
    def _build_noisy_parts(self, q_t, fr_i32, prop_c, anc_c, rerr_c, out_p, out_a) -> None:
        if self.obs_noise:
            p_n = (torch.rand((self.w, BM_PROPRIO_DIM), device=self.device) * 2.0 - 1.0) * self._prop_noise_lim
            if self.clean_n > 0:
                p_n[: self.clean_n].zero_()
            out_p.copy_((prop_c + p_n).to(torch.bfloat16))
        else:
            out_p.copy_(prop_c.to(torch.bfloat16))
        base_a = (
            (self.task.compute_tilt_ori6d(q_t, fr_i32.long()) if self.ori_mode == "tilt_only" else anc_c[:, 3:9])
            if self.deployable
            else torch.cat((anc_c, rerr_c), dim=-1)
        )
        if self.obs_noise:
            a_n = (torch.rand((self.w, self.anc_a_dim), device=self.device) * 2.0 - 1.0) * self._anc_a_noise_lim
            if self.clean_n > 0:
                a_n[: self.clean_n].zero_()
            out_a.copy_((base_a + a_n).to(torch.bfloat16))
        else:
            out_a.copy_(base_a.to(torch.bfloat16))

    @torch.no_grad()
    def _sample_reset_pool(self) -> dict[str, torch.Tensor]:
        """Sample reset frames & states with optional FailureCurriculum, Carried States, P_init & 50% Clean Envs."""
        if self.failure_curr is not None:
            self.failure_curr.sample_reset_pool(
                self.rst_frames,
                self.rst_bins,
                self.rst_max_ep,
                self.rst_at_start,
                self.rst_rv_target,
                self.rst_rev_target,
                self.rst_rev_lead,
            )
        else:
            self.sampler.sample_frames_into(self.rst_frames)
            if self.is_bones and self.bones_lib is not None:
                c_ids = self.bones_lib.clip_id_i32[self.rst_frames.long()].long()
                self.rst_at_start.copy_(self.rst_frames == self.bones_lib.starts_i32[c_ids])
            else:
                self.rst_at_start.fill_(True)

        st = self.task.sample_reset_states(self.rst_frames.long(), dr=self.dr, reset_noise=self.reset_noise)

        # Clean-env half: exact noise-free reference start + nominal physics (friction=1.0, enc=0, com=0)
        if self.clean_n > 0:
            if self.is_bones and self.bones_lib is not None:
                c_q, c_v, _ = self.bones_lib.decode_qpos_qvel(self.rst_frames[: self.clean_n], need_qvel=True)
                st["q"][: self.clean_n].copy_(c_q)
                st["v"][: self.clean_n].copy_(c_v)
            else:
                f_cl = self.rst_frames[: self.clean_n].long()
                st["q"][: self.clean_n].copy_(self.task.ref_qpos_xyzw[f_cl])
                st["v"][: self.clean_n].copy_(self.task.ref_qvel[f_cl])
            st["friction"][: self.clean_n].fill_(1.0)
            st["enc_bias"][: self.clean_n].zero_()
            st["com"][: self.clean_n].zero_()

        # Real-physics carried states (mid-clip resets resume from policy-reached state from frame 0!)
        used_carry = torch.zeros((self.w,), dtype=torch.bool, device=self.device)
        if self.failure_curr is not None and self.failure_curr.carry_bank is not None:
            used_carry = self.failure_curr.carry_bank.lookup_and_apply(
                self.rst_frames, self.rst_bins, self.rst_at_start, st["q"], st["v"], st["prev_a"]
            )
            st["frame"] = self.rst_frames.long()
        self.rst_from_start.copy_(self.rst_at_start | used_carry)

        # Feasible start states (P_init): separate frame-0 interpenetrating legs >= gap
        if self.leg_sep is not None:
            pinit_mask = self.rst_at_start & (~used_carry)
            self.leg_sep.separate_inplace(st["q"], active_mask=pinit_mask)

        return st

    @torch.no_grad()
    def _assemble_aobs(self, hist_bf16, anc_a_bf16, fr_i32, out_aobs) -> None:
        h_off = self.obs_hist * BM_PROPRIO_DIM
        out_aobs[:, :h_off].copy_(hist_bf16.view(self.w, h_off))
        out_aobs[:, h_off : h_off + self.anc_a_dim].copy_(anc_a_bf16)
        out_aobs[:, h_off + self.anc_a_dim :].copy_(self.task.goal_ref(fr_i32.long()).to(torch.bfloat16))

    @torch.no_grad()
    def _obs_from_reset(self, q, v, pa, fr_i32, fric, eb, com, out_p, out_a, out_h, out_aobs, out_cobs) -> None:
        tcfg = self.sim._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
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
            self.bones_lib.materialize(
                fr_i32,
                out_qpos=self._bones_rst_qpos,
                out_bpos=self._bones_rst_bpos,
                out_bquat=self._bones_rst_bquat,
                out_blin=self._bones_rst_blin,
                out_bang=self._bones_rst_bang,
            )
            rq_p = _ptr(self._bones_rst_qpos)
            rbp_p = _ptr(self._bones_rst_bpos)
            rbq_p = _ptr(self._bones_rst_bquat)
            rbl_p = _ptr(self._bones_rst_blin)
            rba_p = _ptr(self._bones_rst_bang)
            idx_p = _ptr(self._bones_idx_cur)
        else:
            rq_p = _ptr(self.ref_qpos_xyzw)
            rbp_p = _ptr(self.ref_body_pos)
            rbq_p = _ptr(self.ref_body_quat)
            rbl_p = _ptr(self.ref_body_lin)
            rba_p = _ptr(self.ref_body_ang)
            idx_p = _ptr(fr_i32)
        rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg), self.w, 0,
            _ptr(q), _ptr(v), _ptr(pa), _ptr(pa), _ptr(eb),
            rq_p, rbp_p, rbq_p, rbl_p, rba_p,
            idx_p, idx_p, _ptr(self._zero_u8),
            _ptr(self.rst_rew), _ptr(self.rst_term),
            _ptr(self.rst_prop), _ptr(self.rst_anc), _ptr(self.rst_rerr),
            ctypes.c_void_p(0), mb_ptr, st,
        )
        if rc != 0:
            raise RuntimeError(f"sapo reset kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")
        pack_gsac_obs_bf16(
            self.rst_prop, self.rst_anc, self.rst_rerr, fr_i32, self.ref_last_i32, self.goal_feat,
            fric, eb, com, None, out_cobs,
            goal_steps=self.task.goal_steps, deployable=self.deployable,
            mberr=self.rst_mberr if self.use_mberr else None,
        )
        self._build_noisy_parts(q, fr_i32, self.rst_prop, self.rst_anc, self.rst_rerr, out_p, out_a)
        out_h.copy_(out_p.unsqueeze(1).expand(self.w, self.obs_hist, BM_PROPRIO_DIM))
        self._assemble_aobs(out_h, out_a, fr_i32, out_aobs)

    @torch.no_grad()
    def reset_all(self) -> None:
        st = self._sample_reset_pool()
        if self.failure_curr is not None:
            self.failure_curr.env_from_start.copy_(self.rst_from_start)
            self.failure_curr.env_rv_target.copy_(self.rst_rv_target)
            self.failure_curr.env_rev_target.copy_(self.rst_rev_target)
            self.failure_curr.env_rev_lead.copy_(self.rst_rev_lead)
            self.max_ep_per_env.copy_(self.rst_max_ep)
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
            self.q_buf[0], self.v_buf[0], self.pa_buf[0], self.frame_buf[0],
            self.fric_buf[0], self.enc_buf[0], self.com_buf[0],
            self.rst_prop_noisy, self.rst_anc_a_noisy, self.hist_buf[0],
            self.aobs_all[0], self.cobs_all[0],
        )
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
        self.hist_buf[h].copy_(self.hist_buf[0])
        self.aobs_all[h].copy_(self.aobs_all[0])
        self.cobs_all[h].copy_(self.cobs_all[0])

    @torch.no_grad()
    def _push_v_ring(self) -> None:
        assert self.v_ring_cobs is not None
        hw = self.h * self.w
        cobs_flat = self.cobs_all[: self.h].reshape(hw, -1)
        targ_flat = self.v_targ_all[: self.h].reshape(hw)
        val_flat = self.v_valid_all[: self.h].reshape(hw)
        self.v_ring_cobs.index_copy_(0, self.v_ring_ptr, cobs_flat.unsqueeze(0))
        self.v_ring_targ.index_copy_(0, self.v_ring_ptr, targ_flat.unsqueeze(0))
        self.v_ring_valid.index_copy_(0, self.v_ring_ptr, val_flat.unsqueeze(0))
        self.v_ring_ptr.add_(1).remainder_(self.v_buf_iters)
        self.v_ring_fill.add_(1).clamp_(max=self.v_buf_iters)

    @torch.no_grad()
    def _run_v_updates_from_ring(self, src_cobs=None, src_targ=None, src_val=None, cur_n=None) -> None:
        dev = self.device
        hw = self.h * self.w
        if src_cobs is None:
            assert self.v_ring_cobs is not None
            cur_n = self.v_ring_fill[0] * hw
            src_cobs = self.v_ring_cobs.view(self._v_ring_n_tot, -1)
            src_targ = self.v_ring_targ.view(self._v_ring_n_tot)
            src_val = self.v_ring_valid.view(self._v_ring_n_tot)
        # Single batched RNG + 3 batched index_selects for ALL v_updates at once!
        n_tot_mb = self.v_updates * self.v_batch
        u_idx = torch.rand((n_tot_mb,), dtype=torch.float32, device=dev)
        if isinstance(cur_n, int):
            idx_all = torch.floor(u_idx * float(cur_n)).to(torch.int64).clamp_(max=cur_n - 1)
        else:
            idx_all = torch.minimum(torch.floor(u_idx * cur_n.to(torch.float32)).to(torch.int64), cur_n - 1)
        torch.index_select(src_cobs, 0, idx_all, out=self.v_cobs_all_mb.view(n_tot_mb, -1))
        torch.index_select(src_targ, 0, idx_all, out=self.v_targ_all_mb.view(n_tot_mb))
        torch.index_select(src_val, 0, idx_all, out=self.v_valid_all_mb.view(n_tot_mb))
        for u in range(self.v_updates):
            self.fast_v.pack.zero_grad()
            self.fast_v.target_val_fwd_bwd(
                self.v_cobs_all_mb[u], None, self.v_targ_all_mb[u],
                self.v_loss_out, self.v_mean_out, self.v_ws_train,
                loss_weight=1.0, valid_mask=self.v_valid_all_mb[u],
            )
            self.found_inf_v[0].copy_((~torch.isfinite(self.v_loss_out[0])).float())
            self.fast_v.pack.step(found_inf=self.found_inf_v, do_renorm=True, do_polyak=True)

    @torch.no_grad()
    def rollout_and_bwd(
        self,
        *,
        eps_override: list[torch.Tensor] | None = None,
        update_norms: bool = True,
        apply_actor_step: bool = True,
        apply_critic_step: bool = True,
        overlap_critic: bool = False,
    ) -> None:
        w, h = self.w, self.h
        sim = self.sim
        dev = self.device
        main_stream = torch.cuda.current_stream(dev)
        st = ctypes.c_void_p(main_stream.cuda_stream)
        scfg = sim._make_sim_cfg(w, record_tape=True)
        acfg = sim._make_adj_cfg(w)
        tcfg = sim._make_task_cfg()
        with_tp = int(self.with_term_penalty)

        # Dual-stream async Critic hiding: BEFORE fork, snapshot V_target, update critic_obs_norm, push prev window!
        if overlap_critic and apply_critic_step:
            if update_norms and self.critic_obs_norm is not None:
                for k_n in range(0, h, self.norm_stride):
                    self.critic_obs_norm.update(self.cobs_all[k_n])
            self._push_v_ring()
            self.fast_v.snapshot_target_for_sobolev()
            self.ev_fork.record(main_stream)
            with torch.cuda.stream(self.stream_crit):
                self.stream_crit.wait_event(self.ev_fork)
                self._run_v_updates_from_ring()
                self.ev_crit_done.record(self.stream_crit)

        # 0a. Advance live state [H] -> [0]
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
        self.hist_buf[0].copy_(self.hist_buf[h])
        self.aobs_all[0].copy_(self.aobs_all[h])
        self.cobs_all[0].copy_(self.cobs_all[h])

        # 0b. Pre-sample 1 reset pool per rollout
        rst = self._sample_reset_pool()
        self._obs_from_reset(
            rst["q"], rst["v"], rst["prev_a"], self.rst_frames,
            rst["friction"], rst["enc_bias"], rst["com"],
            self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
            self.rst_aobs, self.rst_cobs,
        )
        rst_q, rst_v, rst_pa = rst["q"], rst["v"], rst["prev_a"]
        rst_ep_i32 = rst["ep"].to(torch.int32)
        rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
        rst_fric, rst_enc, rst_com = rst["friction"], rst["enc_bias"], rst["com"]

        # 1. Forward Differentiable Rollout (k = 0 .. H-1) with current online Actor
        use_fuse = bool(self.use_v5_fuse)
        if use_fuse:
            self._v5_rng_counter.add_(1)
        for k in range(h):
            if self.failure_curr is not None:
                self.frame_pre_all[k].copy_(self.frame_buf[k])
            if update_norms and (k % self.norm_stride) == 0:
                if self.actor_obs_norm is not None:
                    self.actor_obs_norm.update(self.aobs_all[k])
                if (not overlap_critic) and self.critic_obs_norm is not None:
                    self.critic_obs_norm.update(self.cobs_all[k])

            if eps_override is not None:
                self.eps_buf[k].copy_(eps_override[k])
            else:
                self.eps_buf[k].normal_()
                if self.clean_n > 0:
                    self.eps_buf[k][: self.clean_n].zero_()

            act_k, logp_k = self.fast_actor.sample_fwd(
                self.aobs_all[k], self.eps_buf[k], self.actor_ws[k],
                deterministic=self.is_pods, use_snapshot=False
            )
            if self.is_pods:
                assert self.pods_api_all is not None and self.pods_act_exec is not None
                self.pods_api_all[k].copy_(act_k)
                torch.add(act_k, self.eps_buf[k], alpha=self.pods_act_noise, out=self.pods_act_exec)
                act_k = self.pods_act_exec
            if self.action_prior_rho != 0.0:
                f_n_prior = torch.minimum(self.frame_buf[k] + 1, self.ref_last_i32[self.frame_buf[k].long()])
                if self.is_bones and self.bones_lib is not None:
                    ref_qd_p = self.bones_lib.ref[f_n_prior.long(), 42:71].float()
                else:
                    ref_qd_p = self.task.ref_qvel[f_n_prior.long(), 6:35]
                torch.add(act_k, ref_qd_p * self._prior_vel_coeff_act.unsqueeze(0), out=self._act_exec_buf)
                act_k = self._act_exec_buf
            self.logp_all[k].copy_(logp_k)
            tape_k = sim._get_tape_buf(w, k, dev)
            mb_ptr = _ptr(self.mberr_post) if self.mberr_post is not None else ctypes.c_void_p(0)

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
                        ctypes.byref(scfg), ctypes.byref(tcfg), with_tp,
                        int(sim.residual_action), float(self.action_range),
                        int(self.bones_lib.is_fp16),
                        _ptr(act_k), _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                        _ptr(self.pa_buf[k]), _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                        _ptr(self.bones_lib.ref), _ptr(self.ref_last_i32),
                        _ptr(self.frame_buf[k]), _ptr(self.fresh_buf[k]),
                        _ptr(self._bones_idx_cur), _ptr(self._bones_idx_prev),
                        _ptr(self._bones_qpos[k]), _ptr(self._bones_bpos[k]), _ptr(self._bones_bquat[k]),
                        _ptr(self._bones_blin[k]), _ptr(self._bones_bang[k]),
                        0, _ptr(tape_k), int(sim.fwd_wpb),
                        _ptr(self.a_nm_buf[k]), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]),
                        _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                        _ptr(self.rew_raw), _ptr(self.term_f),
                        _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post), mb_ptr, st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo bones_step_kin_bm_v5_fwd failed ({rc})")
                else:
                    rc = sim._lib.g1_launch_step_kin_bm_indexed_v5_fwd(
                        ctypes.byref(scfg), ctypes.byref(tcfg), with_tp,
                        int(sim.residual_action), float(self.action_range),
                        _ptr(act_k), _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                        _ptr(self.pa_buf[k]), _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                        _ptr(self.ref_qpos_xyzw), _ptr(self.ref_body_pos), _ptr(self.ref_body_quat),
                        _ptr(self.ref_body_lin), _ptr(self.ref_body_ang),
                        _ptr(self.ref_last_i32), _ptr(self.frame_buf[k]), _ptr(self.fresh_buf[k]),
                        0, _ptr(tape_k), int(sim.fwd_wpb),
                        _ptr(self.a_nm_buf[k]), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]),
                        _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                        _ptr(self.rew_raw), _ptr(self.term_f),
                        _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post), mb_ptr, st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo step_kin_bm_indexed_v5_fwd failed ({rc})")

                pargs = _StepPackMuxArgs(
                    num_worlds=w, obs_hist=self.obs_hist, goal_steps=self.task.goal_steps,
                    aobs_dim=self.task.actor_obs_dim, cobs_dim=self.task.critic_obs_dim,
                    anc_a_dim=self.anc_a_dim, deployable=int(self.deployable),
                    use_mberr=int(self.use_mberr), obs_noise=int(self.obs_noise),
                    step_salt=int(k * 7919 + 17),
                    rng_counter=_ptr(self._v5_rng_counter),
                    prop_noise_lim=_ptr(self._prop_noise_lim),
                    anc_noise_lim=_ptr(self._anc_a_noise_lim),
                    q_post=_ptr(self.q_post[k]), v_post=_ptr(self.v_post[k]),
                    ws_post=_ptr(self.ws_post), a_nm=_ptr(self.a_nm_buf[k]),
                    rew_raw=_ptr(self.rew_raw), term_f=_ptr(self.term_f),
                    prop_post=_ptr(self.prop_post), anc_post=_ptr(self.anc_post),
                    rerr_post=_ptr(self.rerr_post), mberr_post=mb_ptr,
                    frame_post=_ptr(self.frame_post[k]), ep_k=_ptr(self.ep_buf[k]),
                    max_ep_per_env=_ptr(self.max_ep_per_env), ref_last=_ptr(self.ref_last_i32),
                    goal_feat=_ptr(self.goal_feat), fric_k=_ptr(self.fric_buf[k]),
                    enc_k=_ptr(self.enc_buf[k]), com_k=_ptr(self.com_buf[k]),
                    hist_k=_ptr(self.hist_buf[k]),
                    rst_q=_ptr(rst_q), rst_v=_ptr(rst_v), rst_pa=_ptr(rst_pa),
                    rst_frame=_ptr(self.rst_frames), rst_ep=_ptr(rst_ep_i32),
                    rst_fresh=_ptr(rst_fresh_u8), rst_fric=_ptr(rst_fric),
                    rst_enc=_ptr(rst_enc), rst_com=_ptr(rst_com),
                    rst_prop_noisy=ctypes.c_void_p(0), rst_anc_noisy=ctypes.c_void_p(0),
                    rst_hist=_ptr(self.rst_hist_prop), rst_aobs=_ptr(self.rst_aobs),
                    rst_cobs=_ptr(self.rst_cobs),
                    out_rew=_ptr(self.rew_all[k]), out_rew_pure=_ptr(self.rew_pure_all[k]),
                    out_term=_ptr(self.term_all[k]), out_done=_ptr(self.done_all[k]),
                    out_trunc=_ptr(self.trunc_all[k]), out_bad=_ptr(self.bad_all[k]),
                    out_cobs_post=_ptr(self.cobs_H_raw if k == h - 1 else self.cobs_post),
                    out_aobs_post=_ptr(self.aobs_post),
                    out_prop_noisy_post=ctypes.c_void_p(0), out_anc_noisy_post=ctypes.c_void_p(0),
                    next_q=_ptr(self.q_buf[k + 1]), next_v=_ptr(self.v_buf[k + 1]),
                    next_ws=_ptr(self.ws_buf[k + 1]), next_pa=_ptr(self.pa_buf[k + 1]),
                    next_frame=_ptr(self.frame_buf[k + 1]), next_ep=_ptr(self.ep_buf[k + 1]),
                    next_fresh=_ptr(self.fresh_buf[k + 1]), next_fric=_ptr(self.fric_buf[k + 1]),
                    next_enc=_ptr(self.enc_buf[k + 1]), next_com=_ptr(self.com_buf[k + 1]),
                    next_prop_noisy=ctypes.c_void_p(0), next_anc_noisy=ctypes.c_void_p(0),
                    next_hist=_ptr(self.hist_buf[k + 1]), next_aobs=_ptr(self.aobs_all[k + 1]),
                    next_cobs=_ptr(self.cobs_all[k + 1]),
                    bones_ref=_ptr(self.bones_lib.ref) if (self.is_bones and self.bones_lib is not None) else ctypes.c_void_p(0),
                    bones_is_fp16=int(self.bones_lib.is_fp16) if (self.is_bones and self.bones_lib is not None) else 0,
                    obs_noise_start_env=int(self.clean_n),
                )
                rc = sim._lib.g1_launch_pack_post_and_mux_v5(ctypes.byref(pargs), st)
                if rc != 0:
                    raise RuntimeError(f"sapo pack_post_and_mux_v5 failed ({rc})")

                if update_norms:
                    self.reward_normalizer.update_from_transitions(self.rew_all[k], self.done_all[k])
                    if not self.is_bones:
                        step_score = (self.rew_all[k] / self.task.max_reward) * (~self.term_all[k]).float()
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
                    w, int(sim.residual_action), int(self.bones_lib.is_fp16),
                    _ptr(self.a_nm_buf[k]), _ptr(self.frame_buf[k]), _ptr(self.ref_last_i32),
                    _ptr(self.bones_lib.ref), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]), st,
                )
                if rc != 0:
                    raise RuntimeError(f"sapo bones_ctrl_of_indexed_fwd failed ({rc})")
                self.bones_lib.materialize(
                    self.frame_post[k], prev_frames=self.frame_buf[k],
                    out_qpos=self._bones_qpos[k], out_bpos=self._bones_bpos[k],
                    out_bquat=self._bones_bquat[k], out_blin=self._bones_blin[k],
                    out_bang=self._bones_bang[k],
                )
                rq_p = _ptr(self._bones_qpos[k])
                rbp_p = _ptr(self._bones_bpos[k])
                rbq_p = _ptr(self._bones_bquat[k])
                rbl_p = _ptr(self._bones_blin[k])
                rba_p = _ptr(self._bones_bang[k])
                ic_p = _ptr(self._bones_idx_cur)
                ip_p = _ptr(self._bones_idx_prev)
            else:
                rc = sim._lib.g1_launch_ctrl_of_indexed_fwd(
                    w, int(sim.residual_action),
                    _ptr(self.a_nm_buf[k]), _ptr(self.frame_buf[k]), _ptr(self.ref_last_i32),
                    _ptr(self.ref_qpos_xyzw), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]), st,
                )
                if rc != 0:
                    raise RuntimeError(f"sapo ctrl_of_indexed_fwd failed ({rc})")
                rq_p = _ptr(self.ref_qpos_xyzw)
                rbp_p = _ptr(self.ref_body_pos)
                rbq_p = _ptr(self.ref_body_quat)
                rbl_p = _ptr(self.ref_body_lin)
                rba_p = _ptr(self.ref_body_ang)
                ic_p = _ptr(self.frame_post[k])
                ip_p = _ptr(self.frame_buf[k])

            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
                ctypes.byref(scfg), ctypes.byref(tcfg), with_tp,
                _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                _ptr(self.ctrl_buf[k]), _ptr(self.a_nm_buf[k]), _ptr(self.pa_buf[k]),
                _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                rq_p, rbp_p, rbq_p, rbl_p, rba_p,
                ic_p, ip_p, _ptr(self.fresh_buf[k]),
                0, _ptr(tape_k), int(sim.fwd_wpb),
                _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                _ptr(self.rew_raw), _ptr(self.term_f),
                _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post),
                ctypes.c_void_p(0), mb_ptr, st,
            )
            if rc != 0:
                raise RuntimeError(f"sapo step_kin_bm_indexed_v4_fwd failed ({rc})")

            bad_k = (~torch.isfinite(self.q_post[k]).all(dim=-1)) | (~torch.isfinite(self.v_post[k]).all(dim=-1))
            rew_safe = torch.where(bad_k | (~torch.isfinite(self.rew_raw)), torch.zeros_like(self.rew_raw), self.rew_raw)
            term_k = (self.term_f > 0.5) | bad_k
            ep_next = self.ep_buf[k] + 1
            cend_k = self.frame_post[k] >= self.ref_last_i32[self.frame_post[k]]
            tout_k = ep_next >= self.max_ep_per_env
            done_k = term_k | cend_k | tout_k
            trunc_k = (cend_k | tout_k) & (~term_k)

            self.rew_all[k].copy_(rew_safe)
            self.rew_pure_all[k].copy_(rew_safe)
            self.term_all[k].copy_(term_k)
            self.done_all[k].copy_(done_k)
            self.trunc_all[k].copy_(trunc_k)
            self.bad_all[k].copy_(bad_k)

            pack_gsac_obs_bf16(
                self.prop_post, self.anc_post, self.rerr_post, self.frame_post[k],
                self.ref_last_i32, self.goal_feat, self.fric_buf[k], self.enc_buf[k], self.com_buf[k],
                None, self.cobs_post,
                goal_steps=self.task.goal_steps, deployable=self.deployable,
                mberr=self.mberr_post if self.use_mberr else None,
            )
            if k == h - 1:
                self.cobs_H_raw.copy_(self.cobs_post)

            self._build_noisy_parts(
                self.q_post[k], self.frame_post[k], self.prop_post, self.anc_post, self.rerr_post,
                self.p_noisy_post, self.a_noisy_post,
            )
            if self.obs_hist > 1:
                self.hist_post[:, :-1, :].copy_(self.hist_buf[k][:, 1:, :])
                self.hist_post[:, -1, :].copy_(self.p_noisy_post)
            else:
                self.hist_post[:, 0, :].copy_(self.p_noisy_post)
            self._assemble_aobs(self.hist_post, self.a_noisy_post, self.frame_post[k], self.aobs_post)

            if update_norms:
                self.reward_normalizer.update_from_transitions(rew_safe, done_k)
                if not self.is_bones:
                    step_score = (rew_safe / self.task.max_reward) * (~term_k).float()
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
            torch.where(d3, self.rst_hist_prop, self.hist_post, out=self.hist_buf[k + 1])
            torch.where(d2, self.rst_aobs, self.aobs_post, out=self.aobs_all[k + 1])
            torch.where(d2, self.rst_cobs, self.cobs_post, out=self.cobs_all[k + 1])

        if self.clip_end_pre and self.cend_all is not None:
            self.cend_all[:h].copy_(
                self.frame_post_all[:h] >= self.ref_last_i32[self.frame_post_all[:h].long()]
            )
        if update_norms and self.is_bones:
            if self.failure_curr is not None:
                assert self._bones_qpos is not None
                self.failure_curr.observe_rollout_graph(
                    self.frame_pre_all[:h],
                    self.frame_post_all[:h],
                    self.q_post[:h],
                    self.v_post[:h],
                    self.a_nm_buf[:h],
                    self._bones_qpos[:h],
                    self.rew_pure_all[:h],
                    self.term_all[:h],
                    self.done_all[:h],
                    self.max_ep_per_env,
                    self.rst_from_start,
                    self.rst_rv_target,
                    self.rst_rev_target,
                    self.rst_rev_lead,
                    self.rst_max_ep,
                )
            else:
                scores_h = (self.rew_pure_all[:h] / self.task.max_reward) * (~self.term_all[:h]).float()
                self.sampler.update(self.frame_post_all[:h], scores_h, self.term_all[:h])

        # Pillar 1: Single batched analytic self-collision cost + dq gradient across all H*W steps!
        if self.sc_cost is not None:
            assert (
                self._sc_q_stack is not None
                and self._sc_qr_stack is not None
                and self._sc_cost_all is not None
                and self._sc_dq_all is not None
            )
            for k_sc in range(h):
                self._sc_q_stack[k_sc].copy_(self.q_post[k_sc][:, 7:36])
                if self.is_bones and self._bones_qpos is not None:
                    self._sc_qr_stack[k_sc].copy_(self._bones_qpos[k_sc, :w, 7:36])
                else:
                    assert self.ref_qpos_xyzw is not None
                    self._sc_qr_stack[k_sc].copy_(self.ref_qpos_xyzw[self.frame_post[k_sc].long(), 7:36])
            self.sc_cost.cost_and_grad(
                self._sc_q_stack[:h].view(h * w, G1_NU),
                self._sc_qr_stack[:h].view(h * w, G1_NU),
                out_cost=self._sc_cost_all[:h].view(h * w),
                out_dq=self._sc_dq_all[:h].view(h * w, G1_NU),
            )
            self.sc_cost_mean_out.copy_(self._sc_cost_all[:h].mean() / self.task.max_reward)

        self.rew_mean_out.copy_(self.rew_pure_all[:h].mean() / self.task.max_reward)
        self.term_rate_out.copy_(self.term_all[:h].float().mean())
        alpha_f = self.alpha_t[0]
        rscale_f = self.reward_normalizer.get_scale() if update_norms else torch.ones((), device=dev)
        if not update_norms and hasattr(self, "_rscale_override") and self._rscale_override is not None:
            rscale_f = self._rscale_override

        # 2. Terminal State Value V_target(s_H) & exact state gradient dV/ds_H (uses snapshot when overlapping!)
        boot_H = (~self.term_all[h - 1]) & (~self.bad_all[h - 1])
        if self.clip_end_pre and self.cend_all is not None:
            boot_H = boot_H & (~self.cend_all[h - 1])
        w_b = boot_H.float() * 0.5
        self.boot_scale[0].copy_(w_b)
        self.boot_scale[1].copy_(w_b)
        v_H_pair, d_cobs_H, _ = self.fast_v.value_and_grad_input(
            self.cobs_H_raw, None, self.v_ws_H, use_target=True, use_snapshot=overlap_critic, scale=self.boot_scale
        )
        v_H_min = torch.minimum(v_H_pair[0], v_H_pair[1])
        if self.v_bound is not None:
            v_H_min = v_H_min.clamp(-self.v_bound, self.v_bound)

        # 3. Direct First-Order Analytic Max-Ent Policy Gradient (Horner-discounted, k = H-1 .. 0)
        self.fast_actor.pack.zero_grad()
        self.phys_w_sum.zero_()
        self.gq.zero_()
        self.gv.zero_()
        self.gpa_next.zero_()
        dc_sum = d_cobs_H.sum(dim=0)
        gam = self.gamma
        self.g_prop.copy_(dc_sum[:, :93]).mul_(gam)
        self.g_anc.copy_(dc_sum[:, 93:102]).mul_(gam)
        self.g_rerr.copy_(dc_sum[:, 102:106]).mul_(gam)
        if self.g_mberr is not None:
            self.g_mberr.copy_(dc_sum[:, 106 : 106 + BM_MBERR_DIM]).mul_(gam)
        if self.d_hist is not None:
            self.d_hist.zero_()

        h_off = self.obs_hist * 93
        gq_tot, gv_tot = sim._get_adj_tot_scratch(w, dev)

        for k in range(h - 1, -1, -1):
            if (not use_fuse) and k < h - 1:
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
            if self.sc_cost is not None and self._sc_dq_all is not None:
                # Maximize J = sum gamma^k * rscale * (r_track - c_sc): add -rscale * dc_sc/dq into gq[:, 7:36]!
                self.gq[:, 7:36].add_(self._sc_dq_all[k] * (-self.gr_k).unsqueeze(-1))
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
                rq_p = _ptr(self._bones_qpos[k])
                rbp_p = _ptr(self._bones_bpos[k])
                rbq_p = _ptr(self._bones_bquat[k])
                rbl_p = _ptr(self._bones_blin[k])
                rba_p = _ptr(self._bones_bang[k])
                ic_p = _ptr(self._bones_idx_cur)
                ip_p = _ptr(self._bones_idx_prev)
            else:
                rq_p = _ptr(self.ref_qpos_xyzw)
                rbp_p = _ptr(self.ref_body_pos)
                rbq_p = _ptr(self.ref_body_quat)
                rbl_p = _ptr(self.ref_body_lin)
                rba_p = _ptr(self.ref_body_ang)
                ic_p = _ptr(self.frame_post[k])
                ip_p = _ptr(self.frame_buf[k])
            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                ctypes.byref(acfg), ctypes.byref(tcfg), with_tp,
                _ptr(tape_k), _ptr(self.q_post[k]), _ptr(self.v_post[k]),
                _ptr(self.ctrl_buf[k]), _ptr(self.a_nm_buf[k]), _ptr(self.pa_buf[k]),
                _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]),
                rq_p, rbp_p, rbq_p, rbl_p, rba_p,
                ic_p, ip_p, _ptr(self.fresh_buf[k]),
                _ptr(self.gq), _ptr(self.gv), _ptr(self.gr_k),
                _ptr(self.g_prop), _ptr(self.g_anc), _ptr(self.g_rerr), gmb_ptr,
                _ptr(gq_tot), _ptr(gv_tot), _ptr(self.gq_in), _ptr(self.gv_in),
                _ptr(self.gctrl), _ptr(self.ga_bm), _ptr(self.gpa_bm), int(sim.adj_wpb), st,
            )
            if rc != 0:
                raise RuntimeError(f"sapo step_kin_bm_indexed_v4_bwd failed ({rc})")

            if use_fuse:
                bargs = _BwdCtrlRmsArgs(
                    num_worlds=w, residual_action=int(sim.residual_action),
                    has_gpa_next=int(k < h - 1), is_last_step=int(k == h - 1),
                    do_sob_out=0, do_phys_out=1, write_clip_stats=0,
                    action_range=float(self.action_range), kappa=float(self.kappa), gamma=float(gam),
                    a_nm=_ptr(self.a_nm_buf[k]), frame_post=ic_p,
                    ref_qpos_table=rq_p, gctrl=_ptr(self.gctrl),
                    ga_bm=_ptr(self.ga_bm),
                    gpa_next=_ptr(self.gpa_next) if (k < h - 1) else ctypes.c_void_p(0),
                    term_k=_ptr(self.term_all[k]), done_k=_ptr(self.done_all[k]),
                    trunc_k=_ptr(self.trunc_all[k]), bad_k=_ptr(self.bad_all[k]),
                    alpha_ptr=_ptr(alpha_f),
                    ok_phys=_ptr(self.ok_phys), ok_suffix=ctypes.c_void_p(0),
                    ga_out=_ptr(self.ga_k), ga_phys_out=_ptr(self.ga_phys_k),
                    sob_ga_out=ctypes.c_void_p(0), sob_valid_out=ctypes.c_void_p(0),
                    d_logp_out=_ptr(self.d_logp_k), phys_w_sum=_ptr(self.phys_w_sum),
                    clip_stats=ctypes.c_void_p(0),
                    row_sq=_ptr(self._v5_row_sq), row_fin_all=_ptr(self._v5_row_fin_all),
                    row_fin_phys=_ptr(self._v5_row_fin_phys), accum=_ptr(self._v5_accum),
                )
                rc = sim._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
                if rc != 0:
                    raise RuntimeError(f"sapo bwd_ctrl_rms_v5 failed ({rc})")

                if self.clean_n > 0:
                    self.d_logp_k[: self.clean_n].zero_()
                if self.is_pods:
                    assert self.pods_ga_all is not None and self.pods_valid_all is not None
                    self.pods_ga_all[k].copy_(self.ga_phys_k)
                    self.pods_valid_all[k].copy_(self._v5_row_fin_phys.to(torch.float32))
                    self.fast_actor.sample_bwd(
                        self.ga_phys_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                        deterministic=True, do_dw=False, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                    )
                else:
                    self.fast_actor.pack.g_fp32.mul_(gam)
                    self.fast_actor.sample_bwd(
                        self.ga_phys_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                        deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                    )

                if k > 0:
                    rc = sim._lib.g1_launch_bwd_prop_cotangents_v5(
                        w, self.obs_hist, self.task.actor_obs_dim, int(self.deployable),
                        int(self.g_mberr is not None), float(gam),
                        _ptr(self.done_all[k - 1]),
                        _ptr(self.gq_in), _ptr(self.gv_in), _ptr(self.gpa_bm), _ptr(self.d_aobs_k),
                        _ptr(self.gq), _ptr(self.gv), _ptr(self.gpa_next),
                        _ptr(self.d_hist) if self.d_hist is not None else ctypes.c_void_p(0),
                        _ptr(self.g_prop), _ptr(self.g_anc), _ptr(self.g_rerr),
                        _ptr(self.g_mberr) if self.g_mberr is not None else ctypes.c_void_p(0),
                        st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo bwd_prop_cotangents_v5 failed ({rc})")
                continue

            rc = sim._lib.g1_launch_ctrl_of_indexed_vjp(
                w, int(sim.residual_action), _ptr(self.a_nm_buf[k]), ic_p,
                rq_p, _ptr(self.gctrl), _ptr(self.ga_ctrl), st,
            )
            if rc != 0:
                raise RuntimeError(f"sapo ctrl_of_indexed_vjp failed ({rc})")

            torch.add(self.ga_ctrl, self.ga_bm, out=self.ga_k)
            if k < h - 1:
                self.ga_k.add_(self.gpa_next)
            self.ga_k.mul_(self.action_range)

            if k == h - 1:
                self.ok_phys.copy_(~self.bad_all[k])
            else:
                self.ok_phys.copy_((~self.bad_all[k]) & (~self.trunc_all[k]) & (self.term_all[k] | self.ok_phys))

            if self.kappa > 0.0:
                if self.sob_clip == "rms":
                    rms_clip_inplace(self.ga_k, kappa=self.kappa)
                else:
                    sim.median_clip_inplace(self.ga_k, kappa=self.kappa)

            fin_pk = self.ok_phys & torch.isfinite(self.ga_k).all(dim=-1)
            torch.where(fin_pk.unsqueeze(-1), self.ga_k, torch.zeros_like(self.ga_k), out=self.ga_phys_k)
            self.phys_w_sum.mul_(gam).add_(fin_pk.float().sum())
            torch.mul(fin_pk.float(), -alpha_f, out=self.d_logp_k)
            if self.clean_n > 0:
                self.d_logp_k[: self.clean_n].zero_()
            if self.is_pods:
                assert self.pods_ga_all is not None and self.pods_valid_all is not None
                self.pods_ga_all[k].copy_(self.ga_phys_k)
                self.pods_valid_all[k].copy_(fin_pk.float())
                self.fast_actor.sample_bwd(
                    self.ga_phys_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                    deterministic=True, do_dw=False, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                )
            else:
                self.fast_actor.pack.g_fp32.mul_(gam)
                self.fast_actor.sample_bwd(
                    self.ga_phys_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                    deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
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
                    self.g_anc[:, 3:9].copy_(self.d_aobs_k[:, h_off : h_off + 6])
                    self.g_rerr.zero_()
                else:
                    self.g_anc.copy_(self.d_aobs_k[:, h_off : h_off + 9])
                    self.g_rerr.copy_(self.d_aobs_k[:, h_off + 9 : h_off + 13])
                if self.g_mberr is not None:
                    self.g_mberr.zero_()

        # Negate (+J -> -J) & normalize by effective surviving env count (or PODS 2-stage action-target MSE!)
        w_norm_const = (1.0 - (gam ** h)) / max(1.0 - gam, 1e-8) if gam < 0.999999 else float(h)
        self.phys_valid_out.copy_(self.phys_w_sum / (w_norm_const * float(w)))

        if self.is_pods:
            assert (
                self.pods_api_all is not None
                and self.pods_ga_all is not None
                and self.pods_valid_all is not None
                and self.pods_ws is not None
            )
            ga_h = self.pods_ga_all[:h]
            val_h = self.pods_valid_all[:h]
            ss = (val_h.unsqueeze(-1) * ga_h * ga_h).sum()
            cnt = val_h.sum().clamp_min(1.0) * float(G1_NU)
            rms_g = torch.sqrt(ss / cnt + 1e-30)
            self.phys_gnorm_out.copy_(rms_g)
            if apply_actor_step:
                eta = self.pods_delta_act_t * torch.rsqrt(ss / cnt + 1e-30)
                a_tgt = torch.clamp(self.pods_api_all[:h] + eta * ga_h, -0.999, 0.999)
                hw = h * w
                n_tot_p = self.pods_steps * self.pods_batch
                idx_p = torch.floor(torch.rand((n_tot_p,), dtype=torch.float32, device=dev) * float(hw)).to(torch.int64).clamp_(max=hw - 1)
                torch.index_select(self.aobs_all[:h].reshape(hw, -1), 0, idx_p, out=self.pods_aobs_mb.view(n_tot_p, -1))
                torch.index_select(a_tgt.reshape(hw, G1_NU), 0, idx_p, out=self.pods_y_mb.view(n_tot_p, G1_NU))
                torch.index_select(val_h.reshape(hw), 0, idx_p, out=self.pods_w_mb.view(n_tot_p))
                self.pods_mse_out.zero_()
                for ps in range(self.pods_steps):
                    self.fast_actor.pack.zero_grad()
                    a_pred, _ = self.fast_actor.sample_fwd(
                        self.pods_aobs_mb[ps], self.pods_eps_zero, self.pods_ws,
                        deterministic=True, use_snapshot=False,
                    )
                    err = a_pred - self.pods_y_mb[ps]
                    w_mb = self.pods_w_mb[ps]
                    w_denom = w_mb.sum().clamp_min(1.0) * float(G1_NU)
                    mse_s = (w_mb.unsqueeze(-1) * err * err).sum() / w_denom
                    self.pods_mse_out.add_(mse_s)
                    torch.mul(err, (2.0 / w_denom) * w_mb.unsqueeze(-1), out=self.pods_dact_mb)
                    self.fast_actor.sample_bwd(
                        self.pods_dact_mb, self.pods_dlogp_zero, self.pods_eps_zero, self.pods_ws,
                        deterministic=True, do_dw=True, d_obs_out=None, use_snapshot=False,
                    )
                    bad_p = (~torch.isfinite(mse_s)) | (w_mb.sum() < 0.5)
                    self.found_inf_a[0].copy_(bad_p.float())
                    self.fast_actor.pack.step(
                        found_inf=self.found_inf_a,
                        do_renorm=True,
                        do_polyak=(ps == self.pods_steps - 1),
                    )
                self.pods_mse_out.mul_(1.0 / float(self.pods_steps))
        else:
            eff_w = (self.phys_w_sum / w_norm_const).clamp_min(1.0)
            self.fast_actor.pack.g_fp32.mul_(-1.0 / eff_w)
            gn_raw = torch.linalg.norm(self.fast_actor.pack.g_fp32)
            self.phys_gnorm_out.copy_(gn_raw)

            if apply_actor_step:
                bad_a = (~torch.isfinite(gn_raw)) | (self.phys_w_sum < 0.5)
                if self.actor_grad_clip > 0.0:
                    clip_s = torch.clamp(self.actor_grad_clip / (gn_raw + 1e-8), max=1.0)
                    self.fast_actor.pack.g_fp32.mul_(torch.where(bad_a, torch.zeros_like(clip_s), clip_s))
                self.found_inf_a[0].copy_(bad_a.float())
                self.fast_actor.pack.step(found_inf=self.found_inf_a, do_renorm=True, do_polyak=True)

                # Auto-tune entropy temperature alpha (over noisy envs when clean-env-share > 0)
                if self.clean_n > 0 and self.clean_n < w:
                    self.ent_mean_out[0].copy_(-self.logp_all[:h, self.clean_n :].mean())
                else:
                    self.ent_mean_out[0].copy_(-self.logp_all[:h].mean())
                _temp_adam_step_kernel[(1,)](
                    self.log_temp_t, self.alpha_t, self.ent_mean_out,
                    self.temp_m_t, self.temp_v_t, self.temp_step_t,
                    self.target_entropy,
                    self.args.lr_actor, self.args.lr_actor, self.args.lr_actor_end,
                    self.args.lr_warmup_iters, max(self.args.lr_decay_iters, 1),
                    num_warps=1,
                )

        # 4. Exact Soft-TD(lambda) State-Value Targets & HLG-32 V(s) Updates (NO Q(s,a), NO Replay SAC)
        if apply_critic_step:
            self.v_next_all[h - 1].copy_(v_H_min)
            if self.clip_end_pre and self.cend_all is not None and self.v_ws_pre is not None:
                cobs_pre = self.cobs_all[:h].reshape(h * w, -1)
                v_pre_pair = self.fast_v.forward_values(
                    cobs_pre, None, self.v_ws_pre, use_target=True, use_snapshot=overlap_critic
                )
                v_pre_min = torch.minimum(v_pre_pair[0], v_pre_pair[1]).view(h, w)
                if self.v_bound is not None:
                    v_pre_min = v_pre_min.clamp(-self.v_bound, self.v_bound)
                if h > 1:
                    self.v_next_all[: h - 1].copy_(v_pre_min[1:h])
                self.v_next_all[:h].copy_(torch.where(self.cend_all[:h], v_pre_min, self.v_next_all[:h]))
            elif h > 1 and self.v_ws_mid is not None:
                cobs_mid = self.cobs_all[1:h].reshape((h - 1) * w, -1)
                v_mid_pair = self.fast_v.forward_values(
                    cobs_mid, None, self.v_ws_mid, use_target=True, use_snapshot=overlap_critic
                )
                v_mid_min = torch.minimum(v_mid_pair[0], v_mid_pair[1]).view(h - 1, w)
                if self.v_bound is not None:
                    v_mid_min = v_mid_min.clamp(-self.v_bound, self.v_bound)
                self.v_next_all[: h - 1].copy_(v_mid_min)

            g_next = self.v_next_all[h - 1]
            td_ok = torch.ones((w,), dtype=torch.bool, device=dev)
            lam = self.td_lambda
            for k in range(h - 1, -1, -1):
                r_soft = self.rew_all[k] * rscale_f if self.is_pods else (self.rew_all[k] * rscale_f - alpha_f * self.logp_all[k])
                not_term = (~self.term_all[k]).float()
                not_done = (~self.done_all[k]).float()
                if k == h - 1:
                    g_k = r_soft + gam * not_term * self.v_next_all[k]
                    ok_k = ~self.bad_all[k]
                elif self.clip_end_pre and self.cend_all is not None:
                    cont_boot = (1.0 - lam) * self.v_next_all[k] + lam * g_next
                    boot_term = torch.where(self.done_all[k], self.v_next_all[k], cont_boot)
                    g_k = r_soft + gam * not_term * boot_term
                    ok_k = (~self.bad_all[k]) & (self.term_all[k] | self.cend_all[k] | ((~self.trunc_all[k]) & td_ok))
                else:
                    g_k = r_soft + gam * not_term * not_done * ((1.0 - lam) * self.v_next_all[k] + lam * g_next)
                    ok_k = (~self.bad_all[k]) & (~self.trunc_all[k]) & (self.term_all[k] | td_ok)
                if self.v_bound is not None:
                    g_k = g_k.clamp(-self.v_bound, self.v_bound)
                self.v_targ_all[k].copy_(g_k)
                self.v_valid_all[k].copy_(ok_k.float())
                g_next = g_k
                td_ok = ok_k

            if overlap_critic:
                # Join concurrent stream_crit; current window's targets will be pushed on next iter before fork!
                main_stream.wait_event(self.ev_crit_done)
            else:
                if self.v_ring_cobs is not None:
                    self._push_v_ring()
                    self._run_v_updates_from_ring()
                else:
                    hw = h * w
                    self._run_v_updates_from_ring(
                        src_cobs=self.cobs_all[:h].reshape(hw, -1),
                        src_targ=self.v_targ_all[:h].reshape(hw),
                        src_val=self.v_valid_all[:h].reshape(hw),
                        cur_n=hw,
                    )

    def warmup_and_capture(self) -> float:
        t0 = time.perf_counter()
        use_ov = (self.args.mode == "graph_overlap")
        # 2 warmup rollouts updating norms & V(s) (populates v_targ_all + v_ring before overlap fork!)
        for _ in range(2):
            self.rollout_and_bwd(update_norms=True, apply_actor_step=False, apply_critic_step=True, overlap_critic=False)
            self.env_steps += self.w * self.h
        torch.cuda.synchronize()
        if self.args.mode == "eager":
            return time.perf_counter() - t0
        s_wu = torch.cuda.Stream(device=self.device)
        s_wu.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s_wu):
            for _ in range(3):
                self.rollout_and_bwd(overlap_critic=use_ov)
        torch.cuda.current_stream(self.device).wait_stream(s_wu)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self.rollout_and_bwd(overlap_critic=use_ov)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def switch_stage2_physics(self, dt: float, substeps: int, max_iters: int, new_horizon: int = 0) -> float:
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        self._graph = None
        old_h = self.h
        if new_horizon > 0 and new_horizon != old_h:
            new_h = int(new_horizon)
            assert new_h <= self.h_max, f"stage2_horizon={new_h} > h_max={self.h_max}"
            # Preserve live state [old_h] -> [new_h] seamlessly!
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
            self.hist_buf[new_h].copy_(self.hist_buf[old_h])
            self.aobs_all[new_h].copy_(self.aobs_all[old_h])
            self.cobs_all[new_h].copy_(self.cobs_all[old_h])
            self.h = int(new_horizon)
            self.norm_stride = max(self.h // 4, 1)
            self.v_ws_mid = self.fast_v.get_workspace(max((self.h - 1) * self.w, 1), slot=41) if self.h > 1 else None
            if self.clip_end_pre:
                self.v_ws_pre = self.fast_v.get_workspace(self.h * self.w, slot=42)
            if self.v_ring_cobs is not None:
                self._init_v_ring(self.h)

        kw = dict(self._task_kw_base)
        kw["dt"] = float(dt)
        kw["substeps"] = int(substeps)
        kw["max_iterations"] = int(max_iters)
        self.sim = G1TaskEngine(self.w, max_horizon=self.h, **kw)
        self.sim.warmup()
        if self.is_bones and self.bones_lib is not None:
            self.bones_lib.bind_engine(self.sim)
        for k in range(self.h):
            self.sim._get_tape_buf(self.w, k, self.device)
        self.sim._get_adj_tot_scratch(self.w, self.device)
        use_ov = (self.args.mode == "graph_overlap")
        if new_horizon > 0 and new_horizon != old_h:
            # Prime v_ring with 1 fresh Stage-2 rollout so overlap_critic has valid targets!
            self.rollout_and_bwd(update_norms=True, apply_actor_step=True, apply_critic_step=True, overlap_critic=False)
            self.env_steps += self.w * self.h
            torch.cuda.synchronize()
        if self.args.mode != "eager":
            s_wu = torch.cuda.Stream(device=self.device)
            s_wu.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s_wu):
                for _ in range(2):
                    self.rollout_and_bwd(overlap_critic=use_ov)
            torch.cuda.current_stream(self.device).wait_stream(s_wu)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self.rollout_and_bwd(overlap_critic=use_ov)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def step_iter(self) -> None:
        if self.args.mode == "eager":
            self.rollout_and_bwd()
        else:
            assert self._graph is not None
            self._graph.replay()
        self.env_steps += self.w * self.h
        self.actor_updates += 1
        self.critic_updates += self.v_updates

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        it_num: int,
        train_wall_s: float,
        compile_s: float,
        compact: bool = False,
    ) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        peak_vram_gb = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
        cfg_meta = {
            "algo": "symsapo",
            "norm_type": "ln",
            "actor_act": "silu",
            "critic_act": "silu",
            "actor_num_blocks": int(self.args.actor_blocks),
            "critic_num_blocks": int(self.args.critic_blocks),
            "actor_hidden": int(self.args.actor_hidden),
            "critic_hidden": int(self.args.critic_hidden),
            "actor_mean_scale": float(self.args.actor_mean_scale),
            "log_std_min": float(self.args.log_std_min),
            "log_std_max": float(self.args.log_std_max),
        }
        payload: dict[str, Any] = {
            "iter": int(it_num),
            "updates": int(self.critic_updates),
            "actor_updates": int(self.actor_updates),
            "env_steps": int(self.env_steps),
            "wall_s": float(train_wall_s),
            "train_wall_s": float(train_wall_s),
            "compile_s": float(compile_s),
            "peak_vram_gb": float(peak_vram_gb),
            "cfg": cfg_meta,
            "args": vars(self.args),
            "actor": self.actor_mod.state_dict(),
            "eval_actor": self.eval_actor_mod.state_dict() if self.eval_actor_mod is not None else None,
            "actor_obs_norm": self.actor_obs_norm.state_dict() if self.actor_obs_norm is not None else None,
            "log_temp": float(self.log_temp_t.item()),
        }
        if not compact:
            payload["critic"] = self.v_mod.state_dict()
            payload["critic_obs_norm"] = self.critic_obs_norm.state_dict() if self.critic_obs_norm is not None else None
        torch.save(payload, tmp)
        tmp.replace(p)
        return p

    def read_metrics(self) -> dict[str, float]:
        torch.cuda.synchronize()
        return {
            "rew_mean": float(self.rew_mean_out.item()),
            "term_rate": float(self.term_rate_out.item()),
            "v_loss": float(self.v_loss_out[0].item()),
            "v_mean": float(self.v_mean_out[0].item()),
            "entropy": float(self.ent_mean_out[0].item()),
            "alpha": float(self.alpha_t[0].item()),
            "phys_gnorm": float(self.phys_gnorm_out.item()),
            "phys_valid_frac": float(self.phys_valid_out.item()),
            "sc_cost": float(self.sc_cost_mean_out.item()) if self.sc_cost is not None else 0.0,
            "pods_mse": float(self.pods_mse_out.item()) if self.is_pods else 0.0,
        }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SAPO-Style Pure 1st-Order Max-Ent FOAC (or Same-Base PODS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="graph_overlap", choices=["eager", "graph", "graph_overlap"])
    ap.add_argument("--actor-update-mode", default="sapo", choices=["sapo", "pods"])
    ap.add_argument("--pods-delta-rad", type=float, default=0.04)
    ap.add_argument("--pods-delta-rad-end", type=float, default=0.02)
    ap.add_argument("--pods-steps", type=int, default=8)
    ap.add_argument("--pods-batch-size", type=int, default=4096)
    ap.add_argument("--pods-act-noise", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clips", nargs="+", default=["all"])

    # Physics & Task (100% identical to GSAC!)
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument("--g1-model", default=str(DEFAULT_BAKED_NABLA))
    ap.add_argument("--nablamimic-dir", default=str(DEFAULT_NABLA_DIR))
    ap.add_argument("--bones-pt", default=None, help="Path to compact fp16 BONES-SEED .pt library")
    ap.add_argument("--goal-steps", type=int, default=4)
    ap.add_argument("--action-range", type=float, default=2.0)
    ap.add_argument("--actor-mean-scale", type=float, default=0.25)
    ap.add_argument("--log-std-min", type=float, default=-5.0)
    ap.add_argument("--log-std-max", type=float, default=0.5)
    ap.add_argument("--std-bias-init", type=float, default=0.0)
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=True)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--term-penalty", type=float, nargs=3, default=[2.0, 0.08, 0.10])
    ap.add_argument("--no-term-penalty", action="store_true")
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--short-long-ep", dest="short_long_ep", action="store_true", default=True)
    ap.add_argument("--no-short-long-ep", dest="short_long_ep", action="store_false")
    ap.add_argument("--reset-sampling", default="deficit", choices=["uniform", "adaptive", "deficit", "failure_curriculum"])
    ap.add_argument("--def-share", type=float, default=0.75)
    ap.add_argument("--fail-reset", type=float, default=0.25)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--no-obs-noise", action="store_true")
    ap.add_argument("--no-reset-noise", action="store_true")

    # MimicNow-inspired SymSAPO-v2 Enhancements (all off/0.0 by default for 100% v1 reproducibility)
    ap.add_argument("--action-prior-rho", type=float, default=0.0, help="Velocity feedforward prior q_ref + rho*(kd/kp)*qd_ref")
    ap.add_argument("--clean-env-share", type=float, default=0.0, help="Fraction of envs with zero action/obs/reset noise & nominal DR")
    ap.add_argument("--sc-leg-weight", type=float, default=0.0, help="Differentiable LegClearance BPTT cost weight (e.g. 1.0)")
    ap.add_argument("--sc-leg-margin", type=float, default=0.05, help="LegClearance margin in meters (e.g. 0.05)")
    ap.add_argument("--sc-body-weight", type=float, default=0.0, help="Differentiable Body Admissibility BPTT cost weight (e.g. 0.1)")
    ap.add_argument("--sc-body-margin", type=float, default=0.01, help="Body Admissibility margin in meters (e.g. 0.01)")
    ap.add_argument("--sc-body-floor", type=float, default=0.01, help="Body Admissibility floor gap in meters (e.g. 0.01)")
    ap.add_argument("--sc-pinit-gap", type=float, default=0.0, help="P_init frame-0 leg separation gap in meters (e.g. 0.01)")
    ap.add_argument("--exam-every-s", type=float, default=0.0, help="G1CUDA full-129k real-physics exam cadence in seconds (e.g. 180)")
    ap.add_argument("--exam-start-s", type=float, default=120.0, help="First G1CUDA full-129k exam time in seconds")
    ap.add_argument("--exam-risk-thresh", type=float, default=0.60, help="Exam risk + body_peak/0.25 threshold for flagging clips")
    ap.add_argument("--exam-fall-boost", type=float, default=0.0, help="Direct sim_failures priority boost for actual real-physics exam falls")
    ap.add_argument("--exam-width", type=int, default=16384, help="Parallel worlds for G1CUDA full-library exam")
    ap.add_argument("--exam-segment", type=int, default=1000, help="Exam clip segmentation length (0 = full clips from frame 0)")
    ap.add_argument("--exam-runup", type=int, default=50, help="Exam segment runup frames when exam-segment > 0")
    ap.add_argument("--review-share", type=float, default=0.60, help="Failure review reset share (Beta-Thompson)")
    ap.add_argument("--reverse-share", type=float, default=0.20, help="Parallel reverse bisection reset share")
    ap.add_argument("--review-start-iters", type=int, default=40, help="Iters of base cluster resets before activating review")
    ap.add_argument("--review-capacity", type=int, default=1024, help="Thompson practice cache size")
    ap.add_argument("--review-levels", type=int, default=2, help="Review graduation levels")
    ap.add_argument("--review-recent", type=int, default=3, help="Number of recent exams unioned into ucb_flag")
    ap.add_argument("--reverse-max-lead", type=int, default=8, help="Max reverse bisection run-up bins")
    ap.add_argument("--reverse-top-k", type=int, default=512, help="Reverse bisection active target count")
    ap.add_argument("--use-carried-states", dest="use_carried_states", action="store_true", default=True)
    ap.add_argument("--no-carried-states", dest="use_carried_states", action="store_false")

    # Observability & Symmetry
    ap.add_argument("--actor-obs-mode", default="deployable", choices=["full", "deployable"])
    ap.add_argument("--obs-hist", type=int, default=5)
    ap.add_argument("--ori-mode", default="full6d", choices=["full6d", "tilt_only"])
    ap.add_argument("--use-mberr", dest="use_mberr", action="store_true", default=True)
    ap.add_argument("--no-use-mberr", dest="use_mberr", action="store_false")
    ap.add_argument("--obs-norm", dest="obs_norm", action="store_true", default=True)
    ap.add_argument("--no-obs-norm", dest="obs_norm", action="store_false")
    ap.add_argument("--obs-norm-eps", type=float, default=1e-2)
    ap.add_argument("--sym", dest="sym", action="store_true", default=True)
    ap.add_argument("--no-sym", dest="sym", action="store_false")

    # SAPO Rollout & Critic Hyperparams
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--v-updates", type=int, default=12)
    ap.add_argument("--v-batch-size", type=int, default=4096)
    ap.add_argument("--v-buf-iters", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--td-lambda", type=float, default=0.95)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--v-tau-start", type=float, default=None)
    ap.add_argument("--v-tau-ramp-steps", type=int, default=20000)
    ap.add_argument("--sob-clip", default="rms", choices=["median", "rms"])
    ap.add_argument("--sob-kappa", type=float, default=2.0)
    ap.add_argument("--v-bound", action="store_true", default=False, help="Clamp critic bootstrap & TD targets to [min_v, max_v]")
    ap.add_argument("--clip-end-boot", default="next", choices=["next", "pre"], help="Clip-end bootstrap mode")
    ap.add_argument("--actor-grad-clip", type=float, default=10.0)
    ap.add_argument("--critic-grad-clip", type=float, default=10.0)

    # Networks & Optimizer
    ap.add_argument("--actor-hidden", type=int, default=512)
    ap.add_argument("--critic-hidden", type=int, default=512)
    ap.add_argument("--actor-blocks", type=int, default=2)
    ap.add_argument("--critic-blocks", type=int, default=2)
    ap.add_argument("--num-atoms", type=int, default=32)
    ap.add_argument("--hlg-sigma-ratio", type=float, default=0.75)
    ap.add_argument("--zero-init-critic-head", action="store_true", default=True)
    ap.add_argument("--critic-min-v", type=float, default=-5.0)
    ap.add_argument("--critic-max-v", type=float, default=5.0)
    ap.add_argument("--opt", default="normuon", choices=["adam", "normuon"])
    ap.add_argument("--muon-lr-mult", type=float, default=1.0)
    ap.add_argument("--muon-steps", type=int, default=3)
    ap.add_argument("--lr-actor", type=float, default=5e-4)
    ap.add_argument("--lr-actor-end", type=float, default=3e-5)
    ap.add_argument("--lr-critic", type=float, default=5e-4)
    ap.add_argument("--lr-critic-end", type=float, default=3e-5)
    ap.add_argument("--lr-warmup-iters", type=int, default=0)
    ap.add_argument("--lr-decay-iters", type=int, default=10000)
    ap.add_argument("--temp-init", type=float, default=0.005)
    ap.add_argument("--target-sigma", type=float, default=0.15)
    ap.add_argument("--actor-ema-tau", type=float, default=0.005)
    ap.add_argument("--ema-tau-start", type=float, default=0.08)
    ap.add_argument("--ema-ramp-steps", type=int, default=3000)

    # Budget & 2-Stage Physics
    ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--max-wall-s", type=float, default=575.0)
    ap.add_argument("--max-wall-mins", type=float, default=None, help="Stop once pure train wall_s >= mins*60 (overrides --max-wall-s)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--ckpt-wall-mins", nargs="*", default=[], help="Wall-clock checkpoint times in minutes (comma or space separated)")
    ap.add_argument("--eval-wall-s", type=float, nargs="*", default=[])
    ap.add_argument("--eval-strict-5ms", action="store_true", default=False)
    ap.add_argument("--stage2-wall-s", type=float, default=0.0)
    ap.add_argument("--stage2-dt", type=float, default=0.005)
    ap.add_argument("--stage2-substeps", type=int, default=4)
    ap.add_argument("--stage2-max-iters", type=int, default=12)
    ap.add_argument("--stage2-horizon", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out).resolve()
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)

    tr = SAPOTrainer(args)
    cap_s = tr.warmup_and_capture()
    peak_vram_gb = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
    run_cfg: dict[str, Any] = {
        "args": vars(args),
        "actor_obs_dim": tr.task.actor_obs_dim,
        "critic_obs_dim": tr.task.critic_obs_dim,
        "action_dim": tr.task.action_dim,
        "n_clips": tr.task.n_clips,
        "n_frames": tr.task.n_frames,
        "capture_s": round(cap_s, 3),
        "compile_s": round(cap_s, 3),
        "peak_vram_gb": peak_vram_gb,
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")
    print(
        f"[SAPO-MaxEnt] mode={args.mode} obs={args.actor_obs_mode}/h{args.obs_hist}/{args.ori_mode} "
        f"aobs={tr.task.actor_obs_dim} cobs={tr.task.critic_obs_dim} mb={int(args.use_mberr)} sym={int(args.sym)} "
        f"opt={args.opt}(ns{args.muon_steps}) dt={args.g1_dt}x{args.g1_substeps} W={args.num_envs} H={args.horizon} "
        f"vU={args.v_updates}x{args.v_batch_size}(buf={args.v_buf_iters}) lrA={args.lr_actor} "
        f"clips={tr.task.n_clips} vbound={int(args.v_bound)} cend={args.clip_end_boot} "
        f"capture={cap_s:.2f}s peak_vram={peak_vram_gb:.2f}GB",
        flush=True,
    )

    log_f = (out_dir / "log.jsonl").open("a", buffering=1)
    max_wall_lim = float(args.max_wall_mins) * 60.0 if args.max_wall_mins is not None else args.max_wall_s
    wall_triggers = sorted(float(x) for x in args.eval_wall_s)
    next_trig_idx = 0
    ckpt_sched: list[tuple[float, str]] = [
        (m * 60.0, _fmt_wall_tag(m * 60.0, is_mins=True)) for m in _parse_float_list(args.ckpt_wall_mins)
    ]
    ckpt_sched.sort(key=lambda x: x[0])
    next_ck_idx = 0
    stage2_switched = False
    next_exam_s = float(args.exam_start_s) if float(args.exam_every_s) > 0.0 else float("inf")
    exam_round = 0
    train_wall_s = 0.0
    total_start = time.perf_counter()
    last_t = total_start
    last_it = 0
    final_it = 0

    for it in range(1, args.iters + 1):
        tr.step_iter()
        final_it = it
        if (it % 10 != 0) and (it != 1) and (it != args.iters):
            continue
        torch.cuda.synchronize()
        now = time.perf_counter()
        dt_blk = now - last_t
        train_wall_s += dt_blk
        ms_it = 1000.0 * dt_blk / max(it - last_it, 1)
        last_t = now
        last_it = it

        # Refresh Beta-Thompson review CDF & reverse-bisection targets outside CUDA graph (<0.5ms)
        if tr.failure_curr is not None:
            tr.failure_curr.refresh_caches(it)

        # Periodic G1CUDA Full-129k Real-Physics Exam (wall-clock HONESTLY counted inside train_wall_s!)
        if (
            tr.exam_runner is not None
            and tr.failure_curr is not None
            and train_wall_s >= next_exam_s
            and (max_wall_lim is None or (float(max_wall_lim) - train_wall_s) > 35.0)
        ):
            exam_round += 1
            ex = tr.exam_runner.run_exam(
                tr.actor_mod,
                tr.actor_obs_norm,
                carry_bank=tr.failure_curr.carry_bank,
            )
            ex_st = tr.failure_curr.observe_exam(
                ex["bin_peak"],
                ex["clip_risk"],
                ex["clip_body_peak"],
                ex["peak_frame"],
                risk_thresh=float(args.exam_risk_thresh),
                fall_boost=float(args.exam_fall_boost),
            )
            tr.failure_curr.refresh_caches(it)
            now_ex = time.perf_counter()
            ex_wall = now_ex - last_t
            train_wall_s += ex_wall  # Honest accounting: exam time is part of training budget!
            last_t = now_ex
            next_exam_s = train_wall_s + float(args.exam_every_s)
            print(
                f"[G1CUDA-EXAM #{exam_round:2d} @ wall={train_wall_s:6.1f}s ({ex['exam_s']:.1f}s)] "
                f"fail_risk={ex_st['n_fail_risk']} real_falls={ex_st['n_real_falls']} "
                f"cand_bins={ex_st['n_cand_bins']} rev_bins={ex_st['n_review_bins']} "
                f"grad={ex_st['n_graduated']}",
                flush=True,
            )

        if tr.is_pods:
            frac = min(max(float(it) / float(max(args.lr_decay_iters, 1)), 0.0), 1.0)
            c = 0.5 * (1.0 + math.cos(math.pi * frac))
            d_rad = float(args.pods_delta_rad_end) + (float(args.pods_delta_rad) - float(args.pods_delta_rad_end)) * c
            tr.pods_delta_act_t.fill_(d_rad / max(tr.action_range, 1e-6))

        if (not stage2_switched) and float(args.stage2_wall_s) > 0.0 and train_wall_s >= float(args.stage2_wall_s):
            stage2_switched = True
            recap_s = tr.switch_stage2_physics(
                args.stage2_dt, args.stage2_substeps, args.stage2_max_iters, new_horizon=int(args.stage2_horizon)
            )
            print(f"[SAPO-MaxEnt] Stage-2 physics switch @ wall={train_wall_s:.1f}s -> dt={args.stage2_dt}x{args.stage2_substeps}(it{args.stage2_max_iters}) H={tr.h} (recap={recap_s:.2f}s)", flush=True)
            last_t = time.perf_counter()

        hit_trig = (next_trig_idx < len(wall_triggers)) and (train_wall_s >= wall_triggers[next_trig_idx])
        hit_ck_wall = (next_ck_idx < len(ckpt_sched)) and (train_wall_s >= ckpt_sched[next_ck_idx][0])
        hit_max = (max_wall_lim is not None) and (train_wall_s >= float(max_wall_lim))
        do_eval = (tr.sim_eval is not None) and (hit_trig or hit_max or (it == args.iters))
        do_log = do_eval or hit_trig or hit_ck_wall or hit_max or (it % args.log_every == 0) or (it == 1) or (it == args.iters)

        if hit_trig:
            while next_trig_idx < len(wall_triggers) and train_wall_s >= wall_triggers[next_trig_idx]:
                next_trig_idx += 1

        if do_log:
            m = tr.read_metrics()
            peak_vram_gb = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
            rec: dict[str, Any] = {
                "iter": it,
                "updates": tr.critic_updates,
                "actor_updates": tr.actor_updates,
                "env_steps": tr.env_steps,
                "wall_s": round(train_wall_s, 2),
                "train_wall_s": round(train_wall_s, 2),
                "compile_s": round(cap_s, 3),
                "peak_vram_gb": peak_vram_gb,
                "total_wall_s": round(time.perf_counter() - total_start, 2),
                "ms_per_iter": round(ms_it, 2),
            }
            rec.update(m)
            if do_eval and tr.sim_eval is not None:
                t_ev0 = time.perf_counter()
                ev = evaluate_40_clips(tr.actor_mod, tr.task, tr.sim_eval, obs_norm=tr.actor_obs_norm)
                rec.update(ev)
                if tr.eval_actor_mod is not None:
                    ev_ema = evaluate_40_clips(tr.eval_actor_mod, tr.task, tr.sim_eval, obs_norm=tr.actor_obs_norm)
                    rec["eval_ema_return"] = ev_ema["eval_return"]
                    rec["eval_ema_alive"] = ev_ema["eval_alive"]
                    rec["eval_ema_failed"] = ev_ema["eval_failed"]
                    rec["eval_ema_jerr"] = ev_ema["eval_jerr"]
                    rec["eval_ema_terms"] = ev_ema["eval_terms"]
                last_t = time.perf_counter()
                rec["eval_wall_s"] = round(last_t - t_ev0, 2)
            log_f.write(json.dumps(rec) + "\n")
            msg = (
                f"[sapo] it={it:5d} aUpd={tr.actor_updates:5d} vUpd={tr.critic_updates:6d} steps={tr.env_steps/1e6:6.2f}M "
                f"wall={train_wall_s:6.1f}s ({ms_it:5.1f}ms/it) rew={rec['rew_mean']:.3f} v={rec['v_mean']:.3f} "
                f"a={rec['alpha']:.4f} vl={rec['v_loss']:.3f} |gPhys|={rec['phys_gnorm']:.3f} pv={rec['phys_valid_frac']:.2f} "
                f"sc={rec['sc_cost']:.3f} vram={peak_vram_gb:.2f}GB"
            )
            if "eval_return" in rec:
                msg += f" | EVAL ret={rec['eval_return']:.4f} al={rec['eval_alive']:.4f} j={rec['eval_jerr']:.4f}"
                if "eval_ema_return" in rec:
                    msg += f" (EMA ret={rec['eval_ema_return']:.4f} al={rec['eval_ema_alive']:.4f} j={rec['eval_ema_jerr']:.4f})"
            print(msg, flush=True)

        if hit_ck_wall:
            while next_ck_idx < len(ckpt_sched) and train_wall_s >= ckpt_sched[next_ck_idx][0]:
                tag_ck = ckpt_sched[next_ck_idx][1]
                tr.save_checkpoint(
                    out_dir / "ckpt" / f"{tag_ck}.pt",
                    it_num=it, train_wall_s=train_wall_s, compile_s=cap_s, compact=True,
                )
                print(f"[SAPO-MaxEnt] saved wall-clock ckpt {tag_ck}.pt @ wall={train_wall_s:.1f}s it={it}", flush=True)
                next_ck_idx += 1
            last_t = time.perf_counter()
        elif args.ckpt_every > 0 and (it % args.ckpt_every == 0):
            tr.save_checkpoint(
                out_dir / "ckpt" / f"it_{it:06d}.pt",
                it_num=it, train_wall_s=train_wall_s, compile_s=cap_s,
            )
            last_t = time.perf_counter()

        if hit_max:
            break

    torch.cuda.synchronize()
    tr.save_checkpoint(
        out_dir / "ckpt" / "final.pt",
        it_num=final_it, train_wall_s=train_wall_s, compile_s=cap_s,
    )
    run_cfg["train_wall_s"] = round(train_wall_s, 3)
    run_cfg["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")
    log_f.close()
    (out_dir / "DONE").write_text("done\n")


if __name__ == "__main__":
    main()
