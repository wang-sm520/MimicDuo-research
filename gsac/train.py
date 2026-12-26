#!/usr/bin/env python3
"""Unified FlashSAC & GSAC Training + 40-Clip LAFAN1 Evaluation on G1Cuda.

Runs BOTH:
  - Faithful UniLab 1.8.0 FlashSAC baseline (``--algo flashsac``)
  - GSAC: Gradient-Supervised Actor-Critic (``--algo gsac``)

on the exact same G1 40-clip LAFAN1 motion tracking task & G1Cuda physics engine as
NablaMimic/NablaPO for apples-to-apples comparisons.

Example:
  python -m gsac.train --algo flashsac --out runs/flashsac_g1 --num-envs 2048 --iters 5000
  python -m gsac.train --algo gsac --lambda-a 1.0 --sobolev-horizon 1 --out runs/gsac_h1 --num-envs 2048 --iters 5000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from g1cuda.sim import G1_NV, G1CudaSim

try:
    from g1cuda.task_ops import BM_TERM_NAMES, G1TaskEngine
except Exception:  # pragma: no cover
    G1TaskEngine = None  # type: ignore[assignment,misc]
    BM_TERM_NAMES = ()

from .algo import GSACConfig, GSACLearner
from .networks import (
    DEFAULT_BAKED_NABLA,
    DEFAULT_NABLA_DIR,
    DT,
    REW_TERMS,
    REW_W,
    FlashSACActor,
    G1TrackingTask,
)
from .replay import DirectPhysicalReplay

BIN_FRAMES = 50  # 1.0 s bins at 50 Hz (SuperMimic App. D.1)


# ---------------------------------------------------------------------------
# SuperMimic Adaptive 1s-Bin Reset Sampler (Zero-Sync GPU)
# ---------------------------------------------------------------------------


class ResetSampler:
    """SuperMimic adaptive 1s-bin or uniform reset frame sampler on GPU."""

    def __init__(
        self,
        task: G1TrackingTask,
        *,
        mode: str = "supermimic",
        uniform_over: str = "bins",
        gamma: float = 0.99,
        max_episode_steps: int = 500,
    ):
        assert mode in ("uniform", "supermimic", "adaptive"), mode
        assert uniform_over in ("frames", "bins"), uniform_over
        self.mode = mode
        self.uniform_over = uniform_over
        self.device = task.device
        self.n_frames = task.n_frames
        self.g_max = float(
            task.max_reward * (1.0 - gamma**max_episode_steps) / max(1.0 - gamma, 1e-6)
        )

        self.bins = torch.arange(self.n_frames, device=self.device, dtype=torch.long) // BIN_FRAMES
        self.n_bins = int(self.bins.max().item()) + 1
        self.valid = task.valid_frames.float()
        self.bin_count = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
        self.bin_count.scatter_add_(0, self.bins, self.valid)
        self.nonempty = self.bin_count > 0

        self.stat = torch.ones((self.n_bins,), device=self.device, dtype=torch.float32)
        self.fail_ema = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
        self.past = self.nonempty.float() / self.nonempty.float().sum().clamp_min(1.0)
        self._neg_inf = torch.tensor(-1e9, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _bin_weights(self) -> torch.Tensor:
        if self.mode == "adaptive":
            # Strictly bounded [0, 1] score & fail-rate hard mining (zero collapse!)
            s_clamped = self.stat.clamp(0.0, 1.0)
            logits = torch.where(self.nonempty, -5.0 * s_clamped + 4.0 * self.fail_ema.clamp(0.0, 1.0), self._neg_inf)
        else:
            logits = torch.where(self.nonempty, -25.0 * self.stat, self._neg_inf)
        w = torch.softmax(logits, dim=0)
        w = torch.where(self.nonempty, w, torch.zeros_like(w))
        return w / w.sum().clamp_min(1e-12)

    @torch.no_grad()
    def frame_probs(self) -> torch.Tensor:
        def _per_frame(w_bin: torch.Tensor) -> torch.Tensor:
            return torch.where(
                self.valid > 0,
                w_bin[self.bins] / self.bin_count[self.bins].clamp_min(1.0),
                torch.zeros_like(self.valid),
            )

        if self.uniform_over == "bins":
            uni_bin = self.nonempty.float() / self.nonempty.float().sum().clamp_min(1.0)
            uni = _per_frame(uni_bin)
        else:
            uni = self.valid / self.valid.sum().clamp_min(1.0)

        if self.mode == "uniform":
            return uni

        hard = _per_frame(self._bin_weights())
        hist = _per_frame(self.past / self.past.sum().clamp_min(1e-12))
        probs = 0.5 * uni + 0.4 * hard + 0.1 * hist
        return probs / probs.sum().clamp_min(1e-12)

    @torch.no_grad()
    def sample_frames(self, n: int) -> torch.Tensor:
        probs = self.frame_probs()
        return torch.multinomial(probs, num_samples=int(n), replacement=True)

    @torch.no_grad()
    def update(
        self,
        frames: torch.Tensor,
        norm_score: torch.Tensor,
        term_flags: torch.Tensor | None = None,
    ) -> None:
        if self.mode not in ("supermimic", "adaptive"):
            return
        b = self.bins[frames.long()]
        s = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
        c = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
        score_in = norm_score.float().clamp(0.0, 1.0) if self.mode == "adaptive" else norm_score.float()
        s.scatter_add_(0, b, score_in)
        c.scatter_add_(0, b, torch.ones_like(score_in, dtype=torch.float32))
        has = c > 0
        self.stat = torch.where(has, 0.9 * self.stat + 0.1 * (s / c.clamp_min(1.0)), self.stat)
        if term_flags is not None and self.mode == "adaptive":
            f = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
            f.scatter_add_(0, b, term_flags.float())
            self.fail_ema = torch.where(
                has, 0.95 * self.fail_ema + 0.05 * (f / c.clamp_min(1.0)), self.fail_ema
            )
        self.past = 0.995 * self.past + 0.005 * self._bin_weights()


# ---------------------------------------------------------------------------
# Vectorized GPU Collector (Zero-Sync Rollout + Physical Replay Recording)
# ---------------------------------------------------------------------------


class G1VectorCollector:
    """Vectorized G1Cuda rollout collector feeding ``DirectPhysicalReplay``.

    Automatically uses fused ``G1TaskEngine`` (``step_kin_notape`` + ``bm_obs_rew_notape``)
    when passed a ``G1TaskEngine``, or falls back cleanly to ``G1CudaSim``.
    """

    def __init__(
        self,
        num_envs: int,
        task: G1TrackingTask,
        sim: Any,
        reset_sampler: ResetSampler,
        *,
        dr: bool = True,
        obs_noise: bool = True,
        reset_noise: bool = True,
        term_penalty: tuple[float, float, float] | None = (2.0, 0.08, 0.10),
        max_episode_steps: int = 500,
    ):
        self.num_envs = int(num_envs)
        self.task = task
        self.sim = sim
        self.is_task_engine = hasattr(sim, "step_kin_notape") and hasattr(sim, "bm_obs_rew_notape")
        self.reset_sampler = reset_sampler
        self.dr = bool(dr)
        self.obs_noise = bool(obs_noise)
        self.reset_noise = bool(reset_noise)
        self.term_penalty = term_penalty
        self.max_episode_steps = int(max_episode_steps)
        self.device = task.device

        # Preallocated buffers
        self.action_buf = torch.zeros(
            (self.num_envs, task.action_dim), device=self.device, dtype=torch.float32
        )
        self.ws = torch.zeros((self.num_envs, G1_NV), device=self.device, dtype=torch.float32)
        self.last_done = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self.ep_disc_ret = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.ep_gamma = torch.ones((self.num_envs,), device=self.device, dtype=torch.float32)
        self.ep_start_frame = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)

        # Initialize all worlds
        self.reset_all()

    @torch.no_grad()
    def _obs_from_state(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        prev_a: torch.Tensor,
        frame: torch.Tensor,
        friction: torch.Tensor,
        enc_bias: torch.Tensor,
        com: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_task_engine:
            xp, xq, cv = self.sim.kin_fwd(q, v, com)
            _, _, _, prop, anc, rerr = self.sim.bm_obs_rew_notape(
                q,
                v,
                xp,
                xq,
                cv,
                prev_a,
                prev_a,
                enc_bias,
                self.task.ref_qpos_xyzw[frame],
                self.task.ref_qpos_xyzw[frame],
                self.task.action_base(frame),
                self.task.ref_body_pos[frame],
                self.task.ref_body_quat[frame],
                self.task.ref_body_lin[frame],
                self.task.ref_body_ang[frame],
                None,
            )
            return self.task.build_obs_from_bm_parts(
                prop, anc, rerr, frame, friction, enc_bias, com, add_obs_noise=self.obs_noise
            )
        self.sim.set_friction(friction)
        self.sim.set_torso_com_offset(com)
        kin = self.sim.kinematics(q, v)
        return self.task.compute_obs_diff(
            q,
            v,
            kin.xpos,
            kin.xquat_wxyz,
            prev_a,
            frame,
            friction,
            enc_bias,
            com,
            add_obs_noise=self.obs_noise,
        )

    @torch.no_grad()
    def reset_all(self) -> None:
        frames = self.reset_sampler.sample_frames(self.num_envs)
        st = self.task.sample_reset_states(frames, dr=self.dr, reset_noise=self.reset_noise)
        self.q = st["q"]
        self.v = st["v"]
        self.prev_a = st["prev_a"]
        self.frame = st["frame"]
        self.ep = st["ep"]
        self.is_fresh = st["is_fresh"]
        self.friction = st["friction"]
        self.enc_bias = st["enc_bias"]
        self.com = st["com"]

        self.ws.zero_()
        if not self.is_task_engine:
            self.sim.clear_warm_start()
        self.aobs, self.cobs = self._obs_from_state(
            self.q, self.v, self.prev_a, self.frame, self.friction, self.enc_bias, self.com
        )
        self.last_done.fill_(True)
        self.ep_disc_ret.zero_()
        self.ep_gamma.fill_(1.0)
        self.ep_start_frame.copy_(self.frame)

    @torch.no_grad()
    def step(
        self,
        actor: FlashSACActor,
        replay: DirectPhysicalReplay,
        learner: GSACLearner,
        *,
        random_actions: bool = False,
        use_amp: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Collect one vectorized transition across all ``num_envs`` worlds (zero host sync)."""
        q_pre = self.q
        v_pre = self.v
        ws_pre = self.ws if self.is_task_engine else self.sim._ws_v.clone()
        prev_a_pre = self.prev_a
        frame_pre = self.frame
        ep_pre = self.ep
        is_fresh_pre = self.is_fresh
        friction_pre = self.friction
        enc_bias_pre = self.enc_bias
        com_pre = self.com
        aobs_pre = self.aobs
        cobs_pre = self.cobs

        if random_actions:
            self.action_buf.uniform_(-1.0, 1.0)
        else:
            actor.explore_in_place(
                aobs_pre,
                self.action_buf,
                dones=self.last_done,
                deterministic=False,
                use_amp=use_amp,
            )

        action_tanh = self.action_buf.clone()
        a_nm = self.task.policy_to_nm_action(action_tanh)
        frame_next = torch.minimum(frame_pre + 1, self.task.ref_last[frame_pre])
        ep_next = ep_pre + 1
        is_fresh_next = torch.zeros_like(is_fresh_pre)

        if self.is_task_engine:
            base = self.task.action_base(frame_pre)
            ctrl = self.sim.ctrl_of(a_nm, base)
            q_next, v_next, ws_next, xp, xq, cv = self.sim.step_kin_notape(
                q_pre, v_pre, ws_pre, ctrl, friction_pre, com_pre
            )
            rew_cu, tp_cu, term_f, prop, anc, rerr = self.sim.bm_obs_rew_notape(
                q_next,
                v_next,
                xp,
                xq,
                cv,
                a_nm,
                prev_a_pre,
                enc_bias_pre,
                self.task.ref_qpos_xyzw[frame_next],
                self.task.ref_qpos_xyzw[frame_pre],
                base,
                self.task.ref_body_pos[frame_next],
                self.task.ref_body_quat[frame_next],
                self.task.ref_body_lin[frame_next],
                self.task.ref_body_ang[frame_next],
                is_fresh_pre,
            )
            next_aobs, next_cobs = self.task.build_obs_from_bm_parts(
                prop,
                anc,
                rerr,
                frame_next,
                friction_pre,
                enc_bias_pre,
                com_pre,
                add_obs_noise=self.obs_noise,
            )
            reward_raw = (rew_cu + tp_cu) if self.term_penalty is not None else rew_cu
            term = term_f > 0.5
        else:
            ctrl = self.task.ctrl_of(a_nm, frame_pre)
            self.sim._failed.zero_()
            self.sim.set_friction(friction_pre)
            self.sim.set_torso_com_offset(com_pre)
            q_next, v_next = self.sim.step(q_pre, v_pre, ctrl, clear_ws=False)
            ws_next = self.sim._ws_v
            kin_next = self.sim.kinematics(q_next, v_next)
            next_aobs, next_cobs = self.task.compute_obs_diff(
                q_next,
                v_next,
                kin_next.xpos,
                kin_next.xquat_wxyz,
                a_nm,
                frame_next,
                friction_pre,
                enc_bias_pre,
                com_pre,
                add_obs_noise=self.obs_noise,
            )
            reward_raw = self.task.compute_reward_diff(
                q_next,
                kin_next.xpos,
                kin_next.xquat_wxyz,
                kin_next.cvel,
                a_nm,
                prev_a_pre,
                frame_pre,
                frame_next,
                is_fresh_pre,
                term_penalty=self.term_penalty,
                return_terms=False,
            )
            assert isinstance(reward_raw, torch.Tensor)
            term, _, _ = self.task.compute_terminated(q_next, v_next, frame_next)
            term = term | self.sim.failed_mask

        reward = torch.where(torch.isfinite(reward_raw), reward_raw, torch.zeros_like(reward_raw))
        cend = self.task.clip_ended(frame_next)
        tout = ep_next >= self.max_episode_steps
        done = term | cend | tout
        trunc_boot = (cend | tout) & (~term)

        # Store pre-reset transition into GPU replay buffer
        replay.add(
            aobs=aobs_pre,
            cobs=cobs_pre,
            action=action_tanh,
            reward=reward,
            next_aobs=next_aobs,
            next_cobs=next_cobs,
            done=done,
            trunc_boot=trunc_boot,
            q_t=q_pre,
            v_t=v_pre,
            ws_t=ws_pre,
            prev_a_t=prev_a_pre,
            frame_t=frame_pre,
            ep_t=ep_pre,
            is_fresh_t=is_fresh_pre,
            friction_t=friction_pre,
            enc_bias_t=enc_bias_pre,
            com_t=com_pre,
        )

        learner.update_reward_stats(reward, done)

        # Update adaptive per-bin score & fail-rate EMA
        step_score = (reward / self.task.max_reward) * (~term).float()
        self.reset_sampler.update(frame_next, step_score, term_flags=term)

        # Branchless selective reset for done environments (zero host sync!)
        rst_frames = self.reset_sampler.sample_frames(self.num_envs)
        rst = self.task.sample_reset_states(rst_frames, dr=self.dr, reset_noise=self.reset_noise)

        d1 = done
        d2 = done.unsqueeze(-1)
        self.q = torch.where(d2, rst["q"], q_next)
        self.v = torch.where(d2, rst["v"], v_next)
        self.prev_a = torch.where(d2, rst["prev_a"], a_nm)
        self.frame = torch.where(d1, rst["frame"], frame_next)
        self.ep = torch.where(d1, rst["ep"], ep_next)
        self.is_fresh = torch.where(d1, rst["is_fresh"], is_fresh_next)
        self.friction = torch.where(d1, rst["friction"], friction_pre)
        self.enc_bias = torch.where(d2, rst["enc_bias"], enc_bias_pre)
        self.com = torch.where(d2, rst["com"], com_pre)

        if self.is_task_engine:
            self.ws = torch.where(d2, torch.zeros_like(ws_next), ws_next)
        else:
            self.sim._ws_v.copy_(torch.where(d2, torch.zeros_like(self.sim._ws_v), self.sim._ws_v))

        rst_aobs, rst_cobs = self._obs_from_state(
            self.q, self.v, self.prev_a, self.frame, self.friction, self.enc_bias, self.com
        )
        self.aobs = torch.where(d2, rst_aobs, next_aobs)
        self.cobs = torch.where(d2, rst_cobs, next_cobs)
        self.last_done.copy_(done)

        return {
            "rew_mean": (reward.mean() / self.task.max_reward).detach(),
            "term_rate": term.float().mean().detach(),
            "done_rate": done.float().mean().detach(),
        }


# ---------------------------------------------------------------------------
# 40-Clip Nominal LAFAN1 Evaluator (Exact NablaMimic / eval_policy.py Metrics)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_40_clips(
    actor: FlashSACActor,
    task: G1TrackingTask,
    sim_eval: Any,
    *,
    obs_norm: Any | None = None,
) -> dict[str, Any]:
    """Play all LAFAN1 clips once from frame 0 with deterministic mean action and zero DR."""
    t0 = time.perf_counter()
    dev = task.device
    n_clips = task.n_clips
    is_task_engine = hasattr(sim_eval, "step_kin_notape") and hasattr(sim_eval, "bm_obs_rew_notape")
    if is_task_engine:
        assert n_clips <= int(sim_eval.num_envs)
        term_names = BM_TERM_NAMES
    else:
        assert int(sim_eval.num_worlds) == n_clips
        term_names = REW_TERMS

    obs_hist = int(getattr(task, "obs_hist", 1))
    ori_mode = str(getattr(task, "ori_mode", "full6d"))

    starts = torch.as_tensor(task.starts_np, device=dev, dtype=torch.long)
    steps = int(task.lengths_np.max() - 1)

    st = task.sample_reset_states(starts, dr=False, reset_noise=False)
    q = st["q"]
    v = st["v"]
    ws = torch.zeros((n_clips, G1_NV), device=dev, dtype=torch.float32)
    prev_a = st["prev_a"]
    frame = st["frame"]
    is_fresh = st["is_fresh"]
    friction = st["friction"]  # exact 1.0 nominal!
    enc_bias = st["enc_bias"]
    com = st["com"]

    def _assemble_aobs(
        hist_buf: torch.Tensor, anc_t: torch.Tensor, rerr_t: torch.Tensor, q_t: torch.Tensor, fr_t: torch.Tensor
    ) -> torch.Tensor:
        g_ref = task.goal_ref(fr_t)
        h_flat = hist_buf.reshape(n_clips, obs_hist * 93)
        if task.actor_obs_mode == "deployable":
            ori6 = task.compute_tilt_ori6d(q_t, fr_t) if ori_mode == "tilt_only" else anc_t[:, 3:9]
            raw = torch.cat((h_flat, ori6, g_ref), dim=-1)
        else:
            raw = torch.cat((h_flat, anc_t, rerr_t, g_ref), dim=-1)
        return obs_norm.apply_fwd_copy(raw) if obs_norm is not None else raw

    if is_task_engine:
        xp, xq, cv = sim_eval.kin_fwd(q, v, None)
        _, _, _, prop, anc, rerr = sim_eval.bm_obs_rew_notape(
            q,
            v,
            xp,
            xq,
            cv,
            prev_a,
            prev_a,
            enc_bias,
            task.ref_qpos_xyzw[frame],
            task.ref_qpos_xyzw[frame],
            task.action_base(frame),
            task.ref_body_pos[frame],
            task.ref_body_quat[frame],
            task.ref_body_lin[frame],
            task.ref_body_ang[frame],
            None,
        )
        hist = prop.unsqueeze(1).expand(n_clips, obs_hist, 93).clone()
        aobs = _assemble_aobs(hist, anc, rerr, q, frame)
    else:
        sim_eval.clear_warm_start()
        sim_eval.set_friction(friction)
        sim_eval.set_torso_com_offset(None)
        kin = sim_eval.kinematics(q, v)
        aobs_1, _ = task.compute_obs_diff(
            q, v, kin.xpos, kin.xquat_wxyz, prev_a, frame, friction, enc_bias, com, add_obs_noise=False
        )
        hist = aobs_1[:, :93].unsqueeze(1).expand(n_clips, obs_hist, 93).clone()
        aobs = obs_norm.apply_fwd_copy(aobs_1) if obs_norm is not None else aobs_1

    action_buf = torch.empty((n_clips, task.action_dim), device=dev, dtype=torch.float32)
    alive = torch.ones((n_clips,), device=dev, dtype=torch.bool)
    fall_t = torch.full((n_clips,), -1, device=dev, dtype=torch.int32)
    cause = torch.zeros((n_clips,), device=dev, dtype=torch.int32)
    tsum = torch.zeros((n_clips, len(term_names)), device=dev, dtype=torch.float32)
    jabs = torch.zeros((n_clips, task.nu), device=dev, dtype=torch.float32)

    for t in range(steps):
        if not bool(alive.any().item()):
            break
        actor.explore_in_place(aobs, action_buf, deterministic=True, use_amp=False)
        a_nm = task.policy_to_nm_action(action_buf)
        frame_next = torch.minimum(frame + 1, task.ref_last[frame])

        if is_task_engine:
            base = task.action_base(frame)
            ctrl = sim_eval.ctrl_of(a_nm, base)
            q_next, v_next, ws, xp, xq, cv = sim_eval.step_kin_notape(
                q, v, ws, ctrl, friction, None
            )
            _, _, term_f, prop, anc, rerr, tv = sim_eval.bm_obs_rew_notape(
                q_next,
                v_next,
                xp,
                xq,
                cv,
                a_nm,
                prev_a,
                enc_bias,
                task.ref_qpos_xyzw[frame_next],
                task.ref_qpos_xyzw[frame],
                base,
                task.ref_body_pos[frame_next],
                task.ref_body_quat[frame_next],
                task.ref_body_lin[frame_next],
                task.ref_body_ang[frame_next],
                is_fresh,
                return_terms=True,
            )
            tv = torch.where(torch.isfinite(tv), tv, torch.zeros_like(tv))
            term_pt, dz, dg = task.compute_terminated(q_next, v_next, frame_next)
            term = (term_f > 0.5) | term_pt
            if obs_hist > 1:
                hist = torch.cat((hist[:, 1:, :], prop.unsqueeze(1)), dim=1)
            else:
                hist = prop.unsqueeze(1)
            aobs_next = _assemble_aobs(hist, anc, rerr, q_next, frame_next)
        else:
            ctrl = task.ctrl_of(a_nm, frame)
            sim_eval._failed.zero_()
            q_next, v_next = sim_eval.step(q, v, ctrl, clear_ws=False)
            kin_next = sim_eval.kinematics(q_next, v_next)
            _, terms = task.compute_reward_diff(
                q_next,
                kin_next.xpos,
                kin_next.xquat_wxyz,
                kin_next.cvel,
                a_nm,
                prev_a,
                frame,
                frame_next,
                is_fresh,
                term_penalty=None,  # Evaluation NEVER includes term_penalty!
                return_terms=True,
            )
            assert isinstance(terms, dict)
            tv = torch.stack([terms[nm] for nm in term_names], dim=-1)
            tv = torch.where(torch.isfinite(tv), tv, torch.zeros_like(tv))
            term, dz, dg = task.compute_terminated(q_next, v_next, frame_next)
            term = term | sim_eval.failed_mask
            aobs_next, _ = task.compute_obs_diff(
                q_next,
                v_next,
                kin_next.xpos,
                kin_next.xquat_wxyz,
                a_nm,
                frame_next,
                friction,
                enc_bias,
                com,
                add_obs_noise=False,
            )

        cend = task.clip_ended(frame_next)

        am = alive.unsqueeze(-1)
        tsum.add_(torch.where(am, tv, torch.zeros_like(tv)))
        dj = torch.abs(q_next[:, 7:] - task.ref_qpos[frame_next, 7:])
        dj = torch.where(torch.isfinite(dj), dj, torch.zeros_like(dj))
        jabs.add_(torch.where(am, dj, torch.zeros_like(dj)))

        newfall = alive & term
        fall_t = torch.where(newfall, torch.full_like(fall_t, t + 1), fall_t)
        c_code = (dz > task.term_height).to(torch.int32) * 1 + (dg > task.term_tilt).to(
            torch.int32
        ) * 2
        cause = torch.where(newfall, c_code, cause)
        alive = alive & (~term) & (~cend)

        q, v, prev_a, frame = q_next, v_next, a_nm, frame_next
        is_fresh = torch.zeros_like(is_fresh)
        aobs = aobs_next

    full_len = (task.lengths_np - 1).astype(np.float64)
    fall_t_np = fall_t.cpu().numpy()
    cause_np = cause.cpu().numpy()
    tsum_np = tsum.cpu().numpy().astype(np.float64)
    jabs_np = jabs.cpu().numpy().astype(np.float64)

    nal = np.where(fall_t_np > 0, fall_t_np, full_len)
    tmax = np.array([abs(REW_W[t]) * DT for t in term_names], dtype=np.float64)
    eval_return = float((tsum_np.sum(axis=1) / (full_len * task.max_reward)).mean())
    eval_alive = float((nal / full_len).mean())
    eval_failed = float((fall_t_np > 0).mean())
    eval_ret_alive = float(tsum_np.sum() / max(nal.sum(), 1.0) / task.max_reward)
    eval_jerr = float((jabs_np / np.maximum(nal, 1.0)[:, None]).mean())
    fall_counts = {
        c: int(((fall_t_np > 0) & (cause_np == v)).sum())
        for c, v in (("height", 1), ("tilt", 2), ("both", 3), ("nonfinite", 0))
    }
    term_frac = {
        nm: round(float(tsum_np[:, i].sum() / max(nal.sum(), 1.0) / tmax[i]), 4)
        for i, nm in enumerate(term_names)
    }
    return {
        "eval_return": round(eval_return, 4),
        "eval_alive": round(eval_alive, 4),
        "eval_failed": round(eval_failed, 4),
        "eval_ret_alive": round(eval_ret_alive, 4),
        "eval_jerr": round(eval_jerr, 4),
        "eval_falls": fall_counts,
        "eval_terms": term_frac,
        "eval_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# CLI & Main Training Loop
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train FlashSAC or GSAC on G1 40-clip LAFAN1 (G1Cuda)")
    ap.add_argument("--algo", default="gsac", choices=["flashsac", "gsac"])
    ap.add_argument("--out", required=True, help="Output run directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clips", nargs="+", default=["all"])

    # Physics & Task
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument("--g1-model", default=str(DEFAULT_BAKED_NABLA))
    ap.add_argument("--nablamimic-dir", default=str(DEFAULT_NABLA_DIR))
    ap.add_argument("--goal-steps", type=int, default=4)
    ap.add_argument("--action-range", type=float, default=2.0)
    ap.add_argument("--actor-mean-scale", type=float, default=0.25)
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=True)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--term-penalty", type=float, nargs=3, default=[2.0, 0.08, 0.10])
    ap.add_argument("--no-term-penalty", action="store_true")
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--reset-sampling", default="supermimic", choices=["supermimic", "uniform", "adaptive"])
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--no-obs-noise", action="store_true")
    ap.add_argument("--no-reset-noise", action="store_true")
    ap.add_argument("--actor-obs-mode", default="full", choices=["full", "deployable"])

    # Collection & Replay
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--updates-per-step", type=int, default=4)
    ap.add_argument("--replay-capacity", type=int, default=1_048_576)
    ap.add_argument("--warmup-collect", type=int, default=16, help="Initial collect steps before learning")
    ap.add_argument("--warmup-random", action="store_true")

    # Schedule & Budget
    ap.add_argument("--iters", type=int, default=5000, help="Collector iterations (each does updates_per_step updates)")
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--resume", default=None)

    # FlashSAC Network & Optimizer
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=1.5e-4)
    ap.add_argument("--lr-warmup-steps", type=int, default=0)
    ap.add_argument("--lr-decay-steps", type=int, default=140000)
    ap.add_argument("--actor-hidden", type=int, default=256)
    ap.add_argument("--critic-hidden", type=int, default=512)
    ap.add_argument("--actor-blocks", type=int, default=2)
    ap.add_argument("--critic-blocks", type=int, default=2)
    ap.add_argument("--norm-type", default="bn", choices=["bn", "ln", "rms"])
    ap.add_argument("--actor-act", default="auto", choices=["auto", "relu", "silu", "elu"])
    ap.add_argument("--critic-act", default="auto", choices=["auto", "relu", "silu", "elu"])
    ap.add_argument("--critic-type", default="c51", choices=["c51", "scalar"])
    ap.add_argument("--num-atoms", type=int, default=101)
    ap.add_argument("--critic-min-v", type=float, default=-5.0)
    ap.add_argument("--critic-max-v", type=float, default=5.0)
    ap.add_argument("--temp-init", type=float, default=0.01)
    ap.add_argument("--target-sigma", type=float, default=0.15)
    ap.add_argument("--policy-freq", type=int, default=1)
    ap.add_argument("--critic-grad-clip", type=float, default=-1.0, help="<0: 0 for flashsac, 10 for gsac")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-fused-task", action="store_true", help="Fallback to standalone G1CudaSim")

    # GSAC Sobolev Options
    ap.add_argument("--lambda-a", type=float, default=1.0)
    ap.add_argument("--sobolev-warmup", type=int, default=0)
    ap.add_argument("--sobolev-horizon", type=int, default=1)
    ap.add_argument("--sobolev-batch", type=int, default=512)
    ap.add_argument("--sobolev-freq", type=int, default=1)
    ap.add_argument("--sobolev-loss", default="huber_cos", choices=["mse", "huber", "huber_cos"])
    ap.add_argument("--sobolev-huber-delta", type=float, default=1.0)
    ap.add_argument("--sobolev-cos-weight", type=float, default=0.25)
    ap.add_argument("--grad-q-agg", default="mean", choices=["mean", "min"])
    ap.add_argument("--actor-q-agg", default="min", choices=["min", "mean"])
    ap.add_argument("--sobolev-action", default="replay", choices=["replay", "policy", "mix"])
    ap.add_argument("--sobolev-rel-norm", action="store_true")
    ap.add_argument("--actor-ema-tau", type=float, default=0.0)
    ap.add_argument("--sobolev-kappa", type=float, default=3.0)
    ap.add_argument("--sobolev-bn-train", action="store_true")
    ap.add_argument("--det-target-actor", action="store_true")
    return ap


def _to_float_dict(d: dict[str, torch.Tensor]) -> dict[str, float]:
    if not d:
        return {}
    keys = list(d.keys())
    vals = torch.stack([d[k].detach().float().reshape(()) for k in keys]).cpu().tolist()
    return {k: float(v) for k, v in zip(keys, vals, strict=True)}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device)
    out_dir = Path(args.out).resolve()
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)

    term_pen = None if args.no_term_penalty else tuple(float(x) for x in args.term_penalty)
    task = G1TrackingTask(
        device=device,
        nablamimic_dir=args.nablamimic_dir,
        clips=args.clips,
        goal_steps=args.goal_steps,
        residual_action=args.residual_action,
        action_range=args.action_range,
        term_penalty=term_pen,
        max_episode_steps=args.max_episode_steps,
        actor_obs_mode=args.actor_obs_mode,
    )

    sim_kwargs = dict(
        substeps=args.g1_substeps,
        dt=args.g1_dt,
        max_iterations=args.g1_max_iters,
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        device=device,
        model_path=args.g1_model,
    )
    use_sobolev = args.algo == "gsac" and args.lambda_a > 0.0
    use_fused_task = (G1TaskEngine is not None) and (not args.no_fused_task) and (device.type == "cuda")
    if use_fused_task:
        tp_w, tp_dz0, tp_dg0 = term_pen if term_pen is not None else (0.0, 0.08, 0.10)
        task_kw = dict(
            **sim_kwargs,
            residual_action=args.residual_action,
            action_rate_setpoint=True,
            tp_w=tp_w,
            tp_dz0=tp_dz0,
            tp_dtilt0=tp_dg0,
        )
        sim_collect: Any = G1TaskEngine(args.num_envs, max_horizon=0, **task_kw)
        sim_eval: Any = G1TaskEngine(task.n_clips, max_horizon=0, **task_kw)
        sim_sob: Any = (
            G1TaskEngine(args.sobolev_batch, max_horizon=max(args.sobolev_horizon, 1), **task_kw)
            if use_sobolev
            else None
        )
        if sim_sob is not None:
            sim_sob.warmup()
    else:
        sim_collect = G1CudaSim(args.num_envs, **sim_kwargs)
        sim_eval = G1CudaSim(task.n_clips, **sim_kwargs)
        sim_sob = G1CudaSim(args.sobolev_batch, **sim_kwargs) if use_sobolev else None

    critic_clip = (
        (10.0 if use_sobolev else 0.0) if args.critic_grad_clip < 0.0 else float(args.critic_grad_clip)
    )
    cfg = GSACConfig(
        algo=args.algo,
        gamma=args.gamma,
        tau=args.tau,
        lr_init=args.lr,
        lr_peak=args.lr,
        lr_end=args.lr_end,
        lr_warmup_steps=args.lr_warmup_steps,
        lr_decay_steps=args.lr_decay_steps,
        actor_hidden=args.actor_hidden,
        critic_hidden=args.critic_hidden,
        actor_num_blocks=args.actor_blocks,
        critic_num_blocks=args.critic_blocks,
        actor_mean_scale=args.actor_mean_scale,
        num_atoms=args.num_atoms,
        critic_min_v=args.critic_min_v,
        critic_max_v=args.critic_max_v,
        critic_type=args.critic_type,
        norm_type=args.norm_type,
        actor_act=args.actor_act,
        critic_act=args.critic_act,
        temp_initial_value=args.temp_init,
        temp_target_sigma=args.target_sigma,
        policy_frequency=args.policy_freq,
        use_amp=not args.no_amp,
        use_compile=args.compile,
        critic_grad_clip=critic_clip,
        lambda_a=args.lambda_a,
        sobolev_warmup_updates=args.sobolev_warmup,
        sobolev_horizon=args.sobolev_horizon,
        sobolev_freq=args.sobolev_freq,
        sobolev_batch=args.sobolev_batch,
        sobolev_loss=args.sobolev_loss,
        sobolev_huber_delta=args.sobolev_huber_delta,
        sobolev_cos_weight=args.sobolev_cos_weight,
        grad_q_agg=args.grad_q_agg,
        actor_q_agg=args.actor_q_agg,
        sobolev_action=args.sobolev_action,
        sobolev_rel_norm=args.sobolev_rel_norm,
        actor_ema_tau=args.actor_ema_tau,
        sobolev_kappa=args.sobolev_kappa,
        sobolev_bn_train=args.sobolev_bn_train,
        deterministic_target_actor=args.det_target_actor,
    )

    learner = GSACLearner(
        aobs_dim=task.actor_obs_dim,
        cobs_dim=task.critic_obs_dim,
        action_dim=task.action_dim,
        cfg=cfg,
        device=device,
    )
    learner.actor.seed_exploration(args.seed)
    learner.actor.prepare_exploration_state(args.num_envs, device=device)

    replay = DirectPhysicalReplay(
        capacity=args.replay_capacity,
        aobs_dim=task.actor_obs_dim,
        cobs_dim=task.critic_obs_dim,
        action_dim=task.action_dim,
        store_phys=use_sobolev,
        device=device,
    )

    reset_sampler = ResetSampler(
        task,
        mode=args.reset_sampling,
        gamma=args.gamma,
        max_episode_steps=args.max_episode_steps,
    )
    collector = G1VectorCollector(
        num_envs=args.num_envs,
        task=task,
        sim=sim_collect,
        reset_sampler=reset_sampler,
        dr=not args.no_dr,
        obs_noise=not args.no_obs_noise,
        reset_noise=not args.no_reset_noise,
        term_penalty=term_pen,
        max_episode_steps=args.max_episode_steps,
    )

    start_it = 0
    env_steps = 0
    wall0 = 0.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        learner.load_state_dict(ck["learner"])
        start_it = int(ck.get("iter", 0))
        env_steps = int(ck.get("env_steps", 0))
        wall0 = float(ck.get("wall_s", 0.0))
        print(f"[{args.algo}] Resumed from {args.resume} at iter={start_it}", flush=True)

    run_cfg = {
        "args": vars(args),
        "actor_obs_dim": task.actor_obs_dim,
        "critic_obs_dim": task.critic_obs_dim,
        "action_dim": task.action_dim,
        "n_clips": task.n_clips,
        "n_frames": task.n_frames,
        "replay_mb": round(replay.memory_bytes() / (1024.0 * 1024.0), 1),
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2))
    print(
        f"[{args.algo.upper()}] clips={task.n_clips} frames={task.n_frames} "
        f"aobs={task.actor_obs_dim} cobs={task.critic_obs_dim} "
        f"envs={args.num_envs} B={args.batch_size} ups={args.updates_per_step} "
        f"lambda_a={cfg.resolved_lambda_a()} H_sob={args.sobolev_horizon} B_sob={args.sobolev_batch} "
        f"act={cfg.resolved_actor_act()}/{cfg.resolved_critic_act()} norm={args.norm_type} "
        f"replay={run_cfg['replay_mb']}MB",
        flush=True,
    )

    # Warmup replay fill
    for _ in range(max(int(args.warmup_collect), 1)):
        collector.step(
            learner.actor,
            replay,
            learner,
            random_actions=args.warmup_random,
            use_amp=cfg.use_amp,
        )
        env_steps += args.num_envs

    log_f = open(out_dir / "log.jsonl", "a", buffering=1)
    t_start = time.perf_counter()

    def _save_ckpt(it_num: int, wall_s: float) -> None:
        p = out_dir / "ckpt" / f"it_{it_num:06d}.pt"
        torch.save(
            {
                "iter": it_num,
                "updates": learner.total_updates,
                "env_steps": env_steps,
                "wall_s": wall_s,
                "learner": learner.state_dict(),
                "args": vars(args),
            },
            p,
        )

    last_metrics: dict[str, torch.Tensor] = {}
    last_col: dict[str, torch.Tensor] = {}

    for it in range(start_it + 1, args.iters + 1):
        last_col = collector.step(
            learner.actor,
            replay,
            learner,
            random_actions=False,
            use_amp=cfg.use_amp,
        )
        env_steps += args.num_envs

        for _ in range(args.updates_per_step):
            batch = replay.sample(args.batch_size, include_phys=False)
            sob_batch = (
                replay.sample(args.sobolev_batch, include_phys=True)
                if (
                    use_sobolev
                    and (learner.critic_updates % max(int(args.sobolev_freq), 1) == 0)
                )
                else None
            )
            last_metrics = learner.update_step(
                batch,
                sob_batch=sob_batch,
                sim_sob=sim_sob,
                task=task,
                term_penalty=term_pen,
                max_episode_steps=args.max_episode_steps,
            )

        wall_s = wall0 + (time.perf_counter() - t_start)
        do_log = (it % args.log_every == 0) or (it == 1) or (it == args.iters)
        do_eval = (args.eval_every > 0) and ((it % args.eval_every == 0) or (it == args.iters))
        do_ckpt = (args.ckpt_every > 0) and ((it % args.ckpt_every == 0) or (it == args.iters))
        hit_hours = (args.hours is not None) and (wall_s >= args.hours * 3600.0)

        if do_log or do_eval or hit_hours:
            rec: dict[str, Any] = {
                "iter": it,
                "updates": learner.total_updates,
                "env_steps": env_steps,
                "wall_s": round(wall_s, 2),
                "replay_size": replay.host_size,
            }
            rec.update(_to_float_dict(last_col))
            rec.update(_to_float_dict(last_metrics))
            if do_eval or hit_hours:
                ev = evaluate_40_clips(learner.actor, task, sim_eval)
                rec.update(ev)
                if learner.eval_actor is not None:
                    ev_ema = evaluate_40_clips(learner.eval_actor, task, sim_eval)
                    rec["eval_ema_return"] = ev_ema["eval_return"]
                    rec["eval_ema_alive"] = ev_ema["eval_alive"]
                    rec["eval_ema_failed"] = ev_ema["eval_failed"]
                    rec["eval_ema_jerr"] = ev_ema["eval_jerr"]
            log_f.write(json.dumps(rec) + "\n")
            msg = (
                f"[{args.algo}] it={it:5d} upd={learner.total_updates:6d} "
                f"steps={env_steps/1e6:6.2f}M wall={wall_s:6.1f}s "
                f"rew={rec.get('rew_mean', 0.0):.3f} term={rec.get('term_rate', 0.0):.4f} "
                f"q={rec.get('q_mean', 0.0):.3f} alpha={rec.get('alpha', 0.0):.4f} "
                f"c_loss={rec.get('critic_loss', 0.0):.3f}"
            )
            if "sobolev_cos_sim" in rec:
                msg += (
                    f" sob={rec.get('sobolev_loss', 0.0):.4f} "
                    f"cos={rec.get('sobolev_cos_sim', 0.0):.3f} "
                    f"|gP|={rec.get('sobolev_grad_norm_pred', 0.0):.3f} "
                    f"|gT|={rec.get('sobolev_grad_norm_targ', 0.0):.3f} "
                    f"clip={rec.get('sobolev_clip_frac', 0.0):.2f}"
                )
            if "eval_return" in rec:
                msg += (
                    f" | EVAL ret={rec['eval_return']:.4f} alive={rec['eval_alive']:.4f} "
                    f"fail={rec['eval_failed']:.3f} jerr={rec['eval_jerr']:.4f}"
                )
                if "eval_ema_return" in rec:
                    msg += f" (EMA ret={rec['eval_ema_return']:.4f} alive={rec['eval_ema_alive']:.4f})"
            print(msg, flush=True)

        if do_ckpt or hit_hours:
            _save_ckpt(it, wall_s)

        if hit_hours:
            break

    log_f.close()
    (out_dir / "DONE").write_text("done\n")


if __name__ == "__main__":
    main()
