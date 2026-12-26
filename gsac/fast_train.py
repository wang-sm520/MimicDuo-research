#!/usr/bin/env python3
"""GSAC V4 Roofline: Strictly-Deployable, Full-Graph, Dual-Stream Trainer.

Combines ALL hardware-roofline acceleration methods with proven algorithmic levers from
FlashMimic, Uni-SuperMimic (excluding joint attention), and xmimic-v4:
  1. 100% Strictly Deployable Multi-Frame Actor (--actor-obs-mode deployable --obs-hist 10):
       - H_obs frames of noisy deployable proprio(93) + anchor_ori(6) (or IMU tilt_only) + g_ref
       - ZERO anchor_pos, ZERO root_err, ZERO DR params in Actor!
       - Compact 2D GPU ring buffer (HistRingReplay) with fused Triton on-the-fly history gather
       - Exact differentiable BPTT through H_obs-frame sliding history in FastSobolevEngine
  2. Rich Privileged Multi-Body Tracking Error Critic (--use-mberr, FlashMimic + xmimic-v4):
       - 239D 14-body heading-local pos/ori6d/linvel/angvel + 29-joint tracking errors emitted
         directly from fused CUDA step_kin_bm_indexed_v4_fwd/bwd with exact analytical VJP
       - Device-side zero-sync mirror-pooled FastRunningNorm (eps=1e-2) on Actor & Critic obs
  3. Exact Sagittal Mirror Symmetry (--sym, xmimic-v4):
       - RMSNorm embedder + half-swap hidden ties + signed mean / unsigned std / invariant critic
       - Single-launch in-place Triton gradient projector (< 0.01 ms)
  4. 32-Atom HL-Gauss Distributional Critic + Zero-Init Head (--critic-dist hlg --num-atoms 32)
  5. Polar-3 NorMuon Optimizer with 75%-FLOP Block-Circulant Symmetric NS (--opt normuon)
  6. Annealing Policy EMA + Deficit/Failure-Lead Clip-Equalized Reset Curriculum +
     Short/Long Mixed Episodes + O(B) RMS Cotangent Clipping + Optional Fading Dense Tracking Aid
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_NUM_BODIES,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
)

from .algo import GSACConfig, resolve_target_entropy
from .bones_sampler import ScalableBonesSampler
from .fast_kernels import FastRunningNorm
from .fast_nets import FastActor, FastDoubleCritic
from .fast_rollout_collect import FastRolloutCollector
from .fast_sobolev import FastSobolevEngine, dense_track_bonus_fwd, pack_gsac_obs_bf16
from .hist_replay import HistRingReplay
from .layers import RewardNormalizer
from .networks import (
    DEFAULT_BAKED_NABLA,
    DEFAULT_NABLA_DIR,
    FlashSACActor,
    FlashSACDoubleCritic,
    G1TrackingTask,
)
from .sym import build_aobs_map, build_cobs_map
from .train import BIN_FRAMES, evaluate_40_clips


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


# ============================================================================
# 1-Scalar Device-Side Adam for SAC Temperature (100% CUDA-Graph-Safe!)
# ============================================================================


@triton.jit
def _temp_adam_step_kernel(
    LOG_TEMP_ptr,  # [1] FP32
    ALPHA_ptr,     # [1] FP32 out (= exp(log_temp))
    ENT_ptr,       # [1] FP32 (current mean entropy)
    M_ptr,         # [1] FP32
    V_ptr,         # [1] FP32
    STEP_ptr,      # [1] int32
    target_entropy,
    lr_init,
    lr_peak,
    lr_end,
    warmup_steps,
    decay_steps,
):
    step_i = tl.load(STEP_ptr)
    t = (step_i + 1).to(tl.float32)

    if warmup_steps > 0 and step_i < warmup_steps:
        frac = t / warmup_steps
        lr = lr_init + (lr_peak - lr_init) * frac
    elif decay_steps <= warmup_steps:
        lr = lr_peak
    else:
        prog = (step_i - warmup_steps).to(tl.float32) / (decay_steps - warmup_steps)
        prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
        lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))

    lt = tl.load(LOG_TEMP_ptr)
    alpha = tl.exp(lt)
    ent = tl.load(ENT_ptr)
    g = alpha * (ent - target_entropy)

    is_fin = (g == g) & (tl.abs(g) < 1e30)
    g_s = tl.where(is_fin, g, 0.0)
    m_old = tl.load(M_ptr)
    v_old = tl.load(V_ptr)
    m = tl.where(is_fin, 0.9 * m_old + 0.1 * g_s, m_old)
    v = tl.where(is_fin, 0.999 * v_old + 0.001 * g_s * g_s, v_old)
    bc1 = 1.0 - tl.extra.cuda.libdevice.pow(0.9, t)
    bc2 = 1.0 - tl.extra.cuda.libdevice.pow(0.999, t)
    lt_new = lt - (lr / bc1) * m / (tl.sqrt(v) * tl.rsqrt(bc2) + 1e-8)
    lt_new = tl.minimum(tl.maximum(lt_new, -12.0), 4.0)
    lt_out = tl.where(is_fin, lt_new, lt)
    tl.store(M_ptr, m)
    tl.store(V_ptr, v)
    tl.store(LOG_TEMP_ptr, lt_out)
    tl.store(ALPHA_ptr, tl.exp(lt_out))
    tl.store(STEP_ptr, step_i + 1)


# ============================================================================
# Fast Zero-Sync ResetSampler (uniform / adaptive / xmimic-v4 deficit+fail-lead)
# ============================================================================


class FastResetSampler:
    """100% in-place, zero-sync, CUDA-Graph-safe 1s-bin reset curriculum sampler."""

    def __init__(
        self,
        task: G1TrackingTask,
        num_envs: int,
        *,
        mode: str = "adaptive",
        def_share: float = 0.75,
        fail_reset: float = 0.25,
        fail_lead_frames: int = 50,
    ):
        assert mode in ("uniform", "adaptive", "deficit"), mode
        self.mode = mode
        self.num_envs = int(num_envs)
        self.def_share = float(def_share)
        self.fail_reset = float(fail_reset)
        self.fail_lead_frames = int(fail_lead_frames)
        self.device = task.device
        self.n_frames = int(task.n_frames)
        self.bins = torch.arange(self.n_frames, device=self.device, dtype=torch.long) // BIN_FRAMES
        self.n_bins = int(self.bins.max().item()) + 1

        valid = task.valid_frames
        self.bin_count = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
        self.bin_count.scatter_add_(0, self.bins, valid.float())
        self.nonempty = self.bin_count > 0
        self.uni_bin = (self.nonempty.float() / self.nonempty.float().sum().clamp_min(1.0)).contiguous()

        # Precompute per-frame clip_start and per-bin clip-equalized weights (xmimic-v4!)
        clip_start_np = np.zeros((self.n_frames,), dtype=np.int32)
        clip_of_frame_np = np.zeros((self.n_frames,), dtype=np.int32)
        for c_i, (s_i, l_i) in enumerate(zip(task.starts_np, task.lengths_np, strict=True)):
            clip_start_np[s_i : s_i + l_i] = int(s_i)
            clip_of_frame_np[s_i : s_i + l_i] = c_i
        self.clip_start_of_frame = torch.as_tensor(clip_start_np, dtype=torch.int32, device=self.device)

        bin_table = torch.zeros((self.n_bins, BIN_FRAMES), dtype=torch.int32, device=self.device)
        bin_valid_cnt = torch.ones((self.n_bins,), dtype=torch.int32, device=self.device)
        valid_np = valid.cpu().numpy()
        bins_np = self.bins.cpu().numpy()
        table_np = np.zeros((self.n_bins, BIN_FRAMES), dtype=np.int32)
        cnt_np = np.ones((self.n_bins,), dtype=np.int32)
        clip_of_bin_np = np.full((self.n_bins,), -1, dtype=np.int32)
        per_bin: list[list[int]] = [[] for _ in range(self.n_bins)]
        for f_idx in range(self.n_frames):
            if valid_np[f_idx]:
                b_i = int(bins_np[f_idx])
                per_bin[b_i].append(f_idx)
                if clip_of_bin_np[b_i] < 0:
                    clip_of_bin_np[b_i] = clip_of_frame_np[f_idx]
        bins_per_clip = np.zeros((task.n_clips,), dtype=np.float32)
        for b_idx, flist in enumerate(per_bin):
            if flist:
                cnt_np[b_idx] = len(flist)
                bins_per_clip[clip_of_bin_np[b_idx]] += 1.0
                for j, fv in enumerate(flist[:BIN_FRAMES]):
                    table_np[b_idx, j] = fv
        clip_eq_np = np.zeros((self.n_bins,), dtype=np.float32)
        for b_idx in range(self.n_bins):
            c_i = clip_of_bin_np[b_idx]
            if c_i >= 0 and bins_per_clip[c_i] > 0:
                clip_eq_np[b_idx] = 1.0 / bins_per_clip[c_i]
        clip_eq_np = clip_eq_np / max(clip_eq_np.sum(), 1e-12)
        self.clip_eq_bin = torch.as_tensor(clip_eq_np, dtype=torch.float32, device=self.device)

        bin_table.copy_(torch.from_numpy(table_np))
        bin_valid_cnt.copy_(torch.from_numpy(cnt_np))
        self.bin_table = bin_table
        self.bin_valid_cnt = bin_valid_cnt

        # Fixed-address state tensors (updated strictly IN-PLACE!)
        self.stat = torch.ones((self.n_bins,), device=self.device, dtype=torch.float32)
        self.fail_ema = torch.zeros((self.n_bins,), device=self.device, dtype=torch.float32)
        self.past = self.uni_bin.clone()
        self.fail_ring = torch.full(
            (self.num_envs,), int(table_np[0, 0]), dtype=torch.int32, device=self.device
        )
        self.fail_valid = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._neg_inf = torch.tensor(-1e9, device=self.device, dtype=torch.float32)
        self._cdf_buf = torch.empty((self.n_bins,), device=self.device, dtype=torch.float32)
        self._s_buf = torch.empty((self.n_bins,), device=self.device, dtype=torch.float32)
        self._c_buf = torch.empty((self.n_bins,), device=self.device, dtype=torch.float32)
        self._f_buf = torch.empty((self.n_bins,), device=self.device, dtype=torch.float32)
        self._nonempty_cnt = self.nonempty.float().sum().clamp_min(1.0)
        self._one_buf_cache: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def _compute_bin_weights_adaptive(self) -> torch.Tensor:
        s_c = self.stat.clamp(0.0, 1.0)
        logits = torch.where(
            self.nonempty, -5.0 * s_c + 4.0 * self.fail_ema.clamp(0.0, 1.0), self._neg_inf
        )
        w = torch.softmax(logits, dim=0)
        w = torch.where(self.nonempty, w, torch.zeros_like(w))
        return w / w.sum().clamp_min(1e-12)

    @torch.no_grad()
    def _compute_bin_weights_deficit(self) -> torch.Tensor:
        # xmimic-v4 standardized deficit + effort-squared rehearsal + clip equalization
        raw_def = (1.0 - self.stat.clamp(0.0, 1.0)) + 0.5 * self.fail_ema.clamp(0.0, 1.0)
        ne_f = self.nonempty.float()
        mu = (raw_def * ne_f).sum() / self._nonempty_cnt
        diff = torch.where(self.nonempty, raw_def - mu, torch.zeros_like(raw_def))
        std = torch.sqrt((diff * diff).sum() / self._nonempty_cnt + 1e-8)
        z = diff / (std + 1e-4)
        soft = torch.sigmoid(2.0 * z)
        w = torch.where(self.nonempty, (soft * soft) * self.clip_eq_bin, torch.zeros_like(raw_def))
        return w / w.sum().clamp_min(1e-12)

    @torch.no_grad()
    def sample_frames_into(self, out_frames_i32: torch.Tensor) -> torch.Tensor:
        n = int(out_frames_i32.shape[0])
        if self.mode == "uniform":
            probs = self.uni_bin
        elif self.mode == "adaptive":
            hard = self._compute_bin_weights_adaptive()
            hist = self.past / self.past.sum().clamp_min(1e-12)
            probs = 0.5 * self.uni_bin + 0.4 * hard + 0.1 * hist
            probs = probs / probs.sum().clamp_min(1e-12)
        else:
            p_def = self._compute_bin_weights_deficit()
            probs = (1.0 - self.def_share) * self.clip_eq_bin + self.def_share * p_def
            probs = probs / probs.sum().clamp_min(1e-12)

        torch.cumsum(probs, dim=0, out=self._cdf_buf)
        self._cdf_buf[-1].fill_(1.0)
        u = torch.rand((n,), device=self.device, dtype=torch.float32)
        b_idx = torch.searchsorted(self._cdf_buf, u).clamp(0, self.n_bins - 1)
        cnt = self.bin_valid_cnt[b_idx].float()
        off = torch.floor(torch.rand((n,), device=self.device, dtype=torch.float32) * cnt).long()
        off = torch.minimum(off, (self.bin_valid_cnt[b_idx] - 1).long())
        sampled = self.bin_table[b_idx, off]

        if self.mode == "deficit" and self.fail_reset > 0.0:
            r_idx = torch.floor(
                torch.rand((n,), device=self.device, dtype=torch.float32) * float(self.num_envs)
            ).long().clamp(0, self.num_envs - 1)
            f_fail = self.fail_ring[r_idx]
            ok_fail = self.fail_valid[r_idx]
            use_fail = (torch.rand((n,), device=self.device, dtype=torch.float32) < self.fail_reset) & ok_fail
            torch.where(use_fail, f_fail, sampled, out=out_frames_i32)
        else:
            out_frames_i32.copy_(sampled)
        return out_frames_i32

    @torch.no_grad()
    def update(self, frames_i32: torch.Tensor, norm_score: torch.Tensor, term_flags: torch.Tensor) -> None:
        if self.mode == "uniform":
            return
        n = int(frames_i32.shape[0])
        ones = self._one_buf_cache.get(n)
        if ones is None:
            ones = torch.ones((n,), device=self.device, dtype=torch.float32)
            self._one_buf_cache[n] = ones
        f_l = frames_i32.long()
        b = self.bins[f_l]
        self._s_buf.zero_()
        self._c_buf.zero_()
        self._f_buf.zero_()
        self._s_buf.scatter_add_(0, b, norm_score.float().clamp(0.0, 1.0))
        self._c_buf.scatter_add_(0, b, ones)
        self._f_buf.scatter_add_(0, b, term_flags.float())
        has = self._c_buf > 0
        inv_c = 1.0 / self._c_buf.clamp_min(1.0)
        self.stat.copy_(torch.where(has, 0.9 * self.stat + 0.1 * (self._s_buf * inv_c), self.stat))
        self.fail_ema.copy_(
            torch.where(has, 0.95 * self.fail_ema + 0.05 * (self._f_buf * inv_c), self.fail_ema)
        )
        if self.mode == "adaptive":
            w = self._compute_bin_weights_adaptive()
            self.past.mul_(0.995).add_(w, alpha=0.005)
        elif self.mode == "deficit" and n == self.num_envs:
            lead_f = torch.maximum(
                self.clip_start_of_frame[f_l], frames_i32 - self.fail_lead_frames
            )
            torch.where(term_flags, lead_f, self.fail_ring, out=self.fail_ring)
            self.fail_valid.logical_or_(term_flags)


# ============================================================================
# FastCollector: Direct Fused CUDA step_kin_bm_indexed_v4_fwd + HistRingReplay
# ============================================================================


class FastCollector:
    """100% in-place, zero-sync, CUDA-Graph-safe collector for GSAC V3 & V4."""

    def __init__(
        self,
        num_envs: int,
        task: G1TrackingTask,
        sim: G1TaskEngine,
        fast_actor: FastActor,
        sampler: FastResetSampler,
        replay: HistRingReplay,
        reward_normalizer: RewardNormalizer | None,
        *,
        actor_obs_norm: FastRunningNorm | None = None,
        critic_obs_norm: FastRunningNorm | None = None,
        dr: bool = True,
        obs_noise: bool = True,
        reset_noise: bool = True,
        with_term_penalty: bool = True,
        max_episode_steps: int = 500,
        short_long_ep: bool = False,
        dense_w_t: torch.Tensor | None = None,
        clip_end_boot: str = "next",
    ):
        self.w = int(num_envs)
        self.task = task
        self.sim = sim
        self.fast_actor = fast_actor
        self.sampler = sampler
        self.replay = replay
        self.reward_normalizer = reward_normalizer
        self.actor_obs_norm = actor_obs_norm
        self.critic_obs_norm = critic_obs_norm
        self.dr = bool(dr)
        self.obs_noise = bool(obs_noise)
        self.reset_noise = bool(reset_noise)
        self.with_term_penalty = bool(with_term_penalty)
        self.max_ep = int(max_episode_steps)
        self.short_long_ep = bool(short_long_ep)
        self.dense_w_t = dense_w_t
        self.clip_end_pre = (str(clip_end_boot) == "pre")
        self.is_bones = bool(getattr(task, "is_bones", False))
        self.bones_lib = getattr(task, "bones_lib", None)
        if self.is_bones and self.bones_lib is not None:
            self.bones_lib.bind_engine(sim)
        self.deployable = (task.actor_obs_mode == "deployable")
        self.obs_hist = int(task.obs_hist)
        self.use_mberr = bool(task.use_mberr)
        self.need_mberr = self.use_mberr or (self.dense_w_t is not None)
        self.ori_mode = str(task.ori_mode)
        self.anc_a_dim = 6 if self.deployable else 13
        self.action_range = float(task.action_range)
        self.dev = task.device

        dev = self.dev
        w = self.w
        self.ref_last_i32 = task.ref_last_i32.contiguous()
        if self.is_bones:
            assert self.bones_lib is not None
            self.ref_qpos_xyzw = None
            self.ref_body_pos = None
            self.ref_body_quat = None
            self.ref_body_lin = None
            self.ref_body_ang = None
            self.goal_feat = self.bones_lib.ref
            self._bones_qpos = torch.empty((2 * w, G1_NQ), dtype=torch.float32, device=dev)
            self._bones_bpos = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_bquat = torch.empty((w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
            self._bones_blin = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_bang = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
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
            self._bones_idx_cur = None
            self._bones_idx_prev = None

        # Short/long mixed episode horizon (xmimic-v4: 75% short 125 steps, 25% long max_ep)
        max_ep_arr = torch.full((w,), self.max_ep, dtype=torch.int32, device=dev)
        if self.short_long_ep:
            n_short = (3 * w) // 4
            max_ep_arr[:n_short].fill_(min(125, self.max_ep))
        self.max_ep_per_env = max_ep_arr

        # Fixed-address persistent env states (updated strictly IN-PLACE!)
        self.q = torch.zeros((w, G1_NQ), dtype=torch.float32, device=dev)
        self.v = torch.zeros((w, G1_NV), dtype=torch.float32, device=dev)
        self.ws = torch.zeros((w, G1_NV), dtype=torch.float32, device=dev)
        self.prev_a = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev)
        self.frame = torch.zeros((w,), dtype=torch.int32, device=dev)
        self.ep = torch.zeros((w,), dtype=torch.int32, device=dev)
        self.is_fresh = torch.ones((w,), dtype=torch.uint8, device=dev)
        self.friction = torch.ones((w,), dtype=torch.float32, device=dev)
        self.enc_bias = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev)
        self.com = torch.zeros((w, 3), dtype=torch.float32, device=dev)
        self.prop_noisy = torch.zeros((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.anc_a_noisy = torch.zeros((w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.hist_prop = torch.zeros((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.aobs = torch.zeros((w, task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs = torch.zeros((w, task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.last_done = torch.ones((w,), dtype=torch.bool, device=dev)

        # Fixed-address step scratch buffers
        self.action_buf = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev)
        self.a_nm = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev)
        self.ctrl = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev)
        self.q_next = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.v_next = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.ws_next = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.frame_next = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rew = torch.empty((w,), dtype=torch.float32, device=dev)
        self.term_f = torch.empty((w,), dtype=torch.float32, device=dev)
        self.prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.mberr = (
            torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.need_mberr else None
        )
        self.next_prop_noisy = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.next_anc_a_noisy = torch.empty((w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.next_hist_prop = torch.empty((w, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.next_aobs = torch.empty((w, task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.next_cobs = torch.empty((w, task.critic_obs_dim), dtype=torch.bfloat16, device=dev)

        # Reset scratch buffers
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

        # Obs noise limits
        self._prop_noise_lim = task._proprio_noise_lim.contiguous()
        if self.deployable:
            self._anc_a_noise_lim = task._anchor_noise_lim[3:9].contiguous()
        else:
            self._anc_a_noise_lim = torch.cat(
                (task._anchor_noise_lim, task._root_err_noise_lim), dim=0
            ).contiguous()

        # Scalar log outputs (fixed addresses)
        self.rew_mean_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.term_rate_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.done_rate_out = torch.zeros((), dtype=torch.float32, device=dev)

        if self.reward_normalizer is not None:
            self.reward_normalizer._ensure_g_r_shape(w)

        self.reset_all()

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
                and self._bones_qpos is not None
                and self._bones_bpos is not None
                and self._bones_bquat is not None
                and self._bones_blin is not None
                and self._bones_bang is not None
                and self._bones_idx_cur is not None
            )
            self.bones_lib.materialize(
                fr_i32,
                out_qpos=self._bones_qpos[: self.w],
                out_bpos=self._bones_bpos,
                out_bquat=self._bones_bquat,
                out_blin=self._bones_blin,
                out_bang=self._bones_bang,
            )
            rq_p = _ptr(self._bones_qpos)
            rbp_p = _ptr(self._bones_bpos)
            rbq_p = _ptr(self._bones_bquat)
            rbl_p = _ptr(self._bones_blin)
            rba_p = _ptr(self._bones_bang)
            idx_p = _ptr(self._bones_idx_cur)
        else:
            rq_p = _ptr(self.ref_qpos_xyzw)
            rbp_p = _ptr(self.ref_body_pos)
            rbq_p = _ptr(self.ref_body_quat)
            rbl_p = _ptr(self.ref_body_lin)
            rba_p = _ptr(self.ref_body_ang)
            idx_p = _ptr(fr_i32)
        rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg),
            self.w,
            0,
            _ptr(q),
            _ptr(v),
            _ptr(pa),
            _ptr(pa),
            _ptr(eb),
            rq_p,
            rbp_p,
            rbq_p,
            rbl_p,
            rba_p,
            idx_p,
            idx_p,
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
        self.q.copy_(st["q"])
        self.v.copy_(st["v"])
        self.ws.zero_()
        self.prev_a.copy_(st["prev_a"])
        self.frame.copy_(st["frame"].to(torch.int32))
        self.ep.copy_(st["ep"].to(torch.int32))
        self.is_fresh.copy_(st["is_fresh"].to(torch.uint8))
        self.friction.copy_(st["friction"])
        self.enc_bias.copy_(st["enc_bias"])
        self.com.copy_(st["com"])
        self._obs_from_reset(
            self.q,
            self.v,
            self.prev_a,
            self.frame,
            self.friction,
            self.enc_bias,
            self.com,
            self.prop_noisy,
            self.anc_a_noisy,
            self.hist_prop,
            self.aobs,
            self.cobs,
        )
        self.last_done.fill_(True)

    @torch.no_grad()
    def step(self, *, random_actions: bool = False) -> None:
        w = self.w
        sim = self.sim
        st = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)

        # Update running obs normalizers BEFORE actor inference (zero-sync, mirror-pooled)
        if self.actor_obs_norm is not None:
            self.actor_obs_norm.update(self.aobs)
        if self.critic_obs_norm is not None:
            self.critic_obs_norm.update(self.cobs)

        if random_actions:
            self.action_buf.uniform_(-1.0, 1.0)
        else:
            self.fast_actor.explore_in_place(self.aobs, self.action_buf, dones=self.last_done, slot=100)

        torch.mul(self.action_buf, self.action_range, out=self.a_nm)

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
                _ptr(self.a_nm),
                _ptr(self.frame),
                _ptr(self.ref_last_i32),
                _ptr(self.bones_lib.ref),
                _ptr(self.ctrl),
                _ptr(self.frame_next),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"collector bones_ctrl_of_indexed_fwd failed ({rc})")
            self.bones_lib.materialize(
                self.frame_next,
                prev_frames=self.frame,
                out_qpos=self._bones_qpos,
                out_bpos=self._bones_bpos,
                out_bquat=self._bones_bquat,
                out_blin=self._bones_blin,
                out_bang=self._bones_bang,
            )
            rq_p = _ptr(self._bones_qpos)
            rbp_p = _ptr(self._bones_bpos)
            rbq_p = _ptr(self._bones_bquat)
            rbl_p = _ptr(self._bones_blin)
            rba_p = _ptr(self._bones_bang)
            ic_p = _ptr(self._bones_idx_cur)
            ip_p = _ptr(self._bones_idx_prev)
        else:
            rc = sim._lib.g1_launch_ctrl_of_indexed_fwd(
                w,
                int(sim.residual_action),
                _ptr(self.a_nm),
                _ptr(self.frame),
                _ptr(self.ref_last_i32),
                _ptr(self.ref_qpos_xyzw),
                _ptr(self.ctrl),
                _ptr(self.frame_next),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"collector ctrl_of_indexed_fwd failed ({rc})")
            rq_p = _ptr(self.ref_qpos_xyzw)
            rbp_p = _ptr(self.ref_body_pos)
            rbq_p = _ptr(self.ref_body_quat)
            rbl_p = _ptr(self.ref_body_lin)
            rba_p = _ptr(self.ref_body_ang)
            ic_p = _ptr(self.frame_next)
            ip_p = _ptr(self.frame)

        scfg = sim._make_sim_cfg(w, record_tape=False)
        tcfg = sim._make_task_cfg()
        mb_ptr = _ptr(self.mberr) if self.mberr is not None else ctypes.c_void_p(0)
        rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
            ctypes.byref(scfg),
            ctypes.byref(tcfg),
            int(self.with_term_penalty),
            _ptr(self.q),
            _ptr(self.v),
            _ptr(self.ws),
            _ptr(self.ctrl),
            _ptr(self.a_nm),
            _ptr(self.prev_a),
            _ptr(self.friction),
            _ptr(self.com),
            _ptr(self.enc_bias),
            rq_p,
            rbp_p,
            rbq_p,
            rbl_p,
            rba_p,
            ic_p,
            ip_p,
            _ptr(self.is_fresh),
            0,
            ctypes.c_void_p(0),
            int(sim.fwd_wpb),
            _ptr(self.q_next),
            _ptr(self.v_next),
            _ptr(self.ws_next),
            _ptr(self.rew),
            _ptr(self.term_f),
            _ptr(self.prop),
            _ptr(self.anc),
            _ptr(self.rerr),
            ctypes.c_void_p(0),
            mb_ptr,
            st,
        )
        if rc != 0:
            raise RuntimeError(f"collector step_kin_bm_indexed_v4_fwd failed ({rc})")

        bad = (~torch.isfinite(self.q_next).all(dim=-1)) | (~torch.isfinite(self.v_next).all(dim=-1))
        rew_total = self.rew
        if self.dense_w_t is not None and self.mberr is not None:
            rew_total = rew_total + dense_track_bonus_fwd(self.mberr, self.dense_w_t)
        rew_safe = torch.where(bad | (~torch.isfinite(rew_total)), torch.zeros_like(self.rew), rew_total)
        term = (self.term_f > 0.5) | bad
        ep_next = self.ep + 1
        cend = self.frame_next >= self.ref_last_i32[self.frame_next]
        tout = ep_next >= self.max_ep_per_env
        done = term | cend | tout
        trunc_boot = (cend | tout) & (~term)

        # Pack clean next_cobs & noisy next_prop / next_hist / next_aobs
        pack_gsac_obs_bf16(
            self.prop,
            self.anc,
            self.rerr,
            self.frame_next,
            self.ref_last_i32,
            self.goal_feat,
            self.friction,
            self.enc_bias,
            self.com,
            None,
            self.next_cobs,
            goal_steps=self.task.goal_steps,
            deployable=self.deployable,
            mberr=self.mberr if self.use_mberr else None,
        )
        self._build_noisy_parts(
            self.q_next,
            self.frame_next,
            self.prop,
            self.anc,
            self.rerr,
            self.next_prop_noisy,
            self.next_anc_a_noisy,
        )
        if self.obs_hist > 1:
            self.next_hist_prop[:, :-1, :].copy_(self.hist_prop[:, 1:, :])
            self.next_hist_prop[:, -1, :].copy_(self.next_prop_noisy)
        else:
            self.next_hist_prop[:, 0, :].copy_(self.next_prop_noisy)
        self._assemble_aobs_from_hist(self.next_hist_prop, self.next_anc_a_noisy, self.frame_next, self.next_aobs)

        # Write compact 1-frame transition + pre-step physical state into HistRingReplay (zero-sync!)
        if self.clip_end_pre:
            c_mask = cend & (~term)
            cm2 = c_mask.unsqueeze(-1)
            np_in = torch.where(cm2, self.prop_noisy, self.next_prop_noisy)
            na_in = torch.where(cm2, self.anc_a_noisy, self.next_anc_a_noisy)
            nc_in = torch.where(cm2, self.cobs, self.next_cobs)
            nf_in = torch.where(c_mask, self.frame, self.frame_next)
        else:
            np_in = self.next_prop_noisy
            na_in = self.next_anc_a_noisy
            nc_in = self.next_cobs
            nf_in = self.frame_next
        self.replay.add(
            prop_noisy=self.prop_noisy,
            next_prop_noisy=np_in,
            anc_noisy=self.anc_a_noisy,
            next_anc_noisy=na_in,
            cobs=self.cobs,
            next_cobs=nc_in,
            action=self.action_buf,
            reward=rew_safe,
            done=done,
            trunc_boot=trunc_boot,
            frame_t=self.frame,
            next_frame_t=nf_in,
            ep_t=self.ep,
            q_t=self.q,
            v_t=self.v,
            ws_t=self.ws,
            prev_a_t=self.prev_a,
            is_fresh_t=self.is_fresh,
            friction_t=self.friction,
            enc_bias_t=self.enc_bias,
            com_t=self.com,
        )

        if self.reward_normalizer is not None:
            self.reward_normalizer.update_from_transitions(rew_safe, done)

        # Score curriculum using pure unmodified tracking reward!
        rew_pure = torch.where(bad | (~torch.isfinite(self.rew)), torch.zeros_like(self.rew), self.rew)
        step_score = (rew_pure / self.task.max_reward) * (~term).float()
        self.sampler.update(self.frame_next, step_score, term)

        # Selective in-place reset (100% fixed addresses!)
        self.sampler.sample_frames_into(self.rst_frames)
        rst = self.task.sample_reset_states(self.rst_frames.long(), dr=self.dr, reset_noise=self.reset_noise)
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

        d1 = done
        d2 = done.unsqueeze(-1)
        d3 = d2.unsqueeze(-1)
        torch.where(d2, rst["q"], self.q_next, out=self.q)
        torch.where(d2, rst["v"], self.v_next, out=self.v)
        torch.where(d2, torch.zeros_like(self.ws_next), self.ws_next, out=self.ws)
        torch.where(d2, rst["prev_a"], self.a_nm, out=self.prev_a)
        torch.where(d1, self.rst_frames, self.frame_next, out=self.frame)
        torch.where(d1, rst["ep"].to(torch.int32), ep_next, out=self.ep)
        torch.where(d1, rst["is_fresh"].to(torch.uint8), torch.zeros_like(self.is_fresh), out=self.is_fresh)
        torch.where(d1, rst["friction"], self.friction, out=self.friction)
        torch.where(d2, rst["enc_bias"], self.enc_bias, out=self.enc_bias)
        torch.where(d2, rst["com"], self.com, out=self.com)
        torch.where(d2, self.rst_prop_noisy, self.next_prop_noisy, out=self.prop_noisy)
        torch.where(d2, self.rst_anc_a_noisy, self.next_anc_a_noisy, out=self.anc_a_noisy)
        torch.where(d3, self.rst_hist_prop, self.next_hist_prop, out=self.hist_prop)
        torch.where(d2, self.rst_aobs, self.next_aobs, out=self.aobs)
        torch.where(d2, self.rst_cobs, self.next_cobs, out=self.cobs)
        self.last_done.copy_(done)

        self.rew_mean_out.copy_(rew_pure.mean() / self.task.max_reward)
        self.term_rate_out.copy_(term.float().mean())
        self.done_rate_out.copy_(done.float().mean())


# ============================================================================
# FastGSACTrainer: Full-Iteration CUDA Graph + SM-Heterogeneous Dual-Stream
# ============================================================================


class FastGSACTrainer:
    """Full-graph, dual-stream hardware-roofline trainer for GSAC V3 & V4."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        dev = self.device

        self.term_pen = None if args.no_term_penalty else tuple(float(x) for x in args.term_penalty)
        self.task = G1TrackingTask(
            device=dev,
            nablamimic_dir=args.nablamimic_dir,
            bones_pt=args.bones_pt,
            clips=args.clips,
            goal_steps=args.goal_steps,
            residual_action=args.residual_action,
            action_range=args.action_range,
            term_penalty=self.term_pen,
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
        self.v6_hybrid = bool(getattr(args, "v6_hybrid", False))
        self.v5_mode = bool(getattr(args, "v5_rollout_collect", False)) or self.v6_hybrid
        if self.v6_hybrid and getattr(args, "td_lam_weight", None) is None:
            args.td_lam_weight = 0.0
        elif getattr(args, "td_lam_weight", None) is None:
            args.td_lam_weight = 0.5
        self.use_sobolev = (args.algo == "gsac") and (args.lambda_a > 0.0)
        self._task_kw_base = dict(task_kw)
        self.v5_h_max = max(
            int(args.sobolev_horizon),
            int(getattr(args, "stage2_horizon", 0) or args.sobolev_horizon),
            1,
        )
        if self.v5_mode:
            self.sim_collect = G1TaskEngine(
                args.num_envs, max_horizon=self.v5_h_max, **task_kw
            )
            self.sim_collect.warmup()
            self.sim_sob = None
        else:
            self.sim_collect = G1TaskEngine(args.num_envs, max_horizon=0, **task_kw)
            self.sim_sob = (
                G1TaskEngine(args.sobolev_batch, max_horizon=max(args.sobolev_horizon, 1), **task_kw)
                if self.use_sobolev
                else None
            )
            if self.sim_sob is not None:
                self.sim_sob.warmup()
        eval_kw = dict(task_kw)
        if bool(getattr(args, "eval_strict_5ms", False)) or float(getattr(args, "stage2_wall_s", 0.0)) > 0.0:
            eval_kw["dt"] = 0.005
            eval_kw["substeps"] = 4
            eval_kw["max_iterations"] = 12
        self.sim_eval = None if self.is_bones else G1TaskEngine(self.task.n_clips, max_horizon=0, **eval_kw)

        # Sagittal mirror maps (xmimic-v4 exact symmetry)
        aobs_sym_map = (
            build_aobs_map(args.actor_obs_mode, args.obs_hist, args.goal_steps) if args.sym else None
        )
        cobs_sym_map = build_cobs_map(args.goal_steps, args.use_mberr) if args.sym else None
        emb_norm_type = "rms" if args.sym else "ln"

        # Running observation normalizers (Uni-SuperMimic / xmimic-v4, mirror-pooled when --sym)
        self.actor_obs_norm = (
            FastRunningNorm(
                self.task.actor_obs_dim,
                device=dev,
                eps=args.obs_norm_eps,
                sym_map=aobs_sym_map,
            )
            if args.obs_norm
            else None
        )
        self.critic_obs_norm = (
            FastRunningNorm(
                self.task.critic_obs_dim,
                device=dev,
                eps=args.obs_norm_eps,
                sym_map=cobs_sym_map,
            )
            if args.obs_norm
            else None
        )

        # Build canonical FlashSAC modules (100% checkpoint & eval compatible!)
        self.actor_mod = FlashSACActor(
            num_blocks=args.actor_blocks,
            input_dim=self.task.actor_obs_dim,
            hidden_dim=args.actor_hidden,
            action_dim=self.task.action_dim,
            norm_type="ln",
            emb_norm_type=emb_norm_type,
            act="silu",
            log_std_min=float(getattr(args, "log_std_min", -10.0)),
            log_std_max=float(getattr(args, "log_std_max", 2.0)),
            mean_scale=args.actor_mean_scale,
            std_bias_init=float(getattr(args, "std_bias_init", 0.4)),
            device=dev,
        ).to(dev)
        has_eval_ema = (float(args.actor_ema_tau) > 0.0) or (args.ema_tau_start is not None)
        self.eval_actor_mod = copy.deepcopy(self.actor_mod).to(dev) if has_eval_ema else None
        if self.eval_actor_mod is not None:
            self.eval_actor_mod.eval()
            for p in self.eval_actor_mod.parameters():
                p.requires_grad_(False)

        self.critic_mod = FlashSACDoubleCritic(
            num_blocks=args.critic_blocks,
            input_dim=self.task.critic_obs_dim + self.task.action_dim,
            hidden_dim=args.critic_hidden,
            num_bins=args.num_atoms,
            min_v=args.critic_min_v,
            max_v=args.critic_max_v,
            num_qs=2,
            norm_type="ln",
            emb_norm_type=emb_norm_type,
            act="silu",
            critic_type="c51",
            critic_dist=args.critic_dist,
            zero_init_head=args.zero_init_critic_head,
            device=dev,
        ).to(dev)
        self.target_critic_mod = copy.deepcopy(self.critic_mod).to(dev)
        self.target_critic_mod.eval()
        for p in self.target_critic_mod.parameters():
            p.requires_grad_(False)

        self.cfg = GSACConfig(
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
            critic_type="c51",
            norm_type="ln",
            actor_act="silu",
            critic_act="silu",
            temp_initial_value=args.temp_init,
            temp_target_sigma=args.target_sigma,
            policy_frequency=args.policy_freq,
            use_amp=True,
            use_compile=False,
            critic_grad_clip=args.critic_grad_clip,
            lambda_a=args.lambda_a if self.use_sobolev else 0.0,
            sobolev_warmup_updates=args.sobolev_warmup,
            sobolev_horizon=args.sobolev_horizon,
            sobolev_batch=args.sobolev_batch,
            sobolev_freq=args.updates_per_step * args.sobolev_every_iters,
            sobolev_loss="huber",
            grad_q_agg=args.grad_q_agg,
            actor_q_agg=args.actor_q_agg,
            sobolev_action="replay",
            sobolev_rel_norm=args.sobolev_rel_norm,
            actor_ema_tau=args.actor_ema_tau,
            sobolev_kappa=args.sobolev_kappa,
            deterministic_target_actor=args.det_target_actor,
        )

        u_per_it = max(int(args.updates_per_step), 1)
        pf_cfg = max(int(args.policy_freq), 1)
        sac_a_per_it = sum(1 for u in range(u_per_it) if (u % pf_cfg) == 0)
        phys_a_per_it = 1 if (self.v6_hybrid and str(getattr(args, "v6_phys_mode", "decoupled")) == "decoupled") else 0
        actor_steps_per_it = max(sac_a_per_it + phys_a_per_it, 1)
        actor_decay_steps = max(int(round(args.lr_decay_steps * actor_steps_per_it / u_per_it)), 1)
        actor_warmup_steps = int(round(args.lr_warmup_steps * actor_steps_per_it / u_per_it))
        self.fast_actor = FastActor(
            self.actor_mod,
            eval_actor=self.eval_actor_mod,
            lr_init=args.lr,
            lr_peak=args.lr,
            lr_end=args.lr_end,
            warmup_steps=actor_warmup_steps,
            decay_steps=actor_decay_steps,
            max_norm=0.0,
            ema_tau=args.actor_ema_tau,
            ema_tau_start=args.ema_tau_start,
            ema_ramp_steps=args.ema_ramp_steps,
            opt_type=args.opt,
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=int(getattr(args, "muon_steps", 3)),
            obs_norm=self.actor_obs_norm,
            sym_in_map=aobs_sym_map,
        )
        self.fast_critic = FastDoubleCritic(
            self.critic_mod,
            self.target_critic_mod,
            lr_init=args.lr,
            lr_peak=args.lr,
            lr_end=args.lr_end,
            warmup_steps=args.lr_warmup_steps,
            decay_steps=args.lr_decay_steps,
            max_norm=args.critic_grad_clip,
            tau=args.tau,
            cobs_dim=self.task.critic_obs_dim,
            action_dim=self.task.action_dim,
            critic_dist=args.critic_dist,
            hlg_sigma_ratio=args.hlg_sigma_ratio,
            opt_type=args.opt,
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=int(getattr(args, "muon_steps", 3)),
            obs_norm=self.critic_obs_norm,
            sym_cobs_map=cobs_sym_map,
        )
        if getattr(args, "critic_tau_start", None) is not None and float(args.critic_tau_start) > 0.0:
            self.fast_critic.pack.tau_start = float(args.critic_tau_start)
            self.fast_critic.pack.ema_ramp_steps = max(int(getattr(args, "critic_tau_ramp_steps", 20000)), 1)
            self.fast_critic.pack.anneal_ema = True

        # Temperature state (device-side 1-scalar Adam)
        self.target_entropy = resolve_target_entropy(self.task.action_dim, args.target_sigma)
        self.log_temp_t = torch.tensor([math.log(max(args.temp_init, 1e-6))], dtype=torch.float32, device=dev)
        self.alpha_t = torch.tensor([max(args.temp_init, 1e-6)], dtype=torch.float32, device=dev)
        self.temp_m_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_v_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_step_t = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.actor_decay_steps = actor_decay_steps

        # Optional fading dense tracking aid weight scalar (fixed address on GPU)
        self.dense_w_t: torch.Tensor | None = (
            torch.tensor(float(args.dense_track_w), dtype=torch.float32, device=dev)
            if float(args.dense_track_w) > 0.0
            else None
        )

        # Reward normalizer, 2D history ring replay, sampler, collector
        self.reward_normalizer = RewardNormalizer(gamma=args.gamma, g_max=5.0, device=dev)
        anc_a_dim = 6 if args.actor_obs_mode == "deployable" else 13
        self.replay = HistRingReplay(
            capacity=args.replay_capacity,
            num_envs=args.num_envs,
            obs_hist=args.obs_hist,
            anc_a_dim=anc_a_dim,
            goal_steps=args.goal_steps,
            cobs_dim=self.task.critic_obs_dim,
            ref_last_i32=self.task.ref_last_i32,
            goal_feat=self.task.goal_feat,
            action_dim=self.task.action_dim,
            store_phys=(self.use_sobolev and not self.v5_mode),
            n_step=int(getattr(args, "replay_nstep", 1)),
            gamma=float(args.gamma),
            hard_frac=float(getattr(args, "replay_hard_frac", 0.0)),
            tourn_k=int(getattr(args, "replay_tourn_k", 4)),
            device=dev,
        )
        if self.is_bones:
            assert self.bones_lib is not None
            self.sampler: Any = ScalableBonesSampler(
                self.bones_lib,
                args.num_envs,
                mode=args.reset_sampling,
                def_share=args.def_share,
                fail_reset=args.fail_reset,
            )
        else:
            self.sampler = FastResetSampler(
                self.task,
                args.num_envs,
                mode=args.reset_sampling,
                def_share=args.def_share,
                fail_reset=args.fail_reset,
            )
        v_bound_val = (
            max(abs(float(args.critic_min_v)), abs(float(args.critic_max_v)))
            if bool(getattr(args, "v_bound", False))
            else None
        )
        clip_end_boot = str(getattr(args, "clip_end_boot", "next"))
        self.v5_collector: FastRolloutCollector | None = None
        self.collector: FastCollector | None = None
        self.fast_sob: FastSobolevEngine | None = None
        if self.v5_mode:
            sob_keep = int(getattr(args, "sob_keep", 8))
            sob_keep = max(1, min(sob_keep, int(args.sobolev_horizon)))
            self.v5_sob_keep = sob_keep
            self.v5_collector = FastRolloutCollector(
                num_envs=args.num_envs,
                horizon=args.sobolev_horizon,
                sob_keep=sob_keep,
                sim=self.sim_collect,
                task=self.task,
                fast_actor=self.fast_actor,
                fast_critic=self.fast_critic,
                replay=self.replay,
                sampler=self.sampler,
                reward_normalizer=self.reward_normalizer,
                actor_obs_norm=self.actor_obs_norm,
                critic_obs_norm=self.critic_obs_norm,
                gamma=args.gamma,
                td_lambda=float(getattr(args, "td_lambda", 0.95)),
                kappa=args.sobolev_kappa,
                sob_clip=args.sob_clip,
                grad_q_agg=args.grad_q_agg,
                dr=not args.no_dr,
                obs_noise=not args.no_obs_noise,
                reset_noise=not args.no_reset_noise,
                with_term_penalty=self.term_pen is not None,
                max_episode_steps=args.max_episode_steps,
                short_long_ep=args.short_long_ep,
                dense_w_t=self.dense_w_t,
                enable_actor_phys=self.v6_hybrid,
                phys_grad_clip=float(getattr(args, "v6_phys_grad_clip", 10.0)),
                phys_use_entropy=not bool(getattr(args, "v6_phys_no_entropy", False)),
                max_horizon=self.v5_h_max,
                v_bound=v_bound_val,
                clip_end_boot=clip_end_boot,
            )
        else:
            if self.is_bones and self.use_sobolev:
                raise ValueError("--bones-pt with Sobolev requires --v5-rollout-collect or --v6-hybrid")
            self.collector = FastCollector(
                num_envs=args.num_envs,
                task=self.task,
                sim=self.sim_collect,
                fast_actor=self.fast_actor,
                sampler=self.sampler,
                replay=self.replay,
                reward_normalizer=self.reward_normalizer,
                actor_obs_norm=self.actor_obs_norm,
                critic_obs_norm=self.critic_obs_norm,
                dr=not args.no_dr,
                obs_noise=not args.no_obs_noise,
                reset_noise=not args.no_reset_noise,
                with_term_penalty=self.term_pen is not None,
                max_episode_steps=args.max_episode_steps,
                short_long_ep=args.short_long_ep,
                dense_w_t=self.dense_w_t,
                clip_end_boot=clip_end_boot,
            )
            if self.use_sobolev:
                assert self.sim_sob is not None
                self.fast_sob = FastSobolevEngine(
                    batch_size=args.sobolev_batch,
                    horizon=args.sobolev_horizon,
                    sim_sob=self.sim_sob,
                    task=self.task,
                    fast_actor=self.fast_actor,
                    fast_critic=self.fast_critic,
                    gamma=args.gamma,
                    kappa=args.sobolev_kappa,
                    sob_clip=args.sob_clip,
                    with_term_penalty=self.term_pen is not None,
                    max_episode_steps=args.max_episode_steps,
                    deterministic_target_actor=args.det_target_actor,
                    grad_q_agg=args.grad_q_agg,
                    dense_w_t=self.dense_w_t,
                )

        # Preallocate fixed minibatch buffers & workspaces (zero allocs during graph replay!)
        b_td = int(args.batch_size)
        self.b_td = b_td
        u_steps_cfg = max(int(args.updates_per_step), 1)
        if self.v5_mode:
            # Single-gather batched HistRingReplay: 1 Triton gather + 1 index_select/field for ALL u_steps!
            self.td_all_buf = self.replay.allocate_batch_buffers(u_steps_cfg * b_td, include_phys=False)
            self.td_slices = [
                {k: v[u * b_td : (u + 1) * b_td] for k, v in self.td_all_buf.items()}
                for u in range(u_steps_cfg)
            ]
            self.td_buf = self.td_slices[0]
        else:
            self.td_all_buf = None
            self.td_slices = None
            self.td_buf = self.replay.allocate_batch_buffers(b_td, include_phys=False)
        self.td_abs_buf = (
            torch.empty((b_td,), dtype=torch.float32, device=dev)
            if float(getattr(args, "replay_hard_frac", 0.0)) > 0.0
            else None
        )
        # Physics-First Dynamic Annealing device scalars (zero graph recapture!)
        self.v6_phys_mult_t = torch.tensor(
            [float(getattr(args, "v6_phys_lr_start_mult", 1.0))], dtype=torch.float32, device=dev
        )
        self.v6_sac_mult_t = torch.tensor(
            [float(getattr(args, "v6_sac_lr_start_mult", 1.0))], dtype=torch.float32, device=dev
        )
        self.sob_buf = (
            self.replay.allocate_batch_buffers(args.sobolev_batch, include_phys=True)
            if (self.use_sobolev and not self.v5_mode)
            else None
        )
        self.eps_td = torch.empty((b_td, G1_NU), dtype=torch.float32, device=dev)
        self.ent_td = torch.empty((b_td,), dtype=torch.float32, device=dev)
        self.dlogp_act = torch.empty((b_td,), dtype=torch.float32, device=dev)
        self.actor_q_scale = torch.empty((2, b_td), dtype=torch.float32, device=dev)
        self.inv_rew_denom_t = torch.ones((1,), dtype=torch.float32, device=dev)
        self.sob_grad_rms_t = torch.tensor(0.05, dtype=torch.float32, device=dev)
        self.sob_rms_init_t = torch.zeros((), dtype=torch.bool, device=dev)

        # Dedicated stream_nn workspaces (slots 0..3, disjoint from stream_phys slots 20.. / 40..!)
        self.ws_a_td = self.fast_actor.get_workspace(b_td, slot=0)
        self.ws_c_td = self.fast_critic.get_workspace(b_td, slot=0)
        self.ws_ct_td = self.fast_critic.get_workspace(b_td, slot=1)
        self.sob_mode = str(getattr(args, "sob_mode", "dual"))
        self.ws_c_dir_sob: dict[str, Any] | None = None
        if self.v5_mode:
            u_steps = max(int(args.updates_per_step), 1)
            tot_fresh = int(args.num_envs) * self.v5_h_max
            tot_sob = int(args.num_envs) * self.v5_sob_keep
            self.v5_b_lam = min(b_td, max(tot_fresh // u_steps, 1)) if tot_fresh >= u_steps else tot_fresh
            self.v5_b_sob = min(int(args.sobolev_batch), tot_sob)
            self.ws_c_lam = self.fast_critic.get_workspace(self.v5_b_lam, slot=3)
            if self.use_sobolev:
                if self.sob_mode == "dir1st":
                    self.ws_c_sob = None
                    self.ws_c_dir_sob = self.fast_critic.get_dir_sob_workspace(
                        self.v5_b_sob, dir_k=int(getattr(args, "sob_dir_k", 2)), slot=90
                    )
                else:
                    self.ws_c_sob = self.fast_critic.get_workspace(self.v5_b_sob, slot=2, alloc_dual=True)
            else:
                self.ws_c_sob = None
            self.c_lam_loss_out = torch.zeros((1,), dtype=torch.float32, device=dev)
            self.q_lam_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
            # Fixed-address double-buffer inbox for 100% race-free V5.2 dual-stream graph_overlap!
            self.v5_inbox: dict[str, torch.Tensor] = {
                "aobs": torch.empty((tot_fresh, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev),
                "cobs": torch.empty((tot_fresh, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev),
                "act": torch.empty((tot_fresh, G1_NU), dtype=torch.float32, device=dev),
                "td_target": torch.empty((tot_fresh,), dtype=torch.float32, device=dev),
                "td_valid": torch.empty((tot_fresh,), dtype=torch.float32, device=dev),
                "sob_cobs": torch.empty((tot_sob, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev),
                "sob_act": torch.empty((tot_sob, G1_NU), dtype=torch.float32, device=dev),
                "sob_ga": torch.empty((tot_sob, G1_NU), dtype=torch.float32, device=dev),
                "sob_valid": torch.empty((tot_sob,), dtype=torch.bool, device=dev),
            }
            self.v5_rscale_snap = torch.ones((), dtype=torch.float32, device=dev)
            self.v5_alpha_snap = torch.tensor(float(args.temp_init), dtype=torch.float32, device=dev)
            if self.v6_hybrid:
                self.v6_g_actor_inbox = torch.zeros_like(self.fast_actor.pack.g_fp32)
                self.v6_phys_valid_inbox = torch.zeros((), dtype=torch.float32, device=dev)
            else:
                self.v6_g_actor_inbox = None
                self.v6_phys_valid_inbox = None
            self.v6_phys_gnorm_out = torch.zeros((), dtype=torch.float32, device=dev)
        else:
            self.ws_c_lam = None
            if self.use_sobolev:
                if self.sob_mode == "dir1st":
                    self.ws_c_sob = None
                    self.ws_c_dir_sob = self.fast_critic.get_dir_sob_workspace(
                        args.sobolev_batch, dir_k=int(getattr(args, "sob_dir_k", 2)), slot=90
                    )
                else:
                    self.ws_c_sob = self.fast_critic.get_workspace(args.sobolev_batch, slot=2, alloc_dual=True)
            else:
                self.ws_c_sob = None
            self.c_lam_loss_out = None
            self.q_lam_mean_out = None
            self.v5_inbox = {}
            self.v6_g_actor_inbox = None
            self.v6_phys_valid_inbox = None
            self.v6_phys_gnorm_out = torch.zeros((), dtype=torch.float32, device=dev)

        # Fixed scalar metric outputs (zero syncs!)
        self.c_loss_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.q_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.ent_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.actor_q_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.sob_loss_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.sob_cos_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.sob_gpred_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.sob_gtarg_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.found_inf_c = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.found_inf_a = torch.zeros((1,), dtype=torch.float32, device=dev)

        # Dual streams & events for SM-heterogeneous overlap
        self.stream_phys = torch.cuda.Stream(device=dev)
        self.ev_col_done = torch.cuda.Event()
        self.ev_sob_done = torch.cuda.Event()

        self._graph_sob: torch.cuda.CUDAGraph | None = None
        self._graph_td: torch.cuda.CUDAGraph | None = None
        self.total_updates = 0
        self.env_steps = 0

    @torch.no_grad()
    def _apply_v6_decoupled_phys_step(
        self, g_phys: torch.Tensor, valid_frac: torch.Tensor
    ) -> None:
        self.fast_actor.pack.g_fp32.copy_(g_phys)
        gn = torch.linalg.norm(self.fast_actor.pack.g_fp32)
        self.v6_phys_gnorm_out.copy_(gn)
        bad = (~torch.isfinite(gn)) | (valid_frac < 1e-4)
        self.found_inf_a[0].copy_(bad.float())
        self.fast_actor.pack.step(
            found_inf=self.found_inf_a,
            do_renorm=True,
            do_polyak=True,
            lr_scale=float(getattr(self.args, "v6_phys_lr_mult", 1.0)),
            lr_mult_t=self.v6_phys_mult_t,
        )

    @torch.no_grad()
    def _one_actor_update(
        self,
        aobs_override: torch.Tensor | None = None,
        cobs_override: torch.Tensor | None = None,
        *,
        blend_phys_g: torch.Tensor | None = None,
        blend_valid: torch.Tensor | None = None,
        td_buf: dict[str, torch.Tensor] | None = None,
    ) -> None:
        b = self.b_td
        tb = self.td_buf if td_buf is None else td_buf
        aobs_in = tb["aobs"] if aobs_override is None else aobs_override
        cobs_in = tb["cobs"] if cobs_override is None else cobs_override
        self.eps_td.normal_()
        self.fast_actor.pack.zero_grad()
        act, logp = self.fast_actor.sample_fwd(aobs_in, self.eps_td, self.ws_a_td)
        if self.args.actor_q_agg == "mean":
            v_q, _, d_act_q = self.fast_critic.value_and_grad_input(
                cobs_in, act, self.ws_c_td, use_target=False, const_scale=-0.5 / float(b)
            )
            self.actor_q_out.copy_(0.5 * (v_q[0].mean() + v_q[1].mean()))
            da_sum = d_act_q.sum(dim=0)
        else:
            logits = self.fast_critic.forward_logits(cobs_in, act, self.ws_c_td, use_target=False)
            probs = torch.softmax(logits.float(), dim=-1)
            q_v = (probs * self.fast_critic.support.view(1, 1, -1)).sum(dim=-1)
            m0 = (q_v[0] <= q_v[1]).float() * (-1.0 / float(b))
            m1 = (q_v[0] > q_v[1]).float() * (-1.0 / float(b))
            self.actor_q_scale[0].copy_(m0)
            self.actor_q_scale[1].copy_(m1)
            v_q, _, d_act_q = self.fast_critic.value_and_grad_input(
                cobs_in, act, self.ws_c_td, use_target=False, scale=self.actor_q_scale
            )
            self.actor_q_out.copy_(torch.minimum(v_q[0], v_q[1]).mean())
            da_sum = d_act_q.sum(dim=0)

        self.dlogp_act.fill_(1.0)
        self.dlogp_act.mul_(self.alpha_t[0] / float(b))
        self.fast_actor.sample_bwd(da_sum, self.dlogp_act, self.eps_td, self.ws_a_td, do_dw=True)
        if blend_phys_g is not None:
            n_sac = torch.linalg.norm(self.fast_actor.pack.g_fp32)
            n_phys = torch.linalg.norm(blend_phys_g)
            self.v6_phys_gnorm_out.copy_(n_phys)
            ok_v = (blend_valid > 1e-4) if blend_valid is not None else torch.ones((), dtype=torch.bool, device=self.device)
            ok_b = torch.isfinite(n_sac) & torch.isfinite(n_phys) & (n_phys > 1e-8) & ok_v
            ratio = torch.where(
                ok_b,
                float(getattr(self.args, "v6_phys_beta", 1.0)) * n_sac / (n_phys + 1e-8),
                torch.zeros_like(n_sac),
            )
            self.fast_actor.pack.g_fp32.addcmul_(blend_phys_g, ratio)
        self.found_inf_a[0].copy_((~torch.isfinite(self.actor_q_out)).float())
        self.fast_actor.pack.step(
            found_inf=self.found_inf_a,
            do_renorm=True,
            do_polyak=True,
            lr_mult_t=self.v6_sac_mult_t if self.v6_hybrid else None,
        )

        self.ent_mean_out[0].copy_(-logp.mean())
        _temp_adam_step_kernel[(1,)](
            self.log_temp_t,
            self.alpha_t,
            self.ent_mean_out,
            self.temp_m_t,
            self.temp_v_t,
            self.temp_step_t,
            self.target_entropy,
            self.args.lr,
            self.args.lr,
            self.args.lr_end,
            self.args.lr_warmup_steps // max(self.args.policy_freq, 1),
            self.actor_decay_steps,
            num_warps=1,
        )

    @torch.no_grad()
    def _one_critic_td_update(self, *, add_sobolev: bool = False) -> None:
        self.inv_rew_denom_t[0].copy_(self.reward_normalizer.get_scale())
        self.eps_td.normal_()
        next_act, next_logp = self.fast_actor.sample_fwd(self.td_buf["next_aobs"], self.eps_td, self.ws_a_td)
        torch.mul(next_logp, self.alpha_t[0], out=self.ent_td)
        next_logits = self.fast_critic.forward_logits(
            self.td_buf["next_cobs"], next_act, self.ws_ct_td, use_target=True
        )
        self.fast_critic.pack.zero_grad()
        self.fast_critic.td_fwd_bwd(
            self.td_buf["cobs"],
            self.td_buf["action"],
            next_logits,
            self.td_buf["reward"],
            self.td_buf["done"],
            self.td_buf["trunc_boot"],
            self.ent_td,
            self.inv_rew_denom_t,
            self.c_loss_out,
            self.q_mean_out,
            self.ws_c_td,
            gamma=self.args.gamma,
        )
        if add_sobolev:
            assert self.fast_sob is not None and self.sob_buf is not None
            g_scale = self.sob_grad_rms_t if self.args.sobolev_rel_norm else None
            if self.sob_mode == "dir1st":
                assert self.ws_c_dir_sob is not None
                self.fast_critic.sobolev_1st_dir_bwd(
                    self.sob_buf["cobs"],
                    self.sob_buf["action"],
                    self.fast_sob.g_a_targ,
                    self.fast_sob.valid_mask,
                    g_scale,
                    self.ws_c_dir_sob,
                    lambda_a=self.args.lambda_a,
                    eps=float(getattr(self.args, "sob_dir_eps", 0.03)),
                    orth_weight=float(getattr(self.args, "sob_dir_orth_w", 2.0)),
                    huber_delta=self.args.sobolev_huber_delta,
                    loss_out=self.sob_loss_out,
                    cos_out=self.sob_cos_out,
                    gpred_out=self.sob_gpred_out,
                    gtarg_out=self.sob_gtarg_out,
                )
            else:
                assert self.ws_c_sob is not None
                self.fast_critic.sobolev_huber_bwd(
                    self.sob_buf["cobs"],
                    self.sob_buf["action"],
                    self.fast_sob.g_a_targ,
                    self.fast_sob.valid_mask,
                    g_scale,
                    self.ws_c_sob,
                    lambda_a=self.args.lambda_a,
                    huber_delta=self.args.sobolev_huber_delta,
                    loss_out=self.sob_loss_out,
                    cos_out=self.sob_cos_out,
                    gpred_out=self.sob_gpred_out,
                    gtarg_out=self.sob_gtarg_out,
                )
            bad = (~torch.isfinite(self.c_loss_out[0])) | (~torch.isfinite(self.sob_loss_out))
            self.found_inf_c[0].copy_(bad.float())
        else:
            self.found_inf_c[0].copy_((~torch.isfinite(self.c_loss_out[0])).float())

        self.fast_critic.pack.step(found_inf=self.found_inf_c, do_renorm=True, do_polyak=True)

    @torch.no_grad()
    def _compute_sobolev_target_on_current_stream(self, *, use_snapshot: bool) -> None:
        assert self.fast_sob is not None and self.sob_buf is not None
        self.replay.sample_into(self.sob_buf, include_phys=True)
        rscale = self.reward_normalizer.get_scale()
        g_targ, vmask = self.fast_sob.compute_target_grad(
            self.sob_buf, self.alpha_t[0], rscale, use_snapshot=use_snapshot
        )
        if self.args.sobolev_rel_norm:
            w_v = vmask.float()
            denom_v = w_v.sum().clamp_min(1.0)
            sq_n = (g_targ * g_targ).sum(dim=-1)
            batch_rms = torch.sqrt((sq_n * w_v).sum() / denom_v + 1e-10)
            has_v = w_v.sum() > 0.5
            new_rms = torch.where(
                self.sob_rms_init_t,
                0.98 * self.sob_grad_rms_t + 0.02 * batch_rms,
                batch_rms,
            )
            self.sob_grad_rms_t.copy_(torch.where(has_v, new_rms, self.sob_grad_rms_t))
            self.sob_rms_init_t.logical_or_(has_v)

    @torch.no_grad()
    def _v5_copy_rollout_to_inbox(self, *, do_sobolev: bool, do_td_lam: bool) -> None:
        assert self.v5_collector is not None
        vc = self.v5_collector
        tot_fresh = vc.h * vc.w
        tot_sob = vc.h_keep * vc.w
        ib = self.v5_inbox
        ib["aobs"][:tot_fresh].copy_(vc.aobs_all[: vc.h].reshape(tot_fresh, -1))
        ib["cobs"][:tot_fresh].copy_(vc.cobs_all[: vc.h].reshape(tot_fresh, -1))
        ib["act"][:tot_fresh].copy_(vc.act_all[: vc.h].reshape(tot_fresh, -1))
        if do_td_lam:
            ib["td_target"][:tot_fresh].copy_(vc.td_target_all[: vc.h].reshape(tot_fresh))
            ib["td_valid"][:tot_fresh].copy_(vc.td_valid_all[: vc.h].reshape(tot_fresh))
        if do_sobolev:
            ib["sob_cobs"].copy_(vc.cobs_all[: vc.h_keep].reshape(tot_sob, -1))
            ib["sob_act"].copy_(vc.act_all[: vc.h_keep].reshape(tot_sob, -1))
            ib["sob_ga"].copy_(vc.sob_ga_all.reshape(tot_sob, -1))
            ib["sob_valid"].copy_(vc.sob_valid_all.reshape(tot_sob))

    @torch.no_grad()
    def _v5_update_sob_rms(self, sob_ga: torch.Tensor, sob_valid: torch.Tensor) -> None:
        if not self.args.sobolev_rel_norm:
            return
        w_v = sob_valid.float()
        denom_v = w_v.sum().clamp_min(1.0)
        sq_n = (sob_ga * sob_ga).sum(dim=-1)
        batch_rms = torch.sqrt((sq_n * w_v).sum() / denom_v + 1e-10)
        has_v = w_v.sum() > 0.5
        new_rms = torch.where(
            self.sob_rms_init_t,
            0.98 * self.sob_grad_rms_t + 0.02 * batch_rms,
            batch_rms,
        )
        self.sob_grad_rms_t.copy_(torch.where(has_v, new_rms, self.sob_grad_rms_t))
        self.sob_rms_init_t.logical_or_(has_v)

    @torch.no_grad()
    def _one_critic_td_update_v5(
        self,
        u_idx: int,
        *,
        add_sobolev: bool = False,
        use_inbox: bool = False,
        td_buf: dict[str, torch.Tensor] | None = None,
    ) -> None:
        assert self.v5_collector is not None and self.ws_c_lam is not None
        assert self.c_lam_loss_out is not None and self.q_lam_mean_out is not None
        vc = self.v5_collector
        tb = self.td_buf if td_buf is None else td_buf
        td_mode = str(getattr(self.args, "v5_td_mode", "blend"))
        w_lam_cfg = float(getattr(self.args, "td_lam_weight", 0.5))
        if td_mode == "alternate" and 0.0 < w_lam_cfg < 1.0:
            # 2x faster Critic TD: alternate full Replay 1-step TD vs full Fresh Soft-TD(lambda)!
            do_lam = (u_idx % 2) == 1
            w_lam = 1.0 if do_lam else 0.0
            w_rep = 0.0 if do_lam else 1.0
        else:
            w_lam = w_lam_cfg
            w_rep = max(0.0, 1.0 - w_lam)

        self.fast_critic.pack.zero_grad()
        if w_rep > 0.0:
            self.inv_rew_denom_t[0].copy_(self.reward_normalizer.get_scale())
            self.eps_td.normal_()
            next_act, next_logp = self.fast_actor.sample_fwd(tb["next_aobs"], self.eps_td, self.ws_a_td)
            torch.mul(next_logp, self.alpha_t[0], out=self.ent_td)
            next_logits = self.fast_critic.forward_logits(
                tb["next_cobs"], next_act, self.ws_ct_td, use_target=True
            )
            use_gn = self.replay.n_step > 1
            self.fast_critic.td_fwd_bwd(
                tb["cobs"],
                tb["action"],
                next_logits,
                tb["reward"],
                tb["done"],
                tb["trunc_boot"],
                self.ent_td,
                self.inv_rew_denom_t,
                self.c_loss_out,
                self.q_mean_out,
                self.ws_c_td,
                gamma=self.args.gamma,
                loss_weight=w_rep,
                gamma_n=tb["gamma_n"] if use_gn else None,
                td_abs_out=self.td_abs_buf,
            )
            if self.td_abs_buf is not None:
                self.replay.update_priorities(
                    tb["_flat_idx"],
                    self.td_abs_buf,
                    alpha=float(getattr(self.args, "replay_per_alpha", 0.6)),
                )

        if w_lam > 0.0:
            tot_fresh = vc.h * vc.w
            bl = self.v5_b_lam
            lam_u = (u_idx // 2) if (td_mode == "alternate" and 0.0 < w_lam_cfg < 1.0) else u_idx
            n_slots_lam = max(tot_fresh // bl, 1)
            l0 = (lam_u % n_slots_lam) * bl
            l1 = l0 + bl
            if use_inbox:
                c_sl = self.v5_inbox["cobs"][l0:l1]
                a_sl = self.v5_inbox["act"][l0:l1]
                y_sl = self.v5_inbox["td_target"][l0:l1]
                v_sl = self.v5_inbox["td_valid"][l0:l1]
            else:
                c_sl = vc.cobs_all[: vc.h].reshape(tot_fresh, -1)[l0:l1]
                a_sl = vc.act_all[: vc.h].reshape(tot_fresh, -1)[l0:l1]
                y_sl = vc.td_target_all[: vc.h].reshape(tot_fresh)[l0:l1]
                v_sl = vc.td_valid_all[: vc.h].reshape(tot_fresh)[l0:l1]
            self.fast_critic.target_val_fwd_bwd(
                c_sl,
                a_sl,
                y_sl,
                self.c_lam_loss_out,
                self.q_lam_mean_out,
                self.ws_c_lam,
                loss_weight=w_lam,
                valid_mask=v_sl,
            )
            if w_rep <= 0.0:
                self.c_loss_out.copy_(self.c_lam_loss_out)
                self.q_mean_out.copy_(self.q_lam_mean_out)

        if add_sobolev:
            tot_sob = vc.h_keep * vc.w
            bs = self.v5_b_sob
            n_slots_sob = max(tot_sob // bs, 1)
            s0 = (u_idx % n_slots_sob) * bs
            s1 = s0 + bs
            if use_inbox:
                sc_sl = self.v5_inbox["sob_cobs"][s0:s1]
                sa_sl = self.v5_inbox["sob_act"][s0:s1]
                sg_sl = self.v5_inbox["sob_ga"][s0:s1]
                sv_sl = self.v5_inbox["sob_valid"][s0:s1]
            else:
                sc_sl = vc.cobs_all[: vc.h_keep].reshape(tot_sob, -1)[s0:s1]
                sa_sl = vc.act_all[: vc.h_keep].reshape(tot_sob, -1)[s0:s1]
                sg_sl = vc.sob_ga_all.reshape(tot_sob, -1)[s0:s1]
                sv_sl = vc.sob_valid_all.reshape(tot_sob)[s0:s1]
            g_scale = self.sob_grad_rms_t if self.args.sobolev_rel_norm else None
            if self.sob_mode == "dir1st":
                assert self.ws_c_dir_sob is not None
                self.fast_critic.sobolev_1st_dir_bwd(
                    sc_sl,
                    sa_sl,
                    sg_sl,
                    sv_sl,
                    g_scale,
                    self.ws_c_dir_sob,
                    lambda_a=self.args.lambda_a,
                    eps=float(getattr(self.args, "sob_dir_eps", 0.03)),
                    orth_weight=float(getattr(self.args, "sob_dir_orth_w", 2.0)),
                    huber_delta=self.args.sobolev_huber_delta,
                    loss_out=self.sob_loss_out,
                    cos_out=self.sob_cos_out,
                    gpred_out=self.sob_gpred_out,
                    gtarg_out=self.sob_gtarg_out,
                )
            else:
                assert self.ws_c_sob is not None
                self.fast_critic.sobolev_huber_bwd(
                    sc_sl,
                    sa_sl,
                    sg_sl,
                    sv_sl,
                    g_scale,
                    self.ws_c_sob,
                    lambda_a=self.args.lambda_a,
                    huber_delta=self.args.sobolev_huber_delta,
                    loss_out=self.sob_loss_out,
                    cos_out=self.sob_cos_out,
                    gpred_out=self.sob_gpred_out,
                    gtarg_out=self.sob_gtarg_out,
                )
            bad = (~torch.isfinite(self.c_loss_out[0])) | (~torch.isfinite(self.sob_loss_out))
            if w_lam > 0.0:
                bad = bad | (~torch.isfinite(self.c_lam_loss_out[0]))
            self.found_inf_c[0].copy_(bad.float())
        else:
            bad = ~torch.isfinite(self.c_loss_out[0])
            if w_lam > 0.0:
                bad = bad | (~torch.isfinite(self.c_lam_loss_out[0]))
            self.found_inf_c[0].copy_(bad.float())

        self.fast_critic.pack.step(found_inf=self.found_inf_c, do_renorm=True, do_polyak=True)

    @torch.no_grad()
    def _run_iter_body_v5(self, *, do_sobolev: bool, overlap: bool = False) -> None:
        assert self.v5_collector is not None
        vc = self.v5_collector
        u_steps = int(self.args.updates_per_step)
        pf = max(int(self.args.policy_freq), 1)
        do_td_lam = float(getattr(self.args, "td_lam_weight", 0.5)) > 0.0
        sob_all_u = bool(getattr(self.args, "v5_sob_all_updates", True))
        actor_fresh = float(getattr(self.args, "actor_fresh_frac", 0.0)) > 0.0
        tot_fresh = vc.h * vc.w
        v6 = self.v6_hybrid
        phys_mode = str(getattr(self.args, "v6_phys_mode", "decoupled"))
        # For V6 with critic_sob_every > 1, always keep rollout sob_ga_all fresh when use_sobolev=True
        rollout_do_sob = self.use_sobolev if v6 else do_sobolev

        if overlap:
            main_stream = torch.cuda.current_stream(self.device)
            # 1. Commit PREVIOUS rollout outputs to Replay/Norms/Inbox & snapshot weights BEFORE fork!
            vc.commit_to_replay_and_norms(push_replay=True)
            self._v5_copy_rollout_to_inbox(do_sobolev=do_sobolev, do_td_lam=do_td_lam)
            if do_sobolev:
                self._v5_update_sob_rms(self.v5_inbox["sob_ga"], self.v5_inbox["sob_valid"])
            if v6:
                assert vc.phys_g_flat is not None and self.v6_g_actor_inbox is not None and self.v6_phys_valid_inbox is not None
                self.v6_g_actor_inbox.copy_(vc.phys_g_flat)
                self.v6_phys_valid_inbox.copy_(vc.phys_valid_frac_out)
            self.fast_actor.snapshot_for_sobolev()
            self.fast_critic.snapshot_target_for_sobolev()
            self.v5_rscale_snap.copy_(self.reward_normalizer.get_scale())
            self.v5_alpha_snap.copy_(self.alpha_t[0])
            self.ev_col_done.record(main_stream)

            # 2. Launch NEXT Rollout-as-Collect + All-Step Sobolev (+ V6 Direct Phys Grad) CONCURRENTLY on stream_phys!
            with torch.cuda.stream(self.stream_phys):
                self.stream_phys.wait_event(self.ev_col_done)
                vc.rollout_collect_and_bwd(
                    self.v5_alpha_snap,
                    self.v5_rscale_snap,
                    do_sobolev=rollout_do_sob,
                    do_td_lam=do_td_lam,
                    do_actor_phys=v6,
                    use_snapshot=True,
                    deterministic=False,
                    push_replay=False,
                    defer_commit=True,
                )
                self.ev_sob_done.record(self.stream_phys)

            # 3. Single batched Replay gather for ALL U updates + decoupled phys step + U updates CONCURRENTLY!
            if v6 and phys_mode == "decoupled":
                assert self.v6_g_actor_inbox is not None and self.v6_phys_valid_inbox is not None
                self._apply_v6_decoupled_phys_step(self.v6_g_actor_inbox, self.v6_phys_valid_inbox)

            assert self.td_all_buf is not None and self.td_slices is not None
            self.replay.sample_into(self.td_all_buf, include_phys=False, groups=u_steps)
            did_blend = False
            for u in range(u_steps):
                tb_u = self.td_slices[u]
                if (u % pf) == 0:
                    use_blend = v6 and (phys_mode == "blend") and (not did_blend)
                    bg = self.v6_g_actor_inbox if use_blend else None
                    bv = self.v6_phys_valid_inbox if use_blend else None
                    if use_blend:
                        did_blend = True
                    if actor_fresh and ((u // pf) % 2 == 1) and tot_fresh >= self.b_td:
                        a0 = (u * self.b_td) % max(tot_fresh - self.b_td + 1, 1)
                        self._one_actor_update(
                            self.v5_inbox["aobs"][a0 : a0 + self.b_td],
                            self.v5_inbox["cobs"][a0 : a0 + self.b_td],
                            blend_phys_g=bg,
                            blend_valid=bv,
                            td_buf=tb_u,
                        )
                    else:
                        self._one_actor_update(blend_phys_g=bg, blend_valid=bv, td_buf=tb_u)
                add_sob = do_sobolev and (sob_all_u or u == u_steps - 1)
                self._one_critic_td_update_v5(u, add_sobolev=add_sob, use_inbox=True, td_buf=tb_u)

            main_stream.wait_event(self.ev_sob_done)
            return

        # Sequential single-stream V5 / V6 path (100% fresh online Actor, zero snapshot staleness!)
        rscale = self.reward_normalizer.get_scale()
        vc.rollout_collect_and_bwd(
            self.alpha_t[0],
            rscale,
            do_sobolev=rollout_do_sob,
            do_td_lam=do_td_lam,
            do_actor_phys=v6,
            use_snapshot=False,
            deterministic=False,
            push_replay=True,
            defer_commit=False,
        )
        if do_sobolev:
            self._v5_update_sob_rms(vc.sob_ga_all, vc.sob_valid_all)

        if v6 and phys_mode == "decoupled":
            assert vc.phys_g_flat is not None
            self._apply_v6_decoupled_phys_step(vc.phys_g_flat, vc.phys_valid_frac_out)

        assert self.td_all_buf is not None and self.td_slices is not None
        self.replay.sample_into(self.td_all_buf, include_phys=False)
        did_blend = False
        for u in range(u_steps):
            tb_u = self.td_slices[u]
            if (u % pf) == 0:
                use_blend = v6 and (phys_mode == "blend") and (not did_blend)
                bg = vc.phys_g_flat if use_blend else None
                bv = vc.phys_valid_frac_out if use_blend else None
                if use_blend:
                    did_blend = True
                if actor_fresh and ((u // pf) % 2 == 1) and tot_fresh >= self.b_td:
                    a0 = (u * self.b_td) % max(tot_fresh - self.b_td + 1, 1)
                    self._one_actor_update(
                        vc.aobs_all[: vc.h].reshape(tot_fresh, -1)[a0 : a0 + self.b_td],
                        vc.cobs_all[: vc.h].reshape(tot_fresh, -1)[a0 : a0 + self.b_td],
                        blend_phys_g=bg,
                        blend_valid=bv,
                        td_buf=tb_u,
                    )
                else:
                    self._one_actor_update(blend_phys_g=bg, blend_valid=bv, td_buf=tb_u)
            add_sob = do_sobolev and (sob_all_u or u == u_steps - 1)
            self._one_critic_td_update_v5(u, add_sobolev=add_sob, use_inbox=False, td_buf=tb_u)

    @torch.no_grad()
    def _run_iter_body(self, *, do_sobolev: bool, overlap: bool) -> None:
        if self.v5_mode:
            self._run_iter_body_v5(do_sobolev=do_sobolev, overlap=overlap)
            return
        assert self.collector is not None
        u_steps = int(self.args.updates_per_step)
        pf = max(int(self.args.policy_freq), 1)
        main_stream = torch.cuda.current_stream(self.device)

        # Phase A: Collect 1 vectorized transition across num_envs (also updates obs_norm!)
        self.collector.step(random_actions=False)

        if do_sobolev and overlap:
            self.fast_actor.snapshot_for_sobolev()
            self.fast_critic.snapshot_target_for_sobolev()
            self.ev_col_done.record(main_stream)

            with torch.cuda.stream(self.stream_phys):
                self.stream_phys.wait_event(self.ev_col_done)
                self._compute_sobolev_target_on_current_stream(use_snapshot=True)
                self.ev_sob_done.record(self.stream_phys)

            for u in range(u_steps - 1):
                self.replay.sample_into(self.td_buf, include_phys=False)
                if (u % pf) == 0:
                    self._one_actor_update()
                self._one_critic_td_update(add_sobolev=False)

            main_stream.wait_event(self.ev_sob_done)
            self.replay.sample_into(self.td_buf, include_phys=False)
            if ((u_steps - 1) % pf) == 0:
                self._one_actor_update()
            self._one_critic_td_update(add_sobolev=True)
        else:
            if do_sobolev:
                self._compute_sobolev_target_on_current_stream(use_snapshot=False)
            for u in range(u_steps):
                self.replay.sample_into(self.td_buf, include_phys=False)
                if (u % pf) == 0:
                    self._one_actor_update()
                self._one_critic_td_update(add_sobolev=(do_sobolev and u == u_steps - 1))

    def warmup_and_capture(self) -> float:
        t0 = time.perf_counter()
        if self.v5_mode:
            assert self.v5_collector is not None
            n_wu = max(int(self.args.warmup_collect), 2)
            do_td_lam = float(getattr(self.args, "td_lam_weight", 0.5)) > 0.0
            rscale = self.reward_normalizer.get_scale()
            for iw in range(n_wu):
                is_last = (iw == n_wu - 1)
                self.v5_collector.rollout_collect_and_bwd(
                    self.alpha_t[0],
                    rscale,
                    do_sobolev=(is_last and self.use_sobolev),
                    do_td_lam=(is_last and do_td_lam),
                    do_actor_phys=(is_last and self.v6_hybrid),
                    use_snapshot=False,
                    deterministic=False,
                    push_replay=not is_last,
                    defer_commit=is_last and (self.args.mode == "graph_overlap"),
                )
                self.env_steps += self.args.num_envs * self.args.sobolev_horizon
        else:
            assert self.collector is not None
            for _ in range(max(int(self.args.warmup_collect), 1)):
                self.collector.step(random_actions=self.args.warmup_random)
                self.env_steps += self.args.num_envs
        torch.cuda.synchronize()

        if self.args.mode == "eager":
            return time.perf_counter() - t0

        overlap = (self.args.mode == "graph_overlap") and (self.use_sobolev or self.v6_hybrid)
        csob_every = max(int(getattr(self.args, "critic_sob_every", 1)), 1) if self.v6_hybrid else max(int(self.args.sobolev_every_iters), 1)
        need_sob_graph = self.use_sobolev
        need_td_graph = (not self.use_sobolev) or (csob_every > 1)
        td_overlap = overlap if self.v6_hybrid else False

        s_wu = torch.cuda.Stream(device=self.device)
        s_wu.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s_wu):
            if need_sob_graph:
                for _ in range(3):
                    self._run_iter_body(do_sobolev=True, overlap=overlap)
            if need_td_graph:
                for _ in range(3):
                    self._run_iter_body(do_sobolev=False, overlap=td_overlap)
        torch.cuda.current_stream(self.device).wait_stream(s_wu)
        torch.cuda.synchronize()

        if need_sob_graph:
            self._graph_sob = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_sob):
                self._run_iter_body(do_sobolev=True, overlap=overlap)

        if need_td_graph:
            self._graph_td = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_td):
                self._run_iter_body(do_sobolev=False, overlap=td_overlap)

        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def switch_stage2_physics(
        self, dt: float, substeps: int, max_iters: int, new_horizon: int = 0
    ) -> float:
        """Seamlessly switch physics engine (e.g. 10msx2 -> 5msx4) + optional progressive horizon expansion."""
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        self._graph_sob = None
        self._graph_td = None
        kw = dict(self._task_kw_base)
        kw["dt"] = float(dt)
        kw["substeps"] = int(substeps)
        kw["max_iterations"] = int(max_iters)
        if self.v5_mode:
            assert self.v5_collector is not None
            if new_horizon > 0 and int(new_horizon) != self.v5_collector.h:
                self.v5_collector.set_horizon(int(new_horizon))
            self.sim_collect = G1TaskEngine(
                self.args.num_envs, max_horizon=max(self.v5_collector.h, 1), **kw
            )
            self.sim_collect.warmup()
            if self.is_bones and self.bones_lib is not None:
                self.bones_lib.bind_engine(self.sim_collect)
            for k in range(self.v5_collector.h):
                self.sim_collect._get_tape_buf(self.v5_collector.w, k, self.device)
            self.sim_collect._get_adj_tot_scratch(self.v5_collector.w, self.device)
            self.v5_collector.sim = self.sim_collect
            # If overlap mode and horizon changed, prime 1 deferred rollout so inbox matches new_h!
            if (self.args.mode == "graph_overlap") and (new_horizon > 0):
                do_td_lam = float(getattr(self.args, "td_lam_weight", 0.0)) > 0.0
                self.v5_collector.rollout_collect_and_bwd(
                    self.alpha_t[0],
                    self.reward_normalizer.get_scale(),
                    do_sobolev=self.use_sobolev,
                    do_td_lam=do_td_lam,
                    do_actor_phys=self.v6_hybrid,
                    use_snapshot=False,
                    deterministic=False,
                    push_replay=False,
                    defer_commit=True,
                )
                torch.cuda.synchronize()
        else:
            self.sim_collect = G1TaskEngine(self.args.num_envs, max_horizon=0, **kw)
            if self.is_bones and self.bones_lib is not None:
                self.bones_lib.bind_engine(self.sim_collect)
            assert self.collector is not None
            self.collector.sim = self.sim_collect
            if self.use_sobolev and self.fast_sob is not None:
                self.sim_sob = G1TaskEngine(
                    self.args.sobolev_batch, max_horizon=max(self.args.sobolev_horizon, 1), **kw
                )
                self.sim_sob.warmup()
                for k in range(self.fast_sob.h):
                    self.sim_sob._get_tape_buf(self.fast_sob.b, k, self.device)
                self.sim_sob._get_adj_tot_scratch(self.fast_sob.b, self.device)
                self.fast_sob.sim = self.sim_sob

        if self.args.mode != "eager":
            overlap = (self.args.mode == "graph_overlap") and (self.use_sobolev or self.v6_hybrid)
            csob_every = max(int(getattr(self.args, "critic_sob_every", 1)), 1) if self.v6_hybrid else max(int(self.args.sobolev_every_iters), 1)
            need_sob_graph = self.use_sobolev
            need_td_graph = (not self.use_sobolev) or (csob_every > 1)
            td_overlap = overlap if self.v6_hybrid else False
            s_wu = torch.cuda.Stream(device=self.device)
            s_wu.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s_wu):
                if need_sob_graph:
                    for _ in range(2):
                        self._run_iter_body(do_sobolev=True, overlap=overlap)
                if need_td_graph:
                    for _ in range(2):
                        self._run_iter_body(do_sobolev=False, overlap=td_overlap)
            torch.cuda.current_stream(self.device).wait_stream(s_wu)
            torch.cuda.synchronize()
            if need_sob_graph:
                self._graph_sob = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph_sob):
                    self._run_iter_body(do_sobolev=True, overlap=overlap)
            if need_td_graph:
                self._graph_td = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph_td):
                    self._run_iter_body(do_sobolev=False, overlap=td_overlap)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def step_iter(self, it: int) -> None:
        csob_every = max(int(getattr(self.args, "critic_sob_every", 1)), 1) if self.v6_hybrid else max(int(self.args.sobolev_every_iters), 1)
        do_sob = self.use_sobolev and ((it - 1) % csob_every == 0)
        if self.args.mode == "eager":
            self._run_iter_body(do_sobolev=do_sob, overlap=False)
        else:
            if do_sob:
                assert self._graph_sob is not None
                self._graph_sob.replay()
            else:
                assert self._graph_td is not None
                self._graph_td.replay()
        if self.v5_mode:
            assert self.v5_collector is not None
            self.env_steps += self.args.num_envs * self.v5_collector.h
        else:
            self.env_steps += self.args.num_envs
        self.total_updates += self.args.updates_per_step

    def state_dict_compat(self, *, compact: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "cfg": asdict(self.cfg),
            "actor": self.actor_mod.state_dict(),
            "eval_actor": self.eval_actor_mod.state_dict() if self.eval_actor_mod is not None else None,
            "actor_obs_norm": self.actor_obs_norm.state_dict() if self.actor_obs_norm is not None else None,
            "log_temp": float(self.log_temp_t.item()),
            "sob_grad_rms": float(self.sob_grad_rms_t.item()),
            "total_updates": self.total_updates,
        }
        if not compact:
            d["critic"] = self.critic_mod.state_dict()
            d["target_critic"] = self.target_critic_mod.state_dict()
            d["critic_obs_norm"] = self.critic_obs_norm.state_dict() if self.critic_obs_norm is not None else None
            d["reward_normalizer"] = self.reward_normalizer.state_dict()
        return d

    def read_metrics(self) -> dict[str, float]:
        torch.cuda.synchronize()
        col_src = self.v5_collector if self.v5_mode else self.collector
        assert col_src is not None
        m = {
            "rew_mean": float(col_src.rew_mean_out.item()),
            "term_rate": float(col_src.term_rate_out.item()),
            "done_rate": float(col_src.done_rate_out.item()),
            "critic_loss": float(self.c_loss_out[0].item()),
            "q_mean": float(self.q_mean_out[0].item()),
            "actor_q": float(self.actor_q_out.item()),
            "entropy": float(self.ent_mean_out[0].item()),
            "alpha": float(self.alpha_t[0].item()),
        }
        sob_src = self.v5_collector if self.v5_mode else self.fast_sob
        if self.use_sobolev and sob_src is not None:
            m.update(
                {
                    "sobolev_loss": float(self.sob_loss_out.item()),
                    "sobolev_cos_sim": float(self.sob_cos_out.item()),
                    "sobolev_grad_norm_pred": float(self.sob_gpred_out.item()),
                    "sobolev_grad_norm_targ": float(self.sob_gtarg_out.item()),
                    "sobolev_clip_frac": float(sob_src.clip_frac_out.item()),
                    "sobolev_valid_frac": float(sob_src.valid_frac_out.item()),
                }
            )
        if self.v6_hybrid and self.v5_collector is not None:
            m["phys_gnorm"] = float(self.v6_phys_gnorm_out.item())
            m["phys_valid_frac"] = float(self.v5_collector.phys_valid_frac_out.item())
        return m


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GSAC V4 Roofline Full-Graph Trainer")
    ap.add_argument("--algo", default="gsac", choices=["gsac", "flashsac"])
    ap.add_argument("--mode", default="graph_overlap", choices=["eager", "graph_single", "graph_overlap"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clips", nargs="+", default=["all"])

    # Physics & Task
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument("--g1-model", default=str(DEFAULT_BAKED_NABLA))
    ap.add_argument("--nablamimic-dir", default=str(DEFAULT_NABLA_DIR))
    ap.add_argument("--bones-pt", default=None, help="Path to compact fp16 BONES-SEED .pt library")
    ap.add_argument("--goal-steps", type=int, default=4)
    ap.add_argument("--action-range", type=float, default=2.0)
    ap.add_argument("--actor-mean-scale", type=float, default=0.25)
    ap.add_argument("--log-std-min", type=float, default=-10.0)
    ap.add_argument("--log-std-max", type=float, default=2.0)
    ap.add_argument("--std-bias-init", type=float, default=0.4)
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=True)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--term-penalty", type=float, nargs=3, default=[2.0, 0.08, 0.10])
    ap.add_argument("--no-term-penalty", action="store_true")
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--short-long-ep", action="store_true", default=False)
    ap.add_argument("--reset-sampling", default="adaptive", choices=["uniform", "adaptive", "deficit"])
    ap.add_argument("--def-share", type=float, default=0.75)
    ap.add_argument("--fail-reset", type=float, default=0.25)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--no-obs-noise", action="store_true")
    ap.add_argument("--no-reset-noise", action="store_true")

    # V4 Observability & Representation
    ap.add_argument("--actor-obs-mode", default="deployable", choices=["full", "deployable"])
    ap.add_argument("--obs-hist", type=int, default=1)
    ap.add_argument("--ori-mode", default="full6d", choices=["full6d", "tilt_only"])
    ap.add_argument("--use-mberr", dest="use_mberr", action="store_true", default=False)
    ap.add_argument("--no-use-mberr", dest="use_mberr", action="store_false")
    ap.add_argument("--obs-norm", dest="obs_norm", action="store_true", default=False)
    ap.add_argument("--no-obs-norm", dest="obs_norm", action="store_false")
    ap.add_argument("--obs-norm-eps", type=float, default=1e-2)
    ap.add_argument("--sym", dest="sym", action="store_true", default=False)
    ap.add_argument("--no-sym", dest="sym", action="store_false")
    ap.add_argument("--dense-track-w", type=float, default=0.0)
    ap.add_argument("--dense-track-fade-iters", type=int, default=15000)

    # Collection & Updates
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--updates-per-step", type=int, default=4)
    ap.add_argument("--policy-freq", type=int, default=2)
    ap.add_argument("--replay-capacity", "--replay-cap", dest="replay_capacity", type=int, default=1_048_576)
    ap.add_argument("--warmup-collect", type=int, default=16)
    ap.add_argument("--warmup-random", action="store_true")

    # Schedule & Budget
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--max-wall-s", type=float, default=None, help="Stop once pure train wall_s >= limit")
    ap.add_argument("--max-wall-mins", type=float, default=None, help="Stop once pure train wall_s >= mins*60 (overrides --max-wall-s)")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-wall-s", type=float, nargs="*", default=[], help="Exact pure-train wall_s triggers")
    ap.add_argument("--ckpt-wall-mins", nargs="*", default=[], help="Wall-clock checkpoint times in minutes (comma or space separated)")
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ap.add_argument("--v-bound", action="store_true", default=False, help="Clamp Soft-TD(lambda) bootstrap & targets to [min_v, max_v]")
    ap.add_argument("--clip-end-boot", default="next", choices=["next", "pre"], help="Clip-end bootstrap mode")

    # Network & Optimizer
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=2e-5)
    ap.add_argument("--lr-warmup-steps", type=int, default=0)
    ap.add_argument("--lr-decay-steps", type=int, default=160000)
    ap.add_argument("--opt", default="adam", choices=["adam", "normuon"])
    ap.add_argument("--muon-lr-mult", type=float, default=1.0)
    ap.add_argument("--muon-steps", type=int, default=3)
    ap.add_argument("--actor-hidden", type=int, default=512)
    ap.add_argument("--critic-hidden", type=int, default=512)
    ap.add_argument("--actor-blocks", type=int, default=2)
    ap.add_argument("--critic-blocks", type=int, default=2)
    ap.add_argument("--critic-dist", default="c51", choices=["c51", "hlg"])
    ap.add_argument("--hlg-sigma-ratio", type=float, default=0.75)
    ap.add_argument("--zero-init-critic-head", action="store_true", default=False)
    ap.add_argument("--num-atoms", type=int, default=101)
    ap.add_argument("--critic-min-v", type=float, default=-5.0)
    ap.add_argument("--critic-max-v", type=float, default=5.0)
    ap.add_argument("--temp-init", type=float, default=0.01)
    ap.add_argument("--target-sigma", type=float, default=0.15)
    ap.add_argument("--critic-grad-clip", type=float, default=10.0)
    ap.add_argument("--actor-ema-tau", type=float, default=0.005)
    ap.add_argument("--ema-tau-start", type=float, default=None)
    ap.add_argument("--ema-ramp-steps", type=int, default=15000)

    # Sobolev
    ap.add_argument("--lambda-a", type=float, default=0.45)
    ap.add_argument("--sobolev-warmup", type=int, default=0)
    ap.add_argument("--sobolev-horizon", type=int, default=8)
    ap.add_argument("--sobolev-batch", type=int, default=1024)
    ap.add_argument("--sobolev-every-iters", type=int, default=1)
    ap.add_argument("--sobolev-huber-delta", type=float, default=1.0)
    ap.add_argument("--sobolev-rel-norm", action="store_true", default=True)
    ap.add_argument("--no-sobolev-rel-norm", dest="sobolev_rel_norm", action="store_false")
    ap.add_argument("--grad-q-agg", default="mean", choices=["mean", "min"])
    ap.add_argument("--actor-q-agg", default="mean", choices=["min", "mean"])
    ap.add_argument("--sob-clip", default="median", choices=["median", "rms"])
    ap.add_argument("--sobolev-kappa", type=float, default=3.0)
    ap.add_argument("--det-target-actor", action="store_true")

    # V5 Paradigm Upgrades: Rollout-as-Collect + All-Step Sobolev + Soft-TD(lambda) + 2-Stage Physics
    ap.add_argument("--v5-rollout-collect", action="store_true", default=False)
    ap.add_argument("--sob-keep", type=int, default=8)
    ap.add_argument("--td-lambda", type=float, default=0.95)
    ap.add_argument("--td-lam-weight", type=float, default=None)
    ap.add_argument("--v5-td-mode", default="blend", choices=["blend", "alternate"])
    ap.add_argument("--actor-fresh-frac", type=float, default=0.0)
    ap.add_argument("--v5-sob-all-updates", dest="v5_sob_all_updates", action="store_true", default=True)
    ap.add_argument("--no-v5-sob-all-updates", dest="v5_sob_all_updates", action="store_false")
    ap.add_argument("--eval-strict-5ms", action="store_true", default=False)
    ap.add_argument("--stage2-wall-s", type=float, default=0.0)
    ap.add_argument("--stage2-dt", type=float, default=0.005)
    ap.add_argument("--stage2-substeps", type=int, default=4)
    ap.add_argument("--stage2-max-iters", type=int, default=12)
    ap.add_argument("--stage2-horizon", type=int, default=0)

    # V6 GSAC-Hybrid & Roofline Algorithmic Upgrades
    ap.add_argument("--v6-hybrid", action="store_true", default=False)
    ap.add_argument("--v6-phys-mode", default="decoupled", choices=["decoupled", "blend"])
    ap.add_argument("--v6-phys-lr-mult", type=float, default=1.0)
    ap.add_argument("--v6-phys-beta", type=float, default=1.0)
    ap.add_argument("--v6-phys-grad-clip", type=float, default=10.0)
    ap.add_argument("--v6-phys-no-entropy", action="store_true", default=False)
    ap.add_argument("--critic-sob-every", type=int, default=1)
    ap.add_argument("--v6-phys-first-wall-s", type=float, default=0.0)
    ap.add_argument("--v6-phys-lr-start-mult", type=float, default=1.0)
    ap.add_argument("--v6-sac-lr-start-mult", type=float, default=1.0)
    ap.add_argument("--replay-nstep", type=int, default=1)
    ap.add_argument("--replay-hard-frac", type=float, default=0.0)
    ap.add_argument("--replay-tourn-k", type=int, default=4)
    ap.add_argument("--replay-per-alpha", type=float, default=0.6)
    ap.add_argument("--critic-tau-start", type=float, default=None)
    ap.add_argument("--critic-tau-ramp-steps", type=int, default=20000)
    # Route A: 1st-Order Central-Difference Directional Sobolev (zero 2nd-order dual backward!)
    ap.add_argument("--sob-mode", default="dual", choices=["dual", "dir1st"])
    ap.add_argument("--sob-dir-k", type=int, default=2)
    ap.add_argument("--sob-dir-eps", type=float, default=0.40)
    ap.add_argument("--sob-dir-orth-w", type=float, default=2.0)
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

    trainer = FastGSACTrainer(args)
    cap_s = trainer.warmup_and_capture()
    peak_vram_gb = round(torch.cuda.max_memory_allocated(trainer.device) / 1e9, 3)

    run_cfg: dict[str, Any] = {
        "args": vars(args),
        "actor_obs_dim": trainer.task.actor_obs_dim,
        "critic_obs_dim": trainer.task.critic_obs_dim,
        "action_dim": trainer.task.action_dim,
        "n_clips": trainer.task.n_clips,
        "n_frames": trainer.task.n_frames,
        "capture_s": round(cap_s, 3),
        "compile_s": round(cap_s, 3),
        "peak_vram_gb": peak_vram_gb,
        "replay_mb": round(trainer.replay.memory_bytes() / (1024.0 * 1024.0), 1),
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")
    tag = "GSAC-V6" if args.v6_hybrid else ("GSAC-V5" if args.v5_rollout_collect else "GSAC-V4")
    v6_str = (
        f" v6={args.v6_phys_mode}(lrM={args.v6_phys_lr_mult},beta={args.v6_phys_beta},csobE={args.critic_sob_every})"
        if args.v6_hybrid
        else ""
    )
    print(
        f"[{tag}] mode={args.mode} obs={args.actor_obs_mode}/h{args.obs_hist}/{args.ori_mode} "
        f"aobs={trainer.task.actor_obs_dim} cobs={trainer.task.critic_obs_dim} "
        f"mb={int(args.use_mberr)} norm={int(args.obs_norm)} sym={int(args.sym)} "
        f"dist={args.critic_dist}{args.num_atoms} opt={args.opt}(ns{args.muon_steps}) rst={args.reset_sampling} "
        f"dt={args.g1_dt}x{args.g1_substeps} W={args.num_envs} H={args.sobolev_horizon} "
        f"keep={getattr(trainer, 'v5_sob_keep', 1)} tdlam={args.td_lambda}(w={args.td_lam_weight}) "
        f"B_sob={getattr(trainer, 'v5_b_sob', args.sobolev_batch)} "
        f"lam={args.lambda_a}({args.sob_mode}){v6_str} clips={trainer.task.n_clips} "
        f"vbound={int(args.v_bound)} cend={args.clip_end_boot} "
        f"capture={cap_s:.2f}s peak_vram={peak_vram_gb:.2f}GB replay={run_cfg['replay_mb']}MB",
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

    train_wall_s = 0.0
    total_start = time.perf_counter()
    last_t = total_start
    last_it = 0
    final_it = 0

    def _save_ckpt(it_num: int, name: str | None = None, *, compact: bool = False) -> None:
        fname = f"{name}.pt" if name is not None else f"it_{it_num:06d}.pt"
        p = out_dir / "ckpt" / fname
        tmp = p.with_suffix(".tmp")
        pv_gb = round(torch.cuda.max_memory_allocated(trainer.device) / 1e9, 3)
        torch.save(
            {
                "iter": it_num,
                "updates": trainer.total_updates,
                "env_steps": trainer.env_steps,
                "wall_s": float(train_wall_s),
                "train_wall_s": float(train_wall_s),
                "compile_s": float(cap_s),
                "peak_vram_gb": float(pv_gb),
                "learner": trainer.state_dict_compat(compact=compact),
                "args": vars(args),
            },
            tmp,
        )
        tmp.replace(p)

    check_stride = 10 if trainer.v5_mode else 20
    for it in range(1, args.iters + 1):
        trainer.step_iter(it)
        final_it = it

        check_now = (it % check_stride == 0) or (it == 1) or (it == args.iters)
        if not check_now:
            continue

        # Update fading dense tracking aid weight (fixed GPU scalar, zero graph recapture)
        if trainer.dense_w_t is not None:
            fade = max(0.0, 1.0 - float(it) / float(max(args.dense_track_fade_iters, 1)))
            trainer.dense_w_t.fill_(float(args.dense_track_w) * fade)

        torch.cuda.synchronize()
        now = time.perf_counter()
        dt_block = now - last_t
        train_wall_s += dt_block
        ms_per_iter = 1000.0 * dt_block / max(it - last_it, 1)
        last_t = now
        last_it = it

        # Update Physics-First Dynamic Annealing scalars (zero graph recapture!)
        pf_wall = float(getattr(args, "v6_phys_first_wall_s", 0.0))
        if args.v6_hybrid and pf_wall > 0.0:
            frac = min(max(train_wall_s / pf_wall, 0.0), 1.0)
            # Smooth cosine ramp: phys_mult: start -> 1.0, sac_mult: start -> 1.0
            c = 0.5 * (1.0 - math.cos(math.pi * frac))
            p0 = float(getattr(args, "v6_phys_lr_start_mult", 1.0))
            s0 = float(getattr(args, "v6_sac_lr_start_mult", 1.0))
            trainer.v6_phys_mult_t.fill_(p0 + (1.0 - p0) * c)
            trainer.v6_sac_mult_t.fill_(s0 + (1.0 - s0) * c)

        if (not stage2_switched) and float(args.stage2_wall_s) > 0.0 and train_wall_s >= float(args.stage2_wall_s):
            stage2_switched = True
            recap_s = trainer.switch_stage2_physics(
                args.stage2_dt, args.stage2_substeps, args.stage2_max_iters, new_horizon=int(args.stage2_horizon)
            )
            h_now = trainer.v5_collector.h if trainer.v5_collector is not None else args.sobolev_horizon
            print(
                f"[{tag}] Stage-2 physics switch @ wall={train_wall_s:.1f}s -> "
                f"dt={args.stage2_dt}x{args.stage2_substeps} max_it={args.stage2_max_iters} H={h_now} (recap={recap_s:.2f}s)",
                flush=True,
            )
            last_t = time.perf_counter()

        hit_wall_trig = (next_trig_idx < len(wall_triggers)) and (train_wall_s >= wall_triggers[next_trig_idx])
        hit_ck_wall = (next_ck_idx < len(ckpt_sched)) and (train_wall_s >= ckpt_sched[next_ck_idx][0])
        hit_max_wall = (max_wall_lim is not None) and (train_wall_s >= float(max_wall_lim))
        do_eval = (trainer.sim_eval is not None) and (
            hit_wall_trig
            or hit_max_wall
            or (args.eval_every > 0 and ((it % args.eval_every == 0) or (it == args.iters)))
        )
        do_log = (
            do_eval
            or hit_wall_trig
            or hit_ck_wall
            or hit_max_wall
            or (it % args.log_every == 0)
            or (it == 1)
            or (it == args.iters)
        )
        do_ckpt = hit_wall_trig or hit_max_wall or (
            args.ckpt_every > 0 and ((it % args.ckpt_every == 0) or (it == args.iters))
        )

        trig_label = None
        if hit_wall_trig:
            trig_label = f"wall_{int(round(wall_triggers[next_trig_idx]))}s"
            while next_trig_idx < len(wall_triggers) and train_wall_s >= wall_triggers[next_trig_idx]:
                next_trig_idx += 1

        if do_log:
            metrics = trainer.read_metrics()
            peak_vram_gb = round(torch.cuda.max_memory_allocated(trainer.device) / 1e9, 3)
            rec: dict[str, Any] = {
                "iter": it,
                "updates": trainer.total_updates,
                "env_steps": trainer.env_steps,
                "wall_s": round(train_wall_s, 2),
                "train_wall_s": round(train_wall_s, 2),
                "compile_s": round(cap_s, 3),
                "peak_vram_gb": peak_vram_gb,
                "total_wall_s": round(time.perf_counter() - total_start, 2),
                "ms_per_iter": round(ms_per_iter, 2),
                "replay_size": min(trainer.env_steps, trainer.replay.capacity),
            }
            rec.update(metrics)
            if do_eval and trainer.sim_eval is not None:
                t_ev0 = time.perf_counter()
                ev = evaluate_40_clips(
                    trainer.actor_mod, trainer.task, trainer.sim_eval, obs_norm=trainer.actor_obs_norm
                )
                rec.update(ev)
                if trainer.eval_actor_mod is not None:
                    ev_ema = evaluate_40_clips(
                        trainer.eval_actor_mod,
                        trainer.task,
                        trainer.sim_eval,
                        obs_norm=trainer.actor_obs_norm,
                    )
                    rec["eval_ema_return"] = ev_ema["eval_return"]
                    rec["eval_ema_alive"] = ev_ema["eval_alive"]
                    rec["eval_ema_failed"] = ev_ema["eval_failed"]
                    rec["eval_ema_jerr"] = ev_ema["eval_jerr"]
                    rec["eval_ema_terms"] = ev_ema["eval_terms"]
                last_t = time.perf_counter()
                rec["eval_wall_s"] = round(last_t - t_ev0, 2)
            log_f.write(json.dumps(rec) + "\n")
            msg = (
                f"[gsac-v4] it={it:5d} upd={trainer.total_updates:6d} steps={trainer.env_steps/1e6:6.2f}M "
                f"wall={train_wall_s:6.1f}s ({ms_per_iter:5.1f}ms/it) "
                f"rew={rec['rew_mean']:.3f} q={rec['q_mean']:.3f} a={rec['alpha']:.4f} c={rec['critic_loss']:.3f} "
                f"vram={peak_vram_gb:.2f}GB"
            )
            if "sobolev_cos_sim" in rec:
                msg += (
                    f" sob={rec['sobolev_loss']:.3f} cos={rec['sobolev_cos_sim']:.3f} "
                    f"|gP|={rec['sobolev_grad_norm_pred']:.3f} |gT|={rec['sobolev_grad_norm_targ']:.3f}"
                )
            if "phys_gnorm" in rec:
                msg += f" |gPhys|={rec['phys_gnorm']:.3f} pv={rec['phys_valid_frac']:.2f}"
            if "eval_return" in rec:
                msg += (
                    f" | EVAL ret={rec['eval_return']:.4f} al={rec['eval_alive']:.4f} "
                    f"j={rec['eval_jerr']:.4f}"
                )
                if "eval_ema_return" in rec:
                    msg += (
                        f" (EMA ret={rec['eval_ema_return']:.4f} "
                        f"al={rec['eval_ema_alive']:.4f} j={rec['eval_ema_jerr']:.4f})"
                    )
            print(msg, flush=True)

        if hit_ck_wall:
            while next_ck_idx < len(ckpt_sched) and train_wall_s >= ckpt_sched[next_ck_idx][0]:
                tag_ck = ckpt_sched[next_ck_idx][1]
                _save_ckpt(it, tag_ck, compact=True)
                print(f"[{tag}] saved wall-clock ckpt {tag_ck}.pt @ wall={train_wall_s:.1f}s it={it}", flush=True)
                next_ck_idx += 1
            last_t = time.perf_counter()
        if do_ckpt:
            _save_ckpt(it, trig_label)
            last_t = time.perf_counter()

        if hit_max_wall:
            break

    torch.cuda.synchronize()
    _save_ckpt(final_it, "final")
    run_cfg["train_wall_s"] = round(train_wall_s, 3)
    run_cfg["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(trainer.device) / 1e9, 3)
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")
    log_f.close()
    (out_dir / "DONE").write_text("done\n")


if __name__ == "__main__":
    main()
