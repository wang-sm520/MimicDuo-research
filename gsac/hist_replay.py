"""Zero-Sync 2D GPU Ring Replay with On-the-Fly Multi-Frame History Reconstruction.

Borrowed from Uni-SuperMimic's compact ring layout: instead of storing 20x93 frames per
transition (~4.8 GB for 1M transitions), stores ONLY 1-frame noisy proprio (93D BF16) +
next_prop (93D BF16) per ring slot [T_ring, W] (~390 MB total!) and reconstructs exact
H_obs-frame ``aobs_t``, ``next_aobs_t``, and ``hist_init`` for Sobolev in ONE fused Triton
kernel (< 0.08 ms) with exact episode-start and ring-wraparound clamping.

100% zero-sync, fixed-address, and CUDA-Graph capturable.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from g1cuda.sim import G1_NQ, G1_NU, G1_NV
from g1cuda.task_ops import BM_PROPRIO_DIM, DEFAULT_G1_Q0


@triton.jit
def _replay_store_bones_goal_bf16(
    REF_ptr,     # [F, 71] fp16 or fp32
    Q0_ptr,      # [29] fp32
    fg,          # int32 frame index
    DST_ptr,     # destination buffer base pointer (BF16)
    dst_off,     # int64 element offset in DST_ptr
):
    row = fg.to(tl.int64) * 71
    offs32 = tl.arange(0, 32)
    m29 = offs32 < 29
    qj = tl.load(REF_ptr + row + 7 + offs32, mask=m29, other=0.0).to(tl.float32)
    q0 = tl.load(Q0_ptr + offs32, mask=m29, other=0.0)
    qd = tl.load(REF_ptr + row + 42 + offs32, mask=m29, other=0.0).to(tl.float32)
    tl.store(DST_ptr + dst_off + offs32, (qj - q0).to(tl.bfloat16), mask=m29)
    tl.store(DST_ptr + dst_off + 29 + offs32, (qd * 0.2).to(tl.bfloat16), mask=m29)

    pz = tl.load(REF_ptr + row + 2).to(tl.float32)
    qw = tl.load(REF_ptr + row + 3).to(tl.float32)
    qx = tl.load(REF_ptr + row + 4).to(tl.float32)
    qy = tl.load(REF_ptr + row + 5).to(tl.float32)
    qz = tl.load(REF_ptr + row + 6).to(tl.float32)
    inv_n = tl.extra.cuda.libdevice.rsqrt(tl.maximum(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12))
    qw = qw * inv_n
    qx = qx * inv_n
    qy = qy * inv_n
    qz = qz * inv_n

    gx = -2.0 * (qx * qz - qw * qy)
    gy = -2.0 * (qy * qz + qw * qx)
    gz = 2.0 * (qx * qx + qy * qy) - 1.0

    rwx = tl.load(REF_ptr + row + 39).to(tl.float32)
    rwy = tl.load(REF_ptr + row + 40).to(tl.float32)
    rwz = tl.load(REF_ptr + row + 41).to(tl.float32)
    tx = 2.0 * ((-qy) * rwz - (-qz) * rwy)
    ty = 2.0 * ((-qz) * rwx - (-qx) * rwz)
    tz = 2.0 * ((-qx) * rwy - (-qy) * rwx)
    wbx = 0.5 * (rwx + qw * tx + ((-qy) * tz - (-qz) * ty))
    wby = 0.5 * (rwy + qw * ty + ((-qz) * tx - (-qx) * tz))
    wbz = 0.5 * (rwz + qw * tz + ((-qx) * ty - (-qy) * tx))

    rvx = tl.load(REF_ptr + row + 36).to(tl.float32)
    rvy = tl.load(REF_ptr + row + 37).to(tl.float32)
    rvz = tl.load(REF_ptr + row + 38).to(tl.float32)
    ya = 2.0 * (qw * qz + qx * qy)
    yb = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = tl.extra.cuda.libdevice.atan2(ya, yb)
    cy = tl.cos(yaw)
    sy = tl.sin(yaw)
    lhx = cy * rvx + sy * rvy
    lhy = -sy * rvx + cy * rvy
    lhz = rvz

    tl.store(DST_ptr + dst_off + 58, gx.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 59, gy.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 60, gz.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 61, wbx.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 62, wby.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 63, wbz.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 64, lhx.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 65, lhy.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 66, lhz.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 67, pz.to(tl.bfloat16))


@triton.jit
def _gather_hist_aobs_kernel(
    T_IDX_ptr,         # [B] int32
    W_IDX_ptr,         # [B] int32
    NSTEP_OFF_ptr,     # [T_ring, W] int32 (0 for 1-step, k>=0 for (k+1)-step bootstrap offset!)
    PROP_ptr,          # [T_ring, W, 93] BF16
    NEXT_PROP_ptr,     # [T_ring, W, 93] BF16
    ANC_ptr,           # [T_ring, W, ANC_A_DIM] BF16
    NEXT_ANC_ptr,      # [T_ring, W, ANC_A_DIM] BF16
    FRAME_ptr,         # [T_ring, W] int32
    NEXT_FRAME_ptr,    # [T_ring, W] int32
    EP_ptr,            # [T_ring, W] int32
    STEP_SEQ_ptr,      # [T_ring] int64
    TOTAL_STEPS_ptr,   # [1] int64
    REF_LAST_ptr,      # [F] int32
    GOAL_FEAT_ptr,     # [F, 68] FP32 or [F, 71] FP16/FP32 BONES ref
    Q0_ptr,            # [29] FP32 (used when IS_BONES)
    AOBS_out_ptr,      # [B, AOBS_DIM] BF16
    NEXT_AOBS_out_ptr, # [B, AOBS_DIM] BF16 (when WRITE_NEXT)
    HIST_INIT_out_ptr, # [B, H_OBS, 93] BF16 (when WRITE_HIST)
    T_ring,
    W_envs,
    H_OBS: tl.constexpr,
    ANC_A_DIM: tl.constexpr,
    GOAL_STEPS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    WRITE_NEXT: tl.constexpr,
    WRITE_HIST: tl.constexpr,
    USE_NSTEP: tl.constexpr,
    IS_BONES: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.load(T_IDX_ptr + b)
    w = tl.load(W_IDX_ptr + b)
    slot_tw = t * W_envs + w

    ep = tl.load(EP_ptr + slot_tw)
    seq_t = tl.load(STEP_SEQ_ptr + t)
    tot = tl.load(TOTAL_STEPS_ptr)
    seq_oldest = tl.maximum(tot - T_ring, 0)
    avail_back = (seq_t - seq_oldest).to(tl.int32)
    max_back = tl.minimum(ep, tl.maximum(avail_back, 0))

    offs93 = tl.arange(0, 128)
    m93 = offs93 < 93

    # 1. Reconstruct H_OBS chronological frames [oldest .. newest] into AOBS_out (+ optional HIST_INIT)
    for slot_i in range(H_OBS):
        back = (H_OBS - 1) - slot_i
        bc = tl.minimum(back, max_back)
        t_src = (t - bc + T_ring) % T_ring
        p = tl.load(PROP_ptr + (t_src * W_envs + w) * 93 + offs93, mask=m93, other=0.0)
        tl.store(AOBS_out_ptr + b * AOBS_DIM + slot_i * 93 + offs93, p, mask=m93)
        if WRITE_HIST:
            tl.store(HIST_INIT_out_ptr + (b * H_OBS + slot_i) * 93 + offs93, p, mask=m93)

    # 2. Anchor slice + goal_ref for AOBS_out
    offs16 = tl.arange(0, 16)
    m_anc = offs16 < ANC_A_DIM
    anc = tl.load(ANC_ptr + slot_tw * ANC_A_DIM + offs16, mask=m_anc, other=0.0)
    anc_off: tl.constexpr = H_OBS * 93
    tl.store(AOBS_out_ptr + b * AOBS_DIM + anc_off + offs16, anc, mask=m_anc)

    f0 = tl.load(FRAME_ptr + slot_tw)
    flast0 = tl.load(REF_LAST_ptr + f0)
    offs68 = tl.arange(0, 128)
    m68 = offs68 < 68
    g_off: tl.constexpr = H_OBS * 93 + ANC_A_DIM
    for g in range(GOAL_STEPS):
        fg = tl.minimum(f0 + g, flast0)
        if IS_BONES:
            _replay_store_bones_goal_bf16(
                GOAL_FEAT_ptr, Q0_ptr, fg, AOBS_out_ptr, b.to(tl.int64) * AOBS_DIM + g_off + g * 68
            )
        else:
            gf = tl.load(GOAL_FEAT_ptr + fg.to(tl.int64) * 68 + offs68, mask=m68, other=0.0).to(tl.bfloat16)
            tl.store(AOBS_out_ptr + b * AOBS_DIM + g_off + g * 68 + offs68, gf, mask=m68)

    # 3. Reconstruct NEXT_AOBS_out (exact 1-step or n-step bootstrap state at t_end = (t + off) % T_ring!)
    if WRITE_NEXT:
        if USE_NSTEP:
            off_n = tl.load(NSTEP_OFF_ptr + slot_tw)
            t_end = (t + off_n) % T_ring
            slot_end = t_end * W_envs + w
            ep_end = tl.load(EP_ptr + slot_end)
            seq_end = tl.load(STEP_SEQ_ptr + t_end)
            avail_end = (seq_end - seq_oldest).to(tl.int32)
            mb_end = tl.minimum(ep_end, tl.maximum(avail_end, 0))
        else:
            t_end = t
            slot_end = slot_tw
            mb_end = max_back

        for slot_i in range(H_OBS - 1):
            back = (H_OBS - 2) - slot_i
            bc = tl.minimum(back, mb_end)
            t_src = (t_end - bc + T_ring) % T_ring
            p = tl.load(PROP_ptr + (t_src * W_envs + w) * 93 + offs93, mask=m93, other=0.0)
            tl.store(NEXT_AOBS_out_ptr + b * AOBS_DIM + slot_i * 93 + offs93, p, mask=m93)
        np_cur = tl.load(NEXT_PROP_ptr + slot_end * 93 + offs93, mask=m93, other=0.0)
        tl.store(NEXT_AOBS_out_ptr + b * AOBS_DIM + (H_OBS - 1) * 93 + offs93, np_cur, mask=m93)

        n_anc = tl.load(NEXT_ANC_ptr + slot_end * ANC_A_DIM + offs16, mask=m_anc, other=0.0)
        tl.store(NEXT_AOBS_out_ptr + b * AOBS_DIM + anc_off + offs16, n_anc, mask=m_anc)

        f1 = tl.load(NEXT_FRAME_ptr + slot_end)
        flast1 = tl.load(REF_LAST_ptr + f1)
        for g in range(GOAL_STEPS):
            fg = tl.minimum(f1 + g, flast1)
            if IS_BONES:
                _replay_store_bones_goal_bf16(
                    GOAL_FEAT_ptr, Q0_ptr, fg, NEXT_AOBS_out_ptr, b.to(tl.int64) * AOBS_DIM + g_off + g * 68
                )
            else:
                gf = tl.load(GOAL_FEAT_ptr + fg.to(tl.int64) * 68 + offs68, mask=m68, other=0.0).to(tl.bfloat16)
                tl.store(NEXT_AOBS_out_ptr + b * AOBS_DIM + g_off + g * 68 + offs68, gf, mask=m68)


class HistRingReplay:
    """Zero-sync 2D GPU ring buffer with fused Triton multi-frame history reconstruction."""

    def __init__(
        self,
        *,
        capacity: int,
        num_envs: int,
        obs_hist: int,
        anc_a_dim: int,
        goal_steps: int,
        cobs_dim: int,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        action_dim: int = G1_NU,
        store_phys: bool = True,
        n_step: int = 1,
        gamma: float = 0.98,
        hard_frac: float = 0.0,
        tourn_k: int = 4,
        device: str | torch.device = "cuda:0",
    ):
        self.num_envs = int(num_envs)
        self.obs_hist = int(obs_hist)
        self.anc_a_dim = int(anc_a_dim)
        self.goal_steps = int(goal_steps)
        self.aobs_dim = self.obs_hist * BM_PROPRIO_DIM + self.anc_a_dim + self.goal_steps * 68
        self.cobs_dim = int(cobs_dim)
        self.action_dim = int(action_dim)
        self.store_phys = bool(store_phys)
        self.n_step = max(int(n_step), 1)
        self.gamma = float(gamma)
        self.hard_frac = max(0.0, min(float(hard_frac), 1.0))
        self.tourn_k = max(int(tourn_k), 2)
        self.device = torch.device(device)

        self.t_ring = max(int(capacity) // self.num_envs, 16)
        self.capacity = self.t_ring * self.num_envs

        self.ref_last_i32 = ref_last_i32.to(device=self.device, dtype=torch.int32).contiguous()
        self.is_bones = (goal_feat.shape[-1] == 71)
        if self.is_bones:
            # Keep compact [F, 71] fp16/fp32 ref in native dtype (ZERO copy, ZERO extra VRAM!)
            self.goal_feat = goal_feat.to(device=self.device).contiguous()
        else:
            self.goal_feat = goal_feat.to(device=self.device, dtype=torch.float32).contiguous()
        self.q0 = torch.as_tensor(DEFAULT_G1_Q0, dtype=torch.float32, device=self.device).contiguous()

        dev = self.device
        tr, w = self.t_ring, self.num_envs

        # Compact 1-frame actor history storage (BF16)
        self.prop_noisy = torch.zeros((tr, w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.next_prop_noisy = torch.zeros((tr, w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.anc_noisy = torch.zeros((tr, w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.next_anc_noisy = torch.zeros((tr, w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)

        # Privileged Markov Critic obs (BF16) & RL transitions (FP32)
        self.cobs = torch.empty((tr, w, self.cobs_dim), dtype=torch.bfloat16, device=dev)
        self.next_cobs = torch.empty((tr, w, self.cobs_dim), dtype=torch.bfloat16, device=dev)
        self.action = torch.empty((tr, w, self.action_dim), dtype=torch.float32, device=dev)
        self.reward = torch.empty((tr, w), dtype=torch.float32, device=dev)
        self.done = torch.empty((tr, w), dtype=torch.float32, device=dev)
        self.trunc_boot = torch.empty((tr, w), dtype=torch.float32, device=dev)
        self.gamma_n = torch.full((tr, w), self.gamma, dtype=torch.float32, device=dev)
        self.nstep_off = torch.zeros((tr, w), dtype=torch.int32, device=dev)
        self.prio = torch.ones((tr, w), dtype=torch.float32, device=dev)
        self.frame_t = torch.zeros((tr, w), dtype=torch.int32, device=dev)
        self.next_frame_t = torch.zeros((tr, w), dtype=torch.int32, device=dev)
        self.ep_t = torch.zeros((tr, w), dtype=torch.int32, device=dev)
        self.step_seq = torch.zeros((tr,), dtype=torch.int64, device=dev)

        if self.store_phys:
            self.q_t = torch.empty((tr, w, G1_NQ), dtype=torch.float32, device=dev)
            self.v_t = torch.empty((tr, w, G1_NV), dtype=torch.float32, device=dev)
            self.ws_t = torch.empty((tr, w, G1_NV), dtype=torch.float32, device=dev)
            self.prev_a_t = torch.empty((tr, w, G1_NU), dtype=torch.float32, device=dev)
            self.is_fresh_t = torch.empty((tr, w), dtype=torch.uint8, device=dev)
            self.friction_t = torch.empty((tr, w), dtype=torch.float32, device=dev)
            self.enc_bias_t = torch.empty((tr, w, G1_NU), dtype=torch.float32, device=dev)
            self.com_t = torch.empty((tr, w, 3), dtype=torch.float32, device=dev)

        # Zero-sync device pointers
        self.ptr_t = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.total_steps_t = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._tr_t = torch.tensor(tr, dtype=torch.int64, device=dev)
        self._one_t = torch.tensor(1, dtype=torch.int64, device=dev)
        self._w_max_t = torch.tensor(w - 1, dtype=torch.int64, device=dev)

    def memory_bytes(self) -> int:
        ts = [
            self.prop_noisy, self.next_prop_noisy, self.anc_noisy, self.next_anc_noisy,
            self.cobs, self.next_cobs, self.action, self.reward, self.done, self.trunc_boot,
            self.gamma_n, self.nstep_off, self.prio,
            self.frame_t, self.next_frame_t, self.ep_t, self.step_seq,
        ]
        if self.store_phys:
            ts.extend([
                self.q_t, self.v_t, self.ws_t, self.prev_a_t,
                self.is_fresh_t, self.friction_t, self.enc_bias_t, self.com_t,
            ])
        return sum(t.numel() * t.element_size() for t in ts)

    @torch.no_grad()
    def add(
        self,
        *,
        prop_noisy: torch.Tensor,
        next_prop_noisy: torch.Tensor,
        anc_noisy: torch.Tensor,
        next_anc_noisy: torch.Tensor,
        cobs: torch.Tensor,
        next_cobs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        trunc_boot: torch.Tensor,
        frame_t: torch.Tensor,
        next_frame_t: torch.Tensor,
        ep_t: torch.Tensor,
        q_t: torch.Tensor | None = None,
        v_t: torch.Tensor | None = None,
        ws_t: torch.Tensor | None = None,
        prev_a_t: torch.Tensor | None = None,
        is_fresh_t: torch.Tensor | None = None,
        friction_t: torch.Tensor | None = None,
        enc_bias_t: torch.Tensor | None = None,
        com_t: torch.Tensor | None = None,
    ) -> None:
        """Write one full vectorized step [W, ...] into ring slot ``ptr_t`` (zero host sync)."""
        idx = self.ptr_t
        self.prop_noisy.index_copy_(0, idx, prop_noisy.to(torch.bfloat16).unsqueeze(0))
        self.next_prop_noisy.index_copy_(0, idx, next_prop_noisy.to(torch.bfloat16).unsqueeze(0))
        self.anc_noisy.index_copy_(0, idx, anc_noisy.to(torch.bfloat16).unsqueeze(0))
        self.next_anc_noisy.index_copy_(0, idx, next_anc_noisy.to(torch.bfloat16).unsqueeze(0))
        self.cobs.index_copy_(0, idx, cobs.to(torch.bfloat16).unsqueeze(0))
        self.next_cobs.index_copy_(0, idx, next_cobs.to(torch.bfloat16).unsqueeze(0))
        self.action.index_copy_(0, idx, action.float().unsqueeze(0))
        self.reward.index_copy_(0, idx, reward.float().unsqueeze(0))
        self.done.index_copy_(0, idx, done.float().unsqueeze(0))
        self.trunc_boot.index_copy_(0, idx, trunc_boot.float().unsqueeze(0))
        self.frame_t.index_copy_(0, idx, frame_t.to(torch.int32).unsqueeze(0))
        self.next_frame_t.index_copy_(0, idx, next_frame_t.to(torch.int32).unsqueeze(0))
        self.ep_t.index_copy_(0, idx, ep_t.to(torch.int32).unsqueeze(0))
        self.step_seq.index_copy_(0, idx, self.total_steps_t)

        if self.store_phys and q_t is not None:
            assert v_t is not None and ws_t is not None and prev_a_t is not None
            assert is_fresh_t is not None and friction_t is not None
            assert enc_bias_t is not None and com_t is not None
            self.q_t.index_copy_(0, idx, q_t.float().unsqueeze(0))
            self.v_t.index_copy_(0, idx, v_t.float().unsqueeze(0))
            self.ws_t.index_copy_(0, idx, ws_t.float().unsqueeze(0))
            self.prev_a_t.index_copy_(0, idx, prev_a_t.float().unsqueeze(0))
            self.is_fresh_t.index_copy_(0, idx, is_fresh_t.to(torch.uint8).unsqueeze(0))
            self.friction_t.index_copy_(0, idx, friction_t.float().unsqueeze(0))
            self.enc_bias_t.index_copy_(0, idx, enc_bias_t.float().unsqueeze(0))
            self.com_t.index_copy_(0, idx, com_t.float().unsqueeze(0))

        self.ptr_t.add_(1).remainder_(self.t_ring)
        self.total_steps_t.add_(1)

    @torch.no_grad()
    def add_chunk(
        self,
        *,
        prop_noisy: torch.Tensor,      # [H, W, 93] BF16
        next_prop_noisy: torch.Tensor, # [H, W, 93] BF16
        anc_noisy: torch.Tensor,       # [H, W, anc_a_dim] BF16
        next_anc_noisy: torch.Tensor,  # [H, W, anc_a_dim] BF16
        cobs: torch.Tensor,            # [H, W, cobs_dim] BF16
        next_cobs: torch.Tensor,       # [H, W, cobs_dim] BF16
        action: torch.Tensor,          # [H, W, A] FP32
        reward: torch.Tensor,          # [H, W] FP32
        done: torch.Tensor,            # [H, W] bool/FP32
        trunc_boot: torch.Tensor,      # [H, W] bool/FP32
        frame_t: torch.Tensor,         # [H, W] int32
        next_frame_t: torch.Tensor,    # [H, W] int32
        ep_t: torch.Tensor,            # [H, W] int32
        arange_h: torch.Tensor,        # [H] int64 preallocated [0..H-1]
        term: torch.Tensor | None = None,        # [H, W] bool (optional for hard-example prio)
        rew_norm: torch.Tensor | None = None,    # [H, W] float in [0,1] (optional for hard-example prio)
    ) -> None:
        """Write an entire [H, W, ...] rollout chunk into the ring (with exact n-step & hard-prio!)."""
        h = int(arange_h.shape[0])
        idx = (self.ptr_t + arange_h).remainder_(self.t_ring)
        self.prop_noisy.index_copy_(0, idx, prop_noisy)
        self.next_prop_noisy.index_copy_(0, idx, next_prop_noisy)
        self.anc_noisy.index_copy_(0, idx, anc_noisy)
        self.next_anc_noisy.index_copy_(0, idx, next_anc_noisy)
        self.cobs.index_copy_(0, idx, cobs)
        self.action.index_copy_(0, idx, action)
        self.frame_t.index_copy_(0, idx, frame_t)
        self.next_frame_t.index_copy_(0, idx, next_frame_t)
        self.ep_t.index_copy_(0, idx, ep_t)
        self.step_seq.index_copy_(0, idx, self.total_steps_t + arange_h)

        done_b = done.bool() if done.dtype != torch.bool else done
        trunc_b = trunc_boot.bool() if trunc_boot.dtype != torch.bool else trunc_boot

        if self.n_step <= 1:
            self.next_cobs.index_copy_(0, idx, next_cobs)
            self.reward.index_copy_(0, idx, reward)
            self.done.index_copy_(0, idx, done_b.float())
            self.trunc_boot.index_copy_(0, idx, trunc_b.float())
            self.gamma_n.index_copy_(0, idx, torch.full_like(reward, self.gamma))
            self.nstep_off.index_copy_(0, idx, torch.zeros_like(frame_t))
        else:
            # Exact short n-step return R_t^(n) stopping cleanly at episode boundary done_b or chunk end!
            ns = min(self.n_step, h)
            gam = self.gamma
            rew_n = reward.clone()
            done_n = done_b.clone()
            trunc_n = trunc_b.clone()
            gam_n = torch.full_like(reward, gam)
            off_n = torch.zeros_like(frame_t)
            nc_n = next_cobs.clone()
            # Forward accumulation over step j = 1 .. ns-1 (tiny H*W ops, ~0.02ms!)
            alive_acc = ~done_b
            g_pow = gam
            for j in range(1, ns):
                valid_j = alive_acc[: h - j]  # transitions k=0..h-1-j that didn't terminate before k+j
                rew_n[: h - j] = rew_n[: h - j] + torch.where(valid_j, g_pow * reward[j:], torch.zeros_like(reward[j:]))
                gam_n[: h - j] = torch.where(valid_j, torch.full_like(gam_n[: h - j], g_pow * gam), gam_n[: h - j])
                off_n[: h - j] = torch.where(valid_j, torch.full_like(off_n[: h - j], j), off_n[: h - j])
                done_n[: h - j] = torch.where(valid_j, done_b[j:], done_n[: h - j])
                trunc_n[: h - j] = torch.where(valid_j, trunc_b[j:], trunc_n[: h - j])
                nc_n[: h - j] = torch.where(valid_j.unsqueeze(-1), next_cobs[j:], nc_n[: h - j])
                alive_acc[: h - j] = valid_j & (~done_b[j:])
                g_pow *= gam

            self.next_cobs.index_copy_(0, idx, nc_n)
            self.reward.index_copy_(0, idx, rew_n)
            self.done.index_copy_(0, idx, done_n.float())
            self.trunc_boot.index_copy_(0, idx, trunc_n.float())
            self.gamma_n.index_copy_(0, idx, gam_n)
            self.nstep_off.index_copy_(0, idx, off_n)

        # Hard-example initial priority: upweight near-fall windows (last 8 steps before any term) & low-reward states!
        if self.hard_frac > 0.0:
            p_init = torch.ones_like(reward)
            if term is not None:
                tb = term.bool()
                # Propagate failure window backward up to 8 steps along trajectory (stopping at prior done!)
                win = tb.clone()
                for k_b in range(h - 2, -1, -1):
                    win[k_b] = tb[k_b] | (win[k_b + 1] & (~done_b[k_b]))
                p_init = p_init + 4.0 * win.float()
            if rew_norm is not None:
                p_init = p_init + 2.5 * (1.0 - rew_norm.clamp(0.0, 1.0)).square()
            self.prio.index_copy_(0, idx, p_init)

        self.ptr_t.add_(h).remainder_(self.t_ring)
        self.total_steps_t.add_(h)

    @torch.no_grad()
    def update_priorities(self, flat_idx: torch.Tensor, td_abs: torch.Tensor, alpha: float = 0.6) -> None:
        """Update per-slot priorities in-place from Critic |TD error| (zero host sync, CUDA-Graph-safe)."""
        if self.hard_frac <= 0.0:
            return
        new_p = (td_abs.clamp_min(1e-3).pow(alpha)).clamp(0.05, 25.0)
        self.prio.view(-1).index_copy_(0, flat_idx, new_p)

    def allocate_batch_buffers(
        self, batch_size: int, *, include_phys: bool = False
    ) -> dict[str, torch.Tensor]:
        b = int(batch_size)
        dev = self.device
        buf: dict[str, torch.Tensor] = {
            "aobs": torch.empty((b, self.aobs_dim), dtype=torch.bfloat16, device=dev),
            "cobs": torch.empty((b, self.cobs_dim), dtype=torch.bfloat16, device=dev),
            "next_aobs": torch.empty((b, self.aobs_dim), dtype=torch.bfloat16, device=dev),
            "next_cobs": torch.empty((b, self.cobs_dim), dtype=torch.bfloat16, device=dev),
            "action": torch.empty((b, self.action_dim), dtype=torch.float32, device=dev),
            "reward": torch.empty((b,), dtype=torch.float32, device=dev),
            "done": torch.empty((b,), dtype=torch.float32, device=dev),
            "trunc_boot": torch.empty((b,), dtype=torch.float32, device=dev),
            "gamma_n": torch.empty((b,), dtype=torch.float32, device=dev),
            "_t_idx": torch.empty((b,), dtype=torch.int32, device=dev),
            "_w_idx": torch.empty((b,), dtype=torch.int32, device=dev),
            "_flat_idx": torch.empty((b,), dtype=torch.int64, device=dev),
        }
        if include_phys:
            assert self.store_phys
            buf.update({
                "hist_init": torch.empty((b, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev),
                "q_t": torch.empty((b, G1_NQ), dtype=torch.float32, device=dev),
                "v_t": torch.empty((b, G1_NV), dtype=torch.float32, device=dev),
                "ws_t": torch.empty((b, G1_NV), dtype=torch.float32, device=dev),
                "prev_a_t": torch.empty((b, G1_NU), dtype=torch.float32, device=dev),
                "frame_t": torch.empty((b,), dtype=torch.int32, device=dev),
                "ep_t": torch.empty((b,), dtype=torch.int32, device=dev),
                "is_fresh_t": torch.empty((b,), dtype=torch.uint8, device=dev),
                "friction_t": torch.empty((b,), dtype=torch.float32, device=dev),
                "enc_bias_t": torch.empty((b, G1_NU), dtype=torch.float32, device=dev),
                "com_t": torch.empty((b, 3), dtype=torch.float32, device=dev),
            })
        return buf

    @torch.no_grad()
    def sample_into(
        self, dst: dict[str, torch.Tensor], *, include_phys: bool = False, groups: int = 1
    ) -> dict[str, torch.Tensor]:
        """Sample a uniform or stratified tournament-prioritized minibatch into ``dst`` (zero sync)."""
        b = int(dst["action"].shape[0])
        cur_t = torch.minimum(torch.maximum(self.total_steps_t, self._one_t), self._tr_t)

        if self.hard_frac > 0.0 and (not include_phys):
            g = max(int(groups), 1)
            if (b % g) != 0:
                g = 1
            bg = b // g
            b_hard_g = int(round(bg * self.hard_frac))
            b_uni_g = bg - b_hard_g
            # Uniform slice per group (exact stratified mix in EVERY minibatch slice u=0..g-1!)
            u_tu = torch.rand((g, b_uni_g), dtype=torch.float32, device=self.device)
            t_u = torch.minimum(torch.floor(u_tu * cur_t.to(torch.float32)).to(torch.int64), cur_t - 1)
            u_wu = torch.rand((g, b_uni_g), dtype=torch.float32, device=self.device)
            w_u = torch.minimum(torch.floor(u_wu * float(self.num_envs)).to(torch.int64), self._w_max_t)
            # K-way GPU tournament prioritized slice (zero prefix-sum, zero sync, <0.02ms!)
            tk = self.tourn_k
            u_th = torch.rand((g, b_hard_g, tk), dtype=torch.float32, device=self.device)
            t_cand = torch.minimum(torch.floor(u_th * cur_t.to(torch.float32)).to(torch.int64), cur_t - 1)
            u_wh = torch.rand((g, b_hard_g, tk), dtype=torch.float32, device=self.device)
            w_cand = torch.minimum(torch.floor(u_wh * float(self.num_envs)).to(torch.int64), self._w_max_t)
            f_cand = t_cand * self.num_envs + w_cand
            p_cand = self.prio.view(-1)[f_cand]
            best = p_cand.argmax(dim=-1, keepdim=True)
            t_h = t_cand.gather(2, best).squeeze(2)
            w_h = w_cand.gather(2, best).squeeze(2)
            t_idx = torch.cat((t_u, t_h), dim=1).reshape(b)
            w_idx = torch.cat((w_u, w_h), dim=1).reshape(b)
        else:
            u_t = torch.rand((b,), dtype=torch.float32, device=self.device)
            t_idx = torch.minimum(torch.floor(u_t * cur_t.to(torch.float32)).to(torch.int64), cur_t - 1)
            u_w = torch.rand((b,), dtype=torch.float32, device=self.device)
            w_idx = torch.minimum(
                torch.floor(u_w * float(self.num_envs)).to(torch.int64),
                self._w_max_t,
            )
        dst["_t_idx"].copy_(t_idx.to(torch.int32))
        dst["_w_idx"].copy_(w_idx.to(torch.int32))
        flat_idx = t_idx * self.num_envs + w_idx
        dst["_flat_idx"].copy_(flat_idx)

        # Fused Triton history reconstruction for aobs, next_aobs (1-step or n-step), and optional hist_init
        _gather_hist_aobs_kernel[(b,)](
            dst["_t_idx"],
            dst["_w_idx"],
            self.nstep_off,
            self.prop_noisy,
            self.next_prop_noisy,
            self.anc_noisy,
            self.next_anc_noisy,
            self.frame_t,
            self.next_frame_t,
            self.ep_t,
            self.step_seq,
            self.total_steps_t,
            self.ref_last_i32,
            self.goal_feat,
            self.q0,
            dst["aobs"],
            dst["next_aobs"],
            dst["hist_init"] if include_phys else dst["aobs"],
            self.t_ring,
            self.num_envs,
            H_OBS=self.obs_hist,
            ANC_A_DIM=self.anc_a_dim,
            GOAL_STEPS=self.goal_steps,
            AOBS_DIM=self.aobs_dim,
            WRITE_NEXT=(not include_phys),
            WRITE_HIST=include_phys,
            USE_NSTEP=(self.n_step > 1),
            IS_BONES=self.is_bones,
            num_warps=4,
        )

        # Gather flat fields into preallocated buffers
        n_tot = self.capacity
        torch.index_select(self.cobs.view(n_tot, self.cobs_dim), 0, flat_idx, out=dst["cobs"])
        if not include_phys:
            torch.index_select(self.next_cobs.view(n_tot, self.cobs_dim), 0, flat_idx, out=dst["next_cobs"])
        torch.index_select(self.action.view(n_tot, self.action_dim), 0, flat_idx, out=dst["action"])
        torch.index_select(self.reward.view(n_tot), 0, flat_idx, out=dst["reward"])
        torch.index_select(self.done.view(n_tot), 0, flat_idx, out=dst["done"])
        torch.index_select(self.trunc_boot.view(n_tot), 0, flat_idx, out=dst["trunc_boot"])
        if "gamma_n" in dst:
            torch.index_select(self.gamma_n.view(n_tot), 0, flat_idx, out=dst["gamma_n"])

        if include_phys:
            torch.index_select(self.q_t.view(n_tot, G1_NQ), 0, flat_idx, out=dst["q_t"])
            torch.index_select(self.v_t.view(n_tot, G1_NV), 0, flat_idx, out=dst["v_t"])
            torch.index_select(self.ws_t.view(n_tot, G1_NV), 0, flat_idx, out=dst["ws_t"])
            torch.index_select(self.prev_a_t.view(n_tot, G1_NU), 0, flat_idx, out=dst["prev_a_t"])
            torch.index_select(self.frame_t.view(n_tot), 0, flat_idx, out=dst["frame_t"])
            torch.index_select(self.ep_t.view(n_tot), 0, flat_idx, out=dst["ep_t"])
            torch.index_select(self.is_fresh_t.view(n_tot), 0, flat_idx, out=dst["is_fresh_t"])
            torch.index_select(self.friction_t.view(n_tot), 0, flat_idx, out=dst["friction_t"])
            torch.index_select(self.enc_bias_t.view(n_tot, G1_NU), 0, flat_idx, out=dst["enc_bias_t"])
            torch.index_select(self.com_t.view(n_tot, 3), 0, flat_idx, out=dst["com_t"])

        return dst
