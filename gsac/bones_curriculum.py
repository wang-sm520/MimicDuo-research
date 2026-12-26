"""G1CUDA Full-Library Real-Physics Exam, Beta-Thompson Failure Curriculum, Reverse Bisection & Carried States.

Adapted from MimicNow (`wm_screen.py`, `failure_segment_reset.py`, `masked_reset.py`) for SymSAPO (G1CUDA)
WITHOUT a World Model, LocalSearch, or ReplayArchive:
  1. `G1CudaFullLibraryExam`: sweeps ALL 129,487 BONES-SEED clips in REAL G1CUDA physics (4x5ms, zero noise,
     nominal friction=1.0, frame 0, deterministic policy) in ~12-16s on RTX 5090 (0.66 GB VRAM!).
     Records per-clip peak termination margin, anchored 14-body error peak, peak frame, per-bin peak margin,
     AND harvests real-physics carried states for every crossed 1s bin!
  2. `BonesFailureCurriculum`: 100% CUDA-Graph-capture-safe reset & evidence curriculum combining:
     - 1,024-cluster reference-rarity type-balanced base coverage (anti-forgetting across all 129k clips),
     - Beta-Thompson sampling over exam-flagged & recently-fallen bins with mirror-twin pooling (64,722 pairs),
       where ONLY frame-0 episodes count as valid passes and 50% of review resets start from frame 0,
     - Parallel reverse bisection `[lo, hi]` over run-up lead bins `[0..8]`,
     - Near-miss fractional hazard (`margin > 0.5`), target-window episode truncation, and real-physics carried states.
"""
from __future__ import annotations

import ctypes
import math
import time
from typing import Any

import numpy as np
import torch

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import BM_ANCHOR_DIM, BM_NUM_BODIES, BM_PROPRIO_DIM, BM_ROOT_ERR_DIM, G1TaskEngine
from nablamimic_pt.motion import BIN_SIZE, MAX_REWARD

TERM_HEIGHT = 0.25
TERM_TILT = 0.80
NEAR_MISS_START = 0.50
FALLS_TO_JOIN = 2.0
PREDECESSOR_PROB = 0.50
CARRY_SLOTS = 1 << 17  # 131,072 hashed bin slots (~27 MB VRAM!)
KD_OVER_KP_G1 = 2.0 / (10.0 * math.pi)  # exact G1 motor constant: 0.06366198


def _quat_wxyz_to_grav_and_wb(q_wxyz: torch.Tensor, w_world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From unit quat (w, x, y, z) and world angular velocity, return (R[2,:], R^T @ w_world)."""
    qn = q_wxyz / q_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    qw, qx, qy, qz = qn.unbind(-1)
    # Third row of R: R[2, :] = [2(xz - wy), 2(yz + wx), 1 - 2(x^2 + y^2)]
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    grav = torch.stack((r20, r21, r22), dim=-1)
    # R^T @ v = rotate v by conjugate(q) = (qw, -qx, -qy, -qz)
    q_xyz = torch.stack((-qx, -qy, -qz), dim=-1)
    t = 2.0 * torch.cross(q_xyz, w_world, dim=-1)
    wb = w_world + qw.unsqueeze(-1) * t + torch.cross(q_xyz, t, dim=-1)
    return grav, wb


@torch.no_grad()
def compute_bones_reference_clusters(
    bones_lib: Any,
    *,
    clusters: int = 1024,
    iters: int = 12,
    seed: int = 0,
    frame_chunk: int = 2_000_000,
    bin_chunk: int = 200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU k-means over per-bin reference kinematic features (MimicNow reference_rarity).

    Returns `(cluster_offset [K], cluster_size [K], cluster_order [N_valid_bins])` on GPU.
    """
    dev = bones_lib.device
    n_frames = int(bones_lib.n_frames)
    n_bins = int(bones_lib.n_bins)
    feat_dim = 1 + 3 + 1 + 1 + 3 + 29  # 38D

    sum_x = torch.zeros((n_bins, feat_dim), dtype=torch.float32, device=dev)
    cnt_x = torch.zeros((n_bins,), dtype=torch.float32, device=dev)

    for s in range(0, n_frames, frame_chunk):
        e = min(s + frame_chunk, n_frames)
        f_idx = torch.arange(s, e, dtype=torch.int64, device=dev)
        b_idx = bones_lib.frame_to_bin(f_idx)
        row = bones_lib.ref[s:e].float()
        pz = row[:, 2:3]
        grav, wb = _quat_wxyz_to_grav_and_wb(row[:, 3:7], row[:, 39:42])
        vh = row[:, 36:38].norm(dim=-1, keepdim=True)
        vz = row[:, 38:39]
        q = row[:, 7:36]
        feat = torch.cat((pz, grav, vh, vz, wb, q), dim=-1)
        sum_x.index_add_(0, b_idx, feat)
        cnt_x.index_add_(0, b_idx, torch.ones((e - s,), dtype=torch.float32, device=dev))

    valid_bins = (bones_lib.bin_valid_len_i32 > 0).nonzero(as_tuple=False).flatten()
    x = sum_x[valid_bins] / cnt_x[valid_bins].clamp_min(1.0).unsqueeze(-1)
    del sum_x, cnt_x
    x = (x - x.mean(dim=0)) / x.std(dim=0).clamp_min(1e-6)
    x[:, :9] *= 2.0  # exact MimicNow x2 root feature weight

    nv = int(valid_bins.shape[0])
    k = min(int(clusters), nv)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    init_idx = torch.randperm(nv, generator=gen)[:k].to(dev)
    c = x[init_idx].clone()
    lab = torch.empty((nv,), dtype=torch.long, device=dev)
    for _ in range(iters):
        for i in range(0, nv, bin_chunk):
            j = min(i + bin_chunk, nv)
            lab[i:j] = torch.cdist(x[i:j], c).argmin(dim=1)
        n_c = torch.bincount(lab, minlength=k).float()
        c.zero_().index_add_(0, lab, x)
        c.div_(n_c.clamp_min(1.0).unsqueeze(-1))
        empty = n_c == 0
        if bool(empty.any()):
            n_emp = int(empty.sum().item())
            c[empty] = x[torch.randint(nv, (n_emp,), generator=gen).to(dev)]

    order_local = torch.argsort(lab)
    size = torch.bincount(lab, minlength=k)
    keep = size > 0
    size_k = size[keep].to(torch.int64).contiguous()
    offset_k = (torch.cumsum(size_k, dim=0) - size_k).contiguous()
    order_bins = valid_bins[order_local].to(torch.int32).contiguous()
    del x, c, lab
    return offset_k, size_k, order_bins


@torch.no_grad()
def build_mirror_bin_map(bones_lib: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build mirror-twin bin mapping for `_M` clip pairs (64,722 pairs on BONES-SEED)."""
    dev = bones_lib.device
    names = bones_lib.names
    idx_map = {n: i for i, n in enumerate(names)}
    twin = torch.arange(len(names), dtype=torch.long, device=dev)
    pairs = [(idx_map[n[:-2]], i) for i, n in enumerate(names) if n.endswith("_M") and n[:-2] in idx_map]
    if pairs:
        p_t = torch.tensor(pairs, dtype=torch.long, device=dev)
        twin[p_t[:, 0]] = p_t[:, 1]
        twin[p_t[:, 1]] = p_t[:, 0]

    first_bin = bones_lib.clip_bin_offset_i32.long()
    last_bin = (first_bin + bones_lib.bins_per_clip_i32.long() - 1).clamp_min(0)
    b_clip = bones_lib.bin_clip_i32.long()
    local = torch.arange(bones_lib.n_bins, dtype=torch.long, device=dev) - first_bin[b_clip]
    other = twin[b_clip]
    m_bin = first_bin[other] + torch.minimum(local, last_bin[other] - first_bin[other])
    m_has = (other != b_clip).float()
    return m_bin.contiguous(), m_has.contiguous(), len(pairs)


class RealPhysicsCarryBank:
    """Compact hashed per-bin real-physics carried-state bank (~27 MB VRAM, 100% CUDA-Graph-safe)."""

    def __init__(self, device: torch.device, slots: int = CARRY_SLOTS):
        assert (slots & (slots - 1)) == 0, "slots must be power of two"
        self.device = device
        self.slots = int(slots)
        self.mask = self.slots - 1
        # Extra spare slot at index `slots` absorbs inactive writes cleanly!
        rows = self.slots + 1
        self.p_f32 = torch.zeros((rows, 3), dtype=torch.float32, device=device)
        # q_rest(33) + v(35) + pa(29) = 97 fp16 values
        self.state_f16 = torch.zeros((rows, 97), dtype=torch.float16, device=device)
        self.frame_i32 = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.bin_i32 = torch.full((rows,), -1, dtype=torch.int32, device=device)

    @torch.no_grad()
    def write_batch(
        self,
        q36: torch.Tensor,
        v35: torch.Tensor,
        pa29: torch.Tensor,
        frames_i32: torch.Tensor,
        bins_i32: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        """Write carried states into hashed slots (last writer wins cleanly, zero host sync!)."""
        slot = torch.where(
            valid_mask,
            (bins_i32.long() & self.mask),
            torch.full_like(bins_i32, self.slots, dtype=torch.long),
        )
        self.p_f32.index_copy_(0, slot, q36[:, :3].float())
        packed = torch.cat((q36[:, 3:], v35, pa29), dim=-1).to(torch.float16)
        self.state_f16.index_copy_(0, slot, packed)
        self.frame_i32.index_copy_(0, slot, frames_i32.to(torch.int32))
        self.bin_i32.index_copy_(0, slot, bins_i32.to(torch.int32))
        # Keep spare slot permanently invalid (pure GPU fill -> CUDA-Graph-safe!)
        self.bin_i32[self.slots : self.slots + 1].fill_(-1)
        self.frame_i32[self.slots : self.slots + 1].fill_(-1)

    @torch.no_grad()
    def lookup_and_apply(
        self,
        rst_frames: torch.Tensor,
        rst_bins: torch.Tensor,
        at_start: torch.Tensor,
        rst_q: torch.Tensor,
        rst_v: torch.Tensor,
        rst_pa: torch.Tensor,
    ) -> torch.Tensor:
        """Overwrite mid-clip reset states where a matching real-physics carried state exists."""
        slot = rst_bins.long() & self.mask
        cb = self.bin_i32[slot]
        cf = self.frame_i32[slot]
        use = (~at_start) & (cb == rst_bins) & (cf >= 0) & (cf <= rst_frames)
        u2 = use.unsqueeze(-1)
        p_c = self.p_f32[slot]
        rest = self.state_f16[slot].float()
        q_c = torch.cat((p_c, rest[:, :33]), dim=-1)
        v_c = rest[:, 33:68]
        pa_c = rest[:, 68:97]
        torch.where(u2, q_c, rst_q, out=rst_q)
        torch.where(u2, v_c, rst_v, out=rst_v)
        torch.where(u2, pa_c, rst_pa, out=rst_pa)
        torch.where(use, cf, rst_frames, out=rst_frames)
        return use


class BonesFailureCurriculum:
    """MimicNow-inspired Failure Review + Reverse Bisection + Type-Balanced Base Curriculum for SymSAPO."""

    def __init__(
        self,
        bones_lib: Any,
        num_envs: int,
        max_episode_steps: int,
        *,
        review_share: float = 0.60,
        reverse_share: float = 0.20,
        start_iters: int = 40,
        review_capacity: int = 1024,
        review_levels: int = 2,
        review_recent: int = 3,
        reverse_max_lead: int = 8,
        reverse_top_k: int = 512,
        window_bins: int = 1,
        decay_per_step: float = 0.9995,
        deficit_weight: float = 0.5,
        near_miss_weight: float = 1.0,
        severity_power: float = 2.0,
        unverified_steps: float = 100.0,
        use_carried_states: bool = True,
        seed: int = 0,
    ):
        self.lib = bones_lib
        self.device = bones_lib.device
        dev = self.device
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.n_bins = int(bones_lib.n_bins)
        self.n_clips = int(bones_lib.n_clips)

        self.review_share = float(review_share)
        self.reverse_share = float(reverse_share)
        self.start_iters = int(start_iters)
        self.rv_capacity = int(review_capacity)
        self.rv_levels = int(review_levels)
        self.review_recent = int(review_recent)
        self.reverse_max_lead = int(reverse_max_lead)
        self.reverse_top_k = int(reverse_top_k)
        self.window_bins = int(window_bins)
        self.decay_per_step = float(decay_per_step)
        self.deficit_weight = float(deficit_weight)
        self.near_miss_weight = float(near_miss_weight)
        self.severity_power = float(severity_power)
        self.unverified_steps = float(unverified_steps)
        self.use_carried_states = bool(use_carried_states)

        # Bin geometry shortcuts
        self.bin_start = bones_lib.bin_start_i32
        self.bin_valid_len = bones_lib.bin_valid_len_i32
        self.bin_clip = bones_lib.bin_clip_i32
        self.nonempty = self.bin_valid_len > 0

        # 1. Type-balanced 1024-cluster base coverage (anti-forgetting!)
        t0 = time.perf_counter()
        self.cluster_offset, self.cluster_size, self.cluster_order = compute_bones_reference_clusters(
            bones_lib, clusters=1024, iters=12, seed=seed
        )
        self.n_clusters = int(self.cluster_size.shape[0])
        self.cluster_size_f = self.cluster_size.float()

        # 2. Mirror-twin pooling (64,722 pairs on BONES-SEED)
        self.mirror_bin, self.mirror_has, self.n_mirror_pairs = build_mirror_bin_map(bones_lib)
        print(
            f"[BonesFailureCurriculum] built {self.n_clusters} reference clusters & {self.n_mirror_pairs} mirror pairs "
            f"across {self.n_bins:,} bins in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

        # 3. Decayed per-bin evidence tensors (~55 MB VRAM)
        nb = self.n_bins
        self.failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.visits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.deficits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.near = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.sim_failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.fs_visits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.fs_failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.flag_visits = torch.full((nb,), float("inf"), dtype=torch.float32, device=dev)
        self.last_hazard = torch.zeros((nb,), dtype=torch.float32, device=dev)

        # Exam flags & review graduation levels
        self.ucb_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.recent_flags: list[torch.Tensor] = []
        self.rv_member = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.rv_level = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.rv_falls = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.rv_safe = torch.zeros((nb,), dtype=torch.float32, device=dev)

        # Reverse bisection [lo, hi] per bin (spare slot at nb absorbs inactive writes!)
        self.lo = torch.full((nb + 1,), -1, dtype=torch.int32, device=dev)
        self.hi = torch.full((nb + 1,), self.reverse_max_lead + 1, dtype=torch.int32, device=dev)

        # Fixed-address caches refreshed OUTSIDE the CUDA graph every 10 iters!
        self.review_cdf = torch.zeros((nb,), dtype=torch.float64, device=dev)
        self.review_active = torch.zeros((1,), dtype=torch.bool, device=dev)
        self.reverse_set = torch.zeros((self.reverse_top_k,), dtype=torch.int32, device=dev)
        self.reverse_len = torch.zeros((1,), dtype=torch.int32, device=dev)

        # Per-env live state tracking (fixed-shape [W] for CUDA graph!)
        W = self.num_envs
        self.env_from_start = torch.ones((W,), dtype=torch.bool, device=dev)
        self.env_rv_target = torch.full((W,), -1, dtype=torch.int32, device=dev)
        self.env_rev_target = torch.full((W,), -1, dtype=torch.int32, device=dev)
        self.env_rev_lead = torch.zeros((W,), dtype=torch.int32, device=dev)

        # Carried-state bank
        self.carry_bank: RealPhysicsCarryBank | None = RealPhysicsCarryBank(dev) if self.use_carried_states else None

        # Preallocated scratch for fixed-shape observe_rollout_graph
        self._ones_cache: dict[int, torch.Tensor] = {}
        self.iter_count = 0

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mirror_has * x[self.mirror_bin]

    def _with_twins(self, mask: torch.Tensor) -> torch.Tensor:
        return mask | (mask[self.mirror_bin] & (self.mirror_has > 0.0))

    @torch.no_grad()
    def sample_reset_pool(
        self,
        out_frames: torch.Tensor,
        out_bins: torch.Tensor,
        out_max_ep: torch.Tensor,
        out_at_start: torch.Tensor,
        out_rv_target: torch.Tensor,
        out_rev_target: torch.Tensor,
        out_rev_lead: torch.Tensor,
    ) -> None:
        """100% CUDA-Graph-safe branchless reset pool generator (base + review + reverse bisection)."""
        dev = self.device
        W = int(out_frames.shape[0])

        # 1. Base type-balanced cluster draw (always valid non-empty bin)
        c_idx = torch.randint(0, self.n_clusters, (W,), device=dev)
        off = torch.floor(torch.rand((W,), device=dev) * self.cluster_size_f[c_idx]).long()
        off = torch.minimum(off, self.cluster_size[c_idx] - 1)
        base_bins = self.cluster_order[self.cluster_offset[c_idx] + off]
        base_vlen = self.bin_valid_len[base_bins.long()].clamp_min(1)
        base_foff = torch.floor(torch.rand((W,), device=dev) * base_vlen.float()).to(torch.int32)
        base_foff = torch.minimum(base_foff, base_vlen - 1)
        base_frames = self.bin_start[base_bins.long()] + base_foff

        # 2. Beta-Thompson review candidate draw (from pre-built review_cdf)
        u_rv = torch.rand((W,), dtype=torch.float64, device=dev) * (1.0 - 1e-12)
        picked = torch.searchsorted(self.review_cdf, u_rv, right=True).clamp(0, self.n_bins - 1).to(torch.int32)
        prev_b = (picked - 1).clamp_min(0)
        same_clip = self.bin_clip[prev_b.long()] == self.bin_clip[picked.long()]
        go_back = (torch.rand((W,), device=dev) < PREDECESSOR_PROB) & same_clip & (self.bin_valid_len[prev_b.long()] > 0)
        rv_bins_mid = torch.where(go_back, prev_b, picked)
        rv_vlen = self.bin_valid_len[rv_bins_mid.long()].clamp_min(1)
        rv_foff = torch.floor(torch.rand((W,), device=dev) * rv_vlen.float()).to(torch.int32)
        rv_foff = torch.minimum(rv_foff, rv_vlen - 1)
        rv_frames_mid = self.bin_start[rv_bins_mid.long()] + rv_foff

        # 50% of review draws start at clip frame 0 (matching evaluator protocol!)
        rv_head = torch.rand((W,), device=dev) < 0.5
        rv_clips = self.bin_clip[picked.long()].long()
        rv_starts = self.lib.starts_i32[rv_clips]
        rv_start_bins = self.lib.clip_bin_offset_i32[rv_clips]
        rv_frames = torch.where(rv_head, rv_starts, rv_frames_mid)
        rv_bins = torch.where(rv_head, rv_start_bins, rv_bins_mid)
        # Target-window episode length for mid-clip review resets (1 bin after target)
        rv_tgt_end = torch.minimum(
            self.bin_start[picked.long()] + BIN_SIZE * (1 + self.window_bins),
            self.lib.clip_end_i32[rv_clips],
        )
        rv_mid_ep = (rv_tgt_end - rv_frames_mid).clamp(min=BIN_SIZE, max=self.max_episode_steps)

        # 3. Parallel reverse bisection run-up draw (from pre-built reverse_set)
        rlen_f = self.reverse_len[0].float().clamp_min(1.0)
        r_idx = torch.floor(torch.rand((W,), device=dev) * rlen_f).long().clamp(0, self.reverse_top_k - 1)
        rev_tgt = self.reverse_set[r_idx]
        rev_clip = self.bin_clip[rev_tgt.long()].long()
        first_bin = self.lib.clip_bin_offset_i32[rev_clip]
        top = self.reverse_max_lead + 1
        lo = self.lo[rev_tgt.long()]
        hi = self.hi[rev_tgt.long()].clamp_max(top)
        lead = torch.where((hi - lo) > 1, (lo + hi) // 2, hi).clamp(0, self.reverse_max_lead)
        rev_start_bin = torch.maximum(rev_tgt - lead, first_bin)
        rev_frames = self.bin_start[rev_start_bin.long()]
        rev_actual_lead = (rev_tgt - rev_start_bin).to(torch.int32)
        rev_tgt_end = torch.minimum(
            self.bin_start[rev_tgt.long()] + BIN_SIZE * (1 + self.window_bins),
            self.lib.clip_end_i32[rev_clip],
        )
        rev_ep = (rev_tgt_end - rev_frames).clamp(min=BIN_SIZE, max=self.max_episode_steps)

        # 4. Combine the 3 streams branchlessly via one uniform draw
        draw = torch.rand((W,), device=dev)
        rev_on = self.review_active[0]
        has_rev = self.reverse_len[0] > 0
        sel_rv = rev_on & (draw < self.review_share)
        sel_rev = rev_on & has_rev & (draw >= self.review_share) & (draw < self.review_share + self.reverse_share)

        frames = torch.where(sel_rv, rv_frames, torch.where(sel_rev, rev_frames, base_frames))
        bins = torch.where(sel_rv, rv_bins, torch.where(sel_rev, rev_start_bin, base_bins))
        # Ensure frame is strictly non-terminal (< clip_end)
        f_clip = self.lib.clip_id_i32[frames.long()].long()
        c_end = self.lib.clip_end_i32[f_clip]
        c_start = self.lib.starts_i32[f_clip]
        frames = torch.minimum(frames, (c_end - 1).clamp_min(c_start))

        base_ep = torch.full((W,), self.max_episode_steps, dtype=torch.int32, device=dev)
        max_ep = torch.where(sel_rv & (~rv_head), rv_mid_ep, torch.where(sel_rev, rev_ep, base_ep))
        at_start = frames == c_start
        neg1 = torch.full((W,), -1, dtype=torch.int32, device=dev)
        rv_tgt_out = torch.where(sel_rv & (~rv_head), picked, neg1)
        rev_tgt_out = torch.where(sel_rev, rev_tgt, neg1)

        out_frames.copy_(frames)
        out_bins.copy_(bins)
        out_max_ep.copy_(max_ep)
        out_at_start.copy_(at_start)
        out_rv_target.copy_(rv_tgt_out)
        out_rev_target.copy_(rev_tgt_out)
        out_rev_lead.copy_(torch.where(sel_rev, rev_actual_lead, torch.zeros_like(rev_actual_lead)))

    @torch.no_grad()
    def observe_rollout_graph(
        self,
        frames_pre_h: torch.Tensor,     # [H, W] int32
        frames_post_h: torch.Tensor,    # [H, W] int32
        q_post_h: list[torch.Tensor],   # list of H tensors [W, 36]
        v_post_h: list[torch.Tensor],   # list of H tensors [W, 35]
        pa_post_h: list[torch.Tensor],  # list of H tensors [W, 29]
        ref_qpos_h: torch.Tensor,       # [H, 2*W, 36] (index 0..W is f_post!)
        rew_pure_h: torch.Tensor,       # [H, W] f32
        term_h: torch.Tensor,           # [H, W] bool
        done_h: torch.Tensor,           # [H, W] bool
        max_ep_per_env: torch.Tensor,   # [W] int32 (updated in-place on done!)
        rst_from_start: torch.Tensor,   # [W] bool (at_start | used_carry)
        rst_rv_target: torch.Tensor,    # [W] int32
        rst_rev_target: torch.Tensor,   # [W] int32
        rst_rev_lead: torch.Tensor,     # [W] int32
        rst_max_ep: torch.Tensor,       # [W] int32
    ) -> None:
        """Update all per-bin failure/near-miss/deficit/bisection/carry stats inside the CUDA graph."""
        H, W = int(frames_post_h.shape[0]), int(frames_post_h.shape[1])
        dev = self.device
        n_hw = H * W
        ones = self._ones_cache.get(n_hw)
        if ones is None:
            ones = torch.ones((n_hw,), dtype=torch.float32, device=dev)
            self._ones_cache[n_hw] = ones

        # Apply H-step exponential decay once per rollout (exact match to DECAY^H!)
        dec_h = self.decay_per_step ** H
        self.failures.mul_(dec_h)
        self.visits.mul_(dec_h)
        self.deficits.mul_(dec_h)
        self.near.mul_(dec_h)
        self.sim_failures.mul_(dec_h)
        self.fs_visits.mul_(dec_h)
        self.fs_failures.mul_(dec_h)

        # Track per-step env_from_start, reverse-bisection updates, and carried-state capture
        fs_mask_h = torch.empty((H, W), dtype=torch.float32, device=dev)
        dummy_bin = torch.full((W,), self.n_bins, dtype=torch.long, device=dev)
        top = self.reverse_max_lead + 1
        neg1 = torch.full((W,), -1, dtype=torch.int32, device=dev)

        for k in range(H):
            fk_pre = frames_pre_h[k]
            fk_post = frames_post_h[k]
            tk = term_h[k]
            dk = done_h[k]
            fs_mask_h[k].copy_(self.env_from_start.float())

            # Reverse bisection pass/fail update
            rev_t = self.env_rev_target
            rev_act = rev_t >= 0
            t_c = rev_t.clamp_min(0).long()
            t_clip = self.bin_clip[t_c].long()
            t_pass_frame = torch.minimum(self.bin_start[t_c] + BIN_SIZE, self.lib.clip_end_i32[t_clip])
            passed = rev_act & (fk_post >= t_pass_frame) & (~tk)
            failed = rev_act & tk & (~passed)

            lead = self.env_rev_lead
            lo = self.lo[t_c]
            hi = self.hi[t_c].clamp_max(top)
            room = (t_c - self.lib.clip_bin_offset_i32[t_clip].long()).to(torch.int32)
            lo_p = torch.maximum(lo, lead)
            hi_p = torch.where(hi <= lo_p, torch.where(lead >= room, lo_p + 1, torch.full_like(hi, top)), hi)
            hi_f = torch.minimum(hi, lead)
            lo_f = torch.where(lo >= hi_f, hi_f - 1, lo)

            idx_p = torch.where(passed, t_c, dummy_bin)
            idx_f = torch.where(failed, t_c, dummy_bin)
            self.lo.scatter_(0, idx_p, lo_p)
            self.hi.scatter_(0, idx_p, hi_p)
            self.lo.scatter_(0, idx_f, lo_f)
            self.hi.scatter_(0, idx_f, hi_f)
            self.env_rev_target.copy_(torch.where(passed | failed, neg1, self.env_rev_target))

            # Capture carried states when a frame-0 episode crosses into a new 1s bin cleanly!
            if self.carry_bank is not None:
                b_pre = self.lib.frame_to_bin(fk_pre).to(torch.int32)
                b_post = self.lib.frame_to_bin(fk_post).to(torch.int32)
                c_end = self.lib.last_i32[fk_post.long()]
                cap = self.env_from_start & (b_post != b_pre) & (~tk) & (~dk) & (fk_post < c_end)
                self.carry_bank.write_batch(q_post_h[k], v_post_h[k], pa_post_h[k], fk_post, b_post, cap)

            # Update per-env state on episode reset
            torch.where(dk, rst_from_start, self.env_from_start, out=self.env_from_start)
            torch.where(dk, rst_rv_target, self.env_rv_target, out=self.env_rv_target)
            torch.where(dk, rst_rev_target, self.env_rev_target, out=self.env_rev_target)
            torch.where(dk, rst_rev_lead, self.env_rev_lead, out=self.env_rev_lead)
            torch.where(dk, rst_max_ep, max_ep_per_env, out=max_ep_per_env)

        # Batched scatter-add of all H*W steps into per-bin stats (fast single sweep!)
        bins_hw = self.lib.frame_to_bin(frames_post_h.reshape(-1))
        hard_hw = term_h.reshape(-1).float()
        fs_hw = fs_mask_h.reshape(-1)
        deficit_hw = (1.0 - rew_pure_h.reshape(-1) / MAX_REWARD).clamp(0.0, 1.0)

        # Exact near-miss margin from q_post & ref_qpos (xyzw quaternion: R_zz = 1 - 2*(qx^2 + qy^2)!)
        q_stack = torch.stack(q_post_h, dim=0)            # [H, W, 36]
        rq_stack = ref_qpos_h[:, :W, :]                   # [H, W, 36]
        dz = (rq_stack[..., 2] - q_stack[..., 2]).abs()
        rzz_sim = 1.0 - 2.0 * (q_stack[..., 3] ** 2 + q_stack[..., 4] ** 2)
        rzz_ref = 1.0 - 2.0 * (rq_stack[..., 3] ** 2 + rq_stack[..., 4] ** 2)
        dtilt = (rzz_ref - rzz_sim).abs()
        margin = torch.maximum(dz / TERM_HEIGHT, dtilt / TERM_TILT).reshape(-1)
        near_hw = ((margin - NEAR_MISS_START) / (1.0 - NEAR_MISS_START)).clamp(0.0, 1.0) * (1.0 - hard_hw)

        self.failures.scatter_add_(0, bins_hw, hard_hw)
        self.visits.scatter_add_(0, bins_hw, ones)
        self.sim_failures.scatter_add_(0, bins_hw, hard_hw)
        self.fs_visits.scatter_add_(0, bins_hw, fs_hw)
        self.fs_failures.scatter_add_(0, bins_hw, hard_hw * fs_hw)
        self.flag_visits.scatter_add_(0, bins_hw, ones)
        self.deficits.scatter_add_(0, bins_hw, deficit_hw)
        self.near.scatter_add_(0, bins_hw, near_hw)

        # Review levels tracking
        self.rv_falls.scatter_add_(0, bins_hw, hard_hw)
        self.rv_safe.scatter_add_(0, bins_hw, (1.0 - hard_hw) * (1.0 / float(BIN_SIZE)))
        # Reset rv_safe where a fall occurred
        fell_cnt = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        fell_cnt.scatter_add_(0, bins_hw, hard_hw)
        fell = fell_cnt > 0.0
        self.rv_safe.masked_fill_(fell, 0.0)
        join = self._with_twins(self.rv_falls >= FALLS_TO_JOIN) & (~self.rv_member) & self.nonempty
        self.rv_member.logical_or_(join)
        self.rv_safe.masked_fill_(join, 0.0)
        self.rv_level.copy_(torch.where(join | (fell & self.rv_member), torch.ones_like(self.rv_level), self.rv_level))
        up = self.rv_member & (self.rv_safe >= 1.0 - 1e-4)
        self.rv_level.add_(up.float()).clamp_(max=float(self.rv_levels))
        self.rv_safe.sub_(up.float()).clamp_min_(0.0)

    @torch.no_grad()
    def refresh_caches(self, current_iter: int) -> None:
        """Called OUTSIDE CUDA graph every 10 iterations: refreshes hazard, Beta-Thompson CDF & reverse set."""
        self.iter_count = int(current_iter)
        if current_iter < self.start_iters:
            self.review_active.fill_(False)
            return

        # 1. Per-bin failure hazard (mirror-pooled)
        failures = self._pool(self.failures)
        visits = self._pool(self.visits)
        hazard = failures / (visits / float(BIN_SIZE) + 1.0)
        deficits = self._pool(self.deficits)
        mean_def = self.deficits.sum() / self.visits.sum().clamp_min(1e-30)
        excess = (deficits - mean_def * visits).clamp_min(0.0) / (visits + float(BIN_SIZE))
        hazard = hazard + self.deficit_weight * excess
        hazard = hazard + self.near_miss_weight * (self._pool(self.near) / float(BIN_SIZE)) / (visits / float(BIN_SIZE) + 1.0)
        hazard = torch.where(self.nonempty, hazard.pow(self.severity_power), torch.zeros_like(hazard))
        self.last_hazard.copy_(hazard)

        # 2. Beta-Thompson sampling over review candidates (ucb_flag | sim_failures >= 0.5)
        sf = self.sim_failures
        cand = (self.ucb_flag | (sf >= 0.5)) & self.nonempty
        idx = cand.nonzero(as_tuple=False).flatten()
        if idx.numel() > 0:
            f = sf[idx]
            n = self.fs_visits[idx] / float(BIN_SIZE) + (f - self.fs_failures[idx]).clamp_min(0.0)
            m = (f.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1.0 - 1e-4)
            a = (f + m).clamp_min(1e-3)
            b = ((n + 1.0 - f).clamp_min(0.0) + (1.0 - m)).clamp_min(1e-3)
            draw = torch.distributions.Beta(a, b).sample()
            k = min(self.rv_capacity, int(idx.numel()))
            top_idx = idx[torch.topk(draw, k).indices]
            w = torch.zeros((self.n_bins,), dtype=torch.float64, device=self.device)
            w[top_idx] = 1.0
            torch.cumsum(w, dim=0, out=self.review_cdf)
            tot = self.review_cdf[-1].clamp_min(1e-30)
            self.review_cdf.div_(tot)
            self.review_cdf[-1].fill_(1.0)
            self.review_active.fill_(True)
        else:
            self.review_active.fill_(False)

        # 3. Reverse-bisection target set (keep up to half of open searches alive!)
        k_rev = min(self.reverse_top_k, self.n_bins)
        sim = self.sim_failures
        if bool((sim >= 1.0).any()):
            unver = (self.flag_visits < self.unverified_steps) & (sim < 1.0) & self.nonempty
            h_rev = torch.where(
                sim >= 1.0,
                sim + hazard.max() + 1.0,
                torch.where(unver, hazard.clamp_min(1e-12), torch.zeros_like(hazard)),
            )
            n_elig = int(((sim >= 1.0) | unver).sum().item())
            k_eff = min(k_rev, max(n_elig, 0))
        else:
            h_rev = hazard
            k_eff = min(k_rev, int((hazard > 0.0).sum().item()))

        if k_eff <= 0:
            self.reverse_len.fill_(0)
            return

        cur_len = int(self.reverse_len[0].item())
        if cur_len > 0:
            prev = self.reverse_set[:cur_len].long()
            top = self.reverse_max_lead + 1
            lo_p, hi_p = self.lo[prev], self.hi[prev].clamp_max(top)
            started = (lo_p >= 0) | (hi_p < top)
            keep = prev[started & ((hi_p - lo_p) > 1)][: max(k_eff // 2, 1)]
        else:
            keep = torch.zeros((0,), dtype=torch.long, device=self.device)

        n_need = k_eff - int(keep.numel())
        cand_r = torch.topk(h_rev, min(k_eff + int(keep.numel()), self.n_bins), sorted=True).indices
        if keep.numel() > 0:
            cand_r = cand_r[~torch.isin(cand_r, keep)]
        chosen = torch.cat((keep, cand_r[:n_need]))
        n_ch = int(chosen.numel())
        if n_ch > 0:
            self.reverse_set[:n_ch].copy_(chosen.to(torch.int32))
            if n_ch < self.reverse_top_k:
                self.reverse_set[n_ch:].copy_(chosen[0].to(torch.int32))
        self.reverse_len.fill_(n_ch)

    @torch.no_grad()
    def observe_exam(
        self,
        bin_peak: torch.Tensor,
        clip_risk: torch.Tensor,
        clip_body_peak: torch.Tensor,
        peak_frame: torch.Tensor,
        *,
        risk_thresh: float = 0.60,
        fall_boost: float = 0.0,
    ) -> dict[str, int]:
        """Integrate a G1CUDA full-library real-physics exam into failure review & reverse bisection."""
        # 1. Fractional near-miss evidence across ALL 1.01M bins
        near = ((bin_peak - NEAR_MISS_START) / (1.0 - NEAR_MISS_START)).clamp(0.0, 1.0)
        self.failures.add_(near)
        near_bins = self._with_twins(bin_peak > NEAR_MISS_START) & self.nonempty
        self._burst_join(near_bins)

        # 2. Exam failure criterion: real falls ALWAYS flagged + risk + body_peak/term_height > risk_thresh
        score = clip_risk + clip_body_peak / TERM_HEIGHT
        real_falls = clip_risk >= 1.0
        fail_clips = (score > float(risk_thresh)) | real_falls

        flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=self.device)
        if bool(fail_clips.any()):
            pf = peak_frame[fail_clips]
            fb = self.lib.frame_to_bin(pf)
            flag[fb] = True
        flag = self._with_twins(flag) & self.nonempty

        # 3. Real-physics fall priority boost: ensure actual exam falls dominate Thompson review & reverse bisection!
        if float(fall_boost) > 0.0 and bool(real_falls.any()):
            fflag = torch.zeros((self.n_bins,), dtype=torch.bool, device=self.device)
            fflag[self.lib.frame_to_bin(peak_frame[real_falls])] = True
            fflag = self._with_twins(fflag) & self.nonempty
            boost_t = torch.full_like(self.sim_failures, float(fall_boost))
            self.sim_failures.copy_(torch.where(fflag, torch.maximum(self.sim_failures, boost_t), self.sim_failures))
            self.fs_visits.copy_(torch.where(fflag, self.fs_visits * 0.25, self.fs_visits))

        self.recent_flags.append(flag.clone())
        if len(self.recent_flags) > self.review_recent:
            del self.recent_flags[:-self.review_recent]
        union_flag = flag.clone()
        for prev_f in self.recent_flags[:-1]:
            union_flag.logical_or_(prev_f)
        self.ucb_flag.copy_(union_flag)
        self._burst_join(flag)

        # Graduate mastered review bins whose clips passed cleanly
        clean_bins = (~fail_clips)[self.bin_clip.long()]
        leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
        self.rv_member.logical_and_(~leave)
        self.rv_falls.masked_fill_(leave, 0.0)
        self.rv_level.masked_fill_(leave, 0.0)
        self.rv_safe.masked_fill_(leave, 0.0)

        return {
            "n_fail_risk": int(fail_clips.sum().item()),
            "n_real_falls": int(real_falls.sum().item()),
            "n_cand_bins": int(self.ucb_flag.sum().item()),
            "n_review_bins": int(self.rv_member.sum().item()),
            "n_graduated": int(leave.sum().item()),
        }

    def _burst_join(self, j: torch.Tensor) -> None:
        self.flag_visits.masked_fill_(j, 0.0)
        new_j = j & (~self.rv_member)
        self.rv_member.logical_or_(new_j)
        self.rv_safe.masked_fill_(new_j, 0.0)
        self.rv_level.masked_fill_(new_j, 1.0)


class G1CudaFullLibraryExam:
    """Real-physics full-129,487-clip exam using G1CUDA (4x5ms, zero noise, nominal friction, frame 0)."""

    def __init__(
        self,
        bones_lib: Any,
        task: Any,
        *,
        width: int = 16384,
        dt: float = 0.005,
        substeps: int = 4,
        max_iters: int = 12,
        model_path: str | Any = None,
        residual_action: bool = True,
        action_range: float = 2.0,
        action_prior_rho: float = 0.0,
        obs_hist: int = 5,
        goal_steps: int = 4,
        refill_every: int = 8,
        body_every: int = 4,
        segment: int = 0,
        runup: int = 0,
        leg_separator: Any | None = None,
    ):
        self.lib = bones_lib
        self.task = task
        self.device = bones_lib.device
        self.width = int(width)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.action_prior_rho = float(action_prior_rho)
        self.obs_hist = int(obs_hist)
        self.goal_steps = int(goal_steps)
        self.refill_every = int(refill_every)
        self.body_every = int(body_every)
        self.segment = int(segment)
        self.runup = int(runup)
        self.leg_separator = leg_separator

        self.sim = G1TaskEngine(
            self.width,
            max_horizon=0,
            substeps=substeps,
            dt=dt,
            max_iterations=max_iters,
            solver_tol=1e-4,
            floor_friction=1.0,
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=self.device,
            model_path=model_path,
            residual_action=residual_action,
            action_rate_setpoint=True,
            tp_w=0.0,
        )
        self.sim.warmup()

        dev = self.device
        self.alpha = task.action_scale.to(dev).float()
        self.q0 = task.q0.to(dev).float()
        self.ctrl_lo = task.ctrl_lo.to(dev).float()
        self.ctrl_hi = task.ctrl_hi.to(dev).float()
        self.bm_link_ids = task.bm_link_ids.to(dev).long()
        self.prior_vel_coeff = (self.action_prior_rho * KD_OVER_KP_G1) / self.alpha  # [29]
        self.aobs_dim = int(task.actor_obs_dim)

    @staticmethod
    def _anchored_body_rms_err(
        q_sim: torch.Tensor,
        xpos_14: torch.Tensor,
        ref_qpos: torch.Tensor,
        ref_bpos_14: torch.Tensor,
    ) -> torch.Tensor:
        """Exact anchored 14-body RMS position error [m] matching eval_bones_unified & MimicNow."""
        p = q_sim[:, 0:3]
        rp = ref_qpos[:, 0:3]
        # Heading yaw from xyzw quats: forward x-axis of R is [1 - 2(y^2+z^2), 2(xy + wz)]
        qx, qy, qz, qw = q_sim[:, 3], q_sim[:, 4], q_sim[:, 5], q_sim[:, 6]
        fx, fy = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)
        n1 = torch.sqrt(fx * fx + fy * fy + 1e-9)
        c1, s1 = fx / n1, fy / n1

        rqx, rqy, rqz, rqw = ref_qpos[:, 3], ref_qpos[:, 4], ref_qpos[:, 5], ref_qpos[:, 6]
        rfx, rfy = 1.0 - 2.0 * (rqy * rqy + rqz * rqz), 2.0 * (rqx * rqy + rqw * rqz)
        n2 = torch.sqrt(rfx * rfx + rfy * rfy + 1e-9)
        c2, s2 = rfx / n2, rfy / n2

        # delta yaw = yaw1 - yaw2: cos = c1*c2 + s1*s2, sin = s1*c2 - c1*s2
        cd = c1 * c2 + s1 * s2
        sd = s1 * c2 - c1 * s2
        rel = ref_bpos_14 - rp.unsqueeze(1)  # [W, 14, 3]
        rx = cd.unsqueeze(1) * rel[..., 0] - sd.unsqueeze(1) * rel[..., 1] + p[:, 0:1]
        ry = sd.unsqueeze(1) * rel[..., 0] + cd.unsqueeze(1) * rel[..., 1] + p[:, 1:2]
        rz = rel[..., 2] + rp[:, 2:3]
        ref_re = torch.stack((rx, ry, rz), dim=-1)
        return ((ref_re - xpos_14) ** 2).sum(dim=-1).mean(dim=-1).sqrt()

    @torch.no_grad()
    def run_exam(
        self,
        actor_mod: Any,
        obs_norm: Any | None,
        *,
        carry_bank: RealPhysicsCarryBank | None = None,
        use_bf16_actor: bool = True,
    ) -> dict[str, Any]:
        """Run full 129,487-clip real-physics exam in G1CUDA (returns peak risk, body_peak, bin_peak, peak_frame)."""
        t0 = time.perf_counter()
        dev = self.device
        lib = self.lib
        n_clips = int(lib.n_clips)
        n_bins = int(lib.n_bins)

        clips = torch.arange(n_clips, dtype=torch.int64, device=dev)
        if self.segment > 0:
            pieces = (lib.lengths_i32.long() + self.segment - 1) // self.segment
            seg_clip = torch.repeat_interleave(clips, pieces)
            first = torch.cumsum(pieces, dim=0) - pieces
            k_idx = torch.arange(seg_clip.shape[0], dtype=torch.int64, device=dev) - torch.repeat_interleave(first, pieces)
            seg_start = torch.clamp(
                lib.starts_i32[seg_clip].long() + k_idx * self.segment - self.runup,
                min=lib.starts_i32[seg_clip].long(),
            ).to(torch.int32)
            seg_end = torch.minimum(
                lib.clip_end_i32[seg_clip].long(),
                lib.starts_i32[seg_clip].long() + (k_idx + 1) * self.segment - 1,
            ).to(torch.int32)
        else:
            seg_clip = clips
            seg_start = lib.starts_i32.clone()
            seg_end = lib.clip_end_i32.clone()

        order = torch.argsort((seg_end - seg_start).long(), descending=True, stable=True)
        total_segs = int(order.shape[0])
        W = min(self.width, total_segs)

        clip_risk = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
        clip_body_peak = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
        peak_frame = lib.starts_i32.clone().long()
        bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)

        # Pre-allocate exam buffers (reused across shrinking batches!)
        q_cur = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        v_cur = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        ws_cur = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        pa_cur = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        hist_cur = torch.empty((W, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        aobs_buf = torch.empty((W, self.aobs_dim), dtype=torch.float32, device=dev)
        a_tanh_buf = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)

        # Materialization scratch for ref states
        m_qpos = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        m_qvel = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        m_bpos = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        m_bquat = torch.empty((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
        m_blin = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        m_bang = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        m_goal = torch.empty((W, self.goal_steps * 68), dtype=torch.float32, device=dev)

        zero_eb = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        zero_u8 = torch.zeros((W,), dtype=torch.uint8, device=dev)
        idx_iota = torch.arange(W, dtype=torch.int32, device=dev)
        out_rew = torch.empty((W,), dtype=torch.float32, device=dev)
        out_term = torch.empty((W,), dtype=torch.float32, device=dev)
        out_prop = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        out_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        out_rerr = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)

        tcfg = self.sim._make_task_cfg()
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        h_off = self.obs_hist * BM_PROPRIO_DIM

        def _compute_prop_anc_goal(
            q_s: torch.Tensor, v_s: torch.Tensor, pa_s: torch.Tensor, f_s: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n_w = int(f_s.shape[0])
            qp, bp, bq, bl, ba, gl = m_qpos[:n_w], m_bpos[:n_w], m_bquat[:n_w], m_blin[:n_w], m_bang[:n_w], m_goal[:n_w]
            lib.materialize(
                f_s, goal_steps=self.goal_steps,
                out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba, out_goal_f32=gl,
                engine=self.sim,
            )
            rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
                ctypes.byref(tcfg), n_w, 0,
                _ptr(q_s), _ptr(v_s), _ptr(pa_s), _ptr(pa_s), _ptr(zero_eb[:n_w]),
                _ptr(qp), _ptr(bp), _ptr(bq), _ptr(bl), _ptr(ba),
                _ptr(idx_iota[:n_w]), _ptr(idx_iota[:n_w]), _ptr(zero_u8[:n_w]),
                _ptr(out_rew[:n_w]), _ptr(out_term[:n_w]),
                _ptr(out_prop[:n_w]), _ptr(out_anc[:n_w]), _ptr(out_rerr[:n_w]),
                ctypes.c_void_p(0), ctypes.c_void_p(0), stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"exam kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")
            return out_prop[:n_w], out_anc[:n_w, 3:9], gl, qp, bp

        def _init_slots(sg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n_w = int(sg.shape[0])
            f0 = seg_start[sg]
            qp, qv, _ = lib.decode_qpos_qvel(f0, out_qpos=m_qpos[:n_w], out_qvel=m_qvel[:n_w], engine=self.sim)
            q0_s = qp.clone()
            v0_s = qv.clone()
            if self.leg_separator is not None:
                is_first = f0 == lib.starts_i32[seg_clip[sg]]
                self.leg_separator.separate_inplace(q0_s, active_mask=is_first)
            pa0_s = torch.zeros((n_w, G1_NU), dtype=torch.float32, device=dev)
            prop0, anc6_0, gl0, _, _ = _compute_prop_anc_goal(q0_s, v0_s, pa0_s, f0)
            h0 = prop0.unsqueeze(1).expand(n_w, self.obs_hist, BM_PROPRIO_DIM).clone()
            ao0 = torch.empty((n_w, self.aobs_dim), dtype=torch.float32, device=dev)
            ao0[:, :h_off].copy_(h0.reshape(n_w, h_off))
            ao0[:, h_off : h_off + 6].copy_(anc6_0)
            ao0[:, h_off + 6 :].copy_(gl0)
            return f0, q0_s, v0_s, pa0_s, h0, ao0

        slot_seg = order[:W].clone()
        f_cur, q0, v0, pa0, h0, ao0 = _init_slots(slot_seg)
        q_cur.copy_(q0)
        v_cur.copy_(v0)
        pa_cur.copy_(pa0)
        hist_cur.copy_(h0)
        aobs_buf.copy_(ao0)
        end_cur = seg_end[slot_seg].clone()
        speak = torch.zeros((W,), dtype=torch.float32, device=dev)
        sbody = torch.zeros((W,), dtype=torch.float32, device=dev)
        spf = f_cur.clone().long()
        done = torch.zeros((W,), dtype=torch.bool, device=dev)
        active = torch.ones((W,), dtype=torch.bool, device=dev)

        nxt = W
        steps = 0
        was_training = actor_mod.training
        actor_mod.eval()
        try:
            while True:
                n_w = int(f_cur.shape[0])
                aobs_in = obs_norm.apply_fwd_copy(aobs_buf[:n_w]) if obs_norm is not None else aobs_buf[:n_w]
                actor_mod.explore_in_place(aobs_in, a_tanh_buf[:n_w], deterministic=True, use_amp=use_bf16_actor)
                a_nm = a_tanh_buf[:n_w] * self.action_range

                f_next = torch.minimum(f_cur + 1, end_cur)
                if self.action_prior_rho != 0.0:
                    ref_qd = lib.ref[f_next.long(), 42:71].float()
                    a_nm = a_nm + ref_qd * self.prior_vel_coeff.unsqueeze(0)

                if self.residual_action:
                    base_q = lib.ref[f_next.long(), 7:36].float()
                else:
                    base_q = self.q0.unsqueeze(0)
                ctrl = torch.clamp(base_q + self.alpha.unsqueeze(0) * a_nm, self.ctrl_lo, self.ctrl_hi)

                q_n, v_n, ws_n, xpos_n, _, _ = self.sim.step_kin_notape(
                    q_cur[:n_w], v_cur[:n_w], ws_cur[:n_w], ctrl, None, None
                )
                prop_n, anc6_n, gl_n, ref_qp_n, ref_bp_n = _compute_prop_anc_goal(q_n, v_n, a_nm, f_next)

                # Exact termination margin (height/0.25, tilt/0.80) + nonfinite guard
                nonfin = (~torch.isfinite(q_n).all(dim=-1)) | (~torch.isfinite(v_n).all(dim=-1))
                dz = (ref_qp_n[:, 2] - q_n[:, 2]).abs()
                rzz_sim = 1.0 - 2.0 * (q_n[:, 3] ** 2 + q_n[:, 4] ** 2)
                rzz_ref = 1.0 - 2.0 * (ref_qp_n[:, 3] ** 2 + ref_qp_n[:, 4] ** 2)
                dtilt = (rzz_ref - rzz_sim).abs()
                m = torch.where(nonfin, torch.ones_like(dz), torch.maximum(dz / TERM_HEIGHT, dtilt / TERM_TILT))
                m_c = m.clamp(0.0, 1.0)

                live = active & (~done)
                better_peak = live & (m_c > speak)
                spf = torch.where(better_peak, f_next.long(), spf)
                speak = torch.where(live, torch.maximum(speak, m_c), speak)

                if (steps % self.body_every) == 0:
                    xpos_14 = xpos_n[:, self.bm_link_ids, :]
                    berr = torch.where(nonfin, torch.full_like(dz, 1.0), self._anchored_body_rms_err(q_n, xpos_14, ref_qp_n, ref_bp_n))
                    sbody = torch.where(live, torch.maximum(sbody, berr), sbody)

                b_cur = lib.frame_to_bin(f_cur).to(torch.int32)
                b_next = lib.frame_to_bin(f_next).to(torch.int32)
                bin_peak.scatter_reduce_(0, b_next.long(), torch.where(live, m_c, torch.zeros_like(m_c)), reduce="amax", include_self=True)

                fell_now = (m > 1.0) | nonfin
                end_now = f_next >= end_cur
                if carry_bank is not None:
                    # Harvest real-physics carried states on every clean bin transition from frame-0 exam rollouts!
                    cap = live & (b_next != b_cur) & (~fell_now) & (~end_now)
                    carry_bank.write_batch(q_n, v_n, a_nm, f_next, b_next, cap)

                done = done | (live & (fell_now | end_now))

                # Update live state & observation history
                q_cur[:n_w].copy_(torch.where(nonfin.unsqueeze(-1), ref_qp_n, q_n))
                v_cur[:n_w].copy_(torch.where(nonfin.unsqueeze(-1), torch.zeros_like(v_n), v_n))
                ws_cur[:n_w].copy_(torch.where(nonfin.unsqueeze(-1), torch.zeros_like(ws_n), ws_n))
                pa_cur[:n_w].copy_(a_nm)
                f_cur.copy_(f_next)
                if self.obs_hist > 1:
                    hist_cur[:n_w, :-1, :].copy_(hist_cur[:n_w, 1:, :].clone())
                    hist_cur[:n_w, -1, :].copy_(prop_n)
                else:
                    hist_cur[:n_w, 0, :].copy_(prop_n)
                aobs_buf[:n_w, :h_off].copy_(hist_cur[:n_w].reshape(n_w, h_off))
                aobs_buf[:n_w, h_off : h_off + 6].copy_(anc6_n)
                aobs_buf[:n_w, h_off + 6 :].copy_(gl_n)

                steps += 1
                if (steps % self.refill_every) != 0:
                    continue

                fin = (done & active).nonzero(as_tuple=False).flatten()
                if fin.numel() > 0:
                    c_fin = seg_clip[slot_seg[fin]]
                    clip_risk.scatter_reduce_(0, c_fin, speak[fin], reduce="amax", include_self=True)
                    clip_body_peak.scatter_reduce_(0, c_fin, sbody[fin], reduce="amax", include_self=True)
                    top_m = speak[fin] >= clip_risk[c_fin]
                    if bool(top_m.any()):
                        peak_frame.index_put_((c_fin[top_m],), spf[fin][top_m])

                    take = min(int(fin.numel()), total_segs - nxt)
                    if take > 0:
                        ids = fin[:take]
                        sg = order[nxt : nxt + take]
                        nxt += take
                        f0_r, q0_r, v0_r, pa0_r, h0_r, ao0_r = _init_slots(sg)
                        f_cur[ids] = f0_r
                        q_cur[ids] = q0_r
                        v_cur[ids] = v0_r
                        ws_cur[ids] = 0.0
                        pa_cur[ids] = pa0_r
                        hist_cur[ids] = h0_r
                        aobs_buf[ids] = ao0_r
                        end_cur[ids] = seg_end[sg]
                        slot_seg[ids] = sg
                        speak[ids] = 0.0
                        sbody[ids] = 0.0
                        spf[ids] = f0_r.long()
                        done[ids] = False
                    if take < int(fin.numel()):
                        active[fin[take:]] = False

                if nxt >= total_segs:
                    alive = active.nonzero(as_tuple=False).flatten()
                    n_al = int(alive.numel())
                    if n_al == 0:
                        break
                    if n_al <= max(n_w // 2, 1):
                        f_cur = f_cur[alive]
                        q_cur = q_cur[alive]
                        v_cur = v_cur[alive]
                        ws_cur = ws_cur[alive]
                        pa_cur = pa_cur[alive]
                        hist_cur = hist_cur[alive]
                        aobs_buf = aobs_buf[alive]
                        end_cur = end_cur[alive]
                        slot_seg = slot_seg[alive]
                        speak = speak[alive]
                        sbody = sbody[alive]
                        spf = spf[alive]
                        done = done[alive]
                        active = active[alive]
        finally:
            if was_training:
                actor_mod.train()

        torch.cuda.synchronize(dev)
        exam_s = time.perf_counter() - t0
        return {
            "bin_peak": bin_peak,
            "clip_risk": clip_risk,
            "clip_body_peak": clip_body_peak,
            "peak_frame": peak_frame,
            "exam_s": exam_s,
            "steps": steps,
        }
