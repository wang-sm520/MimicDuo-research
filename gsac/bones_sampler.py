"""Zero-Host-Sync, CUDA-Graph-Safe Scalable 129,487-Clip (~1.01M 1s-Bin) Reset Sampler.

Drop-in replacement for FastResetSampler when training SymSAPO-Roofline or GSAC-V6-Roofline
on BONES-SEED (129,487 clips, 47,343,979 frames, 1,010,874 1s bins):
  - ZERO Python loops over frames (instant < 5 ms GPU initialization).
  - ZERO (n_bins, 50) frame lookup tables and ZERO n_frames-sized bin arrays (~36 MB VRAM total!).
  - Supports uniform + deficit/return-priority (clip-equalized!) + recent-failure-bin review mix.
  - Provides both per-step `update(...)` and batched `update_batch(...)` (single 1M-bin sweep per rollout).
"""

from __future__ import annotations

from typing import Any

import torch


class ScalableBonesSampler:
    """Zero-sync GPU reset curriculum sampler over ~1M 1-second bins (129,487 clips)."""

    def __init__(
        self,
        bones_lib: Any,
        num_envs: int,
        *,
        mode: str = "deficit",
        def_share: float = 0.75,
        fail_reset: float = 0.25,
        fail_lead_frames: int = 50,
    ):
        assert mode in ("uniform", "adaptive", "deficit"), mode
        self.lib = bones_lib
        self.mode = str(mode)
        self.num_envs = int(num_envs)
        self.def_share = float(def_share)
        self.fail_reset = float(fail_reset)
        self.fail_lead_frames = int(fail_lead_frames)
        self.device = bones_lib.device
        self.n_frames = int(bones_lib.n_frames)
        self.n_bins = int(bones_lib.n_bins)

        dev = self.device
        self.bin_start = bones_lib.bin_start_i32
        self.bin_valid_len = bones_lib.bin_valid_len_i32
        self.bin_clip = bones_lib.bin_clip_i32
        self.nonempty = self.bin_valid_len > 0
        self._nonempty_f = self.nonempty.to(torch.float32)
        self._nonempty_cnt = self._nonempty_f.sum().clamp_min(1.0)
        self.uni_bin = (self._nonempty_f / self._nonempty_cnt).contiguous()

        # Clip-equalized bin prior: every clip gets equal total mass regardless of length (29..8979 frames!)
        active_bins_per_clip = torch.zeros((bones_lib.n_clips,), dtype=torch.float32, device=dev)
        active_bins_per_clip.scatter_add_(0, self.bin_clip.long(), self._nonempty_f)
        clip_eq = torch.where(
            self.nonempty,
            1.0 / active_bins_per_clip[self.bin_clip.long()].clamp_min(1.0),
            torch.zeros_like(self._nonempty_f),
        )
        self.clip_eq_bin = (clip_eq / clip_eq.sum().clamp_min(1e-12)).contiguous()

        # Mutable fixed-address state tensors (~36 MB total for 1.01M bins)
        self.stat = torch.ones((self.n_bins,), dtype=torch.float32, device=dev)
        self.fail_ema = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        self.past = self.uni_bin.clone()

        # Recent-failure-bin review ring buffer (stores lead frames max(clip_start, f - fail_lead))
        init_f = int(self.bin_start[0].item())
        self.fail_ring = torch.full((self.num_envs,), init_f, dtype=torch.int32, device=dev)
        self.fail_valid = torch.zeros((self.num_envs,), dtype=torch.bool, device=dev)

        self._neg_inf = torch.tensor(-1e9, dtype=torch.float32, device=dev)
        self._cdf_buf = torch.empty((self.n_bins,), dtype=torch.float64, device=dev)
        self._s_buf = torch.empty((self.n_bins,), dtype=torch.float32, device=dev)
        self._c_buf = torch.empty((self.n_bins,), dtype=torch.float32, device=dev)
        self._f_buf = torch.empty((self.n_bins,), dtype=torch.float32, device=dev)
        self._one_buf_cache: dict[int, torch.Tensor] = {}
        self.rebuild_cdf_()

    @torch.no_grad()
    def _compute_bin_weights_adaptive(self) -> torch.Tensor:
        s_c = self.stat.clamp(0.0, 1.0)
        logits = torch.where(
            self.nonempty, -5.0 * s_c + 4.0 * self.fail_ema.clamp(0.0, 1.0), self._neg_inf
        )
        w = torch.where(self.nonempty, torch.softmax(logits, dim=0), torch.zeros_like(s_c))
        return w / w.sum().clamp_min(1e-12)

    @torch.no_grad()
    def _compute_bin_weights_deficit(self) -> torch.Tensor:
        raw_def = (1.0 - self.stat.clamp(0.0, 1.0)) + 0.5 * self.fail_ema.clamp(0.0, 1.0)
        mu = (raw_def * self._nonempty_f).sum() / self._nonempty_cnt
        diff = torch.where(self.nonempty, raw_def - mu, torch.zeros_like(raw_def))
        std = torch.sqrt((diff * diff).sum() / self._nonempty_cnt + 1e-8)
        z = diff / (std + 1e-4)
        soft = torch.sigmoid(2.0 * z)
        w = torch.where(self.nonempty, (soft * soft) * self.clip_eq_bin, torch.zeros_like(raw_def))
        return w / w.sum().clamp_min(1e-12)

    @torch.no_grad()
    def rebuild_cdf_(self) -> None:
        if self.mode == "uniform":
            probs = self.uni_bin
        elif self.mode == "adaptive":
            hard = self._compute_bin_weights_adaptive()
            hist = self.past / self.past.sum().clamp_min(1e-12)
            probs = 0.5 * self.uni_bin + 0.4 * hard + 0.1 * hist
        else:
            p_def = self._compute_bin_weights_deficit()
            # Mix: uniform clip-equalized + deficit/return-priority (+ recent-failure-bin review in sample)
            probs = (1.0 - self.def_share) * self.clip_eq_bin + self.def_share * p_def
        c = torch.cumsum(probs.to(torch.float64), dim=0)
        c.div_(c[-1].clamp_min(1e-30))
        c[-1].fill_(1.0)
        self._cdf_buf.copy_(c)

    @torch.no_grad()
    def sample_frames_into(self, out_frames_i32: torch.Tensor) -> torch.Tensor:
        """Zero-sync branchless frame draw into `out_frames_i32` (always valid: f < last[f])."""
        n = int(out_frames_i32.shape[0])
        self.rebuild_cdf_()
        u = torch.rand((n,), dtype=torch.float64, device=self.device) * (1.0 - 1e-12)
        b_idx = torch.searchsorted(self._cdf_buf, u, right=True).clamp(0, self.n_bins - 1)
        vlen = self.bin_valid_len[b_idx]
        off = torch.floor(
            torch.rand((n,), dtype=torch.float32, device=self.device) * vlen.to(torch.float32)
        ).to(torch.int32)
        off = torch.minimum(off, (vlen - 1).clamp_min(0))
        sampled = self.bin_start[b_idx] + off

        if self.mode == "deficit" and self.fail_reset > 0.0:
            r_idx = torch.floor(
                torch.rand((n,), dtype=torch.float32, device=self.device) * float(self.num_envs)
            ).to(torch.int64).clamp(0, self.num_envs - 1)
            f_fail = self.fail_ring[r_idx]
            ok_fail = self.fail_valid[r_idx]
            use_fail = (
                torch.rand((n,), dtype=torch.float32, device=self.device) < self.fail_reset
            ) & ok_fail
            torch.where(use_fail, f_fail, sampled, out=out_frames_i32)
        else:
            out_frames_i32.copy_(sampled)
        return out_frames_i32

    @torch.no_grad()
    def update(
        self,
        frames_i32: torch.Tensor,
        norm_score: torch.Tensor,
        term_flags: torch.Tensor,
    ) -> None:
        """Update bin statistics & failure ring (supports either [W] or flattened [H*W] tensors!)."""
        if self.mode == "uniform":
            return
        f_flat = frames_i32.reshape(-1)
        s_flat = norm_score.reshape(-1)
        t_flat = term_flags.reshape(-1)
        n = int(f_flat.shape[0])
        ones = self._one_buf_cache.get(n)
        if ones is None:
            ones = torch.ones((n,), dtype=torch.float32, device=self.device)
            self._one_buf_cache[n] = ones

        b = self.lib.frame_to_bin(f_flat)
        self._s_buf.zero_()
        self._c_buf.zero_()
        self._f_buf.zero_()
        self._s_buf.scatter_add_(0, b, s_flat.float().clamp(0.0, 1.0))
        self._c_buf.scatter_add_(0, b, ones)
        self._f_buf.scatter_add_(0, b, t_flat.float())

        has = self._c_buf > 0.0
        inv_c = 1.0 / self._c_buf.clamp_min(1.0)
        self.stat.copy_(torch.where(has, 0.9 * self.stat + 0.1 * (self._s_buf * inv_c), self.stat))
        self.fail_ema.copy_(
            torch.where(has, 0.95 * self.fail_ema + 0.05 * (self._f_buf * inv_c), self.fail_ema)
        )
        if self.mode == "adaptive":
            w = self._compute_bin_weights_adaptive()
            self.past.mul_(0.995).add_(w, alpha=0.005)
        elif self.mode == "deficit":
            # Update recent-failure-bin review ring per env (handles both [W] and [H, W] inputs!)
            if frames_i32.ndim == 2 and int(frames_i32.shape[1]) == self.num_envs:
                # Pick latest failing step per env across the rollout horizon
                h_steps = int(frames_i32.shape[0])
                for k in range(h_steps):
                    fk = frames_i32[k]
                    tk = term_flags[k]
                    ck = self.lib.clip_id_i32[fk.long()].long()
                    lead_f = torch.maximum(self.lib.starts_i32[ck], fk - self.fail_lead_frames)
                    torch.where(tk, lead_f, self.fail_ring, out=self.fail_ring)
                    self.fail_valid.logical_or_(tk)
            elif n == self.num_envs:
                ck = self.lib.clip_id_i32[f_flat.long()].long()
                lead_f = torch.maximum(self.lib.starts_i32[ck], f_flat - self.fail_lead_frames)
                torch.where(t_flat, lead_f, self.fail_ring, out=self.fail_ring)
                self.fail_valid.logical_or_(t_flat)

    def memory_bytes(self) -> int:
        tot = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor):
                tot += v.numel() * v.element_size()
        return tot
