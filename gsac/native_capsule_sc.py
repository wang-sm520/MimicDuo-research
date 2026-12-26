"""Drop-in Native CUDA Analytic Capsule-Capsule Self-Collision Cost & P_init Leg Separator.

100% self-contained replacement for `gsac/self_collision.py` (`G1SelfCollisionCost` & `G1LegSeparator`):
  - ZERO pretrained MLPs (`leg_gap_net.pt` / `body_gap_net.pt` are NEVER loaded!).
  - Exact analytical segment-segment capsule geometry matching MuJoCo `mj_geomDistance` to < 1e-6 m.
  - Exact analytical reverse-tree VJP `d(cost)/dq` AND precomputed-pose VJP `(gxpos, gxquat)`.
  - Fixed-shape 100% CUDA-Graph-safe Gauss-Newton `P_init` leg separation.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import torch

from g1cuda.build_capsule_sc import build_capsule_sc_library

GSAC_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAPSULE_BIN = GSAC_ROOT / "baked" / "g1_capsules_sm.bin"
MAX_STEP_REWARD = 0.10


class _CapsuleSCConfig(ctypes.Structure):
    _fields_ = [
        ("leg_weight", ctypes.c_float),
        ("leg_margin", ctypes.c_float),
        ("body_weight", ctypes.c_float),
        ("body_margin", ctypes.c_float),
        ("body_floor", ctypes.c_float),
        ("max_step_reward", ctypes.c_float),
        ("cap_clamp", ctypes.c_float),
        ("skip_leg_pairs", ctypes.c_int32),
        ("quad_barrier", ctypes.c_int32),
        ("project_soft_limits", ctypes.c_int32),
        ("soft_limit_ratio", ctypes.c_float),
        ("_pad_cfg", ctypes.c_int32),
    ]


assert ctypes.sizeof(_CapsuleSCConfig) == 48


_LIB_CACHE: ctypes.CDLL | None = None
_HANDLE_CACHE: dict[tuple[str, int], int] = {}


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    so_path = build_capsule_sc_library(force=False, verbose=False)
    lib = ctypes.CDLL(str(so_path))

    lib.g1_capsule_sc_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.g1_capsule_sc_load.restype = ctypes.c_void_p

    lib.g1_capsule_sc_free.argtypes = [ctypes.c_void_p]
    lib.g1_capsule_sc_free.restype = None

    lib.g1_capsule_sc_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.g1_capsule_sc_get_info.restype = ctypes.c_int

    lib.g1_launch_capsule_sc_q_fwd_bwd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_CapsuleSCConfig),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.g1_launch_capsule_sc_q_fwd_bwd.restype = ctypes.c_int

    lib.g1_launch_capsule_sc_xpose_fwd_bwd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_CapsuleSCConfig),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.g1_launch_capsule_sc_xpose_fwd_bwd.restype = ctypes.c_int

    lib.g1_launch_capsule_pinit_separate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.g1_launch_capsule_pinit_separate.restype = ctypes.c_int

    lib.g1_launch_capsule_sc_pair_dists.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.g1_launch_capsule_sc_pair_dists.restype = ctypes.c_int

    lib.g1_launch_capsule_sc_leg_gap_grad.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.g1_launch_capsule_sc_leg_gap_grad.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def _load_model_handle(bin_path: str | Path | None, device: torch.device) -> tuple[ctypes.CDLL, int, dict[str, int]]:
    lib = _get_lib()
    resolved = Path(bin_path) if bin_path is not None else DEFAULT_CAPSULE_BIN
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Baked capsule binary not found at {resolved}. Run `python baker/bake_capsules.py` first."
        )
    dev_idx = 0 if device.index is None else int(device.index)
    key = (str(resolved.resolve()), dev_idx)
    handle = _HANDLE_CACHE.get(key)
    if handle is None:
        h = lib.g1_capsule_sc_load(str(resolved).encode("utf-8"), dev_idx)
        if not h:
            raise RuntimeError(f"g1_capsule_sc_load failed for {resolved} on cuda:{dev_idx}")
        handle = int(h)
        _HANDLE_CACHE[key] = handle

    nb, nd, nc, npairs, nleg, nbody, nleg_dofs = (ctypes.c_int() for _ in range(7))
    rc = lib.g1_capsule_sc_get_info(
        ctypes.c_void_p(handle),
        ctypes.byref(nb),
        ctypes.byref(nd),
        ctypes.byref(nc),
        ctypes.byref(npairs),
        ctypes.byref(nleg),
        ctypes.byref(nbody),
        ctypes.byref(nleg_dofs),
    )
    if rc != 0:
        raise RuntimeError(f"g1_capsule_sc_get_info failed with rc={rc}")
    info = {
        "num_bodies": nb.value,
        "num_dofs": nd.value,
        "num_capsules": nc.value,
        "num_pairs": npairs.value,
        "num_leg_pairs": nleg.value,
        "num_body_pairs": nbody.value,
        "num_leg_dofs": nleg_dofs.value,
    }
    return lib, handle, info


def _stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


def _check_cuda_rc(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} failed with CUDA error code {rc}")


class NativeCapsuleSelfCollisionCost:
    """Drop-in replacement for `G1SelfCollisionCost` using exact native CUDA capsule geometry & VJP."""

    def __init__(
        self,
        device: str | torch.device,
        *,
        leg_weight: float = 1.0,
        leg_margin: float = 0.05,
        body_weight: float = 0.1,
        body_margin: float = 0.01,
        body_floor: float = 0.01,
        skip_leg_pairs: bool = True,
        quad_barrier: bool = False,
        project_soft_limits: bool = False,
        soft_limit_ratio: float = 0.90,
        bin_path: str | Path | None = None,
        max_step_reward: float = MAX_STEP_REWARD,
        cap_clamp: float = 3.0,
        # Accepted for 100% drop-in API compatibility with G1SelfCollisionCost (unused):
        desc_dir: str | Path | None = None,
        use_bf16: bool = True,
    ):
        del desc_dir, use_bf16
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"NativeCapsuleSelfCollisionCost requires a CUDA device, got {self.device}")

        self.leg_weight = float(leg_weight)
        self.leg_margin = float(leg_margin)
        self.body_weight = float(body_weight)
        self.body_margin = float(body_margin)
        self.body_floor = float(body_floor)
        self.skip_leg_pairs = bool(skip_leg_pairs)
        self.quad_barrier = bool(quad_barrier)
        self.project_soft_limits = bool(project_soft_limits)
        self.soft_limit_ratio = float(soft_limit_ratio)
        self.max_step_reward = float(max_step_reward)
        self.cap_clamp = float(cap_clamp)
        self.leg_scale = self.leg_weight * self.max_step_reward
        self.body_scale = self.body_weight * self.max_step_reward

        self._lib, self._handle, info = _load_model_handle(bin_path, self.device)
        self.num_bodies = info["num_bodies"]
        self.num_dofs = info["num_dofs"]
        self.num_capsules = info["num_capsules"]
        self.num_pairs = info["num_pairs"]
        self.num_leg_pairs = info["num_leg_pairs"]
        self.num_body_pairs = info["num_body_pairs"]
        self.n_body_pairs = self.num_body_pairs if self.skip_leg_pairs else self.num_pairs

        self._cfg = _CapsuleSCConfig(
            leg_weight=self.leg_weight,
            leg_margin=self.leg_margin,
            body_weight=self.body_weight,
            body_margin=self.body_margin,
            body_floor=self.body_floor,
            max_step_reward=self.max_step_reward,
            cap_clamp=self.cap_clamp,
            skip_leg_pairs=1 if self.skip_leg_pairs else 0,
            quad_barrier=1 if self.quad_barrier else 0,
            project_soft_limits=1 if self.project_soft_limits else 0,
            soft_limit_ratio=self.soft_limit_ratio,
            _pad_cfg=0,
        )

    @property
    def enabled(self) -> bool:
        return (self.leg_weight > 0.0) or (self.body_weight > 0.0)

    @torch.no_grad()
    def cost_and_grad(
        self,
        q29: torch.Tensor,
        ref_q29: torch.Tensor | None = None,
        *,
        out_cost: torch.Tensor | None = None,
        out_dq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact per-row self-collision cost [B] and analytical d(cost)/dq [B, ND] (CUDA-Graph-safe)."""
        q_c = q29 if (q29.dtype == torch.float32 and q29.is_contiguous()) else q29.float().contiguous()
        b = int(q_c.shape[0])
        assert q_c.shape == (b, self.num_dofs), f"Expected shape ({b}, {self.num_dofs}), got {tuple(q_c.shape)}"

        if ref_q29 is not None:
            qr_c = ref_q29 if (ref_q29.dtype == torch.float32 and ref_q29.is_contiguous()) else ref_q29.float().contiguous()
            assert qr_c.shape == (b, self.num_dofs)
            qr_ptr = ctypes.c_void_p(qr_c.data_ptr())
        else:
            qr_ptr = ctypes.c_void_p(0)

        cost = out_cost if out_cost is not None else torch.empty((b,), dtype=torch.float32, device=self.device)
        dq = out_dq if out_dq is not None else torch.empty((b, self.num_dofs), dtype=torch.float32, device=self.device)
        assert cost.is_contiguous() and cost.dtype == torch.float32 and cost.shape == (b,)
        assert dq.is_contiguous() and dq.dtype == torch.float32 and dq.shape == (b, self.num_dofs)

        rc = self._lib.g1_launch_capsule_sc_q_fwd_bwd(
            ctypes.c_void_p(self._handle),
            b,
            ctypes.c_void_p(q_c.data_ptr()),
            qr_ptr,
            ctypes.byref(self._cfg),
            ctypes.c_void_p(cost.data_ptr()),
            ctypes.c_void_p(dq.data_ptr()),
            _stream_ptr(self.device),
        )
        _check_cuda_rc(rc, "g1_launch_capsule_sc_q_fwd_bwd")
        return cost, dq

    @torch.no_grad()
    def xpose_cost_and_grad(
        self,
        xpos: torch.Tensor,
        xquat: torch.Tensor,
        ref_xpos: torch.Tensor | None = None,
        ref_xquat: torch.Tensor | None = None,
        *,
        body_offset: int = 0,
        xquat_wxyz: bool = False,
        out_cost: torch.Tensor | None = None,
        out_gxpos: torch.Tensor | None = None,
        out_gxquat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact cost [B] and analytical (gxpos, gxquat) from precomputed body poses (zero FK!)."""
        xp = xpos if (xpos.dtype == torch.float32 and xpos.is_contiguous()) else xpos.float().contiguous()
        xq = xquat if (xquat.dtype == torch.float32 and xquat.is_contiguous()) else xquat.float().contiguous()
        b, body_stride, _ = xp.shape
        assert xp.shape == (b, body_stride, 3) and xq.shape == (b, body_stride, 4)
        assert body_offset + self.num_bodies <= body_stride

        if ref_xpos is not None and ref_xquat is not None:
            rxp = ref_xpos if (ref_xpos.dtype == torch.float32 and ref_xpos.is_contiguous()) else ref_xpos.float().contiguous()
            rxq = ref_xquat if (ref_xquat.dtype == torch.float32 and ref_xquat.is_contiguous()) else ref_xquat.float().contiguous()
            rxp_ptr = ctypes.c_void_p(rxp.data_ptr())
            rxq_ptr = ctypes.c_void_p(rxq.data_ptr())
        else:
            rxp_ptr = ctypes.c_void_p(0)
            rxq_ptr = ctypes.c_void_p(0)

        cost = out_cost if out_cost is not None else torch.empty((b,), dtype=torch.float32, device=self.device)
        gxp = out_gxpos if out_gxpos is not None else torch.empty_like(xp)
        gxq = out_gxquat if out_gxquat is not None else torch.empty_like(xq)

        rc = self._lib.g1_launch_capsule_sc_xpose_fwd_bwd(
            ctypes.c_void_p(self._handle),
            b,
            body_stride,
            int(body_offset),
            1 if xquat_wxyz else 0,
            ctypes.c_void_p(xp.data_ptr()),
            ctypes.c_void_p(xq.data_ptr()),
            rxp_ptr,
            rxq_ptr,
            ctypes.byref(self._cfg),
            ctypes.c_void_p(cost.data_ptr()),
            ctypes.c_void_p(gxp.data_ptr()),
            ctypes.c_void_p(gxq.data_ptr()),
            _stream_ptr(self.device),
        )
        _check_cuda_rc(rc, "g1_launch_capsule_sc_xpose_fwd_bwd")
        return cost, gxp, gxq

    @torch.no_grad()
    def pair_distances(
        self,
        q29: torch.Tensor,
        *,
        out_dists: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute all exact analytic capsule-capsule distances [B, num_pairs] [m]."""
        q_c = q29 if (q29.dtype == torch.float32 and q29.is_contiguous()) else q29.float().contiguous()
        b = int(q_c.shape[0])
        dists = out_dists if out_dists is not None else torch.empty((b, self.num_pairs), dtype=torch.float32, device=self.device)
        rc = self._lib.g1_launch_capsule_sc_pair_dists(
            ctypes.c_void_p(self._handle),
            b,
            ctypes.c_void_p(q_c.data_ptr()),
            ctypes.c_void_p(dists.data_ptr()),
            _stream_ptr(self.device),
        )
        _check_cuda_rc(rc, "g1_launch_capsule_sc_pair_dists")
        return dists

    @torch.no_grad()
    def leg_gap_and_grad(
        self,
        q29: torch.Tensor,
        *,
        out_gap: torch.Tensor | None = None,
        out_dg_dq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact minimum L-leg vs R-leg capsule gap [B] and analytical gradient [B, ND]."""
        q_c = q29 if (q29.dtype == torch.float32 and q29.is_contiguous()) else q29.float().contiguous()
        b = int(q_c.shape[0])
        gap = out_gap if out_gap is not None else torch.empty((b,), dtype=torch.float32, device=self.device)
        dg = out_dg_dq if out_dg_dq is not None else torch.empty((b, self.num_dofs), dtype=torch.float32, device=self.device)
        rc = self._lib.g1_launch_capsule_sc_leg_gap_grad(
            ctypes.c_void_p(self._handle),
            b,
            ctypes.c_void_p(q_c.data_ptr()),
            ctypes.c_void_p(gap.data_ptr()),
            ctypes.c_void_p(dg.data_ptr()),
            _stream_ptr(self.device),
        )
        _check_cuda_rc(rc, "g1_launch_capsule_sc_leg_gap_grad")
        return gap, dg


class NativeCapsuleLegSeparator:
    """Drop-in replacement for `G1LegSeparator` (P_init): native CUDA Gauss-Newton leg separation."""

    def __init__(
        self,
        q_lo: torch.Tensor | None = None,
        q_hi: torch.Tensor | None = None,
        device: str | torch.device = "cuda:0",
        *,
        gap: float = 0.01,
        steps: int = 12,
        margin_eps: float = 0.002,
        bin_path: str | Path | None = None,
        # Accepted for 100% drop-in API compatibility with G1LegSeparator:
        desc_dir: str | Path | None = None,
    ):
        del q_lo, q_hi, desc_dir
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"NativeCapsuleLegSeparator requires a CUDA device, got {self.device}")
        self.gap = float(gap)
        self.steps = int(steps)
        self.margin_eps = float(margin_eps)
        self._lib, self._handle, info = _load_model_handle(bin_path, self.device)
        self.num_dofs = info["num_dofs"]
        self.num_leg_pairs = info["num_leg_pairs"]
        self.num_leg_dofs = info["num_leg_dofs"]

    @torch.no_grad()
    def separate_inplace(
        self,
        q_full: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        q_offset: int | None = None,
        out_moved: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Separate interpenetrating legs to >= `gap` in-place (100% CUDA-Graph-safe, zero host sync!).

        Supports both full G1 `qpos` `[B, 36]` (auto `q_offset=7`) and joint-only `q` `[B, 29]` (`q_offset=0`).
        """
        assert q_full.is_cuda and q_full.dtype == torch.float32 and q_full.is_contiguous(), (
            "q_full must be contiguous float32 CUDA tensor for in-place CUDA-Graph-safe separation"
        )
        b, stride = int(q_full.shape[0]), int(q_full.shape[1])
        if q_offset is None:
            q_offset = 7 if stride == self.num_dofs + 7 else 0
        assert q_offset + self.num_dofs <= stride

        if active_mask is not None:
            mask_u8 = active_mask.to(dtype=torch.uint8).contiguous()
            assert mask_u8.shape == (b,)
            mask_ptr = ctypes.c_void_p(mask_u8.data_ptr())
        else:
            mask_ptr = ctypes.c_void_p(0)

        if out_moved is not None:
            moved_u8 = out_moved.view(torch.uint8)
            assert moved_u8.is_contiguous() and moved_u8.shape == (b,)
        else:
            moved_u8 = torch.empty((b,), dtype=torch.uint8, device=self.device)

        rc = self._lib.g1_launch_capsule_pinit_separate(
            ctypes.c_void_p(self._handle),
            b,
            stride,
            int(q_offset),
            ctypes.c_void_p(q_full.data_ptr()),
            mask_ptr,
            self.gap,
            self.margin_eps,
            self.steps,
            ctypes.c_void_p(moved_u8.data_ptr()),
            _stream_ptr(self.device),
        )
        _check_cuda_rc(rc, "g1_launch_capsule_pinit_separate")
        return moved_u8.view(torch.bool) if out_moved is None else out_moved
