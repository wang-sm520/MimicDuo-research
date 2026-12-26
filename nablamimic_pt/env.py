"""GPU-Resident Vectorized G1 Motion-Tracking Environment, ReplayPool & SuperMimicBinSampler.

Zero manager-based API, zero host-device syncs, 100% CUDA Graph capturable from iter 0.
Exact algorithmic parity with official NablaMimic v0.2.0 (third_party/NablaMimic/src/nablamimic/env.py):
  - Exact 14-body BeyondMimic anchor-reanchored tracking reward + smooth termination penalty
  - Exact action_change fresh-state test:
      (prev_ep == 0) | (all(prev_a == 0) & all(hist == hist[:, :1]))
  - Exact reset noise (pos, world-frame axis-angle left-mul rpy, vel, soft-clipped joints)
  - Exact DR (foot friction U[0.3, 1.2], enc_bias U[-0.01, 0.01], torso CoM U(+- [0.025, 0.05, 0.05]))
  - Zero-sync branchless device-CDF reset sampling & torch.where state selection
  - Zero-sync ReplayPool (BF16 hist, FP32 q/v/ws/prev_a/xi, int32 frame/ep, device ptr/size)
  - Zero-sync SuperMimicBinSampler (n_bins=8823, BIN=50, g_max, scatter_add_ over all H*W transitions)
  - Dual task backend: --task-backend {cuda, pytorch}
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from g1cuda.sim import (
    G1_NQ,
    G1_NU,
    G1_NUM_LINKS,
    G1_NV,
    G1CudaSim,
    G1Kinematics,
    _G1AdjConfig,
    _G1SimConfig,
    _ptr,
)

from .motion import (
    ANCHOR_K,
    BIN_SIZE,
    BM_BODIES,
    CRITIC_DIM,
    DEFAULT_BAKED_MODEL,
    DT,
    GOAL_ANC_DIM,
    GOAL_REF_DIM,
    HIST,
    MAX_REWARD,
    PROPRIO_DIM,
    REW_W,
    SCALE_AVEL,
    SCALE_JVEL,
    STD,
    TERMS,
    TORSO_LINK_ID,
    G1RobotConst,
    MotionLibGPU,
)


# ============================================================================
# Quaternion Math (unified wxyz convention matching MuJoCo / env.py)
# ============================================================================
def xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 3:4], q[..., 0:3]], dim=-1)


def wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 1:4], q[..., 0:1]], dim=-1)


def q_inv(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 0:1], -q[..., 1:4]], dim=-1)


def q_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def q_rot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[..., 0:1]
    u = q[..., 1:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def q_rot_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[..., 0:1]
    u = -q[..., 1:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def q_yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    h = 0.5 * yaw
    z0 = torch.zeros_like(h)
    return torch.stack([torch.cos(h), z0, z0, torch.sin(h)], dim=-1)


def q_gravity_b(q_wxyz: torch.Tensor) -> torch.Tensor:
    """World (0, 0, -1) expressed in body frame = R(q)^T @ [0, 0, -1]."""
    w, x, y, z = q_wxyz.unbind(-1)
    return torch.stack([
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ], dim=-1)


def q_rot6d(q_wxyz: torch.Tensor) -> torch.Tensor:
    """First two columns of R(q_wxyz): [col0 (3), col1 (3)], matching env.py _anchor_rel_pq."""
    w, x, y, z = q_wxyz.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)


def q_angle_sq(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Exact squared rotation angle between unit quaternions (env.py _quat_angle_sq)."""
    e = q_mul(q1, q_inv(q2))
    vn = torch.sqrt((e[..., 1:4] ** 2).sum(dim=-1) + 1e-12)
    ang = 2.0 * torch.atan2(vn, e[..., 0].abs())
    return ang * ang


def axis_angle_to_q_wxyz(rpy: torch.Tensor) -> torch.Tensor:
    """Matches env.py reset(): axis = rpy / (||rpy|| + 1e-9), angle = ||rpy||."""
    norm = torch.linalg.norm(rpy, dim=-1, keepdim=True)
    axis = rpy / (norm + 1e-9)
    half = 0.5 * norm
    return torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)


# ============================================================================
# Safe Non-Finite Guard & Zero-Sync Median Clipping (CUDA-Graph Capturable!)
# ============================================================================
class _SafeFiniteFn(torch.autograd.Function):
    """Forward: where(isfinite(x), x, 0). Backward: zeroes cotangent where x or g is non-finite."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        mask = torch.isfinite(x)
        ctx.save_for_backward(mask)
        return torch.where(mask, x, torch.zeros_like(x))

    @staticmethod
    def backward(ctx, g: torch.Tensor) -> torch.Tensor:
        (mask,) = ctx.saved_tensors
        return torch.where(mask & torch.isfinite(g), g, torch.zeros_like(g))


def safe_finite(x: torch.Tensor) -> torch.Tensor:
    return _SafeFiniteFn.apply(x)


def zero_sync_live_median(nrm_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact nanmedian over strictly positive entries of nrm_flat[M] >= 0 with ZERO host sync.

    Returns (med, n_live_i64, live_mask). 100% CUDA-graph capturable, matches jnp.nanmedian
    for both odd and even live counts.
    """
    m = nrm_flat.numel()
    live = nrm_flat > 0.0
    n_live = live.sum(dtype=torch.int64)
    n_zero = m - n_live
    s_nrm, _ = torch.sort(nrm_flat)
    j_lo = (n_zero + (n_live - 1).clamp_min(0) // 2).clamp(0, m - 1)
    j_hi = (n_zero + n_live // 2).clamp(0, m - 1)
    med = s_nrm.index_select(0, torch.stack([j_lo, j_hi])).mean()
    return med, n_live, live


class _ClipRowsToMedianFn(torch.autograd.Function):
    """Exact mirror of nets.clip_rows_to_median with ZERO host sync (CUDA-graph capturable)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, kappa: float, probe: torch.Tensor | None):
        ctx.kappa = float(kappa)
        ctx.has_probe = probe is not None
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        nrm = torch.sqrt((g * g).sum(dim=-1))
        med, n_live, live = zero_sync_live_median(nrm)
        thr = torch.where(n_live > 0, ctx.kappa * med, torch.full_like(med, float("inf")))
        s = torch.minimum(torch.ones_like(nrm), thr / (nrm + 1e-30))
        g_out = g * s.unsqueeze(-1)
        if ctx.has_probe:
            n_live_f = n_live.clamp_min(1).to(g.dtype)
            frac = (live & (s < 1.0)).to(g.dtype).sum() / n_live_f
            removed = torch.where(
                n_live > 0,
                1.0 - (nrm * s).sum() / (nrm.sum() + 1e-30),
                torch.zeros_like(frac),
            )
            g_probe = torch.stack([frac, removed])
        else:
            g_probe = None
        return g_out, None, g_probe


def clip_rows_to_median_pt(
    x: torch.Tensor,
    kappa: float,
    probe: torch.Tensor | None = None,
) -> torch.Tensor:
    return _ClipRowsToMedianFn.apply(x, kappa, probe)


@torch.no_grad()
def median_clip_window_pt(
    g: torch.Tensor,
    kappa: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Whole-window PODS median clip on g[H, W, 29] (zero-sync, matches train.py lines 614-631).

    Returns (g_clipped [H, W, 29], live [H, W] bool, at_clip_stats [4] float32):
      at_clip_stats = [share_clipped, mean_shrink, share_gt_100x_median, nonfin_count].
    """
    nonfin = (~torch.isfinite(g)).any(dim=-1)
    g_clean = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
    nrm = torch.sqrt((g_clean * g_clean).sum(dim=-1))
    nrm_flat = nrm.reshape(-1)
    med_raw, n_live, live_flat = zero_sync_live_median(nrm_flat)
    live = live_flat.view_as(nrm)
    if kappa is not None:
        thr = torch.where(n_live > 0, float(kappa) * med_raw, torch.full_like(med_raw, float("inf")))
        sc = torch.minimum(torch.ones_like(nrm), thr / (nrm + 1e-30))
        g_out = g_clean * sc.unsqueeze(-1)
    else:
        sc = torch.ones_like(nrm)
        g_out = g_clean

    cl = live & (sc < 1.0)
    n_live_f = n_live.clamp_min(1).to(g.dtype)
    share_clipped = cl.to(g.dtype).sum() / n_live_f
    mean_shrink = torch.where(live, 1.0 - sc, torch.zeros_like(sc)).sum() / n_live_f
    gt100 = (live & (nrm > 100.0 * med_raw)).to(g.dtype).sum() / n_live_f
    nonfin_cnt = nonfin.to(g.dtype).sum()
    at_clip = torch.stack([share_clipped, mean_shrink, gt100, nonfin_cnt])
    return g_out, live, at_clip


# ============================================================================
# Functional Pure G1Cuda Step + Kinematics Autograd Op (Exact Per-Step DR!)
# ============================================================================
_PURE_CONFIGURED: set[int] = set()


def _ensure_pure_ffi(lib: ctypes.CDLL) -> None:
    lid = id(lib)
    if lid in _PURE_CONFIGURED:
        return
    vp, i32 = ctypes.c_void_p, ctypes.c_int32
    lib.g1_launch_forward_pure.argtypes = [
        ctypes.POINTER(_G1SimConfig),
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, i32, vp, vp, i32,
        vp, vp, vp,
        vp,
    ]
    lib.g1_launch_forward_pure.restype = i32
    _PURE_CONFIGURED.add(lid)


class _PureStepKinFn(torch.autograd.Function):
    """Pure functional differentiable step + 32-link kinematics saving per-step (mu, com)."""

    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        v_in: torch.Tensor,
        ws_in: torch.Tensor,
        ctrl: torch.Tensor,
        mu_robot: torch.Tensor,
        com_off: torch.Tensor,
        sim: G1CudaSim,
        substeps: int,
    ):
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[3]
        q_c = q_in.contiguous()
        v_c = v_in.contiguous()
        ws_c = ws_in.contiguous()
        u_c = ctrl.contiguous()
        mu_c = mu_robot.contiguous()
        com_c = com_off.contiguous()
        W = q_c.shape[0]
        dev = q_c.device

        q_out = torch.empty_like(q_c)
        v_out = torch.empty_like(v_c)
        ws_out = torch.empty_like(ws_c)
        xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
        cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
        scom = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        tape_u8 = (
            torch.empty((substeps, W, sim.tape_bytes_per_substep), dtype=torch.uint8, device=dev)
            if need_grad
            else None
        )

        _ensure_pure_ffi(sim._lib)
        cfg = _G1SimConfig(
            num_worlds=W,
            substeps=int(substeps),
            max_iterations=sim.max_iterations,
            use_implicit_stiffness=int(sim.use_implicit_stiffness),
            warm_start=int(sim.warm_start),
            enable_gravity=int(sim.enable_gravity),
            record_tape=int(need_grad),
            _pad0=0,
            dt=sim.dt,
            solver_tol=sim.solver_tol,
            floor_friction=sim.floor_friction,
            _pad1=0.0,
        )
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = sim._lib.g1_launch_forward_pure(
            ctypes.byref(cfg),
            _ptr(q_c), _ptr(v_c), _ptr(u_c),
            _ptr(mu_c), _ptr(com_c),
            ctypes.c_void_p(0),
            _ptr(q_out), _ptr(v_out),
            _ptr(ws_c), _ptr(ws_out),
            0,  # clear_ws=0: per-env zero ws_in cold-starts automatically!
            _ptr(tape_u8),
            ctypes.c_void_p(0),
            int(sim.fwd_wpb),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_forward_pure failed (CUDA error {rc})")

        rc = sim._lib.g1_launch_kin_fwd(
            W, _ptr(q_out), _ptr(v_out), _ptr(com_c),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")

        if need_grad:
            ctx.save_for_backward(tape_u8, q_out, v_out, u_c, mu_c, com_c)
            ctx.sim = sim
            ctx.substeps = int(substeps)
        ctx.mark_non_differentiable(ws_out)
        return q_out, v_out, ws_out, xpos, xquat, cvel, scom

    @staticmethod
    def backward(ctx, gq_out, gv_out, _gws, g_xpos, g_xquat, g_cvel, g_scom):
        tape_u8, q_out, v_out, u_c, mu_c, com_c = ctx.saved_tensors
        sim: G1CudaSim = ctx.sim
        W = u_c.shape[0]
        dev = u_c.device
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        gq_tot = torch.zeros((W, G1_NQ), dtype=torch.float32, device=dev) if gq_out is None else gq_out.contiguous().clone()
        gv_tot = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev) if gv_out is None else gv_out.contiguous().clone()

        if g_xpos is not None or g_xquat is not None or g_cvel is not None or g_scom is not None:
            gx = torch.zeros((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev) if g_xpos is None else g_xpos.contiguous()
            gq = torch.zeros((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev) if g_xquat is None else g_xquat.contiguous()
            gv = torch.zeros((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev) if g_cvel is None else g_cvel.contiguous()
            gc = torch.zeros((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev) if g_scom is None else g_scom.contiguous()
            rc = sim._lib.g1_launch_kin_vjp(
                W, _ptr(q_out), _ptr(v_out), _ptr(com_c),
                _ptr(gx), _ptr(gq), _ptr(gv), _ptr(gc), _ptr(gq_tot), _ptr(gv_tot), st,
            )
            if rc != 0:
                raise RuntimeError(f"g1_launch_kin_vjp failed (CUDA error {rc})")

        gq_in = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        gv_in = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        gctrl = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        acfg = _G1AdjConfig(
            num_worlds=W,
            substeps=ctx.substeps,
            clamp_mode=int(sim.clamp_mode),
            use_implicit_stiffness=int(sim.use_implicit_stiffness),
            clamp_soft=float(sim.clamp_soft),
            grad_decay=float(sim.grad_decay),
            impulse_clip=float(sim.impulse_clip),
            dt=sim.dt,
            floor_friction=sim.floor_friction,
            enable_gravity=int(sim.enable_gravity),
            _pad0=0,
            _pad1=0,
        )
        rc = sim._lib.g1_launch_adjoint(
            ctypes.byref(acfg),
            _ptr(tape_u8), _ptr(u_c), _ptr(mu_c), _ptr(com_c),
            _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), ctypes.c_void_p(0),
            int(sim.adj_wpb),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_adjoint failed (CUDA error {rc})")

        return (
            gq_in if ctx.needs_input_grad[0] else None,
            gv_in if ctx.needs_input_grad[1] else None,
            None,
            gctrl if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
        )


@torch.no_grad()
def _pure_step_notape(
    q_in: torch.Tensor,
    v_in: torch.Tensor,
    ws_in: torch.Tensor,
    ctrl: torch.Tensor,
    mu_robot: torch.Tensor,
    com_off: torch.Tensor,
    sim: G1CudaSim,
    substeps: int,
    *,
    with_kin: bool = False,
):
    q_c = q_in.contiguous()
    v_c = v_in.contiguous()
    ws_c = ws_in.contiguous()
    u_c = ctrl.contiguous()
    mu_c = mu_robot.contiguous()
    com_c = com_off.contiguous()
    W = q_c.shape[0]
    dev = q_c.device

    q_out = torch.empty_like(q_c)
    v_out = torch.empty_like(v_c)
    ws_out = torch.empty_like(ws_c)

    _ensure_pure_ffi(sim._lib)
    cfg = _G1SimConfig(
        num_worlds=W,
        substeps=int(substeps),
        max_iterations=sim.max_iterations,
        use_implicit_stiffness=int(sim.use_implicit_stiffness),
        warm_start=int(sim.warm_start),
        enable_gravity=int(sim.enable_gravity),
        record_tape=0,
        _pad0=0,
        dt=sim.dt,
        solver_tol=sim.solver_tol,
        floor_friction=sim.floor_friction,
        _pad1=0.0,
    )
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = sim._lib.g1_launch_forward_pure(
        ctypes.byref(cfg),
        _ptr(q_c), _ptr(v_c), _ptr(u_c),
        _ptr(mu_c), _ptr(com_c),
        ctypes.c_void_p(0),
        _ptr(q_out), _ptr(v_out),
        _ptr(ws_c), _ptr(ws_out),
        0,
        ctypes.c_void_p(0),
        ctypes.c_void_p(0),
        int(sim.fwd_wpb),
        ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
        st,
    )
    if rc != 0:
        raise RuntimeError(f"g1_launch_forward_pure(notape) failed (CUDA error {rc})")
    if not with_kin:
        return q_out, v_out, ws_out

    xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
    xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
    cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
    scom = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
    rc = sim._lib.g1_launch_kin_fwd(
        W, _ptr(q_out), _ptr(v_out), _ptr(com_c),
        _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
    )
    if rc != 0:
        raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")
    return q_out, v_out, ws_out, G1Kinematics(xpos, xquat, cvel, scom)


@torch.no_grad()
def _pure_kin_fwd(
    q: torch.Tensor,
    v: torch.Tensor,
    com_off: torch.Tensor,
    sim: G1CudaSim,
) -> G1Kinematics:
    q_c, v_c, com_c = q.contiguous(), v.contiguous(), com_off.contiguous()
    W = q_c.shape[0]
    dev = q_c.device
    xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
    xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
    cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
    scom = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = sim._lib.g1_launch_kin_fwd(
        W, _ptr(q_c), _ptr(v_c), _ptr(com_c),
        _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
    )
    if rc != 0:
        raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")
    return G1Kinematics(xpos, xquat, cvel, scom)


# ============================================================================
# Environment Config & State Container
# ============================================================================
@dataclass(frozen=True)
class EnvConfig:
    dt: float = 0.005
    substeps: int = 4
    solver_iterations: int = 10
    solver_tol: float = 1e-4
    dr: bool = True
    obs_noise: bool = True
    reset_noise: bool = True
    term_height: float = 0.25
    term_tilt: float = 0.80
    term_penalty: tuple[float, float, float] | None = (2.0, 0.08, 0.10)
    residual_action: bool = True
    action_rate_space: str = "setpoint"  # "setpoint" | "raw"
    max_episode_steps: int = 500
    use_implicit_stiffness: bool = True
    warm_start: bool = True
    clamp_mode: int = 1
    clamp_soft: float = 0.2
    grad_decay: float = 1.0
    impulse_clip: float = 0.0
    task_backend: str = "cuda"  # "cuda" (falls back to pytorch if task_ops missing) | "pytorch"


class EnvState(NamedTuple):
    q: torch.Tensor        # (W, 36) f32 xyzw
    v: torch.Tensor        # (W, 35) f32
    ws: torch.Tensor       # (W, 35) f32 warm-start velocity
    frame: torch.Tensor    # (W,) int64
    ep: torch.Tensor       # (W,) int32
    hist: torch.Tensor     # (W, 10, 93) f32
    prev_a: torch.Tensor   # (W, 29) f32
    xi_fric: torch.Tensor  # (W,) f32
    xi_enc: torch.Tensor   # (W, 29) f32
    xi_com: torch.Tensor   # (W, 3) f32

    def copy_from_(self, other: "EnvState") -> None:
        self.q.copy_(other.q)
        self.v.copy_(other.v)
        self.ws.copy_(other.ws)
        self.frame.copy_(other.frame)
        self.ep.copy_(other.ep)
        self.hist.copy_(other.hist)
        self.prev_a.copy_(other.prev_a)
        self.xi_fric.copy_(other.xi_fric)
        self.xi_enc.copy_(other.xi_enc)
        self.xi_com.copy_(other.xi_com)

    def tensors(self) -> list[torch.Tensor]:
        return [
            self.q, self.v, self.ws, self.frame, self.ep,
            self.hist, self.prev_a, self.xi_fric, self.xi_enc, self.xi_com,
        ]


def select_reset_state(done: torch.Tensor, rst: EnvState, nxt: EnvState) -> EnvState:
    """Branchless torch.where state selection (zero sync, CUDA-graph capturable)."""
    d1 = done
    d2 = done.unsqueeze(-1)
    d3 = d2.unsqueeze(-1)
    return EnvState(
        q=torch.where(d2, rst.q, nxt.q),
        v=torch.where(d2, rst.v, nxt.v),
        ws=torch.where(d2, rst.ws, nxt.ws),
        frame=torch.where(d1, rst.frame, nxt.frame),
        ep=torch.where(d1, rst.ep, nxt.ep),
        hist=torch.where(d3, rst.hist, nxt.hist),
        prev_a=torch.where(d2, rst.prev_a, nxt.prev_a),
        xi_fric=torch.where(d1, rst.xi_fric, nxt.xi_fric),
        xi_enc=torch.where(d2, rst.xi_enc, nxt.xi_enc),
        xi_com=torch.where(d2, rst.xi_com, nxt.xi_com),
    )


# ============================================================================
# Zero-Sync GPU ReplayPool (Capturable from iter 0!)
# ============================================================================
class ReplayPool:
    """FIFO GPU replay pool with device-resident slot_t & size_t and BF16 hist."""

    def __init__(self, replay_steps: int, collect_envs: int, device: torch.device):
        self.replay_steps = int(replay_steps)
        self.collect_envs = int(collect_envs)
        self.capacity = self.replay_steps * self.collect_envs
        self.device = torch.device(device)

        S, C = self.replay_steps, self.collect_envs
        self.q = torch.empty((S, C, G1_NQ), dtype=torch.float32, device=device)
        self.v = torch.empty((S, C, G1_NV), dtype=torch.float32, device=device)
        self.ws = torch.empty((S, C, G1_NV), dtype=torch.float32, device=device)
        self.frame = torch.empty((S, C), dtype=torch.int32, device=device)
        self.ep = torch.empty((S, C), dtype=torch.int32, device=device)
        self.hist = torch.empty((S, C, HIST, PROPRIO_DIM), dtype=torch.bfloat16, device=device)
        self.prev_a = torch.empty((S, C, G1_NU), dtype=torch.float32, device=device)
        self.xi_fric = torch.empty((S, C), dtype=torch.float32, device=device)
        self.xi_enc = torch.empty((S, C, G1_NU), dtype=torch.float32, device=device)
        self.xi_com = torch.empty((S, C, 3), dtype=torch.float32, device=device)

        # Device-resident pointers (1-elem int64 for index_copy_ + 0-dim views for telemetry)
        self.slot_idx = torch.zeros((1,), dtype=torch.int64, device=device)
        self.ptr_t = torch.zeros((), dtype=torch.int64, device=device)
        self.size_t = torch.zeros((), dtype=torch.int64, device=device)

        # Flat zero-copy views for uniform sampling
        cap = self.capacity
        self._q_f = self.q.view(cap, G1_NQ)
        self._v_f = self.v.view(cap, G1_NV)
        self._ws_f = self.ws.view(cap, G1_NV)
        self._frame_f = self.frame.view(cap)
        self._ep_f = self.ep.view(cap)
        self._hist_f = self.hist.view(cap, HIST, PROPRIO_DIM)
        self._prev_a_f = self.prev_a.view(cap, G1_NU)
        self._xi_fric_f = self.xi_fric.view(cap)
        self._xi_enc_f = self.xi_enc.view(cap, G1_NU)
        self._xi_com_f = self.xi_com.view(cap, 3)

    @property
    def nbytes(self) -> int:
        return sum(
            t.nbytes
            for t in (
                self.q, self.v, self.ws, self.frame, self.ep,
                self.hist, self.prev_a, self.xi_fric, self.xi_enc, self.xi_com,
            )
        )

    def meta_tensors(self) -> list[torch.Tensor]:
        """Pointers mutated by push_inplace (for CUDA graph snapshot/restore)."""
        return [self.slot_idx, self.ptr_t, self.size_t]

    @torch.no_grad()
    def init_from_state(self, st: EnvState) -> None:
        """Exact train.py init_collector: slot 0 gets initial collector state, size = collect_envs."""
        self.slot_idx.zero_()
        self.ptr_t.zero_()
        self.size_t.zero_()
        self.push_inplace(st)

    @torch.no_grad()
    def push_inplace(self, st: EnvState) -> None:
        """Zero-sync slab write into ring buffer at slot_idx (CUDA-graph capturable)."""
        idx = self.slot_idx
        self.q.index_copy_(0, idx, st.q.unsqueeze(0))
        self.v.index_copy_(0, idx, st.v.unsqueeze(0))
        self.ws.index_copy_(0, idx, st.ws.unsqueeze(0))
        self.frame.index_copy_(0, idx, st.frame.to(torch.int32).unsqueeze(0))
        self.ep.index_copy_(0, idx, st.ep.to(torch.int32).unsqueeze(0))
        self.hist.index_copy_(0, idx, st.hist.to(torch.bfloat16).unsqueeze(0))
        self.prev_a.index_copy_(0, idx, st.prev_a.unsqueeze(0))
        self.xi_fric.index_copy_(0, idx, st.xi_fric.unsqueeze(0))
        self.xi_enc.index_copy_(0, idx, st.xi_enc.unsqueeze(0))
        self.xi_com.index_copy_(0, idx, st.xi_com.unsqueeze(0))

        self.slot_idx.add_(1).remainder_(self.replay_steps)
        self.ptr_t.copy_(self.slot_idx[0] * self.collect_envs)
        self.size_t.add_(self.collect_envs).clamp_(max=self.capacity)

    @torch.no_grad()
    def sample(self, batch_size: int) -> EnvState:
        """Zero-sync uniform draw over filled prefix [0, size_t) (CUDA-graph capturable)."""
        u = torch.rand((batch_size,), dtype=torch.float64, device=self.device)
        pick = torch.floor(u * self.size_t.to(torch.float64)).to(torch.int64).clamp(0, self.capacity - 1)
        return EnvState(
            q=self._q_f[pick],
            v=self._v_f[pick],
            ws=self._ws_f[pick],
            frame=self._frame_f[pick].to(torch.int64),
            ep=self._ep_f[pick],
            hist=self._hist_f[pick].to(torch.float32),
            prev_a=self._prev_a_f[pick],
            xi_fric=self._xi_fric_f[pick],
            xi_enc=self._xi_enc_f[pick],
            xi_com=self._xi_com_f[pick],
        )


# ============================================================================
# Zero-Sync SuperMimic 1s-Bin Adaptive Reset Sampler (Exact train.py!)
# ============================================================================
class SuperMimicBinSampler:
    """Exact mirror of train.py SuperMimic reset sampling (--reset-sampling supermimic --uniform-over bins).

    - n_bins = (n_frames - 1) // 50 + 1  (8823 for 40 LAFAN1 clips)
    - g_max = MAX_REWARD * (1 - gamma^max_ep) / (1 - gamma)
    - Updates over ALL H*W post-transition (frame, tgt) pairs via scatter_add_
    - stat = where(c > 0, 0.9*stat + 0.1*(s/c), stat)
    - past = 0.995*past + 0.005*bin_weights(stat)
    - probs = 0.5*uni_bins + 0.4*hard + 0.1*past_norm
    - Builds float64 device CDF for zero-sync branchless torch.searchsorted sampling!
    """

    def __init__(
        self,
        lib: MotionLibGPU,
        *,
        gamma: float = 0.99,
        max_episode_steps: int = 500,
        mode: str = "supermimic",
        uniform_over: str = "bins",
        bin_size: int = BIN_SIZE,
    ):
        assert mode in ("supermimic", "uniform"), mode
        assert uniform_over in ("bins", "frames"), uniform_over
        self.device = lib.device
        self.n_frames = lib.n_frames
        self.mode = mode
        self.uniform_over = uniform_over
        self.bin_size = int(bin_size)
        self.g_max = float(MAX_REWARD * (1.0 - (gamma ** max_episode_steps)) / (1.0 - gamma))

        bins = torch.arange(self.n_frames, dtype=torch.long, device=self.device) // self.bin_size
        self.n_bins = int(bins[-1].item()) + 1
        self.bins = bins
        self.valid_f = lib.valid.to(torch.float32)

        bin_count = torch.zeros((self.n_bins,), dtype=torch.float32, device=self.device)
        bin_count.scatter_add_(0, self.bins, self.valid_f)
        self.bin_count = bin_count
        self.bin_active = bin_count > 0.0
        self.inv_bin_count = 1.0 / bin_count.clamp_min(1.0)

        # Precompute static uniform frame distribution
        if uniform_over == "bins":
            n_active = self.bin_active.to(torch.float32).sum().clamp_min(1.0)
            uni_w = torch.where(self.bin_active, 1.0 / n_active, torch.zeros_like(bin_count))
            self.uni_probs = self._per_frame(uni_w)
        else:
            self.uni_probs = self.valid_f / self.valid_f.sum().clamp_min(1.0)

        # Mutable bin statistics (exact train.py initial values)
        self.stat = torch.ones((self.n_bins,), dtype=torch.float32, device=self.device)
        n_active_f = self.bin_active.to(torch.float32).sum().clamp_min(1.0)
        self.past = torch.where(self.bin_active, 1.0 / n_active_f, torch.zeros_like(bin_count))

        # Device CDF (float64 for exact precision over 441k frames)
        self.probs = torch.empty((self.n_frames,), dtype=torch.float32, device=self.device)
        self.cdf = torch.empty((self.n_frames,), dtype=torch.float64, device=self.device)
        self.rebuild_cdf_()

    def mutable_tensors(self) -> list[torch.Tensor]:
        return [self.stat, self.past, self.probs, self.cdf]

    def _per_frame(self, bin_w: torch.Tensor) -> torch.Tensor:
        return torch.where(self.valid_f > 0.0, bin_w[self.bins] * self.inv_bin_count[self.bins], 0.0)

    def _bin_weights(self, stat: torch.Tensor) -> torch.Tensor:
        if self.mode == "supermimic":
            logits = torch.where(self.bin_active, -25.0 * stat, torch.full_like(stat, -1e9))
        else:
            scale = stat.max().clamp_min(1e-6)
            logits = torch.where(self.bin_active, -25.0 * stat / scale, torch.full_like(stat, -1e9))
        w = torch.where(self.bin_active, torch.softmax(logits, dim=0), torch.zeros_like(stat))
        return w / w.sum().clamp_min(1e-30)

    @torch.no_grad()
    def rebuild_cdf_(self) -> None:
        if self.mode == "uniform":
            p = self.uni_probs
        else:
            hard = self._per_frame(self._bin_weights(self.stat))
            hist = self._per_frame(self.past / self.past.sum().clamp_min(1e-30))
            p = 0.5 * self.uni_probs + 0.4 * hard + 0.1 * hist
        self.probs.copy_(p)
        c = torch.cumsum(p.to(torch.float64), dim=0)
        c.div_(c[-1].clamp_min(1e-30))
        c[-1].fill_(1.0)
        self.cdf.copy_(c)

    @torch.no_grad()
    def update_inplace(
        self,
        frames_post: torch.Tensor,
        td_tgt: torch.Tensor,
        *,
        r_seq: torch.Tensor | None = None,
        term_seq: torch.Tensor | None = None,
    ) -> None:
        """Exact train.py stats_step bin update over ALL H*W post-transition pairs (zero-sync)."""
        if self.mode == "supermimic":
            q = (td_tgt / self.g_max).reshape(-1)
        else:
            assert r_seq is not None and term_seq is not None
            q = ((r_seq / MAX_REWARD) * (~term_seq).to(r_seq.dtype)).reshape(-1)
        f_flat = frames_post.reshape(-1)
        b = self.bins[f_flat if f_flat.dtype == torch.long else f_flat.long()]
        s = torch.zeros_like(self.stat)
        c = torch.zeros_like(self.stat)
        s.scatter_add_(0, b, q)
        c.scatter_add_(0, b, torch.ones_like(q))
        new_stat = torch.where(c > 0.0, 0.9 * self.stat + 0.1 * (s / c.clamp_min(1.0)), self.stat)
        new_past = 0.995 * self.past + 0.005 * self._bin_weights(new_stat)
        self.stat.copy_(new_stat)
        self.past.copy_(new_past)
        self.rebuild_cdf_()

    @torch.no_grad()
    def sample_frames(self, n: int) -> torch.Tensor:
        """Zero-sync branchless frame draw via float64 CDF searchsorted (never picks invalid frames)."""
        u = torch.rand((n,), dtype=torch.float64, device=self.device) * (1.0 - 1e-12)
        return torch.searchsorted(self.cdf, u, right=True).clamp(0, self.n_frames - 1)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"stat": self.stat.detach().cpu(), "past": self.past.detach().cpu()}

    @torch.no_grad()
    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.stat.copy_(torch.as_tensor(d["stat"], dtype=torch.float32, device=self.device))
        self.past.copy_(torch.as_tensor(d["past"], dtype=torch.float32, device=self.device))
        self.rebuild_cdf_()


# ============================================================================
# Optional G1TaskEngine Loader (--task-backend cuda)
# ============================================================================
def try_import_task_engine():
    try:
        from g1cuda.task_ops import G1TaskEngine  # type: ignore[import-not-found]
        return G1TaskEngine
    except ImportError:
        return None


# ============================================================================
# Vectorized GPU Tracking Environment (G1TrackingEnv)
# ============================================================================
class G1TrackingEnv:
    """Clean GPU-resident vectorized G1 tracking environment on G1Cuda (no manager API)."""

    def __init__(
        self,
        lib: MotionLibGPU,
        const: G1RobotConst,
        num_envs: int,
        cfg: EnvConfig = EnvConfig(),
        *,
        max_horizon: int = 64,
        model_path: str | Path = DEFAULT_BAKED_MODEL,
    ):
        assert cfg.action_rate_space in ("setpoint", "raw"), cfg.action_rate_space
        self.lib = lib
        self.is_bones = bool(getattr(lib, "is_bones", False))
        self.const = const
        self.num_envs = int(num_envs)
        self.max_horizon = int(max_horizon)
        self.cfg = cfg
        self.device = lib.device
        self.model_path = Path(model_path).resolve()

        self.nu = G1_NU
        self.nq = G1_NQ
        self.nv = G1_NV
        self.goal_dim = GOAL_REF_DIM + GOAL_ANC_DIM
        self.hist_dim = HIST * PROPRIO_DIM
        self.critic_dim = CRITIC_DIM
        self.max_reward = MAX_REWARD

        # Resolve task backend ("cuda" when g1cuda.task_ops.G1TaskEngine is present, else "pytorch")
        self._task_engine: Any = None
        if cfg.task_backend == "cuda":
            TaskEngineCls = try_import_task_engine()
            if TaskEngineCls is not None:
                self._task_engine = self._init_task_engine(TaskEngineCls)
                self._task_engine.warmup()
                if self.is_bones:
                    self.lib.bind_engine(self._task_engine)
                self.backend = "cuda"
            else:
                self.backend = "pytorch"
        elif cfg.task_backend == "pytorch":
            self.backend = "pytorch"
        else:
            raise ValueError(f"Unknown task_backend: {cfg.task_backend}")

        # Construct G1CudaSim only when using pytorch fallback (avoids duplicate upload/buffers)
        self.sim = (
            None
            if self._task_engine is not None
            else G1CudaSim(
                self.num_envs,
                substeps=cfg.substeps,
                dt=cfg.dt,
                max_iterations=cfg.solver_iterations,
                solver_tol=cfg.solver_tol,
                floor_friction=1.0,
                use_implicit_stiffness=cfg.use_implicit_stiffness,
                warm_start=cfg.warm_start,
                enable_gravity=True,
                clamp_mode=cfg.clamp_mode,
                clamp_soft=cfg.clamp_soft,
                grad_decay=cfg.grad_decay,
                impulse_clip=cfg.impulse_clip,
                device=self.device,
                model_path=self.model_path,
            )
        )

    def _init_task_engine(self, cls: Any) -> Any:
        """Instantiate G1TaskEngine with exact NablaMimic v0.2.0 physics & task constants."""
        tp_w, tp_dz0, tp_dtilt0 = self.cfg.term_penalty if self.cfg.term_penalty is not None else (0.0, 0.08, 0.10)
        return cls(
            self.num_envs,
            max_horizon=self.max_horizon,
            substeps=self.cfg.substeps,
            dt=self.cfg.dt,
            max_iterations=self.cfg.solver_iterations,
            solver_tol=self.cfg.solver_tol,
            floor_friction=1.0,
            use_implicit_stiffness=self.cfg.use_implicit_stiffness,
            warm_start=self.cfg.warm_start,
            enable_gravity=True,
            clamp_mode=self.cfg.clamp_mode,
            clamp_soft=self.cfg.clamp_soft,
            grad_decay=self.cfg.grad_decay,
            impulse_clip=self.cfg.impulse_clip,
            control_dt=DT,
            term_height=self.cfg.term_height,
            term_tilt=self.cfg.term_tilt,
            tp_w=tp_w,
            tp_dz0=tp_dz0,
            tp_dtilt0=tp_dtilt0,
            residual_action=self.cfg.residual_action,
            action_rate_setpoint=(self.cfg.action_rate_space == "setpoint"),
            max_mclip_rows=max(self.num_envs, max(self.max_horizon, 1) * self.num_envs),
            device=self.device,
            model_path=self.model_path,
            q0=self.const.q0,
            action_scale=self.const.action_scale,
            soft_lo=self.const.soft_lo,
            soft_hi=self.const.soft_hi,
            ctrl_lo=self.const.ctrl_lo,
            ctrl_hi=self.const.ctrl_hi,
        )

    # ------------------------------------------------------------------ Physics & Kinematics
    def step_kin_diff(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        ws: torch.Tensor,
        ctrl: torch.Tensor,
        xi_fric: torch.Tensor,
        xi_com: torch.Tensor,
        *,
        slot: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, G1Kinematics]:
        """Differentiable physics step + 32-link kinematics (saves per-step DR for exact adjoint)."""
        if self._task_engine is not None:
            q2, v2, ws2, xpos, xquat, cvel = self._task_engine.step_kin_diff(
                q, v, ws, ctrl, xi_fric, xi_com, slot=slot
            )
            return q2, v2, ws2, G1Kinematics(xpos, xquat, cvel, None)  # type: ignore[arg-type]
        assert self.sim is not None
        q2, v2, ws2, xpos, xquat, cvel, scom = _PureStepKinFn.apply(
            q, v, ws, ctrl, xi_fric, xi_com, self.sim, self.cfg.substeps
        )
        return q2, v2, ws2, G1Kinematics(xpos, xquat, cvel, scom)

    @torch.no_grad()
    def step_notape(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        ws: torch.Tensor,
        ctrl: torch.Tensor,
        xi_fric: torch.Tensor,
        xi_com: torch.Tensor,
        *,
        with_kin: bool = False,
    ):
        """Fast forward-only step (no tape allocation, ideal for collector & eval)."""
        if self._task_engine is not None:
            q2, v2, ws2, xpos, xquat, cvel = self._task_engine.step_kin_notape(
                q, v, ws, ctrl, xi_fric, xi_com
            )
            if with_kin:
                return q2, v2, ws2, G1Kinematics(xpos, xquat, cvel, None)  # type: ignore[arg-type]
            return q2, v2, ws2
        assert self.sim is not None
        return _pure_step_notape(
            q, v, ws, ctrl, xi_fric, xi_com, self.sim, self.cfg.substeps, with_kin=with_kin
        )

    @torch.no_grad()
    def kin_fwd(self, q: torch.Tensor, v: torch.Tensor, xi_com: torch.Tensor) -> G1Kinematics:
        """Forward-only 32-link kinematics."""
        if self._task_engine is not None:
            xpos, xquat, cvel = self._task_engine.kin_fwd(q, v, xi_com)
            return G1Kinematics(xpos, xquat, cvel, None)  # type: ignore[arg-type]
        assert self.sim is not None
        return _pure_kin_fwd(q, v, xi_com, self.sim)

    def clip_rows_to_median(
        self,
        x: torch.Tensor,
        kappa: float,
        probe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._task_engine is not None:
            return self._task_engine.clip_rows_to_median(x, kappa=kappa, probe=probe, avg_even=True)
        return clip_rows_to_median_pt(x, kappa, probe)

    def hist_update_diff(
        self,
        hist_in: torch.Tensor,
        proprio_noisy: torch.Tensor,
        rst_hist: torch.Tensor,
        done_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable history shift + branchless reset select (fused CUDA kernel on cuda backend)."""
        if self._task_engine is not None:
            return self._task_engine.hist_update_diff(
                hist_in, proprio_noisy, rst_hist, done_mask, enable_noise=False
            )
        hist_next = torch.cat([hist_in[:, 1:, :], proprio_noisy.unsqueeze(1)], dim=1)
        return torch.where(done_mask.unsqueeze(-1).unsqueeze(-1), rst_hist, hist_next)

    def median_clip_window(
        self,
        g: torch.Tensor,
        kappa: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._task_engine is not None and kappa is not None:
            nonfin_cnt = (~torch.isfinite(g)).any(dim=-1).to(torch.float32).sum()
            g_out = g.contiguous().clone()
            stats2 = torch.empty((2,), dtype=torch.float32, device=g.device)
            self._task_engine.median_clip_inplace(
                g_out, kappa=float(kappa), stats_out=stats2, accumulate_stats=False, avg_even=True
            )
            live = (g_out * g_out).sum(dim=-1) > 0.0
            at_clip = torch.stack([stats2[0], stats2[1], torch.zeros_like(nonfin_cnt), nonfin_cnt])
            return g_out, live, at_clip
        return median_clip_window_pt(g, kappa)

    # ------------------------------------------------------------------ Observations
    def normalize_xi(
        self,
        xi_fric: torch.Tensor,
        xi_enc: torch.Tensor,
        xi_com: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([
            ((xi_fric - 0.75) / 0.45).unsqueeze(-1),
            xi_enc * 100.0,   # / 0.01
            xi_com * 20.0,    # / 0.05
        ], dim=-1)

    def proprio(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        xi_enc: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> torch.Tensor:
        grav_b = q_gravity_b(xyzw_to_wxyz(q[:, 3:7]))
        return torch.cat([
            q[:, 7:] - self.const.q0 + xi_enc,
            v[:, 6:] * SCALE_JVEL,
            v[:, 3:6] * SCALE_AVEL,
            grav_b,
            prev_a,
        ], dim=-1)

    def anchor_rel(
        self,
        torso_pos: torch.Tensor,
        torso_quat_wxyz: torch.Tensor,
        frame: torch.Tensor,
    ) -> torch.Tensor:
        """Reference torso anchor pose in robot torso frame: [pos(3), rot6d(6)]."""
        if self.is_bones:
            ma_p, ma_q = self.lib.decode_torso_anchor(frame, engine=self._task_engine)
        else:
            ma_p = self.lib.body_pos[frame, ANCHOR_K]
            ma_q = self.lib.body_quat_wxyz[frame, ANCHOR_K]
        pos = q_rot_inv(torso_quat_wxyz, ma_p - torso_pos)
        rot6 = q_rot6d(q_mul(q_inv(torso_quat_wxyz), ma_q))
        return torch.cat([pos, rot6], dim=-1)

    def critic_obs_from_parts(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        prop_clean: torch.Tensor,
        anc: torch.Tensor,
        g_ref: torch.Tensor,
        frame: torch.Tensor,
        xi_n: torch.Tensor,
    ) -> torch.Tensor:
        qy_inv = q_inv(q_yaw(xyzw_to_wxyz(q[:, 3:7])))
        ref_z = self.lib.ref[frame.long(), 2:3].float() if self.is_bones else self.lib.qpos_xyzw[frame, 2:3]
        root_err = torch.cat([
            q[:, 2:3] - ref_z,
            q_rot(qy_inv, v[:, :3]),
        ], dim=-1)
        return torch.cat([prop_clean, g_ref, anc[:, 3:9], root_err, anc, xi_n], dim=-1)

    # ------------------------------------------------------------------ Actions
    def action_base(self, frame: torch.Tensor) -> torch.Tensor:
        if self.cfg.residual_action:
            if self.is_bones:
                f_next = torch.minimum(frame + 1, self.lib.frame_last(frame))
                return self.lib.decode_joints(f_next)
            f_next = torch.minimum(frame + 1, self.lib.last[frame])
            return self.lib.qpos_xyzw[f_next, 7:]
        return self.const.q0.unsqueeze(0).expand(frame.shape[0], -1)

    def ctrl_of(self, action: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        if self._task_engine is not None:
            if self.cfg.residual_action:
                if self.is_bones:
                    f_next = torch.minimum(frame + 1, self.lib.frame_last(frame))
                    base = self.lib.decode_joints(f_next)
                else:
                    f_next = torch.minimum(frame + 1, self.lib.last[frame])
                    base = self.lib.qpos_xyzw[f_next, 7:]
            else:
                base = self.const.q0
            return self._task_engine.ctrl_of(action, base)
        base = self.action_base(frame)
        return (base + self.const.action_scale * action).clamp(self.const.ctrl_lo, self.const.ctrl_hi)

    def action_change(
        self,
        action: torch.Tensor,
        prev_a: torch.Tensor,
        prev_frame: torch.Tensor,
        prev_ep: torch.Tensor,
        prev_hist: torch.Tensor,
    ) -> torch.Tensor:
        """Exact NablaMimic v0.2.0 action_change (env.py lines 351-368)."""
        if not (self.cfg.residual_action and self.cfg.action_rate_space == "setpoint"):
            return action - prev_a
        if self.is_bones:
            f_next = torch.minimum(prev_frame + 1, self.lib.frame_last(prev_frame))
            base = self.lib.decode_joints(f_next)
            prev_q = self.lib.decode_joints(prev_frame)
        else:
            f_next = torch.minimum(prev_frame + 1, self.lib.last[prev_frame])
            base = self.lib.qpos_xyzw[f_next, 7:]
            prev_q = self.lib.qpos_xyzw[prev_frame, 7:]
        # Exact fresh-state test: (prev.ep == 0) | (all(prev_a == 0) & all(hist == hist[:, :1]))
        all_zero_a = (prev_a == 0.0).all(dim=-1)
        same_hist = (prev_hist == prev_hist[:, :1, :]).all(dim=(-2, -1))
        fresh = (prev_ep == 0) | (all_zero_a & same_hist)
        inv_s = self.const.inv_action_scale
        chg_fresh = action + (base - self.const.q0) * inv_s
        chg_cont = action - prev_a + (base - prev_q) * inv_s
        return torch.where(fresh.unsqueeze(-1), chg_fresh, chg_cont)

    # ------------------------------------------------------------------ Reset Batch
    @torch.no_grad()
    def sample_reset_batch(
        self,
        frames: torch.Tensor,
        *,
        dr: bool | None = None,
        reset_noise: bool | None = None,
        obs_noise: bool | None = None,
        random_ep_age: bool = False,
    ) -> EnvState:
        """Branchless, zero-sync reset batch matching env.py reset()."""
        use_dr = self.cfg.dr if dr is None else dr
        use_rnoise = self.cfg.reset_noise if reset_noise is None else reset_noise
        use_onoise = self.cfg.obs_noise if obs_noise is None else obs_noise

        f64 = frames if frames.dtype == torch.long else frames.long()
        n = f64.shape[0]
        dev = self.device

        if self.is_bones:
            q, v, _ = self.lib.decode_qpos_qvel(f64, need_qvel=True, engine=self._task_engine)
            assert v is not None
        else:
            q = self.lib.qpos_xyzw[f64].clone()
            v = self.lib.qvel[f64].clone()

        if use_rnoise:
            u_pos = (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * self.const.reset_pos_lim
            q[:, :3].add_(u_pos)
            rpy = (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * self.const.reset_rpy_lim
            dq_wxyz = axis_angle_to_q_wxyz(rpy)
            q_wxyz = q_mul(dq_wxyz, xyzw_to_wxyz(q[:, 3:7]))
            q[:, 3:7] = wxyz_to_xyzw(q_wxyz)
            u_vel = (torch.rand((n, 6), device=dev) * 2.0 - 1.0) * self.const.reset_vel_lim
            v[:, :6].add_(u_vel)
            u_j = (torch.rand((n, G1_NU), device=dev) * 2.0 - 1.0) * 0.1
            q[:, 7:] = (q[:, 7:] + u_j).clamp(self.const.soft_lo, self.const.soft_hi)

        if use_dr:
            xi_fric = 0.3 + torch.rand((n,), device=dev) * 0.9
            xi_enc = (torch.rand((n, G1_NU), device=dev) * 2.0 - 1.0) * 0.01
            xi_com = (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * self.const.com_lim
        else:
            xi_fric = torch.ones((n,), dtype=torch.float32, device=dev)
            xi_enc = torch.zeros((n, G1_NU), dtype=torch.float32, device=dev)
            xi_com = torch.zeros((n, 3), dtype=torch.float32, device=dev)

        prev_a = torch.zeros((n, G1_NU), dtype=torch.float32, device=dev)
        ws = torch.zeros((n, G1_NV), dtype=torch.float32, device=dev)
        p0 = self.proprio(q, v, xi_enc, prev_a)
        if use_onoise:
            p0 = p0 + (torch.rand_like(p0) * 2.0 - 1.0) * self.const.proprio_noise_lim
        hist = p0.unsqueeze(1).expand(n, HIST, PROPRIO_DIM).contiguous()
        if random_ep_age:
            ep = torch.randint(0, self.cfg.max_episode_steps, (n,), dtype=torch.int32, device=dev)
        else:
            ep = torch.zeros((n,), dtype=torch.int32, device=dev)

        return EnvState(
            q=q, v=v, ws=ws, frame=f64, ep=ep, hist=hist, prev_a=prev_a,
            xi_fric=xi_fric, xi_enc=xi_enc, xi_com=xi_com,
        )

    # ------------------------------------------------------------------ Fused Reward + Obs + Term
    def bm_obs_rew(
        self,
        q2: torch.Tensor,
        v2: torch.Tensor,
        kin2: G1Kinematics,
        action: torch.Tensor,
        prev_a: torch.Tensor,
        prev_frame: torch.Tensor,
        prev_ep: torch.Tensor,
        prev_hist: torch.Tensor,
        f_next: torch.Tensor,
        gref_next: torch.Tensor,
        xi_enc: torch.Tensor,
        xi_n: torch.Tensor,
        *,
        with_term_penalty: bool = True,
        return_terms: bool = True,
        need_dz_dg: bool = True,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Exact Table A.2 BeyondMimic 14-body reward + termination + clean proprio/anchor/cobs.

        Returns: (rew, terms_dict, term, dz, dg, prop2_clean, anc2, cobs2).
        """
        if self._task_engine is not None:
            with torch.no_grad():
                all_zero_a = (prev_a == 0.0).all(dim=-1)
                same_hist = (prev_hist == prev_hist[:, :1, :]).all(dim=(-2, -1))
                is_fresh = (prev_ep == 0) | (all_zero_a & same_hist)
                if self.is_bones:
                    W = int(q2.shape[0])
                    mat = self.lib.materialize(
                        f_next, prev_frames=prev_frame, goal_steps=0, engine=self._task_engine
                    )
                    ref_qp_cur = mat["qpos_xyzw"][:W]
                    ref_qp_prev = mat["qpos_xyzw"][W:]
                    ref_bp = mat["body_pos"]
                    ref_bq = mat["body_quat_wxyz"]
                    ref_bl = mat["body_lin_vel"]
                    ref_ba = mat["body_ang_vel"]
                    ref_gz = mat["ref_grav_z"]
                else:
                    ref_qp_cur = self.lib.qpos_xyzw[f_next]
                    ref_qp_prev = self.lib.qpos_xyzw[prev_frame]
                    ref_bp = self.lib.body_pos[f_next]
                    ref_bq = self.lib.body_quat_wxyz[f_next]
                    ref_bl = self.lib.body_lin_vel[f_next]
                    ref_ba = self.lib.body_ang_vel[f_next]
                    ref_gz = self.lib.ref_grav_z[f_next]
            res = self._task_engine.bm_obs_rew_diff(
                q2,
                v2,
                kin2.xpos,
                kin2.xquat_wxyz,
                kin2.cvel,
                action,
                prev_a,
                xi_enc,
                ref_qp_cur,
                ref_qp_prev,
                None,
                ref_bp,
                ref_bq,
                ref_bl,
                ref_ba,
                is_fresh,
                return_terms=return_terms,
            )
            if return_terms:
                out_rew, out_tp, out_term, out_prop, out_anc, out_rerr, out_terms = res
            else:
                out_rew, out_tp, out_term, out_prop, out_anc, out_rerr = res
                out_terms = None

            use_tp = with_term_penalty and self.cfg.term_penalty is not None
            rew = out_rew + out_tp if use_tp else out_rew
            term = out_term > 0.5
            cobs2 = torch.cat([out_prop, gref_next, out_anc[:, 3:9], out_rerr, out_anc, xi_n], dim=-1)

            terms: dict[str, torch.Tensor] = {}
            if return_terms and out_terms is not None:
                bm_order = (
                    "root_pos", "root_ori", "body_pos", "body_ori",
                    "body_lin_vel", "body_ang_vel", "action_rate", "joint_limit",
                )
                for idx_t, nm in enumerate(bm_order):
                    terms[nm] = out_terms[:, idx_t]
                if use_tp:
                    terms["term_pen"] = out_tp

            dz = dg = None
            if need_dz_dg:
                with torch.no_grad():
                    grav_pel = q_gravity_b(xyzw_to_wxyz(q2[:, 3:7]))
                    dz = (q2[:, 2] - ref_qp_cur[:, 2]).abs()
                    dg = (grav_pel[:, 2] - ref_gz).abs()
            return rew, terms, term, dz, dg, out_prop, out_anc, cobs2

        ids = self.const.bm_link_idx
        pos = kin2.xpos[:, ids]          # (W, 14, 3)
        quat = kin2.xquat_wxyz[:, ids]   # (W, 14, 4)
        ang = kin2.cvel[:, ids, :3]      # (W, 14, 3)
        lin = kin2.cvel[:, ids, 3:]      # (W, 14, 3) body-origin world linear velocity

        if self.is_bones:
            mat = self.lib.materialize(f_next, goal_steps=0, engine=self._task_engine)
            rp = mat["body_pos"]
            rq = mat["body_quat_wxyz"]
            ref_lin = mat["body_lin_vel"]
            ref_ang = mat["body_ang_vel"]
            ref_z_cur = mat["qpos_xyzw"][:, 2]
            ref_gz_cur = mat["ref_grav_z"]
        else:
            rp = self.lib.body_pos[f_next]
            rq = self.lib.body_quat_wxyz[f_next]
            ref_lin = self.lib.body_lin_vel[f_next]
            ref_ang = self.lib.body_ang_vel[f_next]
            ref_z_cur = self.lib.qpos_xyzw[f_next, 2]
            ref_gz_cur = self.lib.ref_grav_z[f_next]

        ra_p, ra_q = pos[:, ANCHOR_K], quat[:, ANCHOR_K]
        ma_p, ma_q = rp[:, ANCHOR_K], rq[:, ANCHOR_K]

        # Re-anchor reference xy & yaw to robot torso anchor (BeyondMimic)
        d_pos = torch.cat([ra_p[:, :2], ma_p[:, 2:3]], dim=-1)
        d_ori = q_yaw(q_mul(ra_q, q_inv(ma_q)))
        d_ori_e = d_ori.unsqueeze(1).expand(-1, len(BM_BODIES), -1)
        rel_p = d_pos.unsqueeze(1) + q_rot(d_ori_e, rp - ma_p.unsqueeze(1))
        rel_q = q_mul(d_ori_e, rq)

        e_root_pos = ((ma_p - ra_p) ** 2).sum(dim=-1)
        e_root_ori = q_angle_sq(ma_q, ra_q)
        e_body_pos = ((rel_p - pos) ** 2).sum(dim=-1).mean(dim=-1)
        e_body_ori = q_angle_sq(rel_q, quat).mean(dim=-1)
        e_body_lin = ((ref_lin - lin) ** 2).sum(dim=-1).mean(dim=-1)
        e_body_ang = ((ref_ang - ang) ** 2).sum(dim=-1).mean(dim=-1)

        act_chg = self.action_change(action, prev_a, prev_frame, prev_ep, prev_hist)
        qj = q2[:, 7:]
        jlim = (F.relu(qj - self.const.soft_hi) + F.relu(self.const.soft_lo - qj)).sum(dim=-1)

        t_body_pos = (DT * REW_W["body_pos"]) * torch.exp(-e_body_pos / (STD["body_pos"] ** 2))
        t_body_ori = (DT * REW_W["body_ori"]) * torch.exp(-e_body_ori / (STD["body_ori"] ** 2))
        t_body_lin = (DT * REW_W["body_lin_vel"]) * torch.exp(-e_body_lin / (STD["body_lin_vel"] ** 2))
        t_body_ang = (DT * REW_W["body_ang_vel"]) * torch.exp(-e_body_ang / (STD["body_ang_vel"] ** 2))
        t_root_pos = (DT * REW_W["root_pos"]) * torch.exp(-e_root_pos / (STD["root_pos"] ** 2))
        t_root_ori = (DT * REW_W["root_ori"]) * torch.exp(-e_root_ori / (STD["root_ori"] ** 2))
        t_act_rate = (DT * REW_W["action_rate"]) * (act_chg * act_chg).sum(dim=-1)
        t_jlim = (DT * REW_W["joint_limit"]) * jlim

        rew = t_body_pos + t_body_ori + t_body_lin + t_body_ang + t_root_pos + t_root_ori + t_act_rate + t_jlim

        # Pelvis gravity & height for termination + smooth termination penalty
        grav_pel = q_gravity_b(xyzw_to_wxyz(q2[:, 3:7]))
        dz = (q2[:, 2] - ref_z_cur).abs()
        dg = (grav_pel[:, 2] - ref_gz_cur).abs()

        terms: dict[str, torch.Tensor] = {}
        if return_terms:
            terms = {
                "body_pos": t_body_pos,
                "body_ori": t_body_ori,
                "body_lin_vel": t_body_lin,
                "body_ang_vel": t_body_ang,
                "root_pos": t_root_pos,
                "root_ori": t_root_ori,
                "action_rate": t_act_rate,
                "joint_limit": t_jlim,
            }

        if with_term_penalty and self.cfg.term_penalty is not None:
            w_tp, dz0, dg0 = self.cfg.term_penalty
            pen = (-w_tp * DT) * (
                (F.relu(dz - dz0) / (self.cfg.term_height - dz0)) ** 2
                + (F.relu(dg - dg0) / (self.cfg.term_tilt - dg0)) ** 2
            )
            rew = rew + pen
            if return_terms:
                terms["term_pen"] = pen

        with torch.no_grad():
            bad = (~torch.isfinite(q2).all(dim=-1)) | (~torch.isfinite(v2).all(dim=-1))
            term = (dz > self.cfg.term_height) | (dg > self.cfg.term_tilt) | bad

        # Clean post-step proprioception, torso anchor_rel, & critic_obs (differentiable!)
        prop2_clean = torch.cat([
            qj - self.const.q0 + xi_enc,
            v2[:, 6:] * SCALE_JVEL,
            v2[:, 3:6] * SCALE_AVEL,
            grav_pel,
            action,
        ], dim=-1)
        anc2 = torch.cat([
            q_rot_inv(ra_q, ma_p - ra_p),
            q_rot6d(q_mul(q_inv(ra_q), ma_q)),
        ], dim=-1)
        cobs2 = self.critic_obs_from_parts(q2, v2, prop2_clean, anc2, gref_next, f_next, xi_n)

        return rew, terms, term, dz, dg, prop2_clean, anc2, cobs2

    @torch.no_grad()
    def terminated_fast(self, q2: torch.Tensor, v2: torch.Tensor, f_next: torch.Tensor) -> torch.Tensor:
        """Fast termination check for collector (no kinematics or reward needed!)."""
        if self.is_bones:
            ref_z, ref_gz = self.lib.decode_root_z_grav_z(f_next, engine=self._task_engine)
        else:
            ref_z = self.lib.qpos_xyzw[f_next, 2]
            ref_gz = self.lib.ref_grav_z[f_next]
        dz = (q2[:, 2] - ref_z).abs()
        gz = q_gravity_b(xyzw_to_wxyz(q2[:, 3:7]))[:, 2]
        dg = (gz - ref_gz).abs()
        bad = (~torch.isfinite(q2).all(dim=-1)) | (~torch.isfinite(v2).all(dim=-1))
        return (dz > self.cfg.term_height) | (dg > self.cfg.term_tilt) | bad
