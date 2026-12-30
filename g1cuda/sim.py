"""Zero-copy PyTorch CUDA Differentiable Primal-Newton G1 Physics Engine (MotrixSim-derived).

Executes fused multi-substep Primal-Newton forward physics (MotrixSim ImpedanceSpring + Convex
Pyramidal Cone + Exact 341-NNZ Tree-Packed Branch-Sparse Cholesky + 6x6 Per-Body Spatial Stiffness
Reduction + Exact Scalar 1D Line Search), ultra-compact 544 B L2-resident tape recording, exact
SPD analytical IFT adjoint, and differentiable 32-link kinematics directly on PyTorch's active CUDA
stream with zero global spill, zero CPU copies, and full CUDA Graph compatibility.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import NamedTuple

import torch

from .build import build_library

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BAKED = ROOT / "baked" / "g1_mode_b.bin"

G1_NB = 30
G1_NUM_LINKS = 32
G1_NQ = 36
G1_NV = 35
G1_NU = 29
G1_MAX_CONTACTS = 64
G1_TAPE_BYTES = 576
G1_FLAG_NONCONV = 1 << 8
G1_FLAG_FAILED = 1 << 9
G1_FLAG_CON_OVERFLOW = 1 << 10


class _G1SimConfig(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("substeps", ctypes.c_int32),
        ("max_iterations", ctypes.c_int32),
        ("use_implicit_stiffness", ctypes.c_int32),
        ("warm_start", ctypes.c_int32),
        ("enable_gravity", ctypes.c_int32),
        ("record_tape", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("solver_tol", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("_pad1", ctypes.c_float),
        ("model", ctypes.c_void_p),
        ("stats_counters", ctypes.c_void_p),
        ("kp_scale_buf", ctypes.c_void_p),
        ("kd_scale_buf", ctypes.c_void_p),
        ("mass_add_buf", ctypes.c_void_p),
        ("_dr_pad0", ctypes.c_void_p),
    ]


class _G1AdjConfig(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("substeps", ctypes.c_int32),
        ("clamp_mode", ctypes.c_int32),
        ("use_implicit_stiffness", ctypes.c_int32),
        ("clamp_soft", ctypes.c_float),
        ("grad_decay", ctypes.c_float),
        ("impulse_clip", ctypes.c_float),
        ("dt", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("enable_gravity", ctypes.c_int32),
        ("adj_vel_damp", ctypes.c_float),
        ("allow_nonconv", ctypes.c_int32),
        ("model", ctypes.c_void_p),
        ("adj_failed_out", ctypes.c_void_p),
        ("kp_scale_buf", ctypes.c_void_p),
        ("kd_scale_buf", ctypes.c_void_p),
        ("mass_add_buf", ctypes.c_void_p),
        ("_dr_pad0", ctypes.c_void_p),
    ]


assert ctypes.sizeof(_G1SimConfig) == 96
assert ctypes.sizeof(_G1AdjConfig) == 96


class G1Kinematics(NamedTuple):
    xpos: torch.Tensor         # [W, 32, 3]
    xquat_wxyz: torch.Tensor   # [W, 32, 4]
    cvel: torch.Tensor         # [W, 32, 6]
    subtree_com: torch.Tensor  # [W, 32, 3]


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _load_lib(so_path: Path | None = None) -> ctypes.CDLL:
    path = Path(so_path) if so_path is not None else build_library(force=False, verbose=False)
    key = str(path.resolve())
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    vp, i32, u64, sz = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.c_size_t

    lib.g1_engine_create.argtypes = [vp, vp, i32]
    lib.g1_engine_create.restype = vp
    lib.g1_engine_destroy.argtypes = [vp]
    lib.g1_engine_destroy.restype = None
    lib.g1_engine_model_ptr.argtypes = [vp]
    lib.g1_engine_model_ptr.restype = vp
    lib.g1_engine_model_hash.argtypes = [vp]
    lib.g1_engine_model_hash.restype = u64

    lib.g1_launch_forward.argtypes = [
        ctypes.POINTER(_G1SimConfig),
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, vp, vp, i32,
        vp, vp, vp,
        vp,
    ]
    lib.g1_launch_forward.restype = i32

    lib.g1_launch_adjoint.argtypes = [
        ctypes.POINTER(_G1AdjConfig),
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32,
        vp,
    ]
    lib.g1_launch_adjoint.restype = i32

    lib.g1_launch_kin_fwd.argtypes = [vp, i32, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_kin_fwd.restype = i32

    lib.g1_launch_kin_vjp.argtypes = [vp, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_kin_vjp.restype = i32

    lib.g1_fwd_smem_bytes.argtypes = []
    lib.g1_fwd_smem_bytes.restype = sz
    lib.g1_adj_smem_bytes.argtypes = []
    lib.g1_adj_smem_bytes.restype = sz
    lib.g1_tape_bytes_per_substep.argtypes = []
    lib.g1_tape_bytes_per_substep.restype = sz

    _LIB_CACHE[key] = lib
    return lib


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if t is None else ctypes.c_void_p(t.data_ptr())


class _G1CudaStepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        v_in: torch.Tensor,
        ctrl: torch.Tensor,
        sim: "G1CudaSim",
        substeps: int,
        clear_ws: bool,
        clamp_mode: int,
        clamp_soft: float,
        grad_decay: float,
        impulse_clip: float,
        adj_vel_damp: float,
    ):
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        q_c = q_in.contiguous()
        v_c = v_in.contiguous()
        u_c = ctrl.contiguous()
        W = q_c.shape[0]
        device = q_c.device

        q_out = torch.empty_like(q_c)
        v_out = torch.empty_like(v_c)
        tape_u8 = (
            torch.empty((substeps, W, sim.tape_bytes_per_substep), dtype=torch.uint8, device=device)
            if need_grad
            else None
        )

        sim._launch_forward_raw(
            q_c, v_c, u_c, q_out, v_out,
            substeps=substeps, clear_ws=clear_ws, record_tape=need_grad, tape_u8=tape_u8,
        )

        if need_grad:
            ctx.save_for_backward(tape_u8, u_c, sim._mu_robot, sim._com_off)
            ctx.sim = sim
            ctx.substeps = int(substeps)
            ctx.clamp_mode = int(clamp_mode)
            ctx.clamp_soft = float(clamp_soft)
            ctx.grad_decay = float(grad_decay)
            ctx.impulse_clip = float(impulse_clip)
            ctx.adj_vel_damp = float(adj_vel_damp)
            # Snapshot mutable physics config at forward time so post-fwd mutation cannot corrupt bwd!
            ctx.snap_dt = float(sim.dt)
            ctx.snap_floor_friction = float(sim.floor_friction)
            ctx.snap_use_implicit_stiffness = bool(sim.use_implicit_stiffness)
            ctx.snap_enable_gravity = bool(sim.enable_gravity)
            ctx.snap_allow_nonconv = bool(sim.allow_nonconv)
            ctx.snap_adj_wpb = int(sim.adj_wpb)
            ctx.snap_d_model_ptr = int(sim._d_model_ptr)

        return q_out, v_out

    @staticmethod
    def backward(ctx, gq_out: torch.Tensor | None, gv_out: torch.Tensor | None):
        tape_u8, u_c, snap_mu_robot, snap_com_off = ctx.saved_tensors
        sim: G1CudaSim = ctx.sim
        W = u_c.shape[0]
        device = u_c.device

        gq_o = torch.zeros((W, G1_NQ), dtype=torch.float32, device=device) if gq_out is None else gq_out.contiguous()
        gv_o = torch.zeros((W, G1_NV), dtype=torch.float32, device=device) if gv_out is None else gv_out.contiguous()
        gq_in = torch.empty((W, G1_NQ), dtype=torch.float32, device=device)
        gv_in = torch.empty((W, G1_NV), dtype=torch.float32, device=device)
        gctrl = torch.empty((W, G1_NU), dtype=torch.float32, device=device)

        sim._launch_adjoint_raw(
            tape_u8, u_c, gq_o, gv_o, gq_in, gv_in, gctrl,
            substeps=ctx.substeps,
            clamp_mode=ctx.clamp_mode,
            clamp_soft=ctx.clamp_soft,
            grad_decay=ctx.grad_decay,
            impulse_clip=ctx.impulse_clip,
            adj_vel_damp=ctx.adj_vel_damp,
            dt=ctx.snap_dt,
            floor_friction=ctx.snap_floor_friction,
            use_implicit_stiffness=ctx.snap_use_implicit_stiffness,
            enable_gravity=ctx.snap_enable_gravity,
            allow_nonconv=ctx.snap_allow_nonconv,
            adj_wpb=ctx.snap_adj_wpb,
            d_model_ptr=ctx.snap_d_model_ptr,
            mu_robot=snap_mu_robot,
            com_off=snap_com_off,
        )

        return (
            gq_in if ctx.needs_input_grad[0] else None,
            gv_in if ctx.needs_input_grad[1] else None,
            gctrl if ctx.needs_input_grad[2] else None,
            None, None, None, None, None, None, None, None,
        )


class _G1CudaKinFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, v: torch.Tensor, sim: "G1CudaSim"):
        q_c, v_c = q.contiguous(), v.contiguous()
        W = q_c.shape[0]
        dev = q_c.device
        xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
        cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
        scom = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        d_model_ptr = int(sim._d_model_ptr)
        com_off = sim._com_off
        rc = sim._lib.g1_launch_kin_fwd(
            ctypes.c_void_p(d_model_ptr),
            W, _ptr(q_c), _ptr(v_c), _ptr(com_off),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(q_c, v_c, com_off)
            ctx.sim = sim
            ctx.snap_d_model_ptr = d_model_ptr
        return xpos, xquat, cvel, scom

    @staticmethod
    def backward(ctx, g_xpos, g_xquat, g_cvel, g_scom):
        q_c, v_c, snap_com_off = ctx.saved_tensors
        sim: G1CudaSim = ctx.sim
        W = q_c.shape[0]
        dev = q_c.device
        gx = torch.zeros((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev) if g_xpos is None else g_xpos.contiguous()
        gq = torch.zeros((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev) if g_xquat is None else g_xquat.contiguous()
        gv = torch.zeros((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev) if g_cvel is None else g_cvel.contiguous()
        gc = torch.zeros((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev) if g_scom is None else g_scom.contiguous()
        gq_out = torch.zeros((W, G1_NQ), dtype=torch.float32, device=dev)
        gv_out = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = sim._lib.g1_launch_kin_vjp(
            ctypes.c_void_p(ctx.snap_d_model_ptr),
            W, _ptr(q_c), _ptr(v_c), _ptr(snap_com_off),
            _ptr(gx), _ptr(gq), _ptr(gv), _ptr(gc), _ptr(gq_out), _ptr(gv_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_vjp failed (CUDA error {rc})")
        return (
            gq_out if ctx.needs_input_grad[0] else None,
            gv_out if ctx.needs_input_grad[1] else None,
            None,
        )


class G1CudaSim:
    """Specialized Differentiable Primal-Newton CUDA Unitree G1 Physics Engine."""

    def __init__(
        self,
        num_worlds: int,
        *,
        substeps: int = 4,
        dt: float = 0.005,
        max_iterations: int = 12,
        solver_tol: float = 1e-4,
        floor_friction: float = 0.3,
        use_implicit_stiffness: bool = False,
        warm_start: bool = True,
        enable_gravity: bool = True,
        clamp_mode: int = 1,
        clamp_soft: float = 0.2,
        grad_decay: float = 1.0,
        impulse_clip: float = 0.0,
        adj_vel_damp: float = 0.0,
        allow_nonconv: bool = False,
        fwd_wpb: int = 2,
        adj_wpb: int = 2,
        device: str | torch.device = "cuda:0",
        model_path: str | Path | None = None,
        model_bytes: bytes | None = None,
        so_path: str | Path | None = None,
    ):
        self.num_worlds = int(num_worlds)
        self.substeps = int(substeps)
        self.dt = float(dt)
        self.max_iterations = int(max_iterations)
        self.solver_tol = float(solver_tol)
        self.floor_friction = float(floor_friction)
        self.use_implicit_stiffness = bool(use_implicit_stiffness)
        self.warm_start = bool(warm_start)
        self.enable_gravity = bool(enable_gravity)
        self.clamp_mode = int(clamp_mode)
        self.clamp_soft = float(clamp_soft)
        self.grad_decay = float(grad_decay)
        self.impulse_clip = float(impulse_clip)
        self.adj_vel_damp = float(adj_vel_damp)
        self.allow_nonconv = bool(allow_nonconv)
        self.fwd_wpb = int(fwd_wpb)
        self.adj_wpb = int(adj_wpb)
        self.device = torch.device(device)
        self._handle: int = 0
        self._d_model_ptr: int = 0

        self._lib = _load_lib(Path(so_path) if so_path else None)
        if model_bytes is not None:
            raw_bytes = bytes(model_bytes)
        else:
            m_path = Path(model_path or DEFAULT_BAKED)
            raw_bytes = m_path.read_bytes()
        dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", dev_idx)
        with torch.cuda.device(dev_idx):
            buf = (ctypes.c_char * len(raw_bytes)).from_buffer_copy(raw_bytes)
            h = self._lib.g1_engine_create(ctypes.byref(buf), ctypes.c_void_p(0), int(dev_idx))
            if not h:
                raise RuntimeError(f"g1_engine_create failed on cuda:{dev_idx}")
            self._handle = int(h)
            self._d_model_ptr = int(self._lib.g1_engine_model_ptr(ctypes.c_void_p(self._handle)))
            self.model_hash = int(self._lib.g1_engine_model_hash(ctypes.c_void_p(self._handle)))

        self.tape_bytes_per_substep = int(self._lib.g1_tape_bytes_per_substep())
        self.fwd_smem_bytes = int(self._lib.g1_fwd_smem_bytes())
        self.adj_smem_bytes = int(self._lib.g1_adj_smem_bytes())

        # Preallocated per-world workspaces (ZERO global spill buffer!)
        self._ws_v = torch.zeros((self.num_worlds, G1_NV), dtype=torch.float32, device=self.device)
        self._failed = torch.zeros((self.num_worlds,), dtype=torch.uint8, device=self.device)
        self._adj_failed = torch.zeros((self.num_worlds,), dtype=torch.uint8, device=self.device)
        self._iters = torch.zeros((self.num_worlds,), dtype=torch.int32, device=self.device)
        self._stats_counters: torch.Tensor | None = None
        self._mu_robot: torch.Tensor | None = None
        self._com_off: torch.Tensor | None = None
        self._kp_scale: torch.Tensor | None = None
        self._kd_scale: torch.Tensor | None = None
        self._mass_add: torch.Tensor | None = None

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            self._d_model_ptr = 0
            try:
                self._lib.g1_engine_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def enable_stats(self) -> torch.Tensor:
        if self._stats_counters is None:
            self._stats_counters = torch.zeros((4,), dtype=torch.int32, device=self.device)
        else:
            self._stats_counters.zero_()
        return self._stats_counters

    def disable_stats(self) -> None:
        self._stats_counters = None

    def reset_stats(self) -> None:
        if self._stats_counters is not None:
            self._stats_counters.zero_()

    def read_stats(self) -> dict[str, int]:
        if self._stats_counters is None:
            return {"nonconv": 0, "failed": 0, "con_overflow": 0, "substeps": 0}
        v = self._stats_counters.detach().cpu().to(torch.int64).tolist()
        return {
            "nonconv": int(v[0] & 0xFFFFFFFF),
            "failed": int(v[1] & 0xFFFFFFFF),
            "con_overflow": int(v[2] & 0xFFFFFFFF),
            "substeps": int(v[3] & 0xFFFFFFFF),
        }

    def clear_warm_start(self) -> None:
        """Reset warm-start velocities and clear latched per-world failure flags."""
        self._ws_v.zero_()
        self._failed.zero_()

    def clear_failed(self, worlds: torch.Tensor | None = None) -> None:
        """Clear latched per-world failure flags (all worlds or selected indices/mask).

        Preserves warm-start velocities for unrelated worlds; equivalent to passing
        ``clear_ws=True`` for failure recovery without touching healthy warm-start state.
        """
        if worlds is None:
            self._failed.zero_()
        else:
            self._failed[worlds] = 0

    def set_friction(self, mu_robot: torch.Tensor | None, *, floor_friction: float | None = None) -> None:
        self._mu_robot = None if mu_robot is None else mu_robot.to(device=self.device, dtype=torch.float32).contiguous()
        if floor_friction is not None:
            self.floor_friction = float(floor_friction)

    def set_torso_com_offset(self, com_offset: torch.Tensor | None) -> None:
        self._com_off = None if com_offset is None else com_offset.to(device=self.device, dtype=torch.float32).contiguous()

    def set_kp_scale(self, kp_scale: torch.Tensor | None) -> None:
        self._kp_scale = None if kp_scale is None else kp_scale.to(device=self.device, dtype=torch.float32).contiguous()

    def set_kd_scale(self, kd_scale: torch.Tensor | None) -> None:
        self._kd_scale = None if kd_scale is None else kd_scale.to(device=self.device, dtype=torch.float32).contiguous()

    def set_torso_mass_add(self, mass_add: torch.Tensor | None) -> None:
        self._mass_add = None if mass_add is None else mass_add.to(device=self.device, dtype=torch.float32).contiguous()

    @property
    def last_iters(self) -> torch.Tensor:
        return self._iters

    @property
    def failed_mask(self) -> torch.Tensor:
        return self._failed.bool()

    @property
    def adj_failed_mask(self) -> torch.Tensor:
        return self._adj_failed.bool()

    def _launch_forward_raw(
        self,
        q_in: torch.Tensor,
        v_in: torch.Tensor,
        ctrl: torch.Tensor,
        q_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        substeps: int,
        clear_ws: bool,
        record_tape: bool,
        tape_u8: torch.Tensor | None = None,
        dbg_H: torch.Tensor | None = None,
        dbg_bias: torch.Tensor | None = None,
        dbg_pos: torch.Tensor | None = None,
    ) -> None:
        cfg = _G1SimConfig(
            num_worlds=q_in.shape[0],
            substeps=int(substeps),
            max_iterations=self.max_iterations,
            use_implicit_stiffness=int(self.use_implicit_stiffness),
            warm_start=int(self.warm_start),
            enable_gravity=int(self.enable_gravity),
            record_tape=int(record_tape),
            _pad0=0,
            dt=self.dt,
            solver_tol=self.solver_tol,
            floor_friction=self.floor_friction,
            _pad1=0.0,
            model=ctypes.c_void_p(self._d_model_ptr),
            stats_counters=_ptr(self._stats_counters),
        )
        st = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._lib.g1_launch_forward(
            ctypes.byref(cfg),
            _ptr(q_in), _ptr(v_in), _ptr(ctrl),
            _ptr(self._mu_robot), _ptr(self._com_off),
            _ptr(self._failed),
            _ptr(q_out), _ptr(v_out),
            _ptr(self._ws_v),
            int(clear_ws),
            _ptr(tape_u8),
            _ptr(self._iters),
            int(self.fwd_wpb),
            _ptr(dbg_H), _ptr(dbg_bias), _ptr(dbg_pos),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_forward failed (CUDA error {rc})")

    def _launch_adjoint_raw(
        self,
        tape_u8: torch.Tensor,
        ctrl: torch.Tensor,
        gq_out: torch.Tensor,
        gv_out: torch.Tensor,
        gq_in: torch.Tensor,
        gv_in: torch.Tensor,
        gctrl: torch.Tensor,
        *,
        substeps: int,
        clamp_mode: int,
        clamp_soft: float,
        grad_decay: float,
        impulse_clip: float,
        adj_vel_damp: float = 0.0,
        dt: float | None = None,
        floor_friction: float | None = None,
        use_implicit_stiffness: bool | None = None,
        enable_gravity: bool | None = None,
        allow_nonconv: bool | None = None,
        adj_wpb: int | None = None,
        d_model_ptr: int | None = None,
        mu_robot: torch.Tensor | None = ...,
        com_off: torch.Tensor | None = ...,
    ) -> None:
        W = int(ctrl.shape[0])
        if W > self._adj_failed.shape[0]:
            self._adj_failed = torch.zeros((W,), dtype=torch.uint8, device=self.device)
        m_ptr = self._d_model_ptr if d_model_ptr is None else int(d_model_ptr)
        mu_t = self._mu_robot if mu_robot is ... else mu_robot
        com_t = self._com_off if com_off is ... else com_off
        acfg = _G1AdjConfig(
            num_worlds=W,
            substeps=int(substeps),
            clamp_mode=int(clamp_mode),
            use_implicit_stiffness=int(self.use_implicit_stiffness if use_implicit_stiffness is None else use_implicit_stiffness),
            clamp_soft=float(clamp_soft),
            grad_decay=float(grad_decay),
            impulse_clip=float(impulse_clip),
            dt=float(self.dt if dt is None else dt),
            floor_friction=float(self.floor_friction if floor_friction is None else floor_friction),
            enable_gravity=int(self.enable_gravity if enable_gravity is None else enable_gravity),
            adj_vel_damp=float(adj_vel_damp),
            allow_nonconv=int(self.allow_nonconv if allow_nonconv is None else allow_nonconv),
            model=ctypes.c_void_p(m_ptr),
            adj_failed_out=_ptr(self._adj_failed),
        )
        st = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._lib.g1_launch_adjoint(
            ctypes.byref(acfg),
            _ptr(tape_u8), _ptr(ctrl), _ptr(mu_t), _ptr(com_t),
            _ptr(gq_out), _ptr(gv_out),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(self._adj_failed),
            int(self.adj_wpb if adj_wpb is None else adj_wpb),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_adjoint failed (CUDA error {rc})")

    def step(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        ctrl: torch.Tensor,
        *,
        substeps: int | None = None,
        clear_ws: bool = False,
        clamp_mode: int | None = None,
        clamp_soft: float | None = None,
        grad_decay: float | None = None,
        impulse_clip: float | None = None,
        adj_vel_damp: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable step (q[W,36], v[W,35], ctrl[W,29]) -> (q_next, v_next).

        Failed-row contract:
          - If ``clear_ws=False`` and world ``w`` already has ``failed_mask[w]==True``,
            the kernel stays latched failed and deterministically writes ``NaN`` to
            ``q_next[w]`` and ``v_next[w]`` (zeroing ``ws_v[w]`` and ``last_iters[w]``)
            and marks ``tape[*, w]`` with ``G1_FLAG_FAILED`` so empty output buffers
            never expose stale or uninitialized memory.
          - Passing ``clear_ws=True`` (or calling ``clear_failed()`` / ``clear_warm_start()``
            beforehand) resets ``failed_mask`` and recovers failed rows on valid finite inputs.
        """
        return _G1CudaStepFn.apply(
            q, v, ctrl, self,
            self.substeps if substeps is None else int(substeps),
            bool(clear_ws),
            self.clamp_mode if clamp_mode is None else int(clamp_mode),
            self.clamp_soft if clamp_soft is None else float(clamp_soft),
            self.grad_decay if grad_decay is None else float(grad_decay),
            self.impulse_clip if impulse_clip is None else float(impulse_clip),
            self.adj_vel_damp if adj_vel_damp is None else float(adj_vel_damp),
        )

    def step_into(
        self,
        q_in: torch.Tensor,
        v_in: torch.Tensor,
        ctrl: torch.Tensor,
        q_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        substeps: int | None = None,
        clear_ws: bool = False,
        record_tape: bool = False,
        tape_u8: torch.Tensor | None = None,
    ) -> None:
        """Zero-allocation forward step directly into preallocated buffers (ideal for CUDA graphs).

        Follows the same failed-row output and recovery contract as :meth:`step`:
        latched failed rows (``clear_ws=False``) deterministically overwrite ``q_out``/``v_out``
        with ``NaN`` (never leaving caller-supplied sentinel/stale values intact), while
        ``clear_ws=True`` or ``clear_failed()`` / ``clear_warm_start()`` clears failure flags.
        """
        self._launch_forward_raw(
            q_in, v_in, ctrl, q_out, v_out,
            substeps=self.substeps if substeps is None else int(substeps),
            clear_ws=clear_ws,
            record_tape=record_tape,
            tape_u8=tape_u8,
        )

    def adjoint_into(
        self,
        tape_u8: torch.Tensor,
        ctrl: torch.Tensor,
        gq_out: torch.Tensor,
        gv_out: torch.Tensor,
        gq_in: torch.Tensor,
        gv_in: torch.Tensor,
        gctrl: torch.Tensor,
        *,
        substeps: int | None = None,
        clamp_mode: int | None = None,
        clamp_soft: float | None = None,
        grad_decay: float | None = None,
        impulse_clip: float | None = None,
        adj_vel_damp: float | None = None,
    ) -> None:
        """Zero-allocation backward pass directly into preallocated buffers (ideal for CUDA graphs)."""
        self._launch_adjoint_raw(
            tape_u8, ctrl, gq_out, gv_out, gq_in, gv_in, gctrl,
            substeps=self.substeps if substeps is None else int(substeps),
            clamp_mode=self.clamp_mode if clamp_mode is None else int(clamp_mode),
            clamp_soft=self.clamp_soft if clamp_soft is None else float(clamp_soft),
            grad_decay=self.grad_decay if grad_decay is None else float(grad_decay),
            impulse_clip=self.impulse_clip if impulse_clip is None else float(impulse_clip),
            adj_vel_damp=self.adj_vel_damp if adj_vel_damp is None else float(adj_vel_damp),
        )

    def debug_dynamics(
        self, q: torch.Tensor, v: torch.Tensor, ctrl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 1 substep and return (H[W,35,35], bias[W,35], body_pos[W,30,3]) for parity testing."""
        q_c, v_c, u_c = q.contiguous(), v.contiguous(), ctrl.contiguous()
        W = q_c.shape[0]
        q_out = torch.empty_like(q_c)
        v_out = torch.empty_like(v_c)
        dbg_H = torch.empty((W, G1_NV, G1_NV), dtype=torch.float32, device=self.device)
        dbg_bias = torch.empty((W, G1_NV), dtype=torch.float32, device=self.device)
        dbg_pos = torch.empty((W, G1_NB, 3), dtype=torch.float32, device=self.device)
        self._launch_forward_raw(
            q_c, v_c, u_c, q_out, v_out,
            substeps=1, clear_ws=True, record_tape=False,
            dbg_H=dbg_H, dbg_bias=dbg_bias, dbg_pos=dbg_pos,
        )
        return dbg_H, dbg_bias, dbg_pos

    def kinematics(self, q: torch.Tensor, v: torch.Tensor) -> G1Kinematics:
        """Differentiable 32-link kinematics (q, v) -> (xpos, xquat_wxyz, cvel, subtree_com)."""
        xpos, xquat, cvel, scom = _G1CudaKinFn.apply(q, v, self)
        return G1Kinematics(xpos, xquat, cvel, scom)
