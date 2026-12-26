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
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
    ]


class G1Kinematics(NamedTuple):
    xpos: torch.Tensor         # [W, 32, 3]
    xquat_wxyz: torch.Tensor   # [W, 32, 4]
    cvel: torch.Tensor         # [W, 32, 6]
    subtree_com: torch.Tensor  # [W, 32, 3]


_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_UPLOADED_DEVICES: set[tuple[int, str]] = set()


def _load_lib(so_path: Path | None = None) -> ctypes.CDLL:
    path = Path(so_path) if so_path is not None else build_library(force=False, verbose=False)
    key = str(path.resolve())
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    vp, i32, sz = ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t

    lib.g1_upload_model.argtypes = [vp, vp]
    lib.g1_upload_model.restype = i32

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

    lib.g1_launch_kin_fwd.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_kin_fwd.restype = i32

    lib.g1_launch_kin_vjp.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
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
            ctx.save_for_backward(tape_u8, u_c)
            ctx.sim = sim
            ctx.substeps = substeps
            ctx.clamp_mode = clamp_mode
            ctx.clamp_soft = clamp_soft
            ctx.grad_decay = grad_decay
            ctx.impulse_clip = impulse_clip

        return q_out, v_out

    @staticmethod
    def backward(ctx, gq_out: torch.Tensor | None, gv_out: torch.Tensor | None):
        tape_u8, u_c = ctx.saved_tensors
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
        )

        return (
            gq_in if ctx.needs_input_grad[0] else None,
            gv_in if ctx.needs_input_grad[1] else None,
            gctrl if ctx.needs_input_grad[2] else None,
            None, None, None, None, None, None, None,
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
        rc = sim._lib.g1_launch_kin_fwd(
            W, _ptr(q_c), _ptr(v_c), _ptr(sim._com_off),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(q_c, v_c)
            ctx.sim = sim
        return xpos, xquat, cvel, scom

    @staticmethod
    def backward(ctx, g_xpos, g_xquat, g_cvel, g_scom):
        q_c, v_c = ctx.saved_tensors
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
            W, _ptr(q_c), _ptr(v_c), _ptr(sim._com_off),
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
        fwd_wpb: int = 1,
        adj_wpb: int = 1,
        device: str | torch.device = "cuda:0",
        model_path: str | Path | None = None,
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
        self.fwd_wpb = int(fwd_wpb)
        self.adj_wpb = int(adj_wpb)
        self.device = torch.device(device)

        self._lib = _load_lib(Path(so_path) if so_path else None)
        m_path = Path(model_path or DEFAULT_BAKED)
        raw_bytes = m_path.read_bytes()
        dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        upload_key = (dev_idx, str(m_path.resolve()))
        if upload_key not in _UPLOADED_DEVICES:
            with torch.cuda.device(dev_idx):
                buf = (ctypes.c_char * len(raw_bytes)).from_buffer_copy(raw_bytes)
                st = ctypes.c_void_p(torch.cuda.current_stream(dev_idx).cuda_stream)
                rc = self._lib.g1_upload_model(ctypes.byref(buf), st)
                if rc != 0:
                    raise RuntimeError(f"g1_upload_model failed (CUDA error {rc})")
                torch.cuda.current_stream(dev_idx).synchronize()
            _UPLOADED_DEVICES.add(upload_key)

        self.tape_bytes_per_substep = int(self._lib.g1_tape_bytes_per_substep())
        self.fwd_smem_bytes = int(self._lib.g1_fwd_smem_bytes())
        self.adj_smem_bytes = int(self._lib.g1_adj_smem_bytes())

        # Preallocated per-world workspaces (ZERO global spill buffer!)
        self._ws_v = torch.zeros((self.num_worlds, G1_NV), dtype=torch.float32, device=self.device)
        self._failed = torch.zeros((self.num_worlds,), dtype=torch.uint8, device=self.device)
        self._adj_failed = torch.zeros((self.num_worlds,), dtype=torch.uint8, device=self.device)
        self._iters = torch.zeros((self.num_worlds,), dtype=torch.int32, device=self.device)
        self._mu_robot: torch.Tensor | None = None
        self._com_off: torch.Tensor | None = None

    def clear_warm_start(self) -> None:
        self._ws_v.zero_()
        self._failed.zero_()

    def set_friction(self, mu_robot: torch.Tensor | None, *, floor_friction: float | None = None) -> None:
        self._mu_robot = None if mu_robot is None else mu_robot.to(device=self.device, dtype=torch.float32).contiguous()
        if floor_friction is not None:
            self.floor_friction = float(floor_friction)

    def set_torso_com_offset(self, com_offset: torch.Tensor | None) -> None:
        self._com_off = None if com_offset is None else com_offset.to(device=self.device, dtype=torch.float32).contiguous()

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
    ) -> None:
        acfg = _G1AdjConfig(
            num_worlds=ctrl.shape[0],
            substeps=int(substeps),
            clamp_mode=int(clamp_mode),
            use_implicit_stiffness=int(self.use_implicit_stiffness),
            clamp_soft=float(clamp_soft),
            grad_decay=float(grad_decay),
            impulse_clip=float(impulse_clip),
            dt=self.dt,
            floor_friction=self.floor_friction,
            enable_gravity=int(self.enable_gravity),
            _pad0=0,
            _pad1=0,
        )
        st = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._lib.g1_launch_adjoint(
            ctypes.byref(acfg),
            _ptr(tape_u8), _ptr(ctrl), _ptr(self._mu_robot), _ptr(self._com_off),
            _ptr(gq_out), _ptr(gv_out),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(self._adj_failed),
            int(self.adj_wpb),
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable step (q[W,36], v[W,35], ctrl[W,29]) -> (q_next, v_next)."""
        return _G1CudaStepFn.apply(
            q, v, ctrl, self,
            self.substeps if substeps is None else int(substeps),
            bool(clear_ws),
            self.clamp_mode if clamp_mode is None else int(clamp_mode),
            self.clamp_soft if clamp_soft is None else float(clamp_soft),
            self.grad_decay if grad_decay is None else float(grad_decay),
            self.impulse_clip if impulse_clip is None else float(impulse_clip),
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
        """Zero-allocation forward step directly into preallocated buffers (ideal for CUDA graphs)."""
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
    ) -> None:
        """Zero-allocation backward pass directly into preallocated buffers (ideal for CUDA graphs)."""
        self._launch_adjoint_raw(
            tape_u8, ctrl, gq_out, gv_out, gq_in, gv_in, gctrl,
            substeps=self.substeps if substeps is None else int(substeps),
            clamp_mode=self.clamp_mode if clamp_mode is None else int(clamp_mode),
            clamp_soft=self.clamp_soft if clamp_soft is None else float(clamp_soft),
            grad_decay=self.grad_decay if grad_decay is None else float(grad_decay),
            impulse_clip=self.impulse_clip if impulse_clip is None else float(impulse_clip),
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
