"""Deployable Actor-Decoder Local-Pelvis 14-Body FK Features (Tier-1 #2, XMimic v6 N31/N41).

Computes exact local-pelvis-frame 14-body positions, velocities, height above lowest tracked body,
and floor closeness exp(-h / 0.03) STRICTLY from deployable proprioception (q_j, qd_j, w_pelvis,
up = -grav_pelvis) vs next reference frame f+1:
  - Total feature dim: PI_BODY_DIM = 16 * 14 = 224D
  - Layout: [e_pos(42), e_vel(42), h_rob(14), close_rob(14), x_ref(42), v_ref(42), h_ref(14), close_ref(14)]
  - Exact sagittal symmetry under BM_BODY_PERM
  - Provides BOTH:
      1. Pure-PyTorch differentiable `G1LocalPiBodyTorch` (for MuJoCo-Warp eval & finite-diff grad tests)
      2. Zero-alloc CUDA-Graph-safe `launch_pi_body_fwd` / `launch_pi_body_bwd` wrappers on `G1TaskEngine`.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch

from g1cuda.task_ops import BM_LINK_IDS, DEFAULT_NABLA_BAKED, _G1CudaModelHeader, _ptr

PI_BODY_NUM_BODIES = 14
PI_BODY_DIM = 16 * PI_BODY_NUM_BODIES  # 224
BM_BODY_INDICES = tuple(lid - 2 for lid in BM_LINK_IDS)  # 0..29 G1Cuda body indices


def _load_g1_kin_tree(baked_path: str | Path = DEFAULT_NABLA_BAKED) -> dict[str, np.ndarray]:
    raw = Path(baked_path).read_bytes()
    hdr = _G1CudaModelHeader.from_buffer_copy(raw[: ctypes.sizeof(_G1CudaModelHeader)])
    parent = np.array([hdr.parent[i] for i in range(30)], dtype=np.int64)
    axis_id = np.array([hdr.axis_id[i] for i in range(30)], dtype=np.int64)
    p2j_pos = np.array(
        [[hdr.p2j_pos[i].x, hdr.p2j_pos[i].y, hdr.p2j_pos[i].z] for i in range(30)],
        dtype=np.float32,
    )
    p2j_quat = np.array(
        [[hdr.p2j_quat[i].x, hdr.p2j_quat[i].y, hdr.p2j_quat[i].z, hdr.p2j_quat[i].w] for i in range(30)],
        dtype=np.float32,
    )
    return {
        "parent": parent,
        "axis_id": axis_id,
        "p2j_pos": p2j_pos,
        "p2j_quat": p2j_quat,
    }


def _q4_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        dim=-1,
    )


def _q4_mul_cardinal(q0: torch.Tensor, axis_id: int, s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    qx, qy, qz, qw = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    if axis_id == 0:
        sx, sy, sz, sw = qw, qz, -qy, -qx
    elif axis_id == 1:
        sx, sy, sz, sw = -qz, qw, qx, -qy
    else:
        sx, sy, sz, sw = qy, -qx, qw, -qz
    return torch.stack((qx * c + sx * s, qy * c + sy * s, qz * c + sz * s, qw * c + sw * s), dim=-1)


def _q4_rot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _q4_col(q: torch.Tensor, axis_id: int) -> torch.Tensor:
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    if axis_id == 0:
        return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1)
    if axis_id == 1:
        return torch.stack((2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)), dim=-1)
    return torch.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1)


class G1LocalPiBodyTorch:
    """Differentiable pure-PyTorch local-pelvis 14-body FK matching `csrc/g1_pi_body.cu` to < 1e-5."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        baked_path: str | Path = DEFAULT_NABLA_BAKED,
        compile_inference: bool = True,
    ):
        self.device = torch.device(device)
        tree = _load_g1_kin_tree(baked_path)
        self.parent = [int(x) for x in tree["parent"]]
        self.axis_id = [int(x) for x in tree["axis_id"]]
        self.is_ident_quat = [abs(float(tree["p2j_quat"][b, 3]) - 1.0) < 1e-7 for b in range(30)]
        self.p2j_pos = torch.as_tensor(tree["p2j_pos"], dtype=torch.float32, device=self.device)
        self.p2j_quat = torch.as_tensor(tree["p2j_quat"], dtype=torch.float32, device=self.device)
        self.bm_idx = list(BM_BODY_INDICES)
        self._compile_inference = bool(compile_inference)
        self._compiled_fn: Any = None
        self._compile_failed = False

    def local_fk_14(
        self, q_j: torch.Tensor, qd_j: torch.Tensor, w_loc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x_14 [B, 14, 3], v_14 [B, 14, 3]) in local pelvis frame."""
        B = q_j.shape[0]
        dev = q_j.device
        p2j_pos = self.p2j_pos if self.p2j_pos.device == dev else self.p2j_pos.to(dev)
        p2j_quat = self.p2j_quat if self.p2j_quat.device == dev else self.p2j_quat.to(dev)

        half = 0.5 * q_j
        s_all = torch.sin(half)
        c_all = torch.cos(half)

        q0 = torch.zeros((B, 4), dtype=torch.float32, device=dev)
        q0[:, 3] = 1.0
        Q: list[torch.Tensor] = [q0]
        X: list[torch.Tensor] = [torch.zeros((B, 3), dtype=torch.float32, device=dev)]
        V: list[torch.Tensor] = [torch.zeros((B, 3), dtype=torch.float32, device=dev)]
        W: list[torch.Tensor] = [w_loc.float()]

        for b in range(1, 30):
            p = self.parent[b]
            Qp, Xp, Vp, Wp = Q[p], X[p], V[p], W[p]
            p2jp = p2j_pos[b].unsqueeze(0).expand(B, 3)
            if self.is_ident_quat[b]:
                Qj = Qp
            else:
                Qj = _q4_mul(Qp, p2j_quat[b].unsqueeze(0).expand(B, 4))
            ax = self.axis_id[b]
            Qb = _q4_mul_cardinal(Qj, ax, s_all[:, b - 1], c_all[:, b - 1])
            r = _q4_rot(Qp, p2jp)
            Xb = Xp + r
            zw = _q4_col(Qb, ax)
            Wb = Wp + zw * qd_j[:, b - 1 : b]
            Vb = Vp + torch.cross(Wp, r, dim=-1)
            Q.append(Qb)
            X.append(Xb)
            V.append(Vb)
            W.append(Wb)

        x14 = torch.stack([X[b] for b in self.bm_idx], dim=1)
        v14 = torch.stack([V[b] for b in self.bm_idx], dim=1)
        return x14, v14

    def _compute_impl(
        self,
        q_rob: torch.Tensor,
        qd_rob: torch.Tensor,
        w_rob: torch.Tensor,
        up_rob: torch.Tensor,
        q_ref: torch.Tensor,
        qd_ref: torch.Tensor,
        w_ref: torch.Tensor,
        up_ref: torch.Tensor,
    ) -> torch.Tensor:
        xr, vr = self.local_fk_14(q_rob.float(), qd_rob.float(), w_rob.float())
        xf, vf = self.local_fk_14(q_ref.float(), qd_ref.float(), w_ref.float())

        hr = (xr * up_rob.float().unsqueeze(1)).sum(dim=-1)
        hr = (hr - hr.min(dim=-1, keepdim=True).values).clamp_min(0.0)
        hf = (xf * up_ref.float().unsqueeze(1)).sum(dim=-1)
        hf = (hf - hf.min(dim=-1, keepdim=True).values).clamp_min(0.0)

        e_pos = torch.clamp((xr - xf) * 10.0, -5.0, 5.0).reshape(-1, 42)
        e_vel = torch.clamp(vr - vf, -5.0, 5.0).reshape(-1, 42)
        h_rob_s = hr * (1.0 / 0.3)
        close_rob = torch.exp(-hr * (1.0 / 0.03))
        x_ref_s = (xf * (1.0 / 0.3)).reshape(-1, 42)
        v_ref_s = vf.reshape(-1, 42)
        h_ref_s = hf * (1.0 / 0.3)
        close_ref = torch.exp(-hf * (1.0 / 0.03))

        return torch.cat((e_pos, e_vel, h_rob_s, close_rob, x_ref_s, v_ref_s, h_ref_s, close_ref), dim=-1)

    def compute(
        self,
        q_rob: torch.Tensor,
        qd_rob: torch.Tensor,
        w_rob: torch.Tensor,
        up_rob: torch.Tensor,
        q_ref: torch.Tensor,
        qd_ref: torch.Tensor,
        w_ref: torch.Tensor,
        up_ref: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact 224D deployable pi_body features (compiled during inference for ~25x speedup)."""
        if (
            self._compile_inference
            and (not self._compile_failed)
            and (not torch.is_grad_enabled())
            and q_rob.is_cuda
        ):
            if self.p2j_pos.device != q_rob.device:
                self.p2j_pos = self.p2j_pos.to(q_rob.device)
                self.p2j_quat = self.p2j_quat.to(q_rob.device)
            if self._compiled_fn is None:
                try:
                    self._compiled_fn = torch.compile(self._compute_impl, fullgraph=False)
                except Exception:
                    self._compile_failed = True
            if self._compiled_fn is not None:
                return self._compiled_fn(q_rob, qd_rob, w_rob, up_rob, q_ref, qd_ref, w_ref, up_ref)
        return self._compute_impl(q_rob, qd_rob, w_rob, up_rob, q_ref, qd_ref, w_ref, up_ref)


def bind_pi_body_lib(lib: ctypes.CDLL) -> None:
    """Register ctypes signatures for `g1_launch_pi_body_fwd` and `g1_launch_pi_body_bwd`."""
    if getattr(lib, "_pi_body_bound", False):
        return
    if not hasattr(lib, "g1_launch_pi_body_fwd"):
        return
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.g1_launch_pi_body_fwd.argtypes = [
        vp, vp, i32, i32, i32, i32, i32, i32,
        vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_pi_body_fwd.restype = i32
    lib.g1_launch_pi_body_bwd.argtypes = [
        vp, vp, i32, i32, i32, i32, i32, f32,
        vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_pi_body_bwd.restype = i32
    lib._pi_body_bound = True  # type: ignore[attr-defined]


@torch.no_grad()
def launch_pi_body_fwd(
    sim: Any,
    aobs: torch.Tensor,
    frames_i32: torch.Tensor,
    ref_last_i32: torch.Tensor,
    *,
    prop_off: int,
    pi_off: int,
    bones_ref: torch.Tensor | None = None,
    bones_is_fp16: bool = True,
    ref_qpos_xyzw: torch.Tensor | None = None,
    ref_qvel: torch.Tensor | None = None,
    skip_mask_u8: torch.Tensor | None = None,
) -> None:
    """Zero-alloc CUDA-Graph-safe launcher filling aobs[:, pi_off : pi_off + 224] in-place."""
    bind_pi_body_lib(sim._lib)
    w = int(frames_i32.shape[0])
    if w <= 0:
        return
    if bones_ref is not None:
        ref_mode = 1 if bones_is_fp16 else 0
        ref_primary = _ptr(bones_ref)
        ref_qv_p = ctypes.c_void_p(0)
    else:
        assert ref_qpos_xyzw is not None and ref_qvel is not None
        ref_mode = 2
        ref_primary = _ptr(ref_qpos_xyzw)
        ref_qv_p = _ptr(ref_qvel)
    st = ctypes.c_void_p(torch.cuda.current_stream(aobs.device).cuda_stream)
    rc = sim._lib.g1_launch_pi_body_fwd(
        ctypes.c_void_p(sim._d_model_ptr),
        ctypes.c_void_p(sim._d_bm_ptr),
        w,
        int(aobs.shape[1]),
        int(prop_off),
        int(pi_off),
        1 if aobs.dtype == torch.bfloat16 else 0,
        int(ref_mode),
        _ptr(frames_i32),
        _ptr(ref_last_i32),
        ref_primary,
        ref_qv_p,
        _ptr(skip_mask_u8) if skip_mask_u8 is not None else ctypes.c_void_p(0),
        _ptr(aobs),
        st,
    )
    if rc != 0:
        raise RuntimeError(f"g1_launch_pi_body_fwd failed ({rc})")


@torch.no_grad()
def launch_pi_body_bwd(
    sim: Any,
    aobs: torch.Tensor,
    d_aobs: torch.Tensor,
    g_prop: torch.Tensor,
    *,
    prop_off: int,
    pi_off: int,
    gamma: float,
    done_prev_u8: torch.Tensor | None = None,
) -> None:
    """Zero-alloc CUDA-Graph-safe backward launcher accumulating gamma * dL/dprop into g_prop."""
    bind_pi_body_lib(sim._lib)
    w = int(aobs.shape[0])
    if w <= 0:
        return
    st = ctypes.c_void_p(torch.cuda.current_stream(aobs.device).cuda_stream)
    rc = sim._lib.g1_launch_pi_body_bwd(
        ctypes.c_void_p(sim._d_model_ptr),
        ctypes.c_void_p(sim._d_bm_ptr),
        w,
        int(aobs.shape[1]),
        int(prop_off),
        int(pi_off),
        1 if aobs.dtype == torch.bfloat16 else 0,
        float(gamma),
        _ptr(done_prev_u8) if done_prev_u8 is not None else ctypes.c_void_p(0),
        _ptr(aobs),
        _ptr(d_aobs),
        _ptr(g_prop),
        st,
    )
    if rc != 0:
        raise RuntimeError(f"g1_launch_pi_body_bwd failed ({rc})")
