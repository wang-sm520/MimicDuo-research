"""Zero-overhead JAX XLA GPU FFI interface for G1Cuda (drop-in for NablaEngine's EnginePhysics).

Executes G1Cuda's fused Primal-Newton forward + 32-link kinematics + 544 B L2-resident tape +
exact SPD analytical IFT adjoint directly on XLA's active CUDA stream inside jax.jit / lax.scan.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
from pathlib import Path

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np

from .build import BUILD_DIR, detect_arch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NABLA_BAKED = ROOT / "baked" / "g1_nablamimic.bin"

G1_NQ = 36
G1_NV = 35
G1_NU = 29
G1_NUM_LINKS = 32
G1_TAPE_BYTES = 544

_WXYZ_TO_XYZW = np.array([0, 1, 2, 4, 5, 6, 3] + list(range(7, G1_NQ)), dtype=np.int32)
_XYZW_TO_WXYZ = np.array([0, 1, 2, 6, 3, 4, 5] + list(range(7, G1_NQ)), dtype=np.int32)
_LINK32_TO_BODY31 = np.array([0] + list(range(2, G1_NUM_LINKS)), dtype=np.int32)

_STATE: dict = {}


def init(
    model_path: str | Path = DEFAULT_NABLA_BAKED,
    so_path: str | Path | None = None,
) -> dict:
    """Load libg1cuda_jax_ffi_<arch>.so, register XLA GPU FFI handlers, and upload G1CudaModel."""
    m_path = Path(model_path).resolve()
    arch = detect_arch()
    lib_path = Path(so_path).resolve() if so_path else (BUILD_DIR / f"libg1cuda_jax_ffi_{arch}.so")
    if not lib_path.exists():
        from .build import build_jax_ffi_library
        lib_path = build_jax_ffi_library(jax.ffi.include_dir(), force=False, verbose=True)

    key = (str(lib_path), str(m_path))
    if _STATE.get("key") == key:
        return _STATE["info"]

    lib = ctypes.CDLL(str(lib_path))
    lib.g1_upload_model.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.g1_upload_model.restype = ctypes.c_int32
    lib.g1_sync_device.argtypes = []
    lib.g1_sync_device.restype = ctypes.c_int32
    lib.g1_tape_bytes_per_substep.argtypes = []
    lib.g1_tape_bytes_per_substep.restype = ctypes.c_size_t
    lib.g1_ffi_step_kin_addr.restype = ctypes.c_void_p
    lib.g1_ffi_step_kin_fwd_addr.restype = ctypes.c_void_p
    lib.g1_ffi_step_kin_bwd_addr.restype = ctypes.c_void_p

    if not _STATE.get("registered"):
        jax.ffi.register_ffi_target(
            "g1cuda_step_kin", jax.ffi.pycapsule(lib.g1_ffi_step_kin_addr()), platform="CUDA"
        )
        jax.ffi.register_ffi_target(
            "g1cuda_step_kin_fwd", jax.ffi.pycapsule(lib.g1_ffi_step_kin_fwd_addr()), platform="CUDA"
        )
        jax.ffi.register_ffi_target(
            "g1cuda_step_kin_bwd", jax.ffi.pycapsule(lib.g1_ffi_step_kin_bwd_addr()), platform="CUDA"
        )
        _STATE["registered"] = True

    # Ensure JAX CUDA context is initialized on device 0 before uploading symbol
    _ = jnp.zeros((1,), dtype=jnp.float32).block_until_ready()
    raw = m_path.read_bytes()
    buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
    rc = lib.g1_upload_model(ctypes.byref(buf), ctypes.c_void_p(0))
    if rc != 0:
        raise RuntimeError(f"g1_upload_model failed with CUDA error {rc}")
    rc = lib.g1_sync_device()
    if rc != 0:
        raise RuntimeError(f"g1_sync_device failed with CUDA error {rc}")

    tape_b = int(lib.g1_tape_bytes_per_substep())
    assert tape_b == G1_TAPE_BYTES, f"Tape size mismatch: {tape_b} vs {G1_TAPE_BYTES}"

    info = {
        "version": "g1cuda-v2",
        "arch": arch,
        "so_path": str(lib_path),
        "model_path": str(m_path),
        "model_sha256": hashlib.sha256(raw).hexdigest()[:16],
        "tape_bytes_per_substep": tape_b,
    }
    _STATE["lib"] = lib
    _STATE["key"] = key
    _STATE["info"] = info
    return info


@functools.lru_cache(maxsize=32)
def make_step_core(
    *,
    dt: float = 0.005,
    substeps: int = 4,
    max_iterations: int = 12,
    solver_tol: float = 1e-4,
    floor_friction: float = 1.0,
    use_implicit_stiffness: bool = True,
    warm_start: bool = True,
    clamp_mode: int = 1,
    clamp_soft: float = 0.2,
    grad_decay: float = 1.0,
    impulse_clip: float = 0.0,
):
    """Build a jax.custom_vjp core op operating in G1Cuda xyzw / 32-link layout."""
    fwd_attrs = dict(
        substeps=np.int32(substeps),
        max_iterations=np.int32(max_iterations),
        use_implicit_stiffness=np.int32(1 if use_implicit_stiffness else 0),
        warm_start=np.int32(1 if warm_start else 0),
        dt=np.float32(dt),
        solver_tol=np.float32(solver_tol),
        floor_friction=np.float32(floor_friction),
    )
    bwd_attrs = dict(
        substeps=np.int32(substeps),
        clamp_mode=np.int32(clamp_mode),
        use_implicit_stiffness=np.int32(1 if use_implicit_stiffness else 0),
        dt=np.float32(dt),
        clamp_soft=np.float32(clamp_soft),
        grad_decay=np.float32(grad_decay),
        impulse_clip=np.float32(impulse_clip),
        floor_friction=np.float32(floor_friction),
    )

    def _out_types(W: int):
        return (
            jax.ShapeDtypeStruct((W, G1_NQ), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NV), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NV), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NUM_LINKS, 3), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NUM_LINKS, 4), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NUM_LINKS, 6), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NUM_LINKS, 3), jnp.float32),
        )

    @jax.custom_vjp
    def _core(q_xyzw, v, ws, ctrl, friction, com):
        W = q_xyzw.shape[0]
        call = jax.ffi.ffi_call("g1cuda_step_kin", _out_types(W), vmap_method="broadcast_all")
        return call(q_xyzw, v, ws, ctrl, friction, com, **fwd_attrs)

    def _core_fwd(q_xyzw, v, ws, ctrl, friction, com):
        W = q_xyzw.shape[0]
        tape_t = jax.ShapeDtypeStruct((substeps, W, G1_TAPE_BYTES), jnp.uint8)
        call = jax.ffi.ffi_call("g1cuda_step_kin_fwd", _out_types(W) + (tape_t,), vmap_method="broadcast_all")
        res = call(q_xyzw, v, ws, ctrl, friction, com, **fwd_attrs)
        outs, tape = res[:-1], res[-1]
        q_out, v_out = outs[0], outs[1]
        return outs, (tape, q_out, v_out, ctrl, friction, com)

    def _core_bwd(residuals, cotangents):
        tape, q_out, v_out, ctrl, friction, com = residuals
        gq_out, gv_out, _gws, g_xpos, g_xquat, g_cvel, g_scom = cotangents
        W = q_out.shape[0]
        ret_t = (
            jax.ShapeDtypeStruct((W, G1_NQ), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NV), jnp.float32),
            jax.ShapeDtypeStruct((W, G1_NU), jnp.float32),
        )
        call = jax.ffi.ffi_call("g1cuda_step_kin_bwd", ret_t, vmap_method="broadcast_all")
        gq_in, gv_in, gctrl = call(
            tape, q_out, v_out, ctrl, friction, com,
            gq_out, gv_out, g_xpos, g_xquat, g_cvel, g_scom,
            **bwd_attrs,
        )
        return (
            gq_in,
            gv_in,
            jnp.zeros((W, G1_NV), dtype=jnp.float32),
            gctrl,
            jnp.zeros((W,), dtype=jnp.float32),
            jnp.zeros((W, 3), dtype=jnp.float32),
        )

    _core.defvjp(_core_fwd, _core_bwd)
    return _core


def step_kin_mj(
    qpos_wxyz,
    qvel,
    warm,
    ctrl,
    friction,
    com,
    **kwargs,
):
    """Differentiable control step matching NablaEngine's 8-tuple MuJoCo/MJX interface."""
    core = make_step_core(**kwargs)
    q_xyzw = qpos_wxyz[:, _WXYZ_TO_XYZW]
    q_out_xyzw, v_out, ws_out, xp32, xq32, cv32, sc32 = core(
        q_xyzw, qvel, warm, ctrl, friction, com
    )
    q_out_wxyz = q_out_xyzw[:, _XYZW_TO_WXYZ]

    # Map 32 MotrixSim links -> 31 MuJoCo bodies ([0=world, 2..31=bodies 0..29])
    xpos = xp32[:, _LINK32_TO_BODY31, :]
    xquat = xq32[:, _LINK32_TO_BODY31, :]
    scom = sc32[:, _LINK32_TO_BODY31, :]
    ang = cv32[:, _LINK32_TO_BODY31, :3]
    v_orig = cv32[:, _LINK32_TO_BODY31, 3:]

    # Convert body-origin linear velocity -> MuJoCo cvel linear twist at subtree_com[1] (body 0 stays 0)
    cvel_lin = v_orig + jnp.cross(xpos - scom[:, 1:2, :], ang)
    cvel_lin = cvel_lin.at[:, 0, :].set(0.0)
    cvel = jnp.concatenate([ang, cvel_lin], axis=-1)
    return q_out_wxyz, v_out, ws_out, q_out_wxyz, xpos, xquat, cvel, scom


class G1CudaPhysics:
    """Drop-in replacement for nablaengine.jax_ffi.EnginePhysics inside NablaMimic."""

    def __init__(
        self,
        nworld: int,
        *,
        dt: float = 0.005,
        substeps: int = 4,
        max_iterations: int = 12,
        solver_tol: float = 1e-4,
        floor_friction: float = 1.0,
        use_implicit_stiffness: bool = True,
        warm_start: bool = True,
        clamp_mode: int = 1,
        clamp_soft: float = 0.2,
        grad_decay: float = 1.0,
        impulse_clip: float = 0.0,
        model_path: str | Path = DEFAULT_NABLA_BAKED,
        so_path: str | Path | None = None,
    ):
        self.info = dict(init(model_path=model_path, so_path=so_path))
        self.nworld = int(nworld)
        self.nconmax = 36
        self.njmax = 144
        self.options = dict(
            dt=float(dt),
            substeps=int(substeps),
            max_iterations=int(max_iterations),
            solver_tol=float(solver_tol),
            floor_friction=float(floor_friction),
            use_implicit_stiffness=bool(use_implicit_stiffness),
            warm_start=bool(warm_start),
            clamp_mode=int(clamp_mode),
            clamp_soft=float(clamp_soft),
            grad_decay=float(grad_decay),
            impulse_clip=float(impulse_clip),
        )
        self.info.update(self.options)
        self._kw = dict(self.options)

    def step(self, qpos, qvel, warm, ctrl, friction, com):
        return step_kin_mj(qpos, qvel, warm, ctrl, friction, com, **self._kw)

    def stats(self) -> dict:
        return {}
