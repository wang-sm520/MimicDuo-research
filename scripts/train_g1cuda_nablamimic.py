#!/usr/bin/env python3
"""Train NablaMimic (v0.2.0 latest recipe) powered by G1Cuda XLA GPU FFI.

Injects G1CudaPhysics (configurable dt & substeps, e.g. 10ms x 2 or 5ms x 4) into
nablamimic.train without modifying third_party/NablaMimic, preserving 100% exact
v0.2.0 training recipe parity (residual actions, PODS action targets, per-sample
3x median cotangent clipping, SuperMimic bin resets, replay collector, TD(lambda)
critic, encoder hoisting, actor EMA warmup, cosine LR warmup/decay).

Example:
  XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/train_g1cuda_nablamimic.py \
      --g1-dt 0.01 --g1-substeps 2 \
      --nablamimic-dir third_party/NablaMimic \
      -- --config configs/ours.args --iters 1000 --out /path/to/run_dir
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

GSAC_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Run NablaMimic v0.2.0 recipe with G1Cuda physics.")
    ap.add_argument("--g1-dt", type=float, default=0.005, help="Physics substep dt in seconds (e.g. 0.005 or 0.010)")
    ap.add_argument("--g1-substeps", type=int, default=4, help="Physics substeps per 20ms control step (e.g. 4 or 2)")
    ap.add_argument("--g1-max-iters", type=int, default=12, help="Primal-Newton max iterations per substep")
    ap.add_argument("--g1-tol", type=float, default=1e-4, help="Primal-Newton gradient infinity-norm tolerance")
    ap.add_argument("--g1-clamp-mode", type=int, default=1, choices=[0, 1, 2], help="Adjoint actuator clamp mode")
    ap.add_argument("--g1-clamp-soft", type=float, default=0.2, help="Soft clamp width if clamp-mode == 2")
    ap.add_argument("--g1-implicit-stiffness", type=int, default=1, choices=[0, 1], help="Fold dt*kp into implicit PD")
    ap.add_argument("--g1-warm-start", type=int, default=1, choices=[0, 1], help="Warm-start Newton velocity")
    ap.add_argument("--g1-model", default=str(GSAC_ROOT / "baked" / "g1_nablamimic.bin"), help="Baked G1CudaModel bin")
    ap.add_argument("--g1-so", default=None, help="Optional explicit path to libg1cuda_jax_ffi_<arch>.so")
    ap.add_argument("--nablamimic-dir", default=str(GSAC_ROOT / "third_party" / "NablaMimic"),
                    help="Path to NablaMimic repo root (for configs/ and data/lafan1_g1)")
    args, nm_argv = ap.parse_known_args()
    if nm_argv and nm_argv[0] == "--":
        nm_argv = nm_argv[1:]

    nm_root = Path(args.nablamimic_dir).resolve()
    assert (nm_root / "src" / "nablamimic").is_dir(), f"Invalid --nablamimic-dir: {nm_root}"

    # Ensure GSAC and NablaMimic are importable and cwd is NablaMimic (for relative configs/ & data/)
    sys.path.insert(0, str(GSAC_ROOT))
    sys.path.insert(0, str(nm_root / "src"))
    os.chdir(nm_root)

    from g1cuda.jax_ffi import G1CudaPhysics

    # Provide a clean shim for nablaengine.jax_ffi (works even on hosts without nablaengine installed!)
    ne_pkg = types.ModuleType("nablaengine")
    ne_ffi = types.ModuleType("nablaengine.jax_ffi")
    ne_ffi.read_diagnostics = lambda reset=True: {}
    ne_ffi.remat_policy = lambda: None
    ne_pkg.jax_ffi = ne_ffi
    sys.modules["nablaengine"] = ne_pkg
    sys.modules["nablaengine.jax_ffi"] = ne_ffi

    import mujoco
    import nablamimic.sim as nm_sim
    import nablamimic.train as nm_train

    def _make_g1cuda_engine(env, sizes, **options):
        env.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        return {
            b: G1CudaPhysics(
                b,
                dt=args.g1_dt,
                substeps=args.g1_substeps,
                max_iterations=args.g1_max_iters,
                solver_tol=args.g1_tol,
                floor_friction=1.0,
                use_implicit_stiffness=bool(args.g1_implicit_stiffness),
                warm_start=bool(args.g1_warm_start),
                clamp_mode=args.g1_clamp_mode,
                clamp_soft=args.g1_clamp_soft,
                model_path=args.g1_model,
                so_path=args.g1_so,
            )
            for b in sizes
        }

    def _g1cuda_info(phys):
        info = dict(phys.info)
        info.setdefault("commit", "local")
        info.setdefault("dirty", False)
        info.setdefault("key", info.get("model_sha256", "g1cuda"))
        info.setdefault("built", False)
        info.setdefault("consts_sha256", info.get("model_sha256", ""))
        return info

    nm_sim.make_engine = _make_g1cuda_engine
    nm_sim.engine_info = _g1cuda_info

    print(
        f"[G1Cuda-NablaMimic] dt={args.g1_dt*1e3:.1f}ms x substeps={args.g1_substeps} "
        f"(control_dt={args.g1_dt*args.g1_substeps*1e3:.1f}ms), max_iters={args.g1_max_iters}, "
        f"tol={args.g1_tol}, clamp_mode={args.g1_clamp_mode}, imp_stiff={args.g1_implicit_stiffness}",
        flush=True,
    )
    nm_train.main(nm_argv)


if __name__ == "__main__":
    main()
