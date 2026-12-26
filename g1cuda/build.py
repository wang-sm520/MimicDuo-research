"""Compile libg1cuda.so via nvcc for the active NVIDIA GPU architecture."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = ROOT / "csrc"
BUILD_DIR = ROOT / "build"


def detect_arch() -> str:
    env_arch = os.environ.get("G1CUDA_ARCH")
    if env_arch:
        return env_arch
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].strip()
        return "sm_" + out.replace(".", "")
    except Exception:
        return "sm_89"


def find_nvcc() -> str:
    for cand in (os.environ.get("NVCC"), shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("nvcc not found")


def build_library(force: bool = False, verbose: bool = True, extra_flags: list[str] | None = None) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    arch = detect_arch()
    out_so = BUILD_DIR / f"libg1cuda_{arch}.so"
    src_files = [
        CSRC_DIR / "g1_cuda.cu",
        CSRC_DIR / "g1_forward.cu",
        CSRC_DIR / "g1_adjoint.cu",
        CSRC_DIR / "g1_math.cuh",
        CSRC_DIR / "g1_model.h",
    ]
    if not force and out_so.exists():
        out_mtime = out_so.stat().st_mtime
        if all(f.stat().st_mtime <= out_mtime for f in src_files):
            return out_so

    nvcc = find_nvcc()
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        f"-arch={arch}",
        "--shared",
        "-Xcompiler", "-fPIC",
        "-I", str(CSRC_DIR),
        "--ptxas-options=-v",
        *(extra_flags or []),
        str(CSRC_DIR / "g1_cuda.cu"),
        "-o", str(out_so),
    ]
    if verbose:
        print(f"[g1cuda.build] Compiling {out_so.name}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose and res.stderr:
        print(res.stderr, file=sys.stderr, flush=True)
    if res.returncode != 0:
        if res.stdout:
            print(res.stdout, file=sys.stderr)
        raise RuntimeError(f"nvcc build failed with exit code {res.returncode}")
    return out_so


def build_jax_ffi_library(
    jax_include_dir: str | Path,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """Compile libg1cuda_jax_ffi_<arch>.so (static CUDA runtime) with XLA GPU FFI handlers."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    arch = detect_arch()
    out_so = BUILD_DIR / f"libg1cuda_jax_ffi_{arch}.so"
    src_files = [
        CSRC_DIR / "g1_jax_ffi.cu",
        CSRC_DIR / "g1_cuda.cu",
        CSRC_DIR / "g1_forward.cu",
        CSRC_DIR / "g1_adjoint.cu",
        CSRC_DIR / "g1_math.cuh",
        CSRC_DIR / "g1_model.h",
    ]
    if not force and out_so.exists():
        out_mtime = out_so.stat().st_mtime
        if all(f.stat().st_mtime <= out_mtime for f in src_files):
            return out_so

    nvcc = find_nvcc()
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        f"-arch={arch}",
        "--shared",
        "--cudart", "static",
        "-Xcompiler", "-fPIC",
        "-I", str(CSRC_DIR),
        "-I", str(jax_include_dir),
        str(CSRC_DIR / "g1_jax_ffi.cu"),
        "-o", str(out_so),
    ]
    if verbose:
        print(f"[g1cuda.build] Compiling {out_so.name}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose and res.stderr:
        print(res.stderr, file=sys.stderr, flush=True)
    if res.returncode != 0:
        if res.stdout:
            print(res.stdout, file=sys.stderr)
        raise RuntimeError(f"nvcc jax_ffi build failed with exit code {res.returncode}")
    return out_so


def build_task_library(
    arch: str | None = None,
    force: bool = False,
    verbose: bool = True,
    extra_flags: list[str] | None = None,
) -> Path:
    """Compile libg1cuda_task_<arch>.so (static CUDA runtime) with physics + kinematics + BM task kernels."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    target_arch = arch or detect_arch()
    out_so = BUILD_DIR / f"libg1cuda_task_{target_arch}.so"
    src_files = [
        CSRC_DIR / "g1_nablamimic_cuda.cu",
        CSRC_DIR / "g1_bm_task.cu",
        CSRC_DIR / "g1_fast_ops.cu",
        CSRC_DIR / "g1_bones_fk.cu",
        CSRC_DIR / "g1_step_fuse_v5.cu",
        CSRC_DIR / "g1_cuda.cu",
        CSRC_DIR / "g1_forward.cu",
        CSRC_DIR / "g1_adjoint.cu",
        CSRC_DIR / "g1_math.cuh",
        CSRC_DIR / "g1_model.h",
    ]
    if not force and out_so.exists():
        out_mtime = out_so.stat().st_mtime
        if all(f.stat().st_mtime <= out_mtime for f in src_files):
            return out_so

    nvcc = find_nvcc()
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        f"-arch={target_arch}",
        "--shared",
        "--cudart", "static",
        "-Xcompiler", "-fPIC",
        "-I", str(CSRC_DIR),
        *(["--ptxas-options=-v"] if verbose else []),
        *(extra_flags or []),
        str(CSRC_DIR / "g1_nablamimic_cuda.cu"),
        "-o", str(out_so),
    ]
    if verbose:
        print(f"[g1cuda.build] Compiling {out_so.name}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose and res.stderr:
        print(res.stderr, file=sys.stderr, flush=True)
    if res.returncode != 0:
        if res.stdout:
            print(res.stdout, file=sys.stderr)
        raise RuntimeError(f"nvcc task-lib build ({target_arch}) failed with exit code {res.returncode}")
    return out_so


def build_task_libraries(
    arches: tuple[str, ...] = ("sm_89", "sm_120"),
    force: bool = False,
    verbose: bool = True,
    extra_flags: list[str] | None = None,
) -> list[Path]:
    """Compile portable static-cudart libg1cuda_task_<arch>.so for each requested SM architecture."""
    return [build_task_library(arch=a, force=force, verbose=verbose, extra_flags=extra_flags) for a in arches]


if __name__ == "__main__":
    if "--task-lib" in sys.argv:
        arches: tuple[str, ...] = ("sm_89", "sm_120")
        if "--arch" in sys.argv:
            idx = sys.argv.index("--arch")
            if idx + 1 < len(sys.argv):
                arches = tuple(sys.argv[idx + 1].split(","))
        build_task_libraries(arches=arches, force=True, verbose=True)
    elif "--jax-ffi" in sys.argv:
        import jax.ffi
        build_jax_ffi_library(jax.ffi.include_dir(), force=True, verbose=True)
    else:
        build_library(force=True, verbose=True)
