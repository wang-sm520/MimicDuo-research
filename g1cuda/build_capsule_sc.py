"""Standalone builder for libg1_capsule_sc_<arch>.so (Native CUDA Capsule Self-Collision Engine).

Auto-detects active GPU architecture (`sm_89`, `sm_120`, etc.) or accepts `--arch sm_89,sm_120`.
Zero modifications to `g1cuda/build.py`!
"""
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


def build_capsule_sc_library(
    arch: str | None = None,
    force: bool = False,
    verbose: bool = True,
    extra_flags: list[str] | None = None,
) -> Path:
    """Compile standalone `build/libg1_capsule_sc_<arch>.so`."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    target_arch = arch or detect_arch()
    out_so = BUILD_DIR / f"libg1_capsule_sc_{target_arch}.so"
    src_files = [
        CSRC_DIR / "g1_capsule_sc.cu",
        CSRC_DIR / "g1_capsule_sc.h",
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
        "-lineinfo",
        "-I", str(CSRC_DIR),
        *(["--ptxas-options=-v"] if verbose else []),
        *(extra_flags or []),
        str(CSRC_DIR / "g1_capsule_sc.cu"),
        "-o", str(out_so),
    ]
    if verbose:
        print(f"[g1cuda.build_capsule_sc] Compiling {out_so.name}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose and res.stderr:
        print(res.stderr, file=sys.stderr, flush=True)
    if res.returncode != 0:
        if res.stdout:
            print(res.stdout, file=sys.stderr)
        raise RuntimeError(f"nvcc capsule_sc build ({target_arch}) failed with exit code {res.returncode}")
    return out_so


if __name__ == "__main__":
    arches = [detect_arch()]
    if "--arch" in sys.argv:
        idx = sys.argv.index("--arch")
        if idx + 1 < len(sys.argv):
            arches = [a.strip() for a in sys.argv[idx + 1].split(",") if a.strip()]
    for a in arches:
        build_capsule_sc_library(arch=a, force=True, verbose=True)
