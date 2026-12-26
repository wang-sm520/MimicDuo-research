"""G1Cuda: Specialized Differentiable Primal-Newton CUDA Engine for Unitree G1."""

from .build import build_library

__all__ = ["G1CudaSim", "G1Kinematics", "build_library"]


def __getattr__(name: str):
    if name in ("G1CudaSim", "G1Kinematics"):
        from . import sim
        return getattr(sim, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
