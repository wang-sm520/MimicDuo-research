"""Battle-tested CUDA Graph capture hygiene & CUDA Event Stage Profiler.

Follows UniLab 1.8.0 / Uni-SuperMimic capture best practices:
  - gc.collect() + gc.disable() during capture (restored in finally)
  - 3x side-stream warmup with full state + optimizer + CUDA RNG snapshot/restore
  - capture_error_mode="thread_local" + set_override_stale_capture_stream(True)
  - Persistent .grad buffers (zeroed via _foreach_zero_, never set_to_none=True)
  - Multi-stream capture & replay (Stream A for PODS, Stream B for Critic concurrently via CUDA Events)
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn


@contextmanager
def override_stale_capture_stream() -> Iterator[None]:
    """Redirect stale autograd streams during CUDA graph capture, restoring previous state."""
    set_override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
    if set_override is None:
        yield
        return
    get_override = getattr(torch._C, "_override_stale_capture_stream", None)
    previous = get_override() if get_override is not None else False
    set_override(True)
    try:
        yield
    finally:
        set_override(previous)


def snapshot_tensors(tensors: Sequence[torch.Tensor]) -> Callable[[], None]:
    """Clone all mutable tensors now and return a restore() closure that copies them back in-place."""
    unique: list[torch.Tensor] = []
    seen: set[int] = set()
    for t in tensors:
        if t is not None and id(t) not in seen:
            seen.add(id(t))
            unique.append(t)
    saved = [t.detach().clone() for t in unique]

    def restore() -> None:
        with torch.no_grad():
            for t, s in zip(unique, saved):
                t.copy_(s)

    return restore


def snapshot_optimizer(
    optimizer: torch.optim.Optimizer,
    params: Sequence[nn.Parameter],
) -> Callable[[], None]:
    """Snapshot existing optimizer state; lazily-created warmup state tensors are zeroed on restore."""
    saved_state: list[dict[Any, torch.Tensor]] = []
    for p in params:
        st = optimizer.state.get(p, {})
        saved_state.append(
            {k: v.detach().clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
        )

    def restore() -> None:
        with torch.no_grad():
            for p, snap in zip(params, saved_state):
                st = optimizer.state.get(p, {})
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        if k in snap:
                            v.copy_(snap[k])
                        else:
                            v.zero_()

    return restore


def compose_snapshots(*restores: Callable[[], None]) -> Callable[[], None]:
    """Combine multiple snapshot restore closures into a single restore()."""
    def restore() -> None:
        for fn in restores:
            fn()

    return restore


class CapturedGraph:
    """Explicit static-shape CUDA Graph capture and replay on a specified stream."""

    def __init__(
        self,
        name: str,
        body: Callable[[], Any],
        *,
        device: torch.device,
        stream: torch.cuda.Stream | None = None,
        warmup_steps: int = 3,
        snapshot_fn: Callable[[], Callable[[], None]] | None = None,
        pool: Any = None,
    ):
        self.name = name
        self.body = body
        self.device = torch.device(device)
        self.stream = stream
        self.warmup_steps = int(warmup_steps)
        self.snapshot_fn = snapshot_fn
        self.pool = pool
        self.graph: torch.cuda.CUDAGraph | None = None
        self.outputs: Any = None

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def capture(self) -> None:
        """Warm up on a side stream, capture into CUDAGraph, and restore state + CUDA RNG."""
        dev = self.device
        rng_state = torch.cuda.get_rng_state(dev)
        restore = self.snapshot_fn() if self.snapshot_fn is not None else None
        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            # Use dedicated target stream if provided, else a clean side stream
            cap_stream = self.stream if self.stream is not None else torch.cuda.Stream(dev)
            cur_stream = torch.cuda.current_stream(dev)
            cap_stream.wait_stream(cur_stream)

            # Warmup runs materialize cuBLAS/cuDNN handles, Triton kernels, & lazy Adam state
            with torch.cuda.stream(cap_stream):
                for _ in range(self.warmup_steps):
                    self.outputs = None
                    self.outputs = self.body()
                self.outputs = None
            cur_stream.wait_stream(cap_stream)
            torch.cuda.synchronize(dev)

            # Restore right before capture so captured graph sees pristine pre-warmup state
            if restore is not None:
                restore()
            torch.cuda.set_rng_state(rng_state, dev)

            graph = torch.cuda.CUDAGraph()
            cap_stream.wait_stream(cur_stream)
            with override_stale_capture_stream():
                with torch.cuda.graph(
                    graph,
                    pool=self.pool,
                    stream=cap_stream,
                    capture_error_mode="thread_local",
                ):
                    self.outputs = self.body()
            cur_stream.wait_stream(cap_stream)
            torch.cuda.synchronize(dev)
            self.graph = graph
        finally:
            if restore is not None:
                restore()
            torch.cuda.set_rng_state(rng_state, dev)
            if gc_was_enabled:
                gc.enable()

    def replay(self) -> None:
        if self.graph is None:
            raise RuntimeError(f"CapturedGraph '{self.name}' replayed before capture()")
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                self.graph.replay()
        else:
            self.graph.replay()

    def reset(self) -> None:
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
        self.outputs = None


# ============================================================================
# CUDA Event Stage Profiler
# ============================================================================
PROFILE_STAGES: tuple[str, ...] = (
    "collect",
    "hoist_enc",
    "rollout_fwd_phys",
    "rollout_fwd_nn",
    "rollout_bwd",
    "pods",
    "critic",
    "total_iter",
)


class StageProfiler:
    """Zero-overhead-when-disabled CUDA Event stage profiler."""

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)
        self._iter_pairs: list[dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]]] = []
        self._cur: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] | None = None

    def begin_iter(self) -> None:
        if not self.enabled:
            return
        self._cur = {k: [] for k in PROFILE_STAGES}

    def end_iter(self) -> None:
        if not self.enabled or self._cur is None:
            return
        self._iter_pairs.append(self._cur)
        self._cur = None

    @contextmanager
    def stage(self, name: str, stream: torch.cuda.Stream | None = None) -> Iterator[None]:
        if not self.enabled or self._cur is None:
            yield
            return
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        if stream is None:
            ev0.record()
        else:
            ev0.record(stream)
        try:
            yield
        finally:
            if stream is None:
                ev1.record()
            else:
                ev1.record(stream)
            self._cur.setdefault(name, []).append((ev0, ev1))

    def record_pair(
        self,
        name: str,
        ev0: torch.cuda.Event,
        ev1: torch.cuda.Event,
    ) -> None:
        if not self.enabled or self._cur is None:
            return
        self._cur.setdefault(name, []).append((ev0, ev1))

    def summarize(self) -> dict[str, float]:
        """Synchronize GPU and compute average ms per stage over all recorded iterations."""
        if not self._iter_pairs:
            return {k: 0.0 for k in PROFILE_STAGES}
        torch.cuda.synchronize()
        n = len(self._iter_pairs)
        totals: dict[str, float] = {k: 0.0 for k in PROFILE_STAGES}
        for rec in self._iter_pairs:
            for k, pairs in rec.items():
                if k not in totals:
                    totals[k] = 0.0
                for ev0, ev1 in pairs:
                    totals[k] += float(ev0.elapsed_time(ev1))
        return {k: round(v / n, 3) for k, v in totals.items()}

    def format_table(self, summary: dict[str, float] | None = None) -> str:
        s = self.summarize() if summary is None else summary
        keys = [k for k in PROFILE_STAGES if k in s]
        hdr = " | ".join(f"{k:>16s}" for k in keys)
        vals = " | ".join(f"{s[k]:13.2f} ms" for k in keys)
        return f"{hdr}\n{vals}"

    def clear(self) -> None:
        self._iter_pairs.clear()
        self._cur = None
