"""Zero-sync GPU Direct Physical Replay Buffer for FlashSAC and GSAC.

Stores both standard off-policy RL transitions (FP16 obs, FP32 action/reward/done/trunc_boot)
and compact pre-step G1Cuda physical states (~617 B/transition, ~617 MB for 1M transitions)
so GSAC can replay exact differentiable physics steps on any sampled minibatch.

All write pointers, sizes, and uniform sampling indices stay strictly on-device with zero
CPU-GPU synchronization, making ``add()`` and ``sample_into()`` CUDA-Graph-capturable.
"""

from __future__ import annotations

import torch

from g1cuda.sim import G1_NQ, G1_NU, G1_NV

_FP16_SAFE = 65000.0


def _to_fp16_safe(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x.float(), -_FP16_SAFE, _FP16_SAFE).to(torch.float16)


class DirectPhysicalReplay:
    """Zero-sync GPU ring buffer storing RL transitions + compact pre-step physical states."""

    def __init__(
        self,
        capacity: int,
        aobs_dim: int,
        cobs_dim: int,
        action_dim: int = G1_NU,
        *,
        store_phys: bool = True,
        device: str | torch.device = "cuda:0",
    ):
        self.capacity = int(capacity)
        self.aobs_dim = int(aobs_dim)
        self.cobs_dim = int(cobs_dim)
        self.action_dim = int(action_dim)
        self.store_phys = bool(store_phys)
        self.device = torch.device(device)

        dev = self.device
        cap = self.capacity

        # Standard off-policy RL transition tensors
        self.aobs = torch.empty((cap, self.aobs_dim), dtype=torch.float16, device=dev)
        self.cobs = torch.empty((cap, self.cobs_dim), dtype=torch.float16, device=dev)
        self.next_aobs = torch.empty((cap, self.aobs_dim), dtype=torch.float16, device=dev)
        self.next_cobs = torch.empty((cap, self.cobs_dim), dtype=torch.float16, device=dev)
        self.action = torch.empty((cap, self.action_dim), dtype=torch.float32, device=dev)
        self.reward = torch.empty((cap,), dtype=torch.float32, device=dev)
        self.done = torch.empty((cap,), dtype=torch.float32, device=dev)
        self.trunc_boot = torch.empty((cap,), dtype=torch.float32, device=dev)

        # Compact pre-step physical transition tuple (~617 B/transition)
        if self.store_phys:
            self.q_t = torch.empty((cap, G1_NQ), dtype=torch.float32, device=dev)
            self.v_t = torch.empty((cap, G1_NV), dtype=torch.float32, device=dev)
            self.ws_t = torch.empty((cap, G1_NV), dtype=torch.float32, device=dev)
            self.prev_a_t = torch.empty((cap, G1_NU), dtype=torch.float32, device=dev)
            self.frame_t = torch.empty((cap,), dtype=torch.int32, device=dev)
            self.ep_t = torch.empty((cap,), dtype=torch.int32, device=dev)
            self.is_fresh_t = torch.empty((cap,), dtype=torch.uint8, device=dev)
            self.friction_t = torch.empty((cap,), dtype=torch.float32, device=dev)
            self.enc_bias_t = torch.empty((cap, G1_NU), dtype=torch.float16, device=dev)
            self.com_t = torch.empty((cap, 3), dtype=torch.float16, device=dev)

        # Zero-sync device ring pointers
        self.ptr_t = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.size_t = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._cap_t = torch.tensor(cap, dtype=torch.int64, device=dev)
        self._one_t = torch.tensor(1, dtype=torch.int64, device=dev)
        self._arange_cache: dict[int, torch.Tensor] = {}

        # Host-side shadow count (approximate, updated lazily without D2H sync)
        self._host_written: int = 0

    @property
    def host_size(self) -> int:
        return min(self._host_written, self.capacity)

    def reset(self) -> None:
        self.ptr_t.zero_()
        self.size_t.zero_()
        self._host_written = 0

    def memory_bytes(self) -> int:
        tensors = [
            self.aobs,
            self.cobs,
            self.next_aobs,
            self.next_cobs,
            self.action,
            self.reward,
            self.done,
            self.trunc_boot,
        ]
        if self.store_phys:
            tensors.extend(
                [
                    self.q_t,
                    self.v_t,
                    self.ws_t,
                    self.prev_a_t,
                    self.frame_t,
                    self.ep_t,
                    self.is_fresh_t,
                    self.friction_t,
                    self.enc_bias_t,
                    self.com_t,
                ]
            )
        return sum(t.numel() * t.element_size() for t in tensors)

    def _get_arange(self, n: int) -> torch.Tensor:
        ar = self._arange_cache.get(n)
        if ar is None:
            ar = torch.arange(n, dtype=torch.int64, device=self.device)
            self._arange_cache[n] = ar
        return ar

    @torch.no_grad()
    def add(
        self,
        aobs: torch.Tensor,
        cobs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_aobs: torch.Tensor,
        next_cobs: torch.Tensor,
        done: torch.Tensor,
        trunc_boot: torch.Tensor,
        *,
        q_t: torch.Tensor | None = None,
        v_t: torch.Tensor | None = None,
        ws_t: torch.Tensor | None = None,
        prev_a_t: torch.Tensor | None = None,
        frame_t: torch.Tensor | None = None,
        ep_t: torch.Tensor | None = None,
        is_fresh_t: torch.Tensor | None = None,
        friction_t: torch.Tensor | None = None,
        enc_bias_t: torch.Tensor | None = None,
        com_t: torch.Tensor | None = None,
    ) -> None:
        """Write a batch of ``B`` transitions into the ring buffer with zero host sync."""
        b = int(aobs.shape[0])
        if b == 0:
            return
        idx = (self.ptr_t + self._get_arange(b)) % self.capacity

        self.aobs.index_copy_(0, idx, _to_fp16_safe(aobs))
        self.cobs.index_copy_(0, idx, _to_fp16_safe(cobs))
        self.next_aobs.index_copy_(0, idx, _to_fp16_safe(next_aobs))
        self.next_cobs.index_copy_(0, idx, _to_fp16_safe(next_cobs))
        self.action.index_copy_(0, idx, action.float())
        self.reward.index_copy_(0, idx, reward.float())
        self.done.index_copy_(0, idx, done.float())
        self.trunc_boot.index_copy_(0, idx, trunc_boot.float())

        if self.store_phys and q_t is not None:
            assert v_t is not None and ws_t is not None and prev_a_t is not None
            assert frame_t is not None and ep_t is not None and is_fresh_t is not None
            assert friction_t is not None and enc_bias_t is not None and com_t is not None
            self.q_t.index_copy_(0, idx, q_t.float())
            self.v_t.index_copy_(0, idx, v_t.float())
            self.ws_t.index_copy_(0, idx, ws_t.float())
            self.prev_a_t.index_copy_(0, idx, prev_a_t.float())
            self.frame_t.index_copy_(0, idx, frame_t.to(torch.int32))
            self.ep_t.index_copy_(0, idx, ep_t.to(torch.int32))
            self.is_fresh_t.index_copy_(0, idx, is_fresh_t.to(torch.uint8))
            self.friction_t.index_copy_(0, idx, friction_t.float())
            self.enc_bias_t.index_copy_(0, idx, _to_fp16_safe(enc_bias_t))
            self.com_t.index_copy_(0, idx, _to_fp16_safe(com_t))

        self.ptr_t.add_(b).remainder_(self.capacity)
        self.size_t.copy_(torch.minimum(self.size_t + b, self._cap_t))
        self._host_written += b

    @torch.no_grad()
    def sample_indices(self, batch_size: int) -> torch.Tensor:
        """Draw ``batch_size`` uniform device indices in ``[0, size_t)`` with zero host sync."""
        valid_size = torch.maximum(self.size_t, self._one_t)
        u = torch.rand((int(batch_size),), dtype=torch.float64, device=self.device)
        idx = torch.floor(u * valid_size.to(torch.float64)).to(torch.int64)
        return torch.minimum(idx, valid_size - 1)

    def allocate_batch_buffers(
        self, batch_size: int, *, include_phys: bool = False
    ) -> dict[str, torch.Tensor]:
        b = int(batch_size)
        dev = self.device
        buf: dict[str, torch.Tensor] = {
            "aobs": torch.empty((b, self.aobs_dim), dtype=torch.float32, device=dev),
            "cobs": torch.empty((b, self.cobs_dim), dtype=torch.float32, device=dev),
            "next_aobs": torch.empty((b, self.aobs_dim), dtype=torch.float32, device=dev),
            "next_cobs": torch.empty((b, self.cobs_dim), dtype=torch.float32, device=dev),
            "action": torch.empty((b, self.action_dim), dtype=torch.float32, device=dev),
            "reward": torch.empty((b,), dtype=torch.float32, device=dev),
            "done": torch.empty((b,), dtype=torch.float32, device=dev),
            "trunc_boot": torch.empty((b,), dtype=torch.float32, device=dev),
        }
        if include_phys:
            assert self.store_phys, "Replay buffer was created with store_phys=False"
            buf.update(
                {
                    "q_t": torch.empty((b, G1_NQ), dtype=torch.float32, device=dev),
                    "v_t": torch.empty((b, G1_NV), dtype=torch.float32, device=dev),
                    "ws_t": torch.empty((b, G1_NV), dtype=torch.float32, device=dev),
                    "prev_a_t": torch.empty((b, G1_NU), dtype=torch.float32, device=dev),
                    "frame_t": torch.empty((b,), dtype=torch.int64, device=dev),
                    "ep_t": torch.empty((b,), dtype=torch.int64, device=dev),
                    "is_fresh_t": torch.empty((b,), dtype=torch.bool, device=dev),
                    "friction_t": torch.empty((b,), dtype=torch.float32, device=dev),
                    "enc_bias_t": torch.empty((b, G1_NU), dtype=torch.float32, device=dev),
                    "com_t": torch.empty((b, 3), dtype=torch.float32, device=dev),
                }
            )
        return buf

    @torch.no_grad()
    def sample_into(
        self,
        buf: dict[str, torch.Tensor],
        *,
        include_phys: bool = False,
        indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Gather a minibatch directly into preallocated buffers (zero-sync, graph-safe)."""
        b = int(buf["reward"].shape[0])
        idx = self.sample_indices(b) if indices is None else indices

        buf["aobs"].copy_(self.aobs.index_select(0, idx))
        buf["cobs"].copy_(self.cobs.index_select(0, idx))
        buf["next_aobs"].copy_(self.next_aobs.index_select(0, idx))
        buf["next_cobs"].copy_(self.next_cobs.index_select(0, idx))
        buf["action"].copy_(self.action.index_select(0, idx))
        buf["reward"].copy_(self.reward.index_select(0, idx))
        buf["done"].copy_(self.done.index_select(0, idx))
        buf["trunc_boot"].copy_(self.trunc_boot.index_select(0, idx))

        if include_phys:
            assert self.store_phys, "Replay buffer was created with store_phys=False"
            buf["q_t"].copy_(self.q_t.index_select(0, idx))
            buf["v_t"].copy_(self.v_t.index_select(0, idx))
            buf["ws_t"].copy_(self.ws_t.index_select(0, idx))
            buf["prev_a_t"].copy_(self.prev_a_t.index_select(0, idx))
            buf["frame_t"].copy_(self.frame_t.index_select(0, idx).long())
            buf["ep_t"].copy_(self.ep_t.index_select(0, idx).long())
            buf["is_fresh_t"].copy_(self.is_fresh_t.index_select(0, idx).bool())
            buf["friction_t"].copy_(self.friction_t.index_select(0, idx))
            buf["enc_bias_t"].copy_(self.enc_bias_t.index_select(0, idx))
            buf["com_t"].copy_(self.com_t.index_select(0, idx))

        return buf

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        *,
        include_phys: bool = False,
        indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample a minibatch of transitions (returns FP32 tensors, zero host sync)."""
        idx = self.sample_indices(batch_size) if indices is None else indices
        out: dict[str, torch.Tensor] = {
            "aobs": self.aobs.index_select(0, idx).float(),
            "cobs": self.cobs.index_select(0, idx).float(),
            "next_aobs": self.next_aobs.index_select(0, idx).float(),
            "next_cobs": self.next_cobs.index_select(0, idx).float(),
            "action": self.action.index_select(0, idx),
            "reward": self.reward.index_select(0, idx),
            "done": self.done.index_select(0, idx),
            "trunc_boot": self.trunc_boot.index_select(0, idx),
        }
        if include_phys:
            assert self.store_phys, "Replay buffer was created with store_phys=False"
            out.update(
                {
                    "q_t": self.q_t.index_select(0, idx),
                    "v_t": self.v_t.index_select(0, idx),
                    "ws_t": self.ws_t.index_select(0, idx),
                    "prev_a_t": self.prev_a_t.index_select(0, idx),
                    "frame_t": self.frame_t.index_select(0, idx).long(),
                    "ep_t": self.ep_t.index_select(0, idx).long(),
                    "is_fresh_t": self.is_fresh_t.index_select(0, idx).bool(),
                    "friction_t": self.friction_t.index_select(0, idx),
                    "enc_bias_t": self.enc_bias_t.index_select(0, idx).float(),
                    "com_t": self.com_t.index_select(0, idx).float(),
                }
            )
        return out
