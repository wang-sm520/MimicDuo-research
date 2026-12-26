"""Full-Graph PyTorch + CUDA/Warp NablaMimic v0.2.0 Trainer on G1Cuda.

100% algorithmic parity with official third_party/NablaMimic v0.2.0 (configs/ours.args):
  - Residual actions around next reference frame's joints, action-rate in setpoint space
  - 14-body BeyondMimic tracking reward + smooth termination penalty (--term-penalty 2 0.08 0.10)
  - No objective cut after an in-window episode end (v0.2.0 default; --mask-after-done optional)
  - Per-sample 3x-median action-cotangent clipping in backward AND whole-window PODS clip
  - PODS action targets: 8 Adam(0.9, 0.95) regression steps (bs=16384, lr=6e-4, delta=0.03->0.3x),
    dual gradient clip (global_norm=1.0, elem_clip=0.1), Polyak actor EMA (0.999 + warmup)
  - Privileged critic: TD(lambda=0.95) on pre-state, 5x4 Adam(0.9, 0.999) steps (global_norm=1.0),
    pre-norm BF16 cast ONCE before epochs, post-critic cnorm EMA (0.99/0.01) on post-transition cobs
  - SuperMimic 1s-bin adaptive reset sampling (50% uni_bins, 40% hard, 10% past) + FIFO replay pool
  - Acceleration modes: --mode {eager, compiled, graph, graph_multistream}
    * Unique-frame encoder hoisting (z_all = actor.encode(all_goal_ref) once/iter when F < 2*H*W)
    * Frozen-weight decoder/critic during 64-step BPTT rollout (skips dW GEMMs -> 50% less decoder bwd)
    * 4 static-shape CUDA graphs (collect, rollout_bwd, pods on Stream A, critic on Stream B concurrently!)
    * CUDA Event stage profiler (--profile-iters)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .bones_motion import BonesMotionLibGPU, ScalableSuperMimicBinSampler
from .env import (
    EnvConfig,
    EnvState,
    G1TrackingEnv,
    ReplayPool,
    SuperMimicBinSampler,
    q_inv,
    q_rot,
    q_yaw,
    safe_finite,
    select_reset_state,
    xyzw_to_wxyz,
)
from .eval import evaluate_nominal_40clips, export_jax_pkl
from .fast_mlp import (
    CRITIC_IN_PAD,
    DEC_IN_PAD,
    ENC_IN_PAD,
    H_ANC_PAD,
    FastBF16Actor,
    FastBF16Critic,
)
from .graphs import (
    CapturedGraph,
    StageProfiler,
    compose_snapshots,
    snapshot_optimizer,
    snapshot_tensors,
)
from .motion import (
    BM_BODIES,
    CRITIC_DIM,
    DEFAULT_BAKED_MODEL,
    DEFAULT_CACHE_DIR,
    G1_NQ,
    G1_NU,
    GOAL_DIM,
    GOAL_REF_DIM,
    HIST_DIM,
    MAX_REWARD,
    PROPRIO_DIM,
    TERMS,
    TORSO_LINK_ID,
    G1RobotConst,
    MotionLibGPU,
)
from .nets import (
    ACTOR_HIDDEN,
    ACTOR_LATENT,
    CRITIC_HIDDEN,
    PrecisionConfig,
    PrivilegedCritic,
    SuperMimicActor,
    alloc_persistent_grads,
    clip_grads_dual_,
    clip_grads_norm_,
    set_requires_grad,
    td_lambda_scan,
    warmup_cosine_lr_scale,
)

LOG_TERMS: tuple[str, ...] = (*TERMS, "term_pen")


def _parse_float_list(vals: list[str] | tuple[str, ...] | None) -> tuple[float, ...]:
    if not vals:
        return ()
    out: list[float] = []
    for item in vals:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(float(tok))
    return tuple(out)


def _fmt_wall_tag(sec: float, is_mins: bool = False) -> str:
    if is_mins:
        m = sec / 60.0
        if abs(m - round(m)) < 1e-6:
            return f"wall_{int(round(m))}m"
        return f"wall_{m:g}m"
    return f"wall_{int(round(sec))}s"


@dataclass
class TrainConfig:
    # Paths & clips
    out: str = "runs/nablamimic_pt"
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    model_path: str = str(DEFAULT_BAKED_MODEL)
    clips: tuple[str, ...] = ("all",)
    bones_pt: str | None = None
    resume: str | None = None
    export_jax_pkl: bool = False

    # Simulation & env
    dt: float = 0.005
    substeps: int = 4
    solver_iterations: int = 10
    solver_tol: float = 1e-4
    num_envs: int = 4096
    collect_envs: int = 0
    horizon: int = 64
    max_episode_steps: int = 500
    residual_action: bool = True
    action_rate_space: str = "setpoint"
    term_penalty: tuple[float, float, float] | None = (2.0, 0.08, 0.10)
    mask_after_done: bool = False
    v_bound: bool = False
    clip_end_boot: str = "next"          # "next" | "pre"

    # Replay & collector
    replay_steps: int = 400
    utd: float = 0.4
    collect_noise: float = 0.1
    reset_sampling: str = "supermimic"
    uniform_over: str = "bins"

    # Training schedule & RL
    seed: int = 0
    iters: int = 1000
    hours: float | None = None
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 2e-4
    lr_warmup_steps: int = 100
    lr_decay_steps: int = 16000
    lr_decay_to: float = 0.1

    # Actor & PODS
    actor_hidden: tuple[int, ...] = ACTOR_HIDDEN
    actor_latent: int = ACTOR_LATENT
    act_noise: float = 0.05
    act_cot_clip: float | None = 3.0
    at_steps: int = 8
    at_k: int = 1
    at_delta: float = 0.03
    at_delta_floor: float = 0.3
    at_lr: float = 6e-4
    at_batch: int = 16384
    actor_ema: float = 0.999
    actor_ema_warmup: bool = True

    # Critic
    critic_hidden: tuple[int, ...] = CRITIC_HIDDEN
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_pre_state: bool = True

    # Execution & acceleration
    device: str = "cuda:0"
    precision: str = "bf16"              # "fp32" | "tf32" | "bf16"
    mode: str = "graph_multistream"      # "eager" | "compiled" | "graph" | "graph_multistream"
    task_backend: str = "cuda"           # "cuda" | "pytorch"
    unique_hoist: bool | None = None     # None = auto
    hoist_chunk: int = 65536
    fast_path: bool | None = None        # None = auto (True for bf16 + cuda + graph* + at_k==1)
    compile_autotune: bool | None = None # None = auto (True when fast_path is active)
    overlap_enc: bool | None = None      # None = auto (True when fast_path & not unique_hoist)
    overlap_critic: bool | None = None   # None = auto (True when fast_path & graph_multistream)
    triton_critic_gather: bool = True

    # Logging, eval, profiling
    log_every: int = 10
    ckpt_every: int = 250
    eval_every: int = 0
    profile_iters: int = 0
    max_wall_s: float | None = None
    max_wall_mins: float | None = None
    ckpt_wall_s: tuple[float, ...] = ()
    ckpt_wall_mins: tuple[float, ...] = ()


class NablaMimicTrainer:
    """Full-Graph NablaMimic v0.2.0 Trainer supporting eager, compiled, graph, and graph_multistream."""

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        lib: MotionLibGPU | None = None,
        const: G1RobotConst | None = None,
    ):
        assert cfg.mode in ("eager", "compiled", "graph", "graph_multistream"), cfg.mode
        assert cfg.precision in ("fp32", "tf32", "bf16"), cfg.precision
        assert cfg.at_steps >= 1, "PODS mode requires at_steps >= 1"

        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.prec = PrecisionConfig(cfg.precision)
        self.prec.configure_cuda()

        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        np.random.seed(cfg.seed)

        self.W = int(cfg.num_envs)
        self.nc = int(cfg.collect_envs) if cfg.collect_envs > 0 else self.W
        self.H = int(cfg.horizon)
        self.use_replay = cfg.replay_steps > 0

        self.const = const if const is not None else G1RobotConst(self.device, model_path=cfg.model_path)
        if lib is not None:
            self.lib: MotionLibGPU | BonesMotionLibGPU = lib
        elif cfg.bones_pt is not None:
            self.lib = BonesMotionLibGPU(
                cfg.bones_pt, device=self.device, q0_np=self.const.q0_np, model_path=cfg.model_path
            )
        else:
            self.lib = MotionLibGPU(cfg.cache_dir, cfg.clips, device=self.device, q0_np=self.const.q0_np)
        self.is_bones = bool(getattr(self.lib, "is_bones", False))
        assert cfg.clip_end_boot in ("next", "pre"), cfg.clip_end_boot
        self.clip_end_pre = (cfg.clip_end_boot == "pre")
        self._ref_qpos_tbl = self.lib.ref if self.is_bones else self.lib.qpos_xyzw
        self._goal_feat_tbl = self.lib.ref if self.is_bones else self.lib.goal_feat
        self._goal_feat_bf16_tbl = self.lib.ref if self.is_bones else self.lib.goal_feat_bf16
        self.compile_s = 0.0

        env_cfg = EnvConfig(
            dt=cfg.dt,
            substeps=cfg.substeps,
            solver_iterations=cfg.solver_iterations,
            solver_tol=cfg.solver_tol,
            dr=True,
            obs_noise=True,
            reset_noise=True,
            term_penalty=cfg.term_penalty,
            residual_action=cfg.residual_action,
            action_rate_space=cfg.action_rate_space,
            max_episode_steps=cfg.max_episode_steps,
            task_backend=cfg.task_backend,
        )
        self.env = G1TrackingEnv(
            self.lib, self.const, self.W, env_cfg, max_horizon=self.H, model_path=cfg.model_path
        )
        self.collect_env = (
            self.env
            if (not self.use_replay or self.nc == self.W)
            else G1TrackingEnv(
                self.lib, self.const, self.nc, env_cfg, max_horizon=0, model_path=cfg.model_path
            )
        )

        # Resolve hardware-roofline fast path (BF16 + CUDA task engine + at_k==1)
        can_fast = (
            cfg.precision == "bf16"
            and self.env.backend == "cuda"
            and self.env._task_engine is not None
            and int(cfg.at_k) == 1
        )
        if cfg.fast_path is None:
            self.fast_path = can_fast and (cfg.mode in ("graph", "graph_multistream"))
        else:
            self.fast_path = bool(cfg.fast_path) and can_fast

        # Unique-frame encoder hoisting:
        #   - On fast_path, overlapped on-the-fly encode hides ~73% of H*W rows behind physics,
        #     so unique_hoist only wins for small motion libs (n_frames < H*W // 2).
        #   - On legacy/eager paths, unique_hoist wins whenever n_frames < 2 * H * W.
        if cfg.unique_hoist is None:
            if self.fast_path:
                self.unique_hoist = self.lib.n_frames < (self.H * self.W // 2)
            else:
                self.unique_hoist = self.lib.n_frames < (2 * self.H * self.W)
        else:
            self.unique_hoist = bool(cfg.unique_hoist)

        self.compile_autotune = (
            self.fast_path if cfg.compile_autotune is None else bool(cfg.compile_autotune)
        )
        self.overlap_enc = (
            (self.fast_path and not self.unique_hoist)
            if cfg.overlap_enc is None
            else (bool(cfg.overlap_enc) and self.fast_path and not self.unique_hoist)
        )
        self.overlap_critic = (
            (self.fast_path and cfg.mode == "graph_multistream")
            if cfg.overlap_critic is None
            else (bool(cfg.overlap_critic) and self.fast_path and cfg.mode == "graph_multistream")
        )

        # Networks (exact NablaMimic architecture & orthogonal init)
        self.actor = SuperMimicActor(hidden=cfg.actor_hidden, latent=cfg.actor_latent).to(self.device)
        self.actor_ema = copy.deepcopy(self.actor).eval() if cfg.actor_ema > 0.0 else None
        self.critic = PrivilegedCritic(critic_dim=CRITIC_DIM, hidden=cfg.critic_hidden).to(self.device)

        self.actor_params = list(self.actor.parameters())
        self.ema_params = list(self.actor_ema.parameters()) if self.actor_ema is not None else []
        self.critic_params = list(self.critic.parameters())

        # Optional torch.compile on NN blocks (with triton.cudagraphs=False so outer graphs never conflict)
        if cfg.mode == "compiled" and not self.fast_path:
            self.actor.compile_blocks(True)
            self.critic.compile_blocks(True)

        # Hardware-roofline padded BF16 shadow MLPs + FlatAdam packs
        if self.fast_path:
            self.fast_actor: FastBF16Actor | None = FastBF16Actor(
                self.actor, self.actor_ema, compile_autotune=self.compile_autotune
            )
            self.fast_critic: FastBF16Critic | None = FastBF16Critic(
                self.critic,
                compile_autotune=self.compile_autotune,
                use_triton_gather=cfg.triton_critic_gather,
            )
        else:
            self.fast_actor = None
            self.fast_critic = None

        # Preallocate persistent .grad buffers (required for CUDA Graph capture & _foreach_zero_)
        self.actor_grads = alloc_persistent_grads(self.actor_params)
        self.critic_grads = alloc_persistent_grads(self.critic_params)

        # Device-resident dynamic scalar schedules (mutated on host before replay via .fill_())
        self.lr_at_t = torch.tensor(cfg.at_lr, dtype=torch.float32, device=self.device)
        self.lr_c_t = torch.tensor(cfg.lr, dtype=torch.float32, device=self.device)
        self.delta_rad_t = torch.tensor(cfg.at_delta, dtype=torch.float32, device=self.device)
        self.ema_weight_t = torch.tensor(1.0 - cfg.actor_ema, dtype=torch.float32, device=self.device)
        self._ema_weights_list = [self.ema_weight_t] * len(self.ema_params)

        # Capturable fused Adam optimizers (exact betas: actor/PODS=(0.9,0.95), critic=(0.9,0.999))
        self.opt_at = torch.optim.Adam(
            self.actor_params,
            lr=self.lr_at_t,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=True,
            capturable=True,
        )
        self.opt_c = torch.optim.Adam(
            self.critic_params,
            lr=self.lr_c_t,
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=True,
            capturable=True,
        )

        # SuperMimic 1s-bin reset sampler & ReplayPool
        if self.is_bones:
            self.bin_sampler: Any = ScalableSuperMimicBinSampler(
                self.lib,  # type: ignore[arg-type]
                gamma=cfg.gamma,
                max_episode_steps=cfg.max_episode_steps,
                mode=cfg.reset_sampling,
                uniform_over=cfg.uniform_over,
            )
        else:
            self.bin_sampler = SuperMimicBinSampler(
                self.lib,  # type: ignore[arg-type]
                gamma=cfg.gamma,
                max_episode_steps=cfg.max_episode_steps,
                mode=cfg.reset_sampling,
                uniform_over=cfg.uniform_over,
            )
        self.g_max = self.bin_sampler.g_max
        self.v_bound_val = self.g_max if cfg.v_bound else None

        if self.use_replay:
            self.replay_pool = ReplayPool(cfg.replay_steps, self.nc, self.device)
            cframes = self.bin_sampler.sample_frames(self.nc)
            self.cstate = self.collect_env.sample_reset_batch(cframes, random_ep_age=True)
            self.replay_pool.init_from_state(self.cstate)
            self.rollout_state: EnvState | None = None
        else:
            self.replay_pool = None
            self.cstate = None
            rframes = self.bin_sampler.sample_frames(self.W)
            self.rollout_state = self.env.sample_reset_batch(rframes, random_ep_age=True)

        # Preallocated static-shape rollout / PODS / critic buffers (fixed addresses for CUDA graphs!)
        H, W = self.H, self.W
        dev = self.device
        buf_dt = self.prec.buf_dtype

        self.z_all = (
            torch.zeros((self.lib.n_frames, cfg.actor_latent), dtype=buf_dt, device=dev)
            if self.unique_hoist
            else None
        )
        self.delta = torch.zeros((H, W, G1_NU), dtype=torch.float32, device=dev, requires_grad=True)
        self.delta.grad = torch.zeros_like(self.delta)
        self.probe = torch.zeros((2,), dtype=torch.float32, device=dev, requires_grad=True)
        self.probe.grad = torch.zeros_like(self.probe)

        self.hist_buf = torch.empty((H, W, HIST_DIM), dtype=buf_dt, device=dev)
        self.api_buf = torch.empty((H, W, G1_NU), dtype=torch.float32, device=dev)

        if self.fast_path:
            # Compact buffers eliminate 1.2 GB of redundant goal_buf (360 MB) & cobs_pre_buf (865 MB)!
            self.goal_buf = None
            self.cobs_pre_buf = None
            self.anc6_buf = torch.empty((H, W, 6), dtype=torch.bfloat16, device=dev)
            self.frame_pre_seq_i32 = torch.empty((H, W), dtype=torch.int32, device=dev)
            self.frame_post_seq_i32 = torch.empty((H, W), dtype=torch.int32, device=dev)
            self.term_seq_u8 = torch.empty((H, W), dtype=torch.uint8, device=dev)
            self.done_seq_u8 = torch.empty((H, W), dtype=torch.uint8, device=dev)
            self.cobs_dyn_init_buf = torch.empty((W, 139), dtype=torch.float32, device=dev)
            self.cobs_dyn_rst_buf = torch.empty((W, 139), dtype=torch.float32, device=dev)
            self.cobs_dyn_post_buf = torch.empty((H, W, 139), dtype=torch.float32, device=dev)
            self._bm_terms_sum_raw = torch.zeros((9,), dtype=torch.float32, device=dev)
            self._bm_to_log_idx = torch.tensor([2, 3, 4, 5, 0, 1, 6, 7, 8], dtype=torch.long, device=dev)
            self._ro_gref_pad = torch.empty((W, ENC_IN_PAD), dtype=torch.bfloat16, device=dev)
            self._z_cont_next_buf = torch.empty((W, cfg.actor_latent), dtype=torch.bfloat16, device=dev)
            self._x_rst_pad = torch.empty((W, CRITIC_IN_PAD), dtype=torch.bfloat16, device=dev)
            self._x_init_pad = torch.empty((W, CRITIC_IN_PAD), dtype=torch.bfloat16, device=dev) if self.clip_end_pre else None
            self.cend_seq_u8 = torch.empty((H, W), dtype=torch.uint8, device=dev) if self.clip_end_pre else None
            if self.is_bones:
                n_bm = len(BM_BODIES)
                self._bones_step_qpos = torch.empty((H, 2 * W, G1_NQ), dtype=torch.float32, device=dev)
                self._bones_step_bpos = torch.empty((H, W, n_bm, 3), dtype=torch.float32, device=dev)
                self._bones_step_bquat = torch.empty((H, W, n_bm, 4), dtype=torch.float32, device=dev)
                self._bones_step_blin = torch.empty((H, W, n_bm, 3), dtype=torch.float32, device=dev)
                self._bones_step_bang = torch.empty((H, W, n_bm, 3), dtype=torch.float32, device=dev)
                self._bones_idx_cur = torch.arange(W, dtype=torch.int32, device=dev)
                self._bones_idx_prev = torch.arange(W, 2 * W, dtype=torch.int32, device=dev)
            else:
                self._bones_step_qpos = None
                self._bones_step_bpos = None
                self._bones_step_bquat = None
                self._bones_step_blin = None
                self._bones_step_bang = None
                self._bones_idx_cur = None
                self._bones_idx_prev = None
            self._act_g_work = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
            self._grad_seed = torch.zeros((1,), dtype=torch.float32, device=dev, requires_grad=True)
            self._col_gref_pad = torch.empty((self.nc, ENC_IN_PAD), dtype=torch.bfloat16, device=dev)
            self._col_frame_i32 = torch.empty((self.nc,), dtype=torch.int32, device=dev)
            self._col_done_f32 = torch.empty((self.nc,), dtype=torch.float32, device=dev)
            # Persistent PODS & Critic workspaces (zero dynamic allocations!)
            bs_at = min(int(cfg.at_batch), H * W)
            self._pods_g_work = torch.empty((H, W, G1_NU), dtype=torch.float32, device=dev)
            self._pods_ss_cnt = torch.zeros((2,), dtype=torch.float32, device=dev)
            self._pods_a_tgt = torch.empty((H, W, G1_NU), dtype=torch.float32, device=dev)
            self._pods_live_f32 = torch.empty((H * W,), dtype=torch.float32, device=dev)
            self._pods_gref_mb = torch.empty((bs_at, ENC_IN_PAD), dtype=torch.bfloat16, device=dev)
            self._pods_dec_in_mb = torch.empty((bs_at, DEC_IN_PAD), dtype=torch.bfloat16, device=dev)
            self._pods_y_mb = torch.empty((bs_at, G1_NU), dtype=torch.float32, device=dev)
            self._pods_w_mb = torch.empty((bs_at,), dtype=torch.float32, device=dev)
            self._pods_loss_acc = torch.zeros((1,), dtype=torch.float32, device=dev)
            self._crit_xnorm_all = torch.empty((H * W, CRITIC_IN_PAD), dtype=torch.bfloat16, device=dev)
            self._crit_loss_acc = torch.zeros((1,), dtype=torch.float32, device=dev)
            self._enc_stream = torch.cuda.Stream(dev) if self.overlap_enc else None
            self._ev_enc_fork = torch.cuda.Event() if self.overlap_enc else None
            self._ev_enc_join = torch.cuda.Event() if self.overlap_enc else None
            self._ev_crit_fork = torch.cuda.Event() if self.overlap_critic else None
        else:
            self.goal_buf = torch.empty((H, W, GOAL_DIM), dtype=buf_dt, device=dev)
            self.cobs_pre_buf = torch.empty((H, W, CRITIC_DIM), dtype=torch.float32, device=dev)
            self.anc6_buf = None
            self.frame_pre_seq_i32 = None
            self.frame_post_seq_i32 = None
            self.term_seq_u8 = None
            self.done_seq_u8 = None
            self._enc_stream = None
            self._ev_enc_fork = None
            self._ev_enc_join = None

        self.r_seq = torch.empty((H, W), dtype=torch.float32, device=dev)
        self.term_seq = torch.empty((H, W), dtype=torch.bool, device=dev)
        self.done_seq = torch.empty((H, W), dtype=torch.bool, device=dev)
        self.v2_seq = torch.empty((H, W), dtype=torch.float32, device=dev)
        self.frame_post_seq = torch.empty((H, W), dtype=torch.int64, device=dev)
        self.td_tgt_buf = torch.empty((H, W), dtype=torch.float32, device=dev)

        # Streaming post-transition cobs moments & reward term sums (saves 865 MB VRAM!)
        self.cobs_post_sum = torch.zeros((CRITIC_DIM,), dtype=torch.float32, device=dev)
        self.cobs_post_sq_sum = torch.zeros((CRITIC_DIM,), dtype=torch.float32, device=dev)
        self.terms_sum = torch.zeros((len(LOG_TERMS),), dtype=torch.float32, device=dev)

        # Optional multi-window PODS ring buffer when at_k > 1
        self.at_k = int(cfg.at_k)
        if self.at_k > 1:
            K = self.at_k
            self.at_ring_hist = torch.empty((K, H, W, HIST_DIM), dtype=buf_dt, device=dev)
            self.at_ring_goal = torch.empty((K, H, W, GOAL_DIM), dtype=buf_dt, device=dev)
            self.at_ring_tgt = torch.empty((K, H, W, G1_NU), dtype=torch.float32, device=dev)
            self.at_ring_w = torch.empty((K, H, W), dtype=torch.float32, device=dev)
            self.at_ring_slot = torch.zeros((1,), dtype=torch.int64, device=dev)
            self.at_ring_fill = torch.zeros((), dtype=torch.int64, device=dev)
        else:
            self.at_ring_hist = None

        # Preallocated static index helpers
        self._w_arange = torch.arange(W, dtype=torch.long, device=dev)
        self._t_off_h1 = torch.arange(H + 1, dtype=torch.long, device=dev)

        # Zero-sync device telemetry buffers (flushed once every log_every iters!)
        self.actor_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.in_graph_clip_t = torch.zeros((2,), dtype=torch.float32, device=dev)
        self.at_clip_t = torch.zeros((4,), dtype=torch.float32, device=dev)
        self.at_mse_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.critic_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.critic_fit_t = torch.zeros((4,), dtype=torch.float32, device=dev)
        self.rew_mean_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.term_rate_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.col_term_acc_t = torch.zeros((), dtype=torch.float32, device=dev)
        self.col_steps_acc_t = torch.zeros((), dtype=torch.float32, device=dev)

        # Multi-stream execution handles (Stream A: PODS, Stream B: Critic)
        self.multistream = cfg.mode == "graph_multistream"
        self.use_graphs = cfg.mode in ("graph", "graph_multistream")
        self.pods_stream = torch.cuda.Stream(dev) if self.multistream else None
        self.critic_stream = torch.cuda.Stream(dev) if self.multistream else None
        self.ev_rollout_done = torch.cuda.Event() if self.multistream else None
        self.ev_pods_done = torch.cuda.Event() if self.multistream else None
        self.ev_critic_done = torch.cuda.Event() if self.multistream else None

        # Captured graphs (populated lazily on first step via capture_all_graphs())
        self.hoist_enc_graph: CapturedGraph | None = None
        self.collect_graph: CapturedGraph | None = None
        self.rollout_bwd_graph: CapturedGraph | None = None
        self.pods_graph: CapturedGraph | None = None
        self.critic_graph: CapturedGraph | None = None
        self._graphs_captured = False

        # Counters
        self.iter = 0
        self.n_ema = 0
        self.env_steps = 0
        self.wall0 = 0.0
        self.col_acc = 0.0
        self.profiler = StageProfiler(enabled=cfg.profile_iters > 0)

        # Optional resume
        if cfg.resume is not None:
            self.load_checkpoint(cfg.resume)

    # ------------------------------------------------------------------ Fast Path Helpers (BF16 + CUDA + Roofline)
    @torch.no_grad()
    def _root_err(self, q: torch.Tensor, v: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        qy_inv = q_inv(q_yaw(xyzw_to_wxyz(q[:, 3:7])))
        ref_z = self.lib.ref[frame.long(), 2:3].float() if self.is_bones else self.lib.qpos_xyzw[frame, 2:3]
        return torch.cat([
            q[:, 2:3] - ref_z,
            q_rot(qy_inv, v[:, :3]),
        ], dim=-1)

    @torch.no_grad()
    def _collect_fast(self) -> None:
        assert self.cstate is not None and self.replay_pool is not None and self.fast_actor is not None
        eng = self.collect_env._task_engine
        assert eng is not None
        cs = self.cstate
        nc = self.nc
        dev = self.device

        kin = self.collect_env.kin_fwd(cs.q, cs.v, cs.xi_com)
        anc_rel = self.collect_env.anchor_rel(
            kin.xpos[:, TORSO_LINK_ID], kin.xquat_wxyz[:, TORSO_LINK_ID], cs.frame
        )
        anc_noise = (torch.rand((nc, 6), device=dev) * 2.0 - 1.0) * self.const.anchor_noise_lim
        f_i32 = cs.frame.to(torch.int32)

        if self.unique_hoist:
            assert self.z_all is not None
            z_c = self.z_all[cs.frame]
        else:
            eng.gather_goal_ref_bf16(f_i32, self.lib.last_i32, self._goal_feat_bf16_tbl, self._col_gref_pad)
            z_c = self.fast_actor.encode_nograd(self._col_gref_pad)

        dec_in = eng.pack_dec_in_bf16_diff(z_c, cs.hist, anc_rel, anc_noise, None, None, out_dim=DEC_IN_PAD)
        a_c = self.fast_actor.decode_nograd_f32(dec_in)
        if self.cfg.collect_noise > 0.0:
            a_c = a_c + self.cfg.collect_noise * torch.randn_like(a_c)

        ctrl, f_next_i32 = eng.ctrl_of_indexed_diff(a_c, f_i32, self.lib.last_i32, self._ref_qpos_tbl)
        # Overlap sample_reset_batch on _enc_stream concurrently with k_g1_forward (step_notape)!
        if self._enc_stream is not None and self._ev_enc_fork is not None and self._ev_enc_join is not None:
            cur_s = torch.cuda.current_stream(dev)
            self._ev_enc_fork.record(cur_s)
            self._enc_stream.wait_event(self._ev_enc_fork)
            with torch.cuda.stream(self._enc_stream):
                rst_frames = self.bin_sampler.sample_frames(nc)
                rst = self.collect_env.sample_reset_batch(rst_frames, random_ep_age=False)
            self._ev_enc_join.record(self._enc_stream)
            q2, v2, ws2 = self.collect_env.step_notape(
                cs.q, cs.v, cs.ws, ctrl, cs.xi_fric, cs.xi_com, with_kin=False
            )
            f_next = f_next_i32.to(torch.int64)
            term = self.collect_env.terminated_fast(q2, v2, f_next)
            p2 = self.collect_env.proprio(q2, v2, cs.xi_enc, a_c)
            cur_s.wait_event(self._ev_enc_join)
        else:
            q2, v2, ws2 = self.collect_env.step_notape(
                cs.q, cs.v, cs.ws, ctrl, cs.xi_fric, cs.xi_com, with_kin=False
            )
            f_next = f_next_i32.to(torch.int64)
            term = self.collect_env.terminated_fast(q2, v2, f_next)
            p2 = self.collect_env.proprio(q2, v2, cs.xi_enc, a_c)
            rst_frames = self.bin_sampler.sample_frames(nc)
            rst = self.collect_env.sample_reset_batch(rst_frames, random_ep_age=False)
        eng.post_step_reset(
            max_ep=self.cfg.max_episode_steps,
            enable_noise=True,
            seed=self.cfg.seed + 7919,
            ref_last=self.lib.last_i32,
            terminated=term.to(torch.float32),
            frame_in=f_i32,
            ep_in=cs.ep,
            q_step=q2,
            v_step=v2,
            ws_step=ws2,
            action=a_c,
            proprio=p2,
            hist_in=cs.hist,
            friction_cur=cs.xi_fric,
            enc_bias_cur=cs.xi_enc,
            com_cur=cs.xi_com,
            rst_q=rst.q,
            rst_v=rst.v,
            rst_frame=rst.frame.to(torch.int32),
            rst_ep=rst.ep,
            rst_prev_a=rst.prev_a,
            rst_hist=rst.hist,
            rst_friction=rst.xi_fric,
            rst_enc_bias=rst.xi_enc,
            rst_com=rst.xi_com,
            out_done=self._col_done_f32,
            out_q=cs.q,
            out_v=cs.v,
            out_ws=cs.ws,
            out_frame=self._col_frame_i32,
            out_ep=cs.ep,
            out_prev_a=cs.prev_a,
            out_hist=cs.hist,
            out_friction=cs.xi_fric,
            out_enc_bias=cs.xi_enc,
            out_com=cs.xi_com,
        )
        cs.frame.copy_(self._col_frame_i32)
        self.replay_pool.push_inplace(cs)
        self.col_term_acc_t.add_(term.to(torch.float32).mean())
        self.col_steps_acc_t.add_(1.0)

    def _rollout_bwd_fast(self, *, profile_inner: bool = False) -> None:
        assert self.fast_actor is not None and self.fast_critic is not None
        eng = self.env._task_engine
        assert eng is not None
        assert self.anc6_buf is not None and self.frame_pre_seq_i32 is not None
        assert self.frame_post_seq_i32 is not None and self.term_seq_u8 is not None and self.done_seq_u8 is not None

        H, W = self.H, self.W
        dev = self.device
        lib = self.lib
        cfg = self.cfg

        with torch.no_grad():
            rst_frames = self.bin_sampler.sample_frames(W)
            rst = self.env.sample_reset_batch(rst_frames, random_ep_age=False)
            if self.use_replay:
                assert self.replay_pool is not None
                start = self.replay_pool.sample(W)
            else:
                assert self.rollout_state is not None
                start = self.rollout_state

            # Batch-generate all rollout noise tensors once (3 launches vs ~960 per-step launches!)
            anc_noise_all = (torch.rand((H, W, 6), device=dev) * 2.0 - 1.0) * self.const.anchor_noise_lim
            act_noise_all = (
                cfg.act_noise * torch.randn((H, W, G1_NU), device=dev) if cfg.act_noise > 0.0 else None
            )
            p_noise_all = (torch.rand((H, W, PROPRIO_DIM), device=dev) * 2.0 - 1.0) * self.const.proprio_noise_lim

            kin_init = self.env.kin_fwd(start.q, start.v, start.xi_com)
            kin_rst = self.env.kin_fwd(rst.q, rst.v, rst.xi_com)

            xi_fric, xi_enc, xi_com = start.xi_fric, start.xi_enc, start.xi_com
            xi_n = self.env.normalize_xi(xi_fric, xi_enc, xi_com)
            rst_xi_n = self.env.normalize_xi(rst.xi_fric, rst.xi_enc, rst.xi_com)

            anc_cur = self.env.anchor_rel(
                kin_init.xpos[:, TORSO_LINK_ID], kin_init.xquat_wxyz[:, TORSO_LINK_ID], start.frame
            )
            anc_rst = self.env.anchor_rel(
                kin_rst.xpos[:, TORSO_LINK_ID], kin_rst.xquat_wxyz[:, TORSO_LINK_ID], rst.frame
            )
            prop_init = self.env.proprio(start.q, start.v, xi_enc, start.prev_a)
            prop_rst = self.env.proprio(rst.q, rst.v, rst.xi_enc, rst.prev_a)
            rerr_init = self._root_err(start.q, start.v, start.frame)
            rerr_rst = self._root_err(rst.q, rst.v, rst.frame)

            # Save compact dynamic pre-state [prop(93), anc(9), rerr(4), xi_n(33)] = 139D
            self.cobs_dyn_init_buf[:, :93].copy_(prop_init)
            self.cobs_dyn_init_buf[:, 93:102].copy_(anc_cur)
            self.cobs_dyn_init_buf[:, 102:106].copy_(rerr_init)
            self.cobs_dyn_init_buf[:, 106:139].copy_(xi_n)
            self.cobs_dyn_rst_buf[:, :93].copy_(prop_rst)
            self.cobs_dyn_rst_buf[:, 93:102].copy_(anc_rst)
            self.cobs_dyn_rst_buf[:, 102:106].copy_(rerr_rst)
            self.cobs_dyn_rst_buf[:, 106:139].copy_(rst_xi_n)

            frame_i32 = start.frame.to(torch.int32)
            rst_frame_i32 = rst.frame.to(torch.int32)

            # Reset-bank critic value v_rst (and start-state v_init when --clip-end-boot pre)
            eng._launch_pack_cobs_norm_bf16_fwd(
                prop_rst, anc_rst, rerr_rst, rst_xi_n, rst_frame_i32,
                lib.last_i32, self._goal_feat_tbl, self.critic.cnorm_mean, self.critic.cnorm_var,
                self._x_rst_pad, None,
            )
            v_rst = self.fast_critic.eval_nograd(self._x_rst_pad)
            v_rst = torch.where(torch.isfinite(v_rst), v_rst, torch.zeros_like(v_rst))
            if self.v_bound_val is not None:
                v_rst = v_rst.clamp(-self.v_bound_val, self.v_bound_val)

            if self.clip_end_pre:
                assert self._x_init_pad is not None
                eng._launch_pack_cobs_norm_bf16_fwd(
                    prop_init, anc_cur, rerr_init, xi_n, frame_i32,
                    lib.last_i32, self._goal_feat_tbl, self.critic.cnorm_mean, self.critic.cnorm_var,
                    self._x_init_pad, None,
                )
                v_init = self.fast_critic.eval_nograd(self._x_init_pad)
            else:
                v_init = None

            # Exact initial fresh-state test on start (computed ONCE!)
            all_zero_a0 = (start.prev_a == 0.0).all(dim=-1)
            same_hist0 = (start.hist == start.hist[:, :1, :]).all(dim=(-2, -1))
            is_fresh_cur = ((start.ep == 0) | (all_zero_a0 & same_hist0)).to(torch.uint8)

            # Initial embeddings z_cur & z_rst0
            if self.unique_hoist:
                assert self.z_all is not None
                z_cur = self.z_all[start.frame]
                z_rst0 = self.z_all[rst.frame]
            else:
                eng.gather_goal_ref_bf16(frame_i32, lib.last_i32, self._goal_feat_bf16_tbl, self._ro_gref_pad)
                z_cur = self.fast_actor.encode_nograd(self._ro_gref_pad)
                eng.gather_goal_ref_bf16(rst_frame_i32, lib.last_i32, self._goal_feat_bf16_tbl, self._ro_gref_pad)
                z_rst0 = self.fast_actor.encode_nograd(self._ro_gref_pad)

            # BF16-native rollout history (cuts hist fwd/bwd/autograd-accum bandwidth in half!)
            hist_bf16 = start.hist.to(torch.bfloat16)
            rst_hist_bf16 = rst.hist.to(torch.bfloat16)

            self._bm_terms_sum_raw.zero_()

        assert self.delta.grad is not None and self.probe.grad is not None
        self.delta.grad.zero_()
        self.probe.grad.zero_()

        q, v, ws = start.q, start.v, start.ws
        ep, prev_a = start.ep, start.prev_a

        r_list: list[torch.Tensor] = []
        prop_list: list[torch.Tensor] = []
        anc_list: list[torch.Tensor] = []
        rerr_list: list[torch.Tensor] = []
        xin_list: list[torch.Tensor] = []

        prof = self.profiler if profile_inner else None
        overlap_enc = self.overlap_enc and self._enc_stream is not None
        use_tp = cfg.term_penalty is not None

        for t in range(H):
            with torch.no_grad():
                self.frame_pre_seq_i32[t].copy_(frame_i32)

            if prof is not None:
                nn_ctx = prof.stage("rollout_fwd_nn")
                nn_ctx.__enter__()
            else:
                nn_ctx = None

            a_pi_bf16 = self.fast_actor.pack_and_decode_rollout(
                z_cur, hist_bf16, anc_cur, anc_noise_all[t],
                self.hist_buf[t], self.anc6_buf[t], eng,
            )

            if nn_ctx is not None:
                nn_ctx.__exit__(None, None, None)

            a_exec, ctrl, f_next_i32 = eng.action_to_ctrl_diff(
                a_pi_bf16,
                None if act_noise_all is None else act_noise_all[t],
                None,
                frame_i32, lib.last_i32, self._ref_qpos_tbl,
                self.api_buf[t], self.delta.grad[t], self._act_g_work, self.probe.grad,
                kappa=cfg.act_cot_clip, grad_seed=self._grad_seed,
            )

            # Fork concurrent 24KB-SMEM co-resident BF16 TensorCore encoder on _enc_stream while FP32 physics runs!
            if overlap_enc and t < H - 1:
                assert self._enc_stream is not None and self._ev_enc_fork is not None and self._ev_enc_join is not None
                cur_s = torch.cuda.current_stream(dev)
                self._ev_enc_fork.record(cur_s)
                self._enc_stream.wait_event(self._ev_enc_fork)
                with torch.no_grad(), torch.cuda.stream(self._enc_stream):
                    eng.gather_goal_ref_bf16(f_next_i32, lib.last_i32, self._goal_feat_bf16_tbl, self._ro_gref_pad)
                    z_cont_next = self.fast_actor.encode_nograd(
                        self._ro_gref_pad, out=self._z_cont_next_buf, coex=True
                    )
                self._ev_enc_join.record(self._enc_stream)
            else:
                z_cont_next = None

            if prof is not None:
                phys_ctx = prof.stage("rollout_fwd_phys")
                phys_ctx.__enter__()
            else:
                phys_ctx = None

            if self.is_bones:
                assert (
                    self._bones_step_qpos is not None
                    and self._bones_step_bpos is not None
                    and self._bones_step_bquat is not None
                    and self._bones_step_blin is not None
                    and self._bones_step_bang is not None
                    and self._bones_idx_cur is not None
                    and self._bones_idx_prev is not None
                )
                eng.bones_materialize_ref(
                    lib.ref,
                    f_next_i32,
                    prev_frames_i32=frame_i32,
                    out_qpos_xyzw=self._bones_step_qpos[t],
                    out_body_pos=self._bones_step_bpos[t],
                    out_body_quat_wxyz=self._bones_step_bquat[t],
                    out_body_lin_vel=self._bones_step_blin[t],
                    out_body_ang_vel=self._bones_step_bang[t],
                )
                q2, v2, ws2, r_t, term_f, prop2, anc2, rerr2 = eng.step_kin_bm_indexed_diff(
                    q, v, ws, ctrl, a_exec, prev_a, xi_fric, xi_com, xi_enc,
                    self._bones_step_qpos[t], self._bones_step_bpos[t], self._bones_step_bquat[t],
                    self._bones_step_blin[t], self._bones_step_bang[t],
                    self._bones_idx_cur, self._bones_idx_prev, is_fresh_cur,
                    terms_sum_out=self._bm_terms_sum_raw,
                    slot=t,
                    with_term_penalty=use_tp,
                )
            else:
                q2, v2, ws2, r_t, term_f, prop2, anc2, rerr2 = eng.step_kin_bm_indexed_diff(
                    q, v, ws, ctrl, a_exec, prev_a, xi_fric, xi_com, xi_enc,
                    lib.qpos_xyzw, lib.body_pos, lib.body_quat_wxyz, lib.body_lin_vel, lib.body_ang_vel,
                    f_next_i32, frame_i32, is_fresh_cur,
                    terms_sum_out=self._bm_terms_sum_raw,
                    slot=t,
                    with_term_penalty=use_tp,
                )

            if phys_ctx is not None:
                phys_ctx.__exit__(None, None, None)

            r_list.append(r_t)
            prop_list.append(prop2)
            anc_list.append(anc2)
            rerr_list.append(rerr2)
            xin_list.append(xi_n)

            if overlap_enc and t < H - 1:
                assert self._ev_enc_join is not None
                torch.cuda.current_stream(dev).wait_event(self._ev_enc_join)
            elif t < H - 1:
                with torch.no_grad():
                    if self.unique_hoist:
                        assert self.z_all is not None
                        z_cont_next = self.z_all[f_next_i32.long()]
                    else:
                        eng.gather_goal_ref_bf16(f_next_i32, lib.last_i32, self._goal_feat_bf16_tbl, self._ro_gref_pad)
                        z_cont_next = self.fast_actor.encode_nograd(self._ro_gref_pad, out=self._z_cont_next_buf)

            (
                q, v, anc_cur, prev_a,
                ws, frame_i32, ep, xi_fric, xi_enc, xi_com, xi_n,
                z_next, is_fresh_cur,
            ) = eng.rollout_step_select_diff(
                q2, v2, anc2, a_exec, ws2, prop2, rerr2, term_f, frame_i32, ep,
                xi_fric, xi_enc, xi_com, xi_n,
                rst.q, rst.v, rst.ws, anc_rst, rst.prev_a, rst_frame_i32, rst.ep,
                rst.xi_fric, rst.xi_enc, rst.xi_com, rst_xi_n,
                z_cont_next, z_rst0 if z_cont_next is not None else None,
                lib.last_i32,
                self.term_seq_u8[t], self.done_seq_u8[t],
                self.frame_post_seq_i32[t], self.cobs_dyn_post_buf[t],
                cfg.max_episode_steps,
            )
            if t < H - 1:
                assert z_next is not None
                z_cur = z_next
                hist_bf16 = eng.hist_update_bf16_diff(hist_bf16, prop2, p_noise_all[t], rst_hist_bf16, self.done_seq_u8[t])
            elif not self.use_replay:
                hist_bf16 = eng.hist_update_bf16_diff(hist_bf16, prop2, p_noise_all[t], rst_hist_bf16, self.done_seq_u8[t])

        # Batched Critic forward over ALL H*W post-states in ONE high-occupancy TensorCore call!
        if prof is not None:
            nn_ctx2 = prof.stage("rollout_fwd_nn")
            nn_ctx2.__enter__()
        else:
            nn_ctx2 = None

        r_all = torch.stack(r_list, dim=0)
        prop_all = torch.cat(prop_list, dim=0)
        anc_all = torch.cat(anc_list, dim=0)
        rerr_all = torch.cat(rerr_list, dim=0)
        xin_all = torch.cat(xin_list, dim=0)

        do_overlap_crit = (
            self.overlap_critic
            and self.critic_stream is not None
            and self._ev_crit_fork is not None
            and self.ev_critic_done is not None
            and not profile_inner
        )
        if do_overlap_crit:
            r_in = r_all.detach().requires_grad_(True)
            prop_in = prop_all.detach().requires_grad_(True)
            anc_in = anc_all.detach().requires_grad_(True)
            rerr_in = rerr_all.detach().requires_grad_(True)
        else:
            r_in, prop_in, anc_in, rerr_in = r_all, prop_all, anc_all, rerr_all

        v2_all = self.fast_critic.pack_and_critic_rollout(
            prop_in, anc_in, rerr_in, xin_all,
            self.frame_post_seq_i32.view(-1), lib.last_i32, self._goal_feat_tbl,
            self.critic.cnorm_mean, self.critic.cnorm_var, eng,
            x_norm_scratch=self._crit_xnorm_all,
        ).view(H, W)

        if nn_ctx2 is not None:
            nn_ctx2.__exit__(None, None, None)

        if self.clip_end_pre:
            assert self.cend_seq_u8 is not None
            with torch.no_grad():
                self.cend_seq_u8.copy_(
                    (self.frame_post_seq_i32 >= lib.last_i32[self.frame_post_seq_i32.long()]).to(torch.uint8)
                )

        loss_obj = eng.rollout_objective_diff(
            r_in, v2_all, v_rst, self.term_seq_u8, self.done_seq_u8,
            self.r_seq, self.v2_seq,
            gamma=cfg.gamma, mask_after_done=cfg.mask_after_done, v_bound=self.v_bound_val,
            cend_seq_b=self.cend_seq_u8 if self.clip_end_pre else None,
            v_init=v_init,
            clip_end_pre=self.clip_end_pre,
        )

        if prof is not None:
            bwd_ctx = prof.stage("rollout_bwd")
            bwd_ctx.__enter__()
        else:
            bwd_ctx = None

        if do_overlap_crit:
            # Phase 1 (~1.0 ms): objective + critic_bwd (112-col dx) -> finishes ALL reads of critic/cnorm!
            loss_obj.backward()
            assert self.critic_stream is not None and self._ev_crit_fork is not None and self.ev_critic_done is not None
            cur_s = torch.cuda.current_stream(dev)
            self._ev_crit_fork.record(cur_s)
            self.critic_stream.wait_event(self._ev_crit_fork)
            # Fork ENTIRE Critic update (TD-lambda + 5x4 epochs + cnorm + bins) behind 64-step physics adjoint!!
            with torch.cuda.stream(self.critic_stream):
                self._critic_fast()
            self.ev_critic_done.record(self.critic_stream)
            # Phase 2: 64-step physics adjoint + decoder backward runs concurrently on main stream!
            assert r_in.grad is not None and prop_in.grad is not None and anc_in.grad is not None and rerr_in.grad is not None
            torch.autograd.backward(
                (r_all, prop_all, anc_all, rerr_all),
                (r_in.grad, prop_in.grad, anc_in.grad, rerr_in.grad),
            )
            cur_s.wait_event(self.ev_critic_done)
        else:
            loss_obj.backward()

        if bwd_ctx is not None:
            bwd_ctx.__exit__(None, None, None)

        with torch.no_grad():
            if not self.use_replay:
                assert self.rollout_state is not None
                self.rollout_state.copy_from_(
                    EnvState(
                        q=q.detach(), v=v.detach(), ws=ws.detach(), frame=frame_i32.to(torch.int64), ep=ep,
                        hist=hist_bf16.detach().float(), prev_a=prev_a.detach(),
                        xi_fric=xi_fric, xi_enc=xi_enc, xi_com=xi_com,
                    )
                )
            self.actor_loss_t.copy_(loss_obj.detach())
            self.in_graph_clip_t.copy_(self.probe.grad / float(H))
            self.rew_mean_t.copy_(self.r_seq.mean() / MAX_REWARD)
            self.term_rate_t.copy_(self.term_seq_u8.to(torch.float32).mean())
            self.terms_sum.copy_(self._bm_terms_sum_raw[self._bm_to_log_idx])

    def _pods_fast(self) -> None:
        assert self.fast_actor is not None and self.delta.grad is not None
        assert self.anc6_buf is not None and self.frame_pre_seq_i32 is not None
        eng = self.env._task_engine
        assert eng is not None

        H, W = self.H, self.W
        n_samples = H * W
        bs = min(int(self.cfg.at_batch), n_samples)
        dev = self.device

        eng.pods_prep_and_targets(
            self.delta.grad, self.api_buf, self.const.action_scale_sq, self.delta_rad_t,
            self._pods_g_work, self._pods_ss_cnt, self._pods_a_tgt,
            self._pods_live_f32, self.at_clip_t, kappa=self.cfg.act_cot_clip,
        )

        fpre_flat = self.frame_pre_seq_i32.view(n_samples)
        h_flat = self.hist_buf.view(n_samples, HIST_DIM)
        a6_flat = self.anc6_buf.view(n_samples, 6)
        atgt_flat = self._pods_a_tgt.view(n_samples, G1_NU)
        w_err = self.const.action_scale

        self._pods_loss_acc.zero_()
        for _ in range(self.cfg.at_steps):
            idx_i32 = torch.randint(0, n_samples, (bs,), dtype=torch.int32, device=dev)
            eng.pods_gather_batch_bf16(
                idx_i32, fpre_flat, self.lib.last_i32, self._goal_feat_bf16_tbl,
                h_flat, a6_flat, atgt_flat, self._pods_live_f32,
                self._pods_gref_mb, self._pods_dec_in_mb, self._pods_y_mb, self._pods_w_mb,
            )
            self.fast_actor.pods_fwd_bwd_step_(
                eng, self._pods_gref_mb, self._pods_dec_in_mb,
                self._pods_y_mb, self._pods_w_mb, w_err, self._pods_loss_acc, self.lr_at_t,
            )

        with torch.no_grad():
            self.at_mse_t.copy_(self._pods_loss_acc.view(()) / float(self.cfg.at_steps))
            self.fast_actor.pack.step_ema_(eng, self.ema_weight_t)
            if self.unique_hoist:
                self.fast_actor.sync_to_master_()

    def _critic_fast(self) -> None:
        assert self.fast_critic is not None
        assert self.frame_pre_seq_i32 is not None and self.frame_post_seq_i32 is not None
        assert self.term_seq_u8 is not None and self.done_seq_u8 is not None
        eng = self.env._task_engine
        assert eng is not None

        H, W = self.H, self.W
        n_samples = H * W
        mb_size = n_samples // self.cfg.critic_minibatches
        dev = self.device

        with torch.no_grad():
            eng.td_lambda_scan(
                self.r_seq, self.term_seq_u8, self.done_seq_u8, self.v2_seq,
                self.cfg.gamma, self.cfg.lam, self.td_tgt_buf,
            )
            y_flat = self.td_tgt_buf.view(n_samples)
            eng.build_critic_xnorm_bf16(
                self.cobs_dyn_init_buf, self.cobs_dyn_rst_buf, self.cobs_dyn_post_buf,
                self.done_seq_u8, self.frame_pre_seq_i32, self.frame_post_seq_i32,
                self.lib.last_i32, self._goal_feat_tbl,
                self.critic.cnorm_mean, self.critic.cnorm_var,
                self._crit_xnorm_all, critic_pre_state=self.cfg.critic_pre_state,
            )
            vp_pre = self.fast_critic.eval_nograd(self._crit_xnorm_all)
            e_pre = vp_pre - y_flat
            mse_pre = (e_pre * e_pre).mean()
            ym = y_flat.mean()
            vy = ((y_flat - ym) ** 2).mean()
            ev_pre = 1.0 - mse_pre / (vy + 1e-12)

            self._crit_loss_acc.zero_()
            n_steps = self.cfg.critic_epochs * self.cfg.critic_minibatches
            for _ in range(self.cfg.critic_epochs):
                perm_i32 = torch.randperm(n_samples, dtype=torch.int32, device=dev)
                for m in range(self.cfg.critic_minibatches):
                    idx_i32 = perm_i32[m * mb_size : (m + 1) * mb_size]
                    yb = y_flat[idx_i32.long()]
                    self.fast_critic.critic_mb_step_(
                        eng, self._crit_xnorm_all, idx_i32, yb, self._crit_loss_acc, self.lr_c_t
                    )

            vp_post = self.fast_critic.eval_nograd(self._crit_xnorm_all)
            e_post = vp_post - y_flat
            mse_post = (e_post * e_post).mean()
            ev_post = 1.0 - mse_post / (vy + 1e-12)
            self.critic_loss_t.copy_(self._crit_loss_acc.view(()) / float(n_steps))
            self.critic_fit_t[0].copy_(mse_pre)
            self.critic_fit_t[1].copy_(mse_post)
            self.critic_fit_t[2].copy_(ev_pre)
            self.critic_fit_t[3].copy_(ev_post)

            # Post-critic cnorm EMA (0.99 / 0.01) directly from compact post dyn state!
            eng.update_cnorm_from_post(
                self.cobs_dyn_post_buf, self.frame_post_seq_i32, self.lib.last_i32,
                self._goal_feat_tbl, self.cobs_post_sum, self.cobs_post_sq_sum,
                self.critic.cnorm_mean, self.critic.cnorm_var,
            )

            # SuperMimic 1s-bin stats & device CDF update
            self.bin_sampler.update_inplace(
                self.frame_post_seq_i32,
                self.td_tgt_buf,
                r_seq=self.r_seq,
                term_seq=self.term_seq_u8.bool(),
            )

    # ------------------------------------------------------------------ Stage 0: Unique-Frame Encoder Hoist
    @torch.no_grad()
    def _hoist_enc_body(self) -> None:
        assert self.z_all is not None
        self.actor.encode_all_frames_into(
            self.lib,
            self.z_all,
            chunk_size=self.cfg.hoist_chunk,
            amp_dtype=self.prec.amp_dtype,
        )

    # ------------------------------------------------------------------ Stage 1: Collector Step
    @torch.no_grad()
    def _collect_body(self) -> None:
        assert self.cstate is not None and self.replay_pool is not None
        cs = self.cstate
        nc = self.nc
        dev = self.device

        kin = self.collect_env.kin_fwd(cs.q, cs.v, cs.xi_com)
        anc6 = self.collect_env.anchor_rel(
            kin.xpos[:, TORSO_LINK_ID], kin.xquat_wxyz[:, TORSO_LINK_ID], cs.frame
        )[:, 3:9]
        anc6 = anc6 + (torch.rand_like(anc6) * 2.0 - 1.0) * self.const.anchor_noise_lim
        hflat = cs.hist.reshape(nc, HIST_DIM)

        with self.prec.autocast():
            if self.unique_hoist:
                assert self.z_all is not None
                z_c = self.z_all[cs.frame]
                a_c = self.actor.decode(z_c, hflat, anc6).float()
            else:
                goal = torch.cat([self.lib.goal_ref(cs.frame), anc6], dim=-1)
                a_c = self.actor(hflat, goal).float()

        if self.cfg.collect_noise > 0.0:
            a_c = a_c + self.cfg.collect_noise * torch.randn_like(a_c)

        ctrl = self.collect_env.ctrl_of(a_c, cs.frame)
        q2, v2, ws2 = self.collect_env.step_notape(
            cs.q, cs.v, cs.ws, ctrl, cs.xi_fric, cs.xi_com, with_kin=False
        )
        f_last_cs = self.lib.frame_last(cs.frame) if self.is_bones else self.lib.last[cs.frame]
        f_next = torch.minimum(cs.frame + 1, f_last_cs)
        term = self.collect_env.terminated_fast(q2, v2, f_next)
        f_last_fn = self.lib.frame_last(f_next) if self.is_bones else self.lib.last[f_next]
        cend = f_next >= f_last_fn
        ep2 = cs.ep + 1
        done = term | cend | (ep2 >= self.cfg.max_episode_steps)

        p2 = self.collect_env.proprio(q2, v2, cs.xi_enc, a_c)
        p2 = p2 + (torch.rand_like(p2) * 2.0 - 1.0) * self.const.proprio_noise_lim
        hist2 = torch.cat([cs.hist[:, 1:, :], p2.unsqueeze(1)], dim=1)

        nxt = EnvState(
            q=q2, v=v2, ws=ws2, frame=f_next, ep=ep2, hist=hist2, prev_a=a_c,
            xi_fric=cs.xi_fric, xi_enc=cs.xi_enc, xi_com=cs.xi_com,
        )
        rst_frames = self.bin_sampler.sample_frames(nc)
        rst = self.collect_env.sample_reset_batch(rst_frames, random_ep_age=False)
        selected = select_reset_state(done, rst, nxt)
        cs.copy_from_(selected)

        self.replay_pool.push_inplace(cs)
        self.col_term_acc_t.add_(term.to(torch.float32).mean())
        self.col_steps_acc_t.add_(1.0)

    # ------------------------------------------------------------------ Stage 2: H-step BPTT Rollout + Backward
    def _rollout_bwd_body(self, *, profile_inner: bool = False) -> None:
        H, W = self.H, self.W
        dev = self.device
        buf_dt = self.prec.buf_dtype
        gamma = self.cfg.gamma

        # 1. Sample start states (from replay or continuing windows) + fresh reset bank
        with torch.no_grad():
            rst_frames = self.bin_sampler.sample_frames(W)
            rst = self.env.sample_reset_batch(rst_frames, random_ep_age=False)
            if self.use_replay:
                assert self.replay_pool is not None
                start = self.replay_pool.sample(W)
            else:
                assert self.rollout_state is not None
                start = self.rollout_state

            # Standard z_cont / z_rst hoisting when unique_hoist is OFF
            if not self.unique_hoist:
                last_st = self.lib.frame_last(start.frame) if self.is_bones else self.lib.last[start.frame]
                last_rs = self.lib.frame_last(rst.frame) if self.is_bones else self.lib.last[rst.frame]
                f_cont_seq = torch.minimum(
                    start.frame.unsqueeze(0) + self._t_off_h1.unsqueeze(1),
                    last_st.unsqueeze(0),
                )
                f_rst_seq = torch.minimum(
                    rst.frame.unsqueeze(0) + self._t_off_h1.unsqueeze(1),
                    last_rs.unsqueeze(0),
                )
                gref_cont_all = self.lib.goal_ref(f_cont_seq.reshape(-1)).reshape(H + 1, W, GOAL_REF_DIM)
                gref_rst_all = self.lib.goal_ref(f_rst_seq.reshape(-1)).reshape(H + 1, W, GOAL_REF_DIM)
                with self.prec.autocast():
                    z_cont = self.actor.encode(gref_cont_all[:H].reshape(H * W, GOAL_REF_DIM)).reshape(
                        H, W, self.cfg.actor_latent
                    )
                    z_rst = self.actor.encode(gref_rst_all[:H].reshape(H * W, GOAL_REF_DIM)).reshape(
                        H, W, self.cfg.actor_latent
                    )
                gref_cur = gref_cont_all[0]
                gref_rst = gref_rst_all[0]
            else:
                gref_cont_all = None
                gref_rst_all = None
                z_cont = None
                z_rst = None
                gref_cur = self.lib.goal_ref(start.frame)
                gref_rst = self.lib.goal_ref(rst.frame)

            kin_init = self.env.kin_fwd(start.q, start.v, start.xi_com)
            kin_rst = self.env.kin_fwd(rst.q, rst.v, rst.xi_com)

            xi_fric, xi_enc, xi_com = start.xi_fric, start.xi_enc, start.xi_com
            xi_n = self.env.normalize_xi(xi_fric, xi_enc, xi_com)
            rst_xi_n = self.env.normalize_xi(rst.xi_fric, rst.xi_enc, rst.xi_com)

            anc_cur = self.env.anchor_rel(
                kin_init.xpos[:, TORSO_LINK_ID], kin_init.xquat_wxyz[:, TORSO_LINK_ID], start.frame
            )
            anc_rst = self.env.anchor_rel(
                kin_rst.xpos[:, TORSO_LINK_ID], kin_rst.xquat_wxyz[:, TORSO_LINK_ID], rst.frame
            )
            prop_init = self.env.proprio(start.q, start.v, xi_enc, start.prev_a)
            prop_rst = self.env.proprio(rst.q, rst.v, rst.xi_enc, rst.prev_a)
            cobs_cur = self.env.critic_obs_from_parts(
                start.q, start.v, prop_init, anc_cur, gref_cur, start.frame, xi_n
            )
            cobs_rst = self.env.critic_obs_from_parts(
                rst.q, rst.v, prop_rst, anc_rst, gref_rst, rst.frame, rst_xi_n
            )
            with self.prec.autocast():
                v_rst = self.critic(cobs_rst).float()
            v_rst = torch.where(torch.isfinite(v_rst), v_rst, torch.zeros_like(v_rst))
            if self.v_bound_val is not None:
                v_rst = v_rst.clamp(-self.v_bound_val, self.v_bound_val)
            if self.clip_end_pre:
                with self.prec.autocast():
                    v_pre_cur = self.critic(cobs_cur).float()
            else:
                v_pre_cur = v_rst

            self.cobs_post_sum.zero_()
            self.cobs_post_sq_sum.zero_()
            self.terms_sum.zero_()

        # Zero persistent leaf gradients before unroll
        assert self.delta.grad is not None and self.probe.grad is not None
        self.delta.grad.zero_()
        self.probe.grad.zero_()

        q, v, ws = start.q, start.v, start.ws
        frame, ep, hist, prev_a = start.frame, start.ep, start.hist, start.prev_a
        used_rst = torch.zeros((W,), dtype=torch.bool, device=dev)
        rst_t = torch.zeros((W,), dtype=torch.long, device=dev)

        acc = torch.zeros((W,), dtype=torch.float32, device=dev)
        gam = torch.ones((W,), dtype=torch.float32, device=dev)
        total = torch.zeros((W,), dtype=torch.float32, device=dev)
        surv = torch.ones((W,), dtype=torch.float32, device=dev)

        v2_safe = v_rst
        done_t = torch.zeros((W,), dtype=torch.bool, device=dev)
        prof = self.profiler if profile_inner else None

        # 2. Unrolled H-step differentiable rollout
        for t in range(H):
            if prof is not None:
                nn_ctx = prof.stage("rollout_fwd_nn")
                nn_ctx.__enter__()
            else:
                nn_ctx = None

            anc_noise = (torch.rand((W, 6), device=dev) * 2.0 - 1.0) * self.const.anchor_noise_lim
            anc6_noisy = anc_cur[:, 3:9] + anc_noise
            hflat_t = hist.reshape(W, HIST_DIM)
            if self.unique_hoist:
                assert self.z_all is not None
                z_t = self.z_all[frame]
            else:
                assert z_cont is not None and z_rst is not None
                z_t = torch.where(used_rst.unsqueeze(-1), z_rst[rst_t, self._w_arange], z_cont[t])

            with self.prec.autocast():
                a_pi = self.actor.decode(z_t, hflat_t, anc6_noisy).float()

            if nn_ctx is not None:
                nn_ctx.__exit__(None, None, None)

            with torch.no_grad():
                self.hist_buf[t].copy_(hflat_t.detach().to(buf_dt))
                self.goal_buf[t, :, :GOAL_REF_DIM].copy_(gref_cur.to(buf_dt))
                self.goal_buf[t, :, GOAL_REF_DIM:].copy_(anc6_noisy.detach().to(buf_dt))
                self.api_buf[t].copy_(a_pi.detach())
                if self.cfg.critic_pre_state:
                    self.cobs_pre_buf[t].copy_(cobs_cur)

            # Exact train.py order: noise -> per-sample 3x median clip -> + delta[t] (unclipped dJ/da_t)
            a = a_pi
            if self.cfg.act_noise > 0.0:
                a = a + self.cfg.act_noise * torch.randn_like(a)
            if self.cfg.act_cot_clip is not None:
                a = self.env.clip_rows_to_median(a, self.cfg.act_cot_clip, self.probe)
            a_exec = a + self.delta[t]

            ctrl = self.env.ctrl_of(a_exec, frame)
            f_last_cur = self.lib.frame_last(frame) if self.is_bones else self.lib.last[frame]
            f_next = torch.minimum(frame + 1, f_last_cur)
            with torch.no_grad():
                if self.unique_hoist:
                    gref_next = self.lib.goal_ref(f_next)
                else:
                    assert gref_cont_all is not None and gref_rst_all is not None
                    gref_next = torch.where(
                        used_rst.unsqueeze(-1),
                        gref_rst_all[rst_t + 1, self._w_arange],
                        gref_cont_all[t + 1],
                    )

            if prof is not None:
                phys_ctx = prof.stage("rollout_fwd_phys")
                phys_ctx.__enter__()
            else:
                phys_ctx = None

            q2, v2, ws2, kin2 = self.env.step_kin_diff(q, v, ws, ctrl, xi_fric, xi_com, slot=t)
            r_t, terms_t, term_t, _, _, p2_clean, anc2, cobs2 = self.env.bm_obs_rew(
                q2, v2, kin2, a_exec, prev_a, frame, ep, hist, f_next, gref_next, xi_enc, xi_n,
                with_term_penalty=(self.cfg.term_penalty is not None),
                return_terms=True,
                need_dz_dg=False,
            )

            if phys_ctx is not None:
                phys_ctx.__exit__(None, None, None)

            if prof is not None:
                nn_ctx2 = prof.stage("rollout_fwd_nn")
                nn_ctx2.__enter__()
            else:
                nn_ctx2 = None

            # Differentiable critic bootstrap on post-transition state s2
            with self.prec.autocast():
                v2_raw = self.critic(cobs2).float()

            if nn_ctx2 is not None:
                nn_ctx2.__exit__(None, None, None)

            with torch.no_grad():
                f_last_fn = self.lib.frame_last(f_next) if self.is_bones else self.lib.last[f_next]
                cend_t = f_next >= f_last_fn
                ep2 = ep + 1
                done_t = term_t | cend_t | (ep2 >= self.cfg.max_episode_steps)

            v2_cand = torch.where(cend_t, v_pre_cur, v2_raw) if self.clip_end_pre else v2_raw
            r_safe = safe_finite(r_t)
            v2_safe = safe_finite(v2_cand)
            if self.v_bound_val is not None:
                v2_safe = v2_safe.clamp(-self.v_bound_val, self.v_bound_val)
            if self.clip_end_pre:
                v_pre_cur = torch.where(done_t, v_rst, v2_raw)

            acc = acc + gam * surv * r_safe
            gam = gam * gamma
            boot_val = acc + gam * surv * v2_safe * (~term_t).to(torch.float32)
            total = total + torch.where(done_t, boot_val, torch.zeros_like(total))
            if self.cfg.mask_after_done:
                surv = torch.where(done_t, torch.zeros_like(surv), surv)
            acc = torch.where(done_t, torch.zeros_like(acc), acc)
            gam = torch.where(done_t, torch.ones_like(gam), gam)

            with torch.no_grad():
                self.r_seq[t].copy_(r_safe.detach())
                self.term_seq[t].copy_(term_t)
                self.done_seq[t].copy_(done_t)
                self.v2_seq[t].copy_(v2_safe.detach())
                self.frame_post_seq[t].copy_(f_next)

                c2_det = cobs2.detach()
                if not self.cfg.critic_pre_state:
                    self.cobs_pre_buf[t].copy_(c2_det)
                self.cobs_post_sum.add_(c2_det.sum(dim=0))
                self.cobs_post_sq_sum.add_((c2_det * c2_det).sum(dim=0))
                for k_i, k_name in enumerate(LOG_TERMS):
                    if k_name in terms_t:
                        self.terms_sum[k_i].add_(terms_t[k_name].detach().mean())

                p_noise = (torch.rand((W, PROPRIO_DIM), device=dev) * 2.0 - 1.0) * self.const.proprio_noise_lim
                cobs_cur = torch.where(done_t.unsqueeze(-1), cobs_rst, c2_det)
                gref_cur = torch.where(done_t.unsqueeze(-1), gref_rst, gref_next)

            # Differentiable closed-loop history & branchless in-window reset
            hist = self.env.hist_update_diff(hist, p2_clean + p_noise, rst.hist, done_t)
            d1 = done_t
            d2 = done_t.unsqueeze(-1)
            q = torch.where(d2, rst.q, q2)
            v = torch.where(d2, rst.v, v2)
            ws = torch.where(d2, rst.ws, ws2)
            anc_cur = torch.where(d2, anc_rst, anc2)
            prev_a = torch.where(d2, rst.prev_a, a_exec)
            with torch.no_grad():
                frame = torch.where(d1, rst.frame, f_next)
                ep = torch.where(d1, rst.ep, ep2)
                xi_fric = torch.where(d1, rst.xi_fric, xi_fric)
                xi_enc = torch.where(d2, rst.xi_enc, xi_enc)
                xi_com = torch.where(d2, rst.xi_com, xi_com)
                xi_n = torch.where(d2, rst_xi_n, xi_n)
                if not self.unique_hoist:
                    rst_t = torch.where(d1, torch.zeros_like(rst_t), (rst_t + used_rst.long()).clamp(max=H - 1))
                    used_rst = used_rst | d1

        # Exact end-of-window bootstrap (matches train.py line 205 identically!)
        v_h = torch.where(done_t, v_rst, v2_safe)
        total = total + acc + gam * surv * v_h
        loss_obj = -total.mean()

        # 3. Reverse-mode analytical adjoint backward -> delta.grad = d(-J)/da_t
        if prof is not None:
            bwd_ctx = prof.stage("rollout_bwd")
            bwd_ctx.__enter__()
        else:
            bwd_ctx = None

        loss_obj.backward()

        if bwd_ctx is not None:
            bwd_ctx.__exit__(None, None, None)

        with torch.no_grad():
            if not self.use_replay:
                assert self.rollout_state is not None
                self.rollout_state.copy_from_(
                    EnvState(
                        q=q.detach(), v=v.detach(), ws=ws.detach(), frame=frame, ep=ep,
                        hist=hist.detach(), prev_a=prev_a.detach(),
                        xi_fric=xi_fric, xi_enc=xi_enc, xi_com=xi_com,
                    )
                )
            self.actor_loss_t.copy_(loss_obj.detach())
            self.in_graph_clip_t.copy_(self.probe.grad / float(H))
            self.rew_mean_t.copy_(self.r_seq.mean() / MAX_REWARD)
            self.term_rate_t.copy_(self.term_seq.to(torch.float32).mean())

    # ------------------------------------------------------------------ Stage 3 (Stream A): PODS + EMA
    def _pods_body(self) -> None:
        H, W = self.H, self.W
        dev = self.device
        assert self.delta.grad is not None

        with torch.no_grad():
            g = -self.delta.grad  # ascent direction dJ/da_t, shape (H, W, 29)
            g_clip, live, at_clip = self.env.median_clip_window(g, self.cfg.act_cot_clip)
            self.at_clip_t.copy_(at_clip)

            # RMS setpoint step eta (measured in joint-setpoint radians)
            ss = torch.where(live.unsqueeze(-1), g_clip * g_clip * self.const.action_scale_sq, 0.0).sum()
            cnt = live.sum().clamp_min(1).to(torch.float32) * float(G1_NU)
            eta = self.delta_rad_t * torch.rsqrt(ss / cnt + 1e-30)
            a_tgt = self.api_buf + eta * g_clip

            if self.at_k > 1:
                assert self.at_ring_hist is not None
                sl = self.at_ring_slot
                self.at_ring_hist.index_copy_(0, sl, self.hist_buf.unsqueeze(0))
                self.at_ring_goal.index_copy_(0, sl, self.goal_buf.unsqueeze(0))
                self.at_ring_tgt.index_copy_(0, sl, a_tgt.unsqueeze(0))
                self.at_ring_w.index_copy_(0, sl, live.to(torch.float32).unsqueeze(0))
                self.at_ring_slot.add_(1).remainder_(self.at_k)
                self.at_ring_fill.add_(1).clamp_(max=self.at_k)
                h_all = self.at_ring_hist.view(self.at_k * H * W, HIST_DIM)
                g_all = self.at_ring_goal.view(self.at_k * H * W, GOAL_DIM)
                y_all = self.at_ring_tgt.view(self.at_k * H * W, G1_NU)
                w_all = self.at_ring_w.view(self.at_k * H * W)
            else:
                h_all = self.hist_buf.view(H * W, HIST_DIM)
                g_all = self.goal_buf.view(H * W, GOAL_DIM)
                y_all = a_tgt.view(H * W, G1_NU)
                w_all = live.to(torch.float32).view(H * W)

        n_samples = H * W
        bs = min(int(self.cfg.at_batch), n_samples)
        w_err = self.const.action_scale
        at_mse_acc = torch.zeros((), dtype=torch.float32, device=dev)

        for _ in range(self.cfg.at_steps):
            if self.at_k > 1:
                u = torch.rand((bs,), dtype=torch.float64, device=dev)
                idx = torch.floor(u * (self.at_ring_fill.to(torch.float64) * float(n_samples))).to(torch.int64)
                idx = idx.clamp(0, self.at_k * n_samples - 1)
            else:
                idx = torch.randint(0, n_samples, (bs,), dtype=torch.long, device=dev)

            hb = h_all[idx]
            gb = g_all[idx]
            yb = y_all[idx]
            wb = w_all[idx]

            torch._foreach_zero_(self.actor_grads)
            with self.prec.autocast():
                pred = self.actor(hb, gb)
            err = (pred.float() - yb) * w_err
            at_loss = (wb * (err * err).mean(dim=-1)).sum() / wb.sum().clamp_min(1.0)
            at_loss.backward()
            clip_grads_dual_(self.actor_grads, max_norm=1.0, elem_clip=0.1)
            self.opt_at.step()
            at_mse_acc = at_mse_acc + at_loss.detach()

        with torch.no_grad():
            self.at_mse_t.copy_(at_mse_acc / float(self.cfg.at_steps))
            if self.ema_params:
                torch._foreach_lerp_(self.ema_params, self.actor_params, self._ema_weights_list)

    # ------------------------------------------------------------------ Stage 4 (Stream B): Critic + cnorm + bins
    def _critic_body(self) -> None:
        H, W = self.H, self.W
        dev = self.device
        n_samples = H * W
        mb_size = n_samples // self.cfg.critic_minibatches

        with torch.no_grad():
            td_tgt = td_lambda_scan(
                self.r_seq, self.term_seq, self.done_seq, self.v2_seq,
                self.cfg.gamma, self.cfg.lam, out=self.td_tgt_buf,
            )
            y_flat = td_tgt.reshape(n_samples)
            # Pre-normalize ONCE with CURRENT cnorm & cast ONCE to amp_dtype (before 5x4 epochs!)
            cobs_flat = self.cobs_pre_buf.reshape(n_samples, CRITIC_DIM)
            x_norm = self.critic.normalize(cobs_flat)
            if self.prec.amp_dtype is not None:
                x_norm = x_norm.to(self.prec.amp_dtype)

            # Pre-fit MSE & explained variance
            with self.prec.autocast():
                vp_pre = self.critic.forward_normalized(x_norm).float()
            e_pre = vp_pre - y_flat
            mse_pre = (e_pre * e_pre).mean()
            ym = y_flat.mean()
            vy = ((y_flat - ym) ** 2).mean()
            ev_pre = 1.0 - mse_pre / (vy + 1e-12)

        closs_acc = torch.zeros((), dtype=torch.float32, device=dev)
        n_steps = self.cfg.critic_epochs * self.cfg.critic_minibatches
        for _ in range(self.cfg.critic_epochs):
            perm = torch.randperm(n_samples, dtype=torch.long, device=dev)
            for m in range(self.cfg.critic_minibatches):
                idx = perm[m * mb_size : (m + 1) * mb_size]
                torch._foreach_zero_(self.critic_grads)
                with self.prec.autocast():
                    vp = self.critic.forward_normalized(x_norm[idx])
                vl = ((vp.float() - y_flat[idx]) ** 2).mean()
                vl.backward()
                clip_grads_norm_(self.critic_grads, max_norm=1.0)
                self.opt_c.step()
                closs_acc = closs_acc + vl.detach()

        with torch.no_grad():
            # Post-fit MSE & explained variance
            with self.prec.autocast():
                vp_post = self.critic.forward_normalized(x_norm).float()
            e_post = vp_post - y_flat
            mse_post = (e_post * e_post).mean()
            ev_post = 1.0 - mse_post / (vy + 1e-12)
            self.critic_loss_t.copy_(closs_acc / float(n_steps))
            self.critic_fit_t[0].copy_(mse_pre)
            self.critic_fit_t[1].copy_(mse_post)
            self.critic_fit_t[2].copy_(ev_pre)
            self.critic_fit_t[3].copy_(ev_post)

            # Post-critic cnorm EMA (0.99 / 0.01) on post-transition cobs moments!
            inv_n = 1.0 / float(n_samples)
            self.critic.update_cnorm_from_moments_(
                self.cobs_post_sum * inv_n,
                self.cobs_post_sq_sum * inv_n,
            )

            # SuperMimic 1s-bin stats & device CDF update over all H*W transitions
            self.bin_sampler.update_inplace(
                self.frame_post_seq,
                td_tgt,
                r_seq=self.r_seq,
                term_seq=self.term_seq,
            )

    # ------------------------------------------------------------------ Graph Capture
    def capture_graphs(self) -> float:
        """Capture all 4 (+1 optional hoist_enc) CUDA graphs cleanly with full state/RNG restore."""
        if not self.use_graphs or self._graphs_captured:
            return 0.0
        t0 = time.perf_counter()
        dev = self.device

        # Share ONE memory pool across sequential graphs (hoist_enc, collect, rollout_bwd, pods)
        # to reuse transient autograd workspaces (~8 GB VRAM savings!), while giving concurrent
        # critic_graph (Stream B) its own private pool so Stream A & B never contend on allocator!
        main_pool = torch.cuda.graph_pool_handle()
        critic_pool = torch.cuda.graph_pool_handle() if self.multistream else main_pool

        # 1. Hoist encoder graph (when unique_hoist=True)
        if self.unique_hoist:
            assert self.z_all is not None
            self.hoist_enc_graph = CapturedGraph(
                "hoist_enc",
                self._hoist_enc_body,
                device=dev,
                warmup_steps=2,
                pool=main_pool,
            )
            self.hoist_enc_graph.capture()
            # Populate z_all once so collect & rollout captures read valid features
            self.hoist_enc_graph.replay()
            torch.cuda.synchronize(dev)

        # 2. Collector graph (when use_replay=True)
        if self.use_replay:
            assert self.cstate is not None and self.replay_pool is not None

            def snap_collect():
                tensors = [
                    *self.cstate.tensors(),
                    *self.replay_pool.meta_tensors(),
                    self.col_term_acc_t,
                    self.col_steps_acc_t,
                ]
                # Guard slot 0 if replay_steps <= 4 (tiny unit tests)
                if self.cfg.replay_steps <= 4:
                    tensors.extend([
                        self.replay_pool.q, self.replay_pool.v, self.replay_pool.ws,
                        self.replay_pool.frame, self.replay_pool.ep, self.replay_pool.hist,
                        self.replay_pool.prev_a, self.replay_pool.xi_fric,
                        self.replay_pool.xi_enc, self.replay_pool.xi_com,
                    ])
                return snapshot_tensors(tensors)

            self.collect_graph = CapturedGraph(
                "collect",
                self._collect_fast if self.fast_path else self._collect_body,
                device=dev,
                warmup_steps=3,
                snapshot_fn=snap_collect,
                pool=main_pool,
            )
            self.collect_graph.capture()

        # 3. Rollout + backward graph (actor & critic weights FROZEN during capture -> ZERO dW GEMMs!)
        def _critic_state_tensors() -> list[torch.Tensor]:
            ts = [
                *self.critic_params,
                self.critic.cnorm_mean,
                self.critic.cnorm_var,
                *self.critic_grads,
                *self.bin_sampler.mutable_tensors(),
                self.critic_loss_t,
                self.critic_fit_t,
            ]
            if self.fast_path and self.fast_critic is not None:
                ts.extend(self.fast_critic.pack.mutable_tensors())
            return ts

        def snap_rollout():
            tensors = [self.delta.grad, self.probe.grad]
            if self.rollout_state is not None:
                tensors.extend(self.rollout_state.tensors())
            if self.overlap_critic:
                tensors.extend(_critic_state_tensors())
            return snapshot_tensors(tensors)

        set_requires_grad(self.actor, False)
        set_requires_grad(self.critic, False)
        try:
            self.rollout_bwd_graph = CapturedGraph(
                "rollout_bwd",
                self._rollout_bwd_fast if self.fast_path else self._rollout_bwd_body,
                device=dev,
                warmup_steps=3,
                snapshot_fn=snap_rollout,
                pool=main_pool,
            )
            self.rollout_bwd_graph.capture()
            # Populate static output buffers cleanly before capturing pods/critic, keeping iter 0 pristine!
            rng_save = torch.cuda.get_rng_state(dev)
            post_snap_ts = []
            if self.rollout_state is not None:
                post_snap_ts.extend(self.rollout_state.tensors())
            if self.overlap_critic:
                post_snap_ts.extend(_critic_state_tensors())
            rst_ro = snapshot_tensors(post_snap_ts) if post_snap_ts else None
            self.rollout_bwd_graph.replay()
            torch.cuda.synchronize(dev)
            if rst_ro is not None:
                rst_ro()
            torch.cuda.set_rng_state(rng_save, dev)
        finally:
            set_requires_grad(self.actor, True)
            set_requires_grad(self.critic, True)

        # 4. PODS graph (Stream A when concurrent with critic, else main stream)
        def snap_pods():
            tensors = [
                *self.actor_params,
                *self.ema_params,
                *self.actor_grads,
                self.at_clip_t,
                self.at_mse_t,
            ]
            if self.fast_path and self.fast_actor is not None:
                tensors.extend(self.fast_actor.pack.mutable_tensors())
                return snapshot_tensors(tensors)
            if self.at_k > 1:
                tensors.extend([self.at_ring_slot, self.at_ring_fill])
            return compose_snapshots(
                snapshot_tensors(tensors),
                snapshot_optimizer(self.opt_at, self.actor_params),
            )

        self.pods_graph = CapturedGraph(
            "pods",
            self._pods_fast if self.fast_path else self._pods_body,
            device=dev,
            stream=None if self.overlap_critic else self.pods_stream,
            warmup_steps=3,
            snapshot_fn=snap_pods,
            pool=main_pool,
        )
        self.pods_graph.capture()

        # 5. Critic + cnorm + SuperMimic bins graph (standalone unless overlapped inside rollout_bwd_graph!)
        if not self.overlap_critic:
            def snap_critic():
                tensors = _critic_state_tensors()
                if self.fast_path and self.fast_critic is not None:
                    return snapshot_tensors(tensors)
                return compose_snapshots(
                    snapshot_tensors(tensors),
                    snapshot_optimizer(self.opt_c, self.critic_params),
                )

            self.critic_graph = CapturedGraph(
                "critic",
                self._critic_fast if self.fast_path else self._critic_body,
                device=dev,
                stream=self.critic_stream,
                warmup_steps=3,
                snapshot_fn=snap_critic,
                pool=critic_pool,
            )
            self.critic_graph.capture()
        else:
            self.critic_graph = None

        self._graphs_captured = True
        return time.perf_counter() - t0

    # ------------------------------------------------------------------ Schedule Updates (Zero Sync)
    def _update_schedules(self, it: int) -> None:
        cfg = self.cfg
        # Exact midpoint of optimizer steps in iter `it` (matches optax warmup_cosine integral)
        per_at = cfg.at_steps
        per_c = cfg.critic_epochs * cfg.critic_minibatches
        s_at = float(it * per_at) + 0.5 * float(per_at - 1)
        s_c = float(it * per_c) + 0.5 * float(per_c - 1)

        lr_at = cfg.at_lr * warmup_cosine_lr_scale(
            s_at, cfg.lr_warmup_steps * per_at, cfg.lr_decay_steps * per_at, cfg.lr_decay_to
        )
        lr_c = cfg.lr * warmup_cosine_lr_scale(
            s_c, cfg.lr_warmup_steps * per_c, cfg.lr_decay_steps * per_c, cfg.lr_decay_to
        )
        self.lr_at_t.fill_(lr_at)
        self.lr_c_t.fill_(lr_c)

        # Cosine-annealed PODS RMS setpoint step DELTA (exact train.py lines 610-613: no warmup)
        if cfg.at_delta_floor < 1.0 and cfg.lr_decay_steps > 0:
            frac = min(float(it) / float(cfg.lr_decay_steps), 1.0)
            fl = cfg.at_delta_floor
            delta_rad = cfg.at_delta * (fl + (1.0 - fl) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        else:
            delta_rad = cfg.at_delta
        self.delta_rad_t.fill_(delta_rad)

        # Polyak EMA weight (1 - d)
        if cfg.actor_ema > 0.0:
            d = (
                min(cfg.actor_ema, (1.0 + self.n_ema) / (10.0 + self.n_ema))
                if cfg.actor_ema_warmup
                else cfg.actor_ema
            )
            self.ema_weight_t.fill_(1.0 - d)

    # ------------------------------------------------------------------ Single Training Step
    def step(self, *, profile: bool = False) -> None:
        """Execute one full NablaMimic v0.2.0 training iteration."""
        if self.use_graphs and not self._graphs_captured:
            self.capture_graphs()

        self._update_schedules(self.iter)
        n_coll = 0
        if self.use_replay:
            self.col_acc += 1.0 / self.cfg.utd
            n_coll = int(self.col_acc)
            self.col_acc -= n_coll

        prof = self.profiler if (profile and self.profiler.enabled) else None
        if prof is not None:
            prof.begin_iter()
            ev_tot0 = torch.cuda.Event(enable_timing=True)
            ev_tot1 = torch.cuda.Event(enable_timing=True)
            ev_tot0.record()
        else:
            ev_tot0 = ev_tot1 = None

        if self.use_graphs:
            # 1. Hoist unique-frame embeddings
            if self.hoist_enc_graph is not None:
                if prof is not None:
                    with prof.stage("hoist_enc"):
                        self.hoist_enc_graph.replay()
                else:
                    self.hoist_enc_graph.replay()

            # 2. Collector steps
            if self.collect_graph is not None and n_coll > 0:
                if prof is not None:
                    with prof.stage("collect"):
                        for _ in range(n_coll):
                            self.collect_graph.replay()
                else:
                    for _ in range(n_coll):
                        self.collect_graph.replay()

            # 3. Rollout + backward
            assert self.rollout_bwd_graph is not None
            if prof is not None:
                with prof.stage("rollout_bwd"):
                    self.rollout_bwd_graph.replay()
            else:
                self.rollout_bwd_graph.replay()

            # 4 & 5. PODS (solo when critic already overlapped inside rollout_bwd_graph, else concurrent/seq)
            assert self.pods_graph is not None
            if self.overlap_critic:
                if prof is not None:
                    with prof.stage("pods"):
                        self.pods_graph.replay()
                else:
                    self.pods_graph.replay()
            elif self.multistream:
                assert (
                    self.critic_graph is not None
                    and self.pods_stream is not None
                    and self.critic_stream is not None
                    and self.ev_rollout_done is not None
                    and self.ev_pods_done is not None
                    and self.ev_critic_done is not None
                )
                cur = torch.cuda.current_stream(self.device)
                self.ev_rollout_done.record(cur)
                self.pods_stream.wait_event(self.ev_rollout_done)
                self.critic_stream.wait_event(self.ev_rollout_done)

                if prof is not None:
                    with prof.stage("pods", stream=self.pods_stream):
                        self.pods_graph.replay()
                    with prof.stage("critic", stream=self.critic_stream):
                        self.critic_graph.replay()
                else:
                    self.pods_graph.replay()
                    self.critic_graph.replay()

                self.ev_pods_done.record(self.pods_stream)
                self.ev_critic_done.record(self.critic_stream)
                cur.wait_event(self.ev_pods_done)
                cur.wait_event(self.ev_critic_done)
            else:
                assert self.critic_graph is not None
                if prof is not None:
                    with prof.stage("pods"):
                        self.pods_graph.replay()
                    with prof.stage("critic"):
                        self.critic_graph.replay()
                else:
                    self.pods_graph.replay()
                    self.critic_graph.replay()
        else:
            # Eager / Compiled mode
            if self.unique_hoist:
                if prof is not None:
                    with prof.stage("hoist_enc"):
                        self._hoist_enc_body()
                else:
                    self._hoist_enc_body()

            if self.use_replay and n_coll > 0:
                coll_fn = self._collect_fast if self.fast_path else self._collect_body
                if prof is not None:
                    with prof.stage("collect"):
                        for _ in range(n_coll):
                            coll_fn()
                else:
                    for _ in range(n_coll):
                        coll_fn()

            set_requires_grad(self.actor, False)
            set_requires_grad(self.critic, False)
            try:
                ro_fn = self._rollout_bwd_fast if self.fast_path else self._rollout_bwd_body
                ro_fn(profile_inner=(prof is not None))
            finally:
                set_requires_grad(self.actor, True)
                set_requires_grad(self.critic, True)

            pods_fn = self._pods_fast if self.fast_path else self._pods_body
            crit_fn = self._critic_fast if self.fast_path else self._critic_body
            if prof is not None:
                with prof.stage("pods"):
                    pods_fn()
                with prof.stage("critic"):
                    crit_fn()
            else:
                pods_fn()
                crit_fn()

        if prof is not None and ev_tot0 is not None and ev_tot1 is not None:
            ev_tot1.record()
            prof.record_pair("total_iter", ev_tot0, ev_tot1)
            prof.end_iter()

        self.iter += 1
        self.n_ema += 1
        self.env_steps += self.W * self.H

    # ------------------------------------------------------------------ Inner Breakdown Probe (for graph modes)
    def profile_rollout_inner(self, n_iters: int = 2) -> dict[str, float]:
        """Run a non-destructive instrumented eager rollout to measure phys vs nn vs bwd split."""
        rng_save = torch.cuda.get_rng_state(self.device)
        rst_ro = snapshot_tensors(self.rollout_state.tensors()) if self.rollout_state is not None else None
        p_inner = StageProfiler(enabled=True)
        old_p = self.profiler
        self.profiler = p_inner
        set_requires_grad(self.actor, False)
        set_requires_grad(self.critic, False)
        try:
            ro_fn = self._rollout_bwd_fast if self.fast_path else self._rollout_bwd_body
            for _ in range(n_iters):
                p_inner.begin_iter()
                ro_fn(profile_inner=True)
                p_inner.end_iter()
            res = p_inner.summarize()
        finally:
            self.profiler = old_p
            set_requires_grad(self.actor, True)
            set_requires_grad(self.critic, True)
            if rst_ro is not None:
                rst_ro()
            torch.cuda.set_rng_state(rng_save, self.device)
        return {
            "rollout_fwd_phys": res["rollout_fwd_phys"],
            "rollout_fwd_nn": res["rollout_fwd_nn"],
            "rollout_bwd": res["rollout_bwd"],
        }

    # ------------------------------------------------------------------ Telemetry Flush (1 sync / 10 iters)
    def read_telemetry(self, *, iter_s: float, wall_s: float) -> dict[str, Any]:
        """Read accumulated device telemetry once per log_every iters."""
        # Single consolidated GPU->CPU transfer of small telemetry vector
        vec = torch.cat([
            self.actor_loss_t.view(1),
            self.at_mse_t.view(1),
            self.critic_loss_t.view(1),
            self.rew_mean_t.view(1),
            self.term_rate_t.view(1),
            self.col_term_acc_t.view(1),
            self.col_steps_acc_t.view(1),
            self.critic_fit_t.view(4),
            self.in_graph_clip_t.view(2),
            self.at_clip_t.view(4),
            (self.terms_sum / (float(self.H) * MAX_REWARD)).view(len(LOG_TERMS)),
        ]).detach().cpu().numpy()

        self.col_term_acc_t.zero_()
        self.col_steps_acc_t.zero_()

        actor_loss = float(vec[0])
        at_mse = float(vec[1])
        critic_loss = float(vec[2])
        rew_mean = float(vec[3])
        term_rate = float(vec[4])
        col_term_sum = float(vec[5])
        col_steps = float(vec[6])
        cfit = [round(float(x), 5) for x in vec[7:11]]
        clip_stats = [round(float(x), 4) for x in vec[11:17]]
        term_vals = vec[17 : 17 + len(LOG_TERMS)]

        peak_vram_gb = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
        rec: dict[str, Any] = {
            "iter": int(self.iter),
            "wall_s": round(wall_s, 3),
            "train_wall_s": round(wall_s, 3),
            "compile_s": round(self.compile_s, 3),
            "peak_vram_gb": peak_vram_gb,
            "iter_s": round(iter_s, 4),
            "env_steps": int(self.env_steps),
            "actor_loss": actor_loss,
            "grad_norm": at_mse,
            "critic_loss": critic_loss,
            "critic_fit": cfit,
            "rew_mean": rew_mean,
            "term_rate": term_rate,
            "clip_stats": clip_stats,
        }
        if self.use_replay and self.replay_pool is not None:
            rec["collector_term_rate"] = col_term_sum / col_steps if col_steps > 0.0 else None
            rec["replay_fill"] = int(self.replay_pool.size_t.item())
        if self.iter % 100 == 0 or self.iter in (10, 20, 30):
            rec["gpu_mem_gb"] = {
                "allocated": round(torch.cuda.memory_allocated(self.device) / 1e9, 2),
                "peak_allocated": round(torch.cuda.max_memory_allocated(self.device) / 1e9, 2),
                "reserved": round(torch.cuda.memory_reserved(self.device) / 1e9, 2),
            }
        for k_name, v in zip(LOG_TERMS, term_vals):
            if k_name == "term_pen" and self.cfg.term_penalty is None:
                continue
            rec[f"rew/{k_name}"] = float(v)
        return rec

    # ------------------------------------------------------------------ Checkpointing
    @torch.no_grad()
    def sync_fast_to_master_(self) -> None:
        if self.fast_actor is not None:
            self.fast_actor.sync_to_master_()
        if self.fast_critic is not None:
            self.fast_critic.sync_to_master_()

    def save_checkpoint(self, path: str | Path, wall_s: float, *, compact: bool = False) -> Path:
        self.sync_fast_to_master_()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        peak_vram_gb = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
        payload: dict[str, Any] = {
            "iter": int(self.iter),
            "n_ema": int(self.n_ema),
            "env_steps": int(self.env_steps),
            "wall_s": float(wall_s),
            "train_wall_s": float(wall_s),
            "compile_s": float(self.compile_s),
            "peak_vram_gb": float(peak_vram_gb),
            "config": asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "actor_ema": self.actor_ema.state_dict() if self.actor_ema is not None else None,
            "critic": self.critic.state_dict(),
        }
        if not compact:
            if not self.fast_path:
                payload["opt_at"] = self.opt_at.state_dict()
                payload["opt_c"] = self.opt_c.state_dict()
            else:
                payload["flat_opt_at"] = self.fast_actor.pack.state_dict() if self.fast_actor is not None else None
                payload["flat_opt_c"] = self.fast_critic.pack.state_dict() if self.fast_critic is not None else None
            payload["bin_q"] = self.bin_sampler.state_dict()
        torch.save(payload, tmp)
        tmp.rename(p)
        if self.cfg.export_jax_pkl:
            export_jax_pkl(p, p.with_suffix(".pkl"))
        return p

    def load_checkpoint(self, path: str | Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ck["actor"])
        if self.actor_ema is not None and ck.get("actor_ema") is not None:
            self.actor_ema.load_state_dict(ck["actor_ema"])
        self.critic.load_state_dict(ck["critic"])
        if self.fast_actor is not None:
            self.fast_actor.sync_from_master_()
            if ck.get("flat_opt_at") is not None:
                self.fast_actor.pack.load_state_dict(ck["flat_opt_at"])
        if self.fast_critic is not None:
            self.fast_critic.sync_from_master_()
            if ck.get("flat_opt_c") is not None:
                self.fast_critic.pack.load_state_dict(ck["flat_opt_c"])
        if "opt_at" in ck:
            self.opt_at.load_state_dict(ck["opt_at"])
            for pg in self.opt_at.param_groups:
                pg["lr"] = self.lr_at_t
        if "opt_c" in ck:
            self.opt_c.load_state_dict(ck["opt_c"])
            for pg in self.opt_c.param_groups:
                pg["lr"] = self.lr_c_t
        if "bin_q" in ck:
            self.bin_sampler.load_state_dict(ck["bin_q"])
        self.iter = int(ck.get("iter", 0))
        self.n_ema = int(ck.get("n_ema", self.iter))
        self.env_steps = int(ck.get("env_steps", 0))
        self.wall0 = float(ck.get("wall_s", 0.0))

    def close(self) -> None:
        for g in (
            self.hoist_enc_graph,
            self.collect_graph,
            self.rollout_bwd_graph,
            self.pods_graph,
            self.critic_graph,
        ):
            if g is not None:
                g.reset()
        self._graphs_captured = False

    # ------------------------------------------------------------------ Main Training Loop
    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        out = Path(cfg.out)
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
        meta = dict(
            asdict(cfg),
            gpu=torch.cuda.get_device_name(self.device),
            n_clips=self.lib.n_clips,
            n_frames=self.lib.n_frames,
            n_bins=self.bin_sampler.n_bins,
            task_backend_active=self.env.backend,
            unique_hoist_active=self.unique_hoist,
            fast_path_active=self.fast_path,
            overlap_enc_active=self.overlap_enc,
            overlap_critic_active=self.overlap_critic,
        )
        (out / "config.json").write_text(json.dumps(meta, indent=2))
        print(
            f"[nablamimic_pt] GPU={meta['gpu']} mode={cfg.mode} prec={cfg.precision} "
            f"backend={self.env.backend} fast_path={self.fast_path} unique_hoist={self.unique_hoist} "
            f"overlap_enc={self.overlap_enc} overlap_critic={self.overlap_critic} "
            f"W={self.W} H={self.H} dt={cfg.dt}x{cfg.substeps} replay={cfg.replay_steps}x{self.nc} "
            f"clips={self.lib.n_clips} frames={self.lib.n_frames} bins={self.bin_sampler.n_bins}",
            flush=True,
        )

        cap_s = 0.0
        if self.use_graphs:
            cap_s = self.capture_graphs()
            print(f"[nablamimic_pt] captured CUDA graphs in {cap_s:.2f}s", flush=True)
        self.compile_s = round(cap_s, 3)
        meta["capture_s"] = self.compile_s
        meta["compile_s"] = self.compile_s
        meta["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
        (out / "config.json").write_text(json.dumps(meta, indent=2))

        log_f = open(out / "log.jsonl", "a")
        t_start = time.perf_counter() - self.wall0
        t_block = time.perf_counter()
        pause_s = 0.0
        max_wall_lim = cfg.max_wall_s
        if cfg.max_wall_mins is not None:
            lim_m = float(cfg.max_wall_mins) * 60.0
            max_wall_lim = lim_m if max_wall_lim is None else min(max_wall_lim, lim_m)
        # Merge wall-clock triggers from both --ckpt-wall-s and --ckpt-wall-mins
        ckpt_sched: list[tuple[float, str]] = []
        for s_val in cfg.ckpt_wall_s:
            ckpt_sched.append((float(s_val), _fmt_wall_tag(float(s_val), is_mins=False)))
        for m_val in cfg.ckpt_wall_mins:
            ckpt_sched.append((float(m_val) * 60.0, _fmt_wall_tag(float(m_val) * 60.0, is_mins=True)))
        ckpt_sched.sort(key=lambda x: x[0])
        next_ck_idx = 0
        last_rec: dict[str, Any] = {}
        profile_summary: dict[str, float] | None = None

        try:
            # Save initial checkpoint at iter 0 if starting fresh
            if self.iter == 0 and cfg.ckpt_every > 0:
                t_io = time.perf_counter()
                self.save_checkpoint(out / "ckpt" / f"it_{self.iter:06d}.pt", 0.0, compact=self.is_bones)
                pause_s += time.perf_counter() - t_io
                t_block = time.perf_counter()

            start_it = self.iter
            target_it = cfg.iters
            prof_start = start_it + 2  # skip first 2 steady-state warmups before profiling
            prof_end = prof_start + cfg.profile_iters

            while self.iter < target_it:
                cur_wall = time.perf_counter() - t_start - pause_s
                out_of_time = (
                    (cfg.hours is not None and cur_wall >= 3600.0 * cfg.hours)
                    or (max_wall_lim is not None and cur_wall >= max_wall_lim)
                )
                if out_of_time:
                    break

                do_prof = cfg.profile_iters > 0 and (prof_start <= self.iter < prof_end)
                self.step(profile=do_prof)

                if cfg.profile_iters > 0 and self.iter == prof_end:
                    profile_summary = self.profiler.summarize()
                    if self.use_graphs:
                        inner = self.profile_rollout_inner(n_iters=2)
                        profile_summary["rollout_bwd_graph_total"] = profile_summary["rollout_bwd"]
                        profile_summary.update(inner)
                    print("\n[Stage Profiler (avg ms/iter)]", flush=True)
                    print(self.profiler.format_table(profile_summary), flush=True)
                    if "rollout_bwd_graph_total" in profile_summary:
                        print(
                            f"  (captured rollout_bwd_graph={profile_summary['rollout_bwd_graph_total']:.2f} ms | "
                            f"eager inner split: phys={profile_summary['rollout_fwd_phys']:.2f} ms, "
                            f"nn={profile_summary['rollout_fwd_nn']:.2f} ms, "
                            f"bwd={profile_summary['rollout_bwd']:.2f} ms)\n",
                            flush=True,
                        )
                    (out / "profile.json").write_text(json.dumps(profile_summary, indent=2))

                if self.iter % cfg.log_every == 0 or self.iter == target_it:
                    torch.cuda.synchronize(self.device)
                    now = time.perf_counter()
                    wall_s = now - t_start - pause_s
                    steps_in_block = cfg.log_every if (self.iter % cfg.log_every == 0) else (self.iter % cfg.log_every)
                    iter_s = (now - t_block) / max(steps_in_block, 1)
                    t_block = now
                    rec = self.read_telemetry(iter_s=iter_s, wall_s=wall_s)
                    last_rec = rec
                    line = json.dumps(rec)
                    print(line, flush=True)
                    log_f.write(line + "\n")
                    log_f.flush()
                    if not (math.isfinite(rec["actor_loss"]) and math.isfinite(rec["critic_loss"])):
                        print(f"[nablamimic_pt] non-finite loss at iter {self.iter}: stopping", flush=True)
                        (out / "DIVERGED").write_text(str(self.iter))
                        return {"diverged": True, "last": rec, "profile": profile_summary}

                if next_ck_idx < len(ckpt_sched) and (time.perf_counter() - t_start - pause_s) >= ckpt_sched[next_ck_idx][0]:
                    torch.cuda.synchronize(self.device)
                    wall_now = time.perf_counter() - t_start - pause_s
                    t_io = time.perf_counter()
                    while next_ck_idx < len(ckpt_sched) and wall_now >= ckpt_sched[next_ck_idx][0]:
                        _, tag_ck = ckpt_sched[next_ck_idx]
                        self.save_checkpoint(out / "ckpt" / f"{tag_ck}.pt", wall_now, compact=True)
                        next_ck_idx += 1
                    dt_io = time.perf_counter() - t_io
                    pause_s += dt_io
                    t_block += dt_io

                if cfg.ckpt_every > 0 and (self.iter % cfg.ckpt_every == 0 or self.iter == target_it):
                    t_io = time.perf_counter()
                    self.save_checkpoint(
                        out / "ckpt" / f"it_{self.iter:06d}.pt",
                        time.perf_counter() - t_start - pause_s,
                        compact=self.is_bones,
                    )
                    dt_io = time.perf_counter() - t_io
                    pause_s += dt_io
                    t_block += dt_io

                if cfg.eval_every > 0 and (not self.is_bones) and (self.iter % cfg.eval_every == 0 or self.iter == target_it):
                    t_ev = time.perf_counter()
                    wall_ev = t_ev - t_start - pause_s
                    self.sync_fast_to_master_()
                    eval_net = self.actor_ema if self.actor_ema is not None else self.actor
                    ev = evaluate_nominal_40clips(
                        eval_net, self.lib, self.const,
                        dt=cfg.dt, substeps=cfg.substeps, solver_iterations=cfg.solver_iterations,
                        residual_action=cfg.residual_action, model_path=cfg.model_path,
                    )
                    ev["iter"] = int(self.iter)
                    ev["wall_s"] = round(wall_ev, 2)
                    ev_path = out / "eval_nominal.json"
                    ev_all = json.loads(ev_path.read_text()) if ev_path.exists() else {}
                    ev_all[f"it{self.iter}/nominal"] = ev
                    ev_path.write_text(json.dumps(ev_all, indent=2))
                    print(
                        f"[Eval it={self.iter}] full_norm_return={ev['full_norm_return']:.4f} "
                        f"alive={ev['alive_frac']:.4f} failed={ev['failed_frac']:.3f} "
                        f"ret/alive={ev['return_per_alive_step']:.4f} jerr={ev['joint_abs_err_mean']:.4f} "
                        f"({ev['seconds']:.1f}s)",
                        flush=True,
                    )
                    dt_ev = time.perf_counter() - t_ev
                    pause_s += dt_ev
                    t_block += dt_ev

            torch.cuda.synchronize(self.device)
            final_wall = time.perf_counter() - t_start - pause_s
            self.save_checkpoint(out / "ckpt" / "final.pt", final_wall, compact=True)
            meta["train_wall_s"] = round(final_wall, 3)
            meta["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
            (out / "config.json").write_text(json.dumps(meta, indent=2))
            (out / "DONE").write_text(str(self.iter))
        finally:
            log_f.close()

        return {"diverged": False, "last": last_rec, "profile": profile_summary}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m nablamimic_pt.train",
        description="Full-Graph PyTorch + CUDA/Warp NablaMimic v0.2.0 Trainer on G1Cuda.",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--model-path", default=str(DEFAULT_BAKED_MODEL))
    ap.add_argument("--clips", nargs="+", default=["all"])
    ap.add_argument("--bones-pt", default=None, help="Compact fp16 BONES-SEED .pt motion library")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--export-jax-pkl", action="store_true")

    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--solver-iterations", type=int, default=10)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--collect-envs", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=True)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--action-rate-space", default="setpoint", choices=["setpoint", "raw"])
    ap.add_argument("--term-penalty", type=float, nargs=3, default=[2.0, 0.08, 0.10])
    ap.add_argument("--no-term-penalty", action="store_true")
    ap.add_argument("--mask-after-done", action="store_true")
    ap.add_argument("--v-bound", action="store_true")
    ap.add_argument("--clip-end-boot", default="next", choices=["next", "pre"])

    ap.add_argument("--replay-steps", type=int, default=400)
    ap.add_argument("--utd", type=float, default=0.4)
    ap.add_argument("--collect-noise", type=float, default=0.1)
    ap.add_argument("--reset-sampling", default="supermimic", choices=["supermimic", "uniform"])
    ap.add_argument("--uniform-over", default="bins", choices=["bins", "frames"])

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-warmup-steps", type=int, default=100)
    ap.add_argument("--lr-decay-steps", type=int, default=16000)
    ap.add_argument("--lr-decay-to", type=float, default=0.1)

    ap.add_argument("--act-noise", type=float, default=0.05)
    ap.add_argument("--act-cot-clip", type=float, default=3.0)
    ap.add_argument("--no-act-cot-clip", action="store_true")
    ap.add_argument("--at-steps", type=int, default=8)
    ap.add_argument("--at-k", type=int, default=1)
    ap.add_argument("--at-delta", type=float, default=0.03)
    ap.add_argument("--at-delta-floor", type=float, default=0.3)
    ap.add_argument("--at-lr", type=float, default=6e-4)
    ap.add_argument("--at-batch", type=int, default=16384)
    ap.add_argument("--actor-ema", type=float, default=0.999)
    ap.add_argument("--no-actor-ema-warmup", dest="actor_ema_warmup", action="store_false", default=True)

    ap.add_argument("--critic-epochs", type=int, default=5)
    ap.add_argument("--critic-minibatches", type=int, default=4)

    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--precision", default="bf16", choices=["fp32", "tf32", "bf16"])
    ap.add_argument("--mode", default="graph_multistream", choices=["eager", "compiled", "graph", "graph_multistream"])
    ap.add_argument("--task-backend", default="cuda", choices=["cuda", "pytorch"])
    ap.add_argument("--unique-hoist", dest="unique_hoist", action="store_true", default=None)
    ap.add_argument("--no-unique-hoist", dest="unique_hoist", action="store_false")
    ap.add_argument("--hoist-chunk", type=int, default=65536)
    ap.add_argument("--fast-path", dest="fast_path", action="store_true", default=None)
    ap.add_argument("--no-fast-path", dest="fast_path", action="store_false")
    ap.add_argument("--overlap-enc", dest="overlap_enc", action="store_true", default=None)
    ap.add_argument("--no-overlap-enc", dest="overlap_enc", action="store_false")
    ap.add_argument("--overlap-critic", dest="overlap_critic", action="store_true", default=None)
    ap.add_argument("--no-overlap-critic", dest="overlap_critic", action="store_false")

    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--profile-iters", type=int, default=0)
    ap.add_argument("--max-wall-s", type=float, default=None)
    ap.add_argument("--max-wall-mins", type=float, default=None)
    ap.add_argument("--ckpt-wall-s", type=float, nargs="*", default=[])
    ap.add_argument("--ckpt-wall-mins", type=str, nargs="*", default=[])
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = TrainConfig(
        out=args.out,
        cache_dir=args.cache_dir,
        model_path=args.model_path,
        clips=tuple(args.clips),
        bones_pt=args.bones_pt,
        resume=args.resume,
        export_jax_pkl=args.export_jax_pkl,
        dt=args.dt,
        substeps=args.substeps,
        solver_iterations=args.solver_iterations,
        num_envs=args.num_envs,
        collect_envs=args.collect_envs,
        horizon=args.horizon,
        max_episode_steps=args.max_episode_steps,
        residual_action=args.residual_action,
        action_rate_space=args.action_rate_space,
        term_penalty=None if args.no_term_penalty else tuple(args.term_penalty),
        mask_after_done=args.mask_after_done,
        v_bound=args.v_bound,
        clip_end_boot=args.clip_end_boot,
        replay_steps=args.replay_steps,
        utd=args.utd,
        collect_noise=args.collect_noise,
        reset_sampling=args.reset_sampling,
        uniform_over=args.uniform_over,
        seed=args.seed,
        iters=args.iters,
        hours=args.hours,
        gamma=args.gamma,
        lam=args.lam,
        lr=args.lr,
        lr_warmup_steps=args.lr_warmup_steps,
        lr_decay_steps=args.lr_decay_steps,
        lr_decay_to=args.lr_decay_to,
        act_noise=args.act_noise,
        act_cot_clip=None if args.no_act_cot_clip else args.act_cot_clip,
        at_steps=args.at_steps,
        at_k=args.at_k,
        at_delta=args.at_delta,
        at_delta_floor=args.at_delta_floor,
        at_lr=args.at_lr,
        at_batch=args.at_batch,
        actor_ema=args.actor_ema,
        actor_ema_warmup=args.actor_ema_warmup,
        critic_epochs=args.critic_epochs,
        critic_minibatches=args.critic_minibatches,
        device=args.device,
        precision=args.precision,
        mode=args.mode,
        task_backend=args.task_backend,
        unique_hoist=args.unique_hoist,
        hoist_chunk=args.hoist_chunk,
        fast_path=args.fast_path,
        overlap_enc=args.overlap_enc,
        overlap_critic=args.overlap_critic,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        eval_every=args.eval_every,
        profile_iters=args.profile_iters,
        max_wall_s=args.max_wall_s,
        max_wall_mins=args.max_wall_mins,
        ckpt_wall_s=tuple(args.ckpt_wall_s),
        ckpt_wall_mins=_parse_float_list(args.ckpt_wall_mins),
    )
    trainer = NablaMimicTrainer(cfg)
    try:
        trainer.train()
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
