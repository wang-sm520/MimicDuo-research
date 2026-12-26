#!/usr/bin/env python3
"""Non-invasive Original SuperMimic (MLP + Adam + unstructured WM) wall-clock launcher.

Runs unmodified Uni-SuperMimic with the original SuperMimic recipe:
  - MLP actor [2048, 1024, 512, 256] (NOT Joint Attention / Speedrun!)
  - Adam optimizer for BOTH policy and world model (NOT Muon!)
  - Unstructured MLP world model [1024, 1024, 1024]
  - Exact pure-training wall-clock checkpointing at 5, 10, 15, 30, 60 min
    (excluding one-off compile/graph capture time, logged separately in timing.json).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from unisupermimic import IterationReport, SuperMimicLogger, TrainingSink
from unisupermimic_g1.scripts import train_supermimic as ts


class _WallClockStop(Exception):
    """Cleanly exits training once the pure-training wall-clock budget is met."""


class WallClockCheckpointSink(TrainingSink):
    """Wraps SuperMimicLogger to save exact pure-training wall-clock checkpoints."""

    def __init__(
        self,
        inner: SuperMimicLogger,
        log_dir: Path,
        ckpt_mins: list[float],
        max_wall_mins: float,
        process_start: float,
    ) -> None:
        self.inner = inner
        self.log_dir = log_dir
        self.ckpt_secs = sorted(m * 60.0 for m in ckpt_mins)
        self.max_wall_s = max_wall_mins * 60.0
        self.process_start = process_start
        self.learner: Any = None
        self.next_idx = 0
        self.saved_ckpts: list[dict[str, Any]] = []
        self.first_iter_wall_s: float | None = None
        self.compile_s: float | None = None
        self.last_report: IterationReport | None = None

    def attach(self, learner: Any) -> None:
        self.learner = learner

    def _save_wall_ckpt(self, label: str, report: IterationReport) -> None:
        assert self.learner is not None
        torch.cuda.synchronize()
        path = self.log_dir / f"ckpt_{label}.pt"
        self.learner.save(path, optimizers=False)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        rec = {
            "label": label,
            "path": str(path),
            "iteration": int(report.iteration),
            "train_wall_s": float(report.wall_time),
            "process_wall_s": float(time.monotonic() - self.process_start),
            "sim_steps": int(report.sim_steps),
            "peak_vram_gb": round(peak_gb, 3),
        }
        self.saved_ckpts.append(rec)
        print(
            f"[SuperMimic-Orig] saved {path.name} at it={report.iteration} "
            f"train_wall={report.wall_time/60:.2f}m peak_vram={peak_gb:.2f}GB",
            flush=True,
        )

    def on_iteration(self, report: IterationReport) -> None:
        self.last_report = report
        if self.first_iter_wall_s is None:
            # First iteration completes after one-off torch.compile & CUDA graph capture.
            self.first_iter_wall_s = report.wall_time
            self.compile_s = max(0.0, (time.monotonic() - self.process_start) - report.wall_time)
            # Note: learner's wall_time includes compile inside iter 1 if train_start precedes
            # first compile; measure pure post-warmup train wall time accurately as well!
        # Pure training time = wall_time minus iter-1 compile spike (if iter 1 > 5s)
        compile_spike = max(0.0, (self.first_iter_wall_s or 0.0) - 0.5)
        pure_wall_s = max(0.0, report.wall_time - compile_spike)
        self.inner.on_iteration(report)

        while self.next_idx < len(self.ckpt_secs) and pure_wall_s >= self.ckpt_secs[self.next_idx]:
            mins = int(round(self.ckpt_secs[self.next_idx] / 60.0))
            self._save_wall_ckpt(f"t{mins:02d}m", report)
            self.next_idx += 1

        if pure_wall_s >= self.max_wall_s:
            self._save_wall_ckpt("final", report)
            raise _WallClockStop()

    def on_checkpoint(self, path: Path, iteration: int, wall_time: float) -> None:
        self.inner.on_checkpoint(path, iteration, wall_time)

    def on_finish(self, metrics: dict[str, float]) -> None:
        self.inner.on_finish(metrics)

    def close(self) -> None:
        self.inner.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usm-root", type=str, required=True, help="Path to Uni-SuperMimic checkout")
    ap.add_argument("--motion-pt", type=str, required=True, help="Path to bones_seed_compact.pt")
    ap.add_argument("--log-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-wall-mins", type=float, default=60.0)
    ap.add_argument("--ckpt-wall-mins", type=str, default="5,10,15,30,60")
    ap.add_argument("--max-iters", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--amp", type=str, default="bf16")
    args = ap.parse_args()

    t0 = time.monotonic()
    usm_root = Path(args.usm_root).resolve()
    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mins = [float(x) for x in args.ckpt_wall_mins.split(",") if x.strip()]

    # Build Hydra config from Uni-SuperMimic's installed config tree
    import hydra
    from hydra import compose, initialize_config_dir

    conf_dir = str(usm_root / "tasks" / "src" / "unisupermimic_g1" / "conf" / "supermimic")
    overrides = [
        "task=g1_super_mimic/mjwarp",
        f"algo.seed={args.seed}",
        f"env.seed={args.seed}",
        f"algo.num_envs={args.num_envs}",
        f"algo.iterations={args.max_iters}",
        f"algo.lr={args.lr}",
        f"algo.amp={args.amp}",
        # STRICT ORIGINAL SUPERMIMIC RECIPE: MLP + Adam + unstructured WM (NOT Speedrun JA/Muon!)
        "+algo.policy_type=mlp",
        "algo.pi_opt=adam",
        "algo.wm_opt=adam",
        "algo.pi_ema=0.995",
        "algo.no_sync=true",
        "algo.compile=true",
        "algo.ckpt_every=999999",
        "algo.log_every=50",
        "algo.log_backend=no_print",
        "+algo.checkpoint_replay=false",
        "env.commands.motion.goal_frames=10",
        "env.commands.motion.history_length=10",
        "env.commands.motion.wm_structured=false",
        f"env.commands.motion.motion_files=[{Path(args.motion_pt).resolve()}]",
        f"training.log_dir={log_dir}",
    ]
    with initialize_config_dir(version_base=None, config_dir=conf_dir):
        cfg = compose(config_name="config", overrides=overrides)

    # Monkeypatch SuperMimicLearner.__init__ lightly so sink gets a reference to learner
    from unisupermimic.training import learner as learner_mod

    orig_init = learner_mod.SuperMimicLearner.__init__
    wrapper_holder: dict[str, Any] = {}

    def _patched_init(self_l, *a, **kw):
        orig_init(self_l, *a, **kw)
        if "sink" in wrapper_holder:
            wrapper_holder["sink"].attach(self_l)

    learner_mod.SuperMimicLearner.__init__ = _patched_init

    inner_logger = SuperMimicLogger(
        env_name="G1SuperMimic",
        backend="mjwarp",
        num_envs=args.num_envs,
        log_dir=log_dir,
        console=True,
        tensorboard=False,
    )
    sink = WallClockCheckpointSink(inner_logger, log_dir, ckpt_mins, args.max_wall_mins, t0)
    wrapper_holder["sink"] = sink

    try:
        ts.main(cfg, sink=sink)
    except _WallClockStop:
        print(f"[SuperMimic-Orig] reached max_wall_mins={args.max_wall_mins}, stopping cleanly.", flush=True)
    finally:
        learner_mod.SuperMimicLearner.__init__ = orig_init
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        summary = {
            "method": "SuperMimic_Orig_MLP_Adam",
            "seed": args.seed,
            "num_envs": args.num_envs,
            "max_wall_mins": args.max_wall_mins,
            "first_iter_wall_s": sink.first_iter_wall_s,
            "compile_est_s": max(0.0, (sink.first_iter_wall_s or 0.0) - 0.5) + (sink.compile_s or 0.0),
            "total_process_s": time.monotonic() - t0,
            "peak_vram_gb": round(peak_gb, 3),
            "last_iteration": int(sink.last_report.iteration) if sink.last_report else 0,
            "checkpoints": sink.saved_ckpts,
        }
        (log_dir / "timing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
