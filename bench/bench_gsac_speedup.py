#!/usr/bin/env python3
"""Staged Hardware-Roofline Speedup Benchmark for GSAC V3 on RTX 4090.

Measures EVERY optimization stage cleanly on identical GPU hardware and saves
``bench/gsac_v3_speedup_rtx4090.json``:
  - S0: Eager GSAC baseline (``gsac/train.py``: 512x2, B=2048, UTD=8, pf=1, H=8, B_sob=512x4)
  - S1: Zero-2B-concat + Fused Triton BF16 + Dual-Number Sobolev + Direct CUDA step_kin_bm_indexed
        + Batched B_sob=2048 (EXACT same work per iter as S0, ``mode=eager``)
  - S2: Full-Iteration CUDA Graph (EXACT same work as S0/S1, ``mode=graph_single``)
  - S3: SM-Heterogeneous Dual-Stream Overlap CUDA Graph (EXACT same work as S0/S1/S2, ``mode=graph_overlap``)
  - S4: Wall-Clock-Optimal Recipes (UTD=4, pf=2, B_sob=1024; a512/c512 & a256/c512; 5msx4 & 10msx2)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from gsac.fast_train import FastGSACTrainer, build_parser
from gsac.train import main as _unused  # noqa: F401


def _cuda_time_ms(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e)) / float(iters)


def bench_eager_s0(g1_dt: float, g1_substeps: int) -> dict[str, Any]:
    """Measure original eager GSAC (gsac/train.py) per-iteration wall time."""
    from g1cuda.task_ops import G1TaskEngine
    from gsac.algo import GSACConfig, GSACLearner
    from gsac.networks import DEFAULT_BAKED_NABLA, G1TrackingTask
    from gsac.replay import DirectPhysicalReplay
    from gsac.train import G1VectorCollector, ResetSampler

    dev = torch.device("cuda:0")
    task = G1TrackingTask(device=dev)
    sim_col = G1TaskEngine(
        2048, max_horizon=0, substeps=g1_substeps, dt=g1_dt, max_iterations=12,
        device=dev, model_path=str(DEFAULT_BAKED_NABLA),
        residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
    )
    sim_sob = G1TaskEngine(
        512, max_horizon=8, substeps=g1_substeps, dt=g1_dt, max_iterations=12,
        device=dev, model_path=str(DEFAULT_BAKED_NABLA),
        residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
    )
    sim_sob.warmup()
    cfg = GSACConfig(
        algo="gsac", actor_hidden=512, critic_hidden=512, actor_num_blocks=2, critic_num_blocks=2,
        norm_type="ln", actor_act="silu", critic_act="silu", use_amp=True, use_compile=False,
        policy_frequency=1, lambda_a=0.3, sobolev_horizon=8, sobolev_batch=512, sobolev_freq=2,
        sobolev_loss="huber", sobolev_action="replay", sobolev_rel_norm=True,
        grad_q_agg="mean", actor_q_agg="mean", actor_ema_tau=0.005, critic_grad_clip=10.0,
    )
    learner = GSACLearner(task.actor_obs_dim, task.critic_obs_dim, task.action_dim, cfg, device=dev)
    replay = DirectPhysicalReplay(
        capacity=1_048_576, aobs_dim=task.actor_obs_dim, cobs_dim=task.critic_obs_dim,
        action_dim=task.action_dim, store_phys=True, device=dev,
    )
    sampler = ResetSampler(task, mode="adaptive")
    collector = G1VectorCollector(
        2048, task, sim_col, sampler,
        dr=True, obs_noise=True, reset_noise=True, term_penalty=(2.0, 0.08, 0.10),
    )
    for _ in range(16):
        collector.step(learner.actor, replay, learner, random_actions=False)
    td_buf = replay.allocate_batch_buffers(2048, include_phys=False)
    sob_buf = replay.allocate_batch_buffers(512, include_phys=True)

    def one_iter() -> None:
        collector.step(learner.actor, replay, learner, random_actions=False)
        for _ in range(8):
            replay.sample_into(td_buf, include_phys=False)
            do_sob = (learner.total_updates % cfg.sobolev_freq) == 0
            if do_sob:
                replay.sample_into(sob_buf, include_phys=True)
            learner.update_step(
                td_buf,
                sob_batch=sob_buf if do_sob else None,
                sim_sob=sim_sob if do_sob else None,
                task=task if do_sob else None,
                term_penalty=(2.0, 0.08, 0.10),
            )

    ms = _cuda_time_ms(one_iter, warmup=3, iters=12)
    del learner, replay, collector, sim_col, sim_sob, task
    torch.cuda.empty_cache()
    return {"ms_per_iter": round(ms, 3)}


def bench_v3(name: str, extra_args: list[str], *, iters: int = 30) -> dict[str, Any]:
    ap = build_parser()
    args = ap.parse_args(
        ["--out", "/tmp/bench_gsac_v3", "--num-envs", "2048", "--warmup-collect", "16", "--lambda-a", "0.45"]
        + extra_args
    )
    tr = FastGSACTrainer(args)
    cap_s = tr.warmup_and_capture()
    if args.mode == "eager":
        def fn() -> None:
            tr.step_iter(1)
        ms = _cuda_time_ms(fn, warmup=3, iters=min(iters, 15))
    else:
        ms_s = _cuda_time_ms(tr._graph_sob.replay, warmup=5, iters=iters)
        if tr._graph_td is not None and args.sobolev_every_iters > 1:
            ms_t = _cuda_time_ms(tr._graph_td.replay, warmup=5, iters=iters)
            ms = (ms_s + (args.sobolev_every_iters - 1) * ms_t) / float(args.sobolev_every_iters)
        else:
            ms = ms_s
    res = {
        "name": name,
        "mode": args.mode,
        "dt": f"{args.g1_dt*1000:.0f}msx{args.g1_substeps}",
        "actor_hidden": args.actor_hidden,
        "critic_hidden": args.critic_hidden,
        "batch_size": args.batch_size,
        "updates_per_step": args.updates_per_step,
        "policy_freq": args.policy_freq,
        "sobolev_horizon": args.sobolev_horizon,
        "sobolev_batch": args.sobolev_batch,
        "sobolev_every_iters": args.sobolev_every_iters,
        "capture_s": round(cap_s, 3),
        "ms_per_iter": round(ms, 3),
        "iters_per_sec": round(1000.0 / ms, 2),
        "env_steps_per_sec": round(args.num_envs * 1000.0 / ms, 0),
        "iters_in_572s": round(572000.0 / ms, 0),
        "updates_in_572s": round(572000.0 / ms * args.updates_per_step, 0),
    }
    del tr
    torch.cuda.empty_cache()
    return res


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Benchmarking GSAC V3 Roofline on {gpu_name}...", flush=True)

    s0_5ms = bench_eager_s0(0.005, 4)
    print(f"S0 Eager Baseline (5msx4, 512x2, u8pf1, B_sob=512x4): {s0_5ms['ms_per_iter']:.3f} ms/it", flush=True)
    s0_10ms = bench_eager_s0(0.01, 2)
    print(f"S0 Eager Baseline (10msx2, 512x2, u8pf1, B_sob=512x4): {s0_10ms['ms_per_iter']:.3f} ms/it", flush=True)

    configs: list[tuple[str, list[str]]] = [
        # Matched-work staged waterfall (EXACT same 2048 env steps, 8 critic + 8 actor upd, 2048 Sobolev samples/iter!)
        (
            "S1_5msx4_matched_eager",
            ["--mode", "eager", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--batch-size", "2048", "--updates-per-step", "8", "--policy-freq", "1",
             "--sobolev-horizon", "8", "--sobolev-batch", "2048"],
        ),
        (
            "S2_5msx4_matched_graph_single",
            ["--mode", "graph_single", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--batch-size", "2048", "--updates-per-step", "8", "--policy-freq", "1",
             "--sobolev-horizon", "8", "--sobolev-batch", "2048"],
        ),
        (
            "S3_5msx4_matched_graph_overlap",
            ["--mode", "graph_overlap", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--batch-size", "2048", "--updates-per-step", "8", "--policy-freq", "1",
             "--sobolev-horizon", "8", "--sobolev-batch", "2048"],
        ),
        (
            "S3_10msx2_matched_graph_overlap",
            ["--mode", "graph_overlap", "--g1-dt", "0.01", "--g1-substeps", "2",
             "--batch-size", "2048", "--updates-per-step", "8", "--policy-freq", "1",
             "--sobolev-horizon", "8", "--sobolev-batch", "2048"],
        ),
        # Wall-clock optimal recipes
        (
            "S4_5msx4_a512c512_u4pf2_bsob1024",
            ["--mode", "graph_overlap", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--actor-hidden", "512", "--critic-hidden", "512",
             "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "2",
             "--sobolev-horizon", "8", "--sobolev-batch", "1024"],
        ),
        (
            "S4_5msx4_a256c512_u4pf2_bsob1024",
            ["--mode", "graph_overlap", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--actor-hidden", "256", "--critic-hidden", "512",
             "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "2",
             "--sobolev-horizon", "8", "--sobolev-batch", "1024"],
        ),
        (
            "S4_5msx4_a256c512_u4pf2_bsob1024_ev2",
            ["--mode", "graph_overlap", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--actor-hidden", "256", "--critic-hidden", "512",
             "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "2",
             "--sobolev-horizon", "8", "--sobolev-batch", "1024", "--sobolev-every-iters", "2"],
        ),
        (
            "S4_5msx4_a256c512_u4pf1_bsob1024",
            ["--mode", "graph_overlap", "--g1-dt", "0.005", "--g1-substeps", "4",
             "--actor-hidden", "256", "--critic-hidden", "512",
             "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "1",
             "--sobolev-horizon", "8", "--sobolev-batch", "1024"],
        ),
        (
            "S4_10msx2_a256c512_u4pf2_bsob1024",
            ["--mode", "graph_overlap", "--g1-dt", "0.01", "--g1-substeps", "2",
             "--actor-hidden", "256", "--critic-hidden", "512",
             "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "2",
             "--sobolev-horizon", "8", "--sobolev-batch", "1024"],
        ),
        (
            "S4_10msx2_a512c512_u4pf2_bsob1024",
            ["--mode", "graph_overlap", "--g1-dt", "0.01", "--g1-substeps", "2",
             "--actor-hidden", "512", "--critic-hidden", "512",
             "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "2",
             "--sobolev-horizon", "8", "--sobolev-batch", "1024"],
        ),
    ]

    results = []
    for name, extra in configs:
        r = bench_v3(name, extra)
        ref_ms = s0_10ms["ms_per_iter"] if r["dt"] == "10msx2" else s0_5ms["ms_per_iter"]
        r["speedup_vs_s0"] = round(ref_ms / r["ms_per_iter"], 2)
        results.append(r)
        print(
            f"  {name:38s}: {r['ms_per_iter']:6.2f} ms/it ({r['speedup_vs_s0']:4.2f}x vs S0) "
            f"| {r['iters_in_572s']:6.0f} it, {r['updates_in_572s']:7.0f} upd / 9.53m",
            flush=True,
        )

    out = {
        "gpu": gpu_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "s0_eager_5msx4": s0_5ms,
        "s0_eager_10msx2": s0_10ms,
        "stages": results,
    }
    out_path = Path("bench/gsac_v3_speedup_rtx4090.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
