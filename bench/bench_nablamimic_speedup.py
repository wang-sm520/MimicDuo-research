#!/usr/bin/env python3
"""Reproducible staged speedup ablation & CUDA-event profiler for nablamimic_pt on G1Cuda.

Benchmarks steady-state ms/iter, throughput (env-steps/s), peak VRAM, graph capture time,
and per-stage CUDA-event breakdowns across 8 progressive optimization stages for BOTH:
  - 5ms x 4 substeps (dt=0.005, n_substeps=4, 50 Hz control)
  - 10ms x 2 substeps (dt=0.010, n_substeps=2, 50 Hz control)

All stages implement the EXACT same NablaMimic v0.2.0 algorithm (ZERO algorithmic changes)
at W=4096, H=64, replay=400, all 40 LAFAN1 clips (441,120 frames, 8,823 SuperMimic bins).

Usage:
  /home/user/ws/locomotion/mbrl/Uni-SuperMimic/.venv/bin/python bench/bench_nablamimic_speedup.py
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nablamimic_pt.env import G1RobotConst
from nablamimic_pt.motion import DEFAULT_CACHE_DIR, MotionLibGPU
from nablamimic_pt.train import NablaMimicTrainer, TrainConfig


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    group: str
    label: str
    mode: str
    task_backend: str
    precision: str
    unique_hoist: bool
    fast_path: bool
    overlap_enc: bool = False
    overlap_critic: bool = False
    is_graph: bool = False


STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id="S1_eager_pt_fp32",
        group="1",
        label="eager + pytorch_task + fp32",
        mode="eager",
        task_backend="pytorch",
        precision="fp32",
        unique_hoist=False,
        fast_path=False,
    ),
    StageSpec(
        stage_id="S2_eager_cuda_fp32",
        group="2",
        label="eager + cuda_task + fp32",
        mode="eager",
        task_backend="cuda",
        precision="fp32",
        unique_hoist=False,
        fast_path=False,
    ),
    StageSpec(
        stage_id="S3_eager_bf16_hoist",
        group="3",
        label="+ bf16 + unique_hoist + frozen_dec",
        mode="eager",
        task_backend="cuda",
        precision="bf16",
        unique_hoist=True,
        fast_path=False,
    ),
    StageSpec(
        stage_id="S4_compiled_bf16_hoist",
        group="4",
        label="+ torch.compile",
        mode="compiled",
        task_backend="cuda",
        precision="bf16",
        unique_hoist=True,
        fast_path=False,
    ),
    StageSpec(
        stage_id="S5a_graph_single_legacy",
        group="5",
        label="+ full CUDA graphs (single stream)",
        mode="graph",
        task_backend="cuda",
        precision="bf16",
        unique_hoist=True,
        fast_path=False,
        is_graph=True,
    ),
    StageSpec(
        stage_id="S5b_graph_multi_legacy",
        group="5b",
        label="+ concurrent streams (legacy baseline)",
        mode="graph_multistream",
        task_backend="cuda",
        precision="bf16",
        unique_hoist=True,
        fast_path=False,
        is_graph=True,
    ),
    StageSpec(
        stage_id="S6a_graph_single_v3",
        group="6a",
        label="+ V3 fused CUDA/Triton/FlatAdam (1-stream)",
        mode="graph",
        task_backend="cuda",
        precision="bf16",
        unique_hoist=False,
        fast_path=True,
        overlap_enc=False,
        overlap_critic=False,
        is_graph=True,
    ),
    StageSpec(
        stage_id="S6b_graph_multi_v3_overlap",
        group="6",
        label="+ concurrent streams + V3 fused + overlap enc/crit",
        mode="graph_multistream",
        task_backend="cuda",
        precision="bf16",
        unique_hoist=False,
        fast_path=True,
        overlap_enc=True,
        overlap_critic=True,
        is_graph=True,
    ),
)

SIM_CONFIGS: dict[str, tuple[float, int, str]] = {
    "5ms4": (0.005, 4, "5ms x 4 substeps"),
    "10ms2": (0.010, 2, "10ms x 2 substeps"),
}


def _cleanup_cuda() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _bench_graph_solo(graph, n_iters: int = 8) -> float:
    if graph is None:
        return 0.0
    stream = graph.stream if graph.stream is not None else torch.cuda.current_stream()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(stream)
    for _ in range(n_iters):
        graph.replay()
    ev1.record(stream)
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / n_iters


def run_stage(
    spec: StageSpec,
    *,
    dt: float,
    n_substeps: int,
    num_envs: int,
    horizon: int,
    replay_steps: int,
    lib: MotionLibGPU,
    const: G1RobotConst,
    eager_warmup: int,
    eager_iters: int,
    graph_warmup: int,
    graph_iters: int,
    prof_iters: int,
) -> dict[str, Any]:
    _cleanup_cuda()
    base_alloc_bytes = torch.cuda.memory_allocated()
    out_dir = tempfile.mkdtemp(prefix=f"nmpt_bench_{spec.stage_id}_")

    cfg = TrainConfig(
        out=out_dir,
        num_envs=num_envs,
        horizon=horizon,
        replay_steps=replay_steps,
        utd=0.4,
        dt=dt,
        substeps=n_substeps,
        iters=1,
        seed=0,
        precision=spec.precision,
        mode=spec.mode,
        task_backend=spec.task_backend,
        unique_hoist=spec.unique_hoist,
        fast_path=spec.fast_path,
        overlap_enc=spec.overlap_enc,
        overlap_critic=spec.overlap_critic,
        at_steps=8,
        at_batch=16384,
        critic_epochs=5,
        critic_minibatches=4,
        ckpt_every=0,
        eval_every=0,
        profile_iters=prof_iters,
    )

    trainer = NablaMimicTrainer(cfg, lib=lib, const=const)
    try:
        capture_s = 0.0
        if trainer.use_graphs:
            capture_s = float(trainer.capture_graphs())

        n_warm = graph_warmup if spec.is_graph else eager_warmup
        n_meas = graph_iters if spec.is_graph else eager_iters

        # Warmup (includes dynamo compilation for S4 and thermal steady-state for graphs)
        for _ in range(n_warm):
            trainer.step(profile=False)
        torch.cuda.synchronize()

        # Steady-state zero-overhead total iteration timing
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_meas):
            trainer.step(profile=False)
        ev1.record()
        torch.cuda.synchronize()
        ms_per_iter = float(ev0.elapsed_time(ev1)) / n_meas

        # Per-stage CUDA-event breakdown
        trainer.profiler._iter_pairs.clear()
        trainer.profiler.enabled = True
        for _ in range(prof_iters):
            trainer.step(profile=True)
        stages_ms = trainer.profiler.summarize()
        trainer.profiler.enabled = False

        # Standalone graph timings for clarity on overlapped stages
        solo_ms: dict[str, float] = {}
        if trainer.use_graphs:
            # Snapshot mutable state? Benchmark is disposable so safe to replay!
            if trainer.hoist_enc_graph is not None:
                solo_ms["hoist_enc_solo"] = round(_bench_graph_solo(trainer.hoist_enc_graph, 5), 3)
            if trainer.collect_graph is not None:
                solo_ms["collect_1step_solo"] = round(_bench_graph_solo(trainer.collect_graph, 10), 3)
            if trainer.rollout_bwd_graph is not None:
                solo_ms["rollout_bwd_solo"] = round(_bench_graph_solo(trainer.rollout_bwd_graph, 6), 3)
            if trainer.pods_graph is not None:
                solo_ms["pods_solo"] = round(_bench_graph_solo(trainer.pods_graph, 6), 3)
            if trainer.critic_graph is not None:
                solo_ms["critic_solo"] = round(_bench_graph_solo(trainer.critic_graph, 6), 3)
            elif spec.overlap_critic and spec.fast_path:
                # Measure standalone _critic_fast() time hidden inside rollout_bwd_graph
                torch.cuda.synchronize()
                c0 = torch.cuda.Event(enable_timing=True)
                c1 = torch.cuda.Event(enable_timing=True)
                c0.record()
                for _ in range(4):
                    trainer._critic_fast()
                c1.record()
                torch.cuda.synchronize()
                solo_ms["critic_hidden_solo"] = round(float(c0.elapsed_time(c1)) / 4.0, 3)

        peak_vram_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
        delta_vram_gb = float(max(0, torch.cuda.max_memory_allocated() - base_alloc_bytes)) / (1024.0 ** 3)
        env_steps_per_s = float(num_envs * horizon) / (ms_per_iter * 1e-3)

        # Quick finiteness sanity check on last iter outputs
        actor_loss = float(trainer.actor_loss_t.item())
        critic_loss = float(trainer.critic_loss_t.item())
        rew_mean = float(trainer.rew_mean_t.item())
        assert torch.isfinite(trainer.actor_loss_t).item(), f"Non-finite actor_loss in {spec.stage_id}"
        assert torch.isfinite(trainer.critic_loss_t).item(), f"Non-finite critic_loss in {spec.stage_id}"

        rec: dict[str, Any] = {
            "stage_id": spec.stage_id,
            "group": spec.group,
            "label": spec.label,
            "mode": spec.mode,
            "task_backend": spec.task_backend,
            "precision": spec.precision,
            "unique_hoist": spec.unique_hoist,
            "fast_path": spec.fast_path,
            "overlap_enc": spec.overlap_enc,
            "overlap_critic": spec.overlap_critic,
            "ms_per_iter": round(ms_per_iter, 3),
            "env_steps_per_s": round(env_steps_per_s, 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "delta_vram_gb": round(delta_vram_gb, 3),
            "capture_s": round(capture_s, 2),
            "stages_ms": stages_ms,
            "solo_ms": solo_ms,
            "sanity": {
                "actor_loss": round(actor_loss, 5),
                "critic_loss": round(critic_loss, 5),
                "rew_mean": round(rew_mean, 5),
            },
        }
    finally:
        trainer.close()
        del trainer
        if spec.mode == "compiled":
            torch._dynamo.reset()
        _cleanup_cuda()
        try:
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)
        except Exception:
            pass
    return rec


def measure_physics_roofline(
    *, dt: float, n_substeps: int, num_envs: int, horizon: int, lib: MotionLibGPU, const: G1RobotConst
) -> dict[str, float]:
    """Measure pure locked G1Cuda physics fwd+bwd time (64 steps) for roofline reference."""
    _cleanup_cuda()
    from g1cuda.task_ops import G1TaskEngine
    from nablamimic_pt.env import G1TrackingEnv, EnvConfig

    env = G1TrackingEnv(
        lib, const, num_envs,
        EnvConfig(dt=dt, substeps=n_substeps, task_backend="cuda"),
        max_horizon=horizon,
    )
    try:
        eng = env._task_engine
        assert eng is not None
        frames = torch.zeros((num_envs,), dtype=torch.int64, device=const.device)
        st = env.sample_reset_batch(frames, random_ep_age=False)
        ctrl = torch.zeros((num_envs, 29), dtype=torch.float32, device=const.device)
        # Warmup
        for _ in range(4):
            q, v, ws = st.q.clone(), st.v.clone(), st.ws.clone()
            q.requires_grad_(True)
            v.requires_grad_(True)
            c = ctrl.clone().requires_grad_(True)
            q2, v2, ws2, _, _, _ = eng.step_kin_diff(q, v, ws, c, st.xi_fric, st.xi_com, slot=0)
            (q2.sum() + v2.sum()).backward()
        torch.cuda.synchronize()

        # Measure 64 steps fwd only (pure step_kin_diff) and bwd only
        q, v, ws = st.q.clone().requires_grad_(True), st.v.clone().requires_grad_(True), st.ws.clone()
        c = ctrl.clone().requires_grad_(True)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        qs, vs = q, v
        wss = ws
        for t in range(horizon):
            qs, vs, wss, _, _, _ = eng.step_kin_diff(qs, vs, wss, c, st.xi_fric, st.xi_com, slot=t)
        ev1.record()
        (qs.sum() + vs.sum()).backward()
        ev2.record()
        torch.cuda.synchronize()
        fwd_ms = float(ev0.elapsed_time(ev1))
        bwd_ms = float(ev1.elapsed_time(ev2))

        # Exact NablaMimic v0.2.0 NN FLOPs per iter (BF16->FP32):
        #   Encoder (680->2048->1024->512->256->32): 4.180M MACs = 8.360M FLOPs/row
        #   Decoder (968->2048->1024->512->256->29): 4.769M MACs = 9.538M FLOPs/row
        #   Critic  (825->256->128->1):              0.244M MACs = 0.488M FLOPs/row
        hw = num_envs * horizon
        enc_ro_flops = hw * 2 * (680*2048 + 2048*1024 + 1024*512 + 512*256 + 256*32)
        dec_ro_flops = hw * 2 * 2 * (968*2048 + 2048*1024 + 1024*512 + 512*256 + 256*29)  # fwd + dX bwd
        pods_flops = (8 * 16384) * 3 * 2 * (
            (680*2048 + 2048*1024 + 1024*512 + 512*256 + 256*32)
            + (968*2048 + 2048*1024 + 1024*512 + 512*256 + 256*29)
        )
        crit_ro_flops = hw * 2 * 2 * (825*256 + 256*128 + 128*1)
        crit_upd_flops = (5 * hw) * 3 * 2 * (825*256 + 256*128 + 128*1)
        total_tflops = (enc_ro_flops + dec_ro_flops + pods_flops + crit_ro_flops + crit_upd_flops) / 1e12

        return {
            "phys_step_kin_fwd_64_ms": round(fwd_ms, 2),
            "phys_step_kin_bwd_64_ms": round(bwd_ms, 2),
            "phys_step_kin_total_64_ms": round(fwd_ms + bwd_ms, 2),
            "nn_exact_tflops_per_iter": round(total_tflops, 2),
            "nn_165tflops_ideal_ms": round(total_tflops / 165.0 * 1e3, 2),
            "nn_153tflops_sustained_ms": round(total_tflops / 153.0 * 1e3, 2),
            "sequential_ideal_floor_ms": round(fwd_ms + bwd_ms + total_tflops / 165.0 * 1e3, 2),
        }
    finally:
        del env
        _cleanup_cuda()


def print_summary_table(sim_key: str, sim_label: str, rows: list[dict[str, Any]], roof: dict[str, float]) -> None:
    s1_ms = rows[0]["ms_per_iter"] if rows else 1.0
    s5b_ms = next((r["ms_per_iter"] for r in rows if r["stage_id"] == "S5b_graph_multi_legacy"), None)
    print(f"\n{'='*118}")
    print(f"  RTX 4090 Staged Speedup Ablation — {sim_label} ({sim_key}) | W=4096, H=64, replay=400, 40 LAFAN1 clips")
    print(f"  Roofline ref: locked step_kin 64x fwd+bwd = {roof['phys_step_kin_total_64_ms']:.1f} ms "
          f"({roof['phys_step_kin_fwd_64_ms']:.1f}+{roof['phys_step_kin_bwd_64_ms']:.1f}) | "
          f"NN = {roof['nn_exact_tflops_per_iter']:.2f} TFLOPs ({roof['nn_165tflops_ideal_ms']:.1f} ms @ 165 TF)")
    print(f"{'='*118}")
    hdr = (
        f"{'Stage':<4} | {'Configuration':<48} | {'ms/iter':>8} | {'vs S1':>6} | {'vs Base':>7} | "
        f"{'steps/s':>10} | {'VRAM':>6} | {'Breakdown (ms)'}"
    )
    print(hdr)
    print("-" * 118)
    for r in rows:
        ms = r["ms_per_iter"]
        sp1 = s1_ms / ms
        sp_base = (s5b_ms / ms) if s5b_ms else 0.0
        st = r["stages_ms"]
        if r["overlap_critic"]:
            bd = f"col={st['collect']:.1f} ro||crit={st['rollout_bwd']:.1f} pods={st['pods']:.1f}"
        elif r["mode"] in ("graph", "graph_multistream"):
            bd = f"col={st['collect']:.1f} enc={st['hoist_enc']:.1f} ro={st['rollout_bwd']:.1f} pods={st['pods']:.1f} crit={st['critic']:.1f}"
        else:
            bd = (
                f"col={st['collect']:.1f} enc={st['hoist_enc']:.1f} "
                f"phys={st['rollout_fwd_phys']:.1f} nn={st['rollout_fwd_nn']:.1f} "
                f"bwd={st['rollout_bwd']:.1f} pods={st['pods']:.1f} crit={st['critic']:.1f}"
            )
        base_str = f"{sp_base:6.2f}x" if s5b_ms else "   -   "
        print(
            f"{r['group']:<4} | {r['label']:<48} | {ms:8.2f} | {sp1:5.2f}x | {base_str:>7} | "
            f"{r['env_steps_per_s']:10,.0f} | {r['peak_vram_gb']:5.2f}G | {bd}"
        )
    print("=" * 118)


def main() -> None:
    p = argparse.ArgumentParser(description="Staged speedup ablation for nablamimic_pt on G1Cuda")
    p.add_argument("--out", type=str, default=str(REPO_ROOT / "bench" / "nablamimic_pt_speedup_rtx4090.json"))
    p.add_argument("--configs", type=str, default="5ms4,10ms2", help="Comma-separated sim configs: 5ms4,10ms2")
    p.add_argument("--stages", type=str, default="all", help="Comma-separated stage_ids or 'all'")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--replay-steps", type=int, default=400)
    p.add_argument("--eager-warmup", type=int, default=2)
    p.add_argument("--eager-iters", type=int, default=4)
    p.add_argument("--graph-warmup", type=int, default=16)
    p.add_argument("--graph-iters", type=int, default=20)
    p.add_argument("--prof-iters", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    gpu_props = torch.cuda.get_device_properties(device)

    selected_configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    if args.stages.strip().lower() == "all":
        selected_stages = list(STAGES)
    else:
        wanted = {s.strip() for s in args.stages.split(",") if s.strip()}
        selected_stages = [s for s in STAGES if s.stage_id in wanted or s.group in wanted]

    print(f"[bench] GPU: {gpu_name} ({gpu_props.multi_processor_count} SMs, "
          f"{gpu_props.total_memory / 1024**3:.1f} GB) | torch={torch.__version__} cuda={torch.version.cuda}")
    print(f"[bench] Loading 40-clip LAFAN1 MotionLibGPU ...")
    const = G1RobotConst(device)
    lib = MotionLibGPU(DEFAULT_CACHE_DIR, ("all",), device=device, q0_np=const.q0_np)
    print(f"[bench] Loaded {lib.n_clips} clips, {lib.n_frames} frames.")

    results: dict[str, Any] = {
        "meta": {
            "gpu_name": gpu_name,
            "sm_count": int(gpu_props.multi_processor_count),
            "vram_gb": round(gpu_props.total_memory / 1024**3, 2),
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
            "num_envs": args.num_envs,
            "horizon": args.horizon,
            "replay_steps": args.replay_steps,
            "n_clips": int(lib.n_clips),
            "n_frames": int(lib.n_frames),
            "eager_warmup": args.eager_warmup,
            "eager_iters": args.eager_iters,
            "graph_warmup": args.graph_warmup,
            "graph_iters": args.graph_iters,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "configs": {},
    }

    for sim_key in selected_configs:
        dt, n_sub, sim_label = SIM_CONFIGS[sim_key]
        print(f"\n>>> Benchmarking {sim_label} ({sim_key}) ...")
        roof = measure_physics_roofline(
            dt=dt, n_substeps=n_sub, num_envs=args.num_envs, horizon=args.horizon, lib=lib, const=const
        )
        print(f"  [roofline] step_kin_64={roof['phys_step_kin_total_64_ms']:.2f} ms "
              f"(fwd={roof['phys_step_kin_fwd_64_ms']:.2f}, bwd={roof['phys_step_kin_bwd_64_ms']:.2f}) | "
              f"NN={roof['nn_exact_tflops_per_iter']:.2f} TFLOPs ({roof['nn_165tflops_ideal_ms']:.1f} ms @ 165 TF)")

        stage_rows: list[dict[str, Any]] = []
        for spec in selected_stages:
            print(f"  -> Running {spec.stage_id} ({spec.label}) ...", flush=True)
            rec = run_stage(
                spec,
                dt=dt,
                n_substeps=n_sub,
                num_envs=args.num_envs,
                horizon=args.horizon,
                replay_steps=args.replay_steps,
                lib=lib,
                const=const,
                eager_warmup=args.eager_warmup,
                eager_iters=args.eager_iters,
                graph_warmup=args.graph_warmup,
                graph_iters=args.graph_iters,
                prof_iters=args.prof_iters,
            )
            stage_rows.append(rec)
            print(
                f"     DONE: {rec['ms_per_iter']:.2f} ms/iter | {rec['env_steps_per_s']:,.0f} steps/s | "
                f"peak_vram={rec['peak_vram_gb']:.2f} GB | cap={rec['capture_s']:.1f}s | "
                f"stages={rec['stages_ms']} | solo={rec['solo_ms']}",
                flush=True,
            )

        # Attach relative speedups
        s1_ms = stage_rows[0]["ms_per_iter"] if stage_rows else 1.0
        s5b_ms = next((r["ms_per_iter"] for r in stage_rows if r["stage_id"] == "S5b_graph_multi_legacy"), None)
        for r in stage_rows:
            r["speedup_vs_s1"] = round(s1_ms / r["ms_per_iter"], 3)
            if s5b_ms is not None:
                r["speedup_vs_legacy_graph_multi"] = round(s5b_ms / r["ms_per_iter"], 3)

        results["configs"][sim_key] = {
            "label": sim_label,
            "dt": dt,
            "n_substeps": n_sub,
            "roofline": roof,
            "stages": stage_rows,
        }
        print_summary_table(sim_key, sim_label, stage_rows, roof)

        # Incremental save after each sim config so partial progress is preserved
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"[bench] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
