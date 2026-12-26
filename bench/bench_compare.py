#!/usr/bin/env python3
"""Apples-to-Apples GPU Benchmark Suite: G1Cuda vs NablaEngine vs mjwarp vs motrixsim-gpu.

Measures forward (no-tape & with-tape), backward (analytical adjoint), and full VJP (fwd+bwd)
wall-clock latency (median & min ms) and throughput (substeps/s) across world counts
W in {512, 1024, 4096, 8192, 16384} on two standardized Unitree G1 corpora (4 x 5 ms substeps
= 1 control step = 20 ms sim time):
  - stand_noisy : 36-point coplanar foot standing with position/velocity perturbations
  - mf_s0_dyn   : real dynamic locomotion states from mjw317_mf_s0.npz (0..29 contacts/world)

Usage:
  third_party/FlashMimic/.venv/bin/python bench/bench_compare.py
  third_party/FlashMimic/.venv/bin/python bench/bench_compare.py --worlds 1024,4096,8192
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XML_PATH = ROOT / "assets" / "scene_g1_mode_b.xml"
MF_PATH = ROOT / "third_party" / "NablaEngine" / "fixtures" / "mjlab" / "mjw317_mf_s0.npz"

FLASH_PY = ROOT / "third_party" / "FlashMimic" / ".venv" / "bin" / "python"
NABLA_PY = ROOT / "third_party" / "NablaMimic" / ".venv-gpu" / "bin" / "python"
MOTRIX_PYTHONPATH = (
    "/home/user/.cache/uv/archive-v0/I7wavSNRYXlJJRp4:"
    "/home/user/.cache/uv/archive-v0/PV-2KK6KdNAIF6uE:"
    "/home/user/.cache/uv/archive-v0/esNu6GXN7etU2Ufq"
)

SUBSTEPS = 4


def make_corpus_wxyz(corpus: str, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic (q_wxyz[W,36], v[W,35], u[W,29]) float32 arrays."""
    rng = np.random.default_rng(0)
    if corpus == "stand_noisy":
        import mujoco

        mj = mujoco.MjModel.from_xml_path(str(XML_PATH))
        kid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_KEY, "stand")
        q_stand = mj.key_qpos[kid].astype(np.float32)  # wxyz
        q = np.tile(q_stand, (W, 1))
        q[:, 2] += (0.005 * rng.standard_normal(W)).astype(np.float32)
        q[:, 7:] += (0.03 * rng.standard_normal((W, 29))).astype(np.float32)
        v = (0.05 * rng.standard_normal((W, 35))).astype(np.float32)
        u = q[:, 7:].copy()
        return q, v, u
    elif corpus == "mf_s0_dyn":
        mf = np.load(str(MF_PATH))
        q_base = mf["out_qpos"].astype(np.float32)  # wxyz, (4096, 36)
        v_base = mf["out_qvel"].astype(np.float32)  # (4096, 35)
        n_src = q_base.shape[0]
        reps = (W + n_src - 1) // n_src
        q = np.tile(q_base, (reps, 1))[:W].copy()
        v = np.tile(v_base, (reps, 1))[:W].copy()
        u = q[:, 7:].copy()
        return q, v, u
    else:
        raise ValueError(f"Unknown corpus: {corpus}")


def wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = q_wxyz.copy()
    q[:, 3:7] = q_wxyz[:, [4, 5, 6, 3]]
    return q


def bench_g1cuda(corpora: list[str], worlds: list[int], warmup: int, iters: int) -> dict:
    sys.path.insert(0, str(ROOT))
    import torch
    from g1cuda import G1CudaSim

    def time_cuda(fn) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        return float(np.median(ts)), float(np.min(ts))

    out: dict = {"engine": "g1cuda", "device": torch.cuda.get_device_name(0), "results": {}}
    for corpus in corpora:
        out["results"][corpus] = {}
        for W in worlds:
            q_wxyz, v_np, u_np = make_corpus_wxyz(corpus, W)
            q0 = torch.from_numpy(wxyz_to_xyzw(q_wxyz)).cuda()
            v0 = torch.from_numpy(v_np).cuda()
            u0 = torch.from_numpy(u_np).cuda()

            sim = G1CudaSim(W, substeps=SUBSTEPS, fwd_wpb=1, adj_wpb=1)
            qo = torch.empty_like(q0)
            vo = torch.empty_like(v0)
            tape = torch.empty((SUBSTEPS, W, sim.tape_bytes_per_substep), dtype=torch.uint8, device="cuda")
            torch.manual_seed(1)
            gqo = torch.randn_like(q0)
            gvo = torch.randn_like(v0)
            gqi = torch.empty_like(q0)
            gvi = torch.empty_like(v0)
            gu = torch.empty_like(u0)

            # Seed warm-start
            sim.step_into(q0, v0, u0, qo, vo, record_tape=False)
            torch.cuda.synchronize()

            fwd_med, fwd_min = time_cuda(lambda: sim.step_into(q0, v0, u0, qo, vo, record_tape=False))
            mean_it = float(sim.last_iters.float().mean().item())
            fwd_tp_med, fwd_tp_min = time_cuda(
                lambda: sim.step_into(q0, v0, u0, qo, vo, record_tape=True, tape_u8=tape)
            )
            bwd_med, bwd_min = time_cuda(lambda: sim.adjoint_into(tape, u0, gqo, gvo, gqi, gvi, gu))
            vjp_med, vjp_min = time_cuda(
                lambda: (
                    sim.step_into(q0, v0, u0, qo, vo, record_tape=True, tape_u8=tape),
                    sim.adjoint_into(tape, u0, gqo, gvo, gqi, gvi, gu),
                )
            )

            # CUDA Graph captured fwd & vjp
            g_fwd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fwd):
                sim.step_into(q0, v0, u0, qo, vo, record_tape=False)
            fwd_g_med, fwd_g_min = time_cuda(lambda: g_fwd.replay())

            g_vjp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_vjp):
                sim.step_into(q0, v0, u0, qo, vo, record_tape=True, tape_u8=tape)
                sim.adjoint_into(tape, u0, gqo, gvo, gqi, gvi, gu)
            vjp_g_med, vjp_g_min = time_cuda(lambda: g_vjp.replay())

            # PyTorch autograd end-to-end overhead check
            def run_autograd():
                qa = q0.detach().requires_grad_(True)
                va = v0.detach().requires_grad_(True)
                ua = u0.detach().requires_grad_(True)
                q_n, v_n = sim.step(qa, va, ua)
                torch.autograd.backward((q_n, v_n), (gqo, gvo))

            ag_med, ag_min = time_cuda(run_autograd)

            out["results"][corpus][str(W)] = {
                "fwd_ms": [fwd_med, fwd_min],
                "fwd_graph_ms": [fwd_g_med, fwd_g_min],
                "fwd_tape_ms": [fwd_tp_med, fwd_tp_min],
                "bwd_ms": [bwd_med, bwd_min],
                "vjp_ms": [vjp_med, vjp_min],
                "vjp_graph_ms": [vjp_g_med, vjp_g_min],
                "autograd_vjp_ms": [ag_med, ag_min],
                "tape_bytes_per_substep": sim.tape_bytes_per_substep,
                "mean_iters": mean_it,
            }
            del sim, q0, v0, u0, qo, vo, tape, gqo, gvo, gqi, gvi, gu, g_fwd, g_vjp
            torch.cuda.empty_cache()
    return out


def bench_nabla(corpora: list[str], worlds: list[int], warmup: int, iters: int) -> dict:
    import jax
    import jax.numpy as jnp
    import nablaengine.jax_ffi as jffi

    jffi.init()
    rng_cot = np.random.default_rng(1)

    def time_jax(fn) -> tuple[float, float]:
        for _ in range(warmup):
            res = fn()
            jax.block_until_ready(res)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            res = fn()
            jax.block_until_ready(res)
            ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts)), float(np.min(ts))

    out: dict = {"engine": "nabla", "tape_bytes_per_substep": int(jffi.tape_bytes(1, 1)), "results": {}}
    for corpus in corpora:
        out["results"][corpus] = {}
        for W in worlds:
            q_np, v_np, u_np = make_corpus_wxyz(corpus, W)
            q = jnp.asarray(q_np)
            v = jnp.asarray(v_np)
            u = jnp.asarray(u_np)
            warm = jnp.zeros((W, 35), dtype=jnp.float32)
            fric = jnp.full((W,), 0.6, dtype=jnp.float32)
            com = jnp.zeros((W, 3), dtype=jnp.float32)
            gq = jnp.asarray(rng_cot.standard_normal((W, 36)).astype(np.float32))
            gv = jnp.asarray(rng_cot.standard_normal((W, 35)).astype(np.float32))

            @jax.jit
            def f_fwd(q, v, warm, u, fric, com):
                return jffi.step(q, v, warm, u, fric, com, iterations=10, substeps=SUBSTEPS, clamp_kv=1, normal=0)

            @jax.jit
            def f_fwd_tp(q, v, warm, u, fric, com):
                return jffi.forward(q, v, warm, u, fric, com, iterations=10, substeps=SUBSTEPS, tape=True)

            @jax.jit
            def f_bwd(tape, fric, com, gq, gv):
                return jffi.backward(tape, fric, com, gq, gv, substeps=SUBSTEPS, clamp_kv=1, normal=0)

            @jax.jit
            def f_vjp(q, v, warm, u, fric, com, gq, gv):
                def _s(q_, v_, u_):
                    qn, vn, _ = jffi.step(
                        q_, v_, warm, u_, fric, com, iterations=10, substeps=SUBSTEPS, clamp_kv=1, normal=0
                    )
                    return qn, vn

                _, pullback = jax.vjp(_s, q, v, u)
                return pullback((gq, gv))

            # Seed realistic warm-start
            _, _, warm_seeded = f_fwd(q, v, warm, u, fric, com)
            jax.block_until_ready(warm_seeded)

            fwd_med, fwd_min = time_jax(lambda: f_fwd(q, v, warm_seeded, u, fric, com))
            fwd_tp_med, fwd_tp_min = time_jax(lambda: f_fwd_tp(q, v, warm_seeded, u, fric, com))
            tape_res = f_fwd_tp(q, v, warm_seeded, u, fric, com)
            jax.block_until_ready(tape_res)
            tape_arr = tape_res[-1]
            bwd_med, bwd_min = time_jax(lambda: f_bwd(tape_arr, fric, com, gq, gv))
            vjp_med, vjp_min = time_jax(lambda: f_vjp(q, v, warm_seeded, u, fric, com, gq, gv))

            out["results"][corpus][str(W)] = {
                "fwd_ms": [fwd_med, fwd_min],
                "fwd_tape_ms": [fwd_tp_med, fwd_tp_min],
                "bwd_ms": [bwd_med, bwd_min],
                "vjp_ms": [vjp_med, vjp_min],
                "tape_bytes_per_substep": int(jffi.tape_bytes(1, 1)),
            }
    return out


def bench_mjwarp(corpora: list[str], worlds: list[int], warmup: int, iters: int) -> dict:
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    wp.init()

    mjm = mujoco.MjModel.from_xml_path(str(XML_PATH))
    mjm.opt.iterations = 10
    mjm.opt.ls_iterations = 10

    out: dict = {
        "engine": "mjwarp",
        "version": getattr(mjw, "__version__", "unknown"),
        "backward_supported": False,
        "results": {},
    }
    for corpus in corpora:
        out["results"][corpus] = {}
        for W in worlds:
            q_np, v_np, u_np = make_corpus_wxyz(corpus, W)
            m = mjw.put_model(mjm)
            d = mjw.make_data(mjm, nworld=W, nconmax=48, njmax=192)
            q_wp = wp.array(q_np, dtype=wp.float32)
            v_wp = wp.array(v_np, dtype=wp.float32)
            u_wp = wp.array(u_np, dtype=wp.float32)

            # Warmup eager before graph capture (compiles all Warp kernels + seeds warmstart)
            wp.copy(d.qpos, q_wp)
            wp.copy(d.qvel, v_wp)
            wp.copy(d.ctrl, u_wp)
            for _ in range(SUBSTEPS):
                mjw.step(m, d)
            wp.synchronize()

            with wp.ScopedCapture() as capture:
                wp.copy(d.qpos, q_wp)
                wp.copy(d.qvel, v_wp)
                wp.copy(d.ctrl, u_wp)
                for _ in range(SUBSTEPS):
                    mjw.step(m, d)
            graph = capture.graph

            for _ in range(warmup):
                wp.capture_launch(graph)
            wp.synchronize()

            ts = []
            for _ in range(iters):
                t0 = time.perf_counter()
                wp.capture_launch(graph)
                wp.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)

            out["results"][corpus][str(W)] = {
                "fwd_graph_ms": [float(np.median(ts)), float(np.min(ts))],
            }
            del graph, d, m, q_wp, v_wp, u_wp
    return out


def bench_motrixsim(corpora: list[str], worlds: list[int], warmup: int, iters: int) -> dict:
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    import motrixsim.gpu as mg

    out: dict = {
        "engine": "motrixsim-gpu",
        "backward_supported": False,
        "results": {},
    }
    m = mg.load_model(str(XML_PATH), max_contact_constraints=192)

    for corpus in corpora:
        out["results"][corpus] = {}
        for W in worlds:
            try:
                q_wxyz, v_np, u_np = make_corpus_wxyz(corpus, W)
                q_xyzw = wxyz_to_xyzw(q_wxyz)
                d = mg.SceneData(m, batch=W)
                q_wp = wp.array(q_xyzw, dtype=wp.float32)
                v_wp = wp.array(v_np, dtype=wp.float32)
                u_wp = wp.array(u_np, dtype=wp.float32)

                def reset_state():
                    wp.copy(d.dof_pos, q_wp)
                    wp.copy(d.dof_vel, v_wp)
                    wp.copy(d.actuator_ctrls, u_wp)

                for _ in range(max(warmup, 5)):
                    reset_state()
                    for _ in range(SUBSTEPS):
                        mg.step(m, d)
                wp.synchronize()

                n_run = min(iters, 20) if W >= 8192 else iters
                ts = []
                for _ in range(n_run):
                    reset_state()
                    wp.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(SUBSTEPS):
                        mg.step(m, d)
                    wp.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e3)

                out["results"][corpus][str(W)] = {
                    "fwd_ms": [float(np.median(ts)), float(np.min(ts))],
                }
                del d, q_wp, v_wp, u_wp
            except Exception as e:
                out["results"][corpus][str(W)] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


def run_sub(engine: str, corpora: list[str], worlds: list[int], warmup: int, iters: int) -> dict:
    env = os.environ.copy()
    if engine == "g1cuda":
        py = str(FLASH_PY)
    elif engine == "nabla":
        py = str(NABLA_PY)
    elif engine == "mjwarp":
        py = str(FLASH_PY)
    elif engine == "motrixsim":
        py = str(FLASH_PY)
        env["PYTHONPATH"] = MOTRIX_PYTHONPATH + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    else:
        raise ValueError(engine)

    cmd = [
        py,
        str(Path(__file__).resolve()),
        "--engine",
        engine,
        "--corpora",
        ",".join(corpora),
        "--worlds",
        ",".join(str(w) for w in worlds),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--json-only",
    ]
    print(f"[bench] Running {engine} ...", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[bench] {engine} FAILED (rc={proc.returncode}):\n{proc.stderr[-1500:]}", file=sys.stderr)
        raise RuntimeError(f"{engine} benchmark failed")
    # Parse last JSON line
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Could not parse JSON output from {engine}:\n{proc.stdout[-1000:]}")


def format_report(data: dict, corpora: list[str], worlds: list[int]) -> str:
    g1 = data["g1cuda"]["results"]
    nb = data["nabla"]["results"]
    mj = data["mjwarp"]["results"]
    mx = data["motrixsim"]["results"]

    lines = []
    lines.append(f"GPU: {data['g1cuda'].get('device', 'NVIDIA GPU')} | 4 x 5 ms substeps = 1 control step (20 ms sim)")
    lines.append(
        f"Tape size: G1Cuda = {g1[corpora[0]][str(worlds[0])]['tape_bytes_per_substep']} B/world/substep "
        f"vs NablaEngine = {nb[corpora[0]][str(worlds[0])]['tape_bytes_per_substep']} B/world/substep "
        f"({nb[corpora[0]][str(worlds[0])]['tape_bytes_per_substep'] / g1[corpora[0]][str(worlds[0])]['tape_bytes_per_substep']:.1f}x smaller!)"
    )

    for corpus in corpora:
        lines.append(f"\n=== Corpus: {corpus} (Forward Latency & Speedup, median ms) ===")
        hdr = f"{'W':>6s} | {'G1Cuda':>8s} | {'G1(Grph)':>8s} | {'Nabla':>8s} | {'mjwarp':>8s} | {'MotrixGPU':>9s} | {'vs Nabla':>8s} | {'vs mjw':>7s} | {'vs Mtx':>7s} | {'G1 Msub/s':>9s}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for W in worlds:
            sw = str(W)
            gf = g1[corpus][sw]["fwd_ms"][0]
            gg = g1[corpus][sw]["fwd_graph_ms"][0]
            nf = nb[corpus][sw]["fwd_ms"][0]
            mf = mj[corpus][sw]["fwd_graph_ms"][0]
            mx_entry = mx[corpus][sw]
            if "fwd_ms" in mx_entry:
                xf = mx_entry["fwd_ms"][0]
                xf_s = f"{xf:9.3f}"
                vs_mx = f"{xf / gf:6.2f}x"
            else:
                xf_s = f"{'OOM/ERR':>9s}"
                vs_mx = f"{'N/A':>7s}"
            msub = (W * SUBSTEPS) / (gf * 1e-3) / 1e6
            lines.append(
                f"{W:6d} | {gf:8.3f} | {gg:8.3f} | {nf:8.3f} | {mf:8.3f} | {xf_s} | "
                f"{nf / gf:7.2f}x | {mf / gf:6.2f}x | {vs_mx} | {msub:9.2f}"
            )

        lines.append(f"\n=== Corpus: {corpus} (Differentiable: Fwd+Tape, Backward, Full VJP, median ms) ===")
        hdr2 = (
            f"{'W':>6s} | {'G1 FwdTp':>8s} | {'Nb FwdTp':>8s} | {'G1 Bwd':>8s} | {'Nb Bwd':>8s} | "
            f"{'Bwd Spd':>7s} | {'G1 VJP':>8s} | {'G1(AG)':>8s} | {'Nb VJP':>8s} | {'VJP Spd':>7s}"
        )
        lines.append(hdr2)
        lines.append("-" * len(hdr2))
        for W in worlds:
            sw = str(W)
            gft = g1[corpus][sw]["fwd_tape_ms"][0]
            nft = nb[corpus][sw]["fwd_tape_ms"][0]
            gb = g1[corpus][sw]["bwd_ms"][0]
            nbw = nb[corpus][sw]["bwd_ms"][0]
            gv = g1[corpus][sw]["vjp_ms"][0]
            gag = g1[corpus][sw]["autograd_vjp_ms"][0]
            nv = nb[corpus][sw]["vjp_ms"][0]
            lines.append(
                f"{W:6d} | {gft:8.3f} | {nft:8.3f} | {gb:8.3f} | {nbw:8.3f} | "
                f"{nbw / gb:6.2f}x | {gv:8.3f} | {gag:8.3f} | {nv:8.3f} | {nv / gv:6.2f}x"
            )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="all", choices=["all", "g1cuda", "nabla", "mjwarp", "motrixsim"])
    ap.add_argument("--corpora", default="mf_s0_dyn,stand_noisy")
    ap.add_argument("--worlds", default="512,1024,4096,8192,16384")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--save", default=str(ROOT / "bench" / "results_rtx4090.json"))
    args = ap.parse_args()

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    worlds = [int(w.strip()) for w in args.worlds.split(",") if w.strip()]

    if args.engine != "all":
        fn = {
            "g1cuda": bench_g1cuda,
            "nabla": bench_nabla,
            "mjwarp": bench_mjwarp,
            "motrixsim": bench_motrixsim,
        }[args.engine]
        res = fn(corpora, worlds, args.warmup, args.iters)
        print(json.dumps(res), flush=True)
        return

    all_data = {}
    for eng in ["g1cuda", "nabla", "mjwarp", "motrixsim"]:
        all_data[eng] = run_sub(eng, corpora, worlds, args.warmup, args.iters)

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(all_data, indent=2))
    print(f"\n[bench] Saved full JSON results to {save_path}\n")
    print(format_report(all_data, corpora, worlds))


if __name__ == "__main__":
    main()
