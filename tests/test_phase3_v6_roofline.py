"""Unit tests & RTX 4090 Roofline speed check for Phase 3 GSAC-V6-Roofline upgrades:
1. Exact short n-step (n=4) return, gamma_n, next_cobs, next_aobs boundary stopping in HistRingReplay.
2. Stratified GPU 4-way tournament Prioritized Replay (uniform + hard_frac per group + live update_priorities).
3. Physics-First Dynamic Annealing device scalar (lr_mult_t) inside NorMuon & Adam with zero recapture.
4. Full GSAC-V6-Roofline CUDA Graph capture, replay, progressive horizon Stage-2 switch (H:12/16->24), and ms/it timing.
"""

from __future__ import annotations

import time
import torch

from gsac.fast_kernels import FlatGSACPack
from gsac.fast_train import FastGSACTrainer, build_parser
from gsac.hist_replay import HistRingReplay


def test_nstep_and_tournament_replay() -> None:
    dev = torch.device("cuda:0")
    W, H, C_DIM, A_DIM = 8, 12, 16, 29
    ref_last = torch.full((64,), 63, dtype=torch.int32, device=dev)
    goal_feat = torch.arange(64 * 68, dtype=torch.float32, device=dev).view(64, 68) * 1e-3

    rep = HistRingReplay(
        capacity=W * 64,
        num_envs=W,
        obs_hist=5,
        anc_a_dim=6,
        goal_steps=4,
        cobs_dim=C_DIM,
        ref_last_i32=ref_last,
        goal_feat=goal_feat,
        action_dim=A_DIM,
        store_phys=False,
        n_step=4,
        gamma=0.98,
        hard_frac=0.35,
        tourn_k=4,
        device=dev,
    )

    # Construct deterministic chunk with a termination in env 0 at k=2, truncation in env 1 at k=5, no done in env 2
    prop = torch.arange(H * W, dtype=torch.float32, device=dev).view(H, W, 1).expand(H, W, 93).to(torch.bfloat16).contiguous()
    next_prop = (prop.float() + 0.5).to(torch.bfloat16).contiguous()
    anc = torch.zeros((H, W, 6), dtype=torch.bfloat16, device=dev)
    next_anc = torch.ones((H, W, 6), dtype=torch.bfloat16, device=dev)
    cobs = torch.arange(H * W, dtype=torch.float32, device=dev).view(H, W, 1).expand(H, W, C_DIM).to(torch.bfloat16).contiguous()
    next_cobs = (cobs.float() + 100.0).to(torch.bfloat16).contiguous()
    act = torch.zeros((H, W, A_DIM), dtype=torch.float32, device=dev)
    rew = torch.ones((H, W), dtype=torch.float32, device=dev)
    done = torch.zeros((H, W), dtype=torch.bool, device=dev)
    term = torch.zeros((H, W), dtype=torch.bool, device=dev)
    trunc = torch.zeros((H, W), dtype=torch.bool, device=dev)
    done[2, 0] = True
    term[2, 0] = True
    done[5, 1] = True
    trunc[5, 1] = True
    frame_t = torch.arange(H, dtype=torch.int32, device=dev).view(H, 1).expand(H, W).contiguous()
    next_frame_t = frame_t + 1
    ep_t = torch.arange(H, dtype=torch.int32, device=dev).view(H, 1).expand(H, W).contiguous()
    ep_t[3:, 0] -= 3  # reset after done at k=2
    ep_t[6:, 1] -= 6
    arange_h = torch.arange(H, dtype=torch.int64, device=dev)
    rew_norm = torch.full((H, W), 0.9, dtype=torch.float32, device=dev)
    rew_norm[:, 3] = 0.05  # very low reward env 3 -> high prio!

    rep.add_chunk(
        prop_noisy=prop,
        next_prop_noisy=next_prop,
        anc_noisy=anc,
        next_anc_noisy=next_anc,
        cobs=cobs,
        next_cobs=next_cobs,
        action=act,
        reward=rew,
        done=done,
        trunc_boot=trunc,
        frame_t=frame_t,
        next_frame_t=next_frame_t,
        ep_t=ep_t,
        arange_h=arange_h,
        term=term,
        rew_norm=rew_norm,
    )

    gam = 0.98
    # Env 0, k=0: term at k=2 -> 3-step sum (k=0,1,2), done=1, off=2, gamma_n=gam^3, next_cobs=next_cobs[2,0]
    exp_r0 = 1.0 + gam + gam**2
    assert abs(float(rep.reward[0, 0]) - exp_r0) < 1e-5, f"got {rep.reward[0,0]} vs {exp_r0}"
    assert int(rep.nstep_off[0, 0]) == 2
    assert float(rep.done[0, 0]) == 1.0 and float(rep.trunc_boot[0, 0]) == 0.0
    assert abs(float(rep.gamma_n[0, 0]) - gam**3) < 1e-5
    assert torch.allclose(rep.next_cobs[0, 0].float(), next_cobs[2, 0].float())

    # Env 1, k=3: trunc at k=5 -> 3-step sum (k=3,4,5), done=1, trunc=1, off=2, gamma_n=gam^3
    assert abs(float(rep.reward[3, 1]) - exp_r0) < 1e-5
    assert int(rep.nstep_off[3, 1]) == 2
    assert float(rep.done[3, 1]) == 1.0 and float(rep.trunc_boot[3, 1]) == 1.0

    # Env 2, k=0: no done -> full 4-step sum (k=0,1,2,3), done=0, off=3, gamma_n=gam^4
    exp_r4 = 1.0 + gam + gam**2 + gam**3
    assert abs(float(rep.reward[0, 2]) - exp_r4) < 1e-5
    assert int(rep.nstep_off[0, 2]) == 3
    assert float(rep.done[0, 2]) == 0.0
    assert abs(float(rep.gamma_n[0, 2]) - gam**4) < 1e-5

    # Env 2, k=10: chunk ends at 11 -> 2-step sum (k=10,11), off=1, gamma_n=gam^2
    assert abs(float(rep.reward[10, 2]) - (1.0 + gam)) < 1e-5
    assert int(rep.nstep_off[10, 2]) == 1

    # Check hard-prio initialization: env 0 k=0..2 (near-fall) and env 3 (low-rew) have prio > 1.0
    assert float(rep.prio[0, 0]) > 4.5 and float(rep.prio[2, 0]) > 4.5
    assert float(rep.prio[3, 0]) < 1.5  # after reset, no failure ahead!
    assert float(rep.prio[0, 3]) > 3.0  # low reward env 3!

    # Check stratified tournament sampling across groups=4 + next_aobs exactness!
    buf = rep.allocate_batch_buffers(4 * 512, include_phys=False)
    rep.sample_into(buf, include_phys=False, groups=4)
    # Check each of the 4 groups oversamples high-prio envs (env 0 k<=2 + env 3) vs uniform baseline (~15.6%)
    for g in range(4):
        sl_t = buf["_t_idx"][g * 512 : (g + 1) * 512]
        sl_w = buf["_w_idx"][g * 512 : (g + 1) * 512]
        is_hi = ((sl_w == 0) & (sl_t <= 2)) | (sl_w == 3)
        hi_frac = float(is_hi.float().mean())
        assert hi_frac > 0.25, f"group {g} failed to oversample hard examples: hi_frac={hi_frac:.3f}"

    # Verify next_aobs newest proprio slot == next_prop[t + off_n, w]
    t0 = buf["_t_idx"].long()
    w0 = buf["_w_idx"].long()
    off0 = rep.nstep_off[t0, w0].long()
    t_end = (t0 + off0) % rep.t_ring
    exp_np = rep.next_prop_noisy[t_end, w0].float()
    got_np = buf["next_aobs"][:, 4 * 93 : 5 * 93].float()
    assert torch.allclose(got_np, exp_np, atol=1e-3), f"max diff={(got_np - exp_np).abs().max().item()}"

    # Verify update_priorities modifies prio in-place with zero sync
    rep.update_priorities(buf["_flat_idx"][:16], torch.full((16,), 10.0, device=dev), alpha=0.6)
    p_after = rep.prio.view(-1)[buf["_flat_idx"][:16]]
    assert torch.allclose(p_after, torch.full_like(p_after, 10.0**0.6), atol=1e-3)
    print("[PASS] test_nstep_and_tournament_replay")


def test_lr_mult_device_scalar() -> None:
    dev = torch.device("cuda:0")
    for opt_type, sym_blk in (("adam", False), ("normuon", False), ("normuon", True)):
        torch.manual_seed(0)
        lin1 = torch.nn.Linear(64, 64, device=dev)
        lin2 = torch.nn.Linear(64, 64, device=dev)
        lin2.load_state_dict(lin1.state_dict())
        mi = [0] if opt_type == "normuon" else None
        p1 = FlatGSACPack(list(lin1.parameters()), lr_init=1e-3, lr_peak=1e-3, lr_end=1e-4, warmup_steps=0, decay_steps=1000, opt_type=opt_type, muon_indices=mi, muon_steps=2, muon_sym_block=sym_blk)
        p2 = FlatGSACPack(list(lin2.parameters()), lr_init=1e-3, lr_peak=1e-3, lr_end=1e-4, warmup_steps=0, decay_steps=1000, opt_type=opt_type, muon_indices=mi, muon_steps=2, muon_sym_block=sym_blk)
        g = torch.randn_like(p1.g_fp32)
        p1.g_fp32.copy_(g)
        p2.g_fp32.copy_(g)
        w0 = p1.w_fp32.clone()
        mult1 = torch.tensor([1.0], device=dev)
        mult2 = torch.tensor([2.5], device=dev)
        p1.step(do_renorm=False, do_polyak=False, lr_mult_t=mult1)
        p2.step(do_renorm=False, do_polyak=False, lr_mult_t=mult2)
        d1 = (p1.w_fp32 - w0).norm().item()
        d2 = (p2.w_fp32 - w0).norm().item()
        ratio = d2 / max(d1, 1e-12)
        assert abs(ratio - 2.5) < 1e-3, f"opt={opt_type}(sym={sym_blk}): expected 2.5x step, got ratio={ratio:.4f}"
    print("[PASS] test_lr_mult_device_scalar (adam, normuon, normuon_sym_fused)")


def bench_v6_roofline_configs() -> None:
    configs = [
        ("V6_RF_W1024_H12_csob2_a512", ["--num-envs", "1024", "--sobolev-horizon", "12", "--stage2-horizon", "24", "--critic-sob-every", "2", "--actor-hidden", "512"]),
        ("V6_RF_W1024_H16_csob2_a512", ["--num-envs", "1024", "--sobolev-horizon", "16", "--stage2-horizon", "24", "--critic-sob-every", "2", "--actor-hidden", "512"]),
        ("V6_RF_W1024_H16_csob4_a512", ["--num-envs", "1024", "--sobolev-horizon", "16", "--stage2-horizon", "24", "--critic-sob-every", "4", "--actor-hidden", "512"]),
        ("V6_RF_W1024_H16_csob2_a256", ["--num-envs", "1024", "--sobolev-horizon", "16", "--stage2-horizon", "24", "--critic-sob-every", "2", "--actor-hidden", "256"]),
    ]
    common = [
        "--out", "/tmp/test_v6_rf",
        "--algo", "gsac",
        "--mode", "graph_overlap",
        "--v5-rollout-collect",
        "--v6-hybrid",
        "--v6-phys-mode", "decoupled",
        "--actor-obs-mode", "deployable",
        "--obs-hist", "5",
        "--ori-mode", "full6d",
        "--use-mberr",
        "--obs-norm",
        "--sym",
        "--critic-dist", "hlg",
        "--num-atoms", "32",
        "--opt", "normuon",
        "--muon-steps", "2",
        "--reset-sampling", "deficit",
        "--short-long-ep",
        "--sob-clip", "rms",
        "--sob-mode", "dir1st",
        "--sob-dir-k", "2",
        "--sob-keep", "8",
        "--td-lam-weight", "0.0",
        "--replay-capacity", "393216",
        "--replay-nstep", "4",
        "--replay-hard-frac", "0.35",
        "--v6-phys-first-wall-s", "150",
        "--v6-phys-lr-start-mult", "2.2",
        "--v6-sac-lr-start-mult", "0.15",
        "--critic-tau-start", "0.12",
        "--g1-dt", "0.010",
        "--g1-substeps", "2",
        "--g1-max-iters", "6",
        "--batch-size", "2048",
        "--sobolev-batch", "1024",
        "--updates-per-step", "4",
        "--policy-freq", "2",
        "--warmup-collect", "2",
    ]
    for name, extra in configs:
        args = build_parser().parse_args(common + extra)
        tr = FastGSACTrainer(args)
        cap_s = tr.warmup_and_capture()
        # Time 40 iterations
        for i in range(1, 9):
            tr.step_iter(i)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_it = 40
        for i in range(9, 9 + n_it):
            tr.step_iter(i)
        torch.cuda.synchronize()
        ms1 = 1000.0 * (time.perf_counter() - t0) / n_it
        m1 = tr.read_metrics()
        assert torch.isfinite(torch.tensor(m1["critic_loss"])), f"{name} NaN critic_loss!"
        assert torch.isfinite(torch.tensor(m1["phys_gnorm"])), f"{name} NaN phys_gnorm!"

        # Test Stage-2 progressive horizon switch (H -> 24, 5msx4 it10) on the first config!
        s2_str = ""
        if name == configs[0][0]:
            recap_s = tr.switch_stage2_physics(0.005, 4, 10, new_horizon=24)
            for i in range(1, 5):
                tr.step_iter(i)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for i in range(5, 25):
                tr.step_iter(i)
            torch.cuda.synchronize()
            ms2 = 1000.0 * (time.perf_counter() - t1) / 20
            m2 = tr.read_metrics()
            assert torch.isfinite(torch.tensor(m2["critic_loss"])), "Stage-2 NaN!"
            s2_str = f" | Stage2(5msx4 H=24): {ms2:.2f}ms/it (recap={recap_s:.2f}s)"
        print(f"[BENCH 4090] {name}: Stage1={ms1:.2f}ms/it (cap={cap_s:.2f}s) closs={m1['critic_loss']:.3f} pgn={m1['phys_gnorm']:.3f}{s2_str}", flush=True)
        del tr
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_nstep_and_tournament_replay()
    test_lr_mult_device_scalar()
    bench_v6_roofline_configs()
