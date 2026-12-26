#!/usr/bin/env python3
"""Unit & integration parity tests for GSAC V3 Roofline (fast_kernels, fast_nets, fast_sobolev, fast_train)."""

from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from g1cuda.task_ops import G1TaskEngine
from gsac.fast_kernels import (
    unit_ln_jvp_bwd,
    unit_ln_jvp_fwd,
)
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.fast_sobolev import FastSobolevEngine
from gsac.fast_train import FastGSACTrainer, build_parser
from gsac.networks import DEFAULT_BAKED_NABLA, FlashSACActor, FlashSACDoubleCritic, G1TrackingTask
from gsac.sobolev import compute_sobolev_critic_loss, compute_sobolev_target_grad
from gsac.train import evaluate_40_clips


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def test_fast_kernels_jvp_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    e_num, b, d = 2, 64, 128

    # UnitLayerNorm + SiLU JVP fwd & bwd vs torch.func.jvp + autograd.grad
    x = torch.randn((e_num, b, d), device=dev, requires_grad=True)
    tx = torch.randn((e_num, b, d), device=dev, requires_grad=True)
    w = torch.randn((e_num, d), device=dev, requires_grad=True)
    bi = torch.randn((e_num, d), device=dev, requires_grad=True)
    res = torch.randn((e_num, b, d), device=dev)
    tres = torch.randn((e_num, b, d), device=dev)

    def ln_silu_res(x_, w_, b_, r_):
        m = x_.mean(dim=-1, keepdim=True)
        v = ((x_ - m) ** 2).mean(dim=-1, keepdim=True)
        xn = (x_ - m) * torch.rsqrt(v + 1e-5)
        u = xn * w_[:, None, :] + b_[:, None, :]
        return r_ + F.silu(u)

    y_ref, ty_ref = torch.func.jvp(
        lambda x_, r_: ln_silu_res(x_, w, bi, r_), (x, res), (tx, tres)
    )
    gty = torch.randn_like(ty_ref)
    gy = torch.randn_like(y_ref)
    loss_ref = (y_ref * gy + ty_ref * gty).sum()
    gx_ref, gtx_ref, gw_ref, gb_ref = torch.autograd.grad(loss_ref, (x, tx, w, bi))

    # Stacked [E, 2*B, D] layout
    dx = torch.cat([x.detach(), tx.detach()], dim=1).contiguous()
    dr = torch.cat([res, tres], dim=1).contiguous()
    dy = torch.empty_like(dx)
    mean = torch.empty((e_num, b), device=dev)
    rstd = torch.empty((e_num, b), device=dev)
    unit_ln_jvp_fwd(
        dx[:, :b], dx[:, b:], w.detach(), bi.detach(), dy[:, :b], dy[:, b:], mean, rstd,
        act_silu=True, res=dr[:, :b], tres=dr[:, b:],
    )
    assert (dy[:, :b] - y_ref.detach()).abs().max().item() < 1e-4
    assert (dy[:, b:] - ty_ref.detach()).abs().max().item() < 1e-4

    dgy = torch.cat([gy, gty], dim=1).contiguous()
    dgx = torch.empty_like(dx)
    gw = torch.zeros_like(w)
    gb = torch.zeros_like(bi)
    unit_ln_jvp_bwd(
        dgy[:, :b], dgy[:, b:], dx[:, :b], dx[:, b:], w.detach(), bi.detach(), mean, rstd,
        dgx[:, :b], dgx[:, b:], gw, gb, act_silu=True,
    )
    assert _cos(dgx[:, :b], gx_ref) > 0.99999
    assert _cos(dgx[:, b:], gtx_ref) > 0.99999
    assert _cos(gw, gw_ref) > 0.99999
    assert _cos(gb, gb_ref) > 0.99999
    print("[PASS] test_fast_kernels_jvp_parity")


def test_fast_nets_sobolev_2nd_order_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(1)
    b, cobs_d, a_d, h_d = 128, 411, 29, 256
    critic_ref = FlashSACDoubleCritic(
        num_blocks=2, input_dim=cobs_d + a_d, hidden_dim=h_d,
        num_bins=101, min_v=-5.0, max_v=5.0, norm_type="ln", act="silu", device=dev,
    ).to(dev)
    critic_fast = copy.deepcopy(critic_ref).to(dev)
    tgt_fast = copy.deepcopy(critic_ref).to(dev)
    fc = FastDoubleCritic(critic_fast, tgt_fast, cobs_dim=cobs_d, action_dim=a_d)

    cobs = torch.randn((b, cobs_d), device=dev)
    act = torch.randn((b, a_d), device=dev).tanh()
    g_targ = torch.randn((b, a_d), device=dev) * 0.2
    vmask = (torch.rand((b,), device=dev) > 0.1)
    g_scale = torch.tensor(0.25, device=dev)

    # Reference FP32 create_graph=True 2nd-order Sobolev
    critic_ref.zero_grad(set_to_none=True)
    sob_loss_ref, diag_ref = compute_sobolev_critic_loss(
        critic_ref, cobs, act, g_targ, vmask,
        loss_type="huber", huber_delta=1.0, grad_scale=g_scale,
    )
    (0.45 * sob_loss_ref).backward()

    # Fast Dual-Number BF16 2nd-order Sobolev (zero create_graph!)
    ws = fc.get_workspace(b, slot=0, alloc_dual=True)
    fc.pack.zero_grad()
    loss_o = torch.zeros((), device=dev)
    cos_o = torch.zeros((), device=dev)
    gp_o = torch.zeros((), device=dev)
    gt_o = torch.zeros((), device=dev)
    fc.sobolev_huber_bwd(
        cobs.to(torch.bfloat16), act, g_targ, vmask, g_scale, ws,
        lambda_a=0.45, huber_delta=1.0,
        loss_out=loss_o, cos_out=cos_o, gpred_out=gp_o, gtarg_out=gt_o,
    )

    ref_g = torch.cat([p.grad.reshape(-1) for p in critic_ref.parameters()])
    # Match exact parameter ordering by name
    ref_map = {n: p.grad for n, p in critic_ref.named_parameters()}
    fast_map = {}
    for (n, p), gv in zip(critic_fast.named_parameters(), [None] * 100):
        pass
    # Direct pointer match from fc.pack
    ptr_to_g = {v.data_ptr(): g for v, g in zip(fc.pack.param_views_fp32, fc.pack.grad_views_fp32)}
    fast_g = torch.cat([ptr_to_g[p.data_ptr()].reshape(-1) for _, p in critic_fast.named_parameters()])

    c_sim = _cos(ref_g, fast_g)
    nr = float(fast_g.norm().item() / ref_g.norm().clamp_min(1e-8).item())
    assert c_sim > 0.999, f"Sobolev 2nd-order grad cos={c_sim:.6f}"
    assert abs(nr - 1.0) < 0.02, f"Sobolev 2nd-order grad norm ratio={nr:.5f}"
    print(f"[PASS] test_fast_nets_sobolev_2nd_order_parity (cos={c_sim:.6f}, norm_ratio={nr:.5f})")


def test_fast_sobolev_full_and_deployable_parity() -> None:
    dev = torch.device("cuda:0")
    for mode in ("full", "deployable"):
        torch.manual_seed(2)
        b, h = 64, 4
        task = G1TrackingTask(device=dev, clips=["walk1_subject1"], actor_obs_mode=mode)
        sim = G1TaskEngine(
            b, max_horizon=h, substeps=4, dt=0.005, max_iterations=12,
            device=dev, model_path=str(DEFAULT_BAKED_NABLA),
            residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
        )
        sim.warmup()
        actor = FlashSACActor(
            num_blocks=2, input_dim=task.actor_obs_dim, hidden_dim=256, action_dim=29,
            norm_type="ln", act="silu", device=dev,
        ).to(dev)
        critic = FlashSACDoubleCritic(
            num_blocks=2, input_dim=task.critic_obs_dim + 29, hidden_dim=256,
            norm_type="ln", act="silu", device=dev,
        ).to(dev)
        tgt = copy.deepcopy(critic).to(dev)
        fa = FastActor(actor)
        fc = FastDoubleCritic(critic, tgt, cobs_dim=task.critic_obs_dim, action_dim=29)
        fsob = FastSobolevEngine(
            batch_size=b, horizon=h, sim_sob=sim, task=task, fast_actor=fa, fast_critic=fc,
            gamma=0.99, kappa=3.0, with_term_penalty=True, max_episode_steps=500,
            deterministic_target_actor=True, grad_q_agg="mean",
        )

        frames = torch.randint(10, 500, (b,), device=dev)
        st = task.sample_reset_states(frames, dr=True, reset_noise=False)
        batch = {
            "q_t": st["q"], "v_t": st["v"], "ws_t": torch.zeros_like(st["v"]),
            "prev_a_t": st["prev_a"], "frame_t": st["frame"], "ep_t": st["ep"],
            "is_fresh_t": st["is_fresh"], "friction_t": st["friction"],
            "enc_bias_t": st["enc_bias"], "com_t": st["com"],
            "action": torch.randn((b, 29), device=dev).clamp(-0.5, 0.5),
        }
        g_ref, vm_ref, _ = compute_sobolev_target_grad(
            sim_sob=sim, task=task, actor=actor, target_critic=tgt,
            alpha=torch.tensor(0.01, device=dev), reward_scale=torch.tensor(0.5, device=dev),
            phys_batch=batch,
            gamma=0.99, sobolev_horizon=h, kappa=3.0, grad_q_agg="mean",
            term_penalty=(2.0, 0.08, 0.10), max_episode_steps=500, deterministic_target_actor=True,
        )
        g_fast, vm_fast = fsob.compute_target_grad(
            batch, torch.tensor(0.01, device=dev), torch.tensor(0.5, device=dev), use_snapshot=False
        )
        vm_match = float((vm_ref == vm_fast).float().mean().item())
        c_sim = _cos(g_ref[vm_ref], g_fast[vm_ref])
        assert vm_match == 1.0, f"{mode}: valid mask match {vm_match}"
        assert c_sim > 0.995, f"{mode}: Sobolev target grad cos={c_sim:.6f}"
        print(f"[PASS] test_fast_sobolev_{mode} (valid_match={vm_match:.4f}, cos={c_sim:.6f})")


def test_fast_trainer_graph_modes_and_ckpt_compat() -> None:
    ap = build_parser()
    with tempfile.TemporaryDirectory() as td:
        for mode in ("eager", "graph_single", "graph_overlap"):
            torch.manual_seed(0)
            out_dir = Path(td) / mode
            args = ap.parse_args([
                "--out", str(out_dir), "--mode", mode,
                "--clips", "walk1_subject1",
                "--num-envs", "256", "--batch-size", "256", "--updates-per-step", "4", "--policy-freq", "2",
                "--sobolev-batch", "128", "--sobolev-horizon", "4", "--lambda-a", "0.45",
                "--actor-hidden", "256", "--critic-hidden", "256",
                "--warmup-collect", "4", "--iters", "10", "--eval-every", "0", "--ckpt-every", "0",
            ])
            tr = FastGSACTrainer(args)
            tr.warmup_and_capture()
            for it in range(1, 11):
                tr.step_iter(it)
            m = tr.read_metrics()
            assert all(math.isfinite(v) for v in m.values()), f"{mode}: non-finite metric {m}"
            # Verify evaluate_40_clips & checkpoint dict compatibility
            sd = tr.state_dict_compat()
            assert "actor" in sd and "critic" in sd and "cfg" in sd
            ev = evaluate_40_clips(tr.actor_mod, tr.task, tr.sim_eval)
            assert math.isfinite(ev["eval_return"])
            print(f"[PASS] test_fast_trainer_{mode} (c_loss={m['critic_loss']:.3f}, cos={m['sobolev_cos_sim']:.3f}, ev={ev['eval_return']:.4f})")


if __name__ == "__main__":
    test_fast_kernels_jvp_parity()
    test_fast_nets_sobolev_2nd_order_parity()
    test_fast_sobolev_full_and_deployable_parity()
    test_fast_trainer_graph_modes_and_ckpt_compat()
    print("ALL FAST GSAC V3 TESTS PASSED!")
