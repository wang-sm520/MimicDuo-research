#!/usr/bin/env python3
"""Physics trajectory diagnostic for the 26 flip_360* clips on MuJoCo-Warp (scON & scOFF).

Compares DA_86s_s2 vs DA_86s_s0 (frozen ckpt_004000.pt) with exact eval_bones_unified.py physics parity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

GSAC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GSAC_DIR))
sys.path.insert(0, str(GSAC_DIR / "scripts"))

HERO_CLIP = "flip_360_hero_landing_003__A304"


def _load_eval_module():
    import eval_bones_unified as E  # noqa: E402
    return E


def extract_flip360_subset(bones_pt: Path, out_pt: Path) -> list[str]:
    d = torch.load(bones_pt, map_location="cpu", weights_only=False)
    names = d["names"]
    starts = d["starts"]
    lengths = d["lengths"]
    ref = d["ref"]

    idx = [i for i, n in enumerate(names) if "flip_360" in n]
    assert len(idx) == 26, f"Expected 26 flip_360* clips, got {len(idx)}"
    sub_names = [names[i] for i in idx]
    sub_lens = [int(lengths[i]) for i in idx]
    sub_starts = []
    chunks = []
    cur = 0
    for i in idx:
        s, l = int(starts[i]), int(lengths[i])
        sub_starts.append(cur)
        chunks.append(ref[s : s + l].clone())
        cur += l
    sub_ref = torch.cat(chunks, dim=0)
    torch.save({"ref": sub_ref, "names": sub_names, "starts": sub_starts, "lengths": sub_lens}, out_pt)
    return sub_names


def rot_to_yaw_deg(R: torch.Tensor) -> torch.Tensor:
    # Heading yaw around world Z from body +X projected onto world XY: atan2(R[1,0], R[0,0])
    return torch.atan2(R[..., 1, 0], R[..., 0, 0]) * (180.0 / math.pi)


def rot_to_pitch_deg(R: torch.Tensor) -> torch.Tensor:
    # World-frame body pitch (nose up/down): asin(-R[2,0])
    return torch.asin(torch.clamp(-R[..., 2, 0], -1.0, 1.0)) * (180.0 / math.pi)


def rot_to_roll_deg(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[..., 2, 1], R[..., 2, 2]) * (180.0 / math.pi)


def unwrap_deg(arr: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(arr)))


@torch.inference_mode()
def rollout_subset(subset_pt: Path, ckpt_path: Path, sc_physics: bool) -> dict:
    E = _load_eval_module()
    temp_files: list[Path] = []
    try:
        env, scene_xml = E.build_eval_env(
            [str(subset_pt)],
            num_envs=26,
            method="symsapo",
            ckpt_path=ckpt_path,
            device_str="cuda:0",
            compile_mdp=False,
            self_collision_physics=sc_physics,
            temp_files=temp_files,
        )
        device = torch.device(env.device)
        adapter = E.build_adapter(env, "symsapo", ckpt_path, "ema", device)
        mdp = env.supermimic_mdp
        motion = mdp.motion
        kin = mdp.kin
        num_clips = len(motion.names)
        assert num_clips == 26

        sc_detector = E.MJWarpSelfContactDetector(
            env.backend, str(scene_xml), num_clips, device, live_physics=sc_physics
        )
        orig_update_state = env.update_state

        def _hooked(st):
            out_st = orig_update_state(st)
            sc_detector.detect()
            return out_st

        env.update_state = _hooked

        starts = motion.clip_start.clone().to(device)
        clip_lens = motion.clip_len.cpu().numpy()
        max_steps = int(clip_lens.max()) - 1

        _, reset_info = env.reset_to_frames(starts)
        current = reset_info[E.STATE_KEY]
        adapter.restart(current)

        slot_done = torch.zeros((num_clips,), dtype=torch.bool, device=device)
        zeros_action = torch.zeros((num_clips, E.NUM_JOINTS), dtype=torch.float32, device=device)

        # Store step traces on CPU (26 x ~500 floats = tiny!)
        traces: dict[str, list[np.ndarray]] = {
            "active": [], "term": [], "sc": [],
            "ori_err_deg": [], "tilt_err_deg": [], "yaw_err_deg": [],
            "pol_z": [], "ref_z": [], "xy_err_m": [],
            "pol_up_z": [], "ref_up_z": [],
            "pol_yaw_deg": [], "ref_yaw_deg": [],
            "pol_pitch_deg": [], "ref_pitch_deg": [],
            "pol_w": [], "ref_w": [],
            "pol_w_body": [], "ref_w_body": [],
            "l_mpjpe_mm": [], "g_mpjpe_mm": [], "rew": [],
        }

        try:
            for _ in range(max_steps):
                active = ~slot_done
                if not bool(active.any().item()):
                    break
                act = torch.where(active.unsqueeze(-1), adapter.act(current), zeros_action)
                state = env.step(act)
                tr = state.info[E.TRANSITION_KEY]
                current = state.info[E.STATE_KEY]

                f1 = tr["f"] + 1
                ref_p, ref_R, ref_v, ref_w, ref_q, _ = motion.ref_state(f1)
                ref_body_p, ref_body_R, _, _ = motion.body_state(f1)
                p1, R1, v1, w1, q1, qd1 = mdp.codec.unflatten(tr["s1"])
                body_p, _, _, _ = kin.forward(p1, R1, v1, w1, q1, qd1)

                delta_R = E.yaw_mat(E.matmul(R1, ref_R.transpose(-1, -2)))
                anchor = torch.cat((p1[..., :2], ref_p[..., 2:3]), dim=-1)
                ref_body_p_re = anchor.unsqueeze(-2) + E.matvec(
                    delta_R.unsqueeze(-3), ref_body_p - ref_p.unsqueeze(-2)
                )
                l_mpjpe_mm = torch.linalg.norm(body_p - ref_body_p_re, dim=-1).mean(dim=-1) * 1000.0
                g_mpjpe_mm = torch.linalg.norm(body_p - ref_body_p, dim=-1).mean(dim=-1) * 1000.0

                ori_root_rad = E._rot_angle(ref_R, R1)
                ori_err_deg = ori_root_rad * (180.0 / math.pi)

                # Tilt error: angle between body +Z axes in world frame
                cos_tilt = torch.clamp((R1[..., :, 2] * ref_R[..., :, 2]).sum(dim=-1), -1.0, 1.0)
                tilt_err_deg = torch.acos(cos_tilt) * (180.0 / math.pi)

                # Yaw error from delta_R = yaw_mat(R1 @ ref_R^T)
                yaw_err_deg = torch.atan2(delta_R[..., 1, 0], delta_R[..., 0, 0]) * (180.0 / math.pi)

                # Body-frame angular velocities: R^T @ w
                pol_w_body = torch.einsum("nji,nj->ni", R1, w1)
                ref_w_body = torch.einsum("nji,nj->ni", ref_R, ref_w)

                traces["active"].append(active.cpu().numpy())
                traces["term"].append((tr["term"] & active).cpu().numpy())
                traces["sc"].append((sc_detector.has_t & active).cpu().numpy())
                traces["ori_err_deg"].append(ori_err_deg.cpu().numpy())
                traces["tilt_err_deg"].append(tilt_err_deg.cpu().numpy())
                traces["yaw_err_deg"].append(yaw_err_deg.cpu().numpy())
                traces["pol_z"].append(p1[:, 2].cpu().numpy())
                traces["ref_z"].append(ref_p[:, 2].cpu().numpy())
                traces["xy_err_m"].append(torch.linalg.norm(p1[:, :2] - ref_p[:, :2], dim=-1).cpu().numpy())
                traces["pol_up_z"].append(R1[:, 2, 2].cpu().numpy())
                traces["ref_up_z"].append(ref_R[:, 2, 2].cpu().numpy())
                traces["pol_yaw_deg"].append(rot_to_yaw_deg(R1).cpu().numpy())
                traces["ref_yaw_deg"].append(rot_to_yaw_deg(ref_R).cpu().numpy())
                traces["pol_pitch_deg"].append(rot_to_pitch_deg(R1).cpu().numpy())
                traces["ref_pitch_deg"].append(rot_to_pitch_deg(ref_R).cpu().numpy())
                traces["pol_w"].append(w1.cpu().numpy())
                traces["ref_w"].append(ref_w.cpu().numpy())
                traces["pol_w_body"].append(pol_w_body.cpu().numpy())
                traces["ref_w_body"].append(ref_w_body.cpu().numpy())
                traces["l_mpjpe_mm"].append(l_mpjpe_mm.cpu().numpy())
                traces["g_mpjpe_mm"].append(g_mpjpe_mm.cpu().numpy())
                traces["rew"].append(tr["r"].cpu().numpy())

                slot_done.logical_or_(tr["done"] & active)
        finally:
            env.update_state = orig_update_state

        arr = {k: np.stack(v, axis=0) for k, v in traces.items()}  # (T, 26, ...)
        dt = float(E.CONTROL_DT)
        ori_thr_deg = math.degrees(float(E.STRICT_ORI_RAD))
        max_bad_allowed = int(E.STRICT_ORI_MAX_BAD_STEPS)

        per_clip = {}
        hero_trace = None
        for i, cname in enumerate(motion.names):
            act_m = arr["active"][:, i].astype(bool)
            T = int(act_m.sum())
            term = bool(arr["term"][:T, i].any())
            ori_err = arr["ori_err_deg"][:T, i]
            tilt_err = arr["tilt_err_deg"][:T, i]
            yaw_err = arr["yaw_err_deg"][:T, i]
            pol_z = arr["pol_z"][:T, i]
            ref_z = arr["ref_z"][:T, i]
            xy_err = arr["xy_err_m"][:T, i]
            pol_up = arr["pol_up_z"][:T, i]
            ref_up = arr["ref_up_z"][:T, i]
            pol_yaw = unwrap_deg(arr["pol_yaw_deg"][:T, i])
            ref_yaw = unwrap_deg(arr["ref_yaw_deg"][:T, i])
            pol_wb = arr["pol_w_body"][:T, i] * (180.0 / math.pi) * dt  # deg per step in body frame [roll, pitch, yaw]
            ref_wb = arr["ref_w_body"][:T, i] * (180.0 / math.pi) * dt
            pol_w = arr["pol_w"][:T, i] * (180.0 / math.pi) * dt
            ref_w = arr["ref_w"][:T, i] * (180.0 / math.pi) * dt
            cum_pol_wb = np.cumsum(pol_wb, axis=0)
            cum_ref_wb = np.cumsum(ref_wb, axis=0)
            cum_pol_w = np.cumsum(pol_w, axis=0)
            cum_ref_w = np.cumsum(ref_w, axis=0)
            sc_steps = arr["sc"][:T, i].astype(bool)
            l_mpjpe = arr["l_mpjpe_mm"][:T, i]
            g_mpjpe = arr["g_mpjpe_mm"][:T, i]
            rew = arr["rew"][:T, i]

            bad_mask = ori_err > ori_thr_deg
            bad_idx = np.where(bad_mask)[0]
            ori_bad_steps = int(bad_mask.sum())
            strict_ok = (not term) and (ori_bad_steps <= max_bad_allowed)

            # Define airborne / flip phase from reference: ref_z > baseline + 0.15 OR ref_up < 0.7 OR |ref_w| > 200 deg/s
            base_z = float(np.percentile(ref_z[: min(30, T)], 50))
            ref_speed_dps = np.linalg.norm(arr["ref_w"][:T, i], axis=-1) * (180.0 / math.pi)
            air_mask = (ref_z > base_z + 0.15) | (ref_up < 0.7) | (ref_speed_dps > 200.0)
            air_idx = np.where(air_mask)[0]
            air_start = int(air_idx[0]) if len(air_idx) else -1
            air_end = int(air_idx[-1]) if len(air_idx) else -1

            # Where do bad steps fall?
            bad_in_air = int((bad_mask & air_mask).sum())
            bad_post_air = int((bad_mask & (np.arange(T) > air_end)).sum()) if air_end >= 0 else 0
            bad_pre_air = int((bad_mask & (np.arange(T) < air_start)).sum()) if air_start >= 0 else 0

            # Also check end-of-clip / post-flip net unwrapped rotation vs reference
            max_ori_t = int(np.argmax(ori_err))
            # During bad steps, what dominates: tilt_err or |yaw_err|?
            if ori_bad_steps > 0:
                mean_tilt_bad = float(tilt_err[bad_mask].mean())
                mean_abs_yaw_bad = float(np.abs(yaw_err[bad_mask]).mean())
                max_tilt_bad = float(tilt_err[bad_mask].max())
                max_abs_yaw_bad = float(np.abs(yaw_err[bad_mask]).max())
                mean_dz_bad = float((pol_z[bad_mask] - ref_z[bad_mask]).mean())
                min_pol_up_bad = float(pol_up[bad_mask].min())
                min_ref_up_bad = float(ref_up[bad_mask].min())
                bad_t_range = [int(bad_idx[0]), int(bad_idx[-1])]
            else:
                mean_tilt_bad = mean_abs_yaw_bad = max_tilt_bad = max_abs_yaw_bad = mean_dz_bad = 0.0
                min_pol_up_bad = float(pol_up.min())
                min_ref_up_bad = float(ref_up.min())
                bad_t_range = []

            norm_ret = float(rew.sum() / ((int(clip_lens[i]) - 1) * E.MAX_STEP_REWARD))
            entry = {
                "steps": T,
                "clip_len": int(clip_lens[i]),
                "failed": term,
                "strict_success": strict_ok,
                "norm_return": round(norm_ret, 6),
                "ori_bad_steps": ori_bad_steps,
                "bad_t_range": bad_t_range,
                "air_t_range": [air_start, air_end],
                "bad_phase_counts": {"pre": bad_pre_air, "air": bad_in_air, "post": bad_post_air},
                "sc_steps": int(sc_steps.sum()),
                "sc_during_bad": int((sc_steps & bad_mask).sum()),
                "l_mpjpe_mm": round(float(l_mpjpe.mean()), 2),
                "g_mpjpe_mm": round(float(g_mpjpe.mean()), 2),
                "ori_err_max_deg": round(float(ori_err.max()), 2),
                "ori_err_max_t": max_ori_t,
                "tilt_err_max_deg": round(float(tilt_err.max()), 2),
                "abs_yaw_err_max_deg": round(float(np.abs(yaw_err).max()), 2),
                "during_bad_mean_tilt_deg": round(mean_tilt_bad, 2),
                "during_bad_mean_abs_yaw_deg": round(mean_abs_yaw_bad, 2),
                "during_bad_mean_dz_m": round(mean_dz_bad, 4),
                "min_ref_up_z": round(float(ref_up.min()), 3),
                "min_pol_up_z": round(float(pol_up.min()), 3),
                "max_ref_z_m": round(float(ref_z.max()), 3),
                "max_pol_z_m": round(float(pol_z.max()), 3),
                "net_ref_yaw_deg": round(float(ref_yaw[-1] - ref_yaw[0]), 1),
                "net_pol_yaw_deg": round(float(pol_yaw[-1] - pol_yaw[0]), 1),
                "net_ref_body_rot_deg": [round(float(x), 1) for x in cum_ref_wb[-1]],
                "net_pol_body_rot_deg": [round(float(x), 1) for x in cum_pol_wb[-1]],
                "net_ref_world_rot_deg": [round(float(x), 1) for x in cum_ref_w[-1]],
                "net_pol_world_rot_deg": [round(float(x), 1) for x in cum_pol_w[-1]],
                "peak_abs_ref_body_rot_deg": [round(float(x), 1) for x in np.max(np.abs(cum_ref_wb), axis=0)],
                "peak_abs_pol_body_rot_deg": [round(float(x), 1) for x in np.max(np.abs(cum_pol_wb), axis=0)],
                "max_abs_dz_m": round(float(np.max(np.abs(pol_z - ref_z))), 4),
                "mean_xy_err_m": round(float(xy_err.mean()), 4),
                "final_ori_err_deg": round(float(ori_err[-1]), 2),
                "final_abs_yaw_err_deg": round(float(abs(yaw_err[-1])), 2),
            }
            per_clip[cname] = entry

            if cname == HERO_CLIP:
                # Compact timeline: every 5 steps plus every 2nd step around airborne/bad window
                keep_t = set(range(0, T, 5))
                if air_start >= 0:
                    for tt in range(max(0, air_start - 10), min(T, air_end + 25), 2):
                        keep_t.add(tt)
                if len(bad_idx) > 0:
                    for tt in range(max(0, int(bad_idx[0]) - 5), min(T, int(bad_idx[-1]) + 10), 2):
                        keep_t.add(tt)
                keep_t.add(T - 1)
                hero_trace = [
                    {
                        "t": int(tt),
                        "time_s": round(tt * dt, 2),
                        "ori_err_deg": round(float(ori_err[tt]), 1),
                        "tilt_err_deg": round(float(tilt_err[tt]), 1),
                        "yaw_err_deg": round(float(yaw_err[tt]), 1),
                        "ref_z": round(float(ref_z[tt]), 3),
                        "pol_z": round(float(pol_z[tt]), 3),
                        "ref_up_z": round(float(ref_up[tt]), 3),
                        "pol_up_z": round(float(pol_up[tt]), 3),
                        "ref_yaw": round(float(ref_yaw[tt] - ref_yaw[0]), 1),
                        "pol_yaw": round(float(pol_yaw[tt] - pol_yaw[0]), 1),
                        "ref_body_pitch_cum": round(float(cum_ref_wb[tt, 1]), 1),
                        "pol_body_pitch_cum": round(float(cum_pol_wb[tt, 1]), 1),
                        "ref_body_roll_cum": round(float(cum_ref_wb[tt, 0]), 1),
                        "pol_body_roll_cum": round(float(cum_pol_wb[tt, 0]), 1),
                        "ref_body_yaw_cum": round(float(cum_ref_wb[tt, 2]), 1),
                        "pol_body_yaw_cum": round(float(cum_pol_wb[tt, 2]), 1),
                        "l_mpjpe_mm": round(float(l_mpjpe[tt]), 1),
                        "sc": bool(sc_steps[tt]),
                    }
                    for tt in sorted(keep_t)
                ]

        # Aggregate across all 26 clips
        vals = list(per_clip.values())
        agg = {
            "n_clips": len(vals),
            "n_failed": sum(1 for v in vals if v["failed"]),
            "n_strict_pass": sum(1 for v in vals if v["strict_success"]),
            "ori_bad_steps_mean": round(float(np.mean([v["ori_bad_steps"] for v in vals])), 2),
            "ori_bad_steps_min": int(min(v["ori_bad_steps"] for v in vals)),
            "ori_bad_steps_max": int(max(v["ori_bad_steps"] for v in vals)),
            "l_mpjpe_mm_mean": round(float(np.mean([v["l_mpjpe_mm"] for v in vals])), 2),
            "g_mpjpe_mm_mean": round(float(np.mean([v["g_mpjpe_mm"] for v in vals])), 2),
            "ori_err_max_deg_mean": round(float(np.mean([v["ori_err_max_deg"] for v in vals])), 2),
            "tilt_err_max_deg_mean": round(float(np.mean([v["tilt_err_max_deg"] for v in vals])), 2),
            "abs_yaw_err_max_deg_mean": round(float(np.mean([v["abs_yaw_err_max_deg"] for v in vals])), 2),
            "during_bad_mean_tilt_deg": round(float(np.mean([v["during_bad_mean_tilt_deg"] for v in vals if v["ori_bad_steps"] > 0] or [0.0])), 2),
            "during_bad_mean_abs_yaw_deg": round(float(np.mean([v["during_bad_mean_abs_yaw_deg"] for v in vals if v["ori_bad_steps"] > 0] or [0.0])), 2),
            "min_ref_up_z_mean": round(float(np.mean([v["min_ref_up_z"] for v in vals])), 3),
            "min_pol_up_z_mean": round(float(np.mean([v["min_pol_up_z"] for v in vals])), 3),
            "max_ref_z_m_mean": round(float(np.mean([v["max_ref_z_m"] for v in vals])), 3),
            "max_pol_z_m_mean": round(float(np.mean([v["max_pol_z_m"] for v in vals])), 3),
            "max_abs_dz_m_mean": round(float(np.mean([v["max_abs_dz_m"] for v in vals])), 4),
            "bad_phase_totals": {
                k: sum(v["bad_phase_counts"][k] for v in vals) for k in ("pre", "air", "post")
            },
            "mean_abs_net_ref_yaw_deg": round(float(np.mean([abs(v["net_ref_yaw_deg"]) for v in vals])), 1),
            "mean_abs_net_pol_yaw_deg": round(float(np.mean([abs(v["net_pol_yaw_deg"]) for v in vals])), 1),
            "mean_abs_net_ref_body_rot_deg": [round(float(np.mean([abs(v["net_ref_body_rot_deg"][a]) for v in vals])), 1) for a in range(3)],
            "mean_abs_net_pol_body_rot_deg": [round(float(np.mean([abs(v["net_pol_body_rot_deg"][a]) for v in vals])), 1) for a in range(3)],
            "mean_peak_ref_body_rot_deg": [round(float(np.mean([v["peak_abs_ref_body_rot_deg"][a] for v in vals])), 1) for a in range(3)],
            "mean_peak_pol_body_rot_deg": [round(float(np.mean([v["peak_abs_pol_body_rot_deg"][a] for v in vals])), 1) for a in range(3)],
            "final_ori_err_deg_mean": round(float(np.mean([v["final_ori_err_deg"] for v in vals])), 2),
        }
        del env, adapter
        torch.cuda.empty_cache()
        return {"aggregate": agg, "hero_clip": per_clip[HERO_CLIP], "hero_trace": hero_trace, "per_clip": per_clip}
    finally:
        for tf in temp_files:
            tf.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bones-pt", type=Path, required=True, help="Path to bones_seed_129514_compact.pt")
    ap.add_argument("--ckpt-s2", type=Path, required=True, help="Path to DA_86s_s2 checkpoint (.pt)")
    ap.add_argument("--ckpt-s0", type=Path, required=True, help="Path to DA_86s_s0 reference checkpoint (.pt)")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON path (e.g. docs/flip_360_diagnostic.json)")
    args = ap.parse_args()
    E = _load_eval_module()
    t0 = time.time()
    out_path = args.out
    ckpts = {"DA_86s_s2": args.ckpt_s2, "DA_86s_s0": args.ckpt_s0}
    with tempfile.TemporaryDirectory(prefix="flip360_") as td:
        sub_pt = Path(td) / "flip360_26.pt"
        clip_names = extract_flip360_subset(args.bones_pt, sub_pt)
        print(f"[diag] Extracted {len(clip_names)} flip_360* clips in {time.time()-t0:.1f}s", flush=True)

        results = {
            "meta": {
                "n_clips": len(clip_names),
                "hero_clip": HERO_CLIP,
                "strict_ori_rad": float(E.STRICT_ORI_RAD),
                "strict_ori_deg": round(math.degrees(float(E.STRICT_ORI_RAD)), 3),
                "strict_ori_max_bad_steps": int(E.STRICT_ORI_MAX_BAD_STEPS),
                "control_dt": float(E.CONTROL_DT),
                "clip_names": clip_names,
            },
            "runs": {},
        }
        for label, ck in ckpts.items():
            for sc_mode, sc_flag in (("mjwarp_scON", True), ("mjwarp_scOFF", False)):
                key = f"{label}__{sc_mode}"
                t1 = time.time()
                print(f"[diag] Running {key}...", flush=True)
                res = rollout_subset(sub_pt, ck, sc_flag)
                results["runs"][key] = res
                a = res["aggregate"]
                h = res["hero_clip"]
                print(
                    f"[diag] {key} ({time.time()-t1:.1f}s): fail={a['n_failed']}/26 strict={a['n_strict_pass']}/26 "
                    f"bad_steps={a['ori_bad_steps_mean']} [{a['ori_bad_steps_min']}-{a['ori_bad_steps_max']}] "
                    f"phase={a['bad_phase_totals']} tilt_bad={a['during_bad_mean_tilt_deg']}deg yaw_bad={a['during_bad_mean_abs_yaw_deg']}deg "
                    f"min_up(ref/pol)={a['min_ref_up_z_mean']}/{a['min_pol_up_z_mean']} "
                    f"net_body_rot(ref/pol)={a['mean_abs_net_ref_body_rot_deg']}/{a['mean_abs_net_pol_body_rot_deg']} | "
                    f"HERO: bad={h['ori_bad_steps']} mpjpe={h['l_mpjpe_mm']}mm max_ori={h['ori_err_max_deg']}deg "
                    f"min_up(r/p)={h['min_ref_up_z']}/{h['min_pol_up_z']} net_body(r/p)={h['net_ref_body_rot_deg']}/{h['net_pol_body_rot_deg']}",
                    flush=True,
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[diag] Wrote {out_path} ({out_path.stat().st_size/1024:.1f} KB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
