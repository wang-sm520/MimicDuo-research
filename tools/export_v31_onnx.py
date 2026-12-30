#!/usr/bin/env python3
"""Export MimicDuo v3.1+ checkpoint (.pt) -> deployable ONNX + deploy_meta.json.

Matches the exact 1,704-D MimicDuoV31Bundle contract used by deploy_v31/runtime.py
and real Unitree G1 live deployment.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1cuda.task_ops import _G1CudaModelHeader, _extract_robot_vectors_from_baked
from gsac.networks import FlashSACActor

G1_SDK_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

OFFICIAL_FIXSTAND_POSE = [
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0,
    0.0, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0,
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class V31OnnxActor(nn.Module):
    def __init__(
        self,
        actor: FlashSACActor,
        obs_mean: torch.Tensor | None,
        obs_inv_std: torch.Tensor | None,
        obs_clip: float,
        action_head_beta: float,
        action_range: float,
    ):
        super().__init__()
        self.actor = actor
        self.has_norm = obs_mean is not None and obs_inv_std is not None
        if self.has_norm:
            self.register_buffer("obs_mean", obs_mean.float())
            self.register_buffer("obs_inv_std", obs_inv_std.float())
        self.obs_clip = float(obs_clip)
        self.beta = float(action_head_beta)
        self.action_range = float(action_range)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        if self.has_norm:
            x = torch.clamp((x - self.obs_mean) * self.obs_inv_std, -self.obs_clip, self.obs_clip)
        enc = self.actor._encode(x, training=False)
        mean, _ = self.actor.predictor.get_mean_and_log_std(enc)
        if self.beta == 0.0:
            a = torch.tanh(mean)
        elif self.beta == 1.0:
            a = mean
        else:
            a = (1.0 - self.beta) * torch.tanh(mean) + self.beta * mean
        return a * self.action_range


DEFAULT_PI_BODY_TREE: dict[str, Any] = json.loads('{"parent":[-1,0,1,2,3,4,5,0,7,8,9,10,11,0,13,14,15,16,17,18,19,20,21,15,23,24,25,26,27,28],"axis_id":[0,1,0,2,1,1,0,1,0,2,1,1,0,2,0,1,1,0,2,1,0,1,2,1,0,2,1,0,1,2],"p2j_pos":[[0.0,0.0,0.0],[0.0,0.06445199996232986,-0.10270000249147415],[0.0,0.052000001072883606,-0.03046499937772751],[0.025001000612974167,0.0,-0.12411999702453613],[-0.0782729983329773,0.0021488999482244253,-0.17734000086784363],[0.0,-9.444500028621405e-05,-0.30000999569892883],[0.0,0.0,-0.01755799911916256],[0.0,-0.06445199996232986,-0.10270000249147415],[0.0,-0.052000001072883606,-0.03046499937772751],[0.025001000612974167,0.0,-0.12411999702453613],[-0.0782729983329773,-0.0021488999482244253,-0.17734000086784363],[0.0,9.444500028621405e-05,-0.30000999569892883],[0.0,0.0,-0.01755799911916256],[0.0,0.0,0.0],[-0.003963499795645475,0.0,0.04399999976158142],[0.0,0.0,0.0],[0.00395630020648241,0.10022000223398209,0.2477799952030182],[0.0,0.03799999877810478,-0.013830999843776226],[0.0,0.006240000016987324,-0.10320000350475311],[0.015783000737428665,0.0,-0.08051799982786179],[0.10000000149011612,0.001887909951619804,-0.009999999776482582],[0.03799999877810478,0.0,0.0],[0.04600000008940697,0.0,0.0],[0.00395630020648241,-0.10021000355482101,0.2477799952030182],[0.0,-0.03799999877810478,-0.013830999843776226],[0.0,-0.006240000016987324,-0.10320000350475311],[0.015783000737428665,0.0,-0.08051799982786179],[0.10000000149011612,-0.001887909951619804,-0.009999999776482582],[0.03799999877810478,0.0,0.0],[0.04600000008940697,0.0,0.0]],"p2j_quat":[[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,-0.08733857423067093,0.0,0.9961786866188049],[0.0,0.0,0.0,1.0],[0.0,0.08733857423067093,0.0,0.9961786866188049],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,-0.08733857423067093,0.0,0.9961786866188049],[0.0,0.0,0.0,1.0],[0.0,0.08733857423067093,0.0,0.9961786866188049],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.13920101523399353,1.3872201634512749e-05,-9.868681081570685e-05,0.9902641177177429],[-0.1391720324754715,0.0,0.0,0.9902682304382324],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[-0.13920101523399353,1.3872201634512749e-05,9.868681081570685e-05,0.9902641177177429],[0.1391720324754715,0.0,0.0,0.9902682304382324],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0],[0.0,0.0,0.0,1.0]],"bm_link_ids":[2,4,6,8,10,12,14,17,19,21,24,26,28,31],"bm_body_indices":[0,2,4,6,8,10,12,15,17,19,22,24,26,29]}')


def _extract_pi_body_tree(template_meta: Path | None) -> dict[str, Any]:
    if template_meta is not None and template_meta.is_file():
        meta = json.loads(template_meta.read_text(encoding="utf-8"))
        if "pi_body_tree" in meta:
            return meta["pi_body_tree"]
    return DEFAULT_PI_BODY_TREE


def export_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    *,
    baked_model: Path | None = None,
    use_ema: bool = True,
    template_meta: Path | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    args_d = ckpt.get("args", {}) or {}
    cfg_d = ckpt.get("cfg", {}) or {}
    arch_d = ckpt.get("actor_arch", None) or cfg_d.get("actor_arch", {}) or {}

    input_dim = int(arch_d.get("actor_input_dim", 1704))
    hidden_dims = arch_d.get("actor_hidden_dims", cfg_d.get("actor_hidden_dims", [2048, 1024, 512, 256]))
    hidden_dims = tuple(int(x) for x in hidden_dims) if hidden_dims else None
    goal_enc_hidden = arch_d.get("goal_enc_hidden", cfg_d.get("goal_enc_hidden", [512, 256]))
    goal_enc_hidden = tuple(int(x) for x in goal_enc_hidden) if goal_enc_hidden else ()

    actor = FlashSACActor(
        num_blocks=int(arch_d.get("actor_num_blocks", cfg_d.get("actor_num_blocks", 0))),
        input_dim=input_dim,
        hidden_dim=int(arch_d.get("actor_hidden", cfg_d.get("actor_hidden", 2048))),
        action_dim=29,
        norm_type=str(arch_d.get("norm_type", cfg_d.get("norm_type", "ln"))),
        emb_norm_type=str(arch_d.get("emb_norm_type", "rms")),
        act=str(arch_d.get("actor_act", cfg_d.get("actor_act", "silu"))),
        log_std_min=float(arch_d.get("log_std_min", cfg_d.get("log_std_min", -5.0))),
        log_std_max=float(arch_d.get("log_std_max", cfg_d.get("log_std_max", 0.5))),
        mean_scale=float(arch_d.get("actor_mean_scale", cfg_d.get("actor_mean_scale", 0.25))),
        goal_dim=int(arch_d.get("goal_dim", cfg_d.get("goal_dim", 544))),
        goal_enc_dim=int(arch_d.get("goal_enc_dim", cfg_d.get("goal_enc_dim", 64))),
        goal_enc_hidden=goal_enc_hidden,
        goal_skip_dim=int(arch_d.get("goal_skip_dim", 204)),
        hidden_dims=hidden_dims,
        action_head_beta=float(arch_d.get("action_head_beta", cfg_d.get("action_head_beta", 1.0))),
    )

    actor_key = "eval_actor" if (use_ema and "eval_actor" in ckpt and ckpt["eval_actor"] is not None) else "actor"
    actor.load_state_dict(ckpt[actor_key], strict=True)
    actor.eval()

    obs_norm = ckpt.get("actor_obs_norm", None)
    obs_mean = None
    obs_inv_std = None
    obs_eps = float(args_d.get("obs_norm_eps", 0.01))
    obs_clip = 10.0
    obs_count = 0.0
    inv_std_src = "none"
    if obs_norm is not None:
        obs_mean = torch.as_tensor(obs_norm["mean"], dtype=torch.float32).reshape(-1)
        obs_count = float(obs_norm.get("count", 0.0))
        if "inv_std" in obs_norm and obs_norm["inv_std"] is not None:
            obs_inv_std = torch.as_tensor(obs_norm["inv_std"], dtype=torch.float32).reshape(-1)
            inv_std_src = "checkpoint_inv_std"
        else:
            var = torch.as_tensor(obs_norm["var"], dtype=torch.float32).reshape(-1)
            obs_inv_std = torch.rsqrt(torch.clamp(var, min=0.0) + obs_eps * obs_eps)
            inv_std_src = "computed_from_var"
        if bool(args_d.get("pi_body_no_norm", False)):
            # pi_body slice [936:1160] stays unnormalized if trained with --pi-body-no-norm
            obs_mean = obs_mean.clone()
            obs_inv_std = obs_inv_std.clone()
            obs_mean[936:1160] = 0.0
            obs_inv_std[936:1160] = 1.0

    action_range = float(args_d.get("action_range", 2.0))
    action_head_beta = float(arch_d.get("action_head_beta", args_d.get("action_head_beta", 1.0)))
    action_prior_rho = float(args_d.get("action_prior_rho", 0.0))

    wrapper = V31OnnxActor(
        actor=actor,
        obs_mean=obs_mean,
        obs_inv_std=obs_inv_std,
        obs_clip=obs_clip,
        action_head_beta=action_head_beta,
        action_range=action_range,
    ).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "policy.onnx"
    dummy = torch.zeros((1, input_dim), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["obs"],
            output_names=["action_nm"],
            dynamic_axes=None,
        )

    # Gate 1 numerical parity check
    rng = np.random.default_rng(42)
    test_obs = rng.standard_normal((150, input_dim)).astype(np.float32)
    if obs_mean is not None:
        test_obs = test_obs * 0.5 + obs_mean.numpy()[None, :]
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(test_obs)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = np.vstack([sess.run(["action_nm"], {"obs": test_obs[i : i + 1]})[0] for i in range(len(test_obs))])
    max_err = float(np.max(np.abs(pt_out - ort_out)))
    mean_err = float(np.mean(np.abs(pt_out - ort_out)))
    if max_err >= 1e-4:
        raise RuntimeError(f"ONNX parity gate failed: max_abs_err={max_err:.3e}")

    # Resolve baked model
    if baked_model is None:
        gm = args_d.get("g1_model", "")
        cand = Path(gm) if gm else ROOT / "baked" / "g1_supermimic.bin"
        if not cand.exists():
            cand = ROOT / "baked" / Path(gm).name
        if not cand.exists():
            cand = ROOT / "baked" / "g1_supermimic.bin"
        baked_model = cand
    raw = baked_model.read_bytes()
    hdr = _G1CudaModelHeader.from_buffer_copy(raw[: ctypes.sizeof(_G1CudaModelHeader)])
    vecs = _extract_robot_vectors_from_baked(raw)
    kp = [float(hdr.act_kp[i]) for i in range(29)]
    kd = [float(hdr.act_kv[i]) for i in range(29)]
    fmin = [float(hdr.act_fmin[i]) for i in range(29)]
    fmax = [float(hdr.act_fmax[i]) for i in range(29)]
    lim_lo = [float(hdr.lim_lo[i]) for i in range(29)]
    lim_hi = [float(hdr.lim_hi[i]) for i in range(29)]

    onnx_sha = _sha256_file(onnx_path)
    meta = {
        "schema_version": 2,
        "bundle_format": "mimicduo1704",
        "name": name or ckpt_path.stem,
        "ckpt_path": str(ckpt_path.resolve()),
        "baked_model_path": str(baked_model.resolve()),
        "baked_model": str(baked_model.resolve()),
        "baked_model_sha256": _sha256_file(baked_model),
        "policy_onnx": "policy.onnx",
        "onnx_file": "policy.onnx",
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": onnx_sha,
        "policy_onnx_sha256": onnx_sha,
        "sha256": {"policy.onnx": onnx_sha},
        "source_checkpoint": ckpt_path.name,
        "source_checkpoint_sha256": _sha256_file(ckpt_path),
        "source_iter": int(ckpt.get("iter", 0)),
        "policy_mode_requested": "ema" if use_ema else "raw",
        "policy_mode_resolved": "ema" if actor_key == "eval_actor" else "raw",
        "actor_key": actor_key,
        "actor_obs_mode": "deployable",
        "ori_mode": "full6d",
        "imu_mode": "pelvis",
        "imu_frame": "pelvis",
        "root_anchor_mode": str(cfg_d.get("root_anchor_mode", "pelvis")),
        "obs_hist": int(args_d.get("obs_hist", 10)),
        "goal_steps": int(args_d.get("goal_steps", 8)),
        "goal_offsets": list(cfg_d.get("goal_offsets", [0, 1, 2, 3, 8, 16, 28, 44])),
        "pi_body_dim": 224,
        "pi_body_no_norm": bool(args_d.get("pi_body_no_norm", False)),
        "pi_skip": int(args_d.get("pi_skip", 3)),
        "goal_enc_dim": int(arch_d.get("goal_enc_dim", 64)),
        "goal_skip_dim": int(arch_d.get("goal_skip_dim", 204)),
        "input_dim": input_dim,
        "obs_dim": input_dim,
        "action_dim": 29,
        "fps": 50.0,
        "control_dt": 0.02,
        "residual_action": bool(args_d.get("residual_action", True)),
        "action_range": action_range,
        "action_head_beta": action_head_beta,
        "action_prior_rho": action_prior_rho,
        "has_obs_norm": obs_mean is not None,
        "obs_norm_eps": obs_eps,
        "obs_norm_clip": obs_clip,
        "obs_norm_count": obs_count,
        "obs_norm_inv_std_source": inv_std_src,
        "obs_norm_mean": obs_mean.tolist() if obs_mean is not None else [],
        "obs_norm_inv_std": obs_inv_std.tolist() if obs_inv_std is not None else [],
        "opset_version": 17,
        "onnx_input_name": "obs",
        "onnx_input_shape": [1, input_dim],
        "onnx_output_name": "action_nm",
        "onnx_output_shape": [1, 29],
        "joint_names_sdk": G1_SDK_JOINT_NAMES,
        "kp_sdk": kp,
        "kd_sdk": kd,
        "effort_sdk": fmax,
        "fmin_sdk": fmin,
        "fmax_sdk": fmax,
        "lim_lo_sdk": lim_lo,
        "lim_hi_sdk": lim_hi,
        "action_scale_sdk": [float(x) for x in vecs["action_scale"]],
        "q0_sdk": [float(x) for x in vecs["q0"]],
        "ctrl_lo_sdk": [float(x) for x in vecs["ctrl_lo"]],
        "ctrl_hi_sdk": [float(x) for x in vecs["ctrl_hi"]],
        "soft_lo_sdk": [float(x) for x in vecs["soft_lo"]],
        "soft_hi_sdk": [float(x) for x in vecs["soft_hi"]],
        "fixstand_q_sdk": OFFICIAL_FIXSTAND_POSE,
        "pi_body_tree": _extract_pi_body_tree(template_meta),
        "gate1_num_samples": 150,
        "gate1_max_abs_err": max_err,
        "gate1_mean_abs_err": mean_err,
        "gate1_passed": True,
        "sim_dt": float(args_d.get("g1_dt", 0.005)),
        "sim_substeps": int(args_d.get("g1_substeps", 4)),
        "train_floor_friction": float(args_d.get("train_floor_friction", 0.3)),
    }
    (out_dir / "deploy_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[export_v31_onnx] OK -> {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB) | "
          f"max_err={max_err:.3e} mean_err={mean_err:.3e} | baked={baked_model.name} rho={action_prior_rho}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--baked-model", type=Path, default=None)
    ap.add_argument("--raw", action="store_true", help="Export raw actor instead of EMA eval_actor")
    ap.add_argument("--name", type=str, default=None)
    args = ap.parse_args()
    export_checkpoint(args.ckpt, args.out_dir, baked_model=args.baked_model, use_ema=not args.raw, name=args.name)


if __name__ == "__main__":
    main()
