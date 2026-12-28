"""Exact sagittal mirror symmetry (M = diag(1, -1, 1)) for G1 GSAC V4.

Borrowed and adapted from xmimic-v4 (``xmimic/sym.py``) for PyTorch / FlatGSACPack:
  - Actor equivariance:  pi(P_aobs * x) = P_act * pi(x)
      * mean_w / mean_bias: signed (P_act, s_act)
      * std_w  / std_bias : UNSIGNED (P_act, +1) — std is never negated!
      * hidden layers     : half-swap i <-> (i + H//2) % H, sign +1
      * embedder norm     : UnitRMSNorm with unsigned weight w[p] = w (commutes with signed P!)
  - Critic invariance:   Q(P_cobs * c, P_act * a) = Q(c, a)
      * logits_w / logits_b: invariant (ident(K), +1)
      * hidden layers      : half-swap, sign +1
      * embedder norm      : UnitRMSNorm with unsigned weight w[p] = w

Runtime overhead: ZERO forward/backward change, and ONE single 1D in-place Triton kernel
(< 0.01 ms) projecting the entire flattened gradient vector before each optimizer step!
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

# MuJoCo-verified exact G1 29-joint sagittal mirror map (M = diag(1, -1, 1))
G1_JOINT_PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,            # left leg -> right leg
    0, 1, 2, 3, 4, 5,              # right leg -> left leg
    12, 13, 14,                    # waist_yaw, waist_roll, waist_pitch
    22, 23, 24, 25, 26, 27, 28,    # left arm -> right arm
    15, 16, 17, 18, 19, 20, 21,    # right arm -> left arm
)
G1_JOINT_SIGN: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
)

# Exact mirror partner permutation among the 14 BM_BODIES links:
# [0:pelvis, 1:l_hip, 2:l_knee, 3:l_ank, 4:r_hip, 5:r_knee, 6:r_ank,
#  7:torso, 8:l_sh, 9:l_elb, 10:l_wri, 11:r_sh, 12:r_elb, 13:r_wri]
BM_BODY_PERM: tuple[int, ...] = (0, 4, 5, 6, 1, 2, 3, 7, 11, 12, 13, 8, 9, 10)

SymMap = tuple[np.ndarray, np.ndarray]


def _check_involution(m: SymMap, name: str = "") -> SymMap:
    p, s = np.asarray(m[0], dtype=np.int64), np.asarray(m[1], dtype=np.float32)
    n = len(p)
    assert np.array_equal(p[p], np.arange(n, dtype=np.int64)), f"{name}: perm is not an involution"
    assert np.array_equal(s[p], s), f"{name}: sign is not symmetric under perm"
    assert np.all((s == 1.0) | (s == -1.0)), f"{name}: sign must be +-1"
    return p, s


def ident_map(n: int, sign: tuple[float, ...] | np.ndarray | None = None) -> SymMap:
    p = np.arange(n, dtype=np.int64)
    s = np.ones(n, dtype=np.float32) if sign is None else np.asarray(sign, dtype=np.float32)
    return _check_involution((p, s), "ident")


def swap_map(n: int) -> SymMap:
    assert n % 2 == 0, f"Hidden width must be even for --sym, got {n}"
    p = (np.arange(n, dtype=np.int64) + n // 2) % n
    s = np.ones(n, dtype=np.float32)
    return _check_involution((p, s), "swap")


def cat_maps(*maps: SymMap) -> SymMap:
    ps, ss, off = [], [], 0
    for p, s in maps:
        p_arr = np.asarray(p, dtype=np.int64)
        s_arr = np.asarray(s, dtype=np.float32)
        ps.append(p_arr + off)
        ss.append(s_arr)
        off += len(p_arr)
    return _check_involution((np.concatenate(ps), np.concatenate(ss)), "cat")


def split_sym_map(sym_map: SymMap, split_idx: int) -> tuple[SymMap, SymMap]:
    """Split a block-diagonal SymMap ``[0:split_idx]`` and ``[split_idx:]`` into two valid involutions."""
    p, s = np.asarray(sym_map[0], dtype=np.int64), np.asarray(sym_map[1], dtype=np.float32)
    n = len(p)
    k = int(split_idx)
    assert 0 < k < n, f"split_idx={k} must satisfy 0 < split_idx < {n}"
    p_lo, s_lo = p[:k], s[:k]
    p_hi, s_hi = p[k:] - k, s[k:]
    assert int(p_lo.max()) < k and int(p_lo.min()) >= 0, f"SymMap crosses split boundary {k} (lower)"
    assert int(p_hi.min()) >= 0 and int(p_hi.max()) < (n - k), f"SymMap crosses split boundary {k} (upper)"
    return _check_involution((p_lo, s_lo), "split_lo"), _check_involution((p_hi, s_hi), "split_hi")


def _body_block_map(inner_signs: tuple[float, ...]) -> SymMap:
    k = len(inner_signs)
    perm, sign = [], []
    for b in range(len(BM_BODY_PERM)):
        pb = BM_BODY_PERM[b]
        for c in range(k):
            perm.append(pb * k + c)
            sign.append(inner_signs[c])
    return _check_involution((np.asarray(perm, dtype=np.int64), np.asarray(sign, dtype=np.float32)), "body")


# Primitive geometric mirror maps under M = diag(1, -1, 1)
PJ_MAP: SymMap = _check_involution(
    (np.asarray(G1_JOINT_PERM, dtype=np.int64), np.asarray(G1_JOINT_SIGN, dtype=np.float32)), "PJ"
)
PJ_UNSIGNED_MAP: SymMap = _check_involution(
    (np.asarray(G1_JOINT_PERM, dtype=np.int64), np.ones(29, dtype=np.float32)), "PJ_unsigned"
)
V3_MAP: SymMap = ident_map(3, (1.0, -1.0, 1.0))          # Polar 3D vector
W3_MAP: SymMap = ident_map(3, (-1.0, 1.0, -1.0))         # Axial / pseudovector (ang vel)
# Column-major first two columns of R: [R00, R10, R20, R01, R11, R21] under M R M
R6_COL_MAP: SymMap = ident_map(6, (1.0, -1.0, 1.0, -1.0, 1.0, -1.0))
ID1_MAP: SymMap = ident_map(1)

# Observation component maps matching csrc/g1_bm_task.cu & gsac/networks.py bit-for-bit
PROPRIO_MAP: SymMap = cat_maps(PJ_MAP, PJ_MAP, W3_MAP, V3_MAP, PJ_MAP)                # 93D
ANCHOR_REL_MAP: SymMap = cat_maps(V3_MAP, R6_COL_MAP)                                  # 9D
ANCHOR_ORI_MAP: SymMap = R6_COL_MAP                                                    # 6D
PROPRIO_ORI_MAP: SymMap = cat_maps(PROPRIO_MAP, R6_COL_MAP)                            # 99D
ROOT_ERR_MAP: SymMap = cat_maps(ID1_MAP, V3_MAP)                                       # 4D
GOAL_FRAME_MAP: SymMap = cat_maps(PJ_MAP, PJ_MAP, V3_MAP, W3_MAP, V3_MAP, ID1_MAP)    # 68D
GOAL_FRAME_73D_MAP: SymMap = cat_maps(V3_MAP, R6_COL_MAP, V3_MAP, W3_MAP, PJ_MAP, PJ_MAP)  # 73D
XI_MAP: SymMap = cat_maps(ID1_MAP, PJ_MAP, V3_MAP)                                     # 33D
MBERR_MAP: SymMap = cat_maps(
    _body_block_map((1.0, -1.0, 1.0)),                # e_bpos [14, 3] = 42D
    _body_block_map((1.0, -1.0, 1.0, -1.0, 1.0, -1.0)),  # e_bori [14, 6] = 84D
    _body_block_map((1.0, -1.0, 1.0)),                # e_blin [14, 3] = 42D
    _body_block_map((-1.0, 1.0, -1.0)),               # e_bang [14, 3] = 42D
    PJ_MAP,                                           # e_q    [29]    = 29D
)  # 239D

# Deployable local-pelvis 14-body FK decoder features (Tier-1 #2, 224D)
PI_BODY_MAP: SymMap = cat_maps(
    _body_block_map((1.0, -1.0, 1.0)),   # e_pos     [14, 3] = 42D
    _body_block_map((1.0, -1.0, 1.0)),   # e_vel     [14, 3] = 42D
    _body_block_map((1.0,)),             # h_rob     [14]    = 14D
    _body_block_map((1.0,)),             # close_rob [14]    = 14D
    _body_block_map((1.0, -1.0, 1.0)),   # x_ref     [14, 3] = 42D
    _body_block_map((1.0, -1.0, 1.0)),   # v_ref     [14, 3] = 42D
    _body_block_map((1.0,)),             # h_ref     [14]    = 14D
    _body_block_map((1.0,)),             # close_ref [14]    = 14D
)  # 224D


def build_aobs_map(
    actor_obs_mode: str,
    obs_hist: int,
    goal_steps: int,
    *,
    obs_ori_hist: bool = False,
    goal_rel_pos_full6d: bool = False,
    use_pi_body: bool = False,
) -> SymMap:
    hist_unit = PROPRIO_ORI_MAP if obs_ori_hist else PROPRIO_MAP
    goal_unit = GOAL_FRAME_73D_MAP if goal_rel_pos_full6d else GOAL_FRAME_MAP
    hist_maps = [hist_unit] * int(obs_hist)
    goal_maps = [goal_unit] * int(goal_steps)
    pi_maps = [PI_BODY_MAP] if use_pi_body else []
    if actor_obs_mode == "deployable":
        if obs_ori_hist:
            return cat_maps(*hist_maps, *pi_maps, *goal_maps)
        return cat_maps(*hist_maps, ANCHOR_ORI_MAP, *pi_maps, *goal_maps)
    return cat_maps(*hist_maps, ANCHOR_REL_MAP, ROOT_ERR_MAP, *pi_maps, *goal_maps)


build_obs_perm_sign = build_aobs_map


def build_cobs_map(
    goal_steps: int,
    use_mberr: bool,
    *,
    goal_rel_pos_full6d: bool = False,
) -> SymMap:
    goal_unit = GOAL_FRAME_73D_MAP if goal_rel_pos_full6d else GOAL_FRAME_MAP
    goal_maps = [goal_unit] * int(goal_steps)
    if use_mberr:
        return cat_maps(PROPRIO_MAP, ANCHOR_REL_MAP, ROOT_ERR_MAP, MBERR_MAP, *goal_maps, XI_MAP)
    return cat_maps(PROPRIO_MAP, ANCHOR_REL_MAP, ROOT_ERR_MAP, *goal_maps, XI_MAP)


def apply_sym_map(x: torch.Tensor, sym_map: SymMap) -> torch.Tensor:
    """Apply signed permutation ``P x`` along the last axis."""
    p = torch.as_tensor(sym_map[0], dtype=torch.long, device=x.device)
    s = torch.as_tensor(sym_map[1], dtype=x.dtype, device=x.device)
    return x.index_select(-1, p) * s


# ============================================================================
# Fused 1D Single-Launch In-Place FlatGSACPack Symmetry Projector
# ============================================================================


@triton.jit
def _sym_project_inplace_kernel(
    BUF_ptr,
    PARTNER_ptr,
    SIGN_ptr,
    SCALE_ptr,
    N,
    USE_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact in-place involution projection on flat buffer: zero races, zero extra VRAM."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    p = tl.load(PARTNER_ptr + offs, mask=mask, other=0)
    # Only canonical half (offs <= p) executes — pairs {offs, p} are strictly disjoint!
    active = mask & (offs <= p)
    s = tl.load(SIGN_ptr + offs, mask=active, other=1.0)
    f = tl.load(SCALE_ptr + offs, mask=active, other=0.5) if USE_SCALE else 0.5

    a = tl.load(BUF_ptr + offs, mask=active, other=0.0)
    b = tl.load(BUF_ptr + p, mask=active, other=0.0)
    v = f * (a + s * b)
    tl.store(BUF_ptr + offs, v, mask=active)
    diff = active & (offs < p)
    tl.store(BUF_ptr + p, s * v, mask=diff)


class FlatSymProjector:
    """Single-kernel in-place symmetry projector bound to a ``FlatGSACPack``."""

    def __init__(
        self,
        total: int,
        offsets: list[tuple[int, int, tuple[int, ...]]],
        specs: list[tuple[SymMap | None, SymMap, str]],
        device: torch.device,
    ):
        """Build flat involution lookup tables.

        Each entry in ``specs`` corresponds 1-to-1 with ``offsets`` and has the form
        ``(in_map_or_None, out_map, kind)`` where ``kind`` is one of:
          - ``"weight"``: 2D ``[out, in]`` or 3D ``[E, out, in]`` (init scale sqrt(0.5))
          - ``"bias"``  : 1D ``[out]`` or 2D ``[E, out]`` (init scale sqrt(0.5))
          - ``"norm"``  : 1D ``[D]`` or 2D ``[E, D]`` (UNSIGNED perm, init scale 0.5)
        """
        assert len(offsets) == len(specs)
        partner = np.arange(total, dtype=np.int32)
        sign = np.ones(total, dtype=np.float32)
        init_scale = np.full(total, 0.5, dtype=np.float32)
        sq05 = float(math.sqrt(0.5))

        for (start, end, shp), (mi, mo, kind) in zip(offsets, specs, strict=True):
            po, so = np.asarray(mo[0], dtype=np.int64), np.asarray(mo[1], dtype=np.float32)
            if kind == "norm":
                # Norm weights/scales must be UNSIGNED-symmetric so norm(P x) = P norm(x)
                so_eff = np.ones_like(so)
                sc = 0.5
            elif kind == "bias":
                so_eff = so
                sc = sq05
            elif kind == "weight":
                assert mi is not None
                pi, si = np.asarray(mi[0], dtype=np.int64), np.asarray(mi[1], dtype=np.float32)
                sc = sq05
                if len(shp) == 2:
                    out_d, in_d = shp
                    assert len(po) == out_d and len(pi) == in_d
                    idx_2d = np.arange(out_d * in_d, dtype=np.int64).reshape(out_d, in_d) + start
                    p_2d = idx_2d[po[:, None], pi[None, :]]
                    s_2d = so[:, None] * si[None, :]
                    partner[start:end] = p_2d.reshape(-1).astype(np.int32)
                    sign[start:end] = s_2d.reshape(-1).astype(np.float32)
                    init_scale[start:end] = sc
                elif len(shp) == 3:
                    e_num, out_d, in_d = shp
                    assert len(po) == out_d and len(pi) == in_d
                    stride_e = out_d * in_d
                    for e in range(e_num):
                        base = start + e * stride_e
                        idx_2d = np.arange(stride_e, dtype=np.int64).reshape(out_d, in_d) + base
                        p_2d = idx_2d[po[:, None], pi[None, :]]
                        s_2d = so[:, None] * si[None, :]
                        partner[base : base + stride_e] = p_2d.reshape(-1).astype(np.int32)
                        sign[base : base + stride_e] = s_2d.reshape(-1).astype(np.float32)
                        init_scale[base : base + stride_e] = sc
                else:
                    raise ValueError(f"Unsupported weight shape {shp}")
                continue
            else:
                raise ValueError(f"Unknown symmetry spec kind={kind!r}")

            # 1D [D] or 2D [E, D] bias / norm
            if len(shp) == 1:
                d = shp[0]
                assert len(po) == d
                partner[start:end] = (po + start).astype(np.int32)
                sign[start:end] = so_eff
                init_scale[start:end] = sc
            elif len(shp) == 2:
                e_num, d = shp
                assert len(po) == d
                for e in range(e_num):
                    base = start + e * d
                    partner[base : base + d] = (po + base).astype(np.int32)
                    sign[base : base + d] = so_eff
                    init_scale[base : base + d] = sc
            else:
                raise ValueError(f"Unsupported 1D/2D param shape {shp}")

        # Verify global involution invariant!
        assert np.array_equal(partner[partner], np.arange(total, dtype=np.int32)), "FlatSym involution failed"
        assert np.array_equal(sign[partner], sign), "FlatSym sign symmetry failed"

        self.total = int(total)
        self.device = device
        self.partner_t = torch.as_tensor(partner, dtype=torch.int32, device=device)
        self.sign_t = torch.as_tensor(sign, dtype=torch.float32, device=device)
        self.init_scale_t = torch.as_tensor(init_scale, dtype=torch.float32, device=device)

    @torch.no_grad()
    def project_init(self, buf_fp32: torch.Tensor) -> None:
        block = 1024
        grid = (triton.cdiv(self.total, block),)
        _sym_project_inplace_kernel[grid](
            buf_fp32, self.partner_t, self.sign_t, self.init_scale_t,
            self.total, USE_SCALE=True, BLOCK=block, num_warps=4,
        )

    @torch.no_grad()
    def project_grad(self, buf_fp32: torch.Tensor) -> None:
        block = 1024
        grid = (triton.cdiv(self.total, block),)
        _sym_project_inplace_kernel[grid](
            buf_fp32, self.partner_t, self.sign_t, self.init_scale_t,
            self.total, USE_SCALE=False, BLOCK=block, num_warps=4,
        )


def build_actor_sym_specs(
    in_map: SymMap,
    h_dim: int,
    n_blocks: int,
    *,
    emb_is_rms: bool,
    goal_dim: int = 0,
    goal_enc_dim: int = 0,
    goal_enc_hidden: Sequence[int] = (),
    goal_skip_dim: int = 0,
    hidden_dims: Sequence[int] | None = None,
) -> list[tuple[SymMap | None, SymMap, str]]:
    """Build exact parameter symmetry specs matching ``FastActor`` parameter registration order.

    Supports all combinations of:
      - Optional ``GoalBottleneckEncoder`` (``goal_enc_dim > 0``, ``goal_dim > 0``):
        splits ``in_map = [prop_map, goal_map]`` at ``len(in_map) - goal_dim``, compresses
        ``goal`` via RMSNorm + SiLU MLP -> ``tanh`` latent ``z`` with ``swap_map(goal_enc_dim)``,
        and feeds ``cat([prop, z])`` with ``cat_maps(prop_map, swap_map(goal_enc_dim))`` into trunk.
      - Classic SimBa ResNet trunk (``hidden_dims is None``, ``n_blocks`` blocks of width ``h_dim``)
      - Asymmetric Pyramid MLP trunk (``hidden_dims = (d0, d1, ..., d_{L-1})``).
    """
    specs: list[tuple[SymMap | None, SymMap, str]] = []

    # 1. Optional GoalBottleneckEncoder (registered BEFORE embedder in FastActor)
    if goal_enc_dim > 0:
        assert goal_dim > 0, f"goal_dim must be > 0 when goal_enc_dim={goal_enc_dim}"
        prop_dim = len(in_map[0]) - int(goal_dim)
        direct_dim = prop_dim + int(goal_skip_dim)
        prop_map, goal_map = split_sym_map(in_map, prop_dim)
        direct_map = split_sym_map(in_map, direct_dim)[0] if direct_dim < len(in_map[0]) else in_map
        if emb_is_rms:
            specs.append((None, goal_map, "norm"))
        else:
            specs.append((None, goal_map, "norm"))
            specs.append((None, goal_map, "bias"))
        prev_map = goal_map
        for eh in goal_enc_hidden:
            sh_e = swap_map(int(eh))
            specs.append((prev_map, sh_e, "weight"))
            specs.append((None, sh_e, "norm"))
            specs.append((None, sh_e, "bias"))
            prev_map = sh_e
        sz = swap_map(int(goal_enc_dim))
        specs.append((prev_map, sz, "weight"))  # goal_enc.out_w
        specs.append((None, sz, "bias"))        # goal_enc.out_bias
        trunk_in_map = cat_maps(direct_map, sz)
    else:
        trunk_in_map = in_map

    # 2. Trunk Embedder
    if hidden_dims is not None:
        hd_list = [int(d) for d in hidden_dims]
        assert len(hd_list) >= 1, "hidden_dims must be non-empty"
        d0 = hd_list[0]
    else:
        hd_list = None
        d0 = int(h_dim)

    sh0 = swap_map(d0)
    if emb_is_rms:
        specs.append((None, trunk_in_map, "norm"))
    else:
        specs.append((None, trunk_in_map, "norm"))
        specs.append((None, trunk_in_map, "bias"))
    specs.append((trunk_in_map, sh0, "weight"))

    # 3. Trunk: SimBa ResNet OR Asymmetric Pyramid MLP
    if hd_list is None:
        sh4 = swap_map(4 * d0)
        for _ in range(n_blocks):
            specs.append((sh0, sh4, "weight"))    # w1: [4H, H]
            specs.append((None, sh4, "norm"))     # ln1_w
            specs.append((None, sh4, "bias"))     # ln1_b (all +1 signs on swap)
            specs.append((sh4, sh0, "weight"))    # w2: [H, 4H]
            specs.append((None, sh0, "norm"))     # ln2_w
            specs.append((None, sh0, "bias"))     # ln2_b
        sh_out = sh0
    else:
        # Post-embedder norm+SiLU on d0
        specs.append((None, sh0, "norm"))
        specs.append((None, sh0, "bias"))
        prev_sh = sh0
        for d_next in hd_list[1:]:
            cur_sh = swap_map(d_next)
            specs.append((prev_sh, cur_sh, "weight"))
            specs.append((None, cur_sh, "norm"))
            specs.append((None, cur_sh, "bias"))
            prev_sh = cur_sh
        sh_out = prev_sh

    # 4. Post RMSNorm
    specs.append((None, sh_out, "norm"))

    # 5. Policy heads: mean is SIGNED (PJ_MAP), std is UNSIGNED (PJ_UNSIGNED_MAP)!
    specs.append((sh_out, PJ_MAP, "weight"))            # mean_w
    specs.append((None, PJ_MAP, "bias"))                # mean_b
    specs.append((sh_out, PJ_UNSIGNED_MAP, "weight"))   # std_w
    specs.append((None, PJ_UNSIGNED_MAP, "bias"))       # std_b
    return specs


def build_critic_sym_specs(
    cobs_map: SymMap,
    h_dim: int,
    n_blocks: int,
    num_bins: int,
    *,
    emb_is_rms: bool,
    has_action: bool = True,
) -> list[tuple[SymMap | None, SymMap, str]]:
    """Build exact parameter symmetry specs matching ``FastDoubleCritic`` parameter registration order."""
    in_map = cat_maps(cobs_map, PJ_MAP) if has_action else cobs_map
    sh = swap_map(h_dim)
    sh4 = swap_map(4 * h_dim)
    out_inv = ident_map(num_bins)
    specs: list[tuple[SymMap | None, SymMap, str]] = []
    if emb_is_rms:
        specs.append((None, in_map, "norm"))
    else:
        specs.append((None, in_map, "norm"))
        specs.append((None, in_map, "bias"))
    specs.append((in_map, sh, "weight"))
    for _ in range(n_blocks):
        specs.append((sh, sh4, "weight"))
        specs.append((None, sh4, "norm"))
        specs.append((None, sh4, "bias"))
        specs.append((sh4, sh, "weight"))
        specs.append((None, sh, "norm"))
        specs.append((None, sh, "bias"))
    specs.append((None, sh, "norm"))
    specs.append((sh, out_inv, "weight"))  # logit_w: [E, K, H]
    specs.append((None, out_inv, "bias"))  # logit_b: [E, K]
    return specs
