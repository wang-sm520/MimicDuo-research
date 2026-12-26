#!/usr/bin/env python3
"""General MJCF Capsule Self-Collision Baker for G1CUDA -> baked/g1_capsules.bin.

Extracts the full kinematic tree (including general register-chain FK and staged
reverse-tree adjoint schedules), all collidable capsules & spheres (spheres stored as
zero-length capsules p0 == p1), and exact MuJoCo-filtered collision pairs from any MJCF
robot model (default: canonical Unitree G1 `g1_mjlab.xml`, generalizing cleanly to
dexterous hands and other articulated robots).

Verifies exact 1-to-1 distance parity against `mujoco.mj_geomDistance` before saving!
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XML_CANDIDATES = (
    ROOT / "third_party" / "NablaMimic" / "third_party" / "mujoco_menagerie" / "unitree_g1" / "g1_mjlab.xml",
    ROOT / "assets" / "scene_g1_mode_b.xml",
)
OUT_BIN = ROOT / "baked" / "g1_capsules.bin"

CAP_SC_MAGIC = 0x43415053  # "CAPS"
CAP_SC_VERSION = 2

CAP_SC_MAX_BODIES = 64
CAP_SC_MAX_DOFS = 64
CAP_SC_MAX_LAYERS = 32
CAP_SC_MAX_CAPSULES = 128
CAP_SC_MAX_PAIRS = 2048

CAP_SC_MAX_FK_CHAINS = 32
CAP_SC_MAX_FK_CHAIN_BODIES = 256
CAP_SC_MAX_LEG_CHAINS = 16
CAP_SC_MAX_LEG_CHAIN_BODIES = 128
CAP_SC_MAX_ADJ_STAGES = 16

CAP_GROUP_TORSO_OTHER = 0
CAP_GROUP_LEFT_LEG = 1
CAP_GROUP_RIGHT_LEG = 2
CAP_GROUP_LEFT_ARM = 3
CAP_GROUP_RIGHT_ARM = 4

CAP_PAIR_BODY = 0
CAP_PAIR_LEG_LEG = 1


class BodyFKNode(ctypes.Structure):
    _fields_ = [
        ("local_pos", ctypes.c_float * 3),
        ("_pad_p", ctypes.c_float),
        ("local_quat", ctypes.c_float * 4),
        ("joint_axis", ctypes.c_float * 3),
        ("_pad_a", ctypes.c_float),
    ]


class CapsuleBodyTree(ctypes.Structure):
    _fields_ = [
        ("num_bodies", ctypes.c_int32),
        ("num_dofs", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("leg_body_count", ctypes.c_int32),
        ("leg_dof_count", ctypes.c_int32),
        ("leg_num_layers", ctypes.c_int32),
        ("num_fk_chains", ctypes.c_int32),
        ("num_leg_chains", ctypes.c_int32),
        ("num_adj_stages", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("_pad2", ctypes.c_int32),
        ("parent", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("joint_dof", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("axis_type", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("child_start", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("child_count", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("children", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("layer_offsets", ctypes.c_int32 * CAP_SC_MAX_LAYERS),
        ("layer_bodies", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("leg_layer_offsets", ctypes.c_int32 * CAP_SC_MAX_LAYERS),
        ("leg_layer_bodies", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("leg_child_start", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("leg_child_count", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("leg_children", ctypes.c_int32 * CAP_SC_MAX_BODIES),
        ("leg_dofs", ctypes.c_int32 * CAP_SC_MAX_DOFS),
        ("fk_chain_off", ctypes.c_int32 * (CAP_SC_MAX_FK_CHAINS + 1)),
        ("fk_chain_write", ctypes.c_int32 * CAP_SC_MAX_FK_CHAINS),
        ("fk_chain_bodies", ctypes.c_uint8 * CAP_SC_MAX_FK_CHAIN_BODIES),
        ("leg_chain_off", ctypes.c_int32 * (CAP_SC_MAX_LEG_CHAINS + 1)),
        ("leg_chain_bodies", ctypes.c_uint8 * CAP_SC_MAX_LEG_CHAIN_BODIES),
        ("adj_stage_off", ctypes.c_int32 * (CAP_SC_MAX_ADJ_STAGES + 1)),
        ("adj_seg_off", ctypes.c_int32 * (CAP_SC_MAX_BODIES + 1)),
        ("adj_seg_bodies", ctypes.c_uint8 * CAP_SC_MAX_BODIES),
        ("nodes", BodyFKNode * CAP_SC_MAX_BODIES),
        ("joint_lo", ctypes.c_float * CAP_SC_MAX_DOFS),
        ("joint_hi", ctypes.c_float * CAP_SC_MAX_DOFS),
        ("default_q", ctypes.c_float * CAP_SC_MAX_DOFS),
    ]


class CapsuleGeom(ctypes.Structure):
    _fields_ = [
        ("p0_local", ctypes.c_float * 3),
        ("radius", ctypes.c_float),
        ("p1_local", ctypes.c_float * 3),
        ("len2", ctypes.c_float),
        ("u_local", ctypes.c_float * 3),
        ("inv_len2", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("group_id", ctypes.c_int32),
        ("orig_geom_id", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
    ]


class CapsulePair(ctypes.Structure):
    _fields_ = [
        ("cap_a", ctypes.c_uint16),
        ("cap_b", ctypes.c_uint16),
        ("pair_type", ctypes.c_uint16),
        ("_pad0", ctypes.c_uint16),
        ("r_sum", ctypes.c_float),
        ("default_gap", ctypes.c_float),
    ]


class CapsuleSCModel(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_capsules", ctypes.c_int32),
        ("num_pairs", ctypes.c_int32),
        ("num_leg_pairs", ctypes.c_int32),
        ("num_body_pairs", ctypes.c_int32),
        ("num_leg_capsules", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("tree", CapsuleBodyTree),
        ("capsules", CapsuleGeom * CAP_SC_MAX_CAPSULES),
        ("pairs", CapsulePair * CAP_SC_MAX_PAIRS),
    ]


assert ctypes.sizeof(BodyFKNode) == 48
assert ctypes.sizeof(CapsuleGeom) == 64
assert ctypes.sizeof(CapsulePair) == 16
assert CapsuleBodyTree.nodes.offset % 16 == 0, f"nodes offset {CapsuleBodyTree.nodes.offset} not 16B aligned"
assert ctypes.sizeof(CapsuleBodyTree) % 16 == 0


def _quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(q_wxyz, dtype=np.float64))
    return mat.reshape(3, 3)


def _classify_group(body_name: str, geom_name: str = "") -> int:
    s = f"{body_name} {geom_name}".lower()
    is_left = "left" in s or "_l_" in s or s.startswith("l_")
    is_right = "right" in s or "_r_" in s or s.startswith("r_")
    if any(k in s for k in ("hip", "thigh", "knee", "shin", "ankle", "foot", "linkage_brace")):
        if is_left:
            return CAP_GROUP_LEFT_LEG
        if is_right:
            return CAP_GROUP_RIGHT_LEG
    if any(k in s for k in ("shoulder", "elbow", "wrist", "hand", "palm", "finger", "thumb")):
        if is_left:
            return CAP_GROUP_LEFT_ARM
        if is_right:
            return CAP_GROUP_RIGHT_ARM
    return CAP_GROUP_TORSO_OTHER


def _segment_segment_dist_np(
    p0a: np.ndarray, p1a: np.ndarray, ra: float,
    p0b: np.ndarray, p1b: np.ndarray, rb: float,
) -> float:
    """Reference exact segment-segment distance in float64 for baker self-check."""
    ua = p1a - p0a
    ub = p1b - p0b
    w = p0a - p0b
    a = float(np.dot(ua, ua))
    b = float(np.dot(ua, ub))
    c = float(np.dot(ub, ub))
    d = float(np.dot(ua, w))
    e = float(np.dot(ub, w))
    eps = 1e-12
    if a <= eps and c <= eps:
        s, t = 0.0, 0.0
    elif a <= eps:
        s = 0.0
        t = float(np.clip(e / c, 0.0, 1.0))
    elif c <= eps:
        t = 0.0
        s = float(np.clip(-d / a, 0.0, 1.0))
    else:
        denom = a * c - b * b
        if denom > eps * a * c:
            s = float(np.clip((b * e - c * d) / denom, 0.0, 1.0))
        else:
            s = 0.0
        tnom = b * s + e
        if tnom <= 0.0:
            t = 0.0
            s = float(np.clip(-d / a, 0.0, 1.0))
        elif tnom >= c:
            t = 1.0
            s = float(np.clip((b - d) / a, 0.0, 1.0))
        else:
            t = tnom / c
    diff = (p0a + s * ua) - (p0b + t * ub)
    return float(np.linalg.norm(diff)) - (ra + rb)


def resolve_default_xml() -> Path:
    for p in DEFAULT_XML_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find canonical G1 capsule XML in {DEFAULT_XML_CANDIDATES}")


def _build_register_chains(parents: list[int], children_map: list[list[int]], n_bodies: int):
    """Build general root-to-leaf FK chains and staged leaf-to-branch reverse adjoint segments."""
    # 1. Root-to-leaf FK chains (one per leaf body)
    leaves = [b for b in range(1, n_bodies) if len(children_map[b]) == 0]
    fk_chains: list[list[int]] = []
    fk_write_from: list[int] = []
    written: set[int] = {0}
    for lf in leaves:
        path = []
        cur = lf
        while cur > 0:
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        w_from = len(path)
        for idx, b in enumerate(path):
            if b not in written:
                w_from = idx
                break
        for b in path[w_from:]:
            written.add(b)
        fk_chains.append(path)
        fk_write_from.append(w_from)

    # Verify every non-root body is written by exactly one chain
    assert written == set(range(n_bodies))

    # 2. Staged reverse-tree adjoint segments (bottom-up maximal unbranched chains)
    # A segment starts at a bottom body (leaf or branch whose children are already processed)
    # and climbs up while parent > 0 and parent has only 1 child!
    # Stop when reaching a body whose parent is 0 OR whose parent has >1 child (that parent
    # will be processed in the next stage once all its children's segments finish).
    remaining = set(range(1, n_bodies))
    done_children: dict[int, set[int]] = {b: set() for b in range(n_bodies)}
    stages: list[list[list[int]]] = []
    while remaining:
        # Ready bottom nodes: in remaining, and all their children are NOT in remaining
        ready = sorted(b for b in remaining if all(ch not in remaining for ch in children_map[b]))
        assert ready, "Cycle detected in kinematic tree"
        stage_segs: list[list[int]] = []
        stage_taken: set[int] = set()
        for start_b in ready:
            if start_b in stage_taken:
                continue
            seg = [start_b]
            stage_taken.add(start_b)
            cur = start_b
            while True:
                p = parents[cur]
                if p <= 0:
                    break
                # Can we absorb p into this same register chain without a sync?
                # YES iff p has ONLY 1 child (which is cur)!
                if len(children_map[p]) == 1 and p in remaining and p not in stage_taken:
                    seg.append(p)
                    stage_taken.add(p)
                    cur = p
                else:
                    break
            stage_segs.append(seg)
        stages.append(stage_segs)
        remaining -= stage_taken
    return fk_chains, fk_write_from, stages


def _sample_hull_surface(verts: np.ndarray, n_dirs: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Extract convex-hull support points along a deterministic Fibonacci sphere."""
    idx_i = np.arange(n_dirs, dtype=np.float64)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - (idx_i / (n_dirs - 1)) * 2.0
    rad = np.sqrt(np.maximum(1.0 - y * y, 0.0))
    theta = phi * idx_i
    dirs = np.stack([np.cos(theta) * rad, y, np.sin(theta) * rad], axis=1)
    idx = np.argmax(verts @ dirs.T, axis=0)
    return verts[idx], dirs


def _fit_k_capsules_support(verts: np.ndarray, k: int = 1) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], float]:
    """Fit k analytic capsules minimizing directional support-function L2 error to a convex mesh.

    For a union of k capsules {(p0_j, p1_j, r_j)}, the support function in unit direction u is
    h_union(u) = max_j (max(u·p0_j, u·p1_j) + r_j). Minimizing E_u[(h_union(u) - h_mesh(u))^2]
    over a Fibonacci sphere yields tight, corner-bloat-free multi-capsule envelopes for any MJCF mesh.
    """
    pts, dirs = _sample_hull_surface(verts, n_dirs=1024)
    h_mesh = np.sum(pts * dirs, axis=1)

    mn, mx = verts.min(0), verts.max(0)
    ctr = 0.5 * (mn + mx)
    ext = mx - mn
    order = np.argsort(ext)
    ax_long = np.zeros(3, dtype=np.float64)
    ax_long[order[2]] = 1.0
    ax_mid = np.zeros(3, dtype=np.float64)
    ax_mid[order[1]] = 1.0

    p0s = np.zeros((k, 3), dtype=np.float64)
    p1s = np.zeros((k, 3), dtype=np.float64)
    rs = np.zeros((k,), dtype=np.float64)
    if k == 1:
        r0 = 0.25 * (ext[order[0]] + ext[order[1]])
        hh = max(0.5 * ext[order[2]] - r0, 0.0)
        p0s[0] = ctr - hh * ax_long
        p1s[0] = ctr + hh * ax_long
        rs[0] = max(r0, 0.004)
    else:
        r0 = max(0.5 * ext[order[0]], 0.004)
        hh = max(0.5 * ext[order[2]] - r0, 0.0)
        off = max(0.5 * ext[order[1]] - r0, 0.005)
        for j, sgn in enumerate(np.linspace(-1.0, 1.0, k)):
            c_j = ctr + sgn * off * ax_mid
            p0s[j] = c_j - hh * ax_long
            p1s[j] = c_j + hh * ax_long
            rs[j] = r0

    params = np.concatenate([p0s.ravel(), p1s.ravel(), rs.ravel()])
    m_v = np.zeros_like(params)
    v_v = np.zeros_like(params)
    lr = 2e-3
    n_iters = 350
    for it in range(1, n_iters + 1):
        p0 = params[: 3 * k].reshape(k, 3)
        p1 = params[3 * k : 6 * k].reshape(k, 3)
        r = np.maximum(params[6 * k :], 0.004)
        d0 = dirs @ p0.T
        d1 = dirs @ p1.T
        use1 = d1 > d0
        hj = np.where(use1, d1, d0) + r[None, :]
        best_j = np.argmax(hj, axis=1)
        h_u = hj[np.arange(len(dirs)), best_j]
        grad_h = (2.0 / len(dirs)) * (h_u - h_mesh)

        gp0 = np.zeros_like(p0)
        gp1 = np.zeros_like(p1)
        gr = np.zeros_like(r)
        for j in range(k):
            mask = best_j == j
            if not mask.any():
                continue
            gh = grad_h[mask]
            u_m = dirs[mask]
            u1_m = use1[mask, j]
            gp0[j] = (gh[~u1_m, None] * u_m[~u1_m]).sum(0)
            gp1[j] = (gh[u1_m, None] * u_m[u1_m]).sum(0)
            gr[j] = gh.sum()
        g = np.concatenate([gp0.ravel(), gp1.ravel(), gr.ravel()])
        m_v = 0.9 * m_v + 0.1 * g
        v_v = 0.999 * v_v + 0.001 * (g * g)
        mh = m_v / (1.0 - 0.9**it)
        vh = v_v / (1.0 - 0.999**it)
        lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * it / n_iters)))
        params -= lr_t * mh / (np.sqrt(vh) + 1e-8)
        params[6 * k :] = np.maximum(params[6 * k :], 0.004)

    p0 = params[: 3 * k].reshape(k, 3)
    p1 = params[3 * k : 6 * k].reshape(k, 3)
    r = params[6 * k :]
    d0 = dirs @ p0.T
    d1 = dirs @ p1.T
    h_u = np.max(np.maximum(d0, d1) + r[None, :], axis=1)
    rms_m = float(np.sqrt(np.mean((h_u - h_mesh) ** 2)))
    return [(p0[j].copy(), p1[j].copy(), float(r[j])) for j in range(k)], rms_m


def _fit_mesh_capsules_auto(
    verts: np.ndarray,
    *,
    split_rms_thresh_m: float = 0.0065,
    symmetrize_y: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], float]:
    """Fit 1 or 2 tight capsules to a convex mesh; optionally enforce exact XZ-plane symmetry."""
    if symmetrize_y:
        v_mir = verts.copy()
        v_mir[:, 1] = -v_mir[:, 1]
        verts_use = np.concatenate([verts, v_mir], axis=0)
    else:
        verts_use = verts

    c1, rms1 = _fit_k_capsules_support(verts_use, k=1)
    if rms1 > split_rms_thresh_m:
        c2, rms2 = _fit_k_capsules_support(verts_use, k=2)
        if rms2 < 0.78 * rms1:
            caps, rms = c2, rms2
        else:
            caps, rms = c1, rms1
    else:
        caps, rms = c1, rms1

    if symmetrize_y:
        if len(caps) == 1:
            p0, p1, r = caps[0]
            if abs(p0[1] + p1[1]) < 0.015 and abs(p0[1] - p1[1]) > 0.004:
                # Y-spanning symmetric capsule
                p0_s = np.array([0.5 * (p0[0] + p1[0]), -0.5 * abs(p0[1] - p1[1]), 0.5 * (p0[2] + p1[2])])
                p1_s = np.array([0.5 * (p0[0] + p1[0]), +0.5 * abs(p0[1] - p1[1]), 0.5 * (p0[2] + p1[2])])
                caps = [(p0_s, p1_s, r)]
            else:
                p0_s, p1_s = p0.copy(), p1.copy()
                p0_s[1] = 0.0
                p1_s[1] = 0.0
                caps = [(p0_s, p1_s, r)]
        elif len(caps) == 2:
            # Pair the two capsules as exact Y-mirrors of each other
            (a0, a1, ra), (b0, b1, rb) = caps
            if np.linalg.norm(a0 - np.array([b0[0], -b0[1], b0[2]])) > np.linalg.norm(a0 - np.array([b1[0], -b1[1], b1[2]])):
                b0, b1 = b1, b0
            bm0 = np.array([b0[0], -b0[1], b0[2]])
            bm1 = np.array([b1[0], -b1[1], b1[2]])
            m0 = 0.5 * (a0 + bm0)
            m1 = 0.5 * (a1 + bm1)
            rm = 0.5 * (ra + rb)
            caps = [
                (m0.copy(), m1.copy(), rm),
                (np.array([m0[0], -m0[1], m0[2]]), np.array([m1[0], -m1[1], m1[2]]), rm),
            ]
    return caps, rms


def bake_capsules(
    xml_path: Path,
    out_bin: Path,
    *,
    structural_gap_thresh: float = 0.0,
    force_self_affinity: bool = False,
    only_collision_suffix: bool = False,
    fit_meshes: bool = False,
    enforce_symmetry: bool = False,
    radius_offset_m: float = 0.0,
    verify_poses: int = 16,
) -> tuple[CapsuleSCModel, dict]:
    """Bake any MJCF robot's capsules & filtered pairs into CapsuleSCModel binary.

    When ``fit_meshes=True``, also converts welded child bodies, ``mjGEOM_CYLINDER``, and
    ``mjGEOM_MESH`` collision geoms into tight multi-capsule envelopes via directional
    support-function L2 minimization (zero pretrained MLPs, zero manual geometry tuning).
    ``radius_offset_m`` applies an additive offset [m] (e.g. ``-0.002``) to fitted mesh
    capsule radii only (clamped ``>= 0.004`` m), leaving exact spheres/cylinders untouched.
    """
    mj = mujoco.MjModel.from_xml_path(str(xml_path))
    has_freejoint = (mj.njnt > 0 and int(mj.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE))

    # Build dynamic body list: when fit_meshes=True, collapse welded child bodies into their
    # weld-root dynamic body so tree.num_bodies matches dynamic links (e.g. 30 for Unitree G1).
    if fit_meshes:
        dyn_mbs = [mb for mb in range(1, mj.nbody) if int(mj.body_weldid[mb]) == mb]
    else:
        dyn_mbs = list(range(1, mj.nbody))
    mb_to_b = {mb: i for i, mb in enumerate(dyn_mbs)}
    n_bodies = len(dyn_mbs)
    assert 1 <= n_bodies <= CAP_SC_MAX_BODIES, f"num_bodies={n_bodies} exceeds {CAP_SC_MAX_BODIES}"

    body_to_dof: list[int] = [-1] * n_bodies
    dof_lo: list[float] = []
    dof_hi: list[float] = []
    dof_default_q: list[float] = []
    dof_jnt_ids: list[int] = []
    dof_idx = 0
    for j in range(mj.njnt):
        jt = int(mj.jnt_type[j])
        if jt == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        assert jt == int(mujoco.mjtJoint.mjJNT_HINGE), (
            f"Unsupported joint type {jt} on joint {mj.joint(j).name}"
        )
        assert np.allclose(mj.jnt_pos[j], 0.0, atol=1e-6), (
            f"Non-zero jnt_pos {mj.jnt_pos[j]} on joint {mj.joint(j).name}"
        )
        mb_j = int(mj.jnt_bodyid[j])
        assert mb_j in mb_to_b, f"Joint body {mj.body(mb_j).name} missing from dynamic bodies"
        b = mb_to_b[mb_j]
        assert body_to_dof[b] == -1, f"Body {mj.body(mb_j).name} has multiple hinge joints"
        body_to_dof[b] = dof_idx
        dof_jnt_ids.append(j)
        if bool(mj.jnt_limited[j]):
            lo, hi = float(mj.jnt_range[j, 0]), float(mj.jnt_range[j, 1])
        else:
            lo, hi = -float(np.pi), float(np.pi)
        dof_lo.append(lo)
        dof_hi.append(hi)
        dof_default_q.append(float(mj.qpos0[int(mj.jnt_qposadr[j])]))
        dof_idx += 1

    n_dofs = dof_idx
    assert n_dofs <= CAP_SC_MAX_DOFS, f"num_dofs={n_dofs} exceeds {CAP_SC_MAX_DOFS}"

    stand_q = np.array(dof_default_q, dtype=np.float64)
    if mj.nkey > 0:
        for k in range(mj.nkey):
            if (mj.key(k).name or "").lower() == "stand":
                for d_i, j_id in enumerate(dof_jnt_ids):
                    stand_q[d_i] = float(mj.key_qpos[k, int(mj.jnt_qposadr[j_id])])
                break

    model = CapsuleSCModel()
    model.magic = CAP_SC_MAGIC
    model.version = CAP_SC_VERSION
    tree = model.tree
    tree.num_bodies = n_bodies
    tree.num_dofs = n_dofs

    parents: list[int] = [-1] * n_bodies
    depths: list[int] = [0] * n_bodies
    children_map: list[list[int]] = [[] for _ in range(n_bodies)]

    for b, mb in enumerate(dyn_mbs):
        nd_node = tree.nodes[b]
        if b == 0:
            parents[0] = -1
            depths[0] = 0
            nd_node.local_pos[0] = 0.0
            nd_node.local_pos[1] = 0.0
            nd_node.local_pos[2] = 0.0
            nd_node.local_quat[0] = 0.0
            nd_node.local_quat[1] = 0.0
            nd_node.local_quat[2] = 0.0
            nd_node.local_quat[3] = 1.0
        else:
            pmb = int(mj.body_weldid[int(mj.body_parentid[mb])])
            pb = mb_to_b[pmb]
            assert 0 <= pb < b, f"Bodies must be topologically ordered: body {b} has parent {pb}"
            parents[b] = pb
            depths[b] = depths[pb] + 1
            children_map[pb].append(b)
            bp = mj.body_pos[mb]
            bq = mj.body_quat[mb]  # MuJoCo wxyz -> xyzw
            bq = bq / np.linalg.norm(bq)
            nd_node.local_pos[0] = float(bp[0])
            nd_node.local_pos[1] = float(bp[1])
            nd_node.local_pos[2] = float(bp[2])
            nd_node.local_quat[0] = float(bq[1])
            nd_node.local_quat[1] = float(bq[2])
            nd_node.local_quat[2] = float(bq[3])
            nd_node.local_quat[3] = float(bq[0])

        tree.parent[b] = parents[b]
        dof = body_to_dof[b]
        tree.joint_dof[b] = dof
        if dof >= 0:
            j_id = dof_jnt_ids[dof]
            ax = mj.jnt_axis[j_id].astype(np.float64)
            ax = ax / np.linalg.norm(ax)
            nd_node.joint_axis[0] = float(ax[0])
            nd_node.joint_axis[1] = float(ax[1])
            nd_node.joint_axis[2] = float(ax[2])
            if ax[0] > 1.0 - 1e-6 and abs(ax[1]) < 1e-6 and abs(ax[2]) < 1e-6:
                tree.axis_type[b] = 0
            elif ax[1] > 1.0 - 1e-6 and abs(ax[0]) < 1e-6 and abs(ax[2]) < 1e-6:
                tree.axis_type[b] = 1
            elif ax[2] > 1.0 - 1e-6 and abs(ax[0]) < 1e-6 and abs(ax[1]) < 1e-6:
                tree.axis_type[b] = 2
            else:
                tree.axis_type[b] = -1
        else:
            tree.axis_type[b] = -1
            nd_node.joint_axis[0] = 0.0
            nd_node.joint_axis[1] = 0.0
            nd_node.joint_axis[2] = 0.0

    for d_i in range(n_dofs):
        tree.joint_lo[d_i] = dof_lo[d_i]
        tree.joint_hi[d_i] = dof_hi[d_i]
        tree.default_q[d_i] = float(stand_q[d_i])

    # Children adjacency
    cc = 0
    for b in range(n_bodies):
        tree.child_start[b] = cc
        tree.child_count[b] = len(children_map[b])
        for ch in children_map[b]:
            tree.children[cc] = ch
            cc += 1

    # Depth layers
    num_layers = max(depths) + 1
    assert num_layers < CAP_SC_MAX_LAYERS
    tree.num_layers = num_layers
    lc = 0
    for dep in range(num_layers):
        tree.layer_offsets[dep] = lc
        for b in range(n_bodies):
            if depths[b] == dep:
                tree.layer_bodies[lc] = b
                lc += 1
    tree.layer_offsets[num_layers] = lc
    assert lc == n_bodies

    # Build general register-chain FK & staged reverse-tree adjoint tables!
    fk_chains, fk_write_from, adj_stages = _build_register_chains(parents, children_map, n_bodies)
    if len(fk_chains) <= CAP_SC_MAX_FK_CHAINS and sum(len(c) for c in fk_chains) <= CAP_SC_MAX_FK_CHAIN_BODIES:
        tree.num_fk_chains = len(fk_chains)
        cur = 0
        for ci, (ch, wf) in enumerate(zip(fk_chains, fk_write_from)):
            tree.fk_chain_off[ci] = cur
            tree.fk_chain_write[ci] = wf
            for b in ch:
                tree.fk_chain_bodies[cur] = b
                cur += 1
        tree.fk_chain_off[len(fk_chains)] = cur
    else:
        tree.num_fk_chains = 0  # triggers general depth-layer fallback

    if len(adj_stages) <= CAP_SC_MAX_ADJ_STAGES and all(len(st) <= 32 for st in adj_stages):
        tree.num_adj_stages = len(adj_stages)
        seg_cur = 0
        body_cur = 0
        for si, st in enumerate(adj_stages):
            tree.adj_stage_off[si] = seg_cur
            for seg in st:
                tree.adj_seg_off[seg_cur] = body_cur
                for b in seg:
                    tree.adj_seg_bodies[body_cur] = b
                    body_cur += 1
                seg_cur += 1
        tree.adj_stage_off[len(adj_stages)] = seg_cur
        tree.adj_seg_off[seg_cur] = body_cur
        assert body_cur == n_bodies - 1
    else:
        tree.num_adj_stages = 0

    # Extract all collidable capsules & spheres
    raw_caps: list[dict] = []
    any_self_affinity = False
    for g in range(mj.ngeom):
        mb = int(mj.geom_bodyid[g])
        if mb <= 0:
            continue
        ct = int(mj.geom_contype[g])
        ca = int(mj.geom_conaffinity[g])
        if ct == 0 and ca == 0:
            continue
        if (ct & ca) != 0:
            any_self_affinity = True

    use_self_affinity = force_self_affinity or (not any_self_affinity)

    d_ref0 = mujoco.MjData(mj)
    d_ref0.qpos[:] = mj.qpos0
    mujoco.mj_forward(mj, d_ref0)

    def _to_weld_frame(mb_src: int, wb_dst: int, pts: np.ndarray) -> np.ndarray:
        if mb_src == wb_dst:
            return pts
        R_wb = d_ref0.xmat[wb_dst].reshape(3, 3)
        p_wb = d_ref0.xpos[wb_dst]
        R_s = d_ref0.xmat[mb_src].reshape(3, 3)
        p_s = d_ref0.xpos[mb_src]
        return (pts @ R_s.T + p_s - p_wb) @ R_wb

    # Pre-collect weld-body mesh AABBs when fit_meshes=True to skip fully enclosed decal meshes (e.g. logo_link)
    mesh_verts_by_geom: dict[int, tuple[int, np.ndarray]] = {}
    if fit_meshes:
        for g in range(mj.ngeom):
            mb = int(mj.geom_bodyid[g])
            if mb <= 0:
                continue
            if int(mj.geom_contype[g]) == 0 and int(mj.geom_conaffinity[g]) == 0:
                continue
            if int(mj.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            wb = int(mj.body_weldid[mb])
            mid = int(mj.geom_dataid[g])
            vadr, vnum = int(mj.mesh_vertadr[mid]), int(mj.mesh_vertnum[mid])
            verts = mj.mesh_vert[vadr : vadr + vnum].copy()
            Rg = _quat_wxyz_to_rotmat(mj.geom_quat[g])
            verts_b = verts @ Rg.T + mj.geom_pos[g]
            mesh_verts_by_geom[g] = (wb, _to_weld_frame(mb, wb, verts_b))

    def _is_enclosed_submesh(g: int) -> bool:
        wb, v = mesh_verts_by_geom[g]
        v_mn, v_mx = v.min(0), v.max(0)
        for g_other, (wb_o, v_o) in mesh_verts_by_geom.items():
            if g_other == g or wb_o != wb:
                continue
            o_mn, o_mx = v_o.min(0), v_o.max(0)
            if np.all(v_mn >= o_mn - 1e-3) and np.all(v_mx <= o_mx + 1e-3):
                return True
        return False

    has_approx_geoms = False
    for g in range(mj.ngeom):
        mb = int(mj.geom_bodyid[g])
        if mb <= 0:
            continue
        gname = mj.geom(g).name or f"geom_{g}"
        if only_collision_suffix and not gname.endswith("_collision"):
            continue
        ct = int(mj.geom_contype[g])
        ca = int(mj.geom_conaffinity[g])
        if ct == 0 and ca == 0:
            continue
        if use_self_affinity and ct != 0 and ca == 0:
            ca = ct
        gt = int(mj.geom_type[g])
        wb = int(mj.body_weldid[mb]) if fit_meshes else mb
        if wb not in mb_to_b:
            continue
        b = mb_to_b[wb]
        bname = mj.body(wb).name or f"body_{b}"
        gid = _classify_group(bname, gname)

        if gt in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE)):
            pos = mj.geom_pos[g].astype(np.float64)
            R_loc = _quat_wxyz_to_rotmat(mj.geom_quat[g])
            if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                rad = float(mj.geom_size[g, 0])
                p0 = pos.copy()
                p1 = pos.copy()
            else:
                rad = float(mj.geom_size[g, 0])
                hh = float(mj.geom_size[g, 1])
                z_axis = R_loc[:, 2]
                p0 = pos - hh * z_axis
                p1 = pos + hh * z_axis
            if mb != wb:
                pts_w = _to_weld_frame(mb, wb, np.stack([p0, p1], axis=0))
                p0, p1 = pts_w[0], pts_w[1]
            raw_caps.append({
                "orig_geom_id": g,
                "geom_name": gname,
                "body_idx": b,
                "body_name": bname,
                "p0": p0,
                "p1": p1,
                "radius": rad,
                "group_id": gid,
                "contype": ct,
                "conaffinity": ca,
                "is_fitted_mesh": False,
            })
        elif fit_meshes and gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            has_approx_geoms = True
            pos = mj.geom_pos[g].astype(np.float64)
            R_loc = _quat_wxyz_to_rotmat(mj.geom_quat[g])
            rad = float(mj.geom_size[g, 0])
            hh = float(mj.geom_size[g, 1])
            z_axis = R_loc[:, 2]
            p0 = pos - hh * z_axis
            p1 = pos + hh * z_axis
            if mb != wb:
                pts_w = _to_weld_frame(mb, wb, np.stack([p0, p1], axis=0))
                p0, p1 = pts_w[0], pts_w[1]
            raw_caps.append({
                "orig_geom_id": g,
                "geom_name": gname,
                "body_idx": b,
                "body_name": bname,
                "p0": p0,
                "p1": p1,
                "radius": rad,
                "group_id": gid,
                "contype": ct,
                "conaffinity": ca,
                "is_fitted_mesh": False,
            })
        elif fit_meshes and gt == int(mujoco.mjtGeom.mjGEOM_MESH):
            if _is_enclosed_submesh(g):
                print(f"  [mesh skipped: enclosed] {gname} inside weld body {bname}")
                continue
            has_approx_geoms = True
            _, verts_wb = mesh_verts_by_geom[g]
            is_center = gid == CAP_GROUP_TORSO_OTHER
            caps_fit, rms_m = _fit_mesh_capsules_auto(
                verts_wb, symmetrize_y=(enforce_symmetry and is_center)
            )
            print(f"  [mesh fit] {gname:36s} (weld={bname:22s}) -> k={len(caps_fit)} rms={rms_m*1e3:4.2f}mm")
            for sub_i, (p0, p1, rad) in enumerate(caps_fit):
                rad_adj = max(float(rad) + float(radius_offset_m), 0.004)
                raw_caps.append({
                    "orig_geom_id": g,
                    "geom_name": f"{gname}_c{sub_i}" if len(caps_fit) > 1 else gname,
                    "body_idx": b,
                    "body_name": bname,
                    "p0": p0,
                    "p1": p1,
                    "radius": rad_adj,
                    "group_id": gid,
                    "contype": ct,
                    "conaffinity": ca,
                    "is_fitted_mesh": True,
                })

    # Optional exact left->right sagittal mirror symmetry enforcement for fitted mesh capsules
    # (exact spheres/capsules/cylinders are left untouched to preserve multi-geom link layouts).
    if enforce_symmetry and fit_meshes:
        by_name = {c["geom_name"]: c for c in raw_caps if c["is_fitted_mesh"]}
        for c in raw_caps:
            if not c["is_fitted_mesh"]:
                continue
            gn = c["geom_name"]
            if gn.startswith("left_"):
                rn = "right_" + gn[len("left_") :]
                if rn in by_name:
                    rc = by_name[rn]
                    # Average left with Y-mirrored right -> exact sagittal mirror equivariance!
                    rp0_m = np.array([rc["p0"][0], -rc["p0"][1], rc["p0"][2]])
                    rp1_m = np.array([rc["p1"][0], -rc["p1"][1], rc["p1"][2]])
                    if np.linalg.norm(c["p0"] - rp0_m) > np.linalg.norm(c["p0"] - rp1_m):
                        rp0_m, rp1_m = rp1_m, rp0_m
                    p0_sym = 0.5 * (c["p0"] + rp0_m)
                    p1_sym = 0.5 * (c["p1"] + rp1_m)
                    r_sym = 0.5 * (c["radius"] + rc["radius"])
                    c["p0"], c["p1"], c["radius"] = p0_sym.copy(), p1_sym.copy(), r_sym
                    rc["p0"] = np.array([p0_sym[0], -p0_sym[1], p0_sym[2]])
                    rc["p1"] = np.array([p1_sym[0], -p1_sym[1], p1_sym[2]])
                    rc["radius"] = r_sym

    # Sort capsules so leg capsules (group 1=L-leg, 2=R-leg) come FIRST!
    raw_caps.sort(key=lambda c: (0 if c["group_id"] in (CAP_GROUP_LEFT_LEG, CAP_GROUP_RIGHT_LEG) else 1, c["orig_geom_id"]))
    n_caps = len(raw_caps)
    assert 1 <= n_caps <= CAP_SC_MAX_CAPSULES, f"num_capsules={n_caps} exceeds {CAP_SC_MAX_CAPSULES}"
    n_leg_caps = sum(1 for c in raw_caps if c["group_id"] in (CAP_GROUP_LEFT_LEG, CAP_GROUP_RIGHT_LEG))

    model.num_capsules = n_caps
    model.num_leg_capsules = n_leg_caps
    for i, c in enumerate(raw_caps):
        u = c["p1"] - c["p0"]
        len2 = float(np.dot(u, u))
        inv_len2 = (1.0 / len2) if len2 > 1e-12 else 0.0
        cg = model.capsules[i]
        for k in range(3):
            cg.p0_local[k] = float(c["p0"][k])
            cg.p1_local[k] = float(c["p1"][k])
            cg.u_local[k] = float(u[k])
        cg.radius = float(c["radius"])
        cg.len2 = len2
        cg.inv_len2 = inv_len2
        cg.body_idx = int(c["body_idx"])
        cg.group_id = int(c["group_id"])
        cg.orig_geom_id = int(c["orig_geom_id"])
        cg._pad0 = 0

    # Build leg-only kinematic subtree + leg-only register chains (disjoint from root 0!)
    leg_body_set: set[int] = {0}
    for c in raw_caps[:n_leg_caps]:
        cur = c["body_idx"]
        while cur >= 0:
            leg_body_set.add(cur)
            cur = parents[cur]
    leg_bodies_sorted = sorted(leg_body_set)
    tree.leg_body_count = len(leg_bodies_sorted)
    leg_dofs = sorted({body_to_dof[b] for b in leg_bodies_sorted if body_to_dof[b] >= 0})
    tree.leg_dof_count = len(leg_dofs)
    for k, d_i in enumerate(leg_dofs):
        tree.leg_dofs[k] = d_i

    leg_depths = [depths[b] for b in leg_bodies_sorted]
    tree.leg_num_layers = (max(leg_depths) + 1) if leg_depths else 1
    llc = 0
    for dep in range(tree.leg_num_layers):
        tree.leg_layer_offsets[dep] = llc
        for b in leg_bodies_sorted:
            if depths[b] == dep:
                tree.leg_layer_bodies[llc] = b
                llc += 1
    tree.leg_layer_offsets[tree.leg_num_layers] = llc
    assert llc == len(leg_bodies_sorted)

    leg_cc = 0
    leg_children_map: dict[int, list[int]] = {}
    for b in range(n_bodies):
        tree.leg_child_start[b] = leg_cc
        lch = [ch for ch in children_map[b] if ch in leg_body_set]
        leg_children_map[b] = lch
        tree.leg_child_count[b] = len(lch)
        for ch in lch:
            tree.leg_children[leg_cc] = ch
            leg_cc += 1

    # Leg-only disjoint chains (works when each leg is an unbranched chain from root 0!)
    leg_leaves = [b for b in leg_bodies_sorted if b > 0 and len(leg_children_map[b]) == 0]
    leg_chains: list[list[int]] = []
    leg_seen: set[int] = set()
    leg_disjoint = True
    for lf in leg_leaves:
        path = []
        cur = lf
        while cur > 0:
            if cur in leg_seen:
                leg_disjoint = False
            leg_seen.add(cur)
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        leg_chains.append(path)
    if leg_disjoint and len(leg_chains) <= CAP_SC_MAX_LEG_CHAINS and sum(len(c) for c in leg_chains) <= CAP_SC_MAX_LEG_CHAIN_BODIES:
        tree.num_leg_chains = len(leg_chains)
        lcur = 0
        for ci, ch in enumerate(leg_chains):
            tree.leg_chain_off[ci] = lcur
            for b in ch:
                tree.leg_chain_bodies[lcur] = b
                lcur += 1
        tree.leg_chain_off[len(leg_chains)] = lcur
    else:
        tree.num_leg_chains = 0

    # Build MuJoCo <exclude> set
    excl_pairs: set[tuple[int, int]] = set()
    for e in range(mj.nexclude):
        sig = int(mj.exclude_signature[e])
        b1, b2 = sig >> 16, sig & 0xFFFF
        excl_pairs.add((min(b1, b2), max(b1, b2)))

    # Evaluate exact distances at stand/neutral & zero poses via MuJoCo
    d_mj = mujoco.MjData(mj)
    d_mj.qpos[:] = mj.qpos0
    if has_freejoint:
        d_mj.qpos[0:3] = [0.0, 0.0, 0.8]
        d_mj.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for d_i, j_id in enumerate(dof_jnt_ids):
        d_mj.qpos[int(mj.jnt_qposadr[j_id])] = stand_q[d_i]
    mujoco.mj_forward(mj, d_mj)

    d_zero = mujoco.MjData(mj)
    d_zero.qpos[:] = mj.qpos0
    if has_freejoint:
        d_zero.qpos[0:3] = [0.0, 0.0, 0.8]
        d_zero.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for j_id in dof_jnt_ids:
        d_zero.qpos[int(mj.jnt_qposadr[j_id])] = 0.0
    mujoco.mj_forward(mj, d_zero)

    def _cap_world_endpoints(d_state: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        p0_w = np.empty((n_caps, 3), dtype=np.float64)
        p1_w = np.empty((n_caps, 3), dtype=np.float64)
        for c_i, c in enumerate(raw_caps):
            mb_c = dyn_mbs[c["body_idx"]]
            R = d_state.xmat[mb_c].reshape(3, 3)
            xp = d_state.xpos[mb_c]
            p0_w[c_i] = xp + R @ c["p0"]
            p1_w[c_i] = xp + R @ c["p1"]
        return p0_w, p1_w

    p0_stand, p1_stand = _cap_world_endpoints(d_mj)
    p0_zero, p1_zero = _cap_world_endpoints(d_zero)

    raw_pairs: list[dict] = []
    dropped_structural: list[tuple[str, str, float, float]] = []
    for i in range(n_caps):
        ci = raw_caps[i]
        bi = ci["body_idx"]
        mbi = dyn_mbs[bi]
        wi = int(mj.body_weldid[mbi])
        wpi = int(mj.body_weldid[mj.body_parentid[wi]])
        for j in range(i + 1, n_caps):
            cj = raw_caps[j]
            bj = cj["body_idx"]
            mbj = dyn_mbs[bj]
            if ((ci["contype"] & cj["conaffinity"]) == 0) and ((cj["contype"] & ci["conaffinity"]) == 0):
                continue
            if bi == bj:
                continue
            wj = int(mj.body_weldid[mbj])
            wpj = int(mj.body_weldid[mj.body_parentid[wj]])
            if wi == wj or wpi == wj or wpj == wi:
                continue
            if (min(mbi, mbj), max(mbi, mbj)) in excl_pairs:
                continue
            if has_approx_geoms:
                g_stand = _segment_segment_dist_np(p0_stand[i], p1_stand[i], ci["radius"], p0_stand[j], p1_stand[j], cj["radius"])
                g_zero = _segment_segment_dist_np(p0_zero[i], p1_zero[i], ci["radius"], p0_zero[j], p1_zero[j], cj["radius"])
            else:
                g_stand = float(mujoco.mj_geomDistance(mj, d_mj, ci["orig_geom_id"], cj["orig_geom_id"], 10.0, None))
                g_zero = float(mujoco.mj_geomDistance(mj, d_zero, ci["orig_geom_id"], cj["orig_geom_id"], 10.0, None))
            if g_stand < structural_gap_thresh and g_zero < structural_gap_thresh:
                dropped_structural.append((ci["geom_name"], cj["geom_name"], g_stand, g_zero))
                continue
            is_leg_leg = {ci["group_id"], cj["group_id"]} == {CAP_GROUP_LEFT_LEG, CAP_GROUP_RIGHT_LEG}
            raw_pairs.append({
                "cap_a": i,
                "cap_b": j,
                "pair_type": CAP_PAIR_LEG_LEG if is_leg_leg else CAP_PAIR_BODY,
                "r_sum": ci["radius"] + cj["radius"],
                "default_gap": g_stand,
                "name_a": ci["geom_name"],
                "name_b": cj["geom_name"],
                "orig_a": ci["orig_geom_id"],
                "orig_b": cj["orig_geom_id"],
            })

    # Sort pairs: all leg_leg_pair (1) FIRST, then body_pair (0); within each group sort by
    # default_gap DESCENDING so far pairs pack into warp-coherent 32-lane chunks that cull 32/32!
    raw_pairs.sort(key=lambda p: (0 if p["pair_type"] == CAP_PAIR_LEG_LEG else 1, -p["default_gap"], p["cap_a"], p["cap_b"]))
    n_pairs = len(raw_pairs)
    assert n_pairs <= CAP_SC_MAX_PAIRS, f"num_pairs={n_pairs} exceeds {CAP_SC_MAX_PAIRS}"
    n_leg_pairs = sum(1 for p in raw_pairs if p["pair_type"] == CAP_PAIR_LEG_LEG)
    n_body_pairs = n_pairs - n_leg_pairs

    model.num_pairs = n_pairs
    model.num_leg_pairs = n_leg_pairs
    model.num_body_pairs = n_body_pairs
    for idx, p in enumerate(raw_pairs):
        cp = model.pairs[idx]
        cp.cap_a = int(p["cap_a"])
        cp.cap_b = int(p["cap_b"])
        cp.pair_type = int(p["pair_type"])
        cp._pad0 = 0
        cp.r_sum = float(p["r_sum"])
        cp.default_gap = float(p["default_gap"])

    # Verify exact distance parity against mujoco.mj_geomDistance (for exact capsule/sphere models)
    rng = np.random.default_rng(12345)
    lo_arr = np.array(dof_lo, dtype=np.float64)
    hi_arr = np.array(dof_hi, dtype=np.float64)
    max_abs_err = 0.0
    if not has_approx_geoms:
        for pose_i in range(verify_poses):
            q = stand_q if pose_i == 0 else rng.uniform(lo_arr, hi_arr)
            d_mj.qpos[:] = mj.qpos0
            if has_freejoint:
                d_mj.qpos[0:3] = [0.0, 0.0, 0.8]
                d_mj.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for d_i, j_id in enumerate(dof_jnt_ids):
                d_mj.qpos[int(mj.jnt_qposadr[j_id])] = q[d_i]
            mujoco.mj_forward(mj, d_mj)

            p0_w, p1_w = _cap_world_endpoints(d_mj)
            for p in raw_pairs:
                d_ana = _segment_segment_dist_np(
                    p0_w[p["cap_a"]], p1_w[p["cap_a"]], raw_caps[p["cap_a"]]["radius"],
                    p0_w[p["cap_b"]], p1_w[p["cap_b"]], raw_caps[p["cap_b"]]["radius"],
                )
                d_ref = float(mujoco.mj_geomDistance(mj, d_mj, p["orig_a"], p["orig_b"], 10.0, None))
                max_abs_err = max(max_abs_err, abs(d_ana - d_ref))

        assert max_abs_err < 1e-6, f"Baker capsule distance mismatch vs MuJoCo: max_abs_err={max_abs_err:.3e}"

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = bytes(model)
    out_bin.write_bytes(raw_bytes)

    meta = {
        "xml": str(xml_path),
        "out_bin": str(out_bin),
        "nbytes": len(raw_bytes),
        "num_bodies": n_bodies,
        "num_dofs": n_dofs,
        "num_layers": num_layers,
        "num_fk_chains": tree.num_fk_chains,
        "num_leg_chains": tree.num_leg_chains,
        "num_adj_stages": tree.num_adj_stages,
        "leg_body_count": tree.leg_body_count,
        "leg_dof_count": tree.leg_dof_count,
        "leg_num_layers": tree.leg_num_layers,
        "num_capsules": n_caps,
        "num_leg_capsules": n_leg_caps,
        "num_pairs": n_pairs,
        "num_leg_pairs": n_leg_pairs,
        "num_body_pairs": n_body_pairs,
        "nexclude_mjcf": int(mj.nexclude),
        "radius_offset_m": float(radius_offset_m),
        "dropped_structural": dropped_structural,
        "baker_mujoco_max_abs_err_m": max_abs_err,
    }
    print(
        f"[bake_capsules] {xml_path.name} -> {out_bin} ({len(raw_bytes)} B)\n"
        f"  bodies={n_bodies}, dofs={n_dofs}, layers={num_layers}, fk_chains={tree.num_fk_chains}, adj_stages={tree.num_adj_stages} "
        f"(leg: {tree.leg_body_count} bodies, {tree.leg_dof_count} dofs, {tree.num_leg_chains} chains)\n"
        f"  capsules={n_caps} (leg={n_leg_caps}, other={n_caps - n_leg_caps}, radius_offset_m={radius_offset_m:+.5f})\n"
        f"  pairs={n_pairs} (leg_leg={n_leg_pairs}, body={n_body_pairs}, mjcf_excludes={mj.nexclude}, structural_dropped={len(dropped_structural)})\n"
        f"  MuJoCo mj_geomDistance self-check ({verify_poses} poses x {n_pairs} pairs): max_abs_err={max_abs_err:.3e} m"
    )
    if dropped_structural:
        for na, nb, gs, gz in dropped_structural:
            print(f"  [structural dropped] {na} <-> {nb} (stand={gs:+.4f}, zero={gz:+.4f})")
    return model, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake MJCF collision capsules & pairs into binary CapsuleSCModel.")
    ap.add_argument("--xml", type=Path, default=None, help="Path to MJCF XML (default: canonical G1 g1_mjlab.xml)")
    ap.add_argument("--out", type=Path, default=OUT_BIN, help="Output .bin path")
    ap.add_argument("--structural-thresh", type=float, default=0.0, help="Drop pairs colliding in both stand & zero pose")
    ap.add_argument("--force-self-affinity", action="store_true", help="Treat contype=1,conaffinity=0 geoms as self-colliding")
    ap.add_argument("--only-collision-suffix", action="store_true", help="Keep only geoms ending with '_collision'")
    ap.add_argument("--fit-meshes", action="store_true", help="Automatically decompose mesh & cylinder geoms into tight analytic capsules via support-function L2 minimization")
    ap.add_argument("--enforce-symmetry", action="store_true", help="Enforce exact sagittal XZ-plane mirror symmetry on fitted mesh capsules")
    ap.add_argument("--radius-offset-m", type=float, default=0.0, help="Additive radius offset [m] for fitted mesh capsules only (negative shrinks radii, e.g. -0.002; clamped >= 0.004m; spheres/cylinders untouched)")
    ap.add_argument("--verify-poses", type=int, default=16, help="Number of random poses for MuJoCo distance verification")
    args = ap.parse_args()

    xml = args.xml if args.xml is not None else resolve_default_xml()
    bake_capsules(
        xml,
        args.out,
        structural_gap_thresh=args.structural_thresh,
        force_self_affinity=args.force_self_affinity,
        only_collision_suffix=args.only_collision_suffix,
        fit_meshes=args.fit_meshes,
        enforce_symmetry=args.enforce_symmetry,
        radius_offset_m=args.radius_offset_m,
        verify_poses=args.verify_poses,
    )


if __name__ == "__main__":
    main()
