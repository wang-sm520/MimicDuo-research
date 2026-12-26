#!/usr/bin/env python3
"""Model Baker for G1Cuda: extracts exact MotrixSim LowModel -> baked/g1_mode_b.bin.

Verifies every topological invariant, eigendecomposes each body's CoM inertia tensor to
(diag_inertia, iquat) to < 1e-7 accuracy, and flattens all 41 Mode B floor primitives
(10 spheres + 31 capsules) into 72 analytical point-sphere floor contact test points.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XML_PATH = ROOT / "assets" / "scene_g1_mode_b.xml"
OUT_BIN = ROOT / "baked" / "g1_mode_b.bin"

G1_NB = 30
G1_NQ = 36
G1_NV = 35
G1_NV_PAD = 36
G1_NU = 29
G1_NLIM = 29
G1_NPTS = 72
G1_NNZ = 341
G1_NNZ_PAD = 344
G1_DESC_LEN = 308
G1_BAKED_MAGIC = 0x47314355
G1_BAKED_VERSION = 2


class G1Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class G1ForceModel(ctypes.Structure):
    _fields_ = [
        ("k", ctypes.c_float), ("d", ctypes.c_float), ("d0", ctypes.c_float), ("dmax", ctypes.c_float),
        ("width", ctypes.c_float), ("middle", ctypes.c_float), ("power", ctypes.c_float),
        ("force_type", ctypes.c_int32),
    ]


class G1ContactPoint(ctypes.Structure):
    _fields_ = [
        ("local_x", ctypes.c_float), ("local_y", ctypes.c_float), ("local_z", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("priority", ctypes.c_int32),
        ("friction", ctypes.c_float),
        ("_pad0", ctypes.c_int32),
    ]


class G1CudaModel(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_bodies", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),

        ("torso_body_idx", ctypes.c_int32),
        ("floor_priority", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("floor_friction", ctypes.c_float),

        ("gravity_x", ctypes.c_float),
        ("gravity_y", ctypes.c_float),
        ("gravity_z", ctypes.c_float),
        ("solver_tol", ctypes.c_float),

        ("max_iterations", ctypes.c_int32),
        ("num_pts", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),

        ("contact_fm", G1ForceModel),
        ("limit_fm", G1ForceModel),

        ("parent", ctypes.c_int32 * 32),
        ("axis_id", ctypes.c_int32 * 32),
        ("child_start", ctypes.c_int32 * 32),
        ("child_count", ctypes.c_int32 * 32),
        ("children", ctypes.c_int32 * 32),
        ("layer_offsets", ctypes.c_int32 * 16),
        ("layer_bodies", ctypes.c_int32 * 32),

        ("p2j_pos", G1Float4 * 32),
        ("p2j_quat", G1Float4 * 32),

        ("mass", ctypes.c_float * 32),
        ("com_local", G1Float4 * 32),
        ("diag_inertia", G1Float4 * 32),
        ("iquat", G1Float4 * 32),

        ("body_invweight0", ctypes.c_float * 32),
        ("dof_invweight0", ctypes.c_float * G1_NV_PAD),

        ("dof_armature", ctypes.c_float * G1_NV_PAD),
        ("dof_body", ctypes.c_int32 * G1_NV_PAD),

        ("body_anc_nnz", ctypes.c_int32 * 32),
        ("body_anc_dofs", ctypes.c_uint8 * (32 * 16)),

        ("row_off", ctypes.c_uint16 * G1_NV_PAD),
        ("dof_depth_pos", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_start", ctypes.c_uint16 * G1_NV_PAD),
        ("desc_count", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_dofs", ctypes.c_uint8 * G1_DESC_LEN),
        ("nz_ij", ctypes.c_uint16 * G1_NNZ_PAD),
        ("sym_pair_ij", ctypes.c_uint16 * 138),

        ("act_kp", ctypes.c_float * 32),
        ("act_kv", ctypes.c_float * 32),
        ("act_fmin", ctypes.c_float * 32),
        ("act_fmax", ctypes.c_float * 32),

        ("lim_lo", ctypes.c_float * 32),
        ("lim_hi", ctypes.c_float * 32),

        ("init_qpos", ctypes.c_float * G1_NV_PAD),
        ("init_ctrl", ctypes.c_float * 32),

        ("pts", G1ContactPoint * G1_NPTS),
    ]


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert proper 3x3 rotation matrix R (SO(3)) to unit quaternion (x, y, z, w)."""
    R = np.asarray(R, dtype=np.float64)
    if np.linalg.det(R) < 0:
        R = R.copy()
        R[:, 2] *= -1.0
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    return q


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def bake_model(xml_path: Path = XML_PATH, out_bin: Path = OUT_BIN) -> G1CudaModel:
    import motrixsim as mtx

    m = mtx.load_model(str(xml_path))
    low = m.low

    assert len(low.convex_hulls) == 0
    assert len(low.link_parent_indices) == 32
    assert len(low.joint_types) == 31
    assert m.num_dof_pos == G1_NQ
    assert m.num_dof_vel == G1_NV
    assert len(low.actuators) == G1_NU
    assert len(low.dof_limits) == G1_NLIM
    assert len(low.colliders) == 42

    data = G1CudaModel()
    data.magic = G1_BAKED_MAGIC
    data.version = G1_BAKED_VERSION
    data.num_bodies = G1_NB

    torso_link = int(low.link_low_maps[m.get_link_index("torso_link")].index)
    pelvis_link = int(low.link_low_maps[m.get_link_index("pelvis")].index)
    assert pelvis_link in (1, 2)
    assert torso_link == 17
    data.torso_body_idx = torso_link - 2

    data.dt = float(m.options.timestep)
    data.gravity_x = float(m.options.gravity[0])
    data.gravity_y = float(m.options.gravity[1])
    data.gravity_z = float(m.options.gravity[2])
    data.solver_tol = float(m.options.solver_tolerance)
    data.max_iterations = int(m.options.max_iterations)

    c0 = low.colliders[0]
    assert int(c0.shape) == 5
    data.floor_friction = float(c0.friction[0])
    data.floor_priority = int(c0.priority)

    fm = c0.contact_force
    data.contact_fm = G1ForceModel(
        float(fm.coeff[0]), float(fm.coeff[1]), float(fm.coeff[2]), float(fm.coeff[3]),
        float(fm.coeff[4]), float(fm.coeff[5]), float(fm.coeff[6]), int(fm.force_type),
    )
    lfm = low.dof_limits[0].force
    for lim in low.dof_limits:
        assert tuple(lim.force.coeff) == tuple(lfm.coeff)
    data.limit_fm = G1ForceModel(
        float(lfm.coeff[0]), float(lfm.coeff[1]), float(lfm.coeff[2]), float(lfm.coeff[3]),
        float(lfm.coeff[4]), float(lfm.coeff[5]), float(lfm.coeff[6]), int(lfm.force_type),
    )

    parents_link = [int(x) for x in low.link_parent_indices]
    ljoints = [int(x) for x in low.link_joint_indices]
    jtypes = [int(b) for b in low.joint_types]
    jpos = [int(x) for x in low.joint_dof_pos_indices]
    jvel = [int(x) for x in low.joint_dof_vel_indices]
    jaxes = np.asarray(low.joint_axes, dtype=np.float64).reshape(31, 3)
    trans = np.asarray(low.link_joint_translations, dtype=np.float64).reshape(32, 3)
    rots = np.asarray(low.link_joint_rotations, dtype=np.float64).reshape(32, 9)
    inerts = np.asarray(low.link_inertias, dtype=np.float64).reshape(32, 10)

    # Check virtual_trans (L1) & pelvis (L2) invariants
    assert parents_link[1] == 0 and parents_link[2] == 1
    assert np.allclose(trans[1], 0.0) and np.allclose(trans[2], 0.0)
    assert np.allclose(rots[1].reshape(3, 3), np.eye(3)) and np.allclose(rots[2].reshape(3, 3), np.eye(3))
    assert inerts[0, 0] == 0.0 and inerts[1, 0] == 0.0

    # Bodies b = 0..29 <-> Links L = 2..31
    parents_b = [-1] * G1_NB
    depths = [0] * G1_NB
    children_map: list[list[int]] = [[] for _ in range(G1_NB)]

    for b in range(G1_NB):
        L = b + 2
        if b == 0:
            parents_b[0] = -1
            depths[0] = 0
            data.axis_id[0] = 0
        else:
            pL = parents_link[L]
            pb = pL - 2
            assert 0 <= pb < b, f"Non-topological parent {pb} for body {b}"
            parents_b[b] = pb
            depths[b] = depths[pb] + 1
            children_map[pb].append(b)

            ji = ljoints[L]
            assert jtypes[ji] == 0, f"Expected revolute joint at body {b}"
            assert jpos[ji] == 6 + b and jvel[ji] == 5 + b, f"Unexpected dof map at body {b}"
            ax = jaxes[ji]
            if ax[0] > 0.999:
                data.axis_id[b] = 0
            elif ax[1] > 0.999:
                data.axis_id[b] = 1
            elif ax[2] > 0.999:
                data.axis_id[b] = 2
            else:
                raise ValueError(f"Non-cardinal axis {ax} at body {b}")

        data.parent[b] = parents_b[b]

        # parent_to_joint: rots[L] stores columns of E (parent -> child), so R_p2j = E^T has rows = columns of E!
        r = rots[L]
        E = np.array([[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]], dtype=np.float64)
        R_p2j = E.T
        qp2j = rotmat_to_quat_xyzw(R_p2j)
        assert np.allclose(quat_xyzw_to_rotmat(qp2j), R_p2j, atol=1e-6)
        data.p2j_pos[b] = G1Float4(float(trans[L, 0]), float(trans[L, 1]), float(trans[L, 2]), 0.0)
        data.p2j_quat[b] = G1Float4(float(qp2j[0]), float(qp2j[1]), float(qp2j[2]), float(qp2j[3]))

        # Inertias: [mass, hx, hy, hz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz]
        mass = float(inerts[L, 0])
        assert mass > 0.0
        h_vec = inerts[L, 1:4]
        c0_vec = h_vec / mass
        I_org = np.array([
            [inerts[L, 4], inerts[L, 5], inerts[L, 6]],
            [inerts[L, 5], inerts[L, 7], inerts[L, 8]],
            [inerts[L, 6], inerts[L, 8], inerts[L, 9]],
        ], dtype=np.float64)
        c2 = float(np.dot(c0_vec, c0_vec))
        I_com = I_org - mass * (c2 * np.eye(3) - np.outer(c0_vec, c0_vec))
        I_com = 0.5 * (I_com + I_com.T)
        eigvals, eigvecs = np.linalg.eigh(I_com)
        assert np.all(eigvals > 0.0), f"Non-SPD I_com at body {b}: {eigvals}"
        if np.linalg.det(eigvecs) < 0.0:
            eigvecs[:, 2] *= -1.0
        qi = rotmat_to_quat_xyzw(eigvecs)
        Ri = quat_xyzw_to_rotmat(qi)
        I_rec = Ri @ np.diag(eigvals) @ Ri.T + mass * (c2 * np.eye(3) - np.outer(c0_vec, c0_vec))
        rec_err = float(np.max(np.abs(I_rec - I_org)))
        assert rec_err < 1e-6, f"Inertia reconstruction error {rec_err} at body {b}"

        data.mass[b] = mass
        data.com_local[b] = G1Float4(float(c0_vec[0]), float(c0_vec[1]), float(c0_vec[2]), 0.0)
        data.diag_inertia[b] = G1Float4(float(eigvals[0]), float(eigvals[1]), float(eigvals[2]), 0.0)
        data.iquat[b] = G1Float4(float(qi[0]), float(qi[1]), float(qi[2]), float(qi[3]))

    # Children adjacency
    cc_cur = 0
    for b in range(G1_NB):
        data.child_start[b] = cc_cur
        data.child_count[b] = len(children_map[b])
        for ch in children_map[b]:
            data.children[cc_cur] = ch
            cc_cur += 1

    # Depth layers
    max_depth = max(depths)
    data.num_layers = max_depth + 1
    assert data.num_layers == 11, f"Expected 11 layers, got {data.num_layers}"
    l_cur = 0
    for d in range(data.num_layers):
        data.layer_offsets[d] = l_cur
        for b in range(G1_NB):
            if depths[b] == d:
                data.layer_bodies[l_cur] = b
                l_cur += 1
    data.layer_offsets[data.num_layers] = l_cur
    assert l_cur == G1_NB

    # Armature & DoF->body map
    num_vel_for_type = {0: 1, 1: 1, 2: 3, 3: 3}
    for j in range(31):
        arm = float(low.joint_armatures[j])
        for k in range(num_vel_for_type[jtypes[j]]):
            data.dof_armature[jvel[j] + k] = arm
    for d in range(G1_NV):
        data.dof_body[d] = 0 if d < 6 else (d - 5)

    # Ancestor DoFs per body & ancestor bitmasks per DoF
    body_masks = [0] * G1_NB
    for b in range(G1_NB):
        mask = 0x3F  # pelvis DoFs 0..5 are ancestors of every body
        curr = b
        while curr > 0:
            mask |= 1 << (5 + curr)
            curr = parents_b[curr]
        body_masks[b] = mask
        anc_dofs = [d for d in range(G1_NV) if (mask >> d) & 1]
        assert len(anc_dofs) <= 16 and anc_dofs[:6] == [0, 1, 2, 3, 4, 5]
        data.body_anc_nnz[b] = len(anc_dofs)
        for k, d in enumerate(anc_dofs):
            data.body_anc_dofs[b * 16 + k] = d

    # Pre-baked body_invweight0 & dof_invweight0 at standing pose (exact MuJoCo definition!)
    mj = mujoco.MjModel.from_xml_path(str(xml_path))
    for b in range(G1_NB):
        data.body_invweight0[b] = float(mj.body_invweight0[b + 1, 0])
        assert data.body_invweight0[b] > 0.0
    for d in range(G1_NV):
        data.dof_invweight0[d] = float(mj.dof_invweight0[d])
        assert data.dof_invweight0[d] > 0.0

    # Exact Tree-Packed Sparse Lower-Triangle Tables (341 non-zeros!)
    row_cols: list[list[int]] = []
    cur_off = 0
    nz_idx = 0
    for d in range(G1_NV):
        data.row_off[d] = cur_off
        if d < 6:
            cols = list(range(d + 1))
            data.dof_depth_pos[d] = d
        else:
            b = d - 5
            nnz_b = int(data.body_anc_nnz[b])
            cols = [int(data.body_anc_dofs[b * 16 + k]) for k in range(nnz_b)]
            assert cols[-1] == d
            data.dof_depth_pos[d] = nnz_b - 1
            assert data.dof_depth_pos[d] == 5 + depths[b]
        row_cols.append(cols)
        for c in cols:
            data.nz_ij[nz_idx] = (d << 8) | c
            nz_idx += 1
        cur_off += len(cols)
    data.row_off[G1_NV] = cur_off
    assert cur_off == G1_NNZ and nz_idx == G1_NNZ, f"Expected {G1_NNZ} nnz, got {cur_off}"

    # Verify prefix-indexing theorem: for every row k and pair (pi >= pj),
    # row_off[ai] + pj maps to exact (ai, aj)!
    for d in range(G1_NV):
        cols = row_cols[d]
        for pi, ai in enumerate(cols):
            for pj in range(pi + 1):
                aj = cols[pj]
                slot = int(data.row_off[ai]) + pj
                assert int(data.nz_ij[slot]) == ((ai << 8) | aj), (
                    f"Prefix theorem failed for d={d}, pi={pi}(ai={ai}), pj={pj}(aj={aj})"
                )

    # Strict descendants j > i of each DoF i (for O(nnz) symmetric tree matvec H * x!)
    desc_cursor = 0
    for i in range(G1_NV):
        data.desc_start[i] = desc_cursor
        pos_i = int(data.dof_depth_pos[i])
        cnt = 0
        for j in range(i + 1, G1_NV):
            if i in row_cols[j]:
                # Verify direct index H_nz[row_off[j] + pos_i] == (j, i)!
                slot = int(data.row_off[j]) + pos_i
                assert int(data.nz_ij[slot]) == ((j << 8) | i)
                data.desc_dofs[desc_cursor] = j
                desc_cursor += 1
                cnt += 1
        data.desc_count[i] = cnt
    assert desc_cursor == G1_NNZ - G1_NV, f"Expected {G1_NNZ - G1_NV} descendants, got {desc_cursor}"

    # Symmetric pair table for max 16 ancestor DoFs: (pi << 8) | pj, 0 <= pj <= pi < 16 (136 entries)
    p_idx = 0
    for i in range(16):
        for j in range(i + 1):
            data.sym_pair_ij[p_idx] = (i << 8) | j
            p_idx += 1
    assert p_idx == 136

    # Actuators & limits
    for i, act in enumerate(low.actuators):
        ji = int(act.target.target_id)
        assert jpos[ji] == 7 + i and jvel[ji] == 6 + i
        data.act_kp[i] = float(act.gain)
        data.act_kv[i] = float(act.damping)
        data.act_fmin[i] = float(act.force_range[0])
        data.act_fmax[i] = float(act.force_range[1])

    for i, lim in enumerate(low.dof_limits):
        assert int(lim.dof_pos_index) == 7 + i and int(lim.dof_vel_index) == 6 + i
        data.lim_lo[i] = float(lim.lower)
        data.lim_hi[i] = float(lim.upper)

    # Initial stand pose & ctrl
    q_init = np.asarray(m.compute_init_dof_pos(), dtype=np.float32)
    for k in range(G1_NQ):
        data.init_qpos[k] = float(q_init[k])
    for k in range(G1_NU):
        data.init_ctrl[k] = float(q_init[7 + k])

    # Flatten all 41 analytical robot colliders (10 spheres + 31 capsules) -> 72 contact points
    pts_list: list[G1ContactPoint] = []
    for c_idx in range(1, len(low.colliders)):
        c = low.colliders[c_idx]
        shape = int(c.shape)
        b_idx = int(c.parent.index) - 2
        assert 0 <= b_idx < G1_NB
        lpos = np.array([float(c.translation[0]), float(c.translation[1]), float(c.translation[2])], dtype=np.float64)
        lquat = np.array([float(c.rotation[0]), float(c.rotation[1]), float(c.rotation[2]), float(c.rotation[3])], dtype=np.float64)
        prio = int(c.priority)
        fric = float(c.friction[0])

        if shape == 0:  # Sphere
            rad = float(c.size[0])
            pts_list.append(G1ContactPoint(
                float(lpos[0]), float(lpos[1]), float(lpos[2]), rad,
                b_idx, prio, fric, 0,
            ))
        elif shape == 2:  # Capsule: size = (half_height, radius)
            hh = float(c.size[0])
            rad = float(c.size[1])
            R_loc = quat_xyzw_to_rotmat(lquat)
            z_loc = R_loc[:, 2]
            for sg in (1.0, -1.0):
                p_end = lpos + sg * hh * z_loc
                pts_list.append(G1ContactPoint(
                    float(p_end[0]), float(p_end[1]), float(p_end[2]), rad,
                    b_idx, prio, fric, 0,
                ))
        else:
            raise ValueError(f"Unsupported collider shape {shape}")

    assert len(pts_list) == G1_NPTS, f"Expected {G1_NPTS} contact points, got {len(pts_list)}"
    data.num_pts = len(pts_list)
    for i, pt in enumerate(pts_list):
        data.pts[i] = pt

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(data)
    out_bin.write_bytes(raw)
    print(f"[bake_g1] Baked {xml_path.name} -> {out_bin} ({len(raw)} bytes, {data.num_bodies} bodies, {data.num_layers} layers, {data.num_pts} contact points, torso={data.torso_body_idx})")
    return data


def bake_mujoco_model(mj: mujoco.MjModel, out_bin: Path) -> G1CudaModel:
    """Bake an exact mjlab / NablaMimic MuJoCo MjModel directly into G1CudaModel binary."""
    assert mj.nbody == G1_NB + 1, f"Expected {G1_NB + 1} MuJoCo bodies, got {mj.nbody}"
    assert mj.nq == G1_NQ and mj.nv == G1_NV and mj.nu == G1_NU

    data = G1CudaModel()
    data.magic = G1_BAKED_MAGIC
    data.version = G1_BAKED_VERSION
    data.num_bodies = G1_NB
    data.torso_body_idx = int(mj.body("torso_link").id) - 1
    assert data.torso_body_idx == 15

    data.dt = float(mj.opt.timestep)
    data.gravity_x = float(mj.opt.gravity[0])
    data.gravity_y = float(mj.opt.gravity[1])
    data.gravity_z = float(mj.opt.gravity[2])
    data.solver_tol = 1e-4
    data.max_iterations = int(mj.opt.iterations)

    # Floor friction 1.0, priority 0; foot geoms get priority 1 so per-world xi.friction overrides feet exactly!
    data.floor_friction = 1.0
    data.floor_priority = 0

    # ImpedanceSpring matching solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0)
    tc, dr = float(mj.jnt_solref[1, 0]), float(mj.jnt_solref[1, 1])
    d0, dmax, width, mid, power = [float(x) for x in mj.jnt_solimp[1]]
    k_imp = 1.0 / (tc * tc * dr * dr)
    d_imp = 2.0 / tc
    data.contact_fm = G1ForceModel(k_imp, d_imp, d0, dmax, width, mid, power, 3)
    data.limit_fm = G1ForceModel(k_imp, d_imp, d0, dmax, width, mid, power, 3)

    # Tree topology, transforms, and inertias (bodies b=0..29 <-> MuJoCo bodies mb=1..30)
    parents_b = [-1] * G1_NB
    depths = [0] * G1_NB
    children_map: list[list[int]] = [[] for _ in range(G1_NB)]

    for b in range(G1_NB):
        mb = b + 1
        if b == 0:
            parents_b[0] = -1
            depths[0] = 0
            data.axis_id[0] = 0
            data.p2j_pos[0] = G1Float4(0.0, 0.0, 0.0, 0.0)
            data.p2j_quat[0] = G1Float4(0.0, 0.0, 0.0, 1.0)
        else:
            pb = int(mj.body_parentid[mb]) - 1
            assert 0 <= pb < b
            parents_b[b] = pb
            depths[b] = depths[pb] + 1
            children_map[pb].append(b)

            j_id = int(mj.body_jntadr[mb])
            assert int(mj.body_jntnum[mb]) == 1 and int(mj.jnt_type[j_id]) == int(mujoco.mjtJoint.mjJNT_HINGE)
            assert int(mj.jnt_qposadr[j_id]) == 6 + b and int(mj.jnt_dofadr[j_id]) == 5 + b
            assert np.allclose(mj.jnt_pos[j_id], 0.0, atol=1e-7)
            ax = mj.jnt_axis[j_id]
            if ax[0] > 0.999:
                data.axis_id[b] = 0
            elif ax[1] > 0.999:
                data.axis_id[b] = 1
            elif ax[2] > 0.999:
                data.axis_id[b] = 2
            else:
                raise ValueError(f"Non-cardinal axis {ax} at body {b}")

            bp = mj.body_pos[mb]
            bq = mj.body_quat[mb]  # MuJoCo wxyz -> xyzw
            data.p2j_pos[b] = G1Float4(float(bp[0]), float(bp[1]), float(bp[2]), 0.0)
            data.p2j_quat[b] = G1Float4(float(bq[1]), float(bq[2]), float(bq[3]), float(bq[0]))

        data.parent[b] = parents_b[b]
        data.mass[b] = float(mj.body_mass[mb])
        ip = mj.body_ipos[mb]
        di = mj.body_inertia[mb]
        iq = mj.body_iquat[mb]  # MuJoCo wxyz -> xyzw
        data.com_local[b] = G1Float4(float(ip[0]), float(ip[1]), float(ip[2]), 0.0)
        data.diag_inertia[b] = G1Float4(float(di[0]), float(di[1]), float(di[2]), 0.0)
        data.iquat[b] = G1Float4(float(iq[1]), float(iq[2]), float(iq[3]), float(iq[0]))

    cc_cur = 0
    for b in range(G1_NB):
        data.child_start[b] = cc_cur
        data.child_count[b] = len(children_map[b])
        for ch in children_map[b]:
            data.children[cc_cur] = ch
            cc_cur += 1

    data.num_layers = max(depths) + 1
    assert data.num_layers == 11
    l_cur = 0
    for d in range(data.num_layers):
        data.layer_offsets[d] = l_cur
        for b in range(G1_NB):
            if depths[b] == d:
                data.layer_bodies[l_cur] = b
                l_cur += 1
    data.layer_offsets[data.num_layers] = l_cur
    assert l_cur == G1_NB

    for d in range(G1_NV):
        data.dof_armature[d] = float(mj.dof_armature[d])
        data.dof_body[d] = 0 if d < 6 else (d - 5)

    for b in range(G1_NB):
        mask = 0x3F
        curr = b
        while curr > 0:
            mask |= 1 << (5 + curr)
            curr = parents_b[curr]
        anc_dofs = [d for d in range(G1_NV) if (mask >> d) & 1]
        assert len(anc_dofs) <= 16 and anc_dofs[:6] == [0, 1, 2, 3, 4, 5]
        data.body_anc_nnz[b] = len(anc_dofs)
        for k, d in enumerate(anc_dofs):
            data.body_anc_dofs[b * 16 + k] = d

    for b in range(G1_NB):
        data.body_invweight0[b] = float(mj.body_invweight0[b + 1, 0])
    for d in range(G1_NV):
        data.dof_invweight0[d] = float(mj.dof_invweight0[d])

    # Tree-packed lower triangle (341 non-zeros)
    row_cols: list[list[int]] = []
    cur_off = 0
    nz_idx = 0
    for d in range(G1_NV):
        data.row_off[d] = cur_off
        if d < 6:
            cols = list(range(d + 1))
            data.dof_depth_pos[d] = d
        else:
            b = d - 5
            nnz_b = int(data.body_anc_nnz[b])
            cols = [int(data.body_anc_dofs[b * 16 + k]) for k in range(nnz_b)]
            assert cols[-1] == d
            data.dof_depth_pos[d] = nnz_b - 1
        row_cols.append(cols)
        for c in cols:
            data.nz_ij[nz_idx] = (d << 8) | c
            nz_idx += 1
        cur_off += len(cols)
    data.row_off[G1_NV] = cur_off
    assert cur_off == G1_NNZ and nz_idx == G1_NNZ

    desc_cursor = 0
    for i in range(G1_NV):
        data.desc_start[i] = desc_cursor
        pos_i = int(data.dof_depth_pos[i])
        cnt = 0
        for j in range(i + 1, G1_NV):
            if i in row_cols[j]:
                assert int(data.nz_ij[int(data.row_off[j]) + pos_i]) == ((j << 8) | i)
                data.desc_dofs[desc_cursor] = j
                desc_cursor += 1
                cnt += 1
        data.desc_count[i] = cnt
    assert desc_cursor == G1_NNZ - G1_NV

    p_idx = 0
    for i in range(16):
        for j in range(i + 1):
            data.sym_pair_ij[p_idx] = (i << 8) | j
            p_idx += 1
    assert p_idx == 136

    # Actuators & joint limits (mjlab G1 uses jnt_actfrcrange for effort limits!)
    for i in range(G1_NU):
        j_id = int(mj.actuator_trnid[i, 0])
        assert int(mj.jnt_qposadr[j_id]) == 7 + i and int(mj.jnt_dofadr[j_id]) == 6 + i
        data.act_kp[i] = float(mj.actuator_gainprm[i, 0])
        data.act_kv[i] = float(-mj.actuator_biasprm[i, 2])
        if bool(mj.actuator_forcelimited[i]):
            fmin, fmax = float(mj.actuator_forcerange[i, 0]), float(mj.actuator_forcerange[i, 1])
        else:
            fmin, fmax = float(mj.jnt_actfrcrange[j_id, 0]), float(mj.jnt_actfrcrange[j_id, 1])
        assert fmax > 0.0 and fmin < 0.0, f"Invalid force range ({fmin}, {fmax}) at actuator {i}"
        data.act_fmin[i] = fmin
        data.act_fmax[i] = fmax
        data.lim_lo[i] = float(mj.jnt_range[j_id, 0])
        data.lim_hi[i] = float(mj.jnt_range[j_id, 1])

    q0_mj = mj.qpos0.astype(np.float64)
    q0_xyzw = q0_mj.copy()
    q0_xyzw[3:7] = [q0_mj[4], q0_mj[5], q0_mj[6], q0_mj[3]]
    for k in range(G1_NQ):
        data.init_qpos[k] = float(q0_xyzw[k])
    for k in range(G1_NU):
        data.init_ctrl[k] = float(q0_xyzw[7 + k])

    # Flatten all collision geoms (spheres + capsules) -> analytical floor test points!
    pts_list: list[G1ContactPoint] = []
    for g in range(mj.ngeom):
        name = mj.geom(g).name or ""
        if name == "floor" or not name.endswith("_collision"):
            continue
        b_idx = int(mj.geom_bodyid[g]) - 1
        assert 0 <= b_idx < G1_NB
        is_foot = "_foot" in name
        prio = 1 if is_foot else 0
        fric = 0.6 if is_foot else 1.0
        lpos = mj.geom_pos[g].astype(np.float64)
        gq_wxyz = mj.geom_quat[g].astype(np.float64)
        gq_xyzw = np.array([gq_wxyz[1], gq_wxyz[2], gq_wxyz[3], gq_wxyz[0]], dtype=np.float64)
        gt = int(mj.geom_type[g])
        if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            rad = float(mj.geom_size[g, 0])
            pts_list.append(G1ContactPoint(float(lpos[0]), float(lpos[1]), float(lpos[2]), rad, b_idx, prio, fric, 0))
        elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            rad = float(mj.geom_size[g, 0])
            hh = float(mj.geom_size[g, 1])
            z_loc = quat_xyzw_to_rotmat(gq_xyzw)[:, 2]
            for sg in (1.0, -1.0):
                p_end = lpos + sg * hh * z_loc
                pts_list.append(G1ContactPoint(
                    float(p_end[0]), float(p_end[1]), float(p_end[2]), rad, b_idx, prio, fric, 0,
                ))
        else:
            raise ValueError(f"Unsupported collision geom type {gt} on {name}")

    assert 1 <= len(pts_list) <= G1_NPTS, f"Point count {len(pts_list)} exceeds G1_NPTS={G1_NPTS}"
    data.num_pts = len(pts_list)
    for i, pt in enumerate(pts_list):
        data.pts[i] = pt

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(data)
    out_bin.write_bytes(raw)
    print(f"[bake_g1] Baked NablaMimic mjlab G1 -> {out_bin} ({len(raw)} bytes, {data.num_bodies} bodies, {data.num_layers} layers, {data.num_pts} contact points, torso={data.torso_body_idx})")
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nablamimic", action="store_true", help="Bake NablaMimic mjlab G1 model -> baked/g1_nablamimic.bin")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.nablamimic:
        import sys
        sys.path.insert(0, str(ROOT / "third_party" / "NablaMimic" / "src"))
        from nablamimic.env import EnvConfig, build_model
        mj, _ = build_model(EnvConfig())
        out_path = Path(args.out) if args.out else (ROOT / "baked" / "g1_nablamimic.bin")
        bake_mujoco_model(mj, out_path)
    else:
        out_path = Path(args.out) if args.out else OUT_BIN
        bake_model(XML_PATH, out_path)
