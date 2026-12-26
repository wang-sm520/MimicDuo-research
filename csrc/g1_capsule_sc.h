#pragma once
// Self-contained Native CUDA Analytic Capsule-Capsule Self-Collision & Exact VJP Engine ABI.
// General kinematic-tree capsule representation: supports Unitree G1 (30 bodies, 29 DOFs,
// 33 capsules/spheres, 469 pairs) and generalizes cleanly to dexterous hands & arbitrary robots
// up to 64 bodies, 64 DOFs, 128 capsules/spheres, and 2048 filtered collision pairs.
//
// Conventions:
//   - Body quaternions inside CapsuleBodyTree: xyzw unit quaternions (matching G1CUDA).
//   - xpose entry point supports BOTH xyzw (xquat_wxyz=0) and wxyz (xquat_wxyz=1) layouts.
//   - Spheres are represented cleanly as zero-length capsules (p0_local == p1_local, len2 == 0).
//   - Capsule pairs are sorted with all leg_leg_pair (pair_type==1) first [0..num_leg_pairs-1],
//     followed by body_pair (pair_type==0) [num_leg_pairs..num_pairs-1], descending by default_gap
//     within each group for maximum warp-level bounding-sphere culling coherence.
//   - Capsules are sorted with all leg capsules (group_id in {1,2}) first [0..num_leg_capsules-1].

#include <cstddef>
#include <cstdint>

static constexpr uint32_t CAP_SC_MAGIC   = 0x43415053u; // "CAPS"
static constexpr uint32_t CAP_SC_VERSION = 2u;

static constexpr int CAP_SC_MAX_BODIES   = 64;
static constexpr int CAP_SC_MAX_DOFS     = 64;
static constexpr int CAP_SC_MAX_LAYERS   = 32;
static constexpr int CAP_SC_MAX_CAPSULES = 128;
static constexpr int CAP_SC_MAX_PAIRS    = 2048;

static constexpr int CAP_SC_MAX_FK_CHAINS       = 32;
static constexpr int CAP_SC_MAX_FK_CHAIN_BODIES = 256;
static constexpr int CAP_SC_MAX_LEG_CHAINS      = 16;
static constexpr int CAP_SC_MAX_LEG_CHAIN_BODIES = 128;
static constexpr int CAP_SC_MAX_ADJ_STAGES      = 16;

// Capsule group_id values
static constexpr int CAP_GROUP_TORSO_OTHER = 0;
static constexpr int CAP_GROUP_LEFT_LEG    = 1;
static constexpr int CAP_GROUP_RIGHT_LEG   = 2;
static constexpr int CAP_GROUP_LEFT_ARM    = 3;
static constexpr int CAP_GROUP_RIGHT_ARM   = 4;

// CapsulePair pair_type values
static constexpr uint16_t CAP_PAIR_BODY    = 0u;
static constexpr uint16_t CAP_PAIR_LEG_LEG = 1u;

// Packed 48-byte body transform node (3 x LDG.128 per body in chain FK!)
struct alignas(16) BodyFKNode {
    float local_pos[3];    // translation from parent origin to body origin
    float _pad_p;
    float local_quat[4];   // [x, y, z, w] unit quaternion (parent -> body)
    float joint_axis[3];   // unit hinge axis in body frame (all 0 if fixed body)
    float _pad_a;
};
static_assert(sizeof(BodyFKNode) == 48, "BodyFKNode must be 48 bytes");

// Generic kinematic tree (pelvis/root body = 0, topologically sorted so parent[b] < b)
struct alignas(16) CapsuleBodyTree {
    int32_t num_bodies;
    int32_t num_dofs;
    int32_t num_layers;
    int32_t leg_body_count;

    int32_t leg_dof_count;
    int32_t leg_num_layers;
    int32_t num_fk_chains;
    int32_t num_leg_chains;

    int32_t num_adj_stages;
    int32_t _pad0;
    int32_t _pad1;
    int32_t _pad2;

    // Tree topology (bodies 0..num_bodies-1)
    int32_t parent[CAP_SC_MAX_BODIES];          // -1 for root body 0
    int32_t joint_dof[CAP_SC_MAX_BODIES];       // -1 for root/fixed body, else 0..num_dofs-1
    int32_t axis_type[CAP_SC_MAX_BODIES];       // 0=+X, 1=+Y, 2=+Z, -1=general unit 3D axis

    // Children adjacency for zero-atomic reverse-tree adjoint
    int32_t child_start[CAP_SC_MAX_BODIES];
    int32_t child_count[CAP_SC_MAX_BODIES];
    int32_t children[CAP_SC_MAX_BODIES];

    // Depth-ordered BFS layers (fallback for >32 leaf chains)
    int32_t layer_offsets[CAP_SC_MAX_LAYERS];
    int32_t layer_bodies[CAP_SC_MAX_BODIES];

    // Leg-only kinematic subtree
    int32_t leg_layer_offsets[CAP_SC_MAX_LAYERS];
    int32_t leg_layer_bodies[CAP_SC_MAX_BODIES];
    int32_t leg_child_start[CAP_SC_MAX_BODIES];
    int32_t leg_child_count[CAP_SC_MAX_BODIES];
    int32_t leg_children[CAP_SC_MAX_BODIES];
    int32_t leg_dofs[CAP_SC_MAX_DOFS];

    // General root-to-leaf register-chain FK tables (0 warp barriers inside chain!)
    int32_t fk_chain_off[CAP_SC_MAX_FK_CHAINS + 1];
    int32_t fk_chain_write[CAP_SC_MAX_FK_CHAINS];
    uint8_t fk_chain_bodies[CAP_SC_MAX_FK_CHAIN_BODIES];

    // General leg-only register-chain FK/Adjoint tables (0 warp barriers for P_init!)
    int32_t leg_chain_off[CAP_SC_MAX_LEG_CHAINS + 1];
    uint8_t leg_chain_bodies[CAP_SC_MAX_LEG_CHAIN_BODIES];

    // General staged reverse-tree register-chain adjoint tables (1 barrier for G1!)
    int32_t adj_stage_off[CAP_SC_MAX_ADJ_STAGES + 1];
    int32_t adj_seg_off[CAP_SC_MAX_BODIES + 1];
    uint8_t adj_seg_bodies[CAP_SC_MAX_BODIES];

    // Packed parent-to-body transforms & unit hinge axes
    BodyFKNode nodes[CAP_SC_MAX_BODIES];

    // Joint limits & neutral/default joint angles
    float joint_lo[CAP_SC_MAX_DOFS];
    float joint_hi[CAP_SC_MAX_DOFS];
    float default_q[CAP_SC_MAX_DOFS];
};

// Single collision capsule (or sphere with p0_local == p1_local, len2 == 0)
struct alignas(16) CapsuleGeom {
    float   p0_local[3];
    float   radius;
    float   p1_local[3];
    float   len2;          // ||p1_local - p0_local||^2 (0.0f for sphere)
    float   u_local[3];    // p1_local - p0_local
    float   inv_len2;      // (len2 > 1e-12f) ? (1.0f / len2) : 0.0f
    int32_t body_idx;      // 0..num_bodies-1
    int32_t group_id;      // 0=torso/other, 1=left_leg, 2=right_leg, 3=left_arm, 4=right_arm
    int32_t orig_geom_id;  // original MJCF geom index (for diagnostics & MuJoCo parity tests)
    int32_t _pad0;
};
static_assert(sizeof(CapsuleGeom) == 64, "CapsuleGeom must be 64 bytes");

// Filtered collidable capsule pair
struct alignas(16) CapsulePair {
    uint16_t cap_a;        // index into capsules[0..num_capsules-1]
    uint16_t cap_b;
    uint16_t pair_type;    // 0=body_pair, 1=leg_leg_pair
    uint16_t _pad0;
    float    r_sum;        // capsules[cap_a].radius + capsules[cap_b].radius
    float    default_gap;  // exact gap in neutral/stand pose [m]
};
static_assert(sizeof(CapsulePair) == 16, "CapsulePair must be 16 bytes");

// Complete baked binary model (~49 KB; lives in L1-cached __device__ memory, uploaded once)
struct alignas(16) CapsuleSCModel {
    uint32_t magic;
    uint32_t version;
    int32_t  num_capsules;
    int32_t  num_pairs;

    int32_t  num_leg_pairs;
    int32_t  num_body_pairs;
    int32_t  num_leg_capsules;
    int32_t  _pad0;

    CapsuleBodyTree tree;
    CapsuleGeom     capsules[CAP_SC_MAX_CAPSULES];
    CapsulePair     pairs[CAP_SC_MAX_PAIRS];
};

// Runtime self-collision cost configuration (exact MimicNow / G1SelfCollisionCost semantics + optional C^1 quad barrier)
struct alignas(16) CapsuleSCConfig {
    float   leg_weight;          // default 1.0f
    float   leg_margin;          // default 0.05f
    float   body_weight;         // default 0.1f
    float   body_margin;         // default 0.01f
    float   body_floor;          // default 0.01f
    float   max_step_reward;     // default 0.10f
    float   cap_clamp;           // default 3.0f
    int32_t skip_leg_pairs;      // default 1 (exclude leg_leg_pair from body admissibility)
    int32_t quad_barrier;        // 0 = linear hinge u, 1 = C^1 smooth quadratic barrier u^2
    int32_t project_soft_limits; // 0 = off (exact VJP), 1 = project out outward soft-limit gradients
    float   soft_limit_ratio;    // default 0.90f (soft_lo/hi = mid +/- ratio * (hi - lo) / 2)
    int32_t _pad_cfg;            // keeps sizeof(CapsuleSCConfig) == 48 bytes
};
static_assert(sizeof(CapsuleSCConfig) == 48, "CapsuleSCConfig must be 48 bytes");

#ifdef __cplusplus
extern "C" {
#endif

// Model lifecycle (supports multiple loaded models or default nullptr handle)
void* g1_capsule_sc_load(const char* bin_path, int device_id);
void* g1_capsule_sc_load_from_memory(const void* data, size_t nbytes, int device_id);
void  g1_capsule_sc_free(void* handle);
int   g1_capsule_sc_get_info(
    const void* handle,
    int* out_num_bodies,
    int* out_num_dofs,
    int* out_num_capsules,
    int* out_num_pairs,
    int* out_num_leg_pairs,
    int* out_num_body_pairs,
    int* out_num_leg_dofs
);

// 1. Joint-space forward + exact analytical reverse-tree VJP (100% CUDA-Graph-safe)
int g1_launch_capsule_sc_q_fwd_bwd(
    const void*            handle,
    int                    batch_size,
    const float*           q,
    const float*           q_ref,
    const CapsuleSCConfig* cfg,
    float*                 out_cost,
    float*                 out_dq,
    void*                  stream
);

// 1b. K2.5 Additive Strided/Indexed Joint-Space Forward + VJP (zero 48x copy_ when passing [H, W, 36]!)
int g1_launch_capsule_sc_q_strided_fwd_bwd(
    const void*            handle,
    int                    batch_size,
    const float*           q,
    int                    q_stride,
    int                    q_offset,
    const float*           q_ref,
    int                    qr_stride,
    int                    qr_offset,
    const int32_t*         qr_idx_i32, // [batch_size] or nullptr (direct row indexing)
    const CapsuleSCConfig* cfg,
    float*                 out_cost,
    float*                 out_dq,
    void*                  stream
);

// 2. Precomputed body-pose forward + exact analytical VJP (100% CUDA-Graph-safe, zero extra FK)
int g1_launch_capsule_sc_xpose_fwd_bwd(
    const void*            handle,
    int                    batch_size,
    int                    body_stride,
    int                    body_offset,
    int                    xquat_wxyz,
    const float*           xpos,
    const float*           xquat,
    const float*           ref_xpos,
    const float*           ref_xquat,
    const CapsuleSCConfig* cfg,
    float*                 out_cost,
    float*                 out_gxpos,
    float*                 out_gxquat,
    void*                  stream
);

// 3. P_init fixed-shape Gauss-Newton leg separation (100% CUDA-Graph-safe)
int g1_launch_capsule_pinit_separate(
    const void*    handle,
    int            batch_size,
    int            q_stride,
    int            q_offset,
    float*         q_buf,
    const uint8_t* active_mask,
    float          gap,
    float          margin_eps,
    int            iters,
    uint8_t*       out_moved,
    void*          stream
);

// 4. Diagnostics & exact verification helpers (also CUDA-Graph-safe)
int g1_launch_capsule_sc_pair_dists(
    const void*  handle,
    int          batch_size,
    const float* q,
    float*       out_dists,
    void*        stream
);

int g1_launch_capsule_sc_leg_gap_grad(
    const void*  handle,
    int          batch_size,
    const float* q,
    float*       out_gap,
    float*       out_dg_dq,
    void*        stream
);

#ifdef __cplusplus
}
#endif
