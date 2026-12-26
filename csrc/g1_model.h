#pragma once
// Shared C++ / CUDA ABI for G1Cuda (MotrixSim-derived Differentiable Primal-Newton CUDA Engine for Unitree G1).
// Fixed topology: 30 physical bodies (b=0 pelvis, b=1..29 revolute links; MotrixSim links L=2..31),
// nq=36 (pos3 + quat_xyzw4 + 29 hinges), nv=35 (lin_w3 + ang_local3 + 29 hinges),
// nu=29 position actuators, 29 joint limits, 72 flattened analytical floor contact points.
// Tree-packed lower-triangle sparse storage: G1_NNZ = 341 exact non-zeros (zero fill-in for H, K, L).

#include <cstdint>

static constexpr int G1_NB           = 30;  // physical bodies (0=pelvis, 1..29=hinges)
static constexpr int G1_NUM_LINKS    = 32;  // full MotrixSim links (0=world, 1=vtrans, 2..31=bodies 0..29)
static constexpr int G1_NQ           = 36;
static constexpr int G1_NV           = 35;
static constexpr int G1_NV_PAD       = 36;
static constexpr int G1_NU           = 29;
static constexpr int G1_NLIM         = 29;
static constexpr int G1_NPTS         = 72;  // 10 spheres + 31*2 capsule endpoints
static constexpr int G1_MAX_CONTACTS = 48;  // 36 foot points + 12 extra limbs (zero global spill!)
static constexpr int G1_MAX_LAYERS   = 12;  // pelvis(0) + 10 hinge depths (1..10) = 11 layers
static constexpr int G1_NNZ          = 341; // exact lower-triangle non-zeros of G1 kinematic tree
static constexpr int G1_NNZ_PAD      = 344; // 16-byte padded
static constexpr int G1_DESC_LEN     = 308; // 341 - 35 = 306 strict descendants, padded to 308

static constexpr uint32_t G1_BAKED_MAGIC   = 0x47314355u; // "G1CU"
static constexpr uint32_t G1_BAKED_VERSION = 2u;

struct alignas(16) G1Float4 {
    float x, y, z, w;
};

struct alignas(16) G1ForceModel {
    float k, d, d0, dmax;
    float width, middle, power;
    int32_t force_type;
};

// Flattened analytical floor contact point (sphere center or capsule endpoint in body-local frame)
struct alignas(16) G1ContactPoint {
    float   local_x, local_y, local_z;
    float   radius;
    int32_t body_idx;     // 0..29
    int32_t priority;     // 0 or 1
    float   friction;     // default sliding friction mu
    int32_t _pad0;
};
static_assert(sizeof(G1ContactPoint) == 32, "G1ContactPoint must be 32 bytes");

// Complete static Unitree G1 model data (lives in L1-cached __device__ memory, uploaded once)
struct alignas(16) G1CudaModel {
    uint32_t magic;
    uint32_t version;
    int32_t  num_bodies;      // 30
    int32_t  num_layers;      // 11

    int32_t  torso_body_idx;  // 15 (MotrixSim link 17)
    int32_t  floor_priority;
    float    dt;
    float    floor_friction;

    float    gravity_x, gravity_y, gravity_z;
    float    solver_tol;

    int32_t  max_iterations;
    int32_t  num_pts;         // 72
    int32_t  _pad0, _pad1;

    G1ForceModel contact_fm;
    G1ForceModel limit_fm;

    // Tree topology (bodies 0..29, padded to 32)
    int32_t  parent[32];         // -1 for body 0
    int32_t  axis_id[32];        // 0=X, 1=Y, 2=Z for bodies 1..29
    int32_t  child_start[32];
    int32_t  child_count[32];
    int32_t  children[32];
    int32_t  layer_offsets[16];  // length num_layers + 1
    int32_t  layer_bodies[32];

    // Body transforms (parent body -> body joint origin)
    G1Float4 p2j_pos[32];        // xyz
    G1Float4 p2j_quat[32];       // xyzw (rotates joint frame -> parent body frame)

    // Body inertial properties (world-frame CRBA/RNE ready)
    float    mass[32];
    G1Float4 com_local[32];      // xyz = center of mass in body frame
    G1Float4 diag_inertia[32];   // xyz = principal moments of inertia about CoM
    G1Float4 iquat[32];          // xyzw = principal inertia frame rotation in body frame

    // Pre-baked static inverse inertia weights at standing pose (zero H^-1 needed at runtime!)
    float    body_invweight0[32];       // translational trace(J_pos H^-1 J_pos^T)/3 for bodies 0..29
    float    dof_invweight0[G1_NV_PAD]; // diag(H^-1) for DoFs 0..34

    // DoF properties (nv = 35, padded to 36)
    float    dof_armature[G1_NV_PAD];
    int32_t  dof_body[G1_NV_PAD];       // 0 for 0..5, d-5 for 6..34

    // Ancestor DoFs per body (ascending, max 16; first 6 are always 0..5)
    int32_t  body_anc_nnz[32];
    uint8_t  body_anc_dofs[32 * 16];

    // Exact Tree-Packed Sparse Lower-Triangle Tables (341 non-zeros!)
    uint16_t row_off[G1_NV_PAD];        // starting offset of row k in H_nz/K_nz (row_off[35] = 341)
    uint8_t  dof_depth_pos[G1_NV_PAD];  // index of DoF k inside any descendant's ancestor list
    uint16_t desc_start[G1_NV_PAD];     // start in desc_dofs for strict descendants j > i of DoF i
    uint8_t  desc_count[G1_NV_PAD];     // count of strict descendants j > i of DoF i
    uint8_t  desc_dofs[G1_DESC_LEN];    // strict descendant DoF indices j > i
    uint16_t nz_ij[G1_NNZ_PAD];         // (i << 8) | j for each of the 341 lower-triangle non-zeros
    uint16_t sym_pair_ij[138];          // (pi << 8) | pj for 0 <= pj <= pi < 16 (136 active, padded for 16B align)

    // 29 Position Actuators (dof_vel = 6+i, dof_pos = 7+i)
    float    act_kp[32];
    float    act_kv[32];
    float    act_fmin[32];
    float    act_fmax[32];

    // 29 Joint Limits (dof_vel = 6+i, dof_pos = 7+i)
    float    lim_lo[32];
    float    lim_hi[32];

    // Default initial state
    float    init_qpos[G1_NV_PAD]; // 36 floats (xyzw quat)
    float    init_ctrl[32];        // 29 floats

    // 72 Flattened analytical floor contact points
    G1ContactPoint pts[G1_NPTS];
};

// Runtime forward simulation configuration
struct alignas(16) G1SimConfig {
    int32_t num_worlds;
    int32_t substeps;
    int32_t max_iterations;         // Newton max iterations (default 12; converges in 2-5!)
    int32_t use_implicit_stiffness; // 1 = kv + dt*kp (default), 0 = kv
    int32_t warm_start;             // 1 = warm-start v_cur from previous substep v_star
    int32_t enable_gravity;         // 1 = normal, 0 = zero-g
    int32_t record_tape;            // 0 = pure forward, 1 = record 544B G1SubstepTape
    int32_t _pad0;
    float   dt;
    float   solver_tol;             // Newton gradient infinity-norm tolerance (default 1e-4)
    float   floor_friction;
    float   _pad1;
};

// Runtime adjoint configuration
struct alignas(16) G1AdjConfig {
    int32_t num_worlds;
    int32_t substeps;
    int32_t clamp_mode;             // 0 = keep -kv on clamped, 1 = exact drop, 2 = soft clamp exp(-o/delta)
    int32_t use_implicit_stiffness;
    float   clamp_soft;             // soft clamp width delta (e.g. 0.2f)
    float   grad_decay;             // per-control-step state cotangent decay (1.0f = exact)
    float   impulse_clip;           // <= 0 off; > 0 caps per-contact explicit geometric partials
    float   dt;
    float   floor_friction;
    int32_t enable_gravity;
    int32_t _pad0, _pad1;
};

// Ultra-compact per-substep tape record for exact analytical SPD IFT adjoint (544 B / world / substep!)
// 4 substeps x 4096 worlds x 544 B = 8.9 MB -> fits 100% inside RTX 4090 72 MB L2 cache!
struct alignas(16) G1SubstepTape {
    float    q_in[G1_NQ];                 // 144 B (offset 0)
    float    v_in[G1_NV];                 // 140 B (offset 144)
    float    v_star[G1_NV];               // 140 B (offset 284)
    uint32_t act_clamp_mask;              //   4 B (offset 424): bit i = actuator i saturated
    uint32_t lim_active_mask;             //   4 B (offset 428): bit i = limit i active
    uint32_t lim_sign_mask;               //   4 B (offset 432): bit i = 1 (lower) / 0 (upper)
    uint32_t n_contacts_flags;            //   4 B (offset 436): n_contacts(0..7) | nonconv(8) | failed(9)
    uint16_t con_meta[G1_MAX_CONTACTS];   //  96 B (offset 440): pt_idx(0..6) | facet_mask a0..a3 (bits 7..10)
    uint32_t _pad[2];                     //   8 B (offset 536) -> total 544 B
};
static_assert(sizeof(G1SubstepTape) == 544, "G1SubstepTape must be exactly 544 bytes");
