// Native XLA GPU Typed-FFI wrapper for G1Cuda (zero CPU sync, zero Python overhead, direct XLA stream).
// Single-TU build with g1_cuda.cu + static CUDA runtime (--cudart static) for portable sm_89 deployment.

#include "g1_cuda.cu"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

static ffi::Error check_cuda(int rc, const char* where) {
    if (rc == 0) return ffi::Error::Success();
    return ffi::Error::Internal(std::string(where) + ": CUDA error " + std::to_string(rc));
}

static ffi::Error g1_step_kin_impl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> q_in,
    ffi::Buffer<ffi::F32> v_in,
    ffi::Buffer<ffi::F32> ws_in,
    ffi::Buffer<ffi::F32> ctrl,
    ffi::Buffer<ffi::F32> friction,
    ffi::Buffer<ffi::F32> com,
    int32_t substeps,
    int32_t max_iterations,
    int32_t use_implicit_stiffness,
    int32_t warm_start,
    float   dt,
    float   solver_tol,
    float   floor_friction,
    ffi::ResultBuffer<ffi::F32> q_out,
    ffi::ResultBuffer<ffi::F32> v_out,
    ffi::ResultBuffer<ffi::F32> ws_out,
    ffi::ResultBuffer<ffi::F32> xpos,
    ffi::ResultBuffer<ffi::F32> xquat,
    ffi::ResultBuffer<ffi::F32> cvel,
    ffi::ResultBuffer<ffi::F32> scom
) {
    auto dims = q_in.dimensions();
    if (dims.size() != 2 || dims[1] != G1_NQ) {
        return ffi::Error::InvalidArgument("g1cuda_step_kin: q_in must have shape [W, 36]");
    }
    int32_t W = static_cast<int32_t>(dims[0]);
    G1SimConfig cfg{};
    cfg.num_worlds             = W;
    cfg.substeps               = substeps;
    cfg.max_iterations         = max_iterations;
    cfg.use_implicit_stiffness = use_implicit_stiffness;
    cfg.warm_start             = warm_start;
    cfg.enable_gravity         = 1;
    cfg.record_tape            = 0;
    cfg.dt                     = dt;
    cfg.solver_tol             = solver_tol;
    cfg.floor_friction         = floor_friction;

    int rc = g1_launch_forward_pure(
        &cfg,
        q_in.typed_data(), v_in.typed_data(), ctrl.typed_data(),
        friction.typed_data(), com.typed_data(),
        nullptr,
        q_out->typed_data(), v_out->typed_data(),
        ws_in.typed_data(), ws_out->typed_data(),
        0, nullptr, nullptr, 1,
        nullptr, nullptr, nullptr,
        stream
    );
    if (rc != 0) return check_cuda(rc, "g1_launch_forward_pure(step_kin)");

    rc = g1_launch_kin_fwd(
        W,
        q_out->typed_data(), v_out->typed_data(), com.typed_data(),
        xpos->typed_data(), xquat->typed_data(), cvel->typed_data(), scom->typed_data(),
        stream
    );
    return check_cuda(rc, "g1_launch_kin_fwd(step_kin)");
}

static ffi::Error g1_step_kin_fwd_impl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> q_in,
    ffi::Buffer<ffi::F32> v_in,
    ffi::Buffer<ffi::F32> ws_in,
    ffi::Buffer<ffi::F32> ctrl,
    ffi::Buffer<ffi::F32> friction,
    ffi::Buffer<ffi::F32> com,
    int32_t substeps,
    int32_t max_iterations,
    int32_t use_implicit_stiffness,
    int32_t warm_start,
    float   dt,
    float   solver_tol,
    float   floor_friction,
    ffi::ResultBuffer<ffi::F32> q_out,
    ffi::ResultBuffer<ffi::F32> v_out,
    ffi::ResultBuffer<ffi::F32> ws_out,
    ffi::ResultBuffer<ffi::F32> xpos,
    ffi::ResultBuffer<ffi::F32> xquat,
    ffi::ResultBuffer<ffi::F32> cvel,
    ffi::ResultBuffer<ffi::F32> scom,
    ffi::ResultBuffer<ffi::U8>  tape
) {
    auto dims = q_in.dimensions();
    if (dims.size() != 2 || dims[1] != G1_NQ) {
        return ffi::Error::InvalidArgument("g1cuda_step_kin_fwd: q_in must have shape [W, 36]");
    }
    int32_t W = static_cast<int32_t>(dims[0]);
    G1SimConfig cfg{};
    cfg.num_worlds             = W;
    cfg.substeps               = substeps;
    cfg.max_iterations         = max_iterations;
    cfg.use_implicit_stiffness = use_implicit_stiffness;
    cfg.warm_start             = warm_start;
    cfg.enable_gravity         = 1;
    cfg.record_tape            = 1;
    cfg.dt                     = dt;
    cfg.solver_tol             = solver_tol;
    cfg.floor_friction         = floor_friction;

    int rc = g1_launch_forward_pure(
        &cfg,
        q_in.typed_data(), v_in.typed_data(), ctrl.typed_data(),
        friction.typed_data(), com.typed_data(),
        nullptr,
        q_out->typed_data(), v_out->typed_data(),
        ws_in.typed_data(), ws_out->typed_data(),
        0, reinterpret_cast<G1SubstepTape*>(tape->typed_data()), nullptr, 1,
        nullptr, nullptr, nullptr,
        stream
    );
    if (rc != 0) return check_cuda(rc, "g1_launch_forward_pure(step_kin_fwd)");

    rc = g1_launch_kin_fwd(
        W,
        q_out->typed_data(), v_out->typed_data(), com.typed_data(),
        xpos->typed_data(), xquat->typed_data(), cvel->typed_data(), scom->typed_data(),
        stream
    );
    return check_cuda(rc, "g1_launch_kin_fwd(step_kin_fwd)");
}

static ffi::Error g1_step_kin_bwd_impl(
    cudaStream_t          stream,
    ffi::ScratchAllocator scratch,
    ffi::Buffer<ffi::U8>  tape,
    ffi::Buffer<ffi::F32> q_out,
    ffi::Buffer<ffi::F32> v_out,
    ffi::Buffer<ffi::F32> ctrl,
    ffi::Buffer<ffi::F32> friction,
    ffi::Buffer<ffi::F32> com,
    ffi::Buffer<ffi::F32> gq_out,
    ffi::Buffer<ffi::F32> gv_out,
    ffi::Buffer<ffi::F32> g_xpos,
    ffi::Buffer<ffi::F32> g_xquat,
    ffi::Buffer<ffi::F32> g_cvel,
    ffi::Buffer<ffi::F32> g_scom,
    int32_t substeps,
    int32_t clamp_mode,
    int32_t use_implicit_stiffness,
    float   dt,
    float   clamp_soft,
    float   grad_decay,
    float   impulse_clip,
    float   floor_friction,
    ffi::ResultBuffer<ffi::F32> gq_in,
    ffi::ResultBuffer<ffi::F32> gv_in,
    ffi::ResultBuffer<ffi::F32> gctrl
) {
    auto dims = q_out.dimensions();
    if (dims.size() != 2 || dims[1] != G1_NQ) {
        return ffi::Error::InvalidArgument("g1cuda_step_kin_bwd: q_out must have shape [W, 36]");
    }
    int32_t W = static_cast<int32_t>(dims[0]);
    if (W <= 0) return ffi::Error::Success();

    size_t q_bytes = (size_t)W * G1_NQ * sizeof(float);
    size_t v_bytes = (size_t)W * G1_NV * sizeof(float);
    auto opt_mem = scratch.Allocate(q_bytes + v_bytes);
    if (!opt_mem.has_value()) {
        return ffi::Error::Internal("g1cuda_step_kin_bwd: ScratchAllocator failed");
    }
    float* gq_tot = reinterpret_cast<float*>(*opt_mem);
    float* gv_tot = gq_tot + (size_t)W * G1_NQ;

    cudaError_t ce = cudaMemcpyAsync(gq_tot, gq_out.typed_data(), q_bytes, cudaMemcpyDeviceToDevice, stream);
    if (ce != cudaSuccess) return check_cuda((int)ce, "cudaMemcpyAsync(gq_tot)");
    ce = cudaMemcpyAsync(gv_tot, gv_out.typed_data(), v_bytes, cudaMemcpyDeviceToDevice, stream);
    if (ce != cudaSuccess) return check_cuda((int)ce, "cudaMemcpyAsync(gv_tot)");

    int rc = g1_launch_kin_vjp(
        W,
        q_out.typed_data(), v_out.typed_data(), com.typed_data(),
        g_xpos.typed_data(), g_xquat.typed_data(), g_cvel.typed_data(), g_scom.typed_data(),
        gq_tot, gv_tot,
        stream
    );
    if (rc != 0) return check_cuda(rc, "g1_launch_kin_vjp(step_kin_bwd)");

    G1AdjConfig acfg{};
    acfg.num_worlds             = W;
    acfg.substeps               = substeps;
    acfg.clamp_mode             = clamp_mode;
    acfg.use_implicit_stiffness = use_implicit_stiffness;
    acfg.clamp_soft             = clamp_soft;
    acfg.grad_decay             = grad_decay;
    acfg.impulse_clip           = impulse_clip;
    acfg.dt                     = dt;
    acfg.floor_friction         = floor_friction;
    acfg.enable_gravity         = 1;

    rc = g1_launch_adjoint(
        &acfg,
        reinterpret_cast<const G1SubstepTape*>(tape.typed_data()),
        ctrl.typed_data(), friction.typed_data(), com.typed_data(),
        gq_tot, gv_tot,
        gq_in->typed_data(), gv_in->typed_data(), gctrl->typed_data(),
        nullptr, 1,
        stream
    );
    return check_cuda(rc, "g1_launch_adjoint(step_kin_bwd)");
}

} // anonymous namespace

#define G1_FWD_BIND(B)                                                                             \
    (B).Ctx<ffi::PlatformStream<cudaStream_t>>()                                                   \
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()    \
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()    \
        .Attr<int32_t>("substeps").Attr<int32_t>("max_iterations")                                 \
        .Attr<int32_t>("use_implicit_stiffness").Attr<int32_t>("warm_start")                       \
        .Attr<float>("dt").Attr<float>("solver_tol").Attr<float>("floor_friction")                 \
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()    \
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()    \
        .Ret<ffi::Buffer<ffi::F32>>()

XLA_FFI_DEFINE_HANDLER_SYMBOL(G1StepKin, g1_step_kin_impl, G1_FWD_BIND(ffi::Ffi::Bind()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(G1StepKinFwd, g1_step_kin_fwd_impl,
                              G1_FWD_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::U8>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    G1StepKinBwd, g1_step_kin_bwd_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("substeps").Attr<int32_t>("clamp_mode").Attr<int32_t>("use_implicit_stiffness")
        .Attr<float>("dt").Attr<float>("clamp_soft").Attr<float>("grad_decay")
        .Attr<float>("impulse_clip").Attr<float>("floor_friction")
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
);

extern "C" void* g1_ffi_step_kin_addr()     { return reinterpret_cast<void*>(&G1StepKin); }
extern "C" void* g1_ffi_step_kin_fwd_addr() { return reinterpret_cast<void*>(&G1StepKinFwd); }
extern "C" void* g1_ffi_step_kin_bwd_addr() { return reinterpret_cast<void*>(&G1StepKinBwd); }
extern "C" int   g1_sync_device()           { return (int)cudaDeviceSynchronize(); }
