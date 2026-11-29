// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for FusedHcPostPreRmsNorm / FusedHcPreRmsNorm.
// Registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"

#include <acl/acl_base_rt.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <tuple>

extern const vllm_ascend::glm5next::AscendKernelsBlob
    GLM5NEXT_KERNEL_BLOB_SYM(glm5next_hc_fused_kernels);

namespace vllm_ascend::glm5next {

namespace {

constexpr int64_t kHcCoreNum = 32;
constexpr uint32_t kHcWorkerBlocks = 32;
constexpr uint32_t kHcFullBlocks = 40;
constexpr int64_t kHcMaxAivCores = 512;
constexpr int64_t kHcMult = 4;
constexpr int64_t kHcHiddenD = 4096;
constexpr int64_t kHcMaxS = 8;
constexpr int64_t kHcKernelWorkspaceFloats = 12288;
constexpr int64_t kHcOverflowReserveFloats = 16;
constexpr int64_t kHcMinWorkspaceFloats = kHcKernelWorkspaceFloats + kHcOverflowReserveFloats;
constexpr std::uintptr_t kHcWorkspaceAlignMask = 63u;

struct FusedHcKernelArgs {
    alignas(((alignof(void*) + 3) >> 2) << 2) void* ffts_addr;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* x;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* resIn;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* postIn;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* combIn;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* hcFnReord;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* hcScale;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* hcBase;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* normWeight;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* workspace;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* resOut;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* postOut;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* combOut;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* layerOut;
    alignas(((alignof(int32_t) + 3) >> 2) << 2) int32_t S;
    alignas(((alignof(int32_t) + 3) >> 2) << 2) int32_t hasPost;
    alignas(((alignof(int32_t) + 3) >> 2) << 2) int32_t sinkhornIters;
    alignas(((alignof(float) + 3) >> 2) << 2) float hcNormEps;
    alignas(((alignof(float) + 3) >> 2) << 2) float hcEps;
    alignas(((alignof(float) + 3) >> 2) << 2) float rmsNormEps;
    alignas(((alignof(float) + 3) >> 2) << 2) float postMult;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* ascendc_overflow;
};

static_assert(offsetof(FusedHcKernelArgs, ffts_addr) == 0, "FusedHcKernelArgs::ffts_addr offset mismatch");
static_assert(offsetof(FusedHcKernelArgs, S) == 112, "FusedHcKernelArgs::S offset mismatch");
static_assert(offsetof(FusedHcKernelArgs, ascendc_overflow) == 144, "FusedHcKernelArgs::ascendc_overflow offset mismatch");
static_assert(sizeof(FusedHcKernelArgs) == 152, "FusedHcKernelArgs size mismatch vs AscendC host_stub ABI");

constexpr size_t kHcMaxDevices = 64;
std::mutex g_hc_init_mu;
std::array<std::atomic<aclrtFuncHandle>, kHcMaxDevices> g_hc_funcs{};
std::array<aclrtBinHandle, kHcMaxDevices> g_hc_bins{};
std::array<std::atomic<int32_t>, kHcMaxDevices> g_hc_device_aiv_num{};

int64_t hc_select_launch_blocks_for_aiv(int64_t aiv)
{
    if (aiv >= static_cast<int64_t>(kHcFullBlocks)) {
        return static_cast<int64_t>(kHcFullBlocks);
    }
    if (aiv >= static_cast<int64_t>(kHcWorkerBlocks)) {
        return static_cast<int64_t>(kHcWorkerBlocks);
    }
    return 0;
}

int64_t hc_query_device_aiv_count(c10::DeviceIndex dev_idx)
{
    TORCH_CHECK(dev_idx >= 0 && static_cast<size_t>(dev_idx) < kHcMaxDevices,
                "fused_hc: unsupported NPU device index ", static_cast<int>(dev_idx));
    const size_t slot = static_cast<size_t>(dev_idx);
    int32_t cached = g_hc_device_aiv_num[slot].load(std::memory_order_acquire);
    if (cached > 0) {
        return static_cast<int64_t>(cached - 1);
    }
    std::lock_guard<std::mutex> lock(g_hc_init_mu);
    cached = g_hc_device_aiv_num[slot].load(std::memory_order_relaxed);
    if (cached > 0) {
        return static_cast<int64_t>(cached - 1);
    }
    TORCH_CHECK(ensure_acl_runtime_device_context(dev_idx, /*require_a3=*/true),
                "fused_hc: failed to verify Ascend910_93 ACL runtime context on device ",
                static_cast<int>(dev_idx));
    int64_t aiv64 = -1;
    const aclError e_aiv = aclrtGetDeviceInfo(
        static_cast<uint32_t>(dev_idx), ACL_DEV_ATTR_VECTOR_CORE_NUM, &aiv64);
    TORCH_CHECK(e_aiv == ACL_SUCCESS && aiv64 >= 0 && aiv64 <= kHcMaxAivCores,
                "fused_hc: aclrtGetDeviceInfo failed on device ", static_cast<int>(dev_idx));
    g_hc_device_aiv_num[slot].store(static_cast<int32_t>(aiv64 + 1), std::memory_order_release);
    return aiv64;
}

uint32_t hc_resolve_launch_blocks(c10::DeviceIndex dev_idx, int64_t requested_blocks)
{
    const int64_t aiv = hc_query_device_aiv_count(dev_idx);
    if (requested_blocks == 0) {
        const int64_t auto_blocks = hc_select_launch_blocks_for_aiv(aiv);
        TORCH_CHECK(auto_blocks == static_cast<int64_t>(kHcFullBlocks) ||
                        auto_blocks == static_cast<int64_t>(kHcWorkerBlocks),
                    "fused_hc: device has insufficient AIV cores (<32)");
        return static_cast<uint32_t>(auto_blocks);
    }
    TORCH_CHECK(requested_blocks == static_cast<int64_t>(kHcFullBlocks) ||
                    requested_blocks == static_cast<int64_t>(kHcWorkerBlocks),
                "fused_hc: block_num must be 0, 32, or 40");
    TORCH_CHECK(requested_blocks <= aiv, "fused_hc: requested block_num exceeds device AIV count");
    return static_cast<uint32_t>(requested_blocks);
}

aclrtFuncHandle hc_ensure_kernel_func(c10::DeviceIndex dev_idx)
{
    TORCH_CHECK(dev_idx >= 0 && static_cast<size_t>(dev_idx) < kHcMaxDevices,
                "fused_hc: unsupported NPU device index ", static_cast<int>(dev_idx));
    const size_t slot = static_cast<size_t>(dev_idx);
    aclrtFuncHandle cached = g_hc_funcs[slot].load(std::memory_order_acquire);
    if (cached != nullptr) {
        return cached;
    }
    std::lock_guard<std::mutex> lock(g_hc_init_mu);
    cached = g_hc_funcs[slot].load(std::memory_order_relaxed);
    if (cached != nullptr) {
        return cached;
    }

    TORCH_CHECK(ensure_acl_runtime_device_context(dev_idx, /*require_a3=*/true),
                "fused_hc: failed to verify Ascend910_93 ACL runtime context on device ",
                static_cast<int>(dev_idx));

    const auto& blob = GLM5NEXT_KERNEL_BLOB_SYM(glm5next_hc_fused_kernels);
    TORCH_CHECK(blob.aiv_file_len > 0 && blob.aiv_file_len <= blob.aiv_len,
                "fused_hc: invalid embedded AIV binary header");

    aclrtBinaryLoadOption opt{};
    opt.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    opt.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    aclrtBinaryLoadOptions opts{};
    opts.options = &opt;
    opts.numOpt = 1;

    aclrtBinHandle bin_handle = nullptr;
    aclError load_err = aclrtBinaryLoadFromData(
        static_cast<const void*>(blob.aiv_buf),
        static_cast<size_t>(blob.aiv_file_len),
        &opts,
        &bin_handle);
    TORCH_CHECK(load_err == ACL_SUCCESS && bin_handle != nullptr,
                "fused_hc: aclrtBinaryLoadFromData failed on device ", static_cast<int>(dev_idx));

    aclrtFuncHandle func_handle = nullptr;
    aclError fn_err = aclrtBinaryGetFunctionByEntry(bin_handle, 0, &func_handle);
    if (fn_err != ACL_SUCCESS || func_handle == nullptr) {
        (void)aclrtBinaryUnLoad(bin_handle);
        TORCH_CHECK(false, "fused_hc: aclrtBinaryGetFunctionByEntry failed on device ", static_cast<int>(dev_idx));
    }

    g_hc_bins[slot] = bin_handle;
    g_hc_funcs[slot].store(func_handle, std::memory_order_release);
    return func_handle;
}

int hc_launch_graph_safe(
    aclrtFuncHandle func_handle,
    uint32_t num_blocks,
    aclrtStream stream,
    void* x, void* resIn, void* postIn, void* combIn,
    void* hcFnReord, void* hcScale, void* hcBase, void* normWeight,
    void* workspace,
    void* resOut, void* postOut, void* combOut, void* layerOut,
    int32_t S, int32_t hasPost, int32_t sinkhornIters,
    float hcNormEps, float hcEps, float rmsNormEps, float postMult)
{
    TORCH_CHECK(func_handle != nullptr, "fused_hc: kernel function handle is null");
    TORCH_CHECK(num_blocks == kHcFullBlocks || num_blocks == kHcWorkerBlocks,
                "fused_hc: invalid launch width num_blocks=", num_blocks);

    void* ffts_addr = nullptr;
    aclError sync_err = aclrtGetHardwareSyncAddr(&ffts_addr);
    TORCH_CHECK(sync_err == ACL_SUCCESS && ffts_addr != nullptr,
                "fused_hc: aclrtGetHardwareSyncAddr failed");

    FusedHcKernelArgs args{};
    args.ffts_addr = ffts_addr;
    args.x = x;
    args.resIn = resIn;
    args.postIn = postIn;
    args.combIn = combIn;
    args.hcFnReord = hcFnReord;
    args.hcScale = hcScale;
    args.hcBase = hcBase;
    args.normWeight = normWeight;
    args.workspace = workspace;
    args.resOut = resOut;
    args.postOut = postOut;
    args.combOut = combOut;
    args.layerOut = layerOut;
    args.S = S;
    args.hasPost = hasPost;
    args.sinkhornIters = sinkhornIters;
    args.hcNormEps = hcNormEps;
    args.hcEps = hcEps;
    args.rmsNormEps = rmsNormEps;
    args.postMult = postMult;
    args.ascendc_overflow = static_cast<void*>(static_cast<float*>(workspace) + kHcKernelWorkspaceFloats);

    aclrtLaunchKernelAttr sched_attr{};
    sched_attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
    sched_attr.value.schemMode = 1;
    aclrtLaunchKernelCfg cfg{&sched_attr, 1};

    aclError ret = aclrtLaunchKernelWithHostArgs(
        func_handle, num_blocks, stream, &cfg,
        static_cast<void*>(&args), sizeof(args), nullptr, 0);
    TORCH_CHECK(ret == ACL_SUCCESS, "fused_hc: aclrtLaunchKernelWithHostArgs failed, aclError=", static_cast<int>(ret));
    return 0;
}

bool hc_is_valid_fp32_finite(double v)
{
    constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(v) || std::fabs(v) > kFltMax) {
        return false;
    }
    return std::isfinite(static_cast<float>(v));
}

bool hc_check_common(
    const at::Tensor& res_in,
    const at::Tensor& hc_fn_reord,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    const at::Tensor& workspace,
    int64_t sinkhorn_iters,
    double hc_norm_eps,
    double hc_eps,
    double rms_norm_eps,
    double post_mult)
{
    if (!res_in.is_privateuseone()) {
        return false;
    }
    const auto dev = res_in.device();
    if (!is_native_nd_npu_tensor(res_in, dev) || !is_native_nd_npu_tensor(hc_fn_reord, dev) ||
        !is_native_nd_npu_tensor(hc_scale, dev) || !is_native_nd_npu_tensor(hc_base, dev) ||
        !is_native_nd_npu_tensor(norm_weight, dev) || !is_native_nd_npu_tensor(workspace, dev)) {
        return false;
    }
    if (res_in.dim() != 3 || res_in.size(1) != kHcMult || res_in.size(2) != kHcHiddenD ||
        res_in.size(0) < 1 || res_in.size(0) > kHcMaxS ||
        res_in.scalar_type() != at::kBFloat16 || !res_in.is_contiguous() ||
        hc_fn_reord.sizes() != at::IntArrayRef({kHcCoreNum, 24, 512}) ||
        hc_fn_reord.scalar_type() != at::kFloat || !hc_fn_reord.is_contiguous() ||
        hc_scale.numel() != 3 || hc_scale.scalar_type() != at::kFloat || !hc_scale.is_contiguous() ||
        hc_base.numel() != 24 || hc_base.scalar_type() != at::kFloat || !hc_base.is_contiguous() ||
        norm_weight.numel() != kHcHiddenD || norm_weight.scalar_type() != at::kBFloat16 ||
        !norm_weight.is_contiguous() ||
        workspace.scalar_type() != at::kFloat || !workspace.is_contiguous() ||
        workspace.numel() < kHcMinWorkspaceFloats ||
        (reinterpret_cast<std::uintptr_t>(workspace.data_ptr()) & kHcWorkspaceAlignMask) != 0) {
        return false;
    }
    if (tensors_overlap_bytes(workspace, res_in) || tensors_overlap_bytes(workspace, hc_fn_reord) ||
        tensors_overlap_bytes(workspace, hc_scale) || tensors_overlap_bytes(workspace, hc_base) ||
        tensors_overlap_bytes(workspace, norm_weight)) {
        return false;
    }
    if (sinkhorn_iters < 1 || sinkhorn_iters > 1024 ||
        !is_valid_fp32_pos(hc_norm_eps) || !is_valid_fp32_pos(hc_eps) ||
        !is_valid_fp32_pos(rms_norm_eps) || !hc_is_valid_fp32_finite(post_mult)) {
        return false;
    }
    return true;
}

inline bool hc_is_device_warm(c10::DeviceIndex dev_idx)
{
    if (dev_idx < 0 || static_cast<size_t>(dev_idx) >= kHcMaxDevices) {
        return false;
    }
    const size_t slot = static_cast<size_t>(dev_idx);
    return g_hc_device_aiv_num[slot].load(std::memory_order_acquire) > 0 &&
           g_hc_funcs[slot].load(std::memory_order_acquire) != nullptr;
}

std::tuple<c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
fused_hc_post_pre_rmsnorm(
    const at::Tensor& x,
    const at::Tensor& res_in,
    const at::Tensor& post_in,
    const at::Tensor& comb_in,
    const at::Tensor& hc_fn_reord,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    at::Tensor& workspace,
    int64_t sinkhorn_iters,
    double hc_norm_eps,
    double hc_eps,
    double rms_norm_eps,
    double post_mult,
    int64_t block_num)
{
    const std::tuple<c10::optional<at::Tensor>, c10::optional<at::Tensor>,
                     c10::optional<at::Tensor>, c10::optional<at::Tensor>>
        none_ret{c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt};
    if (!hc_check_common(res_in, hc_fn_reord, hc_scale, hc_base, norm_weight, workspace,
                         sinkhorn_iters, hc_norm_eps, hc_eps, rms_norm_eps, post_mult)) {
        return none_ret;
    }
    const auto dev = res_in.device();
    if (!is_native_nd_npu_tensor(x, dev) || !is_native_nd_npu_tensor(post_in, dev) ||
        !is_native_nd_npu_tensor(comb_in, dev)) {
        return none_ret;
    }
    const int64_t S = res_in.size(0);
    if (x.sizes() != at::IntArrayRef({S, kHcHiddenD}) || x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
        post_in.numel() != S * kHcMult || post_in.scalar_type() != at::kFloat || !post_in.is_contiguous() ||
        comb_in.sizes() != at::IntArrayRef({S, kHcMult, kHcMult}) || comb_in.scalar_type() != at::kFloat ||
        !comb_in.is_contiguous()) {
        return none_ret;
    }
    if (tensors_overlap_bytes(workspace, x) || tensors_overlap_bytes(workspace, post_in) ||
        tensors_overlap_bytes(workspace, comb_in)) {
        return none_ret;
    }

    const c10_npu::NPUGuard device_guard(dev);
    if (!hc_is_device_warm(dev.index()) && is_stream_capturing_or_unknown(dev.index())) {
        return none_ret;
    }
    const uint32_t num_blocks = hc_resolve_launch_blocks(dev.index(), block_num);
    aclrtFuncHandle func_handle = hc_ensure_kernel_func(dev.index());

    auto bf16_opts = res_in.options();
    auto fp32_opts = hc_base.options();
    at::Tensor res_out = at::empty({S, kHcMult, kHcHiddenD}, bf16_opts);
    at::Tensor post_out = at::empty({S, kHcMult}, fp32_opts);
    at::Tensor comb_out = at::empty({S, kHcMult, kHcMult}, fp32_opts);
    at::Tensor layer_out = at::empty({S, kHcHiddenD}, bf16_opts);
    if (!is_native_npu_storage(res_out) || !is_native_npu_storage(post_out) ||
        !is_native_npu_storage(comb_out) || !is_native_npu_storage(layer_out)) {
        return none_ret;
    }

    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);

    record_native_stream(x, npu_stream);
    record_native_stream(res_in, npu_stream);
    record_native_stream(post_in, npu_stream);
    record_native_stream(comb_in, npu_stream);
    record_native_stream(hc_fn_reord, npu_stream);
    record_native_stream(hc_scale, npu_stream);
    record_native_stream(hc_base, npu_stream);
    record_native_stream(norm_weight, npu_stream);
    record_native_stream(workspace, npu_stream);
    record_native_stream(res_out, npu_stream);
    record_native_stream(post_out, npu_stream);
    record_native_stream(comb_out, npu_stream);
    record_native_stream(layer_out, npu_stream);

    const int32_t s_i32 = static_cast<int32_t>(S);
    const int32_t iters_i32 = static_cast<int32_t>(sinkhorn_iters);
    const float hc_norm_eps_f = static_cast<float>(hc_norm_eps);
    const float hc_eps_f = static_cast<float>(hc_eps);
    const float rms_norm_eps_f = static_cast<float>(rms_norm_eps);
    const float post_mult_f = static_cast<float>(post_mult);

    void* p_x = x.data_ptr();
    void* p_res_in = res_in.data_ptr();
    void* p_post_in = post_in.data_ptr();
    void* p_comb_in = comb_in.data_ptr();
    void* p_fn = hc_fn_reord.data_ptr();
    void* p_scale = hc_scale.data_ptr();
    void* p_base = hc_base.data_ptr();
    void* p_nw = norm_weight.data_ptr();
    void* p_ws = workspace.data_ptr();
    void* p_res_out = res_out.data_ptr();
    void* p_post_out = post_out.data_ptr();
    void* p_comb_out = comb_out.data_ptr();
    void* p_layer_out = layer_out.data_ptr();

    at_npu::native::PROC_FUNC cmd_fn = [func_handle, num_blocks, stream,
                                        p_x, p_res_in, p_post_in, p_comb_in,
                                        p_fn, p_scale, p_base, p_nw, p_ws,
                                        p_res_out, p_post_out, p_comb_out, p_layer_out,
                                        s_i32, iters_i32, hc_norm_eps_f, hc_eps_f, rms_norm_eps_f, post_mult_f]() -> int {
        return hc_launch_graph_safe(
            func_handle, num_blocks, stream,
            p_x, p_res_in, p_post_in, p_comb_in,
            p_fn, p_scale, p_base, p_nw, p_ws,
            p_res_out, p_post_out, p_comb_out, p_layer_out,
            s_i32, 1, iters_i32, hc_norm_eps_f, hc_eps_f, rms_norm_eps_f, post_mult_f);
    };
    at_npu::native::OpCommand::RunOpApiV2("glm5next_fused_hc_post_pre_rmsnorm", cmd_fn, false);
    bump_version_if_needed(workspace);
    return {res_out, post_out, comb_out, layer_out};
}

std::tuple<c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
fused_hc_pre_rmsnorm(
    const at::Tensor& res_in,
    const at::Tensor& hc_fn_reord,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    at::Tensor& workspace,
    int64_t sinkhorn_iters,
    double hc_norm_eps,
    double hc_eps,
    double rms_norm_eps,
    double post_mult,
    int64_t block_num)
{
    const std::tuple<c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
        none_ret{c10::nullopt, c10::nullopt, c10::nullopt};
    if (!hc_check_common(res_in, hc_fn_reord, hc_scale, hc_base, norm_weight, workspace,
                         sinkhorn_iters, hc_norm_eps, hc_eps, rms_norm_eps, post_mult)) {
        return none_ret;
    }
    const auto dev = res_in.device();
    const int64_t S = res_in.size(0);

    const c10_npu::NPUGuard device_guard(dev);
    if (!hc_is_device_warm(dev.index()) && is_stream_capturing_or_unknown(dev.index())) {
        return none_ret;
    }
    const uint32_t num_blocks = hc_resolve_launch_blocks(dev.index(), block_num);
    aclrtFuncHandle func_handle = hc_ensure_kernel_func(dev.index());

    auto bf16_opts = res_in.options();
    auto fp32_opts = hc_base.options();
    at::Tensor post_out = at::empty({S, kHcMult}, fp32_opts);
    at::Tensor comb_out = at::empty({S, kHcMult, kHcMult}, fp32_opts);
    at::Tensor layer_out = at::empty({S, kHcHiddenD}, bf16_opts);
    if (!is_native_npu_storage(post_out) || !is_native_npu_storage(comb_out) || !is_native_npu_storage(layer_out)) {
        return none_ret;
    }

    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);

    record_native_stream(res_in, npu_stream);
    record_native_stream(hc_fn_reord, npu_stream);
    record_native_stream(hc_scale, npu_stream);
    record_native_stream(hc_base, npu_stream);
    record_native_stream(norm_weight, npu_stream);
    record_native_stream(workspace, npu_stream);
    record_native_stream(post_out, npu_stream);
    record_native_stream(comb_out, npu_stream);
    record_native_stream(layer_out, npu_stream);

    const int32_t s_i32 = static_cast<int32_t>(S);
    const int32_t iters_i32 = static_cast<int32_t>(sinkhorn_iters);
    const float hc_norm_eps_f = static_cast<float>(hc_norm_eps);
    const float hc_eps_f = static_cast<float>(hc_eps);
    const float rms_norm_eps_f = static_cast<float>(rms_norm_eps);
    const float post_mult_f = static_cast<float>(post_mult);

    void* p_res_in = res_in.data_ptr();
    void* p_fn = hc_fn_reord.data_ptr();
    void* p_scale = hc_scale.data_ptr();
    void* p_base = hc_base.data_ptr();
    void* p_nw = norm_weight.data_ptr();
    void* p_ws = workspace.data_ptr();
    void* p_post_out = post_out.data_ptr();
    void* p_comb_out = comb_out.data_ptr();
    void* p_layer_out = layer_out.data_ptr();

    at_npu::native::PROC_FUNC cmd_fn = [func_handle, num_blocks, stream,
                                        p_res_in, p_fn, p_scale, p_base, p_nw, p_ws,
                                        p_post_out, p_comb_out, p_layer_out,
                                        s_i32, iters_i32, hc_norm_eps_f, hc_eps_f, rms_norm_eps_f, post_mult_f]() -> int {
        return hc_launch_graph_safe(
            func_handle, num_blocks, stream,
            nullptr, p_res_in, nullptr, nullptr,
            p_fn, p_scale, p_base, p_nw, p_ws,
            nullptr, p_post_out, p_comb_out, p_layer_out,
            s_i32, 0, iters_i32, hc_norm_eps_f, hc_eps_f, rms_norm_eps_f, post_mult_f);
    };
    at_npu::native::OpCommand::RunOpApiV2("glm5next_fused_hc_pre_rmsnorm", cmd_fn, false);
    bump_version_if_needed(workspace);
    return {post_out, comb_out, layer_out};
}

int64_t fused_hc_get_launch_blocks(int64_t device_index)
{
    TORCH_CHECK(device_index >= 0 && static_cast<size_t>(device_index) < kHcMaxDevices,
                "fused_hc: unsupported NPU device index ", device_index);
    const auto idx = static_cast<c10::DeviceIndex>(device_index);
    const c10_npu::NPUGuard device_guard(idx);
    return hc_select_launch_blocks_for_aiv(hc_query_device_aiv_count(idx));
}

void fused_hc_ensure_ready(int64_t device_index)
{
    TORCH_CHECK(device_index >= 0 && static_cast<size_t>(device_index) < kHcMaxDevices,
                "fused_hc: unsupported NPU device index ", device_index);
    const auto idx = static_cast<c10::DeviceIndex>(device_index);
    const c10_npu::NPUGuard device_guard(idx);
    if (!hc_is_device_warm(idx)) {
        TORCH_CHECK(!is_stream_capturing_or_unknown(idx),
                    "fused_hc: cannot initialize kernel binary during active ACLGraph capture");
    }
    (void)hc_resolve_launch_blocks(idx, 0);
    (void)hc_ensure_kernel_func(idx);
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "glm5next_fused_hc_post_pre_rmsnorm("
        "Tensor x, Tensor res_in, Tensor post_in, Tensor comb_in, "
        "Tensor hc_fn_reord, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, "
        "Tensor(a!) workspace, int sinkhorn_iters, float hc_norm_eps, float hc_eps, "
        "float rms_norm_eps, float post_mult, int block_num=0) -> (Tensor?, Tensor?, Tensor?, Tensor?)");
    ops.impl("glm5next_fused_hc_post_pre_rmsnorm", c10::kPrivateUse1,
             &vllm_ascend::glm5next::fused_hc_post_pre_rmsnorm);
    ops.def(
        "glm5next_fused_hc_pre_rmsnorm("
        "Tensor res_in, Tensor hc_fn_reord, Tensor hc_scale, Tensor hc_base, "
        "Tensor norm_weight, Tensor(a!) workspace, int sinkhorn_iters, "
        "float hc_norm_eps, float hc_eps, float rms_norm_eps, float post_mult, "
        "int block_num=0) -> (Tensor?, Tensor?, Tensor?)");
    ops.impl("glm5next_fused_hc_pre_rmsnorm", c10::kPrivateUse1,
             &vllm_ascend::glm5next::fused_hc_pre_rmsnorm);
    ops.def("glm5next_fused_hc_get_launch_blocks(int device_index) -> int",
            &vllm_ascend::glm5next::fused_hc_get_launch_blocks);
    ops.def("glm5next_fused_hc_ensure_ready(int device_index) -> ()",
            &vllm_ascend::glm5next::fused_hc_ensure_ready);
}
