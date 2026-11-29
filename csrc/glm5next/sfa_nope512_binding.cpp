// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for GLM-5.3-Flash NoPE-512 Mixed-Core SFA.
// Registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"

#include <acl/acl_base_rt.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

extern "C" uint32_t aclrtlaunch_glm5next_sfa_nope512_main_kernel(
    uint32_t blockDim,
    void* stream,
    void* queryGm,
    void* kvGm,
    void* sparseIdxGm,
    void* blockTableGm,
    void* actSeqQGm,
    void* actSeqKvGm,
    void* outGm,
    void* partialGm,
    void* workspaceGm,
    int32_t T,
    int32_t B,
    int32_t kCols,
    int32_t numPages,
    int32_t tableCols,
    int32_t idxStride0,
    int32_t btStride0,
    int32_t qRowStride,
    int32_t outRowStride,
    int32_t sparseMode,
    int32_t useSplitKV,
    int32_t usedCoreNum,
    int32_t splitsPerRow,
    int32_t granulesPerRow,
    int32_t s2Tile,
    float scaleValue);

namespace vllm_ascend::glm5next {

namespace {

constexpr int64_t kSfaG = 16;
constexpr int64_t kSfaD = 512;
constexpr int64_t kSfaBlockSize = 128;
constexpr int64_t kSfaPackedKvDim = 528;
constexpr int64_t kSfaMaxCols = 4096;
constexpr int64_t kSfaMaxAicCores = 256;
constexpr int64_t kSfaMaxAivCores = 512;
constexpr int64_t kSfaPartialBytes = (32LL + 16LL * 512LL) * 4LL;

inline int64_t sfa_ws_core_stride_for_tile(int32_t s2Tile)
{
    return 2LL * kSfaG * s2Tile * 4LL +
           2LL * kSfaG * s2Tile * 2LL +
           2LL * kSfaG * kSfaD * 4LL +
           4LL * s2Tile * kSfaD * 2LL +
           512LL;
}

struct SfaHwCoreLimits {
    int32_t aic;
    int32_t aiv;
};

bool sfa_try_get_hw_a3_core_limits(int device_index, SfaHwCoreLimits& out, bool reject_cold_in_capture = false)
{
    static std::mutex mu;
    static std::unordered_map<int, SfaHwCoreLimits> cache;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(device_index);
        if (it != cache.end()) {
            out = it->second;
            return true;
        }
    }

    const auto idx = static_cast<c10::DeviceIndex>(device_index);
    if (reject_cold_in_capture && is_stream_capturing_or_unknown(idx)) {
        return false;
    }
    if (!ensure_acl_runtime_device_context(idx, /*require_a3=*/true)) {
        return false;
    }

    int64_t aic64 = 0;
    int64_t aiv64 = 0;
    const aclError e_aic = aclrtGetDeviceInfo(
        static_cast<uint32_t>(device_index), ACL_DEV_ATTR_CUBE_CORE_NUM, &aic64);
    const aclError e_aiv = aclrtGetDeviceInfo(
        static_cast<uint32_t>(device_index), ACL_DEV_ATTR_VECTOR_CORE_NUM, &aiv64);
    if (e_aic != ACL_ERROR_NONE || e_aiv != ACL_ERROR_NONE ||
        aic64 < 1 || aic64 > kSfaMaxAicCores ||
        aiv64 < 2 || aiv64 > kSfaMaxAivCores) {
        return false;
    }

    const SfaHwCoreLimits lim{static_cast<int32_t>(aic64), static_cast<int32_t>(aiv64)};
    {
        std::lock_guard<std::mutex> lock(mu);
        cache[device_index] = lim;
    }
    out = lim;
    return true;
}

SfaHwCoreLimits sfa_get_hw_a3_core_limits(int device_index)
{
    SfaHwCoreLimits lim{};
    if (sfa_try_get_hw_a3_core_limits(device_index, lim)) {
        return lim;
    }
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(soc != nullptr && std::strncmp(soc, "Ascend910_93", 12) == 0,
                "sfa_nope512_forward requires an Ascend910_93* (A3) device, got SoC='",
                (soc != nullptr ? soc : "<null>"), "'");
    TORCH_CHECK(false, "Failed to query valid hardware core counts for device ", device_index);
}

void sfa_validate_plan_args(
    int64_t T,
    int64_t kCols,
    int64_t aicCores,
    int64_t aivCores,
    int64_t splitMode,
    int64_t s2Tile)
{
    TORCH_CHECK(T >= 1 && T <= 1024, "T out of range [1, 1024]: ", T);
    TORCH_CHECK(kCols >= 1 && kCols <= kSfaMaxCols, "kCols out of range [1, ", kSfaMaxCols, "]: ", kCols);
    TORCH_CHECK(aicCores >= 1 && aicCores <= kSfaMaxAicCores &&
                    aivCores >= 2 && aivCores <= kSfaMaxAivCores,
                "Invalid core counts: aic=", aicCores, ", aiv=", aivCores);
    TORCH_CHECK(splitMode == -1 || splitMode == 0 || splitMode == 1,
                "split_mode must be -1, 0, or 1, got ", splitMode);
    TORCH_CHECK(s2Tile == 0 || s2Tile == 256 || s2Tile == 512,
                "s2_tile must be 0, 256, or 512, got ", s2Tile);
}

struct SfaLaunchPlan {
    int32_t useSplitKV;
    int32_t usedCoreNum;
    int32_t granulesPerRow;
    int32_t splitsPerRow;
    int32_t s2Tile;
    int64_t wsBytes;
    int64_t partialBytes;
    int64_t totalScratchBytes;
};

int32_t sfa_pick_s2_tile(int32_t segCols, int32_t reqTile)
{
    if (reqTile == 256 || reqTile == 512) {
        return reqTile;
    }
    return (segCols <= 1280) ? 256 : 512;
}

SfaLaunchPlan sfa_compute_plan(
    int32_t T,
    int32_t kCols,
    int32_t aicCores,
    int32_t aivCores,
    int32_t splitMode,
    int32_t reqS2Tile)
{
    const int32_t C = std::max<int32_t>(1, std::min<int32_t>(aicCores, aivCores / 2));
    const int32_t H = std::max<int32_t>(1, (kCols + 31) / 32);

    int32_t maxEvenSplits = std::min<int32_t>(8, std::min<int32_t>(C / T, H));
    if (maxEvenSplits == 5) {
        maxEvenSplits = 4;
    } else if (maxEvenSplits == 7) {
        maxEvenSplits = 6;
    }
    const bool wantSplit = (splitMode == 1 || splitMode == -1) && (maxEvenSplits >= 2);

    SfaLaunchPlan plan{};
    if (!wantSplit) {
        plan.useSplitKV = 0;
        plan.usedCoreNum = std::min<int32_t>(C, T);
        plan.granulesPerRow = H;
        plan.splitsPerRow = 1;
        plan.s2Tile = sfa_pick_s2_tile(kCols, reqS2Tile);
        plan.wsBytes = static_cast<int64_t>(plan.usedCoreNum) * sfa_ws_core_stride_for_tile(plan.s2Tile);
        plan.partialBytes = 0;
        plan.totalScratchBytes = plan.wsBytes;
        return plan;
    }

    const int32_t J = T * maxEvenSplits;
    const int32_t segCols = (kCols + maxEvenSplits - 1) / maxEvenSplits;
    plan.useSplitKV = 1;
    plan.usedCoreNum = J;
    plan.granulesPerRow = H;
    plan.splitsPerRow = maxEvenSplits;
    plan.s2Tile = sfa_pick_s2_tile(segCols, reqS2Tile);
    plan.wsBytes = static_cast<int64_t>(J) * sfa_ws_core_stride_for_tile(plan.s2Tile);
    plan.partialBytes = static_cast<int64_t>(T) * static_cast<int64_t>(maxEvenSplits) * kSfaPartialBytes;
    plan.totalScratchBytes = plan.wsBytes + plan.partialBytes;
    return plan;
}

uint64_t sfa_query_stream_capture_handle(aclrtStream stream, const char* caller)
{
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model_ri = nullptr;
    const aclError err = aclmdlRICaptureGetInfo(stream, &status, &model_ri);
    TORCH_CHECK(err == ACL_ERROR_NONE,
                caller, ": aclmdlRICaptureGetInfo failed with err=", static_cast<int>(err));
    TORCH_CHECK(status != ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED,
                caller, ": stream capture is in INVALIDATED state");
    if (status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
        TORCH_CHECK(model_ri != nullptr,
                    caller, ": active capture returned null aclmdlRI handle");
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_ri));
    }
    TORCH_CHECK(status == ACL_MODEL_RI_CAPTURE_STATUS_NONE,
                caller, ": unexpected aclmdlRICaptureStatus=", static_cast<int>(status));
    return 0ULL;
}

void sfa_nope512_warmup_device(int64_t device_index)
{
    TORCH_CHECK(device_index >= 0 && device_index <= 127, "Invalid device_index: ", device_index);
    const c10::Device dev(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
    const c10_npu::NPUGuard device_guard(dev);
    (void)sfa_get_hw_a3_core_limits(static_cast<int>(device_index));
}

bool sfa_nope512_is_capturing(int64_t device_index)
{
    TORCH_CHECK(device_index >= 0 && device_index <= 127, "Invalid device_index: ", device_index);
    const c10::Device dev(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
    const c10_npu::NPUGuard device_guard(dev);
    aclrtStream stream = c10_npu::getCurrentNPUStream(dev.index()).stream(false);
    return sfa_query_stream_capture_handle(stream, "sfa_nope512_is_capturing") != 0ULL;
}

int64_t sfa_nope512_required_scratch_bytes(
    int64_t T,
    int64_t kCols,
    int64_t aicCores,
    int64_t aivCores,
    int64_t splitMode,
    int64_t s2Tile)
{
    sfa_validate_plan_args(T, kCols, aicCores, aivCores, splitMode, s2Tile);
    auto plan = sfa_compute_plan(
        static_cast<int32_t>(T),
        static_cast<int32_t>(kCols),
        static_cast<int32_t>(aicCores),
        static_cast<int32_t>(aivCores),
        static_cast<int32_t>(splitMode),
        static_cast<int32_t>(s2Tile));
    return plan.totalScratchBytes;
}

c10::optional<at::Tensor> sfa_nope512_forward(
    const at::Tensor& query,
    const at::Tensor& kv,
    const at::Tensor& sparse_indices,
    const at::Tensor& block_table,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_kv,
    at::Tensor& scratch,
    double scale_value,
    int64_t sparse_mode,
    int64_t aic_cores,
    int64_t aiv_cores,
    int64_t split_mode,
    int64_t s2_tile)
{
    if (!query.is_privateuseone()) {
        return c10::nullopt;
    }
    const auto dev = query.device();
    const c10_npu::NPUGuard device_guard(dev);
    if (kv.device() != dev || sparse_indices.device() != dev ||
        block_table.device() != dev || actual_seq_lengths_query.device() != dev ||
        actual_seq_lengths_kv.device() != dev || scratch.device() != dev) {
        return c10::nullopt;
    }

    // Verify native strided NPUCachingAllocator + NPUStorageImpl + no lazy math bits
    // BEFORE any format check, cold hardware discovery, or launch.
    if (!is_native_nd_npu_tensor(query, dev) || !is_native_nd_npu_tensor(kv, dev) ||
        !is_native_nd_npu_tensor(sparse_indices, dev) || !is_native_nd_npu_tensor(block_table, dev) ||
        !is_native_nd_npu_tensor(actual_seq_lengths_query, dev) ||
        !is_native_nd_npu_tensor(actual_seq_lengths_kv, dev) ||
        !is_native_nd_npu_tensor(scratch, dev)) {
        return c10::nullopt;
    }

    SfaHwCoreLimits hw{};
    if (!sfa_try_get_hw_a3_core_limits(dev.index(), hw, /*reject_cold_in_capture=*/true)) {
        return c10::nullopt;
    }

    TORCH_CHECK(query.dim() == 3 && query.size(1) == kSfaG && query.size(2) == kSfaD &&
                query.scalar_type() == at::kBFloat16,
                "query must be bfloat16 [T, 16, 512]");
    const int64_t T = query.size(0);
    TORCH_CHECK(query.stride(2) == 1 && query.stride(1) == kSfaD &&
                query.stride(0) >= kSfaG * kSfaD && query.stride(0) <= INT32_MAX &&
                (query.stride(0) % 16 == 0) && (query.storage_offset() % 16 == 0) &&
                (reinterpret_cast<uintptr_t>(query.data_ptr()) % 32U == 0U),
                "query must have contiguous [16, 512] per row and 32B-aligned stride/offset/addr");

    TORCH_CHECK(kv.dim() == 4 && kv.size(1) == kSfaBlockSize && kv.size(2) == 1 &&
                kv.size(3) == kSfaPackedKvDim && kv.scalar_type() == at::kChar &&
                kv.is_contiguous(),
                "kv must be contiguous int8 [num_pages, 128, 1, 528]");
    const int64_t num_pages = kv.size(0);
    TORCH_CHECK(num_pages >= 1 && num_pages <= INT32_MAX, "num_pages out of range");

    TORCH_CHECK(sparse_indices.dim() == 3 && sparse_indices.size(0) == T &&
                sparse_indices.size(1) == 1 && sparse_indices.scalar_type() == at::kInt,
                "sparse_indices must be int32 [T, 1, kCols]");
    const int64_t k_cols = sparse_indices.size(2);
    TORCH_CHECK(sparse_indices.stride(2) == 1 && sparse_indices.stride(0) >= k_cols &&
                sparse_indices.stride(0) <= INT32_MAX,
                "sparse_indices must have stride(2)==1 and valid stride(0)");

    TORCH_CHECK(block_table.dim() == 2 && block_table.scalar_type() == at::kInt,
                "block_table must be int32 [B, table_cols]");
    const int64_t B = block_table.size(0);
    const int64_t table_cols = block_table.size(1);
    TORCH_CHECK(B >= 1 && B <= INT32_MAX && table_cols >= 1 && table_cols <= INT32_MAX,
                "block_table shape out of range");
    TORCH_CHECK(block_table.stride(1) == 1 && block_table.stride(0) >= table_cols &&
                block_table.stride(0) <= INT32_MAX,
                "block_table must have stride(1)==1 and valid stride(0)");

    TORCH_CHECK(actual_seq_lengths_query.dim() == 1 && actual_seq_lengths_query.scalar_type() == at::kInt &&
                actual_seq_lengths_query.is_contiguous() && actual_seq_lengths_query.size(0) == B,
                "actual_seq_lengths_query must be contiguous int32 [B]");
    TORCH_CHECK(actual_seq_lengths_kv.dim() == 1 && actual_seq_lengths_kv.scalar_type() == at::kInt &&
                actual_seq_lengths_kv.is_contiguous() && actual_seq_lengths_kv.size(0) == B,
                "actual_seq_lengths_kv must be contiguous int32 [B]");

    TORCH_CHECK(sparse_mode == 3 || sparse_mode == 0, "sparse_mode must be 3 or 0");
    TORCH_CHECK(std::isfinite(scale_value), "scale_value must be finite");
    const float fScale = static_cast<float>(scale_value);
    TORCH_CHECK(std::isfinite(fScale), "scale_value overflows float32 finite range");

    sfa_validate_plan_args(T, k_cols, aic_cores, aiv_cores, split_mode, s2_tile);
    TORCH_CHECK(aic_cores <= hw.aic && aiv_cores <= hw.aiv,
                "Requested cores exceed device hardware limits");

    const SfaLaunchPlan plan = sfa_compute_plan(
        static_cast<int32_t>(T),
        static_cast<int32_t>(k_cols),
        static_cast<int32_t>(aic_cores),
        static_cast<int32_t>(aiv_cores),
        static_cast<int32_t>(split_mode),
        static_cast<int32_t>(s2_tile));

    TORCH_CHECK(scratch.dim() == 1 && scratch.scalar_type() == at::kByte &&
                scratch.is_contiguous() && scratch.numel() >= plan.totalScratchBytes,
                "scratch must be contiguous uint8 of at least ", plan.totalScratchBytes, " bytes");
    uint8_t* ws_ptr = static_cast<uint8_t*>(scratch.data_ptr());
    const uintptr_t ws_lo = reinterpret_cast<uintptr_t>(ws_ptr);
    TORCH_CHECK((scratch.storage_offset() % 32 == 0) && (ws_lo % 32U == 0U),
                "scratch must be 32-byte aligned");

    if (tensors_overlap_bytes(scratch, query) || tensors_overlap_bytes(scratch, kv) ||
        tensors_overlap_bytes(scratch, sparse_indices) || tensors_overlap_bytes(scratch, block_table) ||
        tensors_overlap_bytes(scratch, actual_seq_lengths_query) ||
        tensors_overlap_bytes(scratch, actual_seq_lengths_kv)) {
        return c10::nullopt;
    }

    at::Tensor out = at::empty({T, kSfaG, kSfaD}, query.options());
    if (!is_native_npu_storage(out) || tensors_overlap_bytes(scratch, out)) {
        return c10::nullopt;
    }

    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);
    (void)sfa_query_stream_capture_handle(stream, "sfa_nope512_forward");

    const at::Tensor* all_tensors[8] = {
        &query, &kv, &sparse_indices, &block_table,
        &actual_seq_lengths_query, &actual_seq_lengths_kv, &scratch, &out
    };
    for (const at::Tensor* tp : all_tensors) {
        record_native_stream(*tp, npu_stream);
    }

    const int32_t iT = static_cast<int32_t>(T);
    const int32_t iB = static_cast<int32_t>(B);
    const int32_t iKCols = static_cast<int32_t>(k_cols);
    const int32_t iNumPages = static_cast<int32_t>(num_pages);
    const int32_t iTableCols = static_cast<int32_t>(table_cols);
    const int32_t iIdxStride0 = static_cast<int32_t>(sparse_indices.stride(0));
    const int32_t iBtStride0 = static_cast<int32_t>(block_table.stride(0));
    const int32_t iQRowStride = static_cast<int32_t>(query.stride(0));
    const int32_t iOutRowStride = static_cast<int32_t>(out.stride(0));
    const int32_t iSparseMode = static_cast<int32_t>(sparse_mode);

    void* q_ptr = query.data_ptr();
    void* kv_ptr = kv.data_ptr();
    void* idx_ptr = sparse_indices.data_ptr();
    void* bt_ptr = block_table.data_ptr();
    void* aq_ptr = actual_seq_lengths_query.data_ptr();
    void* akv_ptr = actual_seq_lengths_kv.data_ptr();
    void* out_ptr = out.data_ptr();
    uint8_t* part_ptr = ws_ptr + plan.wsBytes;

    at_npu::native::PROC_FUNC cmd_fn = [stream, plan,
                                        q_ptr, kv_ptr, idx_ptr, bt_ptr, aq_ptr, akv_ptr, out_ptr, ws_ptr, part_ptr,
                                        iT, iB, iKCols, iNumPages, iTableCols,
                                        iIdxStride0, iBtStride0, iQRowStride, iOutRowStride,
                                        iSparseMode, fScale]() -> int {
        const uint32_t ret = aclrtlaunch_glm5next_sfa_nope512_main_kernel(
            static_cast<uint32_t>(plan.usedCoreNum),
            stream,
            q_ptr,
            kv_ptr,
            idx_ptr,
            bt_ptr,
            aq_ptr,
            akv_ptr,
            out_ptr,
            part_ptr,
            ws_ptr,
            iT,
            iB,
            iKCols,
            iNumPages,
            iTableCols,
            iIdxStride0,
            iBtStride0,
            iQRowStride,
            iOutRowStride,
            iSparseMode,
            plan.useSplitKV,
            plan.usedCoreNum,
            plan.splitsPerRow,
            plan.granulesPerRow,
            plan.s2Tile,
            fScale);
        if (ret != 0) {
            TORCH_CHECK(false,
                        "glm5next_sfa_nope512_forward: aclrtlaunch_glm5next_sfa_nope512_main_kernel failed, ret=",
                        ret);
            return static_cast<int>(ret);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("glm5next_sfa_nope512_forward", cmd_fn, false);
    bump_version_if_needed(scratch);

    return out;
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("glm5next_sfa_nope512_warmup_device(int device_index) -> ()",
            &vllm_ascend::glm5next::sfa_nope512_warmup_device);
    ops.def("glm5next_sfa_nope512_is_capturing(int device_index) -> bool",
            &vllm_ascend::glm5next::sfa_nope512_is_capturing);
    ops.def(
        "glm5next_sfa_nope512_required_scratch_bytes("
        "int T, int k_cols, int aic_cores, int aiv_cores, int split_mode, int s2_tile=0) -> int",
        &vllm_ascend::glm5next::sfa_nope512_required_scratch_bytes);
    ops.def(
        "glm5next_sfa_nope512_forward("
        "Tensor query, Tensor kv, Tensor sparse_indices, Tensor block_table, "
        "Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, "
        "Tensor(a!) scratch, float scale_value, int sparse_mode, "
        "int aic_cores, int aiv_cores, int split_mode, int s2_tile=0) -> Tensor?");
    ops.impl("glm5next_sfa_nope512_forward", c10::kPrivateUse1,
             &vllm_ascend::glm5next::sfa_nope512_forward);
}
