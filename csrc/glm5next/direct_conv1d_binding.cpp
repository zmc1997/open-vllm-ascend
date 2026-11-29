// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for Pure-AIV DirectCausalConv1dUpdate.
// Registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"

#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cstdint>
#include <limits>

extern "C" uint32_t aclrtlaunch_glm5next_direct_conv1d_update_kernel(
    uint32_t numBlocks,
    void* stream,
    void* xGm,
    void* wGm,
    void* stateGm,
    void* qslGm,
    void* idxGm,
    void* accGm,
    void* outGm,
    int64_t rows,
    int64_t dim,
    int64_t stateLen,
    int64_t tileC,
    int64_t numReqs,
    int64_t numSlots,
    int64_t xRowStride,
    int64_t stateSlotStride,
    int64_t idxStride0,
    int32_t xAligned32,
    int32_t qslIsI64,
    int32_t idxIsI64,
    int32_t accIsI64,
    int32_t hasAcc,
    int32_t mode2d);

namespace vllm_ascend::glm5next {

namespace {

constexpr int64_t kConvMaxC = 192;
constexpr int64_t kConvMaxDim = 1048576;
constexpr int64_t kConvWidth = 4;
constexpr int64_t kConvMinStateLen = 3;
constexpr int64_t kConvMaxStateLen = 10;

int32_t check_conv_index_dtype(const at::Tensor& t, const char* name)
{
    if (t.scalar_type() == at::kInt) {
        return 0;
    }
    if (t.scalar_type() == at::kLong) {
        return 1;
    }
    TORCH_CHECK(false, name, " must have dtype int32 or int64");
}

c10::optional<at::Tensor> direct_conv1d_update(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& conv_state,
    const at::Tensor& query_start_loc,
    const at::Tensor& cache_indices,
    const c10::optional<at::Tensor>& num_accepted_tokens,
    bool fallback_on_non_nd,
    int64_t aiv_cores)
{
    TORCH_CHECK(x.is_privateuseone(), "x must be an NPU tensor");
    const auto dev = x.device();
    const c10_npu::NPUGuard device_guard(dev);
    TORCH_CHECK(weight.device() == dev && conv_state.device() == dev &&
                query_start_loc.device() == dev && cache_indices.device() == dev,
                "All tensors must reside on the same NPU device as x");
    if (num_accepted_tokens.has_value()) {
        TORCH_CHECK(num_accepted_tokens->device() == dev,
                    "num_accepted_tokens must reside on the same NPU device as x");
    }

    // Verify native strided NPUCachingAllocator + NPUStorageImpl
    // BEFORE any npu_desc_ format read, stride probe, or enqueue.
    if (!is_native_npu_storage(x) || !is_native_npu_storage(weight) || !is_native_npu_storage(conv_state) ||
        !is_native_npu_storage(query_start_loc) || !is_native_npu_storage(cache_indices) ||
        (num_accepted_tokens.has_value() && !is_native_npu_storage(*num_accepted_tokens))) {
        return c10::nullopt;
    }

    auto check_fmt = [&](const at::Tensor& t, const char* name) -> bool {
        if (is_nd_or_nchw_format(t)) {
            return true;
        }
        if (fallback_on_non_nd) {
            return false;
        }
        TORCH_CHECK(false, name, " must have contiguous base format ACL_FORMAT_ND or ACL_FORMAT_NCHW");
        return false;
    };
    if (!check_fmt(x, "x") || !check_fmt(weight, "weight") || !check_fmt(conv_state, "conv_state") ||
        !check_fmt(query_start_loc, "query_start_loc") || !check_fmt(cache_indices, "cache_indices") ||
        (num_accepted_tokens.has_value() && !check_fmt(*num_accepted_tokens, "num_accepted_tokens"))) {
        return c10::nullopt;
    }

    TORCH_CHECK(aiv_cores >= 1 && aiv_cores <= 64, "aiv_cores must be in [1, 64]");
    TORCH_CHECK(!conv_state.requires_grad(), "conv_state must not require grad for in-place direct_conv1d_update");

    constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMaxDmaGapBf16Elems = static_cast<int64_t>(UINT32_MAX) / 2;

    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16,
                "x must be bfloat16 [rows, dim]");
    const int64_t rows = x.size(0);
    const int64_t dim = x.size(1);
    TORCH_CHECK(rows >= 1 && rows <= kMaxI32, "rows must be in [1, INT32_MAX]");
    TORCH_CHECK(dim >= 16 && dim <= kConvMaxDim && (dim % 16 == 0),
                "dim must be a 16-aligned positive multiple in [16, 1048576]");
    TORCH_CHECK(x.stride(1) == 1 && x.stride(0) >= dim && (x.stride(0) - 16) <= kMaxDmaGapBf16Elems,
                "x must have stride(1)==1, stride(0)>=dim, and 32-bit DMA byte gap");

    TORCH_CHECK(weight.sizes() == at::IntArrayRef({kConvWidth, dim}) &&
                weight.scalar_type() == at::kBFloat16 && weight.is_contiguous() &&
                (weight.storage_offset() % 16 == 0) &&
                ((reinterpret_cast<std::uintptr_t>(weight.data_ptr()) & 31u) == 0),
                "weight must be contiguous 32B-aligned bfloat16 [4, dim]");

    TORCH_CHECK(conv_state.dim() == 3 &&
                conv_state.size(1) >= kConvMinStateLen && conv_state.size(1) <= kConvMaxStateLen &&
                conv_state.size(2) == dim && conv_state.scalar_type() == at::kBFloat16,
                "conv_state must be bfloat16 [num_slots, 3..10, dim]");
    // Contiguous conv_state uses null_block_id=0 in stock causal_conv1d.py; require non-contiguous
    // paged Mamba conv_state so slot 0 semantics never diverge.
    if (conv_state.is_contiguous()) {
        return c10::nullopt;
    }
    const int64_t num_slots = conv_state.size(0);
    const int64_t state_len = conv_state.size(1);
    TORCH_CHECK(num_slots >= 1, "conv_state must have num_slots >= 1");
    TORCH_CHECK(conv_state.stride(2) == 1 && conv_state.stride(1) == dim &&
                conv_state.stride(0) >= state_len * dim &&
                (conv_state.stride(0) % 16 == 0) && (conv_state.storage_offset() % 16 == 0) &&
                ((reinterpret_cast<std::uintptr_t>(conv_state.data_ptr()) & 31u) == 0),
                "conv_state must have contiguous [state_len, dim] per slot and 32B-aligned slot stride & offset");

    TORCH_CHECK(cache_indices.dim() == 1 || cache_indices.dim() == 2,
                "cache_indices must be 1D or 2D");
    if (cache_indices.dim() == 2) {
        TORCH_CHECK(cache_indices.size(1) >= 1, "2D cache_indices must have size(1) >= 1");
    }
    const int64_t num_reqs = cache_indices.size(0);
    constexpr int64_t kConvMaxReqs = 2048;
    TORCH_CHECK(num_reqs >= 1 && num_reqs <= kMaxI32 - 1, "num_reqs must be in [1, INT32_MAX-1]");
    if (num_reqs > kConvMaxReqs) {
        return c10::nullopt;
    }
    TORCH_CHECK(cache_indices.stride(0) >= 1, "cache_indices.stride(0) must be >= 1");
    TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.is_contiguous() &&
                query_start_loc.size(0) >= num_reqs + 1,
                "query_start_loc must be contiguous 1D with length >= num_reqs + 1");

    const int32_t has_acc = num_accepted_tokens.has_value() ? 1 : 0;
    int32_t mode_2d = 0;
    if (has_acc != 0) {
        // Speculative varlen mode: stock fla_npu switches to 2D single-token decode at rows == num_reqs,
        // so fall back cleanly unless rows > num_reqs.
        if (rows <= num_reqs) {
            return c10::nullopt;
        }
        TORCH_CHECK(num_accepted_tokens->dim() == 1 && num_accepted_tokens->is_contiguous() &&
                    num_accepted_tokens->size(0) >= num_reqs,
                    "num_accepted_tokens must be contiguous 1D with length >= num_reqs");
    } else {
        // Plain MTP=0 single-token decode mode: match stock 2D decode semantics at exact rows == num_reqs.
        if (rows != num_reqs) {
            return c10::nullopt;
        }
        mode_2d = 1;
    }

    // Reject writable conv_state byte-range aliasing against any read input while allowing
    // disjoint paged views sharing a common backing cache storage.
    if (tensors_overlap_bytes(conv_state, x) || tensors_overlap_bytes(conv_state, weight) ||
        tensors_overlap_bytes(conv_state, query_start_loc) ||
        tensors_overlap_bytes(conv_state, cache_indices) ||
        (has_acc != 0 && tensors_overlap_bytes(conv_state, *num_accepted_tokens))) {
        return c10::nullopt;
    }

    const int32_t qsl_i64 = check_conv_index_dtype(query_start_loc, "query_start_loc");
    const int32_t idx_i64 = check_conv_index_dtype(cache_indices, "cache_indices");
    const int32_t acc_i64 = (has_acc != 0) ? check_conv_index_dtype(*num_accepted_tokens, "num_accepted_tokens") : 0;
    const int64_t x_row_stride = x.stride(0);
    const int64_t state_slot_stride = conv_state.stride(0);
    const int64_t idx_stride0 = cache_indices.stride(0);
    const int32_t x_aligned32 =
        ((x.stride(0) % 16 == 0) && (x.storage_offset() % 16 == 0) &&
         ((reinterpret_cast<std::uintptr_t>(x.data_ptr()) & 31u) == 0))
            ? 1
            : 0;

    // Select 16-aligned channel tile <= 192:
    //   dim=6144 (TP4) -> tile_c=192, num_tiles=32, block_dim=32 (exact original schedule)
    //   dim=3072 (TP8) -> tile_c=96,  num_tiles=32, block_dim=32
    //   dim=1536 (TP16)-> tile_c=48,  num_tiles=32, block_dim=32
    //   dim=12288 (TP2)-> tile_c=192, num_tiles=64, block_dim=min(64, aiv_cores)
    //   dim=24576 (TP1)-> tile_c=192, num_tiles=128, block_dim=min(128, aiv_cores)
    int64_t tile_c = kConvMaxC;
    if (dim <= 32 * kConvMaxC) {
        const int64_t total_blks = dim / 16;
        const int64_t target_blocks = std::min<int64_t>(32, total_blks);
        tile_c = ((total_blks + target_blocks - 1) / target_blocks) * 16;
    }
    const int64_t num_tiles = (dim + tile_c - 1) / tile_c;
    const uint32_t block_dim = static_cast<uint32_t>(std::min<int64_t>(num_tiles, aiv_cores));

    at::Tensor out = at::empty({rows, dim}, x.options());
    if (!is_native_npu_storage(out)) {
        return c10::nullopt;
    }

    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);
    record_native_stream(x, npu_stream);
    record_native_stream(weight, npu_stream);
    record_native_stream(conv_state, npu_stream);
    record_native_stream(query_start_loc, npu_stream);
    record_native_stream(cache_indices, npu_stream);
    if (has_acc != 0) {
        record_native_stream(*num_accepted_tokens, npu_stream);
    }
    record_native_stream(out, npu_stream);

    void* p_x = x.data_ptr();
    void* p_weight = weight.data_ptr();
    void* p_state = conv_state.data_ptr();
    void* p_qsl = query_start_loc.data_ptr();
    void* p_idx = cache_indices.data_ptr();
    void* p_acc = (has_acc != 0) ? num_accepted_tokens->data_ptr() : nullptr;
    void* p_out = out.data_ptr();

    at_npu::native::PROC_FUNC cmd_fn = [block_dim, stream,
                                        p_x, p_weight, p_state, p_qsl, p_idx, p_acc, p_out,
                                        rows, dim, state_len, tile_c, num_reqs, num_slots,
                                        x_row_stride, state_slot_stride, idx_stride0,
                                        x_aligned32, qsl_i64, idx_i64, acc_i64, has_acc, mode_2d]() -> int {
        const uint32_t ret = aclrtlaunch_glm5next_direct_conv1d_update_kernel(
            block_dim,
            stream,
            p_x,
            p_weight,
            p_state,
            p_qsl,
            p_idx,
            p_acc,
            p_out,
            rows,
            dim,
            state_len,
            tile_c,
            num_reqs,
            num_slots,
            x_row_stride,
            state_slot_stride,
            idx_stride0,
            x_aligned32,
            qsl_i64,
            idx_i64,
            acc_i64,
            has_acc,
            mode_2d);
        if (ret != 0) {
            TORCH_CHECK(false,
                        "glm5next_direct_conv1d_update: aclrtlaunch_glm5next_direct_conv1d_update_kernel failed, ret=",
                        ret);
            return static_cast<int>(ret);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("glm5next_direct_conv1d_update", cmd_fn, false);

    bump_version_if_needed(conv_state);
    return out;
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "glm5next_direct_conv1d_update("
        "Tensor x, Tensor weight, Tensor(a!) conv_state, "
        "Tensor query_start_loc, Tensor cache_indices, "
        "Tensor? num_accepted_tokens, bool fallback_on_non_nd=False, "
        "int aiv_cores=40) -> Tensor?");
    ops.impl("glm5next_direct_conv1d_update", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_conv1d_update);
}
