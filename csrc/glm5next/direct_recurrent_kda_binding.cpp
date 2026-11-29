// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for Pure-AIV V-Striped DirectRecurrentKda.
// Registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"

#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" uint32_t aclrtlaunch_glm5next_direct_recurrent_kda_kernel(
    uint32_t numBlocks, void* stream,
    void* query, void* key, void* value, void* rawGate, void* rawBeta,
    void* state, void* cuSeqlens, void* stateIndices, void* numAccepted,
    void* aLog, void* dtBias, void* out,
    int64_t H, int64_t B, int64_t T, int64_t outTokens, int64_t stateCapacity,
    int64_t ssmStateStride, int64_t idxCount,
    int64_t qTokStride, int64_t kTokStride, int64_t vTokStride,
    int64_t gTokStride, int64_t betaTokStride,
    int64_t stateStride0, int64_t stateStride1,
    float scale, float lowerBound, int32_t vStripes,
    int32_t hasAccepted, int32_t cuIsI64, int32_t idxIsI64, int32_t accIsI64);

namespace vllm_ascend::glm5next {

namespace {

constexpr int64_t kRecMaxH = 64;
constexpr int64_t kRecK = 128;
constexpr int64_t kRecV = 128;
constexpr int64_t kRecBulkMaxB = 32;
constexpr int64_t kRecBulkMaxMetaIdx = 256;

int32_t check_rec_index_dtype(const at::Tensor& t, const char* name)
{
    if (t.scalar_type() == at::kInt) {
        return 0;
    }
    if (t.scalar_type() == at::kLong) {
        return 1;
    }
    TORCH_CHECK(false, name, " must have dtype int32 or int64");
}

int32_t choose_rec_v_stripes(int64_t B, int64_t H, int64_t idx_count, int64_t aiv_cores, int64_t override_vs)
{
    if (override_vs == 1 || override_vs == 2 || override_vs == 4) {
        return static_cast<int32_t>(override_vs);
    }
    TORCH_CHECK(override_vs == 0, "v_stripes must be 0 (auto), 1, 2, or 4");
    const bool use_streaming = (B > kRecBulkMaxB) || (idx_count > kRecBulkMaxMetaIdx);
    if (use_streaming) {
        // Streaming path owns (h, v_stripe) per block; split V to fill available AIV cores.
        if (H * 4 <= aiv_cores) {
            return 4;
        }
        if (H * 2 <= aiv_cores) {
            return 2;
        }
        return 1;
    }
    const int64_t tasks1 = B * H;
    const int64_t waves1 = (tasks1 + aiv_cores - 1) / aiv_cores;
    const int64_t half_waves2 = (tasks1 * 2 + aiv_cores - 1) / aiv_cores;
    return (half_waves2 < 2 * waves1) ? 2 : 1;
}

c10::optional<at::Tensor> direct_recurrent_kda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    at::Tensor& state,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    const c10::optional<at::Tensor>& num_accepted,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const c10::optional<at::Tensor>& output_buffer,
    double scale_d,
    double lower_bound_d,
    int64_t aiv_cores,
    int64_t v_stripes,
    bool fallback_on_non_nd)
{
    TORCH_CHECK(q.is_privateuseone(), "q must be an NPU tensor");
    const auto dev = q.device();
    const c10_npu::NPUGuard device_guard(dev);

    TORCH_CHECK(k.device() == dev && v.device() == dev && raw_gate.device() == dev &&
                raw_beta.device() == dev && state.device() == dev && cu_seqlens.device() == dev &&
                state_indices.device() == dev && a_log.device() == dev && dt_bias.device() == dev,
                "All tensors must reside on the same NPU device as q");
    if (num_accepted.has_value()) {
        TORCH_CHECK(num_accepted->device() == dev, "num_accepted must reside on the same NPU device as q");
    }
    if (output_buffer.has_value()) {
        TORCH_CHECK(output_buffer->device() == dev, "output_buffer must reside on the same NPU device as q");
    }

    if (!is_native_npu_storage(q) || !is_native_npu_storage(k) || !is_native_npu_storage(v) ||
        !is_native_npu_storage(raw_gate) || !is_native_npu_storage(raw_beta) || !is_native_npu_storage(state) ||
        !is_native_npu_storage(cu_seqlens) || !is_native_npu_storage(state_indices) ||
        !is_native_npu_storage(a_log) || !is_native_npu_storage(dt_bias) ||
        (num_accepted.has_value() && !is_native_npu_storage(*num_accepted)) ||
        (output_buffer.has_value() && !is_native_npu_storage(*output_buffer))) {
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
    if (!check_fmt(q, "q") || !check_fmt(k, "k") || !check_fmt(v, "v") ||
        !check_fmt(raw_gate, "raw_gate") || !check_fmt(raw_beta, "raw_beta") || !check_fmt(state, "state") ||
        !check_fmt(cu_seqlens, "cu_seqlens") || !check_fmt(state_indices, "state_indices") ||
        !check_fmt(a_log, "a_log") || !check_fmt(dt_bias, "dt_bias") ||
        (num_accepted.has_value() && !check_fmt(*num_accepted, "num_accepted")) ||
        (output_buffer.has_value() && !check_fmt(*output_buffer, "output_buffer"))) {
        return c10::nullopt;
    }

    const float scale = static_cast<float>(scale_d);
    const float lower_bound = static_cast<float>(lower_bound_d);
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(lower_bound), "scale and lower_bound must be finite");
    TORCH_CHECK(lower_bound >= -5.0f && lower_bound < 0.0f, "lower_bound must be in [-5.0, 0.0)");
    TORCH_CHECK(aiv_cores >= 1 && aiv_cores <= 64, "aiv_cores must be in [1, 64]");
    TORCH_CHECK(!state.requires_grad(), "state must not require grad for in-place direct_recurrent_kda");
    if (output_buffer.has_value()) {
        TORCH_CHECK(!output_buffer->requires_grad(),
                    "output_buffer must not require grad for in-place direct_recurrent_kda");
    }

    constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == kRecK &&
                q.scalar_type() == at::kBFloat16,
                "q must be bfloat16 [1, T, H, 128]");
    const int64_t T = q.size(1);
    const int64_t H = q.size(2);
    TORCH_CHECK(T >= 1 && T <= kMaxI32, "T must be in [1, INT32_MAX]");
    TORCH_CHECK(H >= 1 && H <= kRecMaxH, "H must be in [1, 64]");

    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.is_contiguous() && cu_seqlens.size(0) >= 2,
                "cu_seqlens must be contiguous 1D with length >= 2");
    const int64_t B = cu_seqlens.size(0) - 1;
    TORCH_CHECK(B >= 1 && B <= kMaxI32 - 1, "batch size B must be in [1, INT32_MAX-1]");

    TORCH_CHECK((state_indices.dim() == 1 || state_indices.dim() == 2) && state_indices.is_contiguous(),
                "state_indices must be contiguous 1D or 2D");
    if (state_indices.dim() == 1) {
        TORCH_CHECK(state_indices.size(0) >= T, "1D state_indices must have length >= T");
    } else {
        TORCH_CHECK(state_indices.size(0) == B && state_indices.size(1) >= 1,
                    "2D state_indices must have shape [B, >=1]");
    }
    const int64_t idx_count = state_indices.numel();
    TORCH_CHECK(idx_count >= 1, "state_indices numel must be >= 1");

    const int32_t chosen_vs = choose_rec_v_stripes(B, H, idx_count, aiv_cores, v_stripes);
    const int64_t v_tile = kRecV / chosen_vs;

    constexpr int64_t kMaxDmaGapBf16Elems = static_cast<int64_t>(UINT32_MAX) / 2;
    auto check_4d_bf16 = [&](const at::Tensor& t, const char* name, int64_t dma_tile_elems) {
        TORCH_CHECK(t.dim() == 4 && t.size(0) == 1 && t.size(1) == T && t.size(2) == H && t.size(3) == kRecK &&
                    t.scalar_type() == at::kBFloat16,
                    name, " must be bfloat16 [1, T, H, 128]");
        TORCH_CHECK(t.stride(3) == 1 && t.stride(2) == kRecK &&
                    t.stride(1) >= H * kRecK &&
                    (t.stride(1) - dma_tile_elems) <= kMaxDmaGapBf16Elems,
                    name, " must have valid token stride within 32-bit DMA byte gap");
    };
    check_4d_bf16(q, "q", kRecK);
    check_4d_bf16(k, "k", kRecK);
    check_4d_bf16(v, "v", v_tile);
    check_4d_bf16(raw_gate, "raw_gate", kRecK);

    TORCH_CHECK(raw_beta.dim() == 3 && raw_beta.size(0) == 1 && raw_beta.size(1) == T &&
                raw_beta.size(2) == H && raw_beta.scalar_type() == at::kBFloat16,
                "raw_beta must be bfloat16 [1, T, H]");
    TORCH_CHECK(raw_beta.stride(2) == 1 && raw_beta.stride(1) >= H &&
                (raw_beta.stride(1) - H) <= kMaxDmaGapBf16Elems,
                "raw_beta must have valid token stride within 32-bit DMA byte gap");

    TORCH_CHECK(state.dim() == 4 && state.size(0) >= 1 && state.size(1) == H &&
                state.size(2) == kRecV && state.size(3) == kRecK && state.scalar_type() == at::kFloat,
                "state must be float32 [slots, H, 128, 128]");
    const __int128 min_state_slot_stride =
        static_cast<__int128>(H - 1) * static_cast<__int128>(state.stride(1)) +
        static_cast<__int128>(kRecV * kRecK);
    TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == kRecK &&
                state.stride(1) >= kRecV * kRecK && (state.stride(1) % 8 == 0) &&
                static_cast<__int128>(state.stride(0)) >= min_state_slot_stride && (state.stride(0) % 8 == 0) &&
                (state.storage_offset() % 8 == 0) &&
                ((reinterpret_cast<std::uintptr_t>(state.data_ptr()) & 31u) == 0),
                "state must have contiguous [128, 128] per head and 32B-aligned strides/offset");

    if (num_accepted.has_value()) {
        TORCH_CHECK(num_accepted->dim() == 1 && num_accepted->is_contiguous() && num_accepted->size(0) == B,
                    "num_accepted must be contiguous 1D with exact length B");
    }

    TORCH_CHECK(a_log.scalar_type() == at::kFloat && a_log.is_contiguous() && a_log.numel() == H,
                "a_log must be contiguous float32 with H elements");
    const bool valid_dt_shape =
        (dt_bias.dim() == 1 && dt_bias.size(0) == H * kRecK) ||
        (dt_bias.dim() == 2 && dt_bias.size(0) == H && dt_bias.size(1) == kRecK);
    TORCH_CHECK(dt_bias.scalar_type() == at::kFloat && dt_bias.is_contiguous() && valid_dt_shape,
                "dt_bias must be contiguous float32 with shape [H*128] or [H, 128]");

    const int32_t cu_i64 = check_rec_index_dtype(cu_seqlens, "cu_seqlens");
    const int32_t idx_i64 = check_rec_index_dtype(state_indices, "state_indices");
    const int32_t has_acc = num_accepted.has_value() ? 1 : 0;
    const int32_t acc_i64 = has_acc ? check_rec_index_dtype(*num_accepted, "num_accepted") : 0;

    auto aliases_any_read_input = [&](const at::Tensor& dst) -> bool {
        return tensors_overlap_bytes(dst, q) ||
               tensors_overlap_bytes(dst, k) ||
               tensors_overlap_bytes(dst, v) ||
               tensors_overlap_bytes(dst, raw_gate) ||
               tensors_overlap_bytes(dst, raw_beta) ||
               tensors_overlap_bytes(dst, cu_seqlens) ||
               tensors_overlap_bytes(dst, state_indices) ||
               tensors_overlap_bytes(dst, a_log) ||
               tensors_overlap_bytes(dst, dt_bias) ||
               (has_acc && tensors_overlap_bytes(dst, *num_accepted));
    };

    if (aliases_any_read_input(state)) {
        return c10::nullopt;
    }

    at::Tensor out;
    if (output_buffer.has_value()) {
        out = *output_buffer;
        TORCH_CHECK(out.dim() == 4 && out.size(0) == 1 && out.size(1) >= T && out.size(1) <= kMaxI32 &&
                    out.size(2) == H && out.size(3) == kRecV &&
                    out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    (out.storage_offset() % 16 == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out.data_ptr()) & 31u) == 0),
                    "output_buffer must be contiguous 32B-aligned bfloat16 [1, >=T, H, 128]");
        if (tensors_overlap_bytes(out, state) || aliases_any_read_input(out)) {
            return c10::nullopt;
        }
    } else {
        out = at::empty({1, T, H, kRecV}, q.options());
        if (!is_native_npu_storage(out)) {
            return c10::nullopt;
        }
    }

    const int64_t out_tokens = out.size(1);
    const int64_t state_cap = state.size(0);
    const int64_t ssm_stride = (state_indices.dim() == 2) ? state_indices.size(1) : 0;
    const int64_t q_ts = q.stride(1);
    const int64_t k_ts = k.stride(1);
    const int64_t v_ts = v.stride(1);
    const int64_t g_ts = raw_gate.stride(1);
    const int64_t b_ts = raw_beta.stride(1);
    const int64_t s0 = state.stride(0);
    const int64_t s1 = state.stride(1);

    const bool use_streaming = (B > kRecBulkMaxB) || (idx_count > kRecBulkMaxMetaIdx);
    const int64_t slice_work = use_streaming ? (H * chosen_vs) : (B * H * chosen_vs);
    const int64_t total_work = std::max<int64_t>(slice_work, out_tokens);
    const uint32_t nblk = static_cast<uint32_t>(std::min<int64_t>(aiv_cores, std::max<int64_t>(1, total_work)));

    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);
    record_native_stream(q, npu_stream);
    record_native_stream(k, npu_stream);
    record_native_stream(v, npu_stream);
    record_native_stream(raw_gate, npu_stream);
    record_native_stream(raw_beta, npu_stream);
    record_native_stream(state, npu_stream);
    record_native_stream(cu_seqlens, npu_stream);
    record_native_stream(state_indices, npu_stream);
    record_native_stream(a_log, npu_stream);
    record_native_stream(dt_bias, npu_stream);
    record_native_stream(out, npu_stream);
    if (has_acc) {
        record_native_stream(*num_accepted, npu_stream);
    }

    void* p_q = q.data_ptr();
    void* p_k = k.data_ptr();
    void* p_v = v.data_ptr();
    void* p_g = raw_gate.data_ptr();
    void* p_b = raw_beta.data_ptr();
    void* p_s = state.data_ptr();
    void* p_cu = cu_seqlens.data_ptr();
    void* p_idx = state_indices.data_ptr();
    void* p_acc = has_acc ? num_accepted->data_ptr() : nullptr;
    void* p_al = a_log.data_ptr();
    void* p_dt = dt_bias.data_ptr();
    void* p_out = out.data_ptr();

    at_npu::native::PROC_FUNC cmd_fn = [nblk, stream,
                                        p_q, p_k, p_v, p_g, p_b, p_s, p_cu, p_idx, p_acc, p_al, p_dt, p_out,
                                        H, B, T, out_tokens, state_cap, ssm_stride, idx_count,
                                        q_ts, k_ts, v_ts, g_ts, b_ts, s0, s1,
                                        scale, lower_bound, chosen_vs, has_acc, cu_i64, idx_i64, acc_i64]() -> int {
        const uint32_t ret = aclrtlaunch_glm5next_direct_recurrent_kda_kernel(
            nblk, stream,
            p_q, p_k, p_v, p_g, p_b, p_s, p_cu, p_idx, p_acc, p_al, p_dt, p_out,
            H, B, T, out_tokens, state_cap, ssm_stride, idx_count,
            q_ts, k_ts, v_ts, g_ts, b_ts, s0, s1,
            scale, lower_bound, chosen_vs, has_acc, cu_i64, idx_i64, acc_i64);
        if (ret != 0) {
            TORCH_CHECK(false,
                        "glm5next_direct_recurrent_kda: aclrtlaunch_glm5next_direct_recurrent_kda_kernel failed, ret=",
                        ret);
            return static_cast<int>(ret);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("glm5next_direct_recurrent_kda", cmd_fn, false);

    bump_version_if_needed(state);
    if (output_buffer.has_value()) {
        bump_version_if_needed(out);
    }

    return out;
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "glm5next_direct_recurrent_kda("
        "Tensor q, Tensor k, Tensor v, Tensor raw_gate, Tensor raw_beta, "
        "Tensor(a!) state, Tensor cu_seqlens, Tensor state_indices, "
        "Tensor? num_accepted, Tensor a_log, Tensor dt_bias, "
        "Tensor(b!)? output_buffer, float scale, float lower_bound, "
        "int aiv_cores=40, int v_stripes=0, bool fallback_on_non_nd=False) -> Tensor(b!)?");
    ops.impl("glm5next_direct_recurrent_kda", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_recurrent_kda);
}
