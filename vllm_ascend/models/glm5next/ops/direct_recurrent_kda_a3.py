# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Pure vector-core value-striped DirectRecurrentKda bridge for GLM-5.3-Flash linear attention."""

from __future__ import annotations

import math
import struct
from typing import Any

import torch

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

_MAX_H = 64
_K = 128
_V = 128
_BULK_MAX_B = 32
_BULK_MAX_META_IDX = 256
_MAX_SEQ_LEN_PER_REQ = 8
_MAX_I32 = (1 << 31) - 1
_MAX_DMA_GAP_BF16_ELEMS = 0xFFFFFFFF // 2

_DEV_INFO_CACHE: dict[int, tuple[bool, int]] = {}


def _is_forward_context_capturing() -> bool:
    try:
        from vllm.forward_context import get_forward_context
    except ImportError:
        return False
    try:
        fc = get_forward_context()
    except AssertionError:
        return False
    except Exception:
        return True
    return bool(getattr(fc, "capturing", False))


def _is_capturing(dev_idx: int | None = None) -> bool:
    try:
        cur_dev = int(torch.npu.current_device())
    except Exception:
        return True
    target_idx = cur_dev if dev_idx is None else int(dev_idx)
    try:
        if target_idx != cur_dev:
            with torch.npu.device(target_idx):
                if bool(torch.npu.is_current_stream_capturing()):
                    return True
        elif bool(torch.npu.is_current_stream_capturing()):
            return True
    except Exception:
        return True
    return _is_forward_context_capturing()


def _get_a3_dev_info(dev_idx: int, *, capturing: bool) -> tuple[bool, int] | None:
    cached = _DEV_INFO_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if capturing:
        return None
    try:
        if get_ascend_device_type() != AscendDeviceType.A3:
            info = (False, 40)
            _DEV_INFO_CACHE[dev_idx] = info
            return info
    except Exception:
        pass
    try:
        props = torch.npu.get_device_properties(dev_idx)
        name = str(getattr(props, "name", ""))
        vcores = int(getattr(props, "vector_core_num", 0))
    except Exception:
        return None
    is_a3 = name.startswith("Ascend910_93")
    cores = vcores if 1 <= vcores <= 64 else 40
    info = (is_a3, cores)
    _DEV_INFO_CACHE[dev_idx] = info
    return info


def _get_registered_op(*, capturing: bool) -> Any | None:
    if not capturing:
        if not enable_custom_op():
            return None
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is None:
        return None
    return getattr(ns, "glm5next_direct_recurrent_kda", None)


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return (0, 0)
    lo = int(t.data_ptr())
    if lo == 0:
        return None
    max_elem_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if st < 0 or sz < 0:
            return None
        if sz > 1 and st > 0:
            max_elem_off += (int(sz) - 1) * int(st)
    hi = lo + (max_elem_off + 1) * int(t.element_size())
    return (lo, hi)


def _tensors_overlap_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return True
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def preload_direct_recurrent_kda_a3(device: torch.device | int | str | None = None) -> bool:
    """Eagerly validate Ascend 910C hardware and register _C_ascend outside capture."""
    if not getattr(ascend_envs, "VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV", False) or torch.compiler.is_compiling():
        return False
    try:
        if device is None:
            dev_idx = int(torch.npu.current_device())
        elif isinstance(device, int) and not isinstance(device, bool):
            dev_idx = int(device)
        elif isinstance(device, (torch.device, str)):
            parsed = torch.device(device) if isinstance(device, str) else device
            if parsed.type != "npu":
                return False
            dev_idx = parsed.index if parsed.index is not None else int(torch.npu.current_device())
        else:
            return False
    except Exception:
        return False
    if dev_idx < 0 or _is_capturing(dev_idx):
        return False
    info = _get_a3_dev_info(dev_idx, capturing=False)
    if info is None or not info[0]:
        return False
    return _get_registered_op(capturing=False) is not None


def _choose_v_stripes(batch: int, num_heads: int, idx_count: int, aiv_cores: int) -> int:
    if batch > _BULK_MAX_B or idx_count > _BULK_MAX_META_IDX:
        if num_heads * 4 <= aiv_cores:
            return 4
        if num_heads * 2 <= aiv_cores:
            return 2
        return 1
    tasks1 = batch * num_heads
    waves1 = (tasks1 + aiv_cores - 1) // aiv_cores
    half_waves2 = (tasks1 * 2 + aiv_cores - 1) // aiv_cores
    return 2 if half_waves2 < 2 * waves1 else 1


def _is_valid_max_seq_len_per_req(
    tokens: int,
    max_seq_len_per_req: int | None,
    state_indices_dim: int,
    state_indices_width: int = 0,
) -> bool:
    eff_max_seq_len = tokens if max_seq_len_per_req is None else int(max_seq_len_per_req)
    if not (1 <= eff_max_seq_len <= _MAX_SEQ_LEN_PER_REQ):
        return False
    if state_indices_dim == 2 and eff_max_seq_len > state_indices_width:
        return False
    return True


def _valid_4d_bf16(
    t: torch.Tensor,
    dev: torch.device,
    tokens: int,
    num_heads: int,
    dma_tile_elems: int = _K,
) -> bool:
    return (
        t.device == dev
        and t.dtype == torch.bfloat16
        and t.dim() == 4
        and t.shape[0] == 1
        and t.shape[1] == tokens
        and t.shape[2] == num_heads
        and t.shape[3] == _K
        and t.stride(3) == 1
        and t.stride(2) == _K
        and t.stride(1) >= num_heads * _K
        and (t.stride(1) - dma_tile_elems) <= _MAX_DMA_GAP_BF16_ELEMS
    )


def try_direct_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
    num_accepted_tokens: torch.Tensor | None = None,
    output_buffer: torch.Tensor | None = None,
    max_seq_len_per_req: int | None = None,
) -> torch.Tensor | None:
    if not getattr(ascend_envs, "VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV", False) or torch.compiler.is_compiling():
        return None
    if lower_bound is None or isinstance(lower_bound, bool):
        return None
    try:
        lb_f64 = float(lower_bound)
        if not math.isfinite(lb_f64):
            return None
        lb = struct.unpack("<f", struct.pack("<f", lb_f64))[0]
    except (OverflowError, TypeError, ValueError):
        return None
    if not (math.isfinite(lb) and -5.0 <= lb < 0.0):
        return None
    if state.requires_grad or (output_buffer is not None and output_buffer.requires_grad):
        return None
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, raw_gate, raw_beta, a_log, dt_bias)
    ):
        return None
    if q.device.type != "npu" or q.dim() != 4 or q.dtype != torch.bfloat16:
        return None
    if q.shape[0] != 1 or q.shape[3] != _K:
        return None
    tokens = int(q.shape[1])
    num_heads = int(q.shape[2])
    if not (1 <= tokens <= _MAX_I32 and 1 <= num_heads <= _MAX_H):
        return None
    dev = q.device
    if (
        cu_seqlens.device != dev
        or cu_seqlens.dim() != 1
        or not cu_seqlens.is_contiguous()
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        return None
    batch = int(cu_seqlens.shape[0]) - 1
    if not (1 <= batch <= _MAX_I32 - 1):
        return None
    if (
        state_indices.device != dev
        or state_indices.dim() not in (1, 2)
        or not state_indices.is_contiguous()
        or state_indices.dtype not in (torch.int32, torch.int64)
        or state_indices.numel() < 1
        or (state_indices.dim() == 1 and state_indices.shape[0] < tokens)
        or (state_indices.dim() == 2 and (state_indices.shape[0] != batch or state_indices.shape[1] < 1))
    ):
        return None
    # Require a proven upper bound on per-request query length <= _MAX_SEQ_LEN_PER_REQ (and <= state_indices width).
    if not _is_valid_max_seq_len_per_req(
        tokens,
        max_seq_len_per_req,
        state_indices.dim(),
        int(state_indices.shape[1]) if state_indices.dim() == 2 else 0,
    ):
        return None
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    capturing = _is_capturing(dev_idx)
    dev_info = _get_a3_dev_info(dev_idx, capturing=capturing)
    if dev_info is None or not dev_info[0]:
        return None
    aiv_cores = dev_info[1]
    idx_count = int(state_indices.numel())
    chosen_vs = _choose_v_stripes(batch, num_heads, idx_count, aiv_cores)
    v_tile = _V // chosen_vs
    if not (
        _valid_4d_bf16(q, dev, tokens, num_heads, _K)
        and _valid_4d_bf16(k, dev, tokens, num_heads, _K)
        and _valid_4d_bf16(v, dev, tokens, num_heads, v_tile)
        and _valid_4d_bf16(raw_gate, dev, tokens, num_heads, _K)
    ):
        return None
    if (
        raw_beta.device != dev
        or raw_beta.dtype != torch.bfloat16
        or raw_beta.dim() != 3
        or raw_beta.shape[0] != 1
        or raw_beta.shape[1] != tokens
        or raw_beta.shape[2] != num_heads
        or raw_beta.stride(2) != 1
        or raw_beta.stride(1) < num_heads
        or (raw_beta.stride(1) - num_heads) > _MAX_DMA_GAP_BF16_ELEMS
    ):
        return None
    if (
        state.device != dev
        or state.dtype != torch.float32
        or state.dim() != 4
        or state.shape[0] < 1
        or state.shape[1] != num_heads
        or state.shape[2] != _V
        or state.shape[3] != _K
        or state.stride(3) != 1
        or state.stride(2) != _K
        or state.stride(1) < _V * _K
        or (state.stride(1) % 8) != 0
        or state.stride(0) < (num_heads - 1) * state.stride(1) + _V * _K
        or (state.stride(0) % 8) != 0
        or (state.storage_offset() % 8) != 0
        or (int(state.data_ptr()) & 31) != 0
    ):
        return None
    if num_accepted_tokens is not None and (
        num_accepted_tokens.device != dev
        or num_accepted_tokens.dim() != 1
        or not num_accepted_tokens.is_contiguous()
        or num_accepted_tokens.shape[0] != batch
        or num_accepted_tokens.dtype not in (torch.int32, torch.int64)
    ):
        return None
    if (
        a_log.device != dev
        or a_log.dtype != torch.float32
        or not a_log.is_contiguous()
        or a_log.numel() != num_heads
        or dt_bias.device != dev
        or dt_bias.dtype != torch.float32
        or not dt_bias.is_contiguous()
        or tuple(dt_bias.shape) not in ((num_heads * _K,), (num_heads, _K))
    ):
        return None
    read_inputs = [q, k, v, raw_gate, raw_beta, cu_seqlens, state_indices, a_log, dt_bias]
    if num_accepted_tokens is not None:
        read_inputs.append(num_accepted_tokens)
    if any(_tensors_overlap_bytes(state, inp) for inp in read_inputs):
        return None
    if output_buffer is not None:
        if (
            output_buffer.device != dev
            or output_buffer.dtype != torch.bfloat16
            or output_buffer.dim() != 4
            or output_buffer.shape[0] != 1
            or not (tokens <= int(output_buffer.shape[1]) <= _MAX_I32)
            or output_buffer.shape[2] != num_heads
            or output_buffer.shape[3] != _V
            or not output_buffer.is_contiguous()
            or (output_buffer.storage_offset() % 16) != 0
            or (int(output_buffer.data_ptr()) & 31) != 0
            or _tensors_overlap_bytes(output_buffer, state)
            or any(_tensors_overlap_bytes(output_buffer, inp) for inp in read_inputs)
        ):
            return None

    op = _get_registered_op(capturing=capturing)
    if op is None:
        return None
    return op(
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        cu_seqlens,
        state_indices,
        num_accepted_tokens,
        a_log,
        dt_bias,
        output_buffer,
        float(_K**-0.5),
        float(lb),
        int(aiv_cores),
        int(chosen_vs),
        True,
    )
