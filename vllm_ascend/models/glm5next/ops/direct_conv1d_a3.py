# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Pure vector-core DirectCausalConv1dUpdate bridge for GLM-5.3-Flash linear attention decode."""

from __future__ import annotations

from typing import Any

import torch

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

_WIDTH = 4
_MIN_STATE_LEN = 3
_MAX_STATE_LEN = 10
_MIN_DIM = 16
_MAX_DIM = 1048576
_MAX_REQS = 2048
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
    return getattr(ns, "glm5next_direct_conv1d_update", None)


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


def preload_direct_conv1d_a3(device: torch.device | int | str | None = None) -> bool:
    """Eagerly validate Atlas A3 hardware and register _C_ascend outside graph capture."""
    if not getattr(ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False) or torch.compiler.is_compiling():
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


def try_direct_causal_conv1d_update(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    run_mode: int,
    num_accepted_tokens: torch.Tensor | None,
) -> torch.Tensor | None:
    if run_mode != 1:
        return None
    if not getattr(ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False) or torch.compiler.is_compiling():
        return None
    if conv_state.requires_grad:
        return None
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight)):
        return None
    if x.device.type != "npu" or x.dim() != 2 or x.dtype != torch.bfloat16:
        return None
    rows, dim = int(x.shape[0]), int(x.shape[1])
    if not (1 <= rows <= _MAX_I32 and _MIN_DIM <= dim <= _MAX_DIM and (dim % 16) == 0):
        return None
    if x.stride(1) != 1 or x.stride(0) < dim or (x.stride(0) - 16) > _MAX_DMA_GAP_BF16_ELEMS:
        return None
    dev = x.device
    if (
        weight.device != dev
        or conv_state.device != dev
        or query_start_loc.device != dev
        or cache_indices.device != dev
        or weight.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or tuple(weight.shape) != (_WIDTH, dim)
        or not weight.is_contiguous()
        or (weight.storage_offset() % 16) != 0
        or (int(weight.data_ptr()) & 31) != 0
        or conv_state.dim() != 3
        or conv_state.is_contiguous()
        or conv_state.shape[0] < 1
        or not (_MIN_STATE_LEN <= int(conv_state.shape[1]) <= _MAX_STATE_LEN)
        or conv_state.shape[2] != dim
        or conv_state.stride(2) != 1
        or conv_state.stride(1) != dim
        or conv_state.stride(0) < int(conv_state.shape[1]) * dim
        or (conv_state.stride(0) % 16) != 0
        or (conv_state.storage_offset() % 16) != 0
        or (int(conv_state.data_ptr()) & 31) != 0
        or cache_indices.dim() not in (1, 2)
        or (cache_indices.dim() == 2 and cache_indices.shape[1] < 1)
        or not (1 <= int(cache_indices.shape[0]) <= _MAX_REQS)
        or cache_indices.stride(0) < 1
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or query_start_loc.dim() != 1
        or not query_start_loc.is_contiguous()
        or query_start_loc.shape[0] < cache_indices.shape[0] + 1
        or query_start_loc.dtype not in (torch.int32, torch.int64)
    ):
        return None
    num_reqs = int(cache_indices.shape[0])
    if num_accepted_tokens is not None:
        # Speculative varlen mode: stock fla_npu switches to 2D single-token decode at rows == num_reqs,
        # so require strictly rows > num_reqs to preserve exact stock parity.
        if (
            rows <= num_reqs
            or num_accepted_tokens.device != dev
            or num_accepted_tokens.dim() != 1
            or not num_accepted_tokens.is_contiguous()
            or num_accepted_tokens.shape[0] < num_reqs
            or num_accepted_tokens.dtype not in (torch.int32, torch.int64)
        ):
            return None
    else:
        # Plain MTP=0 single-token decode mode: kernel implements exact stock 2D semantics at rows == num_reqs.
        if rows != num_reqs:
            return None
    read_inputs = [x, weight, query_start_loc, cache_indices]
    if num_accepted_tokens is not None:
        read_inputs.append(num_accepted_tokens)
    if any(_tensors_overlap_bytes(conv_state, read_t) for read_t in read_inputs):
        return None
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    capturing = _is_capturing(dev_idx)
    info = _get_a3_dev_info(dev_idx, capturing=capturing)
    if info is None or not info[0]:
        return None
    aiv_cores = info[1]
    op = _get_registered_op(capturing=capturing)
    if op is None:
        return None
    return op(
        x,
        weight,
        conv_state,
        query_start_loc,
        cache_indices,
        num_accepted_tokens,
        True,
        int(aiv_cores),
    )
