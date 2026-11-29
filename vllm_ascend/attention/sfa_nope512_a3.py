# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NoPE-512 Quantized Sparse Flash Attention (A3 MIX_AIC_1_2 + Fused Stage B) bridge."""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

import torch

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

try:
    from vllm.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)


def _is_sfa_nope512_enabled() -> bool:
    return bool(getattr(ascend_envs, "VLLM_ASCEND_SFA_NOPE512", False))


_G = 16
_D = 512
_BLOCK_SIZE = 128
_PACKED_KV_DIM = 528
_MAX_T = 1024
_MAX_K_COLS = 4096
_INT32_MAX = 0x7FFFFFFF
_FP32_MAX = 3.4028234663852886e38

_DEV_INFO_CACHE: dict[int, tuple[bool, int, int]] = {}
_EAGER_SCRATCH_LOCK = threading.Lock()
_EAGER_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_SFA_NOPE512_CAPTURE_LOGGED: set[tuple[int, int, str]] = set()


def _log_sfa_nope512_capture_once(tokens: int, k_cols: int, status: str) -> None:
    if len(_SFA_NOPE512_CAPTURE_LOGGED) >= 64:
        return
    key = (int(tokens), int(k_cols), status)
    if key in _SFA_NOPE512_CAPTURE_LOGGED:
        return
    logger.info("sfa_nope512 capture dispatch: T=%d k_cols=%d status=%s", int(tokens), int(k_cols), status)
    _SFA_NOPE512_CAPTURE_LOGGED.add(key)


def _probe_forward_context_capturing() -> bool | None:
    try:
        from vllm.forward_context import get_forward_context
    except ImportError:
        return False
    try:
        fc = get_forward_context()
    except AssertionError:
        return False
    except Exception:
        return None
    return bool(getattr(fc, "capturing", False))


def _probe_capturing(dev_idx: int | None = None) -> bool | None:
    """Return True if capturing, False if not capturing, or None if unknown."""
    try:
        cur_dev = int(torch.npu.current_device())
    except Exception:
        return True if _probe_forward_context_capturing() is True else None
    target_idx = cur_dev if dev_idx is None else int(dev_idx)
    try:
        if target_idx != cur_dev:
            with torch.npu.device(target_idx):
                if bool(torch.npu.is_current_stream_capturing()):
                    return True
        elif bool(torch.npu.is_current_stream_capturing()):
            return True
    except Exception:
        return True if _probe_forward_context_capturing() is True else None
    return _probe_forward_context_capturing()


def _is_capturing(dev_idx: int | None = None) -> bool:
    return _probe_capturing(dev_idx) is not False


def _get_registered_ops(*, capturing: bool) -> tuple[Any, Any, Any, Any] | None:
    if not capturing:
        if not enable_custom_op():
            return None
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is None:
        return None
    op_fwd = getattr(ns, "glm5next_sfa_nope512_forward", None)
    op_req = getattr(ns, "glm5next_sfa_nope512_required_scratch_bytes", None)
    op_cap = getattr(ns, "glm5next_sfa_nope512_is_capturing", None)
    op_warm = getattr(ns, "glm5next_sfa_nope512_warmup_device", None)
    if op_fwd is None or op_req is None or op_cap is None or op_warm is None:
        return None
    return op_fwd, op_req, op_cap, op_warm


def _get_a3_core_info(dev: torch.device, *, capturing: bool) -> tuple[bool, int, int]:
    idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    cached = _DEV_INFO_CACHE.get(idx)
    if cached is not None:
        return cached
    if capturing:
        return (False, 0, 0)
    try:
        if get_ascend_device_type() != AscendDeviceType.A3:
            res = (False, 0, 0)
            _DEV_INFO_CACHE[idx] = res
            return res
    except Exception:
        pass
    try:
        props = torch.npu.get_device_properties(idx)
        name = str(getattr(props, "name", ""))
        aic = int(getattr(props, "cube_core_num", 0))
        aiv = int(getattr(props, "vector_core_num", 0))
    except Exception:
        return (False, 0, 0)
    is_a3 = name.startswith("Ascend910_93") and aic >= 1 and aiv >= 2
    cached = (is_a3, aic, aiv)
    _DEV_INFO_CACHE[idx] = cached
    return cached


def is_sfa_nope512_a3_device(dev: torch.device) -> bool:
    """Capture-safe A3 hardware check backed by _DEV_INFO_CACHE."""
    if dev.type != "npu":
        return False
    idx = dev.index
    if idx is not None:
        cached = _DEV_INFO_CACHE.get(idx)
        if cached is not None:
            return cached[0]
    if _is_capturing(idx):
        return False
    is_a3, _, _ = _get_a3_core_info(dev, capturing=False)
    return is_a3


def preload_sfa_nope512_a3(device: torch.device | int | str | None = None) -> bool:
    """Eagerly register _C_ascend and warm hardware SoC/core limits outside capture."""
    if not _is_sfa_nope512_enabled() or torch.compiler.is_compiling():
        return False
    try:
        if device is None:
            dev_idx = int(torch.npu.current_device())
            dev = torch.device("npu", dev_idx)
        elif isinstance(device, int) and not isinstance(device, bool):
            dev_idx = int(device)
            dev = torch.device("npu", dev_idx)
        elif isinstance(device, (torch.device, str)):
            parsed = torch.device(device) if isinstance(device, str) else device
            if parsed.type != "npu":
                return False
            dev_idx = parsed.index if parsed.index is not None else int(torch.npu.current_device())
            dev = torch.device("npu", dev_idx)
        else:
            return False
    except Exception:
        return False
    if dev_idx < 0 or _is_capturing(dev_idx):
        return False
    is_a3, _, _ = _get_a3_core_info(dev, capturing=False)
    if not is_a3:
        return False
    ops = _get_registered_ops(capturing=False)
    if ops is None:
        return False
    _, _, _, op_warm = ops
    op_warm(int(dev_idx))
    return True


def _get_scratch(op_cap: Any, dev: torch.device, req_bytes: int) -> torch.Tensor:
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    target_dev = torch.device("npu", dev_idx)
    if bool(op_cap(int(dev_idx))):
        with torch.inference_mode(False), torch.no_grad():
            return torch.empty((req_bytes,), dtype=torch.uint8, device=target_dev)
    cur_stream = torch.npu.current_stream(target_dev)
    eager_key = (dev_idx, int(cur_stream.stream_id))
    with _EAGER_SCRATCH_LOCK:
        buf = _EAGER_SCRATCH.get(eager_key)
        if buf is not None and buf.device == target_dev and buf.numel() >= req_bytes:
            return buf
    with torch.inference_mode(False), torch.no_grad():
        new_buf = torch.empty((req_bytes,), dtype=torch.uint8, device=target_dev)
    with _EAGER_SCRATCH_LOCK:
        existing = _EAGER_SCRATCH.get(eager_key)
        if existing is not None and existing.device == target_dev and existing.numel() >= req_bytes:
            return existing
        _EAGER_SCRATCH[eager_key] = new_buf
        return new_buf


def try_sfa_nope512_a3(
    sfa_impl: Any,
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
    *,
    sparse_mode: int = 3,
    return_lse: bool = False,
) -> torch.Tensor | None:
    if not _is_sfa_nope512_enabled() or torch.compiler.is_compiling():
        return None
    if return_lse or sparse_mode not in (0, 3):
        return None
    if getattr(sfa_impl, "sfa_qsfa_tile_size", _BLOCK_SIZE) != _BLOCK_SIZE:
        return None
    if getattr(sfa_impl, "qk_rope_head_dim", q_pe.shape[-1]) != 0:
        return None
    if ql_nope.device.type != "npu" or ql_nope.dim() != 3 or ql_nope.dtype != torch.bfloat16:
        return None

    T, G, D = ql_nope.shape
    if not (1 <= T <= _MAX_T and G == _G and D == _D):
        return None
    if (
        ql_nope.stride(2) != 1
        or ql_nope.stride(1) != _D
        or ql_nope.stride(0) < _G * _D
        or ql_nope.stride(0) > _INT32_MAX
        or (ql_nope.stride(0) % 16) != 0
        or (ql_nope.storage_offset() % 16) != 0
        or (int(ql_nope.data_ptr()) % 32) != 0
    ):
        return None

    dev = ql_nope.device
    if (
        q_pe.device != dev
        or q_pe.dtype != ql_nope.dtype
        or q_pe.dim() != 3
        or tuple(q_pe.shape) != (T, G, 0)
    ):
        return None

    if (
        kv.device != dev
        or kv.dtype != torch.int8
        or kv.dim() != 4
        or not kv.is_contiguous()
        or not (1 <= kv.shape[0] <= _INT32_MAX)
        or kv.shape[1] != _BLOCK_SIZE
        or kv.shape[2] != 1
        or kv.shape[3] != _PACKED_KV_DIM
    ):
        return None

    if (
        topk_indices.device != dev
        or topk_indices.dtype != torch.int32
        or topk_indices.dim() != 3
        or topk_indices.shape[0] != T
        or topk_indices.shape[1] != 1
        or not (1 <= topk_indices.shape[2] <= _MAX_K_COLS)
        or topk_indices.stride(2) != 1
        or topk_indices.stride(0) < topk_indices.shape[2]
        or topk_indices.stride(0) > _INT32_MAX
    ):
        return None

    if (
        block_table.device != dev
        or block_table.dtype != torch.int32
        or block_table.dim() != 2
        or not (1 <= block_table.shape[0] <= _INT32_MAX)
        or not (1 <= block_table.shape[1] <= _INT32_MAX)
        or block_table.stride(1) != 1
        or block_table.stride(0) < block_table.shape[1]
        or block_table.stride(0) > _INT32_MAX
    ):
        return None

    B = block_table.shape[0]
    if (
        actual_seq_lengths_query.device != dev
        or actual_seq_lengths_query.dtype != torch.int32
        or actual_seq_lengths_query.dim() != 1
        or not actual_seq_lengths_query.is_contiguous()
        or actual_seq_lengths_query.shape[0] != B
        or actual_seq_lengths_key.device != dev
        or actual_seq_lengths_key.dtype != torch.int32
        or actual_seq_lengths_key.dim() != 1
        or not actual_seq_lengths_key.is_contiguous()
        or actual_seq_lengths_key.shape[0] != B
    ):
        return None

    raw_scale = getattr(sfa_impl, "scale", None)
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
        return None
    scale_val = float(raw_scale)
    if not math.isfinite(scale_val) or abs(scale_val) > _FP32_MAX:
        return None

    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    cap_state = _probe_capturing(dev_idx)
    capturing = cap_state is not False
    is_a3, aic_cores, aiv_cores = _get_a3_core_info(dev, capturing=capturing)
    if not is_a3:
        return None

    ops = _get_registered_ops(capturing=capturing)
    if ops is None:
        return None
    op_fwd, op_req, op_cap, _ = ops

    k_cols = int(topk_indices.shape[2])
    req_bytes = int(op_req(int(T), k_cols, int(aic_cores), int(aiv_cores), -1, 0))
    scratch = _get_scratch(op_cap, dev, req_bytes)
    out = op_fwd(
        ql_nope,
        kv,
        topk_indices,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        scratch,
        scale_val,
        int(sparse_mode),
        int(aic_cores),
        int(aiv_cores),
        -1,
        0,
    )
    if cap_state is True:
        _log_sfa_nope512_capture_once(int(T), k_cols, "hit" if out is not None else "miss_cpp_reject")
    return out
