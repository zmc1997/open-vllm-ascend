# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Pure-AIV per-request DirectKeyPoolCompressAndWrite bridge for Ascend 910C."""

from __future__ import annotations

import logging
import math
import struct
import threading
from typing import Any

import torch
import torch.nn.functional as F

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

try:
    from vllm.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)

_HEAD_DIM = 128
_POOL_SIZE = 4
_TAIL_ROW_FLOATS = 256
_MAX_I32 = (1 << 31) - 1
_OVERFLOW_FLOATS = 16  # 64B slot for AscendC __ascendc_overflow (zero aclrtMalloc in capture)
_ACL_FORMAT_NCHW = 0
_ACL_FORMAT_ND = 2
_ROW_MAJOR_FORMATS = (_ACL_FORMAT_NCHW, _ACL_FORMAT_ND)
_FLT_MIN_NORMAL = struct.unpack("<f", b"\x00\x00\x80\x00")[0]
_FLT_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]

_INIT_LOCK = threading.Lock()
_READY_DEVICES: set[int] = set()
_IS_A3_CACHE: dict[int, bool] = {}
# Keyed by pure-integer (device_index, stream_id).
_OVERFLOW_BUFS: dict[tuple[int, int], torch.Tensor] = {}
_KPOOL_CAPTURE_LOGGED: set[tuple[int, int, str]] = set()
_MAX_DEVICES = 64


def _log_kpool_capture_once(num_tokens: int, num_reqs: int, status: str) -> None:
    if len(_KPOOL_CAPTURE_LOGGED) >= 64:
        return
    key = (num_tokens, num_reqs, status)
    if key in _KPOOL_CAPTURE_LOGGED:
        return
    logger.info("kpool_direct capture dispatch: tokens=%d reqs=%d status=%s", num_tokens, num_reqs, status)
    _KPOOL_CAPTURE_LOGGED.add(key)


def _log_if_observed_capture(num_tokens: int, num_reqs: int, dev: torch.device, status: str) -> None:
    if _is_capturing(dev, fail_closed=False):
        _log_kpool_capture_once(num_tokens, num_reqs, status)


def _reject_in_capture(num_tokens: int, num_reqs: int, dev: torch.device, status: str) -> bool:
    _log_if_observed_capture(num_tokens, num_reqs, dev, status)
    return False


def is_kpool_direct_enabled() -> bool:
    return bool(getattr(ascend_envs, "VLLM_ASCEND_INDEXER_KPOOL_DIRECT", False))


def _is_valid_fp32_pos(val: float) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    v = float(val)
    return math.isfinite(v) and _FLT_MIN_NORMAL <= v <= _FLT_MAX


def _is_nd_format(*tensors: torch.Tensor) -> bool:
    try:
        import torch_npu
    except ImportError:
        return False
    for t in tensors:
        if int(torch_npu.get_npu_format(t)) not in _ROW_MAJOR_FORMATS:
            return False
    return True


def _stream_key(device: torch.device) -> tuple[int, int]:
    stream = torch.npu.current_stream(device)
    return (int(stream.device_index), int(stream.stream_id))


def _is_forward_context_capturing(*, fail_closed: bool = True) -> bool:
    try:
        from vllm.forward_context import get_forward_context
    except ImportError:
        return False
    try:
        fc = get_forward_context()
    except AssertionError:
        return False
    except Exception:
        return fail_closed
    return bool(getattr(fc, "capturing", False))


def _is_capturing(device: torch.device | None = None, *, fail_closed: bool = True) -> bool:
    try:
        cur_dev = int(torch.npu.current_device())
    except Exception:
        return fail_closed or _is_forward_context_capturing(fail_closed=False)
    target_dev = (
        int(device.index)
        if device is not None and device.type == "npu" and device.index is not None
        else cur_dev
    )
    try:
        if target_dev != cur_dev:
            with torch.npu.device(target_dev):
                if bool(torch.npu.is_current_stream_capturing()):
                    return True
        elif bool(torch.npu.is_current_stream_capturing()):
            return True
    except Exception:
        return fail_closed or _is_forward_context_capturing(fail_closed=False)
    return _is_forward_context_capturing(fail_closed=fail_closed)


def _is_a3_device(dev: torch.device, *, capturing: bool) -> bool:
    if dev.type != "npu":
        return False
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    cached = _IS_A3_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if capturing:
        return False
    try:
        if get_ascend_device_type() != AscendDeviceType.A3:
            _IS_A3_CACHE[dev_idx] = False
            return False
    except Exception:
        pass
    try:
        props = torch.npu.get_device_properties(dev_idx)
        name = str(getattr(props, "name", ""))
    except Exception:
        return False
    is_a3 = name.startswith("Ascend910_93")
    _IS_A3_CACHE[dev_idx] = is_a3
    return is_a3


def _get_registered_ops(*, capturing: bool) -> tuple[Any, Any] | None:
    if not capturing:
        if not enable_custom_op():
            return None
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is None:
        return None
    op_run = getattr(ns, "glm5next_direct_keypool_compress_and_write", None)
    op_ready = getattr(ns, "glm5next_direct_keypool_ensure_ready", None)
    if op_run is None or op_ready is None:
        return None
    return op_run, op_ready


def _ensure_device_ready(op_ready: Any, dev_idx: int) -> bool:
    if dev_idx in _READY_DEVICES:
        return True
    with _INIT_LOCK:
        if dev_idx not in _READY_DEVICES:
            try:
                op_ready(dev_idx)
            except RuntimeError:
                # Native readiness does not launch the operator or mutate the caches.
                # Leave the device eligible for retry and let the caller use stock CANN.
                return False
            _READY_DEVICES.add(dev_idx)
    return True


def _get_overflow_buf(device: torch.device, *, capturing: bool) -> torch.Tensor | None:
    if device.type != "npu":
        return None
    if capturing:
        # Capture-local allocation inside active NPUGraph pool so independent graphs never alias.
        with torch.inference_mode(False), torch.no_grad():
            return torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=device)
    key = _stream_key(device)
    buf = _OVERFLOW_BUFS.get(key)
    if buf is not None:
        return buf
    with _INIT_LOCK:
        buf = _OVERFLOW_BUFS.get(key)
        if buf is None:
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=device)
            _OVERFLOW_BUFS[key] = buf
    return buf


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


def _byte_spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a == (0, 0) or b == (0, 0):
        return False
    if a is None or b is None:
        return True
    return a[0] < b[1] and b[0] < a[1]


def _is_valid_shared_glm_page_backing(
    tail_cache: torch.Tensor,
    indexer_cache: torch.Tensor,
    page_rows: int,
) -> bool:
    """Verify exact GLM-Next shared padded-page slab invariants (cache_views.py)."""
    if int(tail_cache.data_ptr()) != int(indexer_cache.data_ptr()):
        return False
    idx_subblock_elems = int(indexer_cache.shape[1]) * _HEAD_DIM
    if int(indexer_cache.stride(0)) != idx_subblock_elems:
        return False
    if page_rows <= 0 or int(tail_cache.stride(0)) != page_rows * _TAIL_ROW_FLOATS:
        return False
    tail_page_bytes = int(tail_cache.stride(0)) * 4
    idx_subblock_bytes = idx_subblock_elems * 2
    if tail_page_bytes <= 0 or idx_subblock_bytes <= 0 or (tail_page_bytes % idx_subblock_bytes) != 0:
        return False
    subblocks_per_page = tail_page_bytes // idx_subblock_bytes
    if subblocks_per_page < 1:
        return False
    return int(indexer_cache.shape[0]) == int(tail_cache.shape[0]) * subblocks_per_page


def prepare_kpool_direct_ready(device: torch.device | int | str | None) -> bool:
    """Eagerly validate Atlas A3 hardware, register device binary, and warm overflow buffer outside capture."""
    if not is_kpool_direct_enabled() or torch.compiler.is_compiling():
        return False
    try:
        if device is None:
            dev = torch.device("npu", int(torch.npu.current_device()))
        elif isinstance(device, int) and not isinstance(device, bool):
            dev = torch.device("npu", int(device))
        elif isinstance(device, (torch.device, str)):
            parsed = torch.device(device) if isinstance(device, str) else device
            if parsed.type != "npu":
                return False
            idx = parsed.index if parsed.index is not None else int(torch.npu.current_device())
            dev = torch.device("npu", idx)
        else:
            return False
    except Exception:
        return False
    if _is_capturing(dev) or not _is_a3_device(dev, capturing=False):
        return False
    ops = _get_registered_ops(capturing=False)
    if ops is None:
        return False
    _, op_ready = ops
    if _get_overflow_buf(dev, capturing=False) is None:
        return False
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    return _ensure_device_ready(op_ready, int(dev_idx))


def try_direct_keypool_compress_and_write(
    hidden_states: torch.Tensor,
    key_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    ape: torch.Tensor,
    norm_weight_f32: torch.Tensor | None,
    norm_bias_f32: torch.Tensor | None,
    tail_cache: torch.Tensor,
    indexer_cache: torch.Tensor,
    indexer_metadata: Any,
    tail_metadata: Any,
    *,
    pool_size: int,
    head_dim: int,
    norm_eps: float,
    allow_shared_page_backing: bool = False,
) -> bool:
    """Fast decode path replacing prepare_keypool_state + cann.key_pool + write_keypool_caches.

    Uses two separate N=128 BF16 F.linear calls followed by a single per-request Pure-AIV
    AscendC kernel registered in torch.ops._C_ascend. Returns True if executed, False to
    cleanly fall back to the stock CANN path.
    """
    if not is_kpool_direct_enabled() or torch.compiler.is_compiling():
        return False
    dev = hidden_states.device
    if dev.type != "npu":
        return False
    num_tok_hint = int(hidden_states.shape[0]) if hidden_states.dim() >= 1 else 0
    if tail_cache.requires_grad or indexer_cache.requires_grad:
        return _reject_in_capture(num_tok_hint, 0, dev, "miss_requires_grad")
    if pool_size != _POOL_SIZE or head_dim != _HEAD_DIM:
        return _reject_in_capture(num_tok_hint, 0, dev, "miss_pool_or_head_dim")
    if not _is_valid_fp32_pos(norm_eps):
        return _reject_in_capture(num_tok_hint, 0, dev, "miss_norm_eps")
    if indexer_metadata.query_metadata is not None:
        # DSA-CP all-gathered k_hidden path stays on stock path.
        return _reject_in_capture(num_tok_hint, 0, dev, "miss_query_metadata")
    if hidden_states.dim() != 2:
        return _reject_in_capture(num_tok_hint, 0, dev, "miss_hidden_rank")
    num_tokens = hidden_states.shape[0]
    if num_tokens < 1 or num_tokens > _MAX_I32:
        return _reject_in_capture(num_tokens, 0, dev, "miss_num_tokens")

    start_offsets = indexer_metadata.keypool_start_offsets
    qsl = indexer_metadata.query_start_loc
    slot_mapping = indexer_metadata.slot_mapping
    inputs = tail_metadata.cann_inputs
    if start_offsets is None or qsl is None or slot_mapping is None or inputs is None:
        return _reject_in_capture(num_tokens, 0, dev, "miss_missing_metadata")
    if start_offsets.ndim != 1:
        return _reject_in_capture(num_tokens, 0, dev, "miss_shape_stride_dtype")
    num_reqs = start_offsets.shape[0]
    if num_reqs < 1 or num_reqs > _MAX_I32 - 1:
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_num_reqs")

    if (norm_weight_f32 is None) != (norm_bias_f32 is None):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_norm_pair")
    has_norm = norm_weight_f32 is not None
    history_indices = inputs.history_indices
    write_indices = inputs.write_indices
    page_rows = int(inputs.page_rows)
    read_inputs = [
        hidden_states,
        key_weight,
        gate_weight,
        ape,
        qsl,
        start_offsets,
        history_indices,
        write_indices,
        slot_mapping,
    ]
    if has_norm:
        assert norm_weight_f32 is not None and norm_bias_f32 is not None
        read_inputs.extend((norm_weight_f32, norm_bias_f32))
    if (
        key_weight.device != dev
        or gate_weight.device != dev
        or ape.device != dev
        or tail_cache.device != dev
        or indexer_cache.device != dev
        or qsl.device != dev
        or start_offsets.device != dev
        or history_indices.device != dev
        or write_indices.device != dev
        or slot_mapping.device != dev
        or hidden_states.dtype != torch.bfloat16
        or key_weight.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or ape.dtype != torch.float32
        or tail_cache.dtype != torch.float32
        or indexer_cache.dtype != torch.bfloat16
        or qsl.dtype != torch.int32
        or start_offsets.dtype != torch.int32
        or history_indices.dtype != torch.int64
        or write_indices.dtype != torch.int64
        or slot_mapping.dtype != torch.int64
        or tuple(key_weight.shape) != (_HEAD_DIM, hidden_states.shape[1])
        or tuple(gate_weight.shape) != (_HEAD_DIM, hidden_states.shape[1])
        or tuple(ape.shape) != (_POOL_SIZE, _HEAD_DIM)
        or tail_cache.ndim != 3
        or tail_cache.shape[0] < 1
        or tail_cache.shape[1] < _POOL_SIZE
        or tail_cache.shape[1] > _MAX_I32
        or tail_cache.shape[2] != _TAIL_ROW_FLOATS
        or tail_cache.stride(2) != 1
        or tail_cache.stride(1) != _TAIL_ROW_FLOATS
        or page_rows < tail_cache.shape[1]
        or page_rows > _MAX_I32
        or tail_cache.stride(0) != page_rows * _TAIL_ROW_FLOATS
        or indexer_cache.ndim != 4
        or indexer_cache.shape[0] < 1
        or indexer_cache.shape[1] < 1
        or indexer_cache.shape[1] > _MAX_I32
        or indexer_cache.shape[2] != 1
        or indexer_cache.shape[3] != _HEAD_DIM
        or indexer_cache.stride(3) != 1
        or indexer_cache.stride(2) != _HEAD_DIM
        or indexer_cache.stride(1) != _HEAD_DIM
        or indexer_cache.stride(0) < indexer_cache.shape[1] * _HEAD_DIM
        or (indexer_cache.stride(0) % _HEAD_DIM) != 0
        or qsl.ndim != 1
        or qsl.shape[0] != num_reqs + 1
        or start_offsets.ndim != 1
        or tuple(history_indices.shape) != (num_reqs, _POOL_SIZE)
        or write_indices.ndim != 2
        or write_indices.shape[0] != num_reqs
        or write_indices.shape[1] < 1
        or write_indices.shape[1] > _MAX_I32
        or write_indices.stride(1) != 1
        or write_indices.stride(0) < write_indices.shape[1]
        or slot_mapping.ndim != 1
        or slot_mapping.shape[0] < num_tokens
        or not ape.is_contiguous()
        or not qsl.is_contiguous()
        or not start_offsets.is_contiguous()
        or not history_indices.is_contiguous()
        or not slot_mapping.is_contiguous()
    ):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_shape_stride_dtype")

    if has_norm:
        assert norm_weight_f32 is not None and norm_bias_f32 is not None
        if (
            norm_weight_f32.device != dev
            or norm_bias_f32.device != dev
            or norm_weight_f32.dtype != torch.float32
            or norm_bias_f32.dtype != torch.float32
            or norm_weight_f32.numel() != _HEAD_DIM
            or norm_bias_f32.numel() != _HEAD_DIM
            or not norm_weight_f32.is_contiguous()
            or not norm_bias_f32.is_contiguous()
            or not _is_nd_format(norm_weight_f32, norm_bias_f32)
        ):
            return _reject_in_capture(num_tokens, num_reqs, dev, "miss_norm_guard")

    if any(t.is_neg() for t in (*read_inputs, tail_cache, indexer_cache)):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_neg_tensor")
    tail_span = _tensor_byte_span(tail_cache)
    indexer_span = _tensor_byte_span(indexer_cache)
    if _byte_spans_overlap(tail_span, indexer_span):
        if not (
            allow_shared_page_backing
            and _is_valid_shared_glm_page_backing(tail_cache, indexer_cache, page_rows)
        ):
            return _reject_in_capture(num_tokens, num_reqs, dev, "miss_shared_cache_overlap")
    read_spans = tuple(_tensor_byte_span(t) for t in read_inputs)
    if any(_byte_spans_overlap(w, r) for w in (tail_span, indexer_span) for r in read_spans):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_io_overlap")
    if not _is_nd_format(
        ape, tail_cache, indexer_cache, qsl, start_offsets, history_indices, write_indices, slot_mapping
    ):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_input_not_nd")
    if (
        (ape.data_ptr() & 31) != 0
        or (tail_cache.data_ptr() & 31) != 0
        or (indexer_cache.data_ptr() & 31) != 0
        or (has_norm and (((norm_weight_f32.data_ptr() & 31) != 0) or ((norm_bias_f32.data_ptr() & 31) != 0)))
    ):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_align32")

    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    if not (0 <= int(dev_idx) < _MAX_DEVICES):
        return _reject_in_capture(num_tokens, num_reqs, dev, "miss_dev_idx")
    capturing = _is_capturing(dev)
    if not _is_a3_device(dev, capturing=capturing):
        if capturing:
            _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_not_a3")
        return False
    ops = _get_registered_ops(capturing=capturing)
    if ops is None:
        if capturing:
            _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_no_ops")
        return False
    op_run, op_ready = ops
    if capturing:
        # Never call aclrtBinaryLoadFromData during ACLGraph capture.
        if int(dev_idx) not in _READY_DEVICES:
            _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_device_not_ready")
            return False
    elif not _ensure_device_ready(op_ready, int(dev_idx)):
        return False

    overflow_buf = _get_overflow_buf(dev, capturing=capturing)
    if (
        overflow_buf is None
        or overflow_buf.requires_grad
        or (overflow_buf.data_ptr() & 63) != 0
        or not _is_nd_format(overflow_buf)
    ):
        if capturing:
            _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_overflow_buf")
        return False

    overflow_span = _tensor_byte_span(overflow_buf)
    if any(_byte_spans_overlap(overflow_span, r) for r in (tail_span, indexer_span, *read_spans)):
        if capturing:
            _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_overflow_buf")
        return False

    # Keep two separate N=128 BF16 GEMMs for exact K and G numerical parity.
    k_bf16 = F.linear(hidden_states, key_weight)
    g_bf16 = F.linear(hidden_states, gate_weight)
    if not k_bf16.is_contiguous():
        k_bf16 = k_bf16.contiguous()
    if not g_bf16.is_contiguous():
        g_bf16 = g_bf16.contiguous()
    if not _is_nd_format(k_bf16, g_bf16):
        try:
            import torch_npu

            if not _is_nd_format(k_bf16):
                k_bf16 = torch_npu.npu_format_cast(k_bf16, _ACL_FORMAT_ND).contiguous()
            if not _is_nd_format(g_bf16):
                g_bf16 = torch_npu.npu_format_cast(g_bf16, _ACL_FORMAT_ND).contiguous()
        except Exception:
            pass
        if not _is_nd_format(k_bf16, g_bf16):
            if capturing:
                _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_post_linear_format_or_align")
            return False
    if (k_bf16.data_ptr() & 31) != 0 or (g_bf16.data_ptr() & 31) != 0:
        if capturing:
            _log_if_observed_capture(num_tokens, num_reqs, dev, "miss_post_linear_format_or_align")
        return False

    speculative = inputs.retained_indices is not None
    ok = bool(
        op_run(
            k_bf16,
            g_bf16,
            norm_weight_f32 if has_norm else ape,
            norm_bias_f32 if has_norm else ape,
            ape,
            tail_cache,
            indexer_cache,
            qsl,
            start_offsets,
            history_indices,
            write_indices,
            slot_mapping,
            overflow_buf,
            page_rows,
            has_norm,
            speculative,
            float(norm_eps),
            bool(allow_shared_page_backing),
        )
    )
    if capturing:
        _log_if_observed_capture(num_tokens, num_reqs, dev, "hit" if ok else "miss_cpp_reject")
    return ok
