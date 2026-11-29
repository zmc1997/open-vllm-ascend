# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Pure vector-core Ascend 910C decode metadata preparation kernel bridge.

Opt-in via VLLM_ASCEND_DIRECT_META_AIV ("0" default, "1" enabled).
"""

from __future__ import annotations

from collections.abc import Sequence
import threading
from typing import Any

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

import vllm_ascend.envs as ascend_envs

_DEFAULT_GET_FORWARD_CONTEXT = get_forward_context

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only unit test environments
    torch_npu = None  # type: ignore[assignment]

from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

_MAX_REQS = 64
_MAX_TOKENS = 512
_MAX_PREV_CAP = 512
_MAX_GROUPS = 8
_MAX_GDN_GROUPS = 4
_MAX_STATE_WIDTH = 16
_MAX_POOL = 16
_MAX_TAIL_WIDTH = 32
_OVERFLOW_FLOATS = 16
_MAX_FUSED_SLOT_MAPPING_TOKENS = 32768
_ROW_MAJOR_FORMATS = (0, 2)  # ACL_FORMAT_NCHW, ACL_FORMAT_ND

_INIT_LOCK = threading.Lock()
_READY_DEVICES: set[int] = set()
_IS_A3_CACHE: dict[int, bool] = {}
_OVERFLOW_BUFS: dict[tuple[int, int], torch.Tensor] = {}


def is_direct_meta_aiv_enabled() -> bool:
    return bool(ascend_envs.VLLM_ASCEND_DIRECT_META_AIV)


def _get_native_op(name: str, *, capturing: bool = False) -> Any | None:
    ns = getattr(torch.ops, "_C_ascend", None)
    op = getattr(ns, name, None) if ns is not None else None
    if op is not None:
        return op
    if capturing or not enable_custom_op():
        return None
    ns = getattr(torch.ops, "_C_ascend", None)
    return getattr(ns, name, None) if ns is not None else None


def _is_a3_device(dev_idx: int, *, capturing: bool) -> bool:
    cached = _IS_A3_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if capturing or torch_npu is None:
        return False
    try:
        if get_ascend_device_type() != AscendDeviceType.A3:
            _IS_A3_CACHE[dev_idx] = False
            return False
    except Exception:
        pass
    try:
        props = torch_npu.npu.get_device_properties(dev_idx)
        name = str(getattr(props, "name", ""))
    except Exception:
        return False
    is_a3 = name.startswith("Ascend910_93")
    _IS_A3_CACHE[dev_idx] = is_a3
    return is_a3


def _is_capturing(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "npu":
        return False
    try:
        if get_forward_context is not _DEFAULT_GET_FORWARD_CONTEXT or is_forward_context_available():
            fwd_ctx = get_forward_context()
            if getattr(fwd_ctx, "capturing", False):
                return True
    except (AssertionError, ImportError):
        pass
    except Exception:
        return True
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return False
    dev_idx = device.index if (device is not None and device.type == "npu") else None
    if dev_idx is None or dev_idx not in _READY_DEVICES:
        is_init = getattr(npu_mod, "is_initialized", None)
        if callable(is_init):
            try:
                if not is_init():
                    return False
            except Exception:
                return True
    cap_fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return False
    try:
        if device is not None and device.type == "npu":
            cur_dev = npu_mod.current_device()
            target_dev = dev_idx if dev_idx is not None else cur_dev
            if target_dev != cur_dev:
                with npu_mod.device(target_dev):
                    return bool(cap_fn())
        return bool(cap_fn())
    except Exception:
        # Fail closed: if capture state cannot be queried safely, treat as capturing.
        return True


def _tensor_byte_range(
    t: torch.Tensor,
    *,
    count: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
) -> tuple[int, int]:
    esz = t.element_size()
    ptr = t.data_ptr()
    if count is not None:
        return (ptr, ptr + count * esz) if count > 0 else (ptr, ptr)
    if rows is not None and cols is not None:
        if rows <= 0 or cols <= 0:
            return (ptr, ptr)
        return (ptr, ptr + ((rows - 1) * t.stride(0) + cols) * esz)
    n_elem = t.numel()
    if n_elem <= 0:
        return (ptr, ptr)
    if t.is_contiguous():
        return (ptr, ptr + n_elem * esz)
    max_off = 0
    for d in range(t.ndim):
        max_off += (t.shape[d] - 1) * t.stride(d)
    return (ptr, ptr + (max_off + 1) * esz)


_KEYPOOL_META_INPLACE_PAIRS = frozenset((("raw_query", "query_out"), ("raw_lengths", "raw_out")))


def _has_unsafe_overlap(
    inputs: Sequence[tuple[str, torch.Tensor, tuple[int, int]]],
    outputs: Sequence[tuple[str, torch.Tensor, tuple[int, int]]],
    allowed_exact_pairs: frozenset[tuple[str, str]] = frozenset(),
) -> bool:
    n_out = len(outputs)
    for i in range(n_out):
        a0, a1 = outputs[i][2]
        if a0 >= a1:
            continue
        for j in range(i + 1, n_out):
            b0, b1 = outputs[j][2]
            if b0 < b1 and a0 < b1 and b0 < a1:
                return True
    for in_name, in_t, (a0, a1) in inputs:
        if a0 >= a1:
            continue
        for out_name, out_t, (b0, b1) in outputs:
            if b0 < b1 and a0 < b1 and b0 < a1:
                if (in_name, out_name) in allowed_exact_pairs and in_t.data_ptr() == out_t.data_ptr():
                    continue
                return True
    return False


def _native_op_checks_nd(op: Any, name: str) -> bool:
    """Return True iff `op` is the real C++ `_C_ascend` OpOverloadPacket whose binding
    enforces `check_meta_npu_tensor()` (native ND/NCHW, non-null, non-neg/conj) on all inputs."""
    if type(op) is not torch._ops.OpOverloadPacket:
        return False
    if getattr(op, "_qualified_op_name", None) != f"_C_ascend::{name}":
        return False
    ns = getattr(torch.ops, "_C_ascend", None)
    return ns is not None and getattr(ns, name, None) is op


def _native_op_validates_all(op: Any, name: str) -> bool:
    """Return True iff `op` is a real C++ `_C_ascend` binding compiled with full C++
    validation (format, device, dtype, shape, stride, and overlap checks)."""
    if type(op) is not torch._ops.OpOverloadPacket or torch.is_grad_enabled():
        return False
    return _native_op_checks_nd(op, name)


def _check_basic_tensors(*tensors: torch.Tensor) -> bool:
    """Reject null data pointers before Torch dispatch."""
    for t in tensors:
        if t.data_ptr() == 0:
            return False
    return True


def _is_nd_format(*tensors: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    if not _check_basic_tensors(*tensors):
        return False
    for t in tensors:
        if int(torch_npu.get_npu_format(t)) not in _ROW_MAJOR_FORMATS:
            return False
    return True


def _check_format_or_basic(op: Any, name: str, *tensors: torch.Tensor) -> bool:
    """Keep pre-dispatch null/math-bit guards always; elide redundant Python format queries
    only for real C++ `_C_ascend` bindings that enforce `check_meta_npu_tensor()`."""
    if _native_op_checks_nd(op, name):
        return _check_basic_tensors(*tensors)
    return _is_nd_format(*tensors)


def _same_strided_dev(dev: torch.device, *tensors: torch.Tensor) -> bool:
    for t in tensors:
        if t.device != dev or t.layout is not torch.strided:
            return False
    return True


def _ensure_ready(dev: torch.device, *, capturing: bool | None = None) -> torch.Tensor | None:
    if dev.type != "npu" or torch_npu is None or torch.compiler.is_compiling():
        return None
    dev_idx = dev.index
    if (
        capturing is False
        and dev_idx is not None
        and dev_idx in _READY_DEVICES
        and _IS_A3_CACHE.get(dev_idx)
    ):
        get_cur_stream = getattr(getattr(torch_npu, "_C", None), "_npu_getCurrentStream", None)
        if callable(get_cur_stream):
            stream_id, stream_dev_idx, _ = get_cur_stream(dev_idx)
            ovf = _OVERFLOW_BUFS.get((int(stream_dev_idx), int(stream_id)))
            if ovf is not None:
                return ovf
    dev_idx = int(dev_idx if dev_idx is not None else torch.npu.current_device())
    if capturing is None:
        capturing = _is_capturing(dev)
    if not _is_a3_device(dev_idx, capturing=capturing):
        return None
    if capturing:
        if dev_idx not in _READY_DEVICES:
            return None
        with torch.inference_mode(False), torch.no_grad():
            ovf = torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=dev)
        return ovf if (ovf.data_ptr() & 63) == 0 else None
    # Warm/allocate overflow scratch BEFORE ensure_op(dev_idx) so the target
    # device's ACL runtime context is initialized even in a fresh process.
    get_cur_stream = getattr(getattr(torch_npu, "_C", None), "_npu_getCurrentStream", None)
    if callable(get_cur_stream):
        stream_id, stream_dev_idx, _ = get_cur_stream(dev_idx)
        key = (int(stream_dev_idx), int(stream_id))
    else:
        stream = torch.npu.current_stream(dev)
        key = (int(stream.device_index), int(stream.stream_id))
    ovf = _OVERFLOW_BUFS.get(key)
    if ovf is None:
        with _INIT_LOCK:
            ovf = _OVERFLOW_BUFS.get(key)
            if ovf is None:
                with torch.inference_mode(False), torch.no_grad():
                    cand = torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=dev)
                if (cand.data_ptr() & 63) != 0:
                    return None
                _OVERFLOW_BUFS[key] = cand
                ovf = cand
    if dev_idx not in _READY_DEVICES:
        ensure_op = _get_native_op("glm5next_direct_meta_ensure_device_ready", capturing=False)
        if ensure_op is None:
            return None
        with _INIT_LOCK:
            if dev_idx not in _READY_DEVICES:
                if not bool(ensure_op(dev_idx)):
                    return None
                _READY_DEVICES.add(dev_idx)
    return ovf


def prepare_direct_meta_aiv_ready(device: torch.device | None) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    if device is None or device.type != "npu" or _is_capturing(device):
        return False
    return _ensure_ready(device, capturing=False) is not None


def is_direct_prepare_inputs_fused_available(device: torch.device | None) -> bool:
    if device is None or device.type != "npu":
        return False
    capturing = _is_capturing(device)
    if (
        _get_native_op("glm5next_direct_meta_prepare_inputs_fused_v2", capturing=capturing) is None
        and _get_native_op("glm5next_direct_meta_prepare_inputs_fused", capturing=capturing) is None
    ):
        return False
    return _ensure_ready(device, capturing=capturing) is not None


def try_direct_keypool_meta(
    raw_query: torch.Tensor,
    raw_lengths: torch.Tensor,
    raw_positions: torch.Tensor,
    raw_slots: torch.Tensor,
    pos_out: torch.Tensor,
    slot_out: torch.Tensor,
    seq_out: torch.Tensor,
    raw_out: torch.Tensor,
    query_out: torch.Tensor,
    ends_out: torch.Tensor,
    starts_out: torch.Tensor,
    tails_out: torch.Tensor,
    offsets_out: torch.Tensor,
    compact_out: torch.Tensor,
    *,
    n: int,
    tokens: int,
    source: int,
    actual: int,
    pooled_rows: int,
    logical: int,
    ratio: int,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = raw_query.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_keypool_meta", capturing=capturing)
    if op is None:
        return False
    if not (
        1 <= n <= _MAX_REQS
        and 0 <= tokens <= _MAX_TOKENS
        and 0 <= source <= tokens
        and 0 <= actual <= 0x7FFFFFFF
    ):
        return False
    if not (0 <= pooled_rows <= _MAX_TOKENS and logical > 0 and ratio > 0 and (logical % ratio) == 0):
        return False
    core_tensors = (
        raw_query,
        raw_lengths,
        raw_positions,
        raw_slots,
        pos_out,
        slot_out,
        seq_out,
        raw_out,
        query_out,
        ends_out,
        starts_out,
        tails_out,
        offsets_out,
        compact_out,
    )
    native_guarded = _native_op_validates_all(op, "glm5next_direct_meta_keypool_meta")
    if not native_guarded:
        if not _same_strided_dev(dev, *core_tensors):
            return False
        if (
            raw_query.dtype != torch.int32
            or raw_lengths.dtype != torch.int32
            or raw_positions.dtype not in (torch.int32, torch.int64)
            or raw_slots.dtype not in (torch.int32, torch.int64)
            or pos_out.dtype != torch.int64
            or slot_out.dtype != torch.int64
            or seq_out.dtype != torch.int64
            or raw_out.dtype != torch.int32
            or query_out.dtype != torch.int32
            or ends_out.dtype != torch.int64
            or starts_out.dtype != torch.int32
            or tails_out.dtype != torch.int64
            or offsets_out.dtype != torch.int32
            or compact_out.dtype != torch.int64
            or not all(t.is_contiguous() for t in core_tensors)
            or raw_query.numel() < n + 1
            or raw_lengths.numel() < n
            or raw_positions.numel() < source
            or raw_slots.numel() < source
            or pos_out.numel() < tokens
            or slot_out.numel() < tokens
            or seq_out.numel() < n
            or raw_out.numel() < n
            or query_out.numel() < n + 1
            or ends_out.numel() < n
            or starts_out.numel() < n
            or tails_out.numel() < n
            or offsets_out.numel() < n
            or compact_out.numel() < pooled_rows + 1
        ):
            return False
        if not _check_format_or_basic(op, "glm5next_direct_meta_keypool_meta", *core_tensors):
            return False
        in_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            ("raw_query", raw_query, _tensor_byte_range(raw_query, count=n + 1)),
            ("raw_lengths", raw_lengths, _tensor_byte_range(raw_lengths, count=n)),
            ("raw_positions", raw_positions, _tensor_byte_range(raw_positions, count=source)),
            ("raw_slots", raw_slots, _tensor_byte_range(raw_slots, count=source)),
        ]
        out_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            ("pos_out", pos_out, _tensor_byte_range(pos_out, count=tokens)),
            ("slot_out", slot_out, _tensor_byte_range(slot_out, count=tokens)),
            ("seq_out", seq_out, _tensor_byte_range(seq_out, count=n)),
            ("raw_out", raw_out, _tensor_byte_range(raw_out, count=n)),
            ("query_out", query_out, _tensor_byte_range(query_out, count=n + 1)),
            ("ends_out", ends_out, _tensor_byte_range(ends_out, count=n)),
            ("starts_out", starts_out, _tensor_byte_range(starts_out, count=n)),
            ("tails_out", tails_out, _tensor_byte_range(tails_out, count=n)),
            ("offsets_out", offsets_out, _tensor_byte_range(offsets_out, count=n)),
            ("compact_out", compact_out, _tensor_byte_range(compact_out, count=pooled_rows + 1)),
        ]
        if _has_unsafe_overlap(in_specs, out_specs, _KEYPOOL_META_INPLACE_PAIRS):
            return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    if not native_guarded and _has_unsafe_overlap(
        in_specs,
        [*out_specs, ("overflow_buf", ovf, _tensor_byte_range(ovf, count=_OVERFLOW_FLOATS))],
        _KEYPOOL_META_INPLACE_PAIRS,
    ):
        return False
    return bool(
        op(
            raw_query,
            raw_lengths,
            raw_positions,
            raw_slots,
            pos_out,
            slot_out,
            seq_out,
            raw_out,
            query_out,
            ends_out,
            starts_out,
            tails_out,
            offsets_out,
            compact_out,
            ovf,
            int(n),
            int(tokens),
            int(source),
            int(actual),
            int(pooled_rows),
            int(logical),
            int(ratio),
        )
    )


def try_direct_keypool_tail(
    raw_query: torch.Tensor,
    raw_lengths: torch.Tensor,
    raw_positions: torch.Tensor,
    raw_slots: torch.Tensor,
    pages: torch.Tensor,
    history_out: torch.Tensor,
    writes_out: torch.Tensor,
    state_out: torch.Tensor,
    retained_out: torch.Tensor | None,
    *,
    n: int,
    actual: int,
    pool: int,
    capacity: int,
    page_rows: int,
    width: int,
    speculative: bool,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = raw_query.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_keypool_tail", capturing=capturing)
    if op is None:
        return False
    if not (
        1 <= n <= _MAX_REQS
        and 0 <= actual <= _MAX_TOKENS
        and 1 <= pool <= _MAX_POOL
        and capacity >= 1
        and page_rows >= 1
        and 1 <= width <= _MAX_TAIL_WIDTH
    ):
        return False
    if speculative and retained_out is None:
        return False
    aux_out = retained_out if speculative else state_out
    assert aux_out is not None
    check_tensors = (raw_query, raw_lengths, raw_positions, raw_slots, pages, history_out, writes_out, aux_out)
    native_guarded = _native_op_validates_all(op, "glm5next_direct_meta_keypool_tail")
    if not native_guarded:
        if not _same_strided_dev(dev, *check_tensors):
            return False
        if (
            raw_query.dtype != torch.int32
            or raw_lengths.dtype != torch.int32
            or raw_positions.dtype not in (torch.int32, torch.int64)
            or raw_slots.dtype not in (torch.int32, torch.int64)
            or pages.dtype not in (torch.int32, torch.int64)
            or history_out.dtype != torch.int64
            or writes_out.dtype != torch.int64
            or aux_out.dtype != torch.int64
            or not raw_query.is_contiguous()
            or not raw_lengths.is_contiguous()
            or not raw_positions.is_contiguous()
            or not raw_slots.is_contiguous()
            or not history_out.is_contiguous()
            or not writes_out.is_contiguous()
            or not aux_out.is_contiguous()
            or raw_query.numel() < n + 1
            or raw_lengths.numel() < n
            or (speculative and (raw_positions.numel() < actual or raw_slots.numel() < actual))
            or pages.ndim < 1
            or pages.shape[0] < n
            or pages.numel() < n
            or pages.stride(0) < 1
            or history_out.numel() < n * pool
            or (history_out.ndim == 2 and history_out.shape[1] != pool)
            or writes_out.numel() < n * width
            or aux_out.numel() < n * width
        ):
            return False
        if not _check_format_or_basic(op, "glm5next_direct_meta_keypool_tail", *check_tensors):
            return False
        tail_in_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            ("raw_query", raw_query, _tensor_byte_range(raw_query, count=n + 1)),
            ("raw_lengths", raw_lengths, _tensor_byte_range(raw_lengths, count=n)),
            ("pages", pages, _tensor_byte_range(pages, rows=n, cols=1)),
        ]
        if speculative:
            tail_in_specs.extend(
                [
                    ("raw_positions", raw_positions, _tensor_byte_range(raw_positions, count=actual)),
                    ("raw_slots", raw_slots, _tensor_byte_range(raw_slots, count=actual)),
                ]
            )
        tail_out_specs = [
            ("history_out", history_out, _tensor_byte_range(history_out, count=n * pool)),
            ("writes_out", writes_out, _tensor_byte_range(writes_out, count=n * width)),
            ("aux_out", aux_out, _tensor_byte_range(aux_out, count=n * width)),
        ]
        if _has_unsafe_overlap(tail_in_specs, tail_out_specs):
            return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    if not native_guarded and _has_unsafe_overlap(
        tail_in_specs,
        [*tail_out_specs, ("overflow_buf", ovf, _tensor_byte_range(ovf, count=_OVERFLOW_FLOATS))],
    ):
        return False
    return bool(
        op(
            raw_query,
            raw_lengths,
            raw_positions,
            raw_slots,
            pages,
            history_out,
            writes_out,
            ovf if speculative else state_out,
            retained_out if speculative else ovf,
            ovf,
            int(n),
            int(actual),
            int(pool),
            int(capacity),
            int(page_rows),
            int(width),
            bool(speculative),
        )
    )


def try_direct_gdn_spec_meta(
    qsl_in: torch.Tensor,
    seq_lens: torch.Tensor,
    nat_in: torch.Tensor,
    block_tables: Sequence[torch.Tensor],
    out_qsl: torch.Tensor,
    out_asl: torch.Tensor,
    out_nat: torch.Tensor,
    out_mask: torch.Tensor,
    out_tok_idx: torch.Tensor,
    out_state_indices: Sequence[torch.Tensor],
    *,
    actual_reqs: int,
    graph_reqs: int,
    spec_token_size: int,
    state_width: int,
    block_size: int,
    broadcast_single_col: bool,
    pad_slot_id: int,
    dummy_accepted: int,
    max_seq_len: int | None = None,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = qsl_in.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_gdn_spec_meta", capturing=capturing)
    if op is None:
        return False
    num_groups = len(block_tables)
    if not (
        1 <= num_groups <= _MAX_GDN_GROUPS
        and num_groups == len(out_state_indices)
        and 1 <= actual_reqs <= graph_reqs <= _MAX_REQS
        and 0 <= spec_token_size <= _MAX_TOKENS
        and 1 <= state_width <= _MAX_STATE_WIDTH
        and 1 <= block_size <= 0x7FFFFFFF
        and max_seq_len is not None
        and 1 <= max_seq_len <= 0x7FFFFFFF
        and -0x80000000 <= pad_slot_id <= 0x7FFFFFFF
        and -0x80000000 <= dummy_accepted <= 0x7FFFFFFF
    ):
        return False
    max_start_col = (int(max_seq_len) - 1) // block_size
    min_bt_cols = max_start_col + (1 if broadcast_single_col else state_width)
    shared_tensors = (qsl_in, seq_lens, nat_in, out_qsl, out_asl, out_nat, out_mask, out_tok_idx)
    native_guarded = _native_op_validates_all(op, "glm5next_direct_meta_gdn_spec_meta")
    if native_guarded:
        for bt in block_tables:
            if bt.ndim != 2 or bt.shape[1] < min_bt_cols:
                return False
    else:
        if not _same_strided_dev(dev, *shared_tensors, *block_tables, *out_state_indices):
            return False
        if (
            qsl_in.dtype != torch.int32
            or seq_lens.dtype != torch.int32
            or nat_in.dtype != torch.int32
            or out_qsl.dtype != torch.int32
            or out_asl.dtype != torch.int32
            or out_nat.dtype != torch.int32
            or out_mask.dtype != torch.bool
            or out_tok_idx.dtype != torch.int32
            or not all(t.is_contiguous() for t in shared_tensors)
            or qsl_in.numel() < actual_reqs + 1
            or seq_lens.numel() < actual_reqs
            or nat_in.numel() < actual_reqs
            or out_qsl.numel() < graph_reqs + 1
            or out_asl.numel() < graph_reqs + 1
            or out_nat.numel() < graph_reqs
            or out_mask.numel() < graph_reqs
            or out_tok_idx.numel() < spec_token_size
        ):
            return False
        for bt, os_t in zip(block_tables, out_state_indices):
            if (
                bt.ndim != 2
                or bt.dtype != torch.int32
                or bt.stride(1) != 1
                or bt.shape[0] < actual_reqs
                or bt.shape[1] < min_bt_cols
                or bt.stride(0) < bt.shape[1]
                or bt.stride(0) > 0xFFFFFFFF
                or os_t.ndim != 2
                or os_t.dtype != torch.int32
                or os_t.stride(1) != 1
                or os_t.shape[0] < graph_reqs
                or os_t.shape[1] < state_width
                or os_t.stride(0) < os_t.shape[1]
                or os_t.stride(0) > 0xFFFF
            ):
                return False
        if not _check_format_or_basic(
            op, "glm5next_direct_meta_gdn_spec_meta", *shared_tensors, *block_tables, *out_state_indices
        ):
            return False
        gdn_in_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            ("qsl_in", qsl_in, _tensor_byte_range(qsl_in, count=actual_reqs + 1)),
            ("seq_lens", seq_lens, _tensor_byte_range(seq_lens, count=actual_reqs)),
            ("nat_in", nat_in, _tensor_byte_range(nat_in, count=actual_reqs)),
        ]
        for idx, bt in enumerate(block_tables):
            gdn_in_specs.append((f"bt{idx}", bt, _tensor_byte_range(bt, rows=actual_reqs, cols=bt.shape[1])))
        gdn_out_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            ("out_qsl", out_qsl, _tensor_byte_range(out_qsl, count=graph_reqs + 1)),
            ("out_asl", out_asl, _tensor_byte_range(out_asl, count=graph_reqs + 1)),
            ("out_nat", out_nat, _tensor_byte_range(out_nat, count=graph_reqs)),
            ("out_mask", out_mask, _tensor_byte_range(out_mask, count=graph_reqs)),
            ("out_tok_idx", out_tok_idx, _tensor_byte_range(out_tok_idx, count=spec_token_size)),
        ]
        for idx, os_t in enumerate(out_state_indices):
            gdn_out_specs.append((f"os{idx}", os_t, _tensor_byte_range(os_t, rows=graph_reqs, cols=state_width)))
        if _has_unsafe_overlap(gdn_in_specs, gdn_out_specs):
            return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    if not native_guarded and _has_unsafe_overlap(
        gdn_in_specs,
        [*gdn_out_specs, ("overflow_buf", ovf, _tensor_byte_range(ovf, count=_OVERFLOW_FLOATS))],
    ):
        return False
    bt0 = block_tables[0]
    bt1 = block_tables[1] if num_groups > 1 else block_tables[-1]
    bt2 = block_tables[2] if num_groups > 2 else block_tables[-1]
    bt3 = block_tables[3] if num_groups > 3 else block_tables[-1]
    os0 = out_state_indices[0]
    os1 = out_state_indices[1] if num_groups > 1 else out_state_indices[-1]
    os2 = out_state_indices[2] if num_groups > 2 else out_state_indices[-1]
    os3 = out_state_indices[3] if num_groups > 3 else out_state_indices[-1]
    return bool(
        op(
            qsl_in,
            seq_lens,
            nat_in,
            bt0,
            bt1,
            bt2,
            bt3,
            out_qsl,
            out_asl,
            out_nat,
            out_mask,
            out_tok_idx,
            os0,
            os1,
            os2,
            os3,
            ovf,
            int(num_groups),
            int(actual_reqs),
            int(graph_reqs),
            int(spec_token_size),
            int(state_width),
            int(block_size),
            bool(broadcast_single_col),
            int(pad_slot_id),
            int(dummy_accepted),
        )
    )


def try_direct_slot_mapping_groups(
    num_reqs: int,
    num_tokens: int,
    max_num_tokens: int,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_tables: Sequence[torch.Tensor],
    slot_mappings: Sequence[torch.Tensor],
    block_sizes: Sequence[int],
    circular: Sequence[int],
    *,
    pad_id: int,
) -> bool:
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = query_start_loc.device
    if dev.type != "npu" or not (
        1 <= len(block_tables) <= _MAX_GROUPS
        and 1 <= num_reqs <= _MAX_REQS
        and 0 <= num_tokens <= _MAX_TOKENS
        and num_tokens <= max_num_tokens <= _MAX_FUSED_SLOT_MAPPING_TOKENS
        and -0x80000000 <= pad_id <= 0x7FFFFFFF
    ):
        return False
    capturing = _is_capturing(dev)
    op = _get_native_op("glm5next_direct_meta_slot_mapping_groups_v2", capturing=capturing)
    if op is None:
        return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    return bool(
        op(query_start_loc, positions, block_tables, slot_mappings, block_sizes, circular,
           ovf, num_reqs, num_tokens, max_num_tokens, pad_id)
    )


def try_direct_prepare_inputs_fused(
    num_computed_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    prev_positions: torch.Tensor,
    valid_sampled_token_count: torch.Tensor,
    prev_num_draft_tokens: torch.Tensor,
    cpu_num_computed_tokens: torch.Tensor,
    req_indices: torch.Tensor,
    query_pos: torch.Tensor,
    num_scheduled_tokens: torch.Tensor,
    positions_out: torch.Tensor,
    seq_lens_out: torch.Tensor,
    *,
    num_reqs: int,
    num_tokens: int,
    max_num_tokens: int,
    pad_id: int,
    mamba_post_out: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    block_tables: Sequence[torch.Tensor] = (),
    slot_mappings: Sequence[torch.Tensor] = (),
    block_sizes: Sequence[int] = (),
    circular: Sequence[int] = (),
) -> bool:
    """Dispatch OP5, with optional slot mappings declared as writable tensors."""
    group_count = len(block_tables)
    if not is_direct_meta_aiv_enabled() or torch.compiler.is_compiling():
        return False
    dev = num_computed_tokens.device
    if dev.type != "npu":
        return False
    capturing = _is_capturing(dev)
    op_name = "glm5next_direct_meta_prepare_inputs_fused_v2"
    op = _get_native_op(op_name, capturing=capturing)
    legacy = op is None and not (group_count or slot_mappings or block_sizes or circular)
    if legacy:
        op_name = "glm5next_direct_meta_prepare_inputs_fused"
        op = _get_native_op(op_name, capturing=capturing)
    if op is None:
        return False
    if not (
        1 <= num_reqs <= _MAX_REQS
        and 0 <= num_tokens <= _MAX_TOKENS
        and num_tokens <= max_num_tokens <= 0x7FFFFFFF
        and (group_count == 0 or max_num_tokens <= _MAX_FUSED_SLOT_MAPPING_TOKENS)
        and 0 <= group_count <= _MAX_GROUPS
        and -0x80000000 <= pad_id <= 0x7FFFFFFF
    ):
        return False
    defer_mamba = mamba_post_out is not None
    if num_computed_tokens.numel() < num_reqs:
        return False
    prev_cap = min(
        int(num_computed_tokens.numel()),
        int(valid_sampled_token_count.numel()),
        int(prev_num_draft_tokens.numel()),
    )
    if defer_mamba:
        assert mamba_post_out is not None
        prev_cap = min(prev_cap, int(mamba_post_out.numel()))
    if not (1 <= prev_cap <= _MAX_PREV_CAP):
        return False
    if group_count > 0 and query_start_loc is None:
        return False
    check_tensors = [
        num_computed_tokens,
        num_accepted_tokens,
        prev_positions,
        valid_sampled_token_count,
        prev_num_draft_tokens,
        cpu_num_computed_tokens,
        req_indices,
        query_pos,
        num_scheduled_tokens,
        positions_out,
        seq_lens_out,
    ]
    if defer_mamba:
        assert mamba_post_out is not None
        check_tensors.append(mamba_post_out)
    if group_count > 0:
        assert query_start_loc is not None
        check_tensors.append(query_start_loc)
    native_guarded = _native_op_validates_all(op, op_name)
    if not native_guarded:
        if not _same_strided_dev(dev, *check_tensors):
            return False
        if (
            num_computed_tokens.dtype != torch.int32
            or num_accepted_tokens.dtype != torch.int32
            or prev_positions.dtype not in (torch.int32, torch.int64)
            or valid_sampled_token_count.dtype not in (torch.int32, torch.int64)
            or prev_num_draft_tokens.dtype != torch.int32
            or cpu_num_computed_tokens.dtype != torch.int32
            or req_indices.dtype not in (torch.int32, torch.int64)
            or query_pos.dtype not in (torch.int32, torch.int64)
            or num_scheduled_tokens.dtype != torch.int32
            or positions_out.dtype != torch.int64
            or seq_lens_out.dtype != torch.int32
            or not all(t.is_contiguous() for t in check_tensors)
            or num_accepted_tokens.numel() < num_reqs
            or num_accepted_tokens.numel() > 0x7FFFFFFF
            or prev_positions.numel() < num_reqs
            or cpu_num_computed_tokens.numel() < num_reqs
            or req_indices.numel() < num_tokens
            or query_pos.numel() < num_tokens
            or num_scheduled_tokens.numel() < num_reqs
            or positions_out.numel() < num_tokens
            or seq_lens_out.numel() < num_reqs
            or seq_lens_out.numel() > 0x7FFFFFFF
        ):
            return False
        if defer_mamba:
            assert mamba_post_out is not None
            if mamba_post_out.dtype != torch.int32:
                return False
        if group_count > 0:
            assert query_start_loc is not None
            if query_start_loc.dtype != torch.int32 or query_start_loc.numel() < num_reqs + 1:
                return False
        if not _check_format_or_basic(op, op_name, *check_tensors):
            return False
        prep_out_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            (
                "num_computed_tokens",
                num_computed_tokens,
                _tensor_byte_range(num_computed_tokens, count=max(num_reqs, prev_cap)),
            ),
            (
                "num_accepted_tokens",
                num_accepted_tokens,
                _tensor_byte_range(
                    num_accepted_tokens,
                    count=int(num_accepted_tokens.numel()) if defer_mamba else num_reqs,
                ),
            ),
            ("positions_out", positions_out, _tensor_byte_range(positions_out, count=num_tokens)),
            ("seq_lens_out", seq_lens_out, _tensor_byte_range(seq_lens_out, count=int(seq_lens_out.numel()))),
        ]
        prep_in_specs: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
            ("prev_positions", prev_positions, _tensor_byte_range(prev_positions, count=num_reqs)),
            (
                "valid_sampled_token_count",
                valid_sampled_token_count,
                _tensor_byte_range(valid_sampled_token_count, count=prev_cap),
            ),
            ("prev_num_draft_tokens", prev_num_draft_tokens, _tensor_byte_range(prev_num_draft_tokens, count=prev_cap)),
            (
                "cpu_num_computed_tokens",
                cpu_num_computed_tokens,
                _tensor_byte_range(cpu_num_computed_tokens, count=num_reqs),
            ),
            ("req_indices", req_indices, _tensor_byte_range(req_indices, count=num_tokens)),
            ("query_pos", query_pos, _tensor_byte_range(query_pos, count=num_tokens)),
            ("num_scheduled_tokens", num_scheduled_tokens, _tensor_byte_range(num_scheduled_tokens, count=num_reqs)),
        ]
        if defer_mamba:
            assert mamba_post_out is not None
            prep_in_specs.append(("mamba_post_out", mamba_post_out, _tensor_byte_range(mamba_post_out, count=prev_cap)))
        if group_count > 0:
            assert query_start_loc is not None
            prep_in_specs.append(
                ("query_start_loc", query_start_loc, _tensor_byte_range(query_start_loc, count=num_reqs + 1))
            )
        if _has_unsafe_overlap(prep_in_specs, prep_out_specs):
            return False
    ovf = _ensure_ready(dev, capturing=capturing)
    if ovf is None:
        return False
    if not native_guarded and _has_unsafe_overlap(
        prep_in_specs,
        [*prep_out_specs, ("overflow_buf", ovf, _tensor_byte_range(ovf, count=_OVERFLOW_FLOATS))],
    ):
        return False
    args = (
        num_computed_tokens,
        num_accepted_tokens,
        prev_positions,
        valid_sampled_token_count,
        prev_num_draft_tokens,
        cpu_num_computed_tokens,
        mamba_post_out if mamba_post_out is not None else ovf,
        req_indices,
        query_pos,
        num_scheduled_tokens,
        positions_out,
        seq_lens_out,
        query_start_loc if group_count else ovf,
    )
    if legacy:
        return bool(op(*args, ovf, ovf, ovf, ovf, ovf, ovf,
                       num_reqs, num_tokens, max_num_tokens, 0, pad_id, defer_mamba, False))
    return bool(op(*args, block_tables, slot_mappings, block_sizes, circular, ovf,
                   num_reqs, num_tokens, max_num_tokens, pad_id, defer_mamba))
