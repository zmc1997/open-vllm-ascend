# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""40-core (32+8) 1-SyncAll Gram-Matrix FusedHcPostPreRmsNorm / FusedHcPreRmsNorm bridge for Ascend 910C."""

from __future__ import annotations

from collections.abc import Collection
import logging
import math
import struct
import threading
from typing import Any, NamedTuple
import weakref

import torch

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

try:
    from vllm.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)

_CORE_NUM = 32
_HC_MULT = 4
_HIDDEN_D = 4096
_D_PER_CORE = _HIDDEN_D // _CORE_NUM  # 128
_K_PER_CORE = _HC_MULT * _D_PER_CORE  # 512
_M_MIX = 24
_MAX_S = 8
_MAX_SINKHORN_ITERS = 1024
_FLT_MIN_NORMAL = struct.unpack("<f", b"\x00\x00\x80\x00")[0]
_FLT_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]
_KERNEL_WORKSPACE_FLOATS = _MAX_S * _CORE_NUM * 32 + _MAX_S * _CORE_NUM * 16  # 12288 floats (48 KiB)
_OVERFLOW_RESERVE_FLOATS = 16  # 64B trailing slot for AscendC __ascendc_overflow
_WORKSPACE_FLOATS = _KERNEL_WORKSPACE_FLOATS + _OVERFLOW_RESERVE_FLOATS  # 12304 floats
_ACL_FORMAT_NCHW = 0
_ACL_FORMAT_ND = 2
_ROW_MAJOR_FORMATS = (_ACL_FORMAT_NCHW, _ACL_FORMAT_ND)
_LAYER_HC_PAIRS = (("hc_attn_fn", "_hc_attn_fn_reord"), ("hc_ffn_fn", "_hc_ffn_fn_reord"))


class _CacheEntry(NamedTuple):
    """Immutable single-slot cache snapshot so tensor, metadata, pending event, and dirty bit never tear."""

    tensor: torch.Tensor
    version: int
    data_ptr: int
    device: torch.device
    pending: tuple[tuple[int, int], Any] | None
    dirty: bool = False
    src_ref: Any | None = None
    stride: tuple[int, ...] = ()
    storage_offset: int = 0
    is_neg: bool = False


def _make_src_ref(hc_fn: torch.Tensor) -> Any | None:
    try:
        return weakref.ref(hc_fn)
    except TypeError:
        return None


_CACHE_LOCK = threading.Lock()
_READY_DEVICES: set[int] = set()
_DEVICE_LAUNCH_BLOCKS: dict[int, int] = {}
_IS_A3_CACHE: dict[int, bool] = {}
# Keyed by (device_index, stream_id) using pure-integer Stream.stream_id.
_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}
_HC_CAPTURE_LOGGED: set[tuple[str, int, str]] = set()


def _log_hc_capture_once(op_name: str, seq_len: int, status: str) -> None:
    if len(_HC_CAPTURE_LOGGED) >= 64:
        return
    key = (op_name, int(seq_len), status)
    if key in _HC_CAPTURE_LOGGED:
        return
    logger.info("hc_fused capture dispatch: op=%s S=%d status=%s", op_name, int(seq_len), status)
    _HC_CAPTURE_LOGGED.add(key)


def _slots_attr(cache_attr: str) -> str:
    return cache_attr + "_slots"


def _get_slot(owner: Any, cache_attr: str, device: torch.device) -> _CacheEntry | None:
    slots: dict[torch.device, _CacheEntry] | None = getattr(owner, _slots_attr(cache_attr), None)
    return None if slots is None else slots.get(device)


def _has_slots(owner: Any, cache_attr: str) -> bool:
    slots: dict[torch.device, _CacheEntry] | None = getattr(owner, _slots_attr(cache_attr), None)
    return bool(slots)


def _publish_slot_locked(owner: Any, cache_attr: str, entry: _CacheEntry) -> None:
    """Copy-on-write publish of ``entry`` and register it as a non-persistent module buffer.

    Registering on ``owner`` ensures ``NPUWorker.sleep(level=2)`` automatically backs up
    and restores reordered hyper-connection weights via ``model.named_buffers()``.
    """
    slots_name = _slots_attr(cache_attr)
    old_slots: dict[torch.device, _CacheEntry] | None = getattr(owner, slots_name, None)
    new_slots: dict[torch.device, _CacheEntry] = {}
    if old_slots is not None:
        for other_dev, other_entry in old_slots.items():
            if other_dev != entry.device:
                new_slots[other_dev] = other_entry if other_entry.dirty else other_entry._replace(dirty=True)
    new_slots[entry.device] = entry
    setattr(owner, slots_name, new_slots)
    if isinstance(owner, torch.nn.Module):
        if owner._buffers.get(cache_attr) is not entry.tensor:
            owner.register_buffer(cache_attr, entry.tensor, persistent=False)


def _mark_slots_dirty(owner: Any, cache_attr: str, *, skip_device: torch.device | None = None) -> None:
    with _CACHE_LOCK:
        slots_name = _slots_attr(cache_attr)
        old_slots: dict[torch.device, _CacheEntry] | None = getattr(owner, slots_name, None)
        if not old_slots:
            return
        changed = False
        new_slots: dict[torch.device, _CacheEntry] = {}
        for dev, entry in old_slots.items():
            if (skip_device is None or dev != skip_device) and not entry.dirty:
                new_slots[dev] = entry._replace(dirty=True)
                changed = True
            else:
                new_slots[dev] = entry
        if changed:
            setattr(owner, slots_name, new_slots)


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


def _probe_capturing(device: torch.device | None = None) -> bool | None:
    """Return True if capturing, False if not capturing, or None if unknown."""
    try:
        cur_dev = int(torch.npu.current_device())
    except Exception:
        return True if _probe_forward_context_capturing() is True else None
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
        return True if _probe_forward_context_capturing() is True else None
    return _probe_forward_context_capturing()


def _is_capturing(device: torch.device | None = None) -> bool:
    return _probe_capturing(device) is not False


def _is_a3_device(dev_idx: int, *, capturing: bool) -> bool:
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


def _get_registered_ops(*, capturing: bool) -> tuple[Any, Any, Any, Any] | None:
    if not capturing:
        if not enable_custom_op():
            return None
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is None:
        return None
    op_post_pre = getattr(ns, "glm5next_fused_hc_post_pre_rmsnorm", None)
    op_pre = getattr(ns, "glm5next_fused_hc_pre_rmsnorm", None)
    op_blocks = getattr(ns, "glm5next_fused_hc_get_launch_blocks", None)
    op_ready = getattr(ns, "glm5next_fused_hc_ensure_ready", None)
    if op_post_pre is None or op_pre is None or op_blocks is None or op_ready is None:
        return None
    return op_post_pre, op_pre, op_blocks, op_ready


def _ensure_device_ready(op_blocks: Any, op_ready: Any, dev_idx: int) -> bool:
    blocks = _DEVICE_LAUNCH_BLOCKS.get(dev_idx)
    if blocks is not None:
        return blocks >= _CORE_NUM
    with _CACHE_LOCK:
        blocks = _DEVICE_LAUNCH_BLOCKS.get(dev_idx)
        if blocks is not None:
            return blocks >= _CORE_NUM
        blocks = int(op_blocks(int(dev_idx)))
        if blocks < _CORE_NUM:
            _DEVICE_LAUNCH_BLOCKS[dev_idx] = 0
            return False
        op_ready(int(dev_idx))
        _READY_DEVICES.add(dev_idx)
        _DEVICE_LAUNCH_BLOCKS[dev_idx] = blocks
        return True


def _stream_key(device: torch.device) -> tuple[int, int]:
    stream = torch.npu.current_stream(device)
    return (int(stream.device_index), int(stream.stream_id))


def reorder_hc_fn(hc_fn: torch.Tensor) -> torch.Tensor:
    """Reorder hc_fn [24, 16384] -> [32, 24, 512] so core c reads contiguous [24, 4, 128]."""
    src = hc_fn.detach()
    if src.is_neg():
        src = src.resolve_neg()
    out = (
        src.contiguous()
        .view(_M_MIX, _HC_MULT, _CORE_NUM, _D_PER_CORE)
        .permute(2, 0, 1, 3)
        .contiguous()
        .view(_CORE_NUM, _M_MIX, _K_PER_CORE)
    )
    if out.device.type == "npu":
        import torch_npu

        if int(torch_npu.get_npu_format(out)) != _ACL_FORMAT_ND:
            out = torch_npu.npu_format_cast(out, _ACL_FORMAT_ND)
    return out


def _is_row_major_format(*tensors: torch.Tensor) -> bool:
    try:
        import torch_npu
    except ImportError:
        return False
    for t in tensors:
        if int(torch_npu.get_npu_format(t)) not in _ROW_MAJOR_FORMATS:
            return False
    return True


def _is_nd_format(*tensors: torch.Tensor) -> bool:
    try:
        import torch_npu
    except ImportError:
        return False
    for t in tensors:
        if t.is_neg():
            return False
        if int(torch_npu.get_npu_format(t)) not in _ROW_MAJOR_FORMATS:
            return False
    return True


def _is_valid_fp32_pos(val: float) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    v = float(val)
    return math.isfinite(v) and _FLT_MIN_NORMAL <= v <= _FLT_MAX


def _is_valid_fp32_finite(val: float) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    v = float(val)
    return math.isfinite(v) and abs(v) <= _FLT_MAX


def _valid_scalars(
    hc_mult: int,
    sinkhorn_iters: int,
    hc_norm_eps: float,
    hc_eps: float,
    rms_norm_eps: float,
    post_mult: float,
) -> bool:
    return (
        isinstance(hc_mult, int)
        and not isinstance(hc_mult, bool)
        and isinstance(sinkhorn_iters, int)
        and not isinstance(sinkhorn_iters, bool)
        and hc_mult == _HC_MULT
        and 1 <= sinkhorn_iters <= _MAX_SINKHORN_ITERS
        and _is_valid_fp32_pos(hc_norm_eps)
        and _is_valid_fp32_pos(hc_eps)
        and _is_valid_fp32_pos(rms_norm_eps)
        and _is_valid_fp32_finite(post_mult)
    )


def _get_workspace(device: torch.device, *, capturing: bool | None = None) -> torch.Tensor | None:
    if device.type != "npu":
        return None
    is_cap = _is_capturing(device) if capturing is None else capturing
    if is_cap:
        with torch.inference_mode(False), torch.no_grad():
            return torch.empty(_WORKSPACE_FLOATS, dtype=torch.float32, device=device)
    key = _stream_key(device)
    ws = _WORKSPACES.get(key)
    if ws is not None:
        return ws
    with _CACHE_LOCK:
        ws = _WORKSPACES.get(key)
        if ws is None:
            with torch.inference_mode(False), torch.no_grad():
                ws = torch.empty(_WORKSPACE_FLOATS, dtype=torch.float32, device=device)
            _WORKSPACES[key] = ws
    return ws


def is_hc_fused_enabled() -> bool:
    return bool(getattr(ascend_envs, "VLLM_ASCEND_FUSED_HC_AIV", False))


def preload_hc_fused_a3(device: torch.device | int | str | None = None) -> bool:
    """Eagerly validate Atlas A3 hardware, register device binary, and warm workspace outside weights pool."""
    if not is_hc_fused_enabled() or torch.compiler.is_compiling():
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
    if dev_idx < 0 or _is_capturing(dev) or not _is_a3_device(dev_idx, capturing=False):
        return False
    ops = _get_registered_ops(capturing=False)
    if ops is None:
        return False
    _, _, op_blocks, op_ready = ops
    if not _ensure_device_ready(op_blocks, op_ready, dev_idx):
        return False
    return _get_workspace(dev, capturing=False) is not None


def _wait_or_clear_pending(
    owner: Any,
    cache_attr: str,
    entry: _CacheEntry,
    device: torch.device,
    *,
    sync: bool,
    capturing: bool,
) -> bool:
    pending = entry.pending
    if pending is None:
        return True
    writer_key, ready_evt = pending
    slots_name = _slots_attr(cache_attr)

    def _clear_if_current() -> None:
        with _CACHE_LOCK:
            old_slots: dict[torch.device, _CacheEntry] | None = getattr(owner, slots_name, None)
            if old_slots is not None and old_slots.get(entry.device) is entry:
                new_slots = dict(old_slots)
                new_slots[entry.device] = entry._replace(pending=None)
                setattr(owner, slots_name, new_slots)

    if not capturing and ready_evt.query():
        _clear_if_current()
        return True
    if sync and not capturing:
        ready_evt.synchronize()
        _clear_if_current()
        return True
    cur_key = _stream_key(device)
    if cur_key != writer_key:
        if capturing:
            return bool(ready_evt.query())
        torch.npu.current_stream(device).wait_event(ready_evt)
    return True


def _is_entry_clean_match(
    entry: _CacheEntry | None,
    hc_fn: torch.Tensor,
    cur_ver: int,
    cur_ptr: int,
) -> bool:
    return (
        entry is not None
        and not entry.dirty
        and entry.src_ref is not None
        and entry.src_ref() is hc_fn
        and entry.version == cur_ver
        and entry.data_ptr == cur_ptr
        and entry.stride == tuple(hc_fn.stride())
        and entry.storage_offset == int(hc_fn.storage_offset())
        and entry.device == hc_fn.device
        and entry.is_neg == bool(hc_fn.is_neg())
    )


def _get_cached_reordered_fn(
    owner: Any,
    cache_attr: str,
    hc_fn: torch.Tensor,
    *,
    sync: bool = False,
    force: bool = False,
    capturing: bool | None = None,
) -> torch.Tensor | None:
    if hc_fn.is_inference():
        return None
    cur_ver = hc_fn._version
    cur_ptr = hc_fn.data_ptr()
    is_cap = _is_capturing(hc_fn.device) if capturing is None else capturing

    entry: _CacheEntry | None = _get_slot(owner, cache_attr, hc_fn.device)
    if not force and _is_entry_clean_match(entry, hc_fn, cur_ver, cur_ptr):
        assert entry is not None
        if not _wait_or_clear_pending(owner, cache_attr, entry, hc_fn.device, sync=sync, capturing=is_cap):
            return None
        return entry.tensor

    if is_cap:
        return None

    with _CACHE_LOCK:
        entry = _get_slot(owner, cache_attr, hc_fn.device)
        if not force and _is_entry_clean_match(entry, hc_fn, cur_ver, cur_ptr):
            hit_entry = entry
            published = None
        else:
            hit_entry = None
            writer_stream = torch.npu.current_stream(hc_fn.device)
            writer_key = (int(writer_stream.device_index), int(writer_stream.stream_id))
            cached = entry.tensor if entry is not None else None
            can_inplace = (
                cached is not None
                and cached.device == hc_fn.device
                and cached.dtype == torch.float32
                and tuple(cached.shape) == (_CORE_NUM, _M_MIX, _K_PER_CORE)
                and not cached.is_inference()
                and _is_nd_format(cached)
            )
            if (entry is not None and entry.dirty) or can_inplace:
                torch.npu.synchronize(hc_fn.device)
            elif entry is not None and entry.pending is not None:
                prev_key, prev_evt = entry.pending
                if not prev_evt.query() and writer_key != prev_key:
                    writer_stream.wait_event(prev_evt)
            cur_stride = tuple(hc_fn.stride())
            cur_offset = int(hc_fn.storage_offset())
            cur_is_neg = bool(hc_fn.is_neg())
            cur_src_ref = _make_src_ref(hc_fn)
            if can_inplace or sync:
                if entry is not None and (not entry.dirty or entry.pending is not None):
                    _publish_slot_locked(owner, cache_attr, entry._replace(dirty=True, pending=None))
                with torch.inference_mode(False), torch.no_grad():
                    new_reord = reorder_hc_fn(hc_fn)
                    if can_inplace:
                        assert cached is not None
                        cached.copy_(new_reord)
                        reord = cached
                    else:
                        reord = new_reord
                writer_stream.synchronize()
                published = _CacheEntry(
                    tensor=reord,
                    version=cur_ver,
                    data_ptr=cur_ptr,
                    device=hc_fn.device,
                    pending=None,
                    dirty=False,
                    src_ref=cur_src_ref,
                    stride=cur_stride,
                    storage_offset=cur_offset,
                    is_neg=cur_is_neg,
                )
                _publish_slot_locked(owner, cache_attr, published)
            else:
                with torch.inference_mode(False), torch.no_grad():
                    reord = reorder_hc_fn(hc_fn)
                ready_evt = torch.npu.Event()
                ready_evt.record(writer_stream)
                published = _CacheEntry(
                    tensor=reord,
                    version=cur_ver,
                    data_ptr=cur_ptr,
                    device=hc_fn.device,
                    pending=(writer_key, ready_evt),
                    dirty=False,
                    src_ref=cur_src_ref,
                    stride=cur_stride,
                    storage_offset=cur_offset,
                    is_neg=cur_is_neg,
                )
                _publish_slot_locked(owner, cache_attr, published)

    if hit_entry is not None:
        if not _wait_or_clear_pending(owner, cache_attr, hit_entry, hc_fn.device, sync=sync, capturing=False):
            return None
        return hit_entry.tensor

    assert published is not None
    return published.tensor


def _is_valid_hc_fn(fn: Any, *, allow_lazy_view: bool = False) -> bool:
    if (
        fn is None
        or fn.is_inference()
        or fn.device.type != "npu"
        or fn.dtype != torch.float32
        or tuple(fn.shape) != (_M_MIX, _HC_MULT * _HIDDEN_D)
    ):
        return False
    return _is_row_major_format(fn) if allow_lazy_view else _is_nd_format(fn)


def mark_layers_hc_param_dirty(layers: Collection[Any], param_id: int) -> None:
    """Mark any existing reordered cache slot matching ``param_id`` as dirty before mutation."""
    for layer in layers:
        for attr_fn, cache_name in _LAYER_HC_PAIRS:
            fn = getattr(layer, attr_fn, None)
            if fn is not None and id(fn) == param_id:
                _mark_slots_dirty(layer, cache_name)


def _maybe_warm_cache_eager(
    owner: Any,
    cache_attr: str,
    hc_fn: torch.Tensor,
    known_not_capturing_device: torch.device | None = None,
) -> None:
    if _is_valid_hc_fn(hc_fn) and (
        hc_fn.device == known_not_capturing_device or not _is_capturing(hc_fn.device)
    ):
        dev_idx = hc_fn.device.index if hc_fn.device.index is not None else int(torch.npu.current_device())
        if not _is_a3_device(int(dev_idx), capturing=False):
            return
        ops = _get_registered_ops(capturing=False)
        if ops is not None:
            _, _, op_blocks, op_ready = ops
            if _ensure_device_ready(op_blocks, op_ready, int(dev_idx)):
                _get_cached_reordered_fn(owner, cache_attr, hc_fn, sync=True, capturing=False)


def prepare_layer_hc_fused_cache(
    layer: Any,
    *,
    force: bool = True,
    loaded_param_ids: Collection[int] | None = None,
    only_loaded: bool = False,
) -> bool:
    """Eagerly warm/refresh reordered hc_fn buffers during load_weights without allocating global workspaces.

    Global per-stream workspaces are allocated exclusively outside CaMemAllocator('weights')
    by ``preload_hc_fused_a3()`` or eager forward execution, preventing sleep(level=1) from
    unmapping shared workspaces.
    """
    enabled = bool(getattr(ascend_envs, "VLLM_ASCEND_FUSED_HC_AIV", False))
    if not enabled:
        first_exc: Exception | None = None
        for attr_fn, cache_name in _LAYER_HC_PAIRS:
            if not _has_slots(layer, cache_name):
                continue
            fn = getattr(layer, attr_fn, None)
            should_force = force if loaded_param_ids is None else (fn is not None and id(fn) in loaded_param_ids)
            if only_loaded and not should_force:
                continue
            try:
                if not _is_valid_hc_fn(fn, allow_lazy_view=True):
                    _mark_slots_dirty(layer, cache_name)
                    continue
                _mark_slots_dirty(layer, cache_name, skip_device=fn.device)
                entry = _get_slot(layer, cache_name, fn.device)
                if entry is None:
                    continue
                needs_refresh = should_force or not _is_entry_clean_match(
                    entry, fn, fn._version, fn.data_ptr()
                )
                if needs_refresh:
                    if _is_capturing(fn.device):
                        _mark_slots_dirty(layer, cache_name)
                    else:
                        _get_cached_reordered_fn(layer, cache_name, fn, sync=True, force=True, capturing=False)
                elif entry.pending is not None and not _is_capturing(fn.device):
                    _wait_or_clear_pending(layer, cache_name, entry, fn.device, sync=True, capturing=False)
            except Exception as exc:
                _mark_slots_dirty(layer, cache_name)
                if only_loaded:
                    if first_exc is None:
                        first_exc = exc
                else:
                    raise
        if first_exc is not None:
            raise first_exc
        return False

    if not getattr(layer, "mhc", False) or getattr(layer, "is_mtp_layer", False):
        return False
    if getattr(layer, "n", None) != _HC_MULT or getattr(layer, "hidden_size", None) != _HIDDEN_D:
        return False

    ok = True
    first_exc_on: Exception | None = None
    ops: tuple[Any, Any, Any, Any] | None = None
    for attr_fn, cache_name in _LAYER_HC_PAIRS:
        fn = getattr(layer, attr_fn, None)
        should_force = force if loaded_param_ids is None else (fn is not None and id(fn) in loaded_param_ids)
        if only_loaded and not should_force:
            continue
        try:
            if not _is_valid_hc_fn(fn, allow_lazy_view=True):
                _mark_slots_dirty(layer, cache_name)
                if not only_loaded:
                    ok = False
                continue
            _mark_slots_dirty(layer, cache_name, skip_device=fn.device)
            entry = _get_slot(layer, cache_name, fn.device)
            is_lazy = bool(fn.is_neg())
            if is_lazy:
                if entry is None:
                    if not only_loaded:
                        ok = False
                    continue
                if _is_capturing(fn.device):
                    _mark_slots_dirty(layer, cache_name)
                    ok = False
                    continue
                needs_refresh = should_force or not _is_entry_clean_match(
                    entry, fn, fn._version, fn.data_ptr()
                )
                if needs_refresh:
                    _get_cached_reordered_fn(layer, cache_name, fn, sync=True, force=True, capturing=False)
                elif entry.pending is not None:
                    _wait_or_clear_pending(layer, cache_name, entry, fn.device, sync=True, capturing=False)
                continue
            if _is_capturing(fn.device):
                if should_force and entry is not None:
                    _mark_slots_dirty(layer, cache_name)
                ok = False
                continue
            dev_idx = fn.device.index if fn.device.index is not None else int(torch.npu.current_device())
            if not _is_a3_device(int(dev_idx), capturing=False):
                if entry is not None and (
                    should_force or not _is_entry_clean_match(entry, fn, fn._version, fn.data_ptr())
                ):
                    _mark_slots_dirty(layer, cache_name)
                ok = False
                continue
            is_clean_warm = (
                loaded_param_ids is not None
                and not should_force
                and int(dev_idx) in _READY_DEVICES
                and _is_entry_clean_match(entry, fn, fn._version, fn.data_ptr())
            )
            if is_clean_warm:
                assert entry is not None
                _wait_or_clear_pending(layer, cache_name, entry, fn.device, sync=True, capturing=False)
                continue
            if ops is None:
                ops = _get_registered_ops(capturing=False)
            if ops is None or not _ensure_device_ready(ops[2], ops[3], int(dev_idx)):
                if entry is not None and (
                    should_force or not _is_entry_clean_match(entry, fn, fn._version, fn.data_ptr())
                ):
                    _mark_slots_dirty(layer, cache_name)
                ok = False
                continue
            if (
                _get_cached_reordered_fn(
                    layer,
                    cache_name,
                    fn,
                    sync=True,
                    force=should_force,
                    capturing=False,
                )
                is None
            ):
                ok = False
        except Exception as exc:
            _mark_slots_dirty(layer, cache_name)
            if only_loaded:
                if first_exc_on is None:
                    first_exc_on = exc
            else:
                raise
    if first_exc_on is not None:
        raise first_exc_on
    return ok


def try_fused_hc_post_pre_rmsnorm(
    owner: Any,
    cache_attr: str | None,
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_norm_eps: float,
    hc_eps: float,
    rms_norm_eps: float,
    post_mult: float,
):
    if not getattr(ascend_envs, "VLLM_ASCEND_FUSED_HC_AIV", False) or torch.compiler.is_compiling():
        return None
    if cache_attr is None or norm_weight is None:
        return None
    if not _valid_scalars(hc_mult, sinkhorn_iters, hc_norm_eps, hc_eps, rms_norm_eps, post_mult):
        return None
    if x.device.type != "npu" or x.dim() != 2 or residual.dim() != 3:
        return None
    s, d = x.shape
    if s > _MAX_S:
        cap_state = _probe_capturing(x.device)
        if cap_state is not False:
            if cap_state is True:
                _log_hc_capture_once("hc_post_pre", s, "miss_s_gt_max")
        else:
            _maybe_warm_cache_eager(owner, cache_attr, hc_fn, known_not_capturing_device=x.device)
        return None
    dev = x.device
    if (
        d != _HIDDEN_D
        or s < 1
        or tuple(residual.shape) != (s, _HC_MULT, _HIDDEN_D)
        or tuple(post.shape) not in ((s, _HC_MULT), (s, _HC_MULT, 1))
        or tuple(comb.shape) != (s, _HC_MULT, _HC_MULT)
        or tuple(hc_scale.shape) != (3,)
        or tuple(hc_base.shape) != (_M_MIX,)
        or tuple(norm_weight.shape) != (_HIDDEN_D,)
        or residual.device != dev
        or post.device != dev
        or comb.device != dev
        or hc_fn.device != dev
        or hc_scale.device != dev
        or hc_base.device != dev
        or norm_weight.device != dev
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or post.dtype != torch.float32
        or comb.dtype != torch.float32
        or hc_fn.dtype != torch.float32
        or hc_scale.dtype != torch.float32
        or hc_base.dtype != torch.float32
        or tuple(hc_fn.shape) != (_M_MIX, _HC_MULT * _HIDDEN_D)
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or not norm_weight.is_contiguous()
        or not _is_nd_format(x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight)
    ):
        return None
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    cap_state = _probe_capturing(dev)
    capturing = cap_state is not False
    observed_cap = cap_state is True
    if not _is_a3_device(int(dev_idx), capturing=capturing):
        return None
    ops = _get_registered_ops(capturing=capturing)
    if ops is None:
        return None
    op_post_pre, _, op_blocks, op_ready = ops
    if capturing:
        if int(dev_idx) not in _READY_DEVICES:
            if observed_cap:
                _log_hc_capture_once("hc_post_pre", s, "miss_device_not_ready")
            return None
    else:
        if not _ensure_device_ready(op_blocks, op_ready, int(dev_idx)):
            return None
    fn_reord = _get_cached_reordered_fn(owner, cache_attr, hc_fn, capturing=capturing)
    if fn_reord is None:
        if observed_cap:
            _log_hc_capture_once("hc_post_pre", s, "miss_reord_cache")
        return None
    ws = _get_workspace(dev, capturing=capturing)
    if ws is None:
        if observed_cap:
            _log_hc_capture_once("hc_post_pre", s, "miss_workspace")
        return None
    res_out, post_out, comb_out, layer_in = op_post_pre(
        x,
        residual,
        post.contiguous().view(s, _HC_MULT),
        comb.contiguous(),
        fn_reord,
        hc_scale.contiguous(),
        hc_base.contiguous(),
        norm_weight,
        ws,
        int(sinkhorn_iters),
        float(hc_norm_eps),
        float(hc_eps),
        float(rms_norm_eps),
        float(post_mult),
        0,
    )
    if res_out is None or post_out is None or comb_out is None or layer_in is None:
        if observed_cap:
            _log_hc_capture_once("hc_post_pre", s, "miss_cpp_reject")
        return None
    if observed_cap:
        _log_hc_capture_once("hc_post_pre", s, "hit")
    return res_out, post_out.unsqueeze(-1), comb_out, layer_in


def try_fused_hc_pre_rmsnorm(
    owner: Any,
    cache_attr: str | None,
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_norm_eps: float,
    hc_eps: float,
    rms_norm_eps: float,
    post_mult: float,
):
    if not getattr(ascend_envs, "VLLM_ASCEND_FUSED_HC_AIV", False) or torch.compiler.is_compiling():
        return None
    if cache_attr is None or norm_weight is None:
        return None
    if not _valid_scalars(hc_mult, sinkhorn_iters, hc_norm_eps, hc_eps, rms_norm_eps, post_mult):
        return None
    if x.device.type != "npu" or x.dim() != 3:
        return None
    s, n, d = x.shape
    if s > _MAX_S:
        cap_state = _probe_capturing(x.device)
        if cap_state is not False:
            if cap_state is True:
                _log_hc_capture_once("hc_pre", s, "miss_s_gt_max")
        else:
            _maybe_warm_cache_eager(owner, cache_attr, hc_fn, known_not_capturing_device=x.device)
        return None
    dev = x.device
    if (
        n != _HC_MULT
        or d != _HIDDEN_D
        or s < 1
        or tuple(hc_scale.shape) != (3,)
        or tuple(hc_base.shape) != (_M_MIX,)
        or tuple(norm_weight.shape) != (_HIDDEN_D,)
        or hc_fn.device != dev
        or hc_scale.device != dev
        or hc_base.device != dev
        or norm_weight.device != dev
        or x.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or hc_fn.dtype != torch.float32
        or hc_scale.dtype != torch.float32
        or hc_base.dtype != torch.float32
        or tuple(hc_fn.shape) != (_M_MIX, _HC_MULT * _HIDDEN_D)
        or not x.is_contiguous()
        or not norm_weight.is_contiguous()
        or not _is_nd_format(x, hc_fn, hc_scale, hc_base, norm_weight)
    ):
        return None
    dev_idx = dev.index if dev.index is not None else int(torch.npu.current_device())
    cap_state = _probe_capturing(dev)
    capturing = cap_state is not False
    observed_cap = cap_state is True
    if not _is_a3_device(int(dev_idx), capturing=capturing):
        return None
    ops = _get_registered_ops(capturing=capturing)
    if ops is None:
        return None
    _, op_pre, op_blocks, op_ready = ops
    if capturing:
        if int(dev_idx) not in _READY_DEVICES:
            if observed_cap:
                _log_hc_capture_once("hc_pre", s, "miss_device_not_ready")
            return None
    else:
        if not _ensure_device_ready(op_blocks, op_ready, int(dev_idx)):
            return None
    fn_reord = _get_cached_reordered_fn(owner, cache_attr, hc_fn, capturing=capturing)
    if fn_reord is None:
        if observed_cap:
            _log_hc_capture_once("hc_pre", s, "miss_reord_cache")
        return None
    ws = _get_workspace(dev, capturing=capturing)
    if ws is None:
        if observed_cap:
            _log_hc_capture_once("hc_pre", s, "miss_workspace")
        return None
    post_out, comb_out, layer_in = op_pre(
        x,
        fn_reord,
        hc_scale.contiguous(),
        hc_base.contiguous(),
        norm_weight,
        ws,
        int(sinkhorn_iters),
        float(hc_norm_eps),
        float(hc_eps),
        float(rms_norm_eps),
        float(post_mult),
        0,
    )
    if post_out is None or comb_out is None or layer_in is None:
        if observed_cap:
            _log_hc_capture_once("hc_pre", s, "miss_cpp_reject")
        return None
    if observed_cap:
        _log_hc_capture_once("hc_pre", s, "hit")
    return post_out.unsqueeze(-1), comb_out, layer_in
