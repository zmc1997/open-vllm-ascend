# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Dedicated per-device NPU side stream for overlapping key-pool indexer execution."""

from __future__ import annotations

import logging
import threading

import torch

logger = logging.getLogger(__name__)

_STREAM_LOCK = threading.Lock()
_INDEX_STREAMS: dict[int, torch.npu.Stream] = {}


def _resolve_npu_device_index(device: torch.device | int | str | None) -> int | None:
    try:
        if device is None:
            dev_idx = int(torch.npu.current_device())
        elif isinstance(device, int) and not isinstance(device, bool):
            dev_idx = int(device)
        elif isinstance(device, (torch.device, str)):
            parsed = torch.device(device) if isinstance(device, str) else device
            if parsed.type != "npu":
                return None
            dev_idx = parsed.index if parsed.index is not None else int(torch.npu.current_device())
        else:
            return None
    except Exception:
        return None
    return dev_idx if dev_idx >= 0 else None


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


def _is_capturing(dev_idx: int) -> bool:
    try:
        cur_dev = int(torch.npu.current_device())
        if dev_idx != cur_dev:
            with torch.npu.device(dev_idx):
                if bool(torch.npu.is_current_stream_capturing()):
                    return True
        elif bool(torch.npu.is_current_stream_capturing()):
            return True
    except Exception:
        return True
    return _is_forward_context_capturing()


def index_stream(
    device: torch.device | int | str | None,
    *,
    allow_create: bool = True,
) -> torch.npu.Stream | None:
    """Return the cached per-device key-pool side stream, or None on cold capture."""
    if torch.compiler.is_compiling():
        return None
    dev_idx = _resolve_npu_device_index(device)
    if dev_idx is None:
        return None
    stream = _INDEX_STREAMS.get(dev_idx)
    if stream is not None:
        return stream
    if not allow_create or _is_capturing(dev_idx):
        return None
    with _STREAM_LOCK:
        stream = _INDEX_STREAMS.get(dev_idx)
        if stream is not None:
            return stream
        if _is_capturing(dev_idx):
            return None
        logger.info("Creating decode key-pool side stream on NPU %d", dev_idx)
        try:
            stream = torch.npu.Stream(device=dev_idx)
        except RuntimeError as exc:
            logger.warning(
                "Failed to allocate decode key-pool side stream on NPU %d (%s); falling back to main stream.",
                dev_idx,
                exc,
            )
            return None
        _INDEX_STREAMS[dev_idx] = stream
        return stream


def preload_index_stream(device: torch.device | int | str | None = None) -> bool:
    """Eagerly create the key-pool side stream outside static graph capture."""
    return index_stream(device, allow_create=True) is not None
