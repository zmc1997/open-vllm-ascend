# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from collections.abc import Collection

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available


def _probe_forward_context_capturing() -> bool | None:
    try:
        if is_forward_context_available():
            fc = get_forward_context()
            return bool(getattr(fc, "capturing", False))
        return False
    except (AssertionError, ImportError):
        return False
    except Exception:
        return None


def probe_stream_capture(
    device: torch.device | None,
    ready_devices: Collection[int],
    *,
    confirm_stream_on_context_error: bool = False,
) -> bool | None:
    """Return True if capturing, False if not capturing, or None if unknown."""
    if device is not None and device.type != "npu":
        return False
    fc_cap = _probe_forward_context_capturing()
    if fc_cap is True or (fc_cap is None and not confirm_stream_on_context_error):
        return fc_cap
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return fc_cap
    dev_idx = device.index if device is not None else None
    if dev_idx is None or dev_idx not in ready_devices:
        is_init = getattr(npu_mod, "is_initialized", None)
        if callable(is_init):
            try:
                if not is_init():
                    return fc_cap
            except Exception:
                return None
    cap_fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return fc_cap
    try:
        if device is not None:
            cur_dev = int(npu_mod.current_device())
            if dev_idx is not None and dev_idx != cur_dev:
                with npu_mod.device(dev_idx):
                    return True if cap_fn() else fc_cap
        return True if cap_fn() else fc_cap
    except Exception:
        return None
