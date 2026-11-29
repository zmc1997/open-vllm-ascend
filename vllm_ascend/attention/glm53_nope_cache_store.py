# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Write A3 NoPE INT8 keys and their four FP32 scales directly into packed cache slots."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

_MAX_STORE_NOPE_ROWS = 1024
_NOPE_KEY_DIM = 512
_NOPE_SCALE_BYTES = 16
_NOPE_PACKED_DIM = _NOPE_KEY_DIM + _NOPE_SCALE_BYTES
_ROW_MAJOR_FORMATS = (0, 2)  # ACL_FORMAT_NCHW, ACL_FORMAT_ND


def _is_row_major_format(*tensors: torch.Tensor) -> bool:
    try:
        import torch_npu
    except ImportError:
        return True
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if not callable(get_fmt):
        return True
    for t in tensors:
        if int(get_fmt(t)) not in _ROW_MAJOR_FORMATS:
            return False
    return True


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


@triton.jit(do_not_specialize=["num_rows", "cache_rows"])
def _store_nope(keys, scales, slots, cache, num_rows, cache_rows):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    if (slot >= 0) & (slot < cache_rows):
        # Preserve scatter_nd_update last-write-wins order if duplicate valid slots appear
        # anywhere in (row, num_rows), avoiding concurrent write races with zero host sync.
        offs = tl.arange(0, 64)
        dup_count = tl.sum(tl.zeros((64,), dtype=tl.int32), axis=0)
        base = row + 1
        while base < num_rows:
            idx = base + offs
            later_mask = idx < num_rows
            later_slots = tl.load(slots + idx, mask=later_mask, other=-1).to(tl.int64)
            dup_count = dup_count + tl.sum(((later_slots == slot) & later_mask).to(tl.int32), axis=0)
            base += 64
        if dup_count == 0:
            word = tl.arange(0, 256)
            key_word = tl.load(keys + row * 128 + tl.minimum(word, 127))
            scale_word = tl.load(scales + row * 4 + tl.minimum(tl.maximum(word - 128, 0), 3))
            packed = tl.where(word < 128, key_word, scale_word)
            tl.store(cache + slot * 132 + word, packed, mask=word < 132)


def store_nope(
    keys: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> None:
    rows = int(keys.shape[0])
    assert 0 <= rows <= _MAX_STORE_NOPE_ROWS
    assert keys.shape == (rows, _NOPE_KEY_DIM) and scales.shape == (rows, _NOPE_SCALE_BYTES)
    assert cache.ndim == 2 and cache.shape[1] == _NOPE_PACKED_DIM
    assert slots.ndim == 1 and slots.numel() >= rows
    assert slots.dtype in (torch.int32, torch.int64)
    assert keys.dtype == scales.dtype == cache.dtype == torch.int8
    assert all(x.is_contiguous() for x in (keys, scales, cache, slots))
    assert all((x.data_ptr() & 3) == 0 and (x.storage_offset() & 3) == 0 for x in (keys, scales, cache))
    if rows:
        # Flatten contiguous byte buffers to 1D before int32 reinterpretation so single-row
        # tensors with non-4-divisible outer strides never fail PyTorch's dtype view check.
        dev = keys.device
        npu_mod = getattr(torch, "npu", None)
        if (
            dev.type == "npu"
            and dev.index is not None
            and npu_mod is not None
            and callable(getattr(npu_mod, "current_device", None))
            and int(npu_mod.current_device()) != int(dev.index)
        ):
            with npu_mod.device(dev.index):
                _store_nope[(rows,)](
                    keys.view(-1).view(torch.int32),
                    scales.view(-1).view(torch.int32),
                    slots,
                    cache.view(-1).view(torch.int32),
                    rows,
                    cache.shape[0],
                )
        else:
            _store_nope[(rows,)](
                keys.view(-1).view(torch.int32),
                scales.view(-1).view(torch.int32),
                slots,
                cache.view(-1).view(torch.int32),
                rows,
                cache.shape[0],
            )


def try_store_nope_packed_c8(
    k_nope: torch.Tensor,
    knope_scale: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_tensor: torch.Tensor,
) -> bool:
    """Fuse packed NoPE-512 C8 key+scale scatter on small decode batches; returns False to fall back."""
    if torch.compiler.is_compiling():
        return False
    if not (
        isinstance(k_nope, torch.Tensor)
        and isinstance(knope_scale, torch.Tensor)
        and isinstance(slot_mapping, torch.Tensor)
        and isinstance(cache_tensor, torch.Tensor)
    ):
        return False
    dev = k_nope.device
    if (
        dev.type != "npu"
        or knope_scale.device != dev
        or slot_mapping.device != dev
        or cache_tensor.device != dev
    ):
        return False
    if not (
        k_nope.ndim >= 1
        and knope_scale.ndim >= 1
        and cache_tensor.ndim >= 1
        and k_nope.dtype == knope_scale.dtype == cache_tensor.dtype == torch.int8
        and k_nope.shape[-1] == _NOPE_KEY_DIM
        and knope_scale.shape[-1] == _NOPE_SCALE_BYTES
        and cache_tensor.numel() > 0
        and (cache_tensor.numel() % _NOPE_PACKED_DIM) == 0
        and slot_mapping.ndim == 1
        and slot_mapping.dtype in (torch.int32, torch.int64)
        and k_nope.is_contiguous()
        and knope_scale.is_contiguous()
        and cache_tensor.is_contiguous()
        and slot_mapping.is_contiguous()
    ):
        return False
    if any(t.is_neg() or t.is_conj() for t in (k_nope, knope_scale, slot_mapping, cache_tensor)):
        return False
    if not _is_row_major_format(k_nope, knope_scale, slot_mapping, cache_tensor):
        return False
    if any((t.data_ptr() & 3) != 0 or (t.storage_offset() & 3) != 0 for t in (k_nope, knope_scale, cache_tensor)):
        return False
    rows = int(k_nope.numel() // _NOPE_KEY_DIM)
    if not (
        0 < rows <= _MAX_STORE_NOPE_ROWS
        and int(knope_scale.numel() // _NOPE_SCALE_BYTES) == rows
        and slot_mapping.numel() >= rows
    ):
        return False
    keys = k_nope.view(-1).view(rows, _NOPE_KEY_DIM)
    scales = knope_scale.view(-1).view(rows, _NOPE_SCALE_BYTES)
    cache_2d = cache_tensor.view(-1).view(-1, _NOPE_PACKED_DIM)
    if any(_tensors_overlap_bytes(cache_2d, src) for src in (keys, scales, slot_mapping)):
        return False
    store_nope(keys, scales, slot_mapping, cache_2d)
    return True
