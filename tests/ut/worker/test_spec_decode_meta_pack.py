# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Unit tests for packed speculative decode host metadata transfers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


class _FakeCpuGpuBuffer:
    def __init__(self, size: int, dtype: torch.dtype, pin_memory: bool, device: torch.device):
        del pin_memory, device
        self.cpu = torch.zeros(size, dtype=dtype)
        self.gpu = torch.zeros(size, dtype=dtype)
        self.np = self.cpu.numpy()
        self.copy_calls: list[int] = []

    def copy_to_gpu(self, n: int) -> None:
        self.copy_calls.append(int(n))
        self.gpu[:n].copy_(self.cpu[:n])


def _make_fake_runner(*, use_async_scheduling: bool) -> SimpleNamespace:
    runner = SimpleNamespace()
    runner.use_async_scheduling = use_async_scheduling
    runner.device = torch.device("cpu")
    runner.pin_memory = False
    runner.max_num_reqs = 8
    runner.max_num_tokens = 32
    runner._spec_decode_meta_buf = None
    runner._arange_scratch = np.zeros(64, dtype=np.int32)
    runner.arange_np = np.arange(64, dtype=np.int64)
    runner.input_ids = SimpleNamespace(gpu=torch.arange(100, 164, dtype=torch.int32))
    runner.fallback_calls = 0

    def _get_cumsum_and_arange(arr: np.ndarray, scratch: np.ndarray, cumsum_dtype=np.int32):
        cumsum = np.cumsum(arr, dtype=cumsum_dtype)
        offset = 0
        for v in arr:
            scratch[offset : offset + int(v)] = np.arange(int(v), dtype=scratch.dtype)
            offset += int(v)
        return cumsum

    def _copy_fallback(cpu_metadata):
        runner.fallback_calls += 1
        return tuple(t.clone() for t in cpu_metadata)

    runner._get_cumsum_and_arange = _get_cumsum_and_arange
    runner._copy_spec_decode_metadata_to_device = _copy_fallback
    runner._get_spec_decode_meta_buf = lambda needed: NPUModelRunner._get_spec_decode_meta_buf(
        runner, needed
    )
    return runner


def test_spec_decode_meta_pack_requires_async_scheduling():
    runner = _make_fake_runner(use_async_scheduling=False)
    num_draft = np.array([2, 1], dtype=np.int32)
    cu_sched = np.array([3, 5], dtype=np.int32)

    with (
        patch("vllm_ascend.worker.model_runner_v1.is_direct_meta_aiv_enabled", return_value=True),
        patch("vllm_ascend.worker.model_runner_v1.CpuGpuBuffer", _FakeCpuGpuBuffer),
        patch.object(torch.Tensor, "pin_memory", lambda self: self),
    ):
        meta = NPUModelRunner._calc_spec_decode_metadata(runner, num_draft, cu_sched)

    assert runner.fallback_calls == 1
    assert runner._spec_decode_meta_buf is None
    assert meta.cu_num_draft_tokens.tolist() == [2, 3]
    assert meta.cu_num_sampled_tokens.tolist() == [3, 5]


def test_spec_decode_meta_pack_independent_of_direct_meta_flag():
    runner = _make_fake_runner(use_async_scheduling=True)
    num_draft = np.array([2, 1], dtype=np.int32)
    cu_sched = np.array([3, 5], dtype=np.int32)

    with (
        patch("vllm_ascend.worker.model_runner_v1.is_direct_meta_aiv_enabled", return_value=False),
        patch("vllm_ascend.worker.model_runner_v1.CpuGpuBuffer", _FakeCpuGpuBuffer),
        patch.object(torch.Tensor, "pin_memory", lambda self: self),
    ):
        meta = NPUModelRunner._calc_spec_decode_metadata(runner, num_draft, cu_sched)

    assert runner.fallback_calls == 0
    assert runner._spec_decode_meta_buf is not None
    assert len(runner._spec_decode_meta_buf.copy_calls) == 1
    assert meta.bonus_logits_indices.tolist() == [2, 4]


def test_spec_decode_meta_pack_oversized_step_falls_back_cleanly():
    runner = _make_fake_runner(use_async_scheduling=True)
    runner.max_num_reqs = 2
    runner.max_num_tokens = 4
    # First call initializes small persistent buffer (cap = 4*2 + 4*4 = 24 i32 slots).
    small_draft = np.array([1, 1], dtype=np.int32)
    small_sched = np.array([2, 4], dtype=np.int32)
    # Second call needs more i32 slots than cap -> must fall back cleanly without overwriting or raising.
    big_draft = np.array([3, 3, 3, 3], dtype=np.int32)
    big_sched = np.array([4, 8, 12, 16], dtype=np.int32)

    with (
        patch("vllm_ascend.worker.model_runner_v1.CpuGpuBuffer", _FakeCpuGpuBuffer),
        patch.object(torch.Tensor, "pin_memory", lambda self: self),
    ):
        meta_small = NPUModelRunner._calc_spec_decode_metadata(runner, small_draft, small_sched)
        meta_big = NPUModelRunner._calc_spec_decode_metadata(runner, big_draft, big_sched)

    assert runner.fallback_calls == 1
    assert meta_small.cu_num_draft_tokens.tolist() == [1, 2]
    assert meta_big.cu_num_draft_tokens.tolist() == [3, 6, 9, 12]


def test_spec_decode_meta_pack_single_copy_preserves_dtypes_and_values():
    runner_packed = _make_fake_runner(use_async_scheduling=True)
    runner_ref = _make_fake_runner(use_async_scheduling=False)
    num_draft = np.array([3, 0, 2, 1], dtype=np.int32)
    cu_sched = np.array([4, 10, 13, 15], dtype=np.int32)

    with (
        patch("vllm_ascend.worker.model_runner_v1.is_direct_meta_aiv_enabled", return_value=True),
        patch("vllm_ascend.worker.model_runner_v1.CpuGpuBuffer", _FakeCpuGpuBuffer),
        patch.object(torch.Tensor, "pin_memory", lambda self: self),
    ):
        packed = NPUModelRunner._calc_spec_decode_metadata(runner_packed, num_draft, cu_sched)
        ref = NPUModelRunner._calc_spec_decode_metadata(runner_ref, num_draft, cu_sched)

    assert runner_packed.fallback_calls == 0
    assert runner_packed._spec_decode_meta_buf is not None
    assert len(runner_packed._spec_decode_meta_buf.copy_calls) == 1

    for field in (
        "cu_num_draft_tokens",
        "cu_num_sampled_tokens",
        "logits_indices",
        "target_logits_indices",
        "bonus_logits_indices",
        "draft_token_ids",
    ):
        got = getattr(packed, field)
        exp = getattr(ref, field)
        assert got.dtype == exp.dtype, f"dtype mismatch for {field}: {got.dtype} vs {exp.dtype}"
        assert torch.equal(got, exp), f"value mismatch for {field}: {got} vs {exp}"


def test_spec_decode_meta_pack_int64_cu_sched_and_multi_step_reuse():
    runner_packed = _make_fake_runner(use_async_scheduling=True)
    runner_ref = _make_fake_runner(use_async_scheduling=False)
    steps = [
        (np.array([2, 1], dtype=np.int32), np.array([3, 5], dtype=np.int64)),
        (np.array([1, 3], dtype=np.int32), np.array([2, 6], dtype=np.int64)),
    ]

    with (
        patch("vllm_ascend.worker.model_runner_v1.CpuGpuBuffer", _FakeCpuGpuBuffer),
        patch.object(torch.Tensor, "pin_memory", lambda self: self),
    ):
        first_buf = None
        for step_idx, (num_draft, cu_sched) in enumerate(steps, start=1):
            packed = NPUModelRunner._calc_spec_decode_metadata(runner_packed, num_draft, cu_sched)
            ref = NPUModelRunner._calc_spec_decode_metadata(runner_ref, num_draft, cu_sched)
            if first_buf is None:
                first_buf = runner_packed._spec_decode_meta_buf
            assert runner_packed._spec_decode_meta_buf is first_buf
            assert len(first_buf.copy_calls) == step_idx
            for field in (
                "cu_num_draft_tokens",
                "cu_num_sampled_tokens",
                "logits_indices",
                "target_logits_indices",
                "bonus_logits_indices",
                "draft_token_ids",
            ):
                got = getattr(packed, field)
                exp = getattr(ref, field)
                assert got.dtype == exp.dtype
                assert torch.equal(got, exp)

    assert runner_packed.fallback_calls == 0


def test_spec_decode_meta_pack_unaligned_buffer_falls_back():
    class _UnalignedFakeCpuGpuBuffer(_FakeCpuGpuBuffer):
        def __init__(self, size: int, dtype: torch.dtype, pin_memory: bool, device: torch.device):
            super().__init__(size + 1, dtype, pin_memory, device)
            # Slice at +1 int32 element (+4 bytes) to force non-8B alignment.
            self.cpu = self.cpu[1:]
            self.gpu = self.gpu[1:]
            self.np = self.cpu.numpy()

    runner = _make_fake_runner(use_async_scheduling=True)
    num_draft = np.array([2, 1], dtype=np.int32)
    cu_sched = np.array([3, 5], dtype=np.int32)

    with (
        patch("vllm_ascend.worker.model_runner_v1.CpuGpuBuffer", _UnalignedFakeCpuGpuBuffer),
        patch.object(torch.Tensor, "pin_memory", lambda self: self),
    ):
        meta = NPUModelRunner._calc_spec_decode_metadata(runner, num_draft, cu_sched)

    assert runner.fallback_calls == 1
    assert runner._spec_decode_meta_buf is not None
    assert runner._spec_decode_meta_buf.copy_calls == []
    assert meta.cu_num_draft_tokens.tolist() == [2, 3]
    assert meta.bonus_logits_indices.tolist() == [2, 4]
