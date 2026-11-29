# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the dedicated key-pool decode overlap side stream."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention import glm53_index_stream


def _make_fake_npu(*, current_device: int = 0, capturing_by_dev: dict[int, bool] | None = None, raise_capture=False):
    cap_map = capturing_by_dev or {}
    state = {"cur": current_device}
    created: list[int] = []

    @contextmanager
    def _device(idx: int):
        prev = state["cur"]
        state["cur"] = idx
        try:
            yield
        finally:
            state["cur"] = prev

    def _is_capturing() -> bool:
        if raise_capture:
            raise RuntimeError("capture probe failed")
        return bool(cap_map.get(state["cur"], False))

    class _FakeStream:
        def __init__(self, device: int):
            self.device = device
            created.append(device)

    fake_npu = SimpleNamespace(
        current_device=lambda: state["cur"],
        device=_device,
        is_current_stream_capturing=_is_capturing,
        Stream=_FakeStream,
    )
    return fake_npu, created


def test_index_stream_caches_per_device_and_rejects_cpu():
    fake_npu, created = _make_fake_npu(current_device=0)
    with patch.dict(glm53_index_stream._INDEX_STREAMS, {}, clear=True), patch.object(
        torch, "npu", fake_npu, create=True
    ), patch.object(glm53_index_stream, "_is_forward_context_capturing", return_value=False):
        assert glm53_index_stream.index_stream(torch.device("cpu")) is None
        s0 = glm53_index_stream.index_stream(0)
        s0_again = glm53_index_stream.index_stream(0)
        assert s0 is not None and s0 is s0_again
        assert created == [0]


def test_index_stream_refuses_cold_creation_during_target_device_capture():
    fake_npu, created = _make_fake_npu(current_device=0, capturing_by_dev={0: False, 1: True})
    with patch.dict(glm53_index_stream._INDEX_STREAMS, {}, clear=True), patch.object(
        torch, "npu", fake_npu, create=True
    ), patch.object(glm53_index_stream, "_is_forward_context_capturing", return_value=False):
        assert glm53_index_stream.index_stream(1) is None
        assert created == []


def test_is_capturing_fails_closed_on_probe_or_forward_context_error():
    fake_npu, _ = _make_fake_npu(current_device=0, raise_capture=True)
    with patch.object(torch, "npu", fake_npu, create=True):
        assert glm53_index_stream._is_capturing(0) is True

    fake_npu_ok, _ = _make_fake_npu(current_device=0, capturing_by_dev={0: False})
    with patch.object(torch, "npu", fake_npu_ok, create=True), patch(
        "vllm.forward_context.get_forward_context", side_effect=RuntimeError("unexpected")
    ):
        assert glm53_index_stream._is_capturing(0) is True

    with patch.object(torch, "npu", fake_npu_ok, create=True), patch(
        "vllm.forward_context.get_forward_context", side_effect=AssertionError("no forward context")
    ):
        assert glm53_index_stream._is_capturing(0) is False


def test_index_stream_returns_none_on_stream_resource_exhaustion():
    fake_npu, _ = _make_fake_npu(current_device=0)
    fake_npu.Stream = lambda device: (_ for _ in ()).throw(RuntimeError("out of NPU streams"))
    with patch.dict(glm53_index_stream._INDEX_STREAMS, {}, clear=True), patch.object(
        torch, "npu", fake_npu, create=True
    ), patch.object(glm53_index_stream, "_is_forward_context_capturing", return_value=False):
        assert glm53_index_stream.index_stream(0) is None
        assert glm53_index_stream.preload_index_stream(0) is False
