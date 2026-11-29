# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the packed NoPE-512 C8 KV cache store helper."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention import glm53_nope_cache_store as mod


def test_try_store_nope_packed_c8_rejects_cpu_oversized_and_overlapping_inputs():
    keys = torch.zeros((4, 512), dtype=torch.int8)
    scales = torch.zeros((4, 16), dtype=torch.int8)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    cache = torch.zeros((8, 528), dtype=torch.int8)

    # Rejects CPU tensors
    assert mod.try_store_nope_packed_c8(keys, scales, slots, cache) is False

    fake_dev = SimpleNamespace(type="npu", index=0)
    called = []
    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(mod, "store_nope", side_effect=lambda *a: called.append(a)),
    ):
        assert mod.try_store_nope_packed_c8(keys, scales, slots, cache) is True
        assert len(called) == 1

        # Accepts rows up to _MAX_STORE_NOPE_ROWS (1024) and rejects rows > 1024
        for ok_rows in (33, 128, 1024):
            ok_keys = torch.zeros((ok_rows, 512), dtype=torch.int8)
            ok_scales = torch.zeros((ok_rows, 16), dtype=torch.int8)
            ok_slots = torch.arange(ok_rows, dtype=torch.int32)
            assert mod.try_store_nope_packed_c8(ok_keys, ok_scales, ok_slots, cache) is True
        assert len(called) == 4

        big_keys = torch.zeros((1025, 512), dtype=torch.int8)
        big_scales = torch.zeros((1025, 16), dtype=torch.int8)
        big_slots = torch.arange(1025, dtype=torch.int32)
        assert mod.try_store_nope_packed_c8(big_keys, big_scales, big_slots, cache) is False

        # Rejects cache aliasing keys
        aliased_keys = cache.view(-1)[: 4 * 512].view(4, 512)
        assert mod.try_store_nope_packed_c8(aliased_keys, scales, slots, cache) is False

        # Rejects unaligned storage_offset
        unaligned_keys = torch.zeros((4 * 512 + 4,), dtype=torch.int8)[1 : 1 + 4 * 512].view(4, 512)
        assert mod.try_store_nope_packed_c8(unaligned_keys, scales, slots, cache) is False

        # Rejects 0-D scalar tensors without throwing IndexError
        scalar = torch.tensor(0, dtype=torch.int8)
        assert mod.try_store_nope_packed_c8(scalar, scales, slots, cache) is False
        assert mod.try_store_nope_packed_c8(keys, scalar, slots, cache) is False
        assert mod.try_store_nope_packed_c8(keys, scales, slots, scalar) is False


def test_store_nope_handles_single_row_non4_outer_stride_without_view_error():
    # Single-row tensor with outer stride 513 is contiguous in PyTorch, yet keys.view(int32)
    # directly would raise RuntimeError unless flattened to 1D first.
    raw = torch.zeros((1024,), dtype=torch.int8)
    off = (4 - (raw.data_ptr() & 3)) & 3
    keys = torch.as_strided(raw[off:], size=(1, 512), stride=(513, 1))
    assert keys.is_contiguous()
    scales_raw = torch.zeros((64,), dtype=torch.int8)
    s_off = (4 - (scales_raw.data_ptr() & 3)) & 3
    scales = torch.as_strided(scales_raw[s_off:], size=(1, 16), stride=(17, 1))
    assert scales.is_contiguous()
    cache = torch.zeros((4, 528), dtype=torch.int8)
    slots = torch.tensor([2], dtype=torch.int32)

    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args):
                launched.append((grid, args))

            return _launch

    fake_dev = SimpleNamespace(type="npu", index=0)
    with (
        patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        patch.object(torch.npu, "current_device", return_value=0),
        patch.object(mod, "_store_nope", _FakeKernel()),
    ):
        # Exercise direct store_nope() with the raw as_strided tensors (outer stride 513 / 17)
        # as well as the try_store_nope_packed_c8() wrapper.
        mod.store_nope(keys, scales, slots, cache)
        assert mod.try_store_nope_packed_c8(keys, scales, slots, cache) is True
    assert len(launched) == 2
    for grid, args in launched:
        assert grid == (1,)
        assert args[0].dtype == torch.int32 and args[0].shape == (128,)
        assert args[1].dtype == torch.int32 and args[1].shape == (4,)
        assert args[3].dtype == torch.int32 and args[3].shape == (4 * 132,)
        assert args[4] == 1 and args[5] == 4


def test_store_nope_kernel_does_not_specialize_on_runtime_row_counts():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_store_nope"
    )
    arg_by_name = {a.arg: a for a in fn_node.args.args}
    for name in ("num_rows", "cache_rows"):
        assert name in arg_by_name
        ann = arg_by_name[name].annotation
        assert ann is None or "constexpr" not in ast.unparse(ann)

    jit_dec = next(
        (
            d
            for d in fn_node.decorator_list
            if isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and isinstance(d.func.value, ast.Name)
            and d.func.value.id == "triton"
            and d.func.attr == "jit"
        ),
        None,
    )
    assert jit_dec is not None, "_store_nope must use @triton.jit(do_not_specialize=...)"
    dns_kw = next((kw for kw in jit_dec.keywords if kw.arg == "do_not_specialize"), None)
    assert dns_kw is not None
    dns_vals = set(ast.literal_eval(dns_kw.value))
    assert {"num_rows", "cache_rows"}.issubset(dns_vals)

    # When real Triton runtime is loaded (not vLLM's placeholder), require live runtime attributes.
    from vllm.triton_utils import HAS_TRITON

    if HAS_TRITON:
        assert hasattr(mod._store_nope, "do_not_specialize"), "real Triton JITFunction must expose do_not_specialize"
        assert hasattr(mod._store_nope, "constexprs"), "real Triton JITFunction must expose constexprs"
        params = [a.arg for a in fn_node.args.args]
        constexpr_indices = set(mod._store_nope.constexprs)
        rt_dns = set(mod._store_nope.do_not_specialize)
        for name in ("num_rows", "cache_rows"):
            idx = params.index(name)
            assert idx not in constexpr_indices
            assert name in rt_dns or idx in rt_dns


def test_store_nope_device_reuses_single_compiled_variant_across_row_counts():
    import pytest

    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")

    dev = torch.device("npu:0")
    torch.manual_seed(11)

    def _variant_count() -> int:
        dev_caches = getattr(mod._store_nope, "device_caches", None)
        if isinstance(dev_caches, dict):
            total = 0
            for entry in dev_caches.values():
                if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], dict):
                    total += len(entry[0])
                elif isinstance(entry, dict):
                    total += len(entry)
            return total
        cache_map = getattr(mod._store_nope, "cache", None)
        if isinstance(cache_map, dict):
            return sum(len(v) if isinstance(v, dict) else 1 for v in cache_map.values())
        return 0

    dev_caches = getattr(mod._store_nope, "device_caches", None)
    if isinstance(dev_caches, dict):
        dev_caches.clear()
    cache_map = getattr(mod._store_nope, "cache", None)
    if isinstance(cache_map, dict):
        cache_map.clear()
    assert _variant_count() == 0

    # Warm up once on (rows=4, cache_rows=64); assert exactly 1 compiled variant exists.
    k4 = torch.randint(-120, 120, (4, 512), dtype=torch.int8, device=dev)
    s4 = torch.randint(-120, 120, (4, 16), dtype=torch.int8, device=dev)
    sl4 = torch.tensor([2, 5, 2, 7], dtype=torch.int32, device=dev)
    c64 = torch.zeros((64, 528), dtype=torch.int8, device=dev)
    assert mod.try_store_nope_packed_c8(k4, s4, sl4, c64) is True
    torch.npu.synchronize()
    assert _variant_count() == 1

    # Sweep rows across both <=64 and >64 chunk boundaries (up to 1024) at BOTH cache heights;
    # Triton must reuse the single compiled variant with zero extra compilations.
    for cache_rows in (64, 128):
        cache = torch.zeros((cache_rows, 528), dtype=torch.int8, device=dev)
        for rows in (1, 2, 3, 4, 8, 16, 24, 32, 64, 65, 128, 256, 1024):
            kr = torch.randint(-120, 120, (rows, 512), dtype=torch.int8, device=dev)
            sr = torch.randint(-120, 120, (rows, 16), dtype=torch.int8, device=dev)
            sl_vals = [i % max(1, min(cache_rows, rows // 2)) for i in range(rows)]
            slr = torch.tensor(sl_vals, dtype=torch.int32, device=dev)
            cache.zero_()
            assert mod.try_store_nope_packed_c8(kr, sr, slr, cache) is True
            torch.npu.synchronize()
            ref = torch.zeros((cache_rows, 528), dtype=torch.int8)
            for i, sl in enumerate(sl_vals):
                ref[sl, :512] = kr[i].cpu()
                ref[sl, 512:] = sr[i].cpu()
            assert torch.equal(cache.cpu(), ref)

    assert _variant_count() == 1


def test_sfa_store_parallel_kv_gates_packed_c8_writer_on_sfa_nope512_switch():
    from vllm_ascend.attention import sfa_nope512_a3, sfa_v1
    from vllm_ascend.device.hardware import AscendDeviceType

    impl = sfa_v1.AscendSFAImpl.__new__(sfa_v1.AscendSFAImpl)
    impl.qk_rope_head_dim = 0
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_packed_kv_head_dim = 528

    k_pe = torch.zeros((4, 1, 0), dtype=torch.int8)
    k_nope = torch.zeros((4, 1, 512), dtype=torch.int8)
    knope_scale = torch.zeros((4, 1, 16), dtype=torch.int8)
    slot_mapping = torch.arange(4, dtype=torch.int32)
    kv_cache = (torch.zeros((8, 528), dtype=torch.int8),)
    attn_meta = SimpleNamespace(slot_mapping=slot_mapping)

    called = []
    stock_called = []
    fake_dev = SimpleNamespace(type="npu", index=0)

    # 1) Switch off: writer stays disabled and stock scatter runs even on A3.
    with (
        patch.object(sfa_v1.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", False),
        patch.object(sfa_nope512_a3, "is_sfa_nope512_a3_device", return_value=True),
        patch.object(mod, "try_store_nope_packed_c8", side_effect=lambda *a: called.append(a) or True),
        patch.object(
            sfa_v1.DeviceOperator,
            "scatter_cache",
            side_effect=lambda *a, **kw: stock_called.append(a),
        ),
    ):
        impl._store_parallel_kv(
            k_pe, k_nope, knope_scale, None, [], kv_cache, slot_mapping, attn_meta, False
        )
    assert len(called) == 0, "try_store_nope_packed_c8 must stay disabled when VLLM_ASCEND_SFA_NOPE512=0"
    assert len(stock_called) == 1

    # 2) Switch on + non-A3 NPU: capture-safe A3 guard rejects writer and falls back to stock scatter.
    saved_cache = dict(sfa_nope512_a3._DEV_INFO_CACHE)
    try:
        sfa_nope512_a3._DEV_INFO_CACHE.clear()
        with (
            patch.object(sfa_v1.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", True),
            patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
            patch.object(sfa_nope512_a3, "_is_capturing", return_value=False),
            patch.object(sfa_nope512_a3, "get_ascend_device_type", return_value=AscendDeviceType.A2),
            patch.object(mod, "try_store_nope_packed_c8", side_effect=lambda *a: called.append(a) or True),
            patch.object(
                sfa_v1.DeviceOperator,
                "scatter_cache",
                side_effect=lambda *a, **kw: stock_called.append(a),
            ),
        ):
            impl._store_parallel_kv(
                k_pe, k_nope, knope_scale, None, [], kv_cache, slot_mapping, attn_meta, False
            )
    finally:
        sfa_nope512_a3._DEV_INFO_CACHE.clear()
        sfa_nope512_a3._DEV_INFO_CACHE.update(saved_cache)
    assert len(called) == 0, "try_store_nope_packed_c8 must fall back to stock scatter on non-A3 NPU"
    assert len(stock_called) == 2

    # 3) Switch on + cached A3 hardware: writer dispatches cleanly and skips stock scatter.
    saved_cache = dict(sfa_nope512_a3._DEV_INFO_CACHE)
    try:
        sfa_nope512_a3._DEV_INFO_CACHE[0] = (True, 20, 40)
        with (
            patch.object(sfa_v1.ascend_envs, "VLLM_ASCEND_SFA_NOPE512", True),
            patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
            patch.object(mod, "try_store_nope_packed_c8", side_effect=lambda *a: called.append(a) or True),
            patch.object(
                sfa_v1.DeviceOperator,
                "scatter_cache",
                side_effect=lambda *a, **kw: stock_called.append(a),
            ),
        ):
            impl._store_parallel_kv(
                k_pe, k_nope, knope_scale, None, [], kv_cache, slot_mapping, attn_meta, False
            )
    finally:
        sfa_nope512_a3._DEV_INFO_CACHE.clear()
        sfa_nope512_a3._DEV_INFO_CACHE.update(saved_cache)
    assert len(called) == 1, "try_store_nope_packed_c8 should dispatch when VLLM_ASCEND_SFA_NOPE512=1 on A3"
    assert len(stock_called) == 2, "stock scatter_cache must be skipped once try_store_nope_packed_c8 succeeds"
