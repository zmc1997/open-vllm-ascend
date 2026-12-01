# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU-only unit tests for the Atlas A3 fused hyper-connection bridge, OFF-path isolation, and lifecycle."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from vllm_ascend import envs as ascend_envs
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm5next.ops import hc_fused_a3

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _reset_caches() -> None:
    hc_fused_a3._READY_DEVICES.clear()
    hc_fused_a3._DEVICE_LAUNCH_BLOCKS.clear()
    hc_fused_a3._IS_A3_CACHE.clear()
    hc_fused_a3._WORKSPACES.clear()
    hc_fused_a3._HC_CAPTURE_LOGGED.clear()


def test_env_flag_default_off_and_strict_binary(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_FUSED_HC_AIV", raising=False)
    assert ascend_envs.VLLM_ASCEND_FUSED_HC_AIV is False
    assert hc_fused_a3.is_hc_fused_enabled() is False

    monkeypatch.setenv("VLLM_ASCEND_FUSED_HC_AIV", "1")
    assert ascend_envs.VLLM_ASCEND_FUSED_HC_AIV is True
    assert hc_fused_a3.is_hc_fused_enabled() is True

    monkeypatch.setenv("VLLM_ASCEND_FUSED_HC_AIV", "0")
    assert ascend_envs.VLLM_ASCEND_FUSED_HC_AIV is False

    monkeypatch.setenv("VLLM_ASCEND_FUSED_HC_AIV", "true")
    with pytest.raises(ValueError, match="VLLM_ASCEND_FUSED_HC_AIV"):
        _ = ascend_envs.VLLM_ASCEND_FUSED_HC_AIV


def test_no_eager_top_level_import_in_model_and_worker():
    """When VLLM_ASCEND_FUSED_HC_AIV is OFF, model.py and worker.py must not eagerly import hc_fused_a3."""
    for rel in (
        "vllm_ascend/models/glm5next/model.py",
        "vllm_ascend/worker/worker.py",
    ):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "hc_fused_a3" not in alias.name, f"Eager import in {rel}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "hc_fused_a3" not in mod, f"Eager from-import in {rel}: {mod}"


def test_per_device_launch_block_selection():
    _reset_caches()
    try:
        get_properties = MagicMock(side_effect=lambda idx: {"num_vectorcore": (48, 32, 31)[idx]})
        with patch.object(hc_fused_a3, "triton") as triton:
            triton.runtime.driver.active.utils.get_device_properties = get_properties
            assert hc_fused_a3._get_launch_blocks(1, capturing=True) == 0
            assert 1 not in hc_fused_a3._DEVICE_LAUNCH_BLOCKS
            get_properties.assert_not_called()

            assert hc_fused_a3._get_launch_blocks(0, capturing=False) == 40
            assert hc_fused_a3._get_launch_blocks(1, capturing=False) == 32
            assert hc_fused_a3._get_launch_blocks(2, capturing=False) == 0
            assert hc_fused_a3._get_launch_blocks(1, capturing=True) == 32
            assert hc_fused_a3._get_launch_blocks(0, capturing=True) == 40
            assert get_properties.call_args_list == [call(0), call(1), call(2)]

            get_properties.side_effect = RuntimeError("AIV core count unavailable")
            with pytest.raises(RuntimeError, match="AIV core count unavailable"):
                hc_fused_a3._probe_aiv_core_count(3)
            assert hc_fused_a3._get_launch_blocks(3, capturing=False) == 0
            assert 3 not in hc_fused_a3._DEVICE_LAUNCH_BLOCKS
    finally:
        _reset_caches()


def test_runtime_a3_detection_uses_device_type_from_runtime_soc():
    _reset_caches()
    try:
        fake_npu = SimpleNamespace(npu=SimpleNamespace(get_soc_version=MagicMock(return_value=251)))
        with (
            patch.object(hc_fused_a3, "torch_npu", fake_npu),
            patch.object(
                hc_fused_a3,
                "device_type_from_runtime_soc",
                return_value=AscendDeviceType.A3,
            ) as mock_detect,
        ):
            # Capture on uncached device fails closed without querying runtime SoC.
            assert hc_fused_a3._is_a3_device(0, capturing=True) is False
            mock_detect.assert_not_called()

            # Eager check resolves and caches True.
            assert hc_fused_a3._is_a3_device(0, capturing=False) is True
            assert hc_fused_a3._is_a3_device(0, capturing=True) is True
            mock_detect.assert_called_once_with(251)

        # Non-A3 device caches False.
        fake_npu_a2 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=MagicMock(return_value=220)))
        with (
            patch.object(hc_fused_a3, "torch_npu", fake_npu_a2),
            patch.object(
                hc_fused_a3,
                "device_type_from_runtime_soc",
                return_value=AscendDeviceType.A2,
            ),
        ):
            assert hc_fused_a3._is_a3_device(1, capturing=False) is False
            assert hc_fused_a3._IS_A3_CACHE[1] is False

        # RuntimeError from device_type_from_runtime_soc maps cleanly to False.
        with (
            patch.object(hc_fused_a3, "torch_npu", fake_npu_a2),
            patch.object(
                hc_fused_a3,
                "device_type_from_runtime_soc",
                side_effect=RuntimeError("unknown soc"),
            ),
        ):
            assert hc_fused_a3._is_a3_device(2, capturing=False) is False
            assert hc_fused_a3._IS_A3_CACHE[2] is False
    finally:
        _reset_caches()


def test_reorder_hc_fn_layout_exactness():
    src = torch.arange(24 * 16384, dtype=torch.float32).view(24, 16384)
    reord = hc_fused_a3.reorder_hc_fn(src)
    assert tuple(reord.shape) == (32, 24, 512)
    assert reord.dtype == torch.float32
    assert reord.is_contiguous()
    # Core c owns [24, 4, 128] slice at d = [c*128 : (c+1)*128] across all 4 streams.
    expected = src.view(24, 4, 32, 128).permute(2, 0, 1, 3).contiguous().view(32, 24, 512)
    assert torch.equal(reord, expected)

    # Negative view must be materialized cleanly.
    reord_neg = hc_fused_a3.reorder_hc_fn(-src)
    assert not reord_neg.is_neg()
    assert torch.equal(reord_neg, -expected)


def test_publish_slot_registers_non_persistent_buffer_on_module():
    mod = torch.nn.Module()
    t = torch.zeros((32, 24, 512), dtype=torch.float32)
    entry = hc_fused_a3._CacheEntry(
        tensor=t,
        version=1,
        data_ptr=t.data_ptr(),
        device=t.device,
        pending=None,
        dirty=False,
    )
    hc_fused_a3._publish_slot_locked(mod, "_hc_attn_fn_reord", entry)

    buffers = dict(mod.named_buffers())
    assert "_hc_attn_fn_reord" in buffers
    assert buffers["_hc_attn_fn_reord"] is t
    # Non-persistent so checkpoint state_dict stays clean.
    assert "_hc_attn_fn_reord" not in mod.state_dict()


def test_mark_layers_hc_param_dirty_only_marks_matching_param():
    layer = torch.nn.Module()
    layer.hc_attn_fn = torch.nn.Parameter(torch.zeros((24, 16384), dtype=torch.float32), requires_grad=False)
    layer.hc_ffn_fn = torch.nn.Parameter(torch.zeros((24, 16384), dtype=torch.float32), requires_grad=False)
    t_attn = torch.zeros((32, 24, 512), dtype=torch.float32)
    t_ffn = torch.zeros((32, 24, 512), dtype=torch.float32)
    hc_fused_a3._publish_slot_locked(
        layer,
        "_hc_attn_fn_reord",
        hc_fused_a3._CacheEntry(t_attn, 0, t_attn.data_ptr(), t_attn.device, None, dirty=False),
    )
    hc_fused_a3._publish_slot_locked(
        layer,
        "_hc_ffn_fn_reord",
        hc_fused_a3._CacheEntry(t_ffn, 0, t_ffn.data_ptr(), t_ffn.device, None, dirty=False),
    )

    hc_fused_a3.mark_layers_hc_param_dirty([layer], id(layer.hc_attn_fn))
    assert hc_fused_a3._get_slot(layer, "_hc_attn_fn_reord", t_attn.device).dirty is True
    assert hc_fused_a3._get_slot(layer, "_hc_ffn_fn_reord", t_ffn.device).dirty is False


def test_prepare_layer_hc_fused_cache_never_allocates_global_workspace_and_checks_a3_first():
    layer = torch.nn.Module()
    layer.mhc = True
    layer.is_mtp_layer = False
    layer.n = 4
    layer.hidden_size = 4096
    layer.hc_attn_fn = torch.nn.Parameter(torch.zeros((24, 16384), dtype=torch.float32), requires_grad=False)
    layer.hc_ffn_fn = None

    ws_mock = MagicMock()
    ops_mock = MagicMock()
    # Non-A3 check must reject before calling _get_registered_ops or _get_workspace.
    with (
        patch.object(hc_fused_a3, "_is_valid_hc_fn", side_effect=lambda t, **kw: t is not None),
        patch.object(hc_fused_a3, "_is_capturing", return_value=False),
        patch.object(hc_fused_a3, "_is_a3_device", return_value=False),
        patch.object(hc_fused_a3, "_get_registered_ops", ops_mock),
        patch.object(hc_fused_a3, "_get_workspace", ws_mock),
        patch.object(torch, "npu", MagicMock(current_device=lambda: 0), create=True),
    ):
        assert hc_fused_a3.prepare_layer_hc_fused_cache(layer) is False
        ops_mock.assert_not_called()
        ws_mock.assert_not_called()

    # Even on A3, prepare_layer_hc_fused_cache must NEVER allocate _WORKSPACES during load_weights.
    fake_ops = (MagicMock(), MagicMock(), MagicMock())
    with (
        patch.object(hc_fused_a3, "_is_valid_hc_fn", side_effect=lambda t, **kw: t is not None),
        patch.object(hc_fused_a3, "_is_capturing", return_value=False),
        patch.object(hc_fused_a3, "_is_a3_device", return_value=True),
        patch.object(hc_fused_a3, "_get_launch_blocks", return_value=40),
        patch.object(hc_fused_a3, "_get_registered_ops", return_value=fake_ops),
        patch.object(hc_fused_a3, "_ensure_device_ready", return_value=True),
        patch.object(hc_fused_a3, "_get_cached_reordered_fn", return_value=torch.empty(1)),
        patch.object(hc_fused_a3, "_get_workspace", ws_mock),
        patch.object(torch, "npu", MagicMock(current_device=lambda: 0), create=True),
    ):
        hc_fused_a3.prepare_layer_hc_fused_cache(layer)
        ws_mock.assert_not_called()


def test_ensure_device_ready_and_preload_guards():
    _reset_caches()
    try:
        # _ensure_device_ready catches RuntimeError and leaves device retryable.
        failing_ready = MagicMock(side_effect=RuntimeError("acl init failed"))
        assert hc_fused_a3._ensure_device_ready(failing_ready, 0) is False
        assert 0 not in hc_fused_a3._READY_DEVICES

        ok_ready = MagicMock()
        assert hc_fused_a3._ensure_device_ready(ok_ready, 0) is True
        assert hc_fused_a3._ensure_device_ready(ok_ready, 0) is True
        ok_ready.assert_called_once_with(0)

        # preload_hc_fused_a3 returns False immediately when flag is OFF.
        with patch.object(hc_fused_a3, "is_hc_fused_enabled", return_value=False):
            assert hc_fused_a3.preload_hc_fused_a3(0) is False

        # preload_hc_fused_a3 warms workspace before calling op_ready on A3.
        _reset_caches()
        call_order: list[str] = []
        op_ready = MagicMock(side_effect=lambda dev_idx: call_order.append(f"ready:{dev_idx}"))
        ws_fn = MagicMock(side_effect=lambda dev, **kw: (call_order.append("ws"), torch.empty(1))[1])
        with (
            patch.object(hc_fused_a3, "is_hc_fused_enabled", return_value=True),
            patch.object(hc_fused_a3, "_is_capturing", return_value=False),
            patch.object(hc_fused_a3, "_is_a3_device", return_value=True),
            patch.object(hc_fused_a3, "_get_launch_blocks", return_value=40),
            patch.object(hc_fused_a3, "_get_registered_ops", return_value=(MagicMock(), MagicMock(), op_ready)),
            patch.object(hc_fused_a3, "_get_workspace", ws_fn),
        ):
            assert hc_fused_a3.preload_hc_fused_a3(0) is True
            assert call_order == ["ws", "ready:0"]
    finally:
        _reset_caches()


def test_try_fused_fallback_guards():
    mod = torch.nn.Module()
    x_cpu = torch.zeros((2, 4, 4096), dtype=torch.bfloat16)
    hc_fn = torch.zeros((24, 16384), dtype=torch.float32)
    hc_scale = torch.ones((3,), dtype=torch.float32)
    hc_base = torch.zeros((24,), dtype=torch.float32)
    nw = torch.ones((4096,), dtype=torch.bfloat16)

    # Disabled via explicit enabled=False does not read env.
    with patch.object(hc_fused_a3, "is_hc_fused_enabled", side_effect=AssertionError("must not read env")):
        assert (
            hc_fused_a3.try_fused_hc_pre_rmsnorm(
                mod,
                "_hc_attn_fn_reord",
                x_cpu,
                hc_fn,
                hc_scale,
                hc_base,
                nw,
                hc_mult=4,
                sinkhorn_iters=20,
                hc_norm_eps=1e-6,
                hc_eps=1e-6,
                rms_norm_eps=1e-6,
                post_mult=2.0,
                enabled=False,
            )
            is None
        )

    # Non-NPU tensor / bool scalar / cache_attr=None / norm_weight=None all return None cleanly.
    for kwargs in (
        {"cache_attr": None},
        {"norm_weight": None},
        {"hc_mult": 2},
        {"sinkhorn_iters": True},
        {"hc_eps": False},
    ):
        call_kw = {
            "hc_mult": 4,
            "sinkhorn_iters": 20,
            "hc_norm_eps": 1e-6,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-6,
            "post_mult": 2.0,
            "enabled": True,
        }
        cache_attr = kwargs.pop("cache_attr", "_hc_attn_fn_reord")
        norm_weight = kwargs.pop("norm_weight", nw)
        call_kw.update(kwargs)
        assert (
            hc_fused_a3.try_fused_hc_pre_rmsnorm(
                mod, cache_attr, x_cpu, hc_fn, hc_scale, hc_base, norm_weight, **call_kw
            )
            is None
        )


def test_model_off_constructs_stock_layers_and_loads_weights(monkeypatch):
    from vllm_ascend.models.glm5next import model as glm_model

    read_flag = MagicMock(return_value=False)
    monkeypatch.setitem(ascend_envs.env_variables, "VLLM_ASCEND_FUSED_HC_AIV", read_flag)
    config = SimpleNamespace(
        vocab_size=8,
        index_topk=None,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=2,
        rms_norm_eps=1e-6,
        is_moe=False,
        n_routed_experts=None,
        is_kda_layer=lambda _: True,
        mlp_layer_types=["dense", "dense"],
        intermediate_size=16,
        hidden_act="silu",
        swiglu_limit=None,
        mhc=True,
        mhc_num_residual_streams=4,
        mhc_tau=1.0,
        hc_eps=1e-6,
        mhc_sinkhorn_iterations=20,
        mhc_post_mult_value=2.0,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config),
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
    )
    for name in ("Glm5NextLinearAttention", "Glm5NextMLP", "RMSNorm"):
        monkeypatch.setattr(glm_model, name, MagicMock(side_effect=lambda *args, **kwargs: torch.nn.Identity()))
    monkeypatch.setattr(glm_model, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(glm_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False))
    monkeypatch.setattr(glm_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        glm_model,
        "make_layers",
        lambda n, factory, prefix: (0, n, torch.nn.ModuleList(factory(f"{prefix}.{i}") for i in range(n))),
    )
    monkeypatch.setattr(glm_model, "get_spec_layer_idx_from_weight_name", lambda *args: None)
    monkeypatch.setattr(glm_model, "is_pp_missing_parameter", lambda *args: False)

    def unexpected_hc_work(*args, **kwargs):
        pytest.fail("OFF path must not mark or prepare HC parameters")

    monkeypatch.setattr(hc_fused_a3, "mark_layers_hc_param_dirty", unexpected_hc_work)
    monkeypatch.setattr(hc_fused_a3, "prepare_layer_hc_fused_cache", unexpected_hc_work)
    model = glm_model.Glm5NextModel(vllm_config=vllm_config)
    read_flag.assert_called_once_with()

    for layer in model.layers:
        assert "_hc_fused_enabled" not in vars(layer)
        assert "hc_pre" not in vars(layer)
        assert "hc_post_pre" not in vars(layer)
        assert layer.hc_pre.__func__ is glm_model.Glm5NextDecoderLayer.hc_pre
        assert layer.hc_post_pre.__func__ is glm_model.Glm5NextDecoderLayer.hc_post_pre

    model.ordinary = torch.nn.Parameter(torch.zeros(3))
    weights = [("ordinary", torch.ones(3)), ("layers.0.hc_attn_fn", torch.ones_like(model.layers[0].hc_attn_fn))]
    with patch.object(model, "_load_weights", wraps=model._load_weights) as load:
        assert model.load_weights(weights) == {"ordinary", "layers.0.hc_attn_fn"}
        load.assert_called_once_with(weights)  # No HC-specific loader lookup is installed.
    torch.testing.assert_close(model.ordinary, weights[0][1])
    torch.testing.assert_close(model.layers[0].hc_attn_fn, weights[1][1])
    read_flag.assert_called_once_with()


def test_partial_layerwise_reload_refreshes_captured_hc_buffer(monkeypatch):
    from vllm_ascend.models.glm5next.model import Glm5NextModel
    from vllm_ascend.worker.worker import NPUWorker

    monkeypatch.setenv("VLLM_ASCEND_FUSED_HC_AIV", "1")
    stream = MagicMock(device_index=0, stream_id=0)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda _: stream, synchronize=MagicMock()), raising=False
    )
    monkeypatch.setattr(hc_fused_a3, "_is_valid_hc_fn", lambda fn, **kwargs: fn is not None and not fn.is_meta)
    monkeypatch.setattr(hc_fused_a3, "_is_row_major_format", lambda _: True)

    model = Glm5NextModel.__new__(Glm5NextModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(is_moe=False)
    model._hc_fused_enabled = True
    layer = torch.nn.Module()
    layer.mhc, layer.is_mtp_layer, layer.n, layer.hidden_size = True, False, 4, 4096
    model.layers = torch.nn.ModuleList([layer])
    model._active_layers = [layer]
    source = torch.nn.Parameter(torch.zeros(24, 16384), requires_grad=False)
    layer.hc_attn_fn = source
    layer.hc_ffn_fn = torch.nn.Parameter(torch.ones_like(source), requires_grad=False)
    ffn_source = layer.hc_ffn_fn
    cache_attr = "_hc_attn_fn_reord"
    ffn_cache_attr = "_hc_ffn_fn_reord"
    cached = hc_fused_a3._get_cached_reordered_fn(layer, cache_attr, source, sync=True, capturing=False)
    ffn_cached = hc_fused_a3._get_cached_reordered_fn(layer, ffn_cache_attr, ffn_source, sync=True, capturing=False)
    assert cached is not None and ffn_cached is not None
    captured_ptr = cached.data_ptr()
    ffn_captured_ptr = ffn_cached.data_ptr()
    source_metadata = [(tensor._version, tensor.data_ptr()) for tensor in (source, ffn_source)]

    # Simulate vLLM's online loader buffering just one checkpoint weight on meta.
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty_like(source, device="meta"), requires_grad=False)
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty_like(ffn_source, device="meta"), requires_grad=False)
    buffered = MagicMock()
    layer.hc_attn_fn.weight_loader = buffered
    updated = torch.arange(source.numel(), dtype=torch.float32).view_as(source)
    finalized_ffn = updated.flip(0)
    name = "layers.0.hc_attn_fn"
    assert model.load_weights([(name, updated)]) == {name}
    buffered.assert_called_once_with(layer.hc_attn_fn, updated)
    assert torch.count_nonzero(cached) == 0

    def finalize_layerwise_reload():
        # The vLLM finalizer copies every processed layer parameter through .data.
        source.data.copy_(updated)
        ffn_source.data.copy_(finalized_ffn)
        layer.hc_attn_fn = source
        layer.hc_ffn_fn = ffn_source
        assert [(tensor._version, tensor.data_ptr()) for tensor in (source, ffn_source)] == source_metadata

    worker = NPUWorker.__new__(NPUWorker)
    worker.weight_transfer_engine = SimpleNamespace(finish_weight_update=finalize_layerwise_reload)
    worker.model_runner = SimpleNamespace(get_model=lambda: model, reset_lora_state=MagicMock())
    worker._weight_update_active = True
    worker.finish_weight_update()

    assert layer._hc_attn_fn_reord is cached
    assert layer._hc_attn_fn_reord.data_ptr() == captured_ptr
    torch.testing.assert_close(cached, hc_fused_a3.reorder_hc_fn(source), rtol=0, atol=0)
    assert layer._hc_ffn_fn_reord is ffn_cached
    assert layer._hc_ffn_fn_reord.data_ptr() == ffn_captured_ptr
    torch.testing.assert_close(ffn_cached, hc_fused_a3.reorder_hc_fn(ffn_source), rtol=0, atol=0)
    stream.synchronize.assert_called()


def test_decoder_layer_hc_post_pre_preserves_overrides():
    from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer

    called: list[str] = []

    class _SubLayer(Glm5NextDecoderLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.n = 4
            self.mhc_sinkhorn_iterations = 20
            self.rms_norm_eps = 1e-6
            self.hc_eps = 1e-6
            self.mhc_post_mult_value = 2.0

        def hc_post(self, x, residual, post, comb):
            called.append("sub_hc_post")
            return residual

        def hc_pre(self, x, hc_fn, hc_scale, hc_base, norm_weight=None, norm_eps=0.0):
            called.append("sub_hc_pre")
            return torch.zeros(1), torch.zeros(1), x

    sub = _SubLayer()
    t = torch.zeros(1)
    # Stock hc_post_pre calls subclass hc_post and hc_pre without touching hc_fused_a3.
    with patch.object(
        hc_fused_a3,
        "try_fused_hc_post_pre_rmsnorm",
        side_effect=AssertionError("fused path must not bypass subclass override"),
    ):
        sub.hc_post_pre(t, t, t, t, t, t, t)
    assert called == ["sub_hc_post", "sub_hc_pre"]

    # Post-init instance override of hc_post also bypasses _hc_post_pre_fused.
    inst_called: list[str] = []
    inst = _SubLayer()
    inst._try_fused_hc_post_pre_rmsnorm = MagicMock(
        side_effect=AssertionError("fused path must not bypass instance hc_post override")
    )
    inst.hc_post_pre = inst._hc_post_pre_fused
    inst.hc_post = lambda x, residual, post, comb: (inst_called.append("inst_hc_post"), residual)[1]
    inst.hc_pre = lambda x, *a, **kw: (inst_called.append("inst_hc_pre"), (t, t, x))[1]
    inst.hc_post_pre(t, t, t, t, t, t, t)
    assert inst_called == ["inst_hc_post", "inst_hc_pre"]
