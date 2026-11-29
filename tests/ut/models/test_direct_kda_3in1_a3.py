# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.models.glm5next.ops import direct_kda_3in1_a3 as mod


def _make_fake_o_norm(dev: torch.device, eps: float = 1e-6):
    def _forward_native(self, x, g):
        return x

    _forward_native.__module__ = "vllm.third_party.flash_linear_attention.ops.kda"
    cls = type(
        "FusedRMSNormGated",
        (),
        {
            "__module__": "vllm.third_party.flash_linear_attention.ops.kda",
            "forward_native": _forward_native,
        },
    )
    obj = cls()
    obj._forward_method = obj.forward_native
    obj.activation = "sigmoid"
    obj.bias = None
    obj.norm_before_gate = True
    obj.group_size = None
    obj.weight = torch.ones(128, dtype=torch.float32, device=dev)
    obj.eps = eps
    obj._forward_hooks = {}
    obj._forward_pre_hooks = {}
    return obj


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_KDA_3IN1_AIV", raising=False)
    assert mod.is_direct_kda_3in1_enabled() is False
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    assert mod.is_direct_kda_3in1_enabled() is True


def test_validate_o_norm_rejects_hooks_override_and_subnormal_eps():
    dev = torch.device("cpu")
    norm = _make_fake_o_norm(dev)
    assert mod._validate_o_norm(norm, dev) is not None

    norm._forward_hooks = {1: lambda *args: None}
    assert mod._validate_o_norm(norm, dev) is None
    norm._forward_hooks = {}

    norm._forward_pre_hooks = {1: lambda *args: None}
    assert mod._validate_o_norm(norm, dev) is None
    norm._forward_pre_hooks = {}

    norm.forward = lambda x, g: x
    assert mod._validate_o_norm(norm, dev) is None
    del norm.__dict__["forward"]

    norm.eps = 1e-45  # subnormal FP32
    assert mod._validate_o_norm(norm, dev) is None

    norm.eps = 0.0
    assert mod._validate_o_norm(norm, dev) is None

    norm.eps = 1e-6
    sub_cls = type(
        "CustomRMSNorm",
        (),
        {"__module__": "vllm.third_party.flash_linear_attention.ops.kda"},
    )
    sub = sub_cls()
    sub.activation = "sigmoid"
    sub.bias = None
    sub.norm_before_gate = True
    sub.group_size = None
    sub.weight = torch.ones(128, dtype=torch.float32, device=dev)
    sub.eps = 1e-6
    assert mod._validate_o_norm(sub, dev) is None

    def _ascend_forward_oot(self, x, g):
        return x

    _ascend_forward_oot.__module__ = "vllm_ascend.ops.fused_rms_norm_gated"
    ascend_cls = type(
        "AscendFusedRMSNormGated",
        (),
        {
            "__module__": "vllm_ascend.ops.fused_rms_norm_gated",
            "forward_oot": _ascend_forward_oot,
        },
    )
    ascend_norm = ascend_cls()
    ascend_norm._forward_method = ascend_norm.forward_oot
    ascend_norm.activation = "sigmoid"
    ascend_norm.bias = None
    ascend_norm.norm_before_gate = True
    ascend_norm.group_size = None
    ascend_norm.weight = torch.ones(128, dtype=torch.float32, device=dev)
    ascend_norm.eps = 1e-6
    ascend_norm._forward_hooks = {}
    ascend_norm._forward_pre_hooks = {}
    assert mod._validate_o_norm(ascend_norm, dev) is not None

    ascend_norm.forward_oot = lambda x, g: x
    assert mod._validate_o_norm(ascend_norm, dev) is None
    del ascend_norm.__dict__["forward_oot"]
    assert mod._validate_o_norm(ascend_norm, dev) is not None

    # Replacing cached _forward_method (which CustomOp.forward() actually calls) must reject,
    # including a spoofed callable mimicking __self__ and __func__ attributes.
    orig_fm = ascend_norm._forward_method
    ascend_norm._forward_method = lambda x, g: x
    assert mod._validate_o_norm(ascend_norm, dev) is None
    other = ascend_cls()
    ascend_norm._forward_method = other.forward_oot
    assert mod._validate_o_norm(ascend_norm, dev) is None

    def _spoofed(x, g):
        return x

    _spoofed.__self__ = ascend_norm
    _spoofed.__func__ = ascend_cls.forward_oot
    ascend_norm._forward_method = _spoofed
    assert mod._validate_o_norm(ascend_norm, dev) is None

    import types

    class _SpoofedMethodObj:
        __class__ = types.MethodType

        def __init__(self, inst, fn):
            self.__self__ = inst
            self.__func__ = fn

        def __call__(self, x, g):
            return x

    ascend_norm._forward_method = _SpoofedMethodObj(ascend_norm, ascend_cls.forward_oot)
    assert mod._validate_o_norm(ascend_norm, dev) is None
    ascend_norm._forward_method = orig_fm
    assert mod._validate_o_norm(ascend_norm, dev) is not None


def test_validate_o_norm_real_registered_ascend_class():
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
    from vllm_ascend.ops.fused_rms_norm_gated import AscendFusedRMSNormGated

    dev = torch.device("cpu")
    cfg = VllmConfig(compilation_config=CompilationConfig(custom_ops=["+fused_rms_norm_gated"]))
    with set_current_vllm_config(cfg):
        real_norm = FusedRMSNormGated(128, eps=1e-6, activation="sigmoid", device=dev)
    assert isinstance(real_norm, AscendFusedRMSNormGated)
    assert real_norm._forward_method.__self__ is real_norm
    assert real_norm._forward_method.__func__ is AscendFusedRMSNormGated.forward_oot
    assert mod._validate_o_norm(real_norm, dev) is not None

    orig_fm = real_norm._forward_method
    real_norm._forward_method = lambda x, g, *a, **kw: x
    assert mod._validate_o_norm(real_norm, dev) is None
    real_norm._forward_method = orig_fm
    assert mod._validate_o_norm(real_norm, dev) is not None


def test_is_stream_capturing_fail_closed():
    fake_npu = SimpleNamespace(
        is_initialized=lambda: True,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with mock.patch.object(torch, "npu", fake_npu, create=True):
        assert mod._is_stream_capturing(torch.device("npu:0")) is True


def test_tensors_overlap_bytes_disjoint_slices():
    base = torch.zeros(64, dtype=torch.float32)
    a = base[:32]
    b = base[32:]
    c = base[16:48]
    assert mod._tensors_overlap_bytes(a, b) is False
    assert mod._tensors_overlap_bytes(a, c) is True


def test_validate_o_norm_rejects_global_hooks():
    dev = torch.device("cpu")
    norm = _make_fake_o_norm(dev)
    assert mod._validate_o_norm(norm, dev) is not None
    handle = torch.nn.modules.module.register_module_forward_pre_hook(lambda _m, inp: inp)
    try:
        assert mod._validate_o_norm(norm, dev) is None
    finally:
        handle.remove()


def test_cold_capture_never_triggers_enable_custom_op_and_rejects_non_a3_target(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=True),
        mock.patch.object(mod, "enable_custom_op", side_effect=AssertionError("enable_custom_op in capture")),
    ):
        assert mod.preload_direct_kda_3in1_ext(torch.device("npu:0")) is False

    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(get_device_properties=lambda _idx: SimpleNamespace(name="Ascend910B1", vector_core_num=40))
    )
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=False),
        mock.patch.object(mod, "get_ascend_device_type", return_value=mod.AscendDeviceType.A3),
        mock.patch.dict("sys.modules", {"torch_npu": fake_torch_npu}),
    ):
        info = mod._get_a3_and_aiv_cores(torch.device("npu:0"))
        assert info == (False, 40)


def test_max_batch_for_heads_scales_across_tp():
    assert mod._max_batch_for_heads(64) == 2  # TP=1
    assert mod._max_batch_for_heads(32) == 4  # TP=2
    assert mod._max_batch_for_heads(16) == 8  # TP=4 (empirically measured Ascend 910C crossover)
    assert mod._max_batch_for_heads(8) == 16  # TP=8
    assert mod._max_batch_for_heads(4) == 32  # TP=16 (capped by kernel kMaxB=32)
    assert mod._max_batch_for_heads(5) == 25  # general non-power-of-two H
    assert mod._max_batch_for_heads(1) == 32  # capped by kernel kMaxB=32


def test_conv_ssm_disjoint_uses_runtime_heads_and_dim():
    for num_heads in (4, 8, 16, 32, 64):
        dim = 3 * num_heads * 128
        state_len = 6
        conv_slot_bytes = state_len * dim * 2
        ssm_slot_bytes = num_heads * 128 * 128 * 4
        page_bytes = conv_slot_bytes + ssm_slot_bytes + 4096
        raw = torch.empty(4 * page_bytes, dtype=torch.uint8)
        conv_state = raw.view(torch.bfloat16).as_strided((4, state_len, dim), (page_bytes // 2, dim, 1), 0)
        ssm_state = raw.view(torch.float32).as_strided(
            (4, num_heads, 128, 128),
            (page_bytes // 4, 128 * 128, 128, 1),
            conv_slot_bytes // 4,
        )
        assert mod._conv_ssm_disjoint(conv_state, ssm_state) is True
        # Overlapping 4 bytes into conv_state must be rejected.
        ssm_overlap = raw.view(torch.float32).as_strided(
            (4, num_heads, 128, 128),
            (page_bytes // 4, 128 * 128, 128, 1),
            (conv_slot_bytes - 4) // 4,
        )
        assert mod._conv_ssm_disjoint(conv_state, ssm_overlap) is False


def test_try_direct_kda_3in1_accepts_general_heads_and_packed_strides(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    fake_dev = torch.device("cpu")

    class _FakeNpuDevice:
        type = "npu"
        index = 0

        def __eq__(self, other):
            return isinstance(other, _FakeNpuDevice) and other.index == self.index

    fake_npu = _FakeNpuDevice()

    def _run_case(
        num_heads: int,
        packed_stride: int,
        batch: int,
        seq_per_req: int,
        num_spec: int,
        all_rows_active_single_token: bool = False,
        capturing: bool = False,
    ):
        dim = 3 * num_heads * 128
        proj = num_heads * 128
        tokens = batch * seq_per_req
        state_len = 2 + (num_spec + 1)
        # Allocate packed projection [tokens, packed_stride] matching GLM-5.3-Flash TP layouts
        # (e.g. TP=16 stride=1796, TP=8 stride=3336, TP=4 stride=6416, TP=1 stride=24896).
        packed = torch.empty((tokens, packed_stride), dtype=torch.bfloat16)
        qkv_raw = packed[:, :dim]
        raw_beta = packed[:, dim : dim + num_heads].unsqueeze(0)
        raw_gate1 = torch.empty((1, tokens, num_heads, 128), dtype=torch.bfloat16)
        gate2 = torch.empty((tokens, num_heads, 128), dtype=torch.bfloat16)
        conv_w = torch.empty((4, dim), dtype=torch.bfloat16)
        # Non-contiguous paged conv_state (stride(0) > state_len * dim)
        conv_backing = torch.empty((4, state_len + 2, dim), dtype=torch.bfloat16)
        conv_state = conv_backing[:, :state_len, :]
        ssm_state = torch.empty((4, num_heads, 128, 128), dtype=torch.float32)
        cu_seqlens = torch.arange(0, tokens + 1, seq_per_req, dtype=torch.int32)
        conv_indices = torch.arange(batch, dtype=torch.int32)
        ssm_indices = torch.zeros((batch, seq_per_req), dtype=torch.int32)
        num_acc = torch.ones((batch,), dtype=torch.int32) if num_spec > 0 else None
        a_log = torch.zeros((num_heads,), dtype=torch.float32)
        dt_bias = torch.zeros((proj,), dtype=torch.float32)
        o_norm = _make_fake_o_norm(fake_dev)
        out_buf = torch.empty((1, tokens, num_heads, 128), dtype=torch.bfloat16)

        calls = []

        def _fake_op(*args):
            calls.append(args)
            return out_buf

        with (
            mock.patch.dict(mod._IS_A3_CACHE, {0: True}, clear=True),
            mock.patch.dict(mod._AIV_CORES_CACHE, {0: 40}, clear=True),
            mock.patch.object(mod, "_is_stream_capturing", return_value=capturing),
            mock.patch.object(mod, "_get_native_op", return_value=_fake_op),
            mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_npu),
        ):
            res = mod.try_direct_kda_3in1(
                qkv_raw,
                conv_w,
                conv_state,
                raw_gate1,
                raw_beta,
                gate2,
                ssm_state,
                cu_seqlens,
                conv_indices,
                ssm_indices,
                a_log,
                dt_bias,
                o_norm,
                lower_bound=-5.0,
                num_accepted_tokens=num_acc,
                output_buffer=out_buf,
                num_spec=num_spec,
                max_seq_len_per_req=seq_per_req,
                all_rows_active_single_token=all_rows_active_single_token,
            )
        return res, calls

    # TP=16 (H=4, stride=1796, B=8), TP=8 (H=8, stride=3336, B=8), TP=4 (H=16, stride=6416, B=4/6/8),
    # TP=2 (H=32, stride=12576, B=2 plain decode with host proof), TP=1 (H=64, stride=24896, B=2),
    # odd H=5 (stride=2181, B=2).
    for heads, stride, b, seq, spec, all_active in (
        (4, 1796, 8, 4, 3, False),
        (8, 3336, 8, 2, 1, False),
        (16, 6416, 4, 4, 3, False),
        (16, 6416, 6, 4, 3, False),
        (16, 6416, 8, 4, 3, False),
        (32, 12576, 2, 1, 0, True),
        (64, 24896, 2, 4, 3, False),
        (5, 2181, 2, 3, 2, False),
    ):
        res, calls = _run_case(heads, stride, b, seq, spec, all_rows_active_single_token=all_active)
        assert res is not None, f"expected 3in1 hit for H={heads}, stride={stride}, B={b}, spec={spec}"
        assert len(calls) == 1

    # Plain decode at T == B WITHOUT host proof that every row is active must fall back
    # (prevents interior inactive row e.g. cu=[0,1,1,2] from diverging vs stock 2D Conv1d).
    res_plain_unproven, calls_plain_unproven = _run_case(4, 1796, 3, 1, 0, all_rows_active_single_token=False)
    assert res_plain_unproven is None and len(calls_plain_unproven) == 0

    # Plain decode at T == B DURING ACLGraph capture must ALSO fall back even when host proof
    # holds at capture time, because a later replay can update cu_seqlens to [0,1,1,2].
    res_plain_cap, calls_plain_cap = _run_case(
        32, 12576, 2, 1, 0, all_rows_active_single_token=True, capturing=True
    )
    assert res_plain_cap is None and len(calls_plain_cap) == 0

    # Above sweet spot (H=16, B=9 > 8) must cleanly fall back to separate conv1d + recurrent.
    res_over, calls_over = _run_case(16, 6416, 9, 2, 1)
    assert res_over is None and len(calls_over) == 0

    # Speculative T == B (num_accepted_tokens != None, tokens == batch) must fall back for stock 2D parity.
    res_eq, calls_eq = _run_case(16, 6416, 2, 1, 1)
    assert res_eq is None and len(calls_eq) == 0


def test_kda_model_3in1_accepts_compact_flat_ssm_indices_when_b_gt_t():
    """Model 3-in-1 entry must pass compact 1D flat SSM indices of length T even when padded B > T."""
    from vllm_ascend.models.glm5next import kda as kda_mod

    layer = torch.nn.Module.__new__(kda_mod.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.kda_lower_bound = -5.0
    layer._conv_state_dim_first = False
    layer.num_spec = 0
    layer.local_num_heads = 4
    layer.head_dim = 128
    layer.local_projection_size = 512
    layer.A_log = torch.zeros(4, dtype=torch.float32)
    layer.dt_bias = torch.zeros(512, dtype=torch.float32)
    layer.o_norm = _make_fake_o_norm(torch.device("cpu"))
    conv_backing = torch.zeros((4, 5, 1536), dtype=torch.bfloat16)
    layer.kv_cache = (conv_backing[:, :3, :], torch.zeros((4, 4, 128, 128), dtype=torch.float32))
    layer._get_merged_conv_weight = lambda dtype, device: torch.zeros((4, 1536), dtype=dtype, device=device)

    # Plain decode: 2 live tokens, 4 padded request rows (B=4 > T=2), compact 2-element 1D SSM index tensor.
    cu_dec = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    conv_ids_dec = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    ssm_ids_compact = torch.tensor([2, 3], dtype=torch.int32)
    meta_dec = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_dec,
        non_spec_state_indices_tensor=ssm_ids_compact,
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_dec, cache_indices=conv_ids_dec)
        ),
        non_spec_decode_max_seq_len_per_req=1,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )
    qkv = torch.zeros((4, 1536), dtype=torch.bfloat16)
    g1 = torch.zeros((1, 4, 4, 128), dtype=torch.bfloat16)
    beta = torch.zeros((1, 4, 4), dtype=torch.bfloat16)
    g2 = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    core_out = torch.zeros((1, 4, 4, 128), dtype=torch.bfloat16)

    captured = []

    def _capture_3in1(*args, **kwargs):
        captured.append((args, kwargs))
        return core_out

    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_dec})),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv, g1, beta, core_out, g2)

    assert len(captured) == 1, "Expected 3-in-1 model entry to accept compact 1D SSM indices when B > T"
    passed_ssm_idx = captured[0][0][9]
    assert torch.equal(passed_ssm_idx, ssm_ids_compact)
    assert captured[0][0][0].shape == (2, 1536)
    assert captured[0][0][7].shape == (5,)
    assert captured[0][1]["all_rows_active_single_token"] is False

    # Compact plain decode with T=2 < B=3 and an interior inactive row (cu=[0,1,1,2]):
    # _forward slices qkv3 to T=2 actual tokens while cu still has B=3 request rows, and
    # passes all_rows_active_single_token=False (num_decodes=2 < dec_num_rows=3).
    cu_hole = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    conv_ids_hole = torch.tensor([0, 1, 2], dtype=torch.int32)
    meta_hole = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_hole,
        non_spec_state_indices_tensor=torch.tensor([0, 1], dtype=torch.int32),
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_hole, cache_indices=conv_ids_hole)
        ),
        non_spec_decode_max_seq_len_per_req=1,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )
    qkv3 = torch.zeros((3, 1536), dtype=torch.bfloat16)
    g1_3 = torch.zeros((1, 3, 4, 128), dtype=torch.bfloat16)
    beta3 = torch.zeros((1, 3, 4), dtype=torch.bfloat16)
    g2_3 = torch.zeros((3, 4, 128), dtype=torch.bfloat16)
    core_out3 = torch.zeros((1, 3, 4, 128), dtype=torch.bfloat16)
    captured.clear()
    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_hole})),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv3, g1_3, beta3, core_out3, g2_3)
    assert len(captured) == 1
    assert captured[0][0][0].shape == (2, 1536)
    assert captured[0][0][7].shape == (4,)
    assert captured[0][0][9].shape == (2,)
    assert captured[0][1]["all_rows_active_single_token"] is False

    # Plain decode with T == B == 2 and all rows proven single-token active (num_decodes == dec_num_rows == 2):
    cu_full = torch.tensor([0, 1, 2], dtype=torch.int32)
    conv_ids_full = torch.tensor([0, 1], dtype=torch.int32)
    meta_full = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_full,
        non_spec_state_indices_tensor=torch.tensor([0, 1], dtype=torch.int32),
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_full, cache_indices=conv_ids_full)
        ),
        non_spec_decode_max_seq_len_per_req=1,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )
    qkv2 = torch.zeros((2, 1536), dtype=torch.bfloat16)
    g1_2 = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    beta2 = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
    g2_2 = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    core_out2 = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    captured.clear()
    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_full})),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv2, g1_2, beta2, core_out2, g2_2)
    assert len(captured) == 1
    assert captured[0][0][0].shape == (2, 1536)
    assert captured[0][0][7].shape == (3,)
    assert captured[0][0][9].shape == (2,)
    assert captured[0][1]["all_rows_active_single_token"] is True

    # Also verify speculative flat 1D SSM indices (B=2, T=8) pass all 8 token entries without truncation to B=2.
    layer.num_spec = 3
    cu_spec = torch.tensor([0, 4, 8], dtype=torch.int32)
    conv_ids_spec = torch.tensor([0, 1], dtype=torch.int32)
    acc_spec = torch.tensor([1, 1], dtype=torch.int32)
    ssm_ids_spec_1d = torch.arange(8, dtype=torch.int32)
    meta_spec = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_actual_tokens=8,
        non_spec_query_start_loc=None,
        non_spec_state_indices_tensor=None,
        non_spec_token_indx=None,
        non_spec_decode_metadata=None,
        spec_sequence_masks=torch.ones(2, dtype=torch.bool),
        spec_query_start_loc=cu_spec,
        spec_state_indices_tensor=ssm_ids_spec_1d,
        spec_token_indx=torch.arange(8, dtype=torch.int32),
        num_accepted_tokens=acc_spec,
        num_spec_decodes=2,
        spec_max_seq_len_per_req=4,
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(
                query_start_loc=cu_spec, cache_indices=conv_ids_spec, num_accepted_tokens=acc_spec
            )
        ),
    )
    qkv8 = torch.zeros((8, 1536), dtype=torch.bfloat16)
    g1_8 = torch.zeros((1, 8, 4, 128), dtype=torch.bfloat16)
    beta8 = torch.zeros((1, 8, 4), dtype=torch.bfloat16)
    g2_8 = torch.zeros((8, 4, 128), dtype=torch.bfloat16)
    core_out8 = torch.zeros((1, 8, 4, 128), dtype=torch.bfloat16)
    captured.clear()
    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_spec})),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv8, g1_8, beta8, core_out8, g2_8)

    assert len(captured) == 1
    assert torch.equal(captured[0][0][9], ssm_ids_spec_1d)


def test_direct_kda_3in1_device_odd_head_and_packed_strides_parity(monkeypatch):
    """Device parity for fused 3-in-1 with odd H=5 (packed stride 2181, betaP=16) and TP=8/16 strides."""
    import pytest

    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    dev_name = str(getattr(npu_mod.get_device_properties(0), "name", ""))
    if not dev_name.startswith("Ascend910_93"):
        pytest.skip(f"Ascend 910C A3 device required (got {dev_name!r})")

    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    dev = torch.device("npu:0")
    assert mod.preload_direct_kda_3in1_ext(dev) is True

    def _ref_3in1(qkv_raw, cw, cs, g1, beta, g2, ss, cu, cidx, sidx, acc, a_log, dt_bias, onw, eps, lb):
        T, dim = qkv_raw.shape
        H = g1.shape[2]
        proj = H * 128
        cs_out = cs.clone()
        ss_out = ss.clone().float()
        out = torch.zeros((1, T, H, 128), dtype=torch.bfloat16)
        wf = cw.float()
        exp_a = torch.exp(a_log.float())
        dt = dt_bias.float().view(H, 128)
        onw_f = onw.float()
        scale = 128.0**-0.5
        B = cu.numel() - 1
        last_conv_writer = {}
        for b in range(B):
            if int(cu[b + 1]) - int(cu[b]) > 0:
                cslot = int(cidx[b])
                if 0 <= cslot < cs.shape[0]:
                    last_conv_writer[cslot] = b
        for b in range(B):
            s0, s1 = int(cu[b]), int(cu[b + 1])
            seq_len = s1 - s0
            if seq_len <= 0:
                continue
            cslot = int(cidx[b])
            init_off = min(max(int(acc[b]) - 1, 0), cs.shape[1] - 3)
            # Stock copy_conv_state gathers original pre-step cs[cslot] for all requests before updates.
            window = torch.cat([cs[cslot, init_off : init_off + 3], qkv_raw[s0:s1]], dim=0)
            if last_conv_writer.get(cslot) == b:
                cs_out[cslot, : 2 + seq_len] = window[1 : 3 + seq_len]
            win_f = window.float()
            conv_y = torch.empty((seq_len, dim), dtype=torch.bfloat16)
            for t in range(seq_len):
                y = (((win_f[t] * wf[0] + win_f[t + 1] * wf[1]) + win_f[t + 2] * wf[2]) + win_f[t + 3] * wf[3])
                conv_y[t] = (y / (1.0 + torch.exp(-y))).to(torch.bfloat16)
            q_s, k_s, v_s = conv_y.split(proj, dim=-1)
            q_s = q_s.view(seq_len, H, 128).float()
            k_s = k_s.view(seq_len, H, 128).float()
            v_s = v_s.view(seq_len, H, 128).float()
            cur = ss_out[int(sidx[b, int(acc[b]) - 1])].clone()
            for step in range(seq_len):
                tok = s0 + step
                qv, kv, vv = q_s[step], k_s[step], v_s[step]
                qn, kn = qv.norm(dim=-1, keepdim=True), kv.norm(dim=-1, keepdim=True)
                qv = torch.where(qn > 0, qv * (scale / qn), qv * scale)
                kv = torch.where(kn > 0, kv / kn, kv)
                decay = torch.exp(lb * torch.sigmoid(exp_a[:, None] * (g1[0, tok].float() + dt)))
                bv = torch.sigmoid(beta[0, tok].float())[:, None]
                decayed = cur * decay[:, None, :]
                delta = (vv - (decayed * kv[:, None, :]).sum(dim=-1)) * bv
                cur = decayed + delta[:, :, None] * kv[:, None, :]
                ss_out[int(sidx[b, step])] = cur
                attn = (cur * qv[:, None, :]).sum(dim=-1).to(torch.bfloat16).float()
                rstd = torch.rsqrt((attn * attn).mean(dim=-1, keepdim=True) + eps)
                out[0, tok] = ((attn * rstd) * onw_f[None, :] * torch.sigmoid(g2[tok].float())).to(torch.bfloat16)
        return out, cs_out, ss_out

    torch.manual_seed(31)
    for heads, stride, b, seq_len in ((5, 2181, 2, 3), (4, 1796, 3, 4), (8, 3336, 2, 4)):
        dim = 3 * heads * 128
        proj = heads * 128
        tokens = b * seq_len
        packed = torch.randn((tokens, stride), dtype=torch.bfloat16, device=dev) * 0.2
        qkv_raw = packed[:, :dim]
        raw_beta = packed[:, dim : dim + heads].unsqueeze(0)
        raw_gate1 = torch.randn((1, tokens, heads, 128), dtype=torch.bfloat16, device=dev) * 0.2
        gate2 = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=dev) * 0.2
        cw = torch.randn((4, dim), dtype=torch.bfloat16, device=dev) * 0.2
        cs_back = torch.randn((b + 2, 8, dim), dtype=torch.bfloat16, device=dev) * 0.2
        cs_init = cs_back[:, :6, :].clone()
        cs_got = cs_back[:, :6, :]
        ss_init = torch.randn((tokens + 2, heads, 128, 128), dtype=torch.float32, device=dev) * 0.05
        ss_got = ss_init.clone()
        cu = torch.arange(0, tokens + 1, seq_len, dtype=torch.int32, device=dev)
        cidx = torch.arange(b, dtype=torch.int32, device=dev)
        sidx = torch.arange(tokens, dtype=torch.int32, device=dev).view(b, seq_len)
        acc = torch.ones((b,), dtype=torch.int32, device=dev)
        a_log = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.1
        dt_bias = torch.randn((proj,), dtype=torch.float32, device=dev) * 0.1
        o_norm = _make_fake_o_norm(dev, eps=1e-6)
        out_got = mod.try_direct_kda_3in1(
            qkv_raw, cw, cs_got, raw_gate1, raw_beta, gate2, ss_got,
            cu, cidx, sidx, a_log, dt_bias, o_norm,
            lower_bound=-5.0, num_accepted_tokens=acc, num_spec=seq_len - 1, max_seq_len_per_req=seq_len,
        )
        assert out_got is not None
        torch.npu.synchronize()
        out_ref, cs_ref, ss_ref = _ref_3in1(
            qkv_raw.cpu(), cw.cpu(), cs_init.cpu(), raw_gate1.cpu(), raw_beta.cpu(), gate2.cpu(), ss_init.cpu(),
            cu.cpu(), cidx.cpu(), sidx.cpu(), acc.cpu(), a_log.cpu(), dt_bias.cpu(), o_norm.weight.cpu(), 1e-6, -5.0,
        )
        torch.testing.assert_close(out_got.cpu().float(), out_ref.float(), atol=3e-2, rtol=3e-2)
        assert torch.equal(cs_got.cpu(), cs_ref)
        torch.testing.assert_close(ss_got.cpu(), ss_ref, atol=3e-3, rtol=3e-3)

    # Plain decode at T == B == 3 with interior inactive row cu=[0,1,1,2] and distinct input rows:
    # 3-in-1 must fall back (returning None) so stock 2D Conv1d maps request 2 to input row 2.
    from vllm_ascend.models.glm5next.ops import causal_conv1d as conv_mod

    heads_p = 4
    dim_p = 3 * heads_p * 128
    qkv_p = torch.zeros((3, dim_p), dtype=torch.bfloat16, device=dev)
    qkv_p[0].fill_(0.25)
    qkv_p[1].fill_(-0.75)
    qkv_p[2].fill_(0.50)
    cw_p = torch.randn((4, dim_p), dtype=torch.bfloat16, device=dev) * 0.2
    cs_p_back = torch.randn((4, 5, dim_p), dtype=torch.bfloat16, device=dev) * 0.2
    cs_p_init = cs_p_back[:, :3, :].clone()
    cs_p = cs_p_back[:, :3, :]
    g1_p = torch.randn((1, 3, heads_p, 128), dtype=torch.bfloat16, device=dev) * 0.2
    beta_p = torch.randn((1, 3, heads_p), dtype=torch.bfloat16, device=dev) * 0.2
    g2_p = torch.randn((3, heads_p, 128), dtype=torch.bfloat16, device=dev) * 0.2
    ss_p = torch.randn((4, heads_p, 128, 128), dtype=torch.float32, device=dev) * 0.05
    cu_p = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=dev)
    cidx_p = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    sidx_p = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    a_log_p = torch.randn((heads_p,), dtype=torch.float32, device=dev) * 0.1
    dt_p = torch.randn((heads_p * 128,), dtype=torch.float32, device=dev) * 0.1
    o_norm_p = _make_fake_o_norm(dev, eps=1e-6)
    assert (
        mod.try_direct_kda_3in1(
            qkv_p, cw_p, cs_p, g1_p, beta_p, g2_p, ss_p,
            cu_p, cidx_p, sidx_p, a_log_p, dt_p, o_norm_p,
            lower_bound=-5.0, num_accepted_tokens=None, num_spec=0, max_seq_len_per_req=1,
            all_rows_active_single_token=False,
        )
        is None
    )
    assert torch.equal(cs_p.cpu(), cs_p_init.cpu())
    # Verify stock non-contiguous 2D Conv1d uses input row 2 (not row 1) for request 2's persistent state.
    from vllm_ascend.models.glm5next.ops import direct_conv1d_a3 as conv_a3_mod

    cs_stock_back = cs_p_back.clone()
    cs_stock_ref = cs_stock_back[:, :3, :]
    with mock.patch.object(conv_a3_mod.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", False):
        conv_mod.causal_conv1d(qkv_p, cw_p, cs_stock_ref, cu_p, cidx_p, run_mode=1, num_accepted_tokens=None)
    torch.npu.synchronize()
    assert torch.equal(cs_stock_ref[2, 2].cpu(), qkv_p[2].cpu())
    assert torch.equal(cs_stock_ref[1].cpu(), cs_p_init[1].cpu())

    # ACLGraph capture/replay regression for plain T == B == 3:
    # Capture with all-active cu=[0,1,2,3] and all_rows_active_single_token=True must refuse
    # 3-in-1 (both Python wrapper and direct C++ binding) so the graph captures the separate
    # 2D-safe Conv1d path, and mutating cu in-place to [0,1,1,2] before replay still updates
    # slot 2 from row 2 (not row 1) and leaves inactive slot 1 untouched.
    cu_cap = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    cs_cap_back = cs_p_back.clone()
    cs_cap = cs_cap_back[:, :3, :]
    out_cap_buf = torch.empty((1, 3, heads_p, 128), dtype=torch.bfloat16, device=dev)
    native_3in1 = torch.ops._C_ascend.glm5next_direct_kda_3in1
    cap_py_res = "unset"
    cap_cpp_res = "unset"
    cap_conv_out = None
    g_plain = torch.npu.NPUGraph()
    with mock.patch.object(conv_a3_mod.ascend_envs, "VLLM_ASCEND_DIRECT_CONV1D_AIV", True):
        assert conv_a3_mod.preload_direct_conv1d_a3(dev) is True
        torch.npu.synchronize()
        with torch.npu.graph(g_plain):
            cap_py_res = mod.try_direct_kda_3in1(
                qkv_p, cw_p, cs_cap, g1_p, beta_p, g2_p, ss_p,
                cu_cap, cidx_p, sidx_p, a_log_p, dt_p, o_norm_p,
                lower_bound=-5.0, num_accepted_tokens=None, output_buffer=out_cap_buf,
                num_spec=0, max_seq_len_per_req=1, all_rows_active_single_token=True,
            )
            cap_cpp_res = native_3in1(
                qkv_p, cw_p, cs_cap, g1_p, beta_p, g2_p, ss_p,
                cu_cap, cidx_p, sidx_p, None, a_log_p, dt_p, o_norm_p.weight,
                out_cap_buf, 128.0**-0.5, -5.0, 1e-6, 40, True, True,
            )
            cap_conv_out = conv_a3_mod.try_direct_causal_conv1d_update(
                qkv_p, cw_p, cs_cap, cu_cap, cidx_p, run_mode=1, num_accepted_tokens=None
            )
    assert cap_py_res is None, "Plain T == B 3-in-1 Python guard must fall back during ACLGraph capture"
    assert cap_cpp_res is None, "Plain T == B 3-in-1 C++ binding must fall back during ACLGraph capture"
    assert cap_conv_out is not None, "Separate 2D-safe direct Conv1d must capture cleanly"
    cs_cap_back.copy_(cs_p_back)
    cu_cap.copy_(cu_p)
    g_plain.replay()
    torch.npu.synchronize()
    assert torch.equal(cs_cap[2, 2].cpu(), qkv_p[2].cpu())
    assert torch.equal(cs_cap[1].cpu(), cs_p_init[1].cpu())
    assert torch.equal(cap_conv_out[1].cpu(), torch.zeros_like(cap_conv_out[1].cpu()))

    # Repeated live conv_state slot in fused 3-in-1 (cidx=[1, 1], seqLens 4 and 2, distinct SSM slots):
    # both requests must read original pre-step conv_state[1], and final conv_state[1] must reflect req 1.
    heads_d = 4
    dim_d = 3 * heads_d * 128
    packed_d = torch.randn((6, 1796), dtype=torch.bfloat16, device=dev) * 0.2
    qkv_d = packed_d[:, :dim_d]
    beta_d = packed_d[:, dim_d : dim_d + heads_d].unsqueeze(0)
    g1_d = torch.randn((1, 6, heads_d, 128), dtype=torch.bfloat16, device=dev) * 0.2
    g2_d = torch.randn((6, heads_d, 128), dtype=torch.bfloat16, device=dev) * 0.2
    cw_d = torch.randn((4, dim_d), dtype=torch.bfloat16, device=dev) * 0.2
    cs_d_back = torch.randn((3, 8, dim_d), dtype=torch.bfloat16, device=dev) * 0.2
    cs_d_init = cs_d_back[:, :6, :].clone()
    cs_d_got = cs_d_back[:, :6, :]
    ss_d_init = torch.randn((8, heads_d, 128, 128), dtype=torch.float32, device=dev) * 0.05
    ss_d_got = ss_d_init.clone()
    cu_d = torch.tensor([0, 4, 6], dtype=torch.int32, device=dev)
    cidx_d = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    sidx_d = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=dev)
    acc_d = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    a_log_d = torch.randn((heads_d,), dtype=torch.float32, device=dev) * 0.1
    dt_d = torch.randn((heads_d * 128,), dtype=torch.float32, device=dev) * 0.1
    o_norm_d = _make_fake_o_norm(dev, eps=1e-6)
    out_d_got = mod.try_direct_kda_3in1(
        qkv_d, cw_d, cs_d_got, g1_d, beta_d, g2_d, ss_d_got,
        cu_d, cidx_d, sidx_d, a_log_d, dt_d, o_norm_d,
        lower_bound=-5.0, num_accepted_tokens=acc_d, num_spec=3, max_seq_len_per_req=4,
    )
    assert out_d_got is not None
    torch.npu.synchronize()
    out_d_ref, cs_d_ref, ss_d_ref = _ref_3in1(
        qkv_d.cpu(), cw_d.cpu(), cs_d_init.cpu(), g1_d.cpu(), beta_d.cpu(), g2_d.cpu(), ss_d_init.cpu(),
        cu_d.cpu(), cidx_d.cpu(), sidx_d.cpu(), acc_d.cpu(), a_log_d.cpu(), dt_d.cpu(), o_norm_d.weight.cpu(), 1e-6, -5.0,
    )
    torch.testing.assert_close(out_d_got.cpu().float(), out_d_ref.float(), atol=3e-2, rtol=3e-2)
    assert torch.equal(cs_d_got.cpu(), cs_d_ref)
    torch.testing.assert_close(ss_d_got.cpu(), ss_d_ref, atol=3e-3, rtol=3e-3)
