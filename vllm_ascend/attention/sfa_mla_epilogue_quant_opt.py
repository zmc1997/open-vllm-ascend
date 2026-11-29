# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Opt-in sparse flash attention zero-tail reuse and shared query quantization.

Controlled strictly by ``VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT`` ("0" default, "1" enabled).
When disabled, every helper preserves the unmodified stock execution path.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.modules.module as _torch_nn_module
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear

import vllm_ascend.envs as ascend_envs
from vllm_ascend.ops.linear import AscendColumnParallelLinear, AscendReplicatedLinear
from vllm_ascend.ops.linear_op import CustomLinearOp, CustomReplicatedOp, ShardedCPColumnParallelOp
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

_ELIGIBLE_LINEAR_SPECS: dict[type[Any], tuple[Any, type[Any] | None]] = {
    ColumnParallelLinear: (ColumnParallelLinear.forward, None),
    AscendColumnParallelLinear: (AscendColumnParallelLinear.forward, ColumnParallelLinear),
    ReplicatedLinear: (ReplicatedLinear.forward, None),
    AscendReplicatedLinear: (AscendReplicatedLinear.forward, ReplicatedLinear),
}
_ORIG_CUSTOM_LINEAR_OP_APPLY = CustomLinearOp.apply
_ELIGIBLE_CUSTOM_OP_APPLY_IMPLS: dict[type[Any], Any] = {
    CustomReplicatedOp: CustomReplicatedOp.apply_impl,
    ShardedCPColumnParallelOp: ShardedCPColumnParallelOp.apply_impl,
}
_ORIG_ASCEND_LINEAR_METHOD_APPLY = AscendLinearMethod.apply
_ORIG_W8A8_DYN_APPLY = AscendW8A8DynamicLinearMethod.apply
_ORIG_W8A8_DYN_PREPARE = AscendW8A8DynamicLinearMethod.prepare_input_for_overlap

_INDEXER_WRAPPER_CLS: type[Any] | None = None
_ORIG_INDEXER_WRAPPER_FORWARD: Any = None
_KPOOL_BACKEND_CLS: type[Any] | None = None
_ORIG_KPOOL_BACKEND_FORWARD: Any = None
_SFA_IMPL_CLS: type[Any] | None = None
_ORIG_SFA_Q_PROJ: Any = None


def register_indexer_wrapper_class(cls: type[Any]) -> None:
    global _INDEXER_WRAPPER_CLS, _ORIG_INDEXER_WRAPPER_FORWARD
    if _INDEXER_WRAPPER_CLS is None:
        _INDEXER_WRAPPER_CLS = cls
        _ORIG_INDEXER_WRAPPER_FORWARD = getattr(cls, "forward", None)


def register_kpool_backend_class(cls: type[Any]) -> None:
    global _KPOOL_BACKEND_CLS, _ORIG_KPOOL_BACKEND_FORWARD
    if _KPOOL_BACKEND_CLS is None:
        _KPOOL_BACKEND_CLS = cls
        _ORIG_KPOOL_BACKEND_FORWARD = getattr(cls, "forward", None)


def register_sfa_impl_class(cls: type[Any]) -> None:
    global _SFA_IMPL_CLS, _ORIG_SFA_Q_PROJ
    if _SFA_IMPL_CLS is None:
        _SFA_IMPL_CLS = cls
        _ORIG_SFA_Q_PROJ = getattr(cls, "_q_proj_and_k_up_proj", None)


def is_mla_epilogue_quant_opt_enabled() -> bool:
    """Return whether sparse flash attention zero-tail reuse and shared query quantization are enabled."""
    return bool(ascend_envs.VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT)


def _has_forward_hooks_or_override(module: Any) -> bool:
    if "forward" in getattr(module, "__dict__", {}):
        return True
    if getattr(module, "_compiled_call_impl", None) is not None:
        return True
    if bool(getattr(module, "_forward_hooks", None)):
        return True
    if bool(getattr(module, "_forward_pre_hooks", None)):
        return True
    return bool(_torch_nn_module._global_forward_hooks) or bool(_torch_nn_module._global_forward_pre_hooks)


def _is_eligible_custom_op(custom_op: Any, layer: Any, qm: Any) -> bool:
    op_cls = type(custom_op)
    orig_apply_impl = _ELIGIBLE_CUSTOM_OP_APPLY_IMPLS.get(op_cls)
    if orig_apply_impl is None:
        return False
    op_dict = getattr(custom_op, "__dict__", {})
    if "apply" in op_dict or "apply_impl" in op_dict:
        return False
    if getattr(op_cls, "apply", None) is not _ORIG_CUSTOM_LINEAR_OP_APPLY:
        return False
    if getattr(op_cls, "apply_impl", None) is not orig_apply_impl:
        return False
    if getattr(custom_op, "layer", None) is not layer:
        return False
    if getattr(custom_op, "bias", None) is not None:
        return False
    if getattr(custom_op, "return_bias", True) is not True:
        return False
    return getattr(custom_op, "quant_method", None) is qm


def is_w8a8_int8_prepared_linear_eligible(layer: Any) -> bool:
    """Return True iff ``layer`` safely accepts ``PreparedLinearInput`` via dynamic int8 quantization."""
    if layer is None:
        return False
    layer_cls = type(layer)
    spec = _ELIGIBLE_LINEAR_SPECS.get(layer_cls)
    if spec is None:
        return False
    orig_fwd, base_cls = spec
    if getattr(layer_cls, "forward", None) is not orig_fwd:
        return False
    if _has_forward_hooks_or_override(layer):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    if getattr(layer, "return_bias", True) is not True:
        return False
    if getattr(layer, "gather_output", False):
        return False
    if getattr(layer, "base_layer", None) is not None or hasattr(layer, "punica_wrapper"):
        return False
    qm = getattr(layer, "quant_method", None)
    if qm is None or not callable(getattr(qm, "apply", None)):
        return False
    if "apply" in getattr(qm, "__dict__", {}):
        return False
    custom_op = getattr(layer, "custom_op", None)
    if custom_op is not None:
        if not _is_eligible_custom_op(custom_op, layer, qm):
            return False
    elif base_cls is not None and getattr(base_cls, "forward", None) is not _ELIGIBLE_LINEAR_SPECS[base_cls][0]:
        return False

    inner_qm = getattr(qm, "quant_method", qm)
    if qm is not inner_qm and (
        type(qm) is not AscendLinearMethod or type(qm).apply is not _ORIG_ASCEND_LINEAR_METHOD_APPLY
    ):
        return False
    if type(inner_qm) is not AscendW8A8DynamicLinearMethod:
        return False
    if (
        type(inner_qm).apply is not _ORIG_W8A8_DYN_APPLY
        or type(inner_qm).prepare_input_for_overlap is not _ORIG_W8A8_DYN_PREPARE
    ):
        return False
    inner_dict = getattr(inner_qm, "__dict__", {})
    if "apply" in inner_dict or "prepare_input_for_overlap" in inner_dict:
        return False
    return getattr(inner_qm, "act_quant_type", None) == torch.int8


def is_audited_kpool_indexer_ready(indexer: Any, *, need_wq_b: bool = True) -> bool:
    if indexer is None or _has_forward_hooks_or_override(indexer):
        return False
    indexer_cls = type(indexer)
    if _INDEXER_WRAPPER_CLS is not None and indexer_cls is _INDEXER_WRAPPER_CLS:
        if getattr(indexer_cls, "forward", None) is not _ORIG_INDEXER_WRAPPER_FORWARD:
            return False
        indexer_impl = getattr(indexer, "impl", None)
    else:
        indexer_impl = indexer
    if indexer_impl is None:
        return False
    if indexer_impl is not indexer and _has_forward_hooks_or_override(indexer_impl):
        return False
    if _KPOOL_BACKEND_CLS is None or type(indexer_impl) is not _KPOOL_BACKEND_CLS:
        return False
    if getattr(type(indexer_impl), "forward", None) is not _ORIG_KPOOL_BACKEND_FORWARD:
        return False
    if getattr(indexer_impl, "_supports_prepared_qc", False) is not True:
        return False
    if need_wq_b and not is_w8a8_int8_prepared_linear_eligible(getattr(indexer_impl, "wq_b", None)):
        return False
    return True


def prepare_shared_qc_quant(
    sfa_impl: Any,
    q_normed: torch.Tensor,
) -> PreparedLinearInput | None:
    """Quantize already-normalized ``q_normed`` once for ``q_proj`` and ``indexer.wq_b``.

    Returns ``PreparedLinearInput`` when both consumers are eligible, or ``None``
    to preserve the stock per-module tensor dispatch.
    """
    if not is_mla_epilogue_quant_opt_enabled() or torch.compiler.is_compiling():
        return None
    sfa_cls = type(sfa_impl)
    if (
        _SFA_IMPL_CLS is None
        or sfa_cls is not _SFA_IMPL_CLS
        or getattr(sfa_cls, "_q_proj_and_k_up_proj", None) is not _ORIG_SFA_Q_PROJ
        or "_q_proj_and_k_up_proj" in getattr(sfa_impl, "__dict__", {})
    ):
        return None
    if (
        not isinstance(q_normed, torch.Tensor)
        or q_normed.device.type != "npu"
        or q_normed.dim() != 2
        or q_normed.numel() <= 0
        or q_normed.dtype not in (torch.bfloat16, torch.float16)
        or q_normed.requires_grad
    ):
        return None
    runtime_has_indexer = bool(getattr(sfa_impl, "runtime_has_indexer", False))
    skip_topk = bool(getattr(sfa_impl, "skip_topk", False))
    if not (runtime_has_indexer and not skip_topk):
        return None
    q_proj = getattr(sfa_impl, "q_proj", None)
    if not is_w8a8_int8_prepared_linear_eligible(q_proj):
        return None
    if not is_audited_kpool_indexer_ready(getattr(sfa_impl, "indexer", None), need_wq_b=True):
        return None
    qm = q_proj.quant_method
    inner_qm = getattr(qm, "quant_method", qm)
    prepared = inner_qm.prepare_input_for_overlap(q_proj, q_normed)
    if (
        not isinstance(prepared, PreparedLinearInput)
        or prepared.scale is None
        or prepared.quantized.ndim != 2
        or prepared.scale.ndim != 1
        or prepared.quantized.shape[0] != q_normed.shape[0]
        or prepared.scale.shape[0] != q_normed.shape[0]
    ):
        return None
    return prepared


def prepare_qc_norm_and_quant(
    sfa_impl: Any,
    q_c: torch.Tensor,
) -> torch.Tensor | PreparedLinearInput:
    """Normalize ``q_c`` once and share dynamic int8 quantization when eligible."""
    q_normed = sfa_impl.q_a_layernorm(q_c)
    prepared = prepare_shared_qc_quant(sfa_impl, q_normed)
    return prepared if prepared is not None else q_normed


def apply_prepared_w8a8_linear(
    layer: Any,
    prepared: PreparedLinearInput,
    *,
    num_tokens: int | None = None,
) -> torch.Tensor:
    """Apply a dynamic int8 linear layer directly to a ``PreparedLinearInput``."""
    if (
        not isinstance(prepared, PreparedLinearInput)
        or prepared.scale is None
        or prepared.quantized.ndim != 2
        or prepared.scale.ndim != 1
        or prepared.scale.shape[0] != prepared.quantized.shape[0]
    ):
        raise TypeError("apply_prepared_w8a8_linear requires 2D PreparedLinearInput with aligned 1D non-None scale.")
    if num_tokens is not None:
        if num_tokens == 0:
            out_dim = int(getattr(layer, "output_size_per_partition", getattr(layer, "output_size", 0)))
            return prepared.quantized.new_empty((0, out_dim), dtype=prepared.output_dtype)
        if num_tokens != prepared.quantized.shape[0]:
            prepared = PreparedLinearInput(
                prepared.quantized[:num_tokens],
                prepared.scale[:num_tokens],
                prepared.output_dtype,
            )
    return layer.quant_method.apply(layer, prepared, bias=None)


def record_qc_stream(q_c: torch.Tensor | PreparedLinearInput, stream: Any) -> None:
    """Record ``stream`` on either a raw ``q_c`` tensor or both tensors of ``PreparedLinearInput``."""
    if isinstance(q_c, PreparedLinearInput):
        q_c.quantized.record_stream(stream)
        if q_c.scale is not None:
            q_c.scale.record_stream(stream)
    else:
        q_c.record_stream(stream)
