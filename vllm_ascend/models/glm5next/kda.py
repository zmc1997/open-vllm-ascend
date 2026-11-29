# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA layer with separate convolutions and a bounded safe gate."""

import functools
import logging
import weakref

import torch
import torch.distributed as dist
import torch.nn.modules.module as _torch_nn_module
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import divide
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

import vllm_ascend.envs as ascend_envs
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.distributed.parallel_state import get_otp_group
from vllm_ascend.models.glm5next.config import Glm5NextConfig
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.models.glm5next.ops.direct_kda_3in1_a3 import (
    is_direct_kda_3in1_enabled,
    preload_direct_kda_3in1_ext,
    try_direct_kda_3in1,
)
from vllm_ascend.models.glm5next.ops.kda import KDA_MAX_RECURRENT_TOKENS, chunk_kda, recurrent_kda
from vllm_ascend.ops.gdn_attn_builder import AscendGDNHostMetadataBackend
from vllm_ascend.ops.linear import AscendColumnParallelLinear, AscendUnquantizedLinearMethod
from vllm_ascend.utils import get_potential_max_tokens, oproj_tp_enable


try:
    from vllm.logger import logger
except ImportError:
    logger = logging.getLogger(__name__)

_KDA_CAPTURE_LOGGED: set[tuple[str, str]] = set()
_ORIG_COL_LINEAR_SPECS: dict[type, tuple[object, type | None]] = {
    ColumnParallelLinear: (ColumnParallelLinear.forward, None),
    AscendColumnParallelLinear: (AscendColumnParallelLinear.forward, ColumnParallelLinear),
}
_ORIG_UNQUANT_METHOD_APPLIES: dict[type, object] = {
    UnquantizedLinearMethod: UnquantizedLinearMethod.apply,
    AscendUnquantizedLinearMethod: AscendUnquantizedLinearMethod.apply,
}


def _log_kda_capture_once(kind: str, status: str) -> None:
    if len(_KDA_CAPTURE_LOGGED) >= 32:
        return
    key = (kind, status)
    if key in _KDA_CAPTURE_LOGGED:
        return
    logger.info("glm5next_kda capture %s: %s", kind, status)
    _KDA_CAPTURE_LOGGED.add(key)


def _is_kda_fg_bmm_enabled() -> bool:
    """Return whether merged linear attention f_b_proj/g_b_proj batched matmul is enabled."""
    return bool(ascend_envs.VLLM_ASCEND_KDA_FG_BMM)


class _Glm5NextMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with multiple replicated output shards.

    Extends K3's ``_KimiGDNMergedColumnParallelLinear`` to support two
    replicated shards (f_a, g_a) instead of one. Pre-multiplies each
    replicated entry's output_size by tp_size so the per-rank shard
    divides back to the full size, and forces tp_rank=0 during weight
    loading for replicated shards.
    """

    # Owned by the base class; declared here so the temporary override in the
    # weight loaders below does not read the attribute before its type is known.
    tp_rank: int

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = set(replicated_shard_ids)
        output_sizes = output_sizes.copy()
        for sid in self.replicated_shard_ids:
            output_sizes[sid] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader_v2(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank


class Glm5NextLinearAttention(GatedDeltaNetAttention):
    head_dim: int
    num_heads: int
    conv_size: int

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(self.model_config.dtype, self.cache_config.mamba_cache_dtype)

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # conv_state width must include num_spec so the spec-decode conv update
        # (AscendC causal-conv with num_accepted_tokens) can
        # slide the window across the draft-verify tokens without reading past
        # the allocated width. Matches qwen_gdn_linear_attn.get_state_shape.
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def __init__(
        self,
        config: Glm5NextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        # KDA projections remain BF16 because fp8 checkpoints omit their scales.
        saved_quant_config = vllm_config.quant_config
        try:
            vllm_config.quant_config = None
            super().__init__(config, vllm_config, prefix)
        finally:
            vllm_config.quant_config = saved_quant_config

        if config.linear_head_dim != 128 or vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("GLM AscendC KDA requires BF16 activations and head_dim=128.")
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        if num_spec + 1 > KDA_MAX_RECURRENT_TOKENS:
            raise ValueError("GLM AscendC KDA supports at most seven speculative tokens.")
        if not 2 <= config.linear_conv_kernel_dim <= 4:
            raise ValueError("GLM AscendC causal-conv requires a kernel width in [2, 4].")
        if num_spec and config.linear_conv_kernel_dim != 4:
            raise ValueError("GLM AscendC causal-conv requires kernel width=4 for MTP.")
        if not -5 <= config.linear_lower_bound < 0:
            raise ValueError("GLM AscendC KDA requires linear_lower_bound in [-5, 0).")
        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.conv_size = config.linear_conv_kernel_dim
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)

        projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(projection_size, self.tp_size)

        # Merge q, k, v, b, f_a, g_a projections into one GEMM (6→1 launches).
        # Order matches checkpoint's fused_qkvbfg_a_proj convention.
        # Shards 4 (f_a) and 5 (g_a) are replicated across TP ranks.
        self.in_proj_qkvbfg_a = _Glm5NextMergedColumnParallelLinear(
            self.hidden_size,
            [
                projection_size,  # q (shard 0)
                projection_size,  # k (shard 1)
                projection_size,  # v (shard 2)
                self.num_heads,  # b (shard 3)
                self.head_dim,  # f_a (shard 4, replicated)
                self.head_dim,  # g_a (shard 5, replicated)
            ],
            replicated_shard_ids=(4, 5),
            tp_size=self.tp_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvbfg_a",
        )

        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(torch.empty(divide(projection_size, self.tp_size), dtype=torch.float32))

        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.q_conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.q_conv1d",
        )
        self.k_conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.k_conv1d",
        )
        self.v_conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.v_conv1d",
        )
        # unsqueeze to fit conv1d weights shape into the linear weights shape.
        # Can't do this in `weight_loader` since it already exists in
        # `ColumnParallelLinear` and `set_weight_attrs`
        # doesn't allow to override it
        self.q_conv1d.weight.data = self.q_conv1d.weight.data.unsqueeze(1)
        self.k_conv1d.weight.data = self.k_conv1d.weight.data.unsqueeze(1)
        self.v_conv1d.weight.data = self.v_conv1d.weight.data.unsqueeze(1)
        # Registered non-persistent merged q|k|v convolution weight buffer so
        # level-2 sleep restores it via named_buffers() and RL weight reloads
        # refresh it in place without breaking captured static graphs.
        self.register_buffer("_merged_conv_weight", None, persistent=False)
        self._merged_conv_weight_key: tuple | None = None
        self._merged_conv_param_refs: tuple[weakref.ref, weakref.ref, weakref.ref] | None = None
        self._wrap_conv_weight_loaders()

        self.A_log = nn.Parameter(torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32))
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(2)})

        self.g_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.g_b_proj",
        )
        # Registered non-persistent merged [2, head_dim, local_projection_size] weight
        # buffer for f_b_proj + g_b_proj batched matrix multiplication.
        self.register_buffer("_merged_fg_b_weight", None, persistent=False)
        self._merged_fg_b_weights: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}
        self._merged_fg_b_weight_keys: dict[tuple[torch.dtype, torch.device], tuple | None] = {}
        self._merged_fg_b_param_refs: dict[tuple[torch.dtype, torch.device], tuple[weakref.ref, weakref.ref]] = {}
        if _is_kda_fg_bmm_enabled():
            self._wrap_fg_b_weight_loaders()
        # Resolve FLA only when building the model, after device initialization.
        from vllm_ascend.utils import register_ascend_fla_customop

        register_ascend_fla_customop()
        from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
        self.o_proj = RowParallelLinear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # Checkpoints store A_log as 1-D; the model parameter is 4-D.
        def _a_log_weight_loader(param, loaded_weight):
            if loaded_weight.dim() == 1:
                loaded_weight = loaded_weight.view([1, 1, -1, 1])
            return sharded_weight_loader(2)(param, loaded_weight)

        self.A_log.weight_loader = _a_log_weight_loader

        # GLM-5.3-Flash uses a bounded sigmoid gate instead of the default
        # unbounded softplus gate.
        self.kda_lower_bound = config.linear_lower_bound
        # Process-global conv-state layout, resolved once here instead of on
        # every _forward call (it reads an env-derived flag each time).
        self._conv_state_dim_first = is_conv_state_dim_first()
        if is_direct_kda_3in1_enabled():
            preload_direct_kda_3in1_ext()

    @staticmethod
    def _safe_tensor_version(tensor: torch.Tensor) -> int | None:
        return None if tensor.is_inference() else tensor._version

    @staticmethod
    def _probe_stream_capturing(device: torch.device) -> bool | None:
        """Return True if capturing, False if not capturing, or None if unknown."""
        if device.type != "npu":
            return False
        fc_unknown = False
        try:
            fwd_ctx = get_forward_context()
            if getattr(fwd_ctx, "capturing", False):
                return True
        except (AssertionError, ImportError):
            pass
        except Exception:
            fc_unknown = True
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is None:
            return None if fc_unknown else False
        is_init = getattr(npu_mod, "is_initialized", None)
        if callable(is_init):
            try:
                if not is_init():
                    return None if fc_unknown else False
            except Exception:
                return None
        cap_fn = getattr(npu_mod, "is_current_stream_capturing", None)
        if not callable(cap_fn):
            return None if fc_unknown else False
        dev_ctx = getattr(npu_mod, "device", None)
        try:
            if callable(dev_ctx):
                with dev_ctx(device):
                    if bool(cap_fn()):
                        return True
            elif bool(cap_fn()):
                return True
        except Exception:
            return None
        return None if fc_unknown else False

    @staticmethod
    def _is_stream_capturing(device: torch.device) -> bool:
        return Glm5NextLinearAttention._probe_stream_capturing(device) is not False

    @staticmethod
    def _get_existing_callable(obj: object, attr: str):
        if attr in getattr(obj, "__dict__", {}) or hasattr(type(obj), attr):
            fn = getattr(obj, attr, None)
            if callable(fn):
                return fn
        return None

    @staticmethod
    def _is_loader_wrapped(fn: object, owner_id: int, attr_name: str) -> bool:
        owners = getattr(fn, attr_name, None)
        return isinstance(owners, frozenset) and owner_id in owners

    @staticmethod
    def _conv_weight_2d(module: nn.Module) -> torch.Tensor:
        w = module.weight
        return w.view(w.size(0), w.size(2))

    @classmethod
    def _make_conv_key(
        cls,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        v_w: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[tuple, bool]:
        qv = cls._safe_tensor_version(q_w)
        kv = cls._safe_tensor_version(k_w)
        vv = cls._safe_tensor_version(v_w)
        key = (
            q_w.data_ptr(),
            qv,
            tuple(q_w.stride()),
            int(q_w.storage_offset()),
            k_w.data_ptr(),
            kv,
            tuple(k_w.stride()),
            int(k_w.storage_offset()),
            v_w.data_ptr(),
            vv,
            tuple(v_w.stride()),
            int(v_w.storage_offset()),
            dtype,
            device,
        )
        return key, (qv is None or kv is None or vv is None)

    def _build_merged_conv_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return (
            torch.cat(
                [
                    self._conv_weight_2d(self.q_conv1d),
                    self._conv_weight_2d(self.k_conv1d),
                    self._conv_weight_2d(self.v_conv1d),
                ],
                dim=0,
            )
            .transpose(0, 1)
            .to(dtype=dtype)
            .contiguous()
        )

    def _wrap_conv_weight_loaders(self) -> None:
        owner_id = id(self)
        marker = "_kda_conv_owners"
        for proj in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
            for target_obj in (getattr(proj, "weight", None), proj):
                if target_obj is None:
                    continue
                for attr in ("weight_loader", "weight_loader_v2"):
                    orig_loader = self._get_existing_callable(target_obj, attr)
                    if orig_loader is None or self._is_loader_wrapped(orig_loader, owner_id, marker):
                        continue
                    prev_owners = getattr(orig_loader, marker, None)
                    owners = frozenset((*(prev_owners if isinstance(prev_owners, frozenset) else ()), owner_id))

                    @functools.wraps(orig_loader)
                    def _wrapped_conv_loader(*args, _orig=orig_loader, **kwargs):
                        res = _orig(*args, **kwargs)
                        self._refresh_merged_conv_weight_inplace()
                        return res

                    setattr(_wrapped_conv_loader, marker, owners)
                    try:
                        setattr(target_obj, attr, _wrapped_conv_loader)
                    except (AttributeError, TypeError):
                        pass

            qm = getattr(proj, "quant_method", None)
            orig_pwal = self._get_existing_callable(qm, "process_weights_after_loading") if qm is not None else None
            if orig_pwal is not None and not self._is_loader_wrapped(orig_pwal, owner_id, marker):
                prev_owners = getattr(orig_pwal, marker, None)
                owners = frozenset((*(prev_owners if isinstance(prev_owners, frozenset) else ()), owner_id))

                @functools.wraps(orig_pwal)
                def _wrapped_conv_pwal(layer, *args, _orig=orig_pwal, **kwargs):
                    res = _orig(layer, *args, **kwargs)
                    if layer is self.q_conv1d or layer is self.k_conv1d or layer is self.v_conv1d:
                        self._refresh_merged_conv_weight_inplace()
                    return res

                setattr(_wrapped_conv_pwal, marker, owners)
                try:
                    setattr(qm, "process_weights_after_loading", _wrapped_conv_pwal)
                except (AttributeError, TypeError):
                    pass

    def _ensure_conv_loaders_wrapped(self) -> None:
        owner_id = id(self)
        marker = "_kda_conv_owners"
        for proj in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
            for target_obj in (getattr(proj, "weight", None), proj):
                if target_obj is None:
                    continue
                for attr in ("weight_loader", "weight_loader_v2"):
                    fn = self._get_existing_callable(target_obj, attr)
                    if fn is not None and not self._is_loader_wrapped(fn, owner_id, marker):
                        self._wrap_conv_weight_loaders()
                        self._merged_conv_weight_key = None
                        return
            qm = getattr(proj, "quant_method", None)
            pwal = self._get_existing_callable(qm, "process_weights_after_loading") if qm is not None else None
            if pwal is not None and not self._is_loader_wrapped(pwal, owner_id, marker):
                self._wrap_conv_weight_loaders()
                self._merged_conv_weight_key = None
                return

    def _refresh_merged_conv_weight_inplace(self) -> None:
        self._ensure_conv_loaders_wrapped()
        buf = self._merged_conv_weight
        if buf is None or buf.is_inference():
            self._merged_conv_weight_key = None
            return
        q_w = getattr(self.q_conv1d, "weight", None)
        k_w = getattr(self.k_conv1d, "weight", None)
        v_w = getattr(self.v_conv1d, "weight", None)
        if not (
            isinstance(q_w, torch.Tensor)
            and isinstance(k_w, torch.Tensor)
            and isinstance(v_w, torch.Tensor)
            and q_w.device == buf.device
            and k_w.device == buf.device
            and v_w.device == buf.device
        ):
            self._merged_conv_weight_key = None
            return
        if self._is_stream_capturing(buf.device):
            self._merged_conv_weight_key = None
            return
        with torch.inference_mode(False), torch.no_grad():
            merged_src = self._build_merged_conv_weight(buf.dtype)
            if merged_src.shape != buf.shape or merged_src.device != buf.device:
                self._merged_conv_weight_key = None
                return
            buf.copy_(merged_src)
        full_key, _ = self._make_conv_key(q_w, k_w, v_w, buf.dtype, buf.device)
        self._merged_conv_weight_key = full_key
        self._merged_conv_param_refs = (weakref.ref(q_w), weakref.ref(k_w), weakref.ref(v_w))

    def _get_merged_conv_weight(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        self._ensure_conv_loaders_wrapped()
        q_w = self.q_conv1d.weight
        k_w = self.k_conv1d.weight
        v_w = self.v_conv1d.weight
        if torch.compiler.is_compiling():
            return self._build_merged_conv_weight(dtype)
        full_key, _ = self._make_conv_key(q_w, k_w, v_w, dtype, device)
        buf = self._merged_conv_weight
        refs = self._merged_conv_param_refs
        refs_match = refs is not None and refs[0]() is q_w and refs[1]() is k_w and refs[2]() is v_w
        expected_shape = (q_w.size(2), q_w.size(0) + k_w.size(0) + v_w.size(0))
        valid_buf = (
            buf is not None
            and not buf.is_inference()
            and buf.shape == expected_shape
            and buf.dtype == dtype
            and buf.device == device
        )
        if valid_buf and self._merged_conv_weight_key == full_key and refs_match:
            return buf
        cap_state = self._probe_stream_capturing(device)
        if cap_state is not False:
            if cap_state is True:
                _log_kda_capture_once("conv_cache", "miss_rebuild_in_capture")
            return self._build_merged_conv_weight(dtype)
        with torch.inference_mode(False), torch.no_grad():
            merged_src = self._build_merged_conv_weight(dtype)
            if valid_buf:
                buf.copy_(merged_src)
            else:
                buf = merged_src
                self.register_buffer("_merged_conv_weight", buf, persistent=False)
        self._merged_conv_weight_key = full_key
        self._merged_conv_param_refs = (weakref.ref(q_w), weakref.ref(k_w), weakref.ref(v_w))
        return buf

    @classmethod
    def _make_fg_b_key(
        cls, f_w: torch.Tensor, g_w: torch.Tensor
    ) -> tuple[
        tuple[
            int,
            int | None,
            tuple[int, ...],
            int,
            int,
            int | None,
            tuple[int, ...],
            int,
            torch.dtype,
            torch.device,
        ],
        bool,
    ]:
        f_ver = cls._safe_tensor_version(f_w)
        g_ver = cls._safe_tensor_version(g_w)
        key = (
            f_w.data_ptr(),
            f_ver,
            tuple(f_w.stride()),
            int(f_w.storage_offset()),
            g_w.data_ptr(),
            g_ver,
            tuple(g_w.stride()),
            int(g_w.storage_offset()),
            f_w.dtype,
            f_w.device,
        )
        return key, (f_ver is None or g_ver is None)

    @staticmethod
    def _copy_fg_weights_into(merged: torch.Tensor, f_w: torch.Tensor, g_w: torch.Tensor) -> None:
        with torch.inference_mode(False), torch.no_grad():
            merged[0].copy_(f_w.t())
            merged[1].copy_(g_w.t())

    def _invalidate_fg_b_keys(
        self, keep_slot: tuple[torch.dtype, torch.device] | None = None
    ) -> None:
        keys = getattr(self, "_merged_fg_b_weight_keys", None)
        if isinstance(keys, dict):
            for slot in list(keys.keys()):
                if slot != keep_slot:
                    keys[slot] = None
        refs = getattr(self, "_merged_fg_b_param_refs", None)
        if isinstance(refs, dict):
            for slot in list(refs.keys()):
                if slot != keep_slot:
                    refs.pop(slot, None)

    def _params_match_slot(
        self, slot: tuple[torch.dtype, torch.device], f_w: torch.Tensor, g_w: torch.Tensor
    ) -> bool:
        refs = getattr(self, "_merged_fg_b_param_refs", None)
        if not isinstance(refs, dict):
            return False
        pair = refs.get(slot)
        if pair is None:
            return False
        return pair[0]() is f_w and pair[1]() is g_w

    def _record_slot_param_refs(
        self, slot: tuple[torch.dtype, torch.device], f_w: torch.Tensor, g_w: torch.Tensor
    ) -> None:
        refs = getattr(self, "_merged_fg_b_param_refs", None)
        if not isinstance(refs, dict):
            refs = {}
            self._merged_fg_b_param_refs = refs
        refs[slot] = (weakref.ref(f_w), weakref.ref(g_w))

    def _invalidate_if_weights_mismatched(self) -> None:
        f_w = getattr(self.f_b_proj, "weight", None)
        g_w = getattr(self.g_b_proj, "weight", None)
        if not (isinstance(f_w, torch.Tensor) and isinstance(g_w, torch.Tensor)):
            self._invalidate_fg_b_keys()
            return
        if f_w.dtype != g_w.dtype or f_w.device != g_w.device:
            self._invalidate_fg_b_keys()
            return
        slot = (f_w.dtype, f_w.device)
        keys = getattr(self, "_merged_fg_b_weight_keys", None)
        cached_key = keys.get(slot) if isinstance(keys, dict) else None
        full_key, has_inf = self._make_fg_b_key(f_w, g_w)
        if has_inf or cached_key != full_key or not self._params_match_slot(slot, f_w, g_w):
            self._invalidate_fg_b_keys()

    def _ensure_fg_b_loaders_wrapped(self) -> bool:
        owner_id = id(self)
        marker = "_kda_fg_bmm_owners"
        for proj in (self.f_b_proj, self.g_b_proj):
            for target_obj in (getattr(proj, "weight", None), proj):
                if target_obj is None:
                    continue
                for attr in ("weight_loader", "weight_loader_v2"):
                    fn = self._get_existing_callable(target_obj, attr)
                    if fn is not None and not self._is_loader_wrapped(fn, owner_id, marker):
                        self._wrap_fg_b_weight_loaders()
                        self._invalidate_fg_b_keys()
                        return True
            qm = getattr(proj, "quant_method", None)
            pwal = self._get_existing_callable(qm, "process_weights_after_loading") if qm is not None else None
            if pwal is not None and not self._is_loader_wrapped(pwal, owner_id, marker):
                self._wrap_fg_b_weight_loaders()
                self._invalidate_fg_b_keys()
                return True
        return False

    def _wrap_fg_b_weight_loaders(self) -> None:
        owner_id = id(self)
        marker = "_kda_fg_bmm_owners"
        for proj in (self.f_b_proj, self.g_b_proj):
            for target_obj in (getattr(proj, "weight", None), proj):
                if target_obj is None:
                    continue
                for attr in ("weight_loader", "weight_loader_v2"):
                    orig_loader = self._get_existing_callable(target_obj, attr)
                    if orig_loader is None or self._is_loader_wrapped(orig_loader, owner_id, marker):
                        continue
                    prev_owners = getattr(orig_loader, marker, None)
                    owners = frozenset((*(prev_owners if isinstance(prev_owners, frozenset) else ()), owner_id))

                    @functools.wraps(orig_loader)
                    def _wrapped_loader(*args, _orig=orig_loader, **kwargs):
                        res = _orig(*args, **kwargs)
                        self._refresh_merged_fg_b_weight_inplace()
                        return res

                    setattr(_wrapped_loader, marker, owners)
                    try:
                        setattr(target_obj, attr, _wrapped_loader)
                    except (AttributeError, TypeError):
                        pass

            qm = getattr(proj, "quant_method", None)
            orig_pwal = self._get_existing_callable(qm, "process_weights_after_loading") if qm is not None else None
            if orig_pwal is not None and not self._is_loader_wrapped(orig_pwal, owner_id, marker):
                prev_owners = getattr(orig_pwal, marker, None)
                owners = frozenset((*(prev_owners if isinstance(prev_owners, frozenset) else ()), owner_id))

                @functools.wraps(orig_pwal)
                def _wrapped_pwal(layer, *args, _orig=orig_pwal, **kwargs):
                    res = _orig(layer, *args, **kwargs)
                    if layer is self.f_b_proj or layer is self.g_b_proj:
                        self._refresh_merged_fg_b_weight_inplace()
                    return res

                setattr(_wrapped_pwal, marker, owners)
                try:
                    setattr(qm, "process_weights_after_loading", _wrapped_pwal)
                except (AttributeError, TypeError):
                    pass

    def _refresh_merged_fg_b_weight_inplace(self) -> None:
        buffers = getattr(self, "_merged_fg_b_weights", None)
        has_buffers = isinstance(buffers, dict) and bool(buffers)
        enabled = _is_kda_fg_bmm_enabled()
        if not enabled and not has_buffers:
            # Cold-start disabled: never wrap loaders or submit device copies.
            self._invalidate_fg_b_keys()
            return
        if enabled:
            self._ensure_fg_b_loaders_wrapped()
        if not has_buffers:
            self._invalidate_fg_b_keys()
            return
        keys = getattr(self, "_merged_fg_b_weight_keys", None)
        if not isinstance(keys, dict):
            keys = {}
            self._merged_fg_b_weight_keys = keys
        f_w = getattr(self.f_b_proj, "weight", None)
        g_w = getattr(self.g_b_proj, "weight", None)
        expected_shape = (self.local_projection_size, self.head_dim)
        target_shape = (2, self.head_dim, self.local_projection_size)
        if (
            isinstance(f_w, torch.Tensor)
            and isinstance(g_w, torch.Tensor)
            and f_w.shape == expected_shape
            and g_w.shape == expected_shape
            and f_w.dtype == g_w.dtype
            and f_w.device == g_w.device
        ):
            # Never record a buffer copy_ into an active static graph stream capture.
            if self._is_stream_capturing(f_w.device):
                self._invalidate_fg_b_keys()
                return
            slot = (f_w.dtype, f_w.device)
            self._invalidate_fg_b_keys(keep_slot=slot)
            merged = buffers.get(slot)
            if (
                merged is not None
                and not merged.is_inference()
                and merged.shape == target_shape
                and merged.dtype == f_w.dtype
                and merged.device == f_w.device
            ):
                # Refresh existing buffers in place even when toggled off so
                # previously captured static graphs never read stale weights.
                self._copy_fg_weights_into(merged, f_w, g_w)
                full_key, has_inf = self._make_fg_b_key(f_w, g_w)
                keys[slot] = None if has_inf else full_key
                self._record_slot_param_refs(slot, f_w, g_w)
                self.register_buffer("_merged_fg_b_weight", merged, persistent=False)
            else:
                keys[slot] = None
        else:
            self._invalidate_fg_b_keys()

    def refresh_merged_fg_b_weight(self) -> None:
        self._refresh_merged_fg_b_weight_inplace()

    def prepare_kda_weight_caches(self, dtype: torch.dtype | None = None) -> None:
        """Pre-build or refresh merged conv and FG-BMM weight caches after load_weights.

        Registers only non-persistent module buffers (sleep(level=2) safe) and skips
        meta devices or active stream capture so graph capture always hits warm caches.
        """
        q_w = getattr(getattr(self, "q_conv1d", None), "weight", None)
        k_w = getattr(getattr(self, "k_conv1d", None), "weight", None)
        v_w = getattr(getattr(self, "v_conv1d", None), "weight", None)
        if (
            isinstance(q_w, torch.Tensor)
            and isinstance(k_w, torch.Tensor)
            and isinstance(v_w, torch.Tensor)
            and q_w.device.type != "meta"
            and q_w.device == k_w.device == v_w.device
            and not self._is_stream_capturing(q_w.device)
        ):
            target_dtype = dtype
            if target_dtype is None:
                in_w = getattr(getattr(self, "in_proj_qkvbfg_a", None), "weight", None)
                f_w_hint = getattr(getattr(self, "f_b_proj", None), "weight", None)
                for cand in (f_w_hint, in_w):
                    if isinstance(cand, torch.Tensor) and cand.dtype in (
                        torch.bfloat16,
                        torch.float16,
                        torch.float32,
                    ):
                        target_dtype = cand.dtype
                        break
                if target_dtype is None:
                    target_dtype = torch.bfloat16 if q_w.device.type == "npu" else q_w.dtype
            self._get_merged_conv_weight(target_dtype, q_w.device)

        f_w = getattr(getattr(self, "f_b_proj", None), "weight", None)
        g_w = getattr(getattr(self, "g_b_proj", None), "weight", None)
        if _is_kda_fg_bmm_enabled():
            if (
                isinstance(f_w, torch.Tensor)
                and isinstance(g_w, torch.Tensor)
                and f_w.device.type == "npu"
                and f_w.device == g_w.device
                and f_w.dtype == torch.bfloat16
                and g_w.dtype == torch.bfloat16
                and not self._is_stream_capturing(f_w.device)
            ):
                self._get_merged_fg_b_weight(f_w.dtype, f_w.device)
        elif getattr(self, "_merged_fg_b_weights", None):
            self._refresh_merged_fg_b_weight_inplace()

    @staticmethod
    def _is_standard_unquant_col_linear(proj: object) -> bool:
        p_cls = type(proj)
        spec = _ORIG_COL_LINEAR_SPECS.get(p_cls)
        if spec is None:
            return False
        orig_fwd, base_cls = spec
        if getattr(p_cls, "forward", None) is not orig_fwd:
            return False
        if base_cls is not None and getattr(base_cls, "forward", None) is not _ORIG_COL_LINEAR_SPECS[base_cls][0]:
            return False
        if (
            "forward" in getattr(proj, "__dict__", {})
            or getattr(proj, "_compiled_call_impl", None) is not None
            or bool(getattr(proj, "_forward_hooks", None))
            or bool(getattr(proj, "_forward_pre_hooks", None))
            or bool(_torch_nn_module._global_forward_hooks)
            or bool(_torch_nn_module._global_forward_pre_hooks)
            or getattr(proj, "base_layer", None) is not None
            or hasattr(proj, "punica_wrapper")
            or getattr(proj, "bias", None) is not None
            or getattr(proj, "return_bias", True) is not True
            or getattr(proj, "gather_output", False)
            or getattr(proj, "precast_fp32_weight", False)
            or getattr(proj, "custom_op", None) is not None
        ):
            return False
        qm = getattr(proj, "quant_method", None)
        if qm is None:
            return False
        q_cls = type(qm)
        orig_apply = _ORIG_UNQUANT_METHOD_APPLIES.get(q_cls)
        if (
            orig_apply is None
            or getattr(q_cls, "apply", None) is not orig_apply
            or "apply" in getattr(qm, "__dict__", {})
        ):
            return False
        return True

    def _get_merged_fg_b_weight(
        self,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if torch.compiler.is_compiling():
            return None
        enabled = _is_kda_fg_bmm_enabled()
        buffers = getattr(self, "_merged_fg_b_weights", None)
        if not enabled:
            if isinstance(buffers, dict) and buffers:
                self._invalidate_if_weights_mismatched()
            return None

        self._ensure_fg_b_loaders_wrapped()

        if dtype != torch.bfloat16 or device.type != "npu":
            self._invalidate_fg_b_keys()
            return None

        f_proj = self.f_b_proj
        g_proj = self.g_b_proj
        if not (
            self._is_standard_unquant_col_linear(f_proj)
            and self._is_standard_unquant_col_linear(g_proj)
        ):
            self._invalidate_fg_b_keys()
            return None
        f_w = getattr(f_proj, "weight", None)
        g_w = getattr(g_proj, "weight", None)
        expected_shape = (self.local_projection_size, self.head_dim)
        if (
            not isinstance(f_w, torch.Tensor)
            or not isinstance(g_w, torch.Tensor)
            or f_w.shape != expected_shape
            or g_w.shape != expected_shape
            or f_w.dtype != dtype
            or g_w.dtype != dtype
            or f_w.device != device
            or g_w.device != device
        ):
            self._invalidate_fg_b_keys()
            return None

        slot = (dtype, device)
        target_shape = (2, self.head_dim, self.local_projection_size)
        merged = buffers.get(slot) if isinstance(buffers, dict) else None
        keys = getattr(self, "_merged_fg_b_weight_keys", None)
        cached_key = keys.get(slot) if isinstance(keys, dict) else None
        full_key, has_inf = self._make_fg_b_key(f_w, g_w)
        if has_inf:
            # Unversioned inference tensors cannot prove weight freshness without
            # recopying on every forward; fall back directly to the two stock projections.
            self._invalidate_fg_b_keys()
            return None
        key_matches = (cached_key == full_key) and self._params_match_slot(slot, f_w, g_w)
        valid_buf = (
            merged is not None
            and not merged.is_inference()
            and merged.shape == target_shape
            and merged.dtype == dtype
            and merged.device == device
        )
        cap_state = self._probe_stream_capturing(device)
        if cap_state is not False:
            if (not valid_buf) or (not key_matches):
                if cap_state is True:
                    _log_kda_capture_once("fg_bmm", "miss_unwarmed_or_stale_in_capture")
                self._invalidate_fg_b_keys()
                return None
            if cap_state is True:
                _log_kda_capture_once("fg_bmm", "hit")
            return merged

        if (not valid_buf) or (not key_matches):
            if not isinstance(buffers, dict):
                buffers = {}
                self._merged_fg_b_weights = buffers
            if not isinstance(keys, dict):
                keys = {}
                self._merged_fg_b_weight_keys = keys
            if valid_buf:
                self._copy_fg_weights_into(merged, f_w, g_w)
            else:
                with torch.inference_mode(False), torch.no_grad():
                    merged = torch.empty(target_shape, dtype=dtype, device=device)
                    merged[0].copy_(f_w.t())
                    merged[1].copy_(g_w.t())
                buffers[slot] = merged
            self._invalidate_fg_b_keys(keep_slot=slot)
            keys[slot] = full_key
            self._record_slot_param_refs(slot, f_w, g_w)
            self.register_buffer("_merged_fg_b_weight", merged, persistent=False)
        return merged

    def get_attn_backend(self):
        return AscendGDNHostMetadataBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        # One merged GEMM for q, k, v, b, f_a, g_a (replaces 6 separate GEMMs).
        projected = self.in_proj_qkvbfg_a(hidden_states)[0]
        qkv_end = 3 * self.local_projection_size
        beta_end = qkv_end + self.local_num_heads
        expected_proj_dim = beta_end + 2 * self.head_dim
        if (
            num_tokens > 0
            and projected.ndim == 2
            and projected.shape[0] == num_tokens
            and projected.shape[1] == expected_proj_dim
        ):
            merged_fg_w = self._get_merged_fg_b_weight(projected.dtype, projected.device)
        else:
            merged_fg_w = None
            if getattr(self, "_merged_fg_b_weights", None):
                self._invalidate_if_weights_mismatched()
        if merged_fg_w is not None:
            qkv = projected[:, :qkv_end]
            beta_raw = projected[:, qkv_end:beta_end]
            beta = beta_raw.unsqueeze(0)
            # Zero-copy [2, num_tokens, head_dim] view consumed directly by batched
            # matrix multiplication without intermediate concatenation copies.
            fg_a = projected[:, beta_end:].reshape(num_tokens, 2, self.head_dim).transpose(0, 1)
            fg_out = torch.bmm(fg_a, merged_fg_w)
            g1 = fg_out[0].reshape(1, num_tokens, self.local_num_heads, self.head_dim)
            # Must stay 3D: rms_norm_gated reads H from g.shape[-2].
            g2 = fg_out[1].reshape(num_tokens, self.local_num_heads, self.head_dim)
        else:
            qkv, beta_raw, f_a, g_a = projected.split(
                [
                    qkv_end,
                    self.local_num_heads,
                    self.head_dim,
                    self.head_dim,
                ],
                dim=-1,
            )

            # Beta stays raw (bf16) here: the recurrent kernel sigmoids it in fp32
            # at load (SIGMOID_BETA), and only the chunked prefill path needs the
            # pre-computed fp32 sigmoid — computed lazily in _forward. Pure decode
            # / spec-verify steps then skip the separate sigmoid and its fp32
            # intermediate entirely.
            beta = beta_raw.unsqueeze(0)
            g1 = self.f_b_proj(f_a)[0]
            g1 = g1.reshape(1, -1, self.local_num_heads, self.head_dim)

            g_proj_states = self.g_b_proj(g_a)[0]
            # Must stay 3D: rms_norm_gated reads H from g.shape[-2].
            g2 = g_proj_states.reshape(-1, self.local_num_heads, self.head_dim)

        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        # Keep the layer's dispatch outside piecewise graph compilation.
        # When 3-in-1 fusion is enabled, pass g2 into _forward so BOTH the fused
        # kernel and the non-fused fallback write the final post-o_norm output
        # directly into core_attn_out with zero outer boolean branch across
        # piecewise graph replays.
        if is_direct_kda_3in1_enabled():
            self._forward(
                qkv_proj_states=qkv,
                g1=g1,
                beta=beta,
                core_attn_out=core_attn_out,
                g2=g2,
            )
        else:
            self._forward(
                qkv_proj_states=qkv,
                g1=g1,
                beta=beta,
                core_attn_out=core_attn_out,
            )
            core_attn_out = self.o_norm(core_attn_out, g2)
        core_attn_out = core_attn_out.reshape(core_attn_out.size(1), -1)
        return self._finalize_o_proj(core_attn_out)

    def _finalize_o_proj(self, attn_output: torch.Tensor) -> torch.Tensor:
        if not oproj_tp_enable():
            return self.o_proj(attn_output)[0]
        group = get_otp_group()
        tp_size = group.world_size
        chunk_size = self.o_proj.input_size_per_partition
        num_tokens = attn_output.shape[0]
        capacity = get_potential_max_tokens()
        profile_tokens = 0
        if num_tokens > capacity:
            if get_forward_context().attn_metadata is not None:
                raise ValueError(f"KDA OProj TP token count exceeds decode capacity: {num_tokens} > {capacity}.")
            # Profiling keeps a full dummy batch, but still participates in OTP.
            profile_tokens = num_tokens
            attn_output = attn_output[:0]
            num_tokens = 0
        # DP ranks can replay different buckets; all four HCCL operands must stay fixed.
        if not hasattr(self, "_oproj_send_buf"):
            self._oproj_send_buf = attn_output.new_empty((tp_size, capacity, chunk_size))
            self._oproj_recv_buf = torch.empty_like(self._oproj_send_buf)
            self._oproj_reduce_buf = attn_output.new_empty((tp_size * capacity, self.o_proj.output_size))
            self._oproj_output_buf = attn_output.new_empty((capacity, self.o_proj.output_size))
        self._oproj_send_buf.zero_()
        self._oproj_send_buf[:, :num_tokens].copy_(attn_output.reshape(num_tokens, tp_size, chunk_size).transpose(0, 1))
        dist.all_to_all_single(self._oproj_recv_buf.view(-1), self._oproj_send_buf.view(-1), group=group.device_group)
        bias = None if group.rank_in_group > 0 or self.o_proj.skip_bias_add else self.o_proj.bias
        assert self.o_proj.quant_method is not None
        self._oproj_reduce_buf.copy_(
            self.o_proj.quant_method.apply(
                self.o_proj, self._oproj_recv_buf.view(tp_size * capacity, chunk_size), bias=bias
            )
        )
        dist.reduce_scatter_tensor(self._oproj_output_buf, self._oproj_reduce_buf, group=group.device_group)
        if profile_tokens:
            return self._oproj_output_buf.new_zeros((profile_tokens, self.o_proj.output_size))
        return self._oproj_output_buf[:num_tokens]

    @eager_break_during_capture
    def _forward(
        self,
        qkv_proj_states: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        g2: torch.Tensor | None = None,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        if attn_metadata_raw is None:
            core_attn_out.zero_()
            if g2 is not None:
                core_attn_out.copy_(self.o_norm(core_attn_out, g2))
            return

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            # Profile/warmup dummy runs may omit mamba-family metadata.
            core_attn_out.zero_()
            if g2 is not None:
                core_attn_out.copy_(self.o_norm(core_attn_out, g2))
            return
        assert isinstance(attn_metadata_narrowed, GDNAttentionMetadata)
        wait_for_kv_layer_from_connector(self.prefix)
        record_attention_compute_start()
        non_spec_query_start_loc = attn_metadata_narrowed.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata_narrowed.non_spec_state_indices_tensor  # noqa: E501
        num_actual_tokens = attn_metadata_narrowed.num_actual_tokens
        # Spec-decode metadata (all None when speculative decoding is disabled).
        spec_sequence_masks = attn_metadata_narrowed.spec_sequence_masks
        spec_query_start_loc = attn_metadata_narrowed.spec_query_start_loc
        spec_state_indices_tensor = attn_metadata_narrowed.spec_state_indices_tensor
        spec_token_indx = attn_metadata_narrowed.spec_token_indx
        non_spec_token_indx = attn_metadata_narrowed.non_spec_token_indx
        num_accepted_tokens = attn_metadata_narrowed.num_accepted_tokens
        num_spec_decodes = attn_metadata_narrowed.num_spec_decodes
        use_spec = spec_sequence_masks is not None and num_spec_decodes > 0
        # Safe-gate checkpoints use the bounded sigmoid variant.
        lower_bound = self.kda_lower_bound
        constant_caches = self.kv_cache

        qkv_proj_states = qkv_proj_states[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        (conv_state, recurrent_state) = constant_caches
        # AscendC consumes [cache, state_len, dim]. Preserve the original storage.
        # Layout is process-global and resolved once at init (see __init__).
        if self._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)

        # One merged short-conv over q|k|v instead of three separate calls. The
        # 1D conv is independent per channel, so concatenating q/k/v along the
        # channel dim preserves the independent q/k/v convolutions.
        conv_weights = self._get_merged_conv_weight(qkv_proj_states.dtype, qkv_proj_states.device)

        # Fused 3-in-1 Ascend 910C vector kernel on eligible pure spec-verify or pure decode steps.
        # Supports both unpadded and GDN graph-padded metadata (where conv_meta row count equals
        # graph_request_count >= active requests and padded tail rows have zero query length).
        if g2 is not None and attn_metadata_narrowed.num_prefills == 0:
            g2_actual = g2[:num_actual_tokens]
            fused_3in1: torch.Tensor | None = None
            if (
                use_spec
                and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
                and spec_token_indx is not None
                and spec_token_indx.numel() == num_actual_tokens
                and spec_query_start_loc is not None
                and spec_state_indices_tensor is not None
                and num_accepted_tokens is not None
                and attn_metadata_narrowed.spec_decode_metadata is not None
                and 0 <= self.num_spec <= 3
                and num_actual_tokens <= num_spec_decodes * (self.num_spec + 1)
            ):
                conv_meta = attn_metadata_narrowed.spec_decode_metadata.spec_causal_conv1d
                spec_num_rows = int(conv_meta.query_start_loc.shape[0]) - 1
                spec_ssm_needed = (
                    spec_num_rows
                    if spec_state_indices_tensor.dim() >= 2
                    else num_actual_tokens
                )
                if (
                    spec_num_rows >= num_spec_decodes
                    and spec_query_start_loc.shape[0] >= spec_num_rows + 1
                    and conv_meta.query_start_loc.data_ptr() == spec_query_start_loc.data_ptr()
                    and conv_meta.cache_indices.shape[0] == spec_num_rows
                    and spec_state_indices_tensor.shape[0] >= spec_ssm_needed
                    and conv_meta.num_accepted_tokens.shape[0] == spec_num_rows
                    and conv_meta.num_accepted_tokens.data_ptr() == num_accepted_tokens.data_ptr()
                ):
                    fused_3in1 = try_direct_kda_3in1(
                        qkv_proj_states,
                        conv_weights,
                        conv_state,
                        g1,
                        beta,
                        g2_actual,
                        recurrent_state,
                        conv_meta.query_start_loc,
                        conv_meta.cache_indices,
                        spec_state_indices_tensor[:spec_ssm_needed],
                        self.A_log,
                        self.dt_bias,
                        self.o_norm,
                        lower_bound=lower_bound,
                        num_accepted_tokens=conv_meta.num_accepted_tokens,
                        output_buffer=core_attn_out,
                        num_spec=self.num_spec,
                        max_seq_len_per_req=getattr(attn_metadata_narrowed, "spec_max_seq_len_per_req", None),
                    )
            elif (
                not use_spec
                and attn_metadata_narrowed.num_decodes > 0
                and num_actual_tokens == attn_metadata_narrowed.num_decode_tokens
                and num_actual_tokens == attn_metadata_narrowed.num_decodes
                and non_spec_query_start_loc is not None
                and non_spec_state_indices_tensor is not None
                and attn_metadata_narrowed.non_spec_decode_metadata is not None
            ):
                conv_meta = attn_metadata_narrowed.non_spec_decode_metadata.causal_conv1d
                num_dec = attn_metadata_narrowed.num_decodes
                dec_num_rows = int(conv_meta.query_start_loc.shape[0]) - 1
                dec_ssm_needed = (
                    dec_num_rows
                    if non_spec_state_indices_tensor.dim() >= 2
                    else num_actual_tokens
                )
                if (
                    dec_num_rows >= num_dec
                    and non_spec_query_start_loc.shape[0] >= dec_num_rows + 1
                    and conv_meta.query_start_loc.data_ptr() == non_spec_query_start_loc.data_ptr()
                    and conv_meta.cache_indices.shape[0] == dec_num_rows
                    and non_spec_state_indices_tensor.shape[0] >= dec_ssm_needed
                ):
                    fused_3in1 = try_direct_kda_3in1(
                        qkv_proj_states,
                        conv_weights,
                        conv_state,
                        g1,
                        beta,
                        g2_actual,
                        recurrent_state,
                        conv_meta.query_start_loc,
                        conv_meta.cache_indices,
                        non_spec_state_indices_tensor[:dec_ssm_needed],
                        self.A_log,
                        self.dt_bias,
                        self.o_norm,
                        lower_bound=lower_bound,
                        num_accepted_tokens=None,
                        output_buffer=core_attn_out,
                        num_spec=0,
                        max_seq_len_per_req=getattr(
                            attn_metadata_narrowed, "non_spec_decode_max_seq_len_per_req", None
                        ),
                        all_rows_active_single_token=(
                            dec_num_rows == num_dec
                            and getattr(attn_metadata_narrowed, "non_spec_decode_max_seq_len_per_req", None) == 1
                        ),
                    )
            if fused_3in1 is not None:
                maybe_save_kv_layer_to_connector("", [])
                return

        # Split projections / gating into spec (draft-verify) and non-spec token
        # groups when speculative decoding is active. Spec tokens carry
        # num_spec+1 recurrent-state columns each and are advanced with
        # num_accepted_tokens for rejection-sampling rollback; non-spec tokens
        # are one-per-request. Mirrors olmo_gdn_linear_attn.py. Projections are
        # [n, *] (token dim 0); g1/beta are [1, n, h, d] (token dim 1).
        if use_spec:
            # In a pure spec-verify step (no non-spec tokens) the metadata
            # builder sets spec_token_indx = arange(num_actual_tokens), making
            # the index_select calls below identity copies. Skip them on this
            # steady-state decode hot path. The outputs alias the inputs here;
            # the downstream conv/recurrent kernels read them without mutating
            # in place, so the aliasing is safe.
            if non_spec_token_indx is None or non_spec_token_indx.numel() == 0:
                qkv_spec = qkv_proj_states
                g1_spec = g1
                beta_spec = beta
            else:
                qkv_spec = qkv_proj_states.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
            if non_spec_token_indx is not None and non_spec_token_indx.numel() > 0:
                qkv_ns = qkv_proj_states.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
            else:
                qkv_ns = g1_ns = beta_ns = None
        else:
            qkv_spec = g1_spec = beta_spec = None
            qkv_ns, g1_ns, beta_ns = qkv_proj_states, g1, beta

        # --- causal conv1d: spec (draft-verify) path ---
        if use_spec:
            assert spec_state_indices_tensor is not None
            assert num_accepted_tokens is not None
            conv_meta = attn_metadata_narrowed.spec_decode_metadata.spec_causal_conv1d
            qkv_spec = causal_conv1d(
                qkv_spec,
                conv_weights,
                conv_state,
                conv_meta.query_start_loc,
                conv_meta.cache_indices,
                run_mode=1,
                num_accepted_tokens=conv_meta.num_accepted_tokens,
            )
            q_spec, k_spec, v_spec = qkv_spec.split(self.local_projection_size, dim=-1)

        # --- causal conv1d: non-spec path (prefill or plain decode) ---
        q_ns = k_ns = v_ns = None
        if attn_metadata_narrowed.num_prefills > 0:
            assert qkv_ns is not None
            conv_meta = attn_metadata_narrowed.non_spec_prefill_metadata.causal_conv1d
            qkv_ns = causal_conv1d(
                qkv_ns,
                conv_weights,
                conv_state,
                conv_meta.query_start_loc,
                conv_meta.cache_indices,
                run_mode=0,
                initial_state_mode=conv_meta.initial_state_mode,
            )
            q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)
        elif attn_metadata_narrowed.num_decodes > 0:
            assert non_spec_state_indices_tensor is not None
            conv_meta = attn_metadata_narrowed.non_spec_decode_metadata.causal_conv1d
            qkv_ns = causal_conv1d(
                qkv_ns,
                conv_weights,
                conv_state,
                conv_meta.query_start_loc,
                conv_meta.cache_indices,
                run_mode=1,
            )
            q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)

        def rearrange(x):
            return x.reshape(1, -1, self.local_num_heads, self.head_dim)

        # Pure decode writes the whole captured buffer, including padding.
        direct_output = (
            not use_spec and attn_metadata_narrowed.num_prefills == 0 and attn_metadata_narrowed.num_decodes > 0
        )
        # Pure speculative verification batches have contiguous identity token order
        # (0..N-1) and no non-speculative tokens, so recurrent_kda writes directly
        # into core_attn_out (including trailing zeroed padding) without index_copy_.
        direct_spec = (
            use_spec
            and q_ns is None
            and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
            and spec_token_indx is not None
            and spec_token_indx.numel() == q_spec.shape[0]
        )
        if not direct_output and not direct_spec:
            core_attn_out.zero_()
        if use_spec:
            spec_output = recurrent_kda(
                rearrange(q_spec),
                rearrange(k_spec),
                rearrange(v_spec),
                g1_spec,
                beta_spec,
                recurrent_state,
                spec_query_start_loc[: num_spec_decodes + 1],
                spec_state_indices_tensor,
                self.A_log,
                self.dt_bias,
                lower_bound,
                num_accepted_tokens,
                output_buffer=core_attn_out if direct_spec else None,
                max_seq_len_per_req=getattr(attn_metadata_narrowed, "spec_max_seq_len_per_req", None),
            )
            if not direct_spec:
                core_attn_out[0].index_copy_(0, spec_token_indx, spec_output[0])

        if q_ns is not None:
            q_ns, k_ns, v_ns = rearrange(q_ns), rearrange(k_ns), rearrange(v_ns)
            metadata = attn_metadata_narrowed
            decode_tokens = metadata.num_decode_tokens if metadata.num_prefills > 0 else q_ns.shape[1]
            output = None
            if metadata.num_decodes > 0:
                output = recurrent_kda(
                    q_ns[:, :decode_tokens],
                    k_ns[:, :decode_tokens],
                    v_ns[:, :decode_tokens],
                    g1_ns[:, :decode_tokens],
                    beta_ns[:, :decode_tokens],
                    recurrent_state,
                    non_spec_query_start_loc[: metadata.num_decodes + 1],
                    non_spec_state_indices_tensor,
                    self.A_log,
                    self.dt_bias,
                    lower_bound,
                    output_buffer=core_attn_out if direct_output else None,
                    max_seq_len_per_req=getattr(metadata, "non_spec_decode_max_seq_len_per_req", None),
                )
            if metadata.num_prefills > 0:
                prefill_output = chunk_kda(
                    q_ns[:, decode_tokens:],
                    k_ns[:, decode_tokens:],
                    v_ns[:, decode_tokens:],
                    g1_ns[:, decode_tokens:],
                    beta_ns[:, decode_tokens:],
                    recurrent_state,
                    metadata.prefill_state_indices,
                    metadata.prefill_has_initial_state,
                    metadata.non_spec_prefill_metadata.chunk,
                    self.A_log,
                    self.dt_bias,
                    lower_bound,
                )
                output = prefill_output if output is None else torch.cat((output, prefill_output), dim=1)
            assert output is not None
            if not direct_output:
                if use_spec:
                    core_attn_out[0].index_copy_(0, non_spec_token_indx, output[0])
                else:
                    core_attn_out[0, : output.shape[1]].copy_(output[0])
        if g2 is not None:
            core_attn_out.copy_(self.o_norm(core_attn_out, g2))
        maybe_save_kv_layer_to_connector("", [])
