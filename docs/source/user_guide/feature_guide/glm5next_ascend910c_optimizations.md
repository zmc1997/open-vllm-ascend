# GLM-5.3-Flash Ascend 910C Decode Optimizations

This guide describes the decode-latency optimizations integrated into `vllm-ascend` for GLM-5.3-Flash (GLM5Next hybrid Keyed Delta Attention and Sparse Flash Attention architecture) on Huawei Atlas A3 (Ascend 910C) NPUs, including source build instructions, recommended deployment configuration, verification, and rollback steps.

## Validated Baseline Environment

- **Base image / repository**: `quay.io/ascend/vllm-ascend:v0.30.0-a3` (Git base `c09d3e20b`)
- **Hardware**: Huawei Atlas A3 (`Ascend910_93*`, e.g., `Ascend910_9362` / `Ascend910_9391`)
- **Validated topology**: Disaggregated Prefill-Decode (1P3D, 64 ranks total):
  - Prefill: 1 node (`DP=4`, `TP=4`, `EP=16`) — keep stock defaults; do not enable decode-only switches unless explicitly intended.
  - Decode: 3 nodes (`DP=12`, `TP=4`, `EP=48`), W8A8 weights (`--quantization ascend`), `--kv-cache-dtype int8`, `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'`, `--speculative-config '{"num_speculative_tokens":3,"method":"glm5_next_mtp","enforce_eager":false}'`, `--additional-config '{"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true,"enable_shared_expert_dp":true,"enable_flashcomm1":true}'`, `VLLM_USE_V2_MODEL_RUNNER=0`.

## Overview

The optimizations reduce per-step kernel launch overhead, host-to-device staging copies, stream synchronization, and inter-operator memory traffic on standard and speculative decode paths.

### Automatic Optimizations (Always Active When Conditions Match)

These four lightweight Python/runtime optimizations require no environment variable and remain active whenever their safety guards match (setting the 11 opt-in flags below to `0` does **not** disable them):

1. **Shared-expert MoE combine**: Inherits vLLM's upstream `MoERunner.forward()` directly in `AscendMoERunner` (plain `shared_output + fused_output` instead of the removed single-element `torch._foreach_add` override).
2. **Dual-stream Key-Pool indexer overlap**: Runs the Key-Pool (KPool) indexer concurrently with main-stream Key/Value (KV) projection, query projection, and KV cache storage on a preloaded per-device NPU side stream during pure decode or speculative decode on non-rotary Sparse Flash Attention (SFA) layers (`--kv-cache-dtype int8` or sparse C8 `fp8`, `--prefill-context-parallel-size 1`, `--decode-context-parallel-size 1`, `--additional-config '{"enable_dsa_cp":false}'`; does not restrict `--pipeline-parallel-size`).
3. **Direct pure-speculative linear attention output writeback**: Writes pure speculative Keyed Delta Attention (KDA) decode outputs directly into `core_attn_out` without an intermediate allocation and copy (automatically falls back on mixed prefill/non-speculative batches).
4. **Packed speculative decode metadata H2D**: On the default V1 model runner (`VLLM_USE_V2_MODEL_RUNNER=0`) under `--async-scheduling`, packs the five 1D speculative decode index arrays (int64 arrays first at 8-byte alignment, then int32 arrays) into a single reusable pinned `CpuGpuBuffer` for one host-to-device copy per step across all TP sizes, batch sizes, and Ascend chips.

### Opt-In Optimizations (Controlled by 11 Strict Binary Switches)

Every opt-in feature defaults to `"0"` (disabled) and falls back cleanly to the stock implementation whenever hardware, engine configuration, or batch-size guards do not match:

5. **Skip empty static graph parameter synchronization** (`VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC=1`): Skips the redundant host stream synchronize before `FULL` static ACLGraph replay on SFA/KPool models when no mutable graph parameters (`events`/`handles`/`attn_params`) are registered for the replayed padded token bucket and the backend is not updatable-graph or ENPU.
6. **Deferred asynchronous Mamba state alignment** (`VLLM_ASCEND_ASYNC_MAMBA_DEFER=1`): Defers asynchronous Mamba state alignment synchronization and postprocess staging until after model forward on steady-state decode steps (requires `VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC=1`—otherwise disabled with a one-time warning—plus default V1 runner `VLLM_USE_V2_MODEL_RUNNER=0`, `--async-scheduling`, `--speculative-config`, `--mamba-cache-mode align`, last pipeline stage without `broadcast_pp_output` (`--pipeline-parallel-size 1` always qualifies), and `--additional-config '{"enable_kvpp":false}'`; falls back to synchronous alignment on individual steps with request finish, preemption, or Mamba block boundary transitions).
7. **Linear attention gate batched matrix multiplication** (`VLLM_ASCEND_KDA_FG_BMM=1`): Merges `f_b_proj` and `g_b_proj` into one batched matrix multiplication (`torch.bmm`) while keeping `_merged_conv_weight` registered as a non-persistent buffer for sleep-mode and weight-reload consistency.
8. **Fused Ascend 910C vector-core causal 1D convolution update** (`VLLM_ASCEND_DIRECT_CONV1D_AIV=1`): Replaces `zeros_like`, state gather, `causal_conv1d_update`, and state writeback with a single pure vector-core (AIV) AscendC kernel (`torch.ops._C_ascend.glm5next_direct_conv1d_update`, Atlas A3, 16-aligned `16 <= dim <= 1,048,576`, `state_len` `3..10` / `MTP=0..7`, per-DP `num_reqs <= 2048`, `run_mode == 1` for both speculative varlen with `num_accepted_tokens is not None` and `rows > num_reqs` and plain `MTP=0` 2D single-token decode with `num_accepted_tokens is None` and `rows == num_reqs`, native byte-stride `DataCopyPad` for packed QKV projections, and index views `> 8 KiB` using chunked DMA for row stride `<= 16` or scalar reads for row stride `> 16`; batches above 2048 fall back cleanly to stock `causal_conv1d`).
9. **Fused Ascend 910C vector-core Key-Pool compression write** (`VLLM_ASCEND_INDEXER_KPOOL_DIRECT=1`): Replaces `prepare_keypool_state`, `key_pool`, and `write_keypool_caches` with two BF16 key/gate projections followed by a single grid-stride pure vector-core AscendC kernel (`torch.ops._C_ascend.glm5next_direct_keypool_compress_and_write`), while keeping stock `pool_key_indexer_nonempty` for top-k indexing to avoid CANN `pool_key_indexer` small-batch long-context tiling regressions (Atlas A3, `--additional-config '{"enable_dsa_cp":false}'`, 4-token pool, `head_dim=128`, lifts the small-batch limit within the supported 32-bit integer range, runtime `ACL_DEV_ATTR_VECTOR_CORE_NUM` sizing).
10. **Fused Ascend 910C vector-core recurrent linear attention state update** (`VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV=1`): Fuses KDA decay/beta gating and value-striped recurrent state update into a single AIV AscendC kernel (`torch.ops._C_ascend.glm5next_direct_recurrent_kda`) supporting runtime local head counts `1 <= H <= 64`, non-32B-aligned packed projection strides (e.g., `TP=8` stride `3336`, `TP=16` stride `1796`), and lifting the small-batch limit within the supported 32-bit integer range via dual-mode bounded metadata (fast resident path with exact slot-alias check for `B <= 32 && idx_count <= 256`; bounded 32-request streaming path for larger batches, per-request tokens `<= 8`).
11. **Mixed-core 512-dim non-rotary quantized Sparse Flash Attention** (`VLLM_ASCEND_SFA_NOPE512=1`): Adds a mixed Cube/Vector (AIC+AIV) AscendC kernel (`torch.ops._C_ascend.glm5next_sfa_nope512_forward`, Atlas A3, `--tensor-parallel-size 4`, `--kv-cache-dtype int8`, `--block-size 128`, `--decode-context-parallel-size 1`, per-DP tokens `<= 1024`) plus the companion Triton NoPE C8 cache writer (`try_store_nope_packed_c8`, gated by `VLLM_ASCEND_SFA_NOPE512=1` and a capture-safe Atlas A3 hardware check, writing directly into packed 528-byte C8 caches for `<= 1024` rows without binding `--tensor-parallel-size 4`).
12. **Fused Ascend 910C vector-core hyper-connection residual mixing and RMSNorm** (`VLLM_ASCEND_FUSED_HC_AIV=1`): Fuses hyper-connection pre-mix RMSNorm and post-mix residual scatter into AIV AscendC kernels (`torch.ops._C_ascend.glm5next_fused_hc_pre_rmsnorm` and `torch.ops._C_ascend.glm5next_fused_hc_post_pre_rmsnorm`) for small per-rank padded token counts (`S <= 8`, where `S = ceil(Tpad / TP)` when `parallel_config.use_sequence_parallel_moe` is active—requiring `--enable-expert-parallel`, `--tensor-parallel-size > 1`, `--pipeline-parallel-size 1`, effective FlashComm via `--additional-config '{"enable_flashcomm1":true}'`, `VLLM_ASCEND_ENABLE_FLASHCOMM1=1`, or auto-enabled by `--additional-config '{"enable_dsa_cp":true}'`, and a supported `--all2all-backend`—giving per-DP `Tpad <= 8 * TP`, or `Tpad <= 8` when MoE sequence parallelism is off).
13. **Zero-tailed SFA output reuse and shared normalized query quantization** (`VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT=1`): Reuses already-zero-tailed SFA outputs on host-proven monotone `cum_query_lens` (when `VLLM_ASCEND_SFA_NOPE512=1` hits) and shares `q_a_layernorm` int8 dynamic quantization across `q_proj` and `indexer.wq_b` on unhooked `W8A8DynamicLinearMethod` layers (`--quantization ascend`, `--no-enable-lora`).
14. **3-in-1 Ascend 910C vector-core KDA decode kernel** (`VLLM_ASCEND_KDA_3IN1_AIV=1`): Fuses causal 1D convolution update, recurrent KDA state update, and `FusedRMSNormGated` normalization into a single AIV AscendC kernel (`torch.ops._C_ascend.glm5next_direct_kda_3in1`) for runtime local head counts `1 <= H <= 64`, non-32B-aligned packed strides, and `MTP=0..3` in the low-latency sweet spot (`B <= max(1, min(32, 128 // H))`, e.g., `B <= 8` at `TP=4`, `B <= 16` at `TP=8`, `B <= 32` at `TP=16`; plain `MTP=0` `T == B` applies in eager mode when host metadata proves every row is active and falls back during ACLGraph capture or above the sweet-spot window to the separate path—causal 1D convolution item 8, recurrent KDA item 10, and gated RMSNorm `o_norm`, plus direct writeback item 3 on speculative batches—while prewarmed compact `T < B` calls can still qualify during capture).
15. **Pure vector-core decode metadata preparation collapse** (`VLLM_ASCEND_DIRECT_META_AIV=1`): Collapses Key-Pool metadata/tail builders, Gated Delta Network (GDN) speculative metadata building, multi-group slot mapping, and async-speculative input preparation onto AIV AscendC kernels (`torch.ops._C_ascend.glm5next_direct_meta_*`, Atlas A3, `VLLM_USE_V2_MODEL_RUNNER=0`, per-DP requests `<= 64`, per-DP tokens `<= 512`).

## Building from Source

### ABI Compatibility Across Atlas A3 Sub-Models & Environments

Official CANN built-in operators ship a **single architecture-family binary (`ascend910_93` / `dav-c220` ISA)** shared across Atlas A3 sub-models (such as `Ascend910_9362` and `Ascend910_9391`) and adapt to each card's physical core count at runtime via `ACL_DEV_ATTR_VECTOR_CORE_NUM` / `torch_npu.npu.get_device_properties(...).vector_core_num` and TilingKey dispatch. The in-repo `vllm_ascend_C` kernels follow the same principle, so a rebuild is only needed across the following ABI boundaries:

| Component | Shared Across A3 Sub-Models (`9362` / `9391`)? | Requires Recompile When Changed |
| --- | --- | --- |
| In-repo `vllm_ascend_C` (`_C_ascend`) | **Yes** (same `ascend910_93` ISA + runtime `aiv_cores` query) | Different chip generation (e.g., 910B vs 910C), different PyTorch / `torch_npu` / Python ABI, or different host CPU architecture (`aarch64` vs `x86_64`) |
| Optional external CANN OPP overlay (`PoolKeyIndexer` `PATCH-014`) | **Yes** (compiles into `kernel/ascend910_93/...` and uses runtime `coreNum`) | Different CANN minor version / stock `PoolKeyIndexer` binary stem or header layout |

### Building In-Repo `vllm_ascend_C` Custom Kernels

All seven Atlas A3 AscendC custom kernel libraries are compiled automatically from `csrc/glm5next/` and linked into `vllm_ascend_C` when building cleanly for Atlas A3 (`SOC_VERSION` matching `ascend910_93.*`) with `COMPILE_CUSTOM_KERNELS=1`:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Defaults to ascend910_9391 when SOC_VERSION is unset (export SOC_VERSION=ascend910_9362 if desired):
SOC_VERSION="${SOC_VERSION:-ascend910_9391}"
COMPILE_CUSTOM_KERNELS=1 SOC_VERSION="$SOC_VERSION" pip install --no-build-isolation --no-deps -e .
```

> Both `SOC_VERSION=ascend910_9362` and `SOC_VERSION=ascend910_9391` target the shared `ascend910_93` (`dav-c220`) ISA and query the physical AIV core count dynamically at runtime. On non-Atlas-A3 targets (such as Ascend 910B or 310P), the Atlas A3 kernel targets in `CMakeLists.txt` are skipped automatically and all runtime guards fall back to the stock operators.

### Building Optional External CANN OPP Overlay (`PATCH-014` `PoolKeyIndexer`)

For long-context SFA decode acceleration via the optional private CANN OPP overlay (`PoolKeyIndexer` `parts<=8` dynamic split for `sparseCount == 512`, `poolSize == 4`, `B <= floor(coreNum / 2)`, `q <= 4` per nonempty request + top-512 trim, outside the `vllm-ascend` repo), compile directly against the target machine's installed CANN OPP into an isolated output directory without modifying `/usr/local/Ascend/.../opp`:

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh   # or your local CANN set_env.sh
python3 /path/to/PATCH-014-20261126/src/build_kpool_p14.py /opt/kpool_p14_overlay \
  --opp-path "${ASCEND_OPP_PATH:-/usr/local/Ascend/cann-9.2.1/opp}" \
  --soc-version "${SOC_VERSION:-Ascend910_9391}" \
  --parts 8 --jobs 16 --clean
```

Activate the private overlay on Decode workers by pointing `ASCEND_OPP_PATH` to the generated `/opt/kpool_p14_overlay/opp` directory before launching `vllm serve` (rollback simply unsets or restores `ASCEND_OPP_PATH` to the stock CANN OPP path). `--soc-version` accepts Atlas A3 targets (`Ascend910_93*`) and defaults to `Ascend910_9391` when unset. The builder cryptographically verifies the stock CANN 9.2.1 `PoolKeyIndexer` header SHA-256 fingerprints and `tilingKey` / `simplifiedKey` dispatch parity before emitting the overlay; on newer CANN minor versions whose stock headers differ, run without the optional overlay until the new CANN headers are audited.

### Post-Build Symbol Verification

Run this check on an Atlas A3 node right after installation to verify `vllm_ascend_C` and all 21 registered custom operator entry points across all 7 libraries load cleanly:

```bash
python3 - <<'EOF'
import torch, torch_npu, vllm_ascend.vllm_ascend_C  # noqa: F401
ops = torch.ops._C_ascend
required = [
    "glm5next_direct_conv1d_update",
    "glm5next_direct_keypool_compress_and_write",
    "glm5next_direct_keypool_ensure_ready",
    "glm5next_direct_recurrent_kda",
    "glm5next_sfa_nope512_warmup_device",
    "glm5next_sfa_nope512_is_capturing",
    "glm5next_sfa_nope512_required_scratch_bytes",
    "glm5next_sfa_nope512_forward",
    "glm5next_fused_hc_pre_rmsnorm",
    "glm5next_fused_hc_post_pre_rmsnorm",
    "glm5next_fused_hc_get_launch_blocks",
    "glm5next_fused_hc_ensure_ready",
    "glm5next_direct_kda_3in1",
    "glm5next_direct_meta_keypool_meta",
    "glm5next_direct_meta_keypool_tail",
    "glm5next_direct_meta_gdn_spec_meta",
    "glm5next_direct_meta_slot_mapping_groups",
    "glm5next_direct_meta_prepare_inputs_fused",
    "glm5next_direct_meta_slot_mapping_groups_v2",
    "glm5next_direct_meta_prepare_inputs_fused_v2",
    "glm5next_direct_meta_ensure_device_ready",
]
missing = [name for name in required if not hasattr(ops, name)]
assert not missing, f"Missing custom ops: {missing}"
schema = str(ops.glm5next_direct_meta_keypool_meta.default._schema)
assert "Tensor(j!) compact_out" in schema and "int pooled_rows" in schema and "do_safe" not in schema, schema
for name in ("glm5next_direct_meta_slot_mapping_groups_v2", "glm5next_direct_meta_prepare_inputs_fused_v2"):
    schema = str(getattr(torch.ops._C_ascend, name).default._schema)
    assert "Tensor[] block_tables" in schema and "!)[] slot_mappings" in schema, schema
print("ALL_GLM5NEXT_A3_CUSTOM_OPS_LOADED_OK")
EOF
```

## Environment Variables

All 11 opt-in flags are strict binary variables (`"0"` or `"1"`, default `"0"`). Any other value raises `ValueError` at read time. Do **not** toggle environment variables dynamically after static ACLGraph capture.

| Environment Variable | Default | Description |
| --- | --- | --- |
| `VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC` | `0` | Skip the redundant host stream synchronize before `FULL` ACLGraph replay on SFA/KPool models when no mutable graph parameters exist for the replayed bucket. |
| `VLLM_ASCEND_ASYNC_MAMBA_DEFER` | `0` | Defer asynchronous Mamba state alignment synchronization and postprocess staging until after model forward on steady-state decode steps (requires `VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC=1`; disabled with a warning otherwise). |
| `VLLM_ASCEND_KDA_FG_BMM` | `0` | Merge linear attention `f_b_proj` and `g_b_proj` into one batched matrix multiplication. |
| `VLLM_ASCEND_DIRECT_CONV1D_AIV` | `0` | Enable the Ascend 910C vector-core fused paged causal 1D convolution update kernel for speculative and plain `MTP=0` 2D decode. |
| `VLLM_ASCEND_INDEXER_KPOOL_DIRECT` | `0` | Enable the Ascend 910C vector-core Key-Pool compression/write kernel (retaining stock `pool_key_indexer_nonempty` for top-k indexing). |
| `VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV` | `0` | Enable the Ascend 910C vector-core value-striped recurrent linear attention state update kernel. |
| `VLLM_ASCEND_SFA_NOPE512` | `0` | Enable the Ascend 910C mixed-core 512-dim non-rotary quantized Sparse Flash Attention kernel and its companion Triton packed NoPE C8 cache writer. |
| `VLLM_ASCEND_FUSED_HC_AIV` | `0` | Enable the Ascend 910C vector-core hyper-connection residual mixing and RMSNorm kernels for small per-rank padded token counts (`S <= 8`). |
| `VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT` | `0` | Reuse zero-tailed SFA outputs on monotone `cum_query_lens` and share normalized query int8 dynamic quantization across `q_proj` and `indexer.wq_b`. |
| `VLLM_ASCEND_KDA_3IN1_AIV` | `0` | Enable the Ascend 910C vector-core 3-in-1 KDA decode kernel fusing causal convolution, recurrent update, and gated RMSNorm. |
| `VLLM_ASCEND_DIRECT_META_AIV` | `0` | Collapse decode metadata preparation onto Ascend 910C vector cores (`VLLM_USE_V2_MODEL_RUNNER=0`). |

## Recommended Decode Deployment Configuration

Add the following exports to your **Decode** launcher script before `exec vllm serve ...` (set all 11 switches consistently across all Decode DP/TP ranks; leave Prefill nodes at stock defaults):

```bash
export VLLM_USE_V2_MODEL_RUNNER=0

# Recommended GLM-5.3-Flash Atlas A3 Decode optimization bundle (11 strict binary switches)
export VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC=1
export VLLM_ASCEND_ASYNC_MAMBA_DEFER=1
export VLLM_ASCEND_KDA_FG_BMM=1
export VLLM_ASCEND_DIRECT_CONV1D_AIV=1
export VLLM_ASCEND_INDEXER_KPOOL_DIRECT=1
export VLLM_ASCEND_DIRECT_RECURRENT_KDA_AIV=1
export VLLM_ASCEND_SFA_NOPE512=1
export VLLM_ASCEND_FUSED_HC_AIV=1
export VLLM_ASCEND_MLA_EPILOGUE_QUANT_OPT=1
export VLLM_ASCEND_KDA_3IN1_AIV=1
export VLLM_ASCEND_DIRECT_META_AIV=1
```

Key `vllm serve` flags required alongside the bundle on Decode workers:

```bash
exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens":3,"method":"glm5_next_mtp","enforce_eager":false}' \
  --additional-config '{"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true,"enable_shared_expert_dp":true,"enable_flashcomm1":true}'
```

## Minimal Smoke Verification & Rollback

### Smoke Verification

1. Verify unit tests pass locally (CPU mock environment):
   ```bash
   pytest -q tests/ut/test_envs.py \
     tests/ut/attention/test_glm53_index_stream.py \
     tests/ut/attention/test_glm53_nope_cache_store.py \
     tests/ut/attention/test_kpool_direct_a3.py \
     tests/ut/attention/test_sfa_mla_epilogue_quant_opt.py \
     tests/ut/attention/test_sfa_nope512_a3.py \
     tests/ut/compilation/test_acl_graph_skip_sync.py \
     tests/ut/models/test_direct_conv1d_a3.py \
     tests/ut/models/test_direct_kda_3in1_a3.py \
     tests/ut/models/test_direct_recurrent_kda_a3.py \
     tests/ut/models/test_glm5next_kda_opt.py \
     tests/ut/models/test_hc_fused_a3.py \
     tests/ut/ops/test_direct_meta_aiv.py \
     tests/ut/worker/test_async_mamba_defer.py \
     tests/ut/worker/test_spec_decode_meta_pack.py
   ```
2. After starting the Decode service, confirm `/health` returns `200`, verify via `/proc/<vllm_serve_pid>/environ` on the parent `vllm serve` process that all 11 `VLLM_ASCEND_*=1` variables are exported (worker children call `setproctitle`, which can overwrite the start of `/proc/<worker_pid>/environ`), and send a deterministic `temperature=0` completion request to confirm normal streaming output.

### Rollback Procedure

- **Disable all 11 opt-in optimizations (keep package installed)**: Remove the 11 `export VLLM_ASCEND_*=1` lines (or set them to `0`) in the Decode launcher script, restore or unset the Decode launcher's private `ASCEND_OPP_PATH` if the optional `PATCH-014` overlay was enabled, **stop all Decode worker processes cleanly, and restart the service** so static ACLGraphs are recaptured on stock operator paths.
  - Note: The four automatic lightweight Python changes listed under *Automatic Optimizations* remain active until reverting to the base package.
- **Full rollback to stock `vllm-ascend`**: Stop all `vllm` worker processes cleanly, reinstall or restore the stock `vllm-ascend` package (`c09d3e20b`), remove the 11 exports from the Decode launcher script, **unset or restore the Decode launcher's private `ASCEND_OPP_PATH` back to the stock CANN OPP path** (if the optional `PATCH-014` overlay was enabled), and restart the service.

## Safety and Fallback Guarantees

- **Hardware and custom-op gating**: Custom AscendC kernels require `enable_custom_op()`, `AscendDeviceType.A3`, and runtime `Ascend910_93*` device verification, preloaded in `NPUWorker` (`_init_device`, `wake_up`, and before `capture_model`).
- **Static graph capture safety**: Lazy binary registration, side-stream creation, and extension loading are prohibited during active graph capture (using fail-closed target-device capture detection).
- **Allocator, format, and aliasing safety**: C++ bindings validate native strided `NPUCachingAllocator` ownership, `NPUStorageImpl` runtime type, row-major `ACL_FORMAT_ND`/`ACL_FORMAT_NCHW` storage, and non-overlapping device byte ranges between writable outputs (including internal scratch/overflow buffers) and read inputs before enqueueing; non-matching calls fall back cleanly without throwing or synchronizing streams (for internal owner-managed `OP4`/`OP5` pointer-table bridges, persistent block-table and slot-mapping lifetimes are owned by `NPUModelRunner`).
- **Weight reload and sleep mode**: Derived weight buffers and preallocated runtime workspaces are registered as non-persistent module buffers (or initialized outside `load_weights`) and updated in-place across compatible reloads so sleep mode (`level=2`) and captured static graphs stay consistent.
