#!/usr/bin/env bash
# Rebuild PATCH-014 PoolKeyIndexer OPP overlay (generic half_aic => B<=floor(coreNum/2) on Atlas A3)
# on coordinator (.58) inside the stock zhaomingchu container and stage to CephFS.
set -euo pipefail
unset PYTHONOPTIMIZE

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WORK=/mnt/cephfs/hw/zhaomingchu/glm/20261124-GLM-5.3-Flash
CTRL="$WORK/bench-results/ITL25-20261125-control"

OVERLAY_DIR=${P14_OVERLAY_DIR:-$CTRL/deploy_bundles/KPOOL-P14-OVERLAY-B1-HALF-AIC}
BUILDER=${P14_BUILDER_PY:-$SCRIPT_DIR/build_kpool_p14.py}
SOC_VERSION=${P14_SOC_VERSION:-}
STOCK_OPP=${P14_STOCK_OPP:-/usr/local/Ascend/cann-9.2.1/opp}
CONTAINER=${P14_BUILD_CONTAINER:-zhaomingchu}
JOBS=${P14_BUILD_JOBS:-16}

EXPECTED_IMAGE=sha256:77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033
EXPECTED_BUILDER_SHA=46cd45928b3d635945b2f6d6a44e57846a5bcd7229bdb5424cc940771fd14185
STOCK_O_SHA=4624a6adcb05d8067c8798d3a4dcb3a98856c3065972ca7c422e7cb3d855f0f5
STOCK_JSON_SHA=71de9b49487ee5a671d5841f3fbc5dccd26a1b73ebe5cedf5ac166b65702cd72
ARCHIVED_B8_O_SHA=2925ead47bf2289cafc2c06e2ebdc4081d300c02e9eb1ec40eb2bb68bcfbb22d
ARCHIVED_B8_JSON_SHA=0ba19ee83dba26ae0a8a7d9cb8ebc2de9a6ec5741b7755c01fffe111570e10df

[[ "$OVERLAY_DIR" == /* ]] || { echo "ERROR: P14_OVERLAY_DIR must be an absolute path: $OVERLAY_DIR" >&2; exit 2; }
[[ ! -e "$OVERLAY_DIR" ]] || { echo "ERROR: Target overlay already exists (refusing overwrite): $OVERLAY_DIR" >&2; exit 2; }
[[ -f "$BUILDER" ]] || { echo "ERROR: build_kpool_p14.py not found: $BUILDER" >&2; exit 2; }
printf '%s  %s\n' "$EXPECTED_BUILDER_SHA" "$BUILDER" | sha256sum -c --strict >/dev/null

# Confirm we are on .58 and the stock container is running.
ip -4 -o addr show | grep -Fq '10.100.1.58/' || { echo "ERROR: Must run on Cluster A coordinator 10.100.1.58" >&2; exit 2; }
test "$(docker inspect -f '{{.Image}} {{.State.Running}}' "$CONTAINER")" = "$EXPECTED_IMAGE true"

mkdir -p -- "$(dirname -- "$OVERLAY_DIR")"
PUBLISH_LOCK="${OVERLAY_DIR}.publish.lock"
PUBLISH_LOCK_HELD=0
STAGING=$(mktemp -d "${OVERLAY_DIR}.staging.XXXXXX")
cleanup_build() {
  rm -rf -- "${STAGING:-}"
  if (( PUBLISH_LOCK_HELD == 1 )); then
    rmdir -- "$PUBLISH_LOCK" 2>/dev/null || true
  fi
}
trap cleanup_build EXIT
BUILDER_COPY="$STAGING/build_kpool_p14.py"
cp -- "$BUILDER" "$BUILDER_COPY"

docker exec -i "$CONTAINER" bash -s -- \
  "$STAGING" "$BUILDER_COPY" "$STOCK_OPP" "$SOC_VERSION" "$JOBS" \
  "$STOCK_O_SHA" "$STOCK_JSON_SHA" "$ARCHIVED_B8_O_SHA" "$ARCHIVED_B8_JSON_SHA" <<'POD_BUILD'
set -euo pipefail
staging=$1; builder=$2; stock_opp=$3; soc=$4; jobs=$5
stock_o=$6; stock_json=$7; b8_o=$8; b8_json=$9

set +u
if [[ -f /usr/local/Ascend/cann-9.2.1/set_env.sh ]]; then
  source /usr/local/Ascend/cann-9.2.1/set_env.sh >/dev/null
else
  source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null
fi
set -u

soc_file="$staging/detected.soc"
python3 -EB - "$soc" "$soc_file" <<'PY_SOC'
from pathlib import Path
import sys
from vllm_ascend.device.hardware import (
    AscendDeviceType,
    device_type_from_runtime_soc,
    device_type_from_soc_version,
)

soc = sys.argv[1].strip()
soc_file = Path(sys.argv[2])
auto_detect = not soc
if auto_detect:
    import torch
    import torch_npu

    soc = torch.npu.get_device_name(0).strip()
assert device_type_from_soc_version(soc) == AscendDeviceType.A3, f"Unsupported non-A3 SoC: {soc!r}"
if auto_detect:
    rt_soc = int(torch_npu.npu.get_soc_version())
    assert device_type_from_runtime_soc(rt_soc) == AscendDeviceType.A3, f"Unsupported non-A3 runtime soc: {rt_soc!r}"
soc_file.write_text(soc + "\n", encoding="utf-8", newline="\n")
PY_SOC
soc=$(cat "$soc_file")
echo "P14_DETECTED_OR_SPECIFIED_SOC=$soc"

out_dir="$staging/out"
python3 -EB "$builder" "$out_dir" \
  --opp-path "$stock_opp" \
  --soc-version "$soc" \
  --parts 8 \
  --jobs "$jobs"

python3 -EB - "$out_dir" "$stock_opp" "$soc" "$stock_o" "$stock_json" "$b8_o" "$b8_json" <<'PY_VERIFY'
import hashlib
import json
from pathlib import Path
import sys

out_dir = Path(sys.argv[1]).resolve()
stock_opp = Path(sys.argv[2]).resolve()
soc, stock_o, stock_json, b8_o, b8_json = sys.argv[3:]

manifest_path = out_dir / "build-manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert manifest["opp_path"] == str(stock_opp), manifest
assert manifest["soc_version"].lower() == soc.lower(), (manifest["soc_version"], soc)
assert manifest["parts"] == 8, manifest
assert manifest["trim512_vec_and_ld"] is True, manifest
assert manifest["split_batch_limit"] == "half_aic", manifest
assert manifest["native_causal_boundary"] is True, manifest
assert manifest["any_split"] is True, manifest

# Confirm patched kernel header uses half_aic (B<=floor(coreNum/2)), not archived B<=8.
kh = (out_dir / "ascendc/pool_key_indexer/op_kernel/arch22/pool_key_indexer_kernel_arch22.h").read_text(encoding="utf-8")
assert "coreNum >= 2 * constInfo.batchSize" in kh, "Missing half_aic split guard"
assert "batchSize <= 8" not in kh, "Found legacy B<=8 guard"

rel_dir = Path("built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/pool_key_indexer")
stem = manifest["stem"]
o_rel = rel_dir / f"{stem}.o"
j_rel = rel_dir / f"{stem}.json"

# Confirm stock OPP untouched.
assert hashlib.sha256((stock_opp / o_rel).read_bytes()).hexdigest() == stock_o, "Stock .o mismatch"
assert hashlib.sha256((stock_opp / j_rel).read_bytes()).hexdigest() == stock_json, "Stock .json mismatch"

# Confirm built .o/.json match manifest, differ from stock, and differ from archived B<=8.
built_o = hashlib.sha256((out_dir / "opp" / o_rel).read_bytes()).hexdigest()
built_j = hashlib.sha256((out_dir / "opp" / j_rel).read_bytes()).hexdigest()
assert built_o == manifest["sha256"][".o"], (built_o, manifest["sha256"][".o"])
assert built_j == manifest["sha256"][".json"], (built_j, manifest["sha256"][".json"])
assert json.loads((out_dir / "opp" / j_rel).read_text(encoding="utf-8")).get("sha256") == built_o
assert built_o not in (stock_o, b8_o), f"Built .o matches stock or archived B<=8: {built_o}"
assert built_j not in (stock_json, b8_json), f"Built .json matches stock or archived B<=8: {built_j}"

# Confirm every overlay symlink resolves inside the CANN toolkit root
# (CANN 9.2.1's own version.info under opp/ chains to sibling ../share/info/ops_legacy/version.info).
cann_root = stock_opp.parent
for p in (out_dir / "opp").rglob("*"):
    if p.is_symlink():
        target = p.resolve(strict=True)
        assert target.is_relative_to(cann_root), (p, target)

sums = (
    f"{built_o}  opp/{o_rel.as_posix()}\n"
    f"{built_j}  opp/{j_rel.as_posix()}\n"
    f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  build-manifest.json\n"
)
(out_dir / "SHA256SUMS.txt").write_text(sums, encoding="utf-8", newline="\n")
print(json.dumps({
    "soc_version": manifest["soc_version"],
    "split_batch_limit": manifest["split_batch_limit"],
    "o_sha256": built_o,
    "json_sha256": built_j,
    "stock_untouched": True,
    "not_archived_b8": True,
}, indent=2))
PY_VERIFY
POD_BUILD

STAGE_MANIFEST_SHA=$(sha256sum -- "$STAGING/out/build-manifest.json" | awk '{print $1}')
if ! mkdir -- "$PUBLISH_LOCK" 2>/dev/null; then
  echo "ERROR: Concurrent P14 overlay publish lock already held: $PUBLISH_LOCK" >&2
  exit 2
fi
PUBLISH_LOCK_HELD=1
if [[ -e "$OVERLAY_DIR" ]]; then
  echo "ERROR: Target overlay already exists at publish time (refusing overwrite): $OVERLAY_DIR" >&2
  exit 2
fi
mv -T -- "$STAGING/out" "$OVERLAY_DIR"
[[ ! -e "$STAGING/out" ]] || { echo "ERROR: Staging output still exists after publish: $STAGING/out" >&2; exit 2; }
printf '%s  %s\n' "$STAGE_MANIFEST_SHA" "$OVERLAY_DIR/build-manifest.json" | sha256sum -c --strict >/dev/null
rmdir -- "$PUBLISH_LOCK"
PUBLISH_LOCK_HELD=0
rm -rf -- "$STAGING"
trap - EXIT
printf 'STAGED_P14_OVERLAY=%s\n' "$OVERLAY_DIR"
