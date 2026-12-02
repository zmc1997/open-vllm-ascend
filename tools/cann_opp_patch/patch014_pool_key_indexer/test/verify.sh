#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PATCH_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)
PY=${PATCH_PYTHON:-python3}
OPP_TARGET=${PATCH_TARGET:-/usr/local/Ascend/cann-9.2.1/opp}
DEV=${PATCH_TEST_DEVICE:-0}
REPORT_OUT=${PATCH_VERIFY_REPORT:-$SCRIPT_DIR/last_verify_report.json}

echo "[PATCH-014-20261126] Checking Python assertion guard (PYTHONOPTIMIZE=1 must fail with guard diagnostic)..."
"$PY" - "$SCRIPT_DIR/test_patch014_p8_512.py" <<'PYOPT'
import os, subprocess, sys
drv = sys.argv[1]
env = os.environ.copy()
env["PYTHONOPTIMIZE"] = "1"
r = subprocess.run([sys.executable, drv], env=env, capture_output=True, text=True)
if r.returncode == 0 or "requires Python assertions enabled" not in (r.stderr + r.stdout):
    raise RuntimeError(f"Expected PYTHONOPTIMIZE guard diagnostic for {drv}, rc={r.returncode}, stderr={r.stderr!r}")
print("PYTHONOPTIMIZE_GUARD_PASS")
PYOPT
unset PYTHONOPTIMIZE

TMP_OUT=$(mktemp -d)
trap 'rm -rf "$TMP_OUT"' EXIT
PROFILE_ARGS=()
COMPARE_ARGS=(--manifest "$PATCH_ROOT/manifest.json")
if [[ -n "${PATCH_P14_BUILD_MANIFEST:-}" ]]; then
  STOCK_OPP=${PATCH_STOCK_OPP:-/usr/local/Ascend/cann-9.2.1/opp}
  PROFILE_ARGS=(--build-manifest "$PATCH_P14_BUILD_MANIFEST" --aic-cores "${PATCH_P14_AIC_CORES:?set to 20 or 24}")
  COMPARE_ARGS=("${PROFILE_ARGS[@]}")
else
  echo "[PATCH-014-20261126] Resolving stock CANN 9.2.1 OPP matching the archived manifest..."
  STOCK_OPP=$("$PY" - "$OPP_TARGET" "$PATCH_ROOT/manifest.json" "$PATCH_ROOT/backup" "$TMP_OUT" "${PATCH_STOCK_OPP:-}" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path

opp_target = Path(sys.argv[1]).resolve()
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["files"]
backup_dir = Path(sys.argv[3]).resolve()
tmp_out = Path(sys.argv[4]).resolve()
explicit_stock = sys.argv[5]

rel_dir = Path("built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/pool_key_indexer")
stem = "PoolKeyIndexer_d691926068564664d3dcb48afebddedb"
exp_before = {Path(k).suffix: v["before"] for k, v in manifest.items()}
exp_after = {Path(k).suffix: v["after"] for k, v in manifest.items()}

def check_hashes(root: Path, expected: dict) -> bool:
    for ext, want in expected.items():
        p = root / rel_dir / (stem + ext)
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            return False
    return True

if not check_hashes(opp_target, exp_after):
    raise SystemExit(f"ERROR: Deployed target {opp_target} does not match manifest after hashes")

candidates = [Path(explicit_stock).resolve()] if explicit_stock else [Path("/usr/local/Ascend/cann-9.2.1/opp").resolve()]
for cand in candidates:
    if cand != opp_target and check_hashes(cand, exp_before):
        print(str(cand))
        sys.exit(0)

if all((backup_dir / rel).is_file() for rel in manifest):
    synth = tmp_out / "stock-opp"
    synth.mkdir(parents=True)
    for child in opp_target.iterdir():
        if child.name != "built-in":
            os.symlink(child, synth / child.name)
    src_cur, dst_cur = opp_target, synth
    for part in rel_dir.parts:
        src_cur = src_cur / part
        dst_cur = dst_cur / part
        dst_cur.mkdir(parents=True, exist_ok=True)
        for sibling in src_cur.parent.iterdir():
            if sibling.name != part and not (dst_cur.parent / sibling.name).exists():
                os.symlink(sibling, dst_cur.parent / sibling.name)
    for sibling in src_cur.iterdir():
        if sibling.name not in (stem + ".o", stem + ".json"):
            os.symlink(sibling, dst_cur / sibling.name)
    for rel in manifest:
        shutil.copy2(backup_dir / rel, synth / rel)
    if check_hashes(synth, exp_before):
        print(str(synth))
        sys.exit(0)

raise SystemExit(
    "ERROR: Cannot locate stock PoolKeyIndexer OPP matching manifest 'before' hashes. "
    "Provide PATCH_STOCK_OPP=<stock_opp_dir> or deploy via init_command.sh apply so backup/ holds stock files."
)
PY
)
fi

echo "[PATCH-014-20261126] Stock OPP:    $STOCK_OPP"
echo "[PATCH-014-20261126] Deployed OPP: $OPP_TARGET"

# Run stock and deployed probes SEQUENTIALLY so inotify open audits never observe concurrent processes.
env -u PYTHONOPTIMIZE PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}" ASCEND_OPP_PATH="$STOCK_OPP" \
  "$PY" "$SCRIPT_DIR/test_patch014_p8_512.py" \
  --stock-opp "$STOCK_OPP" --candidate-opp "$OPP_TARGET" \
  --expect stock --device "$DEV" "${PROFILE_ARGS[@]}" --out "$TMP_OUT/stock.json"

env -u PYTHONOPTIMIZE PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}" ASCEND_OPP_PATH="$OPP_TARGET" \
  "$PY" "$SCRIPT_DIR/test_patch014_p8_512.py" \
  --stock-opp "$STOCK_OPP" --candidate-opp "$OPP_TARGET" \
  --expect private --device "$DEV" "${PROFILE_ARGS[@]}" --out "$TMP_OUT/private.json"

env -u PYTHONOPTIMIZE PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}" \
  "$PY" "$SCRIPT_DIR/test_patch014_p8_512.py" \
  --compare "$TMP_OUT/stock.json" "$TMP_OUT/private.json" \
  "${COMPARE_ARGS[@]}" --out "$REPORT_OUT"

if [[ -n "${PATCH_VERIFY_SAVE_DIR:-}" ]]; then
  mkdir -p "$PATCH_VERIFY_SAVE_DIR"
  cp "$TMP_OUT/stock.json" "$PATCH_VERIFY_SAVE_DIR/stock.json"
  cp "$TMP_OUT/private.json" "$PATCH_VERIFY_SAVE_DIR/private.json"
fi

echo "[PATCH-014-20261126] Dual-process NPU edge/tie/empty-q0/A->B->A/11L-cold-L2 verification PASS (report: $REPORT_OUT)"
