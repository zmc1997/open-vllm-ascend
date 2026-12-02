"""Dual-process real-NPU verification suite for PATCH-014-20261126 (PoolKeyIndexer p8_512_full).

Verifies:
  1. Strict PYTHONOPTIMIZE guard + inotify binary-open audit + manifest SHA-256 verification.
  2. 12 eager bit-exact parity cases (both return_value=False and return_value=True):
     - All 8 PATCH-002 boundary cases (short, blocks=7/8, mixed, causal boundary, 80K split)
     - rank-512 tie-stress case (validating ProcessVec MrgBasicBlock suspend=true & SparseTopK(512,512) & ldTopK=512)
     - bare empty q=0 mixed request case (direct PoolKeyIndexer op without nonempty filter)
     - R=1 full 8-way split & R=4 multi-request split at 81920
     - Hashes real-row raw operator IDs BEFORE in-place packing on all 12 cases (both return_value modes),
       plus post-pack IDs on the 11 wrapper cases and scores on return_value=True.
  3. Production return_value=False single-NPUGraph dynamic A->B->A switching (7 ordered steps, eager match + branch-hit timing + A1==A2 restoration).
  4. 11-layer cold-L2 NPUGraph paired benchmark (R=1 and R=4 at 81920, bare no-sentinel PoolKeyIndexer, full CPU cache input digest,
     384 MiB L2-eviction flush outside every timed interval, bit-exact 11L parity).
"""

import argparse
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
from types import SimpleNamespace


KEY_REL = Path("built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/pool_key_indexer") / (
    "PoolKeyIndexer_d691926068564664d3dcb48afebddedb.o"
)
POOL_SIZE = 4
S2_BASE_SIZE = 512
MIN_SPLIT_BLOCKS = 8
MAX_SPLIT_BATCH = 8
L2_EVICT_MIB = 384
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

BOUNDARY_SPECS = [
    ("short_c23_28", 61001, [28], [1], "no_split", False, False),
    ("all_short_2req", 61002, [512, 2048], [4, 4], "no_split", False, False),
    ("blocks_7_no_split", 61003, [14336], [4], "no_split", False, False),
    ("blocks_8_split_threshold", 61004, [14343], [4], "split", False, False),
    ("blocks_7_and_8_pair", 61005, [14336, 14343], [4, 4], "split", False, False),
    ("mixed_short_long", 61006, [512, 82014], [4, 4], "split", False, False),
    ("causal_boundary_80k", 61007, [82015, 81924], [4, 4], "fallback_causal", False, False),
    ("long_split_80k", 61008, [82217, 82014], [4, 4], "split", False, False),
    ("rank512_ties_80k", 61009, [81920, 81920], [4, 4], "split", True, False),
    ("single_req_80k_p8", 61010, [81920], [4], "split", False, False),
    ("batch4_80k_split", 61011, [81920, 81920, 81920, 81920], [4, 4, 4, 4], "split", False, False),
    ("bare_empty_q0_mixed_80k", 61012, [0, 81920, 32768], [0, 4, 4], "split", False, True),
]

ABA_SEQUENCE = [
    ("A1_long_split", 62001, [82217, 82014], "split"),
    ("B_all_short", 62002, [512, 512], "no_split"),
    ("C_mixed_short_long", 62003, [512, 82014], "split"),
    ("D_blocks7_no_split", 62004, [14336, 14336], "no_split"),
    ("E_blocks8_split", 62005, [14343, 14343], "split"),
    ("F_causal_boundary", 62006, [82015, 81924], "fallback_causal"),
    ("A2_long_split_restored", 62001, [82217, 82014], "split"),
]

REQUIRED_11L_KEYS = ("R1_81920_11L", "R4_81920_11L")


def _require_sha256(value, label: str):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise RuntimeError(f"Invalid SHA-256 digest for {label}: {value!r}")


def _require_pos_finite(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"Non-numeric timing value for {label}: {value!r}")
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise RuntimeError(f"Non-finite or non-positive timing value for {label}: {value!r}")
    return f


def verification_cases(max_batch):
    return BOUNDARY_SPECS if max_batch == MAX_SPLIT_BATCH else [
        *BOUNDARY_SPECS,
        ("query_count_5", 61013, [81920], [5], "fallback_query", False, False),
        ("wide_b9", 61014, [81920] * 8, [4] * 8, "split", False, False),
        ("wide_batch_limit", 61015, [81920] * (max_batch - 1), [4] * (max_batch - 1), "split", False, False),
        ("wide_batch_over_limit", 61016, [81920] * max_batch, [4] * max_batch, "fallback_batch", False, False),
        ("wide_causal_boundary", 61017, [81924, *([81920] * 7)], [4] * 8, "fallback_causal", False, False),
    ]


def read_build_profile(manifest_path, aic_cores):
    if manifest_path is None:
        return None, MAX_SPLIT_BATCH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split_batch_limit") != "half_aic" or manifest.get("native_causal_boundary") is not True:
        raise ValueError("Expected a rebuilt P14 manifest with half-AIC limit and causal fallback")
    if manifest.get("parts") not in (2, 4, 8):
        raise ValueError("Invalid split count in rebuilt P14 manifest")
    if aic_cores not in (20, 24):
        raise ValueError("Rebuilt P14 verification requires --aic-cores 20 or 24")
    soc_aic = {"Ascend910_9362": 20, "Ascend910_9391": 24}
    if manifest.get("soc_version") in soc_aic and soc_aic[manifest["soc_version"]] != aic_cores:
        raise ValueError("P14 build target does not match --aic-cores")
    if manifest.get("stem") != KEY_REL.stem:
        raise ValueError("Unexpected PoolKeyIndexer stem in rebuilt P14 manifest")
    return manifest, aic_cores // 2


def classify_batch(lengths, counts, include_sentinel=True, max_batch=MAX_SPLIT_BATCH):
    details = []
    any_split = False
    if len(lengths) + int(include_sentinel) > max_batch:
        return "fallback_batch", details
    for length, count in zip(lengths, counts):
        if count == 0:
            details.append({"length": length, "count": count, "blocks_last": 0, "blocks_first": 0})
            continue
        if count > 4 or length < count or length // POOL_SIZE == 0:
            return "fallback_query", details
        last_pooled = length // POOL_SIZE
        first_pooled = (length - count + 1) // POOL_SIZE
        blocks_last = (last_pooled + S2_BASE_SIZE - 1) // S2_BASE_SIZE
        blocks_first = (first_pooled + S2_BASE_SIZE - 1) // S2_BASE_SIZE
        details.append({"length": length, "count": count, "blocks_last": blocks_last, "blocks_first": blocks_first})
        if blocks_last >= MIN_SPLIT_BLOCKS:
            if blocks_first != blocks_last:
                return "fallback_causal", details
            any_split = True
    return ("split" if any_split else "no_split"), details


def watch(paths):
    lib = ctypes.CDLL(None, use_errno=True)
    fd = lib.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify init")
    watched = {}
    for name, path in paths.items():
        wd = lib.inotify_add_watch(fd, os.fsencode(path), 0x20)
        if wd < 0:
            raise OSError(ctypes.get_errno(), str(path))
        watched[wd] = name
    return fd, watched


def opened(fd, watched):
    result = set()
    while True:
        try:
            events = os.read(fd, 8192)
        except BlockingIOError:
            break
        while events:
            wd, mask, _, size = struct.unpack_from("iIII", events)
            if mask & 0x20 and wd in watched:
                result.add(watched[wd])
            events = events[16 + size:]
    return sorted(result)


def compare_reports(stock_path, private_path, manifest_path=None, out_path=None, *, build_manifest=None, aic_cores=None):
    profile, max_batch = read_build_profile(build_manifest, aic_cores)
    specs = verification_cases(max_batch)
    required_11l_keys = (*REQUIRED_11L_KEYS, "R4_81920_11L_nonempty") if profile else REQUIRED_11L_KEYS
    stock = json.loads(stock_path.read_text(encoding="utf-8"))
    private = json.loads(private_path.read_text(encoding="utf-8"))

    if stock.get("opened") != ["stock"]:
        raise RuntimeError(f"Stock run opened unexpected binaries: {stock.get('opened')}")
    if private.get("opened") != ["private"]:
        raise RuntimeError(f"Private run opened unexpected binaries: {private.get('opened')}")

    s_art = stock.get("artifact_sha256", {})
    p_art = private.get("artifact_sha256", {})
    for label, art in (("stock", s_art), ("private", p_art)):
        if set(art) != {".o", ".json"} or not all(re.fullmatch(r"[0-9a-f]{64}", v) for v in art.values()):
            raise RuntimeError(f"Invalid artifact_sha256 in {label}: {art}")
    if s_art[".o"] == p_art[".o"]:
        raise RuntimeError("Stock and private runs tested identical .o binaries")

    if profile is not None:
        if s_art != profile["stock_sha256"] or p_art != profile["sha256"]:
            raise RuntimeError("Compared artifacts do not match the rebuilt P14 build manifest")
        if stock.get("max_split_batch") != max_batch or private.get("max_split_batch") != max_batch:
            raise RuntimeError("Probe reports do not match the requested physical batch limit")
    if manifest_path is not None:
        files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
        exp_before, exp_after = {}, {}
        for rel, entry in files.items():
            ext = Path(rel).suffix
            if ext in (".o", ".json"):
                exp_before[ext] = entry["before"]
                exp_after[ext] = entry["after"]
        if s_art != exp_before:
            raise RuntimeError(f"Stock artifact hash mismatch vs manifest before: {s_art} != {exp_before}")
        if p_art != exp_after:
            raise RuntimeError(f"Deployed artifact hash mismatch vs manifest after: {p_art} != {exp_after}")

    # 1. Eager boundary + tie + bare q=0 parity (exact 12 named cases in order, pre-pack raw IDs + packed IDs + scores)
    s_eager = stock["eager_boundaries"]
    p_eager = private["eager_boundaries"]
    expected_eager_names = [spec[0] for spec in specs]
    s_eager_names = [e.get("name") for e in s_eager]
    p_eager_names = [e.get("name") for e in p_eager]
    if s_eager_names != expected_eager_names or p_eager_names != expected_eager_names:
        raise RuntimeError(
            f"Eager boundary case list mismatch: stock={s_eager_names} private={p_eager_names} expected={expected_eager_names}"
        )
    for spec, se, pe in zip(specs, s_eager, p_eager):
        name, _seed, want_lengths, want_counts, want_branch, _tie, is_bare = spec
        if se["lengths"] != want_lengths or se["counts"] != want_counts or se["expected_branch"] != want_branch:
            raise RuntimeError(
                f"Eager metadata mismatch on {name}: got lengths={se['lengths']} counts={se['counts']} branch={se['expected_branch']}"
            )
        _require_sha256(se.get("input_sha256"), f"{name}.stock.input_sha256")
        _require_sha256(se.get("raw_ids"), f"{name}.stock.raw_ids")
        _require_sha256(se.get("scores"), f"{name}.stock.scores")
        if is_bare:
            if se.get("packed_ids") is not None or pe.get("packed_ids") is not None:
                raise RuntimeError(f"Expected packed_ids=None on bare case {name}")
        else:
            _require_sha256(se.get("packed_ids"), f"{name}.stock.packed_ids")
        for key in ("name", "lengths", "counts", "expected_branch", "input_sha256", "raw_ids", "packed_ids", "scores"):
            if se.get(key) != pe.get(key):
                raise RuntimeError(f"Eager parity mismatch on {name} field={key}: {se.get(key)} != {pe.get(key)}")
    # Guard against duplicating packed_ids into raw_ids across wrapper cases:
    # tail-bearing wrapper fixtures (length % 4 != 0, e.g. 14343 or [82217, 82014]) MUST change IDs during packing.
    eager_by_name = {e["name"]: e for e in p_eager}
    if len({e["input_sha256"] for e in p_eager}) != len(specs):
        raise RuntimeError("Eager boundary cases do not have 12 distinct input_sha256 digests")
    for tail_case in ("blocks_8_split_threshold", "long_split_80k"):
        tc = eager_by_name[tail_case]
        if tc["raw_ids"] == tc["packed_ids"]:
            raise RuntimeError(f"Expected pre-pack raw_ids to differ from post-pack packed_ids on tail-bearing case {tail_case}")

    # 2. Production NPUGraph A->B->A parity + strict ordered sequence + A1==A2 restore + branch-hit timing proof
    s_aba = stock["graph_aba"]
    p_aba = private["graph_aba"]
    expected_aba_labels = [step[0] for step in ABA_SEQUENCE]
    s_aba_labels = [g.get("label") for g in s_aba]
    p_aba_labels = [g.get("label") for g in p_aba]
    if s_aba_labels != expected_aba_labels or p_aba_labels != expected_aba_labels:
        raise RuntimeError(
            f"Graph ABA ordered sequence mismatch: stock={s_aba_labels} private={p_aba_labels} expected={expected_aba_labels}"
        )

    timing_summary = []
    for step, sg, pg in zip(ABA_SEQUENCE, s_aba, p_aba):
        label, _seed, want_lengths, want_branch = step
        for key in ("label", "lengths", "expected_branch", "input_sha256", "ids"):
            if sg.get(key) != pg.get(key):
                raise RuntimeError(f"Graph ABA mismatch on {label} field={key}: {sg.get(key)} != {pg.get(key)}")
        _require_sha256(pg.get("input_sha256"), f"{label}.input_sha256")
        _require_sha256(pg.get("ids"), f"{label}.ids")
        if pg["expected_branch"] != want_branch:
            raise RuntimeError(f"Unexpected branch label on {label}: {pg['expected_branch']} != {want_branch}")
        if pg["lengths"] != want_lengths:
            raise RuntimeError(f"Unexpected ordered lengths on {label}: {pg['lengths']} != {want_lengths}")
        s_us = _require_pos_finite(sg.get("us"), f"{label}.stock.us")
        p_us = _require_pos_finite(pg.get("us"), f"{label}.private.us")
        ratio = p_us / s_us
        if not math.isfinite(ratio):
            raise RuntimeError(f"Non-finite timing ratio on {label}: {ratio}")
        timing_summary.append({
            "label": label,
            "lengths": list(pg["lengths"]),
            "expected_branch": pg["expected_branch"],
            "stock_us": s_us,
            "private_us": p_us,
            "ratio": round(ratio, 4),
        })
        if label in ("A1_long_split", "C_mixed_short_long", "A2_long_split_restored"):
            if ratio >= 0.70:
                raise RuntimeError(f"Branch-hit check failed for {label}: ratio={ratio:.3f} >= 0.70")
        elif label == "E_blocks8_split":
            if ratio >= 0.85:
                raise RuntimeError(f"Branch-hit check failed for {label}: ratio={ratio:.3f} >= 0.85")
        elif label == "F_causal_boundary":
            if not (0.80 <= ratio <= 1.20):
                raise RuntimeError(f"Branch-hit check failed for {label}: causal fallback ratio={ratio:.3f}")
        elif label in ("B_all_short", "D_blocks7_no_split"):
            if ratio > 1.20:
                raise RuntimeError(f"Short-history regression on {label}: ratio={ratio:.3f} > 1.20")

    if (
        s_aba[0]["input_sha256"] != s_aba[-1]["input_sha256"]
        or p_aba[0]["input_sha256"] != p_aba[-1]["input_sha256"]
        or s_aba[0]["ids"] != s_aba[-1]["ids"]
        or p_aba[0]["ids"] != p_aba[-1]["ids"]
    ):
        raise RuntimeError("Graph ABA restoration check failed: A1 and A2 input or output digests differ")
    # The first 6 steps (A1, B, C, D, E, F) use distinct fixtures and must have distinct input digests,
    # and A1 (80K split) vs B (512 short) must produce distinct output IDs.
    if len({g["input_sha256"] for g in p_aba[:-1]}) != len(ABA_SEQUENCE) - 1:
        raise RuntimeError("Graph ABA steps A1..F do not have distinct input_sha256 digests")
    if p_aba[0]["ids"] == p_aba[1]["ids"]:
        raise RuntimeError("Graph ABA A1_long_split and B_all_short unexpectedly share identical output IDs")

    # 3. 11-layer cold-L2 NPUGraph paired benchmark parity + speedup check
    s_11l = stock["cold_11l_bench"]
    p_11l = private["cold_11l_bench"]
    if set(s_11l) != set(required_11l_keys) or set(p_11l) != set(required_11l_keys):
        raise RuntimeError(
            f"11L cold-L2 benchmark key mismatch: stock={sorted(s_11l)} private={sorted(p_11l)} expected={list(required_11l_keys)}"
        )
    bench_summary = {}
    for bkey in required_11l_keys:
        sb, pb = s_11l[bkey], p_11l[bkey]
        _require_sha256(sb.get("input_sha256"), f"{bkey}.stock.input_sha256")
        _require_sha256(pb.get("input_sha256"), f"{bkey}.private.input_sha256")
        _require_sha256(sb.get("ids_sha256"), f"{bkey}.stock.ids_sha256")
        _require_sha256(pb.get("ids_sha256"), f"{bkey}.private.ids_sha256")
        if sb["input_sha256"] != pb["input_sha256"]:
            raise RuntimeError(f"11L bench input mismatch on {bkey}")
        if sb["ids_sha256"] != pb["ids_sha256"]:
            raise RuntimeError(f"11L bench output bit-exact mismatch on {bkey}")
        for label, entry in (("stock", sb), ("private", pb)):
            evict = entry.get("l2_evict_mib")
            if isinstance(evict, bool) or not isinstance(evict, int) or evict < L2_EVICT_MIB:
                raise RuntimeError(f"11L cold-L2 eviction metadata invalid on {bkey} ({label}): {evict!r}")
        s_ms = _require_pos_finite(sb.get("ms_11l"), f"{bkey}.stock.ms_11l")
        p_ms = _require_pos_finite(pb.get("ms_11l"), f"{bkey}.private.ms_11l")
        bench_summary[bkey] = {
            "stock_11l_ms": round(s_ms, 4),
            "private_11l_ms": round(p_ms, 4),
            "saved_ms": round(s_ms - p_ms, 4),
            "speedup": round(s_ms / p_ms, 4),
            "l2_evict_mib": pb["l2_evict_mib"],
        }
        if bkey in REQUIRED_11L_KEYS and p_ms >= s_ms:
            raise RuntimeError(f"11L cold-L2 benchmark did not speed up on {bkey}: {p_ms} >= {s_ms}")
    if (
        p_11l["R1_81920_11L"]["input_sha256"] == p_11l["R4_81920_11L"]["input_sha256"]
        or p_11l["R1_81920_11L"]["ids_sha256"] == p_11l["R4_81920_11L"]["ids_sha256"]
    ):
        raise RuntimeError("11L cold-L2 benchmark R1 and R4 records unexpectedly share identical input or output digests")

    summary = {
        "status": "PASS",
        "stock_artifact_sha256": s_art,
        "private_artifact_sha256": p_art,
        "eager_cases_passed": len(p_eager),
        "graph_aba_steps_passed": len(p_aba),
        "branch_timing_proof": timing_summary,
        "cold_11l_bench": bench_summary,
    }
    if out_path is not None:
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def run_probe(args):
    profile, max_batch = read_build_profile(args.build_manifest, args.aic_cores)
    stock_opp = args.stock_opp or Path("/usr/local/Ascend/cann-9.2.1/opp")
    cand_opp = args.candidate_opp
    paths = {"stock": stock_opp / KEY_REL, "private": cand_opp / KEY_REL}
    if paths["stock"].resolve() == paths["private"].resolve():
        raise ValueError(f"Stock and candidate OPP resolve to the same file: {paths['stock'].resolve()}")

    tested = paths[args.expect]

    def artifact_hashes():
        return {ext: sha256(tested.with_suffix(ext).read_bytes()).hexdigest() for ext in (".o", ".json")}

    hashes = artifact_hashes()
    if profile is not None and hashes != profile["stock_sha256" if args.expect == "stock" else "sha256"]:
        raise ValueError("OPP binary/metadata hashes do not match the rebuilt P14 build manifest")
    fd, watched = watch(paths)

    import torch
    import torch_npu
    import cann_ops_transformer  # noqa: F401
    from vllm_ascend.ops.cann_keypool import pool_key_indexer_nonempty
    from vllm_ascend.ops.triton.glm5_next_cann_keypool import pack_keypool_indices

    torch.set_num_threads(1)
    torch.npu.set_device(args.device)

    def digest(t):
        return sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

    def inputs_digest(tensors):
        h = sha256()
        for t in tensors:
            h.update(f"{tuple(t.shape)}:{t.dtype}:".encode())
            h.update(t.contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def build_case(seed, lengths, counts, tie_stress=False):
        torch.manual_seed(seed)
        n, rows = len(lengths), sum(counts)
        pages = max(1, max((k + 127) // 128 for k in lengths))
        table = torch.zeros(n, 8194, dtype=torch.int32)
        table[:, :pages] = torch.randperm(n * pages).reshape(n, pages).int()
        table = table.npu()
        if tie_stress:
            # Quantize cache & query to create massive identical dot-product ties across rank 512!
            cache = (torch.randint(-2, 3, (n * pages, 32, 1, 128), dtype=torch.int32).to(torch.bfloat16) * 0.25).npu()
            q = (torch.randint(-2, 3, (rows, 32, 128), dtype=torch.int32).to(torch.bfloat16) * 0.25).npu()
            w = torch.ones((rows, 32), dtype=torch.bfloat16).npu()
        else:
            cache = torch.randn(n * pages, 32, 1, 128, dtype=torch.bfloat16).npu()
            q = torch.randn(rows, 32, 128, dtype=torch.bfloat16).npu()
            w = torch.randn(rows, 32, dtype=torch.bfloat16).npu()
        ends = torch.tensor(counts, dtype=torch.int64, device="npu").cumsum(0)
        pooled = torch.tensor([k // 4 for k in lengths], dtype=torch.int64, device="npu")
        tail = torch.tensor([k % 4 for k in lengths], dtype=torch.int64, device="npu")
        positions = torch.tensor(
            [k - c + j for k, c in zip(lengths, counts) for j in range(c)],
            dtype=torch.int64,
            device="npu",
        )
        meta = SimpleNamespace(positions=positions, cum_query_lens=ends)
        in_sha = inputs_digest((table[:, :pages], cache, q, w, ends, pooled, tail, positions))
        return table, cache, q, w, ends, pooled, tail, positions, meta, in_sha

    def run_eager_nonempty(table, cache, q, w, ends, pooled, tail, meta, with_scores):
        def kernel(*a, **kw):
            return torch.ops.cann_ops_transformer.pool_key_indexer(*a, **kw, return_value=with_scores)

        ids, scores = pool_key_indexer_nonempty(
            kernel, q, cache, w, tail, actual_seq_q=ends, actual_seq_k=pooled,
            block_table=table, topk=2048, pool_size=4,
        )
        # Clone real-row raw operator IDs BEFORE pack_keypool_indices mutates ids in-place!
        raw_ids = ids[: q.shape[0]].clone()
        packed_ids = pack_keypool_indices(ids, meta, 2048, 4)
        return raw_ids, packed_ids, scores[: q.shape[0]]

    def run_eager_bare(table, cache, q, w, ends, pooled, tail, with_scores):
        ids, scores = torch.ops.cann_ops_transformer.pool_key_indexer(
            q, cache, w, tail,
            actual_seq_q=ends,
            actual_seq_k=pooled,
            block_table=table,
            layout_q="TND",
            layout_k="PA_BBND",
            topk=2048,
            pool_size=4,
            mask_mode=3,
            return_value=with_scores,
        )
        return ids, scores

    # 1. 12 eager boundary + tie-stress + bare empty-q0 + R=1/R=4 80K parity cases
    eager_results = []
    for name, seed, lengths, counts, expected_branch, tie_stress, is_bare in verification_cases(max_batch):
        branch, block_meta = classify_batch(lengths, counts, include_sentinel=not is_bare, max_batch=max_batch)
        if branch != expected_branch:
            raise AssertionError(f"Spec {name} classified as {branch}, expected {expected_branch}: {block_meta}")
        table, cache, q, w, ends, pooled, tail, positions, meta, in_sha = build_case(seed, lengths, counts, tie_stress=tie_stress)
        if is_bare:
            raw_plain, _ = run_eager_bare(table, cache, q, w, ends, pooled, tail, False)
            raw_ret, scores = run_eager_bare(table, cache, q, w, ends, pooled, tail, True)
            raw_plain_sha = digest(raw_plain)
            raw_ret_sha = digest(raw_ret)
            if raw_plain_sha != raw_ret_sha:
                raise RuntimeError(f"return_value=False vs True raw ID mismatch in {name}")
            packed_sha = None
        else:
            raw_plain, packed_plain, _ = run_eager_nonempty(table, cache, q, w, ends, pooled, tail, meta, False)
            raw_ret, packed_ret, scores = run_eager_nonempty(table, cache, q, w, ends, pooled, tail, meta, True)
            raw_plain_sha = digest(raw_plain)
            raw_ret_sha = digest(raw_ret)
            if raw_plain_sha != raw_ret_sha:
                raise RuntimeError(f"return_value=False vs True raw ID mismatch in {name}")
            packed_plain_sha = digest(packed_plain)
            packed_ret_sha = digest(packed_ret)
            if packed_plain_sha != packed_ret_sha:
                raise RuntimeError(f"return_value=False vs True packed ID mismatch in {name}")
            packed_sha = packed_plain_sha
        eager_results.append({
            "name": name,
            "lengths": lengths,
            "counts": counts,
            "expected_branch": expected_branch,
            "blocks": block_meta,
            "input_sha256": in_sha,
            "raw_ids": raw_plain_sha,
            "packed_ids": packed_sha,
            "scores": digest(scores),
        })

    # 2. Production return_value=False single-NPUGraph dynamic A->B->A switching
    max_pages = 2 * ((82217 + 127) // 128)
    s_table = torch.zeros(2, 8194, dtype=torch.int32, device="npu")
    s_cache = torch.empty(max_pages, 32, 1, 128, dtype=torch.bfloat16, device="npu")
    s_q = torch.empty(8, 32, 128, dtype=torch.bfloat16, device="npu")
    s_w = torch.empty(8, 32, dtype=torch.bfloat16, device="npu")
    s_ends = torch.tensor([4, 8], dtype=torch.int64, device="npu")
    s_pooled = torch.empty(2, dtype=torch.int64, device="npu")
    s_tail = torch.empty(2, dtype=torch.int64, device="npu")
    s_pos = torch.empty(8, dtype=torch.int64, device="npu")
    s_meta = SimpleNamespace(positions=s_pos, cum_query_lens=s_ends)

    def load_static(seed, lengths):
        torch.manual_seed(seed)
        pages = max((k + 127) // 128 for k in lengths)
        s_table.zero_()
        s_table[:, :pages].copy_(torch.randperm(2 * pages).reshape(2, pages).int())
        s_cache.zero_()
        s_cache[: 2 * pages].copy_(torch.randn(2 * pages, 32, 1, 128, dtype=torch.bfloat16))
        s_q.copy_(torch.randn(8, 32, 128, dtype=torch.bfloat16))
        s_w.copy_(torch.randn(8, 32, dtype=torch.bfloat16))
        s_pooled.copy_(torch.tensor([k // 4 for k in lengths], dtype=torch.int64))
        s_tail.copy_(torch.tensor([k % 4 for k in lengths], dtype=torch.int64))
        s_pos.copy_(torch.tensor([k - 4 + j for k in lengths for j in range(4)], dtype=torch.int64))
        return inputs_digest((s_table[:, :pages], s_cache[: 2 * pages], s_q, s_w, s_ends, s_pooled, s_tail, s_pos))

    def prod_kernel(*a, **kw):
        return torch.ops.cann_ops_transformer.pool_key_indexer(*a, **kw, return_value=False)

    load_static(62001, [82217, 82014])
    _ids, _ = pool_key_indexer_nonempty(
        prod_kernel, s_q, s_cache, s_w, s_tail, actual_seq_q=s_ends, actual_seq_k=s_pooled,
        block_table=s_table, topk=2048, pool_size=4,
    )
    _ = pack_keypool_indices(_ids, s_meta, 2048, 4)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(6):
            g_ids, _ = pool_key_indexer_nonempty(
                prod_kernel, s_q, s_cache, s_w, s_tail, actual_seq_q=s_ends, actual_seq_k=s_pooled,
                block_table=s_table, topk=2048, pool_size=4,
            )
            g_packed = pack_keypool_indices(g_ids, s_meta, 2048, 4)

    graph_results = []
    for label, seed, lengths, expected_branch in ABA_SEQUENCE:
        branch, block_meta = classify_batch(lengths, [4, 4], include_sentinel=True)
        if branch != expected_branch:
            raise AssertionError(f"ABA step {label} classified as {branch}, expected {expected_branch}")
        in_sha = load_static(seed, lengths)
        graph.replay()
        torch.npu.synchronize()
        g_sha = digest(g_packed)
        _, eager_packed, _ = run_eager_nonempty(s_table, s_cache, s_q, s_w, s_ends, s_pooled, s_tail, s_meta, False)
        if g_sha != digest(eager_packed):
            raise RuntimeError(f"NPUGraph vs eager mismatch on {label}")
        for _ in range(30):
            graph.replay()
        torch.npu.synchronize()
        samples = []
        for _ in range(14):
            a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) * 1000.0 / 6.0)
        graph_results.append({
            "label": label,
            "lengths": lengths,
            "expected_branch": expected_branch,
            "blocks": block_meta,
            "input_sha256": in_sha,
            "ids": g_sha,
            "us": round(statistics.median(samples[3:]), 3),
        })

    if graph_results[0]["ids"] != graph_results[-1]["ids"] or graph_results[0]["input_sha256"] != graph_results[-1]["input_sha256"]:
        raise RuntimeError("A1 vs A2 restore mismatch in NPUGraph A->B->A test")

    # 3. 11-layer distinct-buffer cold-L2 NPUGraph paired benchmark (bare no-sentinel PoolKeyIndexer)
    del graph, s_table, s_cache, s_q, s_w
    torch.npu.empty_cache()

    # Dedicated 384 MiB buffer (> 2.2x 168 MiB L2 on Ascend910_9362 / 192 MiB on 9391) written outside every timed interval
    # so both R=1 (55 MiB pooled keys) and R=4 (220 MiB pooled keys) measure true cold-L2 replay.
    l2_evict = torch.zeros((L2_EVICT_MIB * 1024 * 1024 // 4,), dtype=torch.int32, device="npu")
    cold_11l = {}
    L = 11
    bench_cases = [(1, False), (4, False)]
    if profile:
        bench_cases.append((4, True))
    for R, nonempty in bench_cases:
        seq_k = 81920
        pages_per_req = (seq_k + 127) // 128  # 640 pages
        torch.manual_seed(70000 + R)
        # Distinct per-layer cache, q, w across all 11 MLA layers
        tables = []
        caches = []
        qs = []
        ws = []
        in_h = sha256()
        for l_idx in range(L):
            tb = torch.zeros(R, pages_per_req, dtype=torch.int32)
            tb[:, :] = torch.randperm(R * pages_per_req).reshape(R, pages_per_req).int()
            ca = torch.randn(R * pages_per_req, 32, 1, 128, dtype=torch.bfloat16)
            ql = torch.randn(R * 4, 32, 128, dtype=torch.bfloat16)
            wl = torch.randn(R * 4, 32, dtype=torch.bfloat16)
            for t_cpu in (tb, ca, ql, wl):
                in_h.update(t_cpu.view(torch.uint8).numpy().tobytes())
            tables.append(tb.npu())
            caches.append(ca.npu())
            qs.append(ql.npu())
            ws.append(wl.npu())
        aq = torch.arange(4, R * 4 + 1, 4, dtype=torch.int64, device="npu")
        ak = torch.full((R,), seq_k // 4, dtype=torch.int64, device="npu")
        pt = torch.full((R,), seq_k % 4, dtype=torch.int64, device="npu")

        meta_11l = SimpleNamespace(
            positions=torch.arange(seq_k - 4, seq_k, dtype=torch.int64, device="npu").repeat(R),
            cum_query_lens=aq,
        )

        def run_11l():
            outs = []
            for l_idx in range(L):
                if nonempty:
                    oi, _ = pool_key_indexer_nonempty(
                        prod_kernel, qs[l_idx], caches[l_idx], ws[l_idx], pt,
                        actual_seq_q=aq, actual_seq_k=ak, block_table=tables[l_idx],
                        topk=2048, pool_size=4,
                    )
                    outs.append(pack_keypool_indices(oi, meta_11l, 2048, 4))
                    continue
                oi, _ = torch.ops.cann_ops_transformer.pool_key_indexer(
                    qs[l_idx], caches[l_idx], ws[l_idx], pt,
                    actual_seq_q=aq,
                    actual_seq_k=ak,
                    block_table=tables[l_idx],
                    layout_q="TND",
                    layout_k="PA_BBND",
                    topk=2048,
                    pool_size=4,
                    mask_mode=3,
                    return_value=False,
                )
                outs.append(oi)
            return outs

        _ = run_11l()
        torch.npu.synchronize()
        g11 = torch.npu.NPUGraph()
        with torch.npu.graph(g11):
            g11_outs = run_11l()
        torch.npu.synchronize()
        for _ in range(5):
            l2_evict.add_(1)
            torch.npu.synchronize()
            g11.replay()
            torch.npu.synchronize()
        t_samples = []
        for _ in range(25):
            l2_evict.add_(1)
            torch.npu.synchronize()
            e0, e1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            e0.record()
            g11.replay()
            e1.record()
            e1.synchronize()
            t_samples.append(e0.elapsed_time(e1))
        out_h = sha256()
        for oi in g11_outs:
            out_h.update(oi.contiguous().cpu().view(torch.uint8).numpy().tobytes())
        suffix = "_nonempty" if nonempty else ""
        cold_11l[f"R{R}_81920_11L{suffix}"] = {
            "input_sha256": in_h.hexdigest(),
            "ids_sha256": out_h.hexdigest(),
            "l2_evict_mib": L2_EVICT_MIB,
            "ms_11l": round(statistics.median(t_samples), 4),
        }
        del g11, g11_outs, tables, caches, qs, ws
        torch.npu.empty_cache()
    del l2_evict
    torch.npu.empty_cache()

    files = opened(fd, watched)
    os.close(fd)
    if hashes != artifact_hashes():
        raise ValueError("PoolKeyIndexer binary changed during verification run")
    if files != [args.expect]:
        raise ValueError(f"Unexpected PoolKeyIndexer binary opened: {files}, expected {[args.expect]}")

    report = {
        "expect": args.expect,
        "opened": files,
        "tested_path": str(tested.resolve()),
        "artifact_sha256": hashes,
        "max_split_batch": max_batch,
        "eager_boundaries": eager_results,
        "graph_aba": graph_results,
        "cold_11l_bench": cold_11l,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "expect": args.expect, "opened": files,
                      "eager_cases": len(eager_results), "graph_aba_steps": len(graph_results),
                      "cold_11l_keys": sorted(cold_11l)}, indent=2), flush=True)


def main():
    if not __debug__:
        raise RuntimeError(
            "test_patch014_p8_512.py requires Python assertions enabled (do not run with -O / PYTHONOPTIMIZE)"
        )
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect", choices=("stock", "private"))
    parser.add_argument("--stock-opp", type=Path, default=None)
    parser.add_argument("--candidate-opp", type=Path, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compare", nargs=2, metavar=("STOCK_JSON", "PRIVATE_JSON"), type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--build-manifest", type=Path, default=None)
    parser.add_argument("--aic-cores", type=int, choices=(20, 24))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.compare:
        compare_reports(
            args.compare[0], args.compare[1], args.manifest, args.out,
            build_manifest=args.build_manifest, aic_cores=args.aic_cores,
        )
        return
    if not args.expect or args.out is None:
        parser.error("--expect and --out are required unless --compare is used")
    run_probe(args)


if __name__ == "__main__":
    main()
