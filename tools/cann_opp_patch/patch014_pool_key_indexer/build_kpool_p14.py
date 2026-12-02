"""Reproducible environment-adaptive builder for PATCH-014-20261126:
PoolKeyIndexer p8_512_full (parts<=8 dynamic split + ProcessVec/ProcessLD top-512 trim).

Builds a private Ascend910_93 (Atlas A3) PoolKeyIndexer kernel overlay from verified
stock CANN 9.2.1 OPP sources without mutating the system OPP directory.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

DEFAULT_OPP = Path("/usr/local/Ascend/cann-9.2.1/opp")
TBE = Path("built-in/op_impl/ai_core/tbe")
KERNEL = TBE / "kernel/ascend910_93/ops_transformer/pool_key_indexer"
DEFAULT_STEM = "PoolKeyIndexer_d691926068564664d3dcb48afebddedb"
BUILDER_MARKER = ".patch014_kpool_builder"
BUILDER_MARKER_CONTENT = "patch014-kpool-builder-v1\n"
A3_SOC_RE = re.compile(r"^Ascend910_93[0-9A-Za-z_]*$")

STOCK_KERNEL_H_SHA = "ecee9ccf807ec8ea10970985786d025879de9e7fa894126324e33fa2094fd666"
STOCK_SVC_VEC_H_SHA = "9ccdec728327b3d662e3fef7be5a367619a50bd3d70ca73ed97f84a200f1b615"
STOCK_VEC_H_SHA = "950c5f7fd6916d53a2dbb612a7a998676aa8453f5d1d47eb961067b9eb56098f"


def replace_once(text: str, old: str, new: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence, found {cnt} for:\n{old}")
    return text.replace(old, new, 1)


def extract_function_body(text: str, sig_marker: str) -> tuple[str, str, str]:
    """Extract the unique brace-balanced C++ function definition starting at sig_marker."""
    cnt = text.count(sig_marker)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence of function signature, found {cnt}: {sig_marker}")
    start = text.index(sig_marker)
    i = start
    n = len(text)
    depth = 0
    seen_open = False
    in_line_comment = False
    in_block_comment = False
    in_str = False
    in_chr = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_str:
            if ch == "\\":
                i += 1
            elif ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\":
                i += 1
            elif ch == "'":
                in_chr = False
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth == 0:
                    end = i + 1
                    return text[:start], text[start:end], text[end:]
        i += 1
    raise ValueError(f"Unterminated function body for: {sig_marker}")


def normalize_opc_soc_version(soc: str) -> str:
    s = soc.strip()
    if s.lower().startswith("ascend910_93"):
        s = "Ascend" + s[len("ascend") :]
    if not A3_SOC_RE.fullmatch(s):
        raise ValueError(
            f"Unsupported --soc-version {soc!r}: PATCH-014 targets Atlas A3 (Ascend910_93* only, "
            "e.g. Ascend910_9362 or Ascend910_9391)."
        )
    return s


def resolve_opp_path(opp_arg: Path | None) -> Path:
    if opp_arg is not None:
        return opp_arg.resolve()
    env_opp = os.environ.get("ASCEND_OPP_PATH", "").strip()
    if env_opp:
        return Path(env_opp).resolve()
    return DEFAULT_OPP.resolve()


def resolve_stem(opp: Path, stem_arg: str | None) -> str:
    kernel_dir = opp / KERNEL
    candidates = sorted(
        p.stem
        for p in kernel_dir.glob("PoolKeyIndexer_*.json")
        if (kernel_dir / f"{p.stem}.o").is_file()
    )
    if not candidates:
        raise FileNotFoundError(f"No matching PoolKeyIndexer_*.{{json,o}} pairs found under {kernel_dir}")
    if stem_arg is not None:
        if (
            not stem_arg
            or Path(stem_arg).name != stem_arg
            or "/" in stem_arg
            or "\\" in stem_arg
            or ".." in stem_arg
            or not stem_arg.startswith("PoolKeyIndexer_")
        ):
            raise ValueError(
                f"Invalid --stem {stem_arg!r}: must be a plain PoolKeyIndexer_* basename inside {kernel_dir}"
            )
        if stem_arg not in candidates:
            raise FileNotFoundError(
                f"Requested --stem {stem_arg!r} not found as a {{.json,.o}} pair under {kernel_dir}; "
                f"available candidates: {candidates}"
            )
        return stem_arg
    if DEFAULT_STEM in candidates:
        return DEFAULT_STEM
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"Could not uniquely determine PoolKeyIndexer stem under {kernel_dir}; "
        f"found {candidates}. Pass --stem explicitly."
    )


def _has_exact_builder_marker(directory: Path) -> bool:
    marker = directory / BUILDER_MARKER
    if not marker.is_file() or marker.is_symlink():
        return False
    try:
        return marker.read_text(encoding="utf-8") == BUILDER_MARKER_CONTENT
    except OSError:
        return False


def validate_output_directory(directory: Path, opp: Path, *, clean: bool) -> None:
    if directory == directory.parent:
        raise ValueError(f"Refusing to use filesystem root as build directory: {directory}")
    if directory == opp or directory.is_relative_to(opp) or opp.is_relative_to(directory):
        raise ValueError(
            f"Build directory {directory} overlaps selected stock OPP path {opp}; "
            "choose an isolated output directory outside the stock OPP tree."
        )
    if directory.exists():
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Output path must be a real directory: {directory}")
        is_empty = next(directory.iterdir(), None) is None
        if clean:
            if not is_empty and not _has_exact_builder_marker(directory):
                raise ValueError(
                    f"Refusing --clean on directory not owned by build_kpool_p14.py: {directory} "
                    f"(missing exact {BUILDER_MARKER} marker)"
                )
            if not is_empty:
                shutil.rmtree(directory)
        elif not is_empty:
            raise FileExistsError(
                f"Build directory must be nonexistent or empty on first use: {directory} "
                "(pass --clean only on an existing build_kpool_p14.py output directory)"
            )


def specialize_p8_512_full(
    source: Path,
    parts: int = 8,
    native_causal_boundary: bool = True,
) -> None:
    # 1. Patch pool_key_indexer_kernel_arch22.h: parts<=8 dynamic split + any_split + native causal boundary fallback
    #    Note: coreNum >= 2 * constInfo.batchSize bounds split to B <= floor(coreNum / 2)
    #    (e.g. B <= 10 on 20-AIC Ascend910_9362, B <= 12 on 24-AIC Ascend910_9391), with q <= 4
    #    per nonempty request and next <= coreNum guaranteed.
    kpath = source / "op_kernel/arch22/pool_key_indexer_kernel_arch22.h"
    if sha256(kpath.read_bytes()).hexdigest() != STOCK_KERNEL_H_SHA:
        raise ValueError(
            f"Unexpected stock kernel header SHA-256: {kpath} "
            "(PATCH-014 requires audited stock CANN 9.2.1 PoolKeyIndexer sources)"
        )
    ktext = kpath.read_text(encoding="utf-8")
    marker = "    uint32_t usedCoreNum = 0U;"
    ktext = replace_once(ktext, marker, marker + "\n    uint32_t glmLdRows = 0U;\n    uint32_t glmLdParts = 0U;")
    marker = "    uint32_t totalBlockNum = GetTotalBaseBlockNum();"
    body = """    if constexpr (LAYOUT_T == PkiLayout::TND && PAGE_ATTENTION) {
        if (constInfo.kHeadNum == 1 && constInfo.sparseCount == 512 && constInfo.poolSize == 4 &&
            constInfo.attenMaskFlag && constInfo.batchSize > 0 &&
            coreNum >= 2 * constInfo.batchSize) {
            uint32_t cap = Min(static_cast<uint32_t>(MAX_PARTS), static_cast<uint32_t>(coreNum / constInfo.batchSize));
            uint32_t next = 0;
            bool eligible = true;
            bool anySplit = false;
            PkiCommon::SplitCoreInfo assigned{};
            uint32_t rows = 0, parts = 0;
            for (uint32_t b = 0; b < constInfo.batchSize; ++b) {
                uint32_t q, k, original;
                GetS1S2ActualSeqLen(b, q, k, original);
                if (q == 0) { continue; }
                if (q > 4 || k == 0 || original < q) { eligible = false; break; }
                uint32_t blocks = CeilDiv(k, S2_BASE_SIZE);
                uint32_t first = (original - q + 1U) / 4U;
                uint32_t n = (blocks >= 8 && CeilDiv(first, S2_BASE_SIZE) == blocks) ? Min(cap, blocks) : 1U;
                anySplit = anySplit || (n > 1U);
                if (curCoreIdx >= next && curCoreIdx < next + n) {
                    uint32_t j = curCoreIdx - next;
                    assigned.bN2Start = assigned.bN2End = b;
                    assigned.gS1Start = assigned.gS1End = 0;
                    assigned.s2Start = j * blocks / n;
                    assigned.s2End = (j + 1U) * blocks / n - 1U;
                    assigned.isLD = j == 0 && n > 1;
                    if (assigned.isLD) { rows = q; parts = n; }
                }
                next += n;
            }
            if (eligible && anySplit) {
                info = assigned;
                coreNum = next;
                glmLdRows = rows;
                glmLdParts = parts;
                return;
            }
        }
    }
"""
    if native_causal_boundary:
        old_n = "uint32_t n = (blocks >= 8 && CeilDiv(first, S2_BASE_SIZE) == blocks) ? Min(cap, blocks) : 1U;"
        body = replace_once(
            body,
            old_n,
            "if (blocks >= 8 && CeilDiv(first, S2_BASE_SIZE) != blocks) { eligible = false; break; }\n"
            "                uint32_t n = blocks >= 8 ? Min(cap, blocks) : 1U;",
        )
    ktext = replace_once(ktext, marker, body.replace("MAX_PARTS", str(parts)) + marker)
    ktext = replace_once(ktext, "vectorService.ProcessLD();", "vectorService.ProcessLD(glmLdRows, glmLdParts);")
    kpath.write_text(ktext, encoding="utf-8")

    # 2. Patch pool_key_indexer_vector.h: add optional suspend parameter to MrgBasicBlock
    vhpath = source / "op_kernel/arch22/pool_key_indexer_vector.h"
    if sha256(vhpath.read_bytes()).hexdigest() != STOCK_VEC_H_SHA:
        raise ValueError(
            f"Unexpected stock vector helper header SHA-256: {vhpath} "
            "(PATCH-014 requires audited stock CANN 9.2.1 PoolKeyIndexer sources)"
        )
    vhtext = vhpath.read_text(encoding="utf-8")
    vhtext = replace_once(
        vhtext,
        "__aicore__ inline void MrgBasicBlock(const LocalTensor<float> &dst, const LocalTensor<float> &src, int64_t blockNum,\n"
        "                                     int64_t basicBlockSize)\n"
        "{\n"
        "    // 初始化合并排序参数\n"
        "    AscendC::MrgSort4Info params;\n"
        "    params.elementLengths[MRG_QUE_0] = basicBlockSize;\n"
        "    params.elementLengths[MRG_QUE_1] = basicBlockSize;\n"
        "    params.elementLengths[MRG_QUE_2] = basicBlockSize;\n"
        "    params.elementLengths[MRG_QUE_3] = basicBlockSize;\n"
        "    params.ifExhaustedSuspension = false;",
        "__aicore__ inline void MrgBasicBlock(const LocalTensor<float> &dst, const LocalTensor<float> &src, int64_t blockNum,\n"
        "                                     int64_t basicBlockSize, bool suspend = false)\n"
        "{\n"
        "    // 初始化合并排序参数\n"
        "    AscendC::MrgSort4Info params;\n"
        "    params.elementLengths[MRG_QUE_0] = basicBlockSize;\n"
        "    params.elementLengths[MRG_QUE_1] = basicBlockSize;\n"
        "    params.elementLengths[MRG_QUE_2] = basicBlockSize;\n"
        "    params.elementLengths[MRG_QUE_3] = basicBlockSize;\n"
        "    params.ifExhaustedSuspension = suspend;",
    )
    vhpath.write_text(vhtext, encoding="utf-8")

    # 3. Patch pool_key_indexer_service_vector_arch22.h:
    #    (a) ProcessVec inner top-512 trim (MrgBasicBlock suspend=true + SparseTopK(512, 512))
    #    (b) ProcessVec workspace copy-out & brace-bounded ProcessLD merge/extract top-512 trim + knownRows/knownParts
    svpath = source / "op_kernel/arch22/pool_key_indexer_service_vector_arch22.h"
    if sha256(svpath.read_bytes()).hexdigest() != STOCK_SVC_VEC_H_SHA:
        raise ValueError(
            f"Unexpected stock service vector header SHA-256: {svpath} "
            "(PATCH-014 requires audited stock CANN 9.2.1 PoolKeyIndexer sources)"
        )
    svtext = svpath.read_text(encoding="utf-8")
    if svtext.count("ProcessLD()") != 2:
        raise ValueError("Expected declaration and definition of ProcessLD()")
    svtext = svtext.replace("ProcessLD()", "ProcessLD(uint32_t knownRows, uint32_t knownParts)")

    old_vec_merge = """                    LocalTensor<float> tt = SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2];
                    // 前4块直接精排覆盖到globalTopkUb_
                    if (info.s2Idx - blockS2StartIdx_ < 4) {
                        MrgBasicBlock(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], tt,
                                      static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_);
                    } else {
                        if (globalTopkUbCacheIdx > 0) {
                            MrgBasicBlock(tmpSortBuf, tt, static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_);
                            PipeBarrier<PIPE_V>();
                            DataCopy(SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2], tmpSortBuf,
                                     (globalTopkUbCacheIdx + 1) * s2BaseSize_ * 2);
                        }
                        PipeBarrier<PIPE_V>();
                        SparseTopK(globalTopkUb_[innerS1Idx * BASE_TOPK * 2],
                                   SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2], tmpSortBuf, BASE_TOPK,
                                   s2BaseSize_ * (globalTopkUbCacheIdx + 1));
                    }"""
    new_vec_merge = """                    LocalTensor<float> tt = SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2];
                    const bool trim512 = (constInfo_.sparseCount == 512U && poolSize_ == 4U && s2BaseSize_ == 512);
                    // 前4块直接精排覆盖到globalTopkUb_
                    if (info.s2Idx - blockS2StartIdx_ < 4) {
                        MrgBasicBlock(globalTopkUb_[innerS1Idx * BASE_TOPK * 2], tt,
                                      static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_, trim512);
                    } else {
                        if (globalTopkUbCacheIdx > 0) {
                            MrgBasicBlock(tmpSortBuf, tt, static_cast<int64_t>(globalTopkUbCacheIdx + 1), s2BaseSize_, trim512);
                            PipeBarrier<PIPE_V>();
                            int64_t copyCnt = trim512 ? 512 : ((globalTopkUbCacheIdx + 1) * s2BaseSize_);
                            DataCopy(SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2], tmpSortBuf, copyCnt * 2);
                        }
                        PipeBarrier<PIPE_V>();
                        int64_t keepK = trim512 ? 512 : static_cast<int64_t>(BASE_TOPK);
                        int64_t mrgSz = trim512 ? 512 : (s2BaseSize_ * (globalTopkUbCacheIdx + 1));
                        SparseTopK(globalTopkUb_[innerS1Idx * BASE_TOPK * 2],
                                   SortedBasicBlock_[innerS1Idx * BASE_TOPK * 2], tmpSortBuf, keepK, mrgSz);
                    }"""
    svtext = replace_once(svtext, old_vec_merge, new_vec_merge)

    old_out = "PkiServiceVec::CopyOut(vec1ResGm[wsOffset], globalTopkUb_[innerS1Idx * BASE_TOPK * 2], 2 * BASE_TOPK);"
    new_out = (
        "uint32_t ldTopKOut = (constInfo_.sparseCount == 512U && poolSize_ == 4U) ? 512U : static_cast<uint32_t>(BASE_TOPK);\n"
        "                PkiServiceVec::CopyOut(vec1ResGm[wsOffset], globalTopkUb_[innerS1Idx * BASE_TOPK * 2], 2 * ldTopKOut);"
    )
    svtext = replace_once(svtext, old_out, new_out)

    # Strictly scope all ProcessLD edits to the brace-balanced ProcessLD(...) function body.
    head, body_ld, tail = extract_function_body(svtext, "PoolKeyIndexerServiceVector<LIT>::ProcessLD(")

    begin = "    for (uint32_t innerS1Idx = 0; innerS1Idx < s1BaseSize_; innerS1Idx++) {\n        needFd"
    end_marker = "    if (s1ProcNum == 0)"
    if body_ld.count(begin) != 1:
        raise ValueError(f"Expected 1 occurrence in ProcessLD for:\n{begin}")
    first = body_ld.index(begin)
    if body_ld.count(end_marker, first) != 1:
        raise ValueError(f"Expected 1 occurrence of '{end_marker}' after scan loop in ProcessLD")
    last = body_ld.index(end_marker, first)
    body_ld = (
        body_ld[:first]
        + "    if (knownRows != 0) {\n"
        + "        s1ProcNum = knownRows;\n"
        + "        s1LdStartIdx = s1BaseSize_ / 2 - CeilDiv(knownRows, 2U);\n"
        + "    } else {\n"
        + "".join("    " + ln if ln.strip() else ln for ln in body_ld[first:last].splitlines(keepends=True))
        + "    }\n"
        + body_ld[last:]
    )

    body_ld = replace_once(
        body_ld,
        "    int32_t curCubeId = blockId_ / 2;",
        "    int32_t curCubeId = blockId_ / 2;\n"
        "    const uint32_t ldTopK = (constInfo_.sparseCount == 512U && poolSize_ == 4U) ? 512U : static_cast<uint32_t>(BASE_TOPK);",
    )
    body_ld = replace_once(
        body_ld,
        "            if (isS2End == 1) {",
        "            if (isS2End == 1 || (knownParts != 0 && tmpCubeId + 1 >= curCubeId + static_cast<int32_t>(knownParts))) {",
    )

    # ProcessLD top-K width edits (pinned to verified CANN 9.2.1 SHA-256 + brace-balanced ProcessLD body).
    for old_s, new_s in [
        ("static_cast<uint16_t>(2 * BASE_TOPK * sizeof(int32_t))", "static_cast<uint16_t>(2 * ldTopK * sizeof(int32_t))"),
        ("valueOffset += 2 * BASE_TOPK;", "valueOffset += 2 * ldTopK;"),
        ("valueOffset = 2 * BASE_TOPK;", "valueOffset = 2 * ldTopK;"),
        ("params.elementLengths[0] = BASE_TOPK;", "params.elementLengths[0] = ldTopK;"),
        ("params.elementLengths[1] = BASE_TOPK;", "params.elementLengths[1] = ldTopK;"),
        ("params.elementLengths[2] = BASE_TOPK;", "params.elementLengths[2] = ldTopK;"),
        ("params.elementLengths[3] = BASE_TOPK;", "params.elementLengths[3] = ldTopK;"),
        ("srcList.src2 = curValueIdxUb[2 * BASE_TOPK];", "srcList.src2 = curValueIdxUb[2 * ldTopK];"),
        ("srcList.src3 = curValueIdxUb[4 * BASE_TOPK];", "srcList.src3 = curValueIdxUb[4 * ldTopK];"),
        ("srcList.src4 = curValueIdxUb[6 * BASE_TOPK];", "srcList.src4 = curValueIdxUb[6 * ldTopK];"),
        ("DataCopy(curValueIdxUb, tmpUb, 2 * BASE_TOPK);", "DataCopy(curValueIdxUb, tmpUb, 2 * ldTopK);"),
        ("Extract(outValueUb, outIdxUb, curValueIdxUb, (BASE_TOPK / 32));", "Extract(outValueUb, outIdxUb, curValueIdxUb, (ldTopK / 32));"),
    ]:
        if body_ld.count(old_s) < 1:
            raise ValueError(f"Expected at least 1 occurrence inside ProcessLD: {old_s}")
        body_ld = body_ld.replace(old_s, new_s)
    svpath.write_text(head + body_ld + tail, encoding="utf-8")


def build(
    directory: Path,
    *,
    opp_path: Path | None = None,
    soc_version: str | None = None,
    stem_override: str | None = None,
    parts: int = 8,
    native_causal_boundary: bool = True,
    clean: bool = False,
    jobs: int = 16,
) -> None:
    if isinstance(jobs, bool) or jobs < 1:
        raise ValueError(f"--jobs must be a positive integer (>= 1), got {jobs!r}")
    if shutil.which("opc") is None:
        raise RuntimeError(
            "'opc' compiler not found in PATH. Source your CANN environment first "
            "(e.g. 'source /usr/local/Ascend/cann-9.2.1/set_env.sh' or 'source /usr/local/Ascend/ascend-toolkit/set_env.sh')."
        )
    opp = resolve_opp_path(opp_path)
    if not (opp / KERNEL).is_dir():
        raise FileNotFoundError(f"Stock Atlas A3 PoolKeyIndexer directory not found: {opp / KERNEL}")
    stem = resolve_stem(opp, stem_override)
    raw_soc = soc_version or os.environ.get("SOC_VERSION", "").strip() or "Ascend910_9391"
    opc_soc = normalize_opc_soc_version(raw_soc)

    if directory.is_symlink():
        raise ValueError(f"Refusing symlink output path: {directory} (pass a real target directory)")
    directory = directory.resolve()
    validate_output_directory(directory, opp, clean=clean)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / BUILDER_MARKER).write_text(BUILDER_MARKER_CONTENT, encoding="utf-8")

    native = opp / TBE
    driver = directory / "dynamic/pool_key_indexer.py"
    driver.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(native / "impl/ops_transformer/dynamic/pool_key_indexer.py", driver)
    source = directory / "ascendc/pool_key_indexer"
    shutil.copytree(native / "impl/ops_transformer/ascendc/pool_key_indexer", source)
    (source.parent / "common").symlink_to(native / "impl/ops_transformer/ascendc/common")
    specialize_p8_512_full(
        source,
        parts=parts,
        native_causal_boundary=native_causal_boundary,
    )

    private = directory / "opp"
    parent = Path()
    for component in KERNEL.parts:
        (private / parent).mkdir(exist_ok=True)
        for sibling in (opp / parent).iterdir():
            if sibling.name != component:
                (private / parent / sibling.name).symlink_to(sibling.resolve())
        parent /= component
    output = private / KERNEL
    output.mkdir(exist_ok=True)
    for f in (opp / KERNEL).iterdir():
        if f.stem != stem:
            (output / f.name).symlink_to(f)

    native_meta = json.loads((opp / KERNEL / (stem + ".json")).read_text(encoding="utf-8"))
    support = native_meta["supportInfo"]
    args = {
        "op_type": "PoolKeyIndexer",
        "op_list": [{"bin_filename": stem, **{k: support[k] for k in ("inputs", "outputs", "attrs")}}],
    }
    params = directory / "params.json"
    params.write_text(json.dumps(args), encoding="utf-8")
    env = dict(
        os.environ,
        ASCEND_OPP_PATH=str(opp),
        HI_PYTHON="python3",
        TILINGKEY_PAR_COMPILE="1",
        BIN_FILENAME_HASHED="1",
        MAKEFLAGS=f"-j{jobs}",
        TE_PARALLEL_COMPILER=str(jobs),
    )
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    subprocess.run(
        [
            "opc",
            str(driver),
            "--main_func=pool_key_indexer",
            "--input_param=" + str(params),
            "--soc_version=" + opc_soc,
            "--output=" + str(output),
            "--impl_mode=high_performance,optional",
            "--simplified_key_mode=0",
            "--op_mode=dynamic",
        ],
        env=env,
        cwd=directory,
        check=True,
    )
    new_meta = json.loads((output / (stem + ".json")).read_text(encoding="utf-8"))
    if {x["tilingKey"] for x in native_meta["kernelList"]} != {x["tilingKey"] for x in new_meta["kernelList"]} or (
        support["simplifiedKey"] != new_meta["supportInfo"]["simplifiedKey"]
    ):
        raise ValueError("Built PoolKeyIndexer metadata does not match native dispatch keys")
    stock_hashes = {ext: sha256((opp / KERNEL / (stem + ext)).read_bytes()).hexdigest() for ext in (".o", ".json")}
    candidate_hashes = {ext: sha256((output / (stem + ext)).read_bytes()).hexdigest() for ext in (".o", ".json")}
    if new_meta.get("sha256") != candidate_hashes[".o"]:
        raise ValueError("Built PoolKeyIndexer metadata does not match its binary SHA-256")
    if candidate_hashes[".o"] == stock_hashes[".o"]:
        raise ValueError("Built PoolKeyIndexer binary is identical to stock")
    manifest = {
        "opp_path": str(opp),
        "soc_version": opc_soc,
        "stem": stem,
        "parts": parts,
        "trim512_vec_and_ld": True,
        "split_batch_limit": "half_aic",
        "native_causal_boundary": native_causal_boundary,
        "any_split": True,
        "stock_sha256": stock_hashes,
        "sha256": candidate_hashes,
    }
    (directory / "build-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "opp_path": str(opp),
                "soc_version": opc_soc,
                "stem": stem,
                "parts": parts,
                "private_opp": str(private),
                "sha256": manifest["sha256"],
                "variants": len(new_meta["kernelList"]),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Build a private Atlas A3 CANN 9.2.1 OPP overlay for PoolKeyIndexer (PATCH-014)."
    )
    p.add_argument("directory", type=Path, help="Isolated output build directory (must be nonexistent or empty on first use).")
    p.add_argument("--opp-path", type=Path, default=None, help="Stock CANN 9.2.1 opp directory (defaults to $ASCEND_OPP_PATH).")
    p.add_argument(
        "--soc-version",
        type=str,
        default=None,
        help="Target Atlas A3 SoC for opc (Ascend910_93*; defaults to $SOC_VERSION or Ascend910_9391).",
    )
    p.add_argument("--stem", type=str, default=None, help="Plain PoolKeyIndexer_* basename inside the stock kernel directory.")
    p.add_argument("--parts", type=int, default=8, choices=(2, 4, 8))
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--native-causal-boundary", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--clean",
        action="store_true",
        help="Remove an existing build_kpool_p14.py output directory before building (requires exact builder marker and refuses paths overlapping --opp-path).",
    )
    a = p.parse_args()
    build(
        a.directory,
        opp_path=a.opp_path,
        soc_version=a.soc_version,
        stem_override=a.stem,
        parts=a.parts,
        native_causal_boundary=a.native_causal_boundary,
        clean=a.clean,
        jobs=a.jobs,
    )
