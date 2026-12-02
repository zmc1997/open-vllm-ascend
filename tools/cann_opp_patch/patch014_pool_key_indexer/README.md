# PATCH-014-20261126：`PoolKeyIndexer` `p8_512_full`（8 核长历史切分 + `ProcessVec`/`ProcessLD` 全链路 Top-512 裁剪）

## 1. 目标、优化点与 `PATCH-002` 叠放口径

针对 Ascend910_93（A3）CANN 9.2.1 的 `PoolKeyIndexer`（`PoolKeyIndexer_d691926068564664d3dcb48afebddedb`），本补丁是 `PATCH-002-20261125`（4 核切分、`BASE_TOPK=2048` 归并）的**严格超集替代补丁**，两者 `before` 均锚定原厂 stock CANN 9.2.1 SHA-256（`4624a6ad...` / `71de9b49...`）。
- **禁止在已安装 `PATCH-002` 的 OPP 树上直接执行 `PATCH-014/init_command.sh apply`**（预检会正确判定两文件为 `drift` 并拒绝覆盖）。
- **正确升级/部署路径**：(a) 若原地升级已安装 `PATCH-002` 的 OPP 树，先执行 `PATCH-002-20261125/init_command.sh rollback` 还原至 stock，确认 `PATCH-014-20261126/init_command.sh status` 输出 2/2 `baseline`，再执行 `PATCH-014-20261126/init_command.sh apply`；或 (b) 新建干净的 stock CANN 9.2.1 私有 OPP 副本目录后直接执行 `PATCH-014-20261126/init_command.sh apply`。

核心改进（全部严格限定于 `sparseCount == 512 && poolSize == 4`，其余调用 100% 走原版路径）：

1. **动态 8 路 Cube 核切分（`parts <= 8`）**：将长历史（至少一条非空请求 `blocks >= 8` 且整批未跨因果边界、每条非空请求 `q <= 4`、按物理核数自然放开至全部物理批行 `constInfo.batchSize <= floor(coreNum / 2)`，即 20-AIC `Ascend910_9362` 支持 `batchSize <= 10`、24-AIC `Ascend910_9391` 支持 `batchSize <= 12`；注：下方第 2 节预编译二进制指纹为原 `batchSize <= 8` 归档版本，使用最新 `src/build_kpool_p14.py` 重编后即启用 `batchSize <= floor(coreNum / 2)`）单请求切分上限由 `PATCH-002` 的 `4` 提升至 `Min(8, coreNum / batchSize)`；保持 `anySplit |= (n > 1)` 与整批因果边界回退（`blocks >= 8 && CeilDiv(first, 512) != blocks`）。单请求（`R=1`）上限为 `8` 路；对于 `R=4`，配合 `PATCH-013` 去哨兵（`build_safe_nonempty_metadata`）或无哨兵裸 `PoolKeyIndexer` 路径（`batchSize=4`）在 20-AIC 9362 上切 `5` 路、在 24-AIC 9391 上切 `6` 路；未启用 `PATCH-013` 的原厂 `pool_key_indexer_nonempty` 封装路径（追加 1 行哨兵使 4 条真实请求对应 `batchSize=5`）在 20-AIC 9362 与 24-AIC 9391 上均为 `Min(8, coreNum / 5) = 4` 路，同时享受下述全链路 Top-512 裁剪收益。
2. **`ProcessVec` 内循环 Top-512 裁剪**：在 `sparseCount == 512 && poolSize == 4 && s2BaseSize_ == 512` 条件下，对每 4 块基础归并启用 `MrgBasicBlock(..., suspend=true)`（`ifExhaustedSuspension=true`，首个输入列表耗尽即提前中止归并且已产出不少于 512 个候选），并将 `SortedBasicBlock` 回拷与 `SparseTopK` 长度由 `2048` 裁剪至 `512`（`keepK=512, mrgSz=512`，拷出与 `SparseTopK` 宽度缩减 75%），同时保持与原版逐位一致的降序与平票次序。
3. **Workspace 回写与 `ProcessLD` Top-512 裁剪**：将各分段核写回 GM workspace 与 leader 核 `ProcessLD` 读入、`MrgSort`、UB 回拷及 `Extract` 长度均由 `BASE_TOPK=2048` 裁剪至 `ldTopK=512`（workspace GM 读写与 `ProcessLD` UB 拷出/`Extract` 长度缩减 75%），保留 `knownRows`/`knownParts` 短路扫描优化。

## 2. 基线与清单指纹

- **目标产物范围**：CANN 9.2.1 OPP 算子库（`built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/pool_key_indexer/`）；推荐在隔离 Decode `ASCEND_OPP_PATH` 副本上部署，避免直接修改系统镜像 `/usr/local/Ascend/cann-9.2.1/opp`。
- **`manifest.json` SHA-256**：`257dabc84a787e23d15ed5234ed95236a8592973120f0e05bcb10ea08164a149`
- **可复现构建脚本**：`src/build_kpool_p14.py`（强校验 3 份 stock CANN 9.2.1 源码头文件 SHA-256：`pool_key_indexer_kernel_arch22.h = ecee9ccf...`、`pool_key_indexer_service_vector_arch22.h = 9ccdec72...`、`pool_key_indexer_vector.h = 950c5f7f...`，并校验 `tilingKey` 与 `simplifiedKey` 与原版完全一致）。

| 路径 | `before` (CANN 9.2.1 stock) SHA-256 | `after` (`p8_512_full`) SHA-256 |
|---|---|---|
| `built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/pool_key_indexer/PoolKeyIndexer_d691926068564664d3dcb48afebddedb.o` | `4624a6adcb05d8067c8798d3a4dcb3a98856c3065972ca7c422e7cb3d855f0f5` | `2925ead47bf2289cafc2c06e2ebdc4081d300c02e9eb1ec40eb2bb68bcfbb22d` |
| `built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/pool_key_indexer/PoolKeyIndexer_d691926068564664d3dcb48afebddedb.json` | `71de9b49487ee5a671d5841f3fbc5dccd26a1b73ebe5cedf5ac166b65702cd72` | `0ba19ee83dba26ae0a8a7d9cb8ebc2de9a6ec5741b7755c01fffe111570e10df` |

## 3. 部署、升级、验证与回滚命令（务必显式指定隔离 `PATCH_TARGET`）

```bash
# 若目标目录当前已安装 PATCH-002，须先用 PATCH-002 回滚至 stock 基线：
PATCH_PYTHON=/usr/local/python3.12.16/bin/python3 PATCH_TARGET=/path/to/private_opp \
  bash /path/to/PATCH-002-20261125/init_command.sh rollback

# 确认两文件处于 stock baseline（2/2 baseline），再 apply / verify / rollback：
PATCH_PYTHON=/usr/local/python3.12.16/bin/python3 PATCH_TARGET=/path/to/private_opp \
  bash /path/to/PATCH-014-20261126/init_command.sh status

PATCH_PYTHON=/usr/local/python3.12.16/bin/python3 PATCH_TARGET=/path/to/private_opp \
  bash /path/to/PATCH-014-20261126/init_command.sh apply

ASCEND_RT_VISIBLE_DEVICES=0 PATCH_TEST_DEVICE=0 \
PATCH_PYTHON=/usr/local/python3.12.16/bin/python3 PATCH_TARGET=/path/to/private_opp \
  bash /path/to/PATCH-014-20261126/init_command.sh verify

PATCH_PYTHON=/usr/local/python3.12.16/bin/python3 PATCH_TARGET=/path/to/private_opp \
  bash /path/to/PATCH-014-20261126/init_command.sh rollback
```

## 4. 实机全链路验证与性能实证（`zmc_dev_a`，Ascend910_9362，20 AIC，CANN 9.2.1，Driver 26.1.1）

完整归档证据位于：
- Pod 全链路验证：`evidence/patch_verify_p14_20261126/{patch.log,last_verify_report.json,rollback_opp_check.log,source_repro_check.log,raw/{stock,private}.json}`
- **已交付 `PATCH-013-20261125`** 双流配对实测（仅切换 `PATCH-002` 与 `PATCH-014` OPP）：`evidence/patch_verify_p14_20261126/{bench_shipped_p13_p14.py,shipped_p13_dualstream_p002.json,shipped_p13_dualstream_p014.json,shipped_p13_dualstream_summary.json}`
- 历史 `PATCH-013` 原型（Triton 写入核 + 512 列分块 packer）门限对比归档：`evidence/wave4_gates_20261126/{res_p4_2048.json,res_p8_512_full.json}`

### 4.1 正确性、边界与生命周期审计

- **独立隔离 OPP 树生命周期**：`status`（2/2 `baseline`）→ `apply`（2/2 `applied`）→ `verify`（`exit_code=0`，测试脚本 `48.627s` / 外层命令 `50s`）→ `rollback`（2/2 精确恢复 stock `before`）→ `status`（2/2 `baseline`）；系统 `/usr/local/Ascend/cann-9.2.1/opp` 全程零修改，`rollback_opp_check.log` 校验 `MATCH=True`。
- **防假通过与二进制加载审计**：
  - `PYTHONOPTIMIZE_GUARD_PASS`（`-O` / `PYTHONOPTIMIZE=1` 显式报错拦截，后续 `unset PYTHONOPTIMIZE`）
  - 串行双进程 `inotify` 打开审计：`stock` 进程仅打开 `["stock"]`（`before` 哈希），`private` 进程仅打开 `["private"]`（`after` 哈希），零跨进程或默认路径回退污染。
  - `compare_reports` 强校验全部 12 个命名 eager 用例（及 12 组互异输入指纹、含 tail 封装用例 `raw_ids != packed_ids`）、严格有序 7 步 `A→B→A` 序列（`A1..F` 6 步互异、`A1 != B` 输出且 `A1 == A2` 精确恢复）、必选 11L 键（`R1_81920_11L` & `R4_81920_11L` 输入/输出互异）、`l2_evict_mib >= 384` 及所有计时为有限正数（11 项反向故障注入全拒绝）。
- **12 组 Eager 逐位对拍（在 `pack_keypool_indices` 原地改写之前先克隆并哈希真实行原始算子输出 `raw_ids`，并在 `return_value=False`/`True` 两种模式下同时验证 `raw_ids`、封装后 `packed_ids` 及 `scores` 100% 逐位一致）**：
  - 覆盖全部 8 组 `PATCH-002` 边界用例（`short_c23_28`、`all_short_2req`、`blocks_7_no_split`、`blocks_8_split_threshold`、`blocks_7_and_8_pair`、`mixed_short_long`、`causal_boundary_80k`、`long_split_80k`）
  - 新增 4 组 `PATCH-014` 专项边界用例：`rank512_ties_80k`（跨越 rank 512 大规模相同分数平票压力，证实 `MrgBasicBlock(suspend=true)` + `SparseTopK(512, 512)` + `ldTopK=512` 逐位保序）、`single_req_80k_p8`（单请求 8 路全切分）、`batch4_80k_split`（4 请求长历史）与 `bare_empty_q0_mixed_80k`（裸 op `q=0` 空请求混合长历史）。
- **7 步生产 `return_value=False` 单图 `A→B→A` 动态切换（每步与 stock 及 eager 逐位一致，`A1 == A2`）**：

| 步骤 | 序列长度 | 期望分支 | Stock (µs) | `PATCH-014` (µs) | 比例 (`private/stock`) |
|---|---|---|---:|---:|---:|
| `A1_long_split` | `[82217, 82014]` | `split` | 196.100 | **65.703** | **0.3350×** |
| `B_all_short` | `[512, 512]` | `no_split` | 53.103 | **51.900** | **0.9773×** |
| `C_mixed_short_long` | `[512, 82014]` | `split` | 201.483 | **66.440** | **0.3298×** |
| `D_blocks7_no_split` | `[14336, 14336]` | `no_split` | 65.527 | **62.557** | **0.9547×** |
| `E_blocks8_split` | `[14343, 14343]` | `split` | 69.263 | **50.833** | **0.7339×** |
| `F_causal_boundary` | `[82015, 81924]` | `fallback_causal` | 195.510 | **180.873** | **0.9251×** |
| `A2_long_split_restored` | `[82217, 82014]` | `split` | 195.963 | **65.673** | **0.3351×** |

### 4.2 11 层 NPUGraph 实测（冷 L2 对比 stock CANN 9.2.1、已交付 `PATCH-013` 双流配对及历史原型对照）

1. **Pod `verify` 11L 真冷 L2 独立缓冲对拍（裸无哨兵 `PoolKeyIndexer`，每次计时区间外执行 `384 MiB` 独立缓冲写入驱逐 L2 缓存，全量 CPU cache 哈希输入指纹，11 层 `ids` 逐位一致）**：
   - `R=1, 81920`（`l2_evict_mib=384`）：`3.2716 → 0.6611 ms`（**`-2.6105 ms`，`4.9487×`** vs stock）
   - `R=4, 81920`（`l2_evict_mib=384`）：`2.9797 → 0.9218 ms`（**`-2.0579 ms`，`3.2325×`** vs stock）
2. **基于已交付 `PATCH-013-20261125`（编译态 AscendC 写入核 `edc3ba4f...` / `6abefe44...` + `build_safe_nonempty_metadata` + 单行 Triton `pack_keypool_indices`）的 11L 真冷权重双流配对实测**（仅切换 `PATCH-002` `bc630328...` 与 `PATCH-014` `2925ead4...` 隔离 OPP，`inotify` 审计 + `6/6` 11 层输出 SHA-256 逐位一致，`evidence/patch_verify_p14_20261126/shipped_p13_dualstream_summary.json`）：

| 工况 (11L) | 冷 L2 裸 PKI `P002→P014` (ms) | 冷 L2 双流 `P002→P014` (ms) | 冷 L2 双流净变 (ms) | 重复重放裸 PKI `P002→P014` (ms) | 重复重放双流 `P002→P014` (ms) | 重复重放双流净变 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `R=1, 81920` | `0.8953 → 0.6290` (`-0.2664`) | `1.8124 → 1.5237` | **-0.2887** | `0.8314 → 0.5900` (`-0.2414`) | `1.6928 → 1.4123` | **-0.2805** |
| `R=4, 8192` | `0.6358 → 0.6086` (`-0.0272`) | `1.7580 → 1.7585` | `+0.0004` | `0.5827 → 0.5660` (`-0.0167`) | `1.7045 → 1.6431` | **-0.0614** |
| `R=4, 32768` | `0.6756 → 0.6388` (`-0.0368`) | `1.7905 → 1.7397` | **-0.0508** | `0.6226 → 0.5699` (`-0.0527`) | `1.6892 → 1.6720` | **-0.0173** |
| **`R=4, 81920`** | `1.0130 → 0.8971` (`-0.1160`) | `2.0918 → 1.9445` | **-0.1473** | `0.9605 → 0.7941` (`-0.1664`) | `2.0064 → 1.8557` | **-0.1507** |
| `R=7, 81920` | `1.4444 → 1.3613` (`-0.0832`) | `2.6125 → 2.5294` | **-0.0831** | `1.4072 → 1.3433` (`-0.0638`) | `2.5546 → 2.4632` | **-0.0914** |
| `R=8, 81920` | `1.4761 → 1.4027` (`-0.0734`) | `2.6994 → 2.5718` | **-0.1275** | `1.4211 → 1.3286` (`-0.0925`) | `2.6010 → 2.4663` | **-0.1347** |

> 门限核对说明：在 20-AIC `Ascend910_9362`（`R=4` 无哨兵 `cap=5`）上，通过已交付 `PATCH-013-20261125` 实测 `R=4/81920` 双流净省为 **`-0.1473 ms`（384 MiB 冷 L2）/ `-0.1507 ms`（重复重放）**，较 `OPTIMIZATION_LEDGER.md` 所记 `0.165 ms` 9362 原型门限低 `0.014–0.018 ms`（主因已交付 `PATCH-013` 的 AscendC 写入核已将基线双流从 `2.0804 ms` 压低至 `2.0064 ms`，主分支掩盖占比略增）；同时在全部长历史档位均保持显著正收益（`R=1` `-0.289 ms`、`R=8` `-0.128~-0.135 ms`、`R=7` `-0.083~-0.091 ms`）且 6/6 逐位一致、零退化；在 24-AIC `Ascend910_9391` 集群上 `R=4` 无哨兵切分上限由 `5` 升至 `6`，是否推入集群上线以主控在 24-AIC 集群的正式对比裁决为准。

3. **历史原型对照归档（`PATCH-013` 原型：Triton 写入核 + 512 列分块 packer，`evidence/wave4_gates_20261126/res_{p4_2048,p8_512_full}.json`，重复重放口径，10/10 逐位一致 `vals_max_diff = 0.0`）**：

| 工况 (11L) | `PATCH-002` 裸 PKI (ms) | `PATCH-014` 裸 PKI (ms) | 裸 PKI 增量 (ms) | `PATCH-002` + `PATCH-013` 原型汇合 (ms) | `PATCH-014` + `PATCH-013` 原型汇合 (ms) | 原型汇合净收益 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `R=1, 81920` | 0.8240 | 0.6032 | **-0.2208** | 1.7201 | 1.4499 | **-0.2702** |
| `R=4, 8192` | 0.5981 | 0.5667 | **-0.0314** | 1.7545 | 1.7315 | **-0.0230** |
| `R=4, 32768` | 0.6325 | 0.5785 | **-0.0540** | 1.7434 | 1.7450 | +0.0016 |
| `R=4, 81920` | 0.9574 | 0.8040 | **-0.1534** | 2.0804 | 1.9016 | **-0.1788** |
| `R=7, 81920` | 1.4067 | 1.3127 | **-0.0940** | 2.5632 | 2.5224 | **-0.0407** |
| `R=8, 81920` | 1.4204 | 1.3287 | **-0.0917** | 2.5959 | 2.5438 | **-0.0522** |

> 注：以上数据均实测于 20-AIC `Ascend910_9362`；裸算子（无哨兵，含已交付 `PATCH-013` 的 `build_safe_nonempty_metadata` 路径）`R=4` 在 20-AIC 9362 为 `cap=5`、在 24-AIC 9391 为 `cap=6`；未启用 `PATCH-013` 的原版 `pool_key_indexer_nonempty` 封装（含 1 哨兵行，`batchSize=5`）在 9362/9391 上均为 `cap=4`，仍完整获得 Top-512 `ProcessVec`/`ProcessLD` 裁剪收益。

### 验证重编的宽批次 OPP

以下示例使用 20 AIC 的 Ascend910_9362。验证在两个独立进程中分别加载原厂 OPP 和重编 OPP，文件哈希由重编的 build-manifest.json 核对。

```bash
PATCH_TARGET=/opt/kpool_p14_overlay/opp \
PATCH_P14_BUILD_MANIFEST=/opt/kpool_p14_overlay/build-manifest.json \
PATCH_P14_AIC_CORES=20 \
bash /path/to/PATCH-014-20261126/test/verify.sh
```

24 AIC 使用 PATCH_P14_AIC_CORES=24。报告另含带哨兵的批量边界、q=5、跨因果边界、原始 IDs 与分数逐位对照，以及生产 nonempty + pack 的 11 层冷 L2 耗时。分支标签表示源码预期，实际分核路径还需设备观测。
