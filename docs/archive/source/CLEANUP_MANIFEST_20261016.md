# 清除清单（待审核）— 2026-10-16

**状态：仅清单，未执行任何删除。** 请审核确认后我再执行。

---

## 〇、先说一个必须澄清的关键歧义

您的指令写的是「对**上次使用 dinov2** 的 lora」。我实测了全部 16 个训练 run 的 `config.json`：

| 图像条件模型 | run 数 | 具体 run |
|---|---|---|
| `DinoV2LocalFeatureExtractor`（`/data/lzx/ReconViaGen/checkpoints_dinov2`） | **1** | `results/multiview_1186_ss_flow_lora_64_views` |
| `DinoV3FeatureExtractor`（`./dinov3`） | 15 | 其余全部 |

**只有 1 个 run 用过 DINOv2**，而且它是**纯 SS LoRA**，唯一的权重是 step 33000（≤40k，按规则无需删）。

所以「ss 到 40k / shape 到 30k / tex 到 30k」这条规则如果**只**套用在 DINOv2 那一个 run 上，**实际会删掉 0 个文件**——这与您「如果权重文件超出这个范围则清除」的表述矛盾。

**我的理解**：您说的「dinov2 的 lora」指的是 **DINOv2 时代的那一整批历史 LoRA**（即 `multiview_1186_*` 家族，都是早期实验），规则是对这批历史权重做上限裁剪。**下面清单按这个理解列出**。如果您的本意只是那 1 个 run，请告诉我，则 A 组全部为空。

> 另注：您第一条消息写的是「dinov4」，第二条更正为「dinov2」。项目里**不存在**任何 dinov4（全盘 `find` 无结果，代码里也无引用）。

---

## A 组：权重超范围清除（规则 1）

### A1 — shape flow（512 分辨率）超 30k

**来源**：`results/multiview_1186_flow_512_lora/ckpts/`
**作用**：早期 512 分辨率 shape SLat flow 的 LoRA 权重；被 `scripts/run_stage2_512_lora.sh` 与 `scripts/inference_history/infer_1536cascade_ss28k_512lora50k_1024lora20k_gpu6.sh` 引用过。
**保留**：step 10000 / 20000 / 30000（≤30k）

| 计划删除的文件（9 个） | 大小 |
|---|---|
| `denoiser_ema0.9999_step0040000.pt` | 5,188,009,133 |
| `denoiser_ema0.9999_step0050000.pt` | 5,188,009,133 |
| `denoiser_ema0.9999_step0060000.pt` | 5,188,009,133 |
| `denoiser_step0040000.pt` | 5,187,999,609 |
| `denoiser_step0050000.pt` | 5,187,999,609 |
| `denoiser_step0060000.pt` | 5,187,999,609 |
| `misc_step0040000.pt` | 37,620,113 |
| `misc_step0050000.pt` | 37,620,241 |
| `misc_step0060000.pt` | 37,620,113 |

**小计：31,240,886,693 B ≈ 29.1 GiB**

> ⚠️ **注意**：`infer_1536cascade_ss28k_512lora50k_1024lora20k_gpu6.sh` 明确用了 **512 的 step 50000**。删掉它会让那个历史推理脚本无法复现。

### A2 — tex flow 超 30k

**来源**：`results/multiview_1186_tex_flow_lora_1024/ckpts/`
**作用**：纹理 flow LoRA；此前我的笔记把它记为「生产纹理模型（130k EMA）」，`scripts/infer_ss33k_shape20k_texN_gpu.sh` 以 `<tex_step>` 参数化引用它。
**保留**：step 1000–10000、20000、30000（≤30k）

| 计划删除的文件（30 个，step 40000–130000） | 每个大小 |
|---|---|
| `denoiser_ema0.9999_step0040000.pt` … `_step0130000.pt`（10 个） | 2,603,598,053 ×10 |
| `denoiser_step0040000.pt` … `_step0130000.pt`（10 个） | 2,594,249,649 ×10 |
| `misc_step0040000.pt` … `_step0130000.pt`（10 个） | 18,941,457 ×10 |

**小计：52,167,891,590 B ≈ 48.6 GiB**

> ⚠️ **这是本次影响最大的一项**：删掉后**不再有任何 tex flow 权重高于 30k**，即失去 130k 那个训练最久的纹理模型。如果它在别的流程里被当默认/最佳权重用，请确认。

### A3 — SS flow 超 40k

**结果：无。** 全部 SS run 的最高步数是 33000（`multiview_1186_ss_flow_lora_64_views`）≤40k。**A3 为空。**

### A 组小计：≈ 83.4 GB（77.7 GiB）

---

## B 组：已结束工作的记录文档（规则 2）

原则：**删中间产物，留可复现的最小证据集**（脚本 + 结果 json/md + 证据 zip）。

### B1 — 已收口的中间产物目录（大件）

| 目录 | 大小 | 来源与作用 | 建议 |
|---|---|---|---|
| `diagnostics/cohort_training_followup_v1/ss_same_cohort_step100` | 9.9G | 早期 cohort 实验的采样快照 | 删（保留 `COHORT_DATA_OPTIMIZATION_EVIDENCE.zip` 5.8M + 结果 md/json） |
| `diagnostics/cohort_training_followup_v1/ss_same_cohort_step200` | 9.8G | 同上 | 删 |
| `diagnostics/cohort_training_followup_v1/ss_same_cohort_resume200` | 9.8G | 同上 | 删 |
| `diagnostics/cohort_training_followup_v1/ss_nosecanonical_step100` | 9.9G | nose-canonical 试验的采样快照（该试验已判定不采纳） | 删 |
| `diagnostics/cohort_training_followup_v1/view_coverage_trial` | 10G | 视角覆盖试验采样 | 删 |
| `diagnostics/quality_followup_20261013/short_ss_legacy_50` | 5.0G | 50 步短实验权重（legacy arm） | 删（保留 `QUALITY_FOLLOWUP_EVIDENCE.zip` 20M + `ss50_eval_v3_result.json`） |
| `diagnostics/quality_followup_20261013/short_ss_proper_50` | 5.0G | 50 步短实验权重（proper arm） | 删 |
| `diagnostics/rerender_transforms_v1/renders` | 15G | 重渲染中间图；最终条件图已固化进 `training_data/pool1302/*/renders_cond_t/`（2.87 GB） | 删（⚠️ 若您想保留从原始 glb 重渲的中间态，则保留） |
| `diagnostics/rerender_transforms_v1/converted_glb` | 4.6G | 坐标转换后的中间 glb；源 glb 在 `data_for_train/` 仍在 | 删 |

**B1 小计 ≈ 79 GB（73.5 GiB）**

### B2 — 根目录已收口阶段的文档

**建议删除**（阶段已闭合、结论已被后续文档取代）：

| 文件 | 作用 |
|---|---|
| `CLEANUP_REPORT_20261015.json` | 10-15 清理动作记录，已被本次取代 |
| `DOC_CLEANUP_MANIFEST_20261015.json` | 10-15 文档清理清单，动作已完成 |
| `REMOVED_DATA_MANIFEST_20261015.json` | 已删数据清单，数据早前已删 |
| `POOL_STATE_20261015.json` | 池状态快照，被 `DATA_*` 取代 |
| `POOL_CLEANUP_RESULT_20261015.md` | 池清理结果，已被 `DATA_STATUS` 取代 |
| `dedup_report.json`、`human_review_shortlist.json`、`summary.json`、`multinode_followup_conclusion.json` | 10-15 去重/人工复核/多节点结论的中间产物 |
| `DATA_RECHECK_20261015.md`、`DEDUP_AND_REVIEW_20261015.md` | 10-15 复查与去重叙述，结论已并入 `DATA_STATUS_20261015.md` |
| `ENCODING_ARTIFACT_AUDIT_20261015.json`、`ENCODING_RECORDS_AUDIT_20261015.json`、`ENCODING_VERIFY_20261015.json`、`ENCODING_CLEANUP_20261015.json` | 编码的 4 份过程审计，结论已并入 `ENCODING_RESULT_20261015.{md,json}` |
| `SPLIT_PROPOSAL_20261015.json`（**待您定**） | 划分提案 v3；`POOL_PACKAGE_v1` 已按它打包，`PACKAGE.json` 里记了它的 sha。**建议保留**（复现划分的锚点）——但如果您认为 `diagnostics/pool_split_v1/build_split.py` 足够，也可删 |

**建议保留（关键复现证据）**：

| 文件 | 为什么留 |
|---|---|
| `PROJECT_CODE_GUIDE.md` | 代码导览 |
| `README.md`、`SECURITY.md`、`REPO_NOTES.md` | 仓库自身文档 |
| `ENCODING_RESULT_20261015.{md,json}` | 编码最终结论（1302×3 阶段全通过） |
| `DATA_AUDIT_POOL1302_20261016.{md,json}` | 数据独立复查结论（0 问题） |
| `PACKAGING_RESULT_20261016.{md,json}` | 打包结论 + 溯源哈希 |
| `TRAINING_PLAN_POOL1302_20261016.md` | 训练方案（含停止点定义） |
| `SPLIT_PROPOSAL_20261015.json` | 划分锚点（见上待定） |
| `EVAL_E2E3E4_POOL1302_20261016.{md,json}` | 20k 评估结论 |
| `TRAINING_CODE_REVIEW_20261016.md` | 代码复查结论 |
| `PENDING_TEXTURE_WORK.md` | 纹理待办（未完成，必须留） |
| `INFERENCE_POOL1302_001_20261016.md` | 推理验证记录 |
| `DATA_STATUS_20261015.md` | 数据状态汇总 |

### B3 — diagnostics 下的过程脚本（建议保留，体积小）

`pool_targets_v2_logs/`、`pool_package_v1/`、`pool_split_v1/`、`eval_pool1302_v1/`、`train_pool1302_v1/`、`train30k_logs/`、`pool1302_smoke_v1/`、`legacy_multiview_1186_20261015/`（合计 < 3 MB）——**均为小体积且是复现锚点，建议保留。**

---

## C 组：results_infer 历史实验产物（规则 3）

**来源**：`results_infer/`（合计 1.4 GB）——都是此前多次"单图推理对比"实验的输出。

| 目录 | 大小 | 内容与作用 | 建议 |
|---|---|---|---|
| `newrun_B24k_001` | 55M | **您点名要删的**：某次 24k 权重单图推理 | 删 |
| `latest_20261011` | 539M | 10-11 的 latest 权重推理（含 glb/input/预览） | 删 |
| `seed` | 89M | 4 张种子对比 glb | 删 |
| `ctrl_base_ss_datatest` | 257M | 原厂基线在 data_test 的推理 | 删 |
| `data_test_stage1_lora_33k_stage2_lora_20k` | 255M | 历史 33k+20k 组合推理 | 删 |
| `001_three_arms_v1` | 111M | **10-16 的三臂对比**（ss20_shape20 / ss30_shape20） | **建议保留**——与当前 pool1302 训练直接相关 |
| `pool1302_ss20k_shape20k_001` | 73M | **10-16 的 pool1302 20k 推理**（含 compare_geom.png / compare_pbr.png） | **建议保留** |

**C 组建议删除小计 ≈ 1.195 GB（1.11 GiB）**
**C 组建议保留 ≈ 184 MB**

---

## D 组：不在您三条规则内、但我建议您一并决定

| 项 | 大小 | 说明 |
|---|---|---|
| `results/backups/` | 9.7G | 8-31 的备份 |
| `results/latest_flow/`、`results/latest_vae/` | 8.0G | 7-31 的 latest 权重 |
| `results/multiview_1186_ss_flow_lora_64_views_debug/` | 148K | 调试 run |
| `results/multiview_1186_ss_flow_lora_64_views_old_20260901_151808/` | 5.0G | 已标注 old 的旧 run |
| `diagnostics/remediation_20261013/`、`quality_followup_20261013/`（除 B1 所列）、`full_audit_20261013/`、`recovery_20261013/`、`cohort_training_followup_v1/`（除 B1 所列） | 剩余约 1.5G | 早期阶段的证据目录，多数已在 10-15 被我判定为"保留作证据" |

---

## 汇总（按我的建议执行时的删除量）

| 组 | 内容 | 删除量 |
|---|---|---|
| A1 | shape 512 超 30k | ≈ 29.1 GiB |
| A2 | tex 超 30k | ≈ 48.6 GiB |
| B1 | 已收口中间产物 | ≈ 73.5 GiB |
| B2 | 根目录已收口文档 | < 100 KB |
| C | results_infer 旧实验 | ≈ 1.11 GiB |
| **合计** | | **≈ 152 GiB** |

当前 `/data` 用 4.4T、剩 **2.3T**；执行后约剩 **2.45T**。

---

## 请您确认的 5 个点

1. **「dinov2 的 lora」的范围**：是仅指 `multiview_1186_ss_flow_lora_64_views`（则 A 组为空），还是指 `multiview_1186_*` 历史家族（则按上述清单删约 78 GiB）？
2. **A2（tex 130k）**：确认要删掉训练最久的 130k 纹理权重吗？删后 tex 最高只剩 30k。
3. **A1（shape 512 的 50k）**：`infer_1536cascade_ss28k_512lora50k_1024lora20k_gpu6.sh` 用它，确认可删？
4. **B2 的 `SPLIT_PROPOSAL_20261015.json`**：保留（推荐）还是删除？
5. **D 组**（`backups` / `latest_flow` / `latest_vae` / `*_old_*` / `_debug` 等，≈ 22.7 GiB）是否一并清理？

**在您逐项确认前，我不会删除任何文件。**