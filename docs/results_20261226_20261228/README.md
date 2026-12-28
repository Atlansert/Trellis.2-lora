# 实验结果汇总索引（2026-12-26 ~ 2026-12-28）

本目录收录 T001/T002 相关实验报告与评测汇总，原始数据在训练服务器 `diagnostics/`，这里为可公开的聚合统计、配置与样例。

## 目录

| 文件 | 日期 | 内容 |
|---|---|---|
| `REPORT.md` | 12-27 | T002 阶段进展（渲染/路由/分组/短训/评测） |
| `t002_20261228_FINAL.md` | 12-28 | **T002 最终结果**：三臂 2500 步全量 70 对象 × 3 seeds × 4 臂评测与结论 |
| `t002_20261228_TRAIN3.md` | 12-28 | 训练集随机 3 对象（494/695/800）评测 |
| `summary_full_compact.json` | 12-28 | 全量评测紧凑汇总（组均值 + 逐对象中位） |
| `summary_small_1250.json` / `summary_small_2500.json` | 12-27 | 12 对象小子集 checkpoint 选择（1250 vs 2500） |
| `summary_train3.json` | 12-28 | 训练集 3 对象评测原始行 |
| `stage1_integrity.json` | 12-27 | C-512 全量渲染完整性（810/810 ok） |
| `pairing_audit.json`、`preproc_consistency.json`、`route_audit.json`、`real_branch_audit.json` | 12-27 | 数据配对/预处理一致性/A-B-M 路由审计 |
| `validation_split_grouped.json`、`neardup_audit.json` | 12-27 | 近重复分组验证集划分（70 验证/739 训练） |
| `queue_status_v2.json` | 12-27 | 训练队列状态 |
| `route_audit_ABM.png` | 12-27 | A/B/M 路由对照图 |

相关脚本与配置见 `scripts/t002/`（`mix_ss_dataset.py`、`eval_stream.py`、`eval_t002*.py`、`eval_train3.py`、`queue_*.py`、`write_report.py`）、`configs/t002/ss_{A,B,M}_2500_t002.json`、`trellis2/datasets/t002_mix_ss_views.py`（已在 `trellis2/datasets/__init__.py` 注册为 `ImageConditionedT002MixSSViews`）。

## 关键结论（截至 2026-12-28）

- **C-512 全量渲染**：810/810 成功，完整性校验通过。
- **三臂 SS-only 2500 步短训**：A（旧 plain 渲染）、B（C studio 渲染）、M（C studio + 真实侧视混合）均完成，无发散。
- **全量留出评测（70 对象 × 3 seeds × 4 臂，原始 RGB 输入）**：

| 臂 | 均值 F | CRel | IoU | 对象级 ΔF 中位 | 改善比例 |
|---|---:|---:|---:|---:|---:|
| pretrained | 0.5337 | 0.01268 | 0.8024 | — | — |
| A | 0.5344 | 0.01256 | 0.8051 | −0.0053 | 44.3% |
| B | 0.5340 | 0.01302 | 0.8022 | −0.0012 | 48.6% |
| M | 0.5283 | 0.01285 | 0.8030 | −0.0091 | 42.9% |

- **结论：M 未达到推荐条件**（ΔF 中位为负、改善比例 42.9%、最大退化 −0.247；三臂差异均在噪声量级）。训练 loss 正常收敛。
- 训练集随机 3 对象（494/695/800）上三臂均高于 pretrained（A 0.4361 / B 0.4202 / M 0.4263 vs pretrained 0.4014），说明能拟合已见数据，但不构成泛化证据。
