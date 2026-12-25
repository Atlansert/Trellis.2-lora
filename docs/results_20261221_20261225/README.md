# 实验结果汇总索引（2026-12-21 ~ 2026-12-25）

本目录收录 2026-12-19 之后（上次推送 `1ee8de6`）的各轮实验报告与评测汇总。原始文件来自工作区
`/data/lzx/TRELLIS.2` 的 `docs/` 与 `diagnostics/`，这里按轮次整理；JSON 为原样复制。

## 目录

| 目录 | 日期 | 内容 |
|---|---|---|
| `four_group_eval_20261220/` | 12-20/21 | data_test 四组（渲染270°/真实侧视/CAD/data_test 原图）SS LoRA 评测 + 风格化输入评测（`EVAL_SUMMARY.json`、`EVAL_SUMMARY_STYLIZED.json`、`EVAL_SUMMARY_G3.json`）及分析（`analysis_20261221/`） |
| `shape_lora_810_eval_20261222/` | 12-22 | shape flow LoRA 810（13 臂 × 9 样本）评测：`EVAL_SUMMARY.json`、`run_status.json`、`input_manifest.json` |
| `combined_ss25k_shape30k_20261224/` | 12-24 | 001 风格化输入：SS 25k + shape 30k 组合推理：`REPORT.md`、`EVAL_SUMMARY.json`、`input_manifest.json` |
| `ablation_001_controls_20261224/` | 12-24 | 001 同输入的两组对照：SS25k+shape_pretrained、SS_pretrained+shape30k：`EVAL_SUMMARY.json` |
| `ablation_001_renderstyle_v2_20261224/` | 12-24 | 001 修正版渲染风格输入（灰度亮度 + 训练渲染灰度 tone 匹配）对照：`EVAL_SUMMARY.json`、`input_manifest.json` |
| `sweep_811_815_real_20261225/` | 12-25 | 811-815 **原图**（真实侧视照片）：SS 扫描 12 点 + Shape 扫描 12 点 + 基线：`REPORT.md`、`EVAL_SUMMARY.json`、`input_manifest.json` |
| `sweep_811_815_render_20261225/` | 12-25 | 811-815 **渲染图**（GLB 270° 渲染 006_cam_270）：SS 扫描 12 点 + Shape 扫描 12 点 + 基线：`REPORT.md`、`EVAL_SUMMARY.json`、`input_manifest.json` |
| `shape_lora_810_readiness_20261221.json` | 12-21 | shape flow LoRA 810 数据准备报告 |
| `shape_lora_810_pipeline_status_20261221.json` | 12-21 | shape flow LoRA 810 训练完成状态（30000 步） |

相关文档：
- `docs/TRAINING_CODE_CONFIG_AUDIT_20261219.md`
- `docs/DATA_TEST_STYLIZED_EVAL_ANALYSIS_20261221.md`
- `docs/SHAPE_FLOW_LORA_810_READINESS_20261221.md`
- `docs/SHAPE_FLOW_LORA_810_LAUNCH_20261221.md`
- `EXPERIMENT_FINDINGS_20261225.md`（根目录，含总表与结论）

评测协议统一为固定帧 Demo 协议（24 个旋转对齐 + 对称 Chamfer + 3 视图 side/top/oblique + points=50000/seed=42/tol=0.01/repeat=2）。

相关脚本（2026-12-25 补充）：
- `scripts/blender/`：8 视角（45°）Blender 渲染脚本 `render_view_8.py`（810 训练 renders_cond）与并行驱动 `render_parallel.py`
- `scripts/eval_demo/`：评测三视图 Blender 脚本 `render_views.py`（workbench 正交 side/top/oblique）与 `evaluate_3d_simple.py`
- 24 视角（15°）渲染脚本：`data_toolkit/blender_script/render_view.py`、`scripts/utils/render_views.py`、`scripts/utils/render_new_data.py`（仓库已有）
