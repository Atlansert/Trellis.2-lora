# Trellis.2-lora — 代码镜像说明

本仓库是 TRELLIS.2 项目的**代码镜像**（包含本项目在其上做的 LoRA 微调改动），用于阅读与协作。

- 上游项目：https://github.com/microsoft/TRELLIS.2
- 本仓库**只包含源代码 / 配置 / 文档**，不含数据集、模型权重、训练产物与实验证据（这些合计数百 GB）。
- 未包含的目录及原因：
  | 目录 | 体积 | 说明 |
  |---|---:|---|
  | `nju/` | 561 G | 另一条训练线的代码与检查点（本项目规则：只读不改） |
  | `results/` `results_infer/` | 858 G + 2.5 G | 推理与训练产物 |
  | `training_data/` `data_for_train/` `new_data*/` | 179 G + 114 G + 21 G | 训练数据集 |
  | `checkpoints/` | 22 G | 预训练与微调权重 |
  | `trellis2_finetune_release/` | 19 G | 发布包 |
  | `rmbg/` `dinov3/` | 5.1 G + 1.2 G | 第三方模型权重（保留了 config / 代码 / LICENSE） |
  | `diagnostics/` 大文件 | 47 G | 本仓库仅保留其 `.py` 与 `.md`（实验脚本与报告） |
- 因此本仓库**不能直接跑通**推理或训练：需按上游说明自行准备模型权重与数据。
- 代码结构说明见 `PROJECT_CODE_GUIDE.md`。
- 第三方子目录 `o-voxel/third_party/eigen` 为上游 git submodule，未纳入。
