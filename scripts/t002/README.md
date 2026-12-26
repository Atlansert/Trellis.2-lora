# T002 混合条件 SS-only 短训准备

- 数据配对审计：`diagnostics/t002_pairing_audit/pairing_audit.json`（810 → 809 合格，1 排除：107 朝向不符）
- 独立验证划分：`diagnostics/t002_pairing_audit/validation_split.json`（60 个对象，近重复分组 0 组，ID sha `f99c370d…`；749 训练对象）
- 混合条件清单：`training_data/t002_mix_conditions/manifest.json`（809 条；real_rgba 保留原前景 RGB + BiRefNet 软 alpha；real_yaw=unknown；canonical SS latent 复用不重编码）
- `mix_ss_dataset.py`：按对象均匀采样、显式域/视角概率，A/B/M 三臂严格相同对象交集与种子；`__main__` 为 smoke/reproducibility 检查。
- C-512 渲染脚本：`scripts/blender/render_parallel.py`（main `16f3912` + meta 校验增强），输出根 `training_data/meshy_studio512_c`（独立，不触碰旧 renders_cond/canonical latent）。

受限范围：仅 C 组 512 全量渲染 + 三臂 2500 steps SS-only 短训 + 诊断评测；不跑 1024、不训 Shape/texture、不覆盖旧数据。
