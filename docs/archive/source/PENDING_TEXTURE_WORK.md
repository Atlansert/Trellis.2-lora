# 待办：纹理/PBR 目标（按用户指示暂缓，2026-10-16 记录）

## 用户指令
「纹理目标先不用做，暂时只进行 ss 和 shape flow 的微调，将纹理问题记录以后处理」

因此本文件只做记录，不含任何已执行动作。

## 现状
- 池 manifest 明确标记 `"pbr_encoded": false`（`diagnostics/pool_targets_v2/manifest.json`）。
  即 1302 对象中**带纹理的 962 个对象**尚未编码纹理/PBR 目标；`pbr_latents/*` 不存在。
- 旧的 `training_data/multiview_1186/pbr_latents` 与 `pbr_voxels_1024` 已随该数据集按授权删除，
  不能复用；纹理目标必须从池重新编码。
- 纹理链路（推理侧，未在本次微调范围内）：
  `renders_cond_t` → 纹理 flow → `tex_enc_next_dc_f16c32_fp16_1024` 潜变量 → 纹理解码器 → 带纹理 GLB。
  旧纹理 LoRA run `results/tex_flow_lora_1024`（130k 步，EMA）仍在。

## 恢复该工作时需要先回答的问题
1. 纹理目标的编码口径（分辨率、是否用多视角、是否与 shape 共用支撑）需要与旧
   `tex_enc_next_dc_f16c32_fp16_1024` 的编码器约定逐项对齐并留证；池的 `encode_targets_all.py`
   目前只有 validate/encode/decode/ss 四个阶段，没有纹理阶段。
2. 962 个带纹理对象 vs 340 个纯几何对象：后者没有纹理可监督，训练时必须按对象屏蔽，
   否则会把"无纹理"当成学习目标。带纹理判定来自 `records.jsonl` 的 `texture_slots`，
   并已由另一方独立用 GLB 内嵌图像/纹理复核。
3. 纹理目标的规范帧口径：SS/Shape 已统一到规范帧（canonical），纹理若仍用逐视角，
   会重新引入"条件图视角与目标朝向不一致"的问题（见
   `diagnostics/pool_package_v1/VIEW_OFFAXIS_CROSSCHECK.json` 里旧缓存的教训）。
4. 编码成本与磁盘：参考 shape 阶段单对象 672 KB，纹理目标若同量级，962 对象约 0.6–1 GB，
   磁盘（当前 /data 余 2.6 T）不成问题；GPU 需用 6/7。

## 与本次微调的关系
SS 与 shape 的微调不依赖纹理目标，可先行；但**最终带纹理 GLB 输出**依赖纹理链路，
故纹理微调是端到端可用的必要后续步骤，不能长期搁置。
