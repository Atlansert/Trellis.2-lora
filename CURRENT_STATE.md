# CURRENT_STATE

更新：2026-10-19。项目根目录没有 `PROJECT.md`。本文件根据代码、权重、配置和已完成实验核对，不沿用已过时的交接句子。

## 目标

为中国铁路动车组做 TRELLIS.2 单图到 3D 的 LoRA。优先解决侧视长度轴朝向，并在 canonical 坐标契约下改善车体比例和 shape 细节。

## 当前参考版本

参考产物：`results_infer/001_three_arms_v1/ss30_shape30/001.glb`。

- SS：`configs/gen/ss_flow_lora_64_canon_axis10_pool1302.json`，`max_steps=30000`，DINOv3，`image_size=512`，LoRA rank 8 / alpha 8。权重 `results/pool1302_ss_flow_lora_64_canon_axis10/ckpts/denoiser_ema0.9999_step0030000.pt`。
- shape：`configs/gen/shape_flow_lora_1024_v2_pool1302.json`，`max_steps=30000`，DINOv3，`image_size=1024`，同样 rank/alpha。权重 `results/pool1302_shape_flow_lora_1024_v2/ckpts/denoiser_ema0.9999_step0030000.pt`。
- 推理：`diagnostics/infer_001_three_arms_v1/infer_001_three_arms.py` 直接加载上述 step0030000，不读取训练 JSON。管线是 `checkpoints/pipeline.json`。`pipeline_type=1024`，seed 42，三阶段各 12 步。
- 纹理：`results/pool1302_tex_flow_lora_1024` 已完成 30000 步。带纹理 GLB 还没有作为当前参考验收。

`pipeline_type=1024` 只把稀疏结构体素设为 64³。SS 条件图仍是 512，shape/tex 才用 1024。不要把 SS 条件改成 1024。

## 数据与坐标

1302 对象，train 1146、holdout 156。训练数据在 `/data/TRELLIS.2/training_data/pool1302`。canonical raw 轴：depth=index0，length=index1，up=index2。GLB 导出为 `(x, z, -y)`。

`data_test/` 与 `data_for_test/` 没有配对 3D。禁止用同编号训练网格计算 GT 误差。训练渲染图只能和它自己的源几何比较。

## 已排除

- 旧 DINOv2 SS33k 的 8k 适配：用户目视判断更差，不作为当前方案。权重目录仍保留。
- A10、A10 40k、B30、A45：不能稳定修宽度，且可能压矮。不替换上面的参考 SS。
- 继续加 SS 步数或继续加大视角：没有证据表明能单独修好宽度。
- 推理时把 SS 条件分辨率改成 1024：token 数会偏离训练分布。

## 仓库

- 工作副本 `/data/lzx/TRELLIS.2` 的 origin 仍是 `microsoft/TRELLIS.2`，未向它推送，工作区相对上游有未提交删除和修改。
- 发布副本 `.publish/github` 的 `main` 是 `fdebb6e1f2997959e771f6d455e0ddeda23d34c1`，已推到 `Atlansert/Trellis.2-lora`。
- 本机 `checkpoints/pipeline.json` 的 DINOv3 路径是 `/home/lyx/lzx/TRELLIS.2/dinov3`。发布副本是相对路径 `./dinov3`。
- GPU 只用 6/7。不碰 `nju/`。不覆盖已有结果目录。

## 尚未完成

1. holdout 上公平比较 shape 20k/30k，去掉 fp32/bf16 混淆。
2. 朝向评估补 180° 判据；`axis_stats` 对翻转失明。
3. 把 shape 误差拆成 SS 支撑、shape flow、decoder/remesh。固定 decoder 重建精度高，decoder 不是比例偏差的首要嫌疑。
4. 用现有 tex 30k 做带纹理 GLB 验收。未批准前不重训纹理。

## 2026-10-27 变更

- 推理侧新增「池内比例先验夹紧」（方案A）：`run_trellis.2.py` 的 `_ratio_clip/maybe_clip_ratio`（约 :50）在 SS 解码后的 `slat.coords`（约 :166）与 GLB 顶点（约 :317）各夹一次；默认 dl∈[0.094,0.344]、ul∈[0.094,0.412]（来自 `diagnostics/pool_ss_support_stats_20261017.json` 的持有区间）；`--ratio_clip off` 可关。
- 该夹紧是逐轴独立夹（只夹超出的一轴）；实测池内从未出现 dl/ul 同时越界，故等比例缩放的替代行为不会被触发。
- 复核「均匀视角重训」：`results/pool1302_ss_flow_lora_64_uniformview30k`（2026-10-16→17，30000 步，`--enable_offaxis_crop --max_view_offaxis 0`）早已存在。其 holdout myspans 与 shape30k **逐行完全相同**（156/156 行 diff=0；extents_floor_hit dl 均 24/156）→ 视角均匀化对 SS 输出零影响，「重训到 30k 无明显效果」自此有直接归因。
- 推理侧 LoRA 生效幅度：SS 12 步后 |Δ|/RMS = fg 4.0–4.9%、obj 26–28.5%（`diagnostics/lora_effect_20261027/`），注入通路无误。
- 目录清理：`diagnostics/cleanup_20261027/cleanup_manifest.json`（13 项归档入 `docs/archive/20261015_20261019/`，删 3 个根级冗余文件与全部 `__pycache__`）。
