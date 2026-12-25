# 组合推理：SS LoRA 25k + Shape-flow LoRA 30k on render-style data_test/001

日期：2026-12-24（UTC 12:12–12:19）

## 配置
- 输入：`input/001.png`，即 `data_test/001.png` 的渲染图风格处理结果（BiRefNet 软 alpha + 近纯白前景 + 透明背景），与 2026-12-21 SS-25k 风格化评测所用的 `diagnostics/four_group_eval_20261220/inputs_stylized/st_001.png` 逐字节一致（sha256 `20a6883f…`）。
- SS LoRA：`results/meshy810_leftcanon_balanced_preprocess_v1_30k/ckpts/denoiser_ema0.9999_step0025000.pt`
- Shape LoRA：`results/meshy810_shape_leftcanon_1024_lora8_30k/ckpts/denoiser_ema0.9999_step0030000.pt`，配置 `configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json`
- 其余固定：seed=42、1536_cascade、共享 `foreground_square_v1` 预处理、Texture 适配器 `tex_r8_s5000.safetensors`（同前）；GPU1（空闲）。
- 生成：`generated/001.glb`（70.7 MB，ss_coords=546，219.8 s）。

## 评测（协议不变：24 旋转对齐、3 视图、Demo points=50000 seed=42 tol=0.01 repeat=2）
参考：`data_test_gt/001.glb`（同前，Meshy 代理 GT，`independent_unverified`）。

| 配置（001 单样本） | 输入 | F ↑ | CRel ↓ | IoU ↑ |
|---|---|---:|---:|---:|
| SS pretrained（风格化） | 风格化 001 | 0.2648 | 0.02433 | 0.5008 |
| SS 25k only | 风格化 001 | 0.4858 | 0.01330 | 0.7054 |
| SS 30k only | 风格化 001 | 0.4920 | 0.01440 | 0.7190 |
| SS old33k + Shape 30k | renderstyle 001（12-22 目录） | 0.0494 | 0.14510 | 0.2915 |
| **SS 25k + Shape 30k（本次）** | **风格化 001（与 25k-only 同图）** | **0.5151** | **0.01247** | **0.7141** |

## 结论
- 本次组合 F=0.5151、CRel=0.01247、IoU=0.7141：相比同一输入、同 seed 的 SS 25k-only（0.4858 / 0.01330 / 0.7054），F +0.0293、CRel −6.3%、IoU +0.0087，三项均小幅改善。
- 但这是单样本、单 seed 结果，仅作探索性参考；此前 12-22 的 Shape LoRA 组均值结论（对 data_test 几乎无增益）基于不同 SS 基线（old33k），本次组合点是新配置，不能直接推翻或替代组均值结论。
- F 最高点目前是本次组合（0.5151），略高于 SS 25k-only（0.4858）；建议若要确认，需多 seed + 其余样本复测。
