# 最新实验结论补充（2026-12-19）

本文件补充 `PROJECT_README.md` 之后的最新诊断结论，覆盖 2026-12-16 至 2026-12-19 的实拍域/渲染域、条件差异、裁剪框与 DINO 特征对照。所有指标均为已落盘评测结果，脚本/配置不变；未包含排队中尚未完成的 data_for_train 推理。

## 1. 结论总览

1. **SS LoRA 的增益高度依赖输入条件视图类型**：
   - 渲染灰模（glb_side / glb_45deg）：中高 step 明显增益；
   - 真实侧视照片（real_side / data_test）：仅早期或几乎无增益，过训退化。
2. **域差异是首要瓶颈，朝向是第二因素，裁剪框是小的上游差异**：
   - 消融中“渲染灰模 → 真实图”约掉 0.25 F；
   - 水平翻转约掉 0.13–0.15 F；
   - 白底触发 rembg 约掉 0.065 F；
   - 纯灰度化仅 +0.016 F；
   - 裁剪框差异在 CPU DINO 特征上可测但较小（相对 L2 0.023–0.039）。
3. **left-canon（车头朝左规范帧）与 right-canon（车头朝右）各有最适输入**：
   - right-canon 早期 step 对真实侧视更好；
   - left-canon 渲染 45°/side 中后期更好；
   - 两者都不改变“渲染域远优于真实域”总规律。
4. **过训风险普遍存在**：多数输入在 12.5k–20k 后 F 下降，001 GT45-left 在 15k 后崩塌。

## 2. 关键对比表

### left-canon 30k（meshy_val 811–815，n=5）

| 输入组 | pretrained | 最佳 step | 最佳 F | ΔF |
|---|---:|---:|---:|---:|
| real_side | 0.3481 | 5000 | 0.3880 | +0.0399 |
| glb_side | 0.4958 | 10000 | 0.5953 | +0.0995 |
| glb_45deg | 0.2294 | 20000 | 0.5782 | +0.3488 |

### right-canon 20k（meshy_val 811–815，n=5）

| 输入组 | pretrained | 最佳 step | 最佳 F | ΔF |
|---|---:|---:|---:|---:|
| real_side | 0.3438 | 2500 | 0.4166 | +0.0728 |
| glb_side | 0.4855 | 20000 | 0.5835 | +0.0980 |

### 001 GT 渲染 45° 车头朝左（left-canon 30k，单样本）

| 权重 | F |
|---|---:|
| pretrained | 0.6219 |
| step12500（最佳） | 0.6612 |
| step15000 | 0.5182 |
| step30000 | 0.4180 |

## 3. 控制变量消融（固定 step20000，right-canon，n=5）

| 变体 | 输入 | F |
|---|---|---:|
| v1_glb_orig | GLB 90° 渲染，alpha 直通 | 0.5827 |
| v2_glb_flip | 同图水平翻转（车头朝左） | 0.4487 |
| v3_glb_whitebg | 同图白底触发 rembg | 0.5177 |
| v4_real_orig | 真实侧视原图 | 0.3343 |
| v5_real_flip | 真实图翻转 | 0.3012 |
| v6_real_gray | 真实图灰度化 | 0.3502 |
| v7_glb_270 | 真实 270° 渲染（车头朝左） | 0.4337 |

解读：
- v1→v2：朝向改变 −0.134；v1→v7：真实反向视角 −0.149，说明模型对反向视角系统性劣势，非 flip 伪影。
- v1→v3：rembg/背景 −0.065。
- v4→v6：灰度化仅 +0.016，说明色相不是主因。
- v1→v4：整体输入域 −0.248，是最大单一差距。

## 4. 裁剪框与 DINO 条件特征（CPU-only，离线）

生产路径：
- 训练 `_image()`：`alpha>0` bbox + `int()` 端点 + RGBA resize LANCZOS + RGB×alpha(float)。
- infer `preprocess_image`：`alpha>204` bbox + `center±size//2` 浮点框 + RGB×alpha(float) → uint8 RGB PIL → DINO list 路径 LANCZOS resize + ImageNet normalize。

用当前 data_test 001–004 的已有软掩膜，四张图：
- 输入像素 MAE：0.0048–0.0115；
- DINO token 相对 L2：0.023–0.039；
- token cosine p5：0.996–0.998；
- A/A 自检：0.000000。
- 只把 infer crop 换成训练框后，输入 MAE 降至 0.0003–0.0006，mask IoU=1.0000。
- 结论：裁剪框是小的上游差异，不是已证实的最终质量因果；未做 GPU 输出验证。

## 5. data_test 新版清晰图

当前 `data_test/001.png`–`004.png` 为 2026-12-15 上传的 GitHub Release 清晰版（518² RGB），覆盖旧图。新 001 两臂结果（GT=`data_test_gt/001.glb`）：
- pretrained F=0.2117；
- leftcanon step2500 F=0.2309。
比旧图同口径略低，说明清晰度不是瓶颈，构图/域匹配更关键。

## 6. 排队中实验（尚未完成，不计入结论）

`diagnostics/data_for_train_infer_20261219/queue.py`：
- 随机抽 3 个 data_for_train CAD 对象，车头朝左 45°/侧视图；
- 5 臂：pretrained、right2.5k、right10k、left5k、left10k；
- 等 GPU6 空闲（忽略 518MB 常驻服务，只计 >2GB 重作业）后自动推理；
- 当前仍未产出 GLB，结果待补评测。

## 7. 下一步方案（按结果决策）

- 若 data_for_train 渲染图也显著提升 → 主因是输入条件域（渲染 vs 实拍），优先做训练侧条件增广（材质/光照/色调/噪声）与真实图风格化；
- 若 data_for_train 仍不提升 → 说明 SS LoRA 本身泛化有限，应回到 `latent_frame=view` 或改训练目标/朝向契约；
- 无论结果，都应固定训练与推理 crop 口径，并在 cond 增广里加入随机水平翻转以消除朝向偏置。
