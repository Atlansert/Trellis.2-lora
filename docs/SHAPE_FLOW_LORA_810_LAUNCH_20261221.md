# Meshy 810 Shape Flow LoRA 准备与训练记录（2026-12-21）

## 本轮训练与推理约定

- 使用用户已确认合格的全部 **810 个对象**，不按几何质量另行剔除。
- 训练目标为 **1024 Shape latent，64³ 稀疏网格，32 通道**。
- **推理明确使用 `1536_cascade`：512 低分辨率 Shape → 1536 高分辨率 Shape**。高阶段调用的就是 `shape_slat_flow_model_1024`，新 LoRA 加载在该模型上；本轮不是改用 1024 单阶段推理。
- Cascade 沿用现有 49152 token 预算；如果原流程因 token 超限自动降低实际分辨率，新 manifest 会记录实际 `shape_resolution`，不把降级输出误记为 1536。
- LoRA **rank=8，alpha=8**，150 个 attention 线性层，4,669,440 个可训练参数。
- 正式训练 **30,000 步，每 2,500 步保存一组完整 checkpoint**：2500、5000、7500、10000、12500、15000、17500、20000、22500、25000、27500、30000。
- 使用本地基础 Shape 权重，从 `--ckpt none` 开始；独立输出，不续接 SS 或旧 Shape 实验。

## 数据与方向

新数据目录：`training_data/meshy810_shape_leftcanon_1024/`。

```text
preparation_recipe.json
_glb 不复制：读取原 meshy_train_prepared_810/_glb/<id>.glb
renders_cond/<id> -> 原条件图目录（每对象单独软链接）
dual_grid_1024/<id>.vxz
shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz
metadata.csv
READY.json
```

方向采用 `native_gltf_to_internal(yaw=90)`，再将内部平面前两轴旋转 180°，与当前 leftcanon SS 的 view004 **目标占据网格**一致。这里的 latent view004 不等于相机第 004 张图片。随后按包围盒居中、最长边缩放至 0.99999，构建 1024 flexible dual grid，并以 Shape VAE encoder 的 posterior mean 编码。

原 SS metadata、原条件图和 GLB 均不被覆盖。新 metadata 只在本轮独立目录及其 latent、render sidecar 中生成；编码状态和 token 数取自真实文件。所有 810 个 latent 与 6480 张图片通过检查后才写入 `READY.json`。不修改评测逻辑，也不处理此前搁置的动车评测旋转问题。

## 训练条件处理

新数据集 `ImageConditionedSLatShapeViews` 将 object×view 展开为 **6480 个样本**：同一对象的八张条件图对应同一个 canonical Shape latent。每个采样 epoch 覆盖全部对象与视角，`loads` 与展开后的样本一一对应。

图像使用共享 `foreground_square_v1`：输入长边上限 1024、alpha 阈值 0.8、crop_scale=1、方形前景裁剪、先按 alpha 合成黑背景，再用 PIL LANCZOS 缩放至 DINO 的 1024 输入尺寸。原渲染图实际为 512×512，放大不增加细节；本轮不把这些图替换为此前近纯白的风格化测试图。

读取错误、缺失视角、对象被 token 上限过滤、latent 与 metadata 不符等情况会直接报错，不随机替换样本或静默减少对象。最大 token 上限由真实编码结果核对，确保保留全部 810 个对象。

## 本次发现并修复的问题

1. Shape 原数据集未使用共享图像预处理，也没有八视角均衡展开；本轮增加专用数据集，避免影响旧 Shape 数据集的实验定义。
2. `cast_model_preserving_lora_and_complex` 在转换 dtype 时仅恢复 LoRA 参数的 FP32 存储，没有恢复已有梯度。对同一训练器执行 checkpoint load 后，可能出现 FP32 参数挂着 BF16 梯度，下一次 CUDA AdamW 更新失败。现已同时保留梯度的 FP32 精度，并加入回归测试。这个问题由本轮真实保存/重载验证触发，不据此认定过去所有从新进程恢复的训练都曾受影响。
3. `skip_snapshot=True` 原先仍会进入启动时的 100 样本数据可视化。本轮让该选项同时跳过启动数据快照，正式训练不反复执行大规模 VAE 预览；准备阶段单独执行真实目标解码验证。
4. 统一推理入口以前固定旧 rank16 Shape adapter 与旧归一化统计。新增 `--shape-weight`、`--shape-config`，从对应训练配置读取 rank/alpha/32 通道 normalization，并记录在 manifest；显式指定新权重但找不到配套配置时直接报错。默认旧 adapter 的加载行为保留。

## 准备、验证和自动启动

- 数据准备：`scripts/prepare_shape_lora_810.py`，阶段为 dual / encode / finalize，可复用同一 recipe 下已完成的文件。
- 真实验证：`scripts/smoke_shape_lora_810.py`。先验证真实 batch 的更新、有限 loss / 梯度、完整 checkpoint 保存及 adapter 精确重载、重载后反传，然后解码真实目标。
- 1536 高阶段检查：`infer_package/scripts/check_shape_high_stage.py`，使用独立进程加载真实推理包、DINO、预处理、新 adapter 与训练归一化，在 96³ 坐标上执行前向。这只是高阶段运行兼容性检查，不能替代训练后完整 cascade 的质量评测。
- 正式入口：`scripts/run_shape_lora_meshy810_leftcanon_30k.sh`。检查完整 READY、full smoke、配置哈希、磁盘空间及输出目录后启动。
- 排队与编排：`scripts/queue_shape_lora_meshy810_30k.py`。准备阶段可在有至少 48 GiB 空闲显存的 GPU 上做有显存上限的编码/验证；正式训练等待物理 GPU 5 或 6 连续三次满足占用≤2048 MiB、利用率≤5%，再自动启动，轮询间隔 20 秒。
- 排队程序持有独占锁，重复启动会被拒绝；任何准备或验证阶段失败都会停止并写状态，不绕过检查继续训练。

正式输出：`results/meshy810_shape_leftcanon_1024_lora8_30k/`。

状态与日志：

```bash
cat diagnostics/shape_lora_810_20261221/pipeline_status.json
tail -f diagnostics/shape_lora_810_20261221/pipeline.log
tail -f diagnostics/shape_lora_810_20261221/training.log
```

`waiting_for_idle_gpu` 只表示准备通过、等待 GPU；只有 `training` 且训练日志显示实际 step 推进，才表示正式训练已经开始。

## 新权重用于 1536 cascade

从项目根目录运行，路径均相对于调用者当前目录解析：

```bash
CUDA_VISIBLE_DEVICES=6 /home/test/miniconda3/envs/trellis2/bin/python run_trellis.2.py \
  --image /absolute/path/to/input.png \
  --output-dir results_infer/shape810_step2500 \
  --shape-weight results/meshy810_shape_leftcanon_1024_lora8_30k/ckpts/denoiser_step0002500.pt \
  --shape-config configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json
```

上述命令默认沿用统一入口已有 SS / Tex 设置；正式比较 Shape 增益时应固定同一 SS checkpoint、同一条件图、同一 seed、Tex 和采样参数。默认 SS 是旧入口的 old33k，如需当前 810 SS，显式加 `--ss-weight` 指向选定 checkpoint。不要把不同 SS 与不同输入风格同时更换后的差异全部归因于 Shape adapter。

## 实际验证结果

实时数据完整性、token 统计见 `training_data/meshy810_shape_leftcanon_1024/READY.json`；完整真实训练/重载/解码验证见 `diagnostics/shape_lora_810_20261221/smoke_full/PASSED.json`；训练与推理基础权重核对见 `diagnostics/shape_lora_810_20261221/train_inference_base_consistency.json`；最终阶段状态以 `pipeline_status.json` 为准。

已有针对性测试共 115 项通过，涵盖新增 Shape 数据集、图片预处理/视角采样、LoRA、checkpoint、训练启动、推理加载及 canonical 方向。测试按文件分进程执行，避开第三方 utils3d 惰性导入与 unittest warning 扫描之间的测试环境冲突，未修改第三方库。

### 本次执行完成时的状态

记录时间：2026-12-21T17:47:40.675118+00:00。

- 810/810 dual grid、810/810 shape latent、6480/6480 条件图验证通过；没有减少对象。
- token：最少 1587、中位数 2673.5、P95 3517.5、最多 4526；无需提高 32768 上限。
- 最大 token 目标的真实 batch 验证 loss 为 0.257737、0.222250；checkpoint 精确重载后下一步 loss 为 0.224526。300 个 adapter 参数张量得到更新，有限 loss / 梯度检查通过。
- 真实推理包的 1536 高阶段前向通过，坐标最大值为 95；未执行完整 cascade 的生成质量评测。
- 目标重建得到 1,364,666 个顶点、2,728,088 个三角面；文件为 `diagnostics/shape_lora_810_20261221/smoke_full/target_reconstruction.ply`。
- Shape 基础参数 640 项逐项一致；Shape decoder、DINO 的训练/推理文件哈希一致。
- 正式入口全部开训门禁实测通过；测试脚本未因此直接启动训练。
- 编排进程 PID 为 2756002；记录时状态为 `waiting_for_idle_gpu`。GPU 5、6 仍被其他任务占用，正式训练尚未开始；进程会在任一卡空闲后自动启动，不需再次确认。
- 汇总文件：`diagnostics/shape_lora_810_20261221/LAUNCH_READINESS.json`。实时状态仍以 `pipeline_status.json` 为准。
