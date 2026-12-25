# 810 数据 Shape Flow LoRA 开训前检查（2026-12-21）

## 结论

**目前不能直接开始正式 Shape Flow LoRA 训练。** 810 个已检验模型及其现有条件图可以作为数据来源；当前目录准备的是 SS 训练数据，尚未生成 Shape Flow 所需的稀疏 shape latent 与配套元数据，也没有指向这 810 个对象的 Shape 启动脚本。

训练入口和 1024 Shape 模型的基础权重兼容性检查通过。当前主要障碍是 Shape 目标数据和训练/推理配置衔接，无需重新否定或筛掉这 810 个几何合格模型。本次没有启动训练、生成 GPU latent、修改原数据、现有代码或训练配置。

## 实际检查范围

- `train.py` 的数据集初始化、基础权重加载、LoRA 注入路径。
- `configs/gen/shape_flow_lora_1024_v2_pool1302.json` 及两份 1536 Shape 配置。
- `scripts/run_shape_lora_pool1302_v2.sh` 与历史 `run_stage2*.sh`。
- `trellis2/datasets/components.py`、`structured_latent.py`、`structured_latent_shape.py`。
- Shape 训练器、DINOv3 条件编码器、Shape 编码工具及当前统一推理入口。
- 810 / 810_leftcanon 目录，以及 custom_dataset、pool1302、pool1536 的现有 Shape 缓存。

## 已通过的部分

| 项目 | 检查结果 |
| --- | --- |
| 810 对象清单 | 810 个唯一 sha256、810 个唯一 source |
| 原始资产 | `_glb/<id>.glb` 全部存在，共 810 个 |
| 条件图 | 每个对象 8 帧，共 6480 帧，transforms 指向的图片全部存在 |
| 条件图格式 | 抽查图片为 512×512 RGBA；未在本轮重新扫描所有图片的 alpha 内容 |
| 真实图帧 | 所有 transforms 中 `is_real=True` 的帧共 0 张 |
| 预训练权重 | 1024 Shape Flow、Shape VAE encoder / decoder 的本地配置和权重存在 |
| Shape 模型参数 | CPU/meta 检查：模型与 `.pt` checkpoint 均为 640 个键，缺失键、额外键、形状不匹配均为 0 |
| LoRA 注入 | rank8 / alpha8，150 个 attention 线性层，4,669,440 个可训练参数；基础模型参数保持冻结 |
| 图像编码维度 | DINOv3 hidden_size=1024，与 Shape Flow cond_channels=1024 一致 |
| 稀疏依赖 | torch、transformers、o_voxel、cumesh、flex_gemm、flash_attn、nvdiffrast 可被模块发现机制找到；未因此宣称 CUDA kernel 已验证 |

基础参考：[shape_flow_lora_1024_v2_pool1302.json](../configs/gen/shape_flow_lora_1024_v2_pool1302.json)。该配置可以作为新 810 配置的模板，不能直接把现有脚本视为 810 训练入口。

## 阻塞项一：没有 Shape Flow 目标数据

`training_data/meshy_train_prepared_810` 当前只有：

```text
_glb/
metadata.csv
renders_cond/
ss_latents_canon/
ss_latents_views_8view/
```

`meshy_train_prepared_810_leftcanon` 复用相同 metadata 和条件图，并提供不同的 SS canonical 目标；它同样没有 Shape latent。

Shape 数据集读取的是：

```text
shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz
    coords: (N, 3)
    feats:  (N, 32)
```

现有 SS 的 `(8,16,16,16)` mean latent 无法直接充当这些目标。810 根目录同时没有 `dual_grid_1024/`、`mesh_dumps/`，因此不能只改一个配置字段就让现有 Shape 编码工具完整运行。需要从现有 GLB 按项目坐标和归一化约定构建 flexible dual grid，再使用本地 Shape VAE encoder 编码。

本轮检查的现有缓存包括 custom_dataset 的 130 个 512 latent、pool1302/train 的 1146 个 1024 latent、pool1302/holdout 的 156 个 1024 latent、pool1536/train 的 1146 个 1536 latent。它们与这 810 个 sha256 的交集均为 0，不能按当前 ID 直接复用。该结论只针对 ID；没有证明不同 ID 下绝不存在同一几何。

Shape Flow 的训练直接使用 GT shape latent 的 coords / feats，不需要先运行 SS checkpoint 来生成训练目标。后续组合推理才需要 SS 的预测坐标与 Shape 坐标约定一致。

## 阻塞项二：元数据不满足 SLat 数据集读取契约

当前 810 metadata.csv 只有：

```text
sha256, source, aesthetic_score, cond_rendered, num_views
```

缺少 `shape_latent_encoded` 与 `shape_latent_tokens`。实际执行从源代码提取的 `SLat.filter_metadata` 方法，对当前 CSV 得到：

```text
KeyError: 'shape_latent_encoded'
```

此外，`StandardDatasetBase` 的 JSON roots 分支会遍历 `base`、`shape_latent`、`render_cond` 每个目录，并读取各自的 `metadata.csv`。目前 810 的 `renders_cond/metadata.csv` 也不存在。因此仅在 base CSV 中增加两列，仍不足以满足现有 JSON roots 读取方式；需要按读取契约准备 metadata sidecar，或调整 Shape 数据集的元数据加载方式。

建议在独立的 Shape 数据准备目录中生成元数据，复用已有对象和图片，避免覆盖 SS 实验使用的原始 CSV。完成编码后必须填入实际编码状态和 token 数，不应先写 True 来绕过过滤。现有 `max_tokens=32768` 可能筛掉超限目标；需先统计 810 的实际 token 分布，再调整内存/采样方案，不能把 token 超限直接解释为几何不合格。

## 阻塞项三：现有启动文件不能代表 810 Shape 实验

| 脚本 | 现状 |
| --- | --- |
| `run_shape_lora_pool1302_v2.sh` | 配置存在，但 data_dir 指向 pool1302/train，output_dir 也属于旧实验 |
| `run_stage2_lora_v2.sh` | 指向旧 multiview_1186，引用的 `shape_flow_lora_1024_v2_train.json` 不存在 |
| `run_stage2_lora_v2_resume.sh` | 同样引用不存在的 1024 配置，且语义为旧实验续训 |
| `run_stage2_lora_v2_resume_200k.sh` | 同样引用不存在的 1024 配置，不能用于新 810 实验 |
| `run_stage2_512_lora.sh` | 引用的 `shape_flow_lora_512_train.json` 不存在 |

需要新增独立的 810 Shape 配置、明确的数据路径和全新输出目录。首次训练使用本地基础预训练权重、`--ckpt none`；不应误读 SS checkpoint 或旧 Shape 训练输出作为自动续训来源。

## 正式训练前应衔接的图片处理

当前 Shape 使用 `ImageConditionedSLatShape → components.ImageConditionedMixin`。这个 mixin 仍然：

1. 用 alpha > 0 求裁剪框；
2. resize RGBA 到 image_size；
3. 再将 RGB 乘 alpha。

当前推理与修正后的 SS 数据集使用 `foreground_square_v1`，包含长边限制、alpha > 0.8 的前景边界、方形 crop、先 premultiply，再由条件编码阶段 resize 等约定。Shape 数据集没有自动继承这项修正，也不接受 SS 配置中的 `preprocess_config` / `view_sampling` 参数；直接复制这些参数到旧 Shape 类会产生参数不兼容。

正式训练前应让新的 Shape 数据路径显式采用共享预处理，并核对与推理的实际输出。视角方面，当前 Shape mixin 每对象随机取一帧，SS 的 object×view 均衡展开没有自动作用到 Shape；随机取帧本身可以训练，但若要求沿用已修正的均衡口径，需要单独实现并验证。

参考配置中的 `real_view_prob=0.75` 在这 810 的 transforms 上不会产生真实图采样，因为真实图帧数为 0；新配置应显式写 0，避免误解。现有图片为 512×512，设 image_size=1024 只会放大，不能增加细节；这不是程序开训的硬阻塞，但应记录输入真实分辨率。当前风格化测试使用的近纯白轮廓不应直接当成 Shape 细节训练的默认条件。

## 新权重的推理验收还需要适配

当前 `infer_package/scripts/inference.py` 的 `build_pipeline()` 固定给 1024 Shape 模型加载 `shape_r16_s15000.safetensors`，没有选择新 Shape 权重的 CLI 参数。参考训练配置为 rank8，不能简单把新文件覆盖到旧 rank16 adapter 路径。

归一化也有明确差异：

| 统计来源 | mean 前四维 | std 前四维 |
| --- | --- | --- |
| Shape 训练参考配置 / 官方 pipeline.json | 0.781296, 0.018091, -0.495192, -0.558457 | 5.972266, 4.706852, 5.445010, 5.209927 |
| 当前 infer_package/adapters/normalization.json 的 shape | 0.272512, -0.549552, -0.702326, -1.674068 | 6.601899, 4.737277, 5.491537, 5.190259 |

32 维 mean 最大绝对差为 1.625009，std 最大绝对差为 1.472512。`infer_one()` 每次还会主动将 `shape_slat_normalization` 改成 adapter 目录这套旧统计。因此，新 Shape adapter 验收时必须加载与其训练相同的 normalization，并允许选择新权重；不能只替换 adapter 张量就认定链路一致。旧 adapter 使用自己的统计不因此被判定错误。

此外，当前统一推理走 512→1536 cascade，而 1024 训练目标对应 64 网格。应在新实验中明确训练及验收分辨率；首先验证同分辨率的数据、训练、解码闭环，再检验 1536 推理兼容性。现有 1536 配置需要单独的 1536 latent 数据，不能直接读取 1024 目标来充数。

## 建议推进顺序与开训条件

1. 固定训练目标为现有 810 个对象，确定本轮 Shape 分辨率；首轮可从已通过模型检查的 1024 配置起步。
2. 从现有 GLB 准备该分辨率的 dual grid 和 32 通道 shape latent，沿用当前已确认的坐标约定，不改评测逻辑；记录编码错误并重试，不擅自删减 810 个对象。
3. 完成独立 Shape 元数据、tokens 统计和路径校验，确保训练器最终看到的是预期的 810 个对象。
4. 新增 810 专用配置/启动入口，统一 Shape 图片预处理；将权重、rank/alpha、normalization 和训练分辨率写入实验记录。
5. 用真实目标完成小规模 GPU forward/backward、保存、重载及 VAE 解码核验，确认 loss/梯度为有限值、内存可用、目标 token 数与视角选择正确，再运行完整训练。
6. 验收前适配可选 Shape 权重和 normalization，固定 SS、Tex 及图片输入做 Shape adapter 对照，避免组合链路变化掩盖训练效果。

当前状态是“基础模型可用，810 数据尚未准备到 Shape 训练层级”，不是“已有配置可以立即开跑”。

## 验证范围和限制

- 已执行模型 meta-device/CPU state-dict 结构检查和 LoRA 注入检查，没有在 GPU 上进行训练或采样。
- 已检查 810 个资产及 6480 个条件图路径，未重新评估这些几何的质量。
- 尝试隐藏 CUDA 后直接访问完整 Shape dataset 时，导入/可视化路径要求 CUDA，无法据此完成纯 CPU 的数据集实例化；随后单独运行真实 metadata 过滤方法确认缺列。这个现象不表示本机 GPU 不可用。
- 由于 Shape latent 缺失，本轮不能证明实际 batch 的训练稳定性、显存占用或解码效果。
- 结构化记录：[shape_lora_810_readiness_20261221.json](results_20261221_20261225/shape_lora_810_readiness_20261221.json)。
