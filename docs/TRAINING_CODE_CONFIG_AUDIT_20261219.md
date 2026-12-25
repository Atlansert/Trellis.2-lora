# 训练与推理链路审查及修正记录

- **审查/修正日期**：2026-12-19
- **对象**：TRELLIS.2 SS LoRA（Meshy 810、8-view canonical 配置）
- **本次边界**：不启动训练，不加载或评估已有 checkpoint；保持现有评测逻辑；810 个已检验合格模型继续作为训练数据。

## 结论

没有发现当前训练曾因 AMP、优化器、loss 数值、显存或基础数据路径而异常终止的证据。既有 30k 训练日志中的 loss 和 grad norm 有限，项目原有 CPU 回归测试此前全部通过。

本次已实现三项后续工作：统一推理入口并保存推理来源记录；将 SS 数据集改为按有效视角均衡采样；为训练和推理共用同一图像前景、裁剪和 alpha 处理实现。另增加了不加载模型权重的 canonical 符号方向检查，澄清 latent `004.npz` 与渲染相机 `004_cam_180.png` 是不同概念。

## 按用户确认修正审查范围

- 输出坐标差异允许通过旋转处理，本次不改评测逻辑，也不因该项改变现有模型或训练目标。
- 810 个模型已通过人工/项目质量检查，无破洞等问题，按合格数据集继续使用；本次不增加美学分数过滤或质量过滤。
- 不评估任何已有 checkpoint。canonical 检查仅验证坐标变换符号，不生成模型推理结果。

## 已落地的修改

### 1. 统一推理入口并写运行来源记录

正式推理入口统一为 [`infer_package/scripts/inference.py`](../infer_package/scripts/inference.py)。根目录 [`run_trellis.2.py`](../run_trellis.2.py) 已变为兼容转发器，调用同一推理入口，避免根目录入口只加载 base pipeline、漏加载 LoRA 的情况。

输出目录会写入：

- `run_manifest.json`：推理开始前写入本次配方与权重来源；
- `manifest.json`：逐图输出状态及 GLB 结果。

记录内容包括入口脚本 hash、参数、设备/软件信息、pipeline 配置、实际加载的基础模型配置/权重文件路径和文件属性、shape/texture/SS LoRA 文件 hash、归一化文件 hash、DINOv3/BiRefNet 文件信息、输入图 hash、seed、采样步数及图像预处理参数。

支持使用 `--image` 或 `--input-dir`、`--ss-weight`、`--crop-scale` 指定参数。根目录脚本无参数时仍读取 `../single_side/`，输出到 `../single_side/trellis2_infer_out/`。历史根目录脚本中的 turntable MP4 与 ratio-clip 后处理没有并入正式推理路径；该入口现在统一产出 package 推理的 GLB 和 manifest。

### 2. SS 视角采样改为均衡模式

[`sparse_structure_latent_views.py`](../trellis2/datasets/sparse_structure_latent_views.py) 新增 `view_sampling`：

- `random`：保留旧行为，每个对象一个 dataset index，取样时随机挑一个有效视角；
- `balanced`：显式展开成每个 `(object, valid_view)` 一条样本。

当前 Meshy 810 配置已设为 `balanced`。在 810 个对象、每个对象 8 个有效视角时，dataset 长度是 6480；一个完整 epoch 中每个对象的每个有效视角恰好出现一次，随后由可恢复 sampler 打乱。30k steps、batch size 4 对应约 18.5 个均衡 view-pair 遍历周期，而不是旧随机对象采样下约 148 个对象遍历周期。

已更新配置：

- [`ss_canon8_dinov3_meshy810_leftcanon_lora8_30k_save2500.json`](../configs/gen/ss_canon8_dinov3_meshy810_leftcanon_lora8_30k_save2500.json)
- [`ss_canon8_dinov3_meshy810_leftcanon_lora8_20k_save2500.json`](../configs/gen/ss_canon8_dinov3_meshy810_leftcanon_lora8_20k_save2500.json)
- [`ss_canon8_dinov3_meshy810_lora8_20k_save2500.json`](../configs/gen/ss_canon8_dinov3_meshy810_lora8_20k_save2500.json)

均衡模式改变 dataset 长度和采样序列。新实验应使用新的输出目录并从头开始；不要把旧随机采样实验的 sampler 状态直接续接到均衡配置。

### 3. 训练和推理使用共同图像预处理

共同实现位于 [`trellis2/utils/image_preprocessing.py`](../trellis2/utils/image_preprocessing.py)，并同步到独立推理包的同路径文件。二者 SHA-256 一致。训练数据集和两份 image-to-3D pipeline 均调用这份实现。

预处理版本为 `foreground_square_v1`，流程如下：

1. 输入长边超过 1024 时等比缩小到最长边 1024；
2. 有有效 alpha 的图直接使用 alpha；推理 RGB 图由 BiRefNet 生成 alpha；
3. 以 alpha 大于 0.8×255 的像素计算前景 bbox；
4. 以 bbox 中心裁方形，边长为 bbox 最大边长乘 `crop_scale`；
5. RGB 乘 alpha，前景外置黑；训练随后缩放到 512，推理条件编码器按阶段缩放到 512/1024。

当前 810 训练配置设为 `crop_scale=1.0`、`max_input_size=1024`、`alpha_threshold=0.8`，并要求训练渲染图提供有效透明 alpha，避免训练端将不透明 RGB 静默当成已分割前景。推理对透明图直接使用 alpha，对 RGB 图先通过 BiRefNet，再应用完全相同的阈值、方形裁剪和 premultiply 步骤。空 mask 在通用推理流程中退回全图；训练配置会拒绝没有有效 alpha、或阈值后没有前景像素的输入。

推理 pipeline 配置已记录相同的预处理版本和阈值；CLI `--crop-scale` 默认 1.0，应与训练配方保持一致。

### 4. Canonical 方向的无 checkpoint 符号核验

已新增 [`verify_leftcanon_direction.py`](../diagnostics/meshy_prep_20261213/verify_leftcanon_direction.py) 及对应 CPU 测试。它只依据 `native_gltf_to_internal`、canonical 变换及 latent 视角旋转，不加载 checkpoint、不运行推理、不改评测。

核验结果：

- 车辆头部标记按项目约定取 glTF native `+X`；
- `native_gltf_to_internal(..., yaw=90°)` 将头部方向变为内部 `-length`；
- latent `004.npz` 来自 canonical occupancy 再旋转 180°，头部方向变为内部 `+length`；
- 转到正式 GLB 轴约定后，头部方向为 `-Z`；
- 渲染相机 yaw 90° 和 yaw 270° 的图像左右投影相反。

因此，`ss_latents_views_8view/<id>/004.npz` 的编号表示 latent 构建时的 180° 网格旋转，不能与 `renders_cond/<id>/004_cam_180.png` 的相机视角含义互换。此前根据渲染 mask 的宽度推断 canonical `view004` 是端视图的说法不成立，已在此报告中更正。`head-left` 这一名称是否符合最终使用者的观察相机，取决于输出展示视角；本次只确认了变换符号，不改变用户接受的旋转修正方案。

## 本次没有修改的部分

- 没有更改现有评测逻辑或其对齐方式；
- 没有重建 canonical latent、改变 `view004` 数据或旋转目标；
- 没有过滤或替换 810 个合格模型；
- 没有加载或评估任何已有 checkpoint；
- 没有启动训练。

## 验证

- 项目 `trellis2` 环境全量 CPU 测试：139 项通过；
- 新增预处理、均衡采样和 canonical 符号方向针对性测试：8 项通过；
- 使用真实 `meshy_train_prepared_810_leftcanon` 数据目录初始化数据集并读取样本：810 个对象、6480 个有效对象-视角样本；条件图形状 `(3, 512, 512)`，latent 形状 `(8, 16, 16, 16)`；
- 两份共享图像预处理实现的 SHA-256 一致；修改涉及的 Python 文件通过 `py_compile`，`git diff --check` 无空白错误；
- 在项目 `trellis2` Python 环境运行根目录入口 `run_trellis.2.py --help`，确认参数转发到统一推理入口。没有启动模型加载或推理。

## 重要实现说明

均衡采样和共享预处理会影响后续训练输入分布及 dataset 长度。建议将新实验写入独立 output directory，并在首次启动日志确认：`objects=810`、`samples=6480`、`view_sampling=balanced`、`preprocess=foreground_square_v1`。现有结果和 checkpoint 保持只读。
