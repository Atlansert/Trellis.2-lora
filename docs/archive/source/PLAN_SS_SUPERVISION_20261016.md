# SS 监督口径调整方案（2026-10-16）

**议题**：是否把 TRELLIS.2 的 SS（stage1）LoRA 监督改换成 TRELLIS.1 的方式（逐视角对齐）。
**参照系（用户指定）**：中车实车 LoRA —— `crrc_ss_flow_lora`。
**本文档只做方案，不含任何执行动作**（不训练、不改 nju/、不动现有训练产物）。

---

## 0. 结论摘要

1. **以中车参照为准，不应改换成 TRELLIS.1 的"逐视角对齐"监督。** 中车 stage1 的配方是「**物体级 SS 目标（每物体一份 latent）+ 随机视角 cond**」，与你们现在的 canonical 口径**同族**，与逐视角对齐**方向相反**。逐视角那套在 nju 里是以 ABO 数据总结的另一条支线（`Readme.md`）。
2. **但当前 pool1302 canonical 训练存在一个配方级偏差，且已取证**：池的视角筛选 `max_view_offaxis: 10.0` 使**每个对象只剩 2 个视角（索引 0 与 12，实测 1146/1146 对象）**，即"长轴≈相机右向"的近正侧向视图。这两个视角下车辆的**横向（视线方向）尺寸在图像中不可观测**，而 canonical 目标是完整三维体 → 流匹配只能回归池内平均横向厚度 → **车身过厚**；斜视角被全部剔除 → **细节无从提升**。这与上一轮探针实测（新跑 SS 支持厚度 17 体素 vs 旧 9 体素）方向一致。
3. **第一优先动作因此是放宽/取消离轴筛选（P0，纯 config 改动，无需重建数据）**，其次是条件图预处理（P1）、条件编码器（P2）、训练预算/数据域（P3）。逐视角对齐保留为**条件触发的方案 B**（第 5 节）。

---

## 1. 参照系取证：中车实车 LoRA 的监督配方

| 项 | 取值 | 出处 |
|---|---|---|
| stage1 入口 | `train.py --config configs/generation/ss_flow_img_dit_L_16l8_fp16_crrc_lora_bs4_split2.json` | `nju/trellis-lora/scripts/train_crrc_stage1_resume.sh:39-46` |
| dataset 类 | `ImageConditionedSparseStructureLatent` | 同上 config（本地副本 `nju_cfg_ss_crrc.json:22`） |
| 目标 latent | `ss_latents/<latent_model>/<sha256>.npz`，**每物体一份、不含图像**，键 `mean` | `nju/trellis-lora/trellis/datasets/sparse_structure_latent.py:164-173` |
| `latent_model` | `ss_enc_conv3d_16l8_fp16` | `nju_cfg_ss_crrc.json:24` |
| cond 采样 | `view = np.random.randint(len(frames))`，在**全部渲染帧**上随机，无离轴过滤/无比例过滤 | `nju/trellis-lora/trellis/datasets/components.py:110-111` |
| cond 预处理 | alpha 包围盒 → `aug_size_ratio = 1.2` 放大裁剪 → LANCZOS 到 `image_size` → `RGB/255 × alpha` | `components.py:123-130` |
| `image_size` | `518` | `nju_cfg_ss_crrc.json:26` |
| cond 编码器 | `dinov2_vitl14_reg`（trainer 级） | `nju_cfg_ss_crrc.json:70` |
| 训练器 | `ImageConditionedFlowMatchingCFGTrainer`，`max_steps=1000000`，bs 4 / split 2，AdamW lr 1e-4 wd 0，ema 0.9999，`p_uncond=0.1`，`logitNormal(1,1)`，`sigma_min=1e-5`，`fp16_mode=inflat_all` | `nju_cfg_ss_crrc.json:34-72` |
| 底模 | 官方 `microsoft/TRELLIS-image-large/ckpts/ss_flow_img_dit_L_16l8_fp16`（+ LoRA） | `nju_cfg_ss_crrc.json:30-32` |
| LoRA | rank 8 / alpha 8 / dropout 0，5 个 attention 目标，只注入 denoiser | `nju_cfg_ss_crrc.json:73-88` |
| 产物 | `.../crrc_ss_flow_lora_from_base/ckpts/denoiser_ema0.9999_step0110000.pt` | `nju/trellis-lora/scripts/run_crrc_multiimage_pairs.sh:9` |
| 数据位置 | `/date3/nju/3dgen_train/datasets/crrc`（**不在本机**，`ls` 返回 exit 2） | `run_crrc_multiimage_pairs.sh:5` 等 |
| 渲染视角密度 | 脚本引用到 `058.png`、`055.png` 等索引 → 单物体帧数 ≥59（对应 `dataset_toolkits_blender5/render_3degree_all.py` 的 3° 步进；`dataset_toolkits/render_15degree.py` 为 15° 步进） | `run_crrc_multiimage_pairs.sh` 内 PNG 索引 + `nju/3dgen_train/dataset_toolkits*/` |

**要点**：中车的 cond 视角是**近均匀覆盖方位角**的随机帧；目标 latent 是物体的**规范帧**单份 latent。即"图像看任意视角，输出固定规范帧"。

---

## 2. 当前 pool1302 canonical 30k 的配方

来源：`configs/gen/ss_flow_lora_64_canon_axis10_pool1302_30k.json`；实际启动命令见 `results/pool1302_ss_flow_lora_64_canon_axis10/command.txt`（`--config configs/gen/ss_flow_lora_64_canon_axis10_pool1302.json`，`--num_gpus 1`，`train_data: {base, ss_view_latent: training_data/pool1302/train/ss_view_latents_index, render_cond: training_data/pool1302/train/renders_cond_t}`）。

| 项 | 当前值 |
|---|---|
| denoiser | TRELLIS.2 SS DiT 1.3B：`resolution=16`，in/out 8ch，`model_channels=1536`，`cond_channels=1024`，`num_blocks=30`，`num_heads=12`，`mlp_ratio=5.3334`，`pe_mode=rope`，`share_mod=true`，bf16 |
| 底模 | `checkpoints/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors` |
| dataset | `ImageConditionedSparseStructureLatentViews` |
| dataset args | `num_views=24`，`image_size=512`，`crop_scale=1.0`，`latent_frame="canonical"`，`canonical_latent_root=./training_data/pool1302/train/ss_latents_canon`，`min_view_aspect=0.0`，**`max_view_offaxis=10.0`** |
| cond 编码器 | `DinoV3FeatureExtractor(model_name="./dinov3", image_size=512)` |
| 训练器 | `ImageConditionedFlowMatchingCFGTrainer`，`max_steps=30000`，bs 4 / split 2，lr 1e-4，ema 0.9999，`amp/bf16`，`p_uncond=0.1`，`logitNormal(1,1)`，snapshot sampler 12 步 / cfg 7.5 / rescale 0.7 / interval [0.6,1.0] |
| LoRA | rank 8 / alpha 8 / dropout 0，5 个 attention 目标（与中车一致） |
| shape stage | `configs/gen/shape_flow_lora_1024_v2_pool1302_30k.json`：`ImageConditionedSLatShape`，`resolution=1024`，`image_size=1024`，`real_view_prob=0.75`，`max_tokens=32768`，cond `DinoV3@1024`，bs 2 / split 1，`max_steps=30000` |

---

## 3. P0 的证据链：训练时每个对象只有 2 个视角

1. **筛选定义（逐字）**，`training_data/pool1302/_caches/view_cache.json`：
   > `angle_v = degrees(arccos(|long_axis . camera_right_world_v|)); long_axis = PCA principal axis of ss_support64.npz in pool pipeline convention (index1 = length); reproduces the legacy per-view PCA angle of data_toolkit/build_ss_canonical_contract.py::pose()`
   即"离轴角"= 物体长轴与相机右向的夹角；`max_view_offaxis: 10.0` 只保留长轴≈图像水平轴的视图。

2. **逐对象索引**，`training_data/pool1302/train/ss_view_latents_index/<obj>/INDEX.json`：
   - `schema: trellis.pool1302-view-index.v1`，`canonical_only: true`
   - `note`（逐字）：`本数据集只有规范帧 SS 目标（ss_latents_canon/<id>.npz, key=mean）。latent_frame='canonical' 时数据集只对本目录做 isdir 枚举，不读取逐视角文件；逐视角 SS 潜变量未物化（池只编码了规范帧目标）。`

3. **实测分布**（对 1146 个 train 对象遍历 `INDEX.json`）：
   - `selected_views` 长度分布：`{2: 1146}`
   - 视角出现次数：`{0: 1146, 12: 1146}`
   → **每个对象只有 0° 与 180° 两个视角进入训练**。

4. **被剔除的例子**，`training_data/pool1302/_caches/view_selection.json`：
   `"001_cgt-20260814233109-4f95c_20260814_233539": {"aspect_top": [0, 12, 13, 23], "min_angle": 1.649487, "split": "train", "views": [0, 12]}`（13=195°、23=345° 因离轴 >10° 被剔除）；同文件另有 `aspect_agreement: {identical: 475, overlapping: 1207, total: 1302}`。

5. **机制推论**：0°/180° 视角下长轴落在图像水平方向，**视线方向即车辆横向**，其尺寸在图像中不可观测；canonical 目标却包含完整三维占据 → 流匹配的最优解是回归该轴上的**条件均值（池内平均厚度）** → 对 001 这类细长车体表现为**过厚**；同时斜视角样本为零 → 视角相关细节无法被监督 → **细节不提升**。

6. **与已有实测一致**：`diagnostics/proportion_audit_20261016/results.json` 记录新跑 SS 支持厚度 **17 体素**，旧基线 **9 体素**；001 输入前景 W/H = **4.245**，001 canonical GT 目标比例 **0.1397**（目标本身正确）。已知基线（`results_infer/latest_20261011/MANIFEST.md`，侧视 W/H / IoU）：base 6.40/0.677，old33k 8.57/0.683，dinov3_512_50k 10.52/0.688，A_canonv2_13k 6.59/0.712，B_canon_10k 8.14/0.724，B_canon_24k 4.74/0.766。

7. **对照参照**：中车 cond 视角为全帧均匀随机（`components.py:110-111`），单物体帧数 ≥59（3° 步进）。→ 参照系**不存在**"只用两个正侧视角"的偏差。

8. **待核对（只读，尚未做）**：
   - 池 `max_view_offaxis` 的语义是否还叠加了 `crop_scale=1.0` 造成的"物体贴边"影响（`ss_dataset_views.py:56-58` 注释：`1.0 = 刚好贴边，与推理一致`）；
   - 001 推理输入图的真实视角与长轴-水平对齐度（用前景包围盒比例与池内各视角渲染做匹配估计）；
   - `training_data/pool1302/train/<obj>/renders_cond_t/transforms.json` 中 `provenance.training_approved: false` 的含义（需向数据方确认该批渲染是否可训）；
   - `holdout/`（159 对象，同结构）可作为不参与训练的评价集。

---

## 4. 差异清单与优先级

| 级别 | 差异（当前 → 参照/旧基线） | 机制假设 | 可检验预测 | 单变量改法 | 成本 | 验收指标 |
|---|---|---|---|---|---|---|
| **P0** | 视角分布：`max_view_offaxis=10.0`（仅 0°/180°） → 中车为全帧均匀随机、旧 1186 逐视角无过滤 | 视线方向尺寸不可观测 + 无斜视角 → 横向回归均值、细节无监督信号 | 001 支持厚度 17 → ~9 体素；W/H 向 GT 4.245 收敛；与 001 GT 重合度上升 | dataset.args 去掉 `max_view_offaxis`（默认 `None` = 不过滤，见 `ss_dataset_views.py:53-55,179-187`），或放宽到 30–45° 做对照 | 1 次 30k LoRA（单卡，30k 步与现有同量级）；**无需重建数据**（`renders_cond_t` 24 视角/对象与 `ss_latents_canon` 已就绪） | 厚度/比例/IoU |
| **P1** | 条件图预处理：`crop_scale=1.0`、`image_size=512` → 中车与旧基线为 **1.2**、**518** | 裁剪越紧，图像内透视/长宽比线索越弱；且与推理侧口径需一致 | 与 P0 叠加后 001 W/H 更接近 GT；对旧基线用 518 复现性更好 | `dataset.args.crop_scale=1.2`；`image_size=518` | 同 P0 | 同上 |
| **P2** | 条件编码器：`DinoV3FeatureExtractor(./dinov3)` → 中车与旧基线均为 DINOv2 家族（中车 `dinov2_vitl14_reg`） | 参照有效性是在 DINOv2 条件下取得的；旧 33k 的"轴看起来对"曾被判定为 DINOv2 训练 / DINOv3 推理不匹配的副作用，干净实现下该副作用会消失 | 换 DINOv2 后与参照配方可比；若不换，任何"与中车一致"的结论都不可靠 | trainer.args.image_cond_model 换 `dinov2_vitl14_reg`（本机 checkpoint：`/data/lzx/ReconViaGen/checkpoints_dinov2/`）；推理侧须同步 | 同 P0 + 推理侧改动 | 同上 |
| **P3** | 训练预算/数据域：30k 步、pool1302 由 GLB 重渲染 → 中车 1,000,000 步、实车渲染域 | 步数与域差异可能主导"细节"表现 | 30k → 60k/100k 单调改善，否则不是预算问题 | `max_steps` 提档、按 ckpt 扫点 | 数倍训练时长 | 同 P0（按 ckpt 曲线） |

> 说明：P0–P2 都是**纯配置/推理接线改动**，不需要重建数据；P3 只增加训练时长。四者互不冲突，但**必须先做 P0 单变量**，否则无法把"视角分布"与"编码器/crop"区分开。

---

## 5. 方案 B（备选，条件触发）：TRELLIS.1 逐视角对齐监督

**机制**（nju `Readme.md`）：原版 TRELLIS stage1 的 cond 图随机视角、GT latent 按 scene 固定 → 不同视角图片对应同一 canonical GT；改为**每个 scene/view 各生成一份 GT**：先把 mesh 旋转到该视角帧（`R = R_cam @ R_display.T`，`R_display` yaw=270°，行向量写法 `v @ rz(yaw-270)`），再 64³ 体素化，再用 `ss_enc_conv3d_16l8_fp16` 编码为 per-view latent；训练时**第 k 张图只监督第 k 个 latent**。

**在本仓库已存在的开关与工具**：

- 数据集：`trellis2/datasets/sparse_structure_latent_views.py:35-36`（`latent_frame` 必须为 `'view'`/`'canonical'`；默认 `'view'`，见 `:27`）
- 现成 config 家族：`configs/gen/ss_flow_lora_64_views_dinov3_512_50k.json`、`ss_flow_lora_64_views_train_to_29000.json`（均不写 `latent_frame` → 默认逐视角）
- 逐视角 GT：`data_toolkit/generate_ss_view_voxels_mesh_t1.py:55`（`vv=vertices @ rz(yaw-270.0)`，先旋转原始 mesh 再体素化）
- 快速路径：`data_toolkit/generate_ss_view_from_shape_coords.py:30`（1024 坐标 → 64³ 坐标层旋转）
- 编码：`data_toolkit/encode_ss_view_latents.py:47`（`z=enc(x, sample_posterior=False)`，存 `mean`，与本仓库 dataset 读取键一致）
- 历史对照：旧 33k 基线即逐视角（`results/multiview_1186_ss_flow_lora_64_views`，`ss_view_latent=./training_data/multiview_1186/ss_latents_views_mesh_t1`）；同族实验产物还有 `multiview_1186_ss_flow_lora_64_views_canonv2`、`..._views_side`、`..._views_canon_canonical`、`..._canon_axis10`

**为什么它不构成"复刻中车"**：中车 stage1 用物体级口径；逐视角结论取自 ABO（4485 物体 ×12 视角、固定方位渲染、DINOv2、518、crop 1.2），与本项目数据/渲染/编码器均不同。

**必须先答对的 3 个接线点**：

1. **显示帧标定**：`yaw-270` 是 TRELLIS.1 与其渲染器配套的约定；本项目的渲染是 `trellis.rerender-transforms.v1`（`blender_4.5.1_common_frame_24view_rerender`，24 视角 15° 步进），必须重新标定，否则逐视角 GT 与 cond 图错位。
2. **推理帧交接**：逐视角监督使 SS 输出处于"该视角帧"，而 stage2（shape flow）为规范帧训练 → SS→shape 的坐标交接、以及评测里 `canonical raw(depth,length,up)` + `arccos(|axis[1]|)` 的轴测量都要改。**注意**：旧 33k 的"轴看起来对"曾被判定为 DINOv2/DINOv3 不匹配压平 LoRA 的副作用，不是该监督被干净验证的证据。
3. **条件口径一致**：`max_view_offaxis` 过滤、`crop_scale`、`image_size`、cond 编码器四者需与参照一致，否则复现不可比。

**成本**：pool1302 有 1147（train）+159（holdout）对象、每对象 24 视角 → 约 2.75 万个目标需物化（逐视角 latent **当前未物化**，见 `INDEX.json` 的 `canonical_only: true`）；坐标层旋转路径约 10–20 min，mesh 体素化路径约 1–3 h（`mesh_dumps` 目前只在 `training_data/custom_dataset/mesh_dumps`），编码约 1–2 h（约 3–4 GB）。

**触发条件**（满足任一才启动 B）：P0–P2 全部对齐后 001 仍显著过厚；或证据指向"单图 → 规范帧朝向的多义性"（同一物体不同视角 cond 输出朝向不一致；支持厚度随输入离轴角单调变化）。

---

## 6. 实验登记表（本文档不执行）

| 编号 | 变量 | 数据 | 改动 | 步数/卡 | 验收 | 通过门槛 |
|---|---|---|---|---|---|---|
| E0 | 只读核对 | pool1302 train/holdout | 视角语义与 001 输入视角匹配、`training_approved` 核实 | — | 记录 | 结论可复述 |
| E1 | **P0 单独** | pool1302/train | 去 `max_view_offaxis`（或 30/45 对照） | 30k / 1 卡 | 001 厚度、W/H、IoU；holdout 抽样 10–20 对象 | 厚度 ≤ ~10 体素且 W/H ∈ [4.0,5.5] |
| E2 | E1 + P1 | 同上 | `crop_scale=1.2`、`image_size=518` | 30k / 1 卡 | 同上 | 优于 E1 或持平 |
| E3 | E2 + P2 | 同上 | cond 换 `dinov2_vitl14_reg`，推理同步 | 30k / 1 卡 | 同上 | 与中车配方对齐后复评 |
| B1 | 方案 B | 全池逐视角物化 | `latent_frame='view'` + 帧标定 | 30k / 1 卡 | 同上 + 朝向一致性 | 仅在 E1–E3 失败后 |

统一评测口径：沿用 `diagnostics/proportion_probe_20261016.py`（支持厚度、轴比例、与 001 GT 的 IoU），stage2 固定用现有 `shape_flow_lora_1024_v2_pool1302_30k` 权重，只比 SS 侧差异。

---

## 7. 边界与风险

- **不改** `nju/`；**不 revert** 仓库中约 110 个已改文件（2026-10-14 起为本次数据/训练改造，属有意改动）。
- **训练/长跑需用户显式授权**；GPU0–3 各 134032 MiB / 0%，GPU4–7 各 528 MiB / 0%（导火索：任何全量训练前先报备卡号）。
- 只读诊断产物落 `diagnostics/` 下**新目录**，不覆盖既有产物（`results_infer/`、`diagnostics/proportion_audit_20261016/` 等）。
- `renders_cond_t/*/transforms.json` 的 `provenance.training_approved: false` 需澄清后再扩大训练。
- 逐视角 latent 的物化会产生约 3–4 GB 新数据，需先确认落盘位置（建议 `training_data/pool1302/train/ss_latents_views_mesh_t1/`）。

---

## 8. 附录：本次取证用到的路径

远程（`ssh test`）：`/data/lzx/TRELLIS.2/` 下 —— `configs/gen/ss_flow_lora_64_canon_axis10_pool1302_30k.json`、`configs/gen/shape_flow_lora_1024_v2_pool1302_30k.json`、`results/pool1302_ss_flow_lora_64_canon_axis10/command.txt`、`training_data/pool1302/{PACKAGE.json,_caches/view_cache.json,_caches/view_selection.json,train/ss_view_latents_index/*/INDEX.json}`、`data_toolkit/{generate_ss_view_voxels_mesh_t1.py,encode_ss_view_latents.py,generate_ss_view_from_shape_coords.py}`、`nju/trellis-lora/{Readme.md,scripts/train_crrc_stage1_resume.sh,scripts/train_crrc_stage2_resume.sh,scripts/run_crrc_multiimage_pairs.sh,configs/generation/,trellis/datasets/}`。

本地副本（本次下载）：`C:\Users\labai\` 下 —— `nju_readme.md`、`nju_cfg_ss_crrc.json`、`nju_cfg_ss_views.json`、`nju_cfg_slat_crrc.json`、`nju_components.py`、`nju_ss_latent.py`、`nju_ss_latent_views.py`、`ss_dataset_views.py`、`dt_generate_ss_view_voxels_mesh_t1.py`、`dt_encode_ss_view_latents.py`、`dt_generate_ss_view_from_shape_coords.py`、`nju_train_crrc_stage1.sh`、`nju_train_crrc_stage2.sh`。