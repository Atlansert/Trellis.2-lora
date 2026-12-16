# TRELLIS.2 tex flow LoRA 交接文档

生成时间：2026-10-16T15:30+08:00
生成者：上一轮 AI 会话（已参与 SS/shape flow 全流程）
目标读者：**完全没有参与此前对话**的新 AI 编程会话
文档路径（远程）：`/data/lzx/TRELLIS.2/TEXFLOW_HANDOFF_20261016.md`

> **本文件的写法约定**：每条结论都在第 9 节给出了依据等级。凡是标 `[推断]` 或 `[未验证]` 的，
> 都必须在新会话中重新验证后才能依赖。不要把本文件里的任何"计划"当成"已实现"。

---

# 1. 项目目标

## 1.1 最终要解决的问题

对 Microsoft 的 **TRELLIS.2**（单图 → 3D 生成模型）做**领域微调**，目标域是
**中国铁路动车组车辆**（CR400BF / CRH1A / CRH2A / CRH6F / FXD1-J / FXD3-J 等，含"概念图"）。
用自采集的领域数据做 LoRA 微调，解决原厂权重在侧视图输入下的**朝向歧义**问题（见 §4.1）。

整条链路是三段式 flow matching：

```
输入图 ──► SS flow (稀疏结构/体素) ──► SS 解码 ──► shape flow (几何 latent)
       ──► shape 解码 ──► tex flow (PBR 材质 latent) ──► tex 解码 ──► 带纹理 GLB
```

## 1.2 输入 / 输出 / 核心评价标准

| | 内容 |
|---|---|
| **输入** | 单张条件图（512×512 RGBA 渲染，条件视角 = `000_cam_000.png`，少数为 `012_cam_180.png`） |
| **监督目标** | 池内的 latent：SS latent、shape latent、**（待做）PBR/tex latent** |
| **输出** | 带纹理 GLB（`o_voxel.postprocess.to_glb(..., decimation_target=1000000, texture_size=4096, remesh=True, remesh_band=1)`） |
| **核心评价标准** | ① **朝向契约**：几何占据体的长度轴必须落在 **raw 坐标 index 1**；② 与 GT 的**双向 Chamfer**（面积加权表面采样，`seed=4242`，`n=20000`，**不做 ICP / 旋转 / 缩放 / 镜像对齐**）；③ 固定相机目视对比 |

## 1.3 当前阶段的主要目标

**上一阶段（SS + shape flow 微调）已完成并验收**（§4）。当前阶段切到 **tex flow**：

1. 从 1302 个池对象中筛出 **962 个带纹理对象**，排除 1 个退化对象 `Concept_002_manual` → **961 个**；
2. 把这 961 个对象复制成**独立的 tex flow 训练集**并检验；
3. 为这 961 个对象做 **PBR/纹理 latent 编码**（`tex_enc_next_dc_f16c32_fp16_1024`）；
4. （尚未获授权）训练 tex flow LoRA。

**用户原文（m01174，逐字）**：「按顺序执行：（1）将962个带纹理的数据除去退化的Concept_002_manual后单独创建一个用于tex flow的训练集（2）对tex flow训练集进行纹理latent编码」
以及（m01093，逐字）：「整理当前数据，将有纹理的数据单独复制一个目录，并检验数据是否有问题，我打算进行tex flow的lora(本次仅筛选数据)」

> ⚠️ **注意**：用户从未授权开始 tex flow 训练。只授权了「建训练集 + 编码」两步。

---

# 2. 当前技术架构

## 2.1 运行环境（全部已核实）

| 项目 | 值 |
|---|---|
| 远程主机 | `192.168.65.39`，SSH 别名 **`test`**（用 `ssh_exec` 工具；**系统 `scp`/`ssh` 在本地 PowerShell 不可用**，别名不被解析） |
| 项目根 | `/data/lzx/TRELLIS.2`（`/data/TRELLIS.2` 是同 inode 软链） |
| Python | `/home/test/miniconda3/envs/trellis2/bin/python` |
| 磁盘 | `/data` 7.0T，已用 4.4T，**剩 2.3T** |
| GPU | 0–3 = 他人 vLLM（各 ~134 GB，**绝对不许碰**）；4/5 = 常驻 ComfyUI pid **1904535**（518 MiB，**不许杀**）；**6/7 是本项目可用卡** |
| 机器 | 192 核，~2 TB RAM |

## 2.2 三条数据流（务必区分！）

### A. 池（数据源，已冻结）

`data_for_train/<name>/` 每个对象 27 个文件：
- 24 张 `NNN_cam_XXX.png`（`000_cam_000.png` … `023_cam_345.png`，512×512 RGBA）
- `transforms.json`（schema `trellis.rerender-transforms.v1`）
- `mesh_textured_pbr.glb`（少数对象名字不同，如 `<name>.glb`）
- `canonical_geometry.npz`（keys `vertices` / `faces`）

**id 规则**：`<id> = sha256(池内 glb)[:16]`（与 `manifest.json.mesh_sha256[:16]` 一致）。
**注意池对象目录名是「对象名」不是 id**，id 只能从 `metadata.csv` 的 `sha256` 列拿。

### B. SS / shape 路径（已完成，可直接用）

```
data_for_train/<name>/{24 PNG, transforms.json, glb, canonical_geometry.npz}
   │
   ├─► [诊断驱动] diagnostics/rerender_transforms_v1/encode_targets_all.py
   │      stages: validate | encode | decode | ss   （⚠️ 没有纹理阶段）
   │      → diagnostics/pool_targets_v2/<name>/
   │          dual_grid1024.npz      {coords int32 0..1023, vertices uint8, intersected bool}
   │          shape_mean.npz         {coords uint8 (N,3) 0..63, feats (N,32) f32, mean}
   │          ss_mean.npz            {mean (8,16,16,16) f32}
   │          ss_support64.npz, decoded_*, *_COMPLETE.json
   │
   └─► [打包] diagnostics/pool_package_v1/build_pool1302.py
          → training_data/pool1302/{train,holdout}/
              metadata.csv
              renders_cond_t/<id>/        24 PNG + transforms.json + _view_offaxis.json + _view_aspect.json
              ss_latents_canon/<id>.npz   ← 从池 ss_mean.npz 拷来（键 'mean'）
              shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz
              ss_view_latents_index/<id>/INDEX.json   （仅占位枚举目录）
```

### C. tex (PBR) 路径（**必须新建，全部中间产物已被删除**）

官方工具链在 `data_toolkit/`，自包含驱动在 `scripts/prepare_pbr_pipeline.py`：

```
data_for_train/<name>/mesh_textured_pbr.glb
   │
   ├─ A) data_toolkit/dump_pbr.py            (Blender 无头, 每资产一个进程)
   │       → pbr_dumps/<id>.pickle            {objects:[{vertices,faces,normals,uvs,mat_ids}], materials:[...]}
   │
   ├─ A2) data_toolkit/asset_stats.py        → num_basecolor_tex / num_metallic_tex / num_roughness_tex
   │       （逐材质统计 baseColorTexture/metallicTexture/roughnessTexture 是否非 None）
   │
   ├─ B) data_toolkit/voxelize_pbr.py  /  prepare_pbr_pipeline.py::vox_one
   │       o_voxel.convert.blender_dump_to_volumetric_attr(
   │           dump, grid_size=1024, aabb=[[-0.5]*3,[0.5]*3], mip_level_offset=0)
   │       → pbr_voxels_1024/<id>.vxz   {base_color(3), metallic(1), roughness(1), alpha(1)}
   │       ⚠️ 必须再 align_to_dual_grid()：cKDTree 最近邻把 pbr 体素属性映射到 dual_grid 坐标
   │
   └─ C) data_toolkit/encode_pbr_latent.py    (GPU)
          feats = cat([base_color,metallic,roughness,alpha])/255*2-1      # 6 通道 → [-1,1]
          → pbr_latents/tex_enc_next_dc_f16c32_fp16_1024/<id>.npz
               {coords uint8 (N,3), feats f32 (N,32)}
```

**为什么必须有 `align_to_dual_grid`（本项目的核心隐藏契约）**：

`trellis2/datasets/structured_latent_svpbr.py:275-276` 有硬断言：

```python
assert torch.equal(shape_z.coords, pbr_z.coords), \
    f"Shape latent and PBR latent have different coordinates: {shape_z.coords.shape} vs {pbr_z.coords.shape}"
```

即 **PBR latent 与 shape latent 的体素坐标必须逐个元素完全一致**。
而两个编码器是**不同架构**（已实测 `diff` 两个 json）：

| 编码器 | `name` | 关键参数 | 权重字节数 |
|---|---|---|---|
| `shape_enc_next_dc_f16c32_fp16` | `FlexiDualGridVaeEncoder` | 无 `in_channels` | 708797208 |
| `tex_enc_next_dc_f16c32_fp16` | `SparseUnetVaeEncoder` | `in_channels: 6` | 708797208 |

（字节数巧合相同，**但架构与类名不同**，不要因此认为二者可直接互换。）
所以要靠"把 PBR 属性对齐到 dual_grid 坐标"来强制两者的输入体素集相同。

## 2.3 重要代码文件及职责（真实路径）

| 路径 | 职责 |
|---|---|
| `train.py`（205 行，**已修改 139 行**） | 训练入口：解析 config → `resolve_checkpoint` → `preserve_launch_records` → `run_attempts`；`--tryrun` 只做一次前向 |
| `trellis2/trainers/basic.py`（1023 行） | 训练主循环：`run()` / `run_step()` / `save()` / `load()` / `update_ema()` |
| `trellis2/trainers/flow_matching/flow_matching.py` | `diffuse` / `get_v` / `sample_t` / `training_losses`（时间输入 ×1000）/ `run_snapshot` |
| `trellis2/utils/train_launch_contract.py`（197 行） | 启动安全契约：`resolve_checkpoint` / `run_attempts` / `load_pretrained_checked` |
| `trellis2/utils/checkpoint_contract.py` | `atomic_save_group` / `validate_checkpoint` / marker `complete_stepNNNNNNN.json` |
| `trellis2/modules/lora.py`（85 行） | `LoRALinear`（**零初始化 lora_up**，fp32 适配器）、`apply_lora_to_linear_layers` |
| **`trellis2/datasets/structured_latent_svpbr.py`**（318 行） | **tex flow 的数据集**：`SLatPbr` / `ImageConditionedSLatPbr` |
| `trellis2/datasets/sparse_structure_latent_views.py`（248 行） | SS 数据集 |
| `trellis2/datasets/structured_latent_shape.py` | shape 数据集 |
| `trellis2/datasets/components.py`（250 行） | `StandardDatasetBase` / `ImageConditionedMixin` |
| **`data_toolkit/dump_pbr.py`** | Stage A：Blender 导出 PBR dump |
| **`data_toolkit/asset_stats.py`** | 统计 `num_*_tex` 列（tex 训练的 `full_pbr` 过滤依赖它） |
| **`data_toolkit/voxelize_pbr.py`** | Stage B：PBR 体素化 → `.vxz` |
| **`data_toolkit/encode_pbr_latent.py`**（201 行） | Stage C：PBR latent 编码 |
| **`scripts/prepare_pbr_pipeline.py`**（283 行） | A/B/C/D 四阶段自包含驱动，**含 `align_to_dual_grid` 与 `fix_dump`** |
| `data_toolkit/dual_grid.py` | mesh dump → 柔性对偶网格 `.vxz` |
| `data_toolkit/encode_shape_latent.py` | dual grid → shape latent |
| `scripts/utils/inference_contract.py` | `glb_coordinates()`：raw (depth,length,up) → GLB (x,z,-y)，**纯旋转，不改手性** |
| `scripts/infer_finetuned.py` | 推理入口（`--sparse_structure_lora` / `--flow_1024_lora` / `--tex_flow_lora` 等） |
| `scripts/run_tex_flow_lora.sh` | **tex flow launcher（已存在，指向旧数据，需改造）** |
| `scripts/utils/ss_eval_canon.py` | SS 朝向评测（E1） |
| `scripts/utils/evaluate_fixed_frame.py` | `mesh_metrics()`：面积加权 PCA + `major_to_z_offangle_degrees` |

## 2.4 配置与运行方式

### tex flow 配置：`configs/gen/tex_flow_lora_1024_train.json`（已全文核实）

```jsonc
dataset.name          : "ImageConditionedSLatPbr"
dataset.args:
  resolution: 1024, image_size: 1024, min_aesthetic_score: 4.5, max_tokens: 32768,
  full_pbr: true,
  attrs: ["base_color","metallic","roughness","alpha"],
  pbr_slat_normalization   : {mean:[32], std:[32]},
  shape_slat_normalization : {mean:[32], std:[32]},
  pretrained_pbr_slat_dec  : "checkpoints/ckpts/tex_dec_next_dc_f16c32_fp16",
  pretrained_shape_slat_dec: "checkpoints/ckpts/shape_dec_next_dc_f16c32_fp16"
trainer.name          : "ImageConditionedSparseFlowMatchingCFGTrainer"
trainer.args:
  max_steps: 300000, batch_size_per_gpu: 2, batch_split: 1, lr: 1e-4,
  ema_rate: [0.9999], mix_precision_mode: "amp", mix_precision_dtype: "bfloat16",
  grad_clip: AdaptiveGradClipper(max_norm=1.0, clip_percentile=95),
  elastic: LinearMemoryController(target_ratio=0.75, max_mem_ratio_start=0.25),
  p_uncond: 0.1, i_log: 50, i_sample: 2000, i_save: 10000
models.denoiser: ElasticSLatFlowModel(resolution 64, in_channels 64, out_channels 32,
                 model_channels 1536, cond_channels 1024, num_blocks 30, num_heads 12, ...)
pretrained.denoiser: "checkpoints/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors"  (2584672728 B, 存在)
image_cond_model: DinoV3FeatureExtractor(model_name "./dinov3", image_size 1024)
lora: rank 8, alpha 8.0, targets ["self_attn.to_qkv","self_attn.to_out",
      "cross_attn.to_q","cross_attn.to_kv","cross_attn.to_out"]  → 150 层
```

**注意 `dataset.name` 是 `ImageConditionedSparseFlowMatchingCFGTrainer` 而非 SS 用的那个**，别照抄 SS 的 config。

### 期望的 roots JSON（来自已存在的 launcher，需改造）

```bash
--data_dir '{"train_data":{
   "base":         "./training_data/multiview_1186",
   "pbr_latent":   "./training_data/multiview_1186/pbr_latents/tex_enc_next_dc_f16c32_fp16_1024",
   "shape_latent": "./training_data/multiview_1186/shape_latents/shape_enc_next_dc_f16c32_fp16_1024",
   "render_cond":  "./training_data/multiview_1186/renders_cond"}}'
```

### 已完成的 SS / shape 训练（真实启动命令）

- `results/pool1302_ss_flow_lora_64_canon_axis10/command.txt`
- `results/pool1302_shape_flow_lora_1024_v2/command.txt`
- 形式：`train.py --config <cfg> --output_dir <out> --ckpt none --num_gpus 1 --data_dir '<json>' --auto_retry 3`

---

# 3. 当前实现状态

## 3.1 已完成且经过验证

| 内容 | 证据 |
|---|---|
| 池：1302 对象，编码三阶段全通过（1302/1302 × encode/decode/ss，0 缺失） | 双方独立审计 |
| `diagnostics/pool_targets_v2/`（54 GB）manifest 与 COMPLETE 绑定一致 | 哈希核对 |
| 划分 v3：train 1146 / holdout 156，可复现（`diagnostics/pool_split_v1/build_split.py`） | 两次运行字节相同 |
| 打包 `training_data/pool1302/`（3.9 GB），结构 + 内容审计 **PROBLEMS: 0** | `DATA_AUDIT_POOL1302_20261016.json` |
| 数据审计 7 项独立脚本（结构 / latent / 条件图重投影 / 视角选择 / 划分泄漏 / 几何链路 / 条件-目标配对） | `diagnostics/pool_package_v1/` |
| 真实前向+反向冒烟（两侧各 6 步，全 finite） | `smoke_forward_backward.py` |
| **SS flow LoRA 训练到 30000 步完成** | 见 §3.1a |
| **shape flow LoRA 训练到 30000 步完成** | 见 §3.1a |
| E1 朝向评测 | §4.1 |
| E2 重建 + E3 Chamfer + E4 目视 | §4.2 |
| 训练代码全面审查（含推翻一个 BLOCKING 级误报） | `TRAINING_CODE_REVIEW_20261016.md` |

### 3.1a 两个 30k 训练的实测状态（本轮核实）

| | SS flow | shape flow |
|---|---|---|
| 输出目录 | `results/pool1302_ss_flow_lora_64_canon_axis10/` | `results/pool1302_shape_flow_lora_1024_v2/` |
| 日志行数 | 30000 | 30000 |
| `complete_step0030000.json` | ✅ | ✅ |
| EMA 权重 | `denoiser_ema0.9999_step0030000.pt` **2603329831 B** | `denoiser_ema0.9999_step0030000.pt` **2603477351 B** |
| marker 间隔 / 个数 | 每 2000 步 / 15 个 | 每 1000 步 / 30 个 |
| 最后一步 loss | 0.01658（bin_3 等） | 0.18014 |
| grad_norm | 0.0201 | 0.0616 |
| 错误扫描（traceback/nan/OOM/cuda） | **0** | **0** |
| ckpt 完成时间 | 2026-10-16 02:16 | 2026-10-16 01:38 |

> **`Training finished.` 只打到 stdout**（启动日志里），`log.txt` 是纯 JSON 记录、共 30000 行、无收尾行。
> **这两个 run 是正常跑完的**，不要因为 grep 不到 `Training finished` 而误判为异常。

### 3.1b 带纹理子集的筛选（本轮完成）

**962 带纹理 / 340 纯几何**，用两条独立路径交叉验证、**0 处分歧**：

1. `records.jsonl` 的 `texture_slots` 字段（**是整数**，不是列表；分布 `{0:343, 1:29, 2:400, 3:545, 8:1}`）
2. **直接解析全部 1302 个 GLB 二进制**（`images[].bufferView` 字节长 + `materials[].pbrMetallicRoughness.baseColorTexture`）

结果：962 个带纹理对象全部 `baseColorTexture=True`；340 个纯几何全部 `images=0 / baseColorTexture=False / imgBytes=0`。
`/tmp/texsplit.json` 存有 `{"textured":[...962...], "geometry_only":[...340...]}`。

### 3.1c 纹理质量扫描（本轮完成，962/962）

`diagnostics/tex_data_v1/TEXTURE_QUALITY_SCAN.json`（244396 B）：

```
objects 962 / scanned 962 / decode_failures []
texture_count 2437 ; sizes {"4096x4096": 2436, "1x1": 1}
uniq  min 1 / p5 2650 / median 32260 / max 227584
std   min 0.0 / p5 45.979 / median 71.441 / max 116.99
near_solid_uniq_lt10 = 1 ; near_constant_std_lt1 = 1
images_per_object {"1": 29, "2": 391, "3": 542}
```

**唯一退化对象**：`Concept_002_manual` —— 3 张图中一张是 1×1 占位图（`uniq=1, std=0.0`），另两张正常 4096×4096。
这正是用户要求排除的那一个。

## 3.2 已实现但尚未充分验证

| 内容 | 缺什么 |
|---|---|
| E1/E2/E3/E4 评估脚本（`diagnostics/eval_pool1302_v1/`） | E1 只跑了 **单 seed(42)** 一次抽样，比率有采样方差；E3 用的是**最近采样点 Chamfer**，不是精确三角面距离（脚本内已声明 `formal_acceptance_eligible: false`） |
| E4 只看了 `e4_worst` 的 **5 张图** | 未覆盖全部 40 个对象，也**未扩展**到 holdout 156 |
| 30k 权重 | **完全没有做过 20k vs 30k 的对比评估**（用户曾说「如果后续发现效果变差我再自行删除」，需对比后才能定） |
| `scripts/prepare_pbr_pipeline.py` | 是为**旧的** `training_data/multiview_1186` 硬编码路径写的；**未针对 pool1302 运行过** |

## 3.3 尚未实现（重要！）

1. **`training_data/pool1302_textured/`（961 对象的 tex 训练集）—— 完全不存在。**
   现状 `training_data/` 只有 `custom_dataset/` 和 `pool1302/`。
2. **961 个对象的 PBR latent —— 完全不存在。**
   全磁盘搜 `tex_enc_next_dc_f16c32_fp16_1024` 目录 = **0 个结果**。
3. **`pbr_dumps/`、`pbr_voxels_1024/`、`dual_grid_1024/<id>.vxz` —— 已被删除。**
4. **Blender 未安装**：`/tmp/blender-4.5.1-linux-x64/blender` **不存在**（Stage A 的前置条件缺失）。
5. **tex flow 的 launcher 未改造**：`scripts/run_tex_flow_lora.sh` 仍指向 `multiview_1186` 与 `--ckpt latest`，
   且无 `multiview_1186` 之外的数据目录；`results/multiview_1186_tex_flow_lora_1024/` 是旧 run。
6. **没有 pool1302 版的 tex config**（只有 `tex_flow_lora_1024_train.json`，无 `_pool1302` 变体）。

## 3.4 当前已知 Bug 与技术限制

| # | 内容 | 状态 |
|---|---|---|
| B1 | `trellis2/trainers/basic.py:806`：`inflat_all`+fp16 的 NaN 防护检查 `model_params`，但优化器用的是 `master_params` 的梯度 | **真实缺陷但当前不可达**——本项目用 `amp`+bf16，两者是同一对象。若改用 `inflat_all` 必须先修 |
| B2 | `inflat_all`+fp16 的溢出恢复可能是死代码 | 同上，不可达 |
| B3 | `update_ema` 无条件执行，即使优化器跳过了某一步 | 危害轻微，46900 行日志中 **0 次**触发 |
| B4 | `trellis2/datasets/structured_latent_svpbr.py:199` 硬编码 `self.skip_snapshot = True` | 原因：`cv2.imread('assets/hdri/forest.exr')` 在 pip 版 OpenCV 5.x 下返回空图并崩溃。**训练不受影响，但可视化快照被永久禁用** |
| B5 | shape 系数据集（含 PBR）实例化**必须有可见 GPU** | import 链拉进 `flex_gemm`，它在 import 期调 `torch.cuda.get_device_name()`；无 GPU 直接 `RuntimeError: No CUDA GPUs are available`。纯 import 检查用 `CUDA_VISIBLE_DEVICES=6` |
| B6 | `voxelize_pbr.py` 回填列名是 `pbr_voxelized_<res>`，而 `encode_pbr_latent.py` 过滤的是 `pbr_voxelized` | **不是 bug**：`pbr_voxelized` 来自 `pbr_voxels_<res>/metadata.csv`（见 `voxelize_pbr.py:179-183`），`encode_pbr_latent.py:91-92` 会把它读进来 |
| B7 | `records.jsonl` 有 **1318** 行而池只用了 **1302** | 13 个 `slots>0` 但不在池内（同模型的不同导出，即此前筛掉的重复/离群对象）。`slots>0 且 sha16∈池 = 0` → **池内无一被误判** |

---

# 4. 已做实验与结论

## 4.1 E1：SS 朝向契约验证（关键结论）

**目的**：SS 层输出是否满足「长度轴在 index 1」。**条件**：holdout 抽样 40 对象，`seed 42`，64 步采样，`ss_eval_canon` 判据。

| 指标 | 原厂基线 `base_n40` | pool1302 微调 EMA `pool1302_ema_n40` |
|---|---|---|
| 长度轴在 index 1 | 33/40 | **40/40** |
| **yaw 90° 错误** | **6/40（15.0%）** | **0/40** |
| 各向同性退化 | 1/40 | 0/40 |
| 偏角中位数 | 1.017° | 1.074° |
| 偏角 p95 | **89.99°** | **1.975°** |
| 偏角最大 | 90.00° | 2.578° |
| verdict | **FAIL** | **PASS** |

**诊断：原厂基线失败不是数据问题。** 6 个 90° 错误案例的偏角 89.94–90.00°、`eigen_ratio` 13–18（形状正常，只是转错轴）。
它们的条件图都是合规侧视图（偏角 0.5–1.9°、剪影宽高比 4.0–6.9），与 33 个成功案例**分布无法区分**。
对象名里直接写着 `FrontSide`/`front_side`。→ 根因是**单张侧视剪影的朝向歧义**（分不清车头朝左还是右）。

**附带发现**：`aef5c0d71a0555c1`（`Concept037_CR200型动车组 FXD1-J0232 昆局_P`）三轴跨度 `[12,64,18]`、`eigen_ratio` 仅 20，
采样后 `[64,64,18]`、`eigr 1.01` —— 近似方正的车辆，长度轴本身不显著，属**数据固有歧义**，会贡献噪声梯度。

## 4.2 E2 / E3 / E4：重建、几何、目视（holdout 40 对象）

**条件**：完整 1024 管线重建，两 arm 同一条件图、同一 `seed 42`、`ss/shape/tex steps=12`
（`tex_slat_sampler_params={'steps':0}` 省时间，几何不受纹理影响）。唯一变量 = 是否加载 LoRA。

### E2 重建

| | base | pool1302 |
|---|---|---|
| 成功/失败 | 40/0 | 40/0 |
| 全有限 | True | True |
| 长度轴在 index 1 | 36/40 | **40/40** |
| 偏角 中位/p95/最大 | 0.97° / **89.99°** / 90.00° | 0.93° / 2.50° / 3.16° |
| **朝向失败数** | **4** | **0** |

### E3 几何（双向 Chamfer vs `data_for_train/<name>/canonical_geometry.npz`）

| 指标 | base | pool1302 |
|---|---|---|
| 对称均值 | 0.029138642298323036 | **0.006934321926247844**（**4.20× 更低**） |
| 对称中位 | 0.009982504113229384 | 0.005761895647655634（1.73× 更低） |
| 逐对象胜负 | 2 胜 | **38 胜（95%）** |

4 个 base 朝向失败对象：`41f090eff10a2a5e`(009_cgt…)、`5f57764f9b92473a`(Concept050 FXD1-J0289 武局)、
`aef5c0d71a0555c1`(Concept037 FXD1-J0232 昆局)、`ee4a54ce6008dcdb`(187_cgt…) —— 这些上 base 均值 **0.18239 vs LoRA 0.00679（27×）**。

**LoRA 略差的仅 2/40**：`d8097f34b8dea20b`(a04addde-CR450AF_09_FrontSide, 0.00940→0.01018)、
`383bda2e20181ac7`(226_cgt-20260819084901-lln5p, 0.02302→0.02939)。

### E4 目视

`diagnostics/eval_pool1302_v1/e4_worst/` 5 张 PNG（每张 8 对象 × 4 行：condition / GT / base / pool1302）+
`E4_INDEX.json`。相机 `horiz=raw idx1(length), vert=raw idx2(up), depth=raw idx0`。
**已亲自目视 `e4_worst_0000.png`**：GT 与 pool1302 剪影基本重合，base 明显不同。

## 4.3 哪些有效 / 哪些无效

**有效**：
- 用**体积编码 + 规范帧（canonical frame）**的 SS latent 管道，配合 24 视角过滤（`min_view_aspect 0.0 / max_view_offaxis 10.0`）
- 20k 步的 LoRA（`r8/a8`，只挂 5 个 attention 目标，lr 1e-4，EMA 0.9999）
- 用 **SS 代理指标**（朝向）先闸门、再做重几何评估
- 用**独立第二实现**复核（GLB 二进制解析 vs `texture_slots`；独立审计脚本 vs 打包脚本）

**无效 / 被推翻的假设（均有证据）**：
- ❌ 「原厂基线在侧视图上朝向基本正确」——实测 15% yaw-90° 错误
- ❌ 子代理的「EMA 缓冲在恢复时被重新初始化」BLOCKING 指控 —— 用 4 项实测推翻（EMA 只含 300 个 LoRA 张量，
  全被覆盖；恢复前后全零比例 1.0→0.0；220 个 dtype 变化键中 **LoRA 键 0 个**；EMA/master 幅度比 0.755→0.7695 连续）
- ❌ 子代理的「`load()` 缺少 `grad_clip.load_state_dict`」—— 该调用在 `basic.py:425-426`
- ❌ 「旧 `_view_offaxis.json` 缓存可用」—— 约 26% 对象把**端视标成了侧视**（view 6/18）；打包时已按规定公式重算全 24 视角
- ❌ 我自己的一次误判：曾以为复核脚本发现「40 个对象 IoU 全为 0」是数据不匹配 —— 真因是复核脚本自己实现了
  「包围盒归一化到 0..63」体素化，而数据管线是**等比例缩放后居中**。**错的是复核脚本，不是数据。**

## 4.4 仍需进一步验证的结论

1. **30k 是否优于 20k** —— 完全没测。loss 不能跨配置比较（SS 30k 末步 0.01658 vs 20k 区间 ~0.024，但 binned loss 口径与数据分布强相关）。
2. **PBR latent 的 coords 是否会与池的 shape latent coords 完全一致** ——
   池的 shape latent 由 `encode_targets_all.py` 生成（不是 `encode_shape_latent.py`），
   而 PBR 走的是另一条链。`torch.equal` 断言是否会通过，**必须实测**（这是 tex 阶段最大的技术风险）。
3. **`full_pbr: true` 是否会把 961 个对象过滤光** —— 见 §6。
4. E4 未覆盖全部对象；E3 的 Chamfer 不是正式验收口径（脚本自述）。

---

# 5. 重要设计决策

## 5.1 已确定（不要轻易推翻）

| 决策 | 理由 |
|---|---|
| 划分必须保持 **69 个 name-identity 组**（168 对象）完整；holdout 同时含带纹理与纯几何对象 | 防止同一模型的多个导出跨 train/holdout 泄漏 |
| 划分规则 = **hash-order 贪心 + 上限**（`cap_total=156 / cap_tex=115 / cap_geo=41`）+ 强制并入最小多节点单元 | 原提案不可复现（无生成脚本、规则描述不足，前缀切法只能得 153/154/157），已重写为 `build_split.py`，两次运行字节相同 |
| 规范帧用 **`latent_frame='canonical'` + `ss_latents_canon/<id>.npz`**，不用逐视角 | 已用旧 run 验证有效；逐视角切法（`latent_frame='view'`）在本包会**静默跳过**（`ss_view_latents_index/` 只是占位枚举目录） |
| 视角选择按**角度**（`max_view_offaxis=10.0`）而不是按剪影宽高比 argmax | 宽高比 argmax 会把 30°/45° 斜侧视留下来（看起来都像长车，目标朝向却差几十度） |
| `ss_swap_yz` / `ss_canonicalize` **必须为 False** | 轴契约：raw 坐标 = (depth, length, up)，长度轴在 index 1 |
| 每个 roots 指向的目录都必须有一份 **`metadata.csv`** | `StandardDatasetBase` 逐目录查找 `os.path.join(r,'metadata.csv')`，找不到就 `FileNotFoundError` |
| `canonical_latent_root` 写在 **config.args** 里，**不随 `--data_dir` 走** | 这是踩过的坑：SS holdout 曾因此静默得到 `0 objects, 0 view pairs`（数据集对缺失规范帧是 `continue` 不报错）。故 train/holdout 各需一份 config |
| PBR 体素必须 **`align_to_dual_grid`** | 见 §2.2 —— `SLatPbr` 的 `torch.equal(coords)` 硬断言 |
| LoRA 用 **零初始化 `lora_up`** + **fp32 适配器** + **防二次注入** | 初始等价于原线性层；AMP/optimizer 引用不被替换 |
| **禁止中途更换数据集** | 旧 run `multiview_1186_ss_flow_lora_64_views` 的 0.079 loss 台阶就是换数据造成的，会被误读为发散 |
| 验收只能靠 **holdout + 下游生成质量**；loss 不可跨数据集比较 | —— |

## 5.2 已讨论但尚未决定

1. tex 训练集放哪儿、目录名（建议 `training_data/pool1302_textured/`）
2. `full_pbr` 取 true 还是 false（关系到是否必须跑 Blender 统计 `num_*_tex`）
3. `pbr_latent_tokens` 是否需要截断（旧数据 max 10392，远低于 32768，估计不需要）
4. 30k 与 20k 的取舍（等对比结果）
5. 是否把 E4 目视扩到 holdout 156

## 5.3 硬约束（不可越过）

- **绝不使用 GPU0–3**（他人 vLLM，每卡 ~134 GB）
- **不要杀** GPU4/5 上的 ComfyUI（pid 1904535）
- **不要修改 `nju/`**
- **不做 git reset / checkout / commit**
- **不要运行协调的在线 Seed3D 服务**
- 除非明确授权，**保留历史产物**
- **没有证据绝不声称训练/质量已获批准**
- 交付物保存在 `/data/lzx/TRELLIS.2/` 根目录下
- **审批提示在本会话被禁用**：不要设置 `sandbox_permissions`

---

# 6. 当前最重要的问题

## 6.1 核心阻塞问题（按严重程度）

### 🔴 P1：PBR latent 的坐标必须与 shape latent 逐个元素相等，但两者的生成链不同

- **契约**：`structured_latent_svpbr.py:275-276` 的 `assert torch.equal(shape_z.coords, pbr_z.coords)`
- **两条链**：
  - shape latent（池内已存在）← `encode_targets_all.py`（**自研驱动**）
  - PBR latent（待做）← `voxelize_pbr.py` → `align_to_dual_grid` → `encode_pbr_latent.py`（**官方链**）
- **已尝试的解决**：读代码确认了官方链的对齐机制是「cKDTree 最近邻把 PBR 体素属性映射到 dual_grid 坐标」。
- **仍然存在的困难**：
  - 池内**没有** `dual_grid_1024/<id>.vxz`（已删），但有等价的 `diagnostics/pool_targets_v2/<name>/dual_grid1024.npz`
    （`coords` int32 0..1023，**1302/1302 覆盖**）。**需要确认这两者的 coords 是否同源同序。**
  - 池对象目录名是**对象名**，而 latent 文件名是 **sha16 id** —— 映射要经 `metadata.csv` 的 `sha256` ↔ `object_id`。
  - 早前审计（`audit_geometry_link.py`）已验证：包内 shape latent coords 集合 == `dual_grid1024.npz` 的 `coords//16` 去重集合（40/40）。
    这**支持**对齐可行，但**不等于**逐元素相等（集合相等 ≠ 顺序/多重度相等）。
- **最值得优先尝试的方案**：写一个**小规模探针**（3–5 个对象）走完整 C 链，然后对每个对象断言
  `np.array_equal(pbr_coords_sorted, shape_coords_sorted)` 以及 `torch.equal` 的严格版本；
  若不等，比较两者差在哪（数量？顺序？偏移？），再决定是否需要重写 `align_to_dual_grid` 以直接消费
  `pool_targets_v2/<name>/dual_grid1024.npz`。**先做 3–5 个对象，不要一上来跑 961 个。**

### 🔴 P2：`full_pbr: true` 依赖三条 metadata 列，而池的 metadata 里没有

- **契约**（`structured_latent_svpbr.py:248-252`）：`full_pbr` 为真时要求
  `num_basecolor_tex > 0` **且** `num_metallic_tex > 0` **且** `num_roughness_tex > 0`，否则该对象被过滤掉。
- **这些列的来源**：`data_toolkit/asset_stats.py:88-108`，逐材质统计 `dump['materials']` 的
  `baseColorTexture` / `metallicTexture` / `roughnessTexture` 是否非 `None` —— **依赖 Stage A 的 Blender dump**。
- **实测证据（旧数据）**：legacy metadata 1182 行中，`num_basecolor_tex>0` 仅 **840** 行，
  三条全部 `>0` 的只有 **810 / 1182**（68.5%）。**说明 `full_pbr:true` 会砍掉约三分之一的物体。**
  而旧 tex run 的 config **确实写着 `full_pbr: True`**，`max_steps: 300000`，且确实跑过。
- **仍然存在的困难**：池的 961 个对象是否满足三条 `>0` 未知；必须跑 Blender dump + asset_stats 才知道。
  若大量对象只有 baseColor 而无 metallic/roughness 贴图（车辆外观常见：金属度/粗糙度常是常量因子而非贴图），
  `full_pbr:true` 可能把 961 砍到几百。
- **最值得优先尝试的方案**：先对 **10–20 个**带纹理对象跑 Stage A + asset_stats，统计三列的通过率，
  据此决定 `full_pbr` 取 true 还是 false。**这个决定必须先做，否则后面编码整批的取舍会返工。**
  注意：新 config 目前是 `full_pbr: true`，如果实测通过率低，应改 config（这是改配置，需用户确认）。

### 🟠 P3：Blender 未安装，Stage A 无法启动

- 实测 `/tmp/blender-4.5.1-linux-x64/blender` **不存在**。
- `data_toolkit/dump_pbr.py` 自带安装逻辑，但会执行
  `sudo apt-get update && sudo apt-get install -y libxrender1 libxi6 libxkbcommon-x11-0 libsm6 libxfixes3 libgl1`
  然后从 `https://ftp.halifax.rwth-aachen.de/blender/release/Blender4.5/blender-4.5.1-linux-x64.tar.xz` 下载。
- **风险**：需要 `sudo`（是否可用未知）、需要外网、`/tmp` 可能被清理（长任务会中断）。
- **建议**：改用 `scripts/prepare_pbr_pipeline.py --stage A`（它同样调用 Blender，但做了 `.tmp` + `os.replace` 原子落盘、
  超时 600 s、失败写 `.err`，并**幂等跳过**已完成对象）。**安装 Blender 这一步必须先与用户确认**
  （涉及 sudo 与联网）。

### 🟠 P4：链路上所有中间产物都已删除

`pbr_dumps/`、`pbr_voxels_1024/`、`dual_grid_1024/`、`pbr_latents/tex_enc_next_dc_f16c32_fp16_1024/` ——
**全部为 0**。所以「只做筛选」实际上**不足以开始 tex 训练**，必须把 A→B→C 整条链重跑。

## 6.2 已经尝试过但无效的解决方法

- 直接用 `cat` 读 `PACKAGE.json` → 输出超限（省略 2047515 字节），改用 `python -c` 定向提取
- 内联跑全部 962 个对象的纹理解码 → 20 分钟超时，改为后台任务
- 本地 `scp`/`ssh` 取远程文件 → 别名不被系统解析，只能用 `ssh_exec` 工具
- 用 `[Convert]::FromBase64String` 手工搬运大文件 → 失败且写出 0 字节，不要再试

---

# 7. 下一步行动（按优先级，可执行粒度）

### 步骤 0（前置确认，必须与用户确认）
- [ ] **0.1** 确认是否允许安装 Blender（涉及 `sudo apt-get` 与联网下载 ~300 MB）
- [ ] **0.2** 确认 tex 训练集目录名与位置（建议 `/data/lzx/TRELLIS.2/training_data/pool1302_textured/`）
- [ ] **0.3** 告知用户：`full_pbr:true` 在旧数据上只通过 68.5%，可能需改为 `false`（改 config 需批准）

### 步骤 1：建立 961 对象的 tex 训练集（用户指令第 1 条）
- [ ] **1.1** 读 `records.jsonl` + `diagnostics/tex_data_v1/TEXTURE_QUALITY_SCAN.json`，
      取 `texture_slots>0` 且 `object != "Concept_002_manual"` 的 **961** 个对象名
- [ ] **1.2** 经 `training_data/pool1302/train/metadata.csv` + `holdout/metadata.csv` 把对象名映射到 `sha256`(id)
- [ ] **1.3** 每个 id 复制：`renders_cond_t/<id>/`（24 PNG + transforms.json + `_view_offaxis.json` + `_view_aspect.json`）、
      `shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz`、`ss_latents_canon/<id>.npz`、
      `ss_view_latents_index/<id>/`
- [ ] **1.4** 写 `metadata.csv`，**必须含 tex flow 需要的列**（照 `SLatPbr` 的读者逐列核对）：
      `sha256`（**索引列，`Encoder` 会 `set_index('sha256')`**）、`aesthetic_score`（≥4.5）、
      `shape_latent_encoded`(True)、`shape_latent_tokens`、`pbr_latent_encoded`、`pbr_latent_tokens`、
      `num_basecolor_tex`、`num_metallic_tex`、`num_roughness_tex`
      （**注意 `SLatPbr.__init__:212` 会 `self.metadata.loc[sha256,'pbr_latent_tokens']`，该列必须存在**）
- [ ] **1.5** 每个 roots 子目录都放一份 `metadata.csv`
- [ ] **1.6** 独立审计（**不要复用建集脚本的函数**）：id 集合相等、每对象文件齐全、npz 形状/dtype、
      `torch.equal` 逐对象检查 shape coords、跨 split 泄漏、抽样重投影

### 步骤 2：小规模可行性探针（**关键，先小后大**）
- [ ] **2.1** 选 10–20 个带纹理对象（建议覆盖 1 贴图 / 2 贴图 / 3 贴图各若干）
- [ ] **2.2** 跑 Stage A（Blender dump）→ 记录成功率与耗时
- [ ] **2.3** 跑 `asset_stats` 统计 → **得出 `num_basecolor_tex/num_metallic_tex/num_roughness_tex` 的通过率** → 定 `full_pbr`
- [ ] **2.4** 跑 Stage B（体素化 + `align_to_dual_grid`），**并把对齐目标改为池的 `dual_grid1024.npz`**
- [ ] **2.5** 跑 Stage C（`encode_pbr_latent.py`，GPU6/7）
- [ ] **2.6** **断言** `np.array_equal(pbr_coords, shape_coords)` 逐对象；不等则诊断差异并修 `align_to_dual_grid`
- [ ] **2.7** 用 `train.py --tryrun` 实例化 `ImageConditionedSLatPbr`，确认
      `With PBR latent / With shape latent / Aesthetic / Num tokens / Full PBR` 五级计数符合预期（照 SS/shape 的 dry-run 做法）

### 步骤 3：全量编码（用户指令第 2 条）
- [ ] **3.1** Stage A：961 个对象，`workers 8`（Blender 是 CPU 密集，注意 192 核/2 TB RAM 足够）
- [ ] **3.2** Stage B：`workers 16`
- [ ] **3.3** Stage C：GPU6 或 7，串行 GPU 编码
- [ ] **3.4** 全套哈希复核 + 写交付文档

### 步骤 4：tex flow 训练准备（**需用户另行批准才可启动**）
- [ ] **4.1** 写 `configs/gen/tex_flow_lora_1024_pool1302.json`（改 `max_steps`、`pbr_latent`/`shape_latent` 路径）
- [ ] **4.2** 写 `scripts/run_tex_flow_lora_pool1302.sh`（`--ckpt none`，全新 output_dir，GPU6/7）
- [ ] **4.3** 复现 §2.4 的 dry-run 检查后才启动

### 步骤 5（并行、独立）：20k vs 30k 对比评估
- [ ] **5.1** 注意：**当前有一个三臂对比推理任务正在 GPU6 上跑**（pid 3729571，
      `diagnostics/infer_001_three_arms_v1/infer_001_three_arms.py --out results_infer/001_three_arms_v1 --gpu 6`，
      三臂 = `arm20_30`(SS20+shape20) / `arm30_20`(SS30+shape20) / `arm30_30`(SS30+shape30)）。
      先确认它的结果，**不要重复启动**。
- [ ] **5.2** 按 §4.2 的同口径（同图、同 seed、同步数）扩到多于 1 个对象

---

# 8. 新会话注意事项

## 8.1 必须首先检查的代码与文件

1. **`trellis2/datasets/structured_latent_svpbr.py`** —— tex 数据集的唯一权威契约（过滤列、断言、`get_instance` 读哪些键）
2. **`scripts/prepare_pbr_pipeline.py`** —— 现成的 A/B/C/D 驱动，含 `align_to_dual_grid` 与 `fix_dump`；**要改成 pool1302 路径**
3. **`data_toolkit/encode_pbr_latent.py`** —— Stage C 本体（`--root` / `--pbr_voxel_root` / `--pbr_latent_root` / `--instances`）
4. **`configs/gen/tex_flow_lora_1024_train.json`** —— 当前 tex 配置（含 `full_pbr: true` 与 `in_channels: 64`）
5. `training_data/pool1302/{train,holdout}/metadata.csv` —— id ↔ 对象名的唯一映射来源
6. `diagnostics/pool_targets_v2/<name>/dual_grid1024.npz` —— 坐标对齐的锚点（1302/1302 覆盖）
7. `PENDING_TEXTURE_WORK.md` —— 前一轮记录的 4 个未决问题
8. `TRAINING_CODE_REVIEW_20261016.md` —— 训练代码审查结论
9. `EVAL_E2E3E4_POOL1302_20261016.md` / `DATA_AUDIT_POOL1302_20261016.md` —— 已有评估与审计结论

## 8.2 不能直接相信、必须重新核验的结论

| 结论 | 为什么需核验 |
|---|---|
| `full_pbr:true` 能通过 | 旧数据只 810/1182（68.5%）；池的数据**从未测过** |
| PBR coords 会等于 shape coords | 两条链不同，断言从未在池数据上跑过。**必须实测 `torch.equal`** |
| 961 个对象都能编出合法 latent | 从未跑过 |
| 「原厂 tex flow 权重在某配置下有效」 | 旧 run `multiview_1186_tex_flow_lora_1024` 无 `complete_step*.json`，只有 `misc_step0060000…0130000.pt`，**没有原子提交的 checkpoint**，其质量未经验证 |
| 30k 优于 20k | 完全未对比 |
| E3 的 4.20× 改善可作验收 | Chamfer 用最近采样点、非精确三角面距离，脚本自述 `formal_acceptance_eligible: false` |
| 用户曾批准的事项 | 只批准：**(1) 建 tex 训练集（961）(2) 纹理 latent 编码**。**tex 训练未获授权** |

## 8.3 有风险、未经确认不能执行的操作

- 🔴 **启动任何长跑 GPU 训练**（tex flow 训练**未获授权**）
- 🔴 **安装 Blender / 执行 `sudo apt-get`**（需用户确认）
- 🔴 **修改 `configs/gen/tex_flow_lora_1024_train.json`**（尤其 `full_pbr`、`max_steps`）—— 改配置需批准
- 🔴 **删除或移动 `data_for_train/`、`diagnostics/pool_targets_v2/`、`training_data/pool1302/`、`results/` 下任何内容**
- 🟠 使用 GPU0–3；杀 ComfyUI(1904535)
- 🟠 触碰正在运行的 pid 3729571（三臂推理）—— **不要 kill，先看结果**
- 🟠 修改 `nju/`；git reset/checkout/commit
- 🟠 在 `results/` 下复用已存在的 output_dir（`--ckpt none` 会因 `_has_history` 直接报错，这是**设计如此**的保护）

## 8.4 环境操作要点

- 远程执行一律用 `ssh_exec`（别名 `test`）；相对路径不要依赖 `cd` 的副作用
- 后台长任务：**先单独 `mkdir -p`**，再 `setsid nohup <cmd> > <log> 2>&1 < /dev/null & disown`
  （踩过：`mkdir && nohup ... &` 链式写法会因目录未建而失败）
- `ssh_exec` 对后台命令报的客户端超时**是假象**，远程照常继续
- 纯 import 级检查（如 shape/PBR 数据集实例化）需要 `CUDA_VISIBLE_DEVICES=6`
- 读大 JSON 用 `python -c` 定向提取，不要 `cat`

---

# 9. 交接信息的可信度

**依据等级定义**
- **【代码已核】** = 本轮亲自读过源文件该行
- **【实验已跑】** = 本轮或本项目内实际执行并留下产物
- **【日志可证】** = 训练/推理日志中有对应行
- **【推断】** = 由已核事实推出，未直接验证
- **【未验证】** = 仅来自此前讨论或假设

| # | 结论 | 等级 |
|---|---|---|
| 1 | `SLatPbr` 断言 `torch.equal(shape_z.coords, pbr_z.coords)`；`full_pbr` 需三条 `num_*_tex>0`；`__init__` 读 `pbr_latent_tokens`；`filter_metadata` 五级过滤 | **【代码已核】** `structured_latent_svpbr.py:212,237-253,275-276` |
| 2 | `get_instance` 读 `root['pbr_latent']/<id>.npz` 的 `coords`/`feats`，与 `root['shape_latent']/<id>.npz` | **【代码已核】** 同上 `:255-282` |
| 3 | shape 编码器 = `FlexiDualGridVaeEncoder`；tex 编码器 = `SparseUnetVaeEncoder(in_channels:6)` | **【实验已跑】** `diff` 两个 json，本轮 |
| 4 | 两个编码器权重各 708797208 B（同大小但不同架构） | **【实验已跑】** `ls -la`，本轮 |
| 5 | `encode_pbr_latent.py`：6 通道 `cat([base_color,metallic,roughness,alpha])/255*2-1`，`latent_name = f'{enc_name}_{res}'`，落 `{coords:uint8, feats:f32}` | **【代码已核】** `data_toolkit/encode_pbr_latent.py:70-73,140-146,185-188` |
| 6 | `voxelize_pbr.py` 用 `grid_size=1024, aabb=[[-0.5]*3,[0.5]*3]`；列名 `pbr_voxelized_<res>` 经 `pbr_voxels_<res>/metadata.csv` 变成 `pbr_voxelized` | **【代码已核】** `voxelize_pbr.py:88,142,179-183` + `encode_pbr_latent.py:91-92` |
| 7 | `align_to_dual_grid` 用 `cKDTree` 最近邻把 pbr 属性映射到 `dual_grid_1024/<id>.vxz` 坐标；无 dual grid 则退回原坐标 | **【代码已核】** `scripts/prepare_pbr_pipeline.py:116-131` |
| 8 | `num_*_tex` 由 `asset_stats.py` 从 pbr dump 的 `materials[].*Texture is not None` 统计 | **【代码已核】** `data_toolkit/asset_stats.py:88-108` |
| 9 | 旧 metadata `num_basecolor_tex>0` 840/1182；三条全 `>0` **810/1182**；`pbr_latent_encoded` 全 True；`pbr_latent_tokens` min/med/max = 1435/2426/10392 | **【实验已跑】** pandas 统计，本轮 |
| 10 | 旧 tex config 实测 `full_pbr: True`、`min_aesthetic 4.5`、`max_tokens 32768`、`attrs [base_color,metallic,roughness,alpha]`、`max_steps 300000` | **【实验已跑】** 读 `results/multiview_1186_tex_flow_lora_1024/config.json`，本轮 |
| 11 | `pbr_dumps/`、`pbr_voxels_*`、`dual_grid_1024/`、`pbr_latents/tex_enc_..._1024/` 全部不存在 | **【实验已跑】** `ls`/`find`，本轮 |
| 12 | Blender 未安装 | **【实验已跑】** `ls /tmp/blender-4.5.1-linux-x64/blender` 不存在，本轮 |
| 13 | 池内 `dual_grid1024.npz` 覆盖 **1302/1302** | **【实验已跑】** `ls | wc -l`，本轮 |
| 14 | 962 带纹理 / 340 纯几何，两条独立路径 0 分歧 | **【实验已跑】** `records.jsonl` + 全量 GLB 二进制解析，前一轮+本轮 |
| 15 | 纹理扫描 962/962，唯一退化 = `Concept_002_manual`（一张 1×1） | **【实验已跑】** `TEXTURE_QUALITY_SCAN.json`，本轮 |
| 16 | SS/shape 30k 均完成（见 §3.1a 表） | **【实验已跑】+【日志可证】** 本轮统计 |
| 17 | `Training finished.` 只进 stdout，`log.txt` 是 30000 行纯 JSON | **【实验已跑】** 本轮 |
| 18 | E1 base 6/40 yaw-90° 错误、LoRA 0/40 | **【实验已跑】** `diagnostics/eval_pool1302_v1/*/metrics.json` |
| 19 | E2 base 4 个朝向失败、LoRA 0；E3 对称 Chamfer 4.20× 改善、38/40 胜 | **【实验已跑】** `EVAL_E2E3E4_POOL1302_20261016.json` |
| 20 | 训练代码无阻塞问题；EMA 恢复指控被推翻（4 项实证） | **【实验已跑】** `TRAINING_CODE_REVIEW_20261016.md` |
| 21 | `structured_latent_svpbr.py:199` 硬编码 `skip_snapshot=True`（EXR/cv2 原因） | **【代码已核】** 本轮 |
| 22 | `git status` 大量文件 M（`train.py` 139 行改动等）；HEAD `75fbf01`；未提交 | **【实验已跑】** 本轮 |
| 23 | 当前 GPU6 有三臂对比推理在跑（pid 3729571，16 分钟） | **【实验已跑】** `nvidia-smi`/`ps`，本轮 |
| 24 | PBR coords 将等于池 shape coords | **【推断】** 基于「集合相等」的旧审计 + 官方对齐机制；**逐元素相等未验证** |
| 25 | 961 个对象都能编出合法 latent | **【未验证】** —— |
| 26 | 旧 tex run `multiview_1186_tex_flow_lora_1024` 的质量 | **【未验证】** 只有 `misc_*`，无原子 marker |
| 27 | 30k 优于 20k | **【未验证】** 未对比 |
| 28 | 用户在更早轮次对 SS/shape 阶段的多项批准 | **【日志可证】** 由 `SPLIT_PROPOSAL`、`TRAINING_PLAN`、`RUN_RECORD.json` 等产物间接佐证 |

---

# 10. 新会话启动摘要（精简版）

**一句话**：SS + shape flow LoRA 各 30k 已完成并验收（原厂基线 15% 朝向错误 → LoRA 0%，
Chamfer 改善 4.20×）；现在要做 **tex flow**，但用户**只批准了「建 961 对象训练集 + 纹理 latent 编码」，没批准训练**。

**远程**：`192.168.65.39`，SSH 别名 `test`，项目根 `/data/lzx/TRELLIS.2`，
python `/home/test/miniconda3/envs/trellis2/bin/python`。磁盘剩 2.3T。**GPU 只能用 6/7。**

**已有资产（可直接用）**
- `training_data/pool1302/`：train 1146 / holdout 156；含 `metadata.csv`、`renders_cond_t/`、
  `shape_latents/..._1024/<id>.npz`、`ss_latents_canon/<id>.npz`
- `diagnostics/pool_targets_v2/<name>/`：1302 对象的 `dual_grid1024.npz`（坐标对齐锚点）
- `records.jsonl`（1318 行，`texture_slots` 整数）+ `diagnostics/tex_data_v1/TEXTURE_QUALITY_SCAN.json`
- 两个 30k EMA 权重：`results/pool1302_*/ckpts/denoiser_ema0.9999_step0030000.pt`

**要做的事（按序）**
1. 建 `training_data/pool1302_textured/`：961 对象（962 减去 `Concept_002_manual`）+ `metadata.csv`
2. 跑 PBR 链：**Blender dump（未装！）→ asset_stats → voxelize+对齐到池 dual_grid → tex_enc 编码**
3. 训练 tex flow LoRA（**需另行批准**）

**三个必须先解决的风险**
1. 🔴 `SLatPbr` 断言 **PBR 与 shape 的 coords 必须逐个元素相等**，但两者生成链不同 → **先拿 3–5 个对象做探针验证**
2. 🔴 `full_pbr: true` 要求 `num_basecolor_tex/num_metallic_tex/num_roughness_tex` 三条都 `>0`；
   旧数据只有 **810/1182（68.5%）** 通过 → **先测 10–20 个对象定 `full_pbr` 取值**
3. 🟠 **Blender 未安装**，装它要 `sudo apt-get` + 联网 → **先问用户**

**绝对不要做**：启动 tex 训练、动 GPU0–3、杀 ComfyUI(1904535)、杀 pid 3729571（正在跑的三臂对比）、
git commit/reset、删除已有数据、改 config 而不请示。

**第一件事**：读 `trellis2/datasets/structured_latent_svpbr.py` 与 `scripts/prepare_pbr_pipeline.py`，
然后与用户确认 §7 步骤 0 的三项前置。

---

# 11. 文档保存位置

| 用途 | 路径 |
|---|---|
| **完整交接文档（远程，主副本）** | `/data/lzx/TRELLIS.2/TEXFLOW_HANDOFF_20261016.md` |
| 完整交接文档（本地） | `C:\Users\labai\TexFlow_Handoff_20261016.md` |
| 建议新会话首读 | `trellis2/datasets/structured_latent_svpbr.py`、`scripts/prepare_pbr_pipeline.py`、`PENDING_TEXTURE_WORK.md`、`TRAINING_CODE_REVIEW_20261016.md` |
| 相关既有交付物 | `/data/lzx/TRELLIS.2/{PACKAGING_RESULT_20261016.md, DATA_AUDIT_POOL1302_20261016.md, TRAINING_PLAN_POOL1302_20261016.md, EVAL_E2E3E4_POOL1302_20261016.md, PENDING_TEXTURE_WORK.md, TRAINING_CODE_REVIEW_20261016.md, SPLIT_PROPOSAL_20261015.json}` |

生成者：前一轮 AI 会话。本文件所有 `[代码已核]` / `[实验已跑]` 条目均在本轮亲自核实；
`[推断]` / `[未验证]` 条目**必须在新会话重新验证**后才能依赖。