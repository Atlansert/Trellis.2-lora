# TRELLIS.2 中国铁路动车组 LoRA 微调 — 项目交接文档

- 文档生成时间：2026-10-16（UTC+8 下午）
- 生成者：本轮 AI 编程会话（已参与：数据筛选/编码/打包/划分/SS 与 shape flow 训练 20k→30k/本轮全部评估）
- 适用对象：**没有参与此前对话的新 AI 会话**
- 主副本（远程）：`/data/lzx/TRELLIS.2/PROJECT_HANDOVER_20261016.md`
- 本地副本：`C:\Users\labai\PROJECT_HANDOVER_20261016.md`
- 关联文档：`/data/lzx/TRELLIS.2/TEXFLOW_HANDOFF_20261016.md`（**tex flow 工作流的专项交接，47.8 KB，本文件不重复其细节，只指路**）

**标注约定（§9 是汇总表，正文里也用同一套标记）**

| 标记 | 含义 |
|---|---|
| `[代码已核]` | 本轮亲自读过源码/配置/仓库原文并核对 |
| `[实验已跑]` | 本轮亲自跑过实验/脚本并看过输出 |
| `[日志可证]` | 训练日志、run 记录、文件哈希等可复现实证据 |
| `[推断]` | 由证据推理得出，但未直接验证 |
| `[未验证]` | 方案已写/已讨论，但从未执行或验证 |
| `[仅讨论]` | 只在前序对话中出现过，无代码无证据 |

⚠️ **本文件严禁把 `[未验证]`/`[仅讨论]` 的内容当作已实现功能。** 尤其：**tex (PBR) 整条链路目前完全未实现，其全部中间产物已被删除。**

---

# 1. 项目目标

## 1.1 最终要解决的问题
对 Microsoft 开源项目 **TRELLIS.2**（单图 → 3D 资产）做**中国铁路动车组领域**的 LoRA 微调。

要解决的具体缺陷：**原厂（预训练）权重在「侧视剪影」输入下存在朝向歧义** —— 单张侧视图分不清车头朝左还是朝右，导致生成结果绕竖直轴转 90°。`[实验已跑]`（本轮 E1/E2/E3 三次独立实验均复现）

## 1.2 输入 / 输出 / 评价标准
- **输入**：单张 512×512 RGBA 条件图。本项目的数据池里每个对象有 24 张候选（`000_cam_000.png` … `023_cam_345.png`），实际使用的那张由打包时的视角选择决定（绝大多数是 `000_cam_000.png`，少数为 `012_cam_180.png`）。`[代码已核]`
- **输出**：带纹理 GLB（正式模式经 `o_voxel.postprocess.to_glb(..., decimation_target=1000000, texture_size=4096, remesh=True, remesh_band=1)`）；几何诊断模式可只出 `.ply`。`[代码已核]`
- **核心评价标准（三条，按重要性）**：
  1. **朝向契约**：生成几何的**长度轴必须落在 raw 坐标的 index 1**（raw = `(depth, length, up)`）。`[代码已核]`
  2. **双向 Chamfer 距离**：三角形面积加权表面采样（`seed=4242`，`n=20000`），`cKDTree` 双向最近点。**明确不做 ICP / 旋转 / 缩放 / 镜像 / 重定心对齐。**`[代码已核]`
  3. **固定相机目视**：`evaluate_fixed_frame.py` 的三态结论（`pass`/`fail`/`unverified`），**不允许靠"看起来不错"把 `unverified` 升级为 `pass`**。`[代码已核]`

## 1.3 当前阶段的主要目标
- **SS flow 与 shape flow 的 LoRA 微调已完成并验收**（20k 与 30k 两档权重已存在）。`[实验已跑]`
- **下一阶段是 tex flow**：但**用户只批准了「建 961 对象训练集 + 纹理 latent 编码」，没有批准训练 tex flow**。`[日志可证]`（见 `TEXFLOW_HANDOFF_20261016.md` §10）
- 遗留的评测扩展（臂网格对比、30k vs 20k 取舍）已部分执行、部分中止，详见 §3 与 §6。

---

# 2. 当前技术架构

## 2.1 核心处理流程
```
输入图（512×512 RGBA）
  → SS flow（稀疏结构 flow，1.3B DiT，LoRA）
  → SS 解码器（ss_dec_conv3d_16l8_fp16 → 64³ 支撑）
  → shape flow（SLat flow，1024，1.3B DiT，LoRA）
  → shape 解码器（shape_dec_next_dc_f16c32_fp16）
  → tex flow（PBR/SLat-PBR flow，LoRA）        ← 本会话未涉及，且尚未实现
  → tex 解码器（tex_dec_next_dc_f16c32_fp16）
  → 带纹理 GLB
```
三个 flow 阶段彼此独立训练、各自挂 LoRA。**朝向由 SS 阶段决定**，因此 SS 的评测必须先于 shape。`[代码已核]`

## 2.2 三条数据流 —— 千万不要混淆

### A. 池（数据源，已冻结）
`/data/lzx/TRELLIS.2/data_for_train/<对象名>/`，**共 1302 个对象**（77 GB），每个对象 27 个文件：
- 24 张 `NNN_cam_XXX.png`（`000_cam_000.png` … `023_cam_345.png`，512×512 RGBA 带 alpha）
- `transforms.json`（schema `trellis.rerender-transforms.v1`；含 24 帧的 `transform_matrix`、`camera_right_world`、`camera_up_world`、`intrinsic_K_cv`（f=955.405，主点 256,256）、32 个投影审计点、`alpha{...}`、`png_sha256`）
- `mesh_textured_pbr.glb`（**少数对象文件名不同**，如 `C300BF-K-0001-01_P/C300BF-K-0001-01_P.glb`）
- `canonical_geometry.npz`（keys `vertices` / `faces`，几何真值，Chamfer 的参考）

关键约定：
- **id 规则**：`<id> = sha256(池内 glb)[:16]`（与 `manifest.json.mesh_sha256[:16]` 一致，也与 `data_toolkit/custom_prepare_data.py::sha256_file` 的 `hexdigest()[:16]` 一致）。`[代码已核]` `[实验已跑]`
- **池的对象目录名是「对象名」不是 id**；**打包产物 `training_data/pool1302/.../renders_cond_t/` 下的目录名才是 id**。两者方向相反，极易搞错。`[实验已跑]`
- 池全部 1302 个对象的 24 帧 `is_real` 全为 `true`（统计结果 `{24: 1302}`），故 shape 配方的 `real_view_prob=0.75` 在本池等价于均匀采样。`[实验已跑]`
- 世界坐标 `world_space`：`canonical raw: depth +X, length +Y, up +Z (same for all 24 cameras)`；相机半径 2.2，view 0 在 +X。`[代码已核]`

### B. SS / shape 路径（已完成，可直接用）
```
data_for_train/<name>/{24 PNG, transforms.json, glb, canonical_geometry.npz}
  │
  ├─► [编码驱动] diagnostics/rerender_transforms_v1/encode_targets_all.py
  │     stages = validate | encode | decode | ss      （⚠️ 没有纹理阶段）
  │     → diagnostics/pool_targets_v2/<对象名>/        （54 GB，权威目标集）
  │         dual_grid1024.npz   {coords int32 0..1023, vertices uint8 0..255, intersected bool}
  │         shape_mean.npz      {coords uint8 (N,3) 0..63, feats (N,32) f32, mean}
  │         ss_mean.npz         {mean (8,16,16,16) f32}
  │         ss_support64.npz / decoded_ss_support64.npz {coords int32}
  │         decoded_shape_geometry.npz {vertices f32, faces int32} + .ply
  │         encode_COMPLETE.json / decode_COMPLETE.json / ss_COMPLETE.json
  │
  └─► [打包] diagnostics/pool_package_v1/build_pool1302.py
        → training_data/pool1302/{train,holdout}/
            metadata.csv
            renders_cond_t/<id>/     24 PNG + transforms.json + _view_offaxis.json + _view_aspect.json
            ss_latents_canon/<id>.npz                        ← 从池 ss_mean.npz 拷贝（键 'mean'）
            shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz
            ss_view_latents_index/<id>/INDEX.json             ← 仅占位枚举目录
```

### C. tex (PBR) 路径（**必须从头新建，全部中间产物已删除**）
官方工具链在 `data_toolkit/`，自包含驱动 `scripts/prepare_pbr_pipeline.py`：
```
data_for_train/<name>/mesh_textured_pbr.glb
  ├─ A)  data_toolkit/dump_pbr.py（Blender 无头，每资产一个进程）
  │       → pbr_dumps/<id>.pickle  {objects:[{vertices,faces,normals,uvs,mat_ids}], materials:[...]}
  ├─ A2) data_toolkit/asset_stats.py → num_basecolor_tex / num_metallic_tex / num_roughness_tex
  ├─ B)  data_toolkit/voxelize_pbr.py / prepare_pbr_pipeline.py::vox_one
  │       o_voxel.convert.blender_dump_to_volumetric_attr(dump, grid_size=1024,
  │           aabb=[[-0.5]*3,[0.5]*3], mip_level_offset=0)
  │       → pbr_voxels_1024/<id>.vxz {base_color(3), metallic(1), roughness(1), alpha(1)}
  │       ⚠️ 必须再 align_to_dual_grid()：用 cKDTree 最近邻把 pbr 体素属性映射到 dual_grid 坐标
  └─ C)  data_toolkit/encode_pbr_latent.py（GPU）
          feats = cat([base_color,metallic,roughness,alpha])/255*2-1     # 6 通道 → [-1,1]
          → pbr_latents/tex_enc_next_dc_f16c32_fp16_1024/<id>.npz
               {coords uint8 (N,3), feats f32 (N,32)}
```
**为什么 `align_to_dual_grid` 是硬性要求（本项目最核心的隐藏契约）**：`trellis2/datasets/structured_latent_svpbr.py:275-276` 有硬断言
```python
assert torch.equal(shape_z.coords, pbr_z.coords), \
    f"Shape latent and PBR latent have different coordinates: ..."
```
即 **PBR latent 与 shape latent 的体素坐标必须逐个元素完全一致**。而两个编码器架构不同：

| 编码器 | `name` | 关键参数 | 权重字节数 |
|---|---|---|---|
| `shape_enc_next_dc_f16c32_fp16` | `FlexiDualGridVaeEncoder` | 无 `in_channels` | 708797208 |
| `tex_enc_next_dc_f16c32_fp16` | `SparseUnetVaeEncoder` | `in_channels: 6` | 708797208 |

字节数巧合相同，**但架构与类名不同，不可互换**。`[代码已核]`

## 2.3 重要代码文件及职责（真实路径）
| 路径 | 职责 |
|---|---|
| `train.py`（205 行，sha256 `8a0655cbacdce891af1b777bda42c07c5fe2699f1b324ac7d789f5adab703172`） | 训练入口：解析 config → `find_ckpt` → `preserve_launch_records` → `run_attempts`；LoRA 注入；`--tryrun` |
| `trellis2/trainers/basic.py`（1023 行，sha256 `2bbd690128bde84102332db1575fcabbb67dd27a97d53b85349e3b7958a10d2e`） | 训练主循环、EMA、保存/加载、断点续训 |
| `trellis2/trainers/flow_matching/flow_matching.py`（393 行，sha256 `5c28f276ca3ae16af3dcb3740b6fd95eebfd589fe7ec1f2380956b9a4f42f920`） | 流匹配：`diffuse`/`get_v`/`sample_t`/`training_losses`（时间输入 ×1000） |
| `trellis2/utils/train_launch_contract.py`（196 行，sha256 `482c8b5f1759f20258b5dcfda524fdd7b47530f6ceb4160a1855523ad810f9b3`） | 启动安全契约：`resolve_checkpoint`、`run_attempts`、`load_pretrained_checked` |
| `trellis2/utils/checkpoint_contract.py`（259 行，sha256 `39ef11cb99689f86bfa1d99f343e306c2c9c69b6086cf2eebba31b9ac23fae38`） | 原子检查点组：`atomic_save_group`、`validate_checkpoint`、`cast_model_preserving_lora_and_complex` |
| `trellis2/modules/lora.py`（85 行，sha256 `abc1789b5315c1b1b1b700222c1c4106813448ec8bbcce45e56fde700cb4f6e4`） | `LoRALinear`、`apply_lora_to_linear_layers` |
| `trellis2/datasets/sparse_structure_latent_views.py`（248 行） | **SS 实际数据集** `ImageConditionedSparseStructureLatentViews` |
| `trellis2/datasets/structured_latent_shape.py` / `structured_latent.py` | shape 数据集 `ImageConditionedSLatShape` / `SLatShape` |
| `trellis2/datasets/components.py`（250 行） | `StandardDatasetBase` / `ImageConditionedMixin`：**每个 roots 目录都必须有 `metadata.csv`** |
| `trellis2/datasets/structured_latent_svpbr.py` | tex 数据集 `SLatPbr`：**含 coords 逐元素相等硬断言（:275-276）** |
| `trellis2/pipelines/trellis2_image_to_3d.py` | `Trellis2ImageTo3DPipeline`（`:590` `run(...)`）；模型键 `sparse_structure_flow_model`/`sparse_structure_decoder`/`shape_slat_decoder`/`tex_slat_decoder`/`shape_slat_flow_model_512|1024`/`tex_slat_flow_model_512|1024` |
| `scripts/infer_finetuned.py` | 推理入口（`--input_dir/--image`、`--output`、`--sparse_structure_lora`、`--flow_1024_lora`、`--tex_flow_lora`、`--geometry_only`、`--seed 42`） |
| `scripts/utils/inference_contract.py` | `glb_coordinates(vertices)`（`:68`，raw→GLB 纯旋转 det=+1）、`TARGETS`（`:14`） |
| `scripts/utils/ss_eval_canon.py` | SS 层朝向评测（多种子，秒级） |
| `scripts/utils/evaluate_fixed_frame.py` | 固定世界帧 CPU 诊断：`mesh_metrics(mesh, reference_angle=10)` |
| `diagnostics/rerender_transforms_v1/encode_targets_all.py`（383 行，sha256 `e44888a6cc29e1f3…`） | 编码驱动（validate/encode/decode/ss） |
| `diagnostics/data_rebuild_batch_v1/encoding_prepare/batch_encoding_contract.py` | 分阶段提交契约（`stage_done`/`stage_commit`/`fresh_or_resume`） |
| `diagnostics/pool_package_v1/build_pool1302.py`（sha256 `9a009f8da37ddce7…`） | 打包：`caches`/`select`/`emit`/`verify` |
| `diagnostics/pool_package_v1/audit_pool1302.py` 等 | 独立对抗式审计脚本（见 §4.2） |

## 2.4 当前实际使用的配置与运行方式
**环境**
- 远程主机 `192.168.65.39`，**SSH 别名 `test`**（用 `ssh_exec` 工具，别名只在该工具里有效；本机 PowerShell 的 `ssh`/`scp` 不认这个别名）
- 项目根 `/data/lzx/TRELLIS.2`（`/data/TRELLIS.2` 为同一位置的另一路径）
- python `/home/test/miniconda3/envs/trellis2/bin/python` = **3.10.20 / torch 2.11.0+cu128 / cuda 12.8** `[实验已跑]`
- 交付物一律写 `/data/lzx/TRELLIS.2/` 根目录（用户明确要求）

**训练配置（已跑通的两条）**
| 用途 | 配置路径 | 关键参数 |
|---|---|---|
| SS 20k | `configs/gen/ss_flow_lora_64_canon_axis10_pool1302.json`（sha256 `2a49ff847b7ee379…`） | `max_steps 20000, batch_size_per_gpu 4, batch_split 2, lr 1e-4, ema [0.9999], i_save 2000, i_log 100`；dataset args `num_views 24, image_size 512, latent_frame 'canonical', min_view_aspect 0.0, max_view_offaxis 10.0, canonical_latent_root './training_data/pool1302/train/ss_latents_canon'` |
| SS holdout | `configs/gen/ss_flow_lora_64_canon_axis10_pool1302_holdout.json`（sha256 `2b50829723ca6457…`） | 同上，`canonical_latent_root` 指向 `holdout` |
| SS 30k | `configs/gen/ss_flow_lora_64_canon_axis10_pool1302_30k.json`（sha256 `762de171152ab2bf…`） | 与 20k **只差 `max_steps: 30000`** |
| shape 20k | `configs/gen/shape_flow_lora_1024_v2_pool1302.json`（sha256 `50de6795ae9cca4a…`） | `max_steps 20000`（用户批准从 200000 改小）、`batch_size_per_gpu 2, batch_split 1, lr 1e-4, ema [0.9999], i_save 1000`；args `resolution 1024, image_size 1024, real_view_prob 0.75, min_aesthetic_score 4.5, max_tokens 32768, normalization{mean/std 各 32 个数}` |
| shape 30k | `configs/gen/shape_flow_lora_1024_v2_pool1302_30k.json`（sha256 `ae963c89f8528520…`） | 与 20k **只差 `max_steps: 30000`** |

**Launcher（`bash -n` 通过）**
- `scripts/run_ss_lora_pool1302_canon_axis10.sh`（sha256 `ee0a0183ab090fb2…`，默认 GPU6，`--ckpt none --num_gpus 1 --auto_retry 3`）
- `scripts/run_shape_lora_pool1302_v2.sh`（sha256 `f2deac9f8d3a00bc…`，默认 GPU7）

**运行方式**
```bash
cd /data/lzx/TRELLIS.2
# 首次（从预训练权重起）
CUDA_VISIBLE_DEVICES=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/test/miniconda3/envs/trellis2/bin/python train.py \
  --config configs/gen/ss_flow_lora_64_canon_axis10_pool1302.json \
  --output_dir results/pool1302_ss_flow_lora_64_canon_axis10 \
  --ckpt none --num_gpus 1 --auto_retry 3 \
  --data_dir '{"train_data":{"base":"./training_data/pool1302/train","ss_view_latent":"./training_data/pool1302/train/ss_view_latents_index","render_cond":"./training_data/pool1302/train/renders_cond_t"}}'
# 续训到 30k：把 --config 换成 *_30k.json，--ckpt none 换成 --ckpt latest
```
shape 版的 `--data_dir` 键是 `shape_latent: "./training_data/pool1302/train/shape_latents/shape_enc_next_dc_f16c32_fp16_1024"`。

⚠️ **`canonical_latent_root` 写在 `config.args` 里，不随 `--data_dir` 走** —— 这是踩过的坑：SS holdout 曾因此静默得到 `0 objects, 0 view pairs`（数据集对缺失的规范帧 latent 是 `continue` 而不是报错）。**train / holdout 各需一份 config。**`[实验已跑]`

---

# 3. 当前实现状态

## 3.1 已完成且经过验证
1. **数据编码**：`diagnostics/pool_targets_v2/`，1302 对象 × 3 阶段（encode/decode/ss），**0 缺失阶段**。manifest `geometry_sha256` 0 不匹配；`validation_sha256` 与当前文件一致。`validation_sha256=ca5c4a179914b7afa8cfc7e1835d663e7c3136bc092f3e6a89d5c02a3b9c243d`、`manifest_sha256=f2f0620c20132b877df97c9fbb26da8c003fb4c5eb9676f5e0d9b84c89dadf73`。`[实验已跑]` `[日志可证]`
   - 实测质量：`support_iou` 1302/1302 = 1.0000；轴约定 1302/1302 长度轴在 index 1；独立重算 16/16 逐位相同（`max_abs_diff 0.0`）；对称表面距离中位 4.25e-5 / 最大均值 1.05e-4；偏角中位 1.06°、p99 4.43°、最大 10.78°。
   - **注意**：`manifest.json` 里 `training_approved=false`、`pbr_encoded=false`、`weights_not_updated=true` —— 这是刻意的状态标记，不是缺陷。
2. **划分**：`/data/lzx/TRELLIS.2/SPLIT_PROPOSAL_20261015.json`（sha256 `d5f5e627f282bc47fcb700edf18735d2d6bcf3ccd66278eafcf488aa4d4f1bfd`，78,315 B），**train 1146 / holdout 156**。生成脚本 `diagnostics/pool_split_v1/build_split.py`（sha256 `ad5c653c23afd180…`），**两次运行字节相同**。`[实验已跑]`
   - train 1146 = 847 带纹理 + 299 纯几何；holdout 156 = 115 + 41。
   - 保持 69 个 name-identity 组（168 对象）完整。
3. **打包**：`training_data/pool1302/{train,holdout}/`（3.9 GB），逐对象文件与池源逐字节相同；`verify` 全量复核 `checked {png: 31248, npz: 2604, json: 1302, csv: 10}`，**problems 0**。`PACKAGE.json`（`created_utc 2026-10-15T17:06:20Z`，`view_cache_sha256 f961f6c9318f57d4…`、`view_selection_sha256 45dedeabc9de4131…`）。`[实验已跑]`
4. **独立对抗式数据审计**：`DATA_AUDIT_POOL1302_20261016.{json,md}` 结论 **PASS**。`[实验已跑]`
5. **训练代码审查**：`TRAINING_CODE_REVIEW_20261016.md`（187 行，sha256 `0091947578444b51…`），结论「未发现阻断性问题」，含 3 处真实但本 run 不触发的缺陷。`[代码已核]`
6. **SS + shape flow LoRA 训练**：两阶段均从预训练权重起、各跑到 **30000/30000**，干净退出。
   - SS：`results/pool1302_ss_flow_lora_64_canon_axis10/`，末步 loss ~0.0418
   - shape：`results/pool1302_shape_flow_lora_1024_v2/`，末步 loss 0.2364
   - 权重（`ckpts/denoiser_ema0.9999_step00NNNNN.pt`，**sha256 全值已实测核对**）：
     | 权重 | sha256 | 字节 |
     |---|---|---|
     | SS 20k | `6805ba80be18293fa85d1e61e51086ab0f6f5202851d56564c28a22e0af88289` | 2,638,329,127 |
     | SS 30k | `52853cd5dafbf70d3cedf994312237c8323cf6ce4887e17ca99ebdf0283d160b` | 2,603,329,831 |
     | shape 20k | `b5bff039574623ee1df587d7b412e7c35c2ab30bb14254746781e1f79a0a5831` | 5,187,986,735 |
     | shape 30k | `bec7e62a1ac79d75bd2da45f4c510e287e4c41333f19b8ae908fbead286850ed` | 2,603,477,351 |
   - 启动档案 `diagnostics/train_pool1302_v1/RUN_RECORD.json`；日志 `diagnostics/train30k_logs/{ss,shape}_20k_to_30k.log`
7. **评估 E1（SS 朝向）**：`diagnostics/eval_pool1302_v1/evaluate_e1_ss_orientation.py`（sha256 `fd1133d4bccac236…`）。40 对象、seed 42、64 步。`[实验已跑]`
8. **评估 E2/E3/E4（完整 1024 重建 + 几何 + 目视）**：见 §4.3。`[实验已跑]`
9. **001 三臂推理**：`results_infer/001_three_arms_v1/`，交付 `INFER_001_THREE_ARMS_20261016.{md,json}`。`[实验已跑]`（但见 §3.4 的组名缺陷）
10. **磁盘清理（A1/A2）**：`CLEANUP_DELETION_RECORD_20261016.json`，`executed_utc 2026-10-16T08:07:37`，删除 39 个文件 / 释放 **83,408,778,283 B（77.68 GiB）**，范围仅 A1/A2。规则：SS lora 保留 ≤40k、shape flow lora 保留 ≤30k、tex flow lora 保留 ≤30k。`[日志可证]`

## 3.2 已实现但尚未充分验证
- **30k 权重**：训练完成、文件完整（sha256 已核对），但**只有 001 单图的对比证据**；holdout 上的 30k vs 20k 对比**尚未做**。另注意 **§3.4-13 的 dtype confound**（20k 是 fp32 基础权重，30k 是 bf16）。`[实验已跑]`（仅单图）
- **`analyze_arm_grid_v2.py`**：已写好、**从未运行过**。`[未验证]`
- **臂网格推理**：16 次（4 图 × 4 臂）计划，**只完成 3 次即被用户要求终止**（见 §3.4）。`[实验已跑]`（部分）

## 3.3 尚未实现（重要）
1. **tex (PBR) 整条链路**：`training_data/pool1302_textured/`（961 对象训练集）**不存在**；961 个对象的 PBR latent **不存在**（全盘搜 `tex_enc_next_dc_f16c32_fp16_1024` = 0 结果）；`pbr_dumps/`、`pbr_voxels_1024/`、`dual_grid_1024/` **已被删除**。`[实验已跑]`
2. **Blender 已安装，但工具链指向了错误路径**（详见 **§3.5**）。`/tmp/blender-4.5.1-linux-x64/blender` 确实不存在，但 Blender **实际装在 `/data/lzx/opt/`** —— 这是本文件对 `TEXFLOW_HANDOFF_20261016.md`「Blender 未安装」结论的**一处更正**。`[实验已跑]`
3. **tex 训练入口未改造**：`scripts/run_tex_flow_lora.sh` 仍指向 `multiview_1186` 且用 `--ckpt latest`；**没有 pool1302 版的 tex config**（只有 `configs/gen/tex_flow_lora_1024_train.json`）。`[代码已核]`
4. **全流程 3D 验收（带纹理 GLB 人工验收）未做**。

## 3.4 当前已知的 Bug 与技术限制
1. **`ARMS` 组名与实际组合不符（真实缺陷，未修）**：`diagnostics/infer_001_three_arms_v1/infer_001_three_arms.py:136` 的 `ARMS` **第一组实际是 `20k+20k`，不是用户要求的 `20k+30k`**（docstring 里变量名仍叫 `arm20_30`）。后果：**用户要求的「20k+30k」组合在 001 上从未跑过**。`[代码已核]`
2. **朝向指标对 180° 翻转完全失明**：`axis_stats` 只测主轴与 index 1 的夹角，`angle=arccos(|axis·h|)` 对 ±方向对称 → 180° 翻转得 0°。001 的第一臂就是这样被漏判的，后来靠「窄端剖面」与「翻转后重算 Chamfer」两个独立方法才发现。**任何新评估都必须补 180° 判据。**`[实验已跑]`
3. **绕长度轴的长宽比系统性偏大 ~2×**：001 上 GT 的 width/height RMS 比 = 0.787，三个臂为 1.648 / 1.562 / 1.570（≈GT 的 2.0×）。30k 只把 2.09× 降到 1.98×。**这是尚未解决的真实偏差**，机制不明。`[实验已跑]`
4. **`inflat_all` 精度模式下的 NaN 守卫缺陷（本 run 不触发）**：`trellis2/trainers/basic.py:806` 的守卫检查 `self.model_params`，而优化器消费的是 `master_params` 的 grad。amp 模式下两者是同一对象（`basic.py:246`），**影响为零**；但将来改用 `inflat_all` 前必须先修。`[代码已核]`
5. **`inflat_all`+fp16 的溢出恢复可能是死代码**：`basic.py:815` `self.log_scale -= 1`。同根因。`[代码已核]`
6. **`update_ema` 无条件执行**（`basic.py:860-862`）：非优化步也会更新 EMA，造成轻微滞后（不会发散）。实测 46,900 条日志非有限 loss 0 条、NaN 跳过 0 次。`[日志可证]`
7. **`ss_view_latents_index/` 只是占位枚举目录**：切到 `latent_frame='view'` 会被**静默跳过**（不报错）。`[代码已核]`
8. **shape 数据集实例化必须有可见 GPU**：import 链拉进 `flex_gemm`，后者在 import 期调 `torch.cuda.get_device_name()` → 无可见 GPU 时 `RuntimeError: No CUDA GPUs are available`。用 `CUDA_VISIBLE_DEVICES=6` 纯 import（不占显存）。`[实验已跑]`
9. **`aesthetic_score` 在包内恒为 5.5（占位常量）**：legacy metadata 1182 行全部 = 5.5，新包沿用只为通过 `>=4.5` 门限，**不能当作质量证据**。`[实验已跑]`
10. **`batch_encoding_contract.py` 的 `stage_done` 重复哈希已优化**：sha256 由 `71f4aea1dbf04df0…` 变为 `d89602dd02e48964…`（r2，旧版留存 `batch_encoding_contract.py.prev_20261016`）。实测 40 对象 × 3 阶段：冷 4.15s → 热 1.50s（每对象 0.0346s → 0.0125s）。**更正先前说法**：省下的**不是**「2.4 TB 重复读取」，被记忆化的只有 checkpoint 依赖（产物哈希仍是开销主体）。
11. **旧 `_view_offaxis.json` 缓存缺陷（已在打包时修正）**：约 26% 对象的**端视被标成侧视**（legacy 说 view 6/18 是侧视，实测全池 1302 个对象的 view 6/18 **都不是**侧视）。打包时按正确公式重算了全部 24 视角。`[实验已跑]`
12. **`data_test/001.png` 与池内 001 对象的渲染不是同一张图** → 只能作 Chamfer 的参考几何，不能当标准输入输出配对。`[实验已跑]`
13. **20k 与 30k 权重的 dtype 不同（重要的对比 confound）**：实测四个 EMA 权重的内部 dtype ——

    | 权重 | 键数 | dtype 分布 | 文件字节 |
    |---|---|---|---|
    | `ss20k` | 940 | 520 fp32 + 420 bf16 | 2,638,329,127 |
    | `ss30k` | 940 | 640 bf16 + 300 fp32 | 2,603,329,831 |
    | `shape20k` | 940 | **940 fp32（全部）** | 5,187,986,735 |
    | `shape30k` | 940 | 640 bf16 + 300 fp32 | 2,603,477,351 |

    即 **基础权重在 20k 检查点里是 fp32（SS 部分、shape 全部），在 30k 检查点里是 bf16**；四个检查点的 **300 个 LoRA 适配器始终是 fp32**（符合 `cast_model_preserving_lora_and_complex` 的契约）。成因与恢复路径有关（`load()` 先 `cast_model_preserving_lora_and_complex(model, mix_precision_dtype)` 再恢复 EMA，而新建路径的 EMA 早于该 cast 建立）。**后果：20k 与 30k 的严格对比存在精度 confound**（bf16 vs fp32 会带来约 1e-3 相对量级的差异）。加载本身由 cast 逻辑处理，**不会报错**。`[实验已跑]`

---

## 3.5 Blender 现状（实测；更正 TEXFLOW_HANDOFF 的「未安装」结论）

> **更正**：`TEXFLOW_HANDOFF_20261016.md` §3.3-4 与 §10 称「Blender 未安装：`/tmp/blender-4.5.1-linux-x64/blender` 不存在」。**那是只查了 `/tmp` 导致的误判。** 本轮全盘搜索后的实测结果：

| 事实 | 值 |
|---|---|
| 是否安装 | **是**，Blender **4.5.1 LTS** |
| 可执行文件 | `/data/lzx/opt/blender-4.5.1-linux-x64/blender` |
| 版本自报 | `Blender 4.5.1 LTS`，build date 2025-07-29，build hash `b0a72b245dcf`，branch `blender-v4.5-release` |
| 运行库是否齐全 | **齐全**。`blender --version` 与 `blender -b --python-expr "..."` 都正常执行（无 display 也可） |
| 安装时间 | `/data/lzx/opt/` 目录 mtime **2026-10-10 09:10**；同目录有 `blender-4.5.1-linux-x64.tar.xz`（359 MB）与 `blender_dl.log`（内容仅 `EXTRACT_OK`） |
| 占用 | 解压后 **1.2 GB** + tarball 359 MB |
| 内置 Python | `/data/lzx/opt/blender-4.5.1-linux-x64/4.5/python/bin/python3.11` |
| **内置 Python 缺 Pillow** | 实测 `ModuleNotFoundError: No module named 'PIL'` |

**但有两个必须处理的落差：**

1. 🔴 **工具链把路径写死在 `/tmp`，与实际安装位置不符**：
   - `data_toolkit/dump_pbr.py`：`BLENDER_INSTALLATION_PATH = '/tmp'` → `BLENDER_PATH = '/tmp/blender-4.5.1-linux-x64/blender'`；其 `_install_blender()` 在路径不存在时会执行 `sudo apt-get update/install ...` + `wget` **重新下载 375 MB**。
   - `scripts/prepare_pbr_pipeline.py:29`：`BLENDER = '/tmp/blender-4.5.1-linux-x64/blender'`（该文件第 18 行明确写着「Blender 路径写死为 /tmp/…」，是有意设计）。
   - `/tmp/blender*` 实测确实不存在；`/tmp` 挂在根文件系统（不是 tmpfs）。
   - **两个可选修法**：(a) 把这两处常量改指 `/data/lzx/opt`（推荐，持久）；(b) `ln -s /data/lzx/opt/blender-4.5.1-linux-x64 /tmp/blender-4.5.1-linux-x64`（快，但 `/tmp` 被清理或重启后失效）。
   - ⚠️ **改法需与用户确认**（`prepare_pbr_pipeline.py` 是有意写死的）。
2. 🟠 **Blender 内置 Python 没有 Pillow**，而 `dump_pbr.py` 导出贴图需要它。`data_toolkit/blender_script/install_pillow.py` 会 `ensurepip.bootstrap()` + `pip install Pillow`，**需要联网**；装进 Blender 自己的 site-packages，只要不重新解压就一直有效。**尚未执行**。`[未验证]`

---

# 4. 已做实验与结论

## 4.1 E1：SS 层朝向评测（最早、最强的一条证据）
- 目的：验证 SS flow 是否修好「侧视 → 朝向」。条件：40 个 holdout 对象（未被训练见过），确定性抽样（按 `sha256(对象目录名)` 排序取前 n），seed 42，采样 64 步，GPU 6。
- 结果：

| 指标 | 原厂基线 `base_n40` | pool1302 微调 EMA `pool1302_ema_n40` |
|---|---|---|
| 长度轴在 index 1 | 33/40 | **40/40** |
| yaw 90° 错误 | **6/40（15%）** | **0/40** |
| 各向同性退化 | 1/40 | 0/40 |
| 偏角中位 | 1.017° | 1.074° |
| 偏角 p95 | **89.99°** | **1.975°** |
| 偏角最大 | 90.00° | 2.578° |
| verdict | **FAIL** | **PASS** |

- **关键诊断：原厂基线的失败不是数据问题。** 6 个失败案例形态一致：偏角 89.94–90.00°、`eigen_ratio` 13–18（形状正常只是转错轴）；它们的条件图与 33 个成功案例的条件图分布**无法区分**（失败组条件图偏角 0.5–1.9°、剪影宽高比 4.0–6.9），旁证是对象名里直接写着 `FrontSide`/`front_side`。→ **根因是模型对侧视剪影的朝向歧义（单张侧视图分不清车头左右），不是数据缺陷。**`[实验已跑]`
- 冻结证据：`diagnostics/eval_pool1302_v1/BASELINE_E1_FINDING.json`（含 `yaw90_objects`/`isotropic_objects` 明细、`caveat`：单次采样 seed 42，未做多 seed，比率有采样方差）。
- 附带发现：`aef5c0d71a0555c1`（`Concept037_CR200型动车组 FXD1-J0232 昆局_P`）近似方正，三轴跳度 `[12,64,18]`、`eigen_ratio` 仅 20 → 长度轴本身不显著，**属数据固有歧义**，会贡献噪声梯度。`[实验已跑]`

## 4.2 数据审计（打包前/后，对抗式、不复用打包脚本函数）
| 审计 | 脚本 | 结果 |
|---|---|---|
| 结构 + latent + 条件图 + 视角选择 + 划分泄漏 | `diagnostics/pool_package_v1/audit_pool1302.py`（前缀 `ceaeef03aa1eae01`） | `AUDIT_POOL1302.json`：**PROBLEMS 0**。`coord_max 63`、`feats_min -29.846/max 30.794`、`duplicate_ss_latents 0`、`duplicate_shape_feats 0`、`alpha_coverage 0.0089–0.21724`、`objects_with_identical_frames 0`、`reproj_worst_px 1.8e-05`、`view_selection_failures 0`、`cross_split_object_ids 0` |
| 几何链路（包内 latent ↔ 池支撑 ↔ dual_grid ↔ 真实几何比例） | `audit_geometry_link.py`（前缀 `88e9a30b9605a787`） | 抽样 40：L1 40/40、L2 40/40、L3 40/40，max span err **1.979** 体素 |
| 条件图 vs 目标语义配对 | `audit_cond_target_pairing.py`（前缀 `d52e715c67fa60e1`） | 抽样 30：`r_model/r_image` 中位 **1.0035**（范围 0.900–1.107）；若配对错误此值会是 5–7 |
| 官方 `train.py --tryrun` 接线 | `trellis2` 自带 | SS：`1146 objects, 2292 view pairs`；shape：`Total 1146 / With latent 1146 / Aesthetic>=4.5 1146 / tokens<=32768 1146 / Cond rendered 1146`（**三重过滤零损失**） |
| 真实前向/反向冲烟 | `smoke_forward_backward.py`（前缀 `dedf1edaef86d9b8`） | 两侧各 6 步：SS loss 0.017–0.046、grad_norm ~0.002；shape loss 0.16–0.23、grad_norm ~0.005–0.023；`all_finite: true` |

- 教训（保留）：早期一版复核脚本报「40 个对象 IoU 全为 0」，看似 latent 与几何不匹配，**其实是复核脚本自己的体素化口径不对**（它按包围盒归一化到 0..63，而数据管线是等比例缩放后居中）。**指控数据之前，先证明自己的判据与数据管线同口径。**`[实验已跑]`
- 另一条：`coords_disk_dtype: uint8` 曾引起「1024 网格坐标放不进 uint8」的怀疑 → 虚惊：uint8 的 coords 是 **64³ 支撑**（0..63），1024 只体现在 `dual_grid1024.npz`（`coords` int32 0..1023，`vertices` uint8 是子格顶点偏移）。`[实验已跑]`

## 4.3 E2 / E3 / E4：完整 1024 管线重建 + 几何 + 目视
- 条件：**40 个 holdout 对象**（完全未参与训练），两个 arm（`base` 原厂 / `pool1302` = 20k LoRA）**同一条件图、同一 seed(42)**，唯一变量是是否加载 LoRA；`tex_slat_sampler_params={'steps':0}`（几何不受纹理影响）。脚本 `diagnostics/eval_pool1302_v1/evaluate_e2_e3_e4.py`（sha256 `84c30f00e6569d3a…`）。
- 结果：

| 指标 | base（原厂） | pool1302（20k LoRA） |
|---|---|---|
| 重建成功 | 40/40 | 40/40 |
| 全部数值有限 | True | True |
| 长度轴在 index 1 | 36/40 | **40/40** |
| 偏角 中位 / p95 / 最大 | 0.97° / **89.99°** / 90.00° | 0.93° / **2.50°** / 3.16° |
| **朝向失败数** | **4/40** | **0/40** |
| Chamfer 对称均值 | **0.029138642298323036** | **0.006934321926247844（4.20× 更低）** |
| Chamfer 对称中位 | 0.009982504113229384 | 0.005761895647655634（1.73× 更低） |
| 逐对象胜负 | 2 胜 | **38 胜（95%）** |

- **最有说服力的一条**：base 在 4/40 上出现 90° 朝向错误（`41f090eff10a2a5e`=009_cgt…、`5f57764f9b92473a`=Concept050 FXD1-J0289 武局、`aef5c0d71a0555c1`=Concept037 FXD1-J0232 昆局、`ee4a54ce6008dcdb`=187_cgt…），这些对象上 base 均值 **0.18239** vs LoRA **0.00679（差 27 倍）** → **是原厂错了、LoRA 对了**。
- **诚实的反面**：LoRA 在 **2/40** 上略差于 base —— `a04addde-CR450AF_09_FrontSide`（0.00940→0.01018，+0.00078）、`226_cgt-20260819084901-lln5p`（0.02302→0.02939，+0.00637）。均为微小劣化。
- **E4 目视**：`diagnostics/eval_pool1302_v1/e4_worst/`（5 张 PNG + `E4_INDEX.json` sha `3eb828a0dc7f5c2e…`）。固定相机（水平=raw index1 长度轴，竖直=raw index2 上轴，深度=raw index0），四行（条件/GT/base/pool1302）× 8 对象，**统一 center/scale，不做旋转对齐**。已人工目视第一张：**GT 行与 pool1302 行剪影基本重合，base 行在 `Concept050`/`009_cgt` 上明显朝向错误**。`[实验已跑]`
- 交付：`EVAL_E2E3E4_POOL1302_20261016.json`（sha `682423f1ed1b5bd6…`）、`.md`（sha `c5745b5f124ad981…`）；`holdout40/metrics.json`（sha `92b63b7f7179b12f…`）。

## 4.4 001 三臂对比 + 180° 翻转发现
- 输入 `data_test/001.png`（sha256 `6f3b1e9df8056e44…`），seed 42，各阶段 12 步。GT = 池内 `001_cgt-20260814233109-4f95c_20260814_233539/canonical_geometry.npz`。

| 臂 | 组合 | Chamfer 对称均值 | mesh 偏角 | raw 归一化 (深,长,高) | 窄端 | 绕长度轴 wh 比 |
|---|---|---|---|---|---|---|
| `ss20_shape20` | 20k+20k | 0.03046 | 1.33° | 0.244/1.0/0.189 | **high（=反了）** | 1.648 |
| `ss30_shape20` | 30k+20k | **0.02660** | **0.51°** | 0.252/1.0/0.199 | low | 1.562 |
| `ss30_shape30` | 30k+30k | 0.02666 | 0.45° | 0.252/1.0/0.199 | low | 1.570 |
| GT | — | — | — | 0.1397/1.0/0.1954 | low | **0.787** |

- 结论：① **改进全部来自 SS 的 30k**（20k+20k → 30k+20k 已降 12.68%）；② **shape 30k 相对 20k 无实质收益**（+0.24%，方向略劣）；③ 三臂 `longest_index` 均为 1、`offangle` 都报「朝向正确」——**但指标对 180° 翻转失明**；④ 用「窄端剖面（车头=窄端）」与「绕 raw up 转 180° 后重算 Chamfer」两个独立方法一致确认：**20k+20k 车头朝反方向**（翻转后 0.03030→0.02824，更优；另两臂翻转后 0.02633→0.02837 / 0.02642→0.02842，原样更优）；⑤ 翻转不能弥补 30k 的收益（0.02824 仍差于 0.02660）→ **30k 是真实的几何改进**。
- 交付：`INFER_001_THREE_ARMS_20261016.md`（sha `4589aa64acc87b49…`）、`.json`（sha `150f125f087fd22e…`），均声明 `training_approved=false`。
- **⚠️ 组名缺陷（见 §3.4-1）**：用户要求的第一组是「20k+30k」，实际跑的是「20k+20k」，`20k+30k` 从未跑过。

## 4.5 臂网格推理（**已中止**）
- 目的：把 001 的三臂对比推广成 **4 图 × 4 臂** 的完整网格（4 臂 = `ss20_shape20` / `ss20_shape30` / `ss30_shape20` / `ss30_shape30`），使 002/003/004 与 001 的表格可比，并补跑遗漏的 `20k+30k`。
- 执行方式：4 个后台作业（GPU6 ×2、GPU7 ×2），脚本 `diagnostics/infer_arm_grid_v2/infer_arm_grid_v2.py`（sha256 `c4814dee0123d1ba…`），启动器 `diagnostics/infer_arm_grid_v2/launch_grid.sh`，日志 `diagnostics/infer_arm_grid_v2/logs/job_*.log`。

| 作业 | 命令要点 | 状态 |
|---|---|---|
| `job_002_gpu6` | `--images data_test/002.png --arms all --root results_infer/arm_grid_v2 --gpu 6` | 完成 1/4 臂 |
| `job_003_gpu6` | `--images data_test/003.png --arms all ... --gpu 6` | 完成 0/4 臂 |
| `job_004_gpu7` | `--images data_test/004.png --arms all ... --gpu 7` | 完成 2/4 臂 |
| `job_001_gpu7` | `--images data_test/001.png --arms ss20_shape30 ... --gpu 7`（补跑） | 完成 0/1 臂 |

- **已完成 3 个臂**（有 `arm.json`）：`results_infer/arm_grid_v2/002/ss20_shape20/`、`004/ss20_shape20/`、`004/ss20_shape30/`。**部分完成的目录（无 `arm.json`）**：`001/ss20_shape30`、`002/ss20_shape30`、`003/ss20_shape20`、`004/ss30_shape20` —— 这些**不是结果，不可当结果引用**。
- 中止时间与原因：**用户指令「终止之前的工作」**（`m01435`）。4 个进程已 kill，GPU6/7 已释放。
- **汇总脚本 `diagnostics/infer_arm_grid_v2/analyze_arm_grid_v2.py`（sha256 `c2d2ed8a1177f8d0…`）已写好但从未运行**；它的设计是从所有臂（含 001 旧三臂，legacy 根 `results_infer/001_three_arms_v1`）的 `mesh_raw.npz` 统一重算 `chamfer_as_is` / `chamfer_flipped180`（`flip180(v) = (v-bbox_center)*[-1,-1,1]`，绕 raw up 的纯旋转 det=+1）/ `flip_verdict` / `wh_ratio` / `narrow_end`，输出 `ARM_GRID_METRICS_20261016.json`（含 `ranking_by_image`）。

## 4.6 明确「试过但无效/不成立」的方案
- **按剪影宽高比 argmax 选视角** → 无效（会把 30°/45° 斜侧视留下来：看起来都像长车，目标朝向却差几十度）。1182/1302 的 argmax 落在选中对内，但 120 个不合格案例落相邻 15° 档（`selected/argmax aspect ratio` 中位 0.934）。**改为按角度选。**`[实验已跑]`
- **沿用 legacy `_view_offaxis.json` 缓存** → 无效（约 26% 对象端视被标侧视）。**重算。**
- **全池 off-angle 重算（读 14 GB 几何 + eigh）** → 超时（900 s）放弃；改用 decode 记录里已有的 `source_moments`/`decoded_moments`。`[实验已跑]`
- **前缀切法做划分** → 不可复现（只能得 153/154/157，永远得不到 156）。已改 `build_split.py`（hash-order 贪心 + 上限 + 强制并入最小多节点单元）。`[实验已跑]`

---

# 5. 重要设计决策

## 5.1 已确定（不要轻易推翻）
| 决策 | 理由 |
|---|---|
| 划分保持 **69 个 name-identity 组（168 对象）** 完整；holdout 同时含带纹理与纯几何对象 | 防止同一模型的多个导出跨 train/holdout 泄漏 |
| 划分规则 = **hash-order 贪心 + 上限**（`cap_total=156` / `cap_tex=115` / `cap_geo=41`）+ 强制并入最小多节点单元 | 原提案不可复现，已重写为 `build_split.py`，两次运行字节相同 |
| 规范帧用 **`latent_frame='canonical'` + `ss_latents_canon/<id>.npz`**，不用逐视角 | 已用旧 run 验证有效；逐视角在本包会**静默跳过** |
| 视角选择按**角度**（`max_view_offaxis=10.0`）而非剪影宽高比 argmax | 见 §4.6 |
| `ss_swap_yz` / `ss_canonicalize` **必须为 False** | 轴契约：raw = (depth, length, up)，长度轴在 index 1 |
| 每个 roots 目录都必须有一份 **`metadata.csv`** | `StandardDatasetBase` 逐目录查找 `os.path.join(r,'metadata.csv')`，找不到即 `FileNotFoundError` |
| **train / holdout 各一份 config** | `canonical_latent_root` 在 `config.args` 里，不随 `--data_dir` 走（静默出 0 对象） |
| PBR 体素必须 **`align_to_dual_grid`** | `structured_latent_svpbr.py:275-276` 的 `torch.equal(coords)` 硬断言 |
| LoRA 用 **零初始化 `lora_up`** + **fp32 适配器** + **防二次注入** | 初始等价于原线性层；AMP/optimizer 引用不被替换 |
| **禁止中途更换数据集** | 旧 run `multiview_1186_ss_flow_lora_64_views` 的 loss 0.079 台阶就是换数据造成的，会被误读为发散 |
| **验收只能靠 holdout + 下游生成质量；loss 不可跨数据集比较** | — |
| 预训练起点、全新 output_dir、`--ckpt none` | `resolve_checkpoint('none')` 对已有历史的目录会直接 `ValueError`，天然防止污染旧 run |

## 5.2 已讨论但尚未决定
1. **30k vs 20k 的取舍**（001 上 30k 的 SS 更好、shape 30k 无收益，但只有单图证据）
2. **E4 目视是否扩到 holdout 156**（目前只用 40 个对象的 worst-case 5 张图）
3. **tex 训练集放哪儿 / 目录名**（建议 `training_data/pool1302_textured/`）
4. **`full_pbr` 取 `true` 还是 `false`**（关系到是否必须跑 Blender 统计 `num_*_tex`；旧数据只有 **810/1182（68.5%）** 通过）
5. **`pbr_latent_tokens` 是否需要截断**（旧数据 max 10392，远低于 32768，估计不需要）
6. **是否继续臂网格**（已被要求中止，是否重跑未定）

## 5.3 不应轻易推翻的约束（不可越过）
- **绝不使用 GPU 0–3**（他人的 vLLM：Qwen3-5-122B-A10B，`--tensor_parallel_size=4 --gpu-memory-utilization 0.9`，每卡 ~134 GB）
- **不要杀 GPU 4/5 上的 ComfyUI（pid 1904535，528 MiB）**
- **不要修改 `nju/`**
- **不做 git reset / checkout / commit**
- **不要运行协调的在线 Seed3D 服务**
- 除非明确授权，**保留历史产物**
- **没有证据绝不声称训练/质量已获批准**
- 交付物保存在 `/data/lzx/TRELLIS.2/` 根目录下
- **审批提示在本会话被禁用**：不要设置 `sandbox_permissions`

---

# 6. 当前最重要的问题

## 6.1 阻塞项目的核心问题
**`[未验证]` tex (PBR) 链路完全空白，且有三个必须先解决的前置风险。**（详细展开见 `TEXFLOW_HANDOFF_20261016.md` §6）
1. 🔴 **`SLatPbr` 的 coords 逐元素相等断言**：PBR 与 shape 的 latent coords 必须完全相同，但两条生成链不同（shape 走 `FlexiDualGridVaeEncoder`，PBR 走 `SparseUnetVaeEncoder`）→ **必须先用 3–5 个对象做探针验证 `align_to_dual_grid` 真的能对齐**。
2. 🔴 **`full_pbr: true` 的通过率**：旧数据只有 810/1182（68.5%）三个 texture 通道都 `>0` → **先测 10–20 个对象定 `full_pbr` 取值**。
3. 🟡 **Blender 已装（`/data/lzx/opt/blender-4.5.1-linux-x64/`，4.5.1 LTS，实测可运行），但 `data_toolkit/dump_pbr.py` 与 `scripts/prepare_pbr_pipeline.py:29` 把路径写死在 `/tmp`** → 不修就会触发 `sudo apt-get` + 重新下载 375 MB。另外 Blender 内置 Python **缺 Pillow**，需跑 `install_pillow.py`（要联网）。两项都需用户确认后再动（详见 §3.5）。

## 6.2 已经尝试过的解决方法
- tex 链路的历史实现（`dump_pbr.py` → `voxelize_pbr.py` → `encode_pbr_latent.py`）**曾经跑通过 1182 个对象**，但产物已在数据清理中被删除 → **只剩代码，没有产物**。`[日志可证]`
- 已写好自包含驱动 `scripts/prepare_pbr_pipeline.py` 与三个探针脚本 `diagnostics/tex_data_v1/probe_texflow_00{1,2,3}*.py`（分别探 hit 率 / encoder coords / manifest 契约），**探针结果 JSON 已存在**（`texflow_probe_001.json`、`texflow_probe_002_encoder_coords.json`、`texflow_probe_003_manifest.json`）。`[实验已跑]`

## 6.3 仍然存在的困难
- **几何质量的系统性偏差**：绕长度轴的 width/height 比约为 GT 的 2×（001 实测），机制不明、未修。这会让生成的车体截面偏扁或偏胖。
- **180° 翻转无自动判据**：现有 `axis_stats` 对它失明，只能靠窄端剖面或翻转后重算 Chamfer 事后发现。需要一个正式的翻转判据。
- **单张侧视图的朝向歧义是任务本身的固有难度**：E1 证明原厂 15% 错误、LoRA 0%，但基线失败的对象上条件图与成功案例不可区分 → 说明模型是靠数据集统计规律学会的，**对分布外的新车型可能仍会出错**。`[推断]`

## 6.4 最值得优先尝试的方案及理由
1. **为评估补一个 180° 翻转判据**（成本极低、收益极高）：`analyze_arm_grid_v2.py` 里已经实现了 `chamfer_flipped180` + `flip_verdict`，直接复用即可；否则任何"朝向正确"的结论都不可信。
2. **在 holdout 156 上做 30k vs 20k 的完整对比**（而不是靠 001 单图）：这是决定用哪档权重的唯一可靠依据，成本约 2×156 次推理。
3. **tex 链路的探针验证**（3–5 个对象）后再决定是否全量：避免 961 个对象白跑。

---

# 7. 下一步行动（按优先级）

**P0 — 先与用户确认（不要擅自开始）**
1. 确认 tex 链路的三项前置：Blender 是否可安装、`full_pbr` 取值、tex 训练集目录名。
2. 确认是否继续/重跑被中止的臂网格，以及是否清理 `results_infer/arm_grid_v2/` 里的部分产物目录。
3. 确认 30k 与 20k 的取舍是否要用 holdout 全量对比来定。

**P1 — 评估补齐（成本低，直接可做）**
4. 在 `diagnostics/infer_arm_grid_v2/analyze_arm_grid_v2.py` 基础上**正式加入 180° 翻转判据**，并对**已完成的三个臂 + 001 的三个臂**跑一次（只读 `mesh_raw.npz`，纯 CPU，不需要 GPU）。
5. 在 **holdout 156** 上跑 20k vs 30k 的 E2/E3 对比（复用 `diagnostics/eval_pool1302_v1/evaluate_e2_e3_e4.py`，只需把 ckpt 参数换成 30k 的 `denoiser_ema0.9999_step0030000.pt`、`--n 156`），产出 rank 表。
6. 调查宽高比 2× 偏差：对比 GT 与预测的**截面（绕长度轴的 width/height）**统计，判断是 shape flow 的问题还是解码器/体素化的问题。

**P2 — tex flow（需用户批准后才能开始）**
7. 建 `training_data/pool1302_textured/`（**961 对象**= 962 带纹理对象减去 `Concept_002_manual`）+ `metadata.csv`（列需含 `pbr_latent_encoded`、`pbr_latent_tokens`、`aesthetic_score`、`cond_rendered`）。
8. 跑 PBR 链路三步（Blender dump → asset_stats → voxelize + `align_to_dual_grid` → `encode_pbr_latent.py`），**先 3–5 个对象做端到端探针**，验证 `torch.equal(shape_z.coords, pbr_z.coords)` 成立。
9. 新建 pool1302 版 tex config（照 `configs/gen/tex_flow_lora_1024_train.json` 改 roots）+ 改 launcher。
10. 训练 tex flow LoRA（**需另行批准**）。

**P3 — 收尾**
11. 把 30k 的 E2/E3/E4 结论与 20k 的结论合并成一份最终评估报告。
12. 全流程 3D 验收（带纹理 GLB 人工判读，固定相机、不做 ICP/旋转/缩放对齐）。

---

# 8. 新会话注意事项

## 8.1 必须首先检查的代码与文件
按顺序：
1. **本文件** + `TEXFLOW_HANDOFF_20261016.md`（tex 专项）
2. `diagnostics/train_pool1302_v1/RUN_RECORD.json` —— 两条训练 run 的权威档案（config sha、launcher sha、起止、approvals）
3. `trellis2/datasets/sparse_structure_latent_views.py`、`structured_latent_shape.py`、`components.py` —— 数据集契约（决定打包格式对不对）
4. `trellis2/datasets/structured_latent_svpbr.py`（tex 的硬断言）
5. `training_data/pool1302/{train,holdout}/metadata.csv` —— 用真实列名核对过滤逻辑
6. `configs/gen/*pool1302*.json` —— 实际使用的九个配置
7. `diagnostics/eval_pool1302_v1/` 与 `diagnostics/infer_arm_grid_v2/` —— 评估脚本与产物
8. `git status` / `git diff --stat` —— 确认工作区状态（见 8.3）

## 8.2 不能直接相信、必须重新核验的结论
- **任何「朝向正确」的结论**：现有指标对 180° 翻转失明（§3.4-2）。必须补翻转判据后重跑。
- **30k 优于 20k**：目前只有 001 单图证据 + 单次 seed。**必须在 holdout 上重验。**
- **原厂基线 15% / 10% 朝向错误率**：来自单次采样（seed 42）。**比率有采样方差**，多 seed 才能定量。
- **loss 数值的任何跨数据集比较**：无效（历史 `multiview_1186` run 的 0.079 台阶就是换数据造成的）。
- **`aesthetic_score` 与质量的关系**：包内恒为 5.5 的占位值，无质量含义。
- **`ARMS` 组名**：`infer_001_three_arms.py:136` 第一组名不符实（§3.4-1）。
- **旧 `TEXFLOW_HANDOFF_20261016.md` 里的 `[推断]`/`[未验证]` 条目**：该文件自己声明必须在新会话重新验证。
- **模型权重的 sha256 前缀**：本文件给的是前缀，用前请自行 `sha256sum` 核对全值。

## 8.3 存在风险、不能未经确认执行的操作
- **禁止** `git reset` / `git checkout` / `git commit`。**重要**：`git diff --stat` 显示 **110 files changed, 2084 insertions(+), 227 deletions(-)**（含 `trellis2/trainers/basic.py` 221 行、`trellis2/datasets/*`、`train.py`、`data_toolkit/*`），另有 102 项未跟踪。这些被改文件的 mtime 是 **2026-10-14**（早于本会话的数据工作）→ **是用户/更早阶段有意为之的改动，不是本会话产生，绝不能 revert**。`[实验已跑]`
- **禁止**动 GPU 0–3、杀 pid 1904535（ComfyUI）、修改 `nju/`、启动 tex 训练。
- **谨慎**：任何 `rm -rf`。清理必须走"先生成清单 → 用户批准 → 再执行"的流程（历史 `CLEANUP_MANIFEST_20261016.md` 就是这个模式，`approved_by_user "m01310「清除A1和A2」"`）。`[日志可证]`
- **谨慎**：`ssh_exec` 里用 `pkill -f <模式>` —— 模式会匹配到**承载该命令自己的远程 shell**，导致 `connection lost mid-flight`（本轮踩过）。改用 `pgrep -af` 先列出 PID 再按 PID kill。
- **谨慎**：后台任务里不要依赖 `cd` 的副作用做相对路径；先把日志目录 `mkdir -p` 单独建好再 `setsid nohup ... & disown`（否则会出现 `No such file or directory` 的静默失败）。
- **`ssh_exec` 带 `nohup ... &` 的命令会在客户端超时**（`[timed out]`），**但远程工作照常启动** —— 这是外观假象，判活要用 `ps -eo pid,etime,pcpu,rss,args` 看真实进程。
- **本机（Windows）限制**：PowerShell 的 `ssh`/`scp` 不认 `~/.ssh/config` 里的 `test` 别名（会 `Could not resolve hostname test`）。**取回远程文件只能用 `ssh_exec` 工具**；上传用 `ssh_upload`。用 `[Convert]::FromBase64String` 手工装配大文件会失败，别试。

## 8.4 环境速查
| 项 | 值 |
|---|---|
| 远程主机 / 别名 | `192.168.65.39` / `test`（仅 `ssh_exec`/`ssh_upload`/`ssh_download` 认这个别名） |
| 项目根 | `/data/lzx/TRELLIS.2` |
| python | `/home/test/miniconda3/envs/trellis2/bin/python`（3.10.20 / torch 2.11.0+cu128 / cuda 12.8） |
| GPU | H200 × 8，每卡 143771 MiB。**0–3 他人 vLLM（~134 GB/卡）；4–5 ComfyUI（528 MiB，勿杀）；6–7 可用** |
| 磁盘 | `/data` 7.0 T 用 **4.3 T**，剩 **2.4 T**（65%）；`/` 879 G 用 565 G，剩 269 G |
| 当前训练进程 | **0 个**（SS/shape 都已结束） |
| 当前推理进程 | **0 个**（臂网格已被用户要求终止） |
| git | HEAD `75fbf0183001ed9876c8dbb35de6b68552ee08bd`（2026-06-05，`Merge pull request #166`），分支 `main`，工作区有大量未提交改动（见 8.3） |

---

# 9. 交接信息的可信度

| # | 结论 | 依据等级 | 复核方式 |
|---|---|---|---|
| 1 | 池 1302 对象、id = sha256(glb)[:16] | `[代码已核]` `[实验已跑]` | 重算任意对象 glb 的 sha256 前 16 位 |
| 2 | 编码产物 1302×3 阶段 0 缺失、`support_iou`=1.0 | `[实验已跑]` `[日志可证]` | 读 `diagnostics/pool_targets_v2/manifest.json` + `RUN_RECORD.json` |
| 3 | 划分 1146/156、可复现 | `[实验已跑]` | 重跑 `diagnostics/pool_split_v1/build_split.py`，比对 sha |
| 4 | 打包逐字节等于池源、`verify` 0 问题 | `[实验已跑]` | 重跑 `build_pool1302.py verify` |
| 5 | 独立审计 0 问题（结构/latent/条件图/视角/泄漏） | `[实验已跑]` | 重跑 `audit_pool1302.py` |
| 6 | 几何链路 40/40（latent↔支撑↔dual_grid↔真实比例） | `[实验已跑]` | 重跑 `audit_geometry_link.py` |
| 7 | 条件图与规范帧目标语义配对（r 中位 1.0035） | `[实验已跑]` | 重跑 `audit_cond_target_pairing.py` |
| 8 | 数据集三重过滤后 1146 全部存活 | `[实验已跑]` | `train.py --tryrun` + shape config |
| 9 | 真实前向/反向 all_finite | `[实验已跑]` | 重跑 `smoke_forward_backward.py` |
| 10 | 训练代码无阻断问题；3 处非 amp 缺陷 | `[代码已核]` | 读 `TRAINING_CODE_REVIEW_20261016.md` + 逐行核 `basic.py` |
| 11 | 两 run 各跑到 30000/30000 且干净退出 | `[日志可证]` | 读 `results/.../log.txt` 末行 + `ckpts/complete_step0030000.json` |
| 12 | LoRA 300 个适配器、基础权重冻结、初始恒等 | `[实验已跑]` | 读 ckpt 键数；与预训练文件逐位比对 |
| 13 | 续训从 20000 恢复（非从 0 重跑） | `[实验已跑]` | 读 `run_attempts/*.json` 的 `resolved_checkpoint`；看 `complete_step0021000.json` |
| 14 | EMA resume 无污染 | `[实验已跑]` | 模拟 load 路径 + 幅度比连续性 |
| 15 | E1：基线 FAIL（6/40 yaw90）、LoRA PASS（40/40） | `[实验已跑]` | 重跑 `evaluate_e1_ss_orientation.py` |
| 16 | E2/E3：朝向失败 4/40→0/40；Chamfer 4.20× | `[实验已跑]` | 重跑 `evaluate_e2_e3_e4.py`；读 `holdout40/metrics.json` |
| 17 | E4 目视：GT 与 LoRA 剪影基本重合 | `[实验已跑]`（人工目视 1 张） | 打开 `e4_worst/e4_worst_0000.png` |
| 18 | 001：30k 的 SS 更好、shape 30k 无收益 | `[实验已跑]`（单图、单 seed） | 重跑或扩到 holdout |
| 19 | 001 第一臂 180° 翻转 | `[实验已跑]`（两种独立方法） | 复用 `chamfer_flipped180` + 窄端剖面 |
| 20 | 宽高比 ~2× 偏差 | `[实验已跑]`（单图） | 需在更多对象上重验 |
| 21 | `ARMS` 第一组名不符实 | `[代码已核]` | 读 `infer_001_three_arms.py:136` |
| 22 | 臂网格 3/13 完成即被终止 | `[实验已跑]` | 看 `results_infer/arm_grid_v2/**/arm.json` 数量 |
| 23 | `analyze_arm_grid_v2.py` 从未运行 | `[实验已跑]` | 无 `ARM_GRID_METRICS_20261016.json` |
| 24 | tex 链路完全空白（PBR latent / 训练集 / 配置均不存在） | `[实验已跑]` | 全盘搜 `tex_enc_next_dc_f16c32_fp16_1024` = 0 结果 |
| 25 | `SLatPbr` coords 相等断言 | `[代码已核]` | 读 `structured_latent_svpbr.py:275-276` |
| 26 | `full_pbr` 旧数据通过率 68.5% | `[日志可证]` | 读 `diagnostics/tex_data_v1/texflow_full_pbr_audit.json` |
| 27 | 旧 `_view_offaxis` 缓存 26% 缺陷 | `[实验已跑]` | 全池统计 view 6/18 的 aspect/angle |
| 28 | A1/A2 清理释放 77.68 GiB | `[日志可证]` | 读 `CLEANUP_DELETION_RECORD_20261016.json` |
| 29 | git 有 110 文件未提交改动（2026-10-14 的） | `[实验已跑]` | `git diff --stat` |
| 30 | 单张侧视图朝向歧义是任务固有难度 | `[推断]` | 需分布外车型测试才能确认 |
| 31 | 宽高比偏差的成因 | `[未验证]` | 尚无机制解释 |
| 32 | tex 链路能否一次跑通（961 对象） | `[未验证]` | 必须先做 3–5 对象探针 |
| 33 | 四个 EMA 权重的 sha256 全值与 dtype 分布（20k 含 fp32、30k 全 bf16） | `[实验已跑]` | `sha256sum` + `torch.load` 后统计 dtype |
| 34 | **Blender 4.5.1 LTS 已安装在 `/data/lzx/opt/`，实测可运行**（更正旧文档「未安装」） | `[实验已跑]` | `ls /data/lzx/opt/blender-4.5.1-linux-x64/blender`；`blender --version` |
| 35 | 工具链把 Blender 路径写死在 `/tmp`（与实际位置不符）；Blender 内置 Python 缺 Pillow | `[代码已核]` `[实验已跑]` | 读 `data_toolkit/dump_pbr.py`、`scripts/prepare_pbr_pipeline.py:29`；`blender -b --python-expr "import PIL"` |

**重要提示**：表中所有 `[实验已跑]` 条目都指**本会话亲手跑过**；但脚本本身可能有 bug（本会话就踩过：自写体素化口径错导致 IoU 假警报、smoke 脚本对嵌套 dict 判 finite 恒为 False）。**复核时请先检验判据本身，再检验数据。**

---

# 10. 新会话启动摘要（精简版）

**一句话**：对 TRELLIS.2 做中国铁路动车组 LoRA 微调。**SS flow + shape flow 各 20k 与 30k 权重已训完并验收**（原厂基线 15%/10% 朝向错误 → LoRA 0%；Chamfer 改善 **4.20×**）；**下一阶段是 tex (PBR) flow，但整条链路完全未实现（中间产物已删、PBR latent 与训练集都不存在），且用户只批准了「建训练集 + 编码」，没批准训练。**（Blender 其实**已安装**，见 §3.5）

**环境**：远程 `192.168.65.39`，SSH 别名 `test`，项目根 `/data/lzx/TRELLIS.2`，python `/home/test/miniconda3/envs/trellis2/bin/python`。**GPU 只能用 6/7**（0–3 他人 vLLM，4–5 ComfyUI 勿杀）。磁盘剩 2.4 T。当前无训练、无推理进程。**不做 git commit/reset/checkout。**

**已有可直接用的资产**
- `training_data/pool1302/`：train 1146 / holdout 156，含 `metadata.csv`、`renders_cond_t/<id>/`（24 PNG + transforms + 两个 view cache）、`ss_latents_canon/<id>.npz`、`shape_latents/shape_enc_next_dc_f16c32_fp16_1024/<id>.npz`
- 权重：`results/pool1302_ss_flow_lora_64_canon_axis10/ckpts/denoiser_ema0.9999_step00{20000,30000}.pt`、`results/pool1302_shape_flow_lora_1024_v2/ckpts/denoiser_ema0.9999_step00{20000,30000}.pt`
- 池目标集 `diagnostics/pool_targets_v2/`（1302 对象的 `dual_grid1024.npz` 是对齐锚点）
- 评估脚本 `diagnostics/eval_pool1302_v1/`、推理脚本 `diagnostics/infer_arm_grid_v2/`

**两件最该先做的事**
1. 🔴 **给所有朝向结论补 180° 翻转判据**（`analyze_arm_grid_v2.py` 已实现 `chamfer_flipped180`，直接复用）；现有 `axis_stats` 对 ±方向失明。
2. 🔴 **在 holdout 156 上做 30k vs 20k 对比**（001 单图不足以定权重）。

**tex 的三个前置风险（先问用户）**：① `SLatPbr` 要求 PBR 与 shape 的 coords 逐元素相等 → 先做 3–5 对象探针；② `full_pbr` 取值（旧通过率仅 68.5%）；③ **Blender 已装于 `/data/lzx/opt/`（4.5.1 LTS，实测可运行），但工具链把路径写死在 `/tmp`**，且其内置 Python 缺 Pillow —— 详见 §3.5。

**绝对不要做**：启动 tex 训练；动 GPU 0–3；杀 pid 1904535（ComfyUI）；git commit/reset/checkout；未经清单+批准就 `rm -rf`；用 `pkill -f <模式>`（会杀掉承载命令的远程 shell）；依赖 `cd` 副作用做后台任务相对路径。

**注意一个陷阱**：`results_infer/arm_grid_v2/` 里有 7 个臂目录，但**只有 3 个含 `arm.json` 是完整结果**，其余是被中止时的残骸。

---

# 11. 文档保存位置

| 用途 | 路径 |
|---|---|
| **完整交接文档（远程，主副本）** | `/data/lzx/TRELLIS.2/PROJECT_HANDOVER_20261016.md` |
| 完整交接文档（本地） | `C:\Users\labai\PROJECT_HANDOVER_20261016.md` |
| **tex flow 专项交接（远程，必读）** | `/data/lzx/TRELLIS.2/TEXFLOW_HANDOFF_20261016.md` |
| 训练启动档案 | `/data/lzx/TRELLIS.2/diagnostics/train_pool1302_v1/RUN_RECORD.json` |
| 训练代码审查 | `/data/lzx/TRELLIS.2/TRAINING_CODE_REVIEW_20261016.md` |
| 数据审计 | `/data/lzx/TRELLIS.2/DATA_AUDIT_POOL1302_20261016.md` |
| 打包结果 | `/data/lzx/TRELLIS.2/PACKAGING_RESULT_20261016.md` |
| 训练方案 | `/data/lzx/TRELLIS.2/TRAINING_PLAN_POOL1302_20261016.md` |
| 20k 评估结论 | `/data/lzx/TRELLIS.2/EVAL_E2E3E4_POOL1302_20261016.md` |
| 001 三臂对比 | `/data/lzx/TRELLIS.2/INFER_001_THREE_ARMS_20261016.md` |
| 纹理待办 | `/data/lzx/TRELLIS.2/PENDING_TEXTURE_WORK.md` |
| 清理清单 / 删除记录 | `/data/lzx/TRELLIS.2/CLEANUP_MANIFEST_20261016.md`、`/data/lzx/TRELLIS.2/CLEANUP_DELETION_RECORD_20261016.json` |
| 划分提案 | `/data/lzx/TRELLIS.2/SPLIT_PROPOSAL_20261015.json` |