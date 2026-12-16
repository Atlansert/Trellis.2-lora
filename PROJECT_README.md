# TRELLIS.2 LoRA（ Atlansert/Trellis.2-lora ）阅读文档

> 本文是仓库的阅读导引，交代项目目的、目录结构、代码导读、配置文件和至今（2026-12-16）的进展与实验结论。
> 本仓库是 [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) 的 LoRA 微调代码镜像；**不含**数据集、模型权重和实验结果大文件（合计数百 GB）。

---

## 1. 项目目的

在 TRELLIS.2（微软 3D 生成底座）上做 LoRA 微调，使模型能够把**中国铁路动车组（CRH）的单张图片**转换成 3D 模型（GLB），重点解决：

1. **侧视工程图中车体长度轴的朝向问题**（车头朝左/朝右的 180° 翻转）；
2. **车体比例与 shape 细节**（深度轴过厚、高度偏矮）；
3. 探索一套可复现的数据准备 → LoRA 训练 → 推理 → 评测流水线。

核心实验围绕 **SS（Sparse Structure）阶段的 LoRA** 展开；shape / tex 阶段多用固定 helper LoRA。

---

## 2. 目录结构

```
.
├── train.py                       # 统一训练入口（配置驱动，支持 tryrun/profile/断点续训）
├── run_trellis.2.py               # 根目录批处理推理脚本（硬编码 ../single_side/*.png；无 LoRA，底模）
├── trellis2/                      # 核心库：models / datasets / pipelines / trainers / modules(lors.py) / utils
├── scripts/                       # 训练 shell 脚本（run_*.sh）、通用推理脚本、诊断工具
│   ├── infer_finetuned.py         # 主力推理 CLI：显式加载 SS/shape/tex LoRA，产 run_manifest.json
│   └── utils/                     # inference_contract.py / ratio_clip.py / render_views.py 等
├── configs/
│   ├── gen/                       # 当前 LoRA 实验配置（本项目的主配置目录）
│   │   ├── ss_canon8_dinov3_meshy810_leftcanon_lora8_30k_save2500.json  # 最新（车头朝左规范帧）训练配置
│   │   ├── local_pool1302_reruns/ # 本地 pool1302 改写版（注意：不是官方配置）
│   │   └── _archived_dinov2_mismatch_20261211/ # 已归档的 DINOv2 错配线（不再使用）
│   └── scvae/                     # Shape VAE 微调配置
├── data_toolkit/                  # 数据准备：Blender 渲染、SS/shape/PBR latent 编码、规范化帧
├── infer_package/                 # 自包含推理包（固定 shape r16 / tex r8，SS LoRA 可热替换）
├── diagnostics/                   # 实验脚本与报告（含 meshy_prep_20261213/ 本轮数据/消融工具）
├── tests/                         # LoRA 注入、坐标变换、加载、推理契约的回归测试
├── o-voxel/                       # 原生体素化库源码（submodule 需单独初始化）
├── checkpoints/ dinov3/ rmbg/     # 模型架构 JSON、配置与许可元数据（无权重）
├── eval_meshy_val*.py / *_report*.py / run_meshy_val*.sh / watch_eval*.sh  # 评测与报告流水线
└── README.md / LORA_PIPELINE_README.md / PROJECT_CODE_GUIDE.md / CURRENT_STATE.md
```

---

## 3. 代码导读

### 3.1 训练链路
`train.py` → 解析配置 → `resolve_checkpoint`（启动前安全检查）→ 加载 dataset/model → LoRA 注入 → trainer 训练。
- 入口：`train.py` 的 `--config / --output_dir / --data_dir / --ckpt / --tryrun`。
- `--data_dir` 是 **JSON 字符串**（不是路径），例如：
  `{"train_data":{"base":"./training_data/...","ss_view_latent":"...","render_cond":"..."}}`。
- 数据集类：`ImageConditionedSparseStructureLatentViews`（逐视角 cond 图 + SS latent），`latent_frame='canonical'` 表示 8 个 cond 视角共用一个规范帧目标；`view` 表示每视角配自己的 latent。
- LoRA：`trellis2/modules/lora.py` 的 `apply_lora_to_linear_layers`，5 类 attention 目标层 ×30 blocks = 150 层；适配器恒 fp32、`scale=alpha/rank`。
- 恢复：`trellis2/utils/train_launch_contract.py` + `checkpoint_contract.py`，原子 checkpoint 组 + `complete_step%07d.json`（**7 位零填充**）；`auto_retry` 是最大总尝试次数。
- **已修复**（2026-12-11）：`--profile` 缺数据参数、断点恢复跳一个预取 batch、包级 `from_pretrained` 工厂 KeyError、ratio-clip 的 CUDA→CPU 设备丢失与 GLB ref_axis 错误、watcher 自匹配/步数格式等。

### 3.2 推理链路
入口优先级：
1. `scripts/infer_finetuned.py`：主力 CLI；显式 `--sparse_structure_lora / --flow_1024_lora / --tex_flow_lora`、`--pipeline_type`（**务必显式传 `1024`**，默认是 `1024_cascade` 分布外）、`--vae_only / --pretrained_only`；严格 150 层校验与 manifest。
2. `infer_package/scripts/inference.py`：独立包；固定 shape r16@15k / tex r8@5k，SS 权重用 `--ss-weight` 热替换（传 `.pt` 自定义 full checkpoint 或 PEFT `.safetensors`；**空串 `""` 表示纯预训练 SS**）。
3. `run_trellis.2.py`：无 CLI，底模批跑 `../single_side/*.png`，**不加载任何 LoRA**，仅作底模对照。
4. `multi_view_gen.py`：调 Meshy 云端多视图 API（非本地推理）。

阶段流：`preprocess_image → get_cond(512/1024) → sample_sparse_structure → sample_shape_slat(_cascade) → sample_tex_slat → decode_latent → o_voxel.to_glb`；参考采样 `steps=12×3、seed=42、CFG 7.5/7.5/1.0`。

### 3.3 评测链路
`eval_meshy_val*.py` / `diagnostics/meshy_prep_20261213/eval_meshy810.py`：24 proper 旋转按对称 Chamfer 对齐 → 等比缩放/平移 → Blender 渲 side/top/oblique → 官方 `evaluate_3d_simple.py`（points=50000, seed=42, tol=0.01, repeat=2）。指标：F-score↑、Chamfer relative↓、IoU↑。

---

## 4. 配置文件说明

- `configs/gen/ss_canon8_dinov3_meshy810_leftcanon_lora8_30k_save2500.json`（当前主配置）：SS LoRA rank8/alpha8、DINOv3@512、8 视角（0/45/.../315）、canonical 目标为**车头朝左**规范帧、max_steps=30000、i_save=2500。
- `ss_canon8_dinov3_meshy810_lora8_20k_save2500.json`：上一版（canonical 车头朝右）20k。
- `shape_flow_lora_1536_pool1302*.json` / `tex_flow_lora_1024_pool1302*.json`：shape r16 / tex r8 下游固定配置。
- `configs/gen/local_pool1302_reruns/`：**本地改写版**，虽然叫 official 但指向本地 pool1302，不是官方配置；真正的官方 release 在 `official_repro/finetune.py`（PEFT、`alpha=2×rank`、含 MLP 目标层）。
- `configs/gen/_archived_dinov2_mismatch_20261211/`：DINOv2 训练/DINOv3 推理错配线，按用户决定已归档，不再考虑。

---

## 5. 至今进展与实验结论（2026-10 → 2026-12-16）

### 5.1 数据准备
- 从 `front-side-split/{001..820}/` 的真实工程图生成 `meshy_train/001..810.glb`（meshy 云端多视图），`meshy_val_811_820/` 做测试（819 无 GT）。
- 2026-12-12：为 810 个 GLB 全量重建 `training_data/meshy_train_prepared_810/`：8 视角 45° 透明渲染 + 64³ 体素化 + SS encoder 编码（canon + 8 view latent）。配方经逐位验证：与既有 248 样本一致（corr=1.0, maxD=0）。
- 2026-12-14：构建 `meshy_train_prepared_810_leftcanon/`：把 canonical 目标换成 `ss_latents_views_8view/<h>/004.npz`（绕 up 轴 180°，**车头朝左**，long axis 仍在 index1）。

### 5.2 模型训练
- right-canon（车头朝右）SS LoRA r8 / DINOv3 / 20k：`results/meshy_train_810_ss_lora8_20k/`（8 档 ckpt）。
- **left-canon（车头朝左）SS LoRA r8 / DINOv3 / 30k**：`results/meshy_train_810_leftcanon_ss_lora8_30k/`（12 档 ckpt，loss≈0.020，auto_retry 安全恢复）。

### 5.3 关键对比结论（F-score，5 样本）
**right-canon 20k**：
- real_side（真实侧视）最佳 step2500 F=0.4166；glb_side（渲染 90° 车头朝右）最佳 step20000 F=0.5835；001 最佳 step2500 F=0.2878。
- 消融（step20000）：输入域/朝向差异巨大——glb_side 0.5827 → 真实图 0.3343；flip 朝向 −0.134；rembg −0.065；**真实 270° 也掉 0.149**（训练虽覆盖 8 视角，但模型对反向视角学不好）。

**left-canon 30k**：
| 输入组 | 最佳 arm | F |
|---|---|---:|
| real_side（真实侧视） | step5000 | 0.3880 |
| glb_side（渲染 90° 车头朝右） | step10000 | 0.5953 |
| glb_45deg（渲染 45°） | step20000 | 0.5782 |
| 001 GT 渲染 45° 车头朝左 | step12500 | **0.6612** |
| 001 旧图 | step5000 | 0.2588 |
| 001 新清晰图（GitHub release） | step2500 | 0.2309 |

**结论**：left-canon 让"车头朝左的渲染灰模"输入达到 F=0.66（最佳），显著缓解朝向问题；真实照片侧视仍受域差异限制（~0.39）。图片清晰度不是瓶颈，构图/域匹配更关键。

### 5.4 代码加固（2026-12-11）
对训练/推理代码做了全量审计并修复：`--profile` 崩溃、断点恢复跳 batch、包级工厂 KeyError、ratio-clip device/轴错误、watcher 自匹配与 8 位步数、PEFT alpha 回退等；修复后全部 py_compile / bash -n 通过。

---

## 6. 复现实验要点

1. 数据：`training_data/meshy_train_prepared_810{,_leftcanon}/`（本仓库不含数据，脚本在 `diagnostics/meshy_prep_20261213/`）。
2. 训练：`CUDA_VISIBLE_DEVICES=<gpu> python -u train.py --config <config> --output_dir <new_dir> --ckpt none --num_gpus 1 --data_dir '{"train_data":{...}}'`。
3. 推理：`cd infer_package && python scripts/inference.py --input-dir <imgs> --output-dir <out> --ss-weight <ckpt.pt|""|> --device cuda`。
4. 评测：`python eval_meshy_val*.py` 或 `diagnostics/meshy_prep_20261213/eval_meshy810.py`，GT 按样本对应。
5. 环境：`/home/test/miniconda3/envs/trellis2/bin/python`（torch 2.11+cu128、transformers 5.14.1、diffusers 0.39.0）；GPU 建议整卡 143 GB 用于训练，24 GB 可用于推理。

---

## 7. 文档索引

- `LORA_PIPELINE_README.md`：LoRA 装载与推理管线细节（含坐标契约、ratio_clip）。
- `PROJECT_CODE_GUIDE.md`：代码结构说明。
- `CURRENT_STATE.md`：项目状态与设计契约（注意其记录截至 2026-10，部分内容已过时，以本文为准）。
- `REPO_NOTES.md`：仓库镜像说明与未包含目录的原因。
- `docs/`：历史归档报告与实验记录。
- `diagnostics/meshy_prep_20261213/`：本轮数据准备、消融、排队与评测脚本（含结果 JSON 引用）。
