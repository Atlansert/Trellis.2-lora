# 权重文件清单（2026-12-28）

> **2026-12-28 清理更新**：已按用户批准删除「旧 meshy」与「旧官方 LoRA」共 9 个目录（约 406G）：`meshy_train_810_leftcanon_ss_lora8_30k`、`meshy_train_810_ss_lora8_20k`、`meshy_train_canon8_dinov3_lora8_20k_v2`、`meshy_train_canon8_dinov3_lora8_20k`、`meshy_train_side2_dinov3_lora8_lr3e5_2500`、`official_lora_ss_r32_30k`、`official_lora_ss_r64_30k`、`official_lora_ss_r64_40k`、`official_lora_ss_r96_40k`。DINOv2 错配线按用户要求保留。详见 `diagnostics/cleanup_20261228/deletion_manifest.json`。

用于清理决策。所有路径相对 `/data/lzx/TRELLIS.2/`；`results/` 是符号链接到 `/data/TRELLIS.2/results`。
每个 `results/<run>/` 含：`config.json`、`command.txt`、`log.txt`、`ckpts/denoiser_ema0.9999_step*.pt`（EMA 权重）、`ckpts/denoiser_step*.pt`（非 EMA）、`ckpts/misc_step*.pt`（优化器等）、`complete_step*.json`、`samples/`、`tb_logs/`。

## 1. 训练产物（results/，按体积降序）

| 体积 | 目录 | 训练器/数据 | rank | steps | DINO | EMA 点数 | 备注 / 是否被引用 |
|---:|---|---|---:|---:|---|---:|---|
| 221G | `pool1302_shape_flow_lora_1536` | shape flow / `ImageConditionedSLatShape` | 16 | 30000(+45000) | dinov3 | 23 | 旧 pool1302 1536 线，**不再使用**（见 CURRENT_STATE：旧 shape 参考已被 810 取代） |
| 84G | `official_lora_ss_r96_40k` | SS flow / views | 96 | 40000 | dinov3 | 8 | 官方 LoRA 路线 r96，未在近期实验使用 |
| 62G | `official_lora_ss_r64_30k` | SS flow / views | 64 | 30000 | dinov3 | 6 | 官方 LoRA 路线 r64 30k |
| 60G | `meshy810_leftcanon_balanced_preprocess_v1_30k` | SS flow / views | 8 | 30000 | dinov3 | 12 | **当前 SS 主力**（T001/T002 使用，step25000 是推荐点） |
| 60G | `meshy810_shape_leftcanon_1024_lora8_30k` | shape flow / `ImageConditionedSLatShapeViews` | 8 | 30000 | dinov3 | 12 | **当前 shape 主力**（T001/T002 使用，step30000） |
| 60G | `meshy_train_810_leftcanon_ss_lora8_30k` | SS flow / views | 8 | 30000 | dinov3 | 12 | 12-15 旧 leftcanon 30k（balanced 预处理前） |
| 60G | `official_lora_ss_r32_30k` | SS flow / views | 32 | 30000 | dinov3 | 6 | 官方 LoRA 路线 r32 30k |
| 59G | `pool1302_tex_flow_lora_1024_save5k` | tex flow / `ImageConditionedSLatPbr` | 8 | 30000 | dinov3 | 6 | pool1302 texture LoRA（旧线；推理用固定 `tex_r8_s5000`） |
| 50G | `meshy_train_side2_dinov3_lora8_lr3e5_2500` | SS flow / views | 8 | 2500 | dinov3 | 10 | 11-30 side2 实验（lr 3e-5），未再使用 |
| 49G | `canon8_dinov2_resume30to40_i1k` | SS flow / views | 8 | 40000 | **dinov2** | 10 | DINOv2 错配线（已归档，不再考虑） |
| 44G | `canon8_dinov2_lora64_frompretrain_40k` | SS flow / views | 64 | 40000 | **dinov2** | 8 | DINOv2 错配线 |
| 44G | `view8_dinov2_lora64_frompretrain_40k` | SS flow / views | 64 | 40000 | **dinov2** | 8 | DINOv2 错配线 |
| 42G | `view8_dinov2_lora32_frompretrain_40k` | SS flow / views | 32 | 40000 | **dinov2** | 8 | DINOv2 错配线 |
| 40G | `canon8_dinov2_frompretrain_40k` | SS flow / views | 8 | 40000 | **dinov2** | 8 | DINOv2 错配线 |
| 40G | `meshy_train_810_ss_lora8_20k` | SS flow / views | 8 | 20000 | dinov3 | 8 | 12-12 旧 20k（被 30k 取代） |
| 40G | `meshy_train_canon8_dinov3_lora8_20k_v2` | SS flow / views | 8 | 20000 | dinov3 | 8 | 11-28 旧 v2 |
| 10G | `t002_ss_A_2500` | SS flow / `T002MixSSViews` | 8 | 2500 | dinov3 | 2 | T002 臂 A（旧 plain），1250/2500 |
| 10G | `t002_ss_B_2500` | 同上 | 8 | 2500 | dinov3 | 2 | T002 臂 B（C studio） |
| 10G | `t002_ss_M_2500` | 同上 | 8 | 2500 | dinov3 | 2 | T002 臂 M（studio+真实混合） |
| 5.4G | `official_lora_ss_r64_40k` | SS flow / views | 64 | 40000 | dinov3 | 1 | 官方 LoRA 路线 r64 40k（仅 35k） |
| 5.1G | `multiview_1186_ss_flow_lora_64_views` | SS flow / views | 8 | 1e6 | dinov2路径 | 1 | 多视角 1186 线（11-21，旧） |
| 5.0G | `meshy_train_canon8_dinov3_lora8_20k` | SS flow / views | 8 | 20000 | dinov3 | 1 | 旧 20k（仅 5000 点） |
| 5.0G | `t002_smoke10` | SS flow / `T002MixSSViews` | 8 | 10 | dinov3 | 1 | T002 10 步 smoke，**可删** |
| 172K | `meshy_train_canon8_dinov2_lora8_20k` | SS flow / views | 8 | 20000 | dinov3 | 0 | 空跑无权重，**可删** |

## 2. 推理用权重（infer_package/，不要删）

| 路径 | 大小 | 说明 |
|---|---:|---|
| `infer_package/weights/ss_old33k.pt` | 2.5G | 默认 SS LoRA（`--ss-weight` 缺省值）；旧33k |
| `infer_package/adapters/shape_r16_s15000.safetensors` | 36M | 默认 shape r16 适配器 |
| `infer_package/adapters/tex_r8_s5000.safetensors` | 18M | 固定 texture r8 适配器（T001/T002 推理用） |
| `infer_package/adapters/normalization.json` | 4K | 归一化统计 |

## 3. 基础模型（checkpoints/ckpts，23G，不要删）

官方预训练：`ss_flow_img_dit_1_3B_64_bf16`、`slat_flow_img2shape_dit_1_3B_{512,1024}_bf16`、`slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16`、`shape_dec/enc`、`tex_dec/enc`（各有 `.pt` 和 `.safetensors` 两份）。推理/训练依赖，保留。

## 4. 关联配置

- `configs/gen/ss_canon8_dinov3_meshy810_leftcanon_lora8_30k_save2500.json` → `meshy810_leftcanon_balanced_preprocess_v1_30k`
- `configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json` → `meshy810_shape_leftcanon_1024_lora8_30k`
- `configs/gen/ss_canon8_dinov3_meshy810_leftcanon_lora8_20k_save2500.json` / `..._meshy810_lora8_20k_save2500.json` → 810 20k 系列
- `configs/gen/ss_canon8_dinov3_meshy_train_lora8_20k_save{2500,5000}.json` → 旧 meshy_train 20k
- `configs/gen/shape_flow_lora_1536_pool1302{,_45k}.json` → `pool1302_shape_flow_lora_1536`
- `configs/gen/shape_flow_lora_1024_v2_pool1302.json` → 旧 pool1302 shape 1024（目录已不存在）
- `configs/gen/tex_flow_lora_1024_pool1302{,_save5k}.json` → `pool1302_tex_flow_lora_1024_save5k`
- `configs/t002/ss_{A,B,M}_2500_t002.json` → `t002_ss_{A,B,M}_2500`
- `configs/gen/_archived_dinov2_mismatch_20261211/*` → DINOv2 错配线（已归档）
- `configs/gen/local_pool1302_reruns/*` → 官方 LoRA r32/r64/r96 系列

## 5. 清理建议（待用户确认，未执行删除）

**可直接删除（低风险，约 230G）**
- DINOv2 错配线 5 个目录（`canon8_dinov2_*` 4 个 + `canon8_dinov2_resume30to40_i1k`，共 219G）——已归档明确“不可用于新训练”。
- `t002_smoke10`（5G）、`meshy_train_canon8_dinov2_lora8_20k`（172K，空）。
- `multiview_1186_ss_flow_lora_64_views`（5.1G，旧多视角线）。

**较可能无用（需确认，约 400G）**
- 官方 LoRA 路线：`official_lora_ss_r32_30k`（60G）、`r64_30k`（62G）、`r64_40k`（5.4G）、`r96_40k`（84G）——近期实验未用。
- 旧 pool1302：`pool1302_shape_flow_lora_1536`（221G）、`pool1302_tex_flow_lora_1024_save5k`（59G）——已被 810 线取代。
- 旧 meshy 线：`meshy_train_810_ss_lora8_20k`（40G）、`meshy_train_canon8_dinov3_lora8_20k_v2`（40G）、`meshy_train_canon8_dinov3_lora8_20k`（5G）、`meshy_train_side2_dinov3_lora8_lr3e5_2500`（50G）、`meshy_train_810_leftcanon_ss_lora8_30k`（60G，旧预处理）。
- T002 三臂（30G）：若不再做后续分析可删，但建议保留以便复现 T002。

**必须保留**
- `meshy810_leftcanon_balanced_preprocess_v1_30k`（60G）、`meshy810_shape_leftcanon_1024_lora8_30k`（60G）、`infer_package/{weights,adapters}`、`checkpoints/ckpts`。
- 另外 `diagnostics/` 中评测中间产物（`shape_lora_810_20261221` 50G、`four_group_eval_20261220` 20G、`sweep_811_815_*` 31G、`shape_lora_810_eval_20261222` 13G、`t002_pairing_audit` 等）和 `results_infer/`（186G）也可清理，见之前 `diagnostics/cleanup_20261226/CLEANUP_REPORT.md`。
