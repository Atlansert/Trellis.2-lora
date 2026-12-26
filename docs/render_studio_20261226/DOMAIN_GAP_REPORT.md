# Studio 渲染域差距验证与全量渲染准备（2026-12-26）

承接 `REPORT.md`（b8132d3）。本轮验证目标不是进一步美化，而是回答：**新的 Studio 光照是否缩小了训练渲染图与原始白底动车侧视图的输入域差距**。
结论先行：**在 DINOv3 条件特征层面，Studio 渲染与原始白底图的距离与旧 plain 渲染基本持平（无显著提升，个别对象略优），但能显著改善推理几何质量；推荐 C 组（Studio 光照 −20%）作为全量渲染方案**，依据是白底过曝最少、前景分割风险最低、且 DINOv3 特征距离不差于 B/旧版。

---

## 一、A/B/C 三组光照对照（5 个代表性 GLB：001/003/005/006/009）

| 组 | 光照 | 参数 |
|---|---|---|
| A | 旧 plain | 均匀白世界，无额外灯（与旧 810 训练数据同方案） |
| B | Studio 默认 | `assets/hdri/studio.exr`，strength 0.42，key 280 / fill 100 / top 160 / rim 150 / lowfill 60 W |
| C | Studio −20% | `--hdri-strength 0.336 --key-energy 224 --fill-energy 80 --top-energy 128 --rim-energy 120 --lowfill-energy 48` |

每组 5 对象 × 8 视角，均输出 RGBA + 纯白底 RGB；运行命令见 `docs/render_studio_20261226/REPORT.md` 与 `diagnostics/render_studio_abc_20261226/run.log`。
相机/材质/分辨率/HDRI 方向/色彩管理（Filmic+sRGB）完全一致；`transforms.json` 与旧版逐字段相同。

### 前景亮度统计（006 侧视；orig = 对应 `archive_20261226/front-side-split/{id}_side.png` 白底原图）

| obj | orig mean/std/p50/p95/clip≥250 | A | B | C | B/C 边缘融合像素* |
|---|---|---|---|---|---|
| 001 | 124.4/83.7/161/227/0.0% | 135.8/70.2/195/199/0.0% | 166.9/79.5/228/242/0.4% | 160.2/80.4/222/238/0.0% | 409 / 390 |
| 003 | 105.2/84.3/82/233/0.0% | 124.8/63.5/106/196/0.0% | 154.5/74.7/142/239/0.0% | 147.1/75.9/131/235/0.0% | 102 / 92 |
| 005 | 121.0/70.4/130/228/0.0% | 150.7/59.3/189/194/0.0% | 171.9/79.9/219/244/0.5% | 165.4/79.6/212/240/0.1% | 274 / 236 |
| 006 | 103.9/86.0/50/222/0.0% | 125.6/69.4/102/204/0.0% | 165.1/70.2/148/243/0.0% | 157.6/72.1/137/240/0.0% | 260 / 255 |
| 009 | 110.1/86.3/66/240/0.0% | 129.6/66.4/107/205/0.0% | 150.5/88.8/186/242/0.0% | 144.4/89.3/176/238/0.0% | 171 / 170 |

\* 边缘融合像素 = 白底图中接近纯白（RGB 各通道>245）且与透明背景相邻的前景像素数，用于排查车顶边缘融入白底。

- B 组比 A 组亮度高 ~25–40、对比度 std 高 ~10–20、高光 p95 从 194–205 升至 239–244，但出现过曝（001 0.4%、005 0.5%）；C 组降 20% 后过曝几乎消除（001 0.0%、005 0.1%），边缘融合像素比 B 少 2–19%，p95 仍达 235–240。
- 原始白底图的灰度分布 std 更高（70–86）、p50 更低（50–161）——即真图有更多深色腰线/车窗/车顶细节；A 把车压成平灰（std 59–70、p95 仅 194–205），B/C 增加层次但不等于完全匹配原图分布。不能仅以亮度相近作为选型依据。

![A/B/C vs original](side_ABC_vs_orig_006.png)

*完整逐视角渲染与统计见 `/data/lzx/TRELLIS.2/diagnostics/render_studio_abc_20261226/`。*

---

## 二、811–815 留出对象：条件域差异验证

每个对象有对应的 GLB（`meshy_val_811_820/{id}/{id}.glb`）和原始白底侧视图（`inputs_real_side/{id}.png` = `811_side.png` 逐字节相同）。
对 A/C 渲染 + 原始白底图，按正式推理预处理 `foreground_square_v1`（alpha 阈值 0.8、max_input_size 1024、crop_scale 1.0、预乘黑底）生成 alpha、裁剪框、512/1024 条件图；
使用同一 DINOv3 权重（`infer_package/models/dinov3`，**fp32**）提取 512/1024 特征；前景 token 掩码由 alpha 缩放到 patch 网格得到，余弦相似度仅在**双方前景交集 token** 上计算。

### 2.1 Studio RGBA 与其白底 RGB 重新经 BiRefNet 的蒙版差异

| 对象 | mask IoU | 前景面积相对差 | 边界平均距离(px) |
|---|---:|---:|---:|
| 811 | 0.9851 | 0.25% | 0.37 |
| 812 | 0.9818 | 0.29% | 0.50 |
| 813 | 0.9928 | 0.39% | 0.23 |
| 814 | 0.9849 | 0.06% | 0.42 |
| 815 | 0.9898 | 0.61% | 0.27 |

→ 白底 RGB 重新抠图引入的蒙版误差极小（IoU ≥ 0.982，边界偏差 < 0.5 px），不存在明显的过曝吞边问题。

### 2.2 DINOv3 前景 token 余弦相似度（vs 原始白底侧视图，fp32）

| 输入 | 512 均值（5 对象） | 1024 均值（5 对象） |
|---|---:|---:|
| A plain RGBA（旧） | **0.97466** | **0.97543** |
| B studio 默认 RGBA | 0.97424 | 0.97285 |
| C studio −20% RGBA | 0.97456 | 0.97328 |
| A 白底 RGB | 0.9773 | 0.9760 |
| B 白底 RGB | 0.9744 | 0.9763 |
| C 白底 RGB | 0.9749 | **0.9767** |

成对特征距离（5 对象均值）显示：A/B/C 彼此特征非常接近（A|B cos 0.9836、B|C cos **0.9997**），而与原图差异约 0.025。
**判定：新 Studio 光照（含 C）没有在 DINOv3 条件特征上显著缩小与原始白底图的距离；C 与旧 A 基本持平（Δcos < 0.001），B 在 1024 下略差。**
轮廓对齐核对：归一化 bbox 后的前景掩码与原始白底图直接对齐 IoU 0.915–0.953（水平翻转仅 0.69–0.72），确认同一对象、朝向一致，特征比较有效。
完整数据：`diagnostics/render_studio_811_815_20261226/domain_check/domain_report.json`、`pairwise_report.json`（含 alpha、裁剪框、512/1024 条件图与逐 token 统计）。

---

## 三、小规模推理验证（3 输入 × 3 权重 × 5 对象 = 45 个 GLB）

统一 seed=42、1536_cascade、12 步、texture adapter `tex_r8_s5000`、同一导出；显式 `--ss-weight "" --shape-weight ""` 保证纯预训练基线；完整 manifest 在 `gen/<inp>/<arm>/manifest.json` 与 `run_manifest.json`。
GT=`meshy_val_811_820/{sid}/{sid}.glb`（Meshy 代理参考，不等同于真实动车绝对真值），固定帧 Demo 协议评测（EVAL_INFER_SUMMARY.json）。

| 输入 | pretrained F / CRel / IoU | ss25k F | shape30k F |
|---|---|---|---|
| A plain RGBA（旧渲染） | 0.4636 / 0.01476 / 0.7804 | 0.4766 (+0.013) | 0.4593 (−0.004) |
| **C studio −20% RGBA** | **0.5233 / 0.01409 / 0.7834** | **0.5279 (+0.005)** | **0.5266 (+0.003)** |
| orig 白底侧视（真实图） | 0.3998 / 0.01675 / 0.7289 | 0.3748 (−0.025) | 0.3688 (−0.031) |

- **C 组渲染在三个权重臂上均显著优于旧 A 组**（pretrained +0.060 F，ss25k +0.051，shape30k +0.067），且 CRel 更低（0.01409 vs 0.01476）；说明 Studio 光照提供的明暗/反射层次对重建几何有实际帮助，而非仅改善观感。
- 真实白底侧视图仍明显更难（F 0.3998），LoRA 在真实域上均为负收益（与 12-25 原图扫描一致）。因此 **Studio 渲染没有消除“渲染域 → 真实域”的差距**，但作为训练输入域本身更丰富、更接近白底效果图外观。

---

## 四、全量 810 渲染准备（不启动全量，待确认）

### 推荐方案
**C 组（Studio −20%）**，理由：
1. 白底过曝最少、车顶边缘融入白底风险最低（clip≥250 接近 0，边缘融合像素低于 B）；
2. DINOv3 前景 token 相似度与旧版持平、略优于 B（1024: 0.9733 vs 0.9729）；
3. 小规模推理几何指标在三个权重臂上全面最高；
4. 保留 RGBA 透明底（符合训练加载器 `require_informative_alpha=True`，**不可**用白底 RGB 替代训练数据），并额外产出白底 RGB 供域适配/BiRefNet 测试。

### 独立输出根目录（禁止混用）
- 512×512：`<ROOT>/training_data/meshy_studio512_c/`
- 原生 1024×1024（Shape Flow）：`<ROOT>/training_data/meshy_studio1024_c/`
- 旧 810 数据与已编码 canonical latent 保持不动：`training_data/meshy_train_prepared_810_leftcanon/`、`meshy810_shape_leftcanon_1024/`。

### 名单核对（已验证）
`training_data/meshy_train_prepared_810_leftcanon/metadata.csv`：810 行、810 个唯一 sha，与 `training_data/meshy_train_prepared_810/_glb/` 的 810 个 `.glb` **一一对应**；source 为 `001.glb`…`810.glb`；811–815 留出对象的 sha **不在**该名单内（0/5 命中）。

### 断点续跑（已实现）
`scripts/blender/render_parallel.py` 现在除检查文件存在外，还校验每对象 `render_meta.json` 的 `resolution / lighting / n_views / yaws / view_transform / exposure / gamma / samples / camera radius+fov / hdri_strength+rotation / 灯光能量 / white_bg`；不匹配时打印 `RESUME-MISMATCH (will re-render)` 并重渲该对象（已实测 resolution 不匹配触发重渲、相同参数跳过）。

### 执行命令与资源估算
```bash
cd /data/lzx/publish_lora_20261216
# 512×512（C 组，保留 RGBA + 白底 RGB + meta）
python scripts/blender/render_parallel.py \
  --out-root /data/lzx/TRELLIS.2/training_data/meshy_studio512_c \
  --lighting studio --resolution 512 --white-bg --write-meta \
  --hdri-strength 0.336 --key-energy 224 --fill-energy 80 --top-energy 128 --rim-energy 120 --lowfill-energy 48 \
  --gpus 5,6 --workers 2 > /data/lzx/TRELLIS.2/logs/render_meshy_studio512_c.log 2>&1

# 原生 1024×1024（仅改输出根与分辨率；单独目录）
python scripts/blender/render_parallel.py \
  --out-root /data/lzx/TRELLIS.2/training_data/meshy_studio1024_c \
  --lighting studio --resolution 1024 --white-bg --write-meta \
  --hdri-strength 0.336 --key-energy 224 --fill-energy 80 --top-energy 128 --rim-energy 120 --lowfill-energy 48 \
  --gpus 5,6 --workers 2 > /data/lzx/TRELLIS.2/logs/render_meshy_studio1024_c.log 2>&1
```
- 实测 512：单对象 18–26 s（2 并发 ~11 s/对象），810 对象约 **2.5–3 小时**；输出约 **810×8×(0.1+0.03) MB ≈ 0.9 GB**（含白底与 meta）。
- 1024：像素×4，估算单对象 60–90 s，810 对象约 **8–10 小时**；输出约 **3–4 GB**。
- 每轮完整日志写入上述 `logs/`，每对象 `render.log`，失败清单在 `render_summary.json`（`status != ok` 字段）与 stdout `FAILED:`；可用相同命令断点续跑（自动跳过成功对象）。

---

## 五、交付清单

| 内容 | 位置 |
|---|---|
| 修改后的渲染与批量脚本 | `scripts/blender/render_view_8.py`、`scripts/blender/render_parallel.py`、`scripts/blender/README.md` |
| 样例对照与统计 | `docs/render_studio_20261226/REPORT.md`、`side_old_vs_studio.png`、`side_ABC_vs_orig_006.png`、`obj001_45deg_old_vs_studio.png`、`views_001_studio_white_8view.png`、`metrics_ABC.json` |
| 域差距验证数据与预处理结果 | `/data/lzx/TRELLIS.2/diagnostics/render_studio_811_815_20261226/`（A/B/C 渲染、`domain_check/domain_report.json`、`pairwise_report.json`、`domain_check/<sid>/<tag>/{alpha,cond_512,cond_1024,alpha_used}.png`） |
| 推理结果与评测 | `/data/lzx/TRELLIS.2/diagnostics/infer_domain_20261226/`（`gen/`、`EVAL_INFER_SUMMARY.json`、`status.json`、`logs/`） |
| 本报告 | `docs/render_studio_20261226/DOMAIN_GAP_REPORT.md` |
