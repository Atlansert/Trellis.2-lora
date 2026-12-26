# 动车 GLB 训练条件图渲染优化（摄影棚光照 + 白底/透明底双版本）· 2026-12-26

依据 GitHub `Atlansert/Trellis.2-lora` 最新代码（基线 `ad8a713`），修改 `scripts/blender/render_view_8.py`
与批量脚本 `scripts/blender/render_parallel.py`，并做了 5 个代表性 GLB × 8 视角的小样本验证。
**未批量重渲染 810 个 GLB、未启动 LoRA 训练、未改动旧 `renders_cond` 数据。**

## 1. 修改内容

### `scripts/blender/render_view_8.py`
- **材质**：不改 GLB 材质/纹理。导入后检查 Principled BSDF 连接（见 §4），按 GLB 自带 PBR 渲染。
  仅在 `--lighting studio` 下加环境与灯，不覆盖材质。
- **光照**：新增 `--lighting {plain,studio}`（默认 `plain` 保持旧行为可复现）。
  - `studio`：世界用中性摄影棚 HDRI（`--hdri auto` → `assets/hdri/studio.exr`，否则 Blender 自带 `studio.exr`；不可用则回退中性均匀世界 + 灯组，并记录 `fallback=true`）；`--hdri-rotation`、`--hdri-strength`（默认 0.42）。
  - 5 盏大尺寸 Area Light（均带 TRACK_TO 对准原点，挂到随相机 yaw 旋转的 `LightRig`，8 个视角曝光一致）：
    | 灯 | 位置（相机系，R=2.2 的倍数） | 尺寸（相对归一化最长边=1） | 能量 W | 作用 |
    |---|---|---|---:|---|
    | key | (1.10, −0.80, 0.78)·R | 2.6 × 2.0 | 280 | 左上前主光，柔和金属高光 |
    | fill | (0.95, 1.05, 0.25)·R | 2.6 × 2.0 | 100 | 右前补光 |
    | top | (0.35, 0.10, 1.15)·R | 2.2 × 2.2 | 160 | 顶部柔光 |
    | rim | (−0.95, 0.55, 0.75)·R | 1.8 × 1.8 | 150 | 后侧轮廓光 |
    | lowfill | (1.10, −0.30, −0.55)·R | 2.2 × 1.6 | 60 | 低角度补光，避免转向架全黑 |
  - 位置/尺寸按归一化后的物体 bbox 尺寸（extents）和相机半径计算；能量可用 `--key-energy` 等逐项覆盖。
- **分辨率**：`--resolution` 保留，默认改为 **512**（旧 batch 也传 512）；不变形不裁剪（相机/构图保持）。后续 shape 可用 `--resolution 1024`。
- **白底/透明底**：`--transparent` 时 Blender 输出 RGBA（alpha 精确）；加 `--white-bg` 时**从同一张 RGBA** 按 straight alpha 合成纯白底版本
  `{idx}_cam_{yaw}_white.png`：`out = rgb*alpha + 255*(1-alpha)`（不重复预乘；alpha=0 像素严格 255）。透明底文件仍为 `{idx}_cam_{yaw}.png`。
  合成在 Blender 内用内置 zlib/numpy 实现（Blender 自带的 Python 无 PIL）。
- **色彩管理**：默认仍 **Filmic + sRGB**（与旧一致）；`--view-transform/--look/--exposure/--gamma` 为显式可选参数，且全部写入 meta。
- **记录**：`--write-meta`（studio 模式自动写）→ `render_meta.json`：Blender 版本、参数、HDRI/灯光、材质连接与纹理、归一化/相机、逐视角耗时、白底校验。

### `scripts/blender/render_parallel.py`
- 改为完整 CLI：`--out-root --glb-dir --only --limit --lighting --resolution --white-bg --write-meta --hdri* --key-energy… --gpus --workers --overwrite --update-metadata`。
- 完成判据包含透明版 + 白底版（+meta），支持断点续跑；写 `render_summary.json`；`studio` 模式**拒绝**写到旧 `renders_cond` 目录。
- 旧行为保留：默认 `out-root`、`glb-dir`、`plain` 光照与旧一致；`--update-metadata` 仍可更新 `metadata.csv` 的 `cond_rendered`。

### 新增/其它
- `assets/hdri/studio.exr`：Blender 4.5.1 自带 CC0 摄影棚 HDRI（Poly Haven `studio_small_01`，1024×512；与 `assets/hdri/license.txt` 中 Studio 条目一致）。
- `scripts/blender/README.md` 更新；本报告与样例对照图。
- **不变**：GLB 几何/规范化（最长边→1.0、bbox 居中）、yaw 0..315、相机半径 2.2 / FOV 30 / XY 水平环绕 / +Z 上 / 车头朝向、`{idx}_cam_{yaw}.png` 命名、`transforms.json` 字段与内容（已逐字段比对与旧版完全一致）。

## 2. 运行命令（样例）

```bash
cd /data/lzx/publish_lora_20261216
python scripts/blender/render_parallel.py \
  --out-root /data/lzx/TRELLIS.2/diagnostics/render_studio_20261226/studio \
  --lighting studio --resolution 512 --white-bg --write-meta \
  --only 1238bb3d5caa4808,4da1eb8d4d4cd526,65b9f48922a7923a,e3e86d91ff32feb0,3121c0fa2980b42f \
  --gpus 5,6 --workers 2
```

- 环境：Blender **4.5.1 LTS**（`/data/lzx/opt/blender-4.5.1-linux-x64/blender`），CUDA GPU 5/6（`CUDA_VISIBLE_DEVICES` + `--gpu 0`），Cycles 32 samples、BOX 1px、denoise on、seed 0。
- 样例 5 个对象 = 810 训练集 metadata 的 `001/003/005/006/009.glb`（5 种不同车头造型），各 8 视角。
- 旧方案对照：直接从既有 `meshy_train_prepared_810_leftcanon/renders_cond/<sha>/` 复制（同一 GLB、同一相机）。
- 输出目录：`/data/lzx/TRELLIS.2/diagnostics/render_studio_20261226/{old,studio,compare}/`（独立目录，未触碰旧训练数据）。

## 3. 验收结果

### 3.1 图像与契约校验（5 对象 × 8 视角）
- 透明版：512×512 **RGBA**，alpha 范围 0–255（每张均有透明背景与半透明抗锯齿边）。
- 白底版：512×512 **RGB**；所有 alpha=0 像素 严格 RGB=(255,255,255)（`white_bg_nonwhite_pixels=0`）；与 `rgb*a+255*(1-a)` 逐像素一致。
- `transforms.json` 与旧版**逐字段相同**（`scale/offset/object_path/frames`，yaw、camera_angle_x、transform_matrix 全等）→ 相机/朝向/构图未变。
- 前景像素数（006 侧视）与旧版相同（29518 / 32606 / 28754 / 27244 / 31173），即几何覆盖一致。
- 逐对象耗时（含导入+8 视角+白底合成+meta）：**21.8 / 25.0 / 22.5 / 22.2 / 22.4 s**（每视角 ~2.3–2.9 s）；批量 2 并发共 69 s。

### 3.2 外观对比（006 侧视前景亮度，0–255）
| 对象 | 旧: mean / std / p50 / p95 / clip≥250 | 新: mean / std / p50 / p95 / clip≥250 | 新 45° clip |
|---|---|---|---|
| 001 | 135.8 / 70.2 / 195 / 199 / 0.0% | 166.9 / 79.5 / 228 / 242 / 0.4% | 2.4% |
| 003 | 124.8 / 63.5 / 106 / 196 / 0.0% | 154.5 / 74.7 / 142 / 239 / 0.0% | 0.7% |
| 005 | 150.7 / 59.3 / 189 / 194 / 0.0% | 171.9 / 79.9 / 219 / 244 / 0.5% | 1.4% |
| 006 | 125.6 / 69.4 / 102 / 204 / 0.0% | 165.1 / 70.2 / 148 / 243 / 0.0% | 0.0% |
| 009 | 129.6 / 66.4 / 107 / 205 / 0.0% | 150.5 / 88.8 / 186 / 242 / 0.0% | 0.0% |

- 旧渲染车体是**平灰**（全图几乎落在 190–205 两个平台值，std 小、无高光）；新渲染车体提亮（中位 219–228）、
  出现从车头到车尾的连续明暗渐变、顶部/侧面柔和高光、车窗框/腰线对比更清楚、转向架仍可见（dark<25% ≈ 0–10%），
  过曝像素（≥250）极少（侧视 0–0.5%，45°/135° 视角 0–2.4%）。
- 视觉对照（旧 | 新透明底 on checker | 新白底）：

![side old vs studio](side_old_vs_studio.png)

- 001 的 8 视角（新白底）：前端/后端视角本身很小（旧版同样），45/90/135/225/270/315 视角曝光一致。

![001 8 views](views_001_studio_white_8view.png)

- 001 的 45° 对照（左旧、右新）：

![001 45deg](obj001_45deg_old_vs_studio.png)

### 3.3 材质检查（5 个 GLB 结果一致）
导入后每个 GLB：1 个材质 `Material_0` + `BSDF_PRINCIPLED`：
`Base Color ← Image_0 (4096², sRGB)`；`Metallic / Roughness ← Separate Color ← Image_1 (2048², Non-Color, ORM)`；
`Normal ← Normal Map ← Image_2 (4096², Non-Color)`；`Alpha=1.0`、`Emission=0`。色彩空间由 glTF 导入器按语义设置正确，本次未改任何材质设定。

## 4. 可复现性与后续

- 复现旧渲染：`--lighting plain`（默认）。新渲染：`--lighting studio`。
- 全量 810（待确认视觉后）：去掉 `--only` 即可，`--out-root` 必须为新目录（脚本会拒绝写入旧 `renders_cond`）。
- shape flow 原生的 1024 条件图：加 `--resolution 1024`。
- 如视觉上还需微调：优先调 `--hdri-strength`（环境占比）与 `--key-energy/--fill-energy/--top-energy`（主/补/顶光），其它参数默认不动；所有参数都会写入 `render_meta.json`。
