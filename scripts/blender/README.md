# Blender 渲染脚本

本目录是 810 训练/渲染数据用到的 Blender 侧脚本；24 视角脚本见 `data_toolkit/blender_script/render_view.py`（15° 步长）
和 `scripts/utils/render_views.py` / `render_new_data.py`（批处理驱动）。

## 文件

| 文件 | 作用 |
|---|---|
| `render_view_8.py` | Blender 脚本：渲染 **8 个视角（每 45°：0,45,...,315）** + `transforms.json`。支持 **两种光照**：`plain`（旧：均匀白世界，复现原训练渲染）与 `studio`（新：中性 studio HDRI + 大尺寸 Area Light 主光/补光/顶光/轮廓光/低角度补光）；`--white-bg` 时再从同一张 RGBA 合成 **纯白底 RGB** 版本；写 `render_meta.json`（Blender 版本/参数/HDRI/灯光/材质/耗时）。 |
| `render_parallel.py` | 批量驱动：按 `--glb-dir`（默认 `training_data/meshy_train_prepared_810/_glb`）扫描 GLB，分配到多张 GPU 并发调用 `render_view_8.py`；支持 `--only/--limit` 取子集、断点跳过已完成、`render_summary.json` 汇总；**studio 模式拒绝写入旧 `renders_cond` 目录**。 |

## 两种光照模式

| 模式 | 光照 | 输出 | 用途 |
|---|---|---|---|
| `plain`（默认） | 均匀白世界（world strength 1.0），无额外灯 | RGBA（`--transparent`） | 与旧训练渲染一致，复现旧实验 |
| `studio` | 中性 studio HDRI（`assets/hdri/studio.exr`，CC0，Poly Haven studio_small_01）+ 5 盏大尺寸 Area Light | RGBA +（`--white-bg`）纯白底 RGB + `render_meta.json` | 新的训练条件图（缩小与白底效果图外观差距） |

## 用法

```bash
BL=/data/lzx/opt/blender-4.5.1-linux-x64/blender

# 1) 单模型 · 旧模式（与历史一致；只输出透明底 RGBA）
$BL -b -P scripts/blender/render_view_8.py -- \
    --object model.glb --output_dir out --resolution 512 --transparent --gpu 0

# 2) 单模型 · 新摄影棚模式（透明底 RGBA + 纯白底 RGB + meta）
$BL -b -P scripts/blender/render_view_8.py -- \
    --object model.glb --output_dir out --resolution 512 \
    --lighting studio --transparent --white-bg --write-meta --gpu 0

# 3) 批量（新摄影棚，5 个样例；输出独立目录，不覆盖旧 renders_cond）
python scripts/blender/render_parallel.py \
    --out-root /data/lzx/TRELLIS.2/diagnostics/render_studio_20261226/studio \
    --lighting studio --resolution 512 --white-bg --write-meta \
    --only 1238bb3d5caa4808,4da1eb8d4d4cd526,65b9f48922a7923a,e3e86d91ff32feb0,3121c0fa2980b42f \
    --gpus 5,6 --workers 2

# 4) 批量 · 旧模式复现（默认 out-root 就是旧 renders_cond；仅 plain 模式允许）
python scripts/blender/render_parallel.py            # 可用 --only / --update-metadata 等
```

## 主要参数（render_view_8.py）

- 契约（不改）：`--radius 2.2`、`--fov 30`、`--resolution`（新默认 **512**）、`--transparent`、yaw `0..315 step 45`、`transforms.json` 字段与相机矩阵。
- 光照：`--lighting {plain,studio}`；`--hdri auto|none|PATH`（auto = `assets/hdri/studio.exr` 否则 Blender 自带 studio.exr；不可用时回退中性世界 + 灯组）、`--hdri-rotation`、`--hdri-strength`（默认 0.42）、`--world-fallback-strength 0.35`、
  `--key-energy 280`、`--fill-energy 100`、`--top-energy 160`、`--rim-energy 150`、`--lowfill-energy 60`、`--light-size-scale 1.0`。
- 输出：`--white-bg`（同时输出 `{idx}_cam_{yaw}_white.png`，由同一 RGBA 按 straight alpha 合成：`rgb*a + 255*(1-a)`）；`--write-meta`；`--samples 32`、`--seed 0`、`--no-denoise`。
- 色彩管理：默认仍是 **Filmic + sRGB**（与旧一致）；`--view-transform/--look/--exposure/--gamma` 为显式可选参数并写入 meta（不会无记录更改）。

## 输出

```
<out>/<sha>/
  000_cam_000.png ... 007_cam_315.png            RGBA 透明底（契约不变，用于训练/精确 alpha）
  000_cam_000_white.png ... 007_cam_315_white.png RGB 纯白底（仅 --white-bg）
  transforms.json                               与旧版逐字段一致（scale/offset/object_path/frames）
  render_meta.json                              版本/光照/HDRI/灯光/材质/耗时/白底校验
```

样例验收与参数记录见 [`docs/render_studio_20261226/REPORT.md`](../../docs/render_studio_20261226/REPORT.md)。
