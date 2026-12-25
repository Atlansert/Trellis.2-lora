# Blender 渲染脚本

本目录是 810 训练/渲染数据用到的 Blender 侧脚本；仓库中已有的 24 视角脚本见
`data_toolkit/blender_script/render_view.py`（15° 步长）和 `scripts/utils/render_views.py` / `render_new_data.py`（批处理驱动）。

## 文件

| 文件 | 作用 |
|---|---|
| `render_view_8.py` | Blender 脚本：渲染 **8 个视角（每 45°：0,45,...,315）** 的透明背景条件图 + `transforms.json`。由 `data_toolkit/blender_script/render_view.py`（24 视角 15°）改 `yaws_deg = range(0,360,45)` 而来，其余相机/色彩/输出约定相同。用于生成 810 训练集的 `renders_cond`（`<id>/{000_cam_000,...,007_cam_315}.png`）。 |
| `render_parallel.py` | 批量驱动：读 `metadata.csv`，把对象分到多张 GPU 上，每 GPU 一个 Blender 进程队列并发跑 `render_view_8.py`（支持断点跳过已存在输出）。 |

## 用法

```bash
# 单个模型（在 Blender 4.5.1 下运行，blender 路径按环境调整）
blender-4.5.1 -b -P scripts/blender/render_view_8.py -- \
    --object /path/to/model.glb \
    --output_dir /path/to/out \
    --transparent

# 批量（先改 render_parallel.py 顶部的 OUT / BLENDER / RSCRIPT 三个常量）
python scripts/blender/render_parallel.py
```

`render_view_8.py` 的输入/输出约定、相机参数、`transforms.json` 结构见 `data_toolkit/blender_script/render_view.py` 文件头说明。
本仓库的 `scripts/utils/render_new_data.py` 也调用 `data_toolkit/blender_script/render_view.py`（24 视角，15° 步长，Cycles GPU + Filmic），
可用于生成 `renders0206_15degree` 这类按车型的多视角渲染。
