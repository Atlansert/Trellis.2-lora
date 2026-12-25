# 评测渲染与 Demo 评测脚本

来自交付包「三维模型质量评测Demo/评测程序」，是固定帧 Demo 评测协议（本项目 12-16 起各轮评测使用）的渲染与指标计算部分。

| 文件 | 作用 |
|---|---|
| `render_views.py` | **Blender 脚本**（在 Blender 4.5.1 下运行）：对 `reference` 和 `generated` 两个 GLB，用 BLENDER_WORKBENCH（STUDIO 光照 + TEXTURE 颜色 + 阴影 + 透明背景）正交相机渲染三视图 `side` / `top` / `oblique`（800×500 RGBA），输出 `{reference,generated}_{side,top,oblique}.png`，结束时打印 `RENDER_COMPLETE`。渲染参数来自 JSON（`reference`、`generated`、`center`、`ortho_scale`、`directory`；`long_axis=2` 时切换相机方向）。 |
| `evaluate_3d_simple.py` | 轻量离线评测：按 manifest 读取对齐后的生成模型与参考模型以及三视图/掩膜，计算 F-score、Chamfer relative(CRel)、三视图轮廓 IoU 等，输出 JSON。依赖 `requirements.txt`。 |
| `requirements.txt` | `numpy scipy trimesh Pillow`。 |

## 调用方式（本项目固定帧协议）

```bash
# 1) 用 Blender 渲染三视图（evaluate 脚本里用 subprocess 调用）
blender-4.5.1 -b --python scripts/eval_demo/render_views.py -- render_config.json

# 2) 指标计算
python scripts/eval_demo/evaluate_3d_simple.py --manifest manifest.json --output results/first.json \
    --points 50000 --seed 42 --tolerance-fraction 0.01 --repeat 2
```

固定帧协议（见 `docs/results_20261221_20261225/README.md`）在外层还有：
- 24 个 proper rotation 的对称 Chamfer 对齐（`evaluate_*.py` 里的 `proper_rotations()`）；
- 三视图掩膜 `alpha>0` 二值化后计算轮廓 IoU。
这些外层对齐/汇总脚本位于工作区 `diagnostics/sweep_811_815_*/evaluate_sweep.py`、
`diagnostics/shape_lora_810_eval_20261222/evaluate.py`、`diagnostics/four_group_eval_20261220/eval_four_group.py` 等
（`diagnostics/` 被 `.gitignore` 忽略，未纳入仓库；需要时可单独整理上传）。

## 备注

- 脚本来自交付包，未改动逻辑；`render_views.py` 需在 Blender 的 Python 环境里运行（依赖 `bpy`、`mathutils`），不是普通 Python 脚本。
- `evaluate_3d_simple.py` 只做指标计算，不负责对齐（对齐由外层 evaluate 脚本先做，产出 `aligned.glb` 并写 `render_config.json`）。
