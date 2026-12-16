"""批量推理脚本：把 ../single_side/ 下的所有 PNG 逐个转成 3D。

流程：加载本地 checkpoints 的 pipeline → 逐张图 run(pipeline_type='1024')
→ 渲染转台视频（mp4）→ 导出 GLB，产物与输入图同目录。
"""
import os
# 指定使用的 GPU，按需修改
os.environ['CUDA_VISIBLE_DEVICES'] = '7'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import imageio, torch, glob
import numpy as np
from PIL import Image
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils import render_utils
from trellis2.renderers import EnvMap
import o_voxel

# 方案 A（2026-10-27）：depth/up 上限压缩。判据与实测见 diagnostics/ratio_clip_20261027/。
# SS+shape LoRA 生成的车体截面普遍偏厚（dl/ul 中位数 1.03，池内 GT 0.71），
# 这里对交付网格做 post-hoc 口径校正；不改权重，manifest 里记录 scale。
import sys as _sys
_sys.path.insert(0, os.path.join(SCRIPT_DIR := os.path.dirname(os.path.abspath(__file__)), 'scripts', 'utils'))
from ratio_clip import DEFAULT_RATIO, clip_depth, clip_glb_vertices


# 输入目录：脚本所在目录的上一级 single_side/
INPUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..', 'single_side'))
# 渲染用环境贴图：这里用 0.5 的常量灰环境（非 HDRI 文件）
envmap = EnvMap(torch.ones(256, 512, 3, dtype=torch.float32, device='cuda') * 0.5)

print('Loading model...')
# 从本地 checkpoints 目录加载（此处不是 Hugging Face 仓库名）
pipeline = Trellis2ImageTo3DPipeline.from_pretrained(os.path.join(SCRIPT_DIR, 'checkpoints'))
pipeline.cuda()
print('Model loaded!')

# 读取 ../single_side/ 下所有 PNG，忽略其他文件
images = sorted(glob.glob(os.path.join(INPUT_DIR, '*.png')) +
                glob.glob(os.path.join(INPUT_DIR, '*.PNG')))
if not images:
    print(f'[错误] {INPUT_DIR} 中没有 PNG 文件!')
    exit(1)

print(f'找到 {len(images)} 张 PNG 图片')

for img_path in images:
    # 逐张图：推理 → 渲染视频 → 导出 GLB，产物名取输入文件名
    name = os.path.splitext(os.path.basename(img_path))[0]

    print(f'Processing {name}...')
    image = Image.open(img_path)
    mesh = pipeline.run(image, pipeline_type='1024')[0]
    # 方案 A：先压一次，再在导出后的 GLB 上兜底再压一次（remesh 可能回弹）
    _v, _clip = clip_depth(mesh.vertices.detach().cpu().numpy(), DEFAULT_RATIO)
    if _clip['applied']:
        # FIX 2026-12-11: keep vertices on the original device (cuda).
        mesh.vertices = torch.from_numpy(_v).to(device=mesh.vertices.device, dtype=mesh.vertices.dtype)
    print(f"  ratio-clip(mesh): {_clip.get('depth_over_ref_before'):.3f} -> "
          f"{_clip.get('depth_over_ref_after'):.3f} (target {DEFAULT_RATIO})")
    # 简化网格以适配 nvdiffrast 的索引上限
    mesh.simplify(16777216)

    print(f'  Rendering video...')
    video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
    imageio.mimsave(os.path.join(INPUT_DIR, f'{name}.mp4'), video, fps=15)

    print(f'  Exporting GLB...')
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces,
        attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
        decimation_target=1000000, texture_size=4096,
        remesh=True, remesh_band=1, remesh_project=0, verbose=True,
    )
    _gv, _clip2 = clip_glb_vertices(np.asarray(glb.vertices, dtype=np.float64), DEFAULT_RATIO)
    if _clip2['applied']:
        glb.vertices = _gv
        print(f"  ratio-clip(glb): {_clip2['depth_over_ref_before']:.3f} -> "
              f"{_clip2['depth_over_ref_after']:.3f}")
    glb.export(os.path.join(INPUT_DIR, f'{name}.glb'))
    print(f'  Saved {INPUT_DIR}/{name}.glb + .mp4')

print('All done!')



