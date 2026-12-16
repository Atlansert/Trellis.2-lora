"""方案 A：长度轴归一下的深度轴 span 上限（post-hoc 各向异性压薄）。

诊断结论（2026-10-27）：生成网格的 depth/length 中位数 1.03，而池内 GT 是 0.71；
data_test 三物体上 005=1.07、006=1.07、001=2.00，全部高于 GT(0.66~0.72)。
本模块把 depth span 压到 `ratio * length_span`，沿 depth 轴围绕自身中心做各向异性缩放，
不改手性、不改其他两轴，因此是纯粹的「口径校正」，不参与训练。

坐标契约：raw 轴 (depth, length, up) = (index0, index1, index2)；GLB = (x, z, -y)，
即 raw depth 对应 GLB x 轴。
"""
import json
import numpy as np

AXIS_NAMES = ('depth', 'length', 'up')
DEFAULT_RATIO = 0.85


def spans(v):
    v = np.asarray(v, dtype=np.float64)
    return (v.max(0) - v.min(0))


def ratio_by_length(v, eps=1e-12):
    s = spans(v)
    return s / max(s[1], eps)


def clip_depth(v, ratio=DEFAULT_RATIO, depth_axis=0, ref_axis=2):
    """把 depth(dl) span 压到 <= ratio*up(ul) span —— 判据是「截面」，不是「对长轴」。

    池内 GT：dl/ul 中位数 0.71（min 0.60 / max 0.83）；生成网格 dl/ul 中位数 1.03。
    ref_axis=2 即 up 轴；不要用 length 轴做参照，否则 1300 物体的长宽比差异会吞掉判据。
    返回 (vertices, report)。"""
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all():
        return v, {'applied': False, 'reason': 'non-finite vertices'}
    s = spans(v)
    if s[ref_axis] <= 0 or s[depth_axis] <= 0:
        return v, {'applied': False, 'reason': 'degenerate axis'}
    target = ratio * s[ref_axis]
    dl_before = s[depth_axis] / s[ref_axis]
    if s[depth_axis] <= target:
        return v, {'applied': False, 'depth_over_ref_before': dl_before,
                   'depth_over_ref_after': dl_before, 'target_ratio': ratio, 'scale': 1.0}
    k = target / s[depth_axis]
    out = v.copy()
    c = 0.5 * (out[:, depth_axis].min() + out[:, depth_axis].max())
    out[:, depth_axis] = c + (out[:, depth_axis] - c) * k
    s2 = spans(out)
    return out, {'applied': True, 'depth_over_ref_before': dl_before,
                 'depth_over_ref_after': s2[depth_axis] / s2[ref_axis],
                 'target_ratio': ratio, 'scale': k,
                 'spans_before': s.tolist(), 'spans_after': s2.tolist()}


def clip_glb_vertices(gv, ratio=DEFAULT_RATIO):
    """GLB 顶点上的等价实现。

    FIX 2026-12-11: o_voxel.to_glb maps raw(depth,length,up) -> GLB(depth,up,-length)
    via axis1<-axis2, axis2<-axis1.  Hence raw up (the reference axis) is GLB axis 1,
    not axis 2. 之前的 ref_axis=2 实际参照 length，导致兜底裁剪失效。
    """
    return clip_depth(np.asarray(gv, dtype=np.float64), ratio=ratio, depth_axis=0, ref_axis=1)


def _main():
    import argparse
    ap = argparse.ArgumentParser(description='clip depth/length span of a mesh (npz vertices or glb)')
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--ratio', type=float, default=DEFAULT_RATIO)
    ap.add_argument('--json', default=None, help='write report json here')
    a = ap.parse_args()
    if a.input.endswith('.npz'):
        z = np.load(a.input)
        v = z['vertices']
        v2, rep = clip_depth(v, a.ratio)
        np.savez_compressed(a.output, vertices=v2, faces=z['faces'])
    else:
        import trimesh
        m = trimesh.load(a.input, process=False)
        v2, rep = clip_glb_vertices(m.vertices, a.ratio)
        m.vertices = v2
        m.export(a.output)
    rep = dict(rep)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == '__main__':
    _main()
