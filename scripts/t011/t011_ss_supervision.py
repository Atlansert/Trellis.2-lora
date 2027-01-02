#!/usr/bin/env python3
"""T011 step 3: CPU SS64 supervision quality across all 810 assets (production E64 from GLB + cached Shape support S).

E64 = canon_coords(glb) -> rot180 (identical to T005 production recipe; E64==D64 verified 20/20 in T005).
S   = cached shape latent active coords (64^3, uint8) for all 810.
R32 = maxpool2(E64); E64/D64 semantics = surface-support occupancy (not solid fill).
No GPU, no re-encoding, no latent rebuild, no reference leakage, no 816-820 reading (not in manifest).
"""
import os, sys, csv, json, time, hashlib
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
import trimesh, open3d as o3d
from PIL import Image
from scipy import ndimage

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t011_data_supervision_audit'
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts/t007'))
from data_toolkit.canonical_frame import native_gltf_to_internal
import t007_cascade_audit as t7
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
INV = {int(r['no']): r for r in csv.DictReader(open(OUT / 'inventory.csv')) if r['no']}
RES = 64; CENTER = 31.5


def canon_coords(glb):
    obj = trimesh.load(glb, force='mesh')
    V = np.asarray(obj.vertices, float); F = np.asarray(obj.faces, np.int32)
    v = native_gltf_to_internal(V, 90)
    lo = v.min(0); hi = v.max(0); c = (lo + hi) / 2; span = (hi - lo).max(); v = (v - c) / span
    vv = np.clip(v, -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(F))
    g = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, voxel_size=1 / RES, min_bound=(-.5, -.5, -.5), max_bound=(.5, .5, .5))
    return np.array([q.grid_index for q in g.get_voxels()], dtype=np.int64)


def rot180(c):
    a = np.deg2rad(180); cs, sn = np.cos(a), np.sin(a)
    d = c[:, 0].astype(float) - CENTER; l = c[:, 1].astype(float) - CENTER
    o = c.astype(float).copy(); o[:, 0] = cs * d + sn * l + CENTER; o[:, 1] = -sn * d + cs * l + CENTER
    return np.clip(np.rint(o).astype(int), 0, 63)


def to_occ(c, res):
    o = np.zeros((res, res, res), bool)
    if len(c): o[c[:, 0], c[:, 1], c[:, 2]] = True
    return o


def pool32(o):
    import torch
    return (torch.nn.functional.max_pool3d(torch.from_numpy(o.astype(np.float32))[None, None], 2, 2, 0) > 0.5)[0, 0].numpy()


def ext(a):
    idx = np.argwhere(a)
    if len(idx) == 0: return [1, 1, 1]
    return (idx.max(0) - idx.min(0) + 1).astype(int).tolist()


def proj_iou_photo(occ, no):
    """side projection IoU vs cached real RGBA alpha>127 (T007/T009 unified recipe, flip-max)."""
    a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
    r = a[..., 3] > 127
    img = np.flipud(occ.any(axis=0).T)
    A, _ = t7.prep_unified(img); B, _ = t7.prep_unified(r)
    def io(x, y): return float((x & y).sum() / max(1, (x | y).sum()))
    o = io(A, B); f = io(t7.prep_unified(np.fliplr(img))[0], B)
    glh = t7.lh_bbox(img); rlh = t7.lh_bbox(r)
    return {'iou_main': max(o, f), 'iou_orig': o, 'gen_L_over_H': glh, 'ref_L_over_H': rlh,
            'L_over_H_abs_err': abs(glh - rlh) if glh and rlh else None,
            'FH': float((np.flipud(occ.any(axis=0).T).astype(int) & r.astype(int)).sum())}  # placeholder overwritten below


def proj_iou_mask(occ, ref_mask):
    img = np.flipud(occ.any(axis=0).T)
    A = t7.prep_unified(img)[0]; B = t7.prep_unified(ref_mask)[0]
    def io(x, y): return float((x & y).sum() / max(1, (x | y).sum()))
    o = io(A, B); f = io(t7.prep_unified(np.fliplr(img))[0], B)
    return {'iou_main': max(o, f), 'iou_orig': o}


def main():
    rows = []
    t0 = time.time()
    for no in sorted(MAN):
        m = MAN[no]; sha = m['sha']
        glb = BASE / 'training_data/meshy_train_prepared_810/_glb' / f'{sha}.glb'
        c = rot180(canon_coords(glb))
        E64 = to_occ(c, 64); E32 = pool32(E64)
        sp = BASE / f'training_data/meshy810_shape_leftcanon_1024/shape_latents/shape_enc_next_dc_f16c32_fp16_1024/{sha}.npz'
        Sc = np.load(sp, allow_pickle=False)['coords'].astype(int)
        S64 = to_occ(Sc, 64)
        # E64 vs S64
        tp = int((E64 & S64).sum()); fp = int((E64 & ~S64).sum()); fn = int((S64 & ~E64).sum())
        # extents / ratios / projections
        e64 = ext(E64); e32 = ext(E32)
        r = np.array(Image.open(BASE / m['real_rgba']).convert('RGBA'))
        r127 = r[..., 3] > 127
        p64 = proj_iou_mask(E64, r127); p32 = proj_iou_mask(E32, r127)
        glh64 = t7.lh_bbox(np.flipud(E64.any(axis=0).T)); glh32 = t7.lh_bbox(np.flipud(E32.any(axis=0).T)); rlh = t7.lh_bbox(r127)
        lab, ncomp = ndimage.label(E64, structure=np.ones((3,3,3), int))
        sz = np.bincount(lab.ravel())[1:]
        rec = {'no': no, 'sha16': sha[:16], 'split': m['split'], 'group': INV[no]['group'],
               'E64_count': int(E64.sum()), 'S64_count': int(S64.sum()), 'E32_count': int(E32.sum()),
               'E64_S64_iou': tp / max(1, tp + fp + fn), 'E64_S64_fp': fp, 'E64_S64_fn': fn,
               'E64_ext': e64, 'E32_ext': e32,
               'E64_L_over_H': e64[1] / e64[2], 'E64_W_over_H': e64[0] / e64[2],
               'E32_L_over_H': e32[1] / e32[2], 'E32_W_over_H': e32[0] / e32[2],
               'photo_L_over_H': rlh,
               'E64_L_over_H_abs_err': abs(glh64 - rlh) if glh64 and rlh else None,
               'E32_L_over_H_abs_err': abs(glh32 - rlh) if glh32 and rlh else None,
               'E64_photo_iou_main': p64['iou_main'], 'E64_photo_iou_orig': p64['iou_orig'],
               'E32_photo_iou_main': p32['iou_main'], 'E32_photo_iou_orig': p32['iou_orig'],
               'E64_top_proj': float((E64.any(2) & S64.any(2)).sum() / max(1, (E64.any(2) | S64.any(2)).sum())),
               'E64_end_proj': float((E64.any(1) & S64.any(1)).sum() / max(1, (E64.any(1) | S64.any(1)).sum())),
               'E64_ncomp26': int(ncomp), 'E64_max_comp_frac': float(sz.max() / max(1, E64.sum())) if len(sz) else 0.0,
               'manifest_iou_direct': m['iou_direct'], 'supervision_source': 'E64=canon_coords(glb)->rot180; S64=cached shape_latent coords'}
        rows.append(rec)
        if no % 100 == 0: print(f'  {no}/809 elapsed {time.time()-t0:.0f}s', flush=True)
    fn = list(rows[0].keys())
    with (OUT / 'ss_supervision_quality.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
        for r in rows: w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    for split in ['train', 'val']:
        q = [r for r in rows if r['split'] == split]
        print(split, 'n', len(q),
              'E64_photo_iou mean %.4f med %.4f' % (np.mean([r['E64_photo_iou_main'] for r in q]), np.median([r['E64_photo_iou_main'] for r in q])),
              'E32_photo_iou mean %.4f' % np.mean([r['E32_photo_iou_main'] for r in q]),
              'E64_S64_iou mean %.4f' % np.mean([r['E64_S64_iou'] for r in q]),
              'E64_LH_err med %.3f' % np.median([r['E64_L_over_H_abs_err'] for r in q]),
              'E32_LH_err med %.3f' % np.median([r['E32_L_over_H_abs_err'] for r in q]),
              'elapsed %.0fs' % (time.time()-t0))


if __name__ == '__main__':
    main()
