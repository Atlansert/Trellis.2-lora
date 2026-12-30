#!/usr/bin/env python3
"""T005: build stage_metrics.csv, stage_attribution.json, quantization_sanity.json, overlays from stage_raw.json."""
import json, csv, os
from pathlib import Path
import numpy as np
import trimesh, open3d as o3d
from PIL import Image
from scipy import ndimage

BASE = Path('/data/lzx/TRELLIS.2')
OUT = BASE / 'diagnostics/t005_geometry_chain'
rows = json.load(open(OUT / 'stage_raw.json'))
SEL = json.load(open(BASE / 'diagnostics/t003_ss_diagnosis/selection.json'))
VAL = set(SEL['val_ids']); TRAIN = set(SEL['train_ids'])
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}

STAGES = ['G_proj', 'V32', 'S', 'E64', 'D64', 'E32', 'D32']
# --- stage_metrics.csv: one row per (object, stage) with proj & ratio & counts ---
with (OUT / 'stage_metrics.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['object', 'split', 'group', 'stage', 'source', 'grid', 'n_vox', 'ext_d', 'ext_l', 'ext_u', 'L_over_H',
                'W_over_H', 'proj_iou_vs_photo', 'proj_precision', 'proj_recall', 'proj_chamfer_px',
                'proj_L_over_H_gen', 'proj_L_over_H_photo', 'proj_L_over_H_err', 'L_over_H_vertex_norm'])
    for r in rows:
        no = r['object']; g = r['group']
        q = r['quant']
        g_ext = q['G']
        # stage rows
        def emit(stage, source, grid, n, ext, lh, wh, proj):
            w.writerow([no, r['split'], g, stage, source, grid, n, ext[0], ext[1], ext[2], f'{lh:.4f}', f'{wh:.4f}',
                        f"{proj['iou']:.4f}", f"{proj['precision']:.4f}", f"{proj['recall']:.4f}",
                        ('' if proj['chamfer_px'] is None else f"{proj['chamfer_px']:.3f}"),
                        f"{proj['gen_L_over_H']:.4f}" if proj['gen_L_over_H'] else '', f"{proj['ref_L_over_H']:.4f}",
                        f"{proj['L_over_H_err']:+.4f}" if proj['L_over_H_err'] is not None else '',
                        f"{g_ext['L_over_H']:.4f}"])
        # G: mesh vertex extents (norm)
        emit('G', 'canonical mesh vertices (norm)', 'continuous', None, [round(x, 4) for x in q['G']['ext_norm']],
             q['G']['L_over_H'], q['G']['W_over_H'], r['proj']['G_proj'])
        emit('V64', 'direct surface voxelization of G', '64^3', r['n_V64'],
             r['pairs']['E64_V64']['ext_a'], r['pairs']['E64_V64']['L_over_H_a'], r['pairs']['E64_V64']['W_over_H_a'], r['proj']['V64'])
        emit('V32', 'direct surface voxelization of G', '32^3', r['n_V32'], q['V32']['ext'], q['V32']['L_over_H'], q['V32']['W_over_H'], r['proj']['V32'])
        emit('S', 'shape-latent active support', '64^3', r['n_S'], r['pairs']['E64_S']['ext_b'], r['pairs']['E64_S']['L_over_H_b'], r['pairs']['E64_S']['W_over_H_b'],
             {'iou': float('nan'), 'precision': float('nan'), 'recall': float('nan'), 'chamfer_px': None, 'gen_L_over_H': None, 'ref_L_over_H': r['proj']['E64']['ref_L_over_H'], 'L_over_H_err': None})
        emit('E64', 'SS encoder input (production canon_coords->rot180)', '64^3', r['n_E64'], r['pairs']['E64_D64']['ext_a'], r['pairs']['E64_D64']['L_over_H_a'], r['pairs']['E64_D64']['W_over_H_a'], r['proj']['E64'])
        emit('D64', 'decoder(stored canonical SS latent)>0', '64^3', r['n_D64'], r['pairs']['E64_D64']['ext_b'], r['pairs']['E64_D64']['L_over_H_b'], r['pairs']['E64_D64']['W_over_H_b'], r['proj']['D64'])
        emit('E32', 'maxpool2 of E64', '32^3', int(r['n_E64'] and 0) or 0, q['E32']['ext'], q['E32']['L_over_H'], q['E32']['W_over_H'], r['proj']['E32'])
        emit('D32', 'maxpool2 of D64 = T003 ref occ', '32^3', 0, q['D32']['ext'], q['D32']['L_over_H'], q['D32']['W_over_H'], r['proj']['D32'])
print('stage_metrics.csv rows', sum(1 for _ in open(OUT / 'stage_metrics.csv')) - 1)

# --- stage_attribution.json ---
def mmean(vals): return float(np.mean(vals)) if vals else None
def sumstat(vals):
    a = np.array(vals)
    return {'mean': float(a.mean()), 'median': float(np.median(a)), 'std': float(a.std(ddof=1)) if len(a) > 1 else None}

def by_group(sub):
    return sub

attr = {'schema': 't005.stage_attribution.v1',
        'objects': [r['object'] for r in rows],
        'n_val': len([r for r in rows if r['split'] == 'val']), 'n_train': len([r for r in rows if r['split'] == 'train']),
        'note': 'All means use the same object set; val12 and train6 reported separately. Contributions are descriptive, not additive causal.',
        'identity_checks': {
            'E64_eq_D64': sum(1 for r in rows if r['pairs']['E64_D64']['iou'] == 1.0),
            'E64_eq_V64': sum(1 for r in rows if r['pairs']['E64_V64']['iou'] == 1.0),
            'E32_eq_D32': sum(1 for r in rows if r['pairs']['E32_D32']['iou'] == 1.0),
            'E32_eq_V32p': sum(1 for r in rows if r['pairs']['E32_V32p']['iou'] == 1.0),
            'D32_eq_t003_ref': sum(1 for r in rows if r['D32_vs_t003_ref'] is True),
            'E64_eq_S_exact': sum(1 for r in rows if r['E64_S_exact']),
            'E64_S_symdiff_total': sum(r['E64_S_symdiff'] for r in rows),
            'reencode_mse_max': max(r['reencode_mse'] for r in rows),
            'reencode_max_abs': max(r['reencode_max'] for r in rows),
        },
        'proj_iou_vs_photo': {}, 'proj_L_over_H_err': {}, 'proj_chamfer': {}, 'thr_sensitivity': {}}
for split, sub in [('val12', [r for r in rows if r['split'] == 'val']), ('train6', [r for r in rows if r['split'] == 'train']),
                   ('fault2', [r for r in rows if r['split'] == 'fault']), ('all20', rows)]:
    attr['proj_iou_vs_photo'][split] = {}
    for st in ['proxy_render', 'G_proj', 'V64', 'E64', 'D64', 'E32', 'D32']:
        xs = [r['proj'][st]['iou'] for r in sub if r['proj'].get(st)]
        attr['proj_iou_vs_photo'][split][st] = {'n': len(xs), **sumstat(xs)} if xs else None
    attr['proj_L_over_H_err'][split] = {}
    attr['proj_chamfer'][split] = {}
    for st in ['G_proj', 'E64', 'E32']:
        xs = [r['proj'][st]['L_over_H_err'] for r in sub if r['proj'].get(st) and r['proj'][st]['L_over_H_err'] is not None]
        cs = [r['proj'][st]['chamfer_px'] for r in sub if r['proj'].get(st) and r['proj'][st]['chamfer_px'] is not None]
        attr['proj_L_over_H_err'][split][st] = {'n': len(xs), **sumstat(xs)} if xs else None
        attr['proj_chamfer'][split][st] = {'n': len(cs), **sumstat(cs)} if cs else None

# stage-to-stage 3D
for split, sub in [('val12', [r for r in rows if r['split'] == 'val']), ('all20', rows)]:
    for k in ['E64_D64', 'E64_S', 'E64_E32up', 'E64_V64', 'E32_D32', 'E32_V32p']:
        v = [r['pairs'][k]['iou'] for r in sub]
        attr.setdefault('pairs3d', {}).setdefault(split, {})[k] = {'n': len(v), **sumstat(v)}
# threshold sensitivity (val12)
for th in ['-1.0', '-0.5', '0.25', '0.5', '1.0']:
    xs = [r['thr_sensitivity'][th]['iou_vs_E64'] for r in rows if r['split'] == 'val' and th in r['thr_sensitivity']]
    cnt = [r['thr_sensitivity'][th]['count'] for r in rows if r['split'] == 'val' and th in r['thr_sensitivity']]
    attr['thr_sensitivity'][th] = {'n_val': len(xs), 'mean_iou_vs_E64': mmean(xs), 'mean_count': mmean(cnt)}

# group-level (val12) by near-dup group: E64->D64->D32 proj and L/H err
grp = {}
for gk in sorted(set(r['group'] for r in rows if r['split'] == 'val')):
    sub = [r for r in rows if r['split'] == 'val' and r['group'] == gk]
    grp[str(gk)] = {'objects': [r['object'] for r in sub], 'n': len(sub),
                    'proj_E64': mmean([r['proj']['E64']['iou'] for r in sub]),
                    'proj_E32': mmean([r['proj']['E32']['iou'] for r in sub]),
                    'proj_render': mmean([r['proj']['proxy_render']['iou'] for r in sub if r['proj'].get('proxy_render')]),
                    'ext_H64': [r['pairs']['E64_D64']['ext_a'][2] for r in sub],
                    'L_over_H_err_E64': mmean([r['proj']['E64']['L_over_H_err'] for r in sub]),
                    'L_over_H_err_E32': mmean([r['proj']['E32']['L_over_H_err'] for r in sub])}
attr['by_group_val12'] = grp
(OUT / 'stage_attribution.json').write_text(json.dumps(attr, indent=2) + '\n')
print('stage_attribution.json written')

# --- quantization_sanity.json ---
def voxbox(dims, res):
    dims = np.array(dims, float); s = 0.99999 / dims.max(); dd = dims * s
    box = trimesh.creation.box(extents=dd)
    vv = np.clip(np.asarray(box.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(np.asarray(box.faces)))
    g = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, voxel_size=1 / res, min_bound=(-.5, -.5, -.5), max_bound=(.5, .5, .5))
    c = np.array([q.grid_index for q in g.get_voxels()]); e = c.max(0) - c.min(0) + 1
    return {'ext': e.tolist(), 'L_over_H': float(e[1] / e[2]), 'W_over_H': float(e[0] / e[2])}
qs = {'schema': 't005.quantization_sanity.v1',
      'note': 'Synthetic axis-aligned boxes voxelized with the same open3d within_bounds algorithm; true L/H and W/H are dims[1]/dims[2], dims[0]/dims[2]. Shows 32^3 quantization error.',
      'boxes': [], 'observed_val12': {}}
for dims in [[10, 52, 12], [10, 60, 10], [14, 52, 16], [6, 60, 8], [10, 40, 20], [12, 58, 12]]:
    rec = {'dims': dims, 'true_L_over_H': dims[1] / dims[2], 'true_W_over_H': dims[0] / dims[2]}
    for res in [32, 64]:
        rec[f'res{res}'] = voxbox(dims, res)
    qs['boxes'].append(rec)
# observed val12: 32-grid axis counts & short-axis voxel error
for split, sub in [('val12', [r for r in rows if r['split'] == 'val'])]:
    ext32 = [r['quant']['E32']['ext'] for r in sub]
    Hs = [e[2] for e in ext32]; Ws = [e[0] for e in ext32]
    qs['observed_val12'] = {'ext32': ext32, 'H_voxels': sorted(set(Hs)), 'W_voxels': sorted(set(Ws)),
                            'one_voxel_rel_change_H': [1.0 / h for h in sorted(set(Hs))],
                            'one_voxel_rel_change_W': [1.0 / w for w in sorted(set(Ws))]}
# actual short-axis voxel counts vs vertex W/H
qs['observed_val12']['mean_vertex_L_over_H'] = mmean([r['quant']['G']['L_over_H'] for r in sub])
qs['observed_val12']['mean_E64_L_over_H'] = mmean([r['pairs']['E64_D64']['L_over_H_a'] for r in sub])
qs['observed_val12']['mean_E32_L_over_H'] = mmean([r['quant']['E32']['L_over_H'] for r in sub])
qs['observed_val12']['mean_vertex_W_over_H'] = mmean([r['quant']['G']['W_over_H'] for r in sub])
qs['observed_val12']['mean_E32_W_over_H'] = mmean([r['quant']['E32']['W_over_H'] for r in sub])
(OUT / 'quantization_sanity.json').write_text(json.dumps(qs, indent=2) + '\n')
print('quantization_sanity.json written')

# --- overlays: photo mask, proxy render, E64 proj, E32 proj for 2 positive & 2 negative group objects ---
def norm2d(m, long_px=80, canvas=96):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((canvas, canvas), bool)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape; s = long_px / max(w, h)
    nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
    arr = np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    c = np.zeros((canvas, canvas), bool); ox = (canvas - nw) // 2; oy = (canvas - nh) // 2
    c[oy:oy + nh, ox:ox + nw] = arr; return c
def proj_img(occ): return np.flipud(occ.any(axis=0).T)
for no in [7, 36, 57, 100]:
    z = np.load(OUT / 'arrays' / f'{no:03d}.npz')
    pm = np.array(Image.open(MAN[no]['real_rgba']))[..., 3] > 204
    rp = BASE / f'diagnostics/t002_pairing_audit/eval_stream/gen_rgb/pretrained/s0/seed42/{no:03d}/geo/reference_side.png'
    rm = np.array(Image.open(rp))[..., 3] > 127 if rp.is_file() else None
    panels = [norm2d(pm), norm2d(proj_img(z['E64'])), norm2d(proj_img(z['E32']))]
    if rm is not None: panels.insert(1, norm2d(rm))
    H = 96; W = 96
    canvas = np.full((H * len(panels), W * 2 + 8, 3), 20, np.uint8)
    for i, p in enumerate(panels):
        for ch in range(3): canvas[i * H:(i + 1) * H, :W, ch] = p * 255
        ov = np.zeros((H, W, 3), np.uint8) + 20
        a = panels[0]; b = p
        ov[a & b] = (255, 255, 255); ov[b & ~a] = (255, 60, 60); ov[a & ~b] = (60, 120, 255)
        canvas[i * H:(i + 1) * H, W + 8:, :] = ov
    Image.fromarray(canvas).save(OUT / 'overlays' / f'obj{no:03d}_photo_render_E64_E32.png')
print('overlays written')
