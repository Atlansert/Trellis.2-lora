#!/usr/bin/env python3
"""T008: independent confirmation of clean 1024_cascade (24 runs = 12 locked objects x seeds 42/123).

- inference via infer_package/scripts/inference.py with --pipeline-type 1024_cascade,
  --ss-weight "" --shape-weight "" --save-ss-dir (clean pretrained SS + pretrained Shape + tex r8)
- geometry F/CRel/IoU3 via the T002/T006 fixed-frame Demo protocol (24 rotations, 50k pts, tol 0.01)
- real-side silhouette via the T007 unified recipe (identical functions imported from scripts/t007)
- keeps full diagnostics: row.json, manifest.json, run_manifest.json, side/top/oblique RGBA PNGs,
  reference/gen extents, connectivity, mesh validity, infer.log, ss/ artifacts
- GPU generation attempts are hard-capped at 24 (no auto-retry beyond budget)
"""
import os, sys, json, subprocess, time, itertools, argparse, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = Path('/data/lzx/TRELLIS.2'); PKG = BASE / 'infer_package'
PY = '/home/test/miniconda3/envs/trellis2/bin/python'
INFER = PKG / 'scripts/inference.py'
DEMO = BASE / '三维模型质量评测Demo/评测程序'
sys.path.insert(0, str(DEMO)); import evaluate_3d_simple as ev
sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts' / 't007'))
import t007_cascade_audit as t7   # T007 locked unified recipe (prep_unified / mask_of / lh_bbox)
BLENDER = '/data/lzx/opt/blender-4.5.1-linux-x64/blender'
VIEWS = ['side', 'top', 'oblique']

OUT = BASE / 'diagnostics/t008_cascade_confirm'
(OUT / 'runs').mkdir(parents=True, exist_ok=True)
IDIR = OUT / 'inputs'; IDIR.mkdir(exist_ok=True)
SEL = json.load(open(OUT / 'confirmation_selection.json'))
CONF = SEL['objects']; SEEDS = SEL['seeds']
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
for no in CONF:
    dst = IDIR / f'{no:03d}.png'
    if not dst.exists(): dst.symlink_to(BASE / MAN[no]['side_path'])

RUNS_PER_KEY = 1  # one generation attempt per key; attempts tracked in state file


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def rots():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for i in range(3): m[i, perm[i]] = signs[i]
            if round(np.linalg.det(m)) == 1: yield m


def key_of(no, seed):
    return f'1024_cascade__clean__{no:03d}__s{seed}'


def run_key(no, seed):
    return OUT / 'runs' / key_of(no, seed)


def ref_alpha(no):
    a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
    return a[..., 3] > 127, a[..., 3] > 204


def unified(gen_png, no):
    """T007 identical recipe: alpha>127 main (flip-max main), alpha>204 sensitivity, 96^2 diagnostic, L/H."""
    g127 = t7.mask_of(gen_png, 127); g204 = t7.mask_of(gen_png, 204)
    r127, r204 = ref_alpha(no)
    A, _ = t7.prep_unified(g127); B, _ = t7.prep_unified(r127)
    def iou(a, b): return float((a & b).sum() / max(1, (a | b).sum()))
    iou127 = iou(A, B)
    Af, _ = t7.prep_unified(np.fliplr(g127))
    iou_flip = iou(Af, B)
    A2, _ = t7.prep_unified(g204); B2, _ = t7.prep_unified(r204)
    iou204 = iou(A2, B2)
    A2f, _ = t7.prep_unified(np.fliplr(g204)); iou204f = iou(A2f, B2)
    A96 = t7.prep_96(g127); B96 = t7.prep_96(r127)
    iou96 = iou(A96, B96)
    gen_lh = t7.lh_bbox(g127); ref_lh = t7.lh_bbox(r127)
    return {'iou_127': iou127, 'iou_127_flip': iou_flip, 'iou_main': max(iou127, iou_flip),
            'iou_204': iou204, 'iou_204_flip': iou204f, 'iou_204_main': max(iou204, iou204f),
            'iou_96': iou96,
            'gen_L_over_H': gen_lh, 'ref_L_over_H': ref_lh,
            'L_over_H_abs_err': abs(gen_lh - ref_lh) if gen_lh and ref_lh else None,
            'L_over_H_rel_err': ((gen_lh - ref_lh) / ref_lh) if gen_lh and ref_lh else None,
            'gen_fg_area': int(g127.sum()), 'ref_fg_area': int(r127.sum()),
            'gen_mask_empty': bool(g127.sum() == 0), 'ref_mask_empty': bool(r127.sum() == 0)}


def mesh_checks(glb):
    """mesh validity + connectivity on the exported GLB (CPU, trimesh)."""
    import trimesh
    try:
        m = trimesh.load(str(glb), force='mesh')
        V = np.asarray(m.vertices); F = np.asarray(m.faces)
        deg = F.reshape(-1)
        comp = trimesh.graph.connected_components(m.edges, min_len=1)
        sizes = sorted((len(c) for c in comp), reverse=True)
        return {'n_vertices': int(len(V)), 'n_faces': int(len(F)),
                'is_watertight': bool(m.is_watertight), 'is_winding_consistent': bool(m.is_winding_consistent),
                'has_nan': bool(np.isnan(V).any() or np.isinf(V).any()),
                'n_components': int(len(comp)), 'largest_component_vertex_frac': float(sizes[0] / max(1, len(V))) if sizes else None,
                'extents': [float(x) for x in np.ptp(V, 0)],
                'aspect_L_over_H': float(np.ptp(V, 0).max() / max(1e-9, np.ptp(V, 0).min()))}
    except Exception as e:
        return {'mesh_check_error': repr(e)}


def job(no, seed, gpu, keep=True):
    d = run_key(no, seed); d.mkdir(parents=True, exist_ok=True)
    rowp = d / 'row.json'
    if rowp.is_file():
        try:
            prev = json.loads(rowp.read_text())
            if 'error' not in prev and prev.get('status') == 'success': return prev
        except Exception: pass
    glb = None
    # ---- inference (only if no valid GLB yet) ----
    glbs = [g for g in sorted(d.glob('*.glb')) if g.stat().st_size > 1_000_000]
    glb = glbs[0] if glbs else None
    infer_sec = 0.0; p_rc = None
    if glb is None:
        ssdir = d / 'ss'
        cmd = [PY, str(INFER), '--image', str(IDIR / f'{no:03d}.png'), '--output-dir', str(d),
               '--ss-weight', '', '--shape-weight', '', '--seed', str(seed),
               '--device', 'cuda', '--pipeline-type', '1024_cascade', '--save-ss-dir', str(ssdir)]
        env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; env['OMP_NUM_THREADS'] = '4'
        t0 = time.time()
        with (d / 'infer.log').open('w') as f:
            f.write('CMD: ' + ' '.join(cmd) + '\n'); f.flush()
            p = subprocess.run(cmd, cwd=str(BASE), env=env, stdout=f, stderr=subprocess.STDOUT)
        infer_sec = round(time.time() - t0, 1); p_rc = p.returncode
        glbs = [g for g in sorted(d.glob('*.glb')) if g.stat().st_size > 1_000_000]
        glb = glbs[0] if glbs else None
    if glb is None:
        row = {'pipeline_type': '1024_cascade', 'condition': 'clean', 'object': no, 'seed': seed,
               'error': f'infer_fail(rc={p_rc})', 'infer_sec': infer_sec, 'status': 'failed'}
        rowp.write_text(json.dumps(row, ensure_ascii=False) + '\n')
        return row
    # ---- manifest details ----
    mf = json.loads((d / 'manifest.json').read_text()) if (d / 'manifest.json').is_file() else {}
    inf = mf.get('results', [{}])[0]
    rm = mf
    # ---- geometry eval (T002/T006 protocol) ----
    ref = BASE / 'training_data/meshy_train_prepared_810/_glb' / (MAN[no]['sha'] + '.glb')
    gd = d / 'geo'; gd.mkdir(exist_ok=True)
    rp = gd / 'results' / 'first.json'
    try:
        if not rp.is_file():
            rm_ = ev.load_mesh(str(ref)); b = np.asarray(rm_.bounds); ex = np.ptp(b, 0); ax = int(np.argmax(ex))
            center = b.mean(0).tolist(); ortho = float(max(ex) * 1.45)
            rpts = ev.surface_points(rm_, 10000, 0); tree = cKDTree(rpts)
            gm = ev.load_mesh(str(glb)); gpts = ev.surface_points(gm, 10000, 0)
            gb = np.asarray(gm.bounds); gex = np.ptp(gb, 0)
            cand = []
            for m in rots():
                rp2 = gpts @ m.T; s = float(ex[ax] / np.ptp(rp2, 0)[ax]); t = b.mean(0) - rp2.mean(0) * s
                al = rp2 * s + t; a = tree.query(al, k=1)[0]; bb = cKDTree(al).query(rpts, k=1)[0]
                cand.append((float((a.mean() + bb.mean()) / 2), m, s, t))
            _, m, s, t = min(cand, key=lambda r: r[0]); M = np.eye(4); M[:3, :3] = s * m; M[:3, 3] = t
            aligned = gm.copy(); aligned.apply_transform(M); ap = gd / 'aligned.glb'; ap.write_bytes(aligned.export(file_type='glb'))
            cfg = {'reference': str(ref), 'generated': str(ap), 'center': center, 'ortho_scale': ortho, 'directory': str(gd)}
            (gd / 'render_config.json').write_text(json.dumps(cfg, indent=2))
            pr = subprocess.run([BLENDER, '-b', '--python', str(DEMO / 'render_views.py'), '--', str(gd / 'render_config.json')],
                                capture_output=True, text=True, timeout=600)
            if pr.returncode != 0 or 'RENDER_COMPLETE' not in pr.stdout: raise RuntimeError('blender failed')
            views = []
            for v in VIEWS:
                for k in ('reference', 'generated'):
                    with Image.open(gd / f'{k}_{v}.png') as im:
                        im.getchannel('A').point(lambda x: 255 if x > 0 else 0).save(gd / f'{k}_{v}_mask.png')
                views.append({'view_id': v, 'is_input_view': None, 'reference_image': f'reference_{v}.png', 'reference_mask': f'reference_{v}_mask.png',
                              'generated_image': f'generated_{v}.png', 'generated_mask': f'generated_{v}_mask.png'})
            samp = {'sample_id': 't008', 'category': 'train', 'input_mode': 'image', 'scenario': 'demo_render', 'reference_mesh': str(ref),
                    'generated_mesh': 'aligned.glb', 'aligned': True, 'unit': 'unknown', 'views': views}
            (gd / 'manifest.json').write_text(json.dumps({'samples': [samp]}, indent=2))
            rp.parent.mkdir(parents=True, exist_ok=True)
            er = subprocess.run([PY, str(DEMO / 'evaluate_3d_simple.py'), '--manifest', str(gd / 'manifest.json'), '--output', str(rp),
                                 '--points', '50000', '--seed', '42', '--tolerance-fraction', '0.01', '--repeat', '2'],
                                capture_output=True, text=True, timeout=900)
            if er.returncode != 0 or not rp.is_file(): raise RuntimeError('evaluator failed')
        s = json.loads(rp.read_text())['samples'][0]; g = s['geometry']
        ious = [v['silhouette_iou'] for v in s['views'] if v.get('status') == 'ok']
        gen_side = gd / 'generated_side.png'
        um = unified(gen_side, no)
        mc = mesh_checks(glb)
        row = {'pipeline_type': '1024_cascade', 'condition': 'clean', 'object': no, 'seed': seed, 'status': 'success',
               'infer_sec': infer_sec,
               'infer_manifest': {'pipeline_type': rm.get('pipeline', {}).get('pipeline_type'),
                                  'ss_weight': rm.get('ss_weight'), 'adapters': {k: (v.get('path') if isinstance(v, dict) else v) for k, v in rm.get('adapters', {}).items()}},
               'ss_resolution': inf.get('ss_resolution'), 'shape_resolution': inf.get('shape_resolution'),
               'ss_coords': inf.get('ss_coords'), 'ss_coords64': inf.get('ss_coords64'),
               'shape_token_count': inf.get('shape_token_count'),
               'glb': str(glb), 'glb_bytes': glb.stat().st_size,
               'F': float(g['fscore']), 'CRel': float(g['chamfer_relative']), 'IoU3': float(np.mean(ious)) if ious else 0.0,
               'gen_extents': [float(x) for x in gex], 'ref_extents': [float(x) for x in ex],
               'aspect_gen': float(gex.max() / max(1e-6, gex.min())), 'aspect_ref': float(ex.max() / max(1e-6, ex.min())),
               'mesh': mc, **um}
    except Exception as e:
        row = {'pipeline_type': '1024_cascade', 'condition': 'clean', 'object': no, 'seed': seed,
               'status': 'error', 'error': repr(e), 'infer_sec': infer_sec, 'glb': str(glb)}
    rowp.write_text(json.dumps(row, ensure_ascii=False) + '\n')
    # keep GLB + side/top/oblique PNGs + geo results; remove aligned/big intermediates only if not keep
    if not keep:
        for f in [gd / 'aligned.glb']:
            if f.is_file(): f.unlink()
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=4)
    ap.add_argument('--mode', choices=['dry', 'smoke', 'all'], required=True)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    keys = [(no, s) for no in CONF for s in SEEDS]
    if a.mode == 'dry':
        print(json.dumps({'n_keys': len(keys), 'keys': [key_of(no, s) for no, s in keys],
                          'pipeline_type': '1024_cascade', 'ss_resolution_target': 32, 'shape_target': 1024,
                          'seeds': SEEDS, 'objects': CONF}, indent=1))
        sys.exit(0)
    if a.mode == 'smoke':
        r = job(CONF[0], SEEDS[0], a.gpu)
        print('SMOKE', r.get('status'), 'F', r.get('F'), 'iou_main', r.get('iou_main'), 'infer_sec', r.get('infer_sec'), 'error', r.get('error'))
        sys.exit(0 if r.get('status') == 'success' else 1)
    # all 24 (smoke key is skipped if already done with success)
    rows = []
    for no, s in keys:
        r = job(no, s, a.gpu)
        rows.append(r)
        print(f'[{len(rows)}/{len(keys)}] {key_of(no,s)} status={r.get("status")} F={r.get("F")} iou_main={r.get("iou_main")} t={r.get("infer_sec")}', flush=True)
    (OUT / 'confirm_rows.json').write_text(json.dumps(rows, indent=2) + '\n')
    print('DONE', len(rows), 'success', sum(1 for r in rows if r.get('status') == 'success'))
