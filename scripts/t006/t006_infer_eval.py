#!/usr/bin/env python3
"""T006: stream inference + geometry evaluation for native 1024 / 1024_cascade / 1536_cascade.

Runs infer_package/scripts/inference.py with explicit --ss-weight/--shape-weight ""/--pipeline-type/--save-ss-dir,
then evaluates GLB vs Meshy proxy with the same fixed-frame Demo protocol as T002 (24-rotation align,
50k points, tolerance 0.01, 3 views), plus real-photo side projection metrics (T004 recipe).
Deletes heavy GLB/geo files after each job (keeps row.json + ss artifacts).
"""
import os, sys, json, subprocess, time, itertools, argparse, shutil, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy import ndimage

BASE = Path('/data/lzx/TRELLIS.2'); PKG = BASE / 'infer_package'
PY = '/home/test/miniconda3/envs/trellis2/bin/python'
INFER = PKG / 'scripts/inference.py'
DEMO = BASE / '三维模型质量评测Demo/评测程序'
sys.path.insert(0, str(DEMO)); import evaluate_3d_simple as ev
BLENDER = '/data/lzx/opt/blender-4.5.1-linux-x64/blender'
VIEWS = ['side', 'top', 'oblique']
OUT = BASE / 'diagnostics/t006_native1024'
(OUT / 'runs').mkdir(parents=True, exist_ok=True)
SEL = json.load(open(OUT / 'selection.json'))
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
IDIR = OUT / 'inputs'; IDIR.mkdir(exist_ok=True)
ALL_IDS = sorted(set(SEL['pilot_ids'] + SEL['confirmation_ids'] + [576, 769]))
for no in ALL_IDS:
    dst = IDIR / f'{no:03d}.png'; src = BASE / MAN[no]['side_path']
    if dst.exists() or dst.is_symlink(): dst.unlink()
    dst.symlink_to(src)

WEIGHTS = {'clean': '', 'A2500': str(BASE / 'results/t002_ss_A_2500/ckpts/denoiser_ema0.9999_step0002500.pt'),
           'B2500': str(BASE / 'results/t002_ss_B_2500/ckpts/denoiser_ema0.9999_step0002500.pt'),
           'M2500_100': str(BASE / 'results/t002_ss_M_2500/ckpts/denoiser_ema0.9999_step0002500.pt')}


def rots():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for i in range(3): m[i, perm[i]] = signs[i]
            if round(np.linalg.det(m)) == 1: yield m


def norm2d(m, long_px=80, canvas=96):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((canvas, canvas), bool)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape; s = long_px / max(w, h)
    nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
    arr = np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    c = np.zeros((canvas, canvas), bool); ox = (canvas - nw) // 2; oy = (canvas - nh) // 2
    c[oy:oy + nh, ox:ox + nw] = arr
    return c


def iou2(a, b):
    A = norm2d(a); B = norm2d(b)
    return float((A & B).sum() / max(1, (A | B).sum()))


def lh_of(m):
    ys, xs = np.nonzero(m)
    return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)) if len(xs) else None


def run_key(ptype, cond, no, seed):
    return f'{ptype}__{cond}__{no:03d}__s{seed}'


def job(args):
    ptype, cond, no, seed, gpu, keep = args
    d = OUT / 'runs' / run_key(ptype, cond, no, seed); d.mkdir(parents=True, exist_ok=True)
    rowp = d / 'row.json'
    if rowp.is_file():
        try:
            prev = json.loads(rowp.read_text())
            if 'error' not in prev: return prev
        except Exception: pass
    # inference resolves the input symlink, so output GLB is <resolved-stem>.glb (e.g. 019_side.glb)
    glbs = [g for g in sorted(d.glob('*.glb')) if g.stat().st_size > 1_000_000]
    glb = glbs[0] if glbs else d / f'{no:03d}.glb'
    ssdir = d / 'ss'
    # infer
    infer_sec = 0.0; p_rc = None
    if not (glb.is_file() and glb.stat().st_size > 1_000_000):
        cmd = [PY, str(INFER), '--image', str(IDIR / f'{no:03d}.png'), '--output-dir', str(d),
               '--ss-weight', WEIGHTS[cond], '--shape-weight', '', '--seed', str(seed),
               '--device', 'cuda', '--pipeline-type', ptype, '--save-ss-dir', str(ssdir)]
        env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; env['OMP_NUM_THREADS'] = '4'
        lf = d / 'infer.log'
        t0 = time.time()
        with lf.open('w') as f:
            f.write('CMD: ' + ' '.join(cmd) + '\n'); f.flush()
            p = subprocess.run(cmd, cwd=str(BASE), env=env, stdout=f, stderr=subprocess.STDOUT)
        infer_sec = round(time.time() - t0, 1); p_rc = p.returncode
        glbs = [g for g in sorted(d.glob('*.glb')) if g.stat().st_size > 1_000_000]
        glb = glbs[0] if glbs else d / f'{no:03d}.glb'
    if not (glb.is_file() and glb.stat().st_size > 1_000_000):
        row = {'pipeline_type': ptype, 'condition': cond, 'object': no, 'seed': seed,
               'error': f'infer_fail(rc={p_rc})', 'infer_sec': infer_sec}
        rowp.write_text(json.dumps(row, ensure_ascii=False) + '\n')
        return row
    # manifest details
    inf = json.loads((d / 'manifest.json').read_text())['results'][0] if (d / 'manifest.json').is_file() else {}
    # geometry eval (T002 protocol)
    ref = BASE / 'training_data/meshy_train_prepared_810/_glb' / (MAN[no]['sha'] + '.glb')
    gd = d / 'geo'; gd.mkdir(exist_ok=True)
    rp = gd / 'results' / 'first.json'
    try:
        if not rp.is_file():
            rm = ev.load_mesh(str(ref)); b = np.asarray(rm.bounds); ex = np.ptp(b, 0); ax = int(np.argmax(ex))
            center = b.mean(0).tolist(); ortho = float(max(ex) * 1.45)
            rpts = ev.surface_points(rm, 10000, 0); tree = cKDTree(rpts)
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
                    with Image.open(gd / f'{k}_{v}.png') as im: im.getchannel('A').point(lambda x: 255 if x > 0 else 0).save(gd / f'{k}_{v}_mask.png')
                views.append({'view_id': v, 'is_input_view': None, 'reference_image': f'reference_{v}.png', 'reference_mask': f'reference_{v}_mask.png',
                              'generated_image': f'generated_{v}.png', 'generated_mask': f'generated_{v}_mask.png'})
            samp = {'sample_id': 't006', 'category': 'train', 'input_mode': 'image', 'scenario': 'demo_render', 'reference_mesh': str(ref),
                    'generated_mesh': 'aligned.glb', 'aligned': True, 'unit': 'unknown', 'views': views}
            (gd / 'manifest.json').write_text(json.dumps({'samples': [samp]}, indent=2))
            rp.parent.mkdir(parents=True, exist_ok=True)
            er = subprocess.run([PY, str(DEMO / 'evaluate_3d_simple.py'), '--manifest', str(gd / 'manifest.json'), '--output', str(rp),
                                 '--points', '50000', '--seed', '42', '--tolerance-fraction', '0.01', '--repeat', '2'],
                                capture_output=True, text=True, timeout=900)
            if er.returncode != 0 or not rp.is_file(): raise RuntimeError('evaluator failed')
        s = json.loads(rp.read_text())['samples'][0]; g = s['geometry']
        ious = [v['silhouette_iou'] for v in s['views'] if v.get('status') == 'ok']
        gen_side = np.array(Image.open(gd / 'generated_side.png'))[..., 3] > 127
        pm = np.array(Image.open(MAN[no]['real_rgba']))[..., 3] > 204
        row = {'pipeline_type': ptype, 'condition': cond, 'object': no, 'seed': seed,
               'infer_sec': infer_sec,
               'ss_resolution': inf.get('ss_resolution'), 'shape_resolution': inf.get('shape_resolution'),
               'ss_coords': inf.get('ss_coords'), 'ss_coords64': inf.get('ss_coords64'), 'shape_token_count': inf.get('shape_token_count'),
               'F': float(g['fscore']), 'CRel': float(g['chamfer_relative']), 'IoU': float(np.mean(ious)) if ious else 0.0,
               'input_sil_iou': iou2(gen_side, pm), 'gen_side_L_over_H': lh_of(gen_side), 'photo_L_over_H': lh_of(pm),
               'gen_extents': [float(x) for x in gex], 'ref_extents': [float(x) for x in ex],
               'aspect_gen': float(gex.max() / max(1e-6, gex.min())), 'aspect_ref': float(ex.max() / max(1e-6, ex.min()))}
    except Exception as e:
        row = {'pipeline_type': ptype, 'condition': cond, 'object': no, 'seed': seed, 'error': repr(e), 'infer_sec': infer_sec}
    rowp.write_text(json.dumps(row, ensure_ascii=False) + '\n')
    # cleanup heavy artifacts (keep row + ss artifacts + small renders for a few)
    if not keep:
        for f in [glb, gd / 'aligned.glb']:
            if f.is_file(): f.unlink()
        for f in gd.glob('*.png'):
            if f.name.startswith(('reference_', 'generated_')) and 'side' not in f.name:
                f.unlink()
    return row


def run(jobs, workers, keep=False):
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(job, j): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result(); rows.append(r)
            msg = ('ERR ' + r['error']) if 'error' in r else ('F=%.4f IoU=%.4f sil=%.4f' % (r['F'], r['IoU'], r['input_sil_iou']))
            print(f'[{k}/{len(jobs)}] {r.get("pipeline_type")} {r.get("condition")} no={r.get("object")} seed={r.get("seed")} {msg}', flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=5)
    ap.add_argument('--mode', choices=['pilot_smoke', 'pilot', 'lora', 'confirm', 'parity1536', 'confirm_lora1024'], required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    if a.mode == 'pilot_smoke':
        jobs = [('1024', 'clean', SEL['pilot_ids'][0], 42, a.gpu, a.keep),
                ('1024_cascade', 'clean', SEL['pilot_ids'][0], 42, a.gpu, a.keep)]
    elif a.mode == 'pilot':
        jobs = [(pt, 'clean', no, s, a.gpu, a.keep) for pt in ['1024', '1024_cascade'] for no in SEL['pilot_ids'] for s in [42, 123]]
    elif a.mode == 'lora':
        jobs = [('1024', 'M2500_100', no, s, a.gpu, a.keep) for no in SEL['pilot_ids'] for s in [42, 123]]
    elif a.mode == 'parity1536':
        jobs = [('1536_cascade', 'clean', no, 42, a.gpu, a.keep) for no in [SEL['pilot_ids'][0], SEL['pilot_ids'][1]]]
    elif a.mode == 'confirm_lora1024':
        jobs = [('1024', 'M2500_100', no, s, a.gpu, a.keep) for no in SEL['confirmation_ids'] for s in [42, 123]]
    else:
        jobs = [('1024', 'clean', no, s, a.gpu, a.keep) for no in SEL['confirmation_ids'] for s in [42, 123]]
    rows = run(jobs, a.workers, a.keep)
    (OUT / f'run_summary_{a.mode}.json').write_text(json.dumps(rows, indent=2) + '\n')
    print('DONE', len(rows), flush=True)
