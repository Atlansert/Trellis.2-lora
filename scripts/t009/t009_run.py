#!/usr/bin/env python3
"""T009 controlled oracle-SS x Shape-path ablation (8 keys x 4 arms = 32 mesh runs + eval).

Per (object, seed):
  1. one SS prediction (native occ64, logits saved) -> P support
  2. R support = T005 D64 (canonical reference occ64), same maxpool->32
  3. precompute cond_512 / cond_1024 once; capture RNG state after conds (torch/numpy/cuda)
  4. run 4 arms, each restoring the same RNG state before Shape sampling:
       P64-D : P support 64^3 -> shape 1024 direct
       R64-D : R support 64^3 -> shape 1024 direct
       P32-C : P support 32^3 -> shape 512->1024 cascade
       R32-C : R support 32^3 -> shape 512->1024 cascade
  5. geometry eval (T002/T006 protocol: F, CRel, IoU3) + T007 unified real-side metrics
Name: scripts/t009_run.py
"""
import os, sys, json, time, hashlib, argparse, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image

BASE = Path('/data/lzx/TRELLIS.2'); PKG = BASE / 'infer_package'
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / 'scripts')); sys.path.insert(0, str(BASE))
os.chdir(PKG)
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.modules.sparse import SparseTensor
from shape_adapter_recipe import resolve_shape_recipe
from inference import NORM, SS_STEPS, SHAPE_STEPS, TEX_STEPS, _sample_ss_with_native, to_glb
import inference as _inf

OUT = BASE / 'diagnostics/t009_ss_shape_oracle'
(OUT / 'runs').mkdir(parents=True, exist_ok=True)
PLAN = json.load(open(OUT / 'plan.json'))
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
KEYS = [(k['object'], k['seed']) for k in PLAN['keys']]
ARMS = ['P64-D', 'R64-D', 'P32-C', 'R32-C']


def sh(b):
    return hashlib.sha256(b).hexdigest()[:16]


def occ_to_coords(occ):
    # SparseTensor coords layout is (batch, x, y, z) -> (N, 4) int
    c = np.argwhere(occ).astype(np.int64)
    c4 = np.ascontiguousarray(np.concatenate([np.zeros((len(c), 1), np.int64), c], axis=1))
    return torch.from_numpy(c4).int().contiguous()


def rng_capture():
    return {'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def rng_restore(st):
    np.random.set_state(st['numpy']); torch.set_rng_state(st['torch_cpu'])
    if st['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(st['cuda'])


def rng_hash(st):
    h = hashlib.sha256(); h.update(st['torch_cpu'].numpy().tobytes())
    if st['cuda'] is not None:
        for t in st['cuda']: h.update(t.numpy().tobytes())
    h.update(st['numpy'][1].tobytes()); h.update(str(st['numpy'][2]).encode())
    return h.hexdigest()[:16]


def sample_cascade(p, lr_cond, cond, coords, lr_resolution, resolution, max_num_tokens=49152):
    flow_lr = p.models["shape_slat_flow_model_512"]; flow = p.models["shape_slat_flow_model_1024"]
    noise = SparseTensor(feats=torch.randn(coords.shape[0], flow_lr.in_channels).to(p.device), coords=coords)
    sp = {**p.shape_slat_sampler_params, **{"steps": SHAPE_STEPS}}
    if p.low_vram: flow_lr.to(p.device)
    slat = p.shape_slat_sampler.sample(flow_lr, noise, **lr_cond, **sp, verbose=True, tqdm_desc="shape LR").samples
    if p.low_vram: flow_lr.cpu()
    std = torch.tensor(p.shape_slat_normalization['std'])[None].to(slat.device)
    mean = torch.tensor(p.shape_slat_normalization['mean'])[None].to(slat.device)
    slat = slat * std + mean
    if p.low_vram:
        p.models['shape_slat_decoder'].to(p.device); p.models['shape_slat_decoder'].low_vram = True
    hr = p.models['shape_slat_decoder'].upsample(slat, upsample_times=4)
    if p.low_vram:
        p.models['shape_slat_decoder'].cpu(); p.models['shape_slat_decoder'].low_vram = False
    hr_res = resolution
    while True:
        qc = torch.cat([hr[:, :1], ((hr[:, 1:] + 0.5) / lr_resolution * (hr_res // 16)).int()], dim=1)
        clr = qc.unique(dim=0); ntok = int(clr.shape[0])
        if ntok < max_num_tokens or hr_res == 1024:
            if hr_res != resolution: print(f"token limit: resolution reduced to {hr_res}")
            break
        hr_res -= 128
    noise2 = SparseTensor(feats=torch.randn(clr.shape[0], flow.in_channels).to(p.device), coords=clr)
    if p.low_vram: flow.to(p.device)
    slat = p.shape_slat_sampler.sample(flow, noise2, **cond, **sp, verbose=True, tqdm_desc="shape HR").samples
    if p.low_vram: flow.cpu()
    std = torch.tensor(p.shape_slat_normalization['std'])[None].to(slat.device)
    mean = torch.tensor(p.shape_slat_normalization['mean'])[None].to(slat.device)
    slat = slat * std + mean
    info = {'lr_initial_tokens': int(coords.shape[0]), 'hr_upsample_tokens': int(hr.shape[0]),
            'cascade_final_tokens': ntok, 'cascade_final_resolution': int(hr_res),
            'cascade_lr_coords_hash16': sh(clr.cpu().numpy().astype(np.int16).tobytes()),
            'cascade_lr_noise_hash16': sh(noise.feats.detach().cpu().numpy().tobytes()),
            'cascade_hr_noise_hash16': sh(noise2.feats.detach().cpu().numpy().tobytes())}
    return slat, hr_res, info


def eval_metrics(glb, no, kd):
    """Geometry eval F/CRel/IoU3 (T002/T006 protocol) + T007 unified real-side metrics; writes geo/ and returns row delta."""
    from concurrent.futures import ThreadPoolExecutor
    DEMO = BASE / '三维模型质量评测Demo/评测程序'
    sys.path.insert(0, str(DEMO)); import evaluate_3d_simple as ev
    BLENDER = '/data/lzx/opt/blender-4.5.1-linux-x64/blender'
    from scipy.spatial import cKDTree
    ref = BASE / 'training_data/meshy_train_prepared_810/_glb' / (MAN[no]['sha'] + '.glb')
    gd = kd / 'geo'; gd.mkdir(exist_ok=True)
    rp = gd / 'results' / 'first.json'
    import itertools
    def rots():
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([1, -1], repeat=3):
                m = np.zeros((3, 3))
                for i in range(3): m[i, perm[i]] = signs[i]
                if round(np.linalg.det(m)) == 1: yield m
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
        import subprocess
        pr = subprocess.run([BLENDER, '-b', '--python', str(DEMO / 'render_views.py'), '--', str(gd / 'render_config.json')],
                            capture_output=True, text=True, timeout=600)
        if pr.returncode != 0 or 'RENDER_COMPLETE' not in pr.stdout: raise RuntimeError('blender failed')
        views = []
        for v in ['side', 'top', 'oblique']:
            for k in ('reference', 'generated'):
                with Image.open(gd / f'{k}_{v}.png') as im:
                    im.getchannel('A').point(lambda x: 255 if x > 0 else 0).save(gd / f'{k}_{v}_mask.png')
            views.append({'view_id': v, 'is_input_view': None, 'reference_image': f'reference_{v}.png', 'reference_mask': f'reference_{v}_mask.png',
                          'generated_image': f'generated_{v}.png', 'generated_mask': f'generated_{v}_mask.png'})
        samp = {'sample_id': 't009', 'category': 'train', 'input_mode': 'image', 'scenario': 'demo_render', 'reference_mesh': str(ref),
                'generated_mesh': 'aligned.glb', 'aligned': True, 'unit': 'unknown', 'views': views}
        (gd / 'manifest.json').write_text(json.dumps({'samples': [samp]}, indent=2))
        rp.parent.mkdir(parents=True, exist_ok=True)
        er = subprocess.run([sys.executable, str(DEMO / 'evaluate_3d_simple.py'), '--manifest', str(gd / 'manifest.json'), '--output', str(rp),
                             '--points', '50000', '--seed', '42', '--tolerance-fraction', '0.01', '--repeat', '2'],
                            capture_output=True, text=True, timeout=900)
        if er.returncode != 0 or not rp.is_file(): raise RuntimeError('evaluator failed')
    s = json.loads(rp.read_text())['samples'][0]; g = s['geometry']
    ious = [v['silhouette_iou'] for v in s['views'] if v.get('status') == 'ok']
    sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts' / 't007'))
    import t007_cascade_audit as t7
    a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
    r127 = a[..., 3] > 127; r204 = a[..., 3] > 204
    gn = gd / 'generated_side.png'
    g127 = t7.mask_of(gn, 127); g204 = t7.mask_of(gn, 204)
    def iou(x, y): return float((x & y).sum() / max(1, (x | y).sum()))
    A, _ = t7.prep_unified(g127); B, _ = t7.prep_unified(r127)
    iou127 = iou(A, B); Af, _ = t7.prep_unified(np.fliplr(g127)); iou_flip = iou(Af, B)
    A2, _ = t7.prep_unified(g204); B2, _ = t7.prep_unified(r204); iou204 = iou(A2, B2)
    A96 = t7.prep_96(g127); B96 = t7.prep_96(r127); iou96 = iou(A96, B96)
    glh = t7.lh_bbox(g127); rlh = t7.lh_bbox(r127)
    return {'F': float(g['fscore']), 'CRel': float(g['chamfer_relative']), 'IoU3': float(np.mean(ious)) if ious else 0.0,
            'gen_extents': [float(x) for x in gex], 'ref_extents': [float(x) for x in ex],
            'aspect_gen': float(gex.max() / max(1e-6, gex.min())), 'aspect_ref': float(ex.max() / max(1e-6, ex.min())),
            'iou_127': iou127, 'iou_127_flip': iou_flip, 'iou_main': max(iou127, iou_flip),
            'iou_204': iou204, 'iou_96': iou96,
            'gen_L_over_H': glh, 'ref_L_over_H': rlh,
            'L_over_H_abs_err': abs(glh - rlh) if glh and rlh else None,
            'gen_fg_area': int(g127.sum()), 'ref_fg_area': int(r127.sum())}


def support_metrics(occ, ref):
    inter = int((occ & ref).sum()); union = int((occ | ref).sum())
    return {'iou': inter / max(1, union), 'precision': inter / max(1, int(occ.sum())), 'recall': inter / max(1, int(ref.sum())),
            'count': int(occ.sum()), 'ref_count': int(ref.sum())}


def run_arm(p, no, seed, arm, occ64, occ32, coords64, coords32, cond_512, cond_1024, rng_state, rng_h, kd):
    ad = kd / arm
    ad.mkdir(parents=True, exist_ok=True)
    rowp = ad / 'row.json'
    if rowp.is_file():
        try:
            prev = json.loads(rowp.read_text())
            if prev.get('status') == 'success': return prev
        except Exception: pass
    glbs = sorted(ad.glob('*.glb'))
    glb = glbs[0] if glbs else None
    # restore the SAME captured RNG state for every arm (no re-seeding here); only support/path differ
    rng_restore(rng_state)
    p.shape_slat_normalization = getattr(p, "_shape_normalization", NORM["shape"])
    t0 = time.time()
    cascade_info = None
    try:
        with torch.inference_mode():
            if arm in ('P64-D', 'R64-D'):
                coords = coords64.to(p.device)
                shape_slat = p.sample_shape_slat(cond_1024, p.models["shape_slat_flow_model_1024"], coords, {"steps": SHAPE_STEPS})
                res = 1024; route = 'direct1024'
            else:
                coords = coords32.to(p.device)
                shape_slat, res, cascade_info = sample_cascade(p, cond_512, cond_1024, coords, 512, 1024)
                route = 'cascade512to1024'
            p._last_shape_resolution = int(res)
            p.shape_slat_normalization = {"mean": NORM["tex"]["mean"], "std": NORM["tex"]["std"]}
            torch.manual_seed(seed); np.random.seed(seed)
            tex_slat = p.sample_tex_slat(cond_1024, p.models["tex_slat_flow_model_1024"], shape_slat, {"steps": TEX_STEPS})
            p.shape_slat_normalization = getattr(p, "_shape_normalization", NORM["shape"])
            mesh = p.decode_latent(shape_slat, tex_slat, res)[0]
        verts_np = mesh.vertices.detach().cpu().numpy() if isinstance(mesh.vertices, torch.Tensor) else np.asarray(mesh.vertices)
        raw_stats = {'n_vertices': int(len(verts_np)), 'n_faces': int(len(mesh.faces)),
                     'extents': [float(x) for x in np.ptp(verts_np, 0)]}
        glb_path = ad / f'{no:03d}_side.glb'
        g = to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
                   attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5] * 3, [0.5] * 3],
                   texture_size=4096, remesh=True, remesh_band=2, remesh_project=0.95, remesh_cleanup=True,
                   decimation_target=1000000, taubin_iters=18, taubin_lam=0.5, taubin_mu=-0.53, implicit_t=2.0, verbose=False)
        g.export(str(glb_path))
        gen_sec = round(time.time() - t0, 1)
        m = eval_metrics(glb_path, no, ad)
        row = {'arm': arm, 'object': no, 'seed': seed, 'status': 'success', 'route': route,
               'ss_support': 'predicted' if arm.startswith('P') else 'reference',
               'shape_path': 'direct1024' if arm.endswith('D') else 'cascade512to1024',
               'ss_resolution': 64 if arm in ('P64-D', 'R64-D') else 32,
               'shape_resolution': int(res), 'support_coords': int(coords.shape[0]),
               'support_occ64': int(occ64.sum()), 'support_occ32': int(occ32.sum()),
               'support_hash64': sh(occ64.astype(np.uint8).tobytes()), 'support_hash32': sh(occ32.astype(np.uint8).tobytes()),
               'rng_state_hash': rng_h, 'gen_sec': gen_sec, 'total_sec': round(time.time() - t0, 1),
               'cascade_info': cascade_info, 'raw_mesh_stats': raw_stats,
               'glb': str(glb_path), 'glb_bytes': glb_path.stat().st_size, **m}
    except Exception as e:
        import traceback
        traceback.print_exc()
        row = {'arm': arm, 'object': no, 'seed': seed, 'status': 'error', 'error': repr(e), 'total_sec': round(time.time() - t0, 1)}
    rowp.write_text(json.dumps(row, ensure_ascii=False) + '\n')
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, default=4)
    ap.add_argument('--objects', default=''); ap.add_argument('--seeds', default='')
    a = ap.parse_args()
    torch.cuda.set_device(a.gpu); os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    recipe = resolve_shape_recipe(PKG, '')
    print('loading pipeline...', flush=True)
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(PKG / 'checkpoints'))
    pipe.to(torch.device(f'cuda:{a.gpu}'))
    pipe._shape_normalization = recipe['normalization']; pipe.low_vram = True
    (OUT / 'run_meta.json').write_text(json.dumps({
        'code_hash16': sh(Path(__file__).read_bytes() + Path(PKG / 'scripts' / 'inference.py').read_bytes()),
        'inference_py_sha16': sh(Path(PKG / 'scripts' / 'inference.py').read_bytes()),
        'weights': {'ss_weight': None, 'shape_weight': None, 'texture': str(PKG / 'adapters' / 'tex_r8_s5000.safetensors')},
        'steps': {'ss': SS_STEPS, 'shape': SHAPE_STEPS, 'tex': TEX_STEPS}}, indent=2) + '\n')
    keys = KEYS
    if a.objects: keys = [k for k in keys if str(k[0]) in a.objects.split(',')]
    if a.seeds: keys = [k for k in keys if str(k[1]) in a.seeds.split(',')]
    for no, seed in keys:
        kd = OUT / 'runs' / f'{no:03d}__s{seed}'; kd.mkdir(parents=True, exist_ok=True)
        # ---- predicted SS (once per key) ----
        ssp = kd / 'ss_support.json'
        if ssp.is_file():
            smeta = json.loads(ssp.read_text()); o64 = np.load(kd / 'pred_occ64.npy'); o32 = np.load(kd / 'pred_occ32.npy')
        else:
            print(f'[key {no} s{seed}] SS prediction...', flush=True)
            with Image.open(BASE / MAN[no]['side_path']) as src: img = src.copy()
            pre = pipe.preprocess_image(img, crop_scale=1.0)
            torch.manual_seed(seed); np.random.seed(seed)
            with torch.inference_mode():
                cond_ss = pipe.get_ss_cond([pre], 512)
                coords_s, occ64_t, logits = _sample_ss_with_native(pipe, cond_ss, 64, kd / 'ss')
            o64 = occ64_t[0, 0].detach().cpu().numpy().astype(bool)
            o32 = (torch.nn.functional.max_pool3d(occ64_t.float(), 2, 2, 0) > 0.5)[0, 0].detach().cpu().numpy().astype(bool)
            np.save(kd / 'pred_occ64.npy', o64); np.save(kd / 'pred_occ32.npy', o32)
            smeta = {'object': no, 'seed': seed, 'n_occ64': int(o64.sum()), 'n_occ32': int(o32.sum()),
                     'occ64_sha16': sh(o64.astype(np.uint8).tobytes()), 'occ32_sha16': sh(o32.astype(np.uint8).tobytes()),
                     'noise_sha16': (kd / 'ss' / 'ss_noise_sha256.txt').read_text().strip()[:16]}
            ssp.write_text(json.dumps(smeta, indent=2) + '\n')
        # ---- reference support (T005 D64) ----
        arr = np.load(BASE / f'diagnostics/t005_geometry_chain/arrays/{no:03d}.npz')
        r64 = arr['D64'].astype(bool)
        r32 = torch.nn.functional.max_pool3d(torch.from_numpy(r64).float()[None, None], 2, 2, 0).numpy()[0, 0] > 0.5
        # ---- conditions + RNG capture ----
        with Image.open(BASE / MAN[no]['side_path']) as src: img = src.copy()
        pre = pipe.preprocess_image(img, crop_scale=1.0)
        torch.manual_seed(seed); np.random.seed(seed)
        with torch.inference_mode():
            cond_512 = pipe.get_cond([pre], 512)
            cond_1024 = pipe.get_cond([pre], 1024)
        rng_state = rng_capture(); rng_h = rng_hash(rng_state)
        (kd / 'key_meta.json').write_text(json.dumps({
            'object': no, 'seed': seed, 'input': str(BASE / MAN[no]['side_path']), 'input_sha16': sh(Path(BASE / MAN[no]['side_path']).read_bytes()),
            'rng_state_hash16': rng_h,
            'P_occ64_n': int(o64.sum()), 'P_occ32_n': int(o32.sum()), 'P_occ64_sha16': sh(o64.astype(np.uint8).tobytes()),
            'R_occ64_n': int(r64.sum()), 'R_occ32_n': int(r32.sum()), 'R_occ64_sha16': sh(r64.astype(np.uint8).tobytes()),
            'P_vs_R_64': support_metrics(o64, r64), 'P_vs_R_32': support_metrics(o32, r32),
            'conds': 'cond_512/cond_1024 cached from clean pretrained SS+DINOv3, identical for all 4 arms'}, indent=2) + '\n')
        c64, c32 = occ_to_coords(o64), occ_to_coords(o32)
        r64c, r32c = occ_to_coords(r64), occ_to_coords(r32)
        for arm in ARMS:
            if arm.startswith('P'):
                occ64, occ32, c64_, c32_ = o64, o32, c64, c32
            else:
                occ64, occ32, c64_, c32_ = r64, r32, r64c, r32c
            if (kd / arm / 'row.json').is_file():
                try:
                    if json.loads((kd / arm / 'row.json').read_text()).get('status') == 'success':
                        print(f'  skip {no} s{seed} {arm}', flush=True); continue
                except Exception: pass
            r = run_arm(pipe, no, seed, arm, occ64, occ32, c64_, c32_, cond_512, cond_1024, rng_state, rng_h, kd)
            print(f'  [{no} s{seed}] {arm} status={r.get("status")} F={r.get("F")} iou_main={r.get("iou_main")} res={r.get("shape_resolution")} sup={r.get("support_coords")} t={r.get("total_sec")} err={r.get("error")}', flush=True)
    print('T009 RUN DONE', flush=True)


if __name__ == '__main__':
    sys.modules.setdefault('random', random)
    main()
