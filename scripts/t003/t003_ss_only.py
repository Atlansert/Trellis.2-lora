#!/usr/bin/env python3
"""T003 Stage 2: SS-only diagnostics (bounded, no training, no shape/texture inference).

Conditions (rank 8; effective LoRA multiplier = alpha/rank):
  clean pretrained (no LoRA)                 scale 0
  A@2500, B@2500                             scale 1.0
  M@1250, M@2500                             scale 0.25 / 0.5 / 1.0
Objects: 12 grouped-val + 6 train (from selection.json, seed 20261228); 3 seeds 42/123/2026.
Parity: 2 objects seed42: clean (no LoRA) vs LoRA-loaded ckpt with lora_up zeroed (scale 0).
Domain diag: 6 val objects x {clean, B@2500@1.0, M@2500@1.0} x seed42 with C studio RGBA input.
Fault: 769, 576 x {clean, M@2500@1.0} x seed42.
Outputs: coords npz + metrics json per run; summary json; reference occupancy npz.
"""
import argparse, json, hashlib, time, sys, os
from pathlib import Path
import numpy as np
import torch

BASE = Path('/data/lzx/TRELLIS.2')
PKG = BASE / 'infer_package'
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / 'scripts')); sys.path.insert(0, str(BASE))
os.chdir(PKG)  # relative model paths in pipeline.json (models/dinov3, checkpoints/...) resolve from infer_package
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.modules.lora import apply_lora_to_linear_layers, LoRALinear
from trellis2.utils.image_preprocessing import prepare_condition_image
from inference_contract import TARGETS, checked_load, validate_lora
from shape_adapter_recipe import resolve_shape_recipe
from PIL import Image

OUT = BASE / 'diagnostics/t003_ss_diagnosis'
OUT.mkdir(parents=True, exist_ok=True)
REF_DIR = OUT / 'ref_occ'; REF_DIR.mkdir(exist_ok=True)
COORD_DIR = OUT / 'coords'; COORD_DIR.mkdir(exist_ok=True)
META_DIR = OUT / 'runs'; META_DIR.mkdir(exist_ok=True)

SEL = json.load(open(OUT / 'selection.json'))
VAL_IDS = SEL['val_ids']; TRAIN_IDS = SEL['train_ids']
OBJ_IDS = sorted(VAL_IDS + TRAIN_IDS)
DOMAIN_IDS = SEL['domain_diag_ids']
FAULT_IDS = SEL['fault_ids']
SEEDS = [42, 123, 2026]
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
CKPT = {(a, s): BASE / f'results/t002_ss_{a}_2500/ckpts/denoiser_ema0.9999_step{s:07d}.pt'
        for a in ['A', 'B', 'M'] for s in [1250, 2500]}
# condition name -> (ckpt key or None, scale)
CONDITIONS = {
    'clean': (None, 0.0),
    'A2500': (('A', 2500), 1.0),
    'B2500': (('B', 2500), 1.0),
    'M1250_025': (('M', 1250), 0.25), 'M1250_050': (('M', 1250), 0.5), 'M1250_100': (('M', 1250), 1.0),
    'M2500_025': (('M', 2500), 0.25), 'M2500_050': (('M', 2500), 0.5), 'M2500_100': (('M', 2500), 1.0),
}
PARITY_CONDS = ['clean', 'M1250_000', 'M2500_000']   # zero-increment path: LoRA loaded, lora_up zeroed
PARITY_IDS = OBJ_IDS[:2]
DOMAIN_CONDS = ['clean', 'B2500', 'M2500_100']
FAULT_CONDS = ['clean', 'M2500_100']
CODE_VERSION = 't003_ss_only_v1'


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(Path(PKG / 'scripts/inference.py').read_bytes())
    h.update(Path(PKG / 'trellis2/pipelines/trellis2_image_to_3d.py').read_bytes())
    return h.hexdigest()[:16]


def input_path(no, mode):
    if mode == 'rgb':
        return BASE / MAN[no]['side_path']
    if mode == 'studio':
        return BASE / MAN[no]['render_c512_rgba']
    return BASE / MAN[no]['real_rgba']


def occupancy_from_coords(coords, res=32):
    occ = np.zeros((res, res, res), dtype=bool)
    if len(coords):
        c = coords[:, 1:4].astype(int)
        ok = np.all((c >= 0) & (c < res), axis=1)
        occ[c[ok, 0], c[ok, 1], c[ok, 2]] = True
    return occ


def ref_occupancy(no):
    p = REF_DIR / f'{no:03d}.npz'
    if p.is_file():
        with np.load(p) as z: return z['occ'].astype(bool)
    sha = MAN[no]['sha']
    lp = BASE / f'training_data/meshy_train_prepared_810_leftcanon/ss_latents_canon/{sha}.npz'
    with np.load(lp, allow_pickle=False) as z:
        lat = torch.from_numpy(z['mean' if 'mean' in z.files else 'z'])[None]
    dec = pipe.models['sparse_structure_decoder']
    was_cpu = next(dec.parameters()).device.type == 'cpu'
    dec.to(pipe.device)
    with torch.inference_mode():
        out = dec(lat.to(pipe.device).to(next(dec.parameters()).dtype))
        occ = out > 0
        occ = torch.nn.functional.max_pool3d(occ.float(), 2, 2, 0) > 0.5
        occ = occ[0, 0].cpu().numpy().astype(bool)
    if was_cpu: dec.cpu()
    np.savez_compressed(p, occ=occ)
    return occ


def metrics(occ, ref, no, mode):
    inter = int((occ & ref).sum()); union = int((occ | ref).sum())
    iou = inter / max(1, union)
    prec = inter / max(1, int(occ.sum())); rec = inter / max(1, int(ref.sum()))
    cnt_rel = (int(occ.sum()) - int(ref.sum())) / max(1, int(ref.sum()))
    def cc(a):
        from scipy import ndimage
        lab, n = ndimage.label(a, structure=np.ones((3, 3, 3), dtype=int))
        if n == 0: return 0, 0.0
        sizes = np.bincount(lab.ravel())[1:]
        return int(n), float(sizes.max() / max(1, a.sum()))
    ncc, maxcc = cc(occ); nrcc, _ = cc(ref)
    # axis extents: raw (depth=0, length=1, up=2)
    def ext(a):
        idx = np.argwhere(a)
        if len(idx) == 0: return np.array([1, 1, 1], float)
        return (idx.max(0) - idx.min(0) + 1).astype(float)
    eo, er = ext(occ), ext(ref)
    lh_o = eo[1] / max(1e-9, eo[2]); wh_o = eo[0] / max(1e-9, eo[2])
    lh_r = er[1] / max(1e-9, er[2]); wh_r = er[0] / max(1e-9, er[2])
    # 2D side projection (length x up) vs input silhouette mask (bbox-normalized to 32x32)
    proj = occ.any(axis=0).astype(np.uint8)  # (length, up)
    def norm2d(m, size=32):
        ys, xs = np.nonzero(m)
        if len(xs) == 0: return np.zeros((size, size), bool)
        m2 = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return np.array(Image.fromarray((m2 * 255).astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)) > 127
    pn = norm2d(proj)
    ip = input_path(no, mode)
    im = Image.open(ip)
    if im.mode == 'RGBA':
        a = np.array(im.getchannel('A')); m = a > 204
    else:
        a = np.array(im.convert('RGB')); m = a.min(2) < 245
    inm = norm2d(m)
    sil_iou = float((pn & inm).sum() / max(1, (pn | inm).sum()))
    # best proper-rotation IoU of occ vs ref (24 proper rotations of the 32^3 grid, no scaling/translation)
    import itertools
    best_rot = 0.0; best_occ = occ
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3), int)
            for i in range(3): M[i, perm[i]] = signs[i]
            if round(np.linalg.det(M)) != 1: continue
            rot = np.transpose(occ, perm)
            for ax in range(3):
                if signs[ax] < 0: rot = np.flip(rot, axis=ax)
            inter = int((rot & ref).sum()); union = int((rot | ref).sum())
            sc = inter / max(1, union)
            if sc > best_rot: best_rot, best_occ = sc, rot
    ea = ext(best_occ)
    lh_a = ea[1] / max(1e-9, ea[2]); wh_a = ea[0] / max(1e-9, ea[2])
    return {'iou': iou, 'precision': prec, 'recall': rec, 'occ_count': int(occ.sum()), 'ref_count': int(ref.sum()),
            'count_rel_err': cnt_rel, 'n_comp': ncc, 'max_comp_frac': maxcc, 'ref_n_comp': nrcc,
            'L_over_H_raw': float(lh_o), 'W_over_H_raw': float(wh_o),
            'L_over_H': float(lh_a), 'W_over_H': float(wh_a), 'ref_L_over_H': float(lh_r), 'ref_W_over_H': float(wh_r),
            'L_over_H_rel': float(lh_a / lh_r - 1), 'W_over_H_rel': float(wh_a / wh_r - 1),
            'side_proj_iou_vs_input': sil_iou, 'best_rot_iou': float(best_rot)}


def run_key(cond, no, seed, mode):
    return f'{cond}__{no:03d}__s{seed}__{mode}'


def run_done(cond, no, seed, mode):
    return (COORD_DIR / (run_key(cond, no, seed, mode) + '.npz')).is_file() and (META_DIR / (run_key(cond, no, seed, mode) + '.json')).is_file()


def main():
    global pipe
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=5)
    ap.add_argument('--only', default=None, help='comma-separated condition names')
    ap.add_argument('--max-runs', type=int, default=10000)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.device == 'cuda': torch.cuda.set_device(a.gpu)
    print('Loading pipeline...', flush=True)
    recipe = resolve_shape_recipe(PKG, '')
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(PKG / 'checkpoints'))
    pipe.to(torch.device(a.device if a.device == 'cpu' else f'cuda:{a.gpu}'))
    if a.device == 'cpu' and getattr(pipe, 'image_cond_model', None) is not None:
        # DinoV3FeatureExtractor.__call__ hardcodes .cuda(); CPU smoke uses same math on CPU
        from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
        class _CpuDino(DinoV3FeatureExtractor):
            def to(self, *a, **k): self.model.to('cpu'); return self
            def cpu(self, *a, **k): self.model.to('cpu'); return self
            def cuda(self, *a, **k): return self
            @torch.no_grad()
            def __call__(self, image):
                if isinstance(image, torch.Tensor):
                    t = image
                elif isinstance(image, list):
                    from PIL import Image as _I
                    ims = [i.resize((self.image_size, self.image_size), _I.LANCZOS) for i in image]
                    ims = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in ims]
                    t = torch.stack([torch.from_numpy(x).permute(2, 0, 1).float() for x in ims])
                else:
                    raise ValueError(type(image))
                t = self.transform(t)
                return self.extract_features(t)
        pipe.image_cond_model = _CpuDino(pipe.image_cond_model.model_name, image_size=pipe.image_cond_model.image_size)
    if a.device == 'cpu' and pipe.rembg_model is not None:
        # BiRefNet.__call__ hardcodes .to('cuda'); for CPU smoke provide same math on CPU
        class _CpuRembg:
            def __init__(self, inner):
                self.inner = inner
            def to(self, *a, **k): return self
            def cpu(self, *a, **k): return self
            def cuda(self, *a, **k): return self
            def __call__(self, image):
                import torch as T
                from torchvision import transforms as _tv
                size = image.size
                x = self.inner.transform_image(image).unsqueeze(0).to('cpu')
                with T.no_grad():
                    preds = self.inner.model.to('cpu')(x)[-1].sigmoid().cpu()
                pred = preds[0].squeeze()
                pil = _tv.ToPILImage()(pred)
                mask = pil.resize(size)
                out = image.copy(); out.putalpha(mask)
                return out
        pipe.rembg_model = _CpuRembg(pipe.rembg_model)
    pipe._shape_normalization = recipe['normalization']
    pipe.low_vram = True
    ss_model = pipe.models['sparse_structure_flow_model']
    decoder = pipe.models['sparse_structure_decoder']
    # build task list: (cond, no, seed, mode)
    tasks = []
    for cond in CONDITIONS:
        for no in OBJ_IDS:
            for seed in SEEDS:
                tasks.append((cond, no, seed, 'rgb'))
    # parity: zero-increment path (M1250/M2500 with lora_up zeroed); clean comes from main matrix
    for cond in PARITY_CONDS[1:]:
        for no in PARITY_IDS:
            tasks.append((cond, no, 42, 'rgb'))
    # domain diag: C studio RGBA input
    for cond in DOMAIN_CONDS:
        for no in DOMAIN_IDS:
            tasks.append((cond, no, 42, 'studio'))
    # fault ids
    for cond in FAULT_CONDS:
        for no in FAULT_IDS:
            tasks.append((cond, no, 42, 'rgb'))
    if a.only:
        allowed = set(a.only.split(','))
        tasks = [t for t in tasks if t[0] in allowed or (t[0].endswith('_000') and t[0].rsplit('_', 1)[0] in allowed)]
    if a.smoke:
        tasks = [t for t in tasks if t[0] in ('clean', 'M2500_100', 'M2500_000') and t[1] in (VAL_IDS[0],) and t[2] == 42]
    todo = [t for t in tasks if not run_done(*t)][:a.max_runs]
    print(f'tasks total={len(tasks)} todo={len(todo)}', flush=True)

    # condition -> loader function
    lora_applied = [False]
    cur_cond = None
    lora_info = {'replaced': None}

    def unwrap_lora():
        # replace LoRALinear with plain nn.Linear(weight,bias copied from frozen base) -> exact clean pretrained
        for name, module in list(ss_model.named_modules()):
            if isinstance(module, LoRALinear):
                parent_name, _, child = name.rpartition('.')
                parent = ss_model.get_submodule(parent_name) if parent_name else ss_model
                lin = torch.nn.Linear(module.in_features, module.out_features, bias=module.bias is not None,
                                      device=module.weight.device, dtype=module.weight.dtype)
                with torch.no_grad():
                    lin.weight.copy_(module.weight)
                    if module.bias is not None: lin.bias.copy_(module.bias)
                setattr(parent, child, lin)

    def set_condition(cond):
        nonlocal cur_cond
        if cond == cur_cond: return
        if cond == 'clean':
            if lora_applied:
                unwrap_lora()
                lora_applied[0] = False
            cur_cond = cond
            print('[cond] clean (no LoRA)', flush=True)
            return
        if not lora_applied[0]:
            lora_info['replaced'] = apply_lora_to_linear_layers(ss_model, TARGETS, rank=8, alpha=8.0, dropout=0.0)
            lora_applied[0] = True
        if cond.endswith('_000'):
            step = 1250 if '1250' in cond else 2500
            key = ('M', step); scale = 0.0
        else:
            key, scale = CONDITIONS[cond]
        ckpt = CKPT[key]
        st = torch.load(ckpt, map_location='cpu', weights_only=True, mmap=True)
        # reset runtime alpha/scale to the training values before strict adapter validation
        for m_ in ss_model.modules():
            if isinstance(m_, LoRALinear):
                m_.alpha = 8.0; m_.scale = 1.0
        validate_lora(ss_model, lora_info['replaced'], st, 8, 8.0, 0.0)  # declared training rank/alpha
        lora_state = {k: v for k, v in st.items() if 'lora_' in k}
        sd = ss_model.state_dict()
        missing = [k for k in lora_state if k not in sd]
        if missing: raise RuntimeError(f'ckpt keys not in model: {missing[:3]}')
        ss_model.load_state_dict(lora_state, strict=False)
        n = 0
        for m in ss_model.modules():
            if isinstance(m, LoRALinear):
                m.alpha = 8.0 * scale if scale > 0 else 8.0
                m.scale = float(scale) if scale > 0 else 0.0
                n += 1
        if scale == 0.0:
            with torch.no_grad():
                for m in ss_model.modules():
                    if isinstance(m, LoRALinear):
                        m.lora_up.weight.zero_()
        print(f'[cond] {cond} ckpt={ckpt.name} scale={scale} layers={n}', flush=True)
        cur_cond = cond

    # cache cond per (no, mode)
    cond_cache = {}

    def get_cond(no, mode):
        key = (no, mode)
        if key in cond_cache: return cond_cache[key]
        ip = input_path(no, mode)
        with Image.open(ip) as source:
            image = source.copy()
        pre = pipe.preprocess_image(image, crop_scale=1.0)
        with torch.inference_mode():
            c = pipe.get_ss_cond([pre], 512)
        cond_cache[key] = c
        return c

    # reference occupancy for all objects
    for no in sorted(set(OBJ_IDS + DOMAIN_IDS + FAULT_IDS)):
        ref_occupancy(no)

    # run
    for i, (cond, no, seed, mode) in enumerate(todo, 1):
        set_condition(cond)
        c = get_cond(no, mode)
        torch.manual_seed(seed); np.random.seed(seed)
        with torch.inference_mode():
            coords = pipe.sample_sparse_structure(c, 32, 1, {'steps': a.steps})
        coords = coords.cpu().numpy().astype(np.int16)
        occ = occupancy_from_coords(coords)
        ref = ref_occupancy(no)
        m = metrics(occ, ref, no, mode)
        k = run_key(cond, no, seed, mode)
        np.savez_compressed(COORD_DIR / (k + '.npz'), coords=coords, occ=occ)
        if cond.endswith('_000'):
            ckey, sc = ('M', 1250 if '1250' in cond else 2500), 0.0
            ckpt_str = str(CKPT[ckey])
        elif cond in CONDITIONS:
            ckey, sc = CONDITIONS[cond]; ckpt_str = str(CKPT[ckey]) if ckey else None
        else:
            ckey, sc, ckpt_str = None, 0.0, None
        meta = {'condition': cond, 'object': no, 'seed': seed, 'input_mode': mode,
                'input_path': str(input_path(no, mode)), 'input_sha16': sha_file(input_path(no, mode))[:16],
                'ss_weight': ckpt_str, 'scale': sc, 'lora_layers': int(len(lora_info['replaced'] or [])),
                'steps': a.steps, 'device': a.device,
                'n_coords': int(len(coords)), 'code_version': CODE_VERSION, 'code_hash': code_hash(),
                'metrics': m, 'finished_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        (META_DIR / (k + '.json')).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
        print(f'[{i}/{len(todo)}] {cond} no={no} seed={seed} mode={mode} coords={len(coords)} iou={m["iou"]:.4f} rot={m["best_rot_iou"]:.4f}', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
