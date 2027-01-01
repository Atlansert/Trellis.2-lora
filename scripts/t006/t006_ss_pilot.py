#!/usr/bin/env python3
"""T006 3.1: SS-only pilot at native 64^3 for 6 pilot objects x 2 seeds x 4 conditions.

Per run: one SS sampling pass (clean / A2500 / B2500 / M2500_100), saves occ64, pooled occ32,
latent, noise hash, coords; computes open-set diagnostics vs T005 D64/D32 reference and photo.
Uses the same preprocessing / DINOv3 / sampler / seed protocol as the deployment entry.
"""
import os, sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image

BASE = Path('/data/lzx/TRELLIS.2'); PKG = BASE / 'infer_package'
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / 'scripts')); sys.path.insert(0, str(BASE))
os.chdir(PKG)
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.modules.lora import apply_lora_to_linear_layers, LoRALinear
from inference_contract import TARGETS, validate_lora
from shape_adapter_recipe import resolve_shape_recipe

OUT = BASE / 'diagnostics/t006_native1024'
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'ss_pilot').mkdir(exist_ok=True)
SEL = json.load(open(OUT / 'selection.json'))
PILOT = SEL['pilot_ids']; SEEDS = [42, 123]
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
CKPT = {('A', 2500): BASE / 'results/t002_ss_A_2500/ckpts/denoiser_ema0.9999_step0002500.pt',
        ('B', 2500): BASE / 'results/t002_ss_B_2500/ckpts/denoiser_ema0.9999_step0002500.pt',
        ('M', 2500): BASE / 'results/t002_ss_M_2500/ckpts/denoiser_ema0.9999_step0002500.pt'}
CONDS = {'clean': None, 'A2500': ('A', 2500), 'B2500': ('B', 2500), 'M2500_100': ('M', 2500)}
SS_STEPS = 12


def sha16(p):
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest() if Path(p).is_file() else None
    return h[:16] if h else None


def norm2d(m, long_px=80, canvas=96, bottom=False):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((canvas, canvas), bool)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape; s = long_px / max(w, h)
    nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
    arr = np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    c = np.zeros((canvas, canvas), bool)
    ox = (canvas - nw) // 2; oy = (canvas - 1 - nh) if bottom else (canvas - nh) // 2
    c[oy:oy + nh, ox:ox + nw] = arr
    return c


def proj_img(occ):
    return np.flipud(occ.any(axis=0).T)


def cmp2d(gen, ref):
    a = norm2d(gen); b = norm2d(ref)
    inter = int((a & b).sum()); union = int((a | b).sum())
    from scipy import ndimage
    st = np.ones((3, 3), bool)
    da = a & ~ndimage.binary_erosion(a, structure=st); db = b & ~ndimage.binary_erosion(b, structure=st)
    dta = ndimage.distance_transform_edt(~da); dtb = ndimage.distance_transform_edt(~db)
    cham = float((dtb[da].mean() + dta[db].mean()) / 2.0) if da.any() and db.any() else None
    def lh(m):
        ys, xs = np.nonzero(m)
        return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)) if len(xs) else None
    return {'iou': inter / max(1, union), 'precision': inter / max(1, int(a.sum())), 'recall': inter / max(1, int(b.sum())),
            'chamfer_px': cham, 'gen_L_over_H': lh(a), 'ref_L_over_H': lh(b),
            'L_over_H_err': (lh(a) - lh(b)) if lh(a) and lh(b) else None}


def ext(a):
    idx = np.argwhere(a)
    if len(idx) == 0: return np.array([1, 1, 1], int)
    return (idx.max(0) - idx.min(0) + 1).astype(int)


def metrics3d(a, b, cc=False):
    from scipy import ndimage
    inter = int((a & b).sum()); union = int((a | b).sum())
    ea, eb = ext(a), ext(b)
    d = {'iou': inter / max(1, union), 'precision': inter / max(1, int(a.sum())), 'recall': inter / max(1, int(b.sum())),
         'count_a': int(a.sum()), 'count_b': int(b.sum()),
         'count_rel_err': (int(a.sum()) - int(b.sum())) / max(1, int(b.sum())),
         'ext_a': ea.tolist(), 'ext_b': eb.tolist(),
         'L_over_H_a': float(ea[1] / ea[2]), 'W_over_H_a': float(ea[0] / ea[2]),
         'L_over_H_b': float(eb[1] / eb[2]), 'W_over_H_b': float(eb[0] / eb[2]),
         'L_over_H_err': float(ea[1] / ea[2] - eb[1] / eb[2]), 'W_over_H_err': float(ea[0] / ea[2] - eb[0] / eb[2])}
    if cc:
        st = np.ones((3, 3, 3), int)
        for nm, occ in [('a', a), ('b', b)]:
            lab, n = ndimage.label(occ, structure=st)
            frac = 0.0
            if n:
                sz = np.bincount(lab.ravel())[1:]; frac = float(sz.max() / max(1, occ.sum()))
            d[f'n_comp_{nm}'] = int(n); d[f'max_comp_frac_{nm}'] = frac
    return d


def run_key(cond, no, seed):
    return f'{cond}__{no:03d}__s{seed}'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, default=5); ap.add_argument('--only', default=None); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    torch.cuda.set_device(a.gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    print('Loading pipeline...', flush=True)
    recipe = resolve_shape_recipe(PKG, '')
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(PKG / 'checkpoints'))
    pipe.to(torch.device(f'cuda:{a.gpu}'))
    pipe._shape_normalization = recipe['normalization']
    pipe.low_vram = True
    ss_model = pipe.models['sparse_structure_flow_model']
    decoder = pipe.models['sparse_structure_decoder']
    conds = list(CONDS)
    if a.only: conds = [c for c in conds if c in a.only.split(',')]
    jobs = [(c, no, s) for c in conds for no in PILOT for s in SEEDS]
    if a.smoke: jobs = jobs[:2]
    lora_applied = [False]; cur = None; lora_rep = {'r': None}

    def unwrap():
        for name, mod in list(ss_model.named_modules()):
            if isinstance(mod, LoRALinear):
                pn, _, ch = name.rpartition('.'); parent = ss_model.get_submodule(pn) if pn else ss_model
                lin = torch.nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None,
                                      device=mod.weight.device, dtype=mod.weight.dtype)
                with torch.no_grad():
                    lin.weight.copy_(mod.weight)
                    if mod.bias is not None: lin.bias.copy_(mod.bias)
                setattr(parent, ch, lin)

    def set_cond(cond):
        nonlocal cur
        if cond == cur: return
        if cond == 'clean':
            if lora_applied[0]: unwrap(); lora_applied[0] = False
            cur = cond; print('[cond] clean', flush=True); return
        if not lora_applied[0]:
            lora_rep['r'] = apply_lora_to_linear_layers(ss_model, TARGETS, rank=8, alpha=8.0, dropout=0.0)
            lora_applied[0] = True
        key = CONDS[cond]; ck = CKPT[key]
        st = torch.load(ck, map_location='cpu', weights_only=True, mmap=True)
        for m_ in ss_model.modules():
            if isinstance(m_, LoRALinear): m_.alpha = 8.0; m_.scale = 1.0
        validate_lora(ss_model, lora_rep['r'], st, 8, 8.0, 0.0)
        lora_state = {k: v for k, v in st.items() if 'lora_' in k}
        ss_model.load_state_dict(lora_state, strict=False)
        cur = cond; print(f'[cond] {cond} ckpt={ck.name}', flush=True)

    for i, (cond, no, seed) in enumerate(jobs, 1):
        outp = OUT / 'ss_pilot' / (run_key(cond, no, seed) + '.npz')
        metap = OUT / 'ss_pilot' / (run_key(cond, no, seed) + '.json')
        if metap.is_file():
            print(f'[{i}/{len(jobs)}] skip {run_key(cond,no,seed)}', flush=True); continue
        set_cond(cond)
        ip = BASE / MAN[no]['side_path']
        with Image.open(ip) as src: img = src.copy()
        pre = pipe.preprocess_image(img, crop_scale=1.0)
        torch.manual_seed(seed); np.random.seed(seed)
        with torch.inference_mode():
            c = pipe.get_ss_cond([pre], 512)
            flow = pipe.models['sparse_structure_flow_model']
            reso = flow.resolution
            noise = torch.randn(1, flow.in_channels, reso, reso, reso).to(pipe.device)
            sp = {**pipe.sparse_structure_sampler_params, 'steps': SS_STEPS}
            if pipe.low_vram: flow.to(pipe.device)
            z_s = pipe.sparse_structure_sampler.sample(flow, noise, **c, **sp, verbose=True, tqdm_desc='SS').samples
            if pipe.low_vram: flow.cpu()
            if pipe.low_vram: decoder.to(pipe.device)
            logits = decoder(z_s).float()
            if pipe.low_vram: decoder.cpu()
            occ64 = logits > 0
            occ64n = occ64[0, 0].cpu().numpy()
            occ32n = (torch.nn.functional.max_pool3d(occ64.float(), 2, 2, 0) > 0.5)[0, 0].cpu().numpy()
            noise_sha = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
        # reference
        refp = BASE / f'diagnostics/t005_geometry_chain/arrays/{no:03d}.npz'
        ref = np.load(refp)
        D64 = ref['D64']; D32 = ref['D32']
        pm = np.array(Image.open(BASE / MAN[no]['real_rgba']))[..., 3] > 204
        rec = {'condition': cond, 'object': no, 'seed': seed, 'input_path': str(ip), 'input_sha16': sha16(ip),
               'ss_weight': str(CKPT[CONDS[cond]]) if CONDS[cond] else None,
               'noise_sha256': noise_sha, 'ss_steps': SS_STEPS,
               'n_occ64': int(occ64n.sum()), 'n_occ32': int(occ32n.sum()),
               'n_ref64': int(D64.sum()), 'n_ref32': int(D32.sum()),
               'm64_vs_ref': metrics3d(occ64n, D64, cc=True), 'm32_vs_ref': metrics3d(occ32n, D32, cc=True),
               'm64_vs_32': metrics3d(occ64n, np.repeat(np.repeat(np.repeat(occ32n, 2, 0), 2, 1), 2, 2)),
               'proj64_vs_photo': cmp2d(proj_img(occ64n), pm), 'proj32_vs_photo': cmp2d(proj_img(occ32n), pm),
               'short_axis_64': ext(occ64n).tolist(), 'short_axis_32': ext(occ32n).tolist(),
               'finished_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        np.savez_compressed(outp, occ64=occ64n, occ32=occ32n, logits=logits[0, 0].float().cpu().numpy().astype(np.float16),
                            latent=z_s.float().cpu().numpy())
        metap.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + '\n')
        print(f'[{i}/{len(jobs)}] {run_key(cond,no,seed)} occ64={rec["n_occ64"]} occ32={rec["n_occ32"]} '
              f'iou64={rec["m64_vs_ref"]["iou"]:.3f} iou32={rec["m32_vs_ref"]["iou"]:.3f} '
              f'proj64={rec["proj64_vs_photo"]["iou"]:.3f} proj32={rec["proj32_vs_photo"]["iou"]:.3f}', flush=True)
    print('SS_PILOT DONE', flush=True)


if __name__ == '__main__':
    main()
