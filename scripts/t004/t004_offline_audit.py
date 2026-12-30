#!/usr/bin/env python3
"""T004: CPU-only offline audit of T003 SS-only results (512 runs).

Reads diagnostics/t003_ss_diagnosis/{runs,coords,ref_occ} read-only; writes diagnostics/t004_offline_audit/.
No GPU, no new inference, no modification of original json/npz.
"""
import json, glob, hashlib, itertools, math, os, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

BASE = Path('/data/lzx/TRELLIS.2')
T3 = BASE / 'diagnostics/t003_ss_diagnosis'
OUT = BASE / 'diagnostics/t004_offline_audit'; OUT.mkdir(parents=True, exist_ok=True)
IMG = OUT / 'overlays'; IMG.mkdir(exist_ok=True)
SEL = json.load(open(T3 / 'selection.json'))
VAL = SEL['val_ids']; TRAIN = SEL['train_ids']; OBJ = VAL + TRAIN
FAULT = SEL['fault_ids']; DOMAIN = SEL['domain_diag_ids']
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GROUPS = V['multi_groups']
GID = {n: i for i, g in enumerate(GROUPS) for n in g}
CONDS = ['clean', 'A2500', 'B2500', 'M1250_025', 'M1250_050', 'M1250_100', 'M2500_025', 'M2500_050', 'M2500_100']
SEEDS = [42, 123, 2026]

def sha16(p):
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    return h[:16]

def rk(cond, no, seed, mode='rgb'):
    return f'{cond}__{no:03d}__s{seed}__{mode}'

def load_occ(cond, no, seed, mode='rgb'):
    z = np.load(T3 / 'coords' / (rk(cond, no, seed, mode) + '.npz'))
    return z['coords'], z['occ']

def ref_occ(no):
    return np.load(T3 / 'ref_occ' / f'{no:03d}.npz')['occ']

# ---------------- 1. integrity ----------------
def integrity():
    exp = set()
    for c in CONDS:
        for n in OBJ:
            for s in SEEDS: exp.add((c, n, s, 'rgb'))
    for c in ['M1250_000', 'M2500_000']:
        for n in VAL[:2]: exp.add((c, n, 42, 'rgb'))
    for c in ['clean', 'B2500', 'M2500_100']:
        for n in DOMAIN: exp.add((c, n, 42, 'studio'))
    for c in ['clean', 'M2500_100']:
        for n in FAULT: exp.add((c, n, 42, 'rgb'))
    recs = {}
    for p in sorted((T3 / 'runs').glob('*.json')):
        d = json.load(open(p))
        k = (d['condition'], d['object'], d['seed'], d['input_mode'])
        if k in recs: raise RuntimeError(f'duplicate key {k}')
        recs[k] = d
    missing = sorted(exp - set(recs)); extra = sorted(set(recs) - exp)
    # coords / occ checks
    issues = []
    for k, d in recs.items():
        cp = T3 / 'coords' / (rk(*k) + '.npz')
        if not cp.is_file(): issues.append((k, 'missing coords')); continue
        z = np.load(cp); c = z['coords']; o = z['occ']
        if c.ndim != 2 or c.shape[1] != 4 or c.dtype != np.int16: issues.append((k, 'coords shape/dtype'))
        if len(c) != d['n_coords']: issues.append((k, 'n_coords mismatch'))
        if len(c) and (c[:, 0].min() < 0 or c[:, 0].max() > 0): issues.append((k, 'batch col'))
        if len(c) and (c[:, 1:].min() < 0 or c[:, 1:].max() > 31): issues.append((k, 'bounds'))
        if len(c) != len(np.unique(c, axis=0)): issues.append((k, 'dup coords'))
        rec = np.zeros((32, 32, 32), bool)
        if len(c): rec[c[:, 1], c[:, 2], c[:, 3]] = True
        if not np.array_equal(rec, o): issues.append((k, 'occ != coords reconstruction'))
        # input sha
        ip = Path(d['input_path'])
        if not ip.is_file(): issues.append((k, 'input missing'))
        else:
            s16 = sha16(ip)
            if s16 != d['input_sha16']: issues.append((k, f'input sha mismatch stored={d["input_sha16"]} actual={s16}'))
        # reference occupancy exists & matches manifest sha-based? (canonical latent read-only)
        if not (T3 / 'ref_occ' / f'{d["object"]:03d}.npz').is_file(): issues.append((k, 'missing ref_occ'))
    # code hash distribution
    ch = Counter(d.get('code_hash') for d in recs.values())
    # scale / weights consistency
    bad_sc = []
    for k, d in recs.items():
        c, _, _, _ = k
        exp_scale = {'clean': 0.0, 'A2500': 1.0, 'B2500': 1.0, 'M1250_025': 0.25, 'M1250_050': 0.5, 'M1250_100': 1.0,
                     'M2500_025': 0.25, 'M2500_050': 0.5, 'M2500_100': 1.0, 'M1250_000': 0.0, 'M2500_000': 0.0}.get(c)
        if exp_scale is None or abs(float(d.get('scale', -1)) - exp_scale) > 1e-9: bad_sc.append((k, d.get('scale')))
        w = d.get('ss_weight')
        if c == 'clean':
            if w not in (None, ''): bad_sc.append((k, 'clean has weight'))
        elif c.endswith('_000'):
            arm = 'M'; step = 1250 if '1250' in c else 2500
            if not w or ('M_2500' not in w or f'step{step:07d}' not in w): bad_sc.append((k, 'parity weight', w))
        else:
            arm_char = c[0]; step = 2500 if '2500' in c else 1250
            if not w or f't002_ss_{arm_char}_2500' not in w or f'step{step:07d}' not in w: bad_sc.append((k, 'weight', w))
    # n_coords vs T002
    t2match = 0; t2tot = 0; t2mism = []
    for arm, cond, sub in [('pretrained', 'clean', 's0'), ('A', 'A2500', 's2500'), ('B', 'B2500', 's2500'), ('M', 'M2500_100', 's2500')]:
        for seed in SEEDS:
            for n in VAL:
                mp = BASE / f'diagnostics/t002_pairing_audit/eval_stream/gen_rgb/{arm}/{sub}/seed{seed}/{n:03d}/manifest.json'
                if not mp.is_file(): continue
                t2tot += 1
                tc = json.load(open(mp))['results'][0]['ss_coords']
                q = recs[(cond, n, seed, 'rgb')]['n_coords']
                if tc == q: t2match += 1
                else: t2mism.append((arm, seed, n, tc, q))
    res = {'expected_keys': len(exp), 'found_keys': len(recs), 'missing': [list(m) for m in missing], 'extra': [list(e) for e in extra],
           'coord_issues': [list(x[:2]) for x in issues][:50], 'coord_issue_count': len(issues),
           'code_hash_counts': dict(ch), 'scale_or_weight_issues': bad_sc[:20], 'scale_or_weight_issue_count': len(bad_sc),
           't002_ss_coords_matches': {'match': t2match, 'total': t2tot, 'mismatch': t2mism[:20]}}
    (OUT / 'integrity.json').write_text(json.dumps(res, indent=2) + '\n')
    print('integrity: missing', len(missing), 'extra', len(extra), 'issues', len(issues), 'bad_sc', len(bad_sc), 't002 match', t2match, '/', t2tot)

# ---------------- 2. parity exact ----------------
def parity():
    res = []
    for no in VAL[:2]:
        _, occ_clean = load_occ('clean', no, 42)
        c_clean = np.load(T3 / 'coords' / (rk('clean', no, 42) + '.npz'))['coords']
        for cond in ['M1250_000', 'M2500_000']:
            c, o = load_occ(cond, no, 42)
            # canonical sorted unique with batch
            cs = c[np.lexsort(c[:, ::-1].T[::-1])] if len(c) else c
            cs2 = c_clean[np.lexsort(c_clean[:, ::-1].T[::-1])] if len(c_clean) else c_clean
            # set symmetric difference of rows
            sa = set(map(tuple, c.tolist())); sb = set(map(tuple, c_clean.tolist()))
            symdiff = len(sa ^ sb)
            res.append({'object': no, 'condition': cond, 'seed': 42,
                        'exact_equal_coords': bool(np.array_equal(c, c_clean)),
                        'exact_equal_sorted': bool(np.array_equal(cs, cs2)),
                        'n_coords_a': int(len(c)), 'n_coords_b': int(len(c_clean)),
                        'symdiff_rows': symdiff,
                        'sha256_a': hashlib.sha256(c.tobytes()).hexdigest(),
                        'sha256_b': hashlib.sha256(c_clean.tobytes()).hexdigest(),
                        'occ_exact_equal': bool(np.array_equal(o, occ_clean)),
                        'occ_symdiff': int((o ^ occ_clean).sum())})
    (OUT / 'parity_exact.json').write_text(json.dumps({'pairs': res, 'all_pass': all(r['exact_equal_coords'] and r['occ_exact_equal'] for r in res)}, indent=2) + '\n')
    print('parity:', all(r['exact_equal_sorted'] and r['occ_exact_equal'] for r in res), [(r['object'], r['condition'], r['exact_equal_coords'], r['symdiff_rows']) for r in res])

# ---------------- 3. metrics recompute ----------------
def rot_mats():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3), int)
            for i in range(3): M[i, perm[i]] = signs[i]
            if round(np.linalg.det(M)) == 1: yield perm, signs

ROTS = list(rot_mats())

def occ_metrics(occ, ref):
    inter = int((occ & ref).sum()); union = int((occ | ref).sum())
    iou = inter / max(1, union); prec = inter / max(1, int(occ.sum())); rec = inter / max(1, int(ref.sum()))
    cnt_rel = (int(occ.sum()) - int(ref.sum())) / max(1, int(ref.sum()))
    st26 = np.ones((3, 3, 3), int)
    lab, n = ndimage.label(occ, structure=st26)
    if n:
        sz = np.bincount(lab.ravel())[1:]; maxfrac = float(sz.max() / max(1, occ.sum()))
    else: maxfrac = 0.0
    la, na = ndimage.label(ref, structure=st26)
    def ext(a):
        idx = np.argwhere(a)
        if len(idx) == 0: return np.array([1, 1, 1], float)
        return (idx.max(0) - idx.min(0) + 1).astype(float)
    eo = ext(occ); er = ext(ref)
    lh = eo[1] / eo[2]; wh = eo[0] / eo[2]; rl = er[1] / er[2]; rw = er[0] / er[2]
    best = -1.0; best_occ = occ
    for perm, signs in ROTS:
        rot = np.transpose(occ, perm)
        for ax in range(3):
            if signs[ax] < 0: rot = np.flip(rot, axis=ax)
        s = int((rot & ref).sum()) / max(1, int((rot | ref).sum()))
        if s > best: best, best_occ = s, rot
    ea = ext(best_occ)
    lha = ea[1] / ea[2]; wha = ea[0] / ea[2]
    return {'iou': float(iou), 'precision': float(prec), 'recall': float(rec), 'count_rel_err': float(cnt_rel),
            'occ_count': int(occ.sum()), 'ref_count': int(ref.sum()),
            'n_comp': int(n), 'max_comp_frac': maxfrac, 'ref_n_comp': int(na),
            'raw_L_over_H': float(lh), 'raw_W_over_H': float(wh), 'ref_L_over_H': float(rl), 'ref_W_over_H': float(rw),
            'L_over_H_err': float(lh - rl), 'W_over_H_err': float(wh - rw),
            'L_over_H_abserr': float(abs(lh - rl)), 'W_over_H_abserr': float(abs(wh - rw)),
            'aligned_L_over_H': float(lha), 'aligned_W_over_H': float(wha),
            'aligned_L_over_H_err': float(lha - rl), 'aligned_W_over_H_err': float(wha - rw),
            'aligned_L_over_H_abserr': float(abs(lha - rl)), 'aligned_W_over_H_abserr': float(abs(wha - rw)),
            'over_thick': bool(wha > rw + 1e-9),
            'best_rot_iou': float(best)}

# ---------------- 4. corrected 2D projection metrics ----------------
def mask_input(no, mode):
    if mode == 'rgb':
        a = np.array(Image.open(MAN[no]['real_rgba']))  # RGBA cached: RGB identical to original side view; alpha = deployment BiRefNet mask
        return a[..., 3] > 204
    a = np.array(Image.open(MAN[no]['render_c512_rgba']))
    return a[..., 3] > 204

def occ_proj_img(occ):
    """raw axes (depth,length,up) -> image (row=up flipped so up is up, col=length)."""
    proj = occ.any(axis=0)  # (length, up)
    return np.flipud(proj.T)  # row=up (top row = max up), col=length

def bbox(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None
    return xs.min(), xs.max(), ys.min(), ys.max()

def contour_metrics(gen, ref, canvas=96, long_px=80, align='center'):
    """Uniform scale each mask so its bbox long axis = long_px, center (or bottom) align on canvas; IoU/precision/recall, boundary distance, L/H."""
    def prep(m, bottom=False):
        bb = bbox(m)
        if bb is None: return np.zeros((canvas, canvas), bool), None
        x0, x1, y0, y1 = bb; sub = m[y0:y1 + 1, x0:x1 + 1]
        w = x1 - x0 + 1; h = y1 - y0 + 1
        s = long_px / max(w, h)
        nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
        im = Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)
        arr = np.array(im) > 127
        c = np.zeros((canvas, canvas), bool)
        ox = (canvas - nw) // 2
        oy = (canvas - 1 - nh) if bottom else (canvas - nh) // 2
        c[oy:oy + nh, ox:ox + nw] = arr
        return c, (w, h, s)
    a, ia = prep(gen, bottom=(align == 'bottom')); b, ib = prep(ref, bottom=(align == 'bottom'))
    inter = int((a & b).sum()); union = int((a | b).sum())
    iou = inter / max(1, union); prec = inter / max(1, int(a.sum())); rec = inter / max(1, int(b.sum()))
    # symmetric boundary distance between contours (on the unified canvas)
    st = np.ones((3, 3), bool)
    dta = ndimage.distance_transform_edt(~(a & ~ndimage.binary_erosion(a, structure=st)))
    dtb = ndimage.distance_transform_edt(~(b & ~ndimage.binary_erosion(b, structure=st)))
    ba = a & ~ndimage.binary_erosion(a, structure=st)
    bb2 = b & ~ndimage.binary_erosion(b, structure=st)
    cham = float((dtb[ba].mean() + dta[bb2].mean()) / 2.0) if ba.any() and bb2.any() else None
    return {'iou': float(iou), 'precision': float(prec), 'recall': float(rec),
            'chamfer_px': cham, 'chamfer_norm': (cham / long_px if cham is not None else None),
            'gen_L_over_H': float(ia[0] / ia[1]) if ia else None, 'ref_L_over_H': float(ib[0] / ib[1]) if ib else None,
            'L_over_H_err': (float(ia[0] / ia[1] - ib[0] / ib[1]) if ia and ib else None)}

def best_aligned_occ(occ, ref):
    best = -1.0; best_occ = occ
    for perm, signs in ROTS:
        rot = np.transpose(occ, perm)
        for ax in range(3):
            if signs[ax] < 0: rot = np.flip(rot, axis=ax)
        s = int((rot & ref).sum()) / max(1, int((rot | ref).sum()))
        if s > best: best, best_occ = s, rot
    return best_occ


def all_metrics():
    rows = []
    for p in sorted((T3 / 'runs').glob('*.json')):
        d = json.load(open(p))
        cond, no, seed, mode = d['condition'], d['object'], d['seed'], d['input_mode']
        c, occ = load_occ(cond, no, seed, mode)
        ref = ref_occ(no)
        m = occ_metrics(occ, ref)
        # corrected projection: image-space comparison (input mask) for rgb/studio
        gen_img = occ_proj_img(occ)
        inp = mask_input(no, mode)
        cm = contour_metrics(gen_img, inp, align='center')
        cm_b = contour_metrics(gen_img, inp, align='bottom')
        # direction-agnostic (left-right mirrored) 2D diagnostic
        cm_flip = contour_metrics(np.fliplr(gen_img), inp, align='center')
        # rotation-aligned (proper rotations only) 2D projection (direction/posture-agnostic diagnostic)
        occ_al = best_aligned_occ(occ, ref)
        cm_al = contour_metrics(occ_proj_img(occ_al), inp, align='center')
        rec = {'condition': cond, 'object': no, 'seed': seed, 'input_mode': mode, 'group': GID.get(no, -1),
               'n_coords': int(len(c)), **m,
               'proj_iou': cm['iou'], 'proj_precision': cm['precision'], 'proj_recall': cm['recall'],
               'proj_chamfer_norm': cm['chamfer_norm'], 'proj_L_over_H_err': cm['L_over_H_err'],
               'proj_iou_bottom': cm_b['iou'],
               'proj_iou_fliplr': cm_flip['iou'],
               'proj_L_over_H_gen': cm['gen_L_over_H'], 'proj_L_over_H_ref': cm['ref_L_over_H'],
               'proj_iou_aligned': cm_al['iou'], 'proj_chamfer_aligned': cm_al['chamfer_norm'],
               'proj_L_over_H_err_aligned': cm_al['L_over_H_err']}
        rows.append(rec)
    with (OUT / 'metrics_recomputed.jsonl').open('w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    print('metrics rows', len(rows))
    return rows

# ---------------- 5. proxy alignment ----------------
def proxy_alignment():
    rows = []
    for no in OBJ:
        ref = ref_occ(no)
        gen_img = occ_proj_img(ref)
        inp = mask_input(no, 'rgb')
        cm = contour_metrics(gen_img, inp, align='center')
        # proxy reference_side render mask (T002 geo)
        rp = BASE / f'diagnostics/t002_pairing_audit/eval_stream/gen_rgb/pretrained/s0/seed42/{no:03d}/geo/reference_side.png'
        rm = np.array(Image.open(rp))[..., 3] > 127 if rp.is_file() else None
        cm2 = contour_metrics(rm, inp, align='center') if rm is not None else None
        # proxy occupancy vs its own rendered side mask (projection fidelity)
        cm3 = contour_metrics(gen_img, rm, align='center') if rm is not None else None
        rows.append({'object': no, 'group': GID.get(no, -1),
                     'proxy_occ_vs_input_iou': cm['iou'], 'proxy_occ_vs_input_chamfer': cm['chamfer_norm'],
                     'proxy_occ_L_over_H_err': cm['L_over_H_err'],
                     'proxy_render_vs_input_iou': cm2['iou'] if cm2 else None,
                     'proxy_render_vs_input_L_over_H_err': cm2['L_over_H_err'] if cm2 else None,
                     'proxy_occ_vs_render_iou': cm3['iou'] if cm3 else None})
    import csv
    with (OUT / 'proxy_alignment.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('proxy rows', len(rows), 'mean occ-vs-input iou', round(float(np.mean([r['proxy_occ_vs_input_iou'] for r in rows])), 4))
    return rows

# ---------------- stats ----------------
def summarize(rows):
    def per_obj_median(cond, group, key):
        by = defaultdict(list)
        for r in rows:
            if r['condition'] == cond and r['input_mode'] == 'rgb' and r['object'] in group:
                by[r['object']].append(r[key])
        return {n: float(np.median(v)) for n, v in by.items()}
    def allseed_mean(cond, group, key):
        vals = [r[key] for r in rows if r['condition'] == cond and r['input_mode'] == 'rgb' and r['object'] in group]
        return float(np.mean(vals)) if vals else None
    def paired(cond, group, key):
        a = per_obj_median(cond, group, key); b = per_obj_median('clean', group, key)
        common = sorted(set(a) & set(b))
        if not common: return None
        dl = np.array([a[n] - b[n] for n in common])
        rng = np.random.default_rng(20261228)
        bs = np.array([np.median(dl[rng.integers(0, len(dl), len(dl))]) for _ in range(2000)])
        return {'n': len(common), 'median': float(np.median(dl)), 'mean': float(np.mean(dl)),
                'improved_frac': float(np.mean(dl > 0)), 'ci95_median': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                'worst': {'no': int(common[int(np.argmin(dl))]), 'delta': float(dl.min())},
                'best': {'no': int(common[int(np.argmax(dl))]), 'delta': float(dl.max())}}
    out = {'groups': {}, 'by_group': {}, 'leave_one_group_out': {}}
    for gname, gset in [('val12', set(VAL)), ('train6', set(TRAIN))]:
        g = {}
        for c in CONDS:
            e = {'n_runs': sum(1 for r in rows if r['condition'] == c and r['input_mode'] == 'rgb' and r['object'] in gset)}
            for key in ['iou', 'best_rot_iou', 'proj_iou', 'proj_iou_aligned', 'proj_chamfer_norm', 'proj_chamfer_aligned', 'proj_L_over_H_err', 'proj_L_over_H_err_aligned', 'L_over_H_err', 'W_over_H_err', 'L_over_H_abserr', 'aligned_L_over_H_abserr', 'aligned_W_over_H_abserr', 'aligned_L_over_H_err', 'aligned_W_over_H_err', 'count_rel_err', 'max_comp_frac', 'n_comp']:
                e[key] = {'allseed_mean': allseed_mean(c, gset, key),
                          'per_obj_median_mean': float(np.mean(list(per_obj_median(c, gset, key).values()))) if per_obj_median(c, gset, key) else None,
                          'paired_vs_clean': paired(c, gset, key)}
            # per-seed paired deltas
            ps = {}
            for s in SEEDS:
                a = {r['object']: r['iou'] for r in rows if r['condition'] == c and r['input_mode'] == 'rgb' and r['object'] in gset and r['seed'] == s}
                b = {r['object']: r['iou'] for r in rows if r['condition'] == 'clean' and r['input_mode'] == 'rgb' and r['object'] in gset and r['seed'] == s}
                cm = sorted(set(a) & set(b))
                if cm: ps[str(s)] = {'mean_delta': float(np.mean([a[n] - b[n] for n in cm])), 'median_delta': float(np.median([a[n] - b[n] for n in cm])), 'n': len(cm)}
            e['per_seed_paired'] = ps
            g[c] = e
        out['groups'][gname] = g
    # group-level & leave-one-group-out (val12)
    val_groups = defaultdict(list)
    for n in VAL: val_groups[GID.get(n, -1)].append(n)
    for c in CONDS:
        out['by_group'][c] = {}
        for gk, members in sorted(val_groups.items()):
            a = {r['object']: r['iou'] for r in rows if r['condition'] == c and r['input_mode'] == 'rgb' and r['object'] in members}
            b = {r['object']: r['iou'] for r in rows if r['condition'] == 'clean' and r['input_mode'] == 'rgb' and r['object'] in members}
            # median over 3 seeds per object
            am = {n: float(np.median([r['iou'] for r in rows if r['condition'] == c and r['input_mode'] == 'rgb' and r['object'] == n])) for n in members}
            bm = {n: float(np.median([r['iou'] for r in rows if r['condition'] == 'clean' and r['input_mode'] == 'rgb' and r['object'] == n])) for n in members}
            dl = [am[n] - bm[n] for n in members]
            out['by_group'][c][str(gk)] = {'members': members, 'n': len(members), 'median_delta': float(np.median(dl)), 'mean_delta': float(np.mean(dl)), 'improved': int(sum(x > 0 for x in dl))}
        loo = {}
        for gk in sorted(val_groups):
            keep = [n for n in VAL if GID.get(n, -1) != gk]
            a = {n: float(np.median([r['iou'] for r in rows if r['condition'] == c and r['input_mode'] == 'rgb' and r['object'] == n])) for n in keep}
            b = {n: float(np.median([r['iou'] for r in rows if r['condition'] == 'clean' and r['input_mode'] == 'rgb' and r['object'] == n])) for n in keep}
            dl = [a[n] - b[n] for n in keep]
            loo[str(gk)] = {'median_delta': float(np.median(dl)), 'mean_delta': float(np.mean(dl)), 'n': len(keep)}
        out['leave_one_group_out'][c] = loo
    return out

# ---------------- 6. domain comparison (studio vs rgb, same 6 objects, seed42) ----------------
def domain_compare(rows):
    import csv
    out = []
    for no in DOMAIN:
        for cond in ['clean', 'B2500', 'M2500_100']:
            e = {'object': no, 'condition': cond}
            for mode in ['rgb', 'studio']:
                r = [x for x in rows if x['condition'] == cond and x['object'] == no and x['seed'] == 42 and x['input_mode'] == mode]
                e[f'{mode}_iou'] = r[0]['iou'] if r else None
                e[f'{mode}_proj_iou'] = r[0]['proj_iou'] if r else None
            out.append(e)
    # paired differences (LoRA-clean)_studio - (LoRA-clean)_rgb
    rows2 = []
    for cond in ['B2500', 'M2500_100']:
        for no in DOMAIN:
            a = [x for x in out if x['object'] == no and x['condition'] == 'clean'][0]
            b = [x for x in out if x['object'] == no and x['condition'] == cond][0]
            rows2.append({'object': no, 'condition': cond,
                          'ss_iou_delta_studio': b['studio_iou'] - a['studio_iou'],
                          'ss_iou_delta_rgb': b['rgb_iou'] - a['rgb_iou'],
                          'diff_studio_minus_rgb': (b['studio_iou'] - a['studio_iou']) - (b['rgb_iou'] - a['rgb_iou']),
                          'proj_iou_delta_studio': b['studio_proj_iou'] - a['studio_proj_iou'],
                          'proj_iou_delta_rgb': b['rgb_proj_iou'] - a['rgb_proj_iou'],
                          'proj_diff': (b['studio_proj_iou'] - a['studio_proj_iou']) - (b['rgb_proj_iou'] - a['rgb_proj_iou'])})
    with (OUT / 'paired_domain.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0].keys())); w.writeheader(); w.writerows(rows2)
    print('domain rows', len(rows2))
    return rows2

# ---------------- 7. matched T002 final ----------------
def matched_final(rows):
    import csv
    t2 = json.load(open(BASE / 'diagnostics/t002_pairing_audit/eval_stream/summary_full.json'))['rows']
    arm2cond = {'pretrained': 'clean', 'A': 'A2500', 'B': 'B2500', 'M': 'M2500_100'}
    by = {(r['arm'], r['no'], r['seed']): r for r in t2}
    out = []
    for arm, cond in arm2cond.items():
        for no in VAL:
            for s in SEEDS:
                tr = by.get((arm, no, s))
                ss = [x for x in rows if x['condition'] == cond and x['object'] == no and x['seed'] == s and x['input_mode'] == 'rgb']
                if tr is None or not ss: continue
                out.append({'arm': arm, 'condition': cond, 'object': no, 'seed': s,
                            'ss_iou': ss[0]['iou'], 'ss_proj_iou': ss[0]['proj_iou'],
                            'final_F': tr['F'], 'final_CRel': tr['CRel'], 'final_IoU': tr['IoU'],
                            'input_sil_iou': tr['input_sil_iou'], 'flipped_iou': tr['flipped_iou'],
                            'group': GID.get(no, -1)})
    # deltas vs pretrained at same object&seed
    base = {(r['object'], r['seed']): r for r in out if r['arm'] == 'pretrained'}
    for r in out:
        b = base.get((r['object'], r['seed']))
        if b:
            r['d_ss_iou'] = r['ss_iou'] - b['ss_iou']
            r['d_ss_proj'] = r['ss_proj_iou'] - b['ss_proj_iou']
            r['d_final_F'] = r['final_F'] - b['final_F']
            r['d_final_IoU'] = r['final_IoU'] - b['final_IoU']
            r['d_input_sil'] = r['input_sil_iou'] - b['input_sil_iou']
    with (OUT / 'matched_t002_final.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    # relationship
    rel = {}
    for arm in ['A', 'B', 'M']:
        sub = [r for r in out if r['arm'] == arm and 'd_ss_iou' in r]
        if not sub: continue
        # per-object medians over seeds
        objs = sorted({r['object'] for r in sub})
        per = []
        for n in objs:
            ss = [r for r in sub if r['object'] == n]
            per.append({'object': n, 'd_ss_iou': float(np.median([r['d_ss_iou'] for r in ss])),
                        'd_final_F': float(np.median([r['d_final_F'] for r in ss])),
                        'd_input_sil': float(np.median([r['d_input_sil'] for r in ss]))})
        xs = np.array([p['d_ss_iou'] for p in per]); ys = np.array([p['d_final_F'] for p in per])
        from scipy.stats import spearmanr
        rho = float(spearmanr(xs, ys).statistic) if len(xs) > 2 else None
        rel[arm] = {'n_objects': len(per), 'spearman_ss_vs_final': rho,
                    'ss_pos_final_pos': int(sum(1 for p in per if p['d_ss_iou'] > 0 and p['d_final_F'] > 0)),
                    'ss_pos_final_neg': int(sum(1 for p in per if p['d_ss_iou'] > 0 and p['d_final_F'] < 0)),
                    'ss_neg_final_pos': int(sum(1 for p in per if p['d_ss_iou'] < 0 and p['d_final_F'] > 0)),
                    'ss_neg_final_neg': int(sum(1 for p in per if p['d_ss_iou'] < 0 and p['d_final_F'] < 0)),
                    'final_F_delta_mean_allseeds': float(np.mean([r['d_final_F'] for r in sub])),
                    'ss_iou_delta_mean_allseeds': float(np.mean([r['d_ss_iou'] for r in sub])),
                    'final_F_delta_median_obj': float(np.median([p['d_final_F'] for p in per])),
                    'ss_iou_delta_median_obj': float(np.median([p['d_ss_iou'] for p in per])),
                    'per_obj': per}
    print('matched final rows', len(out), 'rel arms', list(rel))
    return out, rel

# ---------------- overlays ----------------
def overlays(rows):
    picks = [('M2500_100', 7, 42), ('M2500_100', 13, 42), ('A2500', 36, 42), ('clean', 57, 42), ('B2500', 111, 42)]
    for cond, no, sd in picks:
        he = [r for r in rows if r['condition'] == cond and r['object'] == no and r['seed'] == sd and r['input_mode'] == 'rgb']
        if not he: continue
        c, occ = load_occ(cond, no, sd, 'rgb')
        gen = occ_proj_img(occ); inp = mask_input(no, 'rgb')
        # side-by-side: input mask (top), gen proj, overlay (red=gen only, blue=input only, white=both)
        H = 150
        def to_height(m):
            bb = bbox(m); sub = m[bb[2]:bb[3] + 1, bb[0]:bb[1] + 1]
            w = int(round(sub.shape[1] * H / sub.shape[0]))
            return np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((w, H), Image.Resampling.NEAREST)) > 127
        a = to_height(inp); b = to_height(gen)
        W = max(a.shape[1], b.shape[1]) + 20
        pan = np.zeros((H, W), np.uint8)
        c1 = np.zeros((H, W), np.uint8); c1[:, :min(W, a.shape[1])] = a[:, :W] * 255
        canvas = np.full((H * 3 + 8, W, 3), 20, np.uint8)
        for i, m in enumerate([a, b]):
            cm = np.zeros((H, W), np.uint8); cm[:, :min(W, m.shape[1])] = m[:, :W] * 255
            for ch in range(3): canvas[i * H:i * H + H, :, ch] = cm
        # overlay
        aa = np.zeros((H, W), bool); bb_ = np.zeros((H, W), bool)
        aa[:, :min(W, a.shape[1])] = a[:, :W]; bb_[:, :min(W, b.shape[1])] = b[:, :W]
        ov = np.zeros((H, W, 3), np.uint8) + 20
        ov[aa & bb_] = (255, 255, 255); ov[bb_ & ~aa] = (255, 60, 60); ov[aa & ~bb_] = (60, 120, 255)
        canvas[2 * H + 8:, :, :] = ov
        Image.fromarray(canvas).save(IMG / f'{cond}__{no:03d}__s{sd}.png')
    print('overlays', len(picks))

if __name__ == '__main__':
    integrity()
    parity()
    rows = all_metrics()
    px = proxy_alignment()
    summ = summarize(rows)
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=2) + '\n')
    dom = domain_compare(rows)
    fin, rel = matched_final(rows)
    (OUT / 'final_relationship.json').write_text(json.dumps(rel, indent=2) + '\n')
    overlays(rows)
    print('DONE')
