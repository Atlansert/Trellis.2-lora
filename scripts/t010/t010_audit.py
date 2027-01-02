#!/usr/bin/env python3
"""T010 CPU-only predicted SS support error localization & lightweight pruning audit.

Reads T009 (8 keys), T006 (dedup check + extra seed sensitivity), T005 (reference D64/D32/E64/S),
T003 (optional clean real RGB cached; only if native64 logits present), T007/T009 unified photo metrics.
Writes diagnostics/t010_ss_support_audit/ (no GPU, no training, no reference access in candidate functions).
"""
import os, sys, json, csv, hashlib, itertools
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t010_ss_support_audit'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts/t007'))
import t007_cascade_audit as t7
T9 = BASE / 'diagnostics/t009_ss_shape_oracle'; T6 = BASE / 'diagnostics/t006_native1024'; T5 = BASE / 'diagnostics/t005_geometry_chain'
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}
CAL = {19, 82, 265}; CHECK = {57, 111, 399}
MAIN6 = [19, 57, 82, 111, 265, 399]
SEED123 = [(19, 123), (111, 123)]


def sh(b): return hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()[:16]


def pool32(o):
    return (torch.nn.functional.max_pool3d(torch.from_numpy(o).float()[None, None], 2, 2, 0) > 0.5)[0, 0].numpy() if False else (
        ndimage.maximum_filter(np.pad(o.astype(np.uint8), ((1,1),(1,1),(1,1)), mode='constant'), size=(2,2,2), origin=-1)[1::2,1::2,1::2] > 0)


def pool32_t(o):
    import torch
    return (torch.nn.functional.max_pool3d(torch.from_numpy(o.astype(np.float32))[None, None], 2, 2, 0) > 0.5)[0, 0].numpy()


def ext(a):
    idx = np.argwhere(a)
    if len(idx) == 0: return np.array([1, 1, 1], int)
    return (idx.max(0) - idx.min(0) + 1).astype(int)


def basic_set(P, R):
    tp = int((P & R).sum()); fp = int((P & ~R).sum()); fn = int((R & ~P).sum())
    inter = tp; union = tp + fp + fn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'P_count': int(P.sum()), 'R_count': int(R.sum()),
            'count_ratio': int(P.sum()) / max(1, int(R.sum())),
            'iou': inter / max(1, union), 'precision': tp / max(1, tp + fp), 'recall': tp / max(1, tp + fn)}


def dist_bins(mask, ref):
    """distance from each voxel in mask to nearest voxel in ref (0-1,1-2,2-4,>4)"""
    if not mask.any() or not ref.any(): return {'0-1': 0, '1-2': 0, '2-4': 0, '>4': 0, 'mean': None}
    d = ndimage.distance_transform_edt(~ref)[mask]
    return {'0-1': int(((d >= 0) & (d < 1)).sum()), '1-2': int(((d >= 1) & (d < 2)).sum()),
            '2-4': int(((d >= 2) & (d < 4)).sum()), '>4': int((d >= 4).sum()), 'mean': float(d.mean())}


def tolerant(P, R, tol):
    """tol=1 or 2 voxels: dilate R by tol (cube) for precision', dilate P for recall'."""
    st = np.ones((2 * tol + 1,) * 3, bool)
    Rd = ndimage.binary_dilation(R, structure=st); Pd = ndimage.binary_dilation(P, structure=st)
    tp_p = int((P & Rd).sum()); tp_r = int((R & Pd).sum())
    return {'precision_tol': tp_p / max(1, int(P.sum())), 'recall_tol': tp_r / max(1, int(R.sum())),
            'iou_tol': (P & Rd).sum() / max(1, (P | Rd).sum())}


def comp_stats(m, conn=26):
    st = ndimage.generate_binary_structure(3, 3) if conn == 26 else ndimage.generate_binary_structure(3, 1)
    lab, n = ndimage.label(m, structure=st)
    if n == 0: return {'n': 0, 'max_frac': 0.0, 'small_le4': 0, 'small_le16': 0}
    sz = np.bincount(lab.ravel())[1:]
    return {'n': int(n), 'max_frac': float(sz.max() / max(1, m.sum())),
            'small_le4': int((sz <= 4).sum()), 'small_le16': int((sz <= 16).sum())}


def proj_side(occ):
    return np.flipud(occ.any(axis=0).T)


def photo_metrics(occ, no):
    a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
    r127 = a[..., 3] > 127; r204 = a[..., 3] > 204
    g = proj_side(occ); g204 = g
    def iou(x, y):
        A, _ = t7.prep_unified(x); B, _ = t7.prep_unified(y)
        return float((A & B).sum() / max(1, (A | B).sum()))
    o = iou(g, r127); f = iou(np.fliplr(g), r127); o204 = iou(g, r204)
    glh = t7.lh_bbox(g); rlh = t7.lh_bbox(r127)
    return {'iou_127': o, 'iou_127_flip': f, 'iou_main': max(o, f), 'iou_204': o204,
            'gen_L_over_H': glh, 'ref_L_over_H': rlh, 'L_over_H_abs_err': abs(glh - rlh) if glh and rlh else None}


def rot180_y(occ):
    """axis-aligned 180° rotation about vertical axis (x,y) around bbox center, for error attribution only."""
    return np.rot90(occ, 2, axes=(0, 1)).copy()


def shift3(occ, dx, dy, dz):
    return np.roll(np.roll(np.roll(occ, dx, axis=0), dy, axis=1), dz, axis=2).copy()


def region_errors(P, R):
    """front/rear 15%, middle 70% along length axis (index1), lower/mid/upper thirds along up (index2), cross-section width counts."""
    e = ext(R); x0 = np.argwhere(R)[:, 0].min(); y0 = np.argwhere(R)[:, 1].min(); z0 = np.argwhere(R)[:, 2].min()
    L = e[1]; H = e[2]; W = e[0]
    out = {}
    for lab, ya, yb in [('rear15', y0, y0 + int(0.15 * L)), ('mid70', y0 + int(0.15 * L), y0 + int(0.85 * L)), ('front15', y0 + int(0.85 * L), y0 + L)]:
        for zlab, za, zb in [('low', z0, z0 + H // 3), ('mid', z0 + H // 3, z0 + 2 * H // 3), ('high', z0 + 2 * H // 3, z0 + H)]:
            sl = (slice(None), slice(max(0, ya), min(64, yb)), slice(max(0, za), min(64, zb)))
            p = P[sl]; r = R[sl]
            key = f'{lab}_{zlab}'
            out[key] = {'P': int(p.sum()), 'R': int(r.sum()), 'FP': int((p & ~r).sum()), 'FN': int((r & ~p).sum())}
    # per length-bin cross-section width occupancy
    bins = []
    for frac in np.linspace(0, 1, 11):
        y = int(y0 + frac * (L - 1))
        p = P[:, y, :]; r = R[:, y, :]
        pw = int(np.ptp(np.argwhere(p)[:, 0]) + 1) if p.any() else 0
        rw = int(np.ptp(np.argwhere(r)[:, 0]) + 1) if r.any() else 0
        bins.append({'frac': round(float(frac), 2), 'P_cross': int(p.sum()), 'R_cross': int(r.sum()), 'P_width': pw, 'R_width': rw})
    return {'grid': out, 'length_bins': bins}



def photo_mask_constraint(P, no, margin=1):
    """Candidate C: conservative photo-silhouette constraint, 1/2 voxel margin.
    Uses ONLY input photo alpha (cached RGBA aligned to original white-side RGB) and predicted P64's
    own y,z bbox; no reference R, no GT, no per-sample rotation/optimization, no depth compression.
    Maps (length=y, up=z) side projection to photo mask via uniform long-side scaling.
    """
    a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
    r = a[..., 3] > 127
    ys, xs = np.nonzero(r)
    if len(xs) == 0 or not P.any(): return P.copy()
    photo = r[ys.min():ys.max()+1, xs.min():xs.max()+1]
    # predicted side projection in image orientation (row=up flipped, col=length)
    proj = np.flipud(P.any(axis=0).T)   # (H, W) = (up, length)
    H, W = proj.shape
    ph, pw = photo.shape
    sc = float(max(H, W)) / max(ph, pw)
    nh = max(1, int(round(ph * sc))); nw = max(1, int(round(pw * sc)))
    small = np.array(Image.fromarray((photo*255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    canvas = np.zeros((H, W), bool)
    oy = (H - nh)//2; ox = (W - nw)//2
    cy0 = max(0, -oy); cx0 = max(0, -ox)
    dy0 = max(0, oy); dx0 = max(0, ox)
    hh = min(nh - cy0, H - dy0); ww = min(nw - cx0, W - dx0)
    if hh > 0 and ww > 0: canvas[dy0:dy0+hh, dx0:dx0+ww] = small[cy0:cy0+hh, cx0:cx0+ww]
    st = np.ones((2*margin+1, 2*margin+1), bool)
    allowed = ndimage.binary_dilation(canvas, structure=st)  # 1 or 2 voxel boundary tolerance
    keep = np.zeros_like(P)
    idx = np.argwhere(P)
    for x, y, z in idx:
        # image row for z: flipud means row = (H-1) - (z - zmin) where zmin=0 on P's own grid
        row = (H - 1) - int(z)
        if 0 <= row < H and 0 <= y < W and allowed[row, y]: keep[x, y, z] = True
    return keep

def candidate_filters(logits, mode):
    """No reference/GT access. Returns occ64 bool for candidate pruning on a thresholded baseline P=logits>0."""
    P = logits > 0
    if mode == 'base':
        return P
    if mode.startswith('thr_'):
        t = float(mode.split('_')[1]); return logits > t
    if mode.startswith('drop_low_'):
        q = float(mode.split('_')[2])
        pos = logits[P]
        if len(pos) == 0: return P
        cut = float(np.quantile(pos, q))
        return P & (logits > cut)
    if mode.startswith('C_photo_'):
        return photo_mask_constraint(None, None) if False else None  # handled below
    if mode.startswith('cc_'):
        parts = mode.split('_'); size = int(parts[-2]); conn = int(parts[-1])
        st = ndimage.generate_binary_structure(3, 3) if conn == 26 else ndimage.generate_binary_structure(3, 1)
        lab, n = ndimage.label(P, structure=st)
        if n == 0: return P
        sz = np.bincount(lab.ravel())[1:]
        keep = np.zeros(n + 1, bool); keep[np.arange(1, n + 1)[sz > size]] = True
        return keep[lab]
    if mode.startswith('drop_cc_'):
        parts = mode.split('_'); size = int(parts[-2]); conn = int(parts[-1])
        st = ndimage.generate_binary_structure(3, 3) if conn == 26 else ndimage.generate_binary_structure(3, 1)
        lab, n = ndimage.label(P, structure=st)
        if n == 0: return P
        sz = np.bincount(lab.ravel())[1:]
        # drop components <= size voxels only
        keep = np.zeros(n + 1, bool); keep[np.arange(1, n + 1)[sz > size]] = True
        return keep[lab]
    raise ValueError(mode)


def main():
    inv = {'t009_keys': 8, 't009_rows': 32, 't009_smoke_debug': ['4 pure python/tensor errors at 19/42 before GLB export; no mesh produced'],
           't006_dedup': [], 'extra_seed123': [], 't003_extension': [], 'logits': {}, 'files': {}}
    # inventory + T006 dedup
    for no, s in [(n, 42) for n in MAIN6] + SEED123:
        kd = T9 / f'runs/{no:03d}__s{s}'
        o64 = np.load(kd / 'pred_occ64.npy'); lg = np.load(kd / 'ss/ss_logits64.npy')
        t6p = T6 / f'runs/1024__clean__{no:03d}__s{s}/ss/ss_occ64.npy'
        dedup = bool(t6p.is_file() and np.array_equal(o64, np.load(t6p)))
        inv['t006_dedup'].append({'object': no, 'seed': s, 't006_match': dedup, 'pred_occ64_sha16': sh(o64)})
        inv['logits'][f'{no:03d}__s{s}'] = {'dtype': str(lg.dtype), 'shape': list(lg.shape), 'min': float(lg.min()), 'max': float(lg.max()),
                                            'frac_gt0': float((lg > 0).mean()), 'frac_0_to_0p5': float(((lg > 0) & (lg <= 0.5)).mean()),
                                            'frac_0p5_to_2': float(((lg > 0.5) & (lg <= 2)).mean()), 'frac_2_to_4': float(((lg > 2) & (lg <= 4)).mean())}
    for no in [57, 82, 265, 399]:
        t6p = T6 / f'runs/1024__clean__{no:03d}__s123/ss/ss_occ64.npy'
        t6l = T6 / f'runs/1024__clean__{no:03d}__s123/ss/ss_logits64.npy'
        if t6p.is_file() and t6l.is_file():
            inv['extra_seed123'].append({'object': no, 'seed': 123, 'occ64_sha16': sh(np.load(t6p)), 'logits_sha16': sh(np.load(t6l))})
    (OUT / 'input_inventory.json').write_text(json.dumps(inv, indent=2) + '\n')

    # ---- support error by object (main6 seed42 + seed123 sensitivity) ----
    sup_rows = []; align_rows = []; region_rows = []; thr_rows = []
    KEYS = [(n, 42) for n in MAIN6] + SEED123
    for no, s in KEYS:
        kd = T9 / f'runs/{no:03d}__s{s}'
        P64 = np.load(kd / 'pred_occ64.npy'); logits = np.load(kd / 'ss/ss_logits64.npy')
        arr5 = np.load(T5 / f'arrays/{no:03d}.npz')
        R64 = arr5['D64'].astype(bool)
        P32 = pool32_t(P64); R32 = pool32_t(R64)
        rec = {'object': no, 'seed': s, 'group': GID.get(no, -1), 'split': 'main6' if s == 42 else 'seed123_sensitivity',
               'P64_sha16': sh(P64), 'R64_sha16': sh(R64),
               'P32_sha16': sh(P32), 'R32_sha16': sh(R32)}
        for res, P, R in [('64', P64, R64), ('32', P32, R32)]:
            bs = basic_set(P, R)
            rec.update({f'{res}_{k}': v for k, v in bs.items()})
            rec[f'{res}_FP_dist'] = dist_bins(P & ~R, R); rec[f'{res}_FN_dist'] = dist_bins(R & ~P, P)
            rec[f'{res}_tol1'] = tolerant(P, R, 1); rec[f'{res}_tol2'] = tolerant(P, R, 2)
            rec[f'{res}_extP'] = ext(P).tolist(); rec[f'{res}_extR'] = ext(R).tolist()
            rec[f'{res}_comp6_P'] = comp_stats(P, 6); rec[f'{res}_comp26_P'] = comp_stats(P, 26)
            rec[f'{res}_proj3'] = {'side': float((proj_side(P) & proj_side(R)).sum() / max(1, (proj_side(P) | proj_side(R)).sum())),
                                   'top': float((P.any(2) & R.any(2)).sum() / max(1, (P.any(2) | R.any(2)).sum())),
                                   'end': float((P.any(1) & R.any(1)).sum() / max(1, (P.any(1) | R.any(1)).sum()))}
            rec[f'{res}_photo_P'] = photo_metrics(P, no); rec[f'{res}_photo_R'] = photo_metrics(R, no)
        # logits distributions by TP/FP/FN
        for lab, m in [('TP', P64 & R64), ('FP', P64 & ~R64), ('FN', R64 & ~P64)]:
            vs = logits[m]
            rec[f'logits_{lab}'] = {'n': int(len(vs)), 'min': float(vs.min()) if len(vs) else None,
                                    'median': float(np.median(vs)) if len(vs) else None, 'max': float(vs.max()) if len(vs) else None}
        # region errors
        rg = region_errors(P64, R64); rec['region_grid'] = rg['grid']; rec['length_bins'] = rg['length_bins']
        for k, v in rg['grid'].items():
            region_rows.append({'object': no, 'seed': s, 'region': k, **v})
        # oracle sets
        for oname, occ in [('P_cap_R', P64 & R64), ('P_cup_R', P64 | R64), ('R', R64)]:
            rec[f'oracle_{oname}_photo'] = photo_metrics(occ, no)
            rec[f'oracle_{oname}_basic64'] = basic_set(occ, R64)
        sup_rows.append(rec)
        # alignment sensitivity (attribution only; never deployed)
        for name, Q in [('canonical', P64), ('rot180_y', rot180_y(P64))] + [(f'shift_{dx}_{dy}_{dz}', shift3(P64, dx, dy, dz)) for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]]:
            bs = basic_set(Q, R64)
            align_rows.append({'object': no, 'seed': s, 'transform': name, 'iou': bs['iou'], 'precision': bs['precision'], 'recall': bs['recall'],
                               'count': bs['P_count'], 'photo_iou_main': photo_metrics(Q, no)['iou_main'], 'attribution_only': True})
        # threshold curves
        for t in [-2, -1, -0.5, 0, 0.5, 1, 2, 4, 8, 16, 32]:
            Q = logits > t
            bs = basic_set(Q, R64)
            pm = photo_metrics(Q, no)
            thr_rows.append({'object': no, 'seed': s, 'threshold': t, 'count': int(Q.sum()), 'tp': bs['tp'], 'fp': bs['fp'], 'fn': bs['fn'],
                             'precision': bs['precision'], 'recall': bs['recall'], 'iou': bs['iou'], 'photo_iou_main': pm['iou_main'],
                             'photo_iou_127': pm['iou_127']})
    with (OUT / 'support_error_by_object.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sup_rows[0].keys()), extrasaction='ignore'); w.writeheader()
        for r in sup_rows: w.writerow({k: json.dumps(v) if isinstance(v, dict) else v for k, v in r.items()})
    with (OUT / 'alignment_sensitivity.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(align_rows[0].keys())); w.writeheader(); w.writerows(align_rows)
    with (OUT / 'region_error.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys())); w.writeheader(); w.writerows(region_rows)
    with (OUT / 'threshold_curves.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(thr_rows[0].keys())); w.writeheader(); w.writerows(thr_rows)

    # ---- lightweight candidates (calibration 19/82/265, frozen check 57/111/399) ----
    CANDS = ['base', 'thr_0.5', 'thr_1', 'thr_2', 'thr_4', 'drop_low_0.1', 'drop_cc_4_6', 'drop_cc_16_6', 'drop_cc_4_26', 'drop_cc_16_26', 'C_photo_m1', 'C_photo_m2']
    cand_rows = []
    for no, s in KEYS:
        kd = T9 / f'runs/{no:03d}__s{s}'
        logits = np.load(kd / 'ss/ss_logits64.npy'); R64 = np.load(T5 / f'arrays/{no:03d}.npz')['D64'].astype(bool)
        baseP = logits > 0
        for cand in CANDS:
            if cand.startswith('C_photo_'):
                Q = photo_mask_constraint(logits > 0, no, margin=int(cand[-1]))
            else:
                Q = candidate_filters(logits, cand)
            bs = basic_set(Q, R64); pm = photo_metrics(Q, no)
            bsb = basic_set(baseP, R64);pmb = photo_metrics(baseP, no)
            cand_rows.append({'object': no, 'seed': s, 'group': GID.get(no, -1),
                              'split': ('calibration' if no in CAL else 'frozen_check') if s == 42 else 'seed123_sensitivity',
                              'candidate': cand, 'deleted': int(baseP.sum() - Q.sum()), 'kept': int(Q.sum()),
                              'tp': bs['tp'], 'fp': bs['fp'], 'fn': bs['fn'],
                              'd_tp': bs['tp'] - bsb['tp'], 'd_fp': bs['fp'] - bsb['fp'], 'd_fn': bs['fn'] - bsb['fn'],
                              'precision': bs['precision'], 'recall': bs['recall'], 'iou': bs['iou'],
                              'd_precision': bs['precision'] - bsb['precision'], 'd_recall': bs['recall'] - bsb['recall'], 'd_iou': bs['iou'] - bsb['iou'],
                              'photo_iou_main': pm['iou_main'], 'd_photo_main': pm['iou_main'] - pmb['iou_main'],
                              'photo_iou_127': pm['iou_127'], 'd_photo_127': pm['iou_127'] - pmb['iou_127'],
                              'photo_iou_204': pm['iou_204'], 'L_over_H_abs_err': pm['L_over_H_abs_err'], 'd_LH_err': (pm['L_over_H_abs_err'] - pmb['L_over_H_abs_err']) if pm['L_over_H_abs_err'] is not None else None,
                              'P32_count': int(pool32_t(Q).sum()), 'comp26': comp_stats(Q, 26)['n']})
    with (OUT / 'candidate_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cand_rows[0].keys())); w.writeheader(); w.writerows(cand_rows)

    # ---- quick summary to console ----
    import collections
    cal = [r for r in cand_rows if r['split'] == 'calibration']; chk = [r for r in cand_rows if r['split'] == 'frozen_check']
    print('=== calibration (19/82/265) candidate medians (delta vs base) ===')
    for c in CANDS:
        q = [r for r in cal if r['candidate'] == c]
        print(f"  {c:14s} d_iou={np.median([r['d_iou'] for r in q]):+.4f} d_prec={np.median([r['d_precision'] for r in q]):+.4f} d_rec={np.median([r['d_recall'] for r in q]):+.4f} d_photo={np.median([r['d_photo_main'] for r in q]):+.4f} del={np.median([r['deleted'] for r in q]):.0f}")
    print('=== frozen check (57/111/399) ===')
    for c in CANDS:
        q = [r for r in chk if r['candidate'] == c]
        print(f"  {c:14s} d_iou={np.median([r['d_iou'] for r in q]):+.4f} d_prec={np.median([r['d_precision'] for r in q]):+.4f} d_rec={np.median([r['d_recall'] for r in q]):+.4f} d_photo={np.median([r['d_photo_main'] for r in q]):+.4f} del={np.median([r['deleted'] for r in q]):.0f}")


if __name__ == '__main__':
    main()
