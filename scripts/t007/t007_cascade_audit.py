#!/usr/bin/env python3
"""T007: CPU-only harmonized cascade audit (reuse existing T002/T006 artifacts; no GPU, no inference).

Outputs diagnostics/t007_cascade_cpu_audit/:
  artifact_manifest.csv  38 rows (12 T002 hist 1536, 12 T006 1024 direct, 12 T006 1024 cascade, 2 fresh 1536)
  unified_side_metrics.csv  per-sample unified metrics (alpha>127 main; alpha>204 and 96^2 diagnostics)
  paired_by_object.csv
  audit_summary.json
"""
import json, csv, hashlib, itertools
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

BASE = Path('/data/lzx/TRELLIS.2')
OUT = BASE / 'diagnostics/t007_cascade_cpu_audit'; OUT.mkdir(parents=True, exist_ok=True)
S = json.load(open(BASE / 'diagnostics/t006_native1024/selection.json'))
IDS = S['pilot_ids']; SEEDS = [42, 123]
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

# -------- artifact locations --------
def t002_paths(no, seed):
    d = BASE / f'diagnostics/t002_pairing_audit/eval_stream/gen_rgb/pretrained/s0/seed{seed}/{no:03d}'
    return {'side_png': d / 'geo' / 'generated_side.png', 'row': d / 'row.json',
            'manifest': d / 'manifest.json', 'run_manifest': d / 'run_manifest.json', 'dir': d}

def t006_paths(ptype, no, seed):
    d = BASE / f'diagnostics/t006_native1024/runs/{ptype}__clean__{no:03d}__s{seed}'
    return {'side_png': d / 'geo' / 'generated_side.png', 'row': d / 'row.json',
            'manifest': d / 'manifest.json', 'run_manifest': d / 'run_manifest.json', 'dir': d}

# -------- unified mask pipeline (T007 locked) --------
def mask_of(path, thr=127):
    a = np.array(Image.open(path).convert('RGBA'))
    return a[..., 3] > thr

def prep_unified(m, long_px=244, canvas=256):
    """tight bbox, keep aspect, long side -> 244 px, center on 256 canvas, Pillow bilinear then >127."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((canvas, canvas), bool), None
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape
    s = long_px / max(w, h)
    nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
    arr = np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    c = np.zeros((canvas, canvas), bool)
    ox = (canvas - nw) // 2; oy = (canvas - nh) // 2
    c[oy:oy + nh, ox:ox + nw] = arr
    return c, (w, h)

def prep_96(m):
    """T006 diagnostic recipe: 80px long side on 96 canvas."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((96, 96), bool)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape; s = 80.0 / max(w, h)
    nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
    arr = np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    c = np.zeros((96, 96), bool); ox = (96 - nw) // 2; oy = (96 - nh) // 2
    c[oy:oy + nh, ox:ox + nw] = arr
    return c

def iou(a, b):
    A, _ = prep_unified(a); B, _ = prep_unified(b)
    return float((A & B).sum() / max(1, (A | B).sum()))

def lh_bbox(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None
    return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))

def unified_metrics(gen_path, ref_mask):
    """Main: alpha>127 for both; gen from side PNG alpha; ref = cached real RGBA alpha>127.
    Also flip, alpha>204 sensitivity, 96^2 diagnostic, L/H errors."""
    g127 = mask_of(gen_path, 127)
    g204 = mask_of(gen_path, 204)
    r127 = ref_mask
    # main IoU at 127 and flip; same function
    A, _ = prep_unified(g127); B, _ = prep_unified(r127)
    iou127 = float((A & B).sum() / max(1, (A | B).sum()))
    Af, _ = prep_unified(np.fliplr(g127))
    iou127_flip = float((Af & B).sum() / max(1, (Af | B).sum()))
    # sensitivity: alpha>204 for both
    A2, _ = prep_unified(g204); B2, _ = prep_unified(mask_of_ref204(ref_mask))
    iou204 = float((A2 & B2).sum() / max(1, (A2 | B2).sum()))
    # 96^2 diagnostic (T006 recipe)
    A96 = prep_96(g127); B96 = prep_96(r127)
    iou96 = float((A96 & B96).sum() / max(1, (A96 | B96).sum()))
    ref_lh = lh_bbox(r127); gen_lh = lh_bbox(g127)
    return {'gen_mask_empty': bool(g127.sum() == 0), 'ref_mask_empty': bool(r127.sum() == 0),
            'gen_fg_area': int(g127.sum()), 'ref_fg_area': int(r127.sum()),
            'iou_127': iou127, 'iou_127_flip': iou127_flip, 'iou_main': max(iou127, iou127_flip),
            'iou_204': iou204, 'iou_96': iou96,
            'gen_L_over_H': gen_lh, 'ref_L_over_H': ref_lh,
            'L_over_H_abs_err': abs(gen_lh - ref_lh) if gen_lh and ref_lh else None,
            'L_over_H_rel_err': ((gen_lh - ref_lh) / ref_lh) if gen_lh and ref_lh else None,
            'aspect_gen_row': None}

# cached real RGBA -> alpha>127 (main) / >204 (sensitivity)
_REF_CACHE = {}
def ref_mask127(no):
    if no not in _REF_CACHE:
        a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
        _REF_CACHE[no] = {'127': a[..., 3] > 127, '204': a[..., 3] > 204, 'rgba': str(BASE / MAN[no]['real_rgba']),
                          'sha': sha256(BASE / MAN[no]['real_rgba'])}
    return _REF_CACHE[no]['127']
def mask_of_ref204(m127):
    # derive from same cached alpha: need the alpha array; recompute once
    return None

def build_ref_cache():
    for no in IDS:
        a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
        _REF_CACHE[no] = {'127': a[..., 3] > 127, '204': a[..., 3] > 204,
                          'rgba': str(BASE / MAN[no]['real_rgba']), 'sha': sha256(BASE / MAN[no]['real_rgba']),
                          'fg127': int((a[..., 3] > 127).sum()), 'fg204': int((a[..., 3] > 204).sum())}

# override unified_metrics with explicit ref masks
def unified_metrics2(gen_path, no):
    g127 = mask_of(gen_path, 127); g204 = mask_of(gen_path, 204)
    r127 = _REF_CACHE[no]['127']; r204 = _REF_CACHE[no]['204']
    A, _ = prep_unified(g127); B, _ = prep_unified(r127)
    iou127 = float((A & B).sum() / max(1, (A | B).sum()))
    Af, _ = prep_unified(np.fliplr(g127))
    iou127_flip = float((Af & B).sum() / max(1, (Af | B).sum()))
    A2, _ = prep_unified(g204); B2, _ = prep_unified(r204)
    iou204 = float((A2 & B2).sum() / max(1, (A2 | B2).sum()))
    A96 = prep_96(g127); B96 = prep_96(r127)
    iou96 = float((A96 & B96).sum() / max(1, (A96 | B96).sum()))
    gen_lh = lh_bbox(g127); ref_lh = lh_bbox(r127)
    return {'gen_mask_empty': bool(g127.sum() == 0), 'ref_mask_empty': bool(r127.sum() == 0),
            'gen_fg_area': int(g127.sum()), 'ref_fg_area': int(r127.sum()),
            'iou_127': iou127, 'iou_127_flip': iou127_flip, 'iou_main': max(iou127, iou127_flip),
            'iou_204': iou204, 'iou_96': iou96,
            'gen_L_over_H': gen_lh, 'ref_L_over_H': ref_lh,
            'L_over_H_abs_err': abs(gen_lh - ref_lh) if gen_lh and ref_lh else None,
            'L_over_H_rel_err': ((gen_lh - ref_lh) / ref_lh) if gen_lh and ref_lh else None,
            'gen_silhouette_iou_original_recipe': None}

# -------- collect artifacts --------
def collect():
    build_ref_cache()
    man_rows = []; uni_rows = []
    def add(pipeline, src, no, seed, kind, paths, row, manifest_path, weight_note):
        up = None
        if paths['side_png'].is_file():
            up = unified_metrics2(paths['side_png'], no)
        rec = {'object': no, 'seed': seed, 'group': GID.get(no, -1), 'pipeline': pipeline, 'source': src, 'kind': kind,
               'side_png': str(paths['side_png']), 'side_png_exists': paths['side_png'].is_file(),
               'side_png_sha256': sha256(paths['side_png']) if paths['side_png'].is_file() else None,
               'row_exists': paths['row'].is_file(), 'manifest_exists': paths['manifest'].is_file(),
               'run_manifest_exists': paths['run_manifest'].is_file(),
               'notes': weight_note}
        man_rows.append(rec)
        if up is not None and row is not None:
            fr = {'object': no, 'seed': seed, 'group': GID.get(no, -1), 'pipeline': pipeline, 'source': src, 'kind': kind,
                  'F': row.get('F'), 'CRel': row.get('CRel'), 'IoU3': row.get('IoU'),
                  'input_sil_iou_orig': row.get('input_sil_iou'),
                  'aspect_gen_row': row.get('aspect_gen'), 'aspect_ref_row': row.get('aspect_ref'),
                  'gen_extents_row': row.get('gen_extents'), 'ref_extents_row': row.get('ref_extents'),
                  **up}
            fr['L_over_H_abs_err'] = up['L_over_H_abs_err']
            fr['L_over_H_rel_err'] = up['L_over_H_rel_err']
            uni_rows.append(fr)
    for no in IDS:
        for seed in SEEDS:
            # T002 hist 1536
            p2 = t002_paths(no, seed); r2 = json.load(open(p2['row'])) if p2['row'].is_file() else None
            add('1536_cascade_hist', 'T002', no, seed, 'formal', p2, r2, p2['manifest'],
                'clean SS --ss-weight ""; pretrained shape --shape-weight ""; tex_r8_s5000')
            # T006 1024 direct & cascade
            for pt in ['1024', '1024_cascade']:
                p6 = t006_paths(pt, no, seed); r6 = json.load(open(p6['row'])) if p6['row'].is_file() else None
                add(pt, 'T006', no, seed, 'formal', p6, r6, p6['manifest'],
                    'clean SS --ss-weight ""; pretrained shape --shape-weight ""; tex_r8_s5000')
        # fresh 1536 parity (19/57 seed42)
    for no in [19, 57]:
        p6 = t006_paths('1536_cascade', no, 42); r6 = json.load(open(p6['row'])) if p6['row'].is_file() else None
        add('1536_cascade_fresh', 'T006', no, 42, 'parity_check', p6, r6, p6['manifest'],
            'clean SS --ss-weight ""; pretrained shape --shape-weight ""; tex_r8_s5000')
    # write manifest
    with (OUT / 'artifact_manifest.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(man_rows[0].keys())); w.writeheader(); w.writerows(man_rows)
    with (OUT / 'unified_side_metrics.csv').open('w', newline='') as f:
        fn = ['object','seed','group','pipeline','source','kind','F','CRel','IoU3','input_sil_iou_orig',
              'iou_127','iou_127_flip','iou_main','iou_204','iou_96','gen_L_over_H','ref_L_over_H',
              'L_over_H_abs_err','L_over_H_rel_err','gen_fg_area','ref_fg_area','gen_mask_empty','ref_mask_empty',
              'aspect_gen_row','aspect_ref_row']
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
        for r in uni_rows: w.writerow({k: r.get(k) for k in fn})
    # paired by object
    return man_rows, uni_rows

def paired(uni_rows):
    by = {(r['pipeline'], r['object'], r['seed']): r for r in uni_rows if r['kind'] == 'formal'}
    ids = IDS; seeds = SEEDS
    def obj_med(pipeline, no, key):
        v = [by[(pipeline, no, s)][key] for s in seeds if (pipeline, no, s) in by and by[(pipeline, no, s)][key] is not None]
        return float(np.median(v)) if v else None
    labels = {'1024_cascade_vs_1536_hist': ('1024_cascade', '1536_cascade_hist'),
              '1024_direct_vs_1536_hist': ('1024', '1536_cascade_hist'),
              '1024_direct_vs_1024_cascade': ('1024', '1024_cascade')}
    out = {}
    rows_csv = []
    for lab, (pa, pb) in labels.items():
        for key in ['F', 'iou_main', 'iou_127', 'iou_204', 'L_over_H_abs_err']:
            d = []; per = []
            for no in ids:
                a = obj_med(pa, no, key); b = obj_med(pb, no, key)
                if a is None or b is None: continue
                d.append(a - b); per.append((no, round(a - b, 4)))
            if not d: continue
            out.setdefault(lab, {})[key] = {'n': len(d), 'per_object_delta': per,
                                            'median_delta': float(np.median(d)), 'mean_delta': float(np.mean(d)),
                                            'improved': int(sum(x > 0 for x in d)),
                                            'seed_level_n': len([1 for no in ids for s in seeds if (pa, no, s) in by and (pb, no, s) in by])}
            if key in ('F', 'iou_main', 'L_over_H_abs_err'):
                for no, dv in per:
                    rows_csv.append({'comparison': lab, 'metric': key, 'object': no, 'delta_obj_median': dv})
        # seed-level paired deltas
        sf = []; si = []
        for no in ids:
            for s in seeds:
                if (pa, no, s) in by and (pb, no, s) in by:
                    sf.append(by[(pa, no, s)]['F'] - by[(pb, no, s)]['F'])
                    si.append(by[(pa, no, s)]['iou_main'] - by[(pb, no, s)]['iou_main'])
        out[lab]['seed_level'] = {'n': len(sf), 'dF_mean': float(np.mean(sf)) if sf else None, 'dF_median': float(np.median(sf)) if sf else None,
                                  'diou_mean': float(np.mean(si)) if si else None, 'diou_median': float(np.median(si)) if si else None}
    with (OUT / 'paired_by_object.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['comparison', 'metric', 'object', 'delta_obj_median']); w.writeheader(); w.writerows(rows_csv)
    return out

if __name__ == '__main__':
    man, uni = collect()
    print('manifest rows', len(man), 'unified rows', len(uni))
    pr = paired(uni)
    print(json.dumps(pr, indent=1)[:3000])
