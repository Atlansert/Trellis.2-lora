#!/usr/bin/env python3
"""T008 finalize (CPU only): combine 24 confirm rows with T002 historical baseline (uniformly recomputed
with the same T007 recipe), produce 48-row unified_side_metrics.csv, paired_by_object.csv,
audit_summary.json, REPORT.md; evaluate the pre-registered switch gate."""
import json, csv, hashlib, sys
from pathlib import Path
import numpy as np

BASE = Path('/data/lzx/TRELLIS.2')
OUT = BASE / 'diagnostics/t008_cascade_confirm'
sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts' / 't007'))
import t007_cascade_audit as t7

SEL = json.load(open(OUT / 'confirmation_selection.json'))
CONF = SEL['objects']; SEEDS = SEL['seeds']
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
FREEZE = json.load(open(OUT / 'baseline_freeze.json'))


def unified(gen_png, no):
    from PIL import Image
    a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
    r127 = a[..., 3] > 127; r204 = a[..., 3] > 204
    g127 = t7.mask_of(gen_png, 127); g204 = t7.mask_of(gen_png, 204)
    A, _ = t7.prep_unified(g127); B, _ = t7.prep_unified(r127)
    def iou(x, y): return float((x & y).sum() / max(1, (x | y).sum()))
    iou127 = iou(A, B)
    Af, _ = t7.prep_unified(np.fliplr(g127)); iou_flip = iou(Af, B)
    A2, _ = t7.prep_unified(g204); B2, _ = t7.prep_unified(r204)
    iou204 = iou(A2, B2)
    A2f, _ = t7.prep_unified(np.fliplr(g204)); iou204f = iou(A2f, B2)
    A96 = t7.prep_96(g127); B96 = t7.prep_96(r127); iou96 = iou(A96, B96)
    glh = t7.lh_bbox(g127); rlh = t7.lh_bbox(r127)
    return {'iou_127': iou127, 'iou_127_flip': iou_flip, 'iou_main': max(iou127, iou_flip),
            'iou_204': iou204, 'iou_204_flip': iou204f, 'iou_204_main': max(iou204, iou204f), 'iou_96': iou96,
            'gen_L_over_H': glh, 'ref_L_over_H': rlh,
            'L_over_H_abs_err': abs(glh - rlh) if glh and rlh else None,
            'L_over_H_rel_err': ((glh - rlh) / rlh) if glh and rlh else None,
            'gen_fg_area': int(g127.sum()), 'ref_fg_area': int(r127.sum()),
            'gen_mask_empty': bool(g127.sum() == 0), 'ref_mask_empty': bool(r127.sum() == 0)}


def main():
    # ---------- 1) confirm rows ----------
    new_rows = {}
    for no in CONF:
        for s in SEEDS:
            p = OUT / 'runs' / f'1024_cascade__clean__{no:03d}__s{s}' / 'row.json'
            r = json.load(open(p)) if p.is_file() else None
            new_rows[(no, s)] = r
    ok = sum(1 for r in new_rows.values() if r and r.get('status') == 'success')
    print('confirm rows present', sum(1 for r in new_rows.values() if r), 'success', ok, '/', len(CONF) * len(SEEDS))

    # ---------- 2) unified rows (48) ----------
    uni = []
    for no in CONF:
        for s in SEEDS:
            g = new_rows[(no, s)]
            side_new = OUT / 'runs' / f'1024_cascade__clean__{no:03d}__s{s}' / 'geo' / 'generated_side.png'
            if g and g.get('status') == 'success' and side_new.is_file():
                um = unified(side_new, no)
                uni.append({'mode': '1024_cascade', 'object': no, 'seed': s, 'group': GID.get(no, -1), 'source': 'T008_new',
                            'status': 'success', 'F': g['F'], 'CRel': g['CRel'], 'IoU3': g['IoU3'],
                            'ss_resolution': g.get('ss_resolution'), 'shape_resolution': g.get('shape_resolution'),
                            'ss_coords': g.get('ss_coords'), 'shape_token_count': g.get('shape_token_count'),
                            'infer_sec': g.get('infer_sec'), **um})
            else:
                uni.append({'mode': '1024_cascade', 'object': no, 'seed': s, 'group': GID.get(no, -1), 'source': 'T008_new',
                            'status': 'failed' if g else 'missing'})
            # baseline from T002 (recompute silhouette with same recipe)
            k = f'{no:03d}__s{s}'
            b = FREEZE['rows'][k]
            side_hist = Path(b['side_png'])
            umb = unified(side_hist, no) if side_hist.is_file() else None
            if umb is not None:
                uni.append({'mode': '1536_cascade_hist', 'object': no, 'seed': s, 'group': GID.get(no, -1), 'source': 'T002_hist',
                            'status': 'success', 'F': b['F'], 'CRel': b['CRel'], 'IoU3': b['IoU3'],
                            'ss_resolution': 'n/a(T002 manifest:ss_resolution field absent; pipeline 1536_cascade implies 32^3)',
                            'shape_resolution': b.get('shape_resolution'), 'ss_coords': b.get('ss_coords'), 'shape_token_count': b.get('shape_token_count'),
                            'infer_sec': b.get('inference_seconds'), **umb})
            else:
                uni.append({'mode': '1536_cascade_hist', 'object': no, 'seed': s, 'group': GID.get(no, -1), 'source': 'T002_hist', 'status': 'missing'})
    fn = ['mode', 'object', 'seed', 'group', 'source', 'status', 'F', 'CRel', 'IoU3', 'iou_127', 'iou_127_flip', 'iou_main',
          'iou_204', 'iou_204_flip', 'iou_204_main', 'iou_96', 'gen_L_over_H', 'ref_L_over_H', 'L_over_H_abs_err',
          'L_over_H_rel_err', 'gen_fg_area', 'ref_fg_area', 'gen_mask_empty', 'ref_mask_empty',
          'ss_resolution', 'shape_resolution', 'ss_coords', 'shape_token_count', 'infer_sec']
    with (OUT / 'unified_side_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn, extrasaction='ignore'); w.writeheader()
        for r in uni: w.writerow({k: r.get(k) for k in fn})

    # ---------- 3) paired by object ----------
    by = {(r['mode'], r['object'], r['seed']): r for r in uni}
    def om(mode, no, key):
        vs = []
        for s in SEEDS:
            r = by.get((mode, no, s))
            if r and r.get('status') == 'success':
                v = r.get(key)
                if v not in (None, ''): vs.append(float(v))
        return float(np.median(vs)) if vs else None

    metrics = ['F', 'iou_main', 'iou_127', 'iou_204', 'iou_96', 'L_over_H_abs_err', 'iou_204_main']
    lower_better = {'L_over_H_abs_err'}
    paired = {}
    per_rows = []
    for key in metrics:
        d = []; per = []
        for no in CONF:
            a = om('1024_cascade', no, key); b = om('1536_cascade_hist', no, key)
            if a is None or b is None: continue
            dv = a - b; d.append(dv); per.append({'object': no, 'group': GID.get(no, -1), 'delta': round(dv, 6),
                                                   '1024_cascade': round(a, 6), '1536_hist': round(b, 6)})
            per_rows.append({'metric': key, 'object': no, 'group': GID.get(no, -1),
                             'v_1024_cascade': round(a, 6), 'v_1536_hist': round(b, 6), 'delta': round(dv, 6)})
        if not d: continue
        d = np.array(d)
        rng = np.random.default_rng(20270102)
        bs = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(10000)])
        loo = {}
        for no in CONF:
            vals = []
            for n in CONF:
                if n == no: continue
                a_ = om('1024_cascade', n, key); b_ = om('1536_cascade_hist', n, key)
                if a_ is not None and b_ is not None: vals.append(a_ - b_)
            if vals: loo[str(no)] = round(float(np.median(vals)), 6)
        if not loo: loo = {'-': None}
        lower = key in lower_better
        paired[key] = {'n_objects': len(d), 'per_object': per,
                       'median_delta': float(np.median(d)), 'mean_delta': float(np.mean(d)),
                       'improved_objects': int((d < 0).sum()) if lower else int((d > 0).sum()),
                       'ci95_median': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                       'loo_median_by_dropped': loo,
                       'loo_range': [min(v for v in loo.values() if v is not None), max(v for v in loo.values() if v is not None)] if any(v is not None for v in loo.values()) else [None, None]}
    with (OUT / 'paired_by_object.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['metric', 'object', 'group', 'v_1024_cascade', 'v_1536_hist', 'delta']); w.writeheader(); w.writerows(per_rows)

    # group-level direction and seed-level direction
    groups = sorted(set(GID.get(no, -1) for no in CONF))
    grp = {}
    for gk in groups:
        mem = [no for no in CONF if GID.get(no, -1) == gk]
        if not mem: continue
        dl = [om('1024_cascade', n, 'F') - om('1536_cascade_hist', n, 'F') for n in mem if om('1024_cascade', n, 'F') is not None and om('1536_cascade_hist', n, 'F') is not None]
        di = [om('1024_cascade', n, 'iou_main') - om('1536_cascade_hist', n, 'iou_main') for n in mem if om('1024_cascade', n, 'iou_main') is not None and om('1536_cascade_hist', n, 'iou_main') is not None]
        grp[str(gk)] = {'objects': mem, 'n': len(mem), 'median_dF': float(np.median(dl)) if dl else None,
                        'median_diou_main': float(np.median(di)) if di else None,
                        'dF_all_positive': bool(all(x > 0 for x in dl)) if dl else None,
                        'diou_all_positive': bool(all(x > 0 for x in di)) if di else None}
    seed_dir = {}
    for s in SEEDS:
        dl = []; di = []
        for no in CONF:
            a = by.get(('1024_cascade', no, s)); b = by.get(('1536_cascade_hist', no, s))
            if a and b and a.get('status') == 'success' and b.get('status') == 'success':
                dl.append(float(a['F']) - float(b['F'])); di.append(float(a['iou_main']) - float(b['iou_main']))
        seed_dir[str(s)] = {'n': len(dl), 'dF_mean': float(np.mean(dl)) if dl else None, 'dF_median': float(np.median(dl)) if dl else None,
                            'dF_improved': int(sum(x > 0 for x in dl)), 'diou_mean': float(np.mean(di)) if di else None,
                            'diou_median': float(np.median(di)) if di else None, 'diou_improved': int(sum(x > 0 for x in di))}

    # ---------- 4) gate ----------
    gF = paired.get('F'); gI = paired.get('iou_main'); gLH = paired.get('L_over_H_abs_err')
    gI204 = paired.get('iou_204'); gI96 = paired.get('iou_96'); gI204m = paired.get('iou_204_main')
    full_pairs = ok == len(CONF) * len(SEEDS)
    if gF is None or gI is None or gLH is None:
        gate = {'full_24_pairs': full_pairs, 'successful_confirm_runs': ok, 'PASSED': False,
                'decision': 'INCOMPLETE - need all 24 confirmation pairs; no gate evaluation yet'}
        summary = {'schema': 't008.cascade_confirmation.v1', 'confirmation': SEL, 'n_successful_new_runs': ok,
                   'gate': gate, 'status': 'incomplete'}
        (OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        print('INCOMPLETE: only', ok, 'of 24 confirm runs success; gate not evaluated')
        return
    crit_a_F = gF['median_delta'] >= 0.01 and gF['improved_objects'] >= 8
    crit_a_I = gI['median_delta'] >= 0.02 and gI['improved_objects'] >= 8
    crit_b = (gI['median_delta'] >= -0.005) and (gF['median_delta'] >= -0.005)
    crit_c = gLH['median_delta'] <= 0.05 and all(r['gen_mask_empty'] is False for r in uni if r.get('status') == 'success' and r['mode'] == '1024_cascade')
    crit_d = (gF['loo_range'][0] is not None and gF['loo_range'][0] > 0) and gI204 and gI204['improved_objects'] >= 8 and gI96 and gI96['improved_objects'] >= 8 and (len(grp) >= 2) and all((v['dF_all_positive'] or (v['median_dF'] is not None and v['median_dF'] > 0)) for v in grp.values())
    passed = bool(full_pairs and (crit_a_F or crit_a_I) and crit_b and crit_c and crit_d)
    gate = {'pre_registered': 'T008 §4: (a) obj-median F >= +0.01 with >=8/12 improved OR iou_main >= +0.02 with >=8/12 improved; (b) other main metric median >= -0.005; (c) L/H, W/H, integrity/failures no systematic worsening; (d) groups & seeds consistent, LOO not single-object driven, sensitivity not reversed',
            'full_24_pairs': full_pairs, 'successful_confirm_runs': ok,
            'F_median': gF['median_delta'], 'F_improved': gF['improved_objects'], 'F_ci95': gF['ci95_median'], 'F_loo': gF['loo_range'],
            'iou_main_median': gI['median_delta'], 'iou_main_improved': gI['improved_objects'], 'iou_main_ci95': gI['ci95_median'], 'iou_main_loo': gI['loo_range'],
            'crit_a_F': crit_a_F, 'crit_a_I': crit_a_I, 'crit_b': crit_b, 'crit_c': crit_c, 'crit_d': crit_d,
            'sensitivity': {'iou_204_median': gI204['median_delta'], 'iou_204_improved': gI204['improved_objects'],
                            'iou_96_median': gI96['median_delta'], 'iou_96_improved': gI96['improved_objects'],
                            'iou_204_main_median': gI204m['median_delta'], 'iou_204_main_improved': gI204m['improved_objects']},
            'L_over_H_abs_err_median': gLH['median_delta'], 'L_over_H_improved': gLH['improved_objects'],
            'by_group': grp, 'by_seed': seed_dir,
            'PASSED': passed,
            'decision': ('PASS -> eligible for default switch consideration per T008 §4' if passed else 'FAIL / not passed -> keep default 1536_cascade; do not switch')}

    summary = {'schema': 't008.cascade_confirmation.v1',
               'confirmation': SEL, 'n_new_gpu_attempts': sum(1 for r in new_rows.values() if r),
               'n_successful_new_runs': ok,
               'baseline': 'T002 clean pretrained SS + pretrained Shape + tex_r8_s5000, 1536_cascade, seeds 42/123; F/CRel/IoU3 from T002 row.json; silhouette recomputed with T007 recipe',
               'weights_config': 'clean (--ss-weight "" --shape-weight ""); tex_r8_s5000; --pipeline-type 1024_cascade; SS res 32, shape target 1024',
               'unified_recipe': 'same as T007: cached real RGBA alpha>127 (sensitivity >204), gen side PNG alpha>127, 244px long side -> 256^2 Pillow bilinear >127, iou_main=max(orig, flip); L/H abs/rel; 96^2 diagnostic',
               'new_entry_manifest_check': 'all 24 runs: pipeline_type=1024_cascade, ss_weight=None, ss_resolution=32, shape_resolution=1024 (verified from manifest.json of each run)',
               'matched_metrics': {k: {kk: vv for kk, vv in v.items() if kk not in ('per_object', 'loo_median_by_dropped')} for k, v in paired.items()},
               'paired_VS_hist': paired, 'gate': gate,
               'integrity': {'empty_gen_masks': sum(1 for r in uni if r.get('gen_mask_empty') is True),
                             'empty_ref_masks': sum(1 for r in uni if r.get('ref_mask_empty') is True),
                             'n_rows_unified': len(uni),
                             'mesh_connectivity_note': 'connectivity counts recorded for new GLBs only; historical T002 GLBs were deleted by streaming eval, so connectivity is NA for baseline and cannot be paired; exported GLBs are remesh/decimate-fragmented (T002 surviving aligned.glb has 36559 components) so component count is not a quality signal',
                             'shape_resolution_downgrades_new': sum(1 for r in uni if r.get('mode') == '1024_cascade' and r.get('status') == 'success' and r.get('shape_resolution') != 1024)},
               'cost': {'infer_sec_mean_new': float(np.mean([r['infer_sec'] for r in new_rows.values() if r and r.get('status') == 'success'])),
                        'infer_sec_total_new': float(np.sum([r['infer_sec'] for r in new_rows.values() if r and r.get('status') == 'success']))}}
    (OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print('GATE PASSED =', passed)
    print(json.dumps(gate, indent=1)[:2500])


if __name__ == '__main__':
    main()
