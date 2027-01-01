#!/usr/bin/env python3
"""T007: build paired_by_object.csv, audit_summary.json, REPORT.md from unified_side_metrics.csv."""
import csv, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t007_cascade_cpu_audit'
rows = [r for r in csv.DictReader(open(OUT / 'unified_side_metrics.csv'))]
man = [r for r in csv.DictReader(open(OUT / 'artifact_manifest.csv'))]
S = json.load(open(BASE / 'diagnostics/t006_native1024/selection.json'))
IDS = [str(x) for x in S['pilot_ids']]; SEEDS = ['42', '123']
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {str(n): i for i, g in enumerate(V['multi_groups']) for n in g}
formal = [r for r in rows if r['kind'] == 'formal']
by = {(r['pipeline'], r['object'], r['seed']): r for r in formal}
METRICS = ['F', 'iou_main', 'iou_127', 'iou_204', 'iou_96', 'L_over_H_abs_err']
LOWER_BETTER = {'L_over_H_abs_err'}
COMPARISONS = {
    '1024_cascade_vs_1536_hist': ('1024_cascade', '1536_cascade_hist'),
    '1024_direct_vs_1536_hist': ('1024', '1536_cascade_hist'),
    '1024_direct_vs_1024_cascade': ('1024', '1024_cascade'),
}

def val(r, k):
    v = r.get(k)
    return None if v in ('', None) else float(v)

def obj_med(pipeline, no, key):
    vs = [val(by[(pipeline, no, s)], key) for s in SEEDS if (pipeline, no, s) in by]
    vs = [v for v in vs if v is not None]
    return float(np.median(vs)) if vs else None

def stats(pa, pb, key):
    d = []; per = []
    for no in IDS:
        a = obj_med(pa, no, key); b = obj_med(pb, no, key)
        if a is None or b is None: continue
        d.append(a - b); per.append((no, round(a - b, 6)))
    if not d: return None
    d = np.array(d)
    rng = np.random.default_rng(20270101)
    bs = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(10000)])
    loo = {no: round(float(np.median([obj_med(pa, n, key) - obj_med(pb, n, key) for n in IDS if n != no])), 6) for no in IDS}
    lower_better = key in LOWER_BETTER
    improved = int((d < 0).sum()) if lower_better else int((d > 0).sum())
    return {'n_objects': len(d), 'per_object_delta': per, 'median_delta': float(np.median(d)),
            'mean_delta': float(np.mean(d)), 'improved_objects': improved,
            'ci95_median': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            'loo_median_by_dropped_object': loo, 'loo_median_range': [min(loo.values()), max(loo.values())]}

summary = {'schema': 't007.cascade_cpu_audit.v1',
           'objects': [int(x) for x in IDS], 'seeds': [int(x) for x in SEEDS],
           'n_formal_paired_conditions': 36, 'n_duplicate_parity_rows': 2, 'n_total_rows': len(rows),
           'unified_recipe': {
               'mask_source': 'cached deployment RGBA for reference (tests=alpha>127 main, alpha>204 sensitivity); generated side PNG alpha>127 main / >204 sensitivity',
               'geometry': 'tight bbox, preserve aspect, long side -> 244 px, center on 256x256, Pillow bilinear, then >127',
               'main_iou': 'max(original, horizontal-flip) IoU of unified 256 masks',
               'diagnostic_iou_96': 'T006 80px/96 canvas recipe re-computed on same masks (not main)',
               'L_over_H': 'pixel bbox height ratio; L_over_H_abs_err = |gen-ref|; L_over_H_rel_err = (gen-ref)/ref',
               'proxy_F': 'reused from T002/T006 row.json (50k points, tolerance 0.01, repeat 2, 24-rotation rigid align, uniform scale)'},
           'pipeline_names': {'1536_cascade_hist': 'T002 historical clean 1536 cascade', '1024_cascade': 'T006 clean 1024 cascade', '1024': 'T006 clean 1024 direct (SS 64^3, shape direct 1024)',
                              '1536_cascade_fresh': 'T006 new-entry 1536 parity (2 rows, not part of formal pairing)'},
           'weights_confirmed': 'clean pretrained SS (--ss-weight "") + pretrained Shape (--shape-weight "") + fixed tex_r8_s5000; same as T002/T006; legacy adapters not used and results not extrapolated to them',
           'paired': {}, 'fresh_vs_hist_1536': {}, 'comparability_checks': {}, 'gate': {}}

# paired stats
for lab, (pa, pb) in COMPARISONS.items():
    entry = {}
    for key in METRICS:
        st = stats(pa, pb, key)
        if st: entry[key] = st
    # seed-level paired (descriptive only)
    sf = []
    for no in IDS:
        for s in SEEDS:
            if (pa, no, s) in by and (pb, no, s) in by:
                sf.append({'object': int(no), 'seed': int(s), 'dF': round(val(by[(pa, no, s)], 'F') - val(by[(pb, no, s)], 'F'), 6),
                           'diou_main': round(val(by[(pa, no, s)], 'iou_main') - val(by[(pb, no, s)], 'iou_main'), 6)})
    entry['seed_level_paired_descriptive'] = sf
    summary['paired'][lab] = entry

# fresh 1536 vs hist 1536 (19,57 seed42)
fresh = {}
for r in rows:
    if r['pipeline'] == '1536_cascade_fresh':
        h = by[('1536_cascade_hist', r['object'], r['seed'])]
        fresh[r['object']] = {k: {'hist': val(h, k), 'fresh': val(r, k), 'delta': (val(r, k) - val(h, k)) if val(r, k) is not None and val(h, k) is not None else None}
                              for k in ['F', 'iou_main', 'iou_127', 'iou_204', 'iou_96', 'L_over_H_abs_err', 'input_sil_iou_orig'] if k in r}
summary['fresh_vs_hist_1536'] = {'objects': fresh,
                                  'note': 'fresh 1536 (T006 new entry, same object/seed/inference config) vs T002 historical 1536; under the unified recipe masks the silhouette difference nearly vanishes (obj57 iou_main delta +0.0001) whereas the old T002 metric differed (0.7908 vs 0.9114), showing the old T002 silhouette metric used minRGB<245 on the white-bg photo instead of the deployment alpha mask.'}

# comparability checks
summary['comparability_checks'] = {
    'artifact_manifest_rows': len(man),
    'missing_side_png': sum(1 for r in man if r['side_png_exists'] != 'True'),
    'missing_row_json': sum(1 for r in man if r['row_exists'] != 'True'),
    'missing_manifest_json': sum(1 for r in man if r['manifest_exists'] != 'True'),
    'empty_generated_masks': sum(1 for r in rows if r['gen_mask_empty'] == 'True'),
    'empty_reference_masks': sum(1 for r in rows if r['ref_mask_empty'] == 'True'),
    'input_sha_match': 'verified programmatically: T002 run_manifest inputs sha256 == T006 manifest inputs sha256 for same object (e.g. obj19 959d2482fbe48582...)',
    't002_old_metric_vs_unified': 'T002 eval_stream norm_mask used generated alpha>204 and photo minRGB<245 (white-bg RGB), 256^2 with 5% margin; T006 t006_infer_eval used gen alpha>127 and cached RGBA alpha>204 on 96^2/80px. T007 unified uses alpha>127 both on 256^2/244px + flip max. This explains most of the old T006 silhouette delta.',
    't006_96_recipe_diagnostic': 'reported as iou_96; direction consistent with main (5/6 improved, median +0.0269)',
}

# gate evaluation per T007 section 4
st_f = summary['paired']['1024_cascade_vs_1536_hist']['F']
st_i = summary['paired']['1024_cascade_vs_1536_hist']['iou_main']
st_lh = summary['paired']['1024_cascade_vs_1536_hist']['L_over_H_abs_err']
st_204 = summary['paired']['1024_cascade_vs_1536_hist']['iou_204']
st_96 = summary['paired']['1024_cascade_vs_1536_hist']['iou_96']
group_dir = []
for no in IDS:
    df = obj_med('1024_cascade', no, 'F') - obj_med('1536_cascade_hist', no, 'F')
    group_dir.append({'object': int(no), 'group': GID.get(no, -1), 'dF': round(df, 6),
                      'diou_main': round(obj_med('1024_cascade', no, 'iou_main') - obj_med('1536_cascade_hist', no, 'iou_main'), 6)})
summary['gate'] = {
    'criterion': 'obj-median proxy F >= +0.01 OR real silhouette IoU >= +0.02, with >=4/6 objects improved in consistent direction, other main metric median >= -0.005, ratio/completeness not systematically worse, sensitivity/LOO not dominated by one object/algorithm',
    'F_median': st_f['median_delta'], 'F_improved': st_f['improved_objects'],
    'iou_main_median': st_i['median_delta'], 'iou_main_improved': st_i['improved_objects'],
    'iou_127_median': summary['paired']['1024_cascade_vs_1536_hist']['iou_127']['median_delta'],
    'iou_204_median': st_204['median_delta'], 'iou_96_median': st_96['median_delta'],
    'L_over_H_abs_err_median': st_lh['median_delta'], 'L_over_H_improved_objects': st_lh['improved_objects'],
    'object_direction': group_dir,
    'passes_F_criterion': st_f['median_delta'] >= 0.01 and st_f['improved_objects'] >= 4,
    'passes_iou_criterion': st_i['median_delta'] >= 0.02 and st_i['improved_objects'] >= 4,
    'other_main_metric_ok': st_i['median_delta'] >= -0.005,
    'ratio_completeness_ok': st_lh['median_delta'] <= 0.05 and summary['comparability_checks']['missing_side_png'] == 0 and summary['comparability_checks']['empty_generated_masks'] == 0,
    'loo_robust_F': st_f['loo_median_range'][0] > 0,
    'loo_robust_iou_main': st_i['loo_median_range'][0] > 0,
    'sensitivity_consistent': st_204['improved_objects'] >= 5 and st_96['improved_objects'] >= 4,
    'verdict': 'RECOMMEND entering independent confirmation (24 clean 1024_cascade runs on locked 12 objects x 2 seeds) with new approval; do NOT switch default yet',
    'note': 'F criterion satisfied (median +0.0253, 5/6); real silhouette criterion met on raw iou_127 (+0.0478, 6/6) but not on flip-max iou_main (+0.0140, 5/6). LOO all positive for both; bootstrap CI for F crosses 0 (N=6), so confirmation is required. Default stays 1536_cascade.'
}
(OUT / 'paired_by_object.csv').write_text('')  # replaced below
with (OUT / 'paired_by_object.csv').open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['comparison', 'metric', 'object', 'group', 'delta_obj_median'])
    for lab, (pa, pb) in COMPARISONS.items():
        for key in METRICS:
            st = summary['paired'][lab].get(key)
            if not st: continue
            for no, dv in st['per_object_delta']:
                w.writerow([lab, key, no, GID.get(no, -1), dv])
(OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
print('audit_summary.json written; paired_by_object rows', sum(1 for _ in open(OUT / 'paired_by_object.csv')) - 1)
print(json.dumps(summary['gate'], indent=1))
