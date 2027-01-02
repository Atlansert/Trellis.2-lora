#!/usr/bin/env python3
"""T009 analysis (CPU only): 32 target rows -> metrics.csv, paired_by_object.csv, stage_metrics.csv, audit_summary.json, REPORT.md"""
import json, csv, hashlib, sys
from pathlib import Path
import numpy as np

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t009_ss_shape_oracle'
PLAN = json.load(open(OUT / 'plan.json')); PF = json.load(open(OUT / 'preflight.json'))
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}
ARMS = ['P64-D', 'R64-D', 'P32-C', 'R32-C']
MAIN6 = [(n, 42) for n in PLAN['objects']]
SEED123 = [(19, 123), (111, 123)]
KEYS = MAIN6 + SEED123


def load_rows():
    rows = []
    for no, s in KEYS:
        kd = OUT / 'runs' / f'{no:03d}__s{s}'
        km = json.load(open(kd / 'key_meta.json'))
        for arm in ARMS:
            rp = kd / arm / 'row.json'
            if not rp.is_file():
                rows.append({'object': no, 'seed': s, 'arm': arm, 'status': 'missing'}); continue
            r = json.loads(rp.read_text())
            r['group'] = GID.get(no, -1)
            r['pair_type'] = 'main6_seed42' if s == 42 else 'seed123_sensitivity'
            r['P_vs_R_64'] = km['P_vs_R_64']; r['P_vs_R_32'] = km['P_vs_R_32']
            r['rng_state_hash16'] = km['rng_state_hash16']
            r['P_occ64_sha16'] = km['P_occ64_sha16']; r['R_occ64_sha16'] = km['R_occ64_sha16']
            rows.append(r)
    return rows


def summarize(vals, lower_better=False):
    if not vals: return None
    a = np.array(vals)
    rng = np.random.default_rng(20270102)
    bs = np.array([np.median(a[rng.integers(0, len(a), len(a))]) for _ in range(5000)])
    return {'n': len(a), 'median': float(np.median(a)), 'mean': float(np.mean(a)),
            'improved': int((a < 0).sum()) if lower_better else int((a > 0).sum()),
            'ci95_median': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    rows = load_rows()
    fn = ['object', 'seed', 'group', 'pair_type', 'arm', 'status', 'ss_support', 'shape_path', 'route',
          'ss_resolution', 'shape_resolution', 'support_coords', 'support_occ64', 'support_occ32',
          'F', 'CRel', 'IoU3', 'iou_main', 'iou_127', 'iou_127_flip', 'iou_204', 'iou_96',
          'gen_L_over_H', 'ref_L_over_H', 'L_over_H_abs_err', 'aspect_gen', 'aspect_ref',
          'gen_extents', 'ref_extents', 'gen_fg_area', 'ref_fg_area', 'gen_sec', 'total_sec',
          'rng_state_hash16', 'support_hash64', 'support_hash32', 'P_vs_R_64', 'P_vs_R_32',
          'cascade_info', 'raw_mesh_stats', 'glb_bytes', 'error']
    with (OUT / 'metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn, extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({k: (json.dumps(r.get(k)) if isinstance(r.get(k), dict) else r.get(k)) for k in fn})

    by = {(r['object'], r['seed'], r['arm']): r for r in rows}
    metrics = ['F', 'iou_main', 'L_over_H_abs_err', 'IoU3', 'iou_127', 'iou_204', 'iou_96', 'aspect_gen']
    lower_better = {'L_over_H_abs_err'}

    # paired by object for main6 & sensitivity
    paired = {}
    for scope, keys in [('main6', [(n, 42) for n in PLAN['objects']]), ('seed123', SEED123)]:
        paired[scope] = {}
        for comp, (pos_arm, neg_arm) in [('D_RminusP', ('R64-D', 'P64-D')), ('C_RminusP', ('R32-C', 'P32-C')),
                                          ('DminusC_pred', ('P64-D', 'P32-C')), ('DminusC_ref', ('R64-D', 'R32-C'))]:
            paired[scope][comp] = {}
            for met in metrics:
                vals = []; per = []
                for no, s in keys:
                    a = by[(no, s, pos_arm)]; b = by[(no, s, neg_arm)]
                    if a.get('status') == 'success' and b.get('status') == 'success' and a.get(met) is not None and b.get(met) is not None:
                        dv = float(a[met]) - float(b[met]); vals.append(dv)
                        per.append({'object': no, 'seed': s, 'group': GID.get(no, -1), 'delta': round(dv, 6),
                                    'pos_val': round(float(a[met]), 6), 'neg_val': round(float(b[met]), 6)})
                st = summarize(vals, met in lower_better)
                if st:
                    st['per_key'] = per
                    if scope == 'main6':
                        # LOO on object level (median over seeds per object; here 1 seed each)
                        loo = {}
                        for no in PLAN['objects']:
                            rest = [p['delta'] for p in per if p['object'] != no]
                            loo[str(no)] = round(float(np.median(rest)), 6)
                        st['loo_median'] = loo; st['loo_range'] = [min(loo.values()), max(loo.values())]
                paired[scope][comp][met] = st
    with (OUT / 'paired_by_object.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['scope', 'comparison', 'metric', 'object', 'seed', 'group', 'positive_arm_value', 'negative_arm_value', 'delta'])
        for scope, comps in paired.items():
            for comp, mets in comps.items():
                for met, st in mets.items():
                    if not st: continue
                    arms_map = {'D_RminusP': ('R64-D', 'P64-D'), 'C_RminusP': ('R32-C', 'P32-C'),
                                'DminusC_pred': ('P64-D', 'P32-C'), 'DminusC_ref': ('R64-D', 'R32-C')}
                    pa, na = arms_map[comp]
                    for p in st['per_key']:
                        w.writerow([scope, comp, met, p['object'], p['seed'], p['group'], p['pos_val'], p['neg_val'], p['delta']])

    # stage metrics: P vs R support IoU, cascade intermediate token info, raw vs exported mesh
    st_rows = []
    for no, s in KEYS:
        km = json.load(open(OUT / 'runs' / f'{no:03d}__s{s}' / 'key_meta.json'))
        for ar in ['P64-D', 'R64-D', 'P32-C', 'R32-C']:
            r = by[(no, s, ar)]
            st_rows.append({'object': no, 'seed': s, 'arm': ar,
                            'P_vs_R_64_iou': km['P_vs_R_64']['iou'], 'P_vs_R_32_iou': km['P_vs_R_32']['iou'],
                            'support_coords': r.get('support_coords'), 'support_occ64': r.get('support_occ64'), 'support_occ32': r.get('support_occ32'),
                            'cascade_lr_tokens': (r.get('cascade_info') or {}).get('cascade_final_tokens'),
                            'cascade_res': (r.get('cascade_info') or {}).get('cascade_final_resolution'),
                            'raw_n_vertices': (r.get('raw_mesh_stats') or {}).get('n_vertices'),
                            'raw_n_faces': (r.get('raw_mesh_stats') or {}).get('n_faces'),
                            'raw_extents': json.dumps((r.get('raw_mesh_stats') or {}).get('extents')),
                            'exported_aspect_gen': r.get('aspect_gen'), 'gen_sec': r.get('gen_sec'), 'total_sec': r.get('total_sec'),
                            'rng_state_hash16': r.get('rng_state_hash16')})
    with (OUT / 'stage_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(st_rows[0].keys())); w.writeheader(); w.writerows(st_rows)

    m6 = paired['main6']
    summary = {'schema': 't009.audit_summary.v1', 'n_keys': len(KEYS), 'n_target_rows': 32,
               'n_success': sum(1 for r in rows if r.get('status') == 'success'), 'n_errors': sum(1 for r in rows if r.get('status') == 'error'),
               'main6_objects': PLAN['objects'], 'seed123_keys': [[n, s] for n, s in SEED123],
               'preflight_checks': PF['checks'],
               'rng_control': 'same captured RNG state (torch CPU+CUDA, numpy) restored before Shape sampling for all 4 arms of each key; token counts differ between 64^3/32^3 and direct/cascade so per-token noise is not identical; no per-sample orientation search at injection',
               'main6_paired': m6, 'seed123_sensitivity_paired': paired['seed123'],
               'support_sanity': {str(no): PF['per_object'][str(no)]['ref_proj_R64_vs_photo'] for no in PLAN['objects']},
               'arm_means_main6': {}}
    for arm in ARMS:
        sub = [r for (n, s, a), r in by.items() if a == arm and s == 42]
        summary['arm_means_main6'][arm] = {met: round(float(np.mean([r[met] for r in sub if r.get('status') == 'success' and r.get(met) is not None])), 5)
                                           for met in ['F', 'CRel', 'IoU3', 'iou_main', 'L_over_H_abs_err', 'total_sec']}
    # diagnostic signals (pre-registered, not deployment gate)
    sig = {}
    d_i = m6['D_RminusP']['iou_main']; c_i = m6['C_RminusP']['iou_main']
    d_f = m6['D_RminusP']['F']; c_f = m6['C_RminusP']['F']
    dc_pred = m6['DminusC_pred']['F']; dc_ref = m6['DminusC_ref']['F']
    sig['reference_improves_real_silhouette'] = {'D_iou_main_median': d_i['median'], 'D_improved': d_i['improved'],
        'C_iou_main_median': c_i['median'], 'C_improved': c_i['improved'],
        'criterion': 'same-route reference replacement gives real-side main IoU median >= +0.02 and >=4/6 improved',
        'pass': (d_i['median'] >= 0.02 and d_i['improved'] >= 4) or (c_i['median'] >= 0.02 and c_i['improved'] >= 4)}
    sig['reference_proxy_F'] = {'D_F_median': d_f['median'], 'D_improved': d_f['improved'], 'C_F_median': c_f['median'], 'C_improved': c_f['improved']}
    sig['route_gap_interaction'] = {'DminusC_F_under_pred': dc_pred['median'], 'DminusC_F_under_ref': dc_ref['median'],
        'note': 'if reference gap between direct and cascade narrows/reverses, 64^3 path may have potential blocked by predicted support quality'}
    summary['diagnostic_signals'] = sig
    (OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print('n_rows', len(rows), 'success', summary['n_success'], 'errors', summary['n_errors'])
    print('signals:', json.dumps(sig, indent=1))
    for comp in ['D_RminusP', 'C_RminusP', 'DminusC_pred', 'DminusC_ref']:
        print('==', comp, 'F', {k: m6[comp]['F'][k] for k in ['median','mean','improved','ci95_median']}, 'iou_main', {k: m6[comp]['iou_main'][k] for k in ['median','mean','improved','ci95_median']})


if __name__ == '__main__':
    main()
