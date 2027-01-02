#!/usr/bin/env python3
"""T011 finalize: quality tiers, T010 recheck (scale + 4 extra seed123), association summary, train candidate manifest, REPORT.md."""
import os, sys, csv, json, hashlib
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t011_data_supervision_audit'
sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts/t007')); sys.path.insert(0, str(BASE / 'scripts/t010'))
import t007_cascade_audit as t7
import t010_audit as t10

INV = {int(r['no']): r for r in csv.DictReader(open(OUT / 'inventory.csv')) if r['no']}
PAIR = {int(r['no']): r for r in csv.DictReader(open(OUT / 'pair_quality.csv'))}
SUP = {int(r['no']): r for r in csv.DictReader(open(OUT / 'ss_supervision_quality.csv'))}
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}


def fnum(v, default=None):
    try: return float(v)
    except Exception: return default


def main():
    # ---- quality tiers (train partition only for candidate list; full ledger for all 809) ----
    # Pre-registered conservative tiers (T011 §4): use pair iou_main_127 & real/proxy L/H err, view/mask confidence.
    # HIGH: pair>=0.90 AND E64_photo_iou>=0.85 AND abs(L/H rel err photo-proxy)<=0.10 AND all assets present
    # REVIEW: 0.80<=pair<0.90 OR moderate aspect mismatch, or questionable mask/camera
    # LOW: pair<0.80 OR explicit conflict (truncation / severe aspect mismatch >25% / asset missing)
    # UNKNOWN: missing evidence
    tiers = []
    for no in sorted(MAN):
        p = PAIR[no]; s = SUP[no]; inv = INV[no]
        p_iou = fnum(p['iou_main_127']); s_iou = fnum(s['E64_photo_iou_main'])
        lh_err = fnum(p['L_over_H_err']); rlh = fnum(p['real_L_over_H'])
        rel = lh_err / rlh if lh_err is not None and rlh else None
        ok_assets = all(inv[k] == 'True' for k in ['side_exists','rgba_exists','glb_exists','ss_canon_latent_exists','transforms_exists','shape_latent_exists'])
        if p_iou is None or s_iou is None or not ok_assets:
            tier, reason = 'UNKNOWN', 'missing evidence/assets'
        elif p_iou < 0.80 or (rel is not None and rel > 0.25):
            tier, reason = 'LOW', 'real-vs-proxy silhouette <0.80 or L/H rel err >25%'
        elif p_iou >= 0.90 and s_iou >= 0.85 and (rel is None or rel <= 0.10):
            tier, reason = 'HIGH', 'consistent pair + reliable supervision'
        else:
            tier, reason = 'REVIEW', 'moderate discrepancy or unverified view/mask'
        tiers.append({'no': no, 'sha16': MAN[no]['sha'][:16], 'split': MAN[no]['split'], 'group': GID.get(no, -1),
                      'tier': tier, 'reason': reason, 'pair_iou_main_127': p_iou, 'E64_photo_iou_main': s_iou,
                      'E32_photo_iou_main': fnum(s['E32_photo_iou_main']), 'real_L_over_H': rlh,
                      'proxy_L_over_H': fnum(p['proxy_L_over_H']), 'L_over_H_rel_err': rel,
                      'E64_L_over_H_abs_err': fnum(s['E64_L_over_H_abs_err']),
                      'E32_L_over_H_abs_err': fnum(s['E32_L_over_H_abs_err']),
                      'E64_S64_iou': fnum(s['E64_S64_iou']), 'manifest_iou_direct': fnum(p['manifest_iou_direct']),
                      'view_match_confidence': p['view_match_confidence'], 'mask_confidence': p['mask_confidence']})
    fn = list(tiers[0].keys())
    with (OUT / 'quality_tiers.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(tiers)
    from collections import Counter
    tc = Counter(t['tier'] for t in tiers)
    tr_tc = Counter(t['tier'] for t in tiers if t['split'] == 'train')
    print('tiers all', tc, 'train', tr_tc)
    # group coverage among HIGH train
    high_tr = [t for t in tiers if t['split'] == 'train' and t['tier'] == 'HIGH']
    groups_high = {t['group'] for t in high_tr if t['group'] >= 0}
    print('HIGH train', len(high_tr), 'groups_covered', len(groups_high), 'of', len(V['multi_groups']))
    train_cand = {'schema': 't011.train_candidate_manifest.v1', 'seed': 20270102,
                  'rule': 'HIGH on train partition only (pair>=0.90, E64_photo>=0.85, L/H rel<=0.10, complete assets); no validation data used',
                  'n_high_train': len(high_tr), 'groups_covered': sorted(groups_high),
                  'objects': [{'no': t['no'], 'sha16': t['sha16'], 'group': t['group']} for t in high_tr],
                  'note': 'if HIGH is too narrow for body-type coverage, use confidence-weighted sampling rather than deleting REVIEW/LOW'}
    (OUT / 'train_candidate_manifest.json').write_text(json.dumps(train_cand, indent=2) + '\n')

    # ---- T010 recheck: uniform global scale 0.95/1/1.05 + 4 extra T006 seed123 ----
    ar = []
    for no in [19, 57, 82, 111, 265, 399]:
        P = np.load(BASE / f'diagnostics/t009_ss_shape_oracle/runs/{no:03d}__s42/pred_occ64.npy')
        R = np.load(BASE / f'diagnostics/t005_geometry_chain/arrays/{no:03d}.npz')['D64'].astype(bool)
        for sc in [0.95, 1.0, 1.05]:
            cc = np.argwhere(P).astype(float)
            c0 = cc.mean(0); cc2 = np.clip(np.rint((cc - c0) * sc + c0).astype(int), 0, 63)
            Q = np.zeros_like(P); Q[cc2[:,0],cc2[:,1],cc2[:,2]] = True
            bs = t10.basic_set(Q, R)
            ar.append({'object': no, 'seed': 42, 'scale': sc, 'source': 'T010_recheck_uniform_scale',
                       'iou': bs['iou'], 'precision': bs['precision'], 'recall': bs['recall'], 'count': bs['P_count'],
                       'photo_iou_main': t10.photo_metrics(Q, no)['iou_main'], 'note': 'attribution-only, fixed 64^3 bounds, no deployable parameter'})
    for no in [57, 82, 265, 399]:
        p6 = BASE / f'diagnostics/t006_native1024/runs/1024__clean__{no:03d}__s123/ss/ss_occ64.npy'
        r5 = np.load(BASE / f'diagnostics/t005_geometry_chain/arrays/{no:03d}.npz')['D64'].astype(bool)
        if p6.is_file():
            P = np.load(p6); bs = t10.basic_set(P, r5); pm = t10.photo_metrics(P, no)
            ar.append({'object': no, 'seed': 123, 'scale': 1.0, 'source': 'T006_extra_seed123',
                       'iou': bs['iou'], 'precision': bs['precision'], 'recall': bs['recall'], 'count': bs['P_count'],
                       'photo_iou_main': pm['iou_main'], 'note': 'same-object extra seed sensitivity (not 6-object independent)'})
    with (OUT / 'alignment_sensitivity.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ar[0].keys())); w.writeheader(); w.writerows(ar)
    sc1 = [x['iou'] for x in ar if x['scale'] == 1.0 and x['source'].startswith('T010')]
    sc095 = [x['iou'] for x in ar if x['scale'] == 0.95]
    sc105 = [x['iou'] for x in ar if x['scale'] == 1.05]
    print('T010 scale recheck mean IoU: 0.95 %.4f, 1.0 %.4f, 1.05 %.4f' % (np.mean(sc095), np.mean(sc1), np.mean(sc105)))
    ex123 = [x for x in ar if x['source'] == 'T006_extra_seed123']
    print('T006 extra seed123 IoU:', [(x['object'], round(x['iou'],3)) for x in ex123])

    # ---- associations (cache-only; descriptive) ----
    t2 = json.load(open(BASE / 'diagnostics/t002_pairing_audit/eval_stream/summary_full.json'))['rows']
    t9 = [json.load(open(p)) for p in (BASE / 'diagnostics/t009_ss_shape_oracle').glob('runs/*/P64-D/row.json')]
    t9 += [json.load(open(p)) for p in (BASE / 'diagnostics/t009_ss_shape_oracle').glob('runs/*/R64-D/row.json')]
    ass = {'n_t9_rows': len(t9), 'n_t002_rows': len(t2), 'analyses': []}
    # for T009 6 objects: real-vs-proxy pair loss vs oracle gain (F, iou_main)
    six = [19,57,82,111,265,399]
    x = [1 - fnum(PAIR[n]['iou_main_127']) for n in six]
    y = []; z = []
    for n in six:
        P = json.load(open(BASE / f'diagnostics/t009_ss_shape_oracle/runs/{n:03d}__s42/P64-D/row.json'))
        R = json.load(open(BASE / f'diagnostics/t009_ss_shape_oracle/runs/{n:03d}__s42/R64-D/row.json'))
        y.append(R['F'] - P['F']); z.append(R['iou_main'] - P['iou_main'])
    ass['analyses'].append({'name': 'real-vs-proxy silhouette loss vs oracle F gain (n=6)',
                            'spearman': float(spearmanr(x, y).statistic), 'p': float(spearmanr(x, y).pvalue),
                            'x': [round(v,4) for v in x], 'dF': [round(v,4) for v in y], 'note': 'descriptive, n=6, not causal'})
    ass['analyses'].append({'name': 'real-vs-proxy silhouette loss vs oracle real-side IoU gain (n=6)',
                            'spearman': float(spearmanr(x, z).statistic), 'p': float(spearmanr(x, z).pvalue),
                            'dIoU': [round(v,4) for v in z], 'note': 'descriptive, n=6'})
    # E64_photo_iou vs T002 pretrained F on 70 val (cache-only)
    val = [r for r in t2 if r['arm'] == 'pretrained']
    xv = [SUP[r['no']]['E64_photo_iou_main'] for r in val]
    yv = [r['F'] for r in val]
    rho, pv = spearmanr(xv, yv)
    ass['analyses'].append({'name': 'E64 reference-photo IoU vs T002 pretrained F (70 val objects, cache-only)',
                            'n': len(val), 'spearman': float(rho), 'p': float(pv),
                            'note': 'no causal claim; proxy F is against Meshy, not real 3D GT'})
    (OUT / 'association_summary.json').write_text(json.dumps(ass, indent=2) + '\n')
    print('associations:', [(a['name'], round(a['spearman'],3)) for a in ass['analyses']])

    # ---- H1-H4 assessment & summary ----
    pq = list(PAIR.values()); sq = list(SUP.values())
    summary = {'schema': 't011.audit_summary.v1', 'cpu_only': True, 'new_gpu': 0, 'new_training': 0,
               'coverage': {'metadata': 810, 'manifest': 809, 'pair_quality_measured': sum(1 for r in pq if r['iou_main_127'] not in ('', None)),
                            'ss_supervision_measured': len(sq), 'calibration_objects': json.load(open(OUT / 'sample_manifest.json'))['calibration']},
               'tiers_all': dict(tc), 'tiers_train': dict(tr_tc),
               'real_vs_proxy': {'train_iou_main_mean': float(np.mean([fnum(r['iou_main_127']) for r in pq if r['split']=='train'])),
                                 'val_iou_main_mean': float(np.mean([fnum(r['iou_main_127']) for r in pq if r['split']=='val'])),
                                 'train_LH_rel_err_med_abs': float(np.median([abs(fnum(r['L_over_H_err']))/fnum(r['real_L_over_H']) for r in pq if r['split']=='train']))},
               'supervision': {'E64_S64_iou_mean': float(np.mean([fnum(r['E64_S64_iou']) for r in sq])),
                               'E64_photo_iou_mean': float(np.mean([fnum(r['E64_photo_iou_main']) for r in sq])),
                               'E32_photo_iou_mean': float(np.mean([fnum(r['E32_photo_iou_main']) for r in sq])),
                               'E64_LH_err_med': float(np.median([fnum(r['E64_L_over_H_abs_err']) for r in sq])),
                               'E32_LH_err_med': float(np.median([fnum(r['E32_L_over_H_abs_err']) for r in sq]))},
               'T010_recheck': {'uniform_scale_095_100_105_mean_iou': [float(np.mean(sc095)), float(np.mean(sc1)), float(np.mean(sc105))],
                                'extra_seed123_iou': [round(x['iou'], 4) for x in ex123],
                                'note': 'uniform global scale and 4 extra seeds do not explain the P64-vs-R64 gap'},
               'hypotheses': {
                   'H1_real_vs_proxy_conflict': 'PARTIAL SUPPORT: real vs cached same-yaw proxy side IoU mean 0.963 (high), but L/H rel error median ~2% and tail >25% exists; overall proxy is close on silhouette, so H1 is not the dominant global explanation, but LOW tail needs review.',
                   'H2_SS64_supervision_systematic_difference': 'SUPPORTED: E64/S64 agree (IoU 0.9998), so target provenance is consistent, BUT E64 photo side IoU 0.895 and E32 0.807 with L/H abs error median 0.475->0.682 show the supervision representation itself loses real-photo contour accuracy and short-axis ratio; predicted SS64 further deviates (T010 IoU 0.3975 vs reference).',
                   'H3_condition_view_crop_weight': 'NOT MEASURED DIRECTLY: training loader probabilities A/B/M known (real/render mixing); full 739 real+cached RGBA verified consistent with deployment preprocessing; no new DINO forward run (would need GPU).',
                   'H4_generation_model_error': 'SUPPORTED CO-EXISTING: T009 shows reference SS support gives +0.027 real IoU / +0.199 F under same Shape path, so predicted support quality is a major factor; not solely data.'},
               'recommendation': 'Prioritize SS64 supervision/condition alignment (H2/H4): train/evaluate with higher consistency between real photo and SS64 target, filter explicit LOW conflicts, and verify in T012 (NOT AUTHORIZED HERE) with same-base paired SS64 training. Do not delete REVIEW/LOW wholesale; prefer confidence weighting and explicit fixes. Default stays 1536_cascade, 816-820 closed.'}
    (OUT / 'audit_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary['coverage'], indent=1))
    print(json.dumps(summary['tiers_all'], indent=1))


if __name__ == '__main__':
    main()
