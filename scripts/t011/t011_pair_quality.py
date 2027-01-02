#!/usr/bin/env python3
"""T011 step 2: real-photo vs Meshy-proxy pair quality (CPU only, no GPU, no reference leakage).

Uses cached real RGBA (BiRefNet deployment alpha) and studio/render 006_cam_270 RGBA
and the T007/T009 unified side contour recipe (alpha>127/204, 244px long side, 256^2 canvas,
horizontal-flip equivalence for head direction).  Only report where camera is known/cached;
full 739 train + 70 val measured by cached RGBA alpha (white-side RGB verified against cached RGB byte-exact in T003).
"""
import os, sys, csv, json, hashlib
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
import numpy
from PIL import Image

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t011_data_supervision_audit'
sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts/t007'))
import t007_cascade_audit as t7
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
INV = {int(r['no']): r for r in csv.DictReader(open(OUT / 'inventory.csv')) if r['no']}


def prep(m):
    return t7.prep_unified(m)[0]


def iou(A, B):
    return float((A & B).sum() / max(1, (A | B).sum()))


def mask_png(p, thr=127):
    if not p or not Path(p).is_file(): return None
    a = np.array(Image.open(p).convert('RGBA'))
    if a[..., 3].max() == 0: return None
    return a[..., 3] > thr


def lh(m):
    ys, xs = np.nonzero(m)
    return float((xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1)) if len(xs) else None


def main():
    # calibration deterministic sample (fixed seed, stratified by near-dup group) for manual/protocol confirmation
    from collections import defaultdict
    rng = np.random.default_rng(20270102)
    byg = defaultdict(list)
    for no, m in MAN.items():
        if m['split'] == 'train': byg[INV[no]['group']].append(no)
    cal = []
    for gk in sorted(byg):
        k = min(4, max(1, len(byg[gk]) // 12))
        cal += [int(x) for x in rng.choice(sorted(byg[gk]), size=k, replace=False)]
    cal = sorted(set(cal))
    # if fewer than 24, top up deterministically across distinct groups
    if len(cal) < 24:
        rest = sorted(set(byg[-1]) - set(cal))
        cal += [int(x) for x in rng.choice(rest, size=min(24 - len(cal), len(rest)), replace=False)]
        cal = sorted(set(cal))
    protocol = {'schema': 't011.measurement_protocol.v1',
                'seed': 20270102,
                'calibration_objects': cal,
                'calibration_n': len(cal),
                'real_mask': 'cached deployment RGBA alpha>127 main / >204 sensitivity (training_data/t002_mix_conditions/real_rgba/<no>.png); white-side RGB byte-identical to cached RGB verified in T003',
                'proxy_render_mask': 'training_data/meshy_studio512_c/<sha>/006_cam_270.png RGBA alpha>127/204 (same side yaw as real input, cached C studio render)',
                'metric': 'T007/T009 unified: tight bbox preserve aspect, long side 244px, center 256x256, Pillow bilinear >127; main IoU=max(original, horizontal flip); L/H from pixel bbox; boundary tolerance=1px optional',
                'view_match_confidence': 'cached 006_cam_270 is the designated same-direction side render per T002 manifest; real_yaw unknown in metadata -> view_match_confidence="cached_side_render" for proxy comparison; no unsolicited 8-view best-match',
                'head_direction': 'horizontal-flip equivalence only; not a quality criterion',
                'no_per_axis_scaling': True, 'no_reference_tuning': True}
    (OUT / 'measurement_protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (OUT / 'sample_manifest.json').write_text(json.dumps({'calibration': cal, 'n': len(cal), 'seed': 20270102, 'method': 'one-to-four per near-dup group, deterministic seed 20270102'}, indent=2) + '\n')

    rows = []
    for no in sorted(MAN):
        m = MAN[no]; inv = INV[no]; sha = m['sha']
        real127 = mask_png(BASE / m['real_rgba'], 127)
        real204 = mask_png(BASE / m['real_rgba'], 204)
        proxy127 = mask_png(BASE / m['render_c512_rgba'], 127)
        proxy204 = mask_png(BASE / m['render_c512_rgba'], 204)
        rec = {'no': no, 'sha16': sha[:16], 'split': m['split'], 'group': inv['group'],
               'real_mask_valid': bool(real127 is not None and real127.any()),
               'proxy_mask_valid': bool(proxy127 is not None and proxy127.any()),
               'iou_main_127': None, 'iou_orig_127': None, 'iou_flip_127': None, 'iou_204_main': None,
               'real_L_over_H': lh(real127) if real127 is not None else None,
               'proxy_L_over_H': lh(proxy127) if proxy127 is not None else None,
               'manifest_iou_direct': m['iou_direct'], 'manifest_aspect': m['aspect'], 'manifest_render_aspect': m['render_aspect'],
               'view_match_confidence': 'cached_side_render', 'mask_confidence': 'cached_BiRefNet_alpha',
               'note': ''}
        if rec['real_mask_valid'] and rec['proxy_mask_valid']:
            A = prep(real127); B = prep(proxy127)
            o = iou(A, B); f = iou(prep(np.fliplr(proxy127)), A)
            A2 = prep(real204); B2 = prep(proxy204)
            o2 = iou(A2, B2); f2 = iou(prep(np.fliplr(proxy204)), A2)
            rec.update({'iou_orig_127': o, 'iou_flip_127': f, 'iou_main_127': max(o, f),
                        'iou_204_main': max(o2, f2),
                        'L_over_H_err': abs(rec['real_L_over_H'] - rec['proxy_L_over_H']),
                        'L_over_H_rel_err': (rec['proxy_L_over_H'] - rec['real_L_over_H']) / rec['real_L_over_H']})
        elif not rec['real_mask_valid']: rec['note'] = 'real mask invalid'
        elif not rec['proxy_mask_valid']: rec['note'] = 'proxy render mask invalid'
        rows.append(rec)
    fn = list(rows[0].keys())
    with (OUT / 'pair_quality.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
    for split in ['train', 'val']:
        q = [r for r in rows if r['split'] == split and r['iou_main_127'] is not None]
        print(split, 'n', len(q), 'iou_main mean %.4f med %.4f min %.4f' % (np.mean([r['iou_main_127'] for r in q]), np.median([r['iou_main_127'] for r in q]), min(r['iou_main_127'] for r in q)),
              'iou_204 mean %.4f' % np.mean([r['iou_204_main'] for r in q]), 'LHerr med %.3f' % np.median([r['L_over_H_err'] for r in q]))
    print('calibration', cal)


if __name__ == '__main__':
    main()
