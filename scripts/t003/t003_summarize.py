#!/usr/bin/env python3
"""Summarize T003 SS-only runs into ss_summary.json + parity check + tables."""
import json, glob, math
from collections import defaultdict
from pathlib import Path
import numpy as np

BASE = Path('/data/lzx/TRELLIS.2')
OUT = BASE / 'diagnostics/t003_ss_diagnosis'
SEL = json.load(open(OUT / 'selection.json'))
META = sorted(glob.glob(str(OUT / 'runs' / '*.json')))
rows = [json.load(open(p)) for p in META]
VAL = set(SEL['val_ids']); TRAIN = set(SEL['train_ids'])
SEEDS = [42, 123, 2026]


def agg(group, cond):
    sel = [r for r in rows if r['condition'] == cond and r['input_mode'] == 'rgb' and r['object'] in group]
    by = defaultdict(list)
    for r in sel:
        by[r['object']].append(r['metrics'])
    out = {'n_runs': len(sel), 'n_objects': len(by), 'objects': sorted(by)}
    if not sel: return out
    for k in ['iou', 'best_rot_iou', 'precision', 'recall', 'count_rel_err', 'L_over_H_rel', 'W_over_H_rel',
              'side_proj_iou_vs_input', 'n_comp', 'max_comp_frac', 'occ_count', 'ref_count']:
        vals = [m[k] for ms in by.values() for m in ms]
        out[k] = {'mean': float(np.mean(vals)), 'median': float(np.median(vals))}
    # per-object median then paired vs clean
    return out


def per_object(cond, group, key='iou'):
    by = defaultdict(list)
    for r in rows:
        if r['condition'] == cond and r['input_mode'] == 'rgb' and r['object'] in group:
            by[r['object']].append(r['metrics'][key])
    return {n: float(np.median(v)) for n, v in by.items()}


def paired(cond, group, key='iou', base='clean'):
    a = per_object(cond, group, key); b = per_object(base, group, key)
    common = sorted(set(a) & set(b))
    if not common: return None
    dl = np.array([a[n] - b[n] for n in common])
    rng = np.random.default_rng(20261228)
    bs = np.array([np.median(dl[rng.integers(0, len(dl), len(dl))]) for _ in range(2000)])
    return {'n': len(common), 'median_delta': float(np.median(dl)), 'mean_delta': float(np.mean(dl)),
            'improved_frac': float(np.mean(dl > 0)), 'ci95_median': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            'max_reg': float(dl.min()), 'max_gain': float(dl.max())}


CONDITIONS = ['clean', 'A2500', 'B2500', 'M1250_025', 'M1250_050', 'M1250_100',
              'M2500_025', 'M2500_050', 'M2500_100']
summary = {'schema': 't003.ss_summary.v1', 'selection': SEL,
           'conditions': CONDITIONS, 'seeds': SEEDS,
           'n_run_files': len(rows), 'metrics_key': 'iou = 32^3 occupancy IoU vs canonical reference latent (same SS decoder)',
           'groups': {}}
for gname, gset in [('val12', VAL), ('train6', TRAIN), ('all18', VAL | TRAIN)]:
    g = {}
    for cond in CONDITIONS:
        g[cond] = agg(gset, cond)
        g[cond]['paired_vs_clean'] = {k: paired(cond, gset, k) for k in ['iou', 'best_rot_iou', 'side_proj_iou_vs_input', 'L_over_H_rel', 'W_over_H_rel']}
    summary['groups'][gname] = g

# parity: _000 vs clean (must be identical)
par = {}
for cond in ['M1250_000', 'M2500_000']:
    for no in SEL['val_ids'][:2] + SEL['train_ids'][:2]:
        k = f'{cond}__{no:03d}__s42__rgb'
        ck = f'clean__{no:03d}__s42__rgb'
        pk = OUT / 'runs' / (k + '.json'); pc = OUT / 'runs' / (ck + '.json')
        if pk.is_file() and pc.is_file():
            a = json.load(open(pk)); b = json.load(open(pc))
            par[f'{cond}_no{no}'] = {'same_coords': a['n_coords'] == b['n_coords'],
                                     'same_iou': a['metrics']['iou'] == b['metrics']['iou'],
                                     'n_coords_a': a['n_coords'], 'n_coords_b': b['n_coords'],
                                     'iou_a': a['metrics']['iou'], 'iou_b': b['metrics']['iou']}
summary['parity_zero_increment'] = par

# domain diag (studio input)
dom = {}
for cond in ['clean', 'B2500', 'M2500_100']:
    sub = [r for r in rows if r['input_mode'] == 'studio' and r['condition'] == cond]
    if sub:
        dom[cond] = {'n': len(sub), 'mean_iou': float(np.mean([r['metrics']['iou'] for r in sub])),
                     'mean_side_proj_iou': float(np.mean([r['metrics']['side_proj_iou_vs_input'] for r in sub])),
                     'objects': sorted({r['object'] for r in sub})}
summary['domain_diag_studio'] = dom

# fault ids
flt = {}
for cond in ['clean', 'M2500_100']:
    sub = [r for r in rows if r['input_mode'] == 'rgb' and r['condition'] == cond and r['object'] in SEL['fault_ids']]
    if sub:
        flt[cond] = {r['object']: {'iou': r['metrics']['iou'], 'rot_iou': r['metrics']['best_rot_iou'],
                                   'count': r['n_coords'], 'side_proj': r['metrics']['side_proj_iou_vs_input']} for r in sub}
summary['fault_ids'] = flt

(OUT / 'ss_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
print('wrote ss_summary.json  runs=', len(rows))
