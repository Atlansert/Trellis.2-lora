#!/usr/bin/env python3
"""T008 precheck (CPU only): freeze confirmation selection + audit T002 historical clean 1536 baseline.

Writes diagnostics/t008_cascade_confirm/{confirmation_selection.json, baseline_freeze.json}
No GPU, no inference, read-only on T002/T006/T007 artifacts.
"""
import json, hashlib, sys
from pathlib import Path

BASE = Path('/data/lzx/TRELLIS.2')
T6 = BASE / 'diagnostics/t006_native1024'
T2 = BASE / 'diagnostics/t002_pairing_audit'
OUT = BASE / 'diagnostics/t008_cascade_confirm'; OUT.mkdir(parents=True, exist_ok=True)
SEL6 = json.load(open(T6 / 'selection.json'))
CONF = SEL6['confirmation_ids']; SEEDS = [42, 123]
EXPECT_SHA = '352a9159e91444c038891770d31b1ba225e587e4d5780a6289803c9c00d6c85b'
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(T2 / 'validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    got = hashlib.sha256(','.join(map(str, CONF)).encode()).hexdigest()
    assert got == EXPECT_SHA, f'confirmation list sha mismatch: {got} != {EXPECT_SHA}'
    sel = {'objects': CONF, 'seeds': SEEDS, 'confirmation_sha256': got,
           'source': 'docs/t006_20261230/selection.json @ T006 commit 68d2167 (locked before pilot inference)',
           'groups': {str(n): GID.get(n, -1) for n in CONF},
           'n_pairs': len(CONF) * len(SEEDS),
           'note': 'T008 confirmation set; pilot 6 and fault ids 769/576 excluded; 816-820 closed'}
    (OUT / 'confirmation_selection.json').write_text(json.dumps(sel, indent=2) + '\n')

    rows = {}
    issues = []
    for no in CONF:
        for s in SEEDS:
            d = T2 / f'eval_stream/gen_rgb/pretrained/s0/seed{s}/{no:03d}'
            side = d / 'geo/generated_side.png'
            row = json.load(open(d / 'row.json'))
            rm = json.load(open(d / 'run_manifest.json'))
            mf = json.load(open(d / 'manifest.json'))
            res = mf['results'][0]
            inp = rm['inputs'][0]
            key = f'{no:03d}__s{s}'
            rev = {'key': key, 'object': no, 'seed': s, 'group': GID.get(no, -1),
                   'side_png': str(side), 'side_png_sha256': sha256(side),
                   'row_json_sha256': sha256(d / 'row.json'),
                   'inference_seconds': row.get('sec', res.get('sec')),
                   'F': row['F'], 'CRel': row['CRel'], 'IoU3': row['IoU'],
                   'input_sil_iou_t002_old': row['input_sil_iou'],
                   'pipeline_type': rm['pipeline']['pipeline_type'],
                   'result_pipeline_type': res.get('pipeline_type'),
                   'ss_weight': rm.get('ss_weight'), 'ss_lora_loaded': rm.get('ss_lora', {}).get('loaded'),
                   'shape_adapter': rm.get('adapters', {}).get('shape'),
                   'texture_adapter': rm.get('adapters', {}).get('texture', {}).get('path'),
                   'shape_resolution': res.get('shape_resolution'),
                   'ss_resolution_manifest': res.get('ss_resolution'),
                   'ss_coords': res.get('ss_coords'), 'shape_token_count': res.get('shape_token_count'),
                   'input_path': inp['path'], 'input_sha256': inp['sha256'],
                   'input_sha_matches_manifest': inp['sha256'] == MAN[no]['side_sha256'],
                   'status': res.get('status')}
            # consistency flags
            if not rev['pipeline_type'].startswith('1536_cascade'): issues.append((key, 'pipeline'))
            if rev['ss_weight'] is not None: issues.append((key, 'ss_weight'))
            if rev['ss_lora_loaded'] is not False: issues.append((key, 'ss_lora'))
            if rev['shape_resolution'] != 1536: issues.append((key, 'shape_res'))
            if rev['status'] != 'success': issues.append((key, 'status'))
            if not rev['input_sha_matches_manifest']: issues.append((key, 'input_sha'))
            if not side.is_file(): issues.append((key, 'missing side png'))
            rows[key] = rev
    freeze = {'schema': 't008.baseline_freeze.v1',
              'confirmation': sel, 'baseline': 'T002 clean pretrained SS (--ss-weight "") + pretrained Shape (--shape-weight "") + tex_r8_s5000, cleaned 1536_cascade, seeds 42/123',
              'n_rows': len(rows), 'issues': issues, 'rows': rows,
              'note': 'F/CRel/IoU3 copied from T002 row.json (fixed-frame Demo protocol); silhouette will be RECOMPUTED with T007 unified_recipe (old input_sil_iou kept only as reference, not used)'}
    (OUT / 'baseline_freeze.json').write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + '\n')
    print('confirmation sha ok:', got[:16], '| baseline rows:', len(rows), '| issues:', len(issues), issues[:8])
    # summary of baseline F
    import numpy as np
    print('baseline mean F %.4f' % np.mean([r['F'] for r in rows.values()]))


if __name__ == '__main__':
    main()
