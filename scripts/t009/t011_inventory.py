#!/usr/bin/env python3
"""T011 step 1: full 810-source inventory, split/group identity, path availability, hashes (CPU only)."""
import os, json, csv, hashlib, sys
from pathlib import Path
import numpy as np

BASE = Path('/data/lzx/TRELLIS.2'); OUT = BASE / 'diagnostics/t011_data_supervision_audit'; OUT.mkdir(parents=True, exist_ok=True)
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {str(n): i for i, g in enumerate(V['multi_groups']) for n in g}
META = list(csv.DictReader(open(BASE / 'training_data/meshy_train_prepared_810/metadata.csv')))
META_SHA = {r['sha256']: r for r in META}


def sha16(p):
    if not p.is_file(): return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:16]


def main():
    from PIL import Image
    rows = []
    # all 810 metadata rows (authoritative source); manifest links 809 (no=107 excluded by yaw mismatch)
    for r in META:
        sha = r['sha256']; src = r['source']
        no = int(''.join(c for c in src if c.isdigit())) if any(c.isdigit() for c in src) else None
        m = MAN.get(no)
        # verify manifest sha matches metadata sha
        sha_ok = (m is not None and m['sha'] == sha)
        side = BASE / m['side_path'] if m else None
        rgba = BASE / m['real_rgba'] if m else None
        studio = BASE / m['render_c512_rgba'] if m else None
        glb = BASE / 'training_data/meshy_train_prepared_810/_glb' / f'{sha}.glb'
        ss_lat = BASE / 'training_data/meshy_train_prepared_810_leftcanon/ss_latents_canon' / f'{sha}.npz'
        render_t = BASE / 'training_data/meshy_train_prepared_810/renders_cond' / sha / 'transforms.json'
        shape_lat = BASE / 'training_data/meshy810_shape_leftcanon_1024/shape_latents/shape_enc_next_dc_f16c32_fp16_1024' / f'{sha}.npz'
        dual = BASE / 'training_data/meshy810_shape_leftcanon_1024/dual_grid_1024' / f'{sha}.vxz'
        old_render = BASE / 'training_data/meshy_train_prepared_810_leftcanon/renders_cond' / sha / 'transforms.json'
        rec = {'no': no, 'sha16': sha[:16], 'source': src,
               'split': m['split'] if m else 'excluded_from_manifest',
               'group': GID.get(str(no), -1) if no is not None else -1,
               'sha_matches_manifest': sha_ok,
               'side_path': str(side) if side else None, 'side_exists': bool(side and side.is_file()),
               'side_sha16': sha16(side) if side else None,
               'rgba_path': str(rgba) if rgba else None, 'rgba_exists': bool(rgba and rgba.is_file()),
               'studio_path': str(studio) if studio else None, 'studio_exists': bool(studio and studio.is_file()),
               'glb_exists': glb.is_file(), 'ss_canon_latent_exists': ss_lat.is_file(),
               'transforms_exists': render_t.is_file(), 'old_render_exists': old_render.is_file(),
               'shape_latent_exists': shape_lat.is_file(), 'dual_grid_exists': dual.is_file(),
               'iou_direct': m['iou_direct'] if m else None, 'aspect': m['aspect'] if m else None,
               'render_aspect': m['render_aspect'] if m else None, 'fg_area': m['fg_area'] if m else None,
               'view_kind': m['view_kind'] if m else None, 'real_yaw': m['real_yaw'] if m else None,
               'side_size': None, 'side_mode': None, 'rgba_size': None, 'studio_size': None,
               'side_alpha_frac04': None, 'side_bbox_aspect': None}
        if side and side.is_file():
            with Image.open(side) as im:
                rec['side_size'] = list(im.size); rec['side_mode'] = im.mode
                a = np.array(im.convert('RGBA'))[..., 3]; mask = a > 102
                rec['side_alpha_frac04'] = float((a > 204).mean())
                ys, xs = np.nonzero(mask)
                rec['side_bbox_aspect'] = round(float((xs.max()-xs.min()+1)/max(1, ys.max()-ys.min()+1)), 4) if len(xs) else None
        if rgba and rgba.is_file():
            with Image.open(rgba) as im: rec['rgba_size'] = list(im.size)
        if studio and studio.is_file():
            with Image.open(studio) as im: rec['studio_size'] = list(im.size)
        rows.append(rec)
    fn = list(rows[0].keys())
    with (OUT / 'inventory.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print('inventory rows', len(rows), 'splits', Counter(r['split'] for r in rows))
    print('all side/rgba/glb/ss_lat/transforms:',
          sum(r['side_exists'] for r in rows), sum(r['rgba_exists'] for r in rows),
          sum(r['glb_exists'] for r in rows), sum(r['ss_canon_latent_exists'] for r in rows),
          sum(r['transforms_exists'] for r in rows))
    print('shape_latent/dual_grid:', sum(r['shape_latent_exists'] for r in rows), sum(r['dual_grid_exists'] for r in rows))
    print('sha mismatches', sum(1 for r in rows if not r['sha_matches_manifest']))
    print('no=107', [r for r in rows if r['no']==107])
    # split summary
    ss = {'total_metadata': len(rows), 'manifest_records': len(MAN), 'splits': dict(Counter(r['split'] for r in rows)),
          'near_dup_edges': V['near_dup_edges'], 'multi_groups': len(V['multi_groups']),
          'excluded': [{'no': r['no'], 'sha16': r['sha16'], 'reason': 'manifest exclusion (yaw mismatch per T002 pairing audit)'} for r in rows if r['split']=='excluded_from_manifest'],
          'groups': {str(g): {'members': len(g_), 'train': sum(1 for n in g_ if MAN.get(n,{}).get('split')=='train'),
                              'val': sum(1 for n in g_ if MAN.get(n,{}).get('split')=='val')} for g, g_ in enumerate(V['multi_groups'])}}
    (OUT / 'split_summary.json').write_text(json.dumps(ss, indent=2) + '\n')
    print('split_summary written')


if __name__ == '__main__':
    main()
