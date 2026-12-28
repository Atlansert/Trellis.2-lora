#!/usr/bin/env python3
"""T003: precompute canonical 32^3 reference occupancy on CPU for all selected objects (no GPU)."""
import json, sys, torch, numpy as np
from pathlib import Path
BASE = Path('/data/lzx/TRELLIS.2'); sys.path.insert(0, str(BASE))
from trellis2.models.sparse_structure_vae import SparseStructureDecoder
from safetensors.torch import load_file
OUT = BASE / 'diagnostics/t003_ss_diagnosis'; REF = OUT / 'ref_occ'; REF.mkdir(exist_ok=True)
SEL = json.load(open(OUT / 'selection.json'))
ids = sorted(set(SEL['val_ids'] + SEL['train_ids'] + SEL['domain_diag_ids'] + SEL['fault_ids']))
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
cfg = json.load(open(BASE / 'infer_package/checkpoints/ss_dec_conv3d_16l8_fp16.json'))['args']
m = SparseStructureDecoder(**cfg).eval()
st = load_file(str(BASE / 'infer_package/checkpoints/ss_dec_conv3d_16l8_fp16.safetensors'), device='cpu')
r = m.load_state_dict(st, strict=False)
assert not r.missing_keys and not r.unexpected_keys
for no in ids:
    p = REF / f'{no:03d}.npz'
    if p.is_file(): continue
    sha = MAN[no]['sha']
    lp = BASE / f'training_data/meshy_train_prepared_810_leftcanon/ss_latents_canon/{sha}.npz'
    with np.load(lp, allow_pickle=False) as z:
        lat = torch.from_numpy(z['mean' if 'mean' in z.files else 'z'])[None]
    with torch.inference_mode():
        out = m(lat)
        occ = (out > 0)
        occ = torch.nn.functional.max_pool3d(occ.float(), 2, 2, 0) > 0.5
        occ = occ[0, 0].numpy().astype(bool)
    np.savez_compressed(p, occ=occ)
    print(no, 'occ32=', int(occ.sum()), flush=True)
print('DONE', len(ids))
