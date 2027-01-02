#!/usr/bin/env python3
"""T009 preflight (CPU only): freeze plan, verify reference support lineage from GLB, coordinate contract,
projection/axis sanity, hashes.  Writes diagnostics/t009_ss_shape_oracle/{plan.json,preflight.json}.
"""
import os, json, hashlib, sys, itertools
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
import torch
import trimesh
import open3d as o3d
from PIL import Image

BASE = Path('/data/lzx/TRELLIS.2')
sys.path.insert(0, str(BASE))
from safetensors.torch import load_file
from trellis2.models.sparse_structure_vae import SparseStructureEncoder
from data_toolkit.canonical_frame import native_gltf_to_internal

OUT = BASE / 'diagnostics/t009_ss_shape_oracle'; OUT.mkdir(parents=True, exist_ok=True)
SEL6 = json.load(open(BASE / 'diagnostics/t006_native1024/selection.json'))
PILOT = SEL6['pilot_ids']  # [19,57,82,111,265,399]
SEED_MAP = {no: [42] for no in PILOT}
for no in [19, 111]: SEED_MAP[no] = [42, 123]
KEYS = [(no, s) for no in PILOT for s in SEED_MAP[no]]
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}
ENCKPT = BASE / 'nju/3dgen_train/checkpoints/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16.safetensors'
RES64 = 64; CENTER = 31.5


def sha16(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:16]


def canon_coords_prod(glb):
    """Production recipe from build_meshy_prepared_810.canon_coords (same as T005)."""
    obj = trimesh.load(glb, force='mesh')
    Vv = np.asarray(obj.vertices, float); F = np.asarray(obj.faces, np.int32)
    v = native_gltf_to_internal(Vv, 90)
    lo = v.min(0); hi = v.max(0); c = (lo + hi) / 2; span = (hi - lo).max(); v = (v - c) / span
    vv = np.clip(v, -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(F))
    g = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, voxel_size=1 / RES64, min_bound=(-.5, -.5, -.5), max_bound=(.5, .5, .5))
    return np.array([q.grid_index for q in g.get_voxels()], dtype=np.int64)


def rot_coords(c, yaw):
    a = np.deg2rad(yaw); cs, sn = np.cos(a), np.sin(a)
    d = c[:, 0].astype(float) - CENTER; l = c[:, 1].astype(float) - CENTER
    o = c.astype(float).copy(); o[:, 0] = cs * d + sn * l + CENTER; o[:, 1] = -sn * d + cs * l + CENTER
    return np.clip(np.rint(o).astype(int), 0, RES64 - 1)


def main():
    print('loading frozen SS encoder on CPU...', flush=True)
    enc = SparseStructureEncoder(in_channels=1, latent_channels=8, num_res_blocks=2, channels=[32, 128, 512], norm_type='layer', use_fp16=True)
    r = enc.load_state_dict(load_file(str(ENCKPT), device='cpu'), strict=False)
    assert not r.missing_keys and not r.unexpected_keys
    enc.eval()
    plan = {'schema': 't009.plan.v1', 'objects': PILOT, 'seed_map': {str(k): v for k, v in SEED_MAP.items()},
            'keys': [{'object': no, 'seed': s, 'group': GID.get(no, -1)} for no, s in KEYS],
            'n_keys': len(KEYS), 'n_target_runs': len(KEYS) * 4,
            'arms': ['P64-D', 'R64-D', 'P32-C', 'R32-C'],
            'arm_def': {'P64-D': 'predicted native occ64 -> shape 1024 direct (SS res 64, shape target 1024)',
                        'R64-D': 'reference occ64 (T005 D64) -> shape 1024 direct',
                        'P32-C': 'predicted occ64 maxpool2->32 -> shape 512->1024 cascade',
                        'R32-C': 'reference occ64 maxpool2->32 -> shape 512->1024 cascade'},
            'budget': {'new_ss_predictions_max': 8, 'full_mesh_generation_attempts_max': 32,
                       'smoke': 'object 19 seed42 all 4 arms (counted in 32)'},
            'weights': 'clean pretrained SS (--ss-weight "") + pretrained Shape (--shape-weight "") + fixed tex_r8_s5000; no LoRA',
            'input': 'original white-side RGB (archive_20261226/front-side-split/<no>/<no>_side.png) via deployment BiRefNet + foreground_square_v1/crop1.0',
            'reference_source': 'diagnostics/t005_geometry_chain/arrays/<no>.npz D64 (canonical SS latent -> frozen decoder >0 at 64^3); T005 verified E64==D64 20/20',
            'code_base': 'T006 inference.py (68d2167) + T007 unified evaluator (c82ef69)',
            'gpu': 4}
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print('plan keys', len(KEYS), 'targets', len(KEYS) * 4)

    pf = {'schema': 't009.preflight.v1', 'per_object': {}, 'checks': {}}
    # Verify reference lineage from GLB (recompute E64 via production recipe, re-encode latent, compare stored T005 arrays)
    # and check D64 == E64, coordinate contract, and reference-vs-photo projection sanity.
    for no in PILOT:
        sha = MAN[no]['sha']
        glb = BASE / 'training_data/meshy_train_prepared_810/_glb' / f'{sha}.glb'
        cG = canon_coords_prod(glb)
        E64c = rot_coords(cG, 180)
        E64 = np.zeros((64, 64, 64), bool); E64[E64c[:, 0], E64c[:, 1], E64c[:, 2]] = True
        arr = np.load(BASE / f'diagnostics/t005_geometry_chain/arrays/{no:03d}.npz')
        D64 = arr['D64'].astype(bool); S = arr['S'].astype(bool)
        E64_t5 = arr['E64'].astype(bool)
        # re-encode our recomputed E64 and compare with stored canonical latent
        ss = torch.zeros(1, 1, 64, 64, 64)
        t = torch.from_numpy(E64c).long(); ss[0, 0, t[:, 0], t[:, 1], t[:, 2]] = 1.0
        with torch.no_grad(): z = enc(ss, sample_posterior=False)[0].float().numpy()
        stored = np.load(BASE / f'training_data/meshy_train_prepared_810_leftcanon/ss_latents_canon/{sha}.npz')['mean']
        mse = float(((z - stored) ** 2).mean())
        # coord contract
        def contract(occ):
            coords = np.argwhere(occ)  # (N,3) already sorted lexicographically
            srt = coords[np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))] if len(coords) else coords
            return {'n': int(len(coords)), 'dtype': str(coords.dtype),
                    'unique_sorted': bool(len(coords) == 0 or (len(coords) == len(np.unique(coords, axis=0)) and np.array_equal(coords, srt))),
                    'range_ok': bool(len(coords) == 0 or (coords.min() >= 0 and coords.max() <= 63)), 'sha16': hashlib.sha256(coords.astype(np.int16).tobytes()).hexdigest()[:16]}
        # reference projection vs photo (T007 recipe) for sanity (R64 vs R32 and vs photo)
        sys.path.insert(0, str(BASE / 'scripts')); sys.path.insert(0, str(BASE / 'scripts/t007'))
        import t007_cascade_audit as t7
        a = np.array(Image.open(BASE / MAN[no]['real_rgba']).convert('RGBA'))
        r127 = a[..., 3] > 127
        def proj_iou(occ):
            img = np.flipud(occ.any(axis=0).T)
            A, _ = t7.prep_unified(img); B, _ = t7.prep_unified(r127)
            def iou(x, y): return float((x & y).sum() / max(1, (x | y).sum()))
            main = iou(A, B)
            Af, _ = t7.prep_unified(np.fliplr(img)); flip = iou(Af, B)
            return {'iou_orig': main, 'iou_flip': flip, 'iou_main': max(main, flip)}
        R32 = torch.nn.functional.max_pool3d(torch.from_numpy(D64).float()[None, None], 2, 2, 0).numpy()[0, 0] > 0.5
        rec = {'object': no, 'group': GID.get(no, -1), 'sha': sha, 'glb_sha16': sha16(glb),
               'recompute_E64_vs_T005_E64_equal': bool(np.array_equal(E64, E64_t5)),
               'E64_vs_D64_equal': bool(np.array_equal(E64, D64)), 'E64_vs_S_equal': bool(np.array_equal(E64, S)),
               'reencode_mse': mse, 'stored_latent_sha16': hashlib.sha256(stored.tobytes()).hexdigest()[:16],
               'contract_R64': contract(D64), 'contract_R32': contract(R32),
               'ref_proj_R64_vs_photo': proj_iou(D64), 'ref_proj_R32_vs_photo': proj_iou(R32),
               'photo_sha16': sha16(BASE / MAN[no]['side_path']), 'rgba_sha16': sha16(BASE / MAN[no]['real_rgba']),
               'n_R64': int(D64.sum()), 'n_R32': int(R32.sum())}
        pf['per_object'][str(no)] = rec
        print(f'  obj {no}: recompute E64==T005 {rec["recompute_E64_vs_T005_E64_equal"]}, E64==D64 {rec["E64_vs_D64_equal"]}, '
              f'R64={rec["n_R64"]} R32={rec["n_R32"]}, ref proj main R64={rec["ref_proj_R64_vs_photo"]["iou_main"]:.3f} R32={rec["ref_proj_R32_vs_photo"]["iou_main"]:.3f}, reencode mse {mse:.2e}', flush=True)
    # also verify T006 predicted SS occ64 exists for these keys (for cross-check, not reused for P arms)
    t6 = {}
    for no, s in KEYS:
        p = BASE / f'diagnostics/t006_native1024/runs/1024__clean__{no:03d}__s{s}/ss/ss_occ64.npy'
        q = BASE / f'diagnostics/t006_native1024/runs/1024_cascade__clean__{no:03d}__s{s}/ss/ss_occ64.npy'
        if p.is_file() and q.is_file():
            a = np.load(p); b = np.load(q)
            t6[f'{no:03d}__s{s}'] = {'t006_1024_occ64_sha16': hashlib.sha256(a.astype(np.uint8).tobytes()).hexdigest()[:16],
                                     't006_cascade_occ64_sha16': hashlib.sha256(b.astype(np.uint8).tobytes()).hexdigest()[:16],
                                     't006_1024_eq_cascade': bool(np.array_equal(a, b)),
                                     't006_occ64_n': int(a.sum())}
    pf['t006_predicted_support_reference'] = t6
    pf['checks'] = {'all_recompute_E64_eq_T005': all(v['recompute_E64_vs_T005_E64_equal'] for v in pf['per_object'].values()),
                    'all_E64_eq_D64': all(v['E64_vs_D64_equal'] for v in pf['per_object'].values()),
                    'all_contracts_ok': all(v['contract_R64']['range_ok'] and v['contract_R64']['unique_sorted'] and v['contract_R32']['range_ok'] and v['contract_R32']['unique_sorted'] for v in pf['per_object'].values()),
                    'all_t006_1024_eq_cascade': all(v['t006_1024_eq_cascade'] for v in t6.values()),
                    'max_reencode_mse': max(v['reencode_mse'] for v in pf['per_object'].values()),
                    'n_keys': len(KEYS), 'n_target_runs': len(KEYS) * 4}
    (OUT / 'preflight.json').write_text(json.dumps(pf, indent=2) + '\n')
    print('checks:', pf['checks'])


if __name__ == '__main__':
    main()
