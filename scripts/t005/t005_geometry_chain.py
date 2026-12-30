#!/usr/bin/env python3
"""T005: CPU-only diagnosis of the SS geometry supervision chain (no GPU, no training, no rendering).

For each selected object (12 val + 6 train + fault 769/576 = 20) builds the stage table:
  G      canonical mesh vertices in internal frame (raw axes x=depth, y=length, z=up)
  V64/V32  surface voxelization directly from G at 64^3 / 32^3 grid (open3d within_bounds)
  S      Shape-latent active coords (64^3) from training_data/meshy810_shape_leftcanon_1024
  E64    SS encoder input: canon_coords(G)->rot180 (same as production encode recipe); also S check
  D64    frozen SS decoder on canonical SS latent, raw logits and >0 occupancy
  E32    max_pool3d(E64, 2)->32 ; D32 max_pool3d(D64>0, 2)->32
  D32check vs T003 ref_occ (identical?)
Metrics: 3D IoU/precision/recall/count, extents (L/H, W/H), projection vs photo mask (T004 recipe).
Writes diagnostics/t005_geometry_chain/.
"""
import os, sys, json, hashlib, time, itertools
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
import torch
import trimesh
import open3d as o3d
from PIL import Image
from scipy import ndimage

BASE = Path('/data/lzx/TRELLIS.2')
sys.path.insert(0, str(BASE))
from safetensors.torch import load_file
from trellis2.models.sparse_structure_vae import SparseStructureEncoder, SparseStructureDecoder
from data_toolkit.canonical_frame import native_gltf_to_internal

OUT = BASE / 'diagnostics/t005_geometry_chain'; OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'arrays').mkdir(exist_ok=True)
(OUT / 'overlays').mkdir(exist_ok=True)
SEL = json.load(open(BASE / 'diagnostics/t003_ss_diagnosis/selection.json'))
OBJ = sorted(set(SEL['val_ids'] + SEL['train_ids'] + SEL['fault_ids']))
VAL = set(SEL['val_ids']); TRAIN = set(SEL['train_ids'])
MAN = {r['no']: r for r in json.load(open(BASE / 'training_data/t002_mix_conditions/manifest.json'))['records']}
V = json.load(open(BASE / 'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
GID = {n: i for i, g in enumerate(V['multi_groups']) for n in g}
ENCKPT = BASE / 'nju/3dgen_train/checkpoints/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16.safetensors'
DECODER_CFG = json.load(open(BASE / 'infer_package/checkpoints/ss_dec_conv3d_16l8_fp16.json'))['args']
DECODER_ST = BASE / 'infer_package/checkpoints/ss_dec_conv3d_16l8_fp16.safetensors'
RES = 64; CENTER = 31.5


def sha16(p):
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    return h[:16]


def canon_mesh(glb, rot180=True):
    obj = trimesh.load(glb, force='mesh')
    Vv = np.asarray(obj.vertices, float); F = np.asarray(obj.faces, np.int32)
    v = native_gltf_to_internal(Vv, 90.0)
    if rot180: v[:, :2] *= -1.0
    lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2.0; span = float((hi - lo).max())
    vn = (v - c) / span
    return vn, F, (hi - lo)


def voxelize(vn, F, res):
    vv = np.clip(vn, -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(F))
    g = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        m, voxel_size=1.0 / res, min_bound=(-.5, -.5, -.5), max_bound=(.5, .5, .5))
    c = np.array([q.grid_index for q in g.get_voxels()], dtype=np.int64)
    occ = np.zeros((res, res, res), bool)
    if len(c): occ[c[:, 0], c[:, 1], c[:, 2]] = True
    return occ, c


def rot_coords(c, yaw):
    a = np.deg2rad(yaw); cs, sn = np.cos(a), np.sin(a)
    d = c[:, 0].astype(float) - CENTER; l = c[:, 1].astype(float) - CENTER
    o = c.astype(float).copy(); o[:, 0] = cs * d + sn * l + CENTER; o[:, 1] = -sn * d + cs * l + CENTER
    return np.clip(np.rint(o).astype(int), 0, RES - 1)


def ext(a):
    idx = np.argwhere(a)
    if len(idx) == 0: return np.array([1, 1, 1], int)
    return idx.max(0) - idx.min(0) + 1


def metrics3d(a, b):
    inter = int((a & b).sum()); union = int((a | b).sum())
    ea, eb = ext(a), ext(b)
    return {'iou': inter / max(1, union), 'precision': inter / max(1, int(a.sum())), 'recall': inter / max(1, int(b.sum())),
            'count_a': int(a.sum()), 'count_b': int(b.sum()),
            'count_rel_err': (int(a.sum()) - int(b.sum())) / max(1, int(b.sum())),
            'ext_a': ea.tolist(), 'ext_b': eb.tolist(),
            'L_over_H_a': float(ea[1] / ea[2]), 'W_over_H_a': float(ea[0] / ea[2]),
            'L_over_H_b': float(eb[1] / eb[2]), 'W_over_H_b': float(eb[0] / eb[2]),
            'L_over_H_err': float(ea[1] / ea[2] - eb[1] / eb[2]),
            'W_over_H_err': float(ea[0] / ea[2] - eb[0] / eb[2])}


# ---- 2D projection / photo comparison (same recipe as T004) ----
def norm2d(m, long_px=80, canvas=96, bottom=False):
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return np.zeros((canvas, canvas), bool)
    sub = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape; s = long_px / max(w, h)
    nw = max(1, int(round(w * s))); nh = max(1, int(round(h * s)))
    arr = np.array(Image.fromarray((sub * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)) > 127
    c = np.zeros((canvas, canvas), bool)
    ox = (canvas - nw) // 2; oy = (canvas - 1 - nh) if bottom else (canvas - nh) // 2
    c[oy:oy + nh, ox:ox + nw] = arr
    return c


def proj_img(occ):
    # raw axes (depth, length, up) = (0,1,2); side view collapse depth axis
    return np.flipud(occ.any(axis=0).T)


def cmp2d(gen, ref, bottom=False):
    a = norm2d(gen, bottom=bottom); b = norm2d(ref, bottom=bottom)
    inter = int((a & b).sum()); union = int((a | b).sum())
    st = np.ones((3, 3), bool)
    da = a & ~ndimage.binary_erosion(a, structure=st); db = b & ~ndimage.binary_erosion(b, structure=st)
    dta = ndimage.distance_transform_edt(~da); dtb = ndimage.distance_transform_edt(~db)
    cham = float((dtb[da].mean() + dta[db].mean()) / 2.0) if da.any() and db.any() else None
    def lh(m):
        ys, xs = np.nonzero(m)
        if len(xs) == 0: return None
        return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))
    return {'iou': inter / max(1, union), 'precision': inter / max(1, int(a.sum())), 'recall': inter / max(1, int(b.sum())),
            'chamfer_px': cham, 'gen_L_over_H': lh(a), 'ref_L_over_H': lh(b),
            'L_over_H_err': (lh(a) - lh(b)) if lh(a) and lh(b) else None}


def photo_mask(no, mode='rgb'):
    if mode == 'rgb':
        a = np.array(Image.open(MAN[no]['real_rgba'])); return a[..., 3] > 204
    a = np.array(Image.open(MAN[no]['render_c512_rgba'])); return a[..., 3] > 204


def main():
    print('init enc/dec on CPU...', flush=True)
    enc = SparseStructureEncoder(in_channels=1, latent_channels=8, num_res_blocks=2,
                                 channels=[32, 128, 512], norm_type='layer', use_fp16=True)
    r = enc.load_state_dict(load_file(str(ENCKPT), device='cpu'), strict=False)
    assert not r.missing_keys and not r.unexpected_keys
    enc.eval()
    dec = SparseStructureDecoder(**DECODER_CFG).eval()
    r = dec.load_state_dict(load_file(str(DECODER_ST), device='cpu'), strict=False)
    assert not r.missing_keys and not r.unexpected_keys

    lineage = []
    rows = []
    old = {}
    for no in OBJ:
        t0 = time.time()
        sha = MAN[no]['sha']
        glb = BASE / 'training_data/meshy_train_prepared_810/_glb' / f'{sha}.glb'
        # G: mesh extents in canonical frame (same as prepare_shape_lora recipe: /1024*0.99999)
        vn, F, ex_vertex = canon_mesh(glb, rot180=True)
        ex_norm = ex_vertex / float(ex_vertex.max())
        # V64 / V32: direct surface voxelization of G
        V64, cV64 = voxelize(vn, F, 64)
        V32, _ = voxelize(vn, F, 32)
        # E64: production recipe (canon_coords then rot180)
        cG = canon_coords_prod(glb)
        E64c = rot_coords(cG, 180)
        E64 = np.zeros((RES, RES, RES), bool); E64[E64c[:, 0], E64c[:, 1], E64c[:, 2]] = True
        # S: shape-latent active support (64^3)
        sp = BASE / 'training_data/meshy810_shape_leftcanon_1024/shape_latents/shape_enc_next_dc_f16c32_fp16_1024' / f'{sha}.npz'
        Sc = np.load(sp)['coords'].astype(int)
        S = np.zeros((RES, RES, RES), bool); S[Sc[:, 0], Sc[:, 1], Sc[:, 2]] = True
        e_sha = set(map(tuple, E64c.tolist())); s_sha = set(map(tuple, Sc.tolist()))
        # re-encode E64 with frozen encoder -> compare with stored canonical SS latent
        ss = torch.zeros(1, 1, RES, RES, RES)
        t = torch.from_numpy(E64c).long(); ss[0, 0, t[:, 0], t[:, 1], t[:, 2]] = 1.0
        with torch.no_grad(): z_re = enc(ss, sample_posterior=False)[0].float().numpy()
        stored = np.load(BASE / f'training_data/meshy_train_prepared_810_leftcanon/ss_latents_canon/{sha}.npz')['mean']
        re_mse = float(((z_re - stored) ** 2).mean()); re_max = float(np.abs(z_re - stored).max())
        # D64: frozen decoder on stored canonical SS latent
        lat = torch.from_numpy(stored)[None]
        with torch.no_grad():
            logits = dec(lat).float().numpy()[0, 0]   # (64,64,64)
        D64 = logits > 0.0
        # pooling to 32 (deployment: >0 -> max_pool3d 2 -> >0.5)
        E32 = torch.nn.functional.max_pool3d(torch.from_numpy(E64).float()[None, None], 2, 2, 0).numpy()[0, 0] > 0.5
        D32 = torch.nn.functional.max_pool3d(torch.from_numpy(D64).float()[None, None], 2, 2, 0).numpy()[0, 0] > 0.5
        V32p = torch.nn.functional.max_pool3d(torch.from_numpy(V64).float()[None, None], 2, 2, 0).numpy()[0, 0] > 0.5
        # T003 reference occupancy check
        refp = BASE / f'diagnostics/t003_ss_diagnosis/ref_occ/{no:03d}.npz'
        ref = np.load(refp)['occ'] if refp.is_file() else None
        d32_same = bool(np.array_equal(D32, ref)) if ref is not None else None
        d32_sym = int((D32 ^ ref).sum()) if ref is not None else None
        # 2D vs photo
        pm = photo_mask(no, 'rgb')
        proj = {}
        for name, occ in [('E64', E64), ('D64', D64), ('E32', E32), ('D32', D32), ('V64', V64), ('V32', V32), ('V32p', V32p)]:
            proj[name] = cmp2d(proj_img(occ), pm)
        # geometry-based high-res reference: project G vertices (x->length, z->up) directly
        g2d = np.zeros((128, 128), bool)
        u = np.clip(((vn[:, 2] + 0.5) * 127).round().astype(int), 0, 127)
        l = np.clip(((vn[:, 1] + 0.5) * 127).round().astype(int), 0, 127)
        g2d[u, l] = True
        g2d = ndimage.binary_closing(g2d, structure=np.ones((3, 3), bool))
        proj['G_proj'] = cmp2d(g2d, pm)
        # proxy render side mask (T002 geo)
        rp = BASE / f'diagnostics/t002_pairing_audit/eval_stream/gen_rgb/pretrained/s0/seed42/{no:03d}/geo/reference_side.png'
        rm = np.array(Image.open(rp))[..., 3] > 127 if rp.is_file() else None
        proj['proxy_render'] = cmp2d(rm, pm) if rm is not None else None
        # threshold sensitivity on D64 logits
        thr = {}
        for th in [-1.0, -0.5, 0.25, 0.5, 1.0]:
            o = logits > th
            thr[str(th)] = {'count': int(o.sum()), 'iou_vs_E64': float((o & E64).sum() / max(1, (o | E64).sum()))}
        # pairs
        E32u = np.repeat(np.repeat(np.repeat(E32, 2, 0), 2, 1), 2, 2)
        D32u = np.repeat(np.repeat(np.repeat(D32, 2, 0), 2, 1), 2, 2)
        pairs = {'E64_D64': metrics3d(E64, D64), 'E32_D32': metrics3d(E32, D32), 'E64_S': metrics3d(E64, S),
                 'E64_E32up': metrics3d(E64, E32u), 'D64_D32up': metrics3d(D64, D32u),
                 'E64_V64': metrics3d(E64, V64), 'D64_V64': metrics3d(D64, V64), 'E32_V32p': metrics3d(E32, V32p),
                 'D32_V32p': metrics3d(D32, V32p)}
        # short-axis quantization: voxel counts at 32/64
        q = {}
        for nm, occ in [('E32', E32), ('D32', D32), ('V32', V32)]:
            e = ext(occ); q[nm] = {'ext': e.tolist(), 'L_over_H': float(e[1] / e[2]), 'W_over_H': float(e[0] / e[2])}
        q['G'] = {'ext_norm': ex_norm.tolist(), 'L_over_H': float(ex_norm[1] / ex_norm[2]), 'W_over_H': float(ex_norm[0] / ex_norm[2])}
        # save arrays
        np.savez_compressed(OUT / 'arrays' / f'{no:03d}.npz', E64=E64, D64=D64, E32=E32, D32=D32, V32=V32, V64=V64, S=S,
                            logits=logits.astype(np.float16))
        row = {'object': no, 'group': GID.get(no, -1), 'split': 'val' if no in VAL else ('train' if no in TRAIN else 'fault'),
               'sha': sha, 'n_E64': int(E64.sum()), 'n_D64': int(D64.sum()), 'n_S': int(S.sum()), 'n_V64': int(V64.sum()),
               'n_V32': int(V32.sum()), 'E64_S_symdiff': len(e_sha ^ s_sha), 'E64_S_exact': bool(e_sha == s_sha),
               'D32_vs_t003_ref': d32_same, 'D32_vs_t003_ref_symdiff': d32_sym,
               'reencode_mse': re_mse, 'reencode_max': re_max,
               'ext_vertex': ex_vertex.tolist(), 'ext_norm': ex_norm.tolist(),
               'quant': q, 'pairs': pairs, 'proj': {k: (v if v is not None else None) for k, v in proj.items()},
               'thr_sensitivity': thr,
               'time_s': round(time.time() - t0, 1)}
        rows.append(row)
        print(f"[{no:3d}] E64={int(E64.sum())} D64={int(D64.sum())} S={int(S.sum())} V32={int(V32.sum())} "
              f"E64-D64 iou={pairs['E64_D64']['iou']:.3f} E32-D32={pairs['E32_D32']['iou']:.3f} "
              f"D32==ref:{d32_same} re_mse={re_mse:.2e} t={row['time_s']}s", flush=True)
        lineage.append({'object': no, 'sha': sha, 'glb': str(glb), 'shape_latent': str(sp),
                        'ss_latent': str(BASE / f'training_data/meshy_train_prepared_810_leftcanon/ss_latents_canon/{sha}.npz'),
                        'photo': MAN[no]['side_path'], 'rgba': MAN[no]['real_rgba'], 'studio': MAN[no]['render_c512_rgba'],
                        'note': 'E64 = production recipe canon_coords(glb) -> rot180; D64 = decoder(stored canonical SS latent)>0; '
                                'E32/D32 = maxpool2 of E64/D64; V = direct surface voxelization of G; S = shape-latent active support'})
    with (OUT / 'lineage.jsonl').open('w') as f:
        for r_ in lineage: f.write(json.dumps(r_, ensure_ascii=False) + '\n')
    (OUT / 'stage_raw.json').write_text(json.dumps(rows, indent=2) + '\n')
    print('DONE rows', len(rows), flush=True)


def canon_coords_prod(glb):
    """Exact production recipe from diagnostics/meshy_prep_20261213/build_meshy_prepared_810.py:canon_coords."""
    obj = trimesh.load(glb, force='mesh')
    Vv = np.asarray(obj.vertices, float); F = np.asarray(obj.faces, np.int32)
    v = native_gltf_to_internal(Vv, 90)
    lo = v.min(0); hi = v.max(0); c = (lo + hi) / 2; span = (hi - lo).max(); v = (v - c) / span
    vv = np.clip(v, -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vv), o3d.utility.Vector3iVector(F))
    g = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, voxel_size=1 / RES, min_bound=(-.5, -.5, -.5), max_bound=(.5, .5, .5))
    return np.array([q.grid_index for q in g.get_voxels()], dtype=np.int64)


if __name__ == '__main__':
    main()
