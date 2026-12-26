#!/usr/bin/env python3
"""Prepare all 810 left-canonical Shape targets, with resumable atomic stages."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / 'training_data/meshy_train_prepared_810'
DEST = ROOT / 'training_data/meshy810_shape_leftcanon_1024'
ENCODER = 'shape_enc_next_dc_f16c32_fp16'
LATENT = DEST / 'shape_latents' / f'{ENCODER}_1024'
FRAME = 'native_gltf_to_internal(yaw=90); rotate_internal_xy(180); bbox_center; longest_span=0.99999'


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def source_rows():
    with (SOURCE / 'metadata.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 810 or len({r['sha256'] for r in rows}) != 810:
        raise ValueError('Expected exactly 810 unique source objects')
    return rows


def initialize():
    rows = source_rows()
    DEST.mkdir(parents=True, exist_ok=True)
    recipe = dict(schema='meshy810.shape-leftcanon.1024.v1', objects=810, resolution=1024,
                  source=str(SOURCE.resolve()), frame=FRAME,
                  source_metadata_sha256=hashlib.sha256((SOURCE / 'metadata.csv').read_bytes()).hexdigest(),
                  encoder=str(ROOT / 'checkpoints/ckpts' / ENCODER), sample_posterior=False,
                  dual_grid=dict(face_weight=1.0, boundary_weight=0.2, regularization_weight=0.01))
    manifest = DEST / 'preparation_recipe.json'
    if manifest.exists() and json.loads(manifest.read_text()) != recipe:
        raise ValueError('Existing preparation recipe differs; refusing to mix caches')
    atomic_json(manifest, recipe)
    render_dir = DEST / 'renders_cond'
    if render_dir.is_symlink():
        if render_dir.resolve() != (SOURCE / 'renders_cond').resolve():
            raise ValueError('Unexpected renders_cond symlink')
        render_dir.unlink()  # Replace only our newly created link, never source data.
    render_dir.mkdir(exist_ok=True)
    for row in rows:
        link = render_dir / row['sha256']
        expected = SOURCE / 'renders_cond' / row['sha256']
        if not link.exists():
            link.symlink_to(expected, target_is_directory=True)
        elif not link.is_symlink() or link.resolve() != expected.resolve():
            raise ValueError(f'Unexpected render path: {link}')
    for name in ['dual_grid_1024', f'shape_latents/{ENCODER}_1024']:
        (DEST / name).mkdir(parents=True, exist_ok=True)
    return rows


def dual_one(sha):
    import numpy as np
    import torch
    import trimesh
    import o_voxel
    from data_toolkit.canonical_frame import native_gltf_to_internal
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    target = DEST / 'dual_grid_1024' / f'{sha}.vxz'
    if target.is_file() and target.stat().st_size:
        return sha, 'cached', 0
    mesh = trimesh.load(SOURCE / '_glb' / f'{sha}.glb', force='mesh')
    vertices = native_gltf_to_internal(mesh.vertices, yaw_degrees=90.0)
    vertices[:, :2] *= -1  # Same physical rot180 as leftcanon SS's view004 target.
    lo, hi = vertices.min(0), vertices.max(0)
    span = float((hi - lo).max())
    if not np.isfinite(vertices).all() or span <= 0 or not len(mesh.faces):
        raise ValueError(f'{sha}: non-finite/empty geometry')
    vertices = (vertices - (lo + hi) / 2) * (0.99999 / span)
    vi, dv, it = o_voxel.convert.mesh_to_flexible_dual_grid(
        torch.tensor(vertices, dtype=torch.float32), torch.tensor(mesh.faces, dtype=torch.int64),
        grid_size=1024, aabb=[[-.5] * 3, [.5] * 3], face_weight=1.0,
        boundary_weight=0.2, regularization_weight=0.01, timing=False)
    if not len(vi) or not torch.isfinite(dv).all():
        raise ValueError(f'{sha}: invalid flexible dual grid')
    attrs = {'vertices': ((dv * 1024 - vi).clamp(0, 1) * 255).to(torch.uint8),
             'intersected': (it[:, 0].long() + 2 * it[:, 1].long() + 4 * it[:, 2].long()).to(torch.uint8)[:, None]}
    tmp = str(target) + '.tmp'
    o_voxel.io.write_vxz(tmp, vi, attrs)
    os.replace(tmp, target)
    return sha, 'converted', len(vi)


def dual(rows, workers):
    start = time.time()
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [(r['sha256'], executor.submit(dual_one, r['sha256'])) for r in rows]
        for i, (sha, future) in enumerate(futures, 1):
            try:
                result = future.result()
                print(f'[dual {i}/{len(rows)}] {result} elapsed={time.time()-start:.0f}s', flush=True)
            except Exception as exc:
                failures.append(dict(sha256=sha, error=repr(exc)))
                print(f'[dual FAILED] {sha}: {exc!r}', flush=True)
    atomic_json(DEST / 'dual_grid_report.json', dict(objects=len(rows), failures=failures, elapsed=time.time()-start))
    if failures:
        raise RuntimeError(f'{len(failures)} dual grids failed; no object may be silently dropped')


def load_latent(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        coords, feats = data['coords'], data['feats']
        if coords.ndim != 2 or coords.shape[1] != 3 or feats.shape != (len(coords), 32) or not len(coords):
            raise ValueError(f'{path}: invalid latent shape')
        if not np.isfinite(feats).all() or not np.issubdtype(coords.dtype, np.integer):
            raise ValueError(f'{path}: non-finite features or non-integral coords')
        if (coords < 0).any() or (coords >= 64).any() or len(np.unique(coords, axis=0)) != len(coords):
            raise ValueError(f'{path}: invalid/duplicate 64-grid coordinates')
        return coords.copy(), feats.copy()


def encode(rows):
    import numpy as np
    import torch
    import o_voxel
    from trellis2 import models
    from trellis2.modules.sparse import SparseTensor
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    # A hard allocator ceiling protects other jobs if encoding uses a partly occupied GPU.
    if os.environ.get('SHAPE_PREP_MEMORY_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['SHAPE_PREP_MEMORY_FRACTION']))
    encoder = models.from_pretrained(str(ROOT / 'checkpoints/ckpts' / ENCODER)).eval().cuda()
    start = time.time()
    failures = []
    for i, row in enumerate(rows, 1):
        sha = row['sha256']
        target = LATENT / f'{sha}.npz'
        try:
            if target.exists():
                coords, feats = load_latent(target)
            else:
                coords, attrs = o_voxel.io.read_vxz(str(DEST / 'dual_grid_1024' / f'{sha}.vxz'), num_threads=4)
                coords = coords.int()
                vertices = SparseTensor(feats=attrs['vertices'].float() / 255,
                    coords=torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1)).cuda()
                flags = attrs['intersected'].flatten().long()
                intersected = vertices.replace(torch.stack([(flags & 1) != 0, (flags & 2) != 0,
                                                           (flags & 4) != 0], dim=-1).float().cuda())
                z = encoder(vertices, intersected, sample_posterior=False)
                feats = z.feats.float().cpu().numpy()
                coords = z.coords[:, 1:].cpu().numpy().astype(np.uint8)
                if not np.isfinite(feats).all():
                    raise ValueError('Non-finite encoded latent')
                tmp = str(target) + '.tmp'
                with open(tmp, 'wb') as stream:
                    np.savez_compressed(stream, coords=coords, feats=feats)
                load_latent(tmp)
                os.replace(tmp, target)
                del z, vertices, intersected
            print(f'[encode {i}/{len(rows)}] {sha} tokens={len(coords)} elapsed={time.time()-start:.0f}s', flush=True)
        except Exception as exc:
            failures.append(dict(sha256=sha, error=repr(exc)))
            print(f'[encode FAILED] {sha}: {exc!r}', flush=True)
            torch.cuda.empty_cache()
    atomic_json(DEST / 'encoding_report.json', dict(objects=len(rows), failures=failures, elapsed=time.time()-start))
    if failures:
        raise RuntimeError(f'{len(failures)} encodes failed; all 810 are required')


def finalize(rows):
    import numpy as np
    from PIL import Image
    from trellis2.utils.image_preprocessing import prepare_condition_image
    tokens = []
    views = 0
    for i, row in enumerate(rows, 1):
        sha = row['sha256']
        coords, _ = load_latent(LATENT / f'{sha}.npz')
        row.update(shape_latent_encoded=True, shape_latent_tokens=len(coords))
        tokens.append(len(coords))
        render = DEST / 'renders_cond' / sha
        frames = json.loads((render / 'transforms.json').read_text())['frames']
        if len(frames) != 8:
            raise ValueError(f'{sha}: expected eight views, got {len(frames)}')
        for frame in frames:
            with Image.open(render / frame['file_path']) as image:
                prepare_condition_image(image, require_informative_alpha=True)
            views += 1
        if i % 50 == 0:
            print(f'[validate {i}/810] latent and all images OK', flush=True)
    # Enforce a token ceiling that retains every qualified object; no silent filtering.
    maximum = max(tokens)
    cfg_path = ROOT / 'configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json'
    cfg = json.loads(cfg_path.read_text())
    cfg['dataset']['args']['max_tokens'] = max(32768, maximum)
    atomic_json(cfg_path, cfg)
    fields = list(rows[0])
    # Metadata belongs to this new experiment; source SS metadata is untouched.
    for directory in [DEST, LATENT, DEST / 'renders_cond']:
        target = directory / 'metadata.csv'
        tmp = target.with_suffix('.csv.tmp')
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(target)
    report = dict(objects=len(rows), views=views, resolution=1024, frame=FRAME,
                  tokens=dict(min=min(tokens), median=float(np.median(tokens)), p95=float(np.percentile(tokens,95)),
                              max=maximum, total=sum(tokens)), max_tokens=cfg['dataset']['args']['max_tokens'],
                  dropped_objects=0, normalization='official pipeline shape_slat_normalization',
                  configuration_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest())
    atomic_json(DEST / 'READY.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['dual', 'encode', 'finalize'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='Diagnostic subset; never writes READY')
    args = ap.parse_args()
    rows = initialize()
    if args.limit:
        if args.stage == 'finalize':
            ap.error('finalize must validate all 810 objects')
        rows = rows[:args.limit]
    if args.stage == 'dual':
        dual(rows, args.workers)
    elif args.stage == 'encode':
        encode(rows)
    else:
        finalize(rows)


if __name__ == '__main__':
    main()
