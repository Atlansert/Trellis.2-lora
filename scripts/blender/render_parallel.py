#!/usr/bin/env python3
"""Batch driver for the 8-view (45 deg) training-condition renders.

Calls Blender (`scripts/blender/render_view_8.py`) for every GLB in `--glb-dir`
and writes to `--out-root/<glb-stem>/`.

Modes (forwarded to render_view_8.py):
  --lighting plain   legacy uniform-white-world renders (reproduces the old 810 renders)
  --lighting studio  new studio rig: neutral HDRI + large area lights
                     (key/fill/top/rim/low-fill), optional pure-white-background copies

Outputs per object:
  <idx>_cam_<yaw>.png  (RGBA, transparent)   [contract unchanged]
  <idx>_cam_<yaw>_white.png  (RGB, pure white; only with --white-bg)
  transforms.json, [render_meta.json]

Safety:
  * new studio renders MUST go to an output dir different from the legacy training dir
    (`training_data/meshy_train_prepared_810/renders_cond`) - the script refuses otherwise.
  * existing targets are skipped unless --overwrite (resume-friendly).
  * legacy metadata.csv is only updated when --update-metadata is passed (plain mode).

Examples:
  # legacy reproduction (same command shape as before)
  python scripts/blender/render_parallel.py --out-root /data/lzx/TRELLIS.2/training_data/meshy_train_prepared_810/renders_cond

  # new studio sample (5 objects, white-bg copies, meta + summary)
  python scripts/blender/render_parallel.py \
      --out-root /data/lzx/TRELLIS.2/diagnostics/render_studio_20261226/studio \
      --lighting studio --resolution 512 --white-bg --write-meta \
      --only 1238bb3d5caa4808,4da1eb8d4d4cd526,65b9f48922a7923a,e3e86d91ff32feb0,3121c0fa2980b42f \
      --gpus 5,6 --workers 2
"""
import argparse, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

REPO = '/data/lzx/TRELLIS.2'
BLENDER = '/data/lzx/opt/blender-4.5.1-linux-x64/blender'
RSCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'render_view_8.py')
DEFAULT_GLB_DIR = os.path.join(REPO, 'training_data/meshy_train_prepared_810/_glb')
LEGACY_OUT_ROOT = os.path.join(REPO, 'training_data/meshy_train_prepared_810/renders_cond')
YAWS = [0, 45, 90, 135, 180, 225, 270, 315]
LABELS = [f'cam_{y:03d}' for y in YAWS]


def required_files(white_bg, meta):
    files = ['transforms.json'] + [f'{i:03d}_{lab}.png' for i, lab in enumerate(LABELS)]
    if white_bg:
        files += [f'{i:03d}_{lab}_white.png' for i, lab in enumerate(LABELS)]
    if meta:
        files.append('render_meta.json')
    return files


def is_done(d, white_bg, meta):
    return all(os.path.isfile(os.path.join(d, f)) for f in required_files(white_bg, meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-root', default=LEGACY_OUT_ROOT,
                    help='output root; per-object dir = <out-root>/<glb stem>/ (default: legacy renders_cond)')
    ap.add_argument('--glb-dir', default=DEFAULT_GLB_DIR, help='directory with <sha>.glb files')
    ap.add_argument('--list-file', default=None,
                    help='optional newline-separated list of object names/sha (overrides directory scan)')
    ap.add_argument('--only', default=None, help='comma-separated glb stems to render (debug / samples)')
    ap.add_argument('--limit', type=int, default=None, help='render at most N objects (debug)')
    ap.add_argument('--lighting', choices=['plain', 'studio'], default='plain')
    ap.add_argument('--resolution', type=int, default=512)
    ap.add_argument('--radius', type=float, default=2.2)
    ap.add_argument('--fov', type=float, default=30.0)
    ap.add_argument('--gpus', default='5,6', help='CUDA_VISIBLE_DEVICES list, round-robin to workers')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--white-bg', action='store_true', help='also write RGB pure-white-background copies (implies --transparent)')
    ap.add_argument('--no-transparent', action='store_true', help='disable RGBA transparent output (legacy always transparent; not recommended)')
    ap.add_argument('--write-meta', action='store_true', help='write render_meta.json (always written in studio mode)')
    ap.add_argument('--hdri', default='auto', help="studio HDRI path / 'auto' / 'none'")
    ap.add_argument('--hdri-rotation', type=float, default=0.0)
    ap.add_argument('--hdri-strength', type=float, default=None, help='default: render_view_8.py studio default (0.42)')
    ap.add_argument('--key-energy', type=float, default=None)
    ap.add_argument('--fill-energy', type=float, default=None)
    ap.add_argument('--top-energy', type=float, default=None)
    ap.add_argument('--rim-energy', type=float, default=None)
    ap.add_argument('--lowfill-energy', type=float, default=None)
    ap.add_argument('--light-size-scale', type=float, default=None)
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true', help='ignore completion check and re-render')
    ap.add_argument('--update-metadata', action='store_true',
                    help='legacy: update <parent of out-root>/metadata.csv cond_rendered column (plain mode only)')
    ap.add_argument('--timeout', type=int, default=900)
    a = ap.parse_args()

    out_root = os.path.abspath(a.out_root)
    glb_dir = os.path.abspath(a.glb_dir)
    os.makedirs(out_root, exist_ok=True)

    # safety: studio renders must not overwrite the legacy 810 training renders
    if a.lighting == 'studio' and os.path.normpath(out_root) == os.path.normpath(LEGACY_OUT_ROOT):
        sys.exit('REFUSING: studio renders must go to a separate --out-root, not the legacy renders_cond dir')

    white_bg = bool(a.white_bg)
    transparent = (not a.no_transparent) or white_bg
    meta = bool(a.write_meta or a.lighting == 'studio')

    if a.only:
        names = [x.strip() for x in a.only.split(',') if x.strip()]
    elif a.list_file:
        names = [l.strip() for l in open(a.list_file) if l.strip()]
    else:
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(glb_dir) if f.lower().endswith('.glb'))
    if a.limit:
        names = names[:a.limit]
    todo = []
    for n in names:
        d = os.path.join(out_root, n)
        if not a.overwrite and is_done(d, white_bg, meta):
            continue
        todo.append(n)

    gpus = [g for g in a.gpus.split(',') if g != '']
    slots = [gpus[i % len(gpus)] for i in range(max(1, a.workers))]
    print(f'out_root={out_root}\nglb_dir={glb_dir}\ntotal={len(names)} todo={len(todo)} '
          f'lighting={a.lighting} resolution={a.resolution} white_bg={white_bg} '
          f'gpus={gpus} workers={a.workers}', flush=True)

    def work(args):
        idx, name = args
        gpu = slots[idx % len(slots)]
        glb = os.path.join(glb_dir, name + '.glb')
        d = os.path.join(out_root, name)
        if not os.path.isfile(glb):
            return name, 'missing-glb', 0.0, None
        os.makedirs(d, exist_ok=True)
        cmd = [BLENDER, '-b', '-P', RSCRIPT, '--', '--object', glb, '--output_dir', d,
               '--resolution', str(a.resolution), '--radius', str(a.radius), '--fov', str(a.fov),
               '--gpu', '0', '--lighting', a.lighting, '--samples', str(a.samples), '--seed', str(a.seed)]
        if transparent:
            cmd.append('--transparent')
        if white_bg:
            cmd.append('--white-bg')
        if meta:
            cmd.append('--write-meta')
        cmd += ['--hdri', a.hdri, '--hdri-rotation', str(a.hdri_rotation)]
        for flag, val in (('--hdri-strength', a.hdri_strength), ('--key-energy', a.key_energy),
                          ('--fill-energy', a.fill_energy), ('--top-energy', a.top_energy),
                          ('--rim-energy', a.rim_energy), ('--lowfill-energy', a.lowfill_energy),
                          ('--light-size-scale', a.light_size_scale)):
            if val is not None:
                cmd += [flag, str(val)]
        env = dict(os.environ)
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        t0 = time.time()
        with open(os.path.join(d, 'render.log'), 'w') as lf:
            try:
                p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=a.timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -9
        dt = round(time.time() - t0, 2)
        ok = (rc == 0 and is_done(d, white_bg, meta))
        return name, ('ok' if ok else f'FAIL(rc={rc})'), dt, gpu

    results = {}
    t_all = time.time()
    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        futs = [ex.submit(work, (i, n)) for i, n in enumerate(todo)]
        for n, f in enumerate(futs, 1):
            name, st, dt, gpu = f.result()
            results[name] = {'status': st, 'seconds': dt, 'gpu': gpu}
            print(f'[{n}/{len(todo)}] {name}: {st} ({dt}s)' if dt else f'[{n}/{len(todo)}] {name}: {st}', flush=True)

    summary = {
        'schema': 'trellis.render_batch.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'blender': BLENDER,
        'script': RSCRIPT,
        'out_root': out_root,
        'glb_dir': glb_dir,
        'params': {'lighting': a.lighting, 'resolution': a.resolution, 'radius': a.radius, 'fov': a.fov,
                   'white_bg': white_bg, 'samples': a.samples, 'seed': a.seed,
                   'hdri': a.hdri, 'hdri_rotation': a.hdri_rotation, 'hdri_strength': a.hdri_strength,
                   'light_energies': {'key': a.key_energy, 'fill': a.fill_energy, 'top': a.top_energy,
                                      'rim': a.rim_energy, 'lowfill': a.lowfill_energy},
                   'write_meta': meta},
        'objects_requested': len(names), 'objects_rendered': len(results),
        'objects': results, 'total_seconds': round(time.time() - t_all, 1),
    }
    sroot = out_root if not todo else out_root
    # keep per-run summary next to the renders; do not collide when re-running subsets
    sum_path = os.path.join(out_root, 'render_summary.json')
    old = {}
    if os.path.isfile(sum_path):
        try:
            old = json.load(open(sum_path))
        except Exception:
            old = {}
    if old.get('params') == summary['params'] and isinstance(old.get('objects'), dict):
        merged = dict(old['objects']); merged.update(results)
        summary['objects'] = merged
        summary['objects_rendered'] = len(merged)
    with open(sum_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if a.update_metadata and a.lighting == 'plain':
        md = os.path.join(os.path.dirname(out_root), 'metadata.csv')
        if os.path.isfile(md):
            rows = list(csv.DictReader(open(md)))
            for r in rows:
                h = r['sha256']
                r['cond_rendered'] = 'True' if is_done(os.path.join(out_root, h), white_bg, meta) else 'False'
            with open(md, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            print('metadata updated:', md)

    bad = {k: v for k, v in results.items() if v['status'] != 'ok'}
    print(f'done ok={len(results) - len(bad)}/{len(todo)} total={time.time() - t_all:.1f}s')
    if bad:
        print('FAILED:', json.dumps(bad, ensure_ascii=False))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
