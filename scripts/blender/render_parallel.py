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


def meta_matches(d, params):
    """Validate render_meta.json against requested task parameters (resume safety)."""
    mp = os.path.join(d, 'render_meta.json')
    if not os.path.isfile(mp):
        return False, 'missing-render-meta'
    try:
        m = json.load(open(mp))
    except Exception as e:
        return False, f'bad-render-meta({e})'
    checks = {
        'resolution': m.get('resolution') == params['resolution'],
        'lighting': m.get('lighting', {}).get('mode') == params['lighting'],
        'n_views': m.get('n_views') == 8,
        'yaws': m.get('yaws_deg') == YAWS,
        'view_transform': m.get('color_management', {}).get('view_transform') == params['view_transform'],
        'exposure': m.get('color_management', {}).get('exposure') == params['exposure'],
        'gamma': m.get('color_management', {}).get('gamma') == params['gamma'],
        'samples': m.get('samples') == params['samples'],
        'radius': abs(float(m.get('camera', {}).get('radius', -1)) - params['radius']) < 1e-4,
        'fov': abs(float(m.get('camera', {}).get('fov_deg', -1)) - params['fov']) < 1e-4,
        'hdri_used': (bool(m.get('lighting', {}).get('hdri_used')) is True) if params['lighting'] == 'studio' else True,
        'no_fallback': (not bool(m.get('lighting', {}).get('fallback', False))) if params['lighting'] == 'studio' else True,
        'look': m.get('color_management', {}).get('look') == params['look'],
        'seed': m.get('seed') == params['seed'],
        'hdri_strength': (float(m['lighting']['hdri_strength']) == params['hdri_strength'])
                         if params['lighting'] == 'studio' and params['hdri_strength'] is not None
                         and m.get('lighting', {}).get('hdri_used') else True,
        'hdri_rotation': (abs(float(m['lighting']['hdri_rotation_deg']) - params['hdri_rotation']) < 1e-4)
                         if params['lighting'] == 'studio' else True,
        'white_bg': bool(m.get('outputs', {}).get('white_pattern')) == params['white_bg'],
    }
    # Studio area-light energies (None means script default; resolve from meta lights)
    if params['lighting'] == 'studio':
        imported = {l['name']: float(l['energy_w']) for l in m.get('lighting', {}).get('lights', [])}
        defaults = {'key': 280.0, 'fill': 100.0, 'top': 160.0, 'rim': 150.0, 'lowfill': 60.0}
        for key, arg in (('key', params['key_energy']), ('fill', params['fill_energy']),
                         ('top', params['top_energy']), ('rim', params['rim_energy']),
                         ('lowfill', params['lowfill_energy'])):
            want = float(arg) if arg is not None else defaults[key]
            checks['energy_' + key] = abs(imported.get(key, -1) - want) < 1e-3
    if params['lighting'] == 'studio' and params['hdri'] not in ('auto', 'none', None):
        checks['hdri_path'] = os.path.realpath(m.get('lighting', {}).get('hdri_path', '')) == os.path.realpath(params['hdri'])
    bad = [k for k, v in checks.items() if not v]
    return (len(bad) == 0), ('mismatch:' + ','.join(bad) if bad else 'ok')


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
    ap.add_argument('--view-transform', type=str, default='Filmic')
    ap.add_argument('--look', type=str, default='None')
    ap.add_argument('--exposure', type=float, default=0.0)
    ap.add_argument('--gamma', type=float, default=1.0)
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
    # Always verify render_meta.json on resume, including plain mode (small file, no appearance change)
    meta = True

    if a.only:
        names = [x.strip() for x in a.only.split(',') if x.strip()]
    elif a.list_file:
        names = [l.strip() for l in open(a.list_file) if l.strip()]
    else:
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(glb_dir) if f.lower().endswith('.glb'))
    if a.limit:
        names = names[:a.limit]
    params = {'resolution': a.resolution, 'lighting': a.lighting, 'white_bg': white_bg,
              'samples': a.samples, 'seed': a.seed, 'radius': a.radius, 'fov': a.fov,
              'hdri': a.hdri, 'hdri_rotation': a.hdri_rotation, 'hdri_strength': a.hdri_strength,
              'key_energy': a.key_energy, 'fill_energy': a.fill_energy, 'top_energy': a.top_energy,
              'rim_energy': a.rim_energy, 'lowfill_energy': a.lowfill_energy,
              'view_transform': a.view_transform, 'look': a.look, 'exposure': a.exposure, 'gamma': a.gamma}
    todo = []; skip_meta = {}
    for n in names:
        d = os.path.join(out_root, n)
        if not a.overwrite and is_done(d, white_bg, meta):
            ok_m, why = meta_matches(d, params)
            if ok_m:
                continue
            skip_meta[n] = why
        todo.append(n)
    if skip_meta:
        print('RESUME-MISMATCH (will re-render):', json.dumps(skip_meta, ensure_ascii=False), flush=True)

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
        cmd += ['--hdri', a.hdri, '--hdri-rotation', str(a.hdri_rotation),
                '--view-transform', a.view_transform, '--look', a.look,
                '--exposure', str(a.exposure), '--gamma', str(a.gamma)]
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
        'params': params,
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
