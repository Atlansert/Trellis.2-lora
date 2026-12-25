"""轻量离线评测。输入模型必须事先处于同一尺度/坐标系；本脚本不自动配准。
安装: python -m pip install numpy scipy trimesh pillow
运行: python evaluate_3d_simple.py --manifest manifest.json --output results.json
manifest格式示例见随附Word。输入路径相对manifest所在目录。
输出只报告实测指标，不自动作合格判定；不包含渲染、生成运行或CFD。
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree


def load_mesh(path):
    mesh = trimesh.load(path, force='scene', process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry()  # 保留场景节点变换与实例
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError('模型没有可评价三角面')
    if not np.isfinite(mesh.vertices).all():
        raise ValueError('模型含非有限坐标')
    return mesh


def surface_points(mesh, count, seed):
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                  triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    total = area.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('模型无有效表面积')
    rng = np.random.default_rng(seed)
    chosen = triangles[rng.choice(len(triangles), count, p=area/total)]
    u = np.sqrt(rng.random(count))[:, None]
    v = rng.random(count)[:, None]
    return (1-u)*chosen[:, 0] + u*(1-v)*chosen[:, 1] + u*v*chosen[:, 2]


def distances(reference, generated):
    g_to_r = cKDTree(reference).query(generated, k=1)[0]
    r_to_g = cKDTree(generated).query(reference, k=1)[0]
    return g_to_r, r_to_g


def geometric_scores(ref, gen, scale, tolerance):
    a, b = distances(ref, gen)
    precision, recall = float(np.mean(a <= tolerance)), float(np.mean(b <= tolerance))
    fscore = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    cd = float((a.mean()+b.mean())/2)
    return {'chamfer_l1': cd, 'chamfer_relative': cd/scale,
            'tolerance': tolerance, 'precision': precision, 'recall': recall,
            'fscore': fscore, 'p95_g_to_r': float(np.percentile(a, 95)),
            'p95_r_to_g': float(np.percentile(b, 95))}


def image_scores(base, view):
    paths = [base/view[k] for k in ['reference_image', 'generated_image',
                                  'reference_mask', 'generated_mask']]
    with Image.open(paths[0]) as im: ref = np.asarray(im.convert('RGB'), dtype=float)/255
    with Image.open(paths[1]) as im: gen = np.asarray(im.convert('RGB'), dtype=float)/255
    with Image.open(paths[2]) as im: rm = np.asarray(im.convert('L')) > 127
    with Image.open(paths[3]) as im: gm = np.asarray(im.convert('L')) > 127
    if ref.shape != gen.shape or rm.shape != ref.shape[:2] or gm.shape != rm.shape:
        raise ValueError('两图片和两掩膜尺寸必须一致，不自动缩放')
    union = rm | gm
    if not union.any():
        raise ValueError('两图片前景都为空')
    # 两模型前景外统一为黑背景，不让原图背景颜色影响比较。
    ref = np.where(rm[..., None], ref, 0)
    gen = np.where(gm[..., None], gen, 0)
    mse = float(np.mean((ref[union]-gen[union])**2))
    return {'silhouette_iou': float((rm & gm).sum()/union.sum()),
            'mse_foreground_union': mse,
            'psnr_db': 'inf' if mse == 0 else 10*math.log10(1/mse)}


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): digest.update(chunk)
    return digest.hexdigest()


def evaluate(base, sample, count, seed, fraction):
    result = {'sample_id': sample['sample_id'], 'category': sample.get('category', ''),
              'input_mode': sample.get('input_mode', ''), 'scenario': sample.get('scenario', ''),
              'unit': sample.get('unit', 'unknown'), 'geometry_status': 'not_evaluated',
              'views': [], 'errors': []}
    try:
        if sample.get('aligned') is not True:
            raise ValueError('需确认两模型已同尺度、同坐标，再将aligned设置true')
        paths = [base/sample[k] for k in ['reference_mesh', 'generated_mesh']]
        ref, gen = [load_mesh(x) for x in paths]
        result['mesh_sha256'] = [checksum(x) for x in paths]
        rp, gp = [surface_points(x, count, seed) for x in [ref, gen]]
        rext, gext = np.ptp(ref.bounds, axis=0), np.ptp(gen.bounds, axis=0)
        diagonal = float(np.linalg.norm(rext))
        if diagonal <= 0: raise ValueError('参考包围盒尺寸无效')
        scale = diagonal
        axes = sample.get('rail_axes')  # 依次为纵向、横向、竖向的坐标轴编号
        if axes is not None:
            if sorted(axes) != [0, 1, 2]: raise ValueError('rail_axes必须是0、1、2的排列')
            l, w, h = axes
            if np.any(rext[axes] <= 0) or gext[w] <= 0:
                raise ValueError('长宽高或生成宽度无效')
            scale = float(rext[w])
            result['rail_dimensions'] = {
                'reference_lwh': rext[axes].tolist(), 'generated_lwh': gext[axes].tolist(),
                'relative_lwh_error': (np.abs(gext[axes]-rext[axes])/rext[axes]).tolist(),
                'length_width_ratio_error': float(abs(gext[l]/gext[w]-rext[l]/rext[w])/(rext[l]/rext[w])),
                'height_width_ratio_error': float(abs(gext[h]/gext[w]-rext[h]/rext[w])/(rext[h]/rext[w]))}
        tolerance = fraction*scale
        result['geometry'] = geometric_scores(rp, gp, diagonal, tolerance)
        result['tolerance_basis'] = 'reference_width' if axes is not None else 'reference_diagonal'
        result['geometry_status'] = 'ok'
        if 'head_bounds' in sample:
            bounds = np.asarray(sample['head_bounds'], dtype=float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
                raise ValueError('head_bounds必须为参考坐标系下有效的[min_xyz,max_xyz]')
            subsets = [pts[np.all((pts >= bounds[0]) & (pts <= bounds[1]), axis=1)] for pts in [rp, gp]]
            result['head_point_counts'] = [len(x) for x in subsets]
            if min(result['head_point_counts']) < 100:
                result['head_status'] = 'insufficient_points'
                result['errors'].append('车头区域点数少于100；检查缺失并增加采样，不填零')
            else:
                result['head_geometry'] = geometric_scores(*subsets, diagonal, tolerance)
                result['head_status'] = 'ok'
    except Exception as exc:
        if result['geometry_status'] != 'ok': result['geometry_status'] = 'error'
        result['errors'].append(str(exc))
    for view in sample.get('views', []):
        row = {'view_id': view['view_id'], 'is_input_view': view.get('is_input_view'), 'status': 'ok'}
        try:
            row.update(image_scores(base, view))
            row['file_sha256'] = {k: checksum(base/view[k]) for k in ['reference_image', 'generated_image', 'reference_mask', 'generated_mask']}
        except Exception as exc:
            row.update(status='error', error=str(exc))
        result['views'].append(row)
    return result


def complete(row):
    return (row['geometry_status'] == 'ok' and bool(row['views'])
            and all(v['status'] == 'ok' for v in row['views']))


def core_equal(a, b, atol, rtol):
    if not complete(a) or not complete(b): return False
    if a.get('mesh_sha256') != b.get('mesh_sha256'): return False
    for key in ['chamfer_l1', 'fscore']:
        x, y = a['geometry'][key], b['geometry'][key]
        if abs(x-y) > atol+rtol*abs(x): return False
    bv = {v['view_id']: v for v in b['views']}
    if {v['view_id'] for v in a['views']} != set(bv): return False
    for av in a['views']:
        other = bv[av['view_id']]
        if av.get('file_sha256') != other.get('file_sha256'): return False
        for key in ['silhouette_iou', 'psnr_db']:
            x, y = av[key], other[key]
            if x == 'inf' or y == 'inf':
                if x != y: return False
            elif abs(x-y) > atol+rtol*abs(x): return False
    return True


def consistency(first, others, atol, rtol):
    flags = []
    for row in first:
        ok = True
        for run in others:
            lookup = {x['sample_id']: x for x in run}
            if row['sample_id'] not in lookup or not core_equal(row, lookup[row['sample_id']], atol, rtol):
                ok = False; break
        flags.append({'sample_id': row['sample_id'], 'reproduced': ok})
    count = sum(x['reproduced'] for x in flags)
    rate = count/len(flags) if flags else None
    return {'total_samples': len(flags), 'reproduced_samples': count, 'rate': rate,
            'meets_90_percent': rate >= .9 if rate is not None else None,
            'absolute_tolerance': atol, 'relative_tolerance': rtol, 'per_sample': flags}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--points', type=int, default=50000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tolerance-fraction', type=float, default=.01)
    parser.add_argument('--repeat', type=int, default=1, help='同进程评测轮数，默认1，建议2')
    parser.add_argument('--compare-to', type=Path, help='与独立启动程序产生的首轮JSON比较')
    parser.add_argument('--repro-atol', type=float, default=1e-6)
    parser.add_argument('--repro-rtol', type=float, default=1e-5)
    args = parser.parse_args()
    if args.points < 100 or not 0 < args.tolerance_fraction < 1:
        parser.error('points至少100，tolerance-fraction在0与1之间')
    if args.repeat < 1 or args.repro_atol < 0 or args.repro_rtol < 0:
        parser.error('repeat至少1，重复计算容差不得为负')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    samples = manifest['samples']
    ids = [s['sample_id'] for s in samples]
    if len(set(ids)) != len(ids): parser.error('sample_id不能重复')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = [evaluate(args.manifest.parent, s, args.points, args.seed, args.tolerance_fraction) for s in samples]
    payload = {'settings': {'points': args.points, 'seed': args.seed, 'tolerance_fraction': args.tolerance_fraction,
                            'chamfer_definition': 'mean_of_two_mean_unsquared_euclidean_distances',
                            'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'scipy', 'trimesh', 'pillow']}},
               'counts': {'total_samples': len(samples), 'geometry_ok': sum(x['geometry_status']=='ok' for x in results),
                          'total_views': sum(len(x['views']) for x in results),
                          'image_ok': sum(v['status']=='ok' for x in results for v in x['views'])},
               'samples': results}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    fields = ['sample_id', 'category', 'input_mode', 'scenario', 'unit', 'geometry_status', 'chamfer_l1', 'chamfer_relative', 'tolerance', 'precision', 'recall', 'fscore', 'p95_g_to_r', 'p95_r_to_g', 'errors']
    with args.output.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in results:
            flat = {k: row.get(k, '') for k in fields}
            flat.update(row.get('geometry', {})); flat['errors'] = '; '.join(row['errors']); writer.writerow(flat)
    elapsed = time.perf_counter()-started
    n_complete = sum(complete(x) for x in results)
    speed = n_complete*3600/elapsed if elapsed > 0 else None
    payload['performance'] = {'elapsed_seconds': elapsed, 'complete_models': n_complete,
                              'models_per_hour': speed, 'meets_300_models_per_hour': speed >= 300 if speed is not None else None,
                              'timing_scope': 'first_run_file_read_sampling_core_metrics_hashing_and_initial_JSON_CSV_write',
                              'excluded': ['model_generation', 'alignment', 'pre_rendering', 'repeat_runs', 'final_summary_write'],
                              'platform': platform.platform(), 'cpu': platform.processor(),
                              'parallel_workers': 1, 'views_per_sample': {x['sample_id']: len(x['views']) for x in results}}
    if args.repeat > 1:
        repeats = [[evaluate(args.manifest.parent, s, args.points, args.seed, args.tolerance_fraction) for s in samples]
                   for _ in range(args.repeat-1)]
        payload['same_process_reproducibility'] = consistency(results, repeats, args.repro_atol, args.repro_rtol)
        payload['same_process_reproducibility']['runs'] = args.repeat
    if args.compare_to:
        old = json.loads(args.compare_to.read_text(encoding='utf-8'))
        if old.get('settings') != payload['settings'] or {x['sample_id'] for x in old['samples']} != set(ids):
            payload['independent_run_reproducibility'] = {'status': 'incompatible_settings_or_samples'}
        else:
            payload['independent_run_reproducibility'] = consistency(old['samples'], [results], args.repro_atol, args.repro_rtol)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'已输出 {args.output} 及同名CSV；失败与未测记录保留在JSON中。')


if __name__ == '__main__': main()
