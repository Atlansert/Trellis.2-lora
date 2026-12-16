"""Batch-evaluate meshy_val side-view generations with the official Demo protocol.
Replicates results_infer/ss_cond_encoder_ab_20261122/eval_sweep.py exactly per (arm, sample):
  24 proper axis rotations -> symmetric Chamfer alignment -> Blender side/top/oblique render
  -> evaluate_3d_simple.py (points=50000, seed=42, tol=0.01, repeat=2).
Sample 819 has no meshy GT .glb and is skipped from geometry/image evaluation.
"""
import sys, json, itertools, subprocess, hashlib, math
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from PIL import Image
ROOT = Path('/data/lzx/TRELLIS.2')
OUT = ROOT/'results_infer/meshy_val_dinov3_canon_ss_lora20k'
EVAL = OUT/'eval_out'; EVAL.mkdir(parents=True, exist_ok=True)
DEMO = ROOT/'三维模型质量评测Demo/评测程序'
sys.path.insert(0, str(DEMO))
import evaluate_3d_simple as ev
BLENDER = '/tmp/blender-4.5.1-linux-x64/blender'
PY = '/home/test/miniconda3/envs/trellis2/bin/python'
SAMPLES = [str(i) for i in range(811,821) if i != 819]
VIEWS = ['side','top','oblique']
def proper_rotations():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1,-1], repeat=3):
            R = np.zeros((3,3))
            for i in range(3): R[i, perm[i]] = signs[i]
            if round(np.linalg.det(R)) == 1: yield R
def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20), b''): h.update(c)
    return h.hexdigest()
def evaluate_one(arm, sample_id):
    d = EVAL/arm/sample_id; d.mkdir(parents=True, exist_ok=True)
    done = d/'results/first.json'
    if done.exists():
        try:
            s = json.loads(done.read_text())['samples'][0]
            if 'geometry' in s and 'fscore' in s['geometry']: return s
        except Exception: pass
    gen_path = OUT/arm/'sides'/f'{sample_id}_side.glb'
    ref_path = ROOT/'meshy_val'/sample_id/f'{sample_id}.glb'
    if not gen_path.exists(): raise FileNotFoundError(gen_path)
    ref = ev.load_mesh(str(ref_path))
    rb = np.asarray(ref.bounds); re = np.ptp(rb, axis=0)
    axis = int(np.argmax(re)); center = rb.mean(0).tolist(); ortho = float(max(re)*1.45)
    rp = ev.surface_points(ref, 10000, 0); tree = cKDTree(rp)
    gen = ev.load_mesh(str(gen_path))
    ge = np.ptp(np.asarray(gen.bounds), axis=0)
    gp = ev.surface_points(gen, 10000, 0)
    rows = []
    for R in proper_rotations():
        gv = gp @ R.T; erot = np.ptp(gv, axis=0)
        s = float(re[axis]/erot[axis]); t = rb.mean(0) - gv.mean(0)*s; gt = gv*s + t
        a = tree.query(gt, k=1)[0]; b = cKDTree(gt).query(rp, k=1)[0]
        rows.append((float((a.mean()+b.mean())/2), R, s, t, erot))
    rows.sort(key=lambda x:x[0])
    cd,R,s,t,erot = rows[0]
    M = np.eye(4); M[:3,:3] = s*R; M[:3,3] = t
    gen2 = gen.copy(); gen2.apply_transform(M)
    aligned = d/'aligned.glb'; aligned.write_bytes(gen2.export(file_type='glb'))
    info = {'generated':str(gen_path),'reference':str(ref_path),
            'original_extent':ge.tolist(),'rotation_R':R.astype(int).tolist(),
            'rotation_is_identity':bool(np.array_equal(R,np.eye(3))),
            'top3_cd':[round(x[0],6) for x in rows[:3]],'uniform_scale':s,
            'translation':t.tolist(),'reference_extent':re.tolist()}
    (d/'alignment.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    cfg = {'reference':str(ref_path),'generated':str(aligned),'center':center,
           'ortho_scale':ortho,'directory':str(d)}
    (d/'render_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    pr = subprocess.run([BLENDER,'-b','--python',str(DEMO/'render_views.py'),'--',str(d/'render_config.json')],
                        capture_output=True,text=True,timeout=600)
    (d/'blender.log').write_text(pr.stdout+'\n'+pr.stderr)
    assert pr.returncode==0 and 'RENDER_COMPLETE' in pr.stdout, (pr.stdout[-1000:],pr.stderr[-1000:])
    for v in VIEWS:
        for kind in ['reference','generated']:
            with Image.open(d/f'{kind}_{v}.png') as im:
                im.getchannel('A').point(lambda x:255 if x>0 else 0).save(d/f'{kind}_{v}_mask.png')
    views = [{'view_id':v,'is_input_view':None,'reference_image':f'reference_{v}.png',
              'reference_mask':f'reference_{v}_mask.png','generated_image':f'generated_{v}.png',
              'generated_mask':f'generated_{v}_mask.png'} for v in VIEWS]
    sample = {'sample_id':f'{arm}_{sample_id}_vs_gt','category':'train','input_mode':'image',
              'scenario':'demo_render','reference_mesh':str(ref_path),'generated_mesh':'aligned.glb',
              'aligned':True,'unit':'unknown','views':views}
    (d/'manifest.json').write_text(json.dumps({'samples':[sample]},ensure_ascii=False,indent=2))
    (d/'results').mkdir(exist_ok=True)
    r1 = subprocess.run([PY,str(DEMO/'evaluate_3d_simple.py'),'--manifest',str(d/'manifest.json'),
                         '--output',str(d/'results/first.json'),'--points','50000','--seed','42',
                         '--tolerance-fraction','0.01','--repeat','2'],capture_output=True,text=True,timeout=900)
    (d/'eval.log').write_text(r1.stdout+'\n'+r1.stderr)
    assert r1.returncode==0, (r1.stdout[-1000:],r1.stderr[-1000:])
    s = json.loads(done.read_text())['samples'][0]
    g = s['geometry']
    iou = [v['silhouette_iou'] for v in s['views'] if v['status']=='ok']
    psnr = [v['psnr_db'] for v in s['views'] if v['status']=='ok' and isinstance(v['psnr_db'],(int,float))]
    s['_scan'] = {'arm':arm,'sample_id':sample_id,'fscore':g['fscore'],
                  'chamfer_relative':g['chamfer_relative'],'chamfer_l1':g['chamfer_l1'],
                  'precision':g['precision'],'recall':g['recall'],
                  'iou_avg':float(np.mean(iou)) if iou else None,
                  'psnr_avg':float(np.mean(psnr)) if psnr else None,
                  'rotation_identity':bool(np.array_equal(R,np.eye(3)))}
    full = json.loads(done.read_text()); full['samples'][0]['_scan'] = s['_scan']
    done.write_text(json.dumps(full,ensure_ascii=False,indent=2))
    print(f'  [{arm}/{sample_id}] F={g["fscore"]:.4f} CRel={g["chamfer_relative"]:.5f} IoU={s["_scan"]["iou_avg"]:.4f} rot={"ID" if s["_scan"]["rotation_identity"] else "ROT"}', flush=True)
    return s
def summarize():
    arms = ['pretrained']+[f'step{s}' for s in range(2500,20001,2500)]
    rows = []
    for arm in arms:
        vals = []
        for sid in SAMPLES:
            f = EVAL/arm/sid/'results/first.json'
            if not f.exists(): continue
            try: vals.append(json.loads(f.read_text())['samples'][0]['_scan'])
            except Exception: pass
        if not vals: continue
        def avg(k):
            x = [v[k] for v in vals if v.get(k) is not None]
            return sum(x)/len(x) if x else None
        rows.append({'arm':arm,'n':len(vals),'F':avg('fscore'),'CRel':avg('chamfer_relative'),
                     'CL1':avg('chamfer_l1'),'precision':avg('precision'),'recall':avg('recall'),
                     'IoU':avg('iou_avg'),'PSNR':avg('psnr_avg')})
    (OUT/'EVAL_SUMMARY.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print('\n===== SUMMARY by F =====', flush=True)
    print('%-12s %3s %8s %10s %8s %8s %8s'%('arm','n','F','CRel','IoU','PSNR','recall'), flush=True)
    for r in rows:
        print('%-12s %3d %8.4f %10.5f %8.4f %8.2f %8.4f'%(r['arm'],r['n'],r['F'] or 0,
              r['CRel'] or 0,r['IoU'] or 0,r['PSNR'] or 0,r['recall'] or 0), flush=True)
if __name__=='__main__':
    arms = sys.argv[1:] or (['pretrained']+[f'step{s}' for s in range(2500,20001,2500)])
    for arm in arms:
        print(f'===== ARM {arm} =====', flush=True)
        for sid in SAMPLES:
            try: evaluate_one(arm, sid)
            except Exception as e: print(f'  FAIL {sid}: {e}', flush=True)
    summarize()