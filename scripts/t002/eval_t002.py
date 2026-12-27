#!/usr/bin/env python3
"""T002 validation evaluation: 60 independent val objects × seeds 42/123/2026.

Compares SS-only A/B/M 1250/2500 checkpoints against SS pretrained (explicit empty
--ss-weight "" --shape-weight ""), fixed pretrained Shape and texture adapter.
Metrics: fixed-frame Demo protocol (24 rotations, symmetric Chamfer, 3 Blender views)
against Meshy proxy GT, plus real white side-view 2D silhouette IoU and aspect ratios.
"""
import os, sys, json, subprocess, argparse, time, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image

BASE = Path('/data/lzx/TRELLIS.2')
PKG = BASE / 'infer_package'
PY = '/home/test/miniconda3/envs/trellis2/bin/python'
INFER = PKG / 'scripts/inference.py'
DEMO = BASE / '三维模型质量评测Demo/评测程序'
sys.path.insert(0, str(DEMO))
import evaluate_3d_simple as ev
BLENDER = '/tmp/blender-4.5.1-linux-x64/blender'
VIEWS = ['side', 'top', 'oblique']
SEEDS = [42, 123, 2026]
V = json.load(open(BASE/'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
VAL = sorted(V['val_ids'])
MAN = {r['no']: r for r in json.load(open(BASE/'training_data/t002_mix_conditions/manifest.json'))['records']}
EVAL = BASE/'diagnostics/t002_pairing_audit/eval'
EVAL.mkdir(parents=True, exist_ok=True)


def atomic(path, data):
    tmp = Path(str(path)+'.tmp'); tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n'); tmp.replace(path)


def rots():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1,-1], repeat=3):
            m = np.zeros((3,3))
            for i in range(3): m[i, perm[i]] = signs[i]
            if round(np.linalg.det(m)) == 1: yield m


def run_infer(arm, step, seed, gpu):
    ss = '' if arm == 'pretrained' else str(BASE/f'results/t002_ss_{arm}_2500/ckpts/denoiser_ema0.9999_step{step:07d}.pt')
    if arm != 'pretrained' and not Path(ss).is_file():
        raise FileNotFoundError(ss)
    idir = BASE/'diagnostics/t002_pairing_audit/eval_inputs'
    idir.mkdir(parents=True, exist_ok=True)
    for no in VAL:
        dst = idir/f'{no:03d}.png'
        src = BASE/MAN[no]['real_rgba']
        if not dst.exists() or dst.resolve() != src.resolve():
            if dst.exists() or dst.is_symlink(): dst.unlink()
            dst.symlink_to(src)
    odir = EVAL/'gen'/f'{arm}_s{step}'/f'seed{seed}'
    cmd = [PY, str(INFER), '--input-dir', str(idir), '--output-dir', str(odir),
           '--ss-weight', ss, '--shape-weight', '', '--seed', str(seed), '--device', 'cuda']
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; env['OMP_NUM_THREADS'] = '4'
    (EVAL/'gen'/f'{arm}_s{step}').mkdir(parents=True, exist_ok=True)
    with (EVAL/'gen'/f'{arm}_s{step}'/f'seed{seed}.infer.log').open('w') as lf:
        lf.write('CMD: '+' '.join(cmd)+'\n'); lf.flush()
        p = subprocess.run(cmd, cwd=str(BASE), env=env, stdout=lf, stderr=subprocess.STDOUT)
    mp = odir/'manifest.json'
    ok = p.returncode == 0 and mp.is_file() and all(
        any(r.get('status')=='success' and Path(r.get('glb','')).stem==f'{no:03d}' for r in json.loads(mp.read_text()).get('results',[]))
        for no in VAL)
    return odir, ok


def eval_geo(gen, ref, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rp = out_dir/'results/first.json'
    if rp.is_file():
        try:
            s = json.loads(rp.read_text())['samples'][0]
            if 'geometry' in s and len(s.get('views',[]))==3: return s
        except Exception: pass
    rm = ev.load_mesh(str(ref)); b = np.asarray(rm.bounds); ex = np.ptp(b,0); ax=int(np.argmax(ex))
    center = b.mean(0).tolist(); ortho=float(max(ex)*1.45)
    rpts = ev.surface_points(rm,10000,0); tree=cKDTree(rpts)
    gm = ev.load_mesh(str(gen)); gpts=ev.surface_points(gm,10000,0)
    cand=[]
    for m in rots():
        rp2=gpts@m.T; s=float(ex[ax]/np.ptp(rp2,0)[ax]); t=b.mean(0)-rp2.mean(0)*s
        al=rp2*s+t; a=tree.query(al,k=1)[0]; bb=cKDTree(al).query(rpts,k=1)[0]
        cand.append((float((a.mean()+bb.mean())/2),m,s,t))
    _,m,s,t=min(cand,key=lambda r:r[0]); M=np.eye(4); M[:3,:3]=s*m; M[:3,3]=t
    aligned=gm.copy(); aligned.apply_transform(M); ap=out_dir/'aligned.glb'; ap.write_bytes(aligned.export(file_type='glb'))
    cfg={'reference':str(ref),'generated':str(ap),'center':center,'ortho_scale':ortho,'directory':str(out_dir)}
    (out_dir/'render_config.json').write_text(json.dumps(cfg,indent=2))
    pr=subprocess.run([BLENDER,'-b','--python',str(DEMO/'render_views.py'),'--',str(out_dir/'render_config.json')],capture_output=True,text=True,timeout=600)
    if pr.returncode!=0 or 'RENDER_COMPLETE' not in pr.stdout: raise RuntimeError('blender render failed')
    views=[]
    for v in VIEWS:
        for k in ('reference','generated'):
            with Image.open(out_dir/f'{k}_{v}.png') as im: im.getchannel('A').point(lambda x:255 if x>0 else 0).save(out_dir/f'{k}_{v}_mask.png')
        views.append({'view_id':v,'is_input_view':None,'reference_image':f'reference_{v}.png','reference_mask':f'reference_{v}_mask.png',
                      'generated_image':f'generated_{v}.png','generated_mask':f'generated_{v}_mask.png'})
    samp={'sample_id':'t002','category':'train','input_mode':'image','scenario':'demo_render','reference_mesh':str(ref),
          'generated_mesh':'aligned.glb','aligned':True,'unit':'unknown','views':views}
    (out_dir/'manifest.json').write_text(json.dumps({'samples':[samp]},indent=2))
    rp.parent.mkdir(parents=True,exist_ok=True)
    er=subprocess.run([PY,str(DEMO/'evaluate_3d_simple.py'),'--manifest',str(out_dir/'manifest.json'),'--output',str(rp),
                       '--points','50000','--seed','42','--tolerance-fraction','0.01','--repeat','2'],capture_output=True,text=True,timeout=900)
    if er.returncode!=0 or not rp.is_file(): raise RuntimeError('evaluator failed')
    return json.loads(rp.read_text())['samples'][0]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--gpu',type=int,default=5)
    ap.add_argument('--only-full',action='store_true',help='only evaluate 2500 checkpoints on all val objects')
    args=ap.parse_args()
    arms=[('pretrained',0)]
    for a in ['A','B','M']:
        for s in [1250,2500]: arms.append((a,s))
    if args.only_full: arms=[('pretrained',0)]+[(a,2500) for a in ['A','B','M']]
    summary={'schema':'t002.eval.v1','protocol':'fixed-frame Demo protocol; unchanged','seeds':SEEDS,
             'val_count':len(VAL),'val_ids_sha256':V['val_ids_sha256'],
             'note':'GT=meshy_val_811_820 Meshy proxy; real white side view is the primary input domain; 816-820 untouched',
             'arms':{},'errors':[],'finished_at':''}
    sp=EVAL/'eval_summary.json'
    for arm,step in arms:
        key=f'{arm}_s{step}'
        rows=[]
        for seed in SEEDS:
            odir,ok=run_infer(arm,step,seed,args.gpu)
            if not ok: summary['errors'].append({'arm':key,'seed':seed,'error':'infer incomplete'}); atomic(sp,summary); continue
            for no in VAL:
                gen=odir/f'{no:03d}.glb'; ref=BASE/'training_data/meshy_train_prepared_810/_glb'/(MAN[no]['sha']+'.glb')
                try:
                    s=eval_geo(gen,ref,EVAL/'geo'/key/f'seed{seed}'/f'{no:03d}')
                    g=s['geometry']; ious=[v['silhouette_iou'] for v in s['views'] if v.get('status')=='ok']
                    rows.append({'no':no,'seed':seed,'F':float(g['fscore']),'CRel':float(g['chamfer_relative']),
                                 'IoU':float(np.mean(ious)) if ious else 0.0})
                except Exception as e:
                    summary['errors'].append({'arm':key,'seed':seed,'no':no,'error':repr(e)})
            atomic(sp,summary)
            print('DONE',key,'seed',seed,'rows',len(rows),flush=True)
        # per-object median across seeds
        med=[]
        for no in VAL:
            rs=[r for r in rows if r['no']==no]
            if rs: med.append({'no':no,'F':float(np.median([r['F'] for r in rs])),
                               'CRel':float(np.median([r['CRel'] for r in rs])),
                               'IoU':float(np.median([r['IoU'] for r in rs]))})
        summary['arms'][key]={'F':float(np.mean([r['F'] for r in rows])) if rows else None,
                              'CRel':float(np.mean([r['CRel'] for r in rows])) if rows else None,
                              'IoU':float(np.mean([r['IoU'] for r in rows])) if rows else None,
                              'per_object_median':med,'rows':rows}
        atomic(sp,summary)
    summary['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(sp,summary)
    print('EVAL DONE errors',len(summary['errors']),flush=True)

if __name__=='__main__': main()
