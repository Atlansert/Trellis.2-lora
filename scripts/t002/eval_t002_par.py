#!/usr/bin/env python3
"""T002 parallel evaluation: 4 concurrent inference workers across GPU5/6, fixed-frame Demo protocol.

Stage 1: small subset (12 val objects, 1 seed 42) for all 4 arms (pretrained / A / B / M at 2500).
Stage 2: full 70-object val set x 3 seeds (42/123/2026) for pretrained + selected candidate arms.
"""
import os, sys, json, subprocess, argparse, time, hashlib, itertools, threading
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE=Path('/data/lzx/TRELLIS.2'); PKG=BASE/'infer_package'
PY='/home/test/miniconda3/envs/trellis2/bin/python'
INFER=PKG/'scripts/inference.py'
DEMO=BASE/'三维模型质量评测Demo/评测程序'
sys.path.insert(0,str(DEMO)); import evaluate_3d_simple as ev
BLENDER='/tmp/blender-4.5.1-linux-x64/blender'
VIEWS=['side','top','oblique']; SEEDS=[42,123,2026]
V=json.load(open(BASE/'diagnostics/t002_pairing_audit/validation_split_grouped.json'))
VAL=sorted(V['val_ids'])
MAN={r['no']:r for r in json.load(open(BASE/'training_data/t002_mix_conditions/manifest.json'))['records']}
EVAL=BASE/'diagnostics/t002_pairing_audit/eval_par'
EVAL.mkdir(parents=True,exist_ok=True)
IDIR=BASE/'diagnostics/t002_pairing_audit/eval_inputs'
IDIR.mkdir(parents=True,exist_ok=True)
for no in VAL:
    dst=IDIR/f'{no:03d}.png'; src=BASE/MAN[no]['real_rgba']
    if not dst.exists() or dst.resolve()!=src.resolve():
        if dst.exists() or dst.is_symlink(): dst.unlink()
        dst.symlink_to(src)
ARMS={'pretrained':''}
for a in 'ABM': ARMS[a]=str(BASE/f'results/t002_ss_{a}_2500/ckpts/denoiser_ema0.9999_step0002500.pt')
SUBSET=sorted(json.load(open(BASE/'diagnostics/t002_pairing_audit/validation_split.json'))['val_ids'])[:12]
STATUS=EVAL/'status.json'
lock=threading.Lock()
def atomic(p,d):
    t=Path(str(p)+'.tmp'); t.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n'); t.replace(p)
def rots():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1,-1],repeat=3):
            m=np.zeros((3,3))
            for i in range(3): m[i,perm[i]]=signs[i]
            if round(np.linalg.det(m))==1: yield m
def infer_job(job):
    arm,seed,nos,gpu=job
    odir=EVAL/'gen'/arm/f'seed{seed}'
    cmd=[PY,str(INFER),'--input-dir',str(IDIR),'--output-dir',str(odir),'--ss-weight',ARMS[arm],
         '--shape-weight','','--seed',str(seed),'--device','cuda']
    env=dict(os.environ); env['CUDA_VISIBLE_DEVICES']=str(gpu)
    env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; env['OMP_NUM_THREADS']='4'
    lf=EVAL/'gen'/arm/f'seed{seed}.infer.log'; lf.parent.mkdir(parents=True,exist_ok=True)
    with lf.open('a') as f:
        f.write(f'\n=== {time.strftime("%F %T")} gpu={gpu} ===\nCMD: '+' '.join(cmd)+'\n'); f.flush()
        p=subprocess.run(cmd,cwd=str(BASE),env=env,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode!=0: return (arm,seed,'infer_failed',p.returncode)
    mp=odir/'manifest.json'
    if not mp.is_file(): return (arm,seed,'no_manifest',0)
    rows=json.loads(mp.read_text()).get('results',[])
    good={Path(r.get('glb','')).stem for r in rows if r.get('status')=='success'}
    miss=[f'{n:03d}' for n in nos if f'{n:03d}' not in good]
    return (arm,seed, 'ok' if not miss else 'incomplete:'+','.join(miss[:5]),0)
def eval_geo(gen,ref,out_dir):
    out_dir.mkdir(parents=True,exist_ok=True); rp=out_dir/'results/first.json'
    if rp.is_file():
        try:
            s=json.loads(rp.read_text())['samples'][0]
            if 'geometry' in s and len(s.get('views',[]))==3: return s
        except Exception: pass
    rm=ev.load_mesh(str(ref)); b=np.asarray(rm.bounds); ex=np.ptp(b,0); ax=int(np.argmax(ex))
    center=b.mean(0).tolist(); ortho=float(max(ex)*1.45)
    rpts=ev.surface_points(rm,10000,0); tree=cKDTree(rpts)
    gm=ev.load_mesh(str(gen)); gpts=ev.surface_points(gm,10000,0)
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
    if pr.returncode!=0 or 'RENDER_COMPLETE' not in pr.stdout: raise RuntimeError('blender failed')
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
def run_stage(stage, arms, nos, seeds, workers=4):
    jobs=[]
    for arm in arms:
        for seed in seeds: jobs.append((arm,seed,nos))
    st={'stage':stage,'started_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'arms':arms,'seeds':seeds,'objects':len(nos),'jobs':len(jobs),'done':0,'status':'running','failures':[]}
    atomic(STATUS,st)
    # Inference is done separately by eval_t002_resume.py (per-object, skip-if-exists).
    # Here we only verify all GLBs exist and evaluate geometry.
    for a in arms:
        for s in seeds:
            odir=EVAL/'gen'/a/f'seed{s}'
            missing=[n for n in nos if not (odir/f'{n:03d}.glb').is_file() or (odir/f'{n:03d}.glb').stat().st_size<1_000_000]
            if missing:
                st['failures'].append({'arm':a,'seed':s,'missing':missing[:10],'count':len(missing)})
    st['done']=len(jobs)
    atomic(STATUS,st)
    # geometry eval (parallel 6)
    rows=[]; errs=[]
    ejobs=[(a,s,n) for a in arms for s in seeds for n in nos]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs={pool.submit(eval_geo, EVAL/'gen'/a/f'seed{s}'/f'{n:03d}.glb',
                          BASE/'training_data/meshy_train_prepared_810/_glb'/(MAN[n]['sha']+'.glb'), EVAL/'geo'/a/f'seed{s}'/f'{n:03d}'):(a,s,n) for a,s,n in ejobs}
        for f in as_completed(futs):
            a,s,n=futs[f]
            try:
                v=f.result(); g=v['geometry']; ious=[x['silhouette_iou'] for x in v['views'] if x.get('status')=='ok']
                rows.append({'arm':a,'seed':s,'no':n,'F':float(g['fscore']),'CRel':float(g['chamfer_relative']),'IoU':float(np.mean(ious)) if ious else 0.0})
            except Exception as e: errs.append({'arm':a,'seed':s,'no':n,'error':repr(e)})
    summary={'stage':stage,'arms':arms,'seeds':seeds,'val_count':len(nos),
             'val_ids_sha256':V['val_ids_sha256'],'errors':errs,'rows':rows,'finished_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    # per-object median across seeds + paired deltas vs pretrained
    for arm in arms:
        med=[]
        for n in nos:
            rs=[r for r in rows if r['arm']==arm and r['no']==n]
            if rs: med.append({'no':n,'F':float(np.median([r['F'] for r in rs])),'CRel':float(np.median([r['CRel'] for r in rs])),'IoU':float(np.median([r['IoU'] for r in rs]))})
        summary.setdefault('per_arm',{})[arm]={'mean_F':float(np.mean([r['F'] for r in rows if r['arm']==arm])) if rows else None,
                                              'mean_CRel':float(np.mean([r['CRel'] for r in rows if r['arm']==arm])) if rows else None,
                                              'mean_IoU':float(np.mean([r['IoU'] for r in rows if r['arm']==arm])) if rows else None,
                                              'per_object_median':med}
    if 'pretrained' in summary['per_arm']:
        base={r['no']:r['F'] for r in summary['per_arm']['pretrained']['per_object_median']}
        for arm in arms:
            if arm=='pretrained': continue
            deltas=[r['F']-base[r['no']] for r in summary['per_arm'][arm]['per_object_median'] if r['no'] in base]
            if deltas:
                summary['per_arm'][arm]['delta_vs_pretrained']={'median':float(np.median(deltas)),'mean':float(np.mean(deltas)),
                    'improved_frac':float(np.mean([d>0 for d in deltas])),'max_regression':float(np.min(deltas)),'n':len(deltas)}
    p=EVAL/f'summary_{stage}.json'; p.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    st['status']='complete'; st['finished_at']=summary['finished_at']; atomic(STATUS,st)
    print('STAGE DONE',stage,'errors',len(errs),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['small','full'],default='small'); ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if a.stage=='small': run_stage('small',list(ARMS),SUBSET,[42],a.workers)
    else: run_stage('full',list(ARMS),VAL,SEEDS,a.workers)
