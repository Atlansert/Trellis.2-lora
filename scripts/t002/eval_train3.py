#!/usr/bin/env python3
"""Evaluate 3 randomly chosen training-set objects: pretrained / A / B / M @2500, 3 seeds, RGB input."""
import os, sys, json, subprocess, time, itertools, argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
BASE=Path('/data/lzx/TRELLIS.2'); PKG=BASE/'infer_package'
PY='/home/test/miniconda3/envs/trellis2/bin/python'
INFER=PKG/'scripts/inference.py'
DEMO=BASE/'三维模型质量评测Demo/评测程序'
sys.path.insert(0,str(DEMO)); import evaluate_3d_simple as ev
BLENDER='/tmp/blender-4.5.1-linux-x64/blender'
VIEWS=['side','top','oblique']; SEEDS=[42,123,2026]
PICK=json.load(open(BASE/'diagnostics/t002_pairing_audit/train3_pick.json'))['picked']
MAN={r['no']:r for r in json.load(open(BASE/'training_data/t002_mix_conditions/manifest.json'))['records']}
OUT=BASE/'diagnostics/t002_pairing_audit/eval_train3'; OUT.mkdir(parents=True,exist_ok=True)
IDIR=BASE/'diagnostics/t002_pairing_audit/eval_inputs_rgb'
def weights(arm,step):
    return '' if arm=='pretrained' else str(BASE/f'results/t002_ss_{arm}_2500/ckpts/denoiser_ema0.9999_step{step:07d}.pt')
def rots():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1,-1],repeat=3):
            m=np.zeros((3,3))
            for i in range(3): m[i,perm[i]]=signs[i]
            if round(np.linalg.det(m))==1: yield m
def norm_mask(im, thr=245, size=256):
    if isinstance(im,(str,Path)): im=Image.open(im)
    a=np.array(im.convert('RGBA'))
    m=(a[...,3]>204) if (a[...,3].max()>0 and a[...,3].min()<255) else (a[...,:3].min(2)<thr)
    ys,xs=np.nonzero(m)
    if len(xs)==0: return None
    x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
    cx,cy=(x0+x1)/2.,(y0+y1)/2.; side=int(np.ceil(max(x1-x0+1,y1-y0+1)*1.05))
    sy0=int(round(cy-side/2)); sx0=int(round(cx-side/2)); h,w=m.shape
    out=np.zeros((side,side),bool)
    a0,a1=max(0,sy0),min(h,sy0+side); b0,b1=max(0,sx0),min(w,sx0+side)
    out[a0-sy0:a1-sy0,b0-sx0:b1-sx0]=m[a0:a1,b0:b1]
    return np.array(Image.fromarray((out*255).astype(np.uint8)).resize((size,size)))>127
def iou(a,b):
    if a is None or b is None: return 0.0
    return float((a&b).sum()/max(1,(a|b).sum()))
def job(arm,step,seed,no,gpu):
    d=OUT/'gen'/arm/f's{step}'/f'seed{seed}'/f'{no:03d}'; d.mkdir(parents=True,exist_ok=True)
    glbs=[g for g in sorted(d.glob('*.glb')) if g.stat().st_size>1_000_000]
    glb=glbs[0] if glbs else d/f'{no:03d}.glb'
    rp=d/'geo'/'results'/'first.json'; rowp=d/'row.json'
    if rowp.is_file():
        try: return json.loads(rowp.read_text())
        except Exception: pass
    if not (glb.is_file() and glb.stat().st_size>1_000_000):
        inp=IDIR/f'{no:03d}.png'
        cmd=[PY,str(INFER),'--image',str(inp),'--output-dir',str(d),'--ss-weight',weights(arm,step),
             '--shape-weight','','--seed',str(seed),'--device','cuda']
        env=dict(os.environ); env['CUDA_VISIBLE_DEVICES']=str(gpu)
        env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; env['OMP_NUM_THREADS']='4'
        lf=d/'infer.log'
        with lf.open('w') as f:
            f.write('CMD: '+' '.join(cmd)+'\n'); f.flush()
            p=subprocess.run(cmd,cwd=str(BASE),env=env,stdout=f,stderr=subprocess.STDOUT)
        glbs=[g for g in sorted(d.glob('*.glb')) if g.stat().st_size>1_000_000]
        glb=glbs[0] if glbs else d/f'{no:03d}.glb'
        if p.returncode!=0 or not glb.is_file():
            return {'arm':arm,'step':step,'seed':seed,'no':no,'error':f'infer_fail({p.returncode})'}
    ref=BASE/'training_data/meshy_train_prepared_810/_glb'/(MAN[no]['sha']+'.glb')
    gd=d/'geo'; gd.mkdir(parents=True,exist_ok=True)
    try:
        if not rp.is_file():
            rm=ev.load_mesh(str(ref)); b=np.asarray(rm.bounds); ex=np.ptp(b,0); ax=int(np.argmax(ex))
            center=b.mean(0).tolist(); ortho=float(max(ex)*1.45)
            rpts=ev.surface_points(rm,10000,0); tree=cKDTree(rpts)
            gm=ev.load_mesh(str(glb)); gpts=ev.surface_points(gm,10000,0)
            gb=np.asarray(gm.bounds); gex=np.ptp(gb,0)
            cand=[]
            for m in rots():
                rp2=gpts@m.T; s=float(ex[ax]/np.ptp(rp2,0)[ax]); t=b.mean(0)-rp2.mean(0)*s
                al=rp2*s+t; a=tree.query(al,k=1)[0]; bb=cKDTree(al).query(rpts,k=1)[0]
                cand.append((float((a.mean()+bb.mean())/2),m,s,t))
            _,m,s,t=min(cand,key=lambda r:r[0]); M=np.eye(4); M[:3,:3]=s*m; M[:3,3]=t
            aligned=gm.copy(); aligned.apply_transform(M); ap=gd/'aligned.glb'; ap.write_bytes(aligned.export(file_type='glb'))
            cfg={'reference':str(ref),'generated':str(ap),'center':center,'ortho_scale':ortho,'directory':str(gd)}
            (gd/'render_config.json').write_text(json.dumps(cfg,indent=2))
            pr=subprocess.run([BLENDER,'-b','--python',str(DEMO/'render_views.py'),'--',str(gd/'render_config.json')],capture_output=True,text=True,timeout=600)
            if pr.returncode!=0 or 'RENDER_COMPLETE' not in pr.stdout: raise RuntimeError('blender failed')
            views=[]
            for v in VIEWS:
                for k in ('reference','generated'):
                    with Image.open(gd/f'{k}_{v}.png') as im: im.getchannel('A').point(lambda x:255 if x>0 else 0).save(gd/f'{k}_{v}_mask.png')
                views.append({'view_id':v,'is_input_view':None,'reference_image':f'reference_{v}.png','reference_mask':f'reference_{v}_mask.png',
                              'generated_image':f'generated_{v}.png','generated_mask':f'generated_{v}_mask.png'})
            samp={'sample_id':'t002_train3','category':'train','input_mode':'image','scenario':'demo_render','reference_mesh':str(ref),
                  'generated_mesh':'aligned.glb','aligned':True,'unit':'unknown','views':views}
            (gd/'manifest.json').write_text(json.dumps({'samples':[samp]},indent=2))
            rp.parent.mkdir(parents=True,exist_ok=True)
            er=subprocess.run([PY,str(DEMO/'evaluate_3d_simple.py'),'--manifest',str(gd/'manifest.json'),'--output',str(rp),
                               '--points','50000','--seed','42','--tolerance-fraction','0.01','--repeat','2'],capture_output=True,text=True,timeout=900)
            if er.returncode!=0 or not rp.is_file(): raise RuntimeError('evaluator failed')
        s=json.loads(rp.read_text())['samples'][0]; g=s['geometry']
        ious=[v['silhouette_iou'] for v in s['views'] if v.get('status')=='ok']
        gen_side=norm_mask(gd/'generated_side.png'); inp=norm_mask(BASE/MAN[no]['side_path'])
        row={'arm':arm,'step':step,'seed':seed,'no':no,'input_mode':'rgb','F':float(g['fscore']),
             'CRel':float(g['chamfer_relative']),'IoU':float(np.mean(ious)) if ious else 0.0,
             'input_sil_iou':iou(gen_side,inp),'flipped_iou':iou(gen_side,np.fliplr(inp)),
             'aspect_gen':float(gex.max()/max(1e-6,gex.min())),'aspect_ref':float(ex.max()/max(1e-6,ex.min()))}
    except Exception as e:
        row={'arm':arm,'step':step,'seed':seed,'no':no,'error':repr(e)}
    rowp.write_text(json.dumps(row,ensure_ascii=False)+'\n')
    return row
def main():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    ap=argparse.ArgumentParser(); ap.add_argument('--gpu',type=int,default=5); ap.add_argument('--gpus',type=str,default='5,6'); ap.add_argument('--workers',type=int,default=4); a=ap.parse_args()
    gpus=[int(x) for x in a.gpus.split(',') if x.strip()]
    arms=[('pretrained',0),('A',2500),('B',2500),('M',2500)]
    jobs=[(arm,step,seed,no,gpus[i%len(gpus)]) for i,(arm,step,seed,no) in enumerate(
        [(arm,step,seed,no) for arm,step in arms for seed in SEEDS for no in PICK])]
    rows=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs={pool.submit(job,*j):j for j in jobs}
        for f in as_completed(futs):
            r=f.result(); rows.append(r)
            print('DONE',r.get('arm'),r.get('seed'),r.get('no'),r.get('F','ERR'),flush=True)
    out={'schema':'t002.eval_train3.v1','picked':PICK,'seeds':SEEDS,'input_mode':'rgb',
         'protocol':'fixed-frame Demo protocol; GT=training_data/meshy_train_prepared_810/_glb/<sha>.glb (Meshy proxy)',
         'rows':rows,'finished_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (OUT/'summary_train3.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('ALL DONE',len(rows),flush=True)
if __name__=='__main__': main()
