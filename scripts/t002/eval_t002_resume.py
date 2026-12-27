#!/usr/bin/env python3
"""T002 resumable parallel eval: per-object inference with skip-if-exists, 8 workers across GPU5/6."""
import os, sys, json, subprocess, time, threading, itertools
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0,'/data/lzx/TRELLIS.2/scripts/t002')
import eval_t002_par as P

BASE=P.BASE; EVAL=P.EVAL; IDIR=P.IDIR; ARMS=P.ARMS; VAL=P.VAL; SEEDS=P.SEEDS
# Small subset = first 12 grouped val IDs (fixed), then full 70
SMALL=VAL[:12]
STATUS=EVAL/'status_resume.json'
def atomic(d): P.atomic(STATUS,d)
def infer_one(job):
    arm,seed,no,gpu=job
    odir=EVAL/'gen'/arm/f'seed{seed}'
    glb=odir/f'{no:03d}.glb'
    mp=odir/'manifest.json'
    if glb.is_file() and glb.stat().st_size>1000000:
        return (arm,seed,no,'cached')
    odir.mkdir(parents=True,exist_ok=True)
    idir=odir/'_in'; idir.mkdir(exist_ok=True)
    dst=idir/f'{no:03d}.png'; src=IDIR/f'{no:03d}.png'
    if not dst.exists() or dst.resolve()!=src.resolve():
        if dst.exists() or dst.is_symlink(): dst.unlink()
        dst.symlink_to(src)
    cmd=[P.PY,str(P.INFER),'--image',str(dst),'--output-dir',str(odir),'--ss-weight',ARMS[arm],
         '--shape-weight','','--seed',str(seed),'--device','cuda']
    env=dict(os.environ); env['CUDA_VISIBLE_DEVICES']=str(gpu)
    env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'; env['OMP_NUM_THREADS']='4'
    lf=odir/f'{no:03d}.infer.log'
    with lf.open('a') as f:
        f.write(f'=== {time.strftime("%F %T")} gpu={gpu} ===\nCMD: '+' '.join(cmd)+'\n'); f.flush()
        p=subprocess.run(cmd,cwd=str(BASE),env=env,stdout=f,stderr=subprocess.STDOUT)
    ok=p.returncode==0 and glb.is_file() and glb.stat().st_size>1000000
    return (arm,seed,no,'ok' if ok else f'FAIL({p.returncode})')
def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['small','full'],default='small')
    ap.add_argument('--workers',type=int,default=8); ap.add_argument('--arm',default=None)
    a=ap.parse_args()
    nos=SMALL if a.stage=='small' else VAL
    arms=[a.arm] if a.arm else list(ARMS)
    seeds=[42] if a.stage=='small' else SEEDS
    jobs=[(arm,seed,no) for arm in arms for seed in seeds for no in nos]
    st={'stage':a.stage,'started_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'arms':arms,'seeds':seeds,'objects':len(nos),'total':len(jobs),'done':0,'cached':0,'failures':[],'status':'running'}
    atomic(st)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs={pool.submit(infer_one,(arm,seed,no,[5,6][i%2])):(arm,seed,no) for i,(arm,seed,no) in enumerate(jobs)}
        for f in as_completed(futs):
            arm,seed,no,msg=f.result()
            with P.lock:
                st['done']+=1
                if msg=='cached': st['cached']+=1
                elif msg!='ok': st['failures'].append({'arm':arm,'seed':seed,'no':no,'msg':msg})
                atomic(st)
            if st['done']%20==0 or msg.startswith('FAIL'):
                print('INFER',arm,seed,no,msg,st['done'],'/',st['total'],flush=True)
    st['status']='complete'; st['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()); atomic(st)
    print('INFER STAGE DONE failures',len(st['failures']),flush=True)
    if a.stage=='full': P.run_stage('full_eval',arms,nos,seeds,workers=6)
if __name__=='__main__': main()
