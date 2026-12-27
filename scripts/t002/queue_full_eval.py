#!/usr/bin/env python3
"""T002: wait for GPU5/6 idle, then run full streaming evaluation (70 obj x 3 seeds x 4 arms)."""
import subprocess, sys, time, json
from pathlib import Path
BASE=Path('/data/lzx/TRELLIS.2'); PY='/home/test/miniconda3/envs/trellis2/bin/python'
LOG=BASE/'logs/t002_full_eval_queue.log'
UUID={5:'GPU-b865f7aa-edd9-73ee-5459-c403bf566099',6:'GPU-ffcceefb-f88c-e5d7-719b-9c72c7785301'}
def log(m):
    with LOG.open('a') as f: f.write(time.strftime('%F %T')+' '+str(m)+'\n')
def state(i):
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory,gpu_uuid','--format=csv,noheader'],capture_output=True,text=True).stdout
    heavy=sum(1 for ln in apps.splitlines() if len(p:=[x.strip() for x in ln.split(',')])>=3 and p[2]==UUID[i] and int(p[1].split()[0])>2000)
    line=subprocess.run(['nvidia-smi','-i',str(i),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().split(',')
    return heavy,int(line[0].strip().split()[0]),int(line[1].strip().replace('%','').split()[0])
log('WAIT for GPU5/6 idle (heavy=0, free>120GB, util<10, 3 stable polls)')
streak={5:0,6:0}
while True:
    ok=None
    for i in (5,6):
        h,free,util=state(i)
        streak[i]=streak[i]+1 if (h==0 and free>120000 and util<10) else 0
        if streak[i]>=3: ok=i; break
    if ok: log(f'GPU{ok} ACCEPTED'); break
    time.sleep(60)
cmd=[PY,'-u',str(BASE/'scripts/t002/eval_stream.py'),'--stage','full','--workers','8']
log('EVAL START '+' '.join(cmd))
with LOG.open('a') as f:
    p=subprocess.run(cmd,cwd=str(BASE),stdout=f,stderr=subprocess.STDOUT)
log(f'EVAL DONE rc={p.returncode}')
