#!/usr/bin/env python3
"""T002: wait until at least one of GPU5/6 is idle, then run full streaming eval ONLY on free GPUs.

- Uses deployment primary input: original white-side RGB -> BiRefNet at inference (--input-mode rgb).
- Passes the actual free GPU list to eval_stream.py (never dispatches to busy GPUs).
- 70 grouped-val objects x 3 seeds x 4 arms (pretrained, A, B, M @2500) = 840 jobs.
"""
import subprocess, sys, time
from pathlib import Path
BASE=Path('/data/lzx/TRELLIS.2'); PY='/home/test/miniconda3/envs/trellis2/bin/python'
LOG=BASE/'logs/t002_full_eval_queue.log'
UUID={5:'GPU-b865f7aa-edd9-73ee-5459-c403bf566099',6:'GPU-ffcceefb-f88c-e5d7-719b-9c72c7785301'}
CANDIDATES=[5,6]
def log(m):
    with LOG.open('a') as f: f.write(time.strftime('%F %T')+' '+str(m)+'\n')
    print(m,flush=True)
def state(i):
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory,gpu_uuid','--format=csv,noheader'],capture_output=True,text=True).stdout
    heavy=sum(1 for ln in apps.splitlines() if len(p:=[x.strip() for x in ln.split(',')])>=3 and p[2]==UUID[i] and int(p[1].split()[0])>2000)
    line=subprocess.run(['nvidia-smi','-i',str(i),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip().split(',')
    return heavy,int(line[0].strip().split()[0]),int(line[1].strip().replace('%','').split()[0])
log('WAIT for any of GPU5/6 idle (heavy=0, free>120GB, util<10, 3 stable polls)')
streak={i:0 for i in CANDIDATES}
while True:
    free=[]
    for i in CANDIDATES:
        h,fr,util=state(i)
        streak[i]=streak[i]+1 if (h==0 and fr>120000 and util<10) else 0
        if streak[i]>=3: free.append(i)
    if free:
        log(f'ACCEPTED free GPUs={free}'); break
    time.sleep(60)
cmd=[PY,'-u',str(BASE/'scripts/t002/eval_stream.py'),'--stage','full','--workers',str(4*len(free)),
     '--gpus',','.join(map(str,free)),'--input-mode','rgb']
log('EVAL START '+' '.join(cmd))
with LOG.open('a') as f:
    p=subprocess.run(cmd,cwd=str(BASE),stdout=f,stderr=subprocess.STDOUT)
log(f'EVAL DONE rc={p.returncode}')
