#!/usr/bin/env python3
"""T003: wait for an actually-idle GPU among 5/6, then run SS-only diagnostics (bounded 514 runs)."""
import subprocess, time
from pathlib import Path
BASE = Path('/data/lzx/TRELLIS.2'); PY = '/home/test/miniconda3/envs/trellis2/bin/python'
LOG = BASE / 'logs/t003_ss_queue.log'
UUID = {5: 'GPU-b865f7aa-edd9-73ee-5459-c403bf566099', 6: 'GPU-ffcceefb-f88c-e5d7-719b-9c72c7785301'}
def log(m):
    with LOG.open('a') as f: f.write(time.strftime('%F %T') + ' ' + str(m) + '\n')
    print(m, flush=True)
def state(i):
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory,gpu_uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout
    heavy = 0
    for ln in apps.splitlines():
        p = [x.strip() for x in ln.split(',')]
        if len(p) >= 3 and p[2] == UUID[i] and int(p[1].split()[0]) > 2000: heavy += 1
    line = subprocess.run(['nvidia-smi', '-i', str(i), '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().split(',')
    return heavy, int(line[0].strip().split()[0]), int(line[1].strip().replace('%', '').split()[0])
log('WAIT for any of GPU5/6 idle (heavy=0, free>120GB, util<10, 3 stable polls)')
streak = {5: 0, 6: 0}
while True:
    free = []
    for i in (5, 6):
        h, fr, util = state(i)
        streak[i] = streak[i] + 1 if (h == 0 and fr > 120000 and util < 10) else 0
        if streak[i] >= 3: free.append(i)
    if free:
        log(f'ACCEPTED free GPUs={free}'); break
    time.sleep(60)
for gpu in free:
    cmd = [PY, '-u', str(BASE / 'scripts/t003_ss_only.py'), '--gpu', str(gpu)]
    log('SS_ONLY START gpu=%d ' % gpu + ' '.join(cmd))
    with LOG.open('a') as f:
        p = subprocess.run(cmd, cwd=str(BASE), stdout=f, stderr=subprocess.STDOUT)
    log(f'SS_ONLY DONE gpu={gpu} rc={p.returncode}')
    if p.returncode == 0: break
