#!/usr/bin/env python3
"""T003: wait for actually-idle GPU(s) among 5/6, then run SS-only diagnostics (bounded 514 runs).

Runs smoke first (3 runs) on accepted GPU(s); then the main matrix, split across 2 GPUs when both free.
"""
import subprocess, time
from pathlib import Path
BASE = Path('/data/lzx/TRELLIS.2'); PY = '/home/test/miniconda3/envs/trellis2/bin/python'
LOG = BASE / 'logs/t003_ss_queue.log'
UUID = {5: 'GPU-b865f7aa-edd9-73ee-5459-c403bf566099', 6: 'GPU-ffcceefb-f88c-e5d7-719b-9c72c7785301'}
G1 = 'clean,A2500,B2500'
G2 = 'M1250_025,M1250_050,M1250_100,M2500_025,M2500_050,M2500_100,M1250_000,M2500_000'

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

def run(cmd):
    with LOG.open('a') as f:
        return subprocess.run(cmd, cwd=str(BASE), stdout=f, stderr=subprocess.STDOUT)

def main():
    log('WAIT for any of GPU5/6 idle (heavy=0, free>120GB, util<10, 3 stable polls)')
    streak = {5: 0, 6: 0}
    free = []
    while True:
        free = []
        for i in (5, 6):
            h, fr, util = state(i)
            streak[i] = streak[i] + 1 if (h == 0 and fr > 120000 and util < 10) else 0
            if streak[i] >= 3: free.append(i)
        if free:
            log(f'ACCEPTED free GPUs={free}'); break
        time.sleep(60)
    # smoke on first free GPU
    g = free[0]
    r = run([PY, '-u', str(BASE / 'scripts/t003_ss_only.py'), '--gpu', str(g), '--smoke'])
    log(f'SMOKE gpu={g} rc={r.returncode}')
    if r.returncode != 0:
        log('SMOKE FAILED - check log'); return
    # main: split across 2 GPUs if both free
    if len(free) >= 2:
        cmds = [[PY, '-u', str(BASE / 'scripts/t003_ss_only.py'), '--gpu', str(free[0]), '--only', G1],
                [PY, '-u', str(BASE / 'scripts/t003_ss_only.py'), '--gpu', str(free[1]), '--only', G2]]
        log('SS_ONLY START parallel: ' + ' | '.join(' '.join(c) for c in cmds))
        procs = [subprocess.Popen(c, cwd=str(BASE), stdout=LOG.open('a'), stderr=subprocess.STDOUT) for c in cmds]
        rcs = [p.wait() for p in procs]
        log(f'SS_ONLY DONE rcs={rcs}')
    else:
        cmd = [PY, '-u', str(BASE / 'scripts/t003_ss_only.py'), '--gpu', str(free[0])]
        log('SS_ONLY START ' + ' '.join(cmd))
        r = run(cmd)
        log(f'SS_ONLY DONE rc={r.returncode}')

if __name__ == '__main__':
    main()
