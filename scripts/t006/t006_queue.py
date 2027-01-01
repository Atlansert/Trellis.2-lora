#!/usr/bin/env python3
"""T006 queue: wait for an actually-idle GPU among 5/6, then run the bounded native-1024 experiment.

Sequence (budget: <=48 SS-only pilot + <=64 full mesh):
  1. SS pilot (48 runs: 6 pilot x 2 seeds x 4 conditions)  -- ss_only, ~1-2 min
  2. pilot smoke: 2 objects clean 1024 & 1024_cascade (included in 24)
  3. pilot 24 full mesh (6 pilot x 2 seeds x clean x {1024,1024_cascade})
  4. optional LoRA 1024 (12) only if SS pilot shows a reliable signal on 64^3 (gate checked below)
  5. confirmation 24 (12 conf x 2 seeds, clean 1024) only if pilot gate passed
"""
import subprocess, time, json
from pathlib import Path
BASE = Path('/data/lzx/TRELLIS.2'); PY = '/home/test/miniconda3/envs/trellis2/bin/python'
LOG = BASE / 'logs/t006_queue.log'
OUT = BASE / 'diagnostics/t006_native1024'
UUID = {0: 'GPU-66cbef0a-1a6b-a383-85be-c0f071da5b2e', 1: 'GPU-738ab627-a461-9fe5-e3d3-ab4f41c2c47b',
        4: 'GPU-2e3e95e9-2ed8-e3ce-19f2-eb20f019bc78', 5: 'GPU-b865f7aa-edd9-73ee-5459-c403bf566099',
        6: 'GPU-ffcceefb-f88c-e5d7-719b-9c72c7785301'}
CANDIDATES = [4]  # user pinned GPU 4


def log(m):
    with LOG.open('a') as f: f.write(time.strftime('%F %T') + ' ' + str(m) + '\n')
    print(m, flush=True)


def state(i):
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory,gpu_uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout
    heavy = 0
    for ln in apps.splitlines():
        p = [x.strip() for x in ln.split(',')]
        if len(p) >= 3 and p[2] == UUID[i] and int(p[1].split()[0]) > 2000: heavy += 1
    ln = subprocess.run(['nvidia-smi', '-i', str(i), '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().split(',')
    return heavy, int(ln[0].strip().split()[0]), int(ln[1].strip().replace('%', '').split()[0])


def run(cmd, tag):
    log('START ' + tag + ' :: ' + ' '.join(cmd))
    with LOG.open('a') as f:
        p = subprocess.run(cmd, cwd=str(BASE), stdout=f, stderr=subprocess.STDOUT)
    log(f'DONE {tag} rc={p.returncode}')
    return p.returncode


def main():
    log('WAIT for any idle GPU among '+str(CANDIDATES)+' (heavy=0, free>120GB, util<10, 3 stable polls)')
    streak = {i: 0 for i in CANDIDATES}; free = []
    while True:
        free = []
        for i in CANDIDATES:
            h, fr, util = state(i)
            streak[i] = streak[i] + 1 if (h == 0 and fr > 120000 and util < 10) else 0
            if streak[i] >= 3: free.append(i)
        if free:
            log(f'ACCEPTED free GPUs={free}'); break
        time.sleep(60)
    gpu = free[0]
    # 1. SS pilot (48)
    r = run([PY, '-u', str(BASE / 'scripts/t006_ss_pilot.py'), '--gpu', str(gpu)], 'ss_pilot')
    if r != 0:
        log('SS pilot failed'); return
    # 2. full mesh: pilot smoke (2 runs included in 24) then pilot 24
    r = run([PY, '-u', str(BASE / 'scripts/t006_infer_eval.py'), '--gpu', str(gpu), '--mode', 'pilot_smoke', '--workers', '1'], 'pilot_smoke')
    if r != 0:
        log('pilot smoke failed'); return
    r = run([PY, '-u', str(BASE / 'scripts/t006_infer_eval.py'), '--gpu', str(gpu), '--mode', 'pilot', '--workers', '1'], 'pilot')
    if r != 0:
        log('pilot failed'); return
    log('PILOT FULL MESH DONE - waiting for manual gate review (confirmation / lora gated)')


if __name__ == '__main__':
    main()
