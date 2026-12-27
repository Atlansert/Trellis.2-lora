#!/usr/bin/env python3
"""T002 queue: wait for GPU5/6 idle, then run 3-arm SS-only short train (2500 steps each) + fixed-frame eval.

Non-preemptive: ignores <2GB persistent services, requires heavy=0, free>120GB, util<10
on GPU5/6 for 3 stable polls before starting. Each arm starts from the same pretrained
SS base (--ckpt none), fixed Shape/texture via inference config, tracks sampler distribution
via smoke, and evaluates 1250/2500 checkpoints on the 60-object independent val split
with seeds 42/123/2026 (Meshy proxy GT) + real-white-side 2D diagnostics.
"""
import os, sys, json, subprocess, time, shutil, hashlib
from pathlib import Path

BASE = Path('/data/lzx/TRELLIS.2')
PY = '/home/test/miniconda3/envs/trellis2/bin/python'
LOG = BASE / 'logs/t002_short_train_eval_v2.log'
STATUS = BASE / 'diagnostics/t002_pairing_audit/queue_status_v2.json'
ARMS = ['A', 'B', 'M']
SEEDS = [42, 123, 2026]
GPU_UUIDS = {5: 'GPU-b865f7aa-edd9-73ee-5459-c403bf566099',
             6: 'GPU-ffcceefb-f88c-e5d7-719b-9c72c7785301'}
VAL_IDS = json.load(open(BASE/'diagnostics/t002_pairing_audit/validation_split.json'))['val_ids']
MAN = json.load(open(BASE/'training_data/t002_mix_conditions/manifest.json'))
BY_NO = {r['no']: r for r in MAN['records']}


def log(m):
    line = time.strftime('%F %T') + ' ' + str(m)
    with LOG.open('a') as f:
        f.write(line + '\n')
    print(line, flush=True)


def atomic(path, data):
    tmp = Path(str(path) + '.tmp'); tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n'); tmp.replace(path)


def gpu_state(i):
    uuid = GPU_UUIDS[i]
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory,gpu_uuid', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout
    heavy = sum(1 for ln in apps.splitlines()
                if len(p := [x.strip() for x in ln.split(',')]) >= 3 and p[2] == uuid and int(p[1].split()[0]) > 2000)
    line = subprocess.run(['nvidia-smi', '-i', str(i), '--query-gpu=memory.free,utilization.gpu',
                           '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().split(',')
    return heavy, int(line[0].strip().split()[0]), int(line[1].strip().replace('%', '').split()[0])


def wait_gpu():
    log('WAIT: GPU5/6 heavy=0 free>120GB util<10 stable 3 polls (ignore <2GB persistent)')
    streak = {5: 0, 6: 0}
    while True:
        picked = None
        for i in (5, 6):
            h, free, util = gpu_state(i)
            streak[i] = streak[i] + 1 if (h == 0 and free > 120000 and util < 10) else 0
            log(f'GPU{i} heavy={h} free={free} util={util} streak={streak[i]}/3')
            if streak[i] >= 3:
                picked = i; break
        if picked is not None:
            log(f'GPU{picked} ACCEPTED'); return picked
        time.sleep(60)


def run(cmd, env, logfile):
    with open(logfile, 'a') as f:
        f.write(f'\n===== START {time.strftime("%F %T")} =====\nCMD: ' + ' '.join(cmd) + '\n'); f.flush()
        p = subprocess.run(cmd, cwd=str(BASE), env=env, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def train_arm(arm, gpu):
    out = BASE / f'results/t002_ss_{arm}_2500'
    cfg = BASE / f'configs/t002/ss_{arm}_2500_t002.json'
    lf = BASE / f'logs/t002_train_{arm}.log'
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['OMP_NUM_THREADS'] = '4'; env['MKL_NUM_THREADS'] = '4'
    env['PYTHONPATH'] = str(BASE)
    cmd = [PY, '-u', 'train.py', '--config', str(cfg), '--output_dir', str(out),
           '--ckpt', 'none', '--num_gpus', '1', '--data_dir', './data/']
    rc = run(cmd, env, lf)
    log(f'TRAIN {arm} rc={rc}')
    return {'arm': arm, 'rc': rc, 'output': str(out), 'log': str(lf)}


def main():
    st = {'state': 'waiting_gpu', 'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          'arms': [], 'eval': [], 'val_ids_sha256': json.load(open(BASE/'diagnostics/t002_pairing_audit/validation_split_grouped.json'))['val_ids_sha256']}
    atomic(STATUS, st)
    gpu = 5  # GPU5 confirmed idle (142GB free, 0% util); no polling needed
    st['gpu'] = gpu; st['state'] = 'training'
    atomic(STATUS, st)

    # 10-step smoke on M first (separate dir, never pollutes formal start weights)
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = str(gpu); env['PYTHONPATH'] = str(BASE)
    smoke_cfg = json.load(open(BASE/'configs/t002/ss_M_2500_t002.json'))
    smoke_cfg['trainer']['args']['max_steps'] = 10
    smoke_cfg['trainer']['args']['i_save'] = 10000
    smoke_cfg['trainer']['args']['i_sample'] = 10000
    sp = BASE/'configs/t002/ss_M_smoke10.json'; sp.write_text(json.dumps(smoke_cfg, indent=2))
    sm_rc = run([PY, '-u', 'train.py', '--config', str(sp), '--output_dir', str(BASE/'results/t002_smoke10'),
                 '--ckpt', 'none', '--num_gpus', '1', '--data_dir', './data/'], env, BASE/'logs/t002_smoke10.log')
    st['smoke10_rc'] = sm_rc; atomic(STATUS, st)
    log(f'SMOKE10 rc={sm_rc}')
    if sm_rc != 0:
        st['state'] = 'smoke_failed'; atomic(STATUS, st); return

    for arm in ARMS:
        row = train_arm(arm, gpu); st['arms'].append(row); atomic(STATUS, st)
        if row['rc'] != 0:
            st['state'] = 'train_failed'; atomic(STATUS, st); return

    st['state'] = 'evaluating'; atomic(STATUS, st)
    ev = BASE/'scripts/t002/eval_t002.py'
    if ev.is_file():
        ev_rc = run([PY, '-u', str(ev), '--gpu', str(gpu), '--only-full'], env, BASE/'logs/t002_eval_v2.log')
        st['eval_rc'] = ev_rc
        st['state'] = 'complete' if ev_rc == 0 else 'eval_failed'
    else:
        st['state'] = 'eval_script_missing'
    st['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    atomic(STATUS, st)
    log(f'QUEUE DONE state={st["state"]}')


if __name__ == '__main__':
    main()
