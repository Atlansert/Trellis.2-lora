#!/usr/bin/env python3
"""Complete preparation and validation, then start Shape LoRA on idle GPU 5 or 6."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'diagnostics/shape_lora_810_20261221'
DATA=ROOT/'training_data/meshy810_shape_leftcanon_1024'
PY='/home/test/miniconda3/envs/trellis2/bin/python'
GPUS=(5,6)


def status(state, **details):
    record=dict(state=state,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),**details)
    tmp=LOG/'pipeline_status.json.tmp';tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(LOG/'pipeline_status.json')
    print(json.dumps(record),flush=True)


def alive(pid):
    path=Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().split()[2]!='Z'


def gpu_rows():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [tuple(map(int,line.split(','))) for line in text.splitlines() if line.strip()]


def wait_gpu(idle):
    stable={gpu:0 for gpu in GPUS}
    while True:
        rows=gpu_rows()
        for gpu,used,free,util in rows:
            if gpu not in GPUS: continue
            # Prep/smoke have an allocator ceiling and may run with 48+ GiB free.
            # The 30k job starts only after other substantial allocations leave.
            qualifies=(used<=2048 and util<=5) if idle else free>=49152
            stable[gpu]=stable[gpu]+1 if qualifies else 0
            if stable[gpu] >= (3 if idle else 1): return gpu
        status('waiting_for_idle_gpu' if idle else 'waiting_for_preparation_memory',gpus=rows,eligible=list(GPUS))
        time.sleep(20)


def run_stage(command, name, gpu=None, memory_fraction=None):
    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if gpu is not None: env['CUDA_VISIBLE_DEVICES']=str(gpu)
    if memory_fraction: env['SHAPE_PREP_MEMORY_FRACTION']=str(memory_fraction)
    status(name,gpu=gpu,command=command)
    with (LOG/f'{name}.log').open('a') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        (LOG/f'{name}.pid').write_text(str(child.pid)+'\n')
        while child.poll() is None:
            status(name,gpu=gpu,child_pid=child.pid)
            time.sleep(20)
        if child.returncode: raise RuntimeError(f'{name} exited {child.returncode}; inspect {LOG/name}.log')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dual-pid',type=int,default=0)
    parser.add_argument('--from-ready',action='store_true',help='Reuse an already fully validated READY dataset')
    a=parser.parse_args()
    LOG.mkdir(parents=True,exist_ok=True)
    with (LOG/'pipeline.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('Shape preparation/training queue is already running')
        (LOG/'pipeline.pid').write_text(str(os.getpid())+'\n')
        try:
            if a.from_ready:
                import hashlib
                ready=json.loads((DATA/'READY.json').read_text())
                cfg=ROOT/'configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json'
                if ready['objects']!=810 or ready['views']!=6480 or ready['configuration_sha256']!=hashlib.sha256(cfg.read_bytes()).hexdigest():
                    raise RuntimeError('READY/configuration mismatch')
            else:
                if a.dual_pid:
                    while alive(a.dual_pid):
                        status('preparing_dual_grids',child_pid=a.dual_pid,
                               objects_ready=len(list((DATA/'dual_grid_1024').glob('*.vxz'))),objects_required=810)
                        time.sleep(20)
                # Resume/verify every object, including any failed conversion from an earlier process.
                run_stage([PY,'-u','scripts/prepare_shape_lora_810.py','dual','--workers','8'],'dual_verify',gpu=5)
                gpu=wait_gpu(idle=False)
                run_stage([PY,'-u','scripts/prepare_shape_lora_810.py','encode'],'encode',gpu=gpu,memory_fraction=.20)
                run_stage([PY,'-u','scripts/prepare_shape_lora_810.py','finalize'],'finalize',gpu=gpu)
            gpu=wait_gpu(idle=False)
            run_stage([PY,'-u','scripts/smoke_shape_lora_810.py'],'smoke_full',gpu=gpu)
            gpu=wait_gpu(idle=True)
            run_stage(['bash','scripts/run_shape_lora_meshy810_leftcanon_30k.sh',str(gpu)],'training',gpu=gpu)
            status('completed',max_steps=30000,checkpoint_interval=2500)
        except BaseException as exc:
            status('failed',error=repr(exc))
            raise


if __name__=='__main__':main()
