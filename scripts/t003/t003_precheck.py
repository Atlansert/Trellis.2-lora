#!/usr/bin/env python3
"""T003 Stage 0: read-only precheck (no GPU needed for most items).

Checks:
 1. T002 training configs/logs/ckpts/routes/hashes; SS coords/Shape res/timing from eval logs
 2. Recompute 70-object paired stats + 10k paired bootstrap (object as resampling unit)
 3. Deployment entrypoint contract (RGB -> BiRefNet -> foreground_square_v1 -> DINOv3 -> SS 32^3 -> ...)
 4. SS adapter loader audit: does legacy .pt contain base tensors? compare with clean pretrained
 5. SS decoder / canonical latent occupancy definition audit (read-only; decode on GPU later)
 6. Resources: GPUs, disk, throughput estimates
"""
import json, os, glob, hashlib, re, sys
from pathlib import Path
import numpy as np
BASE=Path('/data/lzx/TRELLIS.2'); OUT=BASE/'diagnostics/t003_ss_diagnosis'; OUT.mkdir(parents=True,exist_ok=True)
R={}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
def save():
    (OUT/'t003_precheck.json').write_text(json.dumps(R,indent=2,ensure_ascii=False)+'\n')

# ---------- 1. T002 artifacts audit ----------
t2={}
for arm in ['A','B','M']:
    d=BASE/f'results/t002_ss_{arm}_2500'
    ck=sorted((d/'ckpts').glob('denoiser_ema*.pt'))
    cfgp=d/'config.json'
    t2[arm]={'config_sha16':sha(cfgp)[:16] if cfgp.is_file() else None,
             'ckpts':[{'name':c.name,'size':c.stat().st_size,'sha16':sha(c)[:16]} for c in ck],
             'log_lines':len((d/'log.txt').read_text().splitlines()) if (d/'log.txt').is_file() else 0}
    # training args from config
    if cfgp.is_file():
        c=json.load(open(cfgp)); tr=c['trainer']['args']; ds=c['dataset']['args']
        t2[arm]['trainer']={'max_steps':tr.get('max_steps'),'lr':tr['optimizer']['args']['lr'],'p_uncond':tr.get('p_uncond'),
                            'batch':tr.get('batch_size_per_gpu'),'batch_split':tr.get('batch_split')}
        t2[arm]['dataset']={'name':c['dataset']['name'],'arm':ds.get('arm'),'split':ds.get('split'),'render_root':ds.get('render_root'),'seed':ds.get('seed')}
        t2[arm]['lora']=c['lora']
R['t002_artifacts']=t2
# validation split / manifest hashes
for f in ['validation_split_grouped.json','pairing_audit.json','stage1_integrity.json']:
    p=BASE/'diagnostics/t002_pairing_audit'/f
    R.setdefault('t002_audit_files',{})[f]={'exists':p.is_file(),'sha16':sha(p)[:16] if p.is_file() else None}
mm=BASE/'training_data/t002_mix_conditions/manifest.json'
R['t002_mix_manifest']={'exists':mm.is_file(),'sha16':sha(mm)[:16] if mm.is_file() else None}
# eval logs: ss_coords / shape_resolution / sec
def scan_logs(root):
    out=[]
    for p in glob.glob(str(root/'**/*.log'),recursive=True)+glob.glob(str(root/'**/infer.log'),recursive=True):
        try:
            txt=open(p,errors='ignore').read()
        except Exception: continue
        for m in re.finditer(r'\{"image":.*?\}', txt):
            try:
                j=json.loads(m.group(0))
                if 'status' in j: out.append(j)
            except Exception: pass
    return out
rows=[]
for arm in ['pretrained','A','B','M']:
    for sub in ['s0','s2500']:
        d=BASE/f'diagnostics/t002_pairing_audit/eval_stream/gen_rgb/{arm}/{sub}'
        if d.is_dir(): rows+=scan_logs(d)
for arm in ['pretrained','A','B','M']:
    for sub in ['s0','s2500']:
        d=BASE/f'diagnostics/t002_pairing_audit/eval_train3/gen/{arm}/{sub}'
        if d.is_dir(): rows+=scan_logs(d)
coords=[r.get('ss_coords') for r in rows if r.get('ss_coords') is not None]
secs=[r.get('sec') for r in rows if r.get('sec') is not None]
R['eval_infer_stats']={'n_records':len(rows),'ss_coords_min':min(coords) if coords else None,'ss_coords_max':max(coords) if coords else None,
                       'ss_coords_mean':round(float(np.mean(coords)),1) if coords else None,
                       'sec_mean':round(float(np.mean(secs)),1) if secs else None,'sec_median':round(float(np.median(secs)),1) if secs else None,
                       'shape_resolutions':sorted({r.get('shape_resolution') for r in rows if r.get('shape_resolution')})}
save()

# ---------- 2. paired stats + bootstrap ----------
d=json.load(open(BASE/'diagnostics/t002_pairing_audit/eval_stream/summary_full.json'))
rows2=d['rows']; arms=['pretrained','A','B','M']
def per_obj(arm,key='F'):
    by={}
    for r in rows2:
        if r['arm']==arm: by.setdefault(r['no'],[]).append(r[key])
    return {n:float(np.median(v)) for n,v in by.items()}
F={a:per_obj(a,'F') for a in arms}
objs=sorted(F['pretrained'])
rng=np.random.default_rng(20261228)
boot={}
for arm in ['A','B','M']:
    dl=np.array([F[arm][n]-F['pretrained'][n] for n in objs])
    bs=[]
    for _ in range(10000):
        idx=rng.integers(0,len(dl),len(dl)); bs.append(np.median(dl[idx]))
    bs=np.array(bs)
    boot[arm]={'median':float(np.median(dl)),'mean':float(np.mean(dl)),
               'ci95_median':[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
               'improved_frac':float(np.mean(dl>0)),'n':len(dl),'max_reg':float(dl.min()),'max_gain':float(dl.max())}
    # seed stability: per seed mean delta
    seed_d=[]
    for s in [42,123,2026]:
        a={r['no']:r['F'] for r in rows2 if r['arm']==arm and r['seed']==s}
        p={r['no']:r['F'] for r in rows2 if r['arm']=='pretrained' and r['seed']==s}
        seed_d.append(float(np.mean([a[n]-p[n] for n in objs])))
    boot[arm]['per_seed_mean_delta']=seed_d
R['paired_bootstrap']=boot
# M vs B paired
dlMB=np.array([F['M'][n]-F['B'][n] for n in objs])
bs=np.array([np.median(dlMB[rng.integers(0,len(dlMB),len(dlMB))]) for _ in range(10000)])
R['M_vs_B']={'median':float(np.median(dlMB)),'mean':float(np.mean(dlMB)),'ci95_median':[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
             'improved_frac':float(np.mean(dlMB>0)),'n':len(dlMB)}
# extremes
for arm in ['A','B','M']:
    dl=sorted([(F[arm][n]-F['pretrained'][n],n) for n in objs])
    R.setdefault('extremes',{})[arm]={'worst3':[(round(x,4),n) for x,n in dl[:3]],'best3':[(round(x,4),n) for x,n in dl[-3:]]}
save()
print('stage0 part1-2 done',flush=True)
