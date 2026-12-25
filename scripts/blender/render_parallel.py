#!/usr/bin/env python3
"""Parallel 8-view render: split metadata rows across GPU5/GPU6, 1 blender process each queue."""
import csv, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
OUT='/data/lzx/TRELLIS.2/training_data/meshy_train_prepared_810'
BLENDER='/data/lzx/opt/blender-4.5.1-linux-x64/blender'
RSCRIPT='/data/lzx/TRELLIS.2/diagnostics/meshy_prep_20261213/render_view_8.py'
YAWS=[0,45,90,135,180,225,270,315]
rows=list(csv.DictReader(open(f'{OUT}/metadata.csv')))
glbdir=f'{OUT}/_glb';cdir=f'{OUT}/renders_cond';os.makedirs(cdir,exist_ok=True)
todo=[r for r in rows if not (os.path.isfile(f'{cdir}/{r["sha256"]}/transforms.json') and
      all(os.path.isfile(f'{cdir}/{r["sha256"]}/{i:03d}_cam_{y:03d}.png') for i,y in enumerate(YAWS)))]
print(f'RENDER todo={len(todo)} on GPU5,6',flush=True)
def work(args):
    idx,r=args;h=r['sha256'];d=f'{cdir}/{h}';os.makedirs(d,exist_ok=True)
    if os.path.isfile(f'{d}/transforms.json'): return h,'skip'
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=str(5+idx%2)
    cmd=[BLENDER,'-b','-P',RSCRIPT,'--','--object',f'{glbdir}/{h}.glb','--output_dir',d,
         '--resolution','512','--radius','2.2','--fov','30','--transparent','--gpu','0']
    with open(f'{d}/render.log','w') as lf:
        p=subprocess.run(cmd,env=env,stdout=lf,stderr=subprocess.STDOUT,timeout=900)
    return h,'ok' if p.returncode==0 else f'FAIL{p.returncode}'
with ThreadPoolExecutor(max_workers=4) as ex:
    futs=[ex.submit(work,(i,r)) for i,r in enumerate(todo)]
    for n,f in enumerate(futs,1):
        h,st=f.result()
        if n%25==0 or st.startswith('FAIL'):print(f'[{n}/{len(todo)}] {h[:8]} {st}',flush=True)
# update metadata cond_rendered
for r in rows:
    h=r['sha256']
    r['cond_rendered']='True' if os.path.isfile(f'{cdir}/{h}/transforms.json') else 'False'
with open(f'{OUT}/metadata.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['sha256','source','aesthetic_score','cond_rendered','num_views']);w.writeheader();w.writerows(rows)
print('RENDER DONE',flush=True)
