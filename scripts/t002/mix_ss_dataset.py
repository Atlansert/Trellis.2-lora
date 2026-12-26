#!/usr/bin/env python3
"""Smoke test the T002 mixed-domain SS view sampler/dataset (no GPU model load)."""
import sys, json, random, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
BASE=Path('/data/lzx/TRELLIS.2'); sys.path.insert(0,str(BASE))
from trellis2.utils.image_preprocessing import prepare_condition_image

MAN=json.load(open(BASE/'training_data/t002_mix_conditions/manifest.json'))
V=json.load(open(BASE/'diagnostics/t002_pairing_audit/validation_split.json'))
VAL=set(V['val_ids'])
TRAIN=[r for r in MAN['records'] if r['split']=='train']

class T002MixSSViews:
    """Per-object uniform sampling with explicit domain/view probabilities.
    A: 0.75 render_side_270 + 0.25 render_other
    B: 0.75 render_side_270 + 0.25 render_other
    M: 0.50 real_side + 0.25 render_side_270 + 0.25 render_other
    latent is canonical (unchanged); no re-encoding; real_yaw unknown.
    """
    def __init__(self, arm, split='train', seed=42, image_size=512, render_root=None):
        assert arm in ('A','B','M')
        self.arm=arm; self.seed=seed; self.image_size=image_size
        self.render_root=Path(render_root or (BASE/'training_data/meshy_studio512_c'))
        self.records=TRAIN if split=='train' else [r for r in MAN['records'] if r['split']=='val']
        self.probs={'A':[0.0,0.75,0.25],'B':[0.0,0.75,0.25],'M':[0.50,0.25,0.25]}[arm]
        self.rng=np.random.default_rng(seed)
        # check assets exist
        self.views=[]
        for r in self.records:
            d=self.render_root/r['sha']
            sides=[f'{i:03d}_cam_{y:03d}.png' for i,y in enumerate([0,45,90,135,180,225,270,315]) if y==270]
            others=[f'{i:03d}_cam_{y:03d}.png' for i,y in enumerate([0,45,90,135,180,225,270,315]) if y!=270]
            assert (d/'transforms.json').is_file(), d
            assert all((d/f).is_file() for f in sides+others), d
            assert (BASE/r['real_rgba']).is_file(), r['real_rgba']
            assert Path(r['canonical_ss_latent']).is_file(), r['canonical_ss_latent']
            self.views.append(r)

    def __len__(self): return len(self.records)

    def sample(self, index=None):
        r=self.records[index] if index is not None else self.records[int(self.rng.integers(len(self.records)))]
        u=float(self.rng.random())
        p_real,p_side,p_other=self.probs
        if u<p_real:
            img=Image.open(BASE/r['real_rgba']); domain='real'; view_kind='side'; yaw=None
        elif u<p_real+p_side:
            img=Image.open(self.render_root/r['sha']/'006_cam_270.png'); domain='render'; view_kind='side_270'; yaw=270
        else:
            y=int(self.rng.choice([0,45,90,135,180,225,315])); i=[0,45,90,135,180,225,270,315].index(y)
            img=Image.open(self.render_root/r['sha']/f'{i:03d}_cam_{y:03d}.png'); domain='render'; view_kind='other'; yaw=y
        pre=prepare_condition_image(img,crop_scale=1.0,background_remover=None,max_input_size=1024,alpha_threshold=0.8,require_informative_alpha=False)
        pre=pre.resize((self.image_size,self.image_size),Image.Resampling.LANCZOS)
        cond=np.asarray(pre,dtype=np.uint8)
        return {'no':r['no'],'sha':r['sha'],'domain':domain,'view_kind':view_kind,'yaw_deg':yaw,
                'real_yaw':'unknown' if domain=='real' else None,'cond':cond,'latent':r['canonical_ss_latent']}

CONFIGS = {
    # Common: rank8/alpha8, LR 3e-5, DINOv3 512, canonical latent, 2500 optimizer steps max.
    'A': {'desc':'old plain RGBA (reproduce legacy domain)', 'probs':[0.0,0.75,0.25],
          'render_root':'training_data/meshy_studio512_c', 'ss_base_pretrained':True},
    'B': {'desc':'new C studio RGBA only', 'probs':[0.0,0.75,0.25],
          'render_root':'training_data/meshy_studio512_c', 'ss_base_pretrained':True},
    'M': {'desc':'C studio + verified original white side view RGBA', 'probs':[0.50,0.25,0.25],
          'render_root':'training_data/meshy_studio512_c', 'ss_base_pretrained':True},
}

if __name__=='__main__':
    # reproducibility check
    a=T002MixSSViews('M',seed=123); b=T002MixSSViews('M',seed=123)
    s1=[a.sample() for _ in range(20)]; s2=[b.sample() for _ in range(20)]
    assert all((x['no'],x['domain'],x['view_kind'],x['yaw_deg'])==(y['no'],y['domain'],y['view_kind'],y['yaw_deg']) for x,y in zip(s1,s2))
    print('reproducibility OK')
    for arm in ('A','B','M'):
        d=T002MixSSViews(arm,seed=42)
        cnt={'real':0,'render_side_270':0,'render_other':0}
        for _ in range(3000):
            s=d.sample(); cnt[s['domain'] if s['domain']=='real' else s['view_kind']]+=1
        print(arm,'distribution',{k:round(v/3000,3) for k,v in cnt.items()},'n_train',len(d))
    # shape / non-stretch check on one real sample
    s=T002MixSSViews('M',seed=42).sample(0)
    print('sample cond shape',s['cond'].shape,'dtype',s['cond'].dtype,'min/max',s['cond'].min(),s['cond'].max())
