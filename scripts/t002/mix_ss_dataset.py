#!/usr/bin/env python3
"""T002 SS-only mixed-domain dataset (drop-in for ImageConditionedSparseStructureLatentViews).

Strict data routing (no silent fallback):
  A: OLD plain RGBA renders  -> training_data/meshy_train_prepared_810_leftcanon/renders_cond
  B: NEW C studio RGBA renders -> training_data/meshy_studio512_c
  M: 50% verified real white-side RGBA + 25% C side_270 + 25% C other

All three arms share the exact same 749 training objects and canonical SS latents
(no 3D latent re-encoding). real_yaw is unknown (never fabricated).
"""
import json, os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from trellis2.utils.image_preprocessing import (
    normalize_image_preprocess_config, prepare_condition_image)

BASE = Path('/data/lzx/TRELLIS.2')
MAN_PATH = BASE / 'training_data/t002_mix_conditions/manifest.json'
YAWS = [0, 45, 90, 135, 180, 225, 270, 315]
PROBS = {'A': (0.00, 0.75, 0.25), 'B': (0.00, 0.75, 0.25), 'M': (0.50, 0.25, 0.25)}
# Identity anchors: each render_root must contain a distinct marker; reject mismatches.
EXPECTED_ROOT = {
    'A': BASE / 'training_data/meshy_train_prepared_810_leftcanon/renders_cond',
    'B': BASE / 'training_data/meshy_studio512_c',
    'M': BASE / 'training_data/meshy_studio512_c',
}
EXPECTED_MODE = {'A': 'plain', 'B': 'studio', 'M': 'studio'}


class ImageConditionedT002MixSSViews(torch.utils.data.Dataset):
    def __init__(self, roots=None, *, arm=None, split='train', seed=42,
                 image_size=512, crop_scale=1.0, render_root=None,
                 preprocess_config=None, **kwargs):
        if arm not in PROBS:
            raise ValueError(f'arm is required and must be one of {list(PROBS)}, got {arm!r}')
        if render_root is None:
            raise ValueError('render_root is required; no default path is allowed')
        rr = Path(render_root).resolve()
        exp = EXPECTED_ROOT[arm].resolve()
        if rr != exp:
            raise ValueError(f'arm {arm} requires render_root={exp}, got {rr}')
        self.arm = arm; self.split = split; self.seed = int(seed)
        self.image_size = int(image_size); self.crop_scale = float(crop_scale)
        self.preprocess_config = normalize_image_preprocess_config(preprocess_config)
        self.render_root = rr
        self.value_range = (0, 1); self.normalization = None
        man = json.load(open(MAN_PATH))
        self.records = [r for r in man['records'] if r['split'] == split]
        self.probs = PROBS[arm]
        self.rng = np.random.default_rng(seed)
        self.sample_counts = {'real_side': 0, 'render_side_270': 0, 'render_other': 0}
        for r in self.records:
            d = self.render_root / r['sha']
            assert (d / 'transforms.json').is_file(), d
            assert (BASE / r['real_rgba']).is_file(), r['real_rgba']
            assert Path(r['canonical_ss_latent']).is_file(), r['canonical_ss_latent']
            # Verify render mode via metadata for C-root arms (B/M), reject fallback/params mismatch
            if arm in ('B', 'M'):
                mp = d / 'render_meta.json'
                assert mp.is_file(), mp
                m = json.load(open(mp)); L = m.get('lighting', {})
                assert L.get('mode') == 'studio' and L.get('hdri_used') and not L.get('fallback'), (d, L)
                assert abs(float(L.get('hdri_strength', -1)) - 0.336) < 1e-4, (d, L)
        print(f'[T002MixSSViews] arm={arm} split={split} objects={len(self.records)} '
              f'probs={self.probs} render_root={self.render_root}', flush=True)

    def source_for(self, r, kind):
        if kind == 'real_side':
            return BASE / r['real_rgba']
        if kind == 'render_side_270':
            return self.render_root / r['sha'] / '006_cam_270.png'
        # deterministic other view via rng (for audit use fixed yaw override)
        y = int(self.rng.choice([a for a in YAWS if a != 270]))
        return self.render_root / r['sha'] / f'{YAWS.index(y):03d}_cam_{y:03d}.png'

    def __len__(self):
        return len(self.records)

    def _image(self, path):
        with Image.open(path) as src:
            img = src.copy()
        pre = prepare_condition_image(
            img, crop_scale=self.crop_scale, background_remover=None,
            max_input_size=self.preprocess_config['max_input_size'],
            alpha_threshold=self.preprocess_config['alpha_threshold'],
            require_informative_alpha=self.preprocess_config['require_informative_alpha'])
        pre = pre.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(pre, copy=True)).permute(2, 0, 1).float() / 255.0

    def __getitem__(self, index):
        r = self.records[int(index)]
        u = float(self.rng.random())
        p_real, p_side, p_other = self.probs
        if u < p_real:
            kind = 'real_side'
        elif u < p_real + p_side:
            kind = 'render_side_270'
        else:
            kind = 'render_other'
        path = self.source_for(r, kind)
        self.sample_counts[kind] += 1
        with np.load(r['canonical_ss_latent'], allow_pickle=False) as lat:
            x_0 = torch.from_numpy(lat['mean' if 'mean' in lat.files else 'z']).float()
        return {'x_0': x_0, 'cond': self._image(path)}

    def visualize_sample(self, x_0):
        x = x_0 if isinstance(x_0, torch.Tensor) else x_0['x_0']
        return x[:, :3, :, :, x.shape[-1] // 2]
