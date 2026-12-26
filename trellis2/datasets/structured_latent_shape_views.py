"""Shape targets with exhaustive object/view sampling and shared image preprocessing."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .structured_latent_shape import SLatShape
from ..utils.image_preprocessing import normalize_image_preprocess_config, prepare_condition_image


class ImageConditionedSLatShapeViews(SLatShape):
    """Each object has one canonical shape target and eight equally sampled images.

    Unlike StandardDatasetBase.__getitem__, read errors propagate instead of replacing
    the requested sample with a random object. expected_objects also catches filtering.
    """

    def __init__(self, roots, *, image_size=1024, crop_scale=1.0,
                 preprocess_config=None, expected_objects=810, expected_views=8,
                 skip_snapshot=True, **kwargs):
        self.image_size = int(image_size)
        self.crop_scale = float(crop_scale)
        if self.image_size <= 0 or self.crop_scale <= 0:
            raise ValueError('image_size and crop_scale must be positive')
        self.preprocess_config = normalize_image_preprocess_config(preprocess_config)
        self.skip_snapshot = bool(skip_snapshot)
        super().__init__(roots, **kwargs)
        objects = self.instances
        if len(objects) != expected_objects or len({sha for _, sha in objects}) != expected_objects:
            raise ValueError(f'Expected {expected_objects} unique objects after filtering, got {len(objects)}')
        self.object_count = len(objects)
        self.instances = []
        self.frame_paths = []
        loads = []
        for root, sha in objects:
            render = Path(root['render_cond']) / sha
            frames = json.loads((render / 'transforms.json').read_text())['frames']
            if len(frames) != expected_views:
                raise ValueError(f'{sha}: expected {expected_views} views, got {len(frames)}')
            paths = [(render / frame['file_path']).resolve() for frame in frames]
            if len(set(paths)) != expected_views or any(not path.is_file() for path in paths):
                raise ValueError(f'{sha}: missing or duplicate view paths')
            if not (Path(root['shape_latent']) / f'{sha}.npz').is_file():
                raise FileNotFoundError(f'Missing shape target for {sha}')
            for path in paths:
                self.instances.append((root, sha))
                self.frame_paths.append(path)
                loads.append(int(self.metadata.loc[sha, 'shape_latent_tokens']))
        self.loads = loads
        self._stats['object_view_sampling'] = dict(objects=self.object_count, views=len(self.instances))

    def __getitem__(self, index):
        root, sha = self.instances[index]
        pack = super().get_instance(root, sha)
        if len(pack['coords']) != self.loads[index] or not torch.isfinite(pack['feats']).all():
            raise ValueError(f'{sha}: target contents disagree with metadata or contain non-finite values')
        with Image.open(self.frame_paths[index]) as image:
            image = prepare_condition_image(
                image, crop_scale=self.crop_scale,
                max_input_size=self.preprocess_config['max_input_size'],
                alpha_threshold=self.preprocess_config['alpha_threshold'],
                require_informative_alpha=self.preprocess_config['require_informative_alpha'])
        # The inference feature extractor applies this same PIL/LANCZOS resize.
        image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        pack['cond'] = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.0
        return pack
