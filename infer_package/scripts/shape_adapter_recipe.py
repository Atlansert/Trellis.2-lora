"""Resolve a Shape adapter together with its training normalization and rank."""
import json
import math
from pathlib import Path


def resolve_shape_recipe(package_root, weight=None, config=None):
    package_root = Path(package_root)
    if weight is None:
        if config:
            raise ValueError('--shape-config requires an explicit --shape-weight')
        norm_path = package_root / 'adapters/normalization.json'
        return dict(weight=str(package_root / 'adapters/shape_r16_s15000.safetensors'),
                    config=None, rank=16, alpha=16.0,
                    normalization=json.loads(norm_path.read_text())['shape'],
                    normalization_source=str(norm_path))
    if weight == '':
        if config:
            raise ValueError('A disabled Shape adapter cannot have a training config')
        pipeline = package_root / 'checkpoints/pipeline.json'
        return dict(weight=None, config=None, rank=None, alpha=None,
                    normalization=json.loads(pipeline.read_text())['args']['shape_slat_normalization'],
                    normalization_source=str(pipeline))
    weight = Path(weight).expanduser().resolve()
    if not weight.is_file(): raise FileNotFoundError(weight)
    config = Path(config).expanduser().resolve() if config else weight.parent.parent / 'config.json'
    if not config.is_file():
        raise ValueError(f'Provide --shape-config with the exact training config for {weight}')
    cfg = json.loads(config.read_text())
    norm = cfg['dataset']['args']['normalization']
    if len(norm['mean']) != 32 or len(norm['std']) != 32:
        raise ValueError('Shape normalization must have 32 channels')
    if any(not math.isfinite(float(x)) for x in norm['mean'] + norm['std']) or any(float(x) <= 0 for x in norm['std']):
        raise ValueError('Shape normalization must be finite with positive std')
    rank, alpha = int(cfg['lora']['rank']), float(cfg['lora']['alpha'])
    if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Shape LoRA rank and alpha must be positive')
    return dict(weight=str(weight), config=str(config), rank=rank, alpha=alpha,
                normalization=norm, normalization_source=str(config),
                training_resolution=cfg['dataset']['args']['resolution'])
