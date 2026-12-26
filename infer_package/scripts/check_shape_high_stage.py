#!/usr/bin/env python3
"""Validate a Shape adapter on 1536 high-stage coordinates using package code.

This tests real model/adapter/DINO/preprocessing compatibility, not cascade mesh quality.
"""
import argparse
import json
from pathlib import Path
import sys

PKG=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PKG))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weight',required=True);ap.add_argument('--training-config',required=True)
    ap.add_argument('--latent',required=True);ap.add_argument('--image',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args()
    # inference.py changes cwd; resolve all caller paths before importing it.
    for key,value in vars(args).items():setattr(args,key,str(Path(value).resolve()))
    import numpy as np
    import torch
    from PIL import Image
    from inference import load_adapter_lora, TARGETS
    from shape_adapter_recipe import resolve_shape_recipe
    from trellis2 import models
    from trellis2.modules.lora import apply_lora_to_linear_layers
    from trellis2.modules.sparse import SparseTensor
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from trellis2.utils.image_preprocessing import prepare_condition_image
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.20)
    recipe=resolve_shape_recipe(PKG,args.weight,args.training_config)
    model=models.from_pretrained(str(PKG/'checkpoints/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16')).cuda().eval()
    layers=apply_lora_to_linear_layers(model,TARGETS,rank=recipe['rank'],alpha=recipe['alpha'])
    state=torch.load(args.weight,map_location='cpu',weights_only=True)
    load_adapter_lora(model,state,recipe['rank'],recipe['alpha'],'1536 high-stage smoke')
    with np.load(args.latent,allow_pickle=False) as data:
        coords=torch.from_numpy(data['coords'].astype(np.int32))
        feats=torch.from_numpy(data['feats'].astype(np.float32))
    coords96=torch.cat([torch.zeros((len(coords),1),dtype=torch.int32),((coords.float()+.5)*1.5).int()],1).cuda()
    maximum=int(coords96[:,1:].max())
    if not 64 <= maximum < 96:raise RuntimeError('Test must include high-stage coordinates beyond 64')
    norm=recipe['normalization']
    feats=(feats-torch.tensor(norm['mean'])[None])/torch.tensor(norm['std'])[None]
    x=SparseTensor(feats=feats.cuda(),coords=coords96)
    with Image.open(args.image) as image:
        pre=prepare_condition_image(image,require_informative_alpha=True)
    dino_config=json.loads((PKG/'checkpoints/pipeline.json').read_text())['args']['image_cond_model']
    if dino_config['name']!='DinoV3FeatureExtractor':raise RuntimeError('Unexpected production image encoder')
    extractor=DinoV3FeatureExtractor(str(PKG/dino_config['args']['model_name']),image_size=1024)
    extractor.cuda()
    with torch.inference_mode():
        cond=extractor([pre])
        pred=model(x,torch.tensor([500.],device='cuda'),cond)
        if not torch.isfinite(pred.feats).all() or not torch.equal(pred.coords,coords96):
            raise RuntimeError('1536 high-stage model output invalid')
    report=dict(passed=True,pipeline='1536_cascade',test='high-stage forward with real target and image',
                full_cascade_quality_evaluation=False,coordinate_max=maximum,tokens=len(coords),layers=len(layers),
                rank=recipe['rank'],alpha=recipe['alpha'],normalization_source=recipe['normalization_source'],
                inference_package=str(PKG),peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
