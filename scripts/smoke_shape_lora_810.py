#!/usr/bin/env python3
"""Real Shape train/backward, checkpoint reload and target VAE decode gate."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--subset', action='store_true', help='Use first prepared object before full dataset is ready')
    args = ap.parse_args()
    import numpy as np
    import torch
    import trimesh
    from trellis2 import datasets, models, trainers
    from trellis2.modules.lora import apply_lora_to_linear_layers
    from trellis2.utils.train_launch_contract import load_pretrained_checked
    from scripts.prepare_shape_lora_810 import SOURCE, DEST, LATENT, load_latent, atomic_json
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SHAPE_SMOKE_MEMORY_FRACTION', '.25')))
    cfg = json.loads((ROOT / 'configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json').read_text())
    out = ROOT / 'diagnostics/shape_lora_810_20261221' / ('smoke_subset' if args.subset else 'smoke_full')
    out.mkdir(parents=True, exist_ok=True)
    train_out = out / f'train_{time.time_ns()}'
    data_root = DEST
    if args.subset:
        import csv
        data_root = out / 'data'
        data_root.mkdir(exist_ok=True)
        for name, target in [('renders_cond', DEST / 'renders_cond'), ('shape_latent', LATENT)]:
            link = data_root / name
            if not link.exists():
                link.symlink_to(target, target_is_directory=True)
        with (SOURCE / 'metadata.csv').open() as stream:
            row = next(csv.DictReader(stream))
        coords, _ = load_latent(LATENT / f"{row['sha256']}.npz")
        row.update(shape_latent_encoded=True, shape_latent_tokens=len(coords))
        with (data_root / 'metadata.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
        # Supply only base in JSON to avoid requiring metadata in partial caches.
        # Additional root paths are inserted after construction from the sidecar.
        for side in ['latent_meta', 'render_meta']:
            directory = data_root / side
            directory.mkdir(exist_ok=True)
            (directory / 'metadata.csv').write_bytes((data_root / 'metadata.csv').read_bytes())
        # Per-object links let the normal production dataset loader exercise its complete contract.
        sha = row['sha256']
        for directory, name, target in [(data_root/'latent_meta', f'{sha}.npz', LATENT/f'{sha}.npz'),
                                         (data_root/'render_meta', sha, DEST/'renders_cond'/sha)]:
            link = directory / name
            if not link.exists(): link.symlink_to(target, target_is_directory=target.is_dir())
        roots = json.dumps({'smoke': {'base': str(data_root), 'shape_latent': str(data_root/'latent_meta'),
                                     'render_cond': str(data_root/'render_meta')}})
        cfg['dataset']['args']['expected_objects'] = 1
    else:
        if not (DEST / 'READY.json').exists(): raise RuntimeError('Full smoke requires READY.json')
        roots = json.dumps({'train_data': {'base': str(DEST), 'shape_latent': str(LATENT),
                                          'render_cond': str(DEST/'renders_cond')}})
    dataset = getattr(datasets, cfg['dataset']['name'])(roots, **cfg['dataset']['args'])
    # Stress the largest actual target, rather than a synthetic sparse tensor.
    order = sorted(range(len(dataset)), key=lambda i: dataset.loads[i], reverse=True)
    indices = [order[0], order[min(1, len(order)-1)]]
    samples = [dataset[i] for i in indices]
    print(f'[smoke] objects={dataset.object_count} views={len(dataset)} target_tokens={[len(s["coords"]) for s in samples]}', flush=True)
    model_cfg = cfg['models']['denoiser']
    model = getattr(models, model_cfg['name'])(**model_cfg['args']).cuda()
    weights = torch.load(cfg['pretrained']['denoiser'], map_location='cpu', weights_only=True, mmap=True)
    load_pretrained_checked(model, weights)
    del weights
    for p in model.parameters(): p.requires_grad_(False)
    layers = apply_lora_to_linear_layers(model, cfg['lora']['targets'], rank=8, alpha=8.0)
    if len(layers) != 150 or any(p.requires_grad for n,p in model.named_parameters() if 'lora_' not in n):
        raise RuntimeError('LoRA injection/frozen base contract failed')
    trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
    before = {n:p.detach().cpu().clone() for n,p in trainable.items()}
    trainer_args = cfg['trainer']['args'].copy()
    trainer_args.update(max_steps=3, prefetch_data=False)
    trainer_args['elastic'] = {'name':'LinearMemoryController', 'args':{'target_ratio':.70,
                                    'available_memory':32, 'max_mem_ratio_start':.10}}
    trainer = getattr(trainers, cfg['trainer']['name'])({'denoiser':model}, dataset,
                    **trainer_args, output_dir=str(train_out), load_dir=None, step=None)
    from trellis2.utils.data_utils import recursive_to_device
    logs=[]
    for step in range(2):
        batch=dataset.collate_fn(samples, split_size=trainer.batch_split)
        log=trainer.run_step(recursive_to_device(batch, trainer.device))
        trainer.step += 1
        loss=float(log['loss']['loss'])
        if not math.isfinite(loss): raise RuntimeError(f'Non-finite loss: {log}')
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable.values()):
            raise RuntimeError('Non-finite LoRA gradients')
        logs.append(log)
        print(f'[smoke] step={trainer.step} loss={loss} status={log["status"]}',flush=True)
    changed=sum(not torch.equal(before[n],p.detach().cpu()) for n,p in trainable.items())
    if changed == 0: raise RuntimeError('No adapter parameters updated')
    trainer.save(non_blocking=False)
    saved = {n:p.detach().cpu().clone() for n,p in trainable.items()}
    with torch.no_grad():
        for p in trainable.values(): p.add_(1)
    trainer.load(str(train_out), 2)
    if any(not torch.equal(saved[n], p.detach().cpu()) for n,p in trainable.items()):
        raise RuntimeError('Checkpoint reload did not restore exact adapter tensors')
    batch=dataset.collate_fn(samples, split_size=trainer.batch_split)
    log=trainer.run_step(recursive_to_device(batch, trainer.device))
    if not math.isfinite(float(log['loss']['loss'])): raise RuntimeError('Reloaded model loss non-finite')
    logs.append(log)
    peak_train=torch.cuda.max_memory_allocated()/1024**3
    # Export only the checkpoint adapter for the separate production-package check.
    adapter_path=out/'adapter_smoke.pt'
    torch.save(saved,adapter_path)
    sha=dataset.instances[indices[0]][1]
    image_path=dataset.frame_paths[indices[0]]
    # Preserve the CPU target, release flow + DINO before the decoder allocation.
    target=dataset.collate_fn([samples[0]])['x_0']
    del trainer,model,trainable, samples, before,saved,batch
    gc.collect(); torch.cuda.empty_cache()
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'infer_package/scripts/check_shape_high_stage.py'),
                    '--weight',str(adapter_path),'--training-config',str(ROOT/'configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json'),
                    '--latent',str(LATENT/f'{sha}.npz'),'--image',str(image_path),
                    '--output',str(out/'high_stage_1536.json')],check=True,cwd=ROOT)
    high_stage=json.loads((out/'high_stage_1536.json').read_text())
    observed96=high_stage['coordinate_max']
    decoder=models.from_pretrained(cfg['dataset']['args']['pretrained_slat_dec']).eval().cuda()
    decoder.set_resolution(1024)
    norm=cfg['dataset']['args']['normalization']
    target=target.cuda()
    target=target.replace(target.feats*torch.tensor(norm['std'],device='cuda')[None]+torch.tensor(norm['mean'],device='cuda')[None])
    with torch.no_grad(): mesh=decoder(target)[0]
    vertices=mesh.vertices.detach().float().cpu().numpy(); faces=mesh.faces.detach().cpu().numpy()
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise RuntimeError('VAE reconstruction invalid')
    trimesh.Trimesh(vertices,faces,process=False).export(out/'target_reconstruction.ply')
    report=dict(passed=True,subset=args.subset,objects=dataset.object_count,views=len(dataset),
                layers=len(layers),trainable_parameters=4669440,updated_parameter_tensors=changed,
                checkpoint_exact_reload=True,backward_after_reload=True,inference_pipeline='1536_cascade',
                high_stage_1536_forward=True,high_stage_coordinate_max=observed96,losses=[x['loss'] for x in logs],
                train_peak_allocated_gib=peak_train,reconstruction_vertices=len(vertices),reconstruction_faces=len(faces),
                target_indices=indices,configuration=str(ROOT/'configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json'),
                configuration_sha256=__import__('hashlib').sha256((ROOT/'configs/gen/shape_flow_lora_1024_meshy810_leftcanon_30k.json').read_bytes()).hexdigest())
    atomic_json(out/'PASSED.json', report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
