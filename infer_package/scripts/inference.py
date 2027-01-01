"""TRELLIS.2 image-to-3D inference (standalone package).

Usage:
  python scripts/inference.py --image path/to/img.png
  python scripts/inference.py --input-dir path/to/images --ss-weight weights/my_lora.pt
  python scripts/inference.py --image img.png --ss-weight weights/adapter.safetensors --rank 8

The default SS weight is weights/ss_old33k.pt; pass --ss-weight "" to use pure pretrained SS.
Supported SS weight formats (auto-detected):
  1) legacy full-checkpoint .pt: contains base weights + lora_down/lora_up keys (300 keys)
  2) PEFT adapter .safetensors: contains lora_A/lora_B keys (e.g. 420 keys, may include MLP)
Shape defaults to the legacy rank16 adapter; --shape-weight/--shape-config load a new
adapter with its training normalization. Inference stays on the 1536 cascade.
The texture adapter remains rank8 from adapters/.
"""
import os, sys, json, argparse, time, hashlib, platform
from pathlib import Path
from datetime import datetime, timezone

CALLER_CWD = Path.cwd()
PKG = Path(__file__).resolve().parent.parent
os.chdir(PKG)
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "scripts"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from to_glb_implicit import to_glb_v2 as to_glb
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.modules.lora import apply_lora_to_linear_layers
from inference_contract import TARGETS, checked_load, validate_lora
from shape_adapter_recipe import resolve_shape_recipe

NORM = json.load(open(PKG / "adapters" / "normalization.json"))
SS_STEPS = SHAPE_STEPS = TEX_STEPS = 12
SHAPE_RANK, SHAPE_ALPHA = 16, 16.0
TEX_RANK, TEX_ALPHA = 8, 8.0
INFERENCE_SCHEMA = "trellis.inference-run.v2"
PIPELINE_TYPE = "1536_cascade (shape 512->1536; custom infer_one recipe)"
SUPPORTED_PIPELINE_TYPES = ("1024", "1024_cascade", "1536_cascade")
DEFAULT_PIPELINE_TYPE = "1536_cascade"


def pipeline_type_label(pipeline_type: str) -> str:
    if pipeline_type == "1024":
        return "1024 (native: SS 64^3 + shape direct 1024)"
    if pipeline_type == "1024_cascade":
        return "1024_cascade (SS 32^3 + shape 512->1024)"
    if pipeline_type == "1536_cascade":
        return "1536_cascade (SS 32^3 + shape 512->1536)"
    raise ValueError(f"unsupported pipeline_type {pipeline_type!r}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_file(path, *, include_hash=True):
    path = Path(path).resolve()
    item = {"path": str(path), "exists": path.is_file()}
    if path.is_file():
        stat = path.stat()
        item.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        if include_hash:
            item["sha256"] = sha256_file(path)
    return item


def input_record(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }


def describe_model_directory(path):
    root = Path(path).resolve()
    if not root.is_dir():
        return {"path": str(root), "exists": False}
    files = []
    for item in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = item.stat()
        record = {
            "relative_path": str(item.relative_to(root)),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        # Hash small model/config files; record metadata for large tensors to
        # avoid an extra multi-gigabyte read after the model has been loaded.
        if stat.st_size <= 8 * 1024 * 1024:
            record["sha256"] = sha256_file(item)
        files.append(record)
    return {"path": str(root), "exists": True, "files": files}


def describe_loaded_checkpoint(model):
    """Record the exact local files selected by models.from_pretrained."""
    source = getattr(model, "_checkpoint_source", None)
    if not source:
        return {"status": "source_not_exposed_by_model"}
    record = {"requested": source.get("requested")}
    for field in ("config_file", "model_file"):
        value = source.get(field)
        if value:
            path = Path(value)
            record[field] = describe_file(path, include_hash=(field == "config_file"))
    record["computed_buffers_regenerated"] = source.get("computed_buffers_regenerated", [])
    return record


def build_run_manifest(args, paths, ss_record, ss_rank, ss_alpha, pipe):
    pipeline_config = PKG / "checkpoints" / "pipeline.json"
    pipeline = json.loads(pipeline_config.read_text())
    model_args = pipeline.get("args", {})
    image_cond = model_args.get("image_cond_model", {})
    rembg = model_args.get("rembg_model", {})
    adapter_paths = {
        "shape": PKG / "adapters" / "shape_r16_s15000.safetensors",
        "texture": PKG / "adapters" / "tex_r8_s5000.safetensors",
        "normalization": PKG / "adapters" / "normalization.json",
    }
    recipe = getattr(pipe, '_shape_adapter_recipe', None)
    if recipe:
        if recipe.get('weight'):
            adapter_paths['shape'] = Path(recipe['weight'])
        else:
            adapter_paths.pop('shape', None)
        adapter_paths['normalization'] = Path(recipe['normalization_source'])
    return {
        "schema": INFERENCE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "entrypoint": str(Path(__file__).resolve()),
        "entrypoint_sha256": sha256_file(Path(__file__).resolve()),
        "working_directory": str(Path.cwd()),
        "argv": list(sys.argv),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "pipeline": {
            "root": str(PKG.resolve()),
            "config": describe_file(pipeline_config),
            "pipeline_type": args.pipeline_type_label if hasattr(args, 'pipeline_type_label') else PIPELINE_TYPE,
            "base_components": {
                name: {
                    "configured_reference": model_args.get("models", {}).get(name),
                    "loaded_files": describe_loaded_checkpoint(model),
                }
                for name, model in pipe.models.items()
            },
            "loaded_adapters": getattr(pipe, "_loaded_adapters", {}),
        },
        "image_condition_model": {
            "name": image_cond.get("name"),
            "args": image_cond.get("args", {}),
            "model_files": describe_model_directory(PKG / image_cond.get("args", {}).get("model_name", "")),
        },
        "background_removal": {
            "name": rembg.get("name"),
            "args": rembg.get("args", {}),
            "model_files": describe_model_directory(PKG / rembg.get("args", {}).get("model_name", "")),
        },
        "adapters": {
            name: describe_file(path) for name, path in adapter_paths.items()
        },
        "ss_weight": ss_record,
        "ss_lora": {
            "rank": ss_rank,
            "alpha": ss_alpha,
            "loaded": ss_record is not None,
        },
        "recipe": {
            "pipeline_type": getattr(args, 'pipeline_type_label', PIPELINE_TYPE),
            "seed": args.seed,
            "ss_steps": SS_STEPS,
            "shape_steps": SHAPE_STEPS,
            "texture_steps": TEX_STEPS,
            "shape_rank": recipe["rank"] if recipe else SHAPE_RANK,
            "shape_adapter": recipe,
            "texture_rank": TEX_RANK,
            "crop_scale": args.crop_scale,
            "image_preprocess": getattr(args, "image_preprocess", None),
        },
        "preprocessing": {
            "version": getattr(args, "image_preprocess", {}).get("version", "foreground_square_v1"),
            "config": getattr(args, "image_preprocess", None),
            "implementation": describe_file(PKG / "trellis2" / "utils" / "image_preprocessing.py"),
            "pipeline_implementation": describe_file(PKG / "trellis2" / "pipelines" / "trellis2_image_to_3d.py"),
            "pipeline_config": describe_file(pipeline_config),
        },
        "inputs": [input_record(path) for path in paths],
    }


def _inferred_ss_alpha(path, rank):
    if Path(path).suffix == ".safetensors":
        config = Path(path).parent / "adapter_config.json"
        train_config = Path(path).parent / "config.json"
        if config.is_file():
            return float(json.loads(config.read_text()).get("lora_alpha", rank))
        if train_config.is_file():
            return float(json.loads(train_config.read_text()).get("alpha", rank))
    return float(rank)


def load_adapter_lora(model, state, rank, alpha, label):
    """Load an adapter-only state dict (lora_down/lora_up tensors) into a model
    whose LoRA layers were already injected by apply_lora_to_linear_layers().

    checked_load() is intentionally NOT used here: it requires a complete base
    model state dict, while these adapter files contain only the ~300 LoRA
    tensors.  We load what is present (strict=False) and then assert that every
    LoRA parameter in the model was populated and nothing unexpected slipped in.
    """
    lora_state = {k: v for k, v in state.items() if "lora_" in k}
    if not lora_state:
        raise ValueError("no lora_* keys found in %s adapter" % label)
    result = model.load_state_dict(lora_state, strict=False)
    if result.unexpected_keys:
        raise ValueError("%s adapter unexpected keys: %s" % (label, list(result.unexpected_keys)[:5]))
    model_lora = {k for k in model.state_dict() if "lora_" in k}
    missing = sorted(model_lora - set(lora_state.keys()))
    if missing:
        raise ValueError("%s adapter missing LoRA keys: %s (%d missing, %d in file)" %
                         (label, missing[:5], len(missing), len(lora_state)))
    print("%s LoRA loaded: rank=%s alpha=%s keys=%s" % (label, rank, alpha, len(lora_state)), flush=True)


def load_legacy_ss(model, path, rank=None, alpha=None):
    """Legacy .pt full checkpoint with lora_down/lora_up keys."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    lora_keys = [k for k in state if ".lora_down." in k]
    if not lora_keys:
        raise ValueError("no lora_down keys found in " + str(path))
    if rank is None:
        rank = int(state[lora_keys[0]].shape[0])
    if alpha is None:
        alpha = float(rank)
    replaced = apply_lora_to_linear_layers(model, TARGETS, rank=rank, alpha=alpha, dropout=0.0)
    validate_lora(model, replaced, state, rank, alpha, 0.0)
    checked_load(model, state, allow_rope=True, pop_rope=True)
    print("SS legacy LoRA loaded: rank=%s alpha=%s layers=%s" % (rank, alpha, len(replaced)), flush=True)
    return rank


def load_peft_ss(model, path, rank=None, alpha=None):
    """PEFT adapter .safetensors with lora_A/lora_B keys."""
    from peft import LoraConfig, inject_adapter_in_model
    state = load_file(str(path))
    a_keys = [k for k in state if ".lora_A." in k]
    if not a_keys:
        raise ValueError("no lora_A keys found in " + str(path))
    if rank is None:
        rank = int(state[a_keys[0]].shape[0])
    if alpha is None:
        cfg = path.parent / "adapter_config.json"
        train_cfg = path.parent / "config.json"
        if cfg.exists():
            alpha = float(json.load(open(cfg)).get("lora_alpha", rank))
        elif train_cfg.exists():
            # FIX 2026-12-11: official repro writes rank/alpha into training config.json.
            alpha = float(json.load(open(train_cfg)).get("alpha", rank))
        else:
            alpha = float(rank)
    full_names = sorted({k.split(".lora_A.")[0] for k in a_keys})
    cfgobj = LoraConfig(r=rank, lora_alpha=int(alpha) if alpha == int(alpha) else alpha,
                        lora_dropout=0.0, target_modules=full_names, bias="none", task_type="FEATURE_EXTRACTION")
    inject_adapter_in_model(cfgobj, model)
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if "lora_" not in k]
    if missing:
        raise ValueError("unexpected missing keys: " + str(missing[:5]))
    print("SS PEFT LoRA loaded: rank=%s alpha=%s targets=%s" % (rank, alpha, len(full_names)), flush=True)
    return rank


def build_pipeline(device="cuda", shape_recipe=None):
    p = Trellis2ImageTo3DPipeline.from_pretrained(str(PKG / "checkpoints"))
    p.to(torch.device(device))
    recipe = shape_recipe or resolve_shape_recipe(PKG)
    p._shape_adapter_recipe = recipe
    p._shape_normalization = recipe['normalization']
    rep = []
    if recipe['weight']:
        m = p.models["shape_slat_flow_model_1024"]
        rep = apply_lora_to_linear_layers(m, TARGETS, rank=recipe['rank'], alpha=recipe['alpha'], dropout=0.0)
        path = recipe['weight']
        st = load_file(path) if path.endswith('.safetensors') else torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        load_adapter_lora(m, st, recipe['rank'], recipe['alpha'], 'shape')
        del st
    # texture adapter
    t = p.models["tex_slat_flow_model_1024"]
    rep_t = apply_lora_to_linear_layers(t, TARGETS, rank=TEX_RANK, alpha=TEX_ALPHA, dropout=0.0)
    stt = load_file(str(PKG / "adapters" / "tex_r8_s5000.safetensors"))
    load_adapter_lora(t, stt, TEX_RANK, TEX_ALPHA, "tex r8")
    print("helper adapters loaded: shape rank=%s (%s layers), tex r8 (%s layers)" % (recipe["rank"], len(rep), len(rep_t)), flush=True)
    p._loaded_adapters = {
        "shape": recipe["weight"],
        "texture": str((PKG / "adapters" / "tex_r8_s5000.safetensors").resolve()),
    }
    return p





def _sample_ss_with_native(p, ss_cond, ss_res, save_dir=None):
    """Run the SS flow once; return coords at `ss_res` and optionally save native 64^3 logits/occ/coords.

    The deployment branch (`sample_sparse_structure`) decodes the native 64^3 SS latent,
    thresholds >0 and max-pools to 32^3.  Here we do the same but from a single sampling pass so
    64^3 and 32^3 views are consistent and the raw latent/logits can be kept for diagnostics.
    """
    flow_model = p.models['sparse_structure_flow_model']
    reso = flow_model.resolution
    noise = torch.randn(1, flow_model.in_channels, reso, reso, reso).to(p.device)
    sampler_params = {**p.sparse_structure_sampler_params, **{'steps': SS_STEPS}}
    if p.low_vram:
        flow_model.to(p.device)
    z_s = p.sparse_structure_sampler.sample(flow_model, noise, **ss_cond, **sampler_params,
                                            verbose=True, tqdm_desc="Sampling sparse structure").samples
    if p.low_vram:
        flow_model.cpu()
    decoder = p.models['sparse_structure_decoder']
    if p.low_vram:
        decoder.to(p.device)
    logits = decoder(z_s).float()
    if p.low_vram:
        decoder.cpu()
    occ64 = logits > 0
    if save_dir is not None:
        save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_dir / 'ss_logits64.npy', logits[0, 0].detach().cpu().numpy().astype(np.float16))
        np.save(save_dir / 'ss_occ64.npy', occ64[0, 0].detach().cpu().numpy().astype(bool))
        np.save(save_dir / 'ss_latent.npy', z_s.detach().float().cpu().numpy())
        (save_dir / 'ss_noise_sha256.txt').write_text(
            hashlib.sha256(noise.detach().cpu().numpy().tobytes()).hexdigest() + '\n')
    if ss_res == 64:
        decoded = occ64
    else:
        ratio = occ64.shape[-1] // ss_res
        decoded = torch.nn.functional.max_pool3d(occ64.float(), ratio, ratio, 0) > 0.5 if ratio > 1 else occ64
    coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
    return coords, occ64, logits


def infer_one(p, image_path, out_path, seed=42, ss_weight=None, ss_rank=None, ss_alpha=None, crop_scale=1.0,
              pipeline_type=DEFAULT_PIPELINE_TYPE, save_ss_dir=None):
    if pipeline_type not in SUPPORTED_PIPELINE_TYPES:
        raise ValueError(f'unsupported pipeline_type {pipeline_type!r}')
    with Image.open(image_path) as source:
        image = source.copy()
    pre = p.preprocess_image(image, crop_scale=crop_scale)
    torch.manual_seed(seed); np.random.seed(seed)
    p.shape_slat_normalization = getattr(p, "_shape_normalization", NORM["shape"])
    ss_res = 64 if pipeline_type == "1024" else 32
    with torch.inference_mode():
        cond_512 = p.get_cond([pre], 512)
        cond_1024 = p.get_cond([pre], 1024)
        coords, occ64, logits = _sample_ss_with_native(p, p.get_ss_cond([pre]), ss_res, save_ss_dir)
        p._last_ss_coords64 = int(occ64.sum())
        p._last_ss_resolution = ss_res
        shape_tokens = int(coords.shape[0])
        if pipeline_type == "1024":
            shape_slat = p.sample_shape_slat(cond_1024, p.models["shape_slat_flow_model_1024"],
                                             coords, {"steps": SHAPE_STEPS})
            res = 1024
        elif pipeline_type == "1024_cascade":
            shape_slat, res = p.sample_shape_slat_cascade(
                cond_512, cond_1024,
                p.models["shape_slat_flow_model_512"], p.models["shape_slat_flow_model_1024"],
                512, 1024, coords, {"steps": SHAPE_STEPS}, 49152)
        else:
            shape_slat, res = p.sample_shape_slat_cascade(
                cond_512, cond_1024,
                p.models["shape_slat_flow_model_512"], p.models["shape_slat_flow_model_1024"],
                512, 1536, coords, {"steps": SHAPE_STEPS}, 49152)
        p._last_shape_resolution = int(res)
        p.shape_slat_normalization = {"mean": NORM["tex"]["mean"], "std": NORM["tex"]["std"]}
        torch.manual_seed(seed); np.random.seed(seed)
        tex_slat = p.sample_tex_slat(cond_1024, p.models["tex_slat_flow_model_1024"],
                                     shape_slat, {"steps": TEX_STEPS})
        p.shape_slat_normalization = getattr(p, "_shape_normalization", NORM["shape"])
        mesh = p.decode_latent(shape_slat, tex_slat, res)[0]
    glb = to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                 coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                 aabb=[[-0.5] * 3, [0.5] * 3], texture_size=4096, remesh=True,
                 remesh_band=2, remesh_project=0.95, remesh_cleanup=True,
                 decimation_target=1000000, taubin_iters=18, taubin_lam=0.5,
                 taubin_mu=-0.53, implicit_t=2.0, verbose=False)
    glb.export(str(out_path))
    return int(coords.shape[0]), out_path.stat().st_size, {'pipeline_type': pipeline_type,
            'ss_resolution': ss_res, 'shape_resolution': int(res), 'ss_coords': int(coords.shape[0]),
            'shape_token_count': shape_tokens, 'ss_coords64': int(occ64.sum())}


def _caller_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = CALLER_CWD / path
    return path.resolve()


def main():
    ap = argparse.ArgumentParser(description="TRELLIS.2 standalone inference")
    ap.add_argument("--image", help="single input image")
    ap.add_argument("--input-dir", help="directory of images (png/jpg/jpeg/webp)")
    ap.add_argument("--output-dir", default=str(PKG / "infer_out"))
    ap.add_argument("--ss-weight", default=str(PKG / "weights" / "ss_old33k.pt"),
                    help="SS LoRA weight (.pt legacy full ckpt or PEFT .safetensors). Default: weights/ss_old33k.pt (old33k).")
    ap.add_argument("--shape-weight", default=None,
                    help="Shape .pt/.safetensors; default keeps legacy r16; empty string uses pretrained Shape")
    ap.add_argument("--shape-config", default=None,
                    help="Exact Shape training JSON (rank/alpha/normalization); auto-detects run/config.json")
    ap.add_argument("--rank", type=int, default=None, help="LoRA rank (auto-detected if omitted)")
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: rank)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crop-scale", type=float, default=1.0,
                    help="foreground square crop scale; must match the training recipe (default: 1.0)")
    ap.add_argument("--pipeline-type", default=DEFAULT_PIPELINE_TYPE,
                    choices=list(SUPPORTED_PIPELINE_TYPES),
                    help="inference pipeline: 1024 (native SS 64^3 + direct shape 1024), 1024_cascade, or 1536_cascade (default)")
    ap.add_argument("--save-ss-dir", default=None,
                    help="optional dir to save native SS latent/logits/occ64/noise hash for diagnostics")
    args = ap.parse_args()
    if not args.image and not args.input_dir:
        ap.error("provide --image or --input-dir")
    out_dir = _caller_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.ss_weight:
        args.ss_weight = str(_caller_path(args.ss_weight))
    paths = []
    if args.image:
        paths.append(_caller_path(args.image))
    else:
        input_dir = _caller_path(args.input_dir)
        for ext in ("*.png", "*.PNG", "*.jpg", "*.jpeg", "*.webp"):
            paths += sorted(input_dir.glob(ext))
    if not paths:
        ap.error("no images found")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)

    if args.shape_weight:
        args.shape_weight = str(_caller_path(args.shape_weight))
    if args.shape_config:
        args.shape_config = str(_caller_path(args.shape_config))
    shape_recipe = resolve_shape_recipe(PKG, args.shape_weight, args.shape_config)
    print("Loading pipeline...", flush=True)
    pipe = build_pipeline(args.device, shape_recipe=shape_recipe)
    ss_model = pipe.models["sparse_structure_flow_model"]
    ss_rank = None
    ss_alpha = None
    ss_record = None
    if args.ss_weight:
        w = Path(args.ss_weight).resolve()
        if not w.is_file():
            raise FileNotFoundError(w)
        if w.suffix == ".safetensors":
            ss_rank = load_peft_ss(ss_model, w, args.rank, args.alpha)
        else:
            ss_rank = load_legacy_ss(ss_model, w, args.rank, args.alpha)
        ss_alpha = args.alpha if args.alpha is not None else _inferred_ss_alpha(w, ss_rank)
        ss_record = describe_file(w)
    else:
        print("SS: pure pretrained (no LoRA)", flush=True)

    args.image_preprocess = dict(getattr(pipe, "image_preprocess_config", {}))
    args.pipeline_type_label = pipeline_type_label(args.pipeline_type)
    if args.save_ss_dir:
        args.save_ss_dir = str(_caller_path(args.save_ss_dir))
    run_manifest = build_run_manifest(args, paths, ss_record, ss_rank, ss_alpha, pipe)
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = []
    for ip in paths:
        t0 = time.time()
        op = out_dir / (ip.stem + ".glb")
        try:
            ncoord, nbytes, details = infer_one(pipe, ip, op, args.seed, crop_scale=args.crop_scale,
                                                pipeline_type=args.pipeline_type,
                                                save_ss_dir=args.save_ss_dir)
            row = dict(image=str(ip), glb=str(op), bytes=nbytes, ss_coords=ncoord,
                       sec=round(time.time() - t0, 1), status="success",
                       pipeline_type=details['pipeline_type'],
                       ss_resolution=details['ss_resolution'],
                       shape_resolution=details['shape_resolution'],
                       shape_token_count=details['shape_token_count'],
                       ss_coords64=details['ss_coords64'])
        except Exception as e:
            row = dict(image=str(ip), status="failed", error=repr(e))
            print("FAILED", ip, repr(e), flush=True)
        manifest.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    final_manifest = dict(run_manifest)
    final_manifest["results"] = manifest
    final_manifest["ss_weight_arg"] = str(args.ss_weight) if args.ss_weight else None
    (out_dir / "manifest.json").write_text(
        json.dumps(final_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("ALL DONE", len(manifest), "images", flush=True)


if __name__ == "__main__":
    main()
