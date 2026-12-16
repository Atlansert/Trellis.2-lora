"""TRELLIS.2 image-to-3D inference (standalone package).

Usage:
  python scripts/inference.py --image path/to/img.png
  python scripts/inference.py --input-dir path/to/images --ss-weight weights/my_lora.pt
  python scripts/inference.py --image img.png --ss-weight weights/adapter.safetensors --rank 8

The SS weight (--ss-weight) may be omitted: then pure pretrained SS is used.
Supported SS weight formats (auto-detected):
  1) legacy full-checkpoint .pt: contains base weights + lora_down/lora_up keys (300 keys)
  2) PEFT adapter .safetensors: contains lora_A/lora_B keys (e.g. 420 keys, may include MLP)
Shape (rank16) and texture (rank8) LoRA adapters are always loaded from adapters/.
"""
import os, sys, json, argparse, time
from pathlib import Path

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

NORM = json.load(open(PKG / "adapters" / "normalization.json"))
SS_STEPS = SHAPE_STEPS = TEX_STEPS = 12
SHAPE_RANK, SHAPE_ALPHA = 16, 16.0
TEX_RANK, TEX_ALPHA = 8, 8.0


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


def build_pipeline(device="cuda"):
    p = Trellis2ImageTo3DPipeline.from_pretrained(str(PKG / "checkpoints"))
    p.to(torch.device(device))
    # shape adapter (adapter-only: load LoRA tensors, not a full base state dict)
    m = p.models["shape_slat_flow_model_1024"]
    rep = apply_lora_to_linear_layers(m, TARGETS, rank=SHAPE_RANK, alpha=SHAPE_ALPHA, dropout=0.0)
    st = load_file(str(PKG / "adapters" / "shape_r16_s15000.safetensors"))
    load_adapter_lora(m, st, SHAPE_RANK, SHAPE_ALPHA, "shape r16")
    # texture adapter
    t = p.models["tex_slat_flow_model_1024"]
    rep_t = apply_lora_to_linear_layers(t, TARGETS, rank=TEX_RANK, alpha=TEX_ALPHA, dropout=0.0)
    stt = load_file(str(PKG / "adapters" / "tex_r8_s5000.safetensors"))
    load_adapter_lora(t, stt, TEX_RANK, TEX_ALPHA, "tex r8")
    print("helper adapters loaded: shape r16 (%s layers), tex r8 (%s layers)" % (len(rep), len(rep_t)), flush=True)
    return p


def infer_one(p, image_path, out_path, seed=42, ss_weight=None, ss_rank=None, ss_alpha=None):
    image = Image.open(image_path)
    pre = p.preprocess_image(image, crop_scale=1.00)
    torch.manual_seed(seed); np.random.seed(seed)
    p.shape_slat_normalization = {"mean": NORM["shape"]["mean"], "std": NORM["shape"]["std"]}
    with torch.inference_mode():
        cond_512 = p.get_cond([pre], 512)
        cond_1024 = p.get_cond([pre], 1024)
        coords = p.sample_sparse_structure(p.get_ss_cond([pre]), 32, 1, {"steps": SS_STEPS})
        shape_slat, res = p.sample_shape_slat_cascade(
            cond_512, cond_1024,
            p.models["shape_slat_flow_model_512"], p.models["shape_slat_flow_model_1024"],
            512, 1536, coords, {"steps": SHAPE_STEPS}, 49152)
        p.shape_slat_normalization = {"mean": NORM["tex"]["mean"], "std": NORM["tex"]["std"]}
        torch.manual_seed(seed); np.random.seed(seed)
        tex_slat = p.sample_tex_slat(cond_1024, p.models["tex_slat_flow_model_1024"],
                                     shape_slat, {"steps": TEX_STEPS})
        p.shape_slat_normalization = {"mean": NORM["shape"]["mean"], "std": NORM["shape"]["std"]}
        mesh = p.decode_latent(shape_slat, tex_slat, res)[0]
    glb = to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                 coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                 aabb=[[-0.5] * 3, [0.5] * 3], texture_size=4096, remesh=True,
                 remesh_band=2, remesh_project=0.95, remesh_cleanup=True,
                 decimation_target=1000000, taubin_iters=18, taubin_lam=0.5,
                 taubin_mu=-0.53, implicit_t=2.0, verbose=False)
    glb.export(str(out_path))
    return int(coords.shape[0]), out_path.stat().st_size


def main():
    ap = argparse.ArgumentParser(description="TRELLIS.2 standalone inference")
    ap.add_argument("--image", help="single input image")
    ap.add_argument("--input-dir", help="directory of images (png/jpg/jpeg/webp)")
    ap.add_argument("--output-dir", default=str(PKG / "infer_out"))
    ap.add_argument("--ss-weight", default=str(PKG / "weights" / "ss_old33k.pt"),
                    help="SS LoRA weight (.pt legacy full ckpt or PEFT .safetensors). Default: weights/ss_old33k.pt (old33k).")
    ap.add_argument("--rank", type=int, default=None, help="LoRA rank (auto-detected if omitted)")
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: rank)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if not args.image and not args.input_dir:
        ap.error("provide --image or --input-dir")
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    if args.image:
        paths.append(Path(args.image))
    else:
        for ext in ("*.png", "*.PNG", "*.jpg", "*.jpeg", "*.webp"):
            paths += sorted(Path(args.input_dir).glob(ext))
    if not paths:
        ap.error("no images found")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)

    print("Loading pipeline...", flush=True)
    pipe = build_pipeline(args.device)
    ss_model = pipe.models["sparse_structure_flow_model"]
    if args.ss_weight:
        w = Path(args.ss_weight)
        if not w.is_file():
            raise FileNotFoundError(w)
        if w.suffix == ".safetensors":
            load_peft_ss(ss_model, w, args.rank, args.alpha)
        else:
            load_legacy_ss(ss_model, w, args.rank, args.alpha)
    else:
        print("SS: pure pretrained (no LoRA)", flush=True)

    manifest = []
    for ip in paths:
        t0 = time.time()
        op = out_dir / (ip.stem + ".glb")
        try:
            ncoord, nbytes = infer_one(pipe, ip, op, args.seed)
            row = dict(image=str(ip), glb=str(op), bytes=nbytes, ss_coords=ncoord,
                       sec=round(time.time() - t0, 1), status="success")
        except Exception as e:
            row = dict(image=str(ip), status="failed", error=repr(e))
            print("FAILED", ip, repr(e), flush=True)
        manifest.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    json.dump({"ss_weight": str(args.ss_weight) if args.ss_weight else None,
               "seed": args.seed, "results": manifest},
              open(out_dir / "manifest.json", "w"), indent=2, ensure_ascii=False)
    print("ALL DONE", len(manifest), "images", flush=True)


if __name__ == "__main__":
    main()
